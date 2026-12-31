"""The agent side of node-registry/scenarios.json (docs/node-registry.md 3-6).

The scenarios replay registry events on the coordinator. Their agent side is
what a correct agent does around each node RPC it sends: the request it
builds (identity carriers, agent-evaluated checks without ``versions``,
strictly increasing heartbeat sequences, reports stamped with the delivered
digest) and its reaction to the response the scenario expects (go on, stop
with the reason code, register again after LEASE_EXPIRED, never run a
redelivered command twice, never retry a refused report). Each agent-side
event is replayed against the real Agent: a scripted registry answers the
event's RPC with the vector's expected result and the agent's requests and
outcome are checked. Node ids, boot ids and fingerprints of the vectors are
labels; the agent uses its own identity.

Not agent side (skipped with the reason): ``list`` and ``enqueue_profile``
(operator RPCs), ``coordinator_restart`` (no RPC), calls under an identity the agent
never presents (no certificate, an operator certificate, another node's or
another certificate of its node_id), and requests the agent never builds
(another schema_version, a report of a command it was not delivered or with
another digest than the delivered one).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import grpc
import pytest

from sprut.v1 import registry_pb2
from sprut_worker.agent.agent import Agent, AgentOutcome, CheckResult
from sprut_worker.agent.commands import CommandLedger, VerifiedProfileTask, profile_task_digest
from sprut_worker.agent.contract import (
    CAPABILITIES_SCHEMA_VERSION,
    AgentCheck,
    RegistryState,
    RpcName,
)
from sprut_worker.agent.rpc import RpcError
from tests.agent.test_agent import (
    BOOT_ID,
    NODE_ID,
    RECORDED,
    FakeClock,
    FakeRegistry,
    Step,
    capabilities,
)
from tests.agent.test_commands import _vector_task
from tests.conformance import vectors

SCENARIOS = "node-registry/scenarios.json"

_RPC = {
    "register": RpcName.REGISTER_NODE,
    "preflight": RpcName.REPORT_PREFLIGHT,
    "heartbeat": RpcName.HEARTBEAT,
    "poll": RpcName.POLL_COMMANDS,
    "report_profile": RpcName.REPORT_PROFILE,
    "drain": RpcName.DRAIN_NODE,
    "leave": RpcName.LEAVE_NODE,
}
_STATUS = {
    "ok": registry_pb2.PROFILE_STATUS_OK,
    "unstable": registry_pb2.PROFILE_STATUS_UNSTABLE,
    "failed": registry_pb2.PROFILE_STATUS_FAILED,
    "rejected": registry_pb2.PROFILE_STATUS_REJECTED,
}
_REPORT_OUTCOME = {
    "recorded": registry_pb2.REPORT_OUTCOME_RECORDED,
    "duplicate": registry_pb2.REPORT_OUTCOME_DUPLICATE,
    "late": registry_pb2.REPORT_OUTCOME_LATE,
}
HEARTBEAT_INTERVAL_MS = 5000
LEASE_MS = 20000

Event = dict[str, Any]


# --- Which events are the agent's ------------------------------------------------------


def _skip_reason(scenario: dict[str, Any], index: int) -> str | None:
    """None for an agent-side event; otherwise why the agent never sends it."""
    events: list[Event] = scenario["events"]
    event = events[index]
    kind = event["event"]
    if kind == "list":
        return "coordinator side: ListNodes is an operator RPC; the agent never calls it"
    if kind == "enqueue_profile":
        return "coordinator side: EnqueueProfile is an operator RPC; the agent never calls it"
    if kind == "coordinator_restart":
        return "coordinator side: its own restart; the agent only sees the answers after it"
    if kind == "register" and event.get("schema_version", 1) != CAPABILITIES_SCHEMA_VERSION:
        return f"the agent sends NodeCapabilities schema_version {CAPABILITIES_SCHEMA_VERSION}"
    if "peer" in event:
        peer = event["peer"]
        if peer is None:
            return "no usable identity: the agent always presents its mounted node certificate"
        if "operator" in peer:
            return "operator certificate: the agent holds only its node certificate"
        if peer["node_id"] != event["node_id"]:
            return "the agent takes every node_id carrier from its own certificate"
        if peer["fingerprint"] != _admitted_fingerprint(events, event["node_id"]):
            return "another certificate of the node_id: the agent has one node certificate"
    if kind == "report_profile" and not _delivered(events[:index], event):
        return "the agent reports only commands delivered to it, with the delivered digest"
    return None


def _admitted_fingerprint(events: list[Event], node_id: str) -> str | None:
    """The certificate of the first accepted RegisterNode of ``node_id``."""
    for event in events:
        if (
            event["event"] == "register"
            and event["node_id"] == node_id
            and event["expected"]["outcome"] == "ok"
        ):
            fingerprint: str = event["peer"]["fingerprint"]
            return fingerprint
    return None


def _delivered(before: list[Event], report: Event) -> bool:
    """Whether a poll before ``report`` delivered its request_id with its digest to its node."""
    queued: dict[tuple[str, str], str] = {}
    delivered: set[tuple[str, str, str]] = set()
    for event in before:
        key = (event.get("node_id", ""), event.get("request_id", ""))
        expected = event["expected"]
        if event["event"] == "enqueue_profile" and expected["outcome"] == "queued":
            queued[key] = event["digest"]
        if event["event"] == "poll" and expected["outcome"] == "ok" and "peer" not in event:
            for request_id in expected["delivered"]:
                node_request = (event["node_id"], request_id)
                delivered.add((*node_request, queued[node_request]))
    return (report["node_id"], report["request_id"], report["digest"]) in delivered


def _events() -> list[Any]:
    params = []
    for scenario in vectors.load(SCENARIOS)["scenarios"]:
        for index, event in enumerate(scenario["events"]):
            reason = _skip_reason(scenario, index)
            marks = () if reason is None else (pytest.mark.skip(reason=reason),)
            params.append(
                pytest.param(
                    event, id=f"{scenario['name']}#{index:02d}-{event['event']}", marks=marks
                )
            )
    return params


EVENTS = _events()


def test_every_scenario_has_agent_side_events() -> None:
    """Guards the classification: a scenario left without agent events would pass vacuously."""
    for scenario in vectors.load(SCENARIOS)["scenarios"]:
        agent_side = [
            i for i in range(len(scenario["events"])) if _skip_reason(scenario, i) is None
        ]
        assert agent_side, scenario["name"]


# Pinned classification of node-registry/scenarios.json (#4 QR-1): a classifier change or a
# vector change that replays fewer events (or skips more for one reason) fails here and is
# reviewed, instead of passing quietly as more skips.
REPLAYED_EVENTS: Final = 144
SKIPPED_EVENTS: Final = {
    "another certificate of the node_id: the agent has one node certificate": 2,
    "coordinator side: EnqueueProfile is an operator RPC; the agent never calls it": 40,
    "coordinator side: ListNodes is an operator RPC; the agent never calls it": 33,
    "coordinator side: its own restart; the agent only sees the answers after it": 2,
    "no usable identity: the agent always presents its mounted node certificate": 1,
    "operator certificate: the agent holds only its node certificate": 9,
    "the agent reports only commands delivered to it, with the delivered digest": 4,
    f"the agent sends NodeCapabilities schema_version {CAPABILITIES_SCHEMA_VERSION}": 1,
    "the agent takes every node_id carrier from its own certificate": 4,
}


def test_the_replayed_and_skipped_events_are_pinned_per_reason() -> None:
    replayed = 0
    skipped: Counter[str] = Counter()
    for scenario in vectors.load(SCENARIOS)["scenarios"]:
        for index in range(len(scenario["events"])):
            reason = _skip_reason(scenario, index)
            if reason is None:
                replayed += 1
            else:
                skipped[reason] += 1

    assert (replayed, dict(skipped)) == (REPLAYED_EVENTS, SKIPPED_EVENTS)
    assert len(EVENTS) == REPLAYED_EVENTS + sum(SKIPPED_EVENTS.values())


# --- Replay -----------------------------------------------------------------------------


def _command(request_id: str) -> registry_pb2.Command:
    task = _vector_task()
    return registry_pb2.Command(
        request_id=request_id, digest=profile_task_digest(task), profile_task=task
    )


def _answer(rpc: RpcName, expected: Mapping[str, Any]) -> Step:
    """The vector's expected result as the registry's answer to the agent."""
    if expected["outcome"] == "error":
        return RpcError(rpc, grpc.StatusCode[expected["grpc_code"]], expected["reason_code"] or "")
    state = expected.get("state", "")
    reason = expected.get("reason_code") or ""
    match rpc:
        case RpcName.REGISTER_NODE:
            return registry_pb2.RegisterNodeResponse(
                state=state,
                reason_code=reason,
                heartbeat_interval_ms=HEARTBEAT_INTERVAL_MS,
                lease_ms=LEASE_MS,
            )
        case RpcName.REPORT_PREFLIGHT:
            return registry_pb2.ReportPreflightResponse(state=state, reason_code=reason)
        case RpcName.HEARTBEAT:
            return registry_pb2.HeartbeatResponse(
                state=state,
                stale=expected["stale"],
                heartbeat_interval_ms=HEARTBEAT_INTERVAL_MS,
                lease_ms=LEASE_MS,
            )
        case RpcName.POLL_COMMANDS:
            return registry_pb2.PollCommandsResponse(
                commands=[_command(r) for r in expected["delivered"]]
            )
        case RpcName.REPORT_PROFILE:
            return registry_pb2.ReportProfileResponse(outcome=_REPORT_OUTCOME[expected["report"]])
        case RpcName.DRAIN_NODE:
            return registry_pb2.DrainNodeResponse(state=state)
        case RpcName.LEAVE_NODE:
            return registry_pb2.LeaveNodeResponse(state=state)


class VectorChecks:
    """Evaluates the agent checks the event names, with their values; drops ``versions``."""

    def __init__(self, checks: Mapping[str, bool]) -> None:
        agent_checks = {check.value for check in AgentCheck}
        self.results = {
            AgentCheck(name): CheckResult(passed, "vector")
            for name, passed in checks.items()
            if name in agent_checks
        }

    async def evaluate(
        self, capabilities: registry_pb2.NodeCapabilities
    ) -> Mapping[AgentCheck, CheckResult]:
        return self.results


@dataclass
class VectorHandler:
    """Returns a profile of the event's status and reason code."""

    status: registry_pb2.ProfileStatus.ValueType = registry_pb2.PROFILE_STATUS_OK
    reason_code: str = ""
    seen: list[str] = field(default_factory=list)

    async def run(self, command: VerifiedProfileTask) -> registry_pb2.TaskProfile:
        self.seen.append(command.request_id)
        return registry_pb2.TaskProfile(
            status=self.status, reason_code=self.reason_code, node_id="spoofed"
        )


ALL_PASS = {check.value: True for check in AgentCheck}


@dataclass
class Replay:
    outcome: AgentOutcome
    registry: FakeRegistry
    handler: VectorHandler

    def names(self) -> list[str]:
        out: list[str] = []
        for name, _ in self.registry.calls:
            if not out or out[-1] != name:
                out.append(name)
        return out

    def count(self, name: str) -> int:
        return len(self.registry.named(name))


def _replay(tmp_path: Path, event: Event) -> Replay:
    """Runs the agent until it sent the event's RPC, got the expected answer and reacted."""
    rpc = _RPC[event["event"]]
    answer = _answer(rpc, event["expected"])
    handler = VectorHandler(_STATUS[event.get("status", "ok")], event.get("reason_code") or "")
    clock = FakeClock()

    async def main() -> tuple[AgentOutcome, FakeRegistry]:
        stop = asyncio.Event()
        registry = FakeRegistry(stop)
        match rpc:
            case RpcName.REGISTER_NODE:
                registry.register = [answer]
                registry.stop_after_heartbeats = 2
            case RpcName.REPORT_PREFLIGHT:
                registry.preflight = [answer]
                registry.stop_after_heartbeats = 2
            case RpcName.HEARTBEAT:
                registry.heartbeat_steps = [answer, *registry.heartbeat_steps]
                registry.stop_after_heartbeats = 3
            case RpcName.POLL_COMMANDS:
                # Delivered twice: a command is redelivered until it is reported.
                registry.polls = [answer, answer]
            case RpcName.REPORT_PROFILE:
                registry.polls = [
                    registry_pb2.PollCommandsResponse(commands=[_command(event["request_id"])])
                ]
                registry.report = [answer, RECORDED]
            case RpcName.DRAIN_NODE:
                registry.drain = [answer]
                registry.stop_after_heartbeats = 1
            case RpcName.LEAVE_NODE:
                registry.leave = [answer]
                registry.stop_after_heartbeats = 1
        agent = Agent(
            registry=registry,
            capabilities=capabilities(),
            ledger=CommandLedger(tmp_path / "commands.json", BOOT_ID),
            preflight=VectorChecks(event.get("checks", ALL_PASS)),
            handler=handler,
            clock=clock.agent_clock(),
        )
        outcome = await asyncio.wait_for(agent.run(stop), timeout=10)
        return outcome, registry

    outcome, registry = asyncio.run(main())
    return Replay(outcome, registry, handler)


def _check_requests(replay: Replay, event: Event) -> None:
    """Identity carriers, heartbeat sequences and preflight checks of every request sent."""
    calls: list[tuple[str, Any]] = list(replay.registry.calls)
    for name, request in calls:
        if name == "RegisterNode":
            assert request.capabilities == capabilities()
        elif name == "ReportProfile":
            assert (request.profile.node_id, request.profile.boot_id) == (NODE_ID, BOOT_ID)
        else:
            assert (request.node_id, request.boot_id) == (NODE_ID, BOOT_ID), name
    sequences = [h.sequence for h in replay.registry.named("Heartbeat")]
    assert sequences == sorted(set(sequences))
    assert all(s >= 1 for s in sequences)
    agent_checks = [c for c in AgentCheck if c.value in event.get("checks", ALL_PASS)]
    for request in replay.registry.named("ReportPreflight"):
        assert [(c.check, c.passed) for c in request.checks] == [
            (c.value, event.get("checks", ALL_PASS)[c.value]) for c in agent_checks
        ]
        assert "versions" not in [c.check for c in request.checks]


class Reaction(StrEnum):
    GO_ON = "go on"
    STOP = "stop with the reason code"
    REJOIN = "register again in the same boot"
    NEXT = "go on without a retry"


def _reaction(rpc: RpcName, expected: Mapping[str, Any]) -> Reaction:
    """docs/node-registry.md 3 (Errors, retries) and 5 (After REJECTED)."""
    if expected["outcome"] == "ok":
        if rpc in (RpcName.REGISTER_NODE, RpcName.REPORT_PREFLIGHT):
            return Reaction.STOP if expected["state"] == RegistryState.REJECTED else Reaction.GO_ON
        return Reaction.GO_ON
    code = grpc.StatusCode[expected["grpc_code"]]
    if code in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED):
        return Reaction.STOP
    if code == grpc.StatusCode.FAILED_PRECONDITION:
        if rpc == RpcName.REGISTER_NODE:
            return Reaction.STOP  # VERSION_MISMATCH
        if rpc in (RpcName.DRAIN_NODE, RpcName.LEAVE_NODE):
            return Reaction.NEXT  # releasing: nothing left to drain
        return Reaction.REJOIN
    return Reaction.NEXT


@pytest.mark.parametrize("event", EVENTS)
def test_agent_side_of_the_scenario_event(tmp_path: Path, event: Event) -> None:
    rpc = _RPC[event["event"]]
    expected = event["expected"]
    replay = _replay(tmp_path, event)
    reaction = _reaction(rpc, expected)

    _check_requests(replay, event)
    assert replay.count(rpc) >= 1, f"the agent never sent {rpc}"
    reason = expected.get("reason_code") or ""
    if reaction == Reaction.STOP:
        # No retry, no new registration and no release after it: REJECTED holds no
        # lease and stays as it is, AUTH_REJECTED cannot change by calling again.
        assert replay.outcome.reason_code == reason, replay.outcome
        assert replay.count(rpc) == 1
        assert replay.count("RegisterNode") == 1
        if rpc != RpcName.LEAVE_NODE:
            assert replay.count("LeaveNode") == 0
        if expected["outcome"] == "ok":
            assert replay.outcome.state == RegistryState.REJECTED
            assert replay.count("Heartbeat") == 0
        return
    assert replay.outcome.clean, replay.outcome
    # A stop request ends every run: DrainNode (whatever it answered), then LeaveNode.
    assert replay.names()[-2:] == ["DrainNode", "LeaveNode"]
    registrations = replay.count("RegisterNode")
    assert registrations == (2 if reaction == Reaction.REJOIN else 1)
    if rpc == RpcName.REPORT_PROFILE:
        # Sent once: an accepted, duplicate or late report is done; a refused one is not retried.
        reports = replay.registry.named("ReportProfile")
        assert len(reports) == 1
        profile = reports[0].profile
        assert profile.request_id == event["request_id"]
        assert profile.benchmark_config_hash == _command(event["request_id"]).digest
        assert profile.status == _STATUS[event["status"]]
        assert profile.reason_code == (event.get("reason_code") or "")
    if rpc == RpcName.POLL_COMMANDS:
        delivered = expected["delivered"]
        # One benchmark per request_id although it was delivered twice; one report each.
        assert replay.handler.seen == delivered
        assert [r.profile.request_id for r in replay.registry.named("ReportProfile")] == delivered
    if rpc == RpcName.LEAVE_NODE:
        assert replay.outcome == AgentOutcome(state=expected["state"])
