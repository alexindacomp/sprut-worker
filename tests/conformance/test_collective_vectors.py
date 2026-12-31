"""Conformance of the agent side of the collective contract (docs/collectives.md 2-5, 7.1).

Vectors of contracts/test-vectors/collectives/ that the agent decides:
agent-attempt-actions.json (AttemptBook), agent-probe-actions.json (the
CollectiveHandler with its responders on a manual clock), the agent_cases of
attempt-plans.json (agent_plan_violation), the eligibility_cases of
network-preflight.json (the agent's probe checks applied to the command the
coordinator would build for each member), request-limits.json (bounds of
received and sent messages), and the JSON forms and object hashes of
canonical-json/object-hash-network-plan.json and object-hash-attempt-plan.json.
The coordinator's round verdicts, AttemptPlan context rules and attempt
scenarios are not the agent's and are not run here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from google.protobuf.message import Message

from sprut.v1 import collective_pb2, registry_pb2
from sprut_worker.agent import collective_contract as cc
from sprut_worker.agent.attempts import (
    AgentView,
    AttemptBook,
    PlanViolation,
    agent_plan_violation,
)
from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.agent.collectives import CollectiveHandler
from sprut_worker.agent.commands import CollectiveCommand, CommandAction, Decision
from sprut_worker.agent.contract import COMMAND_POLL_DEADLINE_MS, RPC_DEADLINE_MS
from sprut_worker.agent.json_form import fill_message, message_document
from sprut_worker.agent.network import (
    OwnPlan,
    Prober,
    ProbeResponders,
    network_plan_hash,
    parse_probe_request,
    probe_reply_line,
    probe_violation,
)
from sprut_worker.trainer.checks import smoke_counts
from sprut_worker.trainer.contract import STORE_PREFIX
from sprut_worker.trainer.protocol import SmokeParams
from tests.agent.manual_clock import ManualClock
from tests.conformance import vectors

ACTIONS = "collectives/agent-attempt-actions.json"
PROBES = "collectives/agent-probe-actions.json"
PLANS = "collectives/attempt-plans.json"
PREFLIGHT = "collectives/network-preflight.json"
LIMITS = "collectives/request-limits.json"
_MESSAGES: dict[str, type[Message]] = {
    "network_plan": collective_pb2.NetworkPlan,
    "attempt_plan": collective_pb2.AttemptPlan,
    "network_probe": collective_pb2.NetworkProbe,
    "start_attempt": collective_pb2.StartAttempt,
    "abort_attempt": collective_pb2.AbortAttempt,
}
# Every canonical-json object-hash vector of a collective message (the payloads the agent
# verifies against Command.digest).
_OBJECT_HASHES = [f"object-hash-{kind.replace('_', '-')}.json" for kind in _MESSAGES]


# --- JSON forms and hashes ---------------------------------------------------------------


@pytest.mark.parametrize("name", _OBJECT_HASHES)
def test_json_form_round_trip_and_object_hash(name: str) -> None:
    case = vectors.load(f"canonical-json/{name}")
    kind = case["expected_kind"]
    message = _MESSAGES[kind]()

    fill_message(case["input"], message)

    assert message_document(message, kind) == case["input"]
    assert object_hash(message_document(message, kind), kind) == case["sha256"]


# --- bounds --------------------------------------------------------------------------------


def _field(name: str) -> Any:
    message, _, field_name = name.partition(".")
    for module in (collective_pb2, registry_pb2):
        descriptor = module.DESCRIPTOR.message_types_by_name.get(message)
        if descriptor is not None:
            return descriptor.fields_by_name[field_name]
    raise AssertionError(f"{name} is not a field of the protos")


def _limit_verdict(name: str, value: dict[str, Any]) -> str:
    field = _field(name)
    if "items" in value:
        assert field.is_repeated
        ok = cc.items_ok(name, value["items"])
    elif "string" in value:
        ok = cc.string_ok(name, value["string"])
    elif "enum" in value:
        member = field.enum_type.values_by_name[value["enum"]]
        ok = cc.enum_ok(name, member.number)
    elif "integer" in value:
        bits = 32 if field.type == field.TYPE_UINT32 else 64
        ok = 0 <= value["integer"] < 2**bits
    else:
        raise AssertionError(f"unknown value descriptor {value}")
    return "valid" if ok else "invalid"


@vectors.parametrize_cases(
    LIMITS,
    parked_cases={
        "networkplan-firewall-above-limit": "NetworkPlan.firewall",
        "command-peer-secret-16-bytes": "Command.peer_secret",
        "command-peer-secret-absent": "Command.peer_secret",
        "command-peer-secret-17-bytes": "Command.peer_secret",
    },
)
def test_request_limits(case: dict[str, Any]) -> None:
    assert _limit_verdict(case["field"], case["value"]) == case["expected"]


# --- attempt commands --------------------------------------------------------------------------


@vectors.parametrize_cases(ACTIONS)
def test_agent_attempt_actions(case: dict[str, Any]) -> None:
    book = AttemptBook()
    invalid = PlanViolation("schema_version", cc.CollectiveReason.VERSION_MISMATCH)
    actions = []
    for event in case["events"]:
        attempt_id = event["attempt_id"]
        kind = event["event"]
        if kind == "prepare":
            valid = event["plan_valid"]

            def check(valid: bool = valid) -> PlanViolation | None:
                return None if valid else invalid

            action, _ = book.prepare(attempt_id, event["digest"], check)
        elif kind == "start":
            action = book.start(attempt_id)
        elif kind == "abort":
            action = book.abort(attempt_id)
        else:
            assert kind == "failure"
            action = book.failure(attempt_id)
        actions.append(str(action))

    assert actions == case["expected_actions"]


# --- AttemptPlan: the agent's static subset -----------------------------------------------------


@vectors.parametrize_cases(
    PLANS,
    key="agent_cases",
    parked_cases={
        "agent-secret-absent": "Command.peer_secret of a PrepareAttempt",
        "agent-secret-short": "Command.peer_secret of a PrepareAttempt",
        "agent-secret-all-zero": "Command.peer_secret of a PrepareAttempt",
        "agent-rank0-rendezvous-not-own-tcpstore": "rank 0 refuses a foreign rendezvous",
    },
)
def test_agent_attempt_plan_rules(case: dict[str, Any]) -> None:
    plan, agent = case["plan"], case["agent"]
    prefixes = tuple(p for p in map(cc.canonical_prefix, agent["allowed_prefixes"]) if p)
    view = AgentView(
        agent["node_id"],
        agent["plan_hash"],
        prefixes,
        tuple((a["attempt_id"], a["attempt_number"]) for a in agent["previous_attempts"]),
    )

    violation = agent_plan_violation(plan, view)

    expected = case["expected"]
    if expected["result"] == "invalid":
        assert violation is not None
        assert {"violation": violation.violation, "reason_code": str(violation.reason_code)} == {
            "violation": expected["violation"],
            "reason_code": expected["reason_code"],
        }
        return
    assert violation is None
    smoke = plan["smoke"]
    tensor_ops, final_seq = smoke_counts(
        SmokeParams(
            tuple(smoke["buffer_elements"]),
            smoke["warmup_iterations"],
            smoke["measured_iterations"],
            smoke["sequence_check_ops"],
            smoke["sequence_check_elements"],
        )
    )
    timeouts = plan["timeouts"]
    assert {
        "plan_digest": object_hash(plan, "attempt_plan"),
        "store_prefix": STORE_PREFIX.format(attempt_id=plan["attempt_id"]),
        "tensor_ops": tensor_ops,
        "final_seq": final_seq,
        "start_deadline_ms": timeouts["store_connect_ms"]
        + timeouts["process_group_init_ms"]
        + COMMAND_POLL_DEADLINE_MS
        + RPC_DEADLINE_MS,
    } == {k: v for k, v in expected.items() if k != "result"}


# --- NetworkProbe: the agent's checks of the coordinator's command ------------------------------


def _round_command(plans: dict[str, Any], members: list[str], receiver: str) -> dict[str, Any]:
    """The NetworkProbe the coordinator builds for ``receiver`` (docs/collectives.md 4)."""
    targets = []
    for member in members:
        if member == receiver:
            continue
        endpoints = {e["purpose"]: e for e in plans[member]["endpoints"]}
        targets += [
            {
                "node_id": member,
                "purpose": purpose,
                "ip": endpoints[purpose]["advertised"]["ip"],
                "port": endpoints[purpose]["port"],
            }
            for purpose in cc.PROBED_PURPOSES
            if purpose in endpoints
        ]
    return {
        "kind": "network_probe",
        "round_id": "00000000-0000-4000-8000-000000000000",
        "members": list(members),
        "targets": targets,
        "probe_timeout_ms": cc.PROBE_TIMEOUT_MS,
        "probe_window_ms": cc.PROBE_WINDOW_MS,
        "listen_ms": cc.PROBE_LISTEN_MS,
    }


@vectors.parametrize_cases(PREFLIGHT, key="eligibility_cases")
def test_probe_checks_of_round_eligibility(case: dict[str, Any]) -> None:
    plans = {p["node_id"]: p for p in case["plans"]}
    members = sorted(plans)
    got: dict[str, Any] = {"result": "eligible"}
    for node_id in members:
        probe = _round_command(plans, members, node_id)
        violation = probe_violation(OwnPlan.from_document(plans[node_id]), node_id, probe)
        if violation is not None:
            got = {"result": "ineligible", "node_id": node_id, "violation": violation}
            break

    assert got == case["expected"]


@dataclass
class _FakeService:
    plan_hash: str = ""
    probe_reports: list[collective_pb2.ReportNetworkProbeRequest] = field(default_factory=list)

    async def report_network_plan(
        self, request: collective_pb2.ReportNetworkPlanRequest
    ) -> collective_pb2.ReportNetworkPlanResponse:
        return collective_pb2.ReportNetworkPlanResponse(state="PROPOSED", plan_hash=self.plan_hash)

    async def report_network_probe(
        self, request: collective_pb2.ReportNetworkProbeRequest
    ) -> collective_pb2.ReportNetworkProbeResponse:
        self.probe_reports.append(request)
        return collective_pb2.ReportNetworkProbeResponse(
            outcome=collective_pb2.COLLECTIVE_REPORT_OUTCOME_RECORDED
        )

    async def report_attempt(
        self, request: collective_pb2.ReportAttemptRequest
    ) -> collective_pb2.ReportAttemptResponse:
        raise AssertionError("no attempt report in these vectors")


class _FixedPlan:
    def __init__(self, plan: collective_pb2.NetworkPlan) -> None:
        self.plan = plan

    async def detect(self) -> collective_pb2.NetworkPlan | None:
        return self.plan

    def registration_ended(self) -> None:
        pass


class _Listener:
    def __init__(self, opened: list[tuple[str, int]], ip: str, port: int) -> None:
        opened.append((ip, port))

    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


class _EchoStream:
    """A peer that answers every probe as the target it was asked for."""

    def __init__(self) -> None:
        self.reply = b""

    async def send(self, data: bytes) -> None:
        request = parse_probe_request(data)
        assert request is not None
        self.reply = probe_reply_line(request.round_id, request.to_node_id)

    async def read_line(self) -> bytes:
        return self.reply

    async def close(self) -> None:
        pass


def _probe_decision(index: int, probe: dict[str, Any]) -> Decision:
    message = collective_pb2.NetworkProbe()
    fill_message(probe, message)
    document = message_document(message, "network_probe")
    request_id = f"probe-{index}"
    command = CollectiveCommand(
        "network_probe", request_id, object_hash(document, "network_probe"), message, document
    )
    return Decision(CommandAction.START, request_id, payload="network_probe", collective=command)


def _window(responders: ProbeResponders) -> dict[str, Any] | None:
    window = responders.window
    if window is None:
        return None
    return {
        "round_id": window.round_id,
        "until_ms": window.until_ms,
        "listen": [list(address) for address in window.listen],
    }


@vectors.parametrize_cases(
    PROBES,
    parked_cases={
        "probe-secret-absent": "Command.peer_secret of a NetworkProbe",
        "probe-secret-long": "Command.peer_secret of a NetworkProbe",
    },
)
def test_agent_probe_actions(case: dict[str, Any]) -> None:
    own_plan = collective_pb2.NetworkPlan()
    fill_message(case["own_plan"], own_plan)
    node_id = own_plan.node_id

    async def main() -> list[dict[str, Any]]:
        clock = ManualClock()
        opened: list[tuple[str, int]] = []

        async def listen(ip: str, port: int, handler: Callable[..., Any]) -> _Listener:
            return _Listener(opened, ip, port)

        async def dial(ip: str, port: int) -> _EchoStream:
            return _EchoStream()

        service = _FakeService(OwnPlan.from_plan(own_plan).plan_hash)
        responders = ProbeResponders(
            node_id, monotonic=clock.monotonic, sleep=clock.sleep, listen=listen
        )
        handler = CollectiveHandler(
            service=service,
            node_id=node_id,
            boot_id=own_plan.boot_id,
            plan_source=_FixedPlan(own_plan),
            responders=responders,
            prober=Prober(monotonic=clock.monotonic, sleep=clock.sleep, dial=dial),
            launcher=_NoLauncher(),
            trainer_env={},
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        await handler.report_plan(force=True)
        got = []
        for index, event in enumerate(case["events"]):
            await clock.advance_to(event["at_ms"] / 1000)
            before, reports, listened = responders.window, len(service.probe_reports), len(opened)
            kind = event["event"]
            if kind == "probe":
                await handler.handle(_probe_decision(index, event["probe"]))
            elif kind == "attempt_command":
                decision = Decision(CommandAction.REFUSE, f"cmd-{index}", payload=event["command"])
                await handler.handle(decision)
            else:
                assert kind == "tick"
            outcome: dict[str, Any] = {}
            if kind == "probe":
                report = service.probe_reports[reports]
                if report.reason_code:
                    assert not report.results
                    assert len(opened) == listened  # a refusal never listens
                    violation = probe_violation(handler.own_plan, node_id, event["probe"])
                    outcome = {
                        "action": "refuse",
                        "reason_code": report.reason_code,
                        "violation": violation,
                    }
                else:
                    assert len(report.results) == len(event["probe"]["targets"])
                    assert opened[listened:] == [tuple(a) for a in responders.window.listen]  # type: ignore[union-attr]
                    outcome = {"action": "listen"}
            elif kind == "attempt_command" and before is not None:
                outcome = {"action": "close"}
            else:
                outcome = {"action": "none"}
            outcome["responders"] = _window(responders)
            got.append(outcome)
        await handler.release()
        return got

    assert asyncio.run(main()) == case["expected"]


class _NoLauncher:
    async def launch(self, spec: Any, env: Any) -> Any:
        raise AssertionError("no trainer in these vectors")


# --- NetworkPlan: the agent's address and prefix rules against the coordinator's verdicts --------

NETWORK_PLANS = "collectives/network-plans.json"
_NETWORK_ORDER = [
    rule["violation"]
    for rule in json.loads(
        (vectors.CONTRACTS_DIR / "registry" / "collectives.json").read_text(encoding="utf-8")
    )["network"]["violations"]
]


def _checked_addresses(plan: dict[str, Any]) -> list[str]:
    """Every address the address_format rule reads: advertised ones and tcpstore/gloo binds."""
    out = [e["advertised"]["ip"] for e in plan["endpoints"]]
    out += [e["bind"]["ip"] for e in plan["endpoints"] if e["purpose"] != "control"]
    return out


@vectors.parametrize_cases(NETWORK_PLANS)
def test_agent_address_rules_agree_with_network_plans(case: dict[str, Any]) -> None:
    # The agent's canonical_ip / canonical_prefix (what it advertises, binds and accepts) must
    # refuse exactly what the coordinator refuses as address_format / prefix_invalid (#9 item 6).
    plan, expected = case["plan"], case["expected"]
    violation = expected.get("violation")

    def checked_after(rule: str) -> bool:
        return violation is None or _NETWORK_ORDER.index(violation) > _NETWORK_ORDER.index(rule)

    prefixes = plan["allowed_prefixes"]
    prefixes_ok = (
        bool(prefixes)
        and len(set(prefixes)) == len(prefixes)
        and all(cc.canonical_prefix(p) is not None for p in prefixes)
    )
    if checked_after("prefix_invalid"):
        assert prefixes_ok
    if violation == "prefix_invalid":
        assert not prefixes_ok
    if checked_after("endpoint_duplicate"):
        addresses_ok = all(cc.canonical_ip(ip) is not None for ip in _checked_addresses(plan))
        control_bind = [e["bind"]["ip"] for e in plan["endpoints"] if e["purpose"] == "control"]
        if checked_after("address_format"):
            assert addresses_ok
        if violation == "address_format":
            assert not addresses_ok or control_bind != [""]
    if violation is None:
        message = collective_pb2.NetworkPlan()
        fill_message(plan, message)
        assert network_plan_hash(message) == expected["plan_hash"]
        own = OwnPlan.from_document(plan)
        endpoints = {e["purpose"]: e for e in plan["endpoints"]}
        assert own.gloo_bind_ip == endpoints["gloo"]["bind"]["ip"]
        tcpstore = endpoints["tcpstore"]
        assert own.tcpstore == (tcpstore["advertised"]["ip"], tcpstore["port"])


@vectors.parametrize_cases(PREFLIGHT)
def test_probe_members_refuses_exactly_the_invalid_rounds(case: dict[str, Any]) -> None:
    # The report verdicts of these cases are the coordinator's; the agent's part is the member
    # list its NetworkProbe check accepts (member-id-not-canonical: an uppercase node_id).
    members = case["members"]
    probe = {
        "kind": "network_probe",
        "round_id": "00000000-0000-4000-8000-000000000000",
        "members": members,
        "targets": [],
        "probe_timeout_ms": cc.PROBE_TIMEOUT_MS,
        "probe_window_ms": cc.PROBE_WINDOW_MS,
        "listen_ms": cc.PROBE_LISTEN_MS,
    }

    violation = probe_violation(None, members[0], probe)

    assert (violation == "probe_members") == (case["expected"]["result"] == "invalid_round")


# --- every case of every agent-side file is run ------------------------------------------------


@pytest.mark.parametrize(
    ("test", "relative", "key"),
    [
        pytest.param(test_request_limits, LIMITS, "cases", id="request-limits"),
        pytest.param(test_agent_attempt_actions, ACTIONS, "cases", id="agent-attempt-actions"),
        pytest.param(test_agent_probe_actions, PROBES, "cases", id="agent-probe-actions"),
        pytest.param(test_agent_attempt_plan_rules, PLANS, "agent_cases", id="attempt-plans"),
        pytest.param(
            test_probe_checks_of_round_eligibility,
            PREFLIGHT,
            "eligibility_cases",
            id="network-preflight-eligibility",
        ),
        pytest.param(
            test_probe_members_refuses_exactly_the_invalid_rounds,
            PREFLIGHT,
            "cases",
            id="network-preflight-members",
        ),
        pytest.param(
            test_agent_address_rules_agree_with_network_plans,
            NETWORK_PLANS,
            "cases",
            id="network-plans",
        ),
    ],
)
def test_runner_covers_every_case_of_its_vector_file(test: Any, relative: str, key: str) -> None:
    marks = [m for m in getattr(test, "pytestmark", []) if m.name == "parametrize"]
    assert len(marks) == 1
    ids = [str(p.id) for p in marks[0].args[1]]

    assert ids == [case["name"] for case in vectors.load(relative)[key]]


# Files (and keys) the worker does not replay, each with the reason.
COORDINATOR_ONLY = {
    ("collectives/attempt-scenarios.json", "scenarios"): (
        "the coordinator's attempt state machine; the agent's side is agent-attempt-actions"
    ),
    ("collectives/preflight-rounds.json", "scenarios"): "the coordinator's round scheduling",
    ("collectives/attempt-plans.json", "cases"): (
        "the coordinator's full AttemptPlan validation; the agent's subset is agent_cases"
    ),
    ("collectives/network-plans.json", "operator_prefix_cases"): (
        "the coordinator's own configuration (operator_prefixes)"
    ),
    ("collectives/request-limits.json", "message_cases"): (
        "bounds the coordinator checks on a received ReportAttemptRequest"
    ),
}
# Vector files of contracts v0.11.0 for behaviour that is parked as a whole (sprut-worker#15);
# each is listed as a skipped test below.
PARKED_FILES = {
    ("collectives/peer-auth.json", "secret_cases"): "Command.peer_secret",
    ("collectives/peer-auth.json", "responder_cases"): "probe protocol version 2, responder",
    ("collectives/peer-auth.json", "prober_cases"): "probe protocol version 2, prober",
    ("node-registry/heartbeat-intervals.json", "cases"): "the clamped heartbeat interval",
    ("node-registry/poll-pacing.json", "agent_cases"): "the agent's poll pacing",
}
# Replayed by the trainer (tests/trainer/test_vectors.py checks its own coverage).
TRAINER_FILES = {
    "collectives/tensor-schemas.json",
    "collectives/collective-checks.json",
    "collectives/latency-reports.json",
}


@pytest.mark.parametrize(
    ("relative", "key"),
    [
        pytest.param(*source, id="-".join(source), marks=vectors.parked(what))
        for source, what in PARKED_FILES.items()
    ],
)
def test_the_vector_file_is_replayed(relative: str, key: str) -> None:
    raise AssertionError(f"{relative} {key} has no runner")


def test_the_parked_vector_files_exist() -> None:
    for relative, key in PARKED_FILES:
        assert vectors.load(relative)[key], relative


def test_every_collectives_vector_file_is_replayed_or_coordinator_only() -> None:
    covered = {
        (LIMITS, "cases"),
        (ACTIONS, "cases"),
        (PROBES, "cases"),
        (PLANS, "agent_cases"),
        (PREFLIGHT, "eligibility_cases"),
        (PREFLIGHT, "cases"),
        (NETWORK_PLANS, "cases"),
    }
    for path in sorted((vectors.VECTORS_DIR / "collectives").glob("*.json")):
        relative = f"collectives/{path.name}"
        if relative in TRAINER_FILES:
            continue
        keys = {k for k, v in vectors.load(relative).items() if isinstance(v, list)}
        for key in keys:
            source = (relative, key)
            assert source in covered or source in COORDINATOR_ONLY or source in PARKED_FILES, (
                f"{relative} {key} is neither replayed nor coordinator-only"
            )


def test_every_collective_object_hash_vector_is_replayed() -> None:
    directory = vectors.VECTORS_DIR / "canonical-json"
    hashed = {p.name for p in directory.glob("object-hash-*.json")}
    kinds = {
        vectors.load(f"canonical-json/{name}").get("expected_kind", ""): name for name in hashed
    }
    collective = {name for kind, name in kinds.items() if hasattr(collective_pb2, _camel(kind))}

    assert collective <= set(_OBJECT_HASHES)


def _camel(kind: str) -> str:
    return "".join(part.title() for part in kind.split("_"))
