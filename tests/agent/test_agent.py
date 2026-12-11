"""The agent lifecycle on a fake registry and a fake clock (docs/node-registry.md 4-6)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import grpc
import pytest
from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp

from sprut.v1 import registry_pb2
from sprut_worker.agent.agent import (
    Agent,
    AgentClock,
    AgentOutcome,
    CheckResult,
    heartbeat_seconds,
    wire_code,
)
from sprut_worker.agent.commands import CommandLedger, VerifiedProfileTask, profile_task_digest
from sprut_worker.agent.contract import AgentCheck, RpcName
from sprut_worker.agent.rpc import CoordinatorUnreachable, RpcError
from tests.agent.test_commands import _vector_task

NODE_ID = "3f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"
BOOT_ID = "0f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"
MEASURED_AT = Timestamp(seconds=1_800_000_000)

REGISTERED = registry_pb2.RegisterNodeResponse(
    state="REGISTERED", heartbeat_interval_ms=5000, lease_ms=20000
)
READY = registry_pb2.ReportPreflightResponse(state="READY")
BEAT = registry_pb2.HeartbeatResponse(state="READY", heartbeat_interval_ms=5000, lease_ms=20000)
RECORDED = registry_pb2.ReportProfileResponse(outcome=registry_pb2.REPORT_OUTCOME_RECORDED)
DRAINED = registry_pb2.DrainNodeResponse(state="DRAINING")
LEFT = registry_pb2.LeaveNodeResponse(state="OFFLINE")

type Step = Message | Exception


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[tuple[str, float]] = []

    def monotonic(self) -> float:
        return self.now

    def since_boot_ms(self) -> int:
        return int(self.now * 1000)

    async def sleep(self, seconds: float) -> None:
        task = asyncio.current_task()
        self.sleeps.append(("" if task is None else task.get_name(), seconds))
        self.now += seconds
        await asyncio.sleep(0)

    def slept(self, loop: str) -> list[float]:
        """The waits of one agent task: heartbeat, poll or session."""
        return [s for name, s in self.sleeps if name == f"sprut-agent-{loop}"]

    def agent_clock(self) -> AgentClock:
        return AgentClock(
            monotonic=self.monotonic,
            sleep=self.sleep,
            jitter=lambda upper: upper,
            wall_time=lambda: MEASURED_AT,
            since_boot_ms=self.since_boot_ms,
        )


def rejected(rpc: RpcName, code: grpc.StatusCode, reason: str) -> RpcError:
    return RpcError(rpc, code, reason)


@dataclass
class FakeRegistry:
    """Scripted answers per RPC (the last one repeats).

    Polls block once their script is used up; that also requests the stop
    unless the test stops after a number of heartbeats instead.
    """

    stop: asyncio.Event
    register: list[Step] = field(default_factory=lambda: [REGISTERED])
    preflight: list[Step] = field(default_factory=lambda: [READY])
    heartbeat_steps: list[Step] = field(default_factory=lambda: [BEAT])
    polls: list[Step] = field(default_factory=list)
    report: list[Step] = field(default_factory=lambda: [RECORDED])
    drain: list[Step] = field(default_factory=lambda: [DRAINED])
    leave: list[Step] = field(default_factory=lambda: [LEFT])
    stop_after_heartbeats: int | None = None
    calls: list[tuple[str, Message]] = field(default_factory=list)

    def named(self, name: str) -> list[Any]:
        return [request for rpc, request in self.calls if rpc == name]

    def _answer(self, name: str, steps: list[Step], request: Message) -> Any:
        self.calls.append((name, request))
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Exception):
            raise step
        return step

    async def register_node(self, request: Any) -> Any:
        return self._answer("RegisterNode", self.register, request)

    async def report_preflight(self, request: Any) -> Any:
        return self._answer("ReportPreflight", self.preflight, request)

    async def heartbeat(self, request: Any) -> Any:
        answer = self._answer("Heartbeat", self.heartbeat_steps, request)
        if (
            self.stop_after_heartbeats is not None
            and len(self.named("Heartbeat")) >= self.stop_after_heartbeats
        ):
            self.stop.set()
        return answer

    async def poll_commands(self, request: Any) -> Any:
        self.calls.append(("PollCommands", request))
        if not self.polls:
            if self.stop_after_heartbeats is None:
                self.stop.set()
            await asyncio.Event().wait()
        step = self.polls.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def report_profile(self, request: Any) -> Any:
        return self._answer("ReportProfile", self.report, request)

    async def drain_node(self, request: Any) -> Any:
        return self._answer("DrainNode", self.drain, request)

    async def leave_node(self, request: Any) -> Any:
        return self._answer("LeaveNode", self.leave, request)


class AllPass:
    def __init__(self, checks: tuple[AgentCheck, ...] = tuple(AgentCheck)) -> None:
        self.checks = checks

    async def evaluate(
        self, capabilities: registry_pb2.NodeCapabilities
    ) -> Mapping[AgentCheck, CheckResult]:
        return {check: CheckResult(True, "ok") for check in reversed(self.checks)}


@dataclass
class Handler:
    """Returns an OK profile, raises, or blocks until cancelled."""

    behaviour: str = "ok"
    seen: list[VerifiedProfileTask] = field(default_factory=list)
    cancelled: bool = False

    async def run(self, command: VerifiedProfileTask) -> registry_pb2.TaskProfile:
        self.seen.append(command)
        if self.behaviour == "raise":
            raise RuntimeError("child crashed")
        if self.behaviour == "block":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return registry_pb2.TaskProfile(status=registry_pb2.PROFILE_STATUS_OK, node_id="spoofed")


def capabilities() -> registry_pb2.NodeCapabilities:
    caps = registry_pb2.NodeCapabilities(schema_version=1, node_id=NODE_ID, boot_id=BOOT_ID)
    caps.budget.max_microbatch = 64
    return caps


def run_agent(
    tmp_path: Path,
    configure: Callable[[FakeRegistry], None],
    handler: Handler | None = None,
    preflight: AllPass | None = None,
) -> tuple[AgentOutcome, FakeRegistry, FakeClock]:
    clock = FakeClock()

    async def main() -> tuple[AgentOutcome, FakeRegistry]:
        stop = asyncio.Event()
        registry = FakeRegistry(stop)
        configure(registry)
        agent = Agent(
            registry=registry,
            capabilities=capabilities(),
            ledger=CommandLedger(tmp_path / "commands.json", BOOT_ID),
            preflight=preflight or AllPass(),
            handler=handler or Handler(),
            owner_label="lab",
            clock=clock.agent_clock(),
        )
        outcome = await asyncio.wait_for(agent.run(stop), timeout=10)
        return outcome, registry

    outcome, registry = asyncio.run(main())
    return outcome, registry, clock


def names(registry: FakeRegistry) -> list[str]:
    """RPC names in order, consecutive repeats collapsed."""
    out: list[str] = []
    for name, _ in registry.calls:
        if not out or out[-1] != name:
            out.append(name)
    return out


def command(request_id: str = "p1", digest: str | None = None) -> registry_pb2.Command:
    task = _vector_task()
    return registry_pb2.Command(
        request_id=request_id,
        digest=profile_task_digest(task) if digest is None else digest,
        profile_task=task,
    )


def polled(*commands: registry_pb2.Command) -> registry_pb2.PollCommandsResponse:
    return registry_pb2.PollCommandsResponse(commands=commands)


# --- registration -------------------------------------------------------------------


def test_register_preflight_heartbeats_then_drain_and_leave_on_stop(tmp_path: Path) -> None:
    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(), polled()]
        r.stop_after_heartbeats = 3

    outcome, registry, clock = run_agent(tmp_path, configure)

    assert outcome == AgentOutcome(state="OFFLINE")
    assert outcome.clean
    assert names(registry)[:2] == ["RegisterNode", "ReportPreflight"]
    assert names(registry)[-2:] == ["DrainNode", "LeaveNode"]
    (register,) = registry.named("RegisterNode")
    assert register.capabilities == capabilities()
    assert register.owner_label == "lab"
    (preflight,) = registry.named("ReportPreflight")
    assert [c.check for c in preflight.checks] == ["cpu_gloo", "memory", "device", "peer_route"]
    assert (preflight.node_id, preflight.boot_id) == (NODE_ID, BOOT_ID)
    sequences = [h.sequence for h in registry.named("Heartbeat")]
    assert sequences == sorted(set(sequences))
    assert sequences[0] >= 1
    assert clock.slept("heartbeat")[0] == 5.0
    # Empty responses are polled again at once.
    assert len(registry.named("PollCommands")) == 3
    assert clock.slept("poll") == []


def test_preflight_sends_only_the_evaluated_agent_checks(tmp_path: Path) -> None:
    def configure(r: FakeRegistry) -> None:
        r.stop_after_heartbeats = 1

    preflight = AllPass((AgentCheck.PEER_ROUTE, AgentCheck.MEMORY))
    _, registry, _ = run_agent(tmp_path, configure, preflight=preflight)

    (request,) = registry.named("ReportPreflight")
    assert [c.check for c in request.checks] == ["memory", "peer_route"]


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        pytest.param(
            registry_pb2.RegisterNodeResponse(state="REJECTED", reason_code="VERSION_MISMATCH"),
            AgentOutcome("VERSION_MISMATCH", "REJECTED"),
            id="register-rejected",
        ),
        pytest.param(
            rejected(RpcName.REGISTER_NODE, grpc.StatusCode.PERMISSION_DENIED, "AUTH_REJECTED"),
            AgentOutcome("AUTH_REJECTED"),
            id="auth-rejected",
        ),
        pytest.param(
            rejected(
                RpcName.REGISTER_NODE, grpc.StatusCode.FAILED_PRECONDITION, "VERSION_MISMATCH"
            ),
            AgentOutcome("VERSION_MISMATCH"),
            id="schema-version-mismatch",
        ),
        pytest.param(
            CoordinatorUnreachable(RpcName.REGISTER_NODE),
            AgentOutcome("COORDINATOR_UNREACHABLE"),
            id="unreachable",
        ),
    ],
)
def test_final_register_answers_stop_without_heartbeats(
    tmp_path: Path, step: Step, expected: AgentOutcome
) -> None:
    def configure(r: FakeRegistry) -> None:
        r.register = [step]

    outcome, registry, _ = run_agent(tmp_path, configure)

    assert outcome == expected
    assert names(registry) == ["RegisterNode"]


def test_rejected_preflight_stops_with_its_reason_and_no_loop(tmp_path: Path) -> None:
    def configure(r: FakeRegistry) -> None:
        r.preflight = [
            registry_pb2.ReportPreflightResponse(state="REJECTED", reason_code="MEMORY_BUDGET")
        ]

    outcome, registry, _ = run_agent(tmp_path, configure)

    assert outcome == AgentOutcome("MEMORY_BUDGET", "REJECTED")
    assert names(registry) == ["RegisterNode", "ReportPreflight"]


def test_lost_lease_registers_again_in_the_same_boot(tmp_path: Path) -> None:
    lost = rejected(RpcName.HEARTBEAT, grpc.StatusCode.FAILED_PRECONDITION, "LEASE_EXPIRED")

    def configure(r: FakeRegistry) -> None:
        r.heartbeat_steps = [BEAT, lost, BEAT]
        r.stop_after_heartbeats = 4

    outcome, registry, _ = run_agent(tmp_path, configure)

    assert outcome.clean
    assert [n for n in names(registry) if n in ("RegisterNode", "ReportPreflight")] == [
        "RegisterNode",
        "ReportPreflight",
        "RegisterNode",
        "ReportPreflight",
    ]
    assert {r.capabilities.boot_id for r in registry.named("RegisterNode")} == {BOOT_ID}
    sequences = [h.sequence for h in registry.named("Heartbeat")]
    # The sequence restarts only with a new boot_id.
    assert sequences == sorted(set(sequences))


def test_failed_heartbeat_is_not_retried_and_does_not_end_the_registration(tmp_path: Path) -> None:
    down = rejected(RpcName.HEARTBEAT, grpc.StatusCode.UNAVAILABLE, "")

    def configure(r: FakeRegistry) -> None:
        r.heartbeat_steps = [down, down, BEAT]
        r.stop_after_heartbeats = 3

    outcome, registry, clock = run_agent(tmp_path, configure)

    assert outcome.clean
    assert len(registry.named("RegisterNode")) == 1
    assert clock.slept("heartbeat")[:2] == [5.0, 5.0]


def test_auth_rejected_heartbeat_stops_without_leave(tmp_path: Path) -> None:
    def configure(r: FakeRegistry) -> None:
        r.heartbeat_steps = [
            rejected(RpcName.HEARTBEAT, grpc.StatusCode.PERMISSION_DENIED, "AUTH_REJECTED")
        ]
        r.stop_after_heartbeats = 100  # the rejection, not a stop request, ends the run

    outcome, registry, _ = run_agent(tmp_path, configure)

    assert outcome.reason_code == "AUTH_REJECTED"
    assert "LeaveNode" not in names(registry)


# --- commands -----------------------------------------------------------------------


def test_command_runs_once_and_its_report_is_stamped(tmp_path: Path) -> None:
    handler = Handler()
    cmd = command()

    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(cmd), polled(cmd)]

    outcome, registry, clock = run_agent(tmp_path, configure, handler=handler)

    assert outcome.clean
    assert [c.request_id for c in handler.seen] == ["p1"]
    (report,) = registry.named("ReportProfile")
    profile = report.profile
    assert profile.status == registry_pb2.PROFILE_STATUS_OK
    assert (profile.node_id, profile.boot_id, profile.request_id) == (NODE_ID, BOOT_ID, "p1")
    assert profile.benchmark_config_hash == cmd.digest
    assert profile.schema_version == 1
    # The redelivery is ignored and the next poll waits like a retry (sprut-contracts#20).
    assert clock.slept("poll") == [1.0]


def test_payload_not_matching_its_digest_is_reported_rejected_and_never_run(tmp_path: Path) -> None:
    handler = Handler()
    cmd = command(digest="1" * 64)

    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(cmd), polled(cmd)]

    _, registry, _ = run_agent(tmp_path, configure, handler=handler)

    assert handler.seen == []
    (report,) = registry.named("ReportProfile")
    assert report.profile.status == registry_pb2.PROFILE_STATUS_REJECTED
    assert report.profile.reason_code == "INTEGRITY_MISMATCH"
    assert report.profile.benchmark_config_hash == "1" * 64
    assert report.profile.measured_at == MEASURED_AT


def test_crashed_handler_is_reported_failed(tmp_path: Path) -> None:
    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(command())]

    _, registry, _ = run_agent(tmp_path, configure, handler=Handler("raise"))

    (report,) = registry.named("ReportProfile")
    assert report.profile.status == registry_pb2.PROFILE_STATUS_FAILED
    assert report.profile.reason_code == "BENCHMARK_FAILED"


def test_undelivered_report_is_sent_again_on_redelivery(tmp_path: Path) -> None:
    handler = Handler()
    cmd = command()

    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(cmd), polled(cmd)]
        r.report = [CoordinatorUnreachable(RpcName.REPORT_PROFILE), RECORDED]

    _, registry, _ = run_agent(tmp_path, configure, handler=handler)

    assert len(handler.seen) == 1
    first, second = registry.named("ReportProfile")
    assert first == second


def test_stop_cancels_the_running_command_then_drains_and_leaves(tmp_path: Path) -> None:
    handler = Handler("block")

    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(command())]
        r.stop_after_heartbeats = 3

    outcome, registry, _ = run_agent(tmp_path, configure, handler=handler)

    assert handler.cancelled
    assert outcome == AgentOutcome(state="OFFLINE")
    assert names(registry)[-2:] == ["DrainNode", "LeaveNode"]
    assert registry.named("ReportProfile") == []


def test_poll_error_waits_with_backoff_and_polls_again(tmp_path: Path) -> None:
    down = rejected(RpcName.POLL_COMMANDS, grpc.StatusCode.UNAVAILABLE, "")

    def configure(r: FakeRegistry) -> None:
        r.polls = [down, down, down, down]

    _, registry, clock = run_agent(tmp_path, configure)

    assert len(registry.named("PollCommands")) == 5
    assert clock.slept("poll") == [1.0, 2.0, 4.0, 4.0]


def test_poll_response_above_its_bounds_runs_nothing(tmp_path: Path) -> None:
    handler = Handler()

    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1"), command("p2"))]

    _, registry, _ = run_agent(tmp_path, configure, handler=handler)

    assert handler.seen == []
    assert registry.named("ReportProfile") == []


def test_unreadable_ledger_stops_before_any_call(tmp_path: Path) -> None:
    (tmp_path / "commands.json").write_text("{", encoding="utf-8")

    outcome, registry, _ = run_agent(tmp_path, lambda r: None)

    assert outcome.error
    assert registry.calls == []


# --- #4 CR-1, CR-9, SEC-1 -------------------------------------------------------------------------


def test_a_draining_record_of_an_earlier_process_is_left_and_registered_again(
    tmp_path: Path,
) -> None:
    # RegisterNode of a record an earlier agent process left DRAINING keeps it DRAINING: it
    # would never get work. The agent leaves it and registers again (OFFLINE -> REGISTERED).
    def configure(r: FakeRegistry) -> None:
        r.preflight = [registry_pb2.ReportPreflightResponse(state="DRAINING"), READY]
        r.stop_after_heartbeats = 1

    outcome, registry, clock = run_agent(tmp_path, configure)

    assert outcome.clean
    assert names(registry)[:6] == [
        "RegisterNode",
        "ReportPreflight",
        "LeaveNode",
        "RegisterNode",
        "ReportPreflight",
        "Heartbeat",
    ]
    assert clock.slept("session")  # a backoff before registering again


def test_coordinator_codes_outside_the_wire_pattern_are_never_kept() -> None:
    assert wire_code("LEASE_EXPIRED") == "LEASE_EXPIRED"
    assert wire_code("") == ""
    assert wire_code('X"}\n{"forged":"line') == ""
    assert wire_code("ready") == ""
    assert wire_code("A" * 64) == ""


def test_a_rejection_with_a_forged_reason_code_is_kept_empty(tmp_path: Path) -> None:
    def configure(r: FakeRegistry) -> None:
        r.register = [registry_pb2.RegisterNodeResponse(state="REJECTED", reason_code="bad\ncode")]

    outcome, _, _ = run_agent(tmp_path, configure)

    assert (outcome.state, outcome.reason_code) == ("REJECTED", "")


@pytest.mark.parametrize(
    ("interval_ms", "seconds"),
    [(0, 5.0), (1, 1.0), (5000, 5.0), (10_000, 10.0), (3_600_000, 10.0)],
)
def test_the_heartbeat_interval_stays_within_the_agent_bounds(
    interval_ms: int, seconds: float
) -> None:
    assert heartbeat_seconds(interval_ms) == seconds


def test_a_conflicting_command_is_logged_as_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The same request_id with another digest: CONFLICT, never run (#4 CR-9).
    first, other = command("p1"), command("p1", digest="1" * 64)

    def configure(r: FakeRegistry) -> None:
        r.polls = [polled(first), polled(other)]

    with caplog.at_level(logging.INFO, logger="sprut_worker.agent"):
        run_agent(tmp_path, configure)

    levels = [r.levelno for r in caplog.records if r.getMessage() == "command"]
    assert levels == [logging.INFO, logging.WARNING]
