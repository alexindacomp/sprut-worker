"""The agent's S2 commands end to end on fakes: reports, dedup, launch, abort (docs 4, 7.1, 9).

The rig and its fakes are in tests/agent/collective_rig.py.
"""

from __future__ import annotations

import asyncio
import dataclasses
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import grpc
import pytest
from google.protobuf.message import Message

from sprut.v1 import collective_pb2, registry_pb2
from sprut_worker.agent.agent import Agent
from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.agent.collective_contract import CollectiveRpc, message_violation
from sprut_worker.agent.collectives import CollectiveHandler, smoke_message
from sprut_worker.agent.commands import CommandLedger
from sprut_worker.agent.network import Prober, ProbeResponders
from sprut_worker.agent.rpc import CoordinatorUnreachable, RpcError
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.protocol import (
    CollectiveLatency,
    SmokeResult,
    WireCounter,
    WireSource,
    completed,
    failed,
    joined,
)
from tests.agent.collective_rig import (
    ATTEMPT,
    BOOT,
    ME,
    OWN,
    PEER,
    FakeLauncher,
    FakeService,
    FixedPlan,
    Rig,
    abort,
    attempt_plan,
    command,
    passing_smoke,
    plan_digest,
    prepare,
    probe_document,
    run_rig,
    start,
)
from tests.agent.manual_clock import ManualClock, settle
from tests.agent.test_agent import AllPass, FakeClock, FakeRegistry, Handler, polled


def test_prepare_start_joined_failed_reports_in_order(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        assert await rig.deliver(prepare())
        assert rig.handler.attempt_id == ATTEMPT
        assert await rig.deliver(start())
        trainer = rig.launcher.trainers[0]
        trainer.send(joined())
        await settle()
        trainer.send(failed(ReasonCode.PEER_UNREACHABLE, 9, "reset"))
        await settle()
        await rig.clock.advance(1.0)

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [
        ("prep-1", "PREPARED", ""),
        ("start-1", "STARTED", ""),
        ("start-1", "FAILED", "PEER_UNREACHABLE"),
    ]
    prepared = rig.service.calls[1]
    assert isinstance(prepared, collective_pb2.ReportAttemptRequest)
    assert prepared.plan_digest == object_hash(attempt_plan(), "attempt_plan")
    spec, env = rig.launcher.launched[0]
    assert (spec.rank, spec.tcpstore_bind_ip, spec.gloo_interface) == (1, "", "enp3s0")
    assert {k: env[k] for k in ("RANK", "WORLD_SIZE", "GLOO_SOCKET_IFNAME", "MASTER_ADDR")} == {
        "RANK": "1",
        "WORLD_SIZE": "2",
        "GLOO_SOCKET_IFNAME": "enp3s0",
        "MASTER_ADDR": "192.168.1.12",
    }
    assert env["PATH"] == "/usr/bin"
    assert rig.handler.attempt_id == ""


def test_retry_is_a_new_attempt_after_the_failed_one(tmp_path: Path) -> None:
    second = "a1000000-0000-4000-8000-000000000002"

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), failed(ReasonCode.COLLECTIVE_TIMEOUT, 3))
        await settle()
        assert await rig.deliver(abort())
        assert await rig.deliver(prepare("prep-2", attempt_id=second, number=2))
        digest = object_hash(attempt_plan(second, 2), "attempt_plan")
        assert await rig.deliver(start("start-2", second, digest))

    rig = run_rig(tmp_path, script)

    assert [(r, s) for r, s, _ in rig.service.attempts()] == [
        ("prep-1", "PREPARED"),
        ("start-1", "STARTED"),
        ("start-1", "FAILED"),
        ("abort-1", "ABORTED"),
        ("prep-2", "PREPARED"),
    ]
    assert len(rig.launcher.trainers) == 2  # a new trainer (process group) for the retry


def test_abort_of_a_running_attempt_kills_it_and_reports_only_aborted(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined())
        await settle()
        assert await rig.deliver(abort())

    rig = run_rig(tmp_path, script)

    assert [s for _, s, _ in rig.service.attempts()] == ["PREPARED", "STARTED", "ABORTED"]
    assert [s for s, _ in rig.launcher.trainers[0].signals] == [signal.SIGTERM]


def test_start_of_an_unknown_attempt_fails_stale_and_a_second_attempt_conflicts(
    tmp_path: Path,
) -> None:
    async def script(rig: Rig) -> None:
        await rig.deliver(start("start-x", "a1000000-0000-4000-8000-00000000000f"))
        await rig.deliver(prepare())
        await rig.deliver(prepare("prep-2", attempt_id="a1000000-0000-4000-8000-000000000002"))

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [
        ("start-x", "FAILED", "STALE_ATTEMPT"),
        ("prep-1", "PREPARED", ""),
        ("prep-2", "REJECTED", "PLAN_CONFLICT"),
    ]
    assert rig.launcher.launched == []


def test_invalid_plans_are_rejected_with_the_rule(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        plan = attempt_plan()
        plan["members"][0]["network_plan_hash"] = "f" * 64
        await rig.deliver(command("prep-1", "prepare_attempt", plan))
        plan = attempt_plan("a1000000-0000-4000-8000-000000000002", 2)
        plan["rendezvous_ip"] = "10.0.0.1"
        await rig.deliver(command("prep-2", "prepare_attempt", plan))

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [
        ("prep-1", "REJECTED", "PLAN_CONFLICT"),
        ("prep-2", "REJECTED", "ATTEMPT_PLAN_INVALID"),
    ]
    details = [
        c.detail for c in rig.service.calls if isinstance(c, collective_pb2.ReportAttemptRequest)
    ]
    assert details == ["network_plan_mismatch", "rendezvous_not_allowed"]


def test_a_payload_that_does_not_match_its_digest_is_never_run(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        await rig.deliver(command("prep-1", "prepare_attempt", attempt_plan(), digest="0" * 64))
        assert not await rig.deliver(start())
        await rig.deliver(prepare("prep-2"))  # an attempt_id refused once is never prepared

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [
        ("prep-1", "REJECTED", "INTEGRITY_MISMATCH"),
        ("prep-2", "REJECTED", "PLAN_CONFLICT"),
    ]


def test_an_undelivered_report_is_sent_again_on_redelivery(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        assert await rig.deliver(prepare())
        assert await rig.deliver(prepare())  # the same request_id again
        assert not await rig.deliver(prepare())  # delivered: nothing more to send

    rig = run_rig(tmp_path, script, unreachable=1)

    assert rig.service.attempts() == [("prep-1", "PREPARED", ""), ("prep-1", "PREPARED", "")]


def test_a_redelivered_attempt_of_an_earlier_agent_process_is_failed(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        # The ledger of this boot knows the request_id; this process never saw the attempt.
        rig.ledger.decide("start-1", start().digest, None)
        assert await rig.deliver(start())

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [("start-1", "FAILED", "TRAINER_FAILED")]
    assert rig.launcher.launched == []


@pytest.mark.parametrize(
    ("probe", "digest", "reason"),
    [
        (probe_document([ME, PEER], probe_timeout_ms=1000), "", "NETWORK_PROBE_INVALID"),
        (probe_document([ME, PEER], ip="10.1.1.1"), "", "NETWORK_PROBE_INVALID"),
        (probe_document([ME, PEER]), "0" * 64, "INTEGRITY_MISMATCH"),
    ],
)
def test_a_refused_probe_reports_its_reason_without_results_or_listening(
    tmp_path: Path, probe: dict[str, Any], digest: str, reason: str
) -> None:
    async def script(rig: Rig) -> None:
        assert await rig.deliver(command("probe-1", "network_probe", probe, digest))
        assert rig.responders.window is None

    rig = run_rig(tmp_path, script)

    reports = [
        c for c in rig.service.calls if isinstance(c, collective_pb2.ReportNetworkProbeRequest)
    ]
    assert [(r.request_id, r.reason_code, len(r.results)) for r in reports] == [
        ("probe-1", reason, 0)
    ]


def test_a_smoke_without_a_wire_counter_is_within_bounds() -> None:
    message = smoke_message(passing_smoke())

    assert not message.latencies[0].HasField("wire")
    assert message_violation(message) is None


def test_smoke_json_converts_to_the_report_message() -> None:
    wire = WireCounter(WireSource.INTERFACE_STATISTICS, "eth0", 10, 20)
    smoke = SmokeResult(
        (CollectiveLatency(1, 4, 10, (5, 6), 5, 6, 30, wire),), 1, 3, 8, 8, 1, 2, 0, 0
    )

    message = smoke_message(smoke)

    assert (
        message.latencies[0].wire.source == collective_pb2.WIRE_COUNTER_SOURCE_INTERFACE_STATISTICS
    )
    assert list(message.latencies[0].samples_us) == [5, 6]
    assert (message.final_seq, message.rss_bytes_after) == (3, 2)


# --- in the agent loop -------------------------------------------------------------------------


def test_agent_reports_the_plan_and_routes_attempt_commands(tmp_path: Path) -> None:
    clock = FakeClock()

    async def main() -> tuple[FakeRegistry, FakeService]:
        stop = asyncio.Event()
        registry = FakeRegistry(stop)
        registry.polls = [polled(prepare())]
        service = FakeService()
        manual = ManualClock()
        handler = CollectiveHandler(
            service=service,
            node_id=ME,
            boot_id=BOOT,
            plan_source=FixedPlan(),
            responders=ProbeResponders(ME, monotonic=manual.monotonic, sleep=manual.sleep),
            prober=Prober(monotonic=manual.monotonic, sleep=manual.sleep),
            launcher=FakeLauncher(manual),
            trainer_env={},
            monotonic=manual.monotonic,
            sleep=manual.sleep,
        )
        caps = registry_pb2.NodeCapabilities(schema_version=1, node_id=ME, boot_id=BOOT)
        agent = Agent(
            registry=registry,
            capabilities=caps,
            ledger=CommandLedger(tmp_path / "commands.json", BOOT),
            preflight=AllPass(),
            handler=Handler(),
            clock=clock.agent_clock(),
            collectives=handler,
        )
        await asyncio.wait_for(agent.run(stop), 10)
        return registry, service

    registry, service = asyncio.run(main())

    reported = [c for c in service.calls if isinstance(c, collective_pb2.ReportNetworkPlanRequest)]
    assert [r.plan for r in reported] == [OWN]
    assert service.attempts() == [("prep-1", "PREPARED", "")]
    assert registry.named("LeaveNode")


# --- the reports of one attempt stay in order (CR-1) ---------------------------------------------

STARTED = collective_pb2.ATTEMPT_REPORT_STATUS_STARTED
COMPLETED = collective_pb2.ATTEMPT_REPORT_STATUS_COMPLETED


@dataclass
class OrderedService(FakeService):
    """ReportAttempt is unreachable for the statuses in ``down``; ``gate`` holds STARTED."""

    down: set[int] = field(default_factory=set)
    gate: asyncio.Event | None = None
    delivered: list[str] = field(default_factory=list)

    async def report_attempt(self, request: Any) -> Any:
        self.calls.append(request)
        if request.status == STARTED and self.gate is not None:
            await self.gate.wait()
        if request.status in self.down:
            raise CoordinatorUnreachable(CollectiveRpc.REPORT_ATTEMPT)
        self.delivered.append(collective_pb2.AttemptReportStatus.Name(request.status)[22:])
        return collective_pb2.ReportAttemptResponse(
            outcome=collective_pb2.COLLECTIVE_REPORT_OUTCOME_RECORDED
        )


def _sent(service: FakeService) -> list[int]:
    """The status of every ReportAttempt call after PREPARED, delivered or not."""
    calls = [c for c in service.calls if isinstance(c, collective_pb2.ReportAttemptRequest)]
    return [c.status for c in calls[1:]]


def _statuses(requests: tuple[Message, ...]) -> list[tuple[str, str]]:
    out = []
    for r in requests:
        assert isinstance(r, collective_pb2.ReportAttemptRequest)
        out.append((collective_pb2.AttemptReportStatus.Name(r.status)[22:], r.reason_code))
    return out


@pytest.mark.parametrize("final", ["COMPLETED", "FAILED"])
def test_a_final_report_waits_for_an_undelivered_started(tmp_path: Path, final: str) -> None:
    service = OrderedService(down={STARTED})
    seen: dict[str, Any] = {}

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        trainer = rig.launcher.trainers[0]
        trainer.send(joined())
        await settle()
        if final == "COMPLETED":
            trainer.send(completed(passing_smoke()))
        else:
            trainer.send(failed(ReasonCode.PEER_UNREACHABLE, 9, "reset"))
        await settle()
        # STARTED was tried again before the final report and failed again: nothing overtook it.
        seen["tried"] = _sent(service)
        seen["queued"] = _statuses(rig.handler.undelivered("start-1"))
        service.down.clear()
        assert await rig.deliver(start())  # the redelivery sends both, in order
        seen["after"] = _statuses(rig.handler.undelivered("start-1"))

    rig = run_rig(tmp_path, script, service=service)

    reason = "" if final == "COMPLETED" else "PEER_UNREACHABLE"
    assert seen["tried"] == [STARTED, STARTED]
    assert seen["queued"] == [("STARTED", ""), (final, reason)]
    assert service.delivered == ["PREPARED", "STARTED", final]
    assert seen["after"] == []
    assert rig.service.calls[-1].reason_code == reason  # type: ignore[attr-defined]


def test_a_final_report_is_not_sent_while_started_is_in_flight(tmp_path: Path) -> None:
    gate = asyncio.Event()
    service = OrderedService(gate=gate)

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        trainer = rig.launcher.trainers[0]
        trainer.send(joined())
        await settle()
        trainer.send(completed(passing_smoke()))
        await settle()
        assert service.delivered == ["PREPARED"]
        assert _sent(service) == [STARTED]  # COMPLETED not called yet
        gate.set()
        await settle()

    rig = run_rig(tmp_path, script, service=service)

    assert service.delivered == ["PREPARED", "STARTED", "COMPLETED"]
    assert rig.handler.undelivered("start-1") == ()


def test_a_rejected_started_does_not_hold_back_the_failure(tmp_path: Path) -> None:
    class RejectStarted(OrderedService):
        async def report_attempt(self, request: Any) -> Any:
            if request.status == STARTED:
                self.calls.append(request)
                raise RpcError(CollectiveRpc.REPORT_ATTEMPT, grpc.StatusCode.INVALID_ARGUMENT, "")
            return await super().report_attempt(request)

    service = RejectStarted()

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        trainer = rig.launcher.trainers[0]
        trainer.send(joined(), failed(ReasonCode.COLLECTIVE_TIMEOUT, 4))
        await settle()

    rig = run_rig(tmp_path, script, service=service)

    assert service.delivered == ["PREPARED", "FAILED"]
    assert rig.handler.undelivered("start-1") == ()


# --- sprut-contracts 0.10.1: digests, delivery, redelivery (#9, #8 CR-2) -------------------------


def _reports(service: FakeService) -> list[tuple[str, str, str]]:
    """(request_id, status, plan_digest) of every ReportAttempt call."""
    return [
        (c.request_id, collective_pb2.AttemptReportStatus.Name(c.status)[22:], c.plan_digest)
        for c in service.calls
        if isinstance(c, collective_pb2.ReportAttemptRequest)
    ]


def test_every_report_carries_the_plan_digest_the_agent_received(tmp_path: Path) -> None:
    unknown = "a1000000-0000-4000-8000-00000000000f"
    never = "a1000000-0000-4000-8000-00000000000e"

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), completed(passing_smoke()))
        await settle()
        await rig.deliver(start("start-x", unknown))  # FAILED STALE_ATTEMPT
        await rig.deliver(abort("abort-x", unknown))  # the StartAttempt's digest
        await rig.deliver(abort("abort-y", never))  # no PrepareAttempt or StartAttempt: empty

    rig = run_rig(tmp_path, script)

    digest = object_hash(attempt_plan(), "attempt_plan")
    unknown_digest = object_hash(attempt_plan(unknown), "attempt_plan")
    assert _reports(rig.service) == [
        ("prep-1", "PREPARED", digest),
        ("start-1", "STARTED", digest),
        ("start-1", "COMPLETED", digest),
        ("start-x", "FAILED", unknown_digest),
        ("abort-x", "ABORTED", unknown_digest),
        ("abort-y", "ABORTED", ""),
    ]


def test_rejections_and_integrity_failures_carry_the_received_digest(tmp_path: Path) -> None:
    second = "a1000000-0000-4000-8000-000000000002"

    async def script(rig: Rig) -> None:
        await rig.deliver(command("prep-1", "prepare_attempt", attempt_plan(), digest="0" * 64))
        await rig.deliver(abort("abort-1"))  # refused PrepareAttempt: its digest, never empty
        await rig.deliver(prepare("prep-2", attempt_id=second, number=2))
        await rig.deliver(start("start-2", second, digest="1" * 64))  # not the prepared plan

    rig = run_rig(tmp_path, script)

    second_digest = object_hash(attempt_plan(second, 2), "attempt_plan")
    assert _reports(rig.service) == [
        ("prep-1", "REJECTED", "0" * 64),
        ("abort-1", "ABORTED", "0" * 64),
        ("prep-2", "PREPARED", second_digest),
        ("start-2", "FAILED", "1" * 64),
    ]


def test_an_undelivered_final_report_is_retried_without_a_redelivery(tmp_path: Path) -> None:
    # StartAttempt is redelivered only until STARTED is recorded (docs 7.2), so COMPLETED is
    # retried with backoff by the agent itself (#8 CR-2).
    service = OrderedService(down={COMPLETED})

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), completed(passing_smoke()))
        await settle()
        assert service.delivered == ["PREPARED", "STARTED"]
        await rig.clock.advance(1.0)
        await settle()
        assert _sent(service).count(COMPLETED) == 2  # tried again after the first backoff
        service.down.clear()
        await rig.clock.advance(2.0)
        await settle()

    rig = run_rig(tmp_path, script, service=service)

    assert service.delivered == ["PREPARED", "STARTED", "COMPLETED"]
    assert rig.handler.undelivered("start-1") == ()


def test_an_abort_ends_the_retries_of_the_final_report(tmp_path: Path) -> None:
    service = OrderedService(down={COMPLETED})

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), completed(passing_smoke()))
        await settle()
        assert await rig.deliver(abort())
        await rig.clock.advance(60.0)
        await settle()

    rig = run_rig(tmp_path, script, service=service)

    assert service.delivered == ["PREPARED", "STARTED", "ABORTED"]
    assert _sent(service).count(COMPLETED) == 1
    assert rig.handler.undelivered("start-1") == ()


def test_a_redelivered_start_is_a_repeat_without_a_new_trainer(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined())
        await settle()
        assert not await rig.deliver(start())  # delivered again until STARTED was recorded
        assert not await rig.deliver(prepare())

    rig = run_rig(tmp_path, script)

    assert len(rig.launcher.launched) == 1
    assert [s for _, s, _ in rig.service.attempts()] == ["PREPARED", "STARTED"]


# --- QA of #9: digest and request_id of every status, smoke, abort, redelivery, retries ----------

ABORTED = collective_pb2.ATTEMPT_REPORT_STATUS_ABORTED
SECOND = "a1000000-0000-4000-8000-000000000002"
# plan_json's watchdog_kill_ms is 5000: SIGKILL follows SIGTERM after half of it.
HALF_WATCHDOG_S = 2.5


async def _redelivered(rig: Rig, cmd: registry_pb2.Command) -> bool:
    """Delivers ``cmd`` as the redelivery of a command an earlier agent process received."""
    rig.ledger.decide(cmd.request_id, cmd.digest, None)  # recorded on this boot's ledger
    return await rig.deliver(cmd)


async def _rejected_invalid(rig: Rig) -> registry_pb2.Command:
    plan = attempt_plan()
    plan["rendezvous_ip"] = "10.0.0.1"
    cmd = command("prep-1", "prepare_attempt", plan)
    await rig.deliver(cmd)
    return cmd


async def _rejected_conflict(rig: Rig) -> registry_pb2.Command:
    await rig.deliver(prepare())
    cmd = prepare("prep-2", attempt_id=SECOND, number=2)
    await rig.deliver(cmd)
    return cmd


async def _failed_redelivered_prepare(rig: Rig) -> registry_pb2.Command:
    cmd = prepare()
    assert await _redelivered(rig, cmd)
    return cmd


async def _failed_redelivered_start(rig: Rig) -> registry_pb2.Command:
    cmd = start()
    assert await _redelivered(rig, cmd)
    return cmd


async def _aborted_never_received(rig: Rig) -> registry_pb2.Command:
    cmd = abort()
    assert await _redelivered(rig, cmd)
    return cmd


async def _failed_integrity_of_start(rig: Rig) -> registry_pb2.Command:
    await rig.deliver(prepare())
    cmd = start()
    cmd.digest = "0" * 64  # the payload does not match its Command.digest
    await rig.deliver(cmd)
    return cmd


async def _failed_launch(rig: Rig) -> registry_pb2.Command:
    async def no_fork(spec: Any, env: Any) -> Any:
        raise OSError("fork failed")

    rig.launcher.launch = no_fork  # type: ignore[method-assign]
    await rig.deliver(prepare())
    cmd = start()
    await rig.deliver(cmd)
    return cmd


async def _failed_by_the_trainer(rig: Rig) -> registry_pb2.Command:
    await rig.deliver(prepare())
    cmd = start()
    await rig.deliver(cmd)
    rig.launcher.trainers[0].send(joined(), failed(ReasonCode.PEER_UNREACHABLE, 9, "reset"))
    await settle()
    return cmd


async def _aborted_running(rig: Rig) -> registry_pb2.Command:
    await rig.deliver(prepare())
    await rig.deliver(start())
    rig.launcher.trainers[0].send(joined())
    await settle()
    cmd = abort()
    await rig.deliver(cmd)
    return cmd


@pytest.mark.parametrize(
    ("scenario", "status", "reason", "digest"),
    [
        pytest.param(
            _rejected_invalid, "REJECTED", "ATTEMPT_PLAN_INVALID", "command", id="rejected-invalid"
        ),
        pytest.param(
            _rejected_conflict, "REJECTED", "PLAN_CONFLICT", "command", id="rejected-conflict"
        ),
        pytest.param(
            _failed_redelivered_prepare,
            "FAILED",
            "TRAINER_FAILED",
            "command",
            id="failed-prepare-of-an-earlier-agent-process",
        ),
        pytest.param(
            _failed_redelivered_start,
            "FAILED",
            "TRAINER_FAILED",
            "plan",
            id="failed-start-of-an-earlier-agent-process",
        ),
        pytest.param(
            _failed_integrity_of_start,
            "FAILED",
            "INTEGRITY_MISMATCH",
            "plan",
            id="failed-start-integrity",
        ),
        pytest.param(_failed_launch, "FAILED", "TRAINER_FAILED", "plan", id="failed-launch"),
        pytest.param(
            _failed_by_the_trainer, "FAILED", "PEER_UNREACHABLE", "plan", id="failed-by-trainer"
        ),
        pytest.param(_aborted_running, "ABORTED", "", "plan", id="aborted-running"),
        pytest.param(
            _aborted_never_received, "ABORTED", "", "", id="aborted-never-received-empty-digest"
        ),
    ],
)
def test_the_last_report_answers_its_command_with_the_received_digest(
    tmp_path: Path, scenario: Any, status: str, reason: str, digest: str
) -> None:
    # #9 items 2 and 3 (docs/collectives.md 7.1, 7.2): the request_id of the command answered
    # and the digest the agent received (the PrepareAttempt Command.digest, the StartAttempt
    # plan_digest); empty only for an attempt never received.
    answered: list[registry_pb2.Command] = []

    async def script(rig: Rig) -> None:
        answered.append(await scenario(rig))

    rig = run_rig(tmp_path, script)

    (cmd,) = answered
    expected_digest = {
        "command": cmd.digest,
        "plan": plan_digest(),  # the StartAttempt plan_digest
        "": "",
    }[digest]
    last = rig.service.attempt_calls()[-1]
    assert rig.service.attempts()[-1] == (cmd.request_id, status, reason)
    assert last.plan_digest == expected_digest
    assert (last.node_id, last.boot_id) == (ME, BOOT)
    assert len(rig.launcher.trainers) <= 1


@pytest.mark.parametrize(
    ("smoke", "detail"),
    [
        pytest.param(passing_smoke(sum_mismatches=1), "smoke result: sum_mismatch", id="sum"),
        pytest.param(
            dataclasses.replace(
                passing_smoke(), tensor_ops=passing_smoke().tensor_ops + 1, buffer_bytes_after=2048
            ),
            "smoke result: tensor_ops,buffer_growth",
            id="ops-and-buffer-growth",
        ),
    ],
)
def test_a_smoke_that_did_not_pass_is_failed_trainer_failed_and_never_completed(
    tmp_path: Path, smoke: SmokeResult, detail: str
) -> None:
    # #9 item 4: COMPLETED with ``smoke`` only when smoke_result_verdict passes; otherwise
    # FAILED TRAINER_FAILED with the violations in ``detail`` (no smoke in the report).
    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), completed(smoke))
        await settle()
        await rig.clock.advance(60.0)  # no late COMPLETED either

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [
        ("prep-1", "PREPARED", ""),
        ("start-1", "STARTED", ""),
        ("start-1", "FAILED", "TRAINER_FAILED"),
    ]
    last = rig.service.attempt_calls()[-1]
    assert last.detail == detail
    assert not last.HasField("smoke")
    assert last.plan_digest == object_hash(attempt_plan(), "attempt_plan")


@dataclass
class AbortWitness(FakeService):
    """Records the trainer's exit code at the moment ABORTED is sent (None: still running)."""

    launcher: FakeLauncher | None = None
    at_aborted: list[int | None] = field(default_factory=list)

    async def report_attempt(self, request: Any) -> Any:
        if request.status == ABORTED and self.launcher is not None:
            self.at_aborted.append(self.launcher.trainers[0].returncode)
        return await super().report_attempt(request)


@pytest.mark.parametrize("failed_first", [False, True], ids=["running", "after-a-detected-failure"])
def test_aborted_is_sent_only_after_the_trainer_is_gone(tmp_path: Path, failed_first: bool) -> None:
    # #9 item 5: a trainer that ignores SIGTERM is still running for half of watchdog_kill_ms;
    # ABORTED waits for the SIGKILL and the exit, also when the watcher is already killing it.
    service = AbortWitness()
    pending: dict[str, Any] = {}

    async def script(rig: Rig) -> None:
        service.launcher = rig.launcher
        await rig.deliver(prepare())
        await rig.deliver(start())
        trainer = rig.launcher.trainers[0]
        trainer.send(joined())
        if failed_first:
            trainer.send(failed(ReasonCode.PEER_UNREACHABLE, 9, "reset"))
        await settle()
        aborting = asyncio.create_task(rig.deliver(abort()))
        await rig.clock.advance(HALF_WATCHDOG_S - 0.1)
        pending["status_before_kill"] = [s for _, s, _ in rig.service.attempts()]
        pending["signals_before_kill"] = [s for s, _ in trainer.signals]
        pending["done_before_kill"] = aborting.done()
        await rig.clock.advance(0.1)
        assert await aborting

    rig = run_rig(tmp_path, script, service=service, obeys_term=False)

    assert "ABORTED" not in pending["status_before_kill"]
    assert pending["signals_before_kill"] == [signal.SIGTERM]
    assert pending["done_before_kill"] is False
    assert service.at_aborted == [-signal.SIGKILL]
    assert [s for s, _ in rig.launcher.trainers[0].signals] == [signal.SIGTERM, signal.SIGKILL]
    assert rig.service.attempts()[-1] == ("abort-1", "ABORTED", "")


async def _redeliver_before_joined(rig: Rig) -> None:
    assert not await rig.deliver(start())
    assert not await rig.deliver(prepare())


async def _redeliver_after_started(rig: Rig) -> None:
    rig.launcher.trainers[0].send(joined())
    await settle()
    assert not await rig.deliver(start())
    assert not await rig.deliver(prepare())


async def _redeliver_after_completed(rig: Rig) -> None:
    rig.launcher.trainers[0].send(joined(), completed(passing_smoke()))
    await settle()
    assert not await rig.deliver(start())
    assert not await rig.deliver(prepare())


async def _redeliver_after_failed(rig: Rig) -> None:
    rig.launcher.trainers[0].send(joined(), failed(ReasonCode.COLLECTIVE_TIMEOUT, 4))
    await settle()
    assert not await rig.deliver(start())
    assert not await rig.deliver(prepare())


@pytest.mark.parametrize(
    ("later", "statuses", "still_running"),
    [
        pytest.param(_redeliver_before_joined, ["PREPARED"], True, id="before-joined"),
        pytest.param(_redeliver_after_started, ["PREPARED", "STARTED"], True, id="after-started"),
        pytest.param(
            _redeliver_after_completed,
            ["PREPARED", "STARTED", "COMPLETED"],
            False,
            id="after-completed",
        ),
        pytest.param(
            _redeliver_after_failed, ["PREPARED", "STARTED", "FAILED"], False, id="after-failed"
        ),
    ],
)
def test_a_redelivered_prepare_or_start_never_starts_a_second_trainer(
    tmp_path: Path, later: Any, statuses: list[str], still_running: bool
) -> None:
    # #9 item 3 (docs/collectives.md 9): the same request_id and digest again is a repeat:
    # no new trainer, and a running one is neither restarted nor signalled.
    running: list[bool] = []

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        await later(rig)
        trainer = rig.launcher.trainers[0]
        running.append(trainer.returncode is None and trainer.signals == [])

    rig = run_rig(tmp_path, script)

    assert len(rig.launcher.launched) == 1
    assert running == [still_running]
    assert [s for _, s, _ in rig.service.attempts()] == statuses


def test_a_redelivered_start_resends_an_undelivered_started_without_a_new_trainer(
    tmp_path: Path,
) -> None:
    service = OrderedService(down={STARTED})
    seen: dict[str, Any] = {}

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined())
        await settle()
        seen["queued"] = _statuses(rig.handler.undelivered("start-1"))
        service.down.clear()
        assert await rig.deliver(start())  # a repeat: the outstanding STARTED again

    rig = run_rig(tmp_path, script, service=service)

    assert seen["queued"] == [("STARTED", "")]
    assert service.delivered == ["PREPARED", "STARTED"]
    assert len(rig.launcher.launched) == 1
    assert rig.handler.undelivered("start-1") == ()


class LeaseLost(OrderedService):
    """COMPLETED is refused with FAILED_PRECONDITION: the registration is gone."""

    async def report_attempt(self, request: Any) -> Any:
        if request.status == COMPLETED:
            self.calls.append(request)
            raise RpcError(
                CollectiveRpc.REPORT_ATTEMPT, grpc.StatusCode.FAILED_PRECONDITION, "LEASE_EXPIRED"
            )
        return await super().report_attempt(request)


def test_a_lost_registration_ends_the_retries_of_the_final_report(tmp_path: Path) -> None:
    # #8 CR-2: the final report is retried until delivered, aborted or the registration is lost.
    service = LeaseLost()

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), completed(passing_smoke()))
        await settle()
        await rig.clock.advance(60.0)

    rig = run_rig(tmp_path, script, service=service)

    assert _sent(service) == [STARTED, COMPLETED]  # tried once, never again
    assert rig.handler.undelivered("start-1") == ()


def test_the_end_of_the_registration_ends_the_retries_of_the_final_report(
    tmp_path: Path,
) -> None:
    service = OrderedService(down={COMPLETED})
    sleeping: list[int] = []

    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        rig.launcher.trainers[0].send(joined(), completed(passing_smoke()))
        await settle()
        assert rig.clock.sleeping == 1  # the retry waits for its backoff
        await rig.handler.release()  # the agent stops or loses its registration
        sleeping.append(rig.clock.sleeping)
        await rig.clock.advance(60.0)

    run_rig(tmp_path, script, service=service)

    assert sleeping == [0]
    assert _sent(service).count(COMPLETED) == 1
    assert service.delivered == ["PREPARED", "STARTED"]
