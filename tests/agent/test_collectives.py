"""The agent's S2 commands end to end on fakes: reports, dedup, launch, abort (docs 4, 7.1, 9)."""

from __future__ import annotations

import asyncio
import ipaddress
import signal
from collections.abc import Callable, Mapping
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
from sprut_worker.agent.commands import CommandGate, CommandLedger, Decision
from sprut_worker.agent.json_form import fill_message, message_document
from sprut_worker.agent.network import (
    NetworkSettings,
    OwnPlan,
    Prober,
    ProbeResponders,
    build_network_plan,
)
from sprut_worker.agent.rpc import CoordinatorUnreachable, RpcError
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.protocol import (
    CollectiveLatency,
    SmokeResult,
    TrainerSpec,
    WireCounter,
    WireSource,
    completed,
    failed,
    joined,
)
from tests.agent.manual_clock import ManualClock, settle
from tests.agent.test_agent import AllPass, FakeClock, FakeRegistry, Handler, polled
from tests.agent.test_attempts import FakeTrainer
from tests.agent.test_attempts import _smoke as passing_smoke
from tests.agent.test_network import FakeSystem
from tests.trainer.launcher import node_id, plan_json

ME = node_id(0)
PEER = node_id(1)
BOOT = "b1111111-1111-4111-8111-111111111111"
SETTINGS = NetworkSettings(ipaddress.ip_network("192.168.1.0/24"), 29500, 40000)
ATTEMPT = "a1000000-0000-4000-8000-000000000001"
RUN = "a0000000-0000-4000-8000-000000000001"


def _own_plan(node: str = ME) -> collective_pb2.NetworkPlan:
    plan = build_network_plan(
        node_id=node,
        boot_id=BOOT,
        engine_backend="docker_engine",
        settings=SETTINGS,
        control=("192.168.1.5", 7443),
        system=FakeSystem(),
    )
    assert isinstance(plan, collective_pb2.NetworkPlan)
    return plan


OWN = _own_plan()
OWN_HASH = OwnPlan.from_plan(OWN).plan_hash


def attempt_plan(attempt_id: str = ATTEMPT, number: int = 1) -> dict[str, Any]:
    plan = plan_json(2, 29500, attempt_id=attempt_id)
    plan["attempt_number"] = number
    plan["rendezvous_ip"] = "192.168.1.12"
    plan["members"][0]["network_plan_hash"] = OWN_HASH
    return plan


def _message(document: Mapping[str, Any], cls: type[Message]) -> Message:
    message = cls()
    fill_message(document, message)
    return message


def command(request_id: str, payload: str, document: Mapping[str, Any], digest: str = "") -> Any:
    kinds = {
        "network_probe": ("network_probe", collective_pb2.NetworkProbe),
        "prepare_attempt": ("attempt_plan", collective_pb2.AttemptPlan),
        "start_attempt": ("start_attempt", collective_pb2.StartAttempt),
        "abort_attempt": ("abort_attempt", collective_pb2.AbortAttempt),
    }
    kind, cls = kinds[payload]
    message = _message(document, cls)
    real = object_hash(message_document(message, kind), kind)
    cmd = registry_pb2.Command(request_id=request_id, digest=digest or real)
    getattr(cmd, payload).CopyFrom(message)
    return cmd


def prepare(request_id: str = "prep-1", **plan: Any) -> Any:
    return command(request_id, "prepare_attempt", attempt_plan(**plan))


def start(request_id: str = "start-1", attempt_id: str = ATTEMPT, digest: str = "") -> Any:
    plan_digest = digest or object_hash(attempt_plan(attempt_id), "attempt_plan")
    document = {"run_id": RUN, "attempt_id": attempt_id, "plan_digest": plan_digest}
    return command(request_id, "start_attempt", document)


def abort(request_id: str = "abort-1", attempt_id: str = ATTEMPT) -> Any:
    document = {"run_id": RUN, "attempt_id": attempt_id, "reason_code": "PEER_UNREACHABLE"}
    return command(request_id, "abort_attempt", document)


@dataclass
class FakeService:
    unreachable: int = 0
    calls: list[Message] = field(default_factory=list)

    def _maybe_fail(self, rpc: CollectiveRpc) -> None:
        if self.unreachable:
            self.unreachable -= 1
            raise CoordinatorUnreachable(rpc)

    async def report_network_plan(self, request: Any) -> Any:
        self.calls.append(request)
        return collective_pb2.ReportNetworkPlanResponse(state="PROPOSED", plan_hash=OWN_HASH)

    async def report_network_probe(self, request: Any) -> Any:
        self.calls.append(request)
        self._maybe_fail(CollectiveRpc.REPORT_NETWORK_PROBE)
        return collective_pb2.ReportNetworkProbeResponse(
            outcome=collective_pb2.COLLECTIVE_REPORT_OUTCOME_RECORDED
        )

    async def report_attempt(self, request: Any) -> Any:
        self.calls.append(request)
        self._maybe_fail(CollectiveRpc.REPORT_ATTEMPT)
        return collective_pb2.ReportAttemptResponse(
            outcome=collective_pb2.COLLECTIVE_REPORT_OUTCOME_RECORDED
        )

    def attempts(self) -> list[tuple[str, str, str]]:
        """(request_id, status, reason_code) of every ReportAttempt call."""
        return [
            (
                c.request_id,
                collective_pb2.AttemptReportStatus.Name(c.status).removeprefix(
                    "ATTEMPT_REPORT_STATUS_"
                ),
                c.reason_code,
            )
            for c in self.calls
            if isinstance(c, collective_pb2.ReportAttemptRequest)
        ]


class FixedPlan:
    def __init__(self, plan: collective_pb2.NetworkPlan | None = OWN) -> None:
        self.plan = plan

    async def detect(self) -> collective_pb2.NetworkPlan | None:
        return self.plan


@dataclass
class FakeLauncher:
    clock: ManualClock
    launched: list[tuple[TrainerSpec, dict[str, str]]] = field(default_factory=list)
    trainers: list[FakeTrainer] = field(default_factory=list)

    async def launch(self, spec: TrainerSpec, env: Mapping[str, str]) -> FakeTrainer:
        self.launched.append((spec, dict(env)))
        trainer = FakeTrainer(self.clock)
        self.trainers.append(trainer)
        return trainer


@dataclass
class Rig:
    clock: ManualClock
    service: FakeService
    launcher: FakeLauncher
    handler: CollectiveHandler
    gate: CommandGate

    async def deliver(self, cmd: registry_pb2.Command) -> bool:
        decision: Decision = self.gate.accept(cmd)
        return await self.handler.handle(decision)


def run_rig(
    tmp_path: Path,
    script: Callable[[Rig], Any],
    unreachable: int = 0,
    service: FakeService | None = None,
) -> Rig:
    async def main() -> Rig:
        clock = ManualClock()
        fake = FakeService() if service is None else service
        launcher = FakeLauncher(clock)
        handler = CollectiveHandler(
            service=fake,
            node_id=ME,
            boot_id=BOOT,
            plan_source=FixedPlan(),
            responders=ProbeResponders(ME, monotonic=clock.monotonic, sleep=clock.sleep),
            prober=Prober(monotonic=clock.monotonic, sleep=clock.sleep),
            launcher=launcher,
            trainer_env={"PATH": "/usr/bin"},
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        ledger = CommandLedger(tmp_path / "commands.json", BOOT)
        ledger.load()
        rig = Rig(clock, fake, launcher, handler, CommandGate(ledger, ME, BOOT))
        await handler.report_plan(force=True)
        fake.unreachable = unreachable
        await asyncio.wait_for(script(rig), 10)
        await settle()
        await handler.release()
        return rig

    return asyncio.run(main())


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
        rig.gate._ledger.decide("start-1", start().digest, None)
        assert await rig.deliver(start())

    rig = run_rig(tmp_path, script)

    assert rig.service.attempts() == [("start-1", "FAILED", "TRAINER_FAILED")]
    assert rig.launcher.launched == []


def _probe(members: list[str], ip: str = "192.168.1.12", **timing: int) -> dict[str, Any]:
    targets = [
        {"node_id": m, "purpose": p, "ip": ip, "port": 29500 if p == "tcpstore" else 40000}
        for m in members
        if m != ME
        for p in ("tcpstore", "gloo")
    ]
    return {
        "round_id": "c0000000-0000-4000-8000-000000000001",
        "members": members,
        "targets": targets,
        "probe_timeout_ms": timing.get("probe_timeout_ms", 2000),
        "probe_window_ms": 30000,
        "listen_ms": 55000,
    }


@pytest.mark.parametrize(
    ("probe", "digest", "reason"),
    [
        (_probe([ME, PEER], probe_timeout_ms=1000), "", "NETWORK_PROBE_INVALID"),
        (_probe([ME, PEER], ip="10.1.1.1"), "", "NETWORK_PROBE_INVALID"),
        (_probe([ME, PEER]), "0" * 64, "INTEGRITY_MISMATCH"),
    ],
)
def test_a_refused_probe_reports_its_reason_without_results_or_listening(
    tmp_path: Path, probe: dict[str, Any], digest: str, reason: str
) -> None:
    async def script(rig: Rig) -> None:
        assert await rig.deliver(command("probe-1", "network_probe", probe, digest))
        assert rig.handler._responders.window is None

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
