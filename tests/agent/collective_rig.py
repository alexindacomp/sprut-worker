"""Shared fakes for the agent's S2 commands: a CollectiveHandler on fakes and a manual clock.

Used by test_collectives, test_attempt_lifecycle and test_attempts (#8 QR-6: no
private helpers imported from other test modules, no reads of the handler's
private state). The rig keeps the command ledger and the probe responders it
built, so tests inspect them through public attributes.
"""

from __future__ import annotations

import asyncio
import ipaddress
import signal
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.protobuf.message import Message

from sprut.v1 import collective_pb2, registry_pb2
from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.agent.collective_contract import CollectiveRpc
from sprut_worker.agent.collectives import CollectiveHandler
from sprut_worker.agent.commands import CommandGate, CommandLedger, Decision
from sprut_worker.agent.json_form import fill_message, message_document
from sprut_worker.agent.network import (
    NetworkSettings,
    OwnPlan,
    Prober,
    ProbeResponders,
    build_network_plan,
)
from sprut_worker.agent.rpc import CoordinatorUnreachable
from sprut_worker.trainer.checks import smoke_counts
from sprut_worker.trainer.protocol import (
    CollectiveLatency,
    Event,
    SmokeResult,
    TrainerSpec,
    parse_plan,
)
from tests.agent.manual_clock import ManualClock, settle
from tests.agent.test_network import FakeSystem
from tests.trainer.launcher import node_id, plan_json

ME = node_id(0)
PEER = node_id(1)
BOOT = "b1111111-1111-4111-8111-111111111111"
SETTINGS = NetworkSettings(ipaddress.ip_network("192.168.1.0/24"), 29500, 40000)
ATTEMPT = "a1000000-0000-4000-8000-000000000001"
RUN = "a0000000-0000-4000-8000-000000000001"


# --- a fake trainer process --------------------------------------------------------------------


class FakeTrainer:
    """Events from a queue; SIGKILL always ends it, SIGTERM only when ``obeys_term``."""

    def __init__(self, clock: ManualClock, obeys_term: bool = True) -> None:
        self.clock = clock
        self.obeys_term = obeys_term
        self.queue: asyncio.Queue[Event | Exception | None] = asyncio.Queue()
        self.signals: list[tuple[signal.Signals, float]] = []
        self.exit_code: asyncio.Future[int] = asyncio.get_running_loop().create_future()

    @property
    def pid(self) -> int:
        return 4242

    @property
    def returncode(self) -> int | None:
        return self.exit_code.result() if self.exit_code.done() else None

    async def read_event(self) -> Event | None:
        item = await self.queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    def signal_group(self, signum: signal.Signals) -> None:
        self.signals.append((signum, self.clock.now))
        if signum == signal.SIGKILL or self.obeys_term:
            self.exit(-int(signum))

    def exit(self, code: int) -> None:
        if not self.exit_code.done():
            self.exit_code.set_result(code)
            self.queue.put_nowait(None)

    async def wait(self) -> int:
        return await asyncio.shield(self.exit_code)

    def stderr_tail(self) -> bytes:
        return b""

    def send(self, *events: Event | Exception | None) -> None:
        for event in events:
            self.queue.put_nowait(event)


def passing_smoke(sum_mismatches: int = 0) -> SmokeResult:
    """A SmokeResult of the default plan smoke (tests/trainer/launcher.py DEFAULT_SMOKE)."""
    smoke = parse_plan(plan_json(2, 29500)).smoke
    tensor_ops, final_seq = smoke_counts(smoke)
    latencies = tuple(
        CollectiveLatency(n, n * 4, 10, tuple([5] * 100), 5, 5, 600) for n in smoke.buffer_elements
    )
    return SmokeResult(latencies, tensor_ops, final_seq, 1024, 1024, 1, 1, sum_mismatches, 0)


# --- commands ----------------------------------------------------------------------------------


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


def plan_digest(attempt_id: str = ATTEMPT, number: int = 1) -> str:
    return object_hash(attempt_plan(attempt_id, number), "attempt_plan")


def _message(document: Mapping[str, Any], cls: type[Message]) -> Message:
    message = cls()
    fill_message(document, message)
    return message


def command(
    request_id: str, payload: str, document: Mapping[str, Any], digest: str = ""
) -> registry_pb2.Command:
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


def prepare(request_id: str = "prep-1", **plan: Any) -> registry_pb2.Command:
    return command(request_id, "prepare_attempt", attempt_plan(**plan))


def start(
    request_id: str = "start-1", attempt_id: str = ATTEMPT, digest: str = ""
) -> registry_pb2.Command:
    document = {
        "run_id": RUN,
        "attempt_id": attempt_id,
        "plan_digest": digest or plan_digest(attempt_id),
    }
    return command(request_id, "start_attempt", document)


def abort(request_id: str = "abort-1", attempt_id: str = ATTEMPT) -> registry_pb2.Command:
    document = {"run_id": RUN, "attempt_id": attempt_id, "reason_code": "PEER_UNREACHABLE"}
    return command(request_id, "abort_attempt", document)


def probe_document(members: list[str], ip: str = "192.168.1.12", **timing: int) -> dict[str, Any]:
    """A NetworkProbe JSON form with a tcpstore and a gloo target per other member."""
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


# --- the coordinator side ----------------------------------------------------------------------


def status_name(status: collective_pb2.AttemptReportStatus.ValueType) -> str:
    return collective_pb2.AttemptReportStatus.Name(status).removeprefix("ATTEMPT_REPORT_STATUS_")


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

    def attempt_calls(self) -> list[collective_pb2.ReportAttemptRequest]:
        return [c for c in self.calls if isinstance(c, collective_pb2.ReportAttemptRequest)]

    def attempts(self) -> list[tuple[str, str, str]]:
        """(request_id, status, reason_code) of every ReportAttempt call."""
        return [(c.request_id, status_name(c.status), c.reason_code) for c in self.attempt_calls()]


class FixedPlan:
    def __init__(self, plan: collective_pb2.NetworkPlan | None = OWN) -> None:
        self.plan = plan

    async def detect(self) -> collective_pb2.NetworkPlan | None:
        return self.plan

    def registration_ended(self) -> None:
        pass


@dataclass
class FakeLauncher:
    clock: ManualClock
    obeys_term: bool = True
    launched: list[tuple[TrainerSpec, dict[str, str]]] = field(default_factory=list)
    trainers: list[FakeTrainer] = field(default_factory=list)

    async def launch(self, spec: TrainerSpec, env: Mapping[str, str]) -> FakeTrainer:
        self.launched.append((spec, dict(env)))
        trainer = FakeTrainer(self.clock, obeys_term=self.obeys_term)
        self.trainers.append(trainer)
        return trainer


@dataclass
class Rig:
    clock: ManualClock
    service: FakeService
    launcher: FakeLauncher
    handler: CollectiveHandler
    gate: CommandGate
    ledger: CommandLedger
    responders: ProbeResponders

    async def deliver(self, cmd: registry_pb2.Command) -> bool:
        decision: Decision = self.gate.accept(cmd)
        return await self.handler.handle(decision)


def run_rig(
    tmp_path: Path,
    script: Callable[[Rig], Any],
    unreachable: int = 0,
    service: FakeService | None = None,
    *,
    dial: Callable[[ManualClock], Any] | None = None,
    obeys_term: bool = True,
) -> Rig:
    """Runs ``script`` against a CollectiveHandler on fakes; releases it at the end.

    ``dial``: the prober's dial for this clock (default: the real one, never reached
    by the probes these tests send); ``obeys_term``: whether the fake trainers end on
    SIGTERM (else only SIGKILL at half of watchdog_kill_ms ends them).
    """

    async def main() -> Rig:
        clock = ManualClock()
        fake = FakeService() if service is None else service
        launcher = FakeLauncher(clock, obeys_term=obeys_term)
        responders = ProbeResponders(ME, monotonic=clock.monotonic, sleep=clock.sleep)
        if dial is None:
            prober = Prober(monotonic=clock.monotonic, sleep=clock.sleep)
        else:
            prober = Prober(monotonic=clock.monotonic, sleep=clock.sleep, dial=dial(clock))
        handler = CollectiveHandler(
            service=fake,
            node_id=ME,
            boot_id=BOOT,
            plan_source=FixedPlan(),
            responders=responders,
            prober=prober,
            launcher=launcher,
            trainer_env={"PATH": "/usr/bin"},
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        ledger = CommandLedger(tmp_path / "commands.json", BOOT)
        ledger.load()
        gate = CommandGate(ledger, ME, BOOT)
        rig = Rig(clock, fake, launcher, handler, gate, ledger, responders)
        await handler.report_plan(force=True)
        fake.unreachable = unreachable
        await asyncio.wait_for(script(rig), 10)
        await settle()
        await handler.release()
        return rig

    return asyncio.run(main())
