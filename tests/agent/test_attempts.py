"""The trainer watcher: STARTED, stall detection, the reported end and the watchdog kill (T23).

A fake trainer on a manual clock for the decisions and their timing; one real
child process for SIGTERM -> SIGKILL of its process group on the real clock.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time
from collections.abc import Callable
from typing import Any

import pytest

from sprut_worker.agent.attempts import (
    AgentView,
    AttemptEnd,
    AttemptRun,
    EndStatus,
    SubprocessTrainer,
    agent_plan_violation,
)
from sprut_worker.agent.collective_contract import canonical_prefix
from sprut_worker.benchmark.protocol import ProtocolError
from sprut_worker.trainer.checks import smoke_counts
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.protocol import (
    MAX_EVENT_BYTES,
    CollectiveLatency,
    Event,
    SmokeResult,
    TrainerPlan,
    completed,
    failed,
    joined,
    parse_plan,
    progress,
)
from tests.agent.manual_clock import ManualClock, settle
from tests.trainer.launcher import plan_json

TIMEOUTS = {
    "store_connect_ms": 1000,
    "process_group_init_ms": 2000,
    "collective_ms": 3000,
    "watchdog_kill_ms": 4000,
}
GRACE_S = 5.0
PLAN = parse_plan(plan_json(3, 29500, timeouts=TIMEOUTS))
STALL_S = 3.0 + GRACE_S
JOIN_S = 1.0 + 2.0 + GRACE_S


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


class Watch:
    def __init__(self, clock: ManualClock, trainer: FakeTrainer, plan: TrainerPlan = PLAN) -> None:
        self.started = 0
        self.ends: list[AttemptEnd] = []
        self.run = AttemptRun(
            trainer,
            plan,
            clock.monotonic,
            clock.sleep,
            on_started=self._started,
            on_end=self.ends.append,
        )

    def _started(self) -> None:
        self.started += 1


def _watch(script: Callable[[ManualClock, FakeTrainer, Watch], Any], **trainer: Any) -> Watch:
    async def main() -> Watch:
        clock = ManualClock()
        fake = FakeTrainer(clock, **trainer)
        watch = Watch(clock, fake)
        watch.run.start()
        await settle()
        await script(clock, fake, watch)
        await asyncio.wait_for(watch.run.done(), 5)
        return watch

    return asyncio.run(main())


def _smoke(sum_mismatches: int = 0) -> SmokeResult:
    tensor_ops, final_seq = smoke_counts(PLAN.smoke)
    latencies = tuple(
        CollectiveLatency(n, n * 4, 10, tuple([5] * 100), 5, 5, 600)
        for n in PLAN.smoke.buffer_elements
    )
    return SmokeResult(latencies, tensor_ops, final_seq, 1024, 1024, 1, 1, sum_mismatches, 0)


def test_joined_reports_started_once_and_completed_reports_the_smoke() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined(), progress(10), progress(2883))
        await settle()
        assert watch.started == 1
        fake.send(completed(_smoke()))
        await settle()

    watch = _watch(script)

    assert [(e.status, e.smoke == _smoke()) for e in watch.ends] == [(EndStatus.COMPLETED, True)]
    assert watch.run.last_seq == 2883


def test_a_smoke_that_did_not_pass_is_never_completed() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined(), completed(_smoke(sum_mismatches=1)))
        await settle()

    end = _watch(script).ends[0]

    assert (end.status, end.reason_code, end.detail) == (
        EndStatus.FAILED,
        "TRAINER_FAILED",
        "smoke result: sum_mismatch",
    )


def test_failed_event_is_the_reported_failure_and_the_group_gets_sigterm() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined(), failed(ReasonCode.PEER_UNREACHABLE, 17, "connection reset"))
        await settle()

    watch = _watch(script)

    end = watch.ends[0]
    assert (end.status, end.reason_code, end.failed_seq, end.detail) == (
        EndStatus.FAILED,
        "PEER_UNREACHABLE",
        17,
        "connection reset",
    )
    assert [s for s, _ in watch.run.signals] == [signal.SIGTERM]


def test_stall_after_the_last_progress_is_a_collective_timeout_then_sigterm_then_sigkill() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined())
        await clock.advance_to(1.0)
        fake.send(progress(5))
        await clock.advance_to(1.0 + STALL_S - 0.01)
        assert not watch.ends  # progress moved the deadline
        await clock.advance_to(1.0 + STALL_S)
        assert watch.ends
        await clock.advance(10.0)

    watch = _watch(script, obeys_term=False)

    end = watch.ends[0]
    assert (end.reason_code, end.failed_seq) == ("COLLECTIVE_TIMEOUT", 6)
    detected = watch.run.detected_at
    assert detected is not None
    assert detected == pytest.approx(1.0 + STALL_S)
    # SIGTERM at detection, SIGKILL at half of watchdog_kill_ms, gone within it.
    assert [s for s, _ in watch.run.signals] == [signal.SIGTERM, signal.SIGKILL]
    assert [at for _, at in watch.run.signals] == pytest.approx([detected, detected + 2.0])
    assert watch.run.gone_at is not None
    assert watch.run.gone_at - detected <= TIMEOUTS["watchdog_kill_ms"] / 1000


def test_progress_without_a_higher_seq_does_not_move_the_deadline() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined(), progress(5))
        await clock.advance(STALL_S / 2)
        fake.send(progress(5), progress(3))
        await clock.advance(STALL_S / 2)

    end = _watch(script).ends[0]

    assert (end.reason_code, end.failed_seq) == ("COLLECTIVE_TIMEOUT", 6)


def test_no_join_within_store_and_group_init_is_a_rendezvous_timeout() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        await clock.advance_to(JOIN_S - 0.01)
        assert not watch.ends
        await clock.advance_to(JOIN_S)

    watch = _watch(script)

    assert (watch.ends[0].reason_code, watch.ends[0].failed_seq) == ("RENDEZVOUS_TIMEOUT", 0)
    assert watch.started == 0


@pytest.mark.parametrize(
    ("code", "reason"),
    [(1, "TRAINER_FAILED"), (-int(signal.SIGSEGV), "TRAINER_FAILED"), (-9, "MEMORY_BUDGET")],
)
def test_an_end_without_a_final_line(code: int, reason: str) -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined(), progress(40))
        await settle()
        fake.exit(code)
        await settle()

    watch = _watch(script)

    assert (watch.ends[0].reason_code, watch.ends[0].failed_seq) == (reason, 41)
    assert watch.run.signals == []  # it was already gone


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(ProtocolError("event line longer than MAX_EVENT_BYTES"), id="malformed"),
        pytest.param(progress(1), id="progress-before-joined"),
        pytest.param(completed(_smoke()), id="completed-before-joined"),
    ],
)
def test_a_broken_event_stream_is_a_trainer_failure(bad: Event | Exception) -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(bad)
        await settle()

    assert _watch(script).ends[0].reason_code == "TRAINER_FAILED"


def test_abort_kills_the_group_and_reports_nothing() -> None:
    async def script(clock: ManualClock, fake: FakeTrainer, watch: Watch) -> None:
        fake.send(joined())
        await settle()
        aborting = asyncio.create_task(watch.run.abort())
        await clock.advance(10.0)
        await aborting

    watch = _watch(script, obeys_term=False)

    assert watch.ends == []
    assert [s for s, _ in watch.run.signals] == [signal.SIGTERM, signal.SIGKILL]


def test_plan_rules_report_the_first_failure_in_registry_order() -> None:
    plan = plan_json(2, 29500)
    plan["rendezvous_ip"] = "8.8.8.8"  # rendezvous_not_allowed
    plan["tensor_schema_hash"] = "0" * 64  # tensor_schema_hash (later in the order)
    member = plan["members"][0]
    view = AgentView(
        member["node_id"],
        member["network_plan_hash"],
        tuple(p for p in [canonical_prefix("10.0.0.0/8")] if p),
    )

    violation = agent_plan_violation(plan, view)

    assert violation is not None
    assert (violation.violation, violation.reason_code) == (
        "rendezvous_not_allowed",
        "ATTEMPT_PLAN_INVALID",
    )


# --- a real child: SIGTERM -> SIGKILL of its process group on the real clock -----------------

_STUBBORN = (
    "import signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    'sys.stdout.write(\'{"event":"joined"}\\n\')\n'
    "sys.stdout.flush()\n"
    "time.sleep(60)\n"
)


def test_watchdog_kills_a_trainer_that_ignores_sigterm_within_watchdog_kill_ms() -> None:
    plan = parse_plan(
        plan_json(
            2,
            29500,
            timeouts={**TIMEOUTS, "collective_ms": 1000, "watchdog_kill_ms": 1000},
        )
    )

    async def main() -> tuple[AttemptRun, list[AttemptEnd], int]:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _STUBBORN,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=MAX_EVENT_BYTES + 1,
        )
        ends: list[AttemptEnd] = []
        run = AttemptRun(
            SubprocessTrainer(process),
            plan,
            time.monotonic,
            asyncio.sleep,
            on_started=lambda: None,
            on_end=ends.append,
            stall_grace_ms=200,
        )
        try:
            run.start()
            await asyncio.wait_for(run.done(), 10)
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        return run, ends, process.pid

    run, ends, pid = asyncio.run(main())

    assert [(e.status, e.reason_code) for e in ends] == [(EndStatus.FAILED, "COLLECTIVE_TIMEOUT")]
    assert run.detected_at is not None
    assert run.gone_at is not None
    assert [s for s, _ in run.signals] == [signal.SIGTERM, signal.SIGKILL]
    assert run.signals[1][1] - run.detected_at == pytest.approx(0.5, abs=0.2)
    assert run.gone_at - run.detected_at <= 1.0
    assert run.process.returncode == -signal.SIGKILL
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)  # nothing of the group is left


# One line far above MAX_EVENT_BYTES and no end: the watcher stops reading stdout
# (ProtocolError) while the trainer keeps writing, so the pipe reader pauses (QA-1).
_FLOODING = (
    "import signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    'sys.stdout.write(\'{"event":"joined"}\\n\')\n'
    "sys.stdout.flush()\n"
    "sys.stdout.write('x' * (8 << 20))\n"
    "sys.stdout.flush()\n"
    "time.sleep(60)\n"
)


def test_watchdog_ends_a_trainer_whose_unread_stdout_paused_its_reader() -> None:
    plan = parse_plan(plan_json(2, 29500, timeouts={**TIMEOUTS, "watchdog_kill_ms": 1000}))

    async def main() -> tuple[AttemptRun, list[AttemptEnd], int]:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _FLOODING,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=MAX_EVENT_BYTES + 1,
        )
        assert process.stdout is not None
        ends: list[AttemptEnd] = []
        run = AttemptRun(
            SubprocessTrainer(process),
            plan,
            time.monotonic,
            asyncio.sleep,
            on_started=lambda: None,
            on_end=ends.append,
        )
        run.start()
        finished = asyncio.ensure_future(run.done())
        try:
            done, _ = await asyncio.wait({finished}, timeout=10)
            if not done:
                # Bounded even if the kill hangs: reading stdout here lets wait() return.
                while await process.stdout.read(1 << 16):
                    pass
                await finished
                pytest.fail("QA-1: the watchdog kill did not end while stdout was unread")
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
        return run, ends, process.pid

    run, ends, pid = asyncio.run(main())

    assert [(e.status, e.reason_code) for e in ends] == [(EndStatus.FAILED, "TRAINER_FAILED")]
    assert [s for s, _ in run.signals] == [signal.SIGTERM, signal.SIGKILL]
    assert run.detected_at is not None
    assert run.gone_at is not None
    assert run.gone_at - run.detected_at <= 1.0
    assert run.process.returncode == -signal.SIGKILL
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)  # nothing of the group is left
