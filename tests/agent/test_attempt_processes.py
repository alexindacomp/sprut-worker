"""Real trainers launched and watched as the agent does it (T22, AbortAttempt; docs 7.1, 9).

Every trainer is started by SubprocessLauncher (own session and process
group, fixed rank and world size, TrainerSpec on stdin) and watched by an
AttemptRun on the real clock, like test_t23_watchdog. Covered here: three
ranks reach COMPLETED through the agent's path (not only the static
fixture), and an abort during the rendezvous or during the collectives ends
every process group within watchdog_kill_ms without any report. Each test is
bounded and kills every group it started in ``finally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sprut_worker.agent.attempts import (
    AttemptEnd,
    AttemptRun,
    EndStatus,
    SubprocessLauncher,
    TrainerProcess,
    trainer_environment,
)
from sprut_worker.agent.profiling import child_environment
from sprut_worker.benchmark.protocol import DeviceKind
from sprut_worker.trainer.checks import smoke_counts, smoke_result_verdict
from sprut_worker.trainer.protocol import TrainerPlan, TrainerSpec, parse_plan
from tests.trainer import launcher

TIMEOUTS = {
    "store_connect_ms": 20000,
    "process_group_init_ms": 20000,
    "collective_ms": 5000,
    "watchdog_kill_ms": 2000,
}
WATCHDOG_S = TIMEOUTS["watchdog_kill_ms"] / 1000
# Real processes on the real clock: scheduling and reaping on a loaded host may add to the
# measured kill time. The exact bound (SIGTERM at the detection, SIGKILL at half of
# watchdog_kill_ms, gone within it) is proven on the manual clock in test_attempts.py
# (test_stall_after_the_last_progress_is_a_collective_timeout_then_sigterm_then_sigkill).
LOAD_SLACK_S = 1.0
TEST_TIMEOUT_S = 150.0


@dataclass
class Ranks:
    plan: TrainerPlan
    processes: list[TrainerProcess] = field(default_factory=list)
    runs: list[AttemptRun] = field(default_factory=list)
    ends: list[list[AttemptEnd]] = field(default_factory=list)
    started: list[int] = field(default_factory=list)


async def _until(condition: Callable[[], bool], what: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"{what} within {timeout_s} s")
        await asyncio.sleep(0.02)


def _run_ranks(
    plan_doc: dict[str, Any],
    specs: list[TrainerSpec],
    body: Callable[[Ranks], Awaitable[None]],
) -> Ranks:
    plan = parse_plan(plan_doc)

    async def main() -> Ranks:
        ranks = Ranks(plan)
        try:
            for spec in specs:
                env = trainer_environment(
                    child_environment(1, DeviceKind.CPU),
                    spec.rank,
                    plan.world_size,
                    plan,
                    spec.gloo_interface,
                )
                process = await SubprocessLauncher().launch(spec, env)
                ranks.processes.append(process)
                ends: list[AttemptEnd] = []
                ranks.ends.append(ends)
                ranks.started.append(0)
                index = len(ranks.started) - 1

                def on_started(index: int = index) -> None:
                    ranks.started[index] += 1

                run = AttemptRun(
                    process,
                    plan,
                    time.monotonic,
                    asyncio.sleep,
                    on_started=on_started,
                    on_end=ends.append,
                    stall_grace_ms=1000,
                )
                run.start()
                ranks.runs.append(run)
            await body(ranks)
        finally:
            for process in ranks.processes:
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait(), 10)
        return ranks

    return asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def _assert_no_group_left(ranks: Ranks) -> None:
    for process in ranks.processes:
        with pytest.raises(ProcessLookupError):
            os.killpg(process.pid, 0)


async def _abort_all(ranks: Ranks) -> float:
    aborted_at = time.monotonic()
    await asyncio.wait_for(asyncio.gather(*(r.abort() for r in ranks.runs)), 30)
    returned_at = time.monotonic()
    for run in ranks.runs:
        # abort() returns only after the trainer is gone (what ABORTED waits for).
        assert run.gone_at is not None
        assert aborted_at <= run.gone_at <= returned_at
    return aborted_at


def _assert_killed_within_the_watchdog(run: AttemptRun, aborted_at: float) -> None:
    """SIGTERM first, SIGKILL (if needed) at half of watchdog_kill_ms, gone within it."""
    assert run.gone_at is not None
    assert run.signals[0][0] == signal.SIGTERM
    term_at = run.signals[0][1]
    if len(run.signals) > 1:
        assert run.signals[1][0] == signal.SIGKILL
        assert run.signals[1][1] - term_at <= WATCHDOG_S / 2 + LOAD_SLACK_S
    assert run.gone_at - aborted_at <= WATCHDOG_S + LOAD_SLACK_S


def test_t22_three_ranks_launched_by_the_agent_complete_the_smoke() -> None:
    plan_doc = launcher.plan_json(3, launcher.free_port(), timeouts=TIMEOUTS)

    async def body(ranks: Ranks) -> None:
        await asyncio.wait_for(asyncio.gather(*(r.done() for r in ranks.runs)), 120)

    ranks = _run_ranks(plan_doc, launcher.specs(plan_doc), body)

    tensor_ops, final_seq = smoke_counts(ranks.plan.smoke)
    assert ranks.started == [1, 1, 1]  # STARTED exactly once per rank
    for rank_ends in ranks.ends:
        assert [e.status for e in rank_ends] == [EndStatus.COMPLETED], rank_ends
        smoke = rank_ends[0].smoke
        assert smoke is not None
        assert smoke_result_verdict(ranks.plan.smoke, smoke) == []
        assert (smoke.tensor_ops, smoke.final_seq) == (tensor_ops, final_seq)
    _assert_no_group_left(ranks)


def _listening(port: int) -> bool:
    """A TCP socket in LISTEN state on ``port`` (read from /proc, without connecting).

    Linux only: /proc/net/tcp and /proc/net/tcp6 (state 0A = LISTEN); the worker image
    and the dev container are Linux.
    """
    wanted = f":{port:04X}"
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        with contextlib.suppress(FileNotFoundError):
            for line in table.read_text(encoding="ascii").splitlines()[1:]:
                local, state = line.split()[1], line.split()[3]
                if local.endswith(wanted) and state == "0A":
                    return True
    return False


def test_abort_during_the_rendezvous_ends_the_trainer_and_leaves_no_store_listener() -> None:
    port = launcher.free_port()
    plan_doc = launcher.plan_json(2, port, timeouts=TIMEOUTS)
    aborted: list[float] = []

    async def body(ranks: Ranks) -> None:
        # Rank 0 alone: it hosts the TCPStore and waits for rank 1's first message.
        await _until(lambda: _listening(port), "rank 0 listens on its TCPStore", 60)
        assert ranks.ends == [[]]
        aborted.append(await _abort_all(ranks))

    ranks = _run_ranks(plan_doc, launcher.specs(plan_doc)[:1], body)

    run = ranks.runs[0]
    assert ranks.ends == [[]]  # an abort reports nothing (the handler reports ABORTED)
    assert ranks.started == [0]
    _assert_killed_within_the_watchdog(run, aborted[0])
    _assert_no_group_left(ranks)
    # No listener of the aborted attempt is left (its own store connection may linger in
    # TIME_WAIT, so a plain bind is not the check).
    assert not _listening(port)


def test_abort_during_the_collectives_ends_every_rank_within_the_watchdog() -> None:
    smoke = {**launcher.DEFAULT_SMOKE, "sequence_check_ops": 10000}
    plan_doc = launcher.plan_json(2, launcher.free_port(), smoke=smoke, timeouts=TIMEOUTS)
    aborted: list[float] = []

    async def body(ranks: Ranks) -> None:
        await _until(lambda: all(r.last_seq > 0 for r in ranks.runs), "collectives ran", 90)
        assert ranks.ends == [[], []], "the smoke ended before the abort"
        aborted.append(await _abort_all(ranks))

    ranks = _run_ranks(plan_doc, launcher.specs(plan_doc), body)

    assert ranks.ends == [[], []]
    assert ranks.started == [1, 1]
    for run in ranks.runs:
        _assert_killed_within_the_watchdog(run, aborted[0])
    _assert_no_group_left(ranks)
