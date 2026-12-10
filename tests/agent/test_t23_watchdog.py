"""T23 locally: one rank dies during a collective; the others fail and the watchdog kills them.

Three trainers run as the agent runs them (SubprocessLauncher: own session and
process group, fixed rank and world size, TrainerSpec on stdin) and each is
watched by an AttemptRun on the real clock with short configured timeouts.
After every rank has joined and the collectives run, rank 2's whole process
group gets SIGKILL. Every watcher must end FAILED, and after each detection
the watchdog must have the trainer gone within watchdog_kill_ms. The whole
test is bounded and kills every group it started in ``finally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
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
from sprut_worker.trainer.protocol import parse_plan
from tests.trainer import launcher

TIMEOUTS = {
    "store_connect_ms": 20000,
    "process_group_init_ms": 20000,
    "collective_ms": 2000,
    "watchdog_kill_ms": 2000,
}
# Long enough that the collectives still run when the rank dies.
SMOKE = {**launcher.DEFAULT_SMOKE, "sequence_check_ops": 10000}
STALL_GRACE_MS = 1000
TEST_TIMEOUT_S = 90.0
KILLED_RANK = 2


async def _until(condition: Any, what: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"{what} within {timeout_s} s")
        await asyncio.sleep(0.02)


def test_t23_a_rank_killed_during_a_collective_fails_every_other_rank_within_the_watchdog() -> None:
    plan_doc = launcher.plan_json(3, launcher.free_port(), smoke=SMOKE, timeouts=TIMEOUTS)
    plan = parse_plan(plan_doc)
    specs = launcher.specs(plan_doc)

    async def main() -> tuple[list[AttemptRun], list[list[AttemptEnd]], list[int]]:
        spawned: list[TrainerProcess] = []
        runs: list[AttemptRun] = []
        ends: list[list[AttemptEnd]] = [[] for _ in specs]
        started = [0 for _ in specs]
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
                spawned.append(process)

                def on_started(rank: int = spec.rank) -> None:
                    started[rank] += 1

                run = AttemptRun(
                    process,
                    plan,
                    time.monotonic,
                    asyncio.sleep,
                    on_started=on_started,
                    on_end=ends[spec.rank].append,
                    stall_grace_ms=STALL_GRACE_MS,
                )
                run.start()
                runs.append(run)
            await _until(lambda: all(started), "every rank joined", 60)
            await _until(lambda: any(r.last_seq > 0 for r in runs), "collectives ran", 30)
            assert not any(ends), "the smoke ended before the kill"
            os.killpg(spawned[KILLED_RANK].pid, signal.SIGKILL)
            await asyncio.wait_for(asyncio.gather(*(r.done() for r in runs)), 60)
        finally:
            for process in spawned:
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait(), 10)
        return runs, ends, [p.pid for p in spawned]

    runs, ends, pids = asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))

    assert [[e.status for e in rank_ends] for rank_ends in ends] == [[EndStatus.FAILED]] * 3
    survivors = [ends[r][0] for r in range(3) if r != KILLED_RANK]
    assert all(e.reason_code in {"PEER_UNREACHABLE", "COLLECTIVE_TIMEOUT"} for e in survivors), [
        (e.reason_code, e.detail) for e in survivors
    ]
    watchdog_s = TIMEOUTS["watchdog_kill_ms"] / 1000
    for run in runs:
        assert run.detected_at is not None
        assert run.gone_at is not None
        assert run.gone_at - run.detected_at <= watchdog_s
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.killpg(pid, 0)  # no process of any group is left
