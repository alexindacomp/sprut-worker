"""The supervisor with real child processes (T14): deadlines, crashes, output caps, reaping.

Children are small ``python -c`` programs or the benchmark child itself;
deadlines and grace periods are short so the file runs in a few seconds.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from sprut_worker.agent.profiling import benchmark_argv, child_environment
from sprut_worker.agent.supervisor import ChildEnd, ChildResult, Supervisor
from sprut_worker.benchmark.protocol import (
    BenchmarkSpec,
    DeviceKind,
    FakeBehaviour,
    FakeSpec,
)
from sprut_worker.benchmark.workloads import MLP_FIXTURE

ENV: Mapping[str, str] = {"LANG": "C.UTF-8", "MARK": "1"}
GRACE_S = 0.2
IGNORE_TERM = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "


def _run(
    code: str,
    *,
    stdin: bytes = b"",
    deadline_s: float = 5.0,
    output_limit: int = 1 << 20,
    supervisor: Supervisor | None = None,
) -> ChildResult:
    runner = supervisor or Supervisor(kill_grace_s=GRACE_S)
    return asyncio.run(
        runner.run(
            [sys.executable, "-c", code],
            stdin=stdin,
            env=ENV,
            deadline_s=deadline_s,
            output_limit=output_limit,
        )
    )


def gone(pid: int) -> bool:
    """The process no longer runs (reaped, or a zombie of an orphan in the test container)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except FileNotFoundError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] in ("Z", "X")


def live_children() -> list[int]:
    """Live (non-zombie) child processes of this test process."""
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[1]) == os.getpid() and fields[0] not in ("Z", "X"):
            pids.append(int(entry.name))
    return pids


def no_live_children(wait_s: float = 2.0) -> bool:
    """No live child within ``wait_s`` (a killed process needs a moment to become a zombie)."""
    deadline = time.monotonic() + wait_s
    while live_children():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def test_a_child_gets_its_stdin_and_returns_its_stdout() -> None:
    result = _run("import sys; sys.stdout.write(sys.stdin.read().upper())", stdin=b"spec")

    assert result == ChildResult(ChildEnd.EXITED, 0, b"SPEC", b"")


def test_the_environment_is_exactly_the_given_one() -> None:
    result = _run("import os, sys; sys.stdout.write(','.join(sorted(os.environ)))")

    assert result.stdout == b"LANG,MARK"


def test_exit_code_and_a_bounded_stderr_tail_are_kept() -> None:
    result = _run(
        "import sys; sys.stderr.write('x' * 20000 + 'end'); sys.exit(3)",
        supervisor=Supervisor(kill_grace_s=GRACE_S, stderr_tail_bytes=100),
    )

    assert (result.end, result.returncode) == (ChildEnd.EXITED, 3)
    assert len(result.stderr_tail) == 100
    assert result.stderr_tail.endswith(b"end")


def test_a_crash_is_the_child_result_not_an_error_of_the_supervisor() -> None:
    result = _run("import os; os.abort()")

    assert (result.end, result.returncode) == (ChildEnd.EXITED, -signal.SIGABRT)


def test_at_the_deadline_the_child_is_terminated() -> None:
    started = time.monotonic()
    result = _run("import time; time.sleep(60)", deadline_s=0.3)

    assert (result.end, result.returncode, result.stdout) == (
        ChildEnd.DEADLINE,
        -signal.SIGTERM,
        b"",
    )
    assert time.monotonic() - started < 3


def test_a_child_that_ignores_sigterm_is_killed_after_the_grace_period() -> None:
    started = time.monotonic()
    result = _run(IGNORE_TERM + "print('partial', flush=True); time.sleep(60)", deadline_s=0.3)

    assert (result.end, result.returncode, result.stdout) == (
        ChildEnd.DEADLINE,
        -signal.SIGKILL,
        b"",
    )
    assert time.monotonic() - started < 3


def test_output_above_its_limit_ends_the_child() -> None:
    result = _run("import sys; sys.stdout.write('x' * 1_000_000); sys.exit(0)", output_limit=1000)

    assert (result.end, result.stdout) == (ChildEnd.OVERSIZE, b"")
    assert result.returncode == -signal.SIGKILL


def test_a_child_that_does_not_read_its_stdin_is_judged_by_its_result() -> None:
    result = _run("print('ok')", stdin=b"x" * 200_000)

    assert (result.end, result.returncode, result.stdout) == (ChildEnd.EXITED, 0, b"ok\n")


def test_a_grandchild_left_behind_is_killed_with_the_group() -> None:
    code = (
        "import subprocess, sys\n"
        "g = subprocess.Popen([sys.executable, '-c', "
        f"{IGNORE_TERM + 'time.sleep(60)'!r}], stdin=subprocess.DEVNULL, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(g.pid)\n"
    )

    result = _run(code)

    assert (result.end, result.returncode) == (ChildEnd.EXITED, 0)
    grandchild = int(result.stdout)
    deadline = time.monotonic() + 2
    while not gone(grandchild) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gone(grandchild)


def test_cancellation_kills_and_reaps_the_child(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    code = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"

    async def scenario() -> int:
        task = asyncio.create_task(
            Supervisor(kill_grace_s=GRACE_S).run(
                [sys.executable, "-c", code], stdin=b"", env=ENV, deadline_s=30, output_limit=10
            )
        )
        while not pid_file.exists() or not pid_file.read_text():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return int(pid_file.read_text())

    pid = asyncio.run(scenario())

    # Reaped by the supervisor: the pid is no process of this test anymore.
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert no_live_children()


def _spec(behaviour: FakeBehaviour) -> BenchmarkSpec:
    return BenchmarkSpec(
        workload=MLP_FIXTURE.name,
        device_type=DeviceKind.CPU,
        device_id="cpu",
        cpu_threads=1,
        ram_bytes=1 << 30,
        microbatches=(8,),
        local_batches=(8,),
        warmup_iterations=10,
        measured_iterations=30,
        fake=FakeSpec(behaviour, 1000),
    )


def test_the_benchmark_child_leaves_no_grandchild() -> None:
    spec = _spec(FakeBehaviour.ORPHAN)

    result = asyncio.run(
        Supervisor(kill_grace_s=GRACE_S).run(
            benchmark_argv("run"),
            stdin=spec.to_bytes(),
            env=child_environment(1, DeviceKind.CPU),
            deadline_s=10,
            output_limit=1 << 20,
        )
    )

    assert (result.end, result.returncode) == (ChildEnd.EXITED, 4)
    grandchild = int(result.stderr_tail.split()[-1])
    deadline = time.monotonic() + 2
    while not gone(grandchild) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gone(grandchild)
