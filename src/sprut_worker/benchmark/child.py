"""Entry point of the benchmark child: ``python -m sprut_worker.benchmark run|probe``.

``run`` reads one BenchmarkSpec from stdin, applies its own limits before
any workload code runs (RLIMIT_AS of ``ram_bytes`` for CPU work; CPU
affinity of ``cpu_threads`` cores; the thread-count environment comes from
the supervisor), measures and writes one BenchmarkResult to stdout. Out of
memory is reported as such (exit 3); any other failure is a FAILED result
(exit 4); a malformed spec exits 2. ``probe`` writes one ProbeResult.

RLIMIT_AS is not applied to CUDA work: the CUDA runtime reserves far more
address space than it uses, so the limit would break it; the container's
memory limit applies instead.

RLIMIT_AS stays on CPU work although torch is in the image: the CPU workload
is the pure-Python backend, and a CPU ``run`` never imports torch (only
``probe`` and the CUDA backend do), so no torch address-space reservation
meets the limit. Should torch code run under it, its allocator failure is a
RuntimeError ("can't allocate memory"), not MemoryError; it is reported as
out of memory as well (sprut_worker.memory).
"""

from __future__ import annotations

import os
import resource
import sys
import time
from collections.abc import Sequence
from typing import BinaryIO

from sprut_worker.benchmark.backends import BackendUnavailable, ComputeBackend, open_backend
from sprut_worker.benchmark.fake import FakeBackend, FakeClock, run_fault
from sprut_worker.benchmark.measure import Clock, measure
from sprut_worker.benchmark.probe import probe
from sprut_worker.benchmark.protocol import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_OUT_OF_MEMORY,
    EXIT_USAGE,
    MAX_SPEC_BYTES,
    BenchmarkResult,
    BenchmarkSpec,
    DeviceKind,
    FakeBehaviour,
    Outcome,
    ProtocolError,
)
from sprut_worker.benchmark.workloads import WORKLOADS
from sprut_worker.memory import is_out_of_memory


def prefer_oom_kill(path: str = "/proc/self/oom_score_adj") -> bool:
    """Makes this child the OOM killer's first choice (1000), never the agent; True if set.

    Raising one's own oom_score_adj needs no privilege; a failure only
    leaves the default and is not fatal.
    """
    try:
        with open(path, "w", encoding="ascii") as stream:
            stream.write("1000")
    except OSError:
        return False
    return True


def apply_limits(spec: BenchmarkSpec) -> None:
    """Lowers this process's limits to the spec's budget (never raises a limit)."""
    prefer_oom_kill()
    if spec.device_type == DeviceKind.CPU:
        current = [
            value
            for value in resource.getrlimit(resource.RLIMIT_AS)
            if value != resource.RLIM_INFINITY
        ]
        limit = min([spec.ram_bytes, *current])
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[: spec.cpu_threads])


def _peak_ram_bytes() -> int:
    # ru_maxrss is in KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _backend(spec: BenchmarkSpec) -> tuple[ComputeBackend, Clock]:
    if spec.fake is not None:
        clock = FakeClock()
        unstable = spec.fake.behaviour == FakeBehaviour.UNSTABLE
        return FakeBackend(clock, spec.fake.compute_us, unstable), clock
    workload = WORKLOADS.get(spec.workload)
    if workload is None:
        raise BackendUnavailable("unknown workload")
    return open_backend(workload, spec.device_type, spec.device_id), time.perf_counter_ns


def run(stdin: BinaryIO, stdout: BinaryIO, stderr: BinaryIO) -> int:
    try:
        spec = BenchmarkSpec.from_bytes(stdin.read(MAX_SPEC_BYTES + 1))
    except ProtocolError as exc:
        stderr.write(f"malformed spec: {exc}\n".encode())
        return EXIT_USAGE
    apply_limits(spec)
    try:
        if spec.fake is not None:
            code = run_fault(spec.fake, spec, stdout, stderr)
            if code is not None:
                stdout.flush()
                return code
        backend, clock = _backend(spec)
        series = measure(backend, spec, clock)
        result = BenchmarkResult(
            Outcome.MEASURED,
            tuple(series),
            peak_ram_bytes=_peak_ram_bytes(),
            peak_vram_bytes=backend.peak_vram_bytes(),
        )
        code = EXIT_OK
    except BackendUnavailable as exc:
        result, code = BenchmarkResult(Outcome.FAILED, detail=str(exc)), EXIT_FAILED
    except Exception as exc:
        if is_out_of_memory(exc):
            result = BenchmarkResult(Outcome.OUT_OF_MEMORY, detail="out of memory")
            code = EXIT_OUT_OF_MEMORY
        else:
            result = BenchmarkResult(Outcome.FAILED, detail=type(exc).__name__)
            code = EXIT_FAILED
    stdout.write(result.to_bytes())
    stdout.flush()
    return code


def main(argv: Sequence[str]) -> int:
    if list(argv) == ["run"]:
        return run(sys.stdin.buffer, sys.stdout.buffer, sys.stderr.buffer)
    if list(argv) == ["probe"]:
        sys.stdout.buffer.write(probe().to_bytes())
        sys.stdout.buffer.flush()
        return EXIT_OK
    sys.stderr.write("usage: python -m sprut_worker.benchmark run|probe\n")
    return EXIT_USAGE
