"""The fake benchmark: a fake backend on a fake clock, and the faults T14 needs.

Selected only by the ``fake`` member of the spec, which the agent sets only
when its own configuration has ``test_mode.fake_benchmark`` (never from a
coordinator command). OK and UNSTABLE run the real ``measure`` loop on a
FakeBackend that advances a FakeClock, so the samples are deterministic and
the run takes milliseconds. The faults run after the child applied its
limits, so OOM is a real MemoryError under RLIMIT_AS where one is set.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from typing import BinaryIO, NoReturn

from sprut_worker.benchmark.protocol import (
    EXIT_FAILED,
    EXIT_OK,
    MAX_RESULT_BYTES,
    BenchmarkSpec,
    FakeBehaviour,
    FakeSpec,
)

# Every UNSTABLE_EVERY-th forward/backward takes half as long again.
UNSTABLE_EVERY = 5


class FakeClock:
    """A monotonic nanosecond clock that only moves when told to."""

    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns

    def advance_us(self, microseconds: int) -> None:
        self.now_ns += microseconds * 1000


class FakeBackend:
    """A ComputeBackend that spends fake time: compute_us per 8 examples, copy and step less."""

    def __init__(self, clock: FakeClock, compute_us: int, unstable: bool = False) -> None:
        self._clock = clock
        self._compute_us = compute_us
        self._unstable = unstable
        self._computes = 0

    def compute(self, examples: int) -> None:
        duration = max(1, self._compute_us * examples // 8)
        if self._unstable and self._computes % UNSTABLE_EVERY == 0:
            duration = duration * 3 // 2
        self._computes += 1
        self._clock.advance_us(duration)

    def copy(self) -> None:
        self._clock.advance_us(max(1, self._compute_us // 10))

    def step(self) -> None:
        self._clock.advance_us(max(1, self._compute_us // 20))

    def synchronize(self) -> None:
        return None

    def peak_vram_bytes(self) -> int:
        return 0


class FakeGpu:
    """A GpuTimingBackend: one in-order stream on a FakeClock (T15 tests).

    ``run`` costs the host ``enqueue_us`` and queues ``kernel_us`` of device
    work; an event completes when the stream reaches it; ``synchronize``
    moves the host clock to the end of the queued work, unless
    ``broken_synchronize`` makes it return at once (a measurement that only
    sees the enqueue).
    """

    def __init__(
        self,
        clock: FakeClock,
        kernel_us: int,
        enqueue_us: int,
        broken_synchronize: bool = False,
        events_slower_percent: int = 0,
    ) -> None:
        self._clock = clock
        self._kernel_ns = kernel_us * 1000
        self._enqueue_us = enqueue_us
        self._broken = broken_synchronize
        self._events_slower = events_slower_percent
        self._free_at_ns = 0

    def run(self) -> None:
        start = max(self._clock.now_ns, self._free_at_ns)
        self._free_at_ns = start + self._kernel_ns
        self._clock.advance_us(self._enqueue_us)

    def synchronize(self) -> None:
        if not self._broken:
            self._clock.now_ns = max(self._clock.now_ns, self._free_at_ns)

    def record_event(self) -> object:
        return max(self._clock.now_ns, self._free_at_ns)

    def elapsed_us(self, start: object, end: object) -> float:
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("not events of this fake")
        return (end - start) / 1000 * (100 + self._events_slower) / 100


def _hang() -> NoReturn:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        time.sleep(3600)


def _orphan(stderr: BinaryIO) -> None:
    """Leaves a grandchild that ignores SIGTERM in the child's process group."""
    grandchild = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    stderr.write(f"grandchild {grandchild.pid}\n".encode())
    stderr.flush()


def run_fault(
    fake: FakeSpec, spec: BenchmarkSpec, stdout: BinaryIO, stderr: BinaryIO
) -> int | None:
    """Runs a fault of ``fake``; the child's exit code, or None to measure (OK, UNSTABLE)."""
    behaviour = fake.behaviour
    if behaviour in (FakeBehaviour.OK, FakeBehaviour.UNSTABLE):
        return None
    if behaviour == FakeBehaviour.OOM:
        # Above the RLIMIT_AS of the child: MemoryError without touching the memory.
        block = bytearray(spec.ram_bytes + (1 << 30))
        del block
        raise MemoryError("the fake allocation succeeded without an address-space limit")
    if behaviour == FakeBehaviour.HANG:
        _hang()
    if behaviour == FakeBehaviour.CRASH:
        os.abort()
    if behaviour == FakeBehaviour.EXIT:
        return EXIT_FAILED
    if behaviour == FakeBehaviour.MALFORMED:
        stdout.write(b'{"protocol": 1, "outcome": "measured"')
        return EXIT_OK
    if behaviour == FakeBehaviour.OVERSIZE:
        chunk = b" " * 65536
        for _ in range(MAX_RESULT_BYTES // len(chunk) + 2):
            stdout.write(chunk)
        return EXIT_OK
    _orphan(stderr)
    return EXIT_FAILED
