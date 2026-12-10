"""CUDA events vs synchronized wall clock on a warmed compute workload (T15).

A GPU workload is enqueued asynchronously: wall-clock time taken around the
enqueue alone measures the enqueue, not the work. The check times the same
warmed workload three ways:

- CUDA events recorded on the stream before and after it (device time);
- wall clock with ``synchronize`` before both time points (the method
  ``measure`` uses);
- wall clock without the final ``synchronize`` (enqueue only).

The synchronized wall clock must agree with the events within
AGREEMENT_PERCENT (20 %, 08-STAGE-1-DISCOVERY T15) on the medians; a wall
clock more than that below the event time is an enqueue-only measurement and
is reported as such. The real run needs a CUDA machine (hardware check for
later); tests use the fake GPU of this module's port (sprut_worker.benchmark.fake).
"""

from __future__ import annotations

import importlib
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

AGREEMENT_PERCENT = 20

# A monotonic host clock in nanoseconds.
Clock = Callable[[], int]


class GpuTimingBackend(Protocol):
    def run(self) -> None:
        """Enqueues one iteration of the compute workload (returns before it finishes)."""

    def synchronize(self) -> None:
        """Waits until every enqueued operation has finished."""

    def record_event(self) -> object:
        """Records a timing event on the workload's stream."""

    def elapsed_us(self, start: object, end: object) -> float:
        """Device time between two recorded events (after they completed)."""


class Verdict(StrEnum):
    AGREE = "agree"
    # The wall clock is far below the device time: it did not wait for the work.
    ENQUEUE_ONLY = "enqueue_only"
    DISAGREE = "disagree"


def classify(wall_us: float, event_us: float) -> Verdict:
    """How a wall-clock measurement relates to the CUDA-event time of the same work."""
    if event_us <= 0:
        return Verdict.DISAGREE
    if abs(wall_us - event_us) * 100 <= AGREEMENT_PERCENT * event_us:
        return Verdict.AGREE
    if wall_us < event_us:
        return Verdict.ENQUEUE_ONLY
    return Verdict.DISAGREE


@dataclass(frozen=True)
class TimingCheck:
    """Medians in microseconds and the verdicts of both wall-clock methods."""

    event_us: float
    synchronized_wall_us: float
    enqueue_wall_us: float
    synchronized: Verdict
    unsynchronized: Verdict

    @property
    def passed(self) -> bool:
        """The synchronized wall clock agrees with the events (T15 acceptance)."""
        return self.synchronized == Verdict.AGREE


def check_gpu_timing(
    backend: GpuTimingBackend, clock: Clock, warmup: int, iterations: int
) -> TimingCheck:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    for _ in range(warmup):
        backend.run()
    backend.synchronize()
    events: list[float] = []
    synchronized: list[float] = []
    enqueue: list[float] = []
    for _ in range(iterations):
        backend.synchronize()
        start_event = backend.record_event()
        backend.run()
        end_event = backend.record_event()
        backend.synchronize()
        events.append(backend.elapsed_us(start_event, end_event))

        backend.synchronize()
        start = clock()
        backend.run()
        backend.synchronize()
        synchronized.append((clock() - start) / 1000)

        backend.synchronize()
        start = clock()
        backend.run()
        enqueue.append((clock() - start) / 1000)
        backend.synchronize()
    event_us = statistics.median(events)
    synchronized_us = statistics.median(synchronized)
    enqueue_us = statistics.median(enqueue)
    return TimingCheck(
        event_us=event_us,
        synchronized_wall_us=synchronized_us,
        enqueue_wall_us=enqueue_us,
        synchronized=classify(synchronized_us, event_us),
        unsynchronized=classify(enqueue_us, event_us),
    )


class TorchCudaTiming:
    """GpuTimingBackend on torch CUDA events (needs torch and a CUDA device; not in S1)."""

    def __init__(self, workload: Callable[[], None], device_id: str) -> None:
        try:
            self._torch: Any = importlib.import_module("torch")
        except ImportError:
            raise RuntimeError("torch is not installed in the worker") from None
        self._device = self._torch.device(device_id)
        self._workload = workload

    def run(self) -> None:
        self._workload()

    def synchronize(self) -> None:
        self._torch.cuda.synchronize(self._device)

    def record_event(self) -> object:
        event = self._torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def elapsed_us(self, start: object, end: object) -> float:
        # torch reports milliseconds.
        return float(start.elapsed_time(end)) * 1000  # type: ignore[attr-defined]
