"""Timed iterations of one benchmark spec (docs/node-registry.md 7, Series and statistics).

Per microbatch m: ``warmup_iterations`` untimed forward/backward passes,
then ``measured_iterations`` timed ones (COMPUTE). Per local batch n: warmup
local steps, then measured ones; a local step is n examples in microbatches
of m (the last one smaller when m does not divide n), the device <-> CPU
buffer copies (COPY, timed on their own) and the optimizer step; LOCAL_STEP
is the whole step, transfers included. Every time point is taken after
``synchronize``. Samples are whole microseconds, rounded up, in measurement
order; warmup is never recorded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

from sprut_worker.benchmark.backends import ComputeBackend
from sprut_worker.benchmark.protocol import BenchmarkSpec, Metric, Series, SeriesKey

# A monotonic clock in nanoseconds (time.perf_counter_ns in the child).
Clock = Callable[[], int]


def elapsed_us(start_ns: int, end_ns: int) -> int:
    return -(-(end_ns - start_ns) // 1000)


def _microbatches(local_batch: int, microbatch: int) -> Iterator[int]:
    left = local_batch
    while left > 0:
        size = min(microbatch, left)
        yield size
        left -= size


def _timed_compute(backend: ComputeBackend, microbatch: int, clock: Clock) -> int:
    backend.synchronize()
    start = clock()
    backend.compute(microbatch)
    backend.synchronize()
    end = clock()
    backend.step()
    return elapsed_us(start, end)


def _local_step(
    backend: ComputeBackend, microbatch: int, local_batch: int, clock: Clock
) -> tuple[int, int]:
    """One local step: (COPY, LOCAL_STEP) in microseconds."""
    backend.synchronize()
    start = clock()
    for size in _microbatches(local_batch, microbatch):
        backend.compute(size)
    backend.synchronize()
    copy_start = clock()
    backend.copy()
    backend.synchronize()
    copy_end = clock()
    backend.step()
    backend.synchronize()
    end = clock()
    return elapsed_us(copy_start, copy_end), elapsed_us(start, end)


def measure(backend: ComputeBackend, spec: BenchmarkSpec, clock: Clock) -> list[Series]:
    """The series of ``spec`` in the order of BenchmarkSpec.series_keys."""
    series: list[Series] = []
    for microbatch in spec.microbatches:
        for _ in range(spec.warmup_iterations):
            _timed_compute(backend, microbatch, clock)
        compute = tuple(
            _timed_compute(backend, microbatch, clock) for _ in range(spec.measured_iterations)
        )
        series.append(Series(SeriesKey(Metric.COMPUTE, microbatch), compute))
        for local_batch in spec.local_batches:
            for _ in range(spec.warmup_iterations):
                _local_step(backend, microbatch, local_batch, clock)
            steps = [
                _local_step(backend, microbatch, local_batch, clock)
                for _ in range(spec.measured_iterations)
            ]
            series.append(
                Series(SeriesKey(Metric.COPY, microbatch, local_batch), tuple(c for c, _ in steps))
            )
            series.append(
                Series(
                    SeriesKey(Metric.LOCAL_STEP, microbatch, local_batch),
                    tuple(s for _, s in steps),
                )
            )
    return series
