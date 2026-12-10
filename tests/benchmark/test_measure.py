"""Timed iterations: series layout, warmup excluded, local steps in microbatches."""

from __future__ import annotations

import time
from dataclasses import replace

from sprut_worker.agent.profiling import series_statistics
from sprut_worker.benchmark.backends import PurePythonMlp
from sprut_worker.benchmark.fake import FakeBackend, FakeClock
from sprut_worker.benchmark.measure import elapsed_us, measure
from sprut_worker.benchmark.protocol import BenchmarkSpec, DeviceKind, Metric
from sprut_worker.benchmark.workloads import MLP_FIXTURE

SPEC = BenchmarkSpec(
    workload=MLP_FIXTURE.name,
    device_type=DeviceKind.CPU,
    device_id="cpu",
    cpu_threads=1,
    ram_bytes=1 << 30,
    microbatches=(8, 16),
    local_batches=(8, 24),
    warmup_iterations=10,
    measured_iterations=30,
)


class CountingBackend(FakeBackend):
    def __init__(self, clock: FakeClock) -> None:
        super().__init__(clock, compute_us=800)
        self.computed: list[int] = []
        self.steps = 0

    def compute(self, examples: int) -> None:
        self.computed.append(examples)
        super().compute(examples)

    def step(self) -> None:
        self.steps += 1
        super().step()


def test_series_hold_the_measured_samples_of_each_key() -> None:
    clock = FakeClock()

    series = measure(FakeBackend(clock, compute_us=800), SPEC, clock)

    assert [s.key for s in series] == SPEC.series_keys()
    samples = {(s.key.metric, s.key.microbatch, s.key.local_batch): s.samples_us for s in series}
    assert all(len(v) == 30 for v in samples.values())
    assert set(samples[(Metric.COMPUTE, 8, 0)]) == {800}
    assert set(samples[(Metric.COMPUTE, 16, 0)]) == {1600}
    assert set(samples[(Metric.COPY, 8, 24)]) == {80}
    # A local step: its microbatches, the copies and the optimizer step (transfers included).
    assert set(samples[(Metric.LOCAL_STEP, 8, 8)]) == {800 + 80 + 40}
    assert set(samples[(Metric.LOCAL_STEP, 8, 24)]) == {3 * 800 + 80 + 40}
    assert set(samples[(Metric.LOCAL_STEP, 16, 24)]) == {1600 + 800 + 80 + 40}


def test_warmup_runs_but_is_never_recorded() -> None:
    clock = FakeClock()
    backend = CountingBackend(clock)
    spec = replace(SPEC, microbatches=(16,), local_batches=(24,))

    measure(backend, spec, clock)

    # 40 forward/backward passes of 16, then 40 local steps of 16 + 8 examples.
    assert backend.computed == [16] * 40 + [16, 8] * 40
    assert backend.steps == 80


def test_samples_are_whole_microseconds_rounded_up() -> None:
    assert elapsed_us(0, 1) == 1
    assert elapsed_us(0, 1000) == 1
    assert elapsed_us(0, 1001) == 2
    assert elapsed_us(5, 5) == 0


def test_fake_unstable_backend_gives_unstable_compute_series() -> None:
    clock = FakeClock()
    spec = replace(SPEC, microbatches=(8,), local_batches=(8,))

    series = measure(FakeBackend(clock, compute_us=1000, unstable=True), spec, clock)

    stats = series_statistics(series[0].samples_us)
    assert stats is not None
    assert stats.unstable


def test_pure_python_mlp_is_measured_on_the_real_clock() -> None:
    spec = replace(SPEC, microbatches=(8,), local_batches=(16,))

    series = measure(PurePythonMlp(MLP_FIXTURE), spec, time.perf_counter_ns)

    assert [s.key for s in series] == spec.series_keys()
    compute, _, step = series
    assert all(sample > 0 for sample in compute.samples_us)
    # A local step of 16 examples does at least the work of one microbatch of 8.
    assert min(step.samples_us) > 0
    assert sorted(step.samples_us)[15] > sorted(compute.samples_us)[15]


def test_pure_python_mlp_training_is_deterministic() -> None:
    first, second = PurePythonMlp(MLP_FIXTURE), PurePythonMlp(MLP_FIXTURE)
    for backend in (first, second):
        backend.compute(8)
        backend.copy()
        backend.step()

    assert first.state() == second.state()
    untouched = PurePythonMlp(MLP_FIXTURE)
    assert untouched.state() != first.state()
