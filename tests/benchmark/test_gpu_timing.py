"""T15: CUDA events vs synchronized wall clock, and detection of enqueue-only timing (fake GPU)."""

from __future__ import annotations

import pytest

from sprut_worker.benchmark.fake import FakeClock, FakeGpu
from sprut_worker.benchmark.gpu_timing import Verdict, check_gpu_timing, classify


def test_synchronized_wall_clock_agrees_with_events_and_enqueue_only_is_detected() -> None:
    clock = FakeClock()
    gpu = FakeGpu(clock, kernel_us=5000, enqueue_us=40)

    check = check_gpu_timing(gpu, clock, warmup=5, iterations=20)

    assert check.event_us == 5000
    # The host time of the enqueue overlaps the kernel: the wall clock sees the kernel.
    assert check.synchronized_wall_us == 5000
    assert check.synchronized == Verdict.AGREE
    assert check.passed
    assert check.enqueue_wall_us == 40
    assert check.unsynchronized == Verdict.ENQUEUE_ONLY


def test_a_synchronize_that_does_not_wait_is_caught() -> None:
    clock = FakeClock()
    gpu = FakeGpu(clock, kernel_us=5000, enqueue_us=40, broken_synchronize=True)

    check = check_gpu_timing(gpu, clock, warmup=5, iterations=20)

    assert check.synchronized == Verdict.ENQUEUE_ONLY
    assert not check.passed


@pytest.mark.parametrize(
    ("slower", "verdict"),
    [
        pytest.param(20, Verdict.AGREE, id="events-20-percent-apart-agree"),
        pytest.param(30, Verdict.ENQUEUE_ONLY, id="wall-30-percent-below-events"),
    ],
)
def test_agreement_is_within_20_percent(slower: int, verdict: Verdict) -> None:
    clock = FakeClock()
    gpu = FakeGpu(clock, kernel_us=1000, enqueue_us=10, events_slower_percent=slower)

    check = check_gpu_timing(gpu, clock, warmup=1, iterations=5)

    assert check.synchronized == verdict


@pytest.mark.parametrize(
    ("wall", "events", "verdict"),
    [
        (1000, 1000, Verdict.AGREE),
        (1200, 1000, Verdict.AGREE),
        (800, 1000, Verdict.AGREE),
        (1201, 1000, Verdict.DISAGREE),
        (799, 1000, Verdict.ENQUEUE_ONLY),
        (10, 1000, Verdict.ENQUEUE_ONLY),
        (10, 0, Verdict.DISAGREE),
    ],
)
def test_classify(wall: float, events: float, verdict: Verdict) -> None:
    assert classify(wall, events) == verdict


def test_warmup_runs_before_any_timing() -> None:
    clock = FakeClock()
    gpu = FakeGpu(clock, kernel_us=100, enqueue_us=1)

    check_gpu_timing(gpu, clock, warmup=3, iterations=1)

    # 3 warmup runs, then one run per method.
    assert clock.now_ns == 6 * 100 * 1000


def test_iterations_must_be_positive() -> None:
    clock = FakeClock()
    with pytest.raises(ValueError, match="iterations"):
        check_gpu_timing(FakeGpu(clock, 1, 1), clock, warmup=0, iterations=0)
