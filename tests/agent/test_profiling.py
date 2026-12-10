"""Profiling (docs/node-registry.md 7; T13, T14): statistics vectors, judging a child, the handler.

The handler tests run the real benchmark child under the real supervisor
with the fake benchmark (milliseconds per run), and fault injection for OOM,
hang, crash and broken output.
"""

from __future__ import annotations

import asyncio
import signal
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import pytest

from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import profile_task_digest
from sprut_worker.agent.profiling import (
    SeriesStatistics,
    SupervisedProfileHandler,
    child_deadline_s,
    child_environment,
    judge,
    library_path,
    measured_status,
    series_statistics,
)
from sprut_worker.agent.supervisor import ChildEnd, ChildResult, Supervisor
from sprut_worker.benchmark.protocol import (
    BenchmarkResult,
    BenchmarkSpec,
    DeviceKind,
    FakeBehaviour,
    FakeSpec,
    Outcome,
    Series,
)
from tests.agent.profiles import (
    BOOT_ID,
    GIB,
    NODE_ID,
    capabilities,
    cuda,
    fixture_task,
    verified,
)
from tests.agent.test_supervisor import no_live_children
from tests.conformance import vectors

OK = registry_pb2.PROFILE_STATUS_OK
UNSTABLE = registry_pb2.PROFILE_STATUS_UNSTABLE
FAILED = registry_pb2.PROFILE_STATUS_FAILED
REJECTED = registry_pb2.PROFILE_STATUS_REJECTED
_STATUS = {"ok": OK, "unstable": UNSTABLE, "invalid": None}


# --- statistics vectors -----------------------------------------------------------------


@vectors.parametrize_cases("task-profiles/statistics.json")
def test_series_statistics(case: dict[str, Any]) -> None:
    stats = [series_statistics(samples) for samples in case["series_samples_us"]]

    expected = [
        None if e is None else SeriesStatistics(e["median_us"], e["p95_us"], e["unstable"])
        for e in case["expected"]["series"]
    ]
    assert stats == expected
    assert measured_status(stats) == _STATUS[case["expected"]["status"]]


def test_a_profile_without_series_is_not_measured() -> None:
    assert measured_status([]) is None


# --- judging a finished child -----------------------------------------------------------

SPEC = BenchmarkSpec(
    workload="mlp-fixture-v1",
    device_type=DeviceKind.CPU,
    device_id="cpu",
    cpu_threads=1,
    ram_bytes=GIB,
    microbatches=(8,),
    local_batches=(8,),
    warmup_iterations=10,
    measured_iterations=30,
)
MEASURED = BenchmarkResult(
    Outcome.MEASURED, tuple(Series(k, (1000,) * 30) for k in SPEC.series_keys())
).to_bytes()
OOM = BenchmarkResult(Outcome.OUT_OF_MEMORY).to_bytes()
FAILURE = BenchmarkResult(Outcome.FAILED, detail="no backend").to_bytes()


@pytest.mark.parametrize(
    ("child", "status", "reason"),
    [
        pytest.param(ChildResult(ChildEnd.EXITED, 0, MEASURED, b""), OK, "", id="measured"),
        pytest.param(
            ChildResult(ChildEnd.DEADLINE, -9, b"", b""),
            FAILED,
            "BENCHMARK_FAILED",
            id="hang",
        ),
        pytest.param(
            ChildResult(ChildEnd.OVERSIZE, -9, b"", b""),
            FAILED,
            "BENCHMARK_FAILED",
            id="oversize",
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, 3, OOM, b""), FAILED, "MEMORY_BUDGET", id="memory-error"
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, -signal.SIGKILL, b"", b""),
            FAILED,
            "MEMORY_BUDGET",
            id="oom-killer",
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, -signal.SIGSEGV, MEASURED, b""),
            FAILED,
            "BENCHMARK_FAILED",
            id="crash-after-output",
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, 4, MEASURED, b""),
            FAILED,
            "BENCHMARK_FAILED",
            id="non-zero-exit",
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, 0, MEASURED[:-1], b""),
            FAILED,
            "BENCHMARK_FAILED",
            id="malformed",
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, 0, b"", b""), FAILED, "BENCHMARK_FAILED", id="no-output"
        ),
        pytest.param(
            ChildResult(ChildEnd.EXITED, 0, FAILURE, b""),
            FAILED,
            "BENCHMARK_FAILED",
            id="failed-outcome",
        ),
    ],
)
def test_judge(child: ChildResult, status: int, reason: str) -> None:
    judgement = judge(child, SPEC)

    assert (judgement.status, judgement.reason_code) == (status, reason)
    assert (judgement.result is not None) == (status == OK)


def test_series_below_the_minimum_are_never_measured() -> None:
    spec = replace(SPEC, measured_iterations=29)
    raw = BenchmarkResult(
        Outcome.MEASURED, tuple(Series(k, (1000,) * 29) for k in spec.series_keys())
    ).to_bytes()

    judgement = judge(ChildResult(ChildEnd.EXITED, 0, raw, b""), spec)

    assert (judgement.status, judgement.reason_code) == (FAILED, "BENCHMARK_FAILED")


def test_child_deadline_leaves_time_to_report() -> None:
    assert child_deadline_s(120000) == 115.0
    assert child_deadline_s(1000) == 0.75


def test_child_environment_is_an_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPRUT_SECRET", "token")
    monkeypatch.setenv("PATH", "/usr/bin")

    env = child_environment(3, DeviceKind.CPU)

    assert "SPRUT_SECRET" not in env
    assert env["PATH"] == "/usr/bin"
    assert env["PYTHONPATH"] == str(library_path())
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "OMP_NUM_THREADS" not in child_environment(None, None)


# --- the handler ------------------------------------------------------------------------


class NoChild:
    """A ChildRunner that must not be used: the task is refused before measuring."""

    async def run(self, argv: Sequence[str], **kwargs: Any) -> ChildResult:
        raise AssertionError("a refused task started a child")


def _handler(
    behaviour: FakeBehaviour | None = FakeBehaviour.OK,
    caps: registry_pb2.NodeCapabilities | None = None,
    supervisor: Any = None,
) -> SupervisedProfileHandler:
    return SupervisedProfileHandler(
        caps or capabilities(registry_pb2.DEVICE_POLICY_CPU),
        supervisor or Supervisor(kill_grace_s=0.2),
        fake=None if behaviour is None else FakeSpec(behaviour, 1000),
    )


def _run(handler: SupervisedProfileHandler, task: registry_pb2.ProfileTask) -> Any:
    return asyncio.run(handler.run(verified(task)))


def test_a_fake_benchmark_gives_an_ok_profile_with_raw_samples() -> None:
    task = fixture_task()

    profile = _run(_handler(), task)

    assert (profile.status, profile.reason_code) == (OK, "")
    assert (profile.node_id, profile.boot_id, profile.request_id) == (NODE_ID, BOOT_ID, "p1")
    assert profile.benchmark_config_hash == profile_task_digest(task)
    assert (profile.device_type, profile.device_id, profile.cpu_threads) == (
        registry_pb2.DEVICE_TYPE_CPU,
        "cpu",
        1,
    )
    assert [(s.metric, s.microbatch, s.local_batch) for s in profile.series] == [
        (registry_pb2.TIMING_METRIC_COMPUTE, 8, 0),
        (registry_pb2.TIMING_METRIC_COPY, 8, 8),
        (registry_pb2.TIMING_METRIC_LOCAL_STEP, 8, 8),
        (registry_pb2.TIMING_METRIC_COPY, 8, 16),
        (registry_pb2.TIMING_METRIC_LOCAL_STEP, 8, 16),
    ]
    compute = profile.series[0]
    assert list(compute.samples_us) == [1000] * 30
    assert (compute.median_us, compute.p95_us, compute.unstable) == (1000, 1000, False)
    assert profile.peak_ram_bytes > 0
    assert profile.measured_at.seconds > 0


def test_the_cpu_fixture_is_measured_for_real() -> None:
    profile = _run(_handler(None), fixture_task(local_batches=[8]))

    assert profile.status in (OK, UNSTABLE)
    assert all(len(s.samples_us) == 30 for s in profile.series)
    assert all(s.median_us > 0 for s in profile.series)


@pytest.mark.parametrize(
    ("behaviour", "status", "reason"),
    [
        pytest.param(FakeBehaviour.UNSTABLE, UNSTABLE, "", id="unstable"),
        pytest.param(FakeBehaviour.OOM, FAILED, "MEMORY_BUDGET", id="oom"),
        pytest.param(FakeBehaviour.HANG, FAILED, "BENCHMARK_FAILED", id="hang"),
        pytest.param(FakeBehaviour.CRASH, FAILED, "BENCHMARK_FAILED", id="crash"),
        pytest.param(FakeBehaviour.EXIT, FAILED, "BENCHMARK_FAILED", id="exit"),
        pytest.param(FakeBehaviour.MALFORMED, FAILED, "BENCHMARK_FAILED", id="malformed"),
        pytest.param(FakeBehaviour.OVERSIZE, FAILED, "BENCHMARK_FAILED", id="oversize"),
        pytest.param(FakeBehaviour.ORPHAN, FAILED, "BENCHMARK_FAILED", id="orphan"),
    ],
)
def test_benchmark_faults_never_give_a_successful_profile(
    behaviour: FakeBehaviour, status: int, reason: str
) -> None:
    profile = _run(_handler(behaviour), fixture_task(deadline_ms=1000))

    assert (profile.status, profile.reason_code) == (status, reason)
    if status == FAILED:
        assert not profile.series
    assert no_live_children()


def test_the_supervisor_survives_a_hang_and_measures_the_next_task() -> None:
    supervisor = Supervisor(kill_grace_s=0.2)
    hanging = _handler(FakeBehaviour.HANG, supervisor=supervisor)
    healthy = _handler(FakeBehaviour.OK, supervisor=supervisor)

    async def scenario() -> tuple[Any, Any]:
        first = await hanging.run(verified(fixture_task(deadline_ms=1000), "p1"))
        second = await healthy.run(verified(fixture_task(), "p2"))
        return first, second

    first, second = asyncio.run(scenario())

    assert (first.status, first.reason_code) == (FAILED, "BENCHMARK_FAILED")
    assert (second.status, second.request_id) == (OK, "p2")


def test_cancelling_the_handler_ends_the_child() -> None:
    handler = _handler(FakeBehaviour.HANG)

    async def scenario() -> None:
        task = asyncio.create_task(handler.run(verified(fixture_task())))
        while no_live_children(0):
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert no_live_children()


@pytest.mark.parametrize(
    ("changes", "caps", "reason"),
    [
        pytest.param({"image_digest": "sha256:" + "b" * 64}, None, "VERSION_MISMATCH", id="image"),
        pytest.param({"task_hash": "0" * 64}, None, "VERSION_MISMATCH", id="task-hash"),
        pytest.param({"model_hash": "0" * 64}, None, "VERSION_MISMATCH", id="model-hash"),
        pytest.param({"dtype": "float32"}, None, "VERSION_MISMATCH", id="dtype"),
        pytest.param({"data_hash": "0" * 64}, None, "DATA_HASH_MISMATCH", id="data-hash"),
        pytest.param({"ram_bytes": 8 * GIB}, None, "MEMORY_BUDGET", id="ram-above-budget"),
        pytest.param({"cpu_threads": 8}, None, "MEMORY_BUDGET", id="threads-above-budget"),
        pytest.param({"device_id": "cpu:1"}, None, "DEVICE_UNAVAILABLE", id="unknown-cpu-id"),
        pytest.param(
            {
                "device_type": registry_pb2.DEVICE_TYPE_CUDA,
                "device_id": "cuda:0",
                "vram_bytes": GIB,
            },
            {"devices": [cuda()], "vram_bytes": 4 * GIB},
            "DEVICE_UNAVAILABLE",
            id="t18-cuda-task-under-cpu-policy",
        ),
    ],
)
def test_a_task_that_does_not_fit_is_rejected_before_measuring(
    changes: dict[str, object], caps: Mapping[str, Any] | None, reason: str
) -> None:
    extra = dict(caps or {})
    devices = extra.pop("devices", [])
    node = capabilities(
        registry_pb2.DEVICE_POLICY_CPU, [*devices, *capabilities().devices], **extra
    )

    profile = _run(_handler(caps=node, supervisor=NoChild()), fixture_task(**changes))

    assert (profile.status, profile.reason_code) == (REJECTED, reason)
    assert not profile.series
    assert profile.request_id == "p1"


def test_a_worker_without_image_digest_rejects_every_task() -> None:
    node = capabilities(registry_pb2.DEVICE_POLICY_CPU)
    node.worker.image_digest = ""

    profile = _run(_handler(caps=node, supervisor=NoChild()), fixture_task())

    assert (profile.status, profile.reason_code) == (REJECTED, "VERSION_MISMATCH")


def test_fixture_hashes_are_object_hashes_of_its_documents() -> None:
    from sprut_worker.agent.workloads import known_workloads

    (workload,) = known_workloads().values()
    assert workload.name == "mlp-fixture-v1"
    assert len({workload.task_hash, workload.model_hash, workload.data_hash}) == 3
