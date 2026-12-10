"""Profiling: the supervised benchmark of a ProfileTask, its TaskProfile (node-registry.md 7).

SupervisedProfileHandler is the agent's ProfileTaskHandler:

1. refuse before measuring (REJECTED, the node stays READY) when the task's
   image, workload hashes or dtype are not this worker's (VERSION_MISMATCH,
   DATA_HASH_MISMATCH) or its device does not fit the node's device policy
   and budget (section 9: DEVICE_UNAVAILABLE, MEMORY_BUDGET);
2. otherwise run ``python -m sprut_worker.benchmark run`` under the
   Supervisor with the task's limits and a deadline inside the task's
   ``deadline_ms``;
3. judge the child: a deadline, oversized or malformed output, a crash, a
   signal or a non-zero exit is FAILED with BENCHMARK_FAILED; out of memory
   (the child's MemoryError, or a SIGKILL the supervisor did not send, i.e.
   the kernel's OOM killer) is FAILED with MEMORY_BUDGET (T14); only a
   complete, valid result is measured;
4. a measured result becomes OK or UNSTABLE from the nearest-rank
   statistics of its series (vectors task-profiles/statistics.json).

Every task is measured anew in a fresh child: no timing is ever cached or
reused (T17).
"""

from __future__ import annotations

import logging
import os
import signal
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from google.protobuf.timestamp_pb2 import Timestamp

import sprut_worker
from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import VerifiedProfileTask, profile_for
from sprut_worker.agent.contract import (
    MIN_MEASURED_ITERATIONS,
    RPC_DEADLINE_MS,
    UNSTABLE_SPREAD_PERCENT,
    ReasonCode,
)
from sprut_worker.agent.devices import task_device_refusal, task_selection
from sprut_worker.agent.supervisor import ChildEnd, ChildResult, ChildRunner
from sprut_worker.agent.workloads import workload_refusal
from sprut_worker.benchmark.protocol import (
    MAX_RESULT_BYTES,
    BenchmarkResult,
    BenchmarkSpec,
    DeviceKind,
    FakeSpec,
    Metric,
    Outcome,
    ProtocolError,
)

_LOG = logging.getLogger("sprut_worker.agent")

# Environment variables the child inherits from the agent when set (no secrets
# among them); everything else in its environment is set explicitly.
_INHERITED_ENV: Final = (
    "PATH",
    "LD_LIBRARY_PATH",
    "TMPDIR",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
)
_THREAD_ENV: Final = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_METRICS: Final = {
    Metric.COMPUTE: registry_pb2.TIMING_METRIC_COMPUTE,
    Metric.COPY: registry_pb2.TIMING_METRIC_COPY,
    Metric.LOCAL_STEP: registry_pb2.TIMING_METRIC_LOCAL_STEP,
}


# --- statistics -----------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesStatistics:
    median_us: int
    p95_us: int
    unstable: bool


def nearest_rank(ordered: Sequence[int], percent: int) -> int:
    """The sample at index ceil(n * percent / 100) - 1 of ascending ``ordered``."""
    return ordered[-(-len(ordered) * percent // 100) - 1]


def series_statistics(samples: Sequence[int]) -> SeriesStatistics | None:
    """Nearest-rank median and p95 and the 20 % spread rule; None below 30 samples."""
    if len(samples) < MIN_MEASURED_ITERATIONS:
        return None
    ordered = sorted(samples)
    median = nearest_rank(ordered, 50)
    p95 = nearest_rank(ordered, 95)
    return SeriesStatistics(
        median_us=median,
        p95_us=p95,
        unstable=100 * (p95 - median) > UNSTABLE_SPREAD_PERCENT * median,
    )


def measured_status(
    statistics: Sequence[SeriesStatistics | None],
) -> registry_pb2.ProfileStatus.ValueType | None:
    """OK, UNSTABLE when any series is, or None when a series is too short (invalid)."""
    if not statistics or any(s is None for s in statistics):
        return None
    if any(s is not None and s.unstable for s in statistics):
        return registry_pb2.PROFILE_STATUS_UNSTABLE
    return registry_pb2.PROFILE_STATUS_OK


# --- the child --------------------------------------------------------------------------


def library_path() -> Path:
    """The directory that holds the sprut_worker package (the child's PYTHONPATH)."""
    return Path(sprut_worker.__file__).resolve().parent.parent


def benchmark_argv(command: str) -> list[str]:
    # -P: no script or working directory on sys.path; -s: no user site-packages.
    return [sys.executable, "-P", "-s", "-m", "sprut_worker.benchmark", command]


def child_environment(cpu_threads: int | None, device_type: DeviceKind | None) -> dict[str, str]:
    """The whole environment of a benchmark child: a small allowlist, never the agent's."""
    env = {name: os.environ[name] for name in _INHERITED_ENV if name in os.environ}
    env.update(
        {
            "PYTHONPATH": str(library_path()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONUTF8": "1",
            "LANG": "C.UTF-8",
        }
    )
    if cpu_threads is not None:
        env.update({name: str(cpu_threads) for name in _THREAD_ENV})
    if device_type == DeviceKind.CPU:
        # A CPU profile never touches a GPU.
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def child_deadline_s(deadline_ms: int) -> float:
    """The child's share of the task deadline: the rest leaves time to report the result."""
    reserve_ms = min(RPC_DEADLINE_MS, deadline_ms // 4)
    return (deadline_ms - reserve_ms) / 1000


@dataclass(frozen=True)
class Judgement:
    status: registry_pb2.ProfileStatus.ValueType
    reason_code: str
    detail: str
    result: BenchmarkResult | None = None


def judge(child: ChildResult, spec: BenchmarkSpec) -> Judgement:
    """What a finished child means for the profile (T14: never successful unless complete)."""
    failed = registry_pb2.PROFILE_STATUS_FAILED
    if child.end == ChildEnd.DEADLINE:
        return Judgement(failed, ReasonCode.BENCHMARK_FAILED, "deadline passed")
    if child.end == ChildEnd.OVERSIZE:
        return Judgement(failed, ReasonCode.BENCHMARK_FAILED, "output above its limit")
    try:
        result: BenchmarkResult | None = BenchmarkResult.from_bytes(child.stdout, spec)
    except ProtocolError as exc:
        result, malformed = None, str(exc)
    else:
        malformed = ""
    if result is not None and result.outcome == Outcome.OUT_OF_MEMORY:
        return Judgement(failed, ReasonCode.MEMORY_BUDGET, "out of memory")
    if child.returncode == -signal.SIGKILL:
        return Judgement(failed, ReasonCode.MEMORY_BUDGET, "killed by SIGKILL (out of memory)")
    if child.returncode != 0:
        return Judgement(failed, ReasonCode.BENCHMARK_FAILED, f"exit {child.returncode}")
    if result is None:
        return Judgement(failed, ReasonCode.BENCHMARK_FAILED, f"malformed result: {malformed}")
    if result.outcome != Outcome.MEASURED:
        return Judgement(failed, ReasonCode.BENCHMARK_FAILED, result.detail or result.outcome)
    status = measured_status([series_statistics(s.samples_us) for s in result.series])
    if status is None:
        return Judgement(failed, ReasonCode.BENCHMARK_FAILED, "a series is too short")
    return Judgement(status, "", "", result)


def measured_profile(
    command: VerifiedProfileTask, judgement: Judgement, measured_at: Timestamp
) -> registry_pb2.TaskProfile:
    profile = profile_for(command, judgement.status, judgement.reason_code, measured_at)
    result = judgement.result
    if result is None:
        return profile
    for series in result.series:
        stats = series_statistics(series.samples_us)
        if stats is None:  # pragma: no cover - judge() refused short series
            raise ValueError("a measured series is too short")
        profile.series.append(
            registry_pb2.TimingSeries(
                metric=_METRICS[series.key.metric],
                microbatch=series.key.microbatch,
                local_batch=series.key.local_batch,
                samples_us=series.samples_us,
                median_us=stats.median_us,
                p95_us=stats.p95_us,
                unstable=stats.unstable,
            )
        )
    profile.peak_ram_bytes = result.peak_ram_bytes
    profile.peak_vram_bytes = result.peak_vram_bytes
    return profile


# --- the handler ------------------------------------------------------------------------


def _wall_time() -> Timestamp:
    stamp = Timestamp()
    stamp.GetCurrentTime()
    return stamp


class SupervisedProfileHandler:
    """ProfileTaskHandler that runs each benchmark as a supervised child process."""

    def __init__(
        self,
        capabilities: registry_pb2.NodeCapabilities,
        supervisor: ChildRunner,
        *,
        fake: FakeSpec | None = None,
        wall_time: Callable[[], Timestamp] = _wall_time,
    ) -> None:
        self._capabilities = capabilities
        self._supervisor = supervisor
        self._fake = fake
        self._wall_time = wall_time

    async def run(self, command: VerifiedProfileTask) -> registry_pb2.TaskProfile:
        task = command.task
        # The explicit reason of the device choice (T16), logged with the outcome.
        selection = task_selection(task, self._capabilities).explain()
        workload, refusal = workload_refusal(task, self._capabilities.worker.image_digest)
        if refusal is None:
            refusal = task_device_refusal(task, self._capabilities)
        if refusal is not None or workload is None:
            reason = refusal or ReasonCode.VERSION_MISMATCH
            self._event("profile refused", command, reason_code=reason, selection=selection)
            return profile_for(
                command, registry_pb2.PROFILE_STATUS_REJECTED, reason, self._wall_time()
            )
        cuda = task.device_type == registry_pb2.DEVICE_TYPE_CUDA
        device_type = DeviceKind.CUDA if cuda else DeviceKind.CPU
        spec = BenchmarkSpec(
            workload=workload.name,
            device_type=device_type,
            device_id=task.device_id,
            cpu_threads=task.cpu_threads,
            ram_bytes=task.ram_bytes,
            microbatches=tuple(task.microbatches),
            local_batches=tuple(task.local_batches),
            warmup_iterations=task.warmup_iterations,
            measured_iterations=task.measured_iterations,
            fake=self._fake,
        )
        child = await self._supervisor.run(
            benchmark_argv("run"),
            stdin=spec.to_bytes(),
            env=child_environment(task.cpu_threads, device_type),
            deadline_s=child_deadline_s(task.deadline_ms),
            output_limit=MAX_RESULT_BYTES,
        )
        judgement = judge(child, spec)
        self._event(
            "profile measured" if judgement.result is not None else "benchmark failed",
            command,
            selection=selection,
            status=registry_pb2.ProfileStatus.Name(judgement.status),
            reason_code=judgement.reason_code,
            detail=judgement.detail,
            end=child.end,
            returncode=child.returncode,
            stderr=child.stderr_tail[-1024:].decode("utf-8", "replace")
            if judgement.result is None
            else "",
        )
        return measured_profile(command, judgement, self._wall_time())

    def _event(self, event: str, command: VerifiedProfileTask, **fields: object) -> None:
        _LOG.log(
            logging.INFO if event == "profile measured" else logging.WARNING,
            event,
            extra={
                "fields": {
                    "node_id": command.node_id,
                    "boot_id": command.boot_id,
                    "request_id": command.request_id,
                    **fields,
                }
            },
        )
