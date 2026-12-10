"""T16/T18 through the profile handler (docs/node-registry.md 9), not only the pure selector.

SupervisedProfileHandler gets NodeCapabilities with the probed devices and a
ProfileTask; the child runner records what would be measured (the spec on
stdin and the environment) and runs the real fake-benchmark child. ``auto``
without a usable CUDA measures the CPU and logs why; ``cuda`` without a usable
CUDA is DEVICE_UNAVAILABLE and never falls back to the CPU; ``cpu`` with a GPU
measures the CPU with CUDA hidden; capabilities list only probed devices.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sprut.v1 import registry_pb2
from sprut_worker.agent.app import capabilities_for
from sprut_worker.agent.config import parse_config
from sprut_worker.agent.profiling import SupervisedProfileHandler
from sprut_worker.agent.supervisor import ChildResult, Supervisor
from sprut_worker.benchmark.protocol import (
    BenchmarkSpec,
    DeviceKind,
    FakeBehaviour,
    FakeSpec,
    GlooCheck,
    ProbedDevice,
    ProbeResult,
)
from tests.agent.pki import NODE_ID
from tests.agent.profiles import GIB, capabilities, cpu, cuda, fixture_task, verified
from tests.agent.test_app import BOOT_ID, _document
from tests.agent.test_profiling import NoChild

OK = registry_pb2.PROFILE_STATUS_OK
REJECTED = registry_pb2.PROFILE_STATUS_REJECTED
AUTO = registry_pb2.DEVICE_POLICY_AUTO
CPU_POLICY = registry_pb2.DEVICE_POLICY_CPU
CUDA_POLICY = registry_pb2.DEVICE_POLICY_CUDA
CUDA_TASK = {"device_type": registry_pb2.DEVICE_TYPE_CUDA, "device_id": "cuda:0", "vram_bytes": GIB}


@dataclass
class RecordingRunner:
    """Records the benchmark spec and environment of each child, then runs it for real."""

    inner: Supervisor = field(default_factory=lambda: Supervisor(kill_grace_s=0.2))
    specs: list[BenchmarkSpec] = field(default_factory=list)
    envs: list[dict[str, str]] = field(default_factory=list)

    async def run(
        self,
        argv: Sequence[str],
        *,
        stdin: bytes,
        env: Mapping[str, str],
        deadline_s: float,
        output_limit: int,
    ) -> ChildResult:
        self.specs.append(BenchmarkSpec.from_bytes(stdin))
        self.envs.append(dict(env))
        return await self.inner.run(
            argv, stdin=stdin, env=env, deadline_s=deadline_s, output_limit=output_limit
        )


def _profile(
    node: registry_pb2.NodeCapabilities, task: registry_pb2.ProfileTask, runner: Any
) -> registry_pb2.TaskProfile:
    handler = SupervisedProfileHandler(node, runner, fake=FakeSpec(FakeBehaviour.OK, 1000))
    return asyncio.run(handler.run(verified(task)))


class Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def selection(self, message: str) -> str:
        """The ``selection`` field of the one event ``message``."""
        (record,) = [r for r in self.records if r.getMessage() == message]
        selection: str = record.fields["selection"]  # type: ignore[attr-defined]
        return selection


@pytest.fixture
def events() -> Iterator[Records]:
    """The agent's events, captured on its own logger.

    Not caplog: ``sprut-worker agent`` (run by the CLI tests) stops the
    ``sprut_worker`` logger from propagating to the root logger.
    """
    logger = logging.getLogger("sprut_worker.agent")
    records = Records()
    level = logger.level
    logger.addHandler(records)
    logger.setLevel(logging.INFO)
    try:
        yield records
    finally:
        logger.removeHandler(records)
        logger.setLevel(level)


@pytest.mark.parametrize(
    ("devices", "selection"),
    [
        pytest.param([], "measure cpu", id="no-nvidia"),
        pytest.param(
            [cuda(available=False)],
            "measure cpu; cuda excluded: CUDA_UNAVAILABLE",
            id="nvidia-without-usable-cuda",
        ),
    ],
)
def test_t16_auto_without_usable_cuda_measures_the_cpu_and_logs_why(
    events: Records, devices: list[registry_pb2.Device], selection: str
) -> None:
    runner = RecordingRunner()

    profile = _profile(capabilities(AUTO, [cpu(), *devices]), fixture_task(), runner)

    assert (profile.status, profile.reason_code) == (OK, "")
    assert (profile.device_type, profile.device_id) == (registry_pb2.DEVICE_TYPE_CPU, "cpu")
    assert [s.device_type for s in runner.specs] == [DeviceKind.CPU]
    assert runner.envs[0]["CUDA_VISIBLE_DEVICES"] == ""
    assert events.selection("profile measured") == selection


@pytest.mark.parametrize(
    "devices",
    [pytest.param([], id="no-nvidia"), pytest.param([cuda(available=False)], id="unusable-cuda")],
)
def test_t16_auto_never_measures_a_phantom_gpu(devices: list[registry_pb2.Device]) -> None:
    node = capabilities(AUTO, [cpu(), *devices], vram_bytes=4 * GIB)

    profile = _profile(node, fixture_task(**CUDA_TASK), NoChild())

    assert (profile.status, profile.reason_code) == (REJECTED, "DEVICE_UNAVAILABLE")
    assert not profile.series


@pytest.mark.parametrize(
    "devices",
    [pytest.param([], id="no-nvidia"), pytest.param([cuda(available=False)], id="unusable-cuda")],
)
@pytest.mark.parametrize(
    "task",
    [
        pytest.param(CUDA_TASK, id="cuda-task"),
        pytest.param({}, id="cpu-task-no-fallback"),
    ],
)
def test_t18_explicit_cuda_without_usable_cuda_is_device_unavailable_without_cpu_fallback(
    events: Records,
    devices: list[registry_pb2.Device],
    task: dict[str, object],
) -> None:
    node = capabilities(CUDA_POLICY, [cpu(), *devices], vram_bytes=4 * GIB)

    profile = _profile(node, fixture_task(**task), NoChild())

    assert (profile.status, profile.reason_code) == (REJECTED, "DEVICE_UNAVAILABLE")
    assert not profile.series
    assert events.selection("profile refused").startswith("measure nothing")


@pytest.mark.parametrize("policy", [CPU_POLICY, AUTO], ids=["cpu-policy", "auto-policy"])
def test_cpu_task_on_a_node_with_a_usable_gpu_is_measured_on_the_cpu(
    policy: registry_pb2.DevicePolicy.ValueType,
) -> None:
    runner = RecordingRunner()
    node = capabilities(policy, [cpu(), cuda(available=True)], vram_bytes=4 * GIB)

    profile = _profile(node, fixture_task(), runner)

    assert (profile.status, profile.device_type) == (OK, registry_pb2.DEVICE_TYPE_CPU)
    (spec,) = runner.specs
    assert (spec.device_type, spec.device_id) == (DeviceKind.CPU, "cpu")
    # The GPU is hidden from the CPU benchmark child.
    assert runner.envs[0]["CUDA_VISIBLE_DEVICES"] == ""


def test_cpu_policy_never_measures_a_cuda_task_even_with_a_usable_gpu() -> None:
    node = capabilities(CPU_POLICY, [cpu(), cuda(available=True)], vram_bytes=4 * GIB)

    profile = _profile(node, fixture_task(**CUDA_TASK), NoChild())

    assert (profile.status, profile.reason_code) == (REJECTED, "DEVICE_UNAVAILABLE")


def test_t16_capabilities_without_nvidia_list_only_the_cpu(tmp_path: Path) -> None:
    config = parse_config(_document(tmp_path))
    probe = ProbeResult(
        devices=(ProbedDevice(DeviceKind.CPU, "cpu", available=True),),
        gloo=GlooCheck(evaluated=False, passed=False),
    )

    node = capabilities_for(config, NODE_ID, BOOT_ID, probe)

    assert [(d.device_type, d.device_id, d.available) for d in node.devices] == [
        (registry_pb2.DEVICE_TYPE_CPU, "cpu", True)
    ]
