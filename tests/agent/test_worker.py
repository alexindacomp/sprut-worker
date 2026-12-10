"""The worker probe in a supervised child and its failure modes."""

from __future__ import annotations

import asyncio
import importlib.metadata
from collections.abc import Sequence
from typing import Any

import pytest

from sprut.v1 import registry_pb2
from sprut_worker.agent.supervisor import ChildEnd, ChildResult, Supervisor
from sprut_worker.agent.worker import apply_probe, probe_worker
from sprut_worker.benchmark.protocol import DeviceKind


def test_the_probe_child_verifies_the_cpu_and_passes_the_real_gloo_check() -> None:
    probe = asyncio.run(probe_worker(Supervisor(kill_grace_s=0.2), deadline_s=60))

    cpu = probe.devices[0]
    assert (cpu.device_type, cpu.device_id, cpu.available) == (DeviceKind.CPU, "cpu", True)
    # The dev container has the CPU-only torch and no NVIDIA device.
    assert [d.device_type for d in probe.devices] == [DeviceKind.CPU]
    assert (probe.gloo.evaluated, probe.gloo.passed) == (True, True)


class Canned:
    def __init__(self, result: ChildResult) -> None:
        self.result = result

    async def run(self, argv: Sequence[str], **kwargs: Any) -> ChildResult:
        return self.result


@pytest.mark.parametrize(
    "child",
    [
        pytest.param(ChildResult(ChildEnd.DEADLINE, -9, b"", b""), id="hang"),
        pytest.param(ChildResult(ChildEnd.EXITED, -11, b"", b"segfault"), id="crash"),
        pytest.param(ChildResult(ChildEnd.EXITED, 0, b"{}", b""), id="malformed"),
    ],
)
def test_a_failed_probe_verifies_nothing(child: ChildResult) -> None:
    probe = asyncio.run(probe_worker(Canned(child)))

    assert [(d.device_id, d.available) for d in probe.devices] == [("cpu", False)]
    assert not probe.gloo.evaluated
    assert not probe.gloo.passed


def test_the_capabilities_carry_the_real_cpu_torch_versions() -> None:
    probe = asyncio.run(probe_worker(Supervisor(kill_grace_s=0.2), deadline_s=60))
    capabilities = registry_pb2.NodeCapabilities()

    apply_probe(capabilities, probe)

    # The pins of requirements/pytorch-cpu.txt (CPU builds from the PyTorch CPU index).
    assert capabilities.worker.torch_version == importlib.metadata.version("torch")
    assert capabilities.worker.torch_version.endswith("+cpu")
    assert capabilities.worker.torchvision_version == importlib.metadata.version("torchvision")
    assert capabilities.worker.torchvision_version.endswith("+cpu")
