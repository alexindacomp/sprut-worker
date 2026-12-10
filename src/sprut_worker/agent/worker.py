"""The worker as the agent reports it: versions and probed devices (NodeCapabilities).

The probe runs once at agent start in a supervised child
(``python -m sprut_worker.benchmark probe``): a crash, a hang or garbage
leaves no device available and the CPU Gloo check unevaluated, never a
device reported usable that was not verified. Capabilities stay the same
for the whole run (a change would end the registration, docs/node-registry.md 5).
"""

from __future__ import annotations

import importlib.metadata
import logging
import platform
from typing import Final

from sprut.v1 import registry_pb2
from sprut_worker.agent.contract import MAX_STRING_BYTES, TEXT_PATTERN, ReasonCode
from sprut_worker.agent.profiling import benchmark_argv, child_environment
from sprut_worker.agent.supervisor import ChildEnd, ChildRunner
from sprut_worker.benchmark.protocol import (
    MAX_PROBE_BYTES,
    DeviceKind,
    GlooCheck,
    ProbedDevice,
    ProbeResult,
    ProtocolError,
)

PROBE_DEADLINE_S: Final = 60.0
_LOG = logging.getLogger("sprut_worker.agent")


def failed_probe(detail: str) -> ProbeResult:
    """The probe result when the probe itself failed: nothing verified."""
    return ProbeResult(
        devices=(ProbedDevice(DeviceKind.CPU, "cpu", available=False, failure=detail),),
        gloo=GlooCheck(evaluated=False, passed=False, detail=f"probe failed: {detail}"),
    )


async def probe_worker(
    supervisor: ChildRunner, deadline_s: float = PROBE_DEADLINE_S
) -> ProbeResult:
    child = await supervisor.run(
        benchmark_argv("probe"),
        stdin=b"",
        env=child_environment(None, None),
        deadline_s=deadline_s,
        output_limit=MAX_PROBE_BYTES,
    )
    if child.end != ChildEnd.EXITED or child.returncode != 0:
        detail = f"probe {child.end}, exit {child.returncode}"
    else:
        try:
            return ProbeResult.from_bytes(child.stdout)
        except ProtocolError as exc:
            detail = f"malformed probe result: {exc}"
    _LOG.error(
        "worker probe failed",
        extra={
            "fields": {
                "detail": detail,
                "stderr": child.stderr_tail[-1024:].decode("utf-8", "replace"),
            }
        },
    )
    return failed_probe(detail)


def _bounded(value: str) -> str:
    """``value`` within bounds.max_string_bytes and text_pattern (cut on a character boundary)."""
    clean = value if TEXT_PATTERN.fullmatch(value) else ""
    return clean.encode("utf-8")[:MAX_STRING_BYTES].decode("utf-8", "ignore")


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def capability_device(device: ProbedDevice) -> registry_pb2.Device:
    cuda = device.device_type == DeviceKind.CUDA
    reason = ""
    if not device.available:
        reason = ReasonCode.CUDA_UNAVAILABLE if cuda else ReasonCode.DEVICE_UNAVAILABLE
    return registry_pb2.Device(
        device_type=registry_pb2.DEVICE_TYPE_CUDA if cuda else registry_pb2.DEVICE_TYPE_CPU,
        device_id=_bounded(device.device_id),
        available=device.available,
        unavailable_reason_code=reason,
        gpu_uuid=_bounded(device.gpu_uuid),
        gpu_model=_bounded(device.gpu_model),
        compute_capability=_bounded(device.compute_capability),
        driver_version=_bounded(device.driver_version),
        cuda_runtime_version=_bounded(device.cuda_runtime_version),
        memory_bytes=device.memory_bytes,
    )


def apply_probe(capabilities: registry_pb2.NodeCapabilities, probe: ProbeResult) -> None:
    """Sets the probed worker fields and devices of ``capabilities``."""
    worker = capabilities.worker
    worker.os = platform.system().lower()
    worker.arch = platform.machine()
    worker.python_version = platform.python_version()
    worker.torch_version = _distribution_version("torch")
    worker.torchvision_version = _distribution_version("torchvision")
    del capabilities.devices[:]
    capabilities.devices.extend(capability_device(d) for d in probe.devices)
