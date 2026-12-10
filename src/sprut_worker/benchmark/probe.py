"""Device and CPU Gloo probing inside the worker (``python -m sprut_worker.benchmark probe``).

A device is ``available`` only after a real forward/backward and optimizer
step on it inside the container (21-DEVICE-AND-LOAD-POLICY 2; Device in
registry.proto); a device name or ``is_available()`` is not enough.

- CPU: one training step of the MLP fixture on the CPU backend.
- CUDA: with torch, one training step per CUDA device; the image carries the
  CPU-only torch build, so torch sees no CUDA device and an NVIDIA device
  node in the container is listed as an unusable CUDA device (it cannot be
  verified); without one no CUDA is listed. Without torch at all the same holds.
- CPU Gloo (preflight ``cpu_gloo``): a single-process Gloo group (HashStore,
  bounded by GLOO_TIMEOUT_S) with an all_reduce; without torch it is not
  evaluated (and never passes).

It runs in a child process because a broken driver can crash or hang it.
"""

from __future__ import annotations

import datetime
import importlib
import re
from pathlib import Path
from typing import Any

from sprut_worker.benchmark.backends import PurePythonMlp, TorchCudaMlp
from sprut_worker.benchmark.protocol import (
    DeviceKind,
    GlooCheck,
    ProbedDevice,
    ProbeResult,
    text,
)
from sprut_worker.benchmark.workloads import MLP_FIXTURE

NO_TORCH = "torch is not installed in the worker"
# Bound of the single-process Gloo group's setup and all_reduce; the whole
# probe child also runs under the supervisor's deadline.
GLOO_TIMEOUT_S = 10
_NVIDIA_NODE = re.compile(r"nvidia[0-9]+")


def _torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _failure(exc: BaseException) -> str:
    return text(f"{type(exc).__name__}: {exc}")


def probe_cpu() -> ProbedDevice:
    try:
        backend = PurePythonMlp(MLP_FIXTURE)
        backend.compute(8)
        backend.copy()
        backend.step()
    except Exception as exc:
        return ProbedDevice(DeviceKind.CPU, "cpu", available=False, failure=_failure(exc))
    return ProbedDevice(DeviceKind.CPU, "cpu", available=True)


def nvidia_device_nodes(dev: Path = Path("/dev")) -> list[str]:
    try:
        names = [p.name for p in dev.iterdir() if _NVIDIA_NODE.fullmatch(p.name)]
    except OSError:
        return []
    return sorted(names, key=lambda name: int(name.removeprefix("nvidia")))


def _unverified(failure: str, dev: Path) -> list[ProbedDevice]:
    return [
        ProbedDevice(DeviceKind.CUDA, f"cuda:{index}", available=False, failure=failure)
        for index, _ in enumerate(nvidia_device_nodes(dev))
    ]


def probe_cuda(torch: Any | None, dev: Path = Path("/dev")) -> list[ProbedDevice]:
    if torch is None:
        return _unverified(NO_TORCH, dev)
    try:
        count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception as exc:
        return _unverified(_failure(exc), dev)
    if count == 0:
        return _unverified("torch sees no CUDA device", dev)
    devices = []
    for index in range(count):
        device_id = f"cuda:{index}"
        try:
            props = torch.cuda.get_device_properties(index)
            free, _ = torch.cuda.mem_get_info(index)
            backend = TorchCudaMlp(MLP_FIXTURE, device_id)
            backend.compute(8)
            backend.copy()
            backend.step()
            backend.synchronize()
            device = ProbedDevice(
                DeviceKind.CUDA,
                device_id,
                available=True,
                gpu_uuid=text(str(getattr(props, "uuid", ""))),
                gpu_model=text(str(props.name)),
                compute_capability=f"{props.major}.{props.minor}",
                cuda_runtime_version=text(str(torch.version.cuda or "")),
                memory_bytes=int(props.total_memory),
                free_memory_bytes=int(free),
            )
        except Exception as exc:
            device = ProbedDevice(
                DeviceKind.CUDA, device_id, available=False, failure=_failure(exc)
            )
        devices.append(device)
    return devices


def probe_gloo(torch: Any | None) -> GlooCheck:
    if torch is None:
        return GlooCheck(evaluated=False, passed=False, detail=f"{NO_TORCH}; not evaluated")
    try:
        dist = torch.distributed
        if not dist.is_available() or not dist.is_gloo_available():
            return GlooCheck(evaluated=True, passed=False, detail="torch has no Gloo backend")
        dist.init_process_group(
            "gloo",
            store=dist.HashStore(),
            rank=0,
            world_size=1,
            timeout=datetime.timedelta(seconds=GLOO_TIMEOUT_S),
        )
        try:
            tensor = torch.ones(1)
            dist.all_reduce(tensor)
            passed = float(tensor.item()) == 1.0
        finally:
            dist.destroy_process_group()
    except Exception as exc:
        return GlooCheck(evaluated=True, passed=False, detail=_failure(exc))
    return GlooCheck(evaluated=True, passed=passed, detail="" if passed else "wrong all_reduce")


def probe() -> ProbeResult:
    torch = _torch()
    return ProbeResult(
        devices=(probe_cpu(), *probe_cuda(torch)),
        gloo=probe_gloo(torch),
    )
