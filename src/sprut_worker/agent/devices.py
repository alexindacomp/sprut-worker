"""Device selection for profiling (docs/node-registry.md 9; T16, T18).

``select_devices`` is the reference ``device_selection`` (vectors
task-profiles/device-selection.json): from the device policy, the CUDA
state in the worker and whether the task fits the CPU and the VRAM budget
it says which devices are measured (CPU first, one after another), which
are excluded with which reason, and the reason code when nothing can be
measured. ``cpu`` never considers a GPU; ``cuda`` never falls back to the
CPU (DEVICE_UNAVAILABLE); ``auto`` keeps a fit CPU whatever the GPU, and an
unusable or absent CUDA never becomes a candidate (no phantom GPU capacity).

The rest applies it to this node: the CUDA state comes from the probed
devices of NodeCapabilities (``available`` only after a real training step
on the device), the budget from ResourceBudget.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from sprut.v1 import registry_pb2
from sprut_worker.agent.contract import ReasonCode
from sprut_worker.benchmark.protocol import DeviceKind

type DevicePolicy = registry_pb2.DevicePolicy.ValueType


class CudaState(StrEnum):
    ABSENT = "absent"
    UNUSABLE = "unusable"
    USABLE = "usable"


@dataclass(frozen=True)
class Exclusion:
    device_type: DeviceKind
    reason_code: str


@dataclass(frozen=True)
class DeviceSelection:
    measure: tuple[DeviceKind, ...]
    excluded: tuple[Exclusion, ...]
    # Why nothing can be measured; None when something can.
    reason_code: ReasonCode | None

    def explain(self) -> str:
        """A short text for logs and the preflight detail: what is measured and why not the rest."""
        measured = ", ".join(self.measure) or "nothing"
        excluded = "; ".join(f"{e.device_type} excluded: {e.reason_code}" for e in self.excluded)
        return f"measure {measured}" + (f"; {excluded}" if excluded else "")


def select_devices(
    policy: DevicePolicy,
    cuda: CudaState,
    cuda_reason_code: str,
    cpu_fits_memory: bool,
    cuda_fits_memory: bool,
) -> DeviceSelection:
    measure: list[DeviceKind] = []
    excluded: list[Exclusion] = []
    if policy in (registry_pb2.DEVICE_POLICY_AUTO, registry_pb2.DEVICE_POLICY_CPU):
        if cpu_fits_memory:
            measure.append(DeviceKind.CPU)
        else:
            excluded.append(Exclusion(DeviceKind.CPU, ReasonCode.MEMORY_BUDGET))
    if policy in (registry_pb2.DEVICE_POLICY_AUTO, registry_pb2.DEVICE_POLICY_CUDA):
        if cuda == CudaState.UNUSABLE:
            excluded.append(
                Exclusion(DeviceKind.CUDA, cuda_reason_code or ReasonCode.CUDA_UNAVAILABLE)
            )
        elif cuda == CudaState.USABLE:
            if cuda_fits_memory:
                measure.append(DeviceKind.CUDA)
            else:
                excluded.append(Exclusion(DeviceKind.CUDA, ReasonCode.MEMORY_BUDGET))
    reason: ReasonCode | None = None
    if not measure:
        # DEVICE_UNAVAILABLE for cuda without a usable CUDA, MEMORY_BUDGET otherwise; a
        # policy outside the three (UNSPECIFIED) considers no device at all.
        known = policy in (registry_pb2.DEVICE_POLICY_AUTO, registry_pb2.DEVICE_POLICY_CPU)
        no_cuda = policy == registry_pb2.DEVICE_POLICY_CUDA and cuda != CudaState.USABLE
        if no_cuda or not (known or policy == registry_pb2.DEVICE_POLICY_CUDA):
            reason = ReasonCode.DEVICE_UNAVAILABLE
        else:
            reason = ReasonCode.MEMORY_BUDGET
    return DeviceSelection(tuple(measure), tuple(excluded), reason)


# --- this node ------------------------------------------------------------------------


def _kind(device_type: registry_pb2.DeviceType.ValueType) -> DeviceKind | None:
    if device_type == registry_pb2.DEVICE_TYPE_CPU:
        return DeviceKind.CPU
    if device_type == registry_pb2.DEVICE_TYPE_CUDA:
        return DeviceKind.CUDA
    return None


def cpu_device(devices: Sequence[registry_pb2.Device]) -> registry_pb2.Device | None:
    return next((d for d in devices if d.device_type == registry_pb2.DEVICE_TYPE_CPU), None)


def cuda_state(
    devices: Sequence[registry_pb2.Device], device_id: str = ""
) -> tuple[CudaState, str, registry_pb2.Device | None]:
    """The state of the CUDA device ``device_id`` (any CUDA device when empty) and its reason."""
    cuda = [
        d
        for d in devices
        if d.device_type == registry_pb2.DEVICE_TYPE_CUDA
        and (not device_id or d.device_id == device_id)
    ]
    if not cuda:
        return CudaState.ABSENT, "", None
    usable = next((d for d in cuda if d.available), None)
    if usable is not None:
        return CudaState.USABLE, "", usable
    return CudaState.UNUSABLE, cuda[0].unavailable_reason_code or ReasonCode.CUDA_UNAVAILABLE, None


def assigned_cuda_id(budget: registry_pb2.ResourceBudget) -> str:
    """The CUDA device the owner assigned (ResourceBudget.device_id "cuda:<n>"), or ""."""
    return budget.device_id if budget.device_id.startswith("cuda:") else ""


def task_selection(
    task: registry_pb2.ProfileTask, capabilities: registry_pb2.NodeCapabilities
) -> DeviceSelection:
    """Section 9 for this task on this node."""
    budget = capabilities.budget
    devices = list(capabilities.devices)
    cpu_fits = (
        1 <= task.cpu_threads <= budget.cpu_threads and 0 < task.ram_bytes <= budget.ram_bytes
    )
    wanted = task.device_id if task.device_type == registry_pb2.DEVICE_TYPE_CUDA else ""
    state, reason, device = cuda_state(devices, wanted or assigned_cuda_id(budget))
    vram_limit = budget.vram_bytes
    if device is not None and device.memory_bytes:
        vram_limit = min(vram_limit, device.memory_bytes)
    cuda_fits = cpu_fits and 0 < task.vram_bytes <= vram_limit
    return select_devices(capabilities.device_policy, state, reason, cpu_fits, cuda_fits)


def task_device_refusal(
    task: registry_pb2.ProfileTask, capabilities: registry_pb2.NodeCapabilities
) -> ReasonCode | None:
    """Why this node does not measure ``task`` on its device (REJECTED), or None."""
    kind = _kind(task.device_type)
    if kind is None:
        return ReasonCode.DEVICE_UNAVAILABLE
    selection = task_selection(task, capabilities)
    if kind in selection.measure:
        if kind == DeviceKind.CPU:
            cpu = cpu_device(capabilities.devices)
            if task.device_id != "cpu" or cpu is None or not cpu.available:
                return ReasonCode.DEVICE_UNAVAILABLE
        else:
            assigned = assigned_cuda_id(capabilities.budget)
            if assigned and assigned != task.device_id:
                return ReasonCode.DEVICE_UNAVAILABLE
            # The task names one probed, usable CUDA device; an empty or unknown id is
            # never measured on whatever device happens to be first.
            usable = {
                d.device_id
                for d in capabilities.devices
                if d.device_type == registry_pb2.DEVICE_TYPE_CUDA and d.available
            }
            if task.device_id not in usable:
                return ReasonCode.DEVICE_UNAVAILABLE
        return None
    for exclusion in selection.excluded:
        if exclusion.device_type == kind and exclusion.reason_code == ReasonCode.MEMORY_BUDGET:
            return ReasonCode.MEMORY_BUDGET
    return ReasonCode.DEVICE_UNAVAILABLE
