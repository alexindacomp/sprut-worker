"""ProfileTasks and capabilities of the MLP fixture for the profiling tests."""

from __future__ import annotations

from collections.abc import Iterable

from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import VerifiedProfileTask, profile_task_digest
from sprut_worker.agent.workloads import known_workload
from sprut_worker.benchmark.workloads import MLP_FIXTURE

NODE_ID = "3f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"
BOOT_ID = "0f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"
IMAGE = "sha256:" + "a" * 64
FIXTURE = known_workload(MLP_FIXTURE)
GIB = 1 << 30


def fixture_task(**changes: object) -> registry_pb2.ProfileTask:
    """A valid CPU task of the fixture; ``changes`` replace fields."""
    fields: dict[str, object] = {
        "task_hash": FIXTURE.task_hash,
        "model_hash": FIXTURE.model_hash,
        "data_hash": FIXTURE.data_hash,
        "dtype": FIXTURE.dtype,
        "image_digest": IMAGE,
        "device_type": registry_pb2.DEVICE_TYPE_CPU,
        "device_id": "cpu",
        "cpu_threads": 1,
        "ram_bytes": GIB,
        "vram_bytes": 0,
        "microbatches": [8],
        "local_batches": [8, 16],
        "warmup_iterations": 10,
        "measured_iterations": 30,
        "deadline_ms": 20000,
    }
    fields.update(changes)
    return registry_pb2.ProfileTask(**fields)  # type: ignore[arg-type]


def verified(task: registry_pb2.ProfileTask, request_id: str = "p1") -> VerifiedProfileTask:
    return VerifiedProfileTask(NODE_ID, BOOT_ID, request_id, profile_task_digest(task), task)


def cpu(available: bool = True) -> registry_pb2.Device:
    return registry_pb2.Device(
        device_type=registry_pb2.DEVICE_TYPE_CPU,
        device_id="cpu",
        available=available,
        unavailable_reason_code="" if available else "DEVICE_UNAVAILABLE",
    )


def cuda(
    index: int = 0, available: bool = True, memory_bytes: int = 8 * GIB
) -> registry_pb2.Device:
    return registry_pb2.Device(
        device_type=registry_pb2.DEVICE_TYPE_CUDA,
        device_id=f"cuda:{index}",
        available=available,
        unavailable_reason_code="" if available else "CUDA_UNAVAILABLE",
        memory_bytes=memory_bytes,
    )


def capabilities(
    policy: registry_pb2.DevicePolicy.ValueType = registry_pb2.DEVICE_POLICY_AUTO,
    devices: Iterable[registry_pb2.Device] = (),
    **budget: object,
) -> registry_pb2.NodeCapabilities:
    values: dict[str, object] = {"cpu_threads": 4, "ram_bytes": 4 * GIB, "max_microbatch": 64}
    values.update(budget)
    return registry_pb2.NodeCapabilities(
        schema_version=1,
        node_id=NODE_ID,
        boot_id=BOOT_ID,
        worker=registry_pb2.WorkerEnvironment(image_digest=IMAGE),
        budget=registry_pb2.ResourceBudget(**values),  # type: ignore[arg-type]
        devices=list(devices) or [cpu()],
        device_policy=policy,
    )
