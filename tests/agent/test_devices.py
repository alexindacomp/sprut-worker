"""Device selection (docs/node-registry.md 9; T16, T18): vectors and the tasks of this node."""

from __future__ import annotations

from typing import Any

import pytest

from sprut.v1 import registry_pb2
from sprut_worker.agent.contract import ReasonCode
from sprut_worker.agent.devices import (
    CudaState,
    DeviceSelection,
    Exclusion,
    cuda_state,
    select_devices,
    task_device_refusal,
    task_selection,
)
from sprut_worker.benchmark.protocol import DeviceKind
from tests.agent.profiles import GIB, capabilities, cpu, cuda, fixture_task
from tests.conformance import vectors

AUTO = registry_pb2.DEVICE_POLICY_AUTO
CPU_POLICY = registry_pb2.DEVICE_POLICY_CPU
CUDA_POLICY = registry_pb2.DEVICE_POLICY_CUDA
_POLICIES = {"auto": AUTO, "cpu": CPU_POLICY, "cuda": CUDA_POLICY}


@vectors.parametrize_cases("task-profiles/device-selection.json")
def test_device_selection(case: dict[str, Any]) -> None:
    given = case["input"]

    selection = select_devices(
        _POLICIES[given["policy"]],
        CudaState(given["cuda"]),
        given.get("cuda_reason_code", ""),
        given["cpu_fits_memory"],
        given["cuda_fits_memory"],
    )

    expected = case["expected"]
    assert [d.value for d in selection.measure] == expected["measure"]
    assert [
        {"device_type": e.device_type.value, "reason_code": e.reason_code}
        for e in selection.excluded
    ] == expected["excluded"]
    assert selection.reason_code == expected["reason_code"]


def test_an_unspecified_policy_measures_nothing() -> None:
    selection = select_devices(
        registry_pb2.DEVICE_POLICY_UNSPECIFIED, CudaState.USABLE, "", True, True
    )

    assert selection == DeviceSelection((), (), ReasonCode.DEVICE_UNAVAILABLE)


def test_selection_explains_the_auto_choice() -> None:
    selection = DeviceSelection(
        (DeviceKind.CPU,), (Exclusion(DeviceKind.CUDA, "CUDA_UNAVAILABLE"),), None
    )

    assert selection.explain() == "measure cpu; cuda excluded: CUDA_UNAVAILABLE"
    assert DeviceSelection((), (), ReasonCode.MEMORY_BUDGET).explain() == "measure nothing"


def test_cuda_state_of_the_probed_devices() -> None:
    assert cuda_state([cpu()]) == (CudaState.ABSENT, "", None)
    assert cuda_state([cpu(), cuda(available=False)])[:2] == (
        CudaState.UNUSABLE,
        "CUDA_UNAVAILABLE",
    )
    usable = cuda(1)
    assert cuda_state([cuda(0, available=False), usable]) == (CudaState.USABLE, "", usable)
    assert cuda_state([cuda(0, available=False), usable], "cuda:0")[0] == CudaState.UNUSABLE
    assert cuda_state([usable], "cuda:2")[0] == CudaState.ABSENT


CPU_TASK = fixture_task()
CUDA_TASK = fixture_task(
    device_type=registry_pb2.DEVICE_TYPE_CUDA, device_id="cuda:0", vram_bytes=2 * GIB
)


@pytest.mark.parametrize(
    ("policy", "devices", "task", "reason"),
    [
        pytest.param(AUTO, [cpu()], CPU_TASK, None, id="t16-auto-without-gpu-measures-cpu"),
        pytest.param(AUTO, [cpu()], CUDA_TASK, "DEVICE_UNAVAILABLE", id="t16-auto-no-phantom-gpu"),
        pytest.param(
            AUTO,
            [cpu(), cuda(available=False)],
            CPU_TASK,
            None,
            id="t16-auto-cuda-check-fails-cpu-measured",
        ),
        pytest.param(
            AUTO,
            [cpu(), cuda(available=False)],
            CUDA_TASK,
            "DEVICE_UNAVAILABLE",
            id="t16-auto-unusable-cuda-not-measured",
        ),
        pytest.param(AUTO, [cpu(), cuda()], CUDA_TASK, None, id="t17-auto-measures-cuda"),
        pytest.param(AUTO, [cpu(), cuda()], CPU_TASK, None, id="t17-auto-measures-cpu"),
        pytest.param(
            CUDA_POLICY,
            [cpu(), cuda(available=False)],
            CPU_TASK,
            "DEVICE_UNAVAILABLE",
            id="t18-cuda-policy-no-cpu-fallback",
        ),
        pytest.param(
            CUDA_POLICY,
            [cpu(), cuda(available=False)],
            CUDA_TASK,
            "DEVICE_UNAVAILABLE",
            id="t18-cuda-without-usable-cuda",
        ),
        pytest.param(CUDA_POLICY, [cpu(), cuda()], CUDA_TASK, None, id="cuda-with-usable-cuda"),
        pytest.param(
            CPU_POLICY,
            [cpu(), cuda()],
            CUDA_TASK,
            "DEVICE_UNAVAILABLE",
            id="t18-cpu-policy-ignores-gpu",
        ),
        pytest.param(CPU_POLICY, [cpu(), cuda()], CPU_TASK, None, id="t18-cpu-policy-measures-cpu"),
        pytest.param(
            CPU_POLICY, [cpu(available=False)], CPU_TASK, "DEVICE_UNAVAILABLE", id="cpu-unusable"
        ),
        pytest.param(
            CUDA_POLICY,
            [cpu(), cuda(memory_bytes=GIB)],
            CUDA_TASK,
            "MEMORY_BUDGET",
            id="vram-above-the-device",
        ),
        pytest.param(
            registry_pb2.DEVICE_POLICY_UNSPECIFIED,
            [cpu()],
            CPU_TASK,
            "DEVICE_UNAVAILABLE",
            id="no-policy",
        ),
    ],
)
def test_task_device_refusal(
    policy: registry_pb2.DevicePolicy.ValueType,
    devices: list[registry_pb2.Device],
    task: registry_pb2.ProfileTask,
    reason: str | None,
) -> None:
    node = capabilities(policy, devices, vram_bytes=4 * GIB)

    assert task_device_refusal(task, node) == reason


def test_vram_budget_bounds_a_cuda_task() -> None:
    node = capabilities(CUDA_POLICY, [cpu(), cuda()], vram_bytes=GIB)

    assert task_device_refusal(CUDA_TASK, node) == "MEMORY_BUDGET"
    assert task_selection(CUDA_TASK, node).excluded == (
        Exclusion(DeviceKind.CUDA, "MEMORY_BUDGET"),
    )


def test_an_assigned_cuda_device_is_the_only_one_measured() -> None:
    node = capabilities(CUDA_POLICY, [cpu(), cuda(0), cuda(1)], vram_bytes=4 * GIB)
    node.budget.device_id = "cuda:1"

    assert task_device_refusal(CUDA_TASK, node) == "DEVICE_UNAVAILABLE"
    other = fixture_task(
        device_type=registry_pb2.DEVICE_TYPE_CUDA, device_id="cuda:1", vram_bytes=2 * GIB
    )
    assert task_device_refusal(other, node) is None


def test_task_without_device_type_is_refused() -> None:
    task = fixture_task(device_type=registry_pb2.DEVICE_TYPE_UNSPECIFIED)

    assert task_device_refusal(task, capabilities()) == "DEVICE_UNAVAILABLE"


@pytest.mark.parametrize("device_id", ["", "cuda:7", "cpu"])
def test_a_cuda_task_must_name_a_probed_usable_device(device_id: str) -> None:
    node = capabilities(CUDA_POLICY, [cpu(), cuda(0)], vram_bytes=4 * GIB)
    task = fixture_task(
        device_type=registry_pb2.DEVICE_TYPE_CUDA, device_id=device_id, vram_bytes=2 * GIB
    )

    assert task_device_refusal(task, node) == "DEVICE_UNAVAILABLE"
    assert task_device_refusal(CUDA_TASK, node) is None
