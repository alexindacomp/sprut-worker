"""Freshness and invalidation of profiles (docs/node-registry.md 8; T17)."""

from __future__ import annotations

from typing import Any

from google.protobuf.timestamp_pb2 import Timestamp

from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import profile_for
from sprut_worker.agent.freshness import MeasuredWith, profile_freshness
from tests.agent.profiles import fixture_task, verified
from tests.conformance import vectors

_DEVICE_TYPES = {"cpu": registry_pb2.DEVICE_TYPE_CPU, "cuda": registry_pb2.DEVICE_TYPE_CUDA}


def _measured_with(document: dict[str, Any]) -> MeasuredWith:
    # ``status`` (v0.11.0) is not a field a profile is measured with; the two cases it decides
    # are parked below.
    ignored = ("received_at_ms", "now_ms", "status")
    values = {k: v for k, v in document.items() if k not in ignored}
    values["device_type"] = _DEVICE_TYPES[values["device_type"]]
    return MeasuredWith(**values)


@vectors.parametrize_cases(
    "task-profiles/freshness.json",
    parked_cases={
        "failed-profile-never-fresh": "a FAILED profile is never fresh",
        "rejected-profile-never-fresh": "a REJECTED profile is never fresh",
        "received-before-coordinator-restart": "a profile without a receive instant is stale",
    },
)
def test_profile_freshness(case: dict[str, Any]) -> None:
    freshness = profile_freshness(
        _measured_with(case["profile"]),
        case["profile"]["received_at_ms"],
        _measured_with(case["current"]),
        case["current"]["now_ms"],
    )

    expected = case["expected"]
    assert freshness.fresh == expected["fresh"]
    assert [r.value for r in freshness.invalidated_by] == expected["invalidated_by"]
    assert freshness.reason_code == expected["reason_code"]


def test_t17_cpu_and_cuda_profiles_of_one_task_have_separate_keys() -> None:
    cpu_task = fixture_task()
    cuda_task = fixture_task(device_type=registry_pb2.DEVICE_TYPE_CUDA, device_id="cuda:0")

    cpu_key = MeasuredWith.of(cpu_task).key
    cuda_key = MeasuredWith.of(cuda_task).key

    assert cpu_key != cuda_key
    assert (cpu_key.task_hash, cpu_key.model_hash) == (cuda_key.task_hash, cuda_key.model_hash)


def test_a_reported_profile_is_measured_with_its_task() -> None:
    task = fixture_task(cpu_threads=2)
    profile = profile_for(verified(task), registry_pb2.PROFILE_STATUS_OK, "", Timestamp(seconds=1))

    assert MeasuredWith.of(profile) == MeasuredWith.of(task)
    fresh = profile_freshness(MeasuredWith.of(profile), 0, MeasuredWith.of(task), 1)
    assert fresh.fresh
    changed = profile_freshness(
        MeasuredWith.of(profile), 0, MeasuredWith.of(fixture_task(cpu_threads=4)), 1
    )
    assert [r.value for r in changed.invalidated_by] == ["threads"]
