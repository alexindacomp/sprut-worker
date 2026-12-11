"""T17: a change of what a profile was measured with invalidates it; old times are never reused.

The freshness vectors cover age, device, threads, limits, image, task_hash and
dtype; here every field of the key and its inputs is changed one at a time on
a profile the agent actually reported (model_hash and data_hash are not in
the vectors). The agent itself keeps no measured time: every ProfileTask,
also one equal to an earlier one, starts a new benchmark child.
"""

from __future__ import annotations

import asyncio

import pytest
from google.protobuf.timestamp_pb2 import Timestamp

from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import profile_for
from sprut_worker.agent.freshness import MeasuredWith, profile_freshness
from sprut_worker.agent.profiling import SupervisedProfileHandler
from sprut_worker.benchmark.protocol import FakeBehaviour, FakeSpec
from tests.agent.profiles import GIB, IMAGE, capabilities, fixture_task, verified
from tests.agent.test_handler_device_policy import RecordingRunner

OK = registry_pb2.PROFILE_STATUS_OK
NOW_MS = 1_000


def _reported(task: registry_pb2.ProfileTask) -> registry_pb2.TaskProfile:
    return profile_for(verified(task), OK, "", Timestamp(seconds=1))


# The profile key of docs/node-registry.md 7 (Retention); section 8 defines only the
# invalidation reasons, so the key is checked against this list, not per case (#4 QR-2).
PROFILE_KEY_FIELDS = frozenset(
    {"task_hash", "model_hash", "data_hash", "dtype", "device_type", "device_id"}
)


@pytest.mark.parametrize(
    ("change", "invalidated_by"),
    [
        pytest.param({"cpu_threads": 2}, ["threads"], id="t17-threads"),
        pytest.param(
            {"device_type": registry_pb2.DEVICE_TYPE_CUDA, "device_id": "cuda:0"},
            ["device"],
            id="t17-device-type",
        ),
        pytest.param({"device_id": "cpu:1"}, ["device"], id="t17-device-id"),
        pytest.param({"image_digest": "sha256:" + "b" * 64}, ["image"], id="t17-image"),
        pytest.param({"model_hash": "0" * 64}, ["task"], id="t17-model"),
        pytest.param({"data_hash": "0" * 64}, ["task"], id="t17-data"),
        pytest.param({"task_hash": "0" * 64}, ["task"], id="t17-task"),
        pytest.param({"dtype": "float32"}, ["task"], id="t17-dtype"),
        pytest.param({"ram_bytes": 2 * GIB}, ["limits"], id="t17-ram"),
        pytest.param({"vram_bytes": GIB}, ["limits"], id="t17-vram"),
    ],
)
def test_t17_each_changed_input_invalidates_the_reported_profile(
    change: dict[str, object], invalidated_by: list[str]
) -> None:
    measured = MeasuredWith.of(_reported(fixture_task()))
    current = MeasuredWith.of(fixture_task(**change))

    freshness = profile_freshness(measured, 0, current, NOW_MS)

    assert not freshness.fresh
    assert [r.value for r in freshness.invalidated_by] == invalidated_by
    assert freshness.reason_code == "PROFILE_EXPIRED"
    # Section 7: a change of a key field is another record; any other change is the same key.
    assert (measured.key != current.key) is bool(PROFILE_KEY_FIELDS & change.keys())


def test_t17_an_unchanged_profile_stays_fresh_within_the_window() -> None:
    task = fixture_task(image_digest=IMAGE)

    freshness = profile_freshness(
        MeasuredWith.of(_reported(task)), 0, MeasuredWith.of(task), NOW_MS
    )

    assert freshness.fresh
    assert freshness.reason_code is None


def test_t17_every_profile_task_is_measured_again_never_reused() -> None:
    runner = RecordingRunner()
    handler = SupervisedProfileHandler(
        capabilities(registry_pb2.DEVICE_POLICY_CPU),
        runner,
        fake=FakeSpec(FakeBehaviour.OK, 1000),
    )
    same = fixture_task()
    more_threads = fixture_task(cpu_threads=2)

    async def scenario() -> list[registry_pb2.TaskProfile]:
        return [
            await handler.run(verified(same, "p1")),
            await handler.run(verified(same, "p2")),
            await handler.run(verified(more_threads, "p3")),
        ]

    first, again, changed = asyncio.run(scenario())

    # One child per task: an equal task is measured again, a changed one with its new threads.
    assert len(runner.specs) == 3
    assert [s.cpu_threads for s in runner.specs] == [1, 1, 2]
    assert [e["OMP_NUM_THREADS"] for e in runner.envs] == ["1", "1", "2"]
    assert [p.status for p in (first, again, changed)] == [OK, OK, OK]
    assert changed.cpu_threads == 2
    assert MeasuredWith.of(changed) == MeasuredWith.of(more_threads)
    stale = profile_freshness(MeasuredWith.of(first), 0, MeasuredWith.of(more_threads), NOW_MS)
    assert [r.value for r in stale.invalidated_by] == ["threads"]
