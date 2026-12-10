"""Guards that each agent-owned vector runner parametrizes every case of its file.

vectors.cases() already refuses an empty selection; this also catches a
partial one (a ``where`` filter, another key or file) that would leave cases
of an agent-owned vector silently unchecked.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tests.agent import (
    test_canonical_json,
    test_commands,
    test_devices,
    test_freshness,
    test_profiling,
)
from tests.conformance import test_registry_scenarios, vectors


def _param_ids(test: Callable[..., Any]) -> list[str]:
    marks = [m for m in getattr(test, "pytestmark", []) if m.name == "parametrize"]
    assert len(marks) == 1, f"{test.__name__} is not parametrized exactly once"
    return [str(p.id) for p in marks[0].args[1]]


@pytest.mark.parametrize(
    ("test", "relative"),
    [
        pytest.param(
            test_commands.test_agent_command_actions,
            "node-registry/agent-commands.json",
            id="agent-commands",
        ),
        pytest.param(
            test_devices.test_device_selection,
            "task-profiles/device-selection.json",
            id="device-selection",
        ),
        pytest.param(
            test_profiling.test_series_statistics, "task-profiles/statistics.json", id="statistics"
        ),
        pytest.param(
            test_freshness.test_profile_freshness, "task-profiles/freshness.json", id="freshness"
        ),
    ],
)
def test_runner_covers_every_case_of_its_vector_file(
    test: Callable[..., Any], relative: str
) -> None:
    names = [case["name"] for case in vectors.load(relative)["cases"]]

    assert names
    assert _param_ids(test) == names


def test_canonical_json_runner_covers_every_file_including_the_profile_task_hash() -> None:
    directory = vectors.VECTORS_DIR / "canonical-json"
    names = sorted(
        vectors.load(f"canonical-json/{p.name}")["name"] for p in directory.glob("*.json")
    )

    ids = _param_ids(test_canonical_json.test_vector)

    assert sorted(ids) == names
    assert vectors.load("canonical-json/object-hash-profile-task.json")["name"] in ids


def test_scenario_runner_lists_every_event_and_replays_each_agent_rpc() -> None:
    scenarios = vectors.load(test_registry_scenarios.SCENARIOS)["scenarios"]
    total = sum(len(s["events"]) for s in scenarios)
    events = test_registry_scenarios.EVENTS

    # Every event is a test: replayed, or skipped with its reason; none is dropped.
    assert len(events) == total
    replayed = {p.values[0]["event"] for p in events if not p.marks}
    assert replayed == set(test_registry_scenarios._RPC)
    for param in events:
        for mark in param.marks:
            assert mark.name == "skip", param.id
            assert mark.kwargs["reason"], param.id
