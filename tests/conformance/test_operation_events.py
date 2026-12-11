"""Conformance: OperationEvent vectors against the generated sprut.v1 messages."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pytest

import sprut
from sprut.v1 import common_pb2
from tests.conformance import vectors

EVENTS = "operation-events/events.json"


def test_generated_code_matches_vector_contracts_version() -> None:
    # src/sprut and the vectors come from the same sprut-contracts release.
    assert vectors.contracts_version() == sprut.CONTRACTS_VERSION


_SEMVER = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")


def _release(version: str) -> tuple[int, int, int]:
    """major, minor, patch of a SemVer version; pre-release and build parts are allowed."""
    match = _SEMVER.fullmatch(version)
    assert match is not None, f"contracts/VERSION {version!r} is not SemVer"
    return int(match[1]), int(match[2]), int(match[3])


@pytest.mark.parametrize(
    ("version", "release"),
    [
        ("0.10.1", (0, 10, 1)),
        ("0.11.0-rc.1", (0, 11, 0)),
        ("1.0.0+build.7", (1, 0, 0)),
    ],
)
def test_release_reads_semver_with_pre_release_and_build(
    version: str, release: tuple[int, int, int]
) -> None:
    # #3 QR-4: a pre-release VERSION must not break the floor check below.
    assert _release(version) == release


def test_contracts_are_at_least_the_release_with_the_node_registry() -> None:
    # 0.9.0 is the first release with registry.proto and node-registry vectors.
    assert _release(vectors.contracts_version()) >= (0, 9, 0)


def test_producer_vectors_cover_every_event_type() -> None:
    producer_types = {
        case["event"]["type"] for case in vectors.load(EVENTS)["cases"] if case["producer"]
    }
    proto_types = {
        value.name.removeprefix("OPERATION_EVENT_TYPE_").lower()
        for value in common_pb2.OperationEventType.DESCRIPTOR.values
        if value.number != common_pb2.OPERATION_EVENT_TYPE_UNSPECIFIED
    }

    assert producer_types == proto_types


def _to_message(event: dict[str, Any]) -> common_pb2.OperationEvent:
    message = common_pb2.OperationEvent(
        schema_version=event["schema_version"],
        # JSON values progress/state/result/error (common.proto OperationEventType).
        type=common_pb2.OperationEventType.Value("OPERATION_EVENT_TYPE_" + event["type"].upper()),
        operation_id=event["operation_id"],
        operation=event["operation"],
        state=event["state"],
        reason_code=event.get("reason_code", ""),
        message=event["message"],
    )
    message.ts.FromJsonString(event["ts"])
    if "progress" in event:
        progress = event["progress"]
        message.progress.current = progress["current"]
        if "total" in progress:
            message.progress.total = progress["total"]
        message.progress.unit = progress.get("unit", "")
        message.progress.step = progress.get("step", "")
    return message


@vectors.parametrize_cases(EVENTS, where=lambda case: case["producer"])
def test_producer_event_survives_the_wire(case: dict[str, Any]) -> None:
    event = case["event"]
    message = _to_message(event)

    decoded = common_pb2.OperationEvent.FromString(message.SerializeToString())

    assert decoded == message
    assert common_pb2.OperationEventType.Name(decoded.type) == (
        "OPERATION_EVENT_TYPE_" + event["type"].upper()
    )
    assert (decoded.schema_version, decoded.operation_id, decoded.operation) == (
        event["schema_version"],
        event["operation_id"],
        event["operation"],
    )
    assert (decoded.state, decoded.reason_code, decoded.message) == (
        event["state"],
        event.get("reason_code", ""),
        event["message"],
    )
    assert decoded.ts.ToDatetime(tzinfo=UTC) == datetime.fromisoformat(event["ts"])
    assert decoded.HasField("progress") == ("progress" in event)
    if "progress" in event:
        assert decoded.progress.HasField("total") == ("total" in event["progress"])
