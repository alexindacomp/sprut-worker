"""Command digest, bounds and request_id dedup (docs/node-registry.md 3 and 6).

Vectors: node-registry/agent-commands.json (agent dedup),
canonical-json/object-hash-profile-task.json (digest),
node-registry/request-limits.json (ProfileTask and Command bounds).
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from google.protobuf.timestamp_pb2 import Timestamp

from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import (
    CommandAction,
    CommandGate,
    CommandLedger,
    LedgerError,
    command_key_ok,
    profile_for,
    profile_task_digest,
    profile_task_document,
    profile_task_violation,
)
from tests.conformance import vectors

BOOT_ID = "0f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"
OTHER_BOOT_ID = "1f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"
NODE_ID = "3f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"
DIGEST_VECTOR = "canonical-json/object-hash-profile-task.json"
LIMITS = "node-registry/request-limits.json"


def _vector_task() -> registry_pb2.ProfileTask:
    document = dict(vectors.load(DIGEST_VECTOR)["input"])
    del document["kind"]
    document["device_type"] = "DEVICE_TYPE_" + document["device_type"].upper()
    task = registry_pb2.ProfileTask(**document)
    return task


@pytest.fixture
def ledger(tmp_path: Path) -> CommandLedger:
    directory = tmp_path / "состояние агента"
    directory.mkdir()
    ledger = CommandLedger(directory / "commands.json", BOOT_ID)
    ledger.load()
    return ledger


# --- digest ---------------------------------------------------------------------


def test_profile_task_document_is_the_vector_input() -> None:
    assert profile_task_document(_vector_task()) == vectors.load(DIGEST_VECTOR)["input"]


def test_profile_task_digest_is_the_vector_hash() -> None:
    assert profile_task_digest(_vector_task()) == vectors.load(DIGEST_VECTOR)["sha256"]


def test_default_values_are_hashed() -> None:
    document = profile_task_document(registry_pb2.ProfileTask())

    assert document["vram_bytes"] == 0
    assert document["microbatches"] == []
    assert document["device_type"] == "unspecified"
    assert set(document) == {"kind", *registry_pb2.ProfileTask.DESCRIPTOR.fields_by_name}


# --- agent dedup vectors ------------------------------------------------------------


@vectors.parametrize_cases("node-registry/agent-commands.json")
def test_agent_command_actions(case: dict[str, Any], ledger: CommandLedger) -> None:
    actions = [
        ledger.decide(d["request_id"], d["digest"], d["payload_digest"]) for d in case["deliveries"]
    ]

    assert [a.value for a in actions] == case["expected_actions"]


def test_request_ids_survive_a_restart_in_the_same_boot(
    ledger: CommandLedger, tmp_path: Path
) -> None:
    digest = "1" * 64
    assert ledger.decide("p1", digest, digest) == CommandAction.START

    again = CommandLedger(next(tmp_path.iterdir()) / "commands.json", BOOT_ID)
    again.load()

    assert again.decide("p1", digest, digest) == CommandAction.IGNORE
    assert again.decide("p1", "2" * 64, "2" * 64) == CommandAction.CONFLICT


def test_another_boot_starts_empty(ledger: CommandLedger, tmp_path: Path) -> None:
    digest = "1" * 64
    ledger.decide("p1", digest, digest)

    other = CommandLedger(next(tmp_path.iterdir()) / "commands.json", OTHER_BOOT_ID)
    other.load()

    assert other.decide("p1", digest, digest) == CommandAction.START


def test_oldest_request_id_is_forgotten_beyond_the_capacity(tmp_path: Path) -> None:
    ledger = CommandLedger(tmp_path / "commands.json", BOOT_ID, capacity=2)
    digest = "1" * 64
    for request_id in ("p1", "p2", "p3"):
        ledger.decide(request_id, digest, digest)

    reloaded = CommandLedger(tmp_path / "commands.json", BOOT_ID, capacity=2)
    reloaded.load()

    assert reloaded.known_digest("p1") is None
    assert reloaded.known_digest("p3") == digest


def test_ledger_file_is_private_and_atomic(ledger: CommandLedger, tmp_path: Path) -> None:
    ledger.decide("p1", "1" * 64, "1" * 64)
    directory = next(tmp_path.iterdir())
    path = directory / "commands.json"

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert sorted(p.name for p in directory.iterdir()) == ["commands.json"]
    assert json.loads(path.read_text(encoding="utf-8"))["commands"] == [
        {"request_id": "p1", "digest": "1" * 64}
    ]


def test_unrecordable_command_raises_and_is_not_remembered(tmp_path: Path) -> None:
    ledger = CommandLedger(tmp_path / "missing" / "commands.json", BOOT_ID)
    ledger.load()

    with pytest.raises(LedgerError):
        ledger.decide("p1", "1" * 64, "1" * 64)
    assert ledger.known_digest("p1") is None


@pytest.mark.parametrize(
    "content",
    [
        b"{",
        b"[]",
        json.dumps(
            {"kind": "agent_command_ledger", "schema_version": 1, "boot_id": BOOT_ID}
        ).encode(),
        json.dumps(
            {
                "kind": "agent_command_ledger",
                "schema_version": 1,
                "boot_id": BOOT_ID,
                "commands": [{"request_id": "p1", "digest": "X"}],
            }
        ).encode(),
    ],
)
def test_corrupt_ledger_fails_closed(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "commands.json"
    path.write_bytes(content)

    with pytest.raises(LedgerError):
        CommandLedger(path, BOOT_ID).load()


def test_ledger_symlink_is_not_followed(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.json"
    target.write_text("{}", encoding="utf-8")
    os.symlink(target, tmp_path / "commands.json")

    with pytest.raises(LedgerError):
        CommandLedger(tmp_path / "commands.json", BOOT_ID).load()


# --- bounds -------------------------------------------------------------------------


def _with_limit_value(case: dict[str, Any]) -> registry_pb2.ProfileTask:
    task = _vector_task()
    field = case["field"].split(".")[1]
    ((kind, value),) = case["value"].items()
    if kind == "items":
        allowed = {
            "microbatches": [8, 16, 32, 64, 128],
            "local_batches": [8 * (i + 1) for i in range(64)],
        }
        value, kind = allowed[field][:value], "values"
    if kind == "values":
        del getattr(task, field)[:]
        getattr(task, field).extend(value)
    elif kind == "enum":
        setattr(task, field, registry_pb2.DeviceType.Value(value))
    else:
        setattr(task, field, value)
    return task


@vectors.parametrize_cases(LIMITS, where=lambda case: case["field"].startswith("ProfileTask."))
def test_profile_task_bounds(case: dict[str, Any]) -> None:
    try:
        task = _with_limit_value(case)
    except ValueError:
        # Not representable in the Protobuf field (uint32 overflow): never delivered at all.
        assert case["expected"] == "invalid"
        return

    violation = profile_task_violation(task)

    assert (violation is None) == (case["expected"] == "valid"), violation


@vectors.parametrize_cases(LIMITS, where=lambda case: case["field"].startswith("Command."))
def test_command_key_bounds(case: dict[str, Any]) -> None:
    command = registry_pb2.Command(request_id="p1", digest="1" * 64)
    setattr(command, case["field"].split(".")[1], case["value"]["string"])

    assert command_key_ok(command) == (case["expected"] == "valid")


def test_baseline_task_is_within_bounds() -> None:
    assert profile_task_violation(_vector_task()) is None


def test_microbatch_above_the_node_budget_is_out_of_bounds() -> None:
    assert profile_task_violation(_vector_task(), max_microbatch=32) == "microbatches"
    assert profile_task_violation(_vector_task(), max_microbatch=64) is None


# --- gate ---------------------------------------------------------------------------


def _command(request_id: str = "p1", digest: str | None = None) -> registry_pb2.Command:
    task = _vector_task()
    return registry_pb2.Command(
        request_id=request_id,
        digest=profile_task_digest(task) if digest is None else digest,
        profile_task=task,
    )


def test_gate_starts_a_matching_command(ledger: CommandLedger) -> None:
    decision = CommandGate(ledger, NODE_ID, BOOT_ID).accept(_command())

    assert decision.action == CommandAction.START
    assert decision.task is not None
    assert decision.task.digest == profile_task_digest(_vector_task())
    assert (decision.task.node_id, decision.task.boot_id) == (NODE_ID, BOOT_ID)


def test_gate_rejects_a_payload_that_does_not_match_its_digest(ledger: CommandLedger) -> None:
    gate = CommandGate(ledger, NODE_ID, BOOT_ID)

    first = gate.accept(_command(digest="1" * 64))
    again = gate.accept(_command(digest="1" * 64))

    assert first.action == CommandAction.REJECT
    assert first.task is not None
    assert again.action == CommandAction.IGNORE


def test_gate_refuses_an_unknown_payload_once(ledger: CommandLedger) -> None:
    gate = CommandGate(ledger, NODE_ID, BOOT_ID)
    command = registry_pb2.Command(request_id="p1", digest="1" * 64)

    assert gate.accept(command).action == CommandAction.REFUSE
    assert gate.accept(command).action == CommandAction.IGNORE


def test_gate_refuses_an_out_of_bounds_task_without_hashing(ledger: CommandLedger) -> None:
    command = _command()
    command.profile_task.ram_bytes = 2**53

    decision = CommandGate(ledger, NODE_ID, BOOT_ID).accept(command)

    assert decision.action == CommandAction.REFUSE
    assert decision.task is None
    assert "ram_bytes" in decision.detail


def test_gate_drops_a_malformed_request_id_without_recording(ledger: CommandLedger) -> None:
    decision = CommandGate(ledger, NODE_ID, BOOT_ID).accept(_command(request_id="-bad"))

    assert decision.action == CommandAction.REFUSE
    assert ledger.known_digest("-bad") is None


def test_profile_for_copies_the_task_and_stamps_the_report(ledger: CommandLedger) -> None:
    decision = CommandGate(ledger, NODE_ID, BOOT_ID).accept(_command(digest="1" * 64))
    assert decision.task is not None
    measured_at = Timestamp(seconds=1_800_000_000)

    profile = profile_for(
        decision.task, registry_pb2.PROFILE_STATUS_REJECTED, "INTEGRITY_MISMATCH", measured_at
    )

    task = decision.task.task
    assert profile.schema_version == 1
    assert (profile.node_id, profile.boot_id, profile.request_id) == (NODE_ID, BOOT_ID, "p1")
    assert profile.benchmark_config_hash == "1" * 64
    assert (profile.task_hash, profile.device_type, profile.ram_bytes) == (
        task.task_hash,
        task.device_type,
        task.ram_bytes,
    )
    assert profile.status == registry_pb2.PROFILE_STATUS_REJECTED
    assert profile.reason_code == "INTEGRITY_MISMATCH"
    assert profile.measured_at == measured_at
    assert not profile.series
