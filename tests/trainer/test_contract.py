"""The trainer's copy of the contract (trainer.contract) equals the pinned submodule."""

from __future__ import annotations

import json
from typing import Any

import pytest

from sprut_worker.trainer import contract as c
from tests.conformance.vectors import CONTRACTS_DIR, parked


@pytest.fixture(scope="module")
def registry() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (CONTRACTS_DIR / "registry/collectives.json").read_text(encoding="utf-8")
    )
    return data


def test_limits(registry: dict[str, Any]) -> None:
    limits = registry["limits"]

    assert limits["max_world_size"] == c.MAX_WORLD_SIZE
    assert limits["trainer_stall_grace_ms"] == c.TRAINER_STALL_GRACE_MS
    assert registry["network"]["min_port"] == c.MIN_PORT
    assert registry["network"]["interface_pattern"] == c.INTERFACE_PATTERN.pattern
    assert registry["bounds"]["formats"]["attempt_id"] == c.UUID_PATTERN.pattern
    assert registry["bounds"]["formats"]["plan_digest"] == c.HASH_PATTERN.pattern


def test_timeouts(registry: dict[str, Any]) -> None:
    bounds = {name: (t["min"], t["max"]) for name, t in registry["timeouts"].items()}

    assert bounds == c.TIMEOUT_BOUNDS


def test_smoke(registry: dict[str, Any]) -> None:
    smoke = registry["smoke"]

    assert smoke["dtype"] == c.SMOKE_DTYPE
    assert smoke["max_buffer_elements"] == c.MAX_BUFFER_ELEMENTS
    for name, bound in (
        ("warmup_iterations", c.WARMUP_ITERATIONS),
        ("measured_iterations", c.MEASURED_ITERATIONS),
        ("sequence_check_ops", c.SEQUENCE_CHECK_OPS),
    ):
        assert (smoke[name]["min"], smoke[name]["max"]) == bound
    assert tuple(smoke["smoke_result_violations"]) == c.SMOKE_RESULT_VIOLATIONS
    assert tuple(smoke["latency_violations"]) == c.LATENCY_VIOLATIONS
    assert tuple(smoke["wire_counter_sources"]) == c.WIRE_COUNTER_SOURCES
    fields = {f["field"]: f for f in registry["bounds"]["fields"]}
    assert fields["CollectiveSmoke.buffer_elements"]["max_items"] == c.MAX_BUFFER_SIZES
    assert fields["ReportAttemptRequest.detail"]["max_bytes"] == c.MAX_DETAIL_BYTES
    assert fields["ReportAttemptRequest.detail"]["max_code_points"] == c.MAX_DETAIL_CODE_POINTS


def test_tensor_schema(registry: dict[str, Any]) -> None:
    schema = registry["tensor_schema"]

    assert {d["dtype"]: d["bytes"] for d in schema["dtypes"]} == c.TENSOR_DTYPE_BYTES
    assert schema["name_pattern"] == c.TENSOR_NAME_PATTERN.pattern
    assert schema["max_tensors"] == c.MAX_TENSORS
    assert schema["max_dims"] == c.MAX_DIMS
    assert schema["max_total_elements"] == c.MAX_TOTAL_ELEMENTS
    assert tuple(schema["violations"]) == c.TENSOR_VIOLATIONS


def test_store(registry: dict[str, Any]) -> None:
    store = registry["store"]

    assert store["prefix"] == c.STORE_PREFIX
    assert store["hello_key"] == c.HELLO_KEY
    assert [(h["field"], h["reason_code"]) for h in store["hello_checks"]] == [
        (name, str(reason)) for name, reason in c.HELLO_CHECKS
    ]
    assert store["missing_hello_reason_code"] == c.MISSING_HELLO_REASON


def test_status_table(registry: dict[str, Any]) -> None:
    table = registry["status_table"]

    assert (table["dtype"], table["reduce"]) == ("int64", "sum")
    assert tuple(table["fields"]) == c.STATUS_FIELDS
    assert {k["name"]: k["code"] for k in table["op_kinds"]} == {
        k.name.lower(): k.value for k in c.OpKind
    }
    assert {d["name"]: d["code"] for d in table["dtypes"]} == {
        d.name.lower(): d.value for d in c.DtypeCode
    }
    assert {s["name"]: s["code"] for s in table["statuses"]} == {
        s.name.lower(): s.value for s in c.Status
    }
    assert {s["code"]: s["reason_code"] for s in table["statuses"] if s["reason_code"]} == {
        code: str(reason) for code, reason in c.STATUS_REASONS.items()
    }
    assert table["mismatch_reason_code"] == c.STATUS_MISMATCH_REASON
    assert table["count_reason_code"] == c.STATUS_COUNT_REASON


@parked("failure hello_auth_failed")
def test_the_failure_of_an_unauthenticated_first_message() -> None:
    assert c.FAILURES["hello_auth_failed"] == "PEER_AUTH_FAILED"


def test_failures(registry: dict[str, Any]) -> None:
    assert {f["detected"]: f["reason_code"] for f in registry["failures"]} == {
        **{name: str(reason) for name, reason in c.FAILURES.items()},
        "hello_auth_failed": "PEER_AUTH_FAILED",  # parked: sprut-worker#15
    }


def test_reason_codes_are_registered() -> None:
    reasons = json.loads((CONTRACTS_DIR / "registry/reason-codes.json").read_text(encoding="utf-8"))
    registered = {r["code"] for r in reasons["reason_codes"]}

    assert {str(r) for r in c.ReasonCode} <= registered
