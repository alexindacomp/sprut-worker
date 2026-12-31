"""Conformance of the trainer's decisions against the collectives vectors of the pinned contracts.

tensor-schemas.json (schema rules, flatten offsets, tensor_schema_hash, first
messages), collective-checks.json (status table, operation sequence, smoke
result) and latency-reports.json (one CollectiveLatency); the AttemptPlan
digest of canonical-json/object-hash-attempt-plan.json. The aggregate of
latency-reports.json (maxima over the ranks) is the coordinator's and is not
run here.
"""

from __future__ import annotations

from typing import Any

import pytest

from sprut_worker.trainer.checks import (
    hello_verdict,
    latency_statistics,
    latency_verdict,
    smoke_operations,
    smoke_result_verdict,
    status_table_verdict,
)
from sprut_worker.trainer.protocol import (
    CollectiveLatency,
    SmokeParams,
    SmokeResult,
    parse_plan,
    tensors_from_json,
)
from sprut_worker.trainer.schema import SchemaError, tensor_layout
from tests.conformance import vectors

TENSORS = "collectives/tensor-schemas.json"
CHECKS = "collectives/collective-checks.json"
LATENCY = "collectives/latency-reports.json"


def _smoke(doc: dict[str, Any]) -> SmokeParams:
    return SmokeParams(
        tuple(doc["buffer_elements"]),
        doc["warmup_iterations"],
        doc["measured_iterations"],
        doc["sequence_check_ops"],
        doc["sequence_check_elements"],
    )


@vectors.parametrize_cases(TENSORS)
def test_tensor_schema(case: dict[str, Any]) -> None:
    tensors = tensors_from_json(case["tensors"], "tensors")
    try:
        layout = tensor_layout(tensors)
    except SchemaError as exc:
        got: dict[str, Any] = {"result": "invalid", "violation": exc.violation}
    else:
        got = {
            "result": "valid",
            "tensors": [
                {"name": s.name, "offset": s.offset, "elements": s.elements} for s in layout.slots
            ],
            "total_elements": layout.total_elements,
            "tensor_schema_hash": layout.tensor_schema_hash,
        }

    assert got == case["expected"]


@vectors.parametrize_cases(
    TENSORS,
    key="hello_cases",
    parked_cases=dict.fromkeys(
        (
            "three-ranks-agree",  # hello_digest is taken without the mac member
            "auth-rank-1-unparseable",
            "auth-rank-1-no-mac",
            "auth-rank-1-short-mac",
            "auth-rank-2-other-secret",
            "auth-rank-1-mac-of-rank-0",
            "auth-checked-before-fields",
            "qa-auth-mac-uppercase",
            "qa-auth-rank-0-wrong-key",
            "qa-auth-rank-0-unparseable",
            "qa-auth-duplicate-key",
            "qa-auth-extra-field",
        ),
        "the MAC of the trainer's first message",
    ),
)
def test_first_messages(case: dict[str, Any]) -> None:
    verdict = hello_verdict(case["hellos"])
    if verdict.abort is None:
        got: dict[str, Any] = {"result": "ok", "hello_digest": verdict.hello_digest}
    else:
        got = {
            "result": "abort",
            "reason_code": verdict.abort.reason_code,
            "rank": verdict.abort.rank,
            "field": verdict.abort.field,
        }

    assert got == case["expected"]


@vectors.parametrize_cases(CHECKS, key="status_cases")
def test_status_table(case: dict[str, Any]) -> None:
    abort = status_table_verdict(case["rows"], case["expected_count"])
    got: dict[str, Any] = (
        {"result": "ok"}
        if abort is None
        else {
            "result": "abort",
            "reason_code": abort.reason_code,
            "rank": abort.rank,
            "field": abort.field,
        }
    )

    assert got == case["expected"]


def _rows(counts: list[int]) -> list[list[int]]:
    """A status table that agrees on everything but ``count`` (seq 5, all_reduce, float32)."""
    return [[1, 5, 1, 1, 128, 0, count] for count in counts]


@pytest.mark.parametrize(
    ("wrong", "first"),
    [((i, j), i) for i in range(4) for j in range(i + 1, 4)],
    ids=lambda v: str(v),
)
def test_status_count_mismatch_names_the_first_wrong_rank(
    wrong: tuple[int, int], first: int
) -> None:
    # #9 item 8 (docs/collectives.md 6.2 rule 4 per row): with two wrong rows in any places,
    # the lower rank is reported, also when +1 and -1 would cancel out in a sum.
    counts = [128] * 4
    counts[wrong[0]], counts[wrong[1]] = 129, 127

    abort = status_table_verdict(_rows(counts), 512)

    assert abort is not None
    assert (abort.reason_code, abort.rank, abort.field) == ("COUNT_MISMATCH", first, "count")


@pytest.mark.parametrize("count", [128, 129], ids=["floor", "ceil"])
def test_status_count_not_divisible_by_world_size_is_rejected_on_rank_0(count: int) -> None:
    # 385 elements cannot be split over 3 ranks: no per-rank count is right (never multiplied).
    abort = status_table_verdict(_rows([count] * 3), 385)

    assert abort is not None
    assert (abort.reason_code, abort.rank, abort.field) == ("COUNT_MISMATCH", 0, "count")


def test_status_count_equal_rows_pass_only_at_the_exact_share() -> None:
    assert status_table_verdict(_rows([128] * 3), 384) is None
    assert status_table_verdict(_rows([2**62] * 4), 2**64) is None  # no int64 product needed


@vectors.parametrize_cases(CHECKS, key="sequence_cases")
def test_operation_sequence(case: dict[str, Any]) -> None:
    assert smoke_operations(_smoke(case["smoke"]), case["schema_total"]) == case["expected"]


def _latency(elements: int) -> CollectiveLatency:
    return CollectiveLatency(elements, elements * 4, 10, (1,) * 100, 1, 1, 100)


@vectors.parametrize_cases(CHECKS, key="smoke_result_cases")
def test_smoke_result(case: dict[str, Any]) -> None:
    doc = case["result"]
    result = SmokeResult(
        latencies=tuple(_latency(n) for n in doc["latency_elements"]),
        tensor_ops=doc["tensor_ops"],
        final_seq=doc["final_seq"],
        buffer_bytes_before=doc["buffer_bytes_before"],
        buffer_bytes_after=doc["buffer_bytes_after"],
        rss_bytes_before=0,
        rss_bytes_after=0,
        sum_mismatches=doc["sum_mismatches"],
        unflatten_mismatches=doc["unflatten_mismatches"],
    )

    violations = smoke_result_verdict(_smoke(case["smoke"]), result)

    assert {"passed": not violations, "violations": violations} == case["expected"]


@vectors.parametrize_cases(LATENCY)
def test_latency_report(case: dict[str, Any]) -> None:
    latency = CollectiveLatency.from_json(case["latency"])
    smoke = case["smoke"]

    violation = latency_verdict(smoke["warmup_iterations"], smoke["measured_iterations"], latency)

    if violation is None:
        median, p95 = latency_statistics(latency.samples_us)
        got: dict[str, Any] = {"result": "valid", "median_us": median, "p95_us": p95}
    else:
        got = {"result": "invalid", "violation": violation}
    assert got == case["expected"]


def test_attempt_plan_digest_is_the_object_hash_of_its_json_form() -> None:
    vector = vectors.load("canonical-json/object-hash-attempt-plan.json")

    plan = parse_plan(vector["input"])

    assert plan.plan_digest == vector["sha256"]
    assert (plan.world_size, plan.ranks) == (2, (0, 1))


@pytest.mark.parametrize(
    ("test", "relative", "key"),
    [
        pytest.param(test_tensor_schema, TENSORS, "cases", id="tensor-schemas"),
        pytest.param(test_first_messages, TENSORS, "hello_cases", id="hello"),
        pytest.param(test_status_table, CHECKS, "status_cases", id="status"),
        pytest.param(test_operation_sequence, CHECKS, "sequence_cases", id="sequence"),
        pytest.param(test_smoke_result, CHECKS, "smoke_result_cases", id="smoke-result"),
        pytest.param(test_latency_report, LATENCY, "cases", id="latency"),
    ],
)
def test_runner_covers_every_case_of_its_vector_file(test: Any, relative: str, key: str) -> None:
    marks = [m for m in getattr(test, "pytestmark", []) if m.name == "parametrize"]
    ids = [str(p.id) for p in marks[0].args[1]]

    assert ids == [case["name"] for case in vectors.load(relative)[key]]
