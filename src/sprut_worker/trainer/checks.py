"""The trainer's decisions as pure functions (docs/collectives.md 5.3, 6 and 8).

Every rank computes the same verdict from the same inputs, so no rank waits
in a collective the others skipped. The functions mirror the references of
sprut-contracts tools/validate.py (hello_verdict, status_table_verdict,
smoke_operations, smoke_result_verdict, latency_verdict) and are checked
against the vectors in tests/trainer/test_vectors.py.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.trainer import contract as c
from sprut_worker.trainer.contract import DtypeCode, OpKind, ReasonCode
from sprut_worker.trainer.protocol import CollectiveLatency, SmokeParams, SmokeResult


@dataclass(frozen=True)
class Abort:
    """Every rank stops before the guarded operation with ``reason_code``."""

    reason_code: ReasonCode
    rank: int | None
    field: str | None


# --- first message (5.3) ------------------------------------------------------------------


def trainer_hello(
    run_id: str, attempt_id: str, plan_digest: str, schema_hash: str
) -> dict[str, str]:
    return {
        "kind": "trainer_hello",
        "run_id": run_id,
        "attempt_id": attempt_id,
        "plan_digest": plan_digest,
        "tensor_schema_hash": schema_hash,
    }


@dataclass(frozen=True)
class HelloVerdict:
    abort: Abort | None
    hello_digest: str = ""


def hello_verdict(hellos: Sequence[Mapping[str, Any] | None]) -> HelloVerdict:
    """hellos[r] is rank r's first message, None when it did not arrive within store_connect_ms."""
    for rank, hello in enumerate(hellos):
        if hello is None:
            return HelloVerdict(Abort(c.MISSING_HELLO_REASON, rank, None))
    present = [h for h in hellos if h is not None]
    reference = present[0]
    for rank, hello in enumerate(present):
        for name, reason in c.HELLO_CHECKS:
            if hello.get(name) != reference.get(name):
                return HelloVerdict(Abort(reason, rank, name))
    return HelloVerdict(None, object_hash(dict(reference), "trainer_hello"))


# --- operation sequence (6.1) -----------------------------------------------------------------


class Phase(StrEnum):
    SCHEMA = "schema"
    WARMUP = "warmup"
    MEASURED = "measured"
    SEQUENCE_CHECK = "sequence_check"


@dataclass(frozen=True)
class TensorStep:
    """One status collective (status_seq) and the all_reduce(SUM) it guards (status_seq + 1)."""

    status_seq: int
    elements: int
    phase: Phase
    size_index: int = -1

    @property
    def reduce_seq(self) -> int:
        return self.status_seq + 1


def smoke_steps(smoke: SmokeParams, schema_total: int) -> tuple[list[TensorStep], int]:
    """The tensor steps in order and the sequence number of the final status collective."""
    steps: list[TensorStep] = []

    def add(elements: int, phase: Phase, size_index: int = -1) -> None:
        steps.append(TensorStep(2 * len(steps) + 1, elements, phase, size_index))

    add(schema_total, Phase.SCHEMA)
    for index, elements in enumerate(smoke.buffer_elements):
        for _ in range(smoke.warmup_iterations):
            add(elements, Phase.WARMUP, index)
        for _ in range(smoke.measured_iterations):
            add(elements, Phase.MEASURED, index)
    for _ in range(smoke.sequence_check_ops):
        add(smoke.sequence_check_elements, Phase.SEQUENCE_CHECK)
    return steps, 2 * len(steps) + 1


def smoke_counts(smoke: SmokeParams) -> tuple[int, int]:
    """(tensor_ops, final_seq) of a plan."""
    tensor_ops = (
        1
        + len(smoke.buffer_elements) * (smoke.warmup_iterations + smoke.measured_iterations)
        + smoke.sequence_check_ops
    )
    return tensor_ops, 2 * tensor_ops + 1


def smoke_operations(smoke: SmokeParams, schema_total: int) -> list[dict[str, Any]]:
    """The sequence of smoke_steps in the reference form of the vectors."""
    steps, final_seq = smoke_steps(smoke, schema_total)
    ops: list[dict[str, Any]] = []
    for step in steps:
        guarded = {"op": "all_reduce_sum", "dtype": "float32", "elements": step.elements}
        ops.append({"seq": step.status_seq, "op": "status_count", "guards": guarded})
        ops.append({"seq": step.reduce_seq, **guarded})
    none = {"op": "none", "dtype": "none", "elements": 0}
    ops.append({"seq": final_seq, "op": "status_count", "guards": none})
    return ops


# --- status/count collective (6.2) -----------------------------------------------------------


def status_row(
    seq: int, op_kind: OpKind, dtype: DtypeCode, element_count: int, status: int, count: int
) -> list[int]:
    """Rank r's row of the status table (present = 1)."""
    return [1, seq, int(op_kind), int(dtype), element_count, status, count]


def status_table_verdict(rows: Sequence[Sequence[int]], expected_count: int) -> Abort | None:
    """None if the guarded operation may run; rows is the table after all_reduce(SUM)."""
    f = {name: i for i, name in enumerate(c.STATUS_FIELDS)}
    for rank, row in enumerate(rows):
        if row[f["present"]] != 1:
            return Abort(c.STATUS_MISMATCH_REASON, rank, "present")
    for rank, row in enumerate(rows):
        for name in ("seq", "op_kind", "dtype", "element_count"):
            if row[f[name]] != rows[0][f[name]]:
                return Abort(c.STATUS_MISMATCH_REASON, rank, name)
    for rank, row in enumerate(rows):
        code = row[f["status"]]
        if code != 0:
            reason = c.STATUS_REASONS.get(code, ReasonCode.TRAINER_FAILED)
            return Abort(reason, rank, "status")
    # Rule 4 per row, ranks ascending (0.10.1, #23 QA-3): every row is visible after the
    # all_reduce, so +1 on one rank and -1 on another no longer cancel out. Divided, never
    # multiplied: count x world_size wraps in int64 (review round 1, SEC-4).
    world_size = len(rows)
    for rank, row in enumerate(rows):
        if expected_count % world_size != 0 or row[f["count"]] != expected_count // world_size:
            return Abort(c.STATUS_COUNT_REASON, rank, "count")
    return None


# --- latency (8) ----------------------------------------------------------------------------


def nearest_rank(sorted_samples: Sequence[int], percent: int) -> int:
    """Nearest-rank percentile: index ceil(n x p / 100) - 1 of the sorted samples."""
    return sorted_samples[(len(sorted_samples) * percent + 99) // 100 - 1]


def latency_statistics(samples: Sequence[int]) -> tuple[int, int]:
    """(median_us, p95_us) of a non-empty series."""
    ordered = sorted(samples)
    return nearest_rank(ordered, 50), nearest_rank(ordered, 95)


def latency_verdict(
    warmup_iterations: int, measured_iterations: int, latency: CollectiveLatency
) -> str | None:
    """The first latency_violations rule ``latency`` breaks, None if it is valid."""
    samples = latency.samples_us
    statistics = latency_statistics(samples) if samples else None
    wire = latency.wire
    checks = {
        "payload_bytes": latency.payload_bytes != latency.elements * 4,
        "warmup": latency.warmup_iterations != warmup_iterations,
        "sample_count": len(samples) != measured_iterations,
        "statistics": (latency.median_us, latency.p95_us) != statistics,
        "wall_clock": latency.wall_clock_us < sum(samples),
        "wire_source": wire is not None
        and (str(wire.source) not in c.WIRE_COUNTER_SOURCES or wire.interface == ""),
    }
    return next((v for v in c.LATENCY_VIOLATIONS if checks[v]), None)


# --- smoke result (6.3) -----------------------------------------------------------------------


def smoke_result_verdict(smoke: SmokeParams, result: SmokeResult) -> list[str]:
    """The smoke_result_violations ``result`` breaks; empty when it passes (T20, T21, T26)."""
    tensor_ops, final_seq = smoke_counts(smoke)
    checks = {
        "tensor_ops": result.tensor_ops != tensor_ops,
        "final_seq": result.final_seq != final_seq,
        "latencies": [lat.elements for lat in result.latencies] != list(smoke.buffer_elements),
        "buffer_growth": result.buffer_bytes_after != result.buffer_bytes_before,
        "sum_mismatch": result.sum_mismatches != 0,
        "unflatten_mismatch": result.unflatten_mismatches != 0,
    }
    return [v for v in c.SMOKE_RESULT_VIOLATIONS if checks[v]]
