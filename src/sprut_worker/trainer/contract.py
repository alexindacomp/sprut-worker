"""Names and numbers of the collective contract that the trainer uses.

They mirror the pinned sprut-contracts (registry/collectives.json and the
reason-code registry); the image does not ship contracts/, so the values are
repeated here and tests/trainer/test_contract.py fails when they drift from
the submodule. Rules: docs/collectives.md sections 5, 6 and 8.
"""

from __future__ import annotations

import re
from enum import IntEnum, StrEnum
from typing import Final


class ReasonCode(StrEnum):
    """Reason codes (registry/reason-codes.json) a trainer can fail with."""

    RENDEZVOUS_TIMEOUT = "RENDEZVOUS_TIMEOUT"
    TENSOR_SCHEMA_MISMATCH = "TENSOR_SCHEMA_MISMATCH"
    STALE_ATTEMPT = "STALE_ATTEMPT"
    PLAN_CONFLICT = "PLAN_CONFLICT"
    COLLECTIVE_TIMEOUT = "COLLECTIVE_TIMEOUT"
    PEER_UNREACHABLE = "PEER_UNREACHABLE"
    COLLECTIVE_SEQUENCE_MISMATCH = "COLLECTIVE_SEQUENCE_MISMATCH"
    NONFINITE_GRADIENT = "NONFINITE_GRADIENT"
    MEMORY_BUDGET = "MEMORY_BUDGET"
    COUNT_MISMATCH = "COUNT_MISMATCH"
    TRAINER_FAILED = "TRAINER_FAILED"


# limits
MAX_WORLD_SIZE: Final = 16
TRAINER_STALL_GRACE_MS: Final = 5000
MIN_PORT: Final = 1024
INTERFACE_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,14}$")
UUID_PATTERN: Final = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HASH_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")

# timeouts: name -> (min, max) in ms
TIMEOUT_BOUNDS: Final[dict[str, tuple[int, int]]] = {
    "store_connect_ms": (1000, 60000),
    "process_group_init_ms": (1000, 120000),
    "collective_ms": (1000, 60000),
    "watchdog_kill_ms": (1000, 90000),
}

# smoke
SMOKE_DTYPE: Final = "float32"
MAX_BUFFER_ELEMENTS: Final = 1000000
MAX_BUFFER_SIZES: Final = 8
WARMUP_ITERATIONS: Final = (1, 100)
MEASURED_ITERATIONS: Final = (100, 1000)
SEQUENCE_CHECK_OPS: Final = (1000, 10000)
SMOKE_RESULT_VIOLATIONS: Final = (
    "tensor_ops",
    "final_seq",
    "latencies",
    "buffer_growth",
    "sum_mismatch",
    "unflatten_mismatch",
)
LATENCY_VIOLATIONS: Final = (
    "payload_bytes",
    "warmup",
    "sample_count",
    "statistics",
    "wall_clock",
    "wire_source",
)
WIRE_COUNTER_SOURCES: Final = ("interface_statistics",)

# tensor_schema
TENSOR_DTYPE_BYTES: Final[dict[str, int]] = {"float32": 4}
TENSOR_NAME_PATTERN: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,127}$")
MAX_TENSORS: Final = 1024
MAX_DIMS: Final = 8
MAX_TOTAL_ELEMENTS: Final = 1000000
TENSOR_VIOLATIONS: Final = (
    "tensor_count",
    "tensor_name",
    "tensor_name_duplicate",
    "tensor_dtype",
    "tensor_shape",
    "tensor_total",
)

# store: torch's PrefixStore joins prefix and key with "/", so the prefix is
# given without its trailing slash and the keys come out as
# "sprut/{attempt_id}/hello/{rank}".
STORE_PREFIX: Final = "sprut/{attempt_id}/"
HELLO_KEY: Final = "hello/{rank}"
HELLO_CHECKS: Final[tuple[tuple[str, ReasonCode], ...]] = (
    ("attempt_id", ReasonCode.STALE_ATTEMPT),
    ("run_id", ReasonCode.PLAN_CONFLICT),
    ("plan_digest", ReasonCode.PLAN_CONFLICT),
    ("tensor_schema_hash", ReasonCode.TENSOR_SCHEMA_MISMATCH),
)
MISSING_HELLO_REASON: Final = ReasonCode.RENDEZVOUS_TIMEOUT


# status_table
STATUS_FIELDS: Final = ("present", "seq", "op_kind", "dtype", "element_count", "status", "count")


class OpKind(IntEnum):
    NONE = 0
    ALL_REDUCE_SUM = 1


class DtypeCode(IntEnum):
    NONE = 0
    FLOAT32 = 1


class Status(IntEnum):
    OK = 0
    NONFINITE = 1
    OUT_OF_MEMORY = 2
    ERROR = 3


STATUS_REASONS: Final[dict[int, ReasonCode]] = {
    Status.NONFINITE: ReasonCode.NONFINITE_GRADIENT,
    Status.OUT_OF_MEMORY: ReasonCode.MEMORY_BUDGET,
    Status.ERROR: ReasonCode.TRAINER_FAILED,
}
STATUS_MISMATCH_REASON: Final = ReasonCode.COLLECTIVE_SEQUENCE_MISMATCH
STATUS_COUNT_REASON: Final = ReasonCode.COUNT_MISMATCH

# failures: detected -> reason code (docs/collectives.md 7.1)
FAILURES: Final[dict[str, ReasonCode]] = {
    "store_or_init_timeout": ReasonCode.RENDEZVOUS_TIMEOUT,
    "local_schema_differs": ReasonCode.TENSOR_SCHEMA_MISMATCH,
    "hello_attempt_differs": ReasonCode.STALE_ATTEMPT,
    "hello_plan_differs": ReasonCode.PLAN_CONFLICT,
    "hello_schema_differs": ReasonCode.TENSOR_SCHEMA_MISMATCH,
    "collective_timeout": ReasonCode.COLLECTIVE_TIMEOUT,
    "peer_connection_lost": ReasonCode.PEER_UNREACHABLE,
    "status_table_mismatch": ReasonCode.COLLECTIVE_SEQUENCE_MISMATCH,
    "status_nonfinite": ReasonCode.NONFINITE_GRADIENT,
    "status_out_of_memory": ReasonCode.MEMORY_BUDGET,
    "status_error": ReasonCode.TRAINER_FAILED,
    "count_mismatch": ReasonCode.COUNT_MISMATCH,
    "trainer_exited": ReasonCode.TRAINER_FAILED,
}

# bounds of collective.proto the trainer's output must keep
MAX_DETAIL_BYTES: Final = 1024
MAX_DETAIL_CODE_POINTS: Final = 256
