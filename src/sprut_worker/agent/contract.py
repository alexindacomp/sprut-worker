"""Names and numbers of the node registry contract that the agent uses.

They mirror the pinned sprut-contracts (registry/node-registry.json, the
reason-code registry and the ``node_registry`` machine of
registry/state-machines.json); the image does not ship contracts/, so the
values are repeated here and tests/agent/test_contract.py fails when they
drift from the submodule. Rules: docs/node-registry.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import grpc

# limits (docs/node-registry.md 3)
HEARTBEAT_INTERVAL_MS: Final = 5000
LEASE_MS: Final = 20000
# The agent's own bounds of a coordinator-sent heartbeat_interval_ms (#4 SEC-1): the
# registry fixes 5000 with a lease of 20000; never faster than one heartbeat per second
# (no hot loop) and never slower than two per lease (the lease never lapses between them).
HEARTBEAT_INTERVAL_MIN_MS: Final = 1000
HEARTBEAT_INTERVAL_MAX_MS: Final = LEASE_MS // 2
# A state or reason code from the coordinator (#4 SEC-1); anything else is not logged as is.
WIRE_CODE_PATTERN: Final = re.compile(r"^[A-Z0-9_]{0,63}$")
RPC_DEADLINE_MS: Final = 5000
COMMAND_POLL_DEADLINE_MS: Final = 20000
PROFILE_DEADLINE_MAX_MS: Final = 120000
MAX_MESSAGE_BYTES: Final = 1048576
MAX_RETRIES: Final = 3
RETRY_BACKOFF_INITIAL_MS: Final = 1000
RETRY_BACKOFF_MAX_MS: Final = 4000

# identity (docs/node-registry.md 2)
NODE_URI_SAN_PREFIX: Final = "urn:sprut:node:"
OPERATOR_URI_SAN_PREFIX: Final = "urn:sprut:operator:"
NODE_ID_PATTERN: Final = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
OPERATOR_NAME_PATTERN: Final = re.compile(r"^[a-z0-9]([a-z0-9-]{0,62}[a-z0-9])?$")

# profiling (docs/node-registry.md 6)
MICROBATCHES: Final = (8, 16, 32, 64)
WARMUP_ITERATIONS: Final = 10
MIN_MEASURED_ITERATIONS: Final = 30
MAX_MEASURED_ITERATIONS: Final = 200
LOCAL_BATCH_MIN: Final = 8
LOCAL_BATCH_QUANTUM: Final = 8
GLOBAL_BATCH: Final = 256
# statistics and freshness (docs/node-registry.md 7, 8)
UNSTABLE_SPREAD_PERCENT: Final = 20
FRESHNESS_MS: Final = 900000

# bounds (docs/node-registry.md 3, Bounds); only the fields the agent checks
MAX_STRING_BYTES: Final = 256
MAX_SAFE_INTEGER: Final = 9007199254740991
# bounds.text_pattern: no control, zero-width, bidi or BOM characters. Built from
# code points so the source holds no invisible characters; equal to the JSON text.
_FORBIDDEN_TEXT: Final = (
    (0x00, 0x1F),
    (0x7F, 0x9F),
    (0x200B, 0x200F),
    (0x2028, 0x202E),
    (0x2066, 0x2069),
    (0xFEFF, 0xFEFF),
)
TEXT_PATTERN: Final = re.compile(
    "^[^" + "".join(chr(a) if a == b else f"{chr(a)}-{chr(b)}" for a, b in _FORBIDDEN_TEXT) + "]*$"
)
MAX_REMEMBERED_REQUEST_IDS: Final = 1024
BOOT_ID_PATTERN: Final = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
REQUEST_ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
DIGEST_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")
IMAGE_DIGEST_PATTERN: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_COMMANDS_PER_POLL: Final = 1
MAX_PROFILE_TASK_MICROBATCHES: Final = 4
MAX_PROFILE_TASK_LOCAL_BATCHES: Final = 32
MAX_PROFILE_SERIES: Final = 260
MAX_DEVICES: Final = 16
MAX_PREFLIGHT_DETAIL_BYTES: Final = 1024
MAX_PREFLIGHT_DETAIL_CODE_POINTS: Final = 256

# Versions of the structures the agent sends (registry.proto comments).
CAPABILITIES_SCHEMA_VERSION: Final = 1
TASK_PROFILE_SCHEMA_VERSION: Final = 1

# common.proto: the detail of a rejected call.
RPC_ERROR_DETAIL_TYPE_URL: Final = "type.googleapis.com/sprut.v1.RpcErrorDetail"


class ReasonCode(StrEnum):
    """Reason codes of the registry (registry/reason-codes.json) the agent uses."""

    AUTH_REJECTED = "AUTH_REJECTED"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    REQUEST_ID_CONFLICT = "REQUEST_ID_CONFLICT"
    COORDINATOR_UNREACHABLE = "COORDINATOR_UNREACHABLE"
    INTEGRITY_MISMATCH = "INTEGRITY_MISMATCH"
    BENCHMARK_FAILED = "BENCHMARK_FAILED"
    MEMORY_BUDGET = "MEMORY_BUDGET"
    DEVICE_UNAVAILABLE = "DEVICE_UNAVAILABLE"
    PEER_UNREACHABLE = "PEER_UNREACHABLE"
    DATA_HASH_MISMATCH = "DATA_HASH_MISMATCH"
    CUDA_UNAVAILABLE = "CUDA_UNAVAILABLE"
    PROFILE_EXPIRED = "PROFILE_EXPIRED"


class Invalidation(StrEnum):
    """Why a stored profile is not fresh (``profiling.invalidated_by``, sorted by name)."""

    AGE = "age"
    DEVICE = "device"
    IMAGE = "image"
    LIMITS = "limits"
    TASK = "task"
    THREADS = "threads"


class RegistryState(StrEnum):
    """States of the ``node_registry`` machine as the responses name them."""

    REGISTERED = "REGISTERED"
    PROFILING = "PROFILING"
    READY = "READY"
    BUSY = "BUSY"
    DRAINING = "DRAINING"
    OFFLINE = "OFFLINE"
    REJECTED = "REJECTED"


class AgentCheck(StrEnum):
    """The preflight checks the agent evaluates, in the order of ``preflight_checks``.

    ``versions`` is evaluated by the coordinator and is deliberately absent:
    the agent never sends it.
    """

    CPU_GLOO = "cpu_gloo"
    MEMORY = "memory"
    DEVICE = "device"
    PEER_ROUTE = "peer_route"


class RpcName(StrEnum):
    """The node-scoped RPCs of NodeRegistryService (the agent never calls ListNodes)."""

    REGISTER_NODE = "RegisterNode"
    REPORT_PREFLIGHT = "ReportPreflight"
    HEARTBEAT = "Heartbeat"
    POLL_COMMANDS = "PollCommands"
    REPORT_PROFILE = "ReportProfile"
    DRAIN_NODE = "DrainNode"
    LEAVE_NODE = "LeaveNode"


class RetryClass(StrEnum):
    IDEMPOTENT = "idempotent"
    SAFE = "safe"
    NEVER = "never"


@dataclass(frozen=True)
class RpcPolicy:
    deadline_ms: int
    retry: RetryClass


RPC_POLICIES: Final[dict[RpcName, RpcPolicy]] = {
    RpcName.REGISTER_NODE: RpcPolicy(RPC_DEADLINE_MS, RetryClass.IDEMPOTENT),
    RpcName.REPORT_PREFLIGHT: RpcPolicy(RPC_DEADLINE_MS, RetryClass.IDEMPOTENT),
    RpcName.HEARTBEAT: RpcPolicy(RPC_DEADLINE_MS, RetryClass.NEVER),
    RpcName.POLL_COMMANDS: RpcPolicy(COMMAND_POLL_DEADLINE_MS, RetryClass.SAFE),
    RpcName.REPORT_PROFILE: RpcPolicy(RPC_DEADLINE_MS, RetryClass.IDEMPOTENT),
    RpcName.DRAIN_NODE: RpcPolicy(RPC_DEADLINE_MS, RetryClass.IDEMPOTENT),
    RpcName.LEAVE_NODE: RpcPolicy(RPC_DEADLINE_MS, RetryClass.IDEMPOTENT),
}

RETRY_ON_GRPC_CODES: Final = frozenset(
    {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}
)


def rejection_reason(rpc: str, code: grpc.StatusCode) -> str:
    """The reason code ``rpc_errors`` gives a rejection of ``rpc`` with ``code``; "" if none.

    Used only when a rejection arrives without its RpcErrorDetail.
    FAILED_PRECONDITION is VERSION_MISMATCH on RegisterNode and LEASE_EXPIRED
    on every other node RPC (docs/node-registry.md 3, Errors).
    """
    if code in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED):
        return ReasonCode.AUTH_REJECTED
    if code == grpc.StatusCode.FAILED_PRECONDITION:
        if rpc == RpcName.REGISTER_NODE:
            return ReasonCode.VERSION_MISMATCH
        return ReasonCode.LEASE_EXPIRED
    if code == grpc.StatusCode.ALREADY_EXISTS:
        return ReasonCode.REQUEST_ID_CONFLICT
    return ""
