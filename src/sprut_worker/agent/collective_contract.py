"""Names, numbers and bounds of the collective contract that the agent uses.

They mirror the pinned sprut-contracts (registry/collectives.json, merged
with the bounds of registry/node-registry.json, and the reason-code
registry); the image does not ship contracts/, so the values are repeated
here and tests/agent/test_collective_contract.py fails when they drift from
the submodule. The trainer's own subset lives in sprut_worker.trainer.contract.
Rules: docs/collectives.md sections 2-4 and 7.1.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Final

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message

from sprut_worker.addresses import (
    IpAddress,
    IpNetwork,
    canonical_ip,
    canonical_prefix,
    ip_text,
    prefix_text,
    unmapped,
)
from sprut_worker.agent.contract import (
    MAX_STRING_BYTES,
    RPC_DEADLINE_MS,
    TEXT_PATTERN,
    RetryClass,
    RpcPolicy,
)
from sprut_worker.trainer.contract import MAX_WORLD_SIZE, MIN_PORT

__all__ = [
    "MAX_WORLD_SIZE",
    "MIN_PORT",
    "IpAddress",
    "IpNetwork",
    "canonical_ip",
    "canonical_prefix",
    "ip_text",
    "prefix_text",
    "unmapped",
]

# limits
PROBE_TIMEOUT_MS: Final = 2000
PROBE_RETRY_INTERVAL_MS: Final = 1000
PROBE_WINDOW_MS: Final = 30000
PROBE_LISTEN_MS: Final = 55000
DEFAULT_TCPSTORE_PORT: Final = 29500

# network
PURPOSES: Final = ("control", "tcpstore", "gloo")
PROBED_PURPOSES: Final = ("tcpstore", "gloo")
ADDRESS_CLASSES: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("unspecified", ("0.0.0.0/32", "::/128")),
    ("loopback", ("127.0.0.0/8", "::1/128")),
    ("link_local", ("169.254.0.0/16", "fe80::/10")),
    ("multicast", ("224.0.0.0/4", "ff00::/8")),
    ("broadcast", ("255.255.255.255/32",)),
    ("ipv4_mapped", ("::ffff:0:0/96",)),
    ("private", ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7")),
)
PUBLIC_CLASS: Final = "public"
PRIVATE_CLASS: Final = "private"
PROBE_OUTCOMES: Final = ("reachable", "refused", "timeout", "no_route", "wrong_peer")
PROBE_PROTOCOL_VERSION: Final = 1
PROBE_REQUEST: Final = "sprut-probe 1 {round_id} {from_node_id} {to_node_id} {purpose} {port}\n"
PROBE_REPLY: Final = "sprut-probe-ok 1 {round_id} {to_node_id}\n"
MAX_PROBE_LINE_BYTES: Final = 256
# At most max_world_size x 4 responder connections are open at once (SEC-4).
MAX_RESPONDER_CONNECTIONS: Final = MAX_WORLD_SIZE * 4
PROBE_VIOLATIONS: Final = (
    "probe_timing",
    "probe_members",
    "probe_targets",
    "probe_target_address",
    "probe_target_port",
)


class CollectiveReason(StrEnum):
    """Reason codes (registry/reason-codes.json) the agent reports for collectives."""

    NETWORK_PROBE_INVALID = "NETWORK_PROBE_INVALID"
    INTEGRITY_MISMATCH = "INTEGRITY_MISMATCH"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    ATTEMPT_PLAN_INVALID = "ATTEMPT_PLAN_INVALID"
    PLAN_CONFLICT = "PLAN_CONFLICT"
    PEER_UNREACHABLE = "PEER_UNREACHABLE"
    STALE_ATTEMPT = "STALE_ATTEMPT"
    RENDEZVOUS_TIMEOUT = "RENDEZVOUS_TIMEOUT"
    COLLECTIVE_TIMEOUT = "COLLECTIVE_TIMEOUT"
    TRAINER_FAILED = "TRAINER_FAILED"
    MEMORY_BUDGET = "MEMORY_BUDGET"


PROBE_REJECTION_REASONS: Final = (
    CollectiveReason.NETWORK_PROBE_INVALID,
    CollectiveReason.INTEGRITY_MISMATCH,
)

# attempt_violations in order: (violation, reason code, checked by the agent)
ATTEMPT_VIOLATIONS: Final[tuple[tuple[str, CollectiveReason, bool], ...]] = (
    ("schema_version", CollectiveReason.VERSION_MISMATCH, True),
    ("workload", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("identity", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("attempt_reused", CollectiveReason.PLAN_CONFLICT, True),
    ("attempt_number_not_increasing", CollectiveReason.PLAN_CONFLICT, True),
    ("world_size", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("members_not_sorted", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("ranks_invalid", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("selected_device", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("not_a_member", CollectiveReason.PLAN_CONFLICT, True),
    ("preflight_not_passed", CollectiveReason.PEER_UNREACHABLE, False),
    ("network_plan_not_accepted", CollectiveReason.PEER_UNREACHABLE, False),
    ("network_plan_mismatch", CollectiveReason.PLAN_CONFLICT, True),
    ("endpoint_conflict", CollectiveReason.PLAN_CONFLICT, False),
    ("rendezvous_mismatch", CollectiveReason.ATTEMPT_PLAN_INVALID, False),
    ("rendezvous_not_allowed", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("tensor_schema", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("tensor_schema_hash", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("timeouts", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
    ("smoke", CollectiveReason.ATTEMPT_PLAN_INVALID, True),
)
AGENT_ATTEMPT_VIOLATIONS: Final = tuple(name for name, _, agent in ATTEMPT_VIOLATIONS if agent)
ATTEMPT_VIOLATION_REASONS: Final = {name: reason for name, reason, _ in ATTEMPT_VIOLATIONS}


# --- RPCs ---------------------------------------------------------------------------


class CollectiveRpc(StrEnum):
    """The RPCs of CollectiveService (role node; the agent is their only caller)."""

    REPORT_NETWORK_PLAN = "ReportNetworkPlan"
    REPORT_NETWORK_PROBE = "ReportNetworkProbe"
    REPORT_ATTEMPT = "ReportAttempt"


COLLECTIVE_RPC_POLICIES: Final[dict[CollectiveRpc, RpcPolicy]] = {
    rpc: RpcPolicy(RPC_DEADLINE_MS, RetryClass.IDEMPOTENT) for rpc in CollectiveRpc
}


# --- bounds (docs/collectives.md 2; reference field_limit_verdict) -----------------------

_UUID: Final = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
_HEX64: Final = r"^[0-9a-f]{64}$"
# bounds.formats of both registries, by field name (any message).
FORMATS: Final[dict[str, re.Pattern[str]]] = {
    name: re.compile(pattern)
    for name, pattern in {
        "node_id": _UUID,
        "boot_id": _UUID,
        "request_id": r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
        "digest": _HEX64,
        "benchmark_config_hash": _HEX64,
        "certificate_fingerprint": _HEX64,
        "image_digest": r"^sha256:[0-9a-f]{64}$",
        "run_id": _UUID,
        "attempt_id": _UUID,
        "round_id": _UUID,
        "preflight_round_id": _UUID,
        "to_node_id": _UUID,
        "plan_hash": _HEX64,
        "network_plan_hash": _HEX64,
        "tensor_schema_hash": _HEX64,
        "plan_digest": _HEX64,
    }.items()
}
MAX_ITEMS: Final[dict[str, int]] = {
    "NetworkPlan.endpoints": 3,
    "NetworkPlan.allowed_prefixes": 16,
    "NetworkPlan.routes": 16,
    "NetworkProbe.members": 16,
    "NetworkProbe.targets": 30,
    "ReportNetworkProbeRequest.results": 30,
    "AttemptPlan.members": 16,
    "TensorSchema.tensors": 1024,
    "TensorSpec.shape": 8,
    "CollectiveSmoke.buffer_elements": 8,
    "SmokeResult.latencies": 8,
    "CollectiveLatency.samples_us": 1000,
}
MAX_BYTES: Final[dict[str, int]] = {
    "TensorSpec.name": 128,
    "TensorSpec.dtype": 16,
    "ReportAttemptRequest.detail": 1024,
}
MAX_CODE_POINTS: Final[dict[str, int]] = {"ReportAttemptRequest.detail": 256}
# 0.10.1 (sprut-contracts#25): NetworkAddress.kind UNSPECIFIED is the control bind's kind
# (rule 10 refuses it elsewhere); an empty ReportAttemptRequest.plan_digest confirms ABORTED
# of an attempt the agent never received a PrepareAttempt or StartAttempt for (docs 7.1).
UNSPECIFIED_ALLOWED: Final = frozenset({"NetworkPlan.wsl_networking_mode", "NetworkAddress.kind"})
EMPTY_ALLOWED: Final = frozenset(
    {"HeartbeatRequest.attempt_id", "ReportAttemptRequest.plan_digest"}
)


def items_ok(field: str, count: int) -> bool:
    """A repeated field ``Message.field`` holds at most its max_items."""
    return count <= MAX_ITEMS.get(field, count)


def string_ok(field: str, value: str) -> bool:
    """A string of ``Message.field``: bytes, code points, text_pattern and its format."""
    if len(value.encode("utf-8")) > MAX_BYTES.get(field, MAX_STRING_BYTES):
        return False
    if len(value) > MAX_CODE_POINTS.get(field, len(value)):
        return False
    if TEXT_PATTERN.fullmatch(value) is None:
        return False
    pattern = FORMATS.get(field.partition(".")[2])
    if pattern is None or (value == "" and field in EMPTY_ALLOWED):
        return True
    return pattern.fullmatch(value) is not None


def enum_ok(field: str, number: int, known: bool = True) -> bool:
    """An enum value is a member of its enum and not *_UNSPECIFIED (unless allowed)."""
    return known and (number != 0 or field in UNSPECIFIED_ALLOWED)


def message_violation(message: Message) -> str | None:
    """The first field of ``message`` (recursively) outside its bounds, as ``Message.field``.

    An agent never hashes or runs a NetworkProbe or attempt command with
    such a field (vectors collectives/request-limits.json).
    """
    name = message.DESCRIPTOR.name
    for field in message.DESCRIPTOR.fields:
        key = f"{name}.{field.name}"
        if (
            field.type == FieldDescriptor.TYPE_MESSAGE
            and not field.is_repeated
            and not message.HasField(field.name)
        ):
            continue  # an absent optional message (e.g. LatencySeries.wire) has no bounds
        value = getattr(message, field.name)
        values = list(value) if field.is_repeated else [value]
        if field.is_repeated and not items_ok(key, len(values)):
            return key
        for item in values:
            if field.type == FieldDescriptor.TYPE_MESSAGE:
                nested = message_violation(item)
                if nested is not None:
                    return nested
            elif field.type == FieldDescriptor.TYPE_STRING:
                if not string_ok(key, item):
                    return key
            elif field.enum_type is not None and not enum_ok(
                key, item, item in field.enum_type.values_by_number
            ):
                return key
    return None


# --- address classes ----------------------------------------------------------------------

_CLASS_NETWORKS: Final[tuple[tuple[str, tuple[IpNetwork, ...]], ...]] = tuple(
    (name, tuple(ipaddress.ip_network(p) for p in prefixes)) for name, prefixes in ADDRESS_CLASSES
)


def private_network(network: IpNetwork) -> bool:
    """``network`` lies inside one prefix of the ``private`` address class (no wider)."""
    for name, networks in _CLASS_NETWORKS:
        if name != PRIVATE_CLASS:
            continue
        for candidate in networks:
            if isinstance(network, ipaddress.IPv4Network):
                if isinstance(candidate, ipaddress.IPv4Network) and network.subnet_of(candidate):
                    return True
            elif isinstance(candidate, ipaddress.IPv6Network) and network.subnet_of(candidate):
                return True
    return False


def address_class(address: IpAddress) -> str:
    """The address class of network.address_classes; ``public`` for everything else."""
    for name, networks in _CLASS_NETWORKS:
        if any(n.version == address.version and address in n for n in networks):
            return name
    return PUBLIC_CLASS


def inside(address: IpAddress, prefixes: Sequence[IpNetwork]) -> bool:
    """``address`` lies in one of ``prefixes`` (of its IP version)."""
    return any(p.version == address.version and address in p for p in prefixes)
