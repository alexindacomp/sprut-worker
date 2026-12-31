"""The agent's copy of the contract (sprut_worker.agent.contract) equals the pinned submodule."""

from __future__ import annotations

import json
from typing import Any

import grpc
import pytest

from sprut_worker.agent import contract as c
from tests.conformance.vectors import CONTRACTS_DIR, parked


def _json(relative: str) -> Any:
    return json.loads((CONTRACTS_DIR / relative).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def registry() -> dict[str, Any]:
    data: dict[str, Any] = _json("registry/node-registry.json")
    return data


@parked("the lower bound of the heartbeat interval")
def test_the_heartbeat_interval_has_a_lower_bound(registry: dict[str, Any]) -> None:
    minimum = registry["limits"]["heartbeat_min_interval_ms"]

    assert getattr(c, "HEARTBEAT_MIN_INTERVAL_MS", None) == minimum


def test_limits(registry: dict[str, Any]) -> None:
    limits = registry["limits"]

    assert {
        # Parked (sprut-worker#15): the agent does not clamp to it yet.
        "heartbeat_min_interval_ms": 1000,
        "heartbeat_interval_ms": c.HEARTBEAT_INTERVAL_MS,
        "lease_ms": c.LEASE_MS,
        "rpc_deadline_ms": c.RPC_DEADLINE_MS,
        "command_poll_hold_ms": limits["command_poll_hold_ms"],
        "command_poll_deadline_ms": c.COMMAND_POLL_DEADLINE_MS,
        "profile_deadline_max_ms": c.PROFILE_DEADLINE_MAX_MS,
        "max_message_bytes": c.MAX_MESSAGE_BYTES,
        "max_retries": c.MAX_RETRIES,
        "retry_backoff_initial_ms": c.RETRY_BACKOFF_INITIAL_MS,
        "retry_backoff_max_ms": c.RETRY_BACKOFF_MAX_MS,
    } == limits


def test_identity_rule(registry: dict[str, Any]) -> None:
    identity = registry["identity"]

    assert identity["uri_san_prefix"] == c.NODE_URI_SAN_PREFIX
    assert identity["operator_uri_san_prefix"] == c.OPERATOR_URI_SAN_PREFIX
    assert identity["node_id_pattern"] == c.NODE_ID_PATTERN.pattern
    assert identity["operator_name_pattern"] == c.OPERATOR_NAME_PATTERN.pattern


def test_profiling(registry: dict[str, Any]) -> None:
    profiling = registry["profiling"]

    assert tuple(profiling["microbatches"]) == c.MICROBATCHES
    assert profiling["warmup_iterations"] == c.WARMUP_ITERATIONS
    assert profiling["min_measured_iterations"] == c.MIN_MEASURED_ITERATIONS
    assert profiling["max_measured_iterations"] == c.MAX_MEASURED_ITERATIONS
    assert profiling["local_batch_min"] == c.LOCAL_BATCH_MIN
    assert profiling["local_batch_quantum"] == c.LOCAL_BATCH_QUANTUM
    assert profiling["global_batch"] == c.GLOBAL_BATCH
    assert profiling["unstable_spread_percent"] == c.UNSTABLE_SPREAD_PERCENT
    assert profiling["freshness_ms"] == c.FRESHNESS_MS
    assert profiling["invalidated_by"] == [reason.value for reason in c.Invalidation]


def test_bounds(registry: dict[str, Any]) -> None:
    bounds = registry["bounds"]
    formats = bounds["formats"]
    max_items = {f["field"]: f["max_items"] for f in bounds["fields"] if "max_items" in f}

    assert bounds["max_string_bytes"] == c.MAX_STRING_BYTES
    assert bounds["max_safe_integer"] == c.MAX_SAFE_INTEGER
    assert bounds["text_pattern"] == c.TEXT_PATTERN.pattern
    assert bounds["max_remembered_request_ids"] == c.MAX_REMEMBERED_REQUEST_IDS
    assert formats["boot_id"] == c.BOOT_ID_PATTERN.pattern
    assert formats["request_id"] == c.REQUEST_ID_PATTERN.pattern
    assert formats["digest"] == c.DIGEST_PATTERN.pattern
    assert formats["image_digest"] == c.IMAGE_DIGEST_PATTERN.pattern
    assert max_items["PollCommandsResponse.commands"] == c.MAX_COMMANDS_PER_POLL
    assert max_items["ProfileTask.microbatches"] == c.MAX_PROFILE_TASK_MICROBATCHES
    assert max_items["ProfileTask.local_batches"] == c.MAX_PROFILE_TASK_LOCAL_BATCHES
    assert max_items["TaskProfile.series"] == c.MAX_PROFILE_SERIES
    assert max_items["TimingSeries.samples_us"] == c.MAX_MEASURED_ITERATIONS
    assert max_items["NodeCapabilities.devices"] == c.MAX_DEVICES
    detail = next(f for f in bounds["fields"] if f["field"] == "PreflightCheck.detail")
    assert detail["max_bytes"] == c.MAX_PREFLIGHT_DETAIL_BYTES
    assert detail["max_code_points"] == c.MAX_PREFLIGHT_DETAIL_CODE_POINTS
    # ProfileTask strings have no max_bytes of their own: max_string_bytes applies.
    assert not [
        f for f in bounds["fields"] if f["field"].startswith("ProfileTask.") and "max_bytes" in f
    ]


def test_rpc_policies(registry: dict[str, Any]) -> None:
    node_rpcs = {r["name"]: r for r in registry["rpcs"] if r["caller"] == "node"}

    assert set(node_rpcs) == {rpc.value for rpc in c.RpcName}
    for rpc, policy in c.RPC_POLICIES.items():
        assert registry["limits"][node_rpcs[rpc]["deadline"]] == policy.deadline_ms
        assert node_rpcs[rpc]["retry"] == policy.retry
    assert {getattr(grpc.StatusCode, name) for name in registry["retry_on_grpc_codes"]} == (
        c.RETRY_ON_GRPC_CODES
    )


def test_agent_checks_are_the_agent_evaluated_checks_in_order(registry: dict[str, Any]) -> None:
    agent_checks = [
        p["check"] for p in registry["preflight_checks"] if p["evaluated_by"] == "agent"
    ]

    assert [check.value for check in c.AgentCheck] == agent_checks
    assert "versions" not in agent_checks


def test_rejection_reasons_follow_rpc_errors(registry: dict[str, Any]) -> None:
    for error in registry["rpc_errors"]:
        code = getattr(grpc.StatusCode, error["grpc_code"])
        reasons = {c.rejection_reason(rpc, code) for rpc in c.RpcName}
        expected = error["reason_code"] or ""
        if error["reason_code"] in (c.ReasonCode.VERSION_MISMATCH, c.ReasonCode.LEASE_EXPIRED):
            # FAILED_PRECONDITION: VERSION_MISMATCH on RegisterNode, LEASE_EXPIRED elsewhere.
            assert expected in reasons
        else:
            assert reasons == {expected}


def test_reason_codes_are_registered() -> None:
    registered = {r["code"] for r in _json("registry/reason-codes.json")["reason_codes"]}

    assert {code.value for code in c.ReasonCode} <= registered


def test_registry_states_are_the_node_registry_machine() -> None:
    machines = _json("registry/state-machines.json")["machines"]
    (machine,) = [m for m in machines if m["id"] == "node_registry"]

    assert {s["name"] for s in machine["states"]} == {state.value for state in c.RegistryState}


def test_rpc_error_detail_type_url_names_the_generated_message() -> None:
    from sprut.v1 import common_pb2

    assert c.RPC_ERROR_DETAIL_TYPE_URL.endswith(
        "/" + common_pb2.RpcErrorDetail.DESCRIPTOR.full_name
    )
