"""The agent's copy of the collective contract equals the pinned submodule (no drift)."""

from __future__ import annotations

import json
from typing import Any

from sprut_worker.agent import collective_contract as c
from sprut_worker.agent.contract import MAX_STRING_BYTES, TEXT_PATTERN
from tests.conformance.vectors import CONTRACTS_DIR


def _registry(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (CONTRACTS_DIR / "registry" / name).read_text(encoding="utf-8")
    )
    return data


COLLECTIVES = _registry("collectives.json")
NODE_REGISTRY = _registry("node-registry.json")


def test_limits_and_probe_protocol() -> None:
    limits = COLLECTIVES["limits"]
    network = COLLECTIVES["network"]

    assert limits["probe_timeout_ms"] == c.PROBE_TIMEOUT_MS
    assert limits["probe_retry_interval_ms"] == c.PROBE_RETRY_INTERVAL_MS
    assert limits["probe_window_ms"] == c.PROBE_WINDOW_MS
    assert limits["probe_listen_ms"] == c.PROBE_LISTEN_MS
    assert limits["default_tcpstore_port"] == c.DEFAULT_TCPSTORE_PORT
    assert limits["max_world_size"] == c.MAX_WORLD_SIZE
    assert network["min_port"] == c.MIN_PORT
    assert tuple(network["purposes"]) == c.PURPOSES
    assert tuple(network["probed_purposes"]) == c.PROBED_PURPOSES
    assert tuple(network["probe_outcomes"]) == c.PROBE_OUTCOMES
    protocol = network["probe_protocol"]
    assert protocol == {
        "version": c.PROBE_PROTOCOL_VERSION,
        "encoding": "ascii",
        "request": c.PROBE_REQUEST,
        "reply": c.PROBE_REPLY,
        "max_line_bytes": c.MAX_PROBE_LINE_BYTES,
    }
    assert (
        tuple((entry["class"], tuple(entry["prefixes"])) for entry in network["address_classes"])
        == c.ADDRESS_CLASSES
    )


def test_probe_violations_are_all_checked_by_the_agent_in_order() -> None:
    violations = COLLECTIVES["network"]["probe_violations"]

    assert tuple(v["violation"] for v in violations) == c.PROBE_VIOLATIONS
    assert all("agent" in v["checked_by"] for v in violations)
    assert {v["reason_code"] for v in violations} == {c.CollectiveReason.NETWORK_PROBE_INVALID}
    assert tuple(COLLECTIVES["network"]["probe_rejection_reason_codes"]) == (
        c.PROBE_REJECTION_REASONS
    )


def test_attempt_violations_with_reason_codes_and_the_agent_subset() -> None:
    expected = tuple(
        (v["violation"], v["reason_code"], "agent" in v["checked_by"])
        for v in COLLECTIVES["attempt_violations"]
    )

    assert tuple((name, str(reason), agent) for name, reason, agent in c.ATTEMPT_VIOLATIONS) == (
        expected
    )


def test_reason_codes_are_registered() -> None:
    registered = {r["code"] for r in _registry("reason-codes.json")["reason_codes"] if "code" in r}

    assert {str(r) for r in c.CollectiveReason} <= registered


def test_rpcs_and_their_policies() -> None:
    rpcs = {r["name"]: r for r in COLLECTIVES["rpcs"]}

    assert set(rpcs) == {rpc.value for rpc in c.CollectiveRpc}
    for rpc, policy in c.COLLECTIVE_RPC_POLICIES.items():
        assert rpcs[rpc]["caller"] == "node"
        assert NODE_REGISTRY["limits"][rpcs[rpc]["deadline"]] == policy.deadline_ms
        assert rpcs[rpc]["retry"] == policy.retry


def test_bounds_are_the_merged_registries() -> None:
    ours, theirs = COLLECTIVES["bounds"], NODE_REGISTRY["bounds"]
    formats = {**theirs["formats"], **ours["formats"]}
    fields = [*theirs["fields"], *ours["fields"]]

    assert {name: p.pattern for name, p in c.FORMATS.items()} == formats
    assert {f["field"]: f["max_items"] for f in ours["fields"] if "max_items" in f} == c.MAX_ITEMS
    assert {f["field"]: f["max_bytes"] for f in ours["fields"] if "max_bytes" in f} == c.MAX_BYTES
    assert {
        f["field"]: f["max_code_points"] for f in ours["fields"] if "max_code_points" in f
    } == c.MAX_CODE_POINTS
    assert {f["field"] for f in fields if f.get("unspecified_allowed")} == c.UNSPECIFIED_ALLOWED
    assert {f["field"] for f in fields if f.get("empty_allowed")} == c.EMPTY_ALLOWED
    assert theirs["max_string_bytes"] == MAX_STRING_BYTES
    assert theirs["text_pattern"] == TEXT_PATTERN.pattern
