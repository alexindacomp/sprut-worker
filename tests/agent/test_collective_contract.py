"""The agent's copy of the collective contract equals the pinned submodule (no drift)."""

from __future__ import annotations

import json
from typing import Any

from sprut_worker.agent import collective_contract as c
from sprut_worker.agent.contract import MAX_STRING_BYTES, TEXT_PATTERN
from tests.conformance.vectors import CONTRACTS_DIR, parked


def _registry(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (CONTRACTS_DIR / "registry" / name).read_text(encoding="utf-8")
    )
    return data


COLLECTIVES = _registry("collectives.json")
NODE_REGISTRY = _registry("node-registry.json")


# Registry entries of contracts v0.11.0 whose behaviour is parked (sprut-worker#15). The tests
# below compare with exactly these entries on top of the agent's copy, so any other difference
# still fails; the skipped tests are the comparisons without them.
PARKED_PROBE_OUTCOMES = ("auth_failed",)
PARKED_PROBE_VIOLATIONS = ("probe_secret",)
PARKED_ATTEMPT_VIOLATIONS = {
    "preflight_stale": ("PEER_UNREACHABLE", False),
    "secret_invalid": ("ATTEMPT_PLAN_INVALID", True),
}
PARKED_MAX_ITEMS = {"NetworkPlan.firewall": 2}
PARKED_MAX_BYTES = {"Command.peer_secret": 16}


@parked("probe outcome auth_failed")
def test_probe_outcomes() -> None:
    assert tuple(COLLECTIVES["network"]["probe_outcomes"]) == c.PROBE_OUTCOMES


@parked("probe protocol version 2 (nonce and MAC)")
def test_probe_protocol() -> None:
    protocol = COLLECTIVES["network"]["probe_protocol"]

    assert (protocol["version"], protocol["request"], protocol["reply"]) == (
        c.PROBE_PROTOCOL_VERSION,
        c.PROBE_REQUEST,
        c.PROBE_REPLY,
    )


@parked("probe violation probe_secret")
def test_probe_violations() -> None:
    violations = COLLECTIVES["network"]["probe_violations"]

    assert tuple(v["violation"] for v in violations) == c.PROBE_VIOLATIONS


@parked("attempt violations preflight_stale and secret_invalid")
def test_attempt_violations() -> None:
    names = [v["violation"] for v in COLLECTIVES["attempt_violations"]]

    assert names == [name for name, _, _ in c.ATTEMPT_VIOLATIONS]


@parked("bounds of NetworkPlan.firewall and Command.peer_secret")
def test_bounds_of_firewall_and_peer_secret() -> None:
    assert c.MAX_ITEMS.items() >= PARKED_MAX_ITEMS.items()
    assert c.MAX_BYTES.items() >= PARKED_MAX_BYTES.items()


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
    assert tuple(network["probe_outcomes"]) == (*c.PROBE_OUTCOMES, *PARKED_PROBE_OUTCOMES)
    protocol = network["probe_protocol"]
    assert protocol["encoding"] == "ascii"
    assert protocol["max_line_bytes"] == c.MAX_PROBE_LINE_BYTES
    assert (
        tuple((entry["class"], tuple(entry["prefixes"])) for entry in network["address_classes"])
        == c.ADDRESS_CLASSES
    )


def test_probe_violations_are_all_checked_by_the_agent_in_order() -> None:
    violations = COLLECTIVES["network"]["probe_violations"]

    assert tuple(v["violation"] for v in violations) == (
        *c.PROBE_VIOLATIONS,
        *PARKED_PROBE_VIOLATIONS,
    )
    assert all("agent" in v["checked_by"] for v in violations)
    assert {v["reason_code"] for v in violations} == {c.CollectiveReason.NETWORK_PROBE_INVALID}
    assert tuple(COLLECTIVES["network"]["probe_rejection_reason_codes"]) == (
        c.PROBE_REJECTION_REASONS
    )


def test_attempt_violations_with_reason_codes_and_the_agent_subset() -> None:
    expected = tuple(
        (v["violation"], v["reason_code"], "agent" in v["checked_by"])
        for v in COLLECTIVES["attempt_violations"]
        if v["violation"] not in PARKED_ATTEMPT_VIOLATIONS
    )

    assert {
        v["violation"]: (v["reason_code"], "agent" in v["checked_by"])
        for v in COLLECTIVES["attempt_violations"]
        if v["violation"] in PARKED_ATTEMPT_VIOLATIONS
    } == PARKED_ATTEMPT_VIOLATIONS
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
    assert {f["field"]: f["max_items"] for f in ours["fields"] if "max_items" in f} == {
        **c.MAX_ITEMS,
        **PARKED_MAX_ITEMS,
    }
    assert {f["field"]: f["max_bytes"] for f in ours["fields"] if "max_bytes" in f} == {
        **c.MAX_BYTES,
        **PARKED_MAX_BYTES,
    }
    assert {
        f["field"]: f["max_code_points"] for f in ours["fields"] if "max_code_points" in f
    } == c.MAX_CODE_POINTS
    assert {f["field"] for f in fields if f.get("unspecified_allowed")} == c.UNSPECIFIED_ALLOWED
    assert {f["field"] for f in fields if f.get("empty_allowed")} == c.EMPTY_ALLOWED
    assert theirs["max_string_bytes"] == MAX_STRING_BYTES
    assert theirs["text_pattern"] == TEXT_PATTERN.pattern
