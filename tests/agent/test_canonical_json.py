"""Canonical JSON and object_hash against test-vectors/canonical-json/ (docs/canonical-json.md)."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from sprut_worker.agent.canonical_json import CanonicalJsonError, canonicalize, object_hash
from tests.conformance import vectors


@pytest.mark.parametrize("case", vectors.files("canonical-json"))
def test_vector(case: dict[str, Any]) -> None:
    canonical = case["canonical"].encode("utf-8")

    assert (
        canonicalize(
            _hashed(case["input"]) if case["operation"] == "object_hash" else case["input"]
        )
        == canonical
    )
    assert hashlib.sha256(canonical).hexdigest() == case["sha256"]
    if case["operation"] == "object_hash":
        assert object_hash(case["input"], case.get("expected_kind")) == case["sha256"]


def _hashed(value: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in value.items() if k != "hash"}


@pytest.mark.parametrize(
    ("value", "category"),
    [
        pytest.param(1.0, "NON_INTEGER_NUMBER", id="integral-float"),
        pytest.param(float("nan"), "NON_FINITE_NUMBER", id="nan"),
        pytest.param(2**53, "INTEGER_OUT_OF_RANGE", id="above-max-safe"),
        pytest.param(-(2**53), "INTEGER_OUT_OF_RANGE", id="below-min-safe"),
        pytest.param(chr(0xD800), "INVALID_UNICODE", id="lone-surrogate"),
        pytest.param({chr(0xDC00): 1}, "INVALID_UNICODE", id="lone-surrogate-name"),
        pytest.param(b"bytes", "INVALID_JSON", id="bytes"),
    ],
)
def test_values_outside_the_restrictions_are_refused(value: Any, category: str) -> None:
    with pytest.raises(CanonicalJsonError) as exc:
        canonicalize(value)

    assert exc.value.category == category


def test_depth_64_is_accepted_and_65_refused() -> None:
    def nested(depth: int) -> Any:
        value: Any = []
        for _ in range(depth - 1):
            value = [value]
        return value

    assert canonicalize(nested(64)) == b"[" * 64 + b"]" * 64
    with pytest.raises(CanonicalJsonError) as exc:
        canonicalize(nested(65))
    assert exc.value.category == "DEPTH_LIMIT"


@pytest.mark.parametrize(
    ("value", "expected_kind", "category"),
    [
        pytest.param([], None, "INVALID_JSON", id="array"),
        pytest.param({"a": 1}, None, "INVALID_KIND", id="no-kind"),
        pytest.param({"kind": "Profile"}, None, "INVALID_KIND", id="kind-not-snake-case"),
        pytest.param({"kind": "model_manifest"}, "profile_task", "INVALID_KIND", id="other-kind"),
        pytest.param({"kind": "x", "hash": "A" * 64}, None, "INVALID_HASH_MEMBER", id="hash-upper"),
        pytest.param({"kind": "x", "hash": 1}, None, "INVALID_HASH_MEMBER", id="hash-number"),
    ],
)
def test_object_hash_refusals(value: Any, expected_kind: str | None, category: str) -> None:
    with pytest.raises(CanonicalJsonError) as exc:
        object_hash(value, expected_kind)

    assert exc.value.category == category
