"""node_id from the certificate (test-vectors/node-identity/) and boot_id from the kernel file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from cryptography import x509

from sprut_worker.agent.identity import (
    IdentityError,
    certificate_identity,
    node_identity,
    read_boot_id,
    verify_key_pair,
)
from tests.agent.pki import NODE_ID, TestCa
from tests.conformance import vectors

IDENTITY = "node-identity/cases.json"


def _certificate_pem(case: dict[str, Any]) -> bytes:
    pem: str = vectors.load(IDENTITY)["certificates"][case["certificate"]]
    return pem.encode("ascii")


@vectors.parametrize_cases(IDENTITY)
def test_identity_of_the_vector_certificate(case: dict[str, Any]) -> None:
    expected = case["expected"]

    identity = certificate_identity(x509.load_pem_x509_certificate(_certificate_pem(case)))

    assert (identity.role, identity.id) == (expected["role"], expected["id"])
    assert identity.fingerprint == expected["certificate_fingerprint"]


@vectors.parametrize_cases(IDENTITY)
def test_node_identity_only_from_a_node_certificate(case: dict[str, Any]) -> None:
    expected = case["expected"]

    if expected["role"] == "node":
        identity = node_identity(_certificate_pem(case))
        assert identity.node_id == expected["id"]
        assert identity.fingerprint == expected["certificate_fingerprint"]
    else:
        with pytest.raises(IdentityError):
            node_identity(_certificate_pem(case))


def test_node_identity_reads_the_leaf_of_a_chain() -> None:
    ca = TestCa()
    issued = ca.node()

    assert node_identity(issued.certificate_pem + ca.pem).node_id == NODE_ID


def test_node_identity_refuses_non_pem() -> None:
    with pytest.raises(IdentityError):
        node_identity(b"not a certificate")


def test_key_pair_matches() -> None:
    issued = TestCa().node()

    verify_key_pair(issued.certificate_pem, issued.key_pem)


@pytest.mark.parametrize("key", ["other", "garbage"])
def test_key_pair_mismatch_is_refused(key: str) -> None:
    ca = TestCa()
    issued = ca.node()
    key_pem = ca.node().key_pem if key == "other" else b"-----BEGIN PRIVATE KEY-----\n"

    with pytest.raises(IdentityError):
        verify_key_pair(issued.certificate_pem, key_pem)


BOOT_ID = "0f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"


@pytest.mark.parametrize("content", [BOOT_ID + "\n", BOOT_ID])
def test_boot_id_without_trailing_newline(tmp_path: Path, content: str) -> None:
    path = tmp_path / "загрузка id"
    path.write_text(content, encoding="ascii")

    assert read_boot_id(path) == BOOT_ID


@pytest.mark.parametrize(
    "content",
    [BOOT_ID.upper() + "\n", BOOT_ID + "\n\n", "", "0" * 32 + "\n", BOOT_ID + " \n"],
)
def test_malformed_boot_id_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "boot_id"
    path.write_text(content, encoding="ascii")

    with pytest.raises(IdentityError):
        read_boot_id(path)


def test_missing_boot_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IdentityError):
        read_boot_id(tmp_path / "missing")
