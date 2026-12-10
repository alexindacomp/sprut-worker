"""Identity of the node: node_id from the mounted certificate, boot_id from the kernel.

node_id is assigned by the operator when the node certificate is issued and
is read from its single URI SAN (docs/node-registry.md 2, rule 1); the agent
never mints one. boot_id is the Linux boot identity (registry.proto
NodeCapabilities.boot_id).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization

from sprut_worker.agent.contract import (
    BOOT_ID_PATTERN,
    NODE_ID_PATTERN,
    NODE_URI_SAN_PREFIX,
    OPERATOR_NAME_PATTERN,
    OPERATOR_URI_SAN_PREFIX,
)

LINUX_BOOT_ID_PATH: Final = Path("/proc/sys/kernel/random/boot_id")
_MAX_BOOT_ID_BYTES: Final = 64


class IdentityError(Exception):
    """The node certificate or the boot identity cannot be used (no secret in the message)."""


@dataclass(frozen=True)
class CertificateIdentity:
    """What the identity rule reads from a leaf certificate.

    ``role``/``id`` are None when the certificate has no usable identity;
    ``fingerprint`` is the lowercase hex SHA-256 of the leaf DER (a public value).
    """

    role: str | None
    id: str | None
    fingerprint: str


@dataclass(frozen=True)
class NodeIdentity:
    node_id: str
    fingerprint: str


def certificate_identity(certificate: x509.Certificate) -> CertificateIdentity:
    """Role and id of the single URI SAN of ``certificate`` (rule 1); other SANs are ignored."""
    fingerprint = certificate.fingerprint(hashes.SHA256()).hex()
    try:
        san = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        uris = san.value.get_values_for_type(x509.UniformResourceIdentifier)
    except (x509.ExtensionNotFound, ValueError):
        return CertificateIdentity(None, None, fingerprint)
    if len(uris) != 1:
        return CertificateIdentity(None, None, fingerprint)
    (uri,) = uris
    if uri.startswith(NODE_URI_SAN_PREFIX):
        node_id = uri.removeprefix(NODE_URI_SAN_PREFIX)
        if NODE_ID_PATTERN.fullmatch(node_id):
            return CertificateIdentity("node", node_id, fingerprint)
    elif uri.startswith(OPERATOR_URI_SAN_PREFIX):
        name = uri.removeprefix(OPERATOR_URI_SAN_PREFIX)
        if OPERATOR_NAME_PATTERN.fullmatch(name):
            return CertificateIdentity("operator", name, fingerprint)
    return CertificateIdentity(None, None, fingerprint)


def node_identity(certificate_pem: bytes) -> NodeIdentity:
    """The node identity of the leaf (first) certificate of a PEM chain.

    Raises IdentityError when the leaf has no usable identity or is not a node
    certificate (an operator certificate never calls node RPCs).
    """
    try:
        chain = x509.load_pem_x509_certificates(certificate_pem)
    except ValueError as exc:
        raise IdentityError("the node certificate is not a PEM X.509 certificate") from exc
    identity = certificate_identity(chain[0])
    if identity.role != "node" or identity.id is None:
        raise IdentityError(
            "the node certificate has no usable node identity "
            "(exactly one URI SAN urn:sprut:node:<lowercase UUID>)"
        )
    return NodeIdentity(identity.id, identity.fingerprint)


def verify_key_pair(certificate_pem: bytes, private_key_pem: bytes) -> None:
    """Raises IdentityError unless the key is the unencrypted private key of the leaf certificate.

    A wrong key would otherwise only show as a failed TLS handshake
    (UNAVAILABLE), indistinguishable from an unreachable coordinator.
    """
    try:
        leaf = x509.load_pem_x509_certificates(certificate_pem)[0]
        key = serialization.load_pem_private_key(private_key_pem, password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
        raise IdentityError("the node private key is not an unencrypted PEM private key") from exc
    public = serialization.PublicFormat.SubjectPublicKeyInfo
    encoding = serialization.Encoding.DER
    if key.public_key().public_bytes(encoding, public) != leaf.public_key().public_bytes(
        encoding, public
    ):
        raise IdentityError("the node private key does not belong to the node certificate")


def read_boot_id(path: Path = LINUX_BOOT_ID_PATH) -> str:
    """The boot identity: the file's lowercase UUID without the trailing newline."""
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BOOT_ID_BYTES + 1)
    except OSError as exc:
        raise IdentityError(f"cannot read the boot identity from {path}") from exc
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise IdentityError(f"the boot identity in {path} is not a lowercase UUID") from exc
    boot_id = text.removesuffix("\n")
    if len(raw) > _MAX_BOOT_ID_BYTES or not BOOT_ID_PATTERN.fullmatch(boot_id):
        raise IdentityError(f"the boot identity in {path} is not a lowercase UUID")
    return boot_id
