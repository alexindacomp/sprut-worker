"""Configuration of the node agent: a JSON file written by the host client.

    {
      "coordinator": {"address": "10.0.0.5:7443", "server_name": "coordinator.sprut"},
      "tls": {"ca_bundle": "/run/sprut/ca.pem", "certificate": "/run/sprut/node.pem",
              "private_key": "/run/sprut/node.key"},
      "state_dir": "/var/lib/sprut-agent",
      "owner_label": "",
      "peer_network": "10.0.0.0/24",
      "collectives": {"gloo_probe_port": 40000, "tcpstore_port": 29500},
      "capabilities": {"host": {...}, "engine": {...},
                       "worker": {"image_digest": "sha256:...", "image_index_digest": ""},
                       "budget": {...}, "device_policy": "DEVICE_POLICY_AUTO",
                       "agent_build_hash": "..."},
      "test_mode": {"fake_benchmark": {"behaviour": "ok", "compute_us": 1000}}
    }

``capabilities`` is NodeCapabilities in the Protobuf JSON mapping without
``schema_version``, ``node_id`` and ``boot_id``: the agent sets those itself
(node_id from the certificate, boot_id from the kernel). The agent also
probes ``devices`` and the worker's os, arch and Python/torch versions; the
configuration may not set them. ``peer_network`` (optional) is the private
network of the peers, an IP network in CIDR form; without it the preflight
check ``peer_route`` fails. ``collectives`` (optional, S2) makes the node take
part in collectives: ``peer_network`` is then required and is the one allowed
prefix of its NetworkPlan, ``gloo_probe_port`` (required) is the fixed probe
port inside the OS ephemeral range and ``tcpstore_port`` (default
``limits.default_tcpstore_port``) the rank 0 TCPStore port (docs/collectives.md
3); without it the agent reports no NetworkPlan, as in S1. ``test_mode``
(optional, tests only) replaces the
benchmark by the fake benchmark (sprut_worker.benchmark.fake); the agent logs
a warning when it is set, and no coordinator command can select it. The TLS
files are read only; their mode and owner are never changed. The file format
is local to the worker until the run profile of the worker is defined in
sprut-contracts.
"""

from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from google.protobuf import json_format

from sprut.v1 import registry_pb2
from sprut_worker.agent.collective_contract import DEFAULT_TCPSTORE_PORT, MIN_PORT, canonical_prefix
from sprut_worker.benchmark.protocol import FakeSpec, ProtocolError

_MAX_CONFIG_BYTES: Final = 1024 * 1024
_TOP_LEVEL: Final = {
    "coordinator",
    "tls",
    "state_dir",
    "owner_label",
    "peer_network",
    "collectives",
    "capabilities",
    "test_mode",
}
_OPTIONAL: Final = {"owner_label", "peer_network", "collectives", "test_mode"}
_COLLECTIVES: Final = {"gloo_probe_port", "tcpstore_port"}
_COORDINATOR: Final = {"address", "server_name"}
_TLS: Final = {"ca_bundle", "certificate", "private_key"}
_SET_BY_AGENT: Final = ("schema_version", "node_id", "boot_id", "devices")
_PROBED_WORKER: Final = ("os", "arch", "python_version", "torch_version", "torchvision_version")


class ConfigError(Exception):
    """The agent configuration is missing or malformed (never echoes file contents)."""


@dataclass(frozen=True)
class TlsFiles:
    ca_bundle: Path
    certificate: Path
    private_key: Path


@dataclass(frozen=True)
class CollectiveConfig:
    """The ``collectives`` section: the node's ports of its NetworkPlan."""

    gloo_probe_port: int
    tcpstore_port: int = DEFAULT_TCPSTORE_PORT


@dataclass(frozen=True)
class AgentConfig:
    coordinator_address: str
    coordinator_server_name: str | None
    tls: TlsFiles
    state_dir: Path
    owner_label: str
    capabilities: registry_pb2.NodeCapabilities
    peer_network: ipaddress.IPv4Network | ipaddress.IPv6Network | None = None
    # test_mode.fake_benchmark: tests only, never from a command.
    fake_benchmark: FakeSpec | None = None
    collectives: CollectiveConfig | None = None


def _object(value: Any, where: str, allowed: set[str], required: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} is not a JSON object")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"{where} has unknown members: {', '.join(unknown)}")
    missing = sorted(required - set(value))
    if missing:
        raise ConfigError(f"{where} lacks: {', '.join(missing)}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where} is not a non-empty string")
    return value


def parse_config(document: Any) -> AgentConfig:
    top = _object(document, "config", _TOP_LEVEL, _TOP_LEVEL - _OPTIONAL)
    coordinator = _object(top["coordinator"], "coordinator", _COORDINATOR, {"address"})
    tls = _object(top["tls"], "tls", _TLS, _TLS)
    owner_label = top.get("owner_label", "")
    if not isinstance(owner_label, str):
        raise ConfigError("owner_label is not a string")
    server_name = coordinator.get("server_name")
    peer_network = _network(top.get("peer_network"))
    collectives = _collectives(top.get("collectives"))
    if collectives is not None and (
        peer_network is None or canonical_prefix(str(peer_network)) is None
    ):
        raise ConfigError("collectives needs peer_network as a canonical CIDR prefix")
    capabilities = registry_pb2.NodeCapabilities()
    try:
        json_format.ParseDict(top["capabilities"], capabilities)
    except json_format.ParseError as exc:
        raise ConfigError("capabilities is not a NodeCapabilities JSON object") from exc
    for name in _SET_BY_AGENT:
        if getattr(capabilities, name):
            raise ConfigError(f"capabilities.{name} is set by the agent, not the configuration")
    for name in _PROBED_WORKER:
        if getattr(capabilities.worker, name):
            raise ConfigError(f"capabilities.worker.{name} is probed by the agent")
    return AgentConfig(
        coordinator_address=_text(coordinator["address"], "coordinator.address"),
        coordinator_server_name=None
        if server_name is None
        else _text(server_name, "coordinator.server_name"),
        tls=TlsFiles(
            ca_bundle=Path(_text(tls["ca_bundle"], "tls.ca_bundle")),
            certificate=Path(_text(tls["certificate"], "tls.certificate")),
            private_key=Path(_text(tls["private_key"], "tls.private_key")),
        ),
        state_dir=Path(_text(top["state_dir"], "state_dir")),
        owner_label=owner_label,
        capabilities=capabilities,
        peer_network=peer_network,
        fake_benchmark=_test_mode(top.get("test_mode")),
        collectives=collectives,
    )


def _network(value: Any) -> ipaddress.IPv4Network | ipaddress.IPv6Network | None:
    if value is None:
        return None
    try:
        return ipaddress.ip_network(_text(value, "peer_network"))
    except ValueError:
        raise ConfigError("peer_network is not an IP network in CIDR form") from None


def _port(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_PORT <= value <= 65535:
        raise ConfigError(f"{where} is not a port in {MIN_PORT}..65535")
    return value


def _collectives(value: Any) -> CollectiveConfig | None:
    if value is None:
        return None
    section = _object(value, "collectives", _COLLECTIVES, {"gloo_probe_port"})
    return CollectiveConfig(
        gloo_probe_port=_port(section["gloo_probe_port"], "collectives.gloo_probe_port"),
        tcpstore_port=_port(
            section.get("tcpstore_port", DEFAULT_TCPSTORE_PORT), "collectives.tcpstore_port"
        ),
    )


def _test_mode(value: Any) -> FakeSpec | None:
    if value is None:
        return None
    test_mode = _object(value, "test_mode", {"fake_benchmark"}, {"fake_benchmark"})
    try:
        return FakeSpec.from_json(test_mode["fake_benchmark"], "test_mode.fake_benchmark")
    except ProtocolError as exc:
        raise ConfigError(str(exc)) from None


def read_limited(path: Path, what: str) -> bytes:
    """The bytes of a small file (at most 1 MiB); never changes its mode or owner."""
    try:
        with path.open("rb") as stream:
            data = stream.read(_MAX_CONFIG_BYTES + 1)
    except OSError as exc:
        raise ConfigError(f"cannot read the {what} {path}") from exc
    if len(data) > _MAX_CONFIG_BYTES:
        raise ConfigError(f"the {what} {path} is larger than 1 MiB")
    return data


def load_config(path: Path) -> AgentConfig:
    raw = read_limited(path, "configuration")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ConfigError(f"the configuration {path} is not UTF-8 JSON") from exc
    return parse_config(document)
