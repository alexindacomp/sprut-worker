"""The agent against the real sprut-coordinator binary over mutual TLS.

Runs only with SPRUT_COORDINATOR_BIN (scripts/integration.sh builds the
binary from a sprut-coordinator working copy and runs ``pytest -m
integration`` in the dev container); everywhere else it is skipped. The test
issues a throw-away PKI (cluster CA, coordinator server certificate, node and
operator certificates with their URI SANs, docs/node-registry.md 2), starts
the coordinator on loopback with that PKI and an accepted set matching the
agent's worker, runs the agent in-process and reads the registry with the
operator certificate (ListNodes).

No torch or Gloo doubles: the agent runs the real worker probe (a CPU
training step and the single-process CPU Gloo check of the CPU-only torch of
the image and the dev container) and reports the real torch and torchvision
versions, which the accepted set names. Test doubles remain only for the host
memory and the route to the peer network (the dev container has neither).
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import ipaddress
import json
import os
import platform
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import grpc
import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID

from sprut.v1 import registry_pb2, registry_pb2_grpc
from sprut_worker.agent.app import TEST_MODE_ENV, run_agent
from sprut_worker.agent.config import parse_config
from sprut_worker.agent.preflight import AgentPreflight, MemoryState
from sprut_worker.agent.rpc import RegistryClient
from sprut_worker.agent.supervisor import Supervisor
from sprut_worker.agent.worker import probe_worker
from tests.agent.pki import NODE_ID, SERVER_NAME, TestCa
from tests.agent.test_preflight import FakeMemory, FakeRoutes

COORDINATOR_BIN: Final = os.environ.get("SPRUT_COORDINATOR_BIN", "")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not COORDINATOR_BIN,
        reason="SPRUT_COORDINATOR_BIN is not set (run scripts/integration.sh)",
    ),
]

BOOT_ID: Final = "6a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
OPERATOR: Final = "integration-test"
IMAGE_DIGEST: Final = "sha256:" + "a" * 64
AGENT_BUILD_HASH: Final = "b" * 64
# The versions of the installed CPU-only torch (requirements/pytorch-cpu.txt).
TORCH: Final = {name: importlib.metadata.version(name) for name in ("torch", "torchvision")}
GIB: Final = 1 << 30
PEER_NETWORK: Final = ipaddress.ip_network("10.8.0.0/24")
START_DEADLINE_S: Final = 10.0
STEP_DEADLINE_S: Final = 15.0


@dataclass(frozen=True)
class Coordinator:
    address: str
    ca_pem: bytes
    operator_cert: bytes
    operator_key: bytes
    node_dir: Path
    log: Path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def _write(path: Path, data: bytes, mode: int = 0o600) -> Path:
    path.write_bytes(data)
    path.chmod(mode)
    return path


def _log_tail(log: Path) -> str:
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-30:])


def _wait_listening(process: subprocess.Popen[bytes], port: int, log: Path) -> None:
    deadline = time.monotonic() + START_DEADLINE_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"the coordinator exited with {process.returncode}:\n{_log_tail(log)}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    pytest.fail(f"the coordinator did not listen within {START_DEADLINE_S} s:\n{_log_tail(log)}")


def _stop(process: subprocess.Popen[bytes]) -> int:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=12)  # in-flight RPCs get 10 s
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    return process.returncode


@pytest.fixture(autouse=True)
def _test_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent configurations here use test_mode: the harness opts in (#4 CR-3)."""
    monkeypatch.setenv(TEST_MODE_ENV, "1")


@pytest.fixture
def coordinator(tmp_path: Path) -> Iterator[Coordinator]:
    """A running coordinator with a fresh PKI and state; stopped (SIGTERM) on every exit."""
    root = tmp_path / "интеграция координатора"
    tls = root / "tls"
    state = root / "state"
    node_dir = root / "node"
    for directory in (tls, state, node_dir, node_dir / "state"):
        directory.mkdir(parents=True, mode=0o700)
    ca = TestCa()
    server = ca.issue(
        sans=[x509.DNSName(SERVER_NAME), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))],
        usage=ExtendedKeyUsageOID.SERVER_AUTH,
        common_name="sprut-coordinator",
    )
    node = ca.node(NODE_ID)
    operator = ca.issue(
        sans=[x509.UniformResourceIdentifier(f"urn:sprut:operator:{OPERATOR}")],
        usage=ExtendedKeyUsageOID.CLIENT_AUTH,
        common_name="sprut-operator",
    )
    _write(tls / "ca.crt", ca.pem, 0o644)
    _write(node_dir / "ca.pem", ca.pem, 0o644)
    _write(node_dir / "node.pem", node.certificate_pem, 0o644)
    _write(node_dir / "node.key", node.key_pem)
    port = _free_port()
    config = {
        "listen_address": f"127.0.0.1:{port}",
        "state_dir": str(state),
        "tls": {
            "cert_file": str(_write(tls / "coordinator.crt", server.certificate_pem, 0o644)),
            "key_file": str(_write(tls / "coordinator.key", server.key_pem)),
            "ca_file": str(tls / "ca.crt"),
        },
        "log": {"level": "debug", "format": "json"},
        "heartbeat_interval": "5s",
        "lease_duration": "20s",
        "accepted_workers": [
            {
                "image_digest": IMAGE_DIGEST,
                "agent_build_hash": AGENT_BUILD_HASH,
                "python_version": platform.python_version(),
                "torch_version": TORCH["torch"],
                "torchvision_version": TORCH["torchvision"],
            }
        ],
    }
    # JSON is YAML: the coordinator reads it with its strict YAML decoder.
    config_path = _write(root / "coordinator.yaml", json.dumps(config).encode(), 0o644)
    log = root / "coordinator.log"
    with log.open("wb") as sink:
        # A fixed argument list; the binary is the one scripts/integration.sh built.
        process = subprocess.Popen(  # noqa: S603
            [COORDINATOR_BIN, "serve", "--config", str(config_path)],
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=sink,
        )
    try:
        _wait_listening(process, port, log)
        yield Coordinator(
            address=f"127.0.0.1:{port}",
            ca_pem=ca.pem,
            operator_cert=operator.certificate_pem,
            operator_key=operator.key_pem,
            node_dir=node_dir,
            log=log,
        )
        code = _stop(process)
        assert code == 0, f"the coordinator stopped with {code}:\n{_log_tail(log)}"
    finally:
        _stop(process)
        print(f"coordinator log (tail):\n{_log_tail(log)}")  # shown when the test fails


@dataclass
class Trace:
    """Every node RPC the agent's RegistryClient made: (method, response or RpcError)."""

    started: list[str] = field(default_factory=list)
    results: list[tuple[str, Any]] = field(default_factory=list)

    def responses(self, method: str) -> list[Any]:
        return [r for m, r in self.results if m == method and not isinstance(r, Exception)]

    def in_flight(self, method: str) -> int:
        """Calls of ``method`` started and not answered yet."""
        return self.started.count(method) - sum(1 for m, _ in self.results if m == method)


_METHODS: Final = (
    "register_node",
    "report_preflight",
    "heartbeat",
    "poll_commands",
    "report_profile",
    "drain_node",
    "leave_node",
)


def _spy(monkeypatch: pytest.MonkeyPatch, trace: Trace) -> None:
    for method in _METHODS:
        original = getattr(RegistryClient, method)

        async def recorded(
            self: RegistryClient, request: Any, _original: Any = original, _method: str = method
        ) -> Any:
            trace.started.append(_method)
            try:
                response = await _original(self, request)
            except Exception as exc:
                trace.results.append((_method, exc))
                raise
            trace.results.append((_method, response))
            return response

        monkeypatch.setattr(RegistryClient, method, recorded)


async def _until(what: str, condition: Callable[[], bool], log: Path) -> None:
    deadline = time.monotonic() + STEP_DEADLINE_S
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"not within {STEP_DEADLINE_S} s: {what}\n{_log_tail(log)}")
        await asyncio.sleep(0.05)


async def _list_nodes(c: Coordinator) -> list[registry_pb2.NodeRecord]:
    credentials = grpc.ssl_channel_credentials(
        root_certificates=c.ca_pem, private_key=c.operator_key, certificate_chain=c.operator_cert
    )
    async with grpc.aio.secure_channel(
        c.address, credentials, options=[("grpc.ssl_target_name_override", SERVER_NAME)]
    ) as channel:
        stub = registry_pb2_grpc.NodeRegistryServiceStub(channel)
        response = await stub.ListNodes(registry_pb2.ListNodesRequest(), timeout=5)
    return list(response.nodes)


def _agent_config(c: Coordinator) -> dict[str, Any]:
    return {
        "coordinator": {"address": c.address, "server_name": SERVER_NAME},
        "tls": {
            "ca_bundle": str(c.node_dir / "ca.pem"),
            "certificate": str(c.node_dir / "node.pem"),
            "private_key": str(c.node_dir / "node.key"),
        },
        "state_dir": str(c.node_dir / "state"),
        "peer_network": str(PEER_NETWORK),
        "capabilities": {
            "device_policy": "DEVICE_POLICY_CPU",
            "budget": {"cpu_threads": 1, "ram_bytes": str(GIB), "max_microbatch": 64},
            "worker": {"image_digest": IMAGE_DIGEST},
            "agent_build_hash": AGENT_BUILD_HASH,
        },
        "test_mode": {"fake_benchmark": {"behaviour": "ok", "compute_us": 1000}},
    }


def test_register_preflight_heartbeats_poll_drain_and_leave(
    coordinator: Coordinator, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    _spy(monkeypatch, trace)
    probe = asyncio.run(probe_worker(Supervisor(kill_grace_s=0.2), deadline_s=60))
    assert probe.gloo.passed, probe.gloo.detail
    config = parse_config(_agent_config(coordinator))
    preflight = AgentPreflight(
        probe,
        PEER_NETWORK,
        memory=FakeMemory(MemoryState(limit_bytes=16 * GIB, available_bytes=12 * GIB)),
        routes=FakeRoutes("10.8.0.7"),
    )

    async def main() -> tuple[Any, list[registry_pb2.NodeRecord], list[registry_pb2.NodeRecord]]:
        stop = asyncio.Event()
        agent = asyncio.create_task(
            run_agent(
                config,
                preflight=preflight,
                probe=probe,
                supervisor=Supervisor(kill_grace_s=0.2),
                boot_id=BOOT_ID,
                stop=stop,
            )
        )
        try:
            # The first heartbeat goes out at once, the second after heartbeat_interval_ms.
            await _until(
                "two accepted heartbeats",
                lambda: (
                    agent.done()
                    or len([h for h in trace.responses("heartbeat") if not h.stale]) >= 2
                ),
                coordinator.log,
            )
            await _until(
                "a held command poll",
                lambda: agent.done() or "poll_commands" in trace.started,
                coordinator.log,
            )
            assert not agent.done(), agent.result()
            # #4 QR-4: the poll is held by the coordinator (no command queued): it stays
            # unanswered while the node is listed live, well within command_poll_hold_ms.
            held = [trace.in_flight("poll_commands")]
            live = await _list_nodes(coordinator)
            held.append(trace.in_flight("poll_commands"))
            assert held == [1, 1], trace.results
            assert trace.responses("poll_commands") == []
            stop.set()
            outcome = await asyncio.wait_for(agent, STEP_DEADLINE_S)
            left = await _list_nodes(coordinator)
        finally:
            stop.set()
            if not agent.done():
                agent.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await agent
        return outcome, live, left

    outcome, live, left = asyncio.run(main())

    assert outcome.clean, outcome
    assert outcome.state == "OFFLINE"
    (registered,) = trace.responses("register_node")
    assert registered.state == "REGISTERED"
    assert registered.heartbeat_interval_ms == 5000
    (preflight_answer,) = trace.responses("report_preflight")
    assert (preflight_answer.state, preflight_answer.reason_code) == ("READY", "")
    assert {h.state for h in trace.responses("heartbeat")} == {"READY"}
    assert [r.state for r in trace.responses("drain_node")] == ["DRAINING"]
    assert [r.state for r in trace.responses("leave_node")] == ["OFFLINE"]
    errors = [(m, r) for m, r in trace.results if isinstance(r, Exception)]
    assert errors == [], errors

    (record,) = live
    assert record.identity.node_id == NODE_ID
    assert (record.state, record.reason_code) == ("READY", "")
    assert record.lease_remaining_ms > 0
    assert record.capabilities.boot_id == BOOT_ID
    assert record.capabilities.worker.python_version == platform.python_version()
    assert [d.device_id for d in record.capabilities.devices] == ["cpu"]
    (record,) = left
    assert (record.state, record.reason_code, record.lease_remaining_ms) == ("OFFLINE", "", 0)
