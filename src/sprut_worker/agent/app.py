"""Wiring of the node agent for ``sprut-worker agent --config <file>``.

Reads the configuration and the mounted TLS files, takes node_id from the
certificate and boot_id from the kernel, opens the mutual-TLS channel and runs
the Agent until SIGTERM/SIGINT (then drain and leave) or until the
registration ends for good. Before registering it probes the worker once (a
supervised child: devices and the CPU Gloo check); the preflight checks and
the supervised benchmark handler are built from that probe. Logs are JSON
lines on stderr; the exit code is 0 after a planned stop and 1 otherwise (the
reason code is in the last log line).
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import grpc

from sprut.v1 import registry_pb2
from sprut_worker.agent.agent import (
    Agent,
    AgentClock,
    AgentOutcome,
    PreflightEvaluator,
    ProfileTaskHandler,
)
from sprut_worker.agent.attempts import SubprocessLauncher
from sprut_worker.agent.collectives import CollectiveHandler
from sprut_worker.agent.commands import CommandLedger
from sprut_worker.agent.config import AgentConfig, ConfigError, load_config, read_limited
from sprut_worker.agent.contract import CAPABILITIES_SCHEMA_VERSION
from sprut_worker.agent.identity import (
    IdentityError,
    node_identity,
    read_boot_id,
    verify_key_pair,
)
from sprut_worker.agent.network import HostPlanSource, NetworkSettings, Prober, ProbeResponders
from sprut_worker.agent.preflight import AgentPreflight
from sprut_worker.agent.profiling import SupervisedProfileHandler, child_environment
from sprut_worker.agent.rpc import CollectiveClient, RegistryClient, secure_channel
from sprut_worker.agent.supervisor import ChildRunner, Supervisor
from sprut_worker.agent.worker import apply_probe, probe_worker
from sprut_worker.benchmark.protocol import DeviceKind, ProbeResult

LEDGER_FILE: Final = "commands.json"
_LOG = logging.getLogger("sprut_worker.agent")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        document: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "event": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            document.update({k: v for k, v in fields.items() if v not in ("", None)})
        if record.exc_info:
            document["exception"] = self.formatException(record.exc_info)
        return json.dumps(document, ensure_ascii=False, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger("sprut_worker")
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    root.propagate = False


def collective_handler(
    config: AgentConfig,
    capabilities: registry_pb2.NodeCapabilities,
    channel: grpc.aio.Channel,
    clock: AgentClock,
) -> CollectiveHandler | None:
    """The S2 side of the agent when ``collectives`` is configured (Linux host network)."""
    if config.collectives is None or config.peer_network is None:
        return None
    settings = NetworkSettings(
        config.peer_network, config.collectives.tcpstore_port, config.collectives.gloo_probe_port
    )
    threads = capabilities.budget.cpu_threads or None
    return CollectiveHandler(
        service=CollectiveClient.for_channel(channel, sleep=clock.sleep),
        node_id=capabilities.node_id,
        boot_id=capabilities.boot_id,
        plan_source=HostPlanSource(
            node_id=capabilities.node_id,
            boot_id=capabilities.boot_id,
            engine_backend=capabilities.engine.backend,
            settings=settings,
            coordinator_address=config.coordinator_address,
        ),
        responders=ProbeResponders(
            capabilities.node_id, monotonic=clock.monotonic, sleep=clock.sleep
        ),
        prober=Prober(monotonic=clock.monotonic, sleep=clock.sleep),
        launcher=SubprocessLauncher(),
        trainer_env=child_environment(threads, DeviceKind.CPU),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )


def capabilities_for(
    config: AgentConfig, node_id: str, boot_id: str, probe: ProbeResult
) -> registry_pb2.NodeCapabilities:
    """The configured capabilities with the agent's own fields and the probed worker."""
    capabilities = registry_pb2.NodeCapabilities()
    capabilities.CopyFrom(config.capabilities)
    capabilities.schema_version = CAPABILITIES_SCHEMA_VERSION
    capabilities.node_id = node_id
    capabilities.boot_id = boot_id
    apply_probe(capabilities, probe)
    return capabilities


async def run_agent(
    config: AgentConfig,
    *,
    preflight: PreflightEvaluator | None = None,
    handler: ProfileTaskHandler | None = None,
    probe: ProbeResult | None = None,
    supervisor: ChildRunner | None = None,
    boot_id: str | None = None,
    stop: asyncio.Event | None = None,
) -> AgentOutcome:
    """Runs the agent of ``config`` until ``stop`` (default: SIGTERM/SIGINT) or a final outcome.

    Every collaborator left None is the real one: the worker probe in a
    supervised child, AgentPreflight on that probe and the configured peer
    network, and SupervisedProfileHandler (with the fake benchmark of
    ``test_mode`` when the configuration has one).
    """
    certificate = read_limited(config.tls.certificate, "node certificate")
    identity = node_identity(certificate)
    boot = read_boot_id() if boot_id is None else boot_id
    if not config.state_dir.is_dir():
        raise ConfigError(f"the state directory {config.state_dir} does not exist")
    private_key = read_limited(config.tls.private_key, "node private key")
    verify_key_pair(certificate, private_key)
    if config.fake_benchmark is not None:
        _LOG.warning(
            "test mode: the fake benchmark replaces every measurement",
            extra={"fields": {"behaviour": config.fake_benchmark.behaviour}},
        )
    children = Supervisor() if supervisor is None else supervisor
    probed = await probe_worker(children) if probe is None else probe
    capabilities = capabilities_for(config, identity.node_id, boot, probed)
    _LOG.info(
        "agent starting",
        extra={
            "fields": {
                "node_id": identity.node_id,
                "boot_id": boot,
                "certificate_fingerprint": identity.fingerprint,
                "coordinator": config.coordinator_address,
                "devices": [
                    {
                        "device_id": d.device_id,
                        "available": d.available,
                        "reason_code": d.unavailable_reason_code,
                    }
                    for d in capabilities.devices
                ],
            }
        },
    )
    if preflight is None:
        preflight = AgentPreflight(probed, config.peer_network)
    if handler is None:
        handler = SupervisedProfileHandler(capabilities, children, fake=config.fake_benchmark)
    channel = secure_channel(
        config.coordinator_address,
        config.coordinator_server_name,
        read_limited(config.tls.ca_bundle, "CA bundle"),
        certificate,
        private_key,
    )
    del private_key
    async with channel:
        clock = AgentClock()
        agent = Agent(
            registry=RegistryClient.for_channel(channel, sleep=asyncio.sleep),
            capabilities=capabilities,
            ledger=CommandLedger(config.state_dir / LEDGER_FILE, boot),
            preflight=preflight,
            handler=handler,
            owner_label=config.owner_label,
            clock=clock,
            collectives=collective_handler(config, capabilities, channel, clock),
        )
        if stop is not None:
            return await agent.run(stop)
        signalled = asyncio.Event()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, signalled.set)
        try:
            return await agent.run(signalled)
        finally:
            for signum in (signal.SIGTERM, signal.SIGINT):
                loop.remove_signal_handler(signum)


def main(config_path: Path) -> int:
    """``sprut-worker agent``: 0 after a planned stop, 1 otherwise."""
    configure_logging()
    try:
        config = load_config(config_path)
        outcome = asyncio.run(run_agent(config))
    except (ConfigError, IdentityError) as exc:
        _LOG.error("agent cannot start", extra={"fields": {"error": str(exc)}})
        return 1
    return 0 if outcome.clean else 1
