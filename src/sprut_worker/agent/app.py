"""Wiring of the node agent for ``sprut-worker agent --config <file>``.

Reads the configuration and the mounted TLS files, takes node_id from the
certificate and boot_id from the kernel, opens the mutual-TLS channel and runs
the Agent until SIGTERM/SIGINT (then drain and leave) or until the
registration ends for good. Before registering it probes the worker once (a
supervised child: devices and the CPU Gloo check); the preflight checks and
the supervised benchmark handler are built from that probe. SIGTERM/SIGINT
are handled from the start: a stop during the probe ends it and the agent
without registering. Logs are JSON lines on stderr; the exit code is 0 after
a planned stop and 1 otherwise (the reason code is in the last log line;
any failure before the agent runs is one ``agent cannot start`` line).

``test_mode.fake_benchmark`` of the configuration is honoured only when the
harness also sets TEST_MODE_ENV=1 in the agent's environment (#4 CR-3): a
configuration alone never makes the agent report fake timings.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
from collections.abc import Awaitable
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
from sprut_worker.agent.commands import CommandLedger, state_dir_problem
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
from sprut_worker.agent.rpc import (
    CollectiveClient,
    RegistryClient,
    ca_bundle_problem,
    secure_channel,
)
from sprut_worker.agent.supervisor import ChildRunner, Supervisor
from sprut_worker.agent.worker import apply_probe, probe_worker
from sprut_worker.benchmark.protocol import DeviceKind, ProbeResult

LEDGER_FILE: Final = "commands.json"
# The harness switch that admits test_mode.fake_benchmark ("1"); never set in production.
TEST_MODE_ENV: Final = "SPRUT_AGENT_TEST_MODE"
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


async def _until_stopped[T](work: Awaitable[T], stop: asyncio.Event) -> T | None:
    """``work``'s result, or None when ``stop`` is set first (``work`` is cancelled then)."""
    task = asyncio.ensure_future(work)
    stopped = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({task, stopped}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopped.cancel()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, stopped, return_exceptions=True)
    if task.cancelled():
        return None
    return task.result()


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
    ``test_mode`` when the configuration has one and TEST_MODE_ENV is set).
    The signal handlers are installed before anything else (#4 CR-5).
    """
    collaborators = (preflight, handler, probe, supervisor, boot_id)
    if stop is not None:
        return await _run_agent(config, *collaborators, stop)
    signalled = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, signalled.set)
    try:
        return await _run_agent(config, *collaborators, signalled)
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(signum)


async def _run_agent(
    config: AgentConfig,
    preflight: PreflightEvaluator | None,
    handler: ProfileTaskHandler | None,
    probe: ProbeResult | None,
    supervisor: ChildRunner | None,
    boot_id: str | None,
    stop: asyncio.Event,
) -> AgentOutcome:
    certificate = read_limited(config.tls.certificate, "node certificate")
    identity = node_identity(certificate)
    boot = read_boot_id() if boot_id is None else boot_id
    problem = state_dir_problem(config.state_dir)
    if problem is not None:
        raise ConfigError(problem)
    private_key = read_limited(config.tls.private_key, "node private key")
    verify_key_pair(certificate, private_key)
    ca_bundle = read_limited(config.tls.ca_bundle, "CA bundle")
    problem = ca_bundle_problem(ca_bundle)
    if problem is not None:
        raise ConfigError(problem)
    if config.fake_benchmark is not None:
        if os.environ.get(TEST_MODE_ENV) != "1":
            raise ConfigError(f"test_mode needs the test harness ({TEST_MODE_ENV}=1)")
        _LOG.warning(
            "test mode: the fake benchmark replaces every measurement",
            extra={"fields": {"behaviour": config.fake_benchmark.behaviour}},
        )
    children = Supervisor() if supervisor is None else supervisor
    probed = probe
    if probed is None:
        probed = await _until_stopped(probe_worker(children), stop)
        if probed is None:
            _LOG.info("agent stopped before registering")
            return AgentOutcome()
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
        ca_bundle,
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
        return await agent.run(stop)


def main(config_path: Path) -> int:
    """``sprut-worker agent``: 0 after a planned stop, 1 otherwise."""
    configure_logging()
    try:
        config = load_config(config_path)
        outcome = asyncio.run(run_agent(config))
    except (ConfigError, IdentityError) as exc:
        _LOG.error("agent cannot start", extra={"fields": {"error": str(exc)}})
        return 1
    except Exception as exc:
        # The host reads stderr as JSON lines: an unexpected failure is one of them too (#4 CR-6).
        _LOG.error(
            "agent cannot start",
            exc_info=True,
            extra={"fields": {"error": f"internal error: {type(exc).__name__}"}},
        )
        return 1
    return 0 if outcome.clean else 1
