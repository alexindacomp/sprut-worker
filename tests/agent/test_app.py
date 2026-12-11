"""Agent configuration and the ``sprut-worker agent`` wiring, end to end over mTLS."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import grpc
import pytest

from sprut.v1 import registry_pb2, registry_pb2_grpc
from sprut_worker import cli
from sprut_worker.agent import app
from sprut_worker.agent.agent import CheckResult
from sprut_worker.agent.app import TEST_MODE_ENV, capabilities_for, run_agent
from sprut_worker.agent.commands import VerifiedProfileTask, profile_task_digest
from sprut_worker.agent.config import ConfigError, load_config, parse_config
from sprut_worker.agent.contract import AgentCheck
from sprut_worker.agent.identity import IdentityError
from sprut_worker.agent.supervisor import Supervisor
from sprut_worker.benchmark.protocol import (
    DeviceKind,
    FakeBehaviour,
    FakeSpec,
    GlooCheck,
    ProbedDevice,
    ProbeResult,
)
from tests.agent.pki import NODE_ID, SERVER_NAME, TestCa
from tests.agent.profiles import fixture_task
from tests.agent.test_rpc import Servicer
from tests.logging_state import preserved_logger

BOOT_ID = "0f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"
PROBE = ProbeResult(
    devices=(ProbedDevice(DeviceKind.CPU, "cpu", available=True),),
    gloo=GlooCheck(evaluated=False, passed=False, detail="not evaluated"),
)


class NoPreflight:
    async def evaluate(
        self, capabilities: registry_pb2.NodeCapabilities
    ) -> Mapping[AgentCheck, CheckResult]:
        return {}


class NoProfiles:
    async def run(self, command: VerifiedProfileTask) -> registry_pb2.TaskProfile:
        raise NotImplementedError


def _document(tmp: Path, address: str = "127.0.0.1:1") -> dict[str, Any]:
    return {
        "coordinator": {"address": address, "server_name": SERVER_NAME},
        "tls": {
            "ca_bundle": str(tmp / "ca.pem"),
            "certificate": str(tmp / "node.pem"),
            "private_key": str(tmp / "node.key"),
        },
        "state_dir": str(tmp / "state"),
        "owner_label": "лаборатория",
        "capabilities": {
            "device_policy": "DEVICE_POLICY_CPU",
            "budget": {"cpu_threads": 8, "ram_bytes": "17179869184", "max_microbatch": 64},
            "worker": {"image_digest": "sha256:" + "a" * 64},
        },
    }


def test_config_is_parsed(tmp_path: Path) -> None:
    config = parse_config(_document(tmp_path))

    assert config.coordinator_server_name == SERVER_NAME
    assert config.tls.private_key == tmp_path / "node.key"
    assert config.capabilities.device_policy == registry_pb2.DEVICE_POLICY_CPU
    assert config.capabilities.budget.ram_bytes == 17179869184
    assert config.owner_label == "лаборатория"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d.update(extra=1), id="unknown-member"),
        pytest.param(lambda d: d.pop("tls"), id="no-tls"),
        pytest.param(lambda d: d["tls"].pop("private_key"), id="no-key"),
        pytest.param(lambda d: d["coordinator"].update(address=""), id="empty-address"),
        pytest.param(lambda d: d["capabilities"].update(node_id=NODE_ID), id="node-id-in-config"),
        pytest.param(lambda d: d["capabilities"].update(boot_id=BOOT_ID), id="boot-id-in-config"),
        pytest.param(lambda d: d["capabilities"].update(cores=1), id="unknown-capability"),
        pytest.param(
            lambda d: d["capabilities"].update(devices=[{"device_id": "cpu"}]),
            id="devices-in-config",
        ),
        pytest.param(
            lambda d: d["capabilities"]["worker"].update(pythonVersion="3.12"), id="probed-version"
        ),
        pytest.param(lambda d: d.update(peer_network="10.0.0.5/24"), id="peer-network-host-bits"),
        pytest.param(lambda d: d.update(peer_network="lan"), id="peer-network-not-cidr"),
        pytest.param(lambda d: d.update(test_mode={}), id="empty-test-mode"),
        pytest.param(
            lambda d: d.update(test_mode={"fake_benchmark": {"behaviour": "fly"}}),
            id="unknown-fake-behaviour",
        ),
    ],
)
def test_malformed_config_is_refused(tmp_path: Path, change: Any) -> None:
    document = _document(tmp_path)
    change(document)

    with pytest.raises(ConfigError):
        parse_config(document)


def test_config_file_must_be_utf8_json(tmp_path: Path) -> None:
    path = tmp_path / "agent.json"
    path.write_bytes(b"\xff{")

    with pytest.raises(ConfigError):
        load_config(path)


def test_agent_command_requires_config() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["agent"], stdout=io.StringIO())

    assert exc.value.code == 2


def _json_lines(stderr: str) -> list[dict[str, Any]]:
    """stderr as the host reads it: one JSON object per line."""
    return [json.loads(line) for line in stderr.splitlines()]


def test_agent_command_with_missing_config_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["agent", "--config", str(tmp_path / "missing.json")]) == 1

    (line,) = _json_lines(capsys.readouterr().err)
    assert (line["level"], line["event"]) == ("error", "agent cannot start")
    assert "missing.json" in line["error"]


def test_the_cli_logging_setup_is_undone_for_later_tests(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # #4 QA: cli.main(["agent", ...]) sets propagate=False on the sprut_worker logger; the
    # suite restores it (tests/conftest.py), so caplog sees the agent's events afterwards.
    with preserved_logger() as logger:
        assert cli.main(["agent", "--config", str(tmp_path / "missing.json")]) == 1
        assert logger.propagate is False

    with caplog.at_level(logging.INFO, logger="sprut_worker.agent"):
        logging.getLogger("sprut_worker.agent").info("an agent event")

    assert logging.getLogger("sprut_worker").propagate is True
    assert caplog.messages == ["an agent event"]


def _write_pki(tmp: Path, ca: TestCa, node_id: str = NODE_ID) -> None:
    node = ca.node(node_id)
    (tmp / "ca.pem").write_bytes(ca.pem)
    (tmp / "node.pem").write_bytes(node.certificate_pem)
    (tmp / "node.key").write_bytes(node.key_pem)
    (tmp / "state").mkdir()


def test_agent_registers_over_mtls_and_leaves_on_stop(tmp_path: Path) -> None:
    tmp = tmp_path / "конфиг агента 1"
    tmp.mkdir()
    ca = TestCa()
    _write_pki(tmp, ca)
    server_issued = ca.server()
    servicer = Servicer(
        {
            "RegisterNode": [registry_pb2.RegisterNodeResponse(state="REGISTERED")],
            "ReportPreflight": [registry_pb2.ReportPreflightResponse(state="READY")],
            "Heartbeat": [registry_pb2.HeartbeatResponse(state="READY")],
            "PollCommands": [registry_pb2.PollCommandsResponse()],
            "DrainNode": [registry_pb2.DrainNodeResponse(state="DRAINING")],
            "LeaveNode": [registry_pb2.LeaveNodeResponse(state="OFFLINE")],
        }
    )

    async def main() -> Any:
        server = grpc.aio.server()
        registry_pb2_grpc.add_NodeRegistryServiceServicer_to_server(servicer, server)
        credentials = grpc.ssl_server_credentials(
            [(server_issued.key_pem, server_issued.certificate_pem)],
            root_certificates=ca.pem,
            require_client_auth=True,
        )
        port = server.add_secure_port("127.0.0.1:0", credentials)
        await server.start()
        config = parse_config(_document(tmp, f"127.0.0.1:{port}"))
        stop = asyncio.Event()

        async def stop_after_preflight() -> None:
            while not any(name == "PollCommands" for name, _ in servicer.calls):
                await asyncio.sleep(0.01)
            stop.set()

        try:
            stopper = asyncio.create_task(stop_after_preflight())
            outcome = await asyncio.wait_for(
                run_agent(
                    config,
                    preflight=NoPreflight(),
                    handler=NoProfiles(),
                    probe=PROBE,
                    boot_id=BOOT_ID,
                    stop=stop,
                ),
                timeout=20,
            )
            await stopper
            return outcome
        finally:
            await server.stop(None)

    outcome = asyncio.run(main())

    assert outcome.clean
    assert outcome.state == "OFFLINE"
    called = [name for name, _ in servicer.calls]
    assert called[:2] == ["RegisterNode", "ReportPreflight"]
    assert called[-2:] == ["DrainNode", "LeaveNode"]
    # No command arrived: nothing was recorded in the state directory.
    assert list((tmp / "state").iterdir()) == []


def test_agent_refuses_a_key_of_another_certificate(tmp_path: Path) -> None:
    ca = TestCa()
    _write_pki(tmp_path, ca)
    (tmp_path / "node.key").write_bytes(ca.node().key_pem)
    config = parse_config(_document(tmp_path))

    with pytest.raises(IdentityError):
        asyncio.run(
            run_agent(
                config,
                preflight=NoPreflight(),
                handler=NoProfiles(),
                probe=PROBE,
                boot_id=BOOT_ID,
                stop=asyncio.Event(),
            )
        )


def test_peer_network_and_test_mode_are_parsed(tmp_path: Path) -> None:
    document = _document(tmp_path)
    document["peer_network"] = "10.20.0.0/16"
    document["test_mode"] = {"fake_benchmark": {"behaviour": "hang", "compute_us": 50}}

    config = parse_config(document)

    assert str(config.peer_network) == "10.20.0.0/16"
    assert config.fake_benchmark == FakeSpec(FakeBehaviour.HANG, 50)
    assert parse_config(_document(tmp_path)).fake_benchmark is None


def test_capabilities_carry_the_probed_worker_and_devices(tmp_path: Path) -> None:
    config = parse_config(_document(tmp_path))
    probe = ProbeResult(
        devices=(
            ProbedDevice(DeviceKind.CPU, "cpu", available=True),
            ProbedDevice(DeviceKind.CUDA, "cuda:0", available=False, failure="no torch"),
        ),
        gloo=GlooCheck(evaluated=False, passed=False),
    )

    capabilities = capabilities_for(config, NODE_ID, BOOT_ID, probe)

    assert capabilities.schema_version == 1
    assert (capabilities.node_id, capabilities.boot_id) == (NODE_ID, BOOT_ID)
    assert capabilities.worker.image_digest == "sha256:" + "a" * 64
    assert capabilities.worker.python_version.startswith("3.12")
    assert capabilities.worker.os == "linux"
    assert [
        (d.device_id, d.available, d.unavailable_reason_code) for d in capabilities.devices
    ] == [
        ("cpu", True, ""),
        ("cuda:0", False, "CUDA_UNAVAILABLE"),
    ]
    # The configuration is not changed.
    assert not config.capabilities.devices


class RecordingServicer(Servicer):
    """Records the reported profiles."""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        super().__init__(script)
        self.profiles: list[registry_pb2.TaskProfile] = []

    async def ReportProfile(self, request: Any, context: Any) -> Any:
        self.profiles.append(request.profile)
        return await super().ReportProfile(request, context)


def test_a_profile_task_runs_the_fake_benchmark_of_test_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TEST_MODE_ENV, "1")
    ca = TestCa()
    _write_pki(tmp_path, ca)
    server_issued = ca.server()
    task = fixture_task()
    command = registry_pb2.Command(
        request_id="p1", digest=profile_task_digest(task), profile_task=task
    )
    servicer = RecordingServicer(
        {
            "RegisterNode": [registry_pb2.RegisterNodeResponse(state="REGISTERED")],
            "ReportPreflight": [registry_pb2.ReportPreflightResponse(state="READY")],
            "Heartbeat": [registry_pb2.HeartbeatResponse(state="READY")],
            "PollCommands": [
                registry_pb2.PollCommandsResponse(commands=[command]),
                registry_pb2.PollCommandsResponse(),
            ],
            "ReportProfile": [
                registry_pb2.ReportProfileResponse(outcome=registry_pb2.REPORT_OUTCOME_RECORDED)
            ],
            "DrainNode": [registry_pb2.DrainNodeResponse(state="DRAINING")],
            "LeaveNode": [registry_pb2.LeaveNodeResponse(state="OFFLINE")],
        }
    )
    document = _document(tmp_path)
    document["test_mode"] = {"fake_benchmark": {"behaviour": "ok", "compute_us": 700}}

    async def main() -> Any:
        server = grpc.aio.server()
        registry_pb2_grpc.add_NodeRegistryServiceServicer_to_server(servicer, server)
        credentials = grpc.ssl_server_credentials(
            [(server_issued.key_pem, server_issued.certificate_pem)],
            root_certificates=ca.pem,
            require_client_auth=True,
        )
        port = server.add_secure_port("127.0.0.1:0", credentials)
        await server.start()
        document["coordinator"]["address"] = f"127.0.0.1:{port}"
        config = parse_config(document)
        stop = asyncio.Event()

        async def stop_after_report() -> None:
            while not servicer.profiles:
                await asyncio.sleep(0.01)
            stop.set()

        try:
            stopper = asyncio.create_task(stop_after_report())
            outcome = await asyncio.wait_for(
                run_agent(
                    config,
                    preflight=NoPreflight(),
                    probe=PROBE,
                    supervisor=Supervisor(kill_grace_s=0.2),
                    boot_id=BOOT_ID,
                    stop=stop,
                ),
                timeout=30,
            )
            await stopper
            return outcome
        finally:
            await server.stop(None)

    outcome = asyncio.run(main())

    assert outcome.clean
    (profile,) = servicer.profiles
    assert (profile.status, profile.request_id, profile.node_id) == (
        registry_pb2.PROFILE_STATUS_OK,
        "p1",
        NODE_ID,
    )
    assert profile.benchmark_config_hash == command.digest
    assert profile.series[0].median_us == 700


# --- start-up checks (#4 CR-3, CR-5, CR-6, SEC-3, SEC-4) -----------------------------------------


def _run_until_config_error(config: Any) -> ConfigError:
    with pytest.raises(ConfigError) as error:
        asyncio.run(
            run_agent(
                config,
                preflight=NoPreflight(),
                handler=NoProfiles(),
                probe=PROBE,
                boot_id=BOOT_ID,
                stop=asyncio.Event(),
            )
        )
    return error.value


def test_test_mode_without_the_harness_switch_refuses_to_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A production configuration with test_mode would replace every measurement: refused.
    monkeypatch.delenv(TEST_MODE_ENV, raising=False)
    _write_pki(tmp_path, TestCa())
    document = _document(tmp_path)
    document["test_mode"] = {"fake_benchmark": {"behaviour": "ok", "compute_us": 700}}

    error = _run_until_config_error(parse_config(document))

    assert TEST_MODE_ENV in str(error)


def _symlinked(state: Path) -> None:
    state.rmdir()
    state.symlink_to(state.parent / "elsewhere")


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(lambda state: state.chmod(0o777), id="world-writable"),
        pytest.param(lambda state: state.chmod(0o770), id="group-writable"),
        pytest.param(lambda state: state.rmdir(), id="missing"),
        pytest.param(_symlinked, id="symlink"),
    ],
)
def test_an_unsafe_state_directory_refuses_to_start(tmp_path: Path, spoil: Any) -> None:
    _write_pki(tmp_path, TestCa())
    (tmp_path / "elsewhere").mkdir(mode=0o700)
    spoil(tmp_path / "state")

    error = _run_until_config_error(parse_config(_document(tmp_path)))

    assert "state directory" in str(error)


@pytest.mark.parametrize(
    "bundle",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"not a certificate", id="garbage"),
        pytest.param(
            b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n", id="broken-pem"
        ),
    ],
)
def test_an_unusable_ca_bundle_refuses_to_start(tmp_path: Path, bundle: bytes) -> None:
    _write_pki(tmp_path, TestCa())
    (tmp_path / "ca.pem").write_bytes(bundle)

    error = _run_until_config_error(parse_config(_document(tmp_path)))

    assert "CA bundle" in str(error)


class HangingChildren:
    """A supervisor whose worker probe never ends."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, argv: Any, **kwargs: Any) -> Any:
        self.started.set()
        await asyncio.Event().wait()


def test_a_stop_during_the_worker_probe_ends_without_registering(tmp_path: Path) -> None:
    _write_pki(tmp_path, TestCa())
    config = parse_config(_document(tmp_path))

    async def main() -> Any:
        stop = asyncio.Event()
        children = HangingChildren()
        agent = asyncio.create_task(
            run_agent(
                config,
                preflight=NoPreflight(),
                handler=NoProfiles(),
                supervisor=children,
                boot_id=BOOT_ID,
                stop=stop,
            )
        )
        await asyncio.wait_for(children.started.wait(), 10)
        stop.set()
        return await asyncio.wait_for(agent, 10)

    outcome = asyncio.run(main())

    assert outcome.state == ""  # never registered
    assert list((tmp_path / "state").iterdir()) == []


def test_an_unexpected_start_up_failure_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(path: Path) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "load_config", broken)

    assert app.main(tmp_path / "agent.json") == 1

    # #4 CR-6: the host parses stderr as JSON lines; the failure is one of them.
    (line,) = _json_lines(capsys.readouterr().err)
    assert (line["level"], line["event"]) == ("error", "agent cannot start")
    assert line["error"] == "internal error: RuntimeError"
