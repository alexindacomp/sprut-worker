"""RegistryClient against an in-process gRPC server: deadlines, retries, reason codes, mTLS.

docs/node-registry.md 3. The retry tests use a plain channel (TLS is not their
subject); the mTLS tests use a throw-away PKI from tests/agent/pki.py.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import grpc
import pytest
from google.protobuf import any_pb2
from google.protobuf.message import Message

from sprut.v1 import common_pb2, registry_pb2, registry_pb2_grpc
from sprut_worker.agent.contract import ReasonCode
from sprut_worker.agent.rpc import (
    CoordinatorUnreachable,
    RegistryClient,
    RpcError,
    channel_options,
    reason_code_from_status_details,
    secure_channel,
)
from tests.agent.pki import SERVER_NAME, TestCa

NODE_ID = "3f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def status_details(code: grpc.StatusCode, reason_code: str) -> bytes:
    """A serialized google.rpc.Status with one RpcErrorDetail, encoded by hand."""
    detail = any_pb2.Any(
        type_url="type.googleapis.com/sprut.v1.RpcErrorDetail",
        value=common_pb2.RpcErrorDetail(reason_code=reason_code).SerializeToString(),
    ).SerializeToString()
    return b"\x08" + _varint(code.value[0]) + b"\x1a" + _varint(len(detail)) + detail


@dataclass(frozen=True)
class Fail:
    code: grpc.StatusCode
    reason_code: str | None = None  # None: no status details at all


@dataclass
class Servicer(registry_pb2_grpc.NodeRegistryServiceServicer):
    """Answers each RPC from a script: a Fail or a response; the last entry repeats."""

    script: dict[str, list[Fail | Message]] = field(default_factory=dict)
    calls: list[tuple[str, float | None]] = field(default_factory=list)

    async def _answer(self, name: str, context: grpc.aio.ServicerContext[Any, Any]) -> Any:
        self.calls.append((name, context.time_remaining()))
        steps = self.script[name]
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Fail):
            metadata = (
                ()
                if step.reason_code is None
                else (("grpc-status-details-bin", status_details(step.code, step.reason_code)),)
            )
            await context.abort(step.code, "fixed message", trailing_metadata=metadata)
        return step

    async def RegisterNode(self, request: Any, context: Any) -> Any:
        return await self._answer("RegisterNode", context)

    async def ReportPreflight(self, request: Any, context: Any) -> Any:
        return await self._answer("ReportPreflight", context)

    async def Heartbeat(self, request: Any, context: Any) -> Any:
        return await self._answer("Heartbeat", context)

    async def PollCommands(self, request: Any, context: Any) -> Any:
        return await self._answer("PollCommands", context)

    async def ReportProfile(self, request: Any, context: Any) -> Any:
        return await self._answer("ReportProfile", context)

    async def DrainNode(self, request: Any, context: Any) -> Any:
        return await self._answer("DrainNode", context)

    async def LeaveNode(self, request: Any, context: Any) -> Any:
        return await self._answer("LeaveNode", context)

    async def ListNodes(self, request: Any, context: Any) -> Any:
        return await self._answer("ListNodes", context)


type Scenario = Callable[[RegistryClient, list[float]], Awaitable[None]]


def run_plain(servicer: Servicer, scenario: Scenario) -> None:
    async def main() -> None:
        server = grpc.aio.server()
        registry_pb2_grpc.add_NodeRegistryServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        sleeps: list[float] = []

        async def sleep(seconds: float) -> None:
            sleeps.append(seconds)

        try:
            async with grpc.aio.insecure_channel(
                f"127.0.0.1:{port}", options=channel_options(None)
            ) as channel:
                stub = registry_pb2_grpc.NodeRegistryServiceStub(channel)
                client = RegistryClient(stub, sleep=sleep, jitter=lambda upper: upper)
                await scenario(client, sleeps)
        finally:
            await server.stop(None)

    asyncio.run(main())


REGISTERED = registry_pb2.RegisterNodeResponse(state="REGISTERED", heartbeat_interval_ms=5000)
REGISTER = registry_pb2.RegisterNodeRequest()


def test_unary_rpc_has_the_unary_deadline() -> None:
    servicer = Servicer({"RegisterNode": [REGISTERED]})

    async def scenario(client: RegistryClient, sleeps: list[float]) -> None:
        assert await client.register_node(REGISTER) == REGISTERED

    run_plain(servicer, scenario)
    ((_, remaining),) = servicer.calls
    assert remaining is not None
    assert 4.0 < remaining <= 5.5  # grpc-timeout header rounding


def test_poll_has_the_poll_deadline_and_one_attempt() -> None:
    servicer = Servicer({"PollCommands": [Fail(grpc.StatusCode.UNAVAILABLE)]})

    async def scenario(client: RegistryClient, sleeps: list[float]) -> None:
        with pytest.raises(RpcError) as exc:
            await client.poll_commands(registry_pb2.PollCommandsRequest())
        assert exc.value.transient
        assert sleeps == []

    run_plain(servicer, scenario)
    ((_, remaining),) = servicer.calls
    assert remaining is not None
    assert 19.0 < remaining <= 20.5  # grpc-timeout header rounding


@pytest.mark.parametrize("code", [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED])
def test_transient_errors_are_retried_with_backoff(code: grpc.StatusCode) -> None:
    servicer = Servicer({"RegisterNode": [Fail(code), Fail(code), REGISTERED]})

    async def scenario(client: RegistryClient, sleeps: list[float]) -> None:
        assert await client.register_node(REGISTER) == REGISTERED
        assert sleeps == [1.0, 2.0]

    run_plain(servicer, scenario)
    assert len(servicer.calls) == 3


def test_exhausted_retries_are_coordinator_unreachable() -> None:
    servicer = Servicer({"LeaveNode": [Fail(grpc.StatusCode.UNAVAILABLE)]})

    async def scenario(client: RegistryClient, sleeps: list[float]) -> None:
        with pytest.raises(CoordinatorUnreachable) as exc:
            await client.leave_node(registry_pb2.LeaveNodeRequest())
        assert exc.value.reason_code == ReasonCode.COORDINATOR_UNREACHABLE
        assert isinstance(exc.value.__cause__, RpcError)
        # max_retries 3 after the first call; backoff 1 s doubled up to 4 s (jitter upper bounds).
        assert sleeps == [1.0, 2.0, 4.0]

    run_plain(servicer, scenario)
    assert len(servicer.calls) == 4


def test_heartbeat_is_never_retried() -> None:
    servicer = Servicer({"Heartbeat": [Fail(grpc.StatusCode.UNAVAILABLE)]})

    async def scenario(client: RegistryClient, sleeps: list[float]) -> None:
        with pytest.raises(RpcError) as exc:
            await client.heartbeat(registry_pb2.HeartbeatRequest())
        assert exc.value.transient
        assert sleeps == []

    run_plain(servicer, scenario)
    assert len(servicer.calls) == 1


@pytest.mark.parametrize(
    ("method", "fail", "reason", "lost", "auth"),
    [
        pytest.param(
            "ReportPreflight",
            Fail(grpc.StatusCode.FAILED_PRECONDITION, "LEASE_EXPIRED"),
            "LEASE_EXPIRED",
            True,
            False,
            id="lease-expired-detail",
        ),
        pytest.param(
            "RegisterNode",
            Fail(grpc.StatusCode.FAILED_PRECONDITION),
            "VERSION_MISMATCH",
            False,
            False,
            id="register-failed-precondition-without-detail",
        ),
        pytest.param(
            "DrainNode",
            Fail(grpc.StatusCode.PERMISSION_DENIED),
            "AUTH_REJECTED",
            False,
            True,
            id="permission-denied-without-detail",
        ),
        pytest.param(
            "ReportProfile",
            Fail(grpc.StatusCode.ALREADY_EXISTS, "REQUEST_ID_CONFLICT"),
            "REQUEST_ID_CONFLICT",
            False,
            False,
            id="request-id-conflict",
        ),
        pytest.param(
            "RegisterNode",
            Fail(grpc.StatusCode.INVALID_ARGUMENT),
            "",
            False,
            False,
            id="invalid-argument-has-no-reason",
        ),
    ],
)
def test_rejections_are_not_retried_and_carry_their_reason(
    method: str, fail: Fail, reason: str, lost: bool, auth: bool
) -> None:
    servicer = Servicer({method: [fail]})
    calls: dict[str, Callable[[RegistryClient], Awaitable[Any]]] = {
        "RegisterNode": lambda c: c.register_node(REGISTER),
        "ReportPreflight": lambda c: c.report_preflight(registry_pb2.ReportPreflightRequest()),
        "DrainNode": lambda c: c.drain_node(registry_pb2.DrainNodeRequest()),
        "ReportProfile": lambda c: c.report_profile(registry_pb2.ReportProfileRequest()),
    }

    async def scenario(client: RegistryClient, sleeps: list[float]) -> None:
        with pytest.raises(RpcError) as exc:
            await calls[method](client)
        assert exc.value.code == fail.code
        assert exc.value.reason_code == reason
        assert exc.value.registration_lost == lost
        assert exc.value.auth_rejected == auth
        assert sleeps == []

    run_plain(servicer, scenario)
    assert len(servicer.calls) == 1


@pytest.mark.parametrize(
    "raw", [b"\xff\xff", b"", status_details(grpc.StatusCode.INTERNAL, "bad code")]
)
def test_unusable_status_details_give_no_reason(raw: bytes) -> None:
    assert reason_code_from_status_details(raw) == ""


def test_status_details_reason_code() -> None:
    raw = status_details(grpc.StatusCode.FAILED_PRECONDITION, "LEASE_EXPIRED")

    assert reason_code_from_status_details(raw) == "LEASE_EXPIRED"


# --- mutual TLS -------------------------------------------------------------------


@dataclass
class TlsSetup:
    ca: TestCa = field(default_factory=TestCa)
    server_name: str | None = SERVER_NAME
    client_ca: TestCa | None = None  # the CA the client trusts; default: the cluster CA
    response: Message = field(default_factory=lambda: REGISTERED)


def run_tls(setup: TlsSetup) -> Message | Exception:
    """RegisterNode over mTLS; returns the response or the client's exception."""
    servicer = Servicer({"RegisterNode": [setup.response]})
    server_issued = setup.ca.server()
    node = setup.ca.node()

    async def main() -> Message | Exception:
        server = grpc.aio.server()
        registry_pb2_grpc.add_NodeRegistryServiceServicer_to_server(servicer, server)
        credentials = grpc.ssl_server_credentials(
            [(server_issued.key_pem, server_issued.certificate_pem)],
            root_certificates=setup.ca.pem,
            require_client_auth=True,
        )
        port = server.add_secure_port("127.0.0.1:0", credentials)
        await server.start()

        async def sleep(seconds: float) -> None:
            return None

        trusted = (setup.client_ca or setup.ca).pem
        try:
            async with secure_channel(
                f"127.0.0.1:{port}", setup.server_name, trusted, node.certificate_pem, node.key_pem
            ) as channel:
                client = RegistryClient.for_channel(channel, sleep=sleep)
                try:
                    return await client.register_node(REGISTER)
                except (RpcError, CoordinatorUnreachable) as exc:
                    return exc
        finally:
            await server.stop(None)

    return asyncio.run(main())


def test_mutual_tls_with_the_configured_server_name() -> None:
    assert run_tls(TlsSetup()) == REGISTERED


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(TlsSetup(server_name="other.sprut.test"), id="other-server-name"),
        pytest.param(TlsSetup(server_name=None), id="address-is-not-the-server-name"),
        pytest.param(TlsSetup(client_ca=TestCa("another CA")), id="untrusted-coordinator"),
    ],
)
def test_unverified_coordinator_is_never_used(setup: TlsSetup) -> None:
    # A failed handshake is UNAVAILABLE: retried, then COORDINATOR_UNREACHABLE; never a fallback.
    result = run_tls(setup)

    assert isinstance(result, CoordinatorUnreachable)
    assert isinstance(result.__cause__, RpcError)
    assert result.__cause__.code == grpc.StatusCode.UNAVAILABLE


def test_response_above_max_message_bytes_is_refused() -> None:
    oversized = registry_pb2.RegisterNodeResponse(
        identity=registry_pb2.NodeIdentity(owner_label="x" * (1024 * 1024 + 1))
    )

    result = run_tls(TlsSetup(response=oversized))

    assert isinstance(result, RpcError)
    assert result.code == grpc.StatusCode.RESOURCE_EXHAUSTED
