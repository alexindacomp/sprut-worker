"""mTLS channel and the node RPCs (registry and collectives) with deadlines and retries.

docs/node-registry.md 3: unary RPCs have ``rpc_deadline_ms``, PollCommands
``command_poll_deadline_ms``; only UNAVAILABLE and DEADLINE_EXCEEDED are
retried, only for the ``idempotent``/``safe`` RPCs, at most ``max_retries``
times with full-jitter exponential backoff; Heartbeat is never retried; when
the retries are exhausted the call fails with COORDINATOR_UNREACHABLE. The
reconnect loop of PollCommands belongs to the agent, so ``poll_commands``
makes one attempt.
"""

from __future__ import annotations

import re
import secrets
import ssl
from collections.abc import Awaitable, Callable
from functools import cache
from typing import TYPE_CHECKING, Any, Final

import grpc
from google.protobuf import any_pb2, descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import DecodeError, Message

from sprut.v1 import (
    collective_pb2,
    collective_pb2_grpc,
    common_pb2,
    registry_pb2,
    registry_pb2_grpc,
)
from sprut_worker.agent.collective_contract import COLLECTIVE_RPC_POLICIES, CollectiveRpc
from sprut_worker.agent.contract import (
    MAX_MESSAGE_BYTES,
    MAX_RETRIES,
    RETRY_BACKOFF_INITIAL_MS,
    RETRY_BACKOFF_MAX_MS,
    RETRY_ON_GRPC_CODES,
    RPC_ERROR_DETAIL_TYPE_URL,
    RPC_POLICIES,
    ReasonCode,
    RetryClass,
    RpcName,
    RpcPolicy,
    rejection_reason,
)

if TYPE_CHECKING:
    from sprut.v1.collective_pb2_grpc import CollectiveServiceAsyncStub
    from sprut.v1.registry_pb2_grpc import NodeRegistryServiceAsyncStub

type AnyRpc = RpcName | CollectiveRpc

type Sleep = Callable[[float], Awaitable[None]]
"""Waits the given seconds (asyncio.sleep; a fake in tests)."""
type Jitter = Callable[[float], float]
"""A uniformly random value in [0, x] (full jitter)."""

_STATUS_DETAILS_KEY: Final = "grpc-status-details-bin"
_REASON_CODE: Final = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_RANDOM: Final = secrets.SystemRandom()


def full_jitter(upper: float) -> float:
    return _RANDOM.uniform(0.0, upper)


class RpcError(Exception):
    """A node RPC failed with a gRPC status; ``reason_code`` is "" when the status has none."""

    def __init__(self, rpc: AnyRpc, code: grpc.StatusCode, reason_code: str) -> None:
        super().__init__(f"{rpc} failed: {code.name} {reason_code}".rstrip())
        self.rpc = rpc
        self.code = code
        self.reason_code = reason_code

    @property
    def transient(self) -> bool:
        return self.code in RETRY_ON_GRPC_CODES

    @property
    def auth_rejected(self) -> bool:
        return self.code in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED)

    @property
    def registration_lost(self) -> bool:
        """LEASE_EXPIRED: no live registration of this node and boot (any RPC but RegisterNode)."""
        return (
            self.code == grpc.StatusCode.FAILED_PRECONDITION and self.rpc != RpcName.REGISTER_NODE
        )


class CoordinatorUnreachable(Exception):
    """The retries of an RPC are exhausted (COORDINATOR_UNREACHABLE).

    ``__cause__`` is the RpcError of the last attempt.
    """

    reason_code: Final = ReasonCode.COORDINATOR_UNREACHABLE

    def __init__(self, rpc: AnyRpc) -> None:
        super().__init__(f"{rpc}: coordinator unreachable")
        self.rpc = rpc


# --- google.rpc.Status from grpc-status-details-bin --------------------------------


@cache
def _status_class() -> type[Message]:
    """google.rpc.Status, built in a private descriptor pool.

    The generated code does not include googleapis' status.proto; a private
    pool keeps the name from clashing with a copy another library may load.
    """
    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(any_pb2.DESCRIPTOR.serialized_pb)
    file = descriptor_pb2.FileDescriptorProto(
        name="sprut_worker/agent/google_rpc_status.proto",
        package="google.rpc",
        syntax="proto3",
        dependency=["google/protobuf/any.proto"],
    )
    status = file.message_type.add(name="Status")
    status.field.add(name="code", number=1, type=descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    status.field.add(name="message", number=2, type=descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    status.field.add(
        name="details",
        number=3,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED,
        type_name=".google.protobuf.Any",
    )
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("google.rpc.Status"))


def _field(message: Message, name: str) -> Any:
    for descriptor, value in message.ListFields():
        if descriptor.name == name:
            return value
    return None


def reason_code_from_status_details(details: bytes) -> str:
    """The reason code of the RpcErrorDetail in a serialized google.rpc.Status; "" if none."""
    try:
        status = _status_class().FromString(details)
        for item in _field(status, "details") or ():
            if _field(item, "type_url") != RPC_ERROR_DETAIL_TYPE_URL:
                continue
            detail = common_pb2.RpcErrorDetail.FromString(_field(item, "value") or b"")
            if _REASON_CODE.fullmatch(detail.reason_code):
                return detail.reason_code
    except DecodeError:
        return ""
    return ""


def _reason_code(rpc: AnyRpc, error: grpc.aio.AioRpcError) -> str:
    for key, value in error.trailing_metadata() or ():
        if key == _STATUS_DETAILS_KEY and isinstance(value, bytes):
            reason = reason_code_from_status_details(value)
            if reason:
                return reason
    return rejection_reason(rpc, error.code())


# --- Channel ----------------------------------------------------------------------


def channel_options(server_name: str | None) -> list[tuple[str, int | str]]:
    options: list[tuple[str, int | str]] = [
        ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
        # The retries of section 3 are the only ones: no hidden gRPC retries.
        ("grpc.enable_retries", 0),
    ]
    if server_name:
        # The coordinator certificate is verified against this name, not the dialled address.
        # It only changes the name checked: the chain is still verified against the CA
        # bundle, so a certificate for another name or from another CA is refused. The
        # name comes from the agent's configuration, never from the coordinator.
        options.append(("grpc.ssl_target_name_override", server_name))
    return options


def ca_bundle_problem(bundle: bytes) -> str | None:
    """Why ``bundle`` is not a PEM CA bundle with at least one certificate, or None (#4 SEC-4).

    gRPC falls back to the system roots for empty root certificates, so an
    empty or garbage bundle must be refused before the credentials are built.
    """
    try:
        text = bundle.decode("ascii")
    except UnicodeDecodeError:
        return "the CA bundle is not ASCII PEM"
    if "-----BEGIN CERTIFICATE-----" not in text:
        return "the CA bundle holds no certificate"
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        context.load_verify_locations(cadata=text)
    except (ssl.SSLError, ValueError):
        return "the CA bundle is not a valid PEM certificate list"
    if context.cert_store_stats().get("x509", 0) < 1:
        return "the CA bundle holds no certificate"
    return None


def secure_channel(
    address: str, server_name: str | None, ca_bundle: bytes, certificate: bytes, private_key: bytes
) -> grpc.aio.Channel:
    """A mutual-TLS channel to the coordinator; there is no insecure variant.

    Raises ValueError for a CA bundle without a certificate (never the system roots).
    """
    problem = ca_bundle_problem(ca_bundle)
    if problem is not None:
        raise ValueError(problem)
    credentials = grpc.ssl_channel_credentials(
        root_certificates=ca_bundle, private_key=private_key, certificate_chain=certificate
    )
    return grpc.aio.secure_channel(address, credentials, options=channel_options(server_name))


# --- Client ------------------------------------------------------------------------


def _policy(rpc: AnyRpc) -> RpcPolicy:
    if isinstance(rpc, CollectiveRpc):
        return COLLECTIVE_RPC_POLICIES[rpc]
    return RPC_POLICIES[rpc]


class _PolicyClient:
    """One RPC attempt with its deadline, and the retries of its retry class."""

    def __init__(self, *, sleep: Sleep, jitter: Jitter = full_jitter) -> None:
        self._sleep = sleep
        self._jitter = jitter

    async def _attempt[Req: Message, Resp: Message](
        self,
        rpc: AnyRpc,
        method: grpc.aio.UnaryUnaryMultiCallable[Req, Resp],
        request: Req,
    ) -> Resp:
        timeout = _policy(rpc).deadline_ms / 1000
        try:
            return await method(request, timeout=timeout)
        except grpc.aio.AioRpcError as exc:
            raise RpcError(rpc, exc.code(), _reason_code(rpc, exc)) from None

    async def _call[Req: Message, Resp: Message](
        self,
        rpc: AnyRpc,
        method: grpc.aio.UnaryUnaryMultiCallable[Req, Resp],
        request: Req,
    ) -> Resp:
        retries = 0 if _policy(rpc).retry == RetryClass.NEVER else MAX_RETRIES
        backoff_ms = RETRY_BACKOFF_INITIAL_MS
        attempt = 0
        while True:
            try:
                return await self._attempt(rpc, method, request)
            except RpcError as exc:
                if not exc.transient or retries == 0:
                    raise
                if attempt >= retries:
                    raise CoordinatorUnreachable(rpc) from exc
            attempt += 1
            await self._sleep(self._jitter(backoff_ms / 1000))
            backoff_ms = min(backoff_ms * 2, RETRY_BACKOFF_MAX_MS)


class RegistryClient(_PolicyClient):
    """The node-scoped RPCs with the deadline and retry policy of each (RPC_POLICIES)."""

    def __init__(
        self,
        stub: NodeRegistryServiceAsyncStub,
        *,
        sleep: Sleep,
        jitter: Jitter = full_jitter,
    ) -> None:
        super().__init__(sleep=sleep, jitter=jitter)
        self._stub = stub

    @classmethod
    def for_channel(cls, channel: grpc.aio.Channel, *, sleep: Sleep) -> RegistryClient:
        return cls(registry_pb2_grpc.NodeRegistryServiceStub(channel), sleep=sleep)

    async def register_node(
        self, request: registry_pb2.RegisterNodeRequest
    ) -> registry_pb2.RegisterNodeResponse:
        return await self._call(RpcName.REGISTER_NODE, self._stub.RegisterNode, request)

    async def report_preflight(
        self, request: registry_pb2.ReportPreflightRequest
    ) -> registry_pb2.ReportPreflightResponse:
        return await self._call(RpcName.REPORT_PREFLIGHT, self._stub.ReportPreflight, request)

    async def heartbeat(
        self, request: registry_pb2.HeartbeatRequest
    ) -> registry_pb2.HeartbeatResponse:
        return await self._call(RpcName.HEARTBEAT, self._stub.Heartbeat, request)

    async def poll_commands(
        self, request: registry_pb2.PollCommandsRequest
    ) -> registry_pb2.PollCommandsResponse:
        """One attempt: the agent's poll loop waits and polls again after an error."""
        return await self._attempt(RpcName.POLL_COMMANDS, self._stub.PollCommands, request)

    async def report_profile(
        self, request: registry_pb2.ReportProfileRequest
    ) -> registry_pb2.ReportProfileResponse:
        return await self._call(RpcName.REPORT_PROFILE, self._stub.ReportProfile, request)

    async def drain_node(
        self, request: registry_pb2.DrainNodeRequest
    ) -> registry_pb2.DrainNodeResponse:
        return await self._call(RpcName.DRAIN_NODE, self._stub.DrainNode, request)

    async def leave_node(
        self, request: registry_pb2.LeaveNodeRequest
    ) -> registry_pb2.LeaveNodeResponse:
        return await self._call(RpcName.LEAVE_NODE, self._stub.LeaveNode, request)


class CollectiveClient(_PolicyClient):
    """CollectiveService on the node's mTLS channel (docs/collectives.md 2): deadline 5 s,
    idempotent retries; a retry carries the same request (request_id or plan)."""

    def __init__(
        self,
        stub: CollectiveServiceAsyncStub,
        *,
        sleep: Sleep,
        jitter: Jitter = full_jitter,
    ) -> None:
        super().__init__(sleep=sleep, jitter=jitter)
        self._stub = stub

    @classmethod
    def for_channel(cls, channel: grpc.aio.Channel, *, sleep: Sleep) -> CollectiveClient:
        return cls(collective_pb2_grpc.CollectiveServiceStub(channel), sleep=sleep)

    async def report_network_plan(
        self, request: collective_pb2.ReportNetworkPlanRequest
    ) -> collective_pb2.ReportNetworkPlanResponse:
        return await self._call(
            CollectiveRpc.REPORT_NETWORK_PLAN, self._stub.ReportNetworkPlan, request
        )

    async def report_network_probe(
        self, request: collective_pb2.ReportNetworkProbeRequest
    ) -> collective_pb2.ReportNetworkProbeResponse:
        return await self._call(
            CollectiveRpc.REPORT_NETWORK_PROBE, self._stub.ReportNetworkProbe, request
        )

    async def report_attempt(
        self, request: collective_pb2.ReportAttemptRequest
    ) -> collective_pb2.ReportAttemptResponse:
        return await self._call(CollectiveRpc.REPORT_ATTEMPT, self._stub.ReportAttempt, request)
