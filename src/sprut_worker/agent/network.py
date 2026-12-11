"""The node's NetworkPlan and the network preflight from inside the container.

docs/collectives.md 3 and 4 (references network_plan_verdict,
agent_probe_verdict, agent_probe_actions):

- NetworkPlan: built from what the container sees in the host network
  namespace (Linux only; the WSL2 backends are out of scope until Q14): the
  configured peer network is the one allowed prefix, the kernel's source
  address towards it is the advertised and bind address of ``tcpstore`` and
  ``gloo`` (kind ``host``), the interface holding that address is
  ``gloo_interface``, the ephemeral port range is the Gloo range.
- Agent checks of a delivered NetworkProbe (``network.probe_violations``,
  in order): a refusal never listens or probes.
- Responders: exactly the own ``tcpstore`` and ``gloo`` bind address and
  port, from delivery until ``listen_ms`` later, a later NetworkProbe or any
  attempt command; each connection gets a read timeout and at most one
  request line, connections from outside ``allowed_prefixes`` are closed
  without a reply, and at most MAX_RESPONDER_CONNECTIONS are open at once.
- Prober: every target with the line protocol, each try within
  ``probe_timeout_ms``, a failed target tried again every
  ``probe_retry_interval_ms`` until it is reachable or the window ends.

System access (sockets, /proc, the clock) is behind small ports so tests run
on fakes.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import ipaddress
import logging
import socket
import struct
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from sprut.v1 import collective_pb2
from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.agent.collective_contract import (
    FORMATS,
    MAX_PROBE_LINE_BYTES,
    MAX_RESPONDER_CONNECTIONS,
    MAX_WORLD_SIZE,
    MIN_PORT,
    PRIVATE_CLASS,
    PROBE_LISTEN_MS,
    PROBE_REPLY,
    PROBE_REQUEST,
    PROBE_RETRY_INTERVAL_MS,
    PROBE_TIMEOUT_MS,
    PROBE_WINDOW_MS,
    PROBED_PURPOSES,
    IpAddress,
    IpNetwork,
    address_class,
    canonical_ip,
    canonical_prefix,
    inside,
    ip_text,
    prefix_text,
    private_network,
    unmapped,
)
from sprut_worker.agent.json_form import message_document
from sprut_worker.agent.preflight import SocketRoutes

_LOG = logging.getLogger("sprut_worker.agent")

NETWORK_PLAN_KIND: Final = "network_plan"
NETWORK_PROBE_KIND: Final = "network_probe"
LINUX_BACKEND: Final = "docker_engine"
_UUID: Final = FORMATS["node_id"]

type Sleep = Callable[[float], Awaitable[None]]
type Monotonic = Callable[[], float]


# --- the own plan -----------------------------------------------------------------------


def network_plan_hash(plan: collective_pb2.NetworkPlan) -> str:
    """plan_hash: object_hash of the plan's JSON form (kind network_plan)."""
    return object_hash(message_document(plan, NETWORK_PLAN_KIND), NETWORK_PLAN_KIND)


@dataclass(frozen=True)
class OwnPlan:
    """What the agent checks commands against: its current NetworkPlan (PROPOSED or later)."""

    node_id: str
    plan_hash: str
    allowed_prefixes: tuple[IpNetwork, ...]
    # (bind ip, port) of the probed purposes, in PROBED_PURPOSES order.
    listen: tuple[tuple[str, int], ...]
    tcpstore_bind_ip: str
    gloo_interface: str
    # (advertised ip, port) of the own tcpstore endpoint: rank 0's rendezvous.
    tcpstore: tuple[str, int] | None = None
    # The bind address of the own gloo endpoint (the trainer checks Gloo's listeners).
    gloo_bind_ip: str = ""

    @classmethod
    def from_document(cls, plan: Mapping[str, Any], plan_hash: str = "") -> OwnPlan:
        """From the plan's JSON form (the vectors' own_plan); invalid prefixes are left out."""
        prefixes = (canonical_prefix(p) for p in plan["allowed_prefixes"])
        endpoints = {e["purpose"]: e for e in plan["endpoints"]}
        listen = tuple(
            (str(endpoints[p]["bind"]["ip"]), int(endpoints[p]["port"]))
            for p in PROBED_PURPOSES
            if p in endpoints
        )
        tcpstore = endpoints.get("tcpstore")
        gloo = endpoints.get("gloo")
        return cls(
            node_id=str(plan["node_id"]),
            plan_hash=plan_hash or object_hash(dict(plan), NETWORK_PLAN_KIND),
            allowed_prefixes=tuple(p for p in prefixes if p is not None),
            listen=listen,
            tcpstore_bind_ip="" if tcpstore is None else str(tcpstore["bind"]["ip"]),
            gloo_interface=str(plan["gloo_interface"]),
            tcpstore=None
            if tcpstore is None
            else (str(tcpstore["advertised"]["ip"]), int(tcpstore["port"])),
            gloo_bind_ip="" if gloo is None else str(gloo["bind"]["ip"]),
        )

    @classmethod
    def from_plan(cls, plan: collective_pb2.NetworkPlan) -> OwnPlan:
        document = message_document(plan, NETWORK_PLAN_KIND)
        return cls.from_document(document, object_hash(document, NETWORK_PLAN_KIND))


# --- agent checks of a NetworkProbe (network.probe_violations) ------------------------------


def probe_violation(own: OwnPlan | None, node_id: str, probe: Mapping[str, Any]) -> str | None:
    """The first rule of network.probe_violations the delivered probe breaks, or None.

    ``probe`` is the NetworkProbe in its JSON form; ``own`` the agent's
    current NetworkPlan (None: no plan, so no target can lie inside it).
    """
    members: list[str] = list(probe["members"])
    targets: list[Mapping[str, Any]] = list(probe["targets"])
    prefixes = () if own is None else own.allowed_prefixes
    timing = (probe["probe_timeout_ms"], probe["probe_window_ms"], probe["listen_ms"])
    if timing != (PROBE_TIMEOUT_MS, PROBE_WINDOW_MS, PROBE_LISTEN_MS):
        return "probe_timing"
    if (
        not 2 <= len(members) <= MAX_WORLD_SIZE
        or members != sorted(set(members))
        or node_id not in members
        or not all(_UUID.fullmatch(m) for m in members)
    ):
        return "probe_members"
    expected = {(m, p) for m in members if m != node_id for p in PROBED_PURPOSES}
    got = [(t["node_id"], t["purpose"]) for t in targets]
    if len(got) != len(set(got)) or set(got) != expected:
        return "probe_targets"
    for target in targets:
        ip = canonical_ip(target["ip"])
        if ip is None or address_class(ip) != PRIVATE_CLASS or not inside(ip, prefixes):
            return "probe_target_address"
    if any(not MIN_PORT <= t["port"] <= 65535 for t in targets):
        return "probe_target_port"
    return None


# --- the line protocol ------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeRequest:
    round_id: str
    from_node_id: str
    to_node_id: str
    purpose: str
    port: int


def probe_request_line(request: ProbeRequest) -> bytes:
    return PROBE_REQUEST.format(
        round_id=request.round_id,
        from_node_id=request.from_node_id,
        to_node_id=request.to_node_id,
        purpose=request.purpose,
        port=request.port,
    ).encode("ascii")


def probe_reply_line(round_id: str, node_id: str) -> bytes:
    return PROBE_REPLY.format(round_id=round_id, to_node_id=node_id).encode("ascii")


def parse_probe_request(line: bytes) -> ProbeRequest | None:
    """A well-formed request line (ASCII, at most MAX_PROBE_LINE_BYTES, ``\\n``), else None."""
    if len(line) > MAX_PROBE_LINE_BYTES or not line.endswith(b"\n"):
        return None
    try:
        text = line[:-1].decode("ascii")
    except UnicodeDecodeError:
        return None
    parts = text.split(" ")
    if len(parts) != 7 or parts[0] != "sprut-probe" or parts[1] != "1":
        return None
    round_id, from_node_id, to_node_id, purpose, port = parts[2:]
    if not all(_UUID.fullmatch(i) for i in (round_id, from_node_id, to_node_id)):
        return None
    if purpose not in PROBED_PURPOSES or not port.isdigit() or str(int(port)) != port:
        return None
    if not 1 <= int(port) <= 65535:
        return None
    return ProbeRequest(round_id, from_node_id, to_node_id, purpose, int(port))


# --- responders -----------------------------------------------------------------------------


class Listener(Protocol):
    def close(self) -> None: ...

    async def wait_closed(self) -> None: ...


type ConnectionHandler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]
type Listen = Callable[[str, int, ConnectionHandler], Awaitable[Listener]]


async def listen_tcp(
    ip: str,
    port: int,
    handler: ConnectionHandler,
    *,
    address_classes: Collection[str] = (PRIVATE_CLASS,),
) -> Listener:
    """A TCP listener bound exactly to ``ip``:``port``: a canonical private address only.

    Never a wildcard, loopback or public address (#8 SEC-3); the responders
    also require it inside the own allowed prefixes (ProbeResponders.open).
    ``address_classes`` widens the classes for tests on a loopback-only host.
    """
    address = canonical_ip(ip)
    if address is None or address_class(address) not in address_classes:
        raise OSError(errno.EADDRNOTAVAIL, f"{ip!r} is not an exact private address")
    return await asyncio.start_server(
        handler, host=ip, port=port, limit=MAX_PROBE_LINE_BYTES, backlog=MAX_RESPONDER_CONNECTIONS
    )


@dataclass(frozen=True)
class ResponderWindow:
    """The open responders of one round (vector field ``responders``)."""

    round_id: str
    until_ms: int
    listen: tuple[tuple[str, int], ...]


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()


class ProbeResponders:
    """The responders of at most one preflight round (docs/collectives.md 4, Responder).

    ``open`` replaces the previous round's responders; ``close`` ends them
    (a later NetworkProbe, any attempt command, the agent's end); a timer
    closes them ``listen_ms`` after delivery. Open connections are closed with
    their listeners, so a closed responder never answers again.
    """

    def __init__(
        self,
        node_id: str,
        *,
        monotonic: Monotonic,
        sleep: Sleep,
        listen: Listen = listen_tcp,
        read_timeout_s: float = PROBE_TIMEOUT_MS / 1000,
        max_connections: int = MAX_RESPONDER_CONNECTIONS,
        log: logging.Logger = _LOG,
    ) -> None:
        self._node_id = node_id
        self._monotonic = monotonic
        self._sleep = sleep
        self._listen = listen
        self._read_timeout_s = read_timeout_s
        self._max_connections = max_connections
        self._log = log
        self.window: ResponderWindow | None = None
        self.connections = 0
        self._allowed: tuple[IpNetwork, ...] = ()
        self._listeners: list[Listener] = []
        self._writers: set[asyncio.StreamWriter] = set()
        self._expiry: asyncio.Task[None] | None = None

    async def open(self, round_id: str, listen_ms: int, own: OwnPlan) -> None:
        """Listens on exactly the own tcpstore and gloo bind addresses until ``listen_ms`` later."""
        await self.close()
        now_ms = round(self._monotonic() * 1000)
        self.window = ResponderWindow(round_id, now_ms + listen_ms, own.listen)
        self._allowed = own.allowed_prefixes
        for ip, port in own.listen:
            address = canonical_ip(ip)
            if address is None or not inside(address, self._allowed):
                # Never listen outside the own peer network (#8 SEC-3).
                self._log.warning(
                    "probe responder outside the allowed prefixes",
                    extra={"fields": {"round_id": round_id, "ip": ip, "port": port}},
                )
                continue
            try:
                self._listeners.append(await self._listen(ip, port, self._serve))
            except OSError as exc:
                # The peers' probes of this address fail; the round reports the path.
                self._log.warning(
                    "probe responder cannot listen",
                    extra={"fields": {"round_id": round_id, "ip": ip, "port": port, "error": exc}},
                )
        self._expiry = asyncio.create_task(self._expire(listen_ms / 1000), name="sprut-responders")

    async def close(self) -> bool:
        """Closes the open responders; True when there were any."""
        had = self.window is not None
        self.window = None
        expiry, self._expiry = self._expiry, None
        if expiry is not None and expiry is not asyncio.current_task():
            expiry.cancel()
            await asyncio.gather(expiry, return_exceptions=True)
        listeners, self._listeners = self._listeners, []
        writers, self._writers = set(self._writers), set()
        for listener in listeners:
            listener.close()
        for writer in writers:
            writer.close()
        for listener in listeners:
            with contextlib.suppress(OSError):
                await listener.wait_closed()
        return had

    async def _expire(self, seconds: float) -> None:
        await self._sleep(seconds)
        await self.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        window = self.window
        if window is None or self.connections >= self._max_connections:
            await _close_writer(writer)
            return
        self.connections += 1
        self._writers.add(writer)
        try:
            source = _peer_address(writer.get_extra_info("peername"))
            if source is None or not inside(source, self._allowed):
                return
            try:
                async with asyncio.timeout(self._read_timeout_s):
                    line = await reader.readuntil(b"\n")
            except (TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
                return
            if parse_probe_request(line) is None:
                return
            writer.write(probe_reply_line(window.round_id, self._node_id))
            with contextlib.suppress(OSError):
                await writer.drain()
        finally:
            self.connections -= 1
            self._writers.discard(writer)
            await _close_writer(writer)


def _peer_address(peer: object) -> IpAddress | None:
    """The peer's address as the agent compares it (IPv4-mapped in its IPv4 form), or None."""
    if not isinstance(peer, tuple) or not peer or not isinstance(peer[0], str) or "%" in peer[0]:
        return None
    try:
        return unmapped(ipaddress.ip_address(peer[0]))
    except ValueError:
        return None


# --- prober --------------------------------------------------------------------------------


class ProbeStream(Protocol):
    async def send(self, data: bytes) -> None: ...

    async def read_line(self) -> bytes:
        """One line with its ``\\n``; IncompleteReadError at EOF, LimitOverrunError if longer."""

    async def close(self) -> None: ...


type Dial = Callable[[str, int], Awaitable[ProbeStream]]


class _TcpStream:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    async def send(self, data: bytes) -> None:
        self._writer.write(data)
        await self._writer.drain()

    async def read_line(self) -> bytes:
        return await self._reader.readuntil(b"\n")

    async def close(self) -> None:
        await _close_writer(self._writer)


async def dial_tcp(ip: str, port: int) -> ProbeStream:
    reader, writer = await asyncio.open_connection(ip, port, limit=MAX_PROBE_LINE_BYTES)
    return _TcpStream(reader, writer)


_NO_ROUTE_ERRNOS: Final = frozenset(
    {errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EHOSTDOWN, errno.ENETDOWN}
)
_MAX_RTT_US: Final = 2**32 - 1


@dataclass(frozen=True)
class TargetResult:
    to_node_id: str
    purpose: str
    outcome: str
    rtt_us: int

    def to_proto(self) -> collective_pb2.ProbeResult:
        return collective_pb2.ProbeResult(
            to_node_id=self.to_node_id,
            purpose=collective_pb2.EndpointPurpose.Value(
                f"ENDPOINT_PURPOSE_{self.purpose.upper()}"
            ),
            outcome=collective_pb2.ProbeOutcome.Value(f"PROBE_OUTCOME_{self.outcome.upper()}"),
            rtt_us=self.rtt_us,
        )


class Prober:
    """Probes the targets of one round from inside the container (docs/collectives.md 4)."""

    def __init__(
        self,
        *,
        monotonic: Monotonic,
        sleep: Sleep,
        dial: Dial = dial_tcp,
        timeout_s: float = PROBE_TIMEOUT_MS / 1000,
        retry_s: float = PROBE_RETRY_INTERVAL_MS / 1000,
        window_s: float = PROBE_WINDOW_MS / 1000,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._dial = dial
        self._timeout_s = timeout_s
        self._retry_s = retry_s
        self._window_s = window_s

    async def probe_once(self, ip: str, request: ProbeRequest) -> tuple[str, int]:
        """One try: connect, send the request line, read one reply line, within the timeout."""
        expected = probe_reply_line(request.round_id, request.to_node_id)
        started = self._monotonic()
        try:
            async with asyncio.timeout(self._timeout_s):
                stream = await self._dial(ip, request.port)
                try:
                    await stream.send(probe_request_line(request))
                    reply = await stream.read_line()
                finally:
                    await stream.close()
        except TimeoutError:
            return "timeout", 0
        except asyncio.LimitOverrunError:
            return "wrong_peer", 0
        except (asyncio.IncompleteReadError, ConnectionError):
            # Refused, reset, or closed without a reply.
            return "refused", 0
        except OSError as exc:
            return ("no_route" if exc.errno in _NO_ROUTE_ERRNOS else "refused"), 0
        if reply != expected:
            return "wrong_peer", 0
        rtt_us = round((self._monotonic() - started) * 1_000_000)
        return "reachable", min(max(rtt_us, 0), _MAX_RTT_US)

    async def probe_target(self, ip: str, request: ProbeRequest, window_end: float) -> TargetResult:
        """Tries until reachable or the window ends; the outcome of the last try otherwise."""
        while True:
            started = self._monotonic()
            outcome, rtt_us = await self.probe_once(ip, request)
            if outcome == "reachable":
                break
            next_try = started + self._retry_s
            if next_try >= window_end:
                break
            await self._sleep(max(0.0, next_try - self._monotonic()))
        return TargetResult(request.to_node_id, request.purpose, outcome, rtt_us)

    async def run(
        self, round_id: str, node_id: str, targets: Sequence[Mapping[str, Any]]
    ) -> list[TargetResult]:
        """One result per target (in the targets' order), all probed side by side."""
        window_end = self._monotonic() + self._window_s
        return list(
            await asyncio.gather(
                *(
                    self.probe_target(
                        str(t["ip"]),
                        ProbeRequest(
                            round_id, node_id, str(t["node_id"]), str(t["purpose"]), int(t["port"])
                        ),
                        window_end,
                    )
                    for t in targets
                )
            )
        )


# --- the NetworkPlan from inside the container -----------------------------------------------


@dataclass(frozen=True)
class NetworkSettings:
    """What the host client configures for collectives (agent configuration ``collectives``)."""

    allowed_prefix: IpNetwork
    tcpstore_port: int
    gloo_probe_port: int


class NetworkSystem(Protocol):
    def source_address(self, destination: IpAddress) -> IpAddress | None:
        """The local address the kernel sends to ``destination`` from; None: no route."""

    def interface_of(self, address: IpAddress) -> str | None:
        """The interface that holds ``address``."""

    def gateway(self, network: IpNetwork) -> str | None:
        """The gateway of the route to ``network``: "" on-link, None without a route."""

    def ephemeral_ports(self) -> tuple[int, int] | None:
        """The OS ephemeral port range (Gloo's ports)."""


_SIOCGIFADDR: Final = 0x8915
_RTF_UP: Final = 0x1
_RTF_GATEWAY: Final = 0x2


class LinuxNetwork(SocketRoutes):
    """NetworkSystem on the container's network namespace (/proc, an ioctl, a UDP connect)."""

    def __init__(self, proc: Path = Path("/proc")) -> None:
        self._proc = proc

    def _lines(self, relative: str) -> list[str]:
        try:
            return (self._proc / relative).read_text(encoding="ascii").splitlines()
        except (OSError, UnicodeDecodeError):
            return []

    def interface_of(self, address: IpAddress) -> str | None:
        if address.version == 6:
            for line in self._lines("net/if_inet6"):
                parts = line.split()
                if len(parts) == 6 and _hex_ip6(parts[0]) == address:
                    return parts[5]
            return None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            for _, name in socket.if_nameindex():
                request = struct.pack("256s", name.encode("utf-8")[:15])
                try:
                    reply = fcntl.ioctl(probe.fileno(), _SIOCGIFADDR, request)
                except OSError:
                    continue
                if ipaddress.IPv4Address(reply[20:24]) == address:
                    return name
        return None

    def gateway(self, network: IpNetwork) -> str | None:
        if isinstance(network, ipaddress.IPv4Network):
            return self._gateway4(network)
        return self._gateway6(network)

    def _gateway4(self, network: ipaddress.IPv4Network) -> str | None:
        best: tuple[int, int, str] | None = None  # (-prefixlen, metric, gateway)
        for line in self._lines("net/route")[1:]:
            parts = line.split()
            try:
                flags, metric = int(parts[3], 16), int(parts[6])
                route = ipaddress.IPv4Network(
                    (_hex_ip4(parts[1]), _hex_ip4(parts[7]).compressed), strict=False
                )
                gateway = _hex_ip4(parts[2])
            except (IndexError, ValueError):
                continue
            if flags & _RTF_UP and network.subnet_of(route):
                via = str(gateway) if flags & _RTF_GATEWAY else ""
                candidate = (-route.prefixlen, metric, via)
                best = candidate if best is None else min(best, candidate)
        return None if best is None else best[2]

    def _gateway6(self, network: ipaddress.IPv6Network) -> str | None:
        best: tuple[int, int, str] | None = None
        for line in self._lines("net/ipv6_route"):
            parts = line.split()
            try:
                route = ipaddress.IPv6Network((_hex_ip6(parts[0]), int(parts[1], 16)))
                gateway = _hex_ip6(parts[4])
                metric, flags = int(parts[5], 16), int(parts[8], 16)
            except (IndexError, ValueError):
                continue
            if flags & _RTF_UP and network.subnet_of(route):
                via = str(gateway) if flags & _RTF_GATEWAY and int(gateway) else ""
                candidate = (-route.prefixlen, metric, via)
                best = candidate if best is None else min(best, candidate)
        return None if best is None else best[2]

    def ephemeral_ports(self) -> tuple[int, int] | None:
        lines = self._lines("sys/net/ipv4/ip_local_port_range")
        parts = lines[0].split() if lines else []
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            return None
        first, last = int(parts[0]), int(parts[1])
        return (first, last) if 1 <= first <= last <= 65535 else None


def _hex_ip4(text: str) -> ipaddress.IPv4Address:
    """/proc/net/route: the address as a little-endian hex word."""
    return ipaddress.IPv4Address(struct.pack("<L", int(text, 16)))


def _hex_ip6(text: str) -> ipaddress.IPv6Address:
    return ipaddress.IPv6Address(bytes.fromhex(text))


def control_endpoint(address: str) -> tuple[str, int] | None:
    """The coordinator address the agent dials as (canonical ip, port); resolves a name.

    An IPv4-mapped address (a literal, or a dual-stack resolver answer) is
    advertised in its IPv4 form, never as ``::ffff:a.b.c.d`` (0.10.1).
    """
    host, sep, port_text = address.rpartition(":")
    if not sep or not port_text.isdigit() or not 1 <= int(port_text) <= 65535:
        return None
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if "%" in host:
        return None  # a zone index names no address another node can reach
    port = int(port_text)
    try:
        return ip_text(unmapped(ipaddress.ip_address(host))), port
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return None
    for info in infos:
        text = str(info[4][0])
        if "%" in text:
            continue
        try:
            ip = unmapped(ipaddress.ip_address(text))
        except ValueError:
            continue
        return ip_text(ip), port
    return None


def _address(kind: str, ip: str) -> collective_pb2.NetworkAddress:
    return collective_pb2.NetworkAddress(
        kind=collective_pb2.AddressKind.Value(f"ADDRESS_KIND_{kind.upper()}"), ip=ip
    )


def build_network_plan(
    *,
    node_id: str,
    boot_id: str,
    engine_backend: str,
    settings: NetworkSettings,
    control: tuple[str, int] | None,
    system: NetworkSystem,
) -> collective_pb2.NetworkPlan | str:
    """The container's NetworkPlan, or why none can be built (for the log).

    Only the Linux host network is supported (``engine_linux``); the plan is
    reported as seen, the coordinator applies the static rules.
    """
    if engine_backend != LINUX_BACKEND:
        return (
            f"engine backend {engine_backend!r} has no NetworkPlan here (Linux host network only)"
        )
    if control is None:
        return "the coordinator address has no IP address"
    prefix = settings.allowed_prefix
    if not private_network(prefix):
        # Never bind or allow a public network (#8 SEC-3; rule prefix_not_private).
        return "the peer network is not inside a private address range"
    target = prefix.network_address + 1 if prefix.num_addresses > 2 else prefix.network_address
    found = system.source_address(target)
    if found is None:
        return "no route to the peer network"
    source = unmapped(found)  # a dual-stack socket may name it ::ffff:a.b.c.d
    if address_class(source) != PRIVATE_CLASS or not inside(source, (prefix,)):
        return "no interface with an address in the peer network"
    interface = system.interface_of(source)
    if interface is None:
        return "the interface of the peer network address was not found"
    ports = system.ephemeral_ports()
    if ports is None:
        return "the ephemeral port range is unknown"
    gateway = system.gateway(prefix) or ""
    ip = ip_text(source)
    plan = collective_pb2.NetworkPlan(
        schema_version=1,
        node_id=node_id,
        boot_id=boot_id,
        backend=collective_pb2.NETWORK_BACKEND_ENGINE_LINUX,
        wsl_networking_mode=collective_pb2.WSL_NETWORKING_MODE_UNSPECIFIED,
        gloo_interface=interface,
        allowed_prefixes=[prefix_text(prefix)],
        routes=[
            collective_pb2.NetworkRoute(
                prefix=prefix_text(prefix), interface=interface, gateway=gateway
            )
        ],
    )
    plan.endpoints.add(
        purpose=collective_pb2.ENDPOINT_PURPOSE_CONTROL,
        advertised=_address("host", control[0]),
        bind=collective_pb2.NetworkAddress(),
        port=control[1],
    )
    plan.endpoints.add(
        purpose=collective_pb2.ENDPOINT_PURPOSE_TCPSTORE,
        advertised=_address("host", ip),
        bind=_address("host", ip),
        port=settings.tcpstore_port,
    )
    plan.endpoints.add(
        purpose=collective_pb2.ENDPOINT_PURPOSE_GLOO,
        advertised=_address("host", ip),
        bind=_address("host", ip),
        port=settings.gloo_probe_port,
        port_range_first=ports[0],
        port_range_last=ports[1],
    )
    return plan


class HostPlanSource:
    """Detects the NetworkPlan in a worker thread (sockets, /proc, a name lookup)."""

    def __init__(
        self,
        *,
        node_id: str,
        boot_id: str,
        engine_backend: str,
        settings: NetworkSettings,
        coordinator_address: str,
        system: NetworkSystem | None = None,
        log: logging.Logger = _LOG,
    ) -> None:
        self._node_id = node_id
        self._boot_id = boot_id
        self._backend = engine_backend
        self._settings = settings
        self._coordinator = coordinator_address
        self._system = LinuxNetwork() if system is None else system
        self._log = log
        self._last_reason = ""
        # The control endpoint of this registration: resolved once, so a name with
        # several addresses (round-robin DNS) never changes the plan between checks
        # and supersedes an ACCEPTED plan (#8 CR-7).
        self._control: tuple[str, int] | None = None

    def registration_ended(self) -> None:
        """The next registration resolves the coordinator address again."""
        self._control = None

    def _detect(self) -> collective_pb2.NetworkPlan | str:
        if self._control is None:
            self._control = control_endpoint(self._coordinator)
        return build_network_plan(
            node_id=self._node_id,
            boot_id=self._boot_id,
            engine_backend=self._backend,
            settings=self._settings,
            control=self._control,
            system=self._system,
        )

    async def detect(self) -> collective_pb2.NetworkPlan | None:
        result = await asyncio.to_thread(self._detect)
        if isinstance(result, str):
            if result != self._last_reason:
                self._log.warning("no network plan", extra={"fields": {"reason": result}})
            self._last_reason = result
            return None
        self._last_reason = ""
        return result
