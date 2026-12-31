"""Network preflight from inside the container: line protocol, responders, prober, NetworkPlan."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sprut.v1 import collective_pb2
from sprut_worker.addresses import canonical_ip, canonical_prefix
from sprut_worker.agent import network
from sprut_worker.agent.collective_contract import IpAddress, IpNetwork
from sprut_worker.agent.json_form import message_document
from sprut_worker.agent.network import (
    HostPlanSource,
    LinuxNetwork,
    NetworkSettings,
    OwnPlan,
    Prober,
    ProbeRequest,
    ProbeResponders,
    build_network_plan,
    control_endpoint,
    listen_tcp,
    network_plan_hash,
    parse_probe_request,
    probe_reply_line,
    probe_request_line,
)
from tests.agent.manual_clock import ManualClock
from tests.conformance import vectors

ROUND = "c0000000-0000-4000-8000-000000000001"
ME = "11111111-1111-4111-8111-111111111111"
PEER = "22222222-2222-4222-8222-222222222222"
REQUEST = ProbeRequest(ROUND, PEER, ME, "gloo", 40000)


# --- line protocol ------------------------------------------------------------------------


def test_request_and_reply_lines_follow_the_registry_formats() -> None:
    assert probe_request_line(REQUEST) == (
        f"sprut-probe 1 {ROUND} {PEER} {ME} gloo 40000\n".encode("ascii")
    )
    assert probe_reply_line(ROUND, ME) == f"sprut-probe-ok 1 {ROUND} {ME}\n".encode("ascii")
    assert parse_probe_request(probe_request_line(REQUEST)) == REQUEST


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(f"sprut-probe 1 {ROUND} {PEER} {ME} gloo 40000".encode(), id="no-newline"),
        pytest.param(f"sprut-probe 2 {ROUND} {PEER} {ME} gloo 40000\n".encode(), id="version"),
        pytest.param(f"sprut-probe 1 {ROUND} {PEER} {ME} control 1\n".encode(), id="purpose"),
        pytest.param(f"sprut-probe 1 {ROUND} {PEER} {ME} gloo 040000\n".encode(), id="port-0"),
        pytest.param(f"sprut-probe 1 {ROUND} {PEER} {ME} gloo 70000\n".encode(), id="port-big"),
        pytest.param(f"sprut-probe 1 round {PEER} {ME} gloo 40000\n".encode(), id="round"),
        pytest.param(f"sprut-probe  1 {ROUND} {PEER} {ME} gloo 1\n".encode(), id="spaces"),
        pytest.param(f"sprut-probe 1 {ROUND} {PEER} {ME} gloo 1\r\n".encode(), id="crlf"),
        pytest.param("sprut-probe 1 ä\n".encode(), id="not-ascii"),
        pytest.param(b"x" * 300 + b"\n", id="too-long"),
    ],
)
def test_malformed_request_lines_are_refused(line: bytes) -> None:
    assert parse_probe_request(line) is None


# --- responders (real loopback sockets) -------------------------------------------------------

LOOPBACK = "127.0.0.1"
# A wildcard bind the responders must refuse (exact bind only).
WILDCARD = "0.0.0.0"  # noqa: S104
# The test host has only loopback: the real listener with loopback admitted as well.
LOOPBACK_LISTEN = functools.partial(listen_tcp, address_classes=("private", "loopback"))


def _own(port: int, allowed: str = "127.0.0.0/8", ip: str = LOOPBACK) -> OwnPlan:
    return OwnPlan(
        node_id=ME,
        plan_hash="0" * 64,
        allowed_prefixes=(ipaddress.ip_network(allowed),),
        listen=((ip, port),),
        tcpstore_bind_ip=ip,
        gloo_interface="lo",
    )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        port: int = probe.getsockname()[1]
    return port


async def _exchange(port: int, data: bytes, wait_s: float = 2.0, host: str = LOOPBACK) -> bytes:
    """The reply, or b"" when the responder closed (or reset) the connection without one."""
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(data)
        await writer.drain()
        async with asyncio.timeout(wait_s):
            return await reader.read(1024)
    except ConnectionResetError:
        return b""
    finally:
        writer.close()
        with contextlib.suppress(ConnectionResetError):
            await writer.wait_closed()


def _run_responders(
    body: Callable[[ProbeResponders, int], Any],
    *,
    allowed: str = "127.0.0.0/8",
    ip: str = LOOPBACK,
    read_timeout_s: float = 2.0,
    max_connections: int = 64,
) -> Any:
    async def main() -> Any:
        clock = ManualClock()
        port = _free_port()
        responders = ProbeResponders(
            ME,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            listen=LOOPBACK_LISTEN,
            read_timeout_s=read_timeout_s,
            max_connections=max_connections,
        )
        await responders.open(ROUND, 55000, _own(port, allowed, ip))
        try:
            return await asyncio.wait_for(body(responders, port), 10)
        finally:
            await responders.close()

    return asyncio.run(main())


def test_responder_answers_a_request_with_its_own_round_and_node() -> None:
    other_round = "c0000000-0000-4000-8000-000000000009"

    async def body(responders: ProbeResponders, port: int) -> bytes:
        request = ProbeRequest(other_round, PEER, PEER, "gloo", port)
        return await _exchange(port, probe_request_line(request))

    # The reply names its own round and node; the prober judges wrong_peer itself.
    assert _run_responders(body) == probe_reply_line(ROUND, ME)


def test_responder_closes_a_malformed_or_long_line_without_a_reply() -> None:
    async def body(responders: ProbeResponders, port: int) -> list[bytes]:
        return [
            await _exchange(port, b"hello\n"),
            await _exchange(port, b"x" * 300 + b"\n"),
        ]

    assert _run_responders(body) == [b"", b""]


def test_responder_closes_a_connection_without_a_line_after_the_read_timeout() -> None:
    async def body(responders: ProbeResponders, port: int) -> tuple[bytes, float]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        reply = await _exchange(port, b"sprut-probe", wait_s=3.0)
        return reply, loop.time() - started

    reply, elapsed = _run_responders(body, read_timeout_s=0.2)

    assert reply == b""
    assert 0.15 <= elapsed < 2.0


def test_responder_ignores_sources_outside_the_allowed_prefixes() -> None:
    # It listens on 127.0.0.2 (allowed); the connection comes from 127.0.0.1 (not allowed).
    async def body(responders: ProbeResponders, port: int) -> bytes:
        assert len(responders._listeners) == 1
        return await _exchange(port, probe_request_line(REQUEST), host="127.0.0.2")

    assert _run_responders(body, allowed="127.0.0.2/32", ip="127.0.0.2") == b""


def test_responder_never_listens_outside_the_allowed_prefixes() -> None:
    # #8 SEC-3: a bind address outside the own peer network is never listened on.
    async def body(responders: ProbeResponders, port: int) -> int:
        return len(responders._listeners)

    assert _run_responders(body, allowed="192.168.1.0/24") == 0


@pytest.mark.parametrize(
    "ip",
    [
        pytest.param(LOOPBACK, id="loopback"),
        pytest.param(WILDCARD, id="wildcard"),
        pytest.param("203.0.113.7", id="public"),
        pytest.param("::ffff:192.168.1.11", id="ipv4-mapped"),
    ],
)
def test_listen_tcp_binds_only_an_exact_private_address(ip: str) -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.close()

    with pytest.raises(OSError, match="not an exact private address") as error:
        asyncio.run(listen_tcp(ip, _free_port(), handler))

    assert error.value.errno == errno.EADDRNOTAVAIL


def test_responder_refuses_connections_above_the_cap() -> None:
    async def body(responders: ProbeResponders, port: int) -> tuple[int, bytes, bytes]:
        held = [await asyncio.open_connection(LOOPBACK, port) for _ in range(2)]
        try:
            for _ in range(100):
                if responders.connections == 2:
                    break
                await asyncio.sleep(0.01)
            refused = await _exchange(port, probe_request_line(REQUEST))
        finally:
            for _, writer in held:
                writer.close()
                await writer.wait_closed()
        for _ in range(100):
            if responders.connections == 0:
                break
            await asyncio.sleep(0.01)
        accepted = await _exchange(port, probe_request_line(REQUEST))
        return responders.connections, refused, accepted

    connections, refused, accepted = _run_responders(body, max_connections=2)

    assert refused == b""
    assert accepted == probe_reply_line(ROUND, ME)
    assert connections == 0


def test_responders_close_at_listen_ms_and_stop_answering() -> None:
    async def main() -> tuple[Any, Any, bool]:
        clock = ManualClock()
        port = _free_port()
        responders = ProbeResponders(
            ME, monotonic=clock.monotonic, sleep=clock.sleep, listen=LOOPBACK_LISTEN
        )
        await responders.open(ROUND, 55000, _own(port))
        assert len(responders._listeners) == 1
        await clock.advance_to(54.999)
        open_before = responders.window
        await clock.advance_to(55.0)
        closed = responders.window
        try:
            await _exchange(port, probe_request_line(REQUEST))
            refused = False
        except OSError:
            refused = True
        return open_before, closed, refused

    open_before, closed, refused = asyncio.run(main())

    assert open_before is not None
    assert open_before.until_ms == 55000
    assert closed is None
    assert refused


def test_responder_never_binds_a_wildcard() -> None:
    async def main() -> int:
        clock = ManualClock()
        responders = ProbeResponders(ME, monotonic=clock.monotonic, sleep=clock.sleep)
        own = OwnPlan(ME, "0" * 64, (), ((WILDCARD, _free_port()),), WILDCARD, "lo")
        await responders.open(ROUND, 55000, own)
        listeners = len(responders._listeners)
        await responders.close()
        return listeners

    assert asyncio.run(main()) == 0


# --- prober (fake sockets, manual clock) ---------------------------------------------------------


@dataclass
class ScriptedDial:
    """Each try takes ``try_s`` on the clock and ends as scripted (the last entry repeats)."""

    clock: ManualClock
    script: list[str]
    try_s: float = 0.0
    tries: list[float] = field(default_factory=list)

    async def __call__(self, ip: str, port: int) -> Any:
        self.tries.append(self.clock.now)
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        self.clock.now += self.try_s
        if step == "refused":
            raise ConnectionRefusedError
        if step == "reset":
            raise ConnectionResetError
        if step == "no_route":
            raise OSError(errno.EHOSTUNREACH, "no route")
        if step == "timeout":
            raise TimeoutError
        return _Stream(step)


class _Stream:
    def __init__(self, step: str) -> None:
        self.step = step
        self.sent = b""

    async def send(self, data: bytes) -> None:
        self.sent = data

    async def read_line(self) -> bytes:
        if self.step == "eof":
            raise asyncio.IncompleteReadError(b"", None)
        if self.step == "long":
            raise asyncio.LimitOverrunError("long", 256)
        request = parse_probe_request(self.sent)
        assert request is not None
        if self.step == "old_round":
            return probe_reply_line("c0000000-0000-4000-8000-000000000000", request.to_node_id)
        if self.step == "other_node":
            return probe_reply_line(request.round_id, PEER)
        return probe_reply_line(request.round_id, request.to_node_id)

    async def close(self) -> None:
        pass


def _probe(script: list[str], try_s: float = 0.0) -> tuple[Any, ScriptedDial]:
    async def main() -> tuple[Any, ScriptedDial]:
        clock = ManualClock()
        dial = ScriptedDial(clock, list(script), try_s)
        prober = Prober(monotonic=clock.monotonic, sleep=clock.sleep, dial=dial)
        task = asyncio.create_task(
            prober.run(
                ROUND, PEER, [{"node_id": ME, "purpose": "gloo", "ip": "1.2.3.4", "port": 1}]
            )
        )
        while not task.done():
            await clock.advance(0.25)
        return task.result()[0], dial

    return asyncio.run(main())


@pytest.mark.parametrize(
    ("step", "outcome"),
    [
        ("refused", "refused"),
        ("reset", "refused"),
        ("eof", "refused"),
        ("no_route", "no_route"),
        ("timeout", "timeout"),
        ("old_round", "wrong_peer"),
        ("other_node", "wrong_peer"),
        ("long", "wrong_peer"),
    ],
)
def test_prober_outcome_of_a_target_that_never_answers_right(step: str, outcome: str) -> None:
    result, dial = _probe([step])

    assert (result.outcome, result.rtt_us) == (outcome, 0)
    # Tried every second until the 30 s window ended.
    assert dial.tries == [float(s) for s in range(30)]


def test_prober_retries_until_reachable_and_reports_that_rtt() -> None:
    result, dial = _probe(["refused", "timeout", "ok"], try_s=0.002)

    assert (result.to_node_id, result.purpose, result.outcome) == (ME, "gloo", "reachable")
    assert result.rtt_us == 2000
    assert dial.tries == [0.0, 1.0, 2.0]


def test_prober_reports_every_target_with_its_proto_enums() -> None:
    result, _ = _probe(["ok"])

    assert result.to_proto() == collective_pb2.ProbeResult(
        to_node_id=ME,
        purpose=collective_pb2.ENDPOINT_PURPOSE_GLOO,
        outcome=collective_pb2.PROBE_OUTCOME_REACHABLE,
        rtt_us=0,
    )


def test_prober_speaks_the_line_protocol_to_a_real_responder() -> None:
    async def main() -> str:
        clock = ManualClock()
        port = _free_port()
        responders = ProbeResponders(
            ME, monotonic=clock.monotonic, sleep=clock.sleep, listen=LOOPBACK_LISTEN
        )
        await responders.open(ROUND, 55000, _own(port))
        try:
            prober = Prober(monotonic=clock.monotonic, sleep=clock.sleep)
            target = {"node_id": ME, "purpose": "tcpstore", "ip": LOOPBACK, "port": port}
            results = await asyncio.wait_for(prober.run(ROUND, PEER, [target]), 10)
        finally:
            await responders.close()
        return results[0].outcome

    assert asyncio.run(main()) == "reachable"


# --- NetworkPlan ---------------------------------------------------------------------------------


@dataclass
class FakeSystem:
    source: str | None = "192.168.1.11"
    interface: str | None = "enp3s0"
    via: str | None = ""
    ports: tuple[int, int] | None = (32768, 60999)

    def source_address(self, destination: IpAddress) -> IpAddress | None:
        return None if self.source is None else ipaddress.ip_address(self.source)

    def interface_of(self, address: IpAddress) -> str | None:
        return self.interface

    def gateway(self, network: IpNetwork) -> str | None:
        return self.via

    def ephemeral_ports(self) -> tuple[int, int] | None:
        return self.ports


SETTINGS = NetworkSettings(ipaddress.ip_network("192.168.1.0/24"), 29500, 40000)


def _plan(system: FakeSystem, backend: str = "docker_engine") -> Any:
    return build_network_plan(
        node_id=ME,
        boot_id="b1111111-1111-4111-8111-111111111111",
        engine_backend=backend,
        settings=SETTINGS,
        control=("192.168.1.5", 7443),
        system=system,
    )


@vectors.parked("NetworkPlan.firewall")
def test_hash_of_the_contract_example() -> None:
    assert network_plan_hash(_plan(FakeSystem())) == (
        "02d0cc559c2b992d4bc97d39e9e3c7187f4fd81408900fdd780f0e06659bcd75"
    )


def test_network_plan_of_the_linux_host_network_is_the_contract_example() -> None:
    plan = _plan(FakeSystem())

    assert isinstance(plan, collective_pb2.NetworkPlan)
    # The JSON form of vector own_plan; reporting ``firewall`` is parked (sprut-worker#15).
    example = vectors.load("collectives/agent-probe-actions.json")["cases"][0]["own_plan"]
    assert message_document(plan, "network_plan") == {**example, "firewall": []}
    own = OwnPlan.from_plan(plan)
    assert own.listen == (("192.168.1.11", 29500), ("192.168.1.11", 40000))
    assert own.tcpstore_bind_ip == "192.168.1.11"
    assert message_document(plan, "network_plan")["routes"] == [
        {"prefix": "192.168.1.0/24", "interface": "enp3s0", "gateway": ""}
    ]


@pytest.mark.parametrize(
    ("system", "backend", "reason"),
    [
        (FakeSystem(), "docker_engine_wsl2", "Linux host network only"),
        (FakeSystem(source=None), "docker_engine", "no route"),
        (FakeSystem(source="10.0.0.2"), "docker_engine", "no interface"),
        (FakeSystem(source="127.0.0.1"), "docker_engine", "no interface"),
        (FakeSystem(interface=None), "docker_engine", "interface"),
        (FakeSystem(ports=None), "docker_engine", "port range"),
    ],
)
def test_no_network_plan_without_a_usable_peer_network_address(
    system: FakeSystem, backend: str, reason: str
) -> None:
    plan = _plan(system, backend)

    assert isinstance(plan, str)
    assert reason in plan


@pytest.mark.parametrize(
    ("address", "expected"),
    [
        ("10.0.0.5:7443", ("10.0.0.5", 7443)),
        ("[fd00::1]:7443", ("fd00::1", 7443)),
        ("[fd00:0::1]:7443", ("fd00::1", 7443)),
        ("[::ffff:10.0.0.5]:7443", ("10.0.0.5", 7443)),  # never advertised IPv4-mapped
        ("[fe80::1%eth0]:7443", None),  # a zone names no address another node reaches
        ("10.0.0.5", None),
        ("10.0.0.5:0", None),
        ("10.0.0.5:x", None),
    ],
)
def test_control_endpoint(address: str, expected: tuple[str, int] | None) -> None:
    assert control_endpoint(address) == expected


def test_linux_network_reads_routes_ports_and_ipv6_addresses(tmp_path: Path) -> None:
    net = tmp_path / "net"
    net.mkdir()
    (net / "route").write_text(
        "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
        "eth0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
        "eth0\t0001A8C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0\n"
        "wg0\t00000A0A\t00000000\t0001\t0\t0\t50\t0000FFFF\t0\t0\t0\n",
        encoding="ascii",
    )
    (net / "ipv6_route").write_text(
        "fd000000000000000000000000000000 40 00000000000000000000000000000000 00 "
        "00000000000000000000000000000000 00000100 00000001 00000000 00000001 eth0\n",
        encoding="ascii",
    )
    (net / "if_inet6").write_text(
        "fd000000000000000000000000000011 02 40 00 80 eth0\n", encoding="ascii"
    )
    (tmp_path / "sys/net/ipv4").mkdir(parents=True)
    (tmp_path / "sys/net/ipv4/ip_local_port_range").write_text("32768\t60999\n", encoding="ascii")
    system = LinuxNetwork(tmp_path)

    assert system.gateway(ipaddress.IPv4Network("192.168.1.0/24")) == ""
    assert system.gateway(ipaddress.IPv4Network("10.10.4.0/24")) == ""
    assert system.gateway(ipaddress.IPv4Network("172.16.0.0/12")) == "192.168.1.1"
    assert system.gateway(ipaddress.IPv6Network("fd00::/64")) == ""
    assert system.gateway(ipaddress.IPv6Network("fd01::/64")) is None
    assert system.ephemeral_ports() == (32768, 60999)
    assert system.interface_of(ipaddress.IPv6Address("fd00::11")) == "eth0"
    assert system.interface_of(ipaddress.IPv4Address("127.0.0.1")) == "lo"


def test_no_network_plan_for_a_peer_network_outside_the_private_ranges() -> None:
    public = NetworkSettings(ipaddress.ip_network("203.0.113.0/24"), 29500, 40000)

    plan = build_network_plan(
        node_id=ME,
        boot_id="b1111111-1111-4111-8111-111111111111",
        engine_backend="docker_engine",
        settings=public,
        control=("192.168.1.5", 7443),
        system=FakeSystem(source="203.0.113.7"),
    )

    assert isinstance(plan, str)
    assert "private" in plan


def test_a_dual_stack_source_address_is_advertised_in_its_ipv4_form() -> None:
    plan = _plan(FakeSystem(source="::ffff:192.168.1.11"))

    assert isinstance(plan, collective_pb2.NetworkPlan)
    assert OwnPlan.from_plan(plan).listen == (("192.168.1.11", 29500), ("192.168.1.11", 40000))


def test_the_coordinator_address_is_resolved_once_per_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A name with several addresses (round-robin DNS) must not change the plan between
    # checks of one registration (#8 CR-7).
    answers = iter([("192.168.1.5", 7443), ("192.168.1.6", 7443), ("192.168.1.7", 7443)])
    monkeypatch.setattr(network, "control_endpoint", lambda address: next(answers))
    source = HostPlanSource(
        node_id=ME,
        boot_id="b1111111-1111-4111-8111-111111111111",
        engine_backend="docker_engine",
        settings=SETTINGS,
        coordinator_address="coordinator.lan:7443",
        system=FakeSystem(),
    )

    def control_ip() -> str:
        plan = asyncio.run(source.detect())
        assert plan is not None
        return next(
            e.advertised.ip
            for e in plan.endpoints
            if e.purpose == collective_pb2.ENDPOINT_PURPOSE_CONTROL
        )

    assert [control_ip(), control_ip()] == ["192.168.1.5", "192.168.1.5"]
    source.registration_ended()
    assert control_ip() == "192.168.1.6"


def test_a_dual_stack_resolver_answer_is_never_advertised_ipv4_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #9 item 6: on a dual-stack host getaddrinfo can name the coordinator ::ffff:a.b.c.d and
    # the source address may come back mapped too; the plan carries only canonical IPv4 text.
    def resolve(host: str, port: int, *args: Any, **kwargs: Any) -> list[Any]:
        assert host == "coordinator.lan"
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:192.168.1.5", port, 0, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    source = HostPlanSource(
        node_id=ME,
        boot_id="b1111111-1111-4111-8111-111111111111",
        engine_backend="docker_engine",
        settings=SETTINGS,
        coordinator_address="coordinator.lan:7443",
        system=FakeSystem(source="::ffff:192.168.1.11"),
    )

    plan = asyncio.run(source.detect())

    assert plan is not None
    addresses = [ip for e in plan.endpoints for ip in (e.advertised.ip, e.bind.ip) if ip]
    control = [
        e.advertised.ip
        for e in plan.endpoints
        if e.purpose == collective_pb2.ENDPOINT_PURPOSE_CONTROL
    ]
    assert control == ["192.168.1.5"]
    assert set(addresses) == {"192.168.1.5", "192.168.1.11"}
    assert all(canonical_ip(ip) is not None for ip in addresses)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("::ffff:192.168.1.11", id="mixed-notation"),
        pytest.param("::ffff:c0a8:10b", id="hex-notation"),
        pytest.param("0:0:0:0:0:ffff:c0a8:10b", id="full-notation"),
    ],
)
def test_an_ipv4_mapped_address_is_never_canonical_in_any_notation(text: str) -> None:
    # #9 item 6 (rule 11 address_format, 0.10.1): what the agent advertises, binds and accepts.
    assert canonical_ip(text) is None
    assert canonical_prefix(f"{text}/128") is None
    assert canonical_ip("192.168.1.11") is not None
