"""Network preflight from inside the container: line protocol, responders, prober, NetworkPlan."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sprut.v1 import collective_pb2
from sprut_worker.agent.collective_contract import IpAddress, IpNetwork
from sprut_worker.agent.json_form import message_document
from sprut_worker.agent.network import (
    LinuxNetwork,
    NetworkSettings,
    OwnPlan,
    Prober,
    ProbeRequest,
    ProbeResponders,
    build_network_plan,
    control_endpoint,
    network_plan_hash,
    parse_probe_request,
    probe_reply_line,
    probe_request_line,
)
from tests.agent.manual_clock import ManualClock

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


def _own(port: int, allowed: str = "127.0.0.0/8") -> OwnPlan:
    return OwnPlan(
        node_id=ME,
        plan_hash="0" * 64,
        allowed_prefixes=(ipaddress.ip_network(allowed),),
        listen=((LOOPBACK, port),),
        tcpstore_bind_ip=LOOPBACK,
        gloo_interface="lo",
    )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        port: int = probe.getsockname()[1]
    return port


async def _exchange(port: int, data: bytes, wait_s: float = 2.0) -> bytes:
    """The reply, or b"" when the responder closed (or reset) the connection without one."""
    reader, writer = await asyncio.open_connection(LOOPBACK, port)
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
            read_timeout_s=read_timeout_s,
            max_connections=max_connections,
        )
        await responders.open(ROUND, 55000, _own(port, allowed))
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
    async def body(responders: ProbeResponders, port: int) -> bytes:
        return await _exchange(port, probe_request_line(REQUEST))

    assert _run_responders(body, allowed="192.168.1.0/24") == b""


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
        responders = ProbeResponders(ME, monotonic=clock.monotonic, sleep=clock.sleep)
        await responders.open(ROUND, 55000, _own(port))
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
        responders = ProbeResponders(ME, monotonic=clock.monotonic, sleep=clock.sleep)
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


def test_network_plan_of_the_linux_host_network_is_the_contract_example() -> None:
    plan = _plan(FakeSystem())

    assert isinstance(plan, collective_pb2.NetworkPlan)
    # The JSON form of vector own_plan (agent-probe-actions) and its hash.
    assert network_plan_hash(plan) == (
        "02d0cc559c2b992d4bc97d39e9e3c7187f4fd81408900fdd780f0e06659bcd75"
    )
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
