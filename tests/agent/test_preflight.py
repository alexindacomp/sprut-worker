"""The agent preflight checks (docs/node-registry.md 5) on fake system ports."""

from __future__ import annotations

import asyncio
import ipaddress
from pathlib import Path

import pytest

from sprut.v1 import registry_pb2
from sprut_worker.agent.agent import CheckResult
from sprut_worker.agent.contract import AgentCheck
from sprut_worker.agent.preflight import (
    AgentPreflight,
    IpAddress,
    MemoryState,
    SocketRoutes,
    SystemMemory,
    device_check,
    gloo_check,
    memory_check,
    peer_route_check,
)
from sprut_worker.benchmark.protocol import DeviceKind, GlooCheck, ProbedDevice, ProbeResult
from tests.agent.profiles import GIB, capabilities, cpu, cuda

AUTO = registry_pb2.DEVICE_POLICY_AUTO
CPU_POLICY = registry_pb2.DEVICE_POLICY_CPU
CUDA_POLICY = registry_pb2.DEVICE_POLICY_CUDA
NO_GLOO = GlooCheck(evaluated=False, passed=False, detail="torch is not installed; not evaluated")
PLENTY = MemoryState(limit_bytes=16 * GIB, available_bytes=12 * GIB)
NETWORK = ipaddress.ip_network("10.8.0.0/24")


def _probe(*devices: ProbedDevice, gloo: GlooCheck = NO_GLOO) -> ProbeResult:
    return ProbeResult(devices=devices, gloo=gloo)


class FakeRoutes:
    def __init__(self, source: str | None) -> None:
        self.source = None if source is None else ipaddress.ip_address(source)
        self.asked: list[IpAddress] = []

    def source_address(self, destination: IpAddress) -> IpAddress | None:
        self.asked.append(destination)
        return self.source


class FakeMemory:
    def __init__(self, state: MemoryState) -> None:
        self.state = state

    def read(self) -> MemoryState:
        return self.state


# --- cpu_gloo ---------------------------------------------------------------------------


def test_gloo_not_evaluated_never_passes() -> None:
    result = gloo_check(_probe())

    assert result == CheckResult(False, NO_GLOO.detail)


def test_gloo_evaluated_and_working_passes() -> None:
    assert gloo_check(_probe(gloo=GlooCheck(evaluated=True, passed=True))).passed
    assert not gloo_check(_probe(gloo=GlooCheck(evaluated=True, passed=False))).passed


# --- memory -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node", "memory", "passed"),
    [
        pytest.param(capabilities(ram_bytes=4 * GIB), PLENTY, True, id="fits"),
        pytest.param(capabilities(ram_bytes=0), PLENTY, False, id="no-budget"),
        pytest.param(capabilities(ram_bytes=20 * GIB), PLENTY, False, id="above-limit"),
        pytest.param(capabilities(ram_bytes=14 * GIB), PLENTY, False, id="not-available"),
        pytest.param(
            capabilities(AUTO, [cpu(), cuda(memory_bytes=GIB)], vram_bytes=4 * GIB),
            PLENTY,
            True,
            id="auto-vram-never-rejects-a-fit-cpu",
        ),
        pytest.param(
            capabilities(CUDA_POLICY, [cpu(), cuda(memory_bytes=8 * GIB)], vram_bytes=4 * GIB),
            PLENTY,
            True,
            id="cuda-vram-fits",
        ),
        pytest.param(
            capabilities(CUDA_POLICY, [cpu(), cuda(memory_bytes=GIB)], vram_bytes=4 * GIB),
            PLENTY,
            False,
            id="cuda-vram-above-device",
        ),
        pytest.param(
            capabilities(CUDA_POLICY, [cpu(), cuda()], vram_bytes=0),
            PLENTY,
            False,
            id="cuda-without-vram-budget",
        ),
    ],
)
def test_memory_check(
    node: registry_pb2.NodeCapabilities, memory: MemoryState, passed: bool
) -> None:
    assert memory_check(node, memory).passed == passed


def test_system_memory_reads_cgroup_v2(tmp_path: Path) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    proc.mkdir()
    cgroup.mkdir()
    (proc / "meminfo").write_text(
        "MemTotal:       16384000 kB\nMemFree:  1 kB\nMemAvailable:    8192000 kB\n"
    )
    (cgroup / "memory.max").write_text("4294967296\n")
    (cgroup / "memory.current").write_text("1073741824\n")

    state = SystemMemory(proc, cgroup).read()

    assert state == MemoryState(limit_bytes=4 * GIB, available_bytes=3 * GIB)


def test_system_memory_reads_cgroup_v1_and_unlimited_cgroups(tmp_path: Path) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    (cgroup / "memory").mkdir(parents=True)
    proc.mkdir()
    (proc / "meminfo").write_text("MemTotal: 4096 kB\nMemAvailable: 2048 kB\n")
    (cgroup / "memory.max").write_text("max\n")
    (cgroup / "memory" / "memory.limit_in_bytes").write_text("3145728\n")
    (cgroup / "memory" / "memory.usage_in_bytes").write_text("2097152\n")

    state = SystemMemory(proc, cgroup).read()

    assert state == MemoryState(limit_bytes=3 * 1024 * 1024, available_bytes=1024 * 1024)


def test_system_memory_without_files_has_no_memory(tmp_path: Path) -> None:
    assert SystemMemory(tmp_path, tmp_path).read() == MemoryState(0, 0)


# --- device -----------------------------------------------------------------------------


def test_cpu_policy_needs_a_usable_cpu_within_the_cores() -> None:
    assert device_check(capabilities(CPU_POLICY, cpu_threads=4), _probe(), cores=4).passed
    assert not device_check(capabilities(CPU_POLICY, cpu_threads=8), _probe(), cores=4).passed
    assert not device_check(capabilities(CPU_POLICY, cpu_threads=0), _probe(), cores=4).passed
    unusable = capabilities(CPU_POLICY, [cpu(available=False)])
    assert not device_check(unusable, _probe(), cores=4).passed


def test_t16_auto_without_usable_cuda_passes_on_the_cpu_and_says_why() -> None:
    node = capabilities(AUTO, [cpu(), cuda(available=False)])

    result = device_check(node, _probe(), cores=8)

    assert result == CheckResult(True, "measure cpu; cuda excluded: CUDA_UNAVAILABLE")


def test_auto_with_usable_cuda_measures_both() -> None:
    result = device_check(capabilities(AUTO, [cpu(), cuda()]), _probe(), cores=8)

    assert result == CheckResult(True, "measure cpu, cuda")


def test_t18_cuda_policy_without_usable_cuda_fails() -> None:
    node = capabilities(CUDA_POLICY, [cpu(), cuda(available=False)], vram_bytes=GIB)

    result = device_check(node, _probe(), cores=8)

    assert not result.passed
    assert "CUDA_UNAVAILABLE" in result.detail
    assert not device_check(capabilities(CUDA_POLICY), _probe(), cores=8).passed


def test_cuda_policy_needs_the_vram_budget_free() -> None:
    node = capabilities(CUDA_POLICY, [cpu(), cuda()], vram_bytes=4 * GIB)
    free = ProbedDevice(DeviceKind.CUDA, "cuda:0", available=True, free_memory_bytes=6 * GIB)
    busy = ProbedDevice(DeviceKind.CUDA, "cuda:0", available=True, free_memory_bytes=GIB)

    assert device_check(node, _probe(free), cores=8) == CheckResult(True, "cuda:0 verified")
    assert not device_check(node, _probe(busy), cores=8).passed


def test_no_device_policy_fails() -> None:
    node = capabilities(registry_pb2.DEVICE_POLICY_UNSPECIFIED)

    assert not device_check(node, _probe(), cores=8).passed


# --- peer_route -------------------------------------------------------------------------


def test_peer_route_needs_a_configured_network() -> None:
    assert peer_route_check(None, FakeRoutes("10.8.0.7")) == CheckResult(
        False, "no peer network is configured"
    )


@pytest.mark.parametrize(
    ("source", "passed"),
    [
        pytest.param("10.8.0.7", True, id="interface-in-the-network"),
        pytest.param("192.168.1.5", False, id="routed-elsewhere"),
        pytest.param("127.0.0.1", False, id="loopback"),
        pytest.param(None, False, id="no-route"),
    ],
)
def test_peer_route(source: str | None, passed: bool) -> None:
    routes = FakeRoutes(source)

    assert peer_route_check(NETWORK, routes).passed == passed
    assert routes.asked == [ipaddress.ip_address("10.8.0.1")]


def test_socket_routes_on_loopback() -> None:
    source = SocketRoutes().source_address(ipaddress.ip_address("127.0.0.1"))

    assert source == ipaddress.ip_address("127.0.0.1")
    assert not peer_route_check(ipaddress.ip_network("127.0.0.0/8"), SocketRoutes()).passed


# --- all checks -------------------------------------------------------------------------


def test_agent_preflight_evaluates_every_agent_check() -> None:
    preflight = AgentPreflight(
        _probe(gloo=GlooCheck(evaluated=True, passed=True)),
        NETWORK,
        memory=FakeMemory(PLENTY),
        routes=FakeRoutes("10.8.0.7"),
        cores=8,
    )

    results = asyncio.run(preflight.evaluate(capabilities(AUTO)))

    assert list(results) == list(AgentCheck)
    assert all(r.passed for r in results.values())


def test_agent_preflight_in_s1_image_fails_cpu_gloo_only() -> None:
    preflight = AgentPreflight(
        _probe(), NETWORK, memory=FakeMemory(PLENTY), routes=FakeRoutes("10.8.0.7"), cores=8
    )

    results = asyncio.run(preflight.evaluate(capabilities(AUTO)))

    assert {check for check, r in results.items() if not r.passed} == {AgentCheck.CPU_GLOO}
