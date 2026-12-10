"""The agent preflight checks (node-registry.json preflight_checks; docs/node-registry.md 5).

- ``cpu_gloo``: the probe's single-process Gloo group with an all_reduce.
  Without torch in the worker it cannot be evaluated and fails (never a
  pass that was not evaluated).
- ``memory``: the RAM budget is assigned, not above the worker's memory
  limit (cgroup or the machine) and available now; for an explicit ``cuda``
  policy the VRAM budget also fits the assigned CUDA device. Under ``auto``
  VRAM never fails the node: a CUDA device that is too small is excluded per
  task (section 9) and the CPU stays a candidate.
- ``device``: section 9 without a task: explicit ``cuda`` needs a verified
  CUDA device (the assigned one, when the budget names one) with the VRAM
  budget free at probe time; ``auto`` and ``cpu`` need a usable CPU with the
  CPU thread budget within the cores the worker may use. The detail
  explains the ``auto`` choice (which devices are excluded and why).
- ``peer_route``: a route to the configured peer network leaves through an
  interface with an address in that network (not loopback); without a
  configured network the check fails.

System access (memory files, routing, the usable cores) is behind small
ports so tests run on fakes.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sprut.v1 import registry_pb2
from sprut_worker.agent.agent import CheckResult
from sprut_worker.agent.contract import (
    MAX_PREFLIGHT_DETAIL_BYTES,
    MAX_PREFLIGHT_DETAIL_CODE_POINTS,
    TEXT_PATTERN,
    AgentCheck,
)
from sprut_worker.agent.devices import (
    CudaState,
    assigned_cuda_id,
    cpu_device,
    cuda_state,
    select_devices,
)
from sprut_worker.benchmark.protocol import DeviceKind, ProbeResult

IpNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_LOG = logging.getLogger("sprut_worker.agent")
# Any port: a UDP connect sends nothing, it only selects the route.
_DISCARD_PORT = 9


def _detail(text: str) -> str:
    """A PreflightCheck.detail within its bounds."""
    clean = text if TEXT_PATTERN.fullmatch(text) else "detail withheld"
    clean = clean[:MAX_PREFLIGHT_DETAIL_CODE_POINTS]
    return clean.encode("utf-8")[:MAX_PREFLIGHT_DETAIL_BYTES].decode("utf-8", "ignore")


# --- ports --------------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryState:
    # The most the worker may use: the cgroup limit, or the machine's RAM without one.
    limit_bytes: int
    # What is free for it now.
    available_bytes: int


class MemoryProbe(Protocol):
    def read(self) -> MemoryState: ...


class RouteProbe(Protocol):
    def source_address(self, destination: IpAddress) -> IpAddress | None:
        """The local address the kernel would send to ``destination`` from; None: no route."""


class SystemMemory:
    """MemoryProbe on /proc/meminfo and the cgroup (v2, or v1) of the worker."""

    def __init__(self, proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> None:
        self._proc = proc
        self._cgroup = cgroup

    @staticmethod
    def _number(path: Path) -> int | None:
        try:
            text = path.read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            return None
        return int(text) if text.isdigit() else None

    def _meminfo(self) -> dict[str, int]:
        values: dict[str, int] = {}
        try:
            lines = (self._proc / "meminfo").read_text(encoding="ascii").splitlines()
        except (OSError, UnicodeDecodeError):
            return values
        for line in lines:
            name, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[name] = int(parts[0]) * (1024 if parts[1:] == ["kB"] else 1)
        return values

    def read(self) -> MemoryState:
        meminfo = self._meminfo()
        limit = meminfo.get("MemTotal", 0)
        available = meminfo.get("MemAvailable", 0)
        for limit_file, usage_file in (
            ("memory.max", "memory.current"),
            ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
        ):
            cgroup_limit = self._number(self._cgroup / limit_file)
            if cgroup_limit is None:
                continue
            limit = min(limit, cgroup_limit) if limit else cgroup_limit
            usage = self._number(self._cgroup / usage_file) or 0
            available = min(available, max(0, cgroup_limit - usage))
            break
        return MemoryState(limit_bytes=limit, available_bytes=available)


class SocketRoutes:
    """RouteProbe by a UDP socket ``connect`` (selects a route, sends no packet)."""

    def source_address(self, destination: IpAddress) -> IpAddress | None:
        family = socket.AF_INET6 if destination.version == 6 else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.connect((str(destination), _DISCARD_PORT))
                address = probe.getsockname()[0]
        except OSError:
            return None
        try:
            return ipaddress.ip_address(address)
        except ValueError:
            return None


def usable_cores() -> int:
    return len(os.sched_getaffinity(0))


# --- checks -------------------------------------------------------------------------------


def gloo_check(probe: ProbeResult) -> CheckResult:
    passed = probe.gloo.evaluated and probe.gloo.passed
    return CheckResult(passed, _detail(probe.gloo.detail))


def memory_check(capabilities: registry_pb2.NodeCapabilities, memory: MemoryState) -> CheckResult:
    budget = capabilities.budget
    if budget.ram_bytes == 0:
        return CheckResult(False, "no RAM budget is assigned")
    if budget.ram_bytes > memory.limit_bytes:
        return CheckResult(False, "the RAM budget is above the memory limit of the worker")
    if budget.ram_bytes > memory.available_bytes:
        return CheckResult(False, "the RAM budget is not available in the worker")
    if capabilities.device_policy == registry_pb2.DEVICE_POLICY_CUDA:
        device = _verified_cuda(capabilities)
        if budget.vram_bytes == 0:
            return CheckResult(False, "no VRAM budget is assigned")
        if device is not None and budget.vram_bytes > device.memory_bytes:
            return CheckResult(False, "the VRAM budget is above the memory of the CUDA device")
    return CheckResult(True)


def _verified_cuda(capabilities: registry_pb2.NodeCapabilities) -> registry_pb2.Device | None:
    state, _, device = cuda_state(capabilities.devices, assigned_cuda_id(capabilities.budget))
    return device if state == CudaState.USABLE else None


def _free_vram(probe: ProbeResult, device_id: str) -> int:
    return next(
        (
            d.free_memory_bytes
            for d in probe.devices
            if d.device_type == DeviceKind.CUDA and d.device_id == device_id
        ),
        0,
    )


def device_check(
    capabilities: registry_pb2.NodeCapabilities, probe: ProbeResult, cores: int
) -> CheckResult:
    policy = capabilities.device_policy
    budget = capabilities.budget
    if policy == registry_pb2.DEVICE_POLICY_CUDA:
        state, reason, device = cuda_state(capabilities.devices, assigned_cuda_id(budget))
        if device is None:
            return CheckResult(False, f"no usable CUDA device ({reason or 'none present'})")
        if _free_vram(probe, device.device_id) < budget.vram_bytes:
            return CheckResult(False, f"{device.device_id} is busy: the VRAM budget is not free")
        return CheckResult(True, f"{device.device_id} verified")
    if policy not in (registry_pb2.DEVICE_POLICY_AUTO, registry_pb2.DEVICE_POLICY_CPU):
        return CheckResult(False, "no device policy is set")
    cpu = cpu_device(capabilities.devices)
    if cpu is None or not cpu.available:
        return CheckResult(False, "the CPU failed its training step")
    if not 1 <= budget.cpu_threads <= cores:
        return CheckResult(False, f"the CPU thread budget is not within the {cores} usable cores")
    state, reason, _ = cuda_state(capabilities.devices, assigned_cuda_id(budget))
    # Without a task: the CPU fits by the checks above, a usable CUDA is a candidate.
    selection = select_devices(policy, state, reason, True, True)
    return CheckResult(True, _detail(selection.explain()))


def peer_route_check(network: IpNetwork | None, routes: RouteProbe) -> CheckResult:
    if network is None:
        return CheckResult(False, "no peer network is configured")
    target = network.network_address + 1 if network.num_addresses > 2 else network.network_address
    source = routes.source_address(target)
    if source is None:
        return CheckResult(False, "no route to the peer network")
    if source.is_loopback or source not in network:
        return CheckResult(False, "no interface with an address in the peer network")
    return CheckResult(True, "route and interface found")


class AgentPreflight:
    """PreflightEvaluator: every agent check, evaluated each time a registration starts."""

    def __init__(
        self,
        probe: ProbeResult,
        peer_network: IpNetwork | None,
        *,
        memory: MemoryProbe | None = None,
        routes: RouteProbe | None = None,
        cores: int | None = None,
    ) -> None:
        self._probe = probe
        self._network = peer_network
        self._memory = memory or SystemMemory()
        self._routes = routes or SocketRoutes()
        self._cores = cores

    async def evaluate(
        self, capabilities: registry_pb2.NodeCapabilities
    ) -> Mapping[AgentCheck, CheckResult]:
        results = {
            AgentCheck.CPU_GLOO: gloo_check(self._probe),
            AgentCheck.MEMORY: memory_check(capabilities, self._memory.read()),
            AgentCheck.DEVICE: device_check(
                capabilities, self._probe, usable_cores() if self._cores is None else self._cores
            ),
            AgentCheck.PEER_ROUTE: peer_route_check(self._network, self._routes),
        }
        _LOG.info(
            "preflight evaluated",
            extra={
                "fields": {
                    check.value: {"passed": r.passed, "detail": r.detail}
                    for check, r in results.items()
                }
            },
        )
        return results
