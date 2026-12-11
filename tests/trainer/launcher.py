"""Static launcher fixture: N trainer processes of one attempt on 127.0.0.1, no coordinator/agent.

Every rank runs ``python -m sprut_worker.trainer run`` in its own session
(process group) with a fixed rank and world size and the same plan, as the
agent will (09-STAGE-2-COLLECTIVES: "T20-T22 via a static launcher fixture
inside the accepted image"). Rank 0's TCPStore listens on an ephemeral
loopback port; Gloo uses the loopback interface. Every run is bounded:
after ``timeout_s`` every process group is killed and the test fails.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import signal
import socket
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import pytest

from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.agent.profiling import library_path
from sprut_worker.trainer.protocol import (
    AGENT_PID_ENV,
    TEST_FAULTS_ENV,
    Event,
    EventKind,
    Fault,
    TrainerSpec,
    parse_events,
    trainer_argv,
)
from sprut_worker.trainer.schema import TensorSpec, tensor_schema_hash

LOOPBACK: Final = "127.0.0.1"
LOOPBACK_INTERFACE: Final = "lo"
# The T21 fixture: the 784-128-10 MLP, 101 770 float32 elements.
MLP: Final = (
    TensorSpec("fc1.weight", "float32", (128, 784)),
    TensorSpec("fc1.bias", "float32", (128,)),
    TensorSpec("fc2.weight", "float32", (10, 128)),
    TensorSpec("fc2.bias", "float32", (10,)),
)
DEFAULT_SMOKE: Final = {
    "buffer_elements": [1, 128, 101770, 1000000],
    "warmup_iterations": 10,
    "measured_iterations": 100,
    "sequence_check_ops": 1000,
    "sequence_check_elements": 128,
}
TEST_TIMEOUTS: Final = {
    "store_connect_ms": 20000,
    "process_group_init_ms": 20000,
    "collective_ms": 20000,
    "watchdog_kill_ms": 5000,
}


# Ports for rank 0's TCPStore below the kernel's ephemeral range (#8 QR-5): a port the
# kernel hands out for bind(0) or an outgoing connection can be taken between our probe
# and the trainer's bind; one below the range is never handed out. 29500 (the plans'
# default tcpstore port) is left out.
FIXED_PORTS: Final = range(20000, 29000)
_next_port = itertools.count(os.getpid() % len(FIXED_PORTS))


def _ephemeral_range() -> tuple[int, int]:
    try:
        text = Path("/proc/sys/net/ipv4/ip_local_port_range").read_text(encoding="ascii")
        low, high = (int(part) for part in text.split())
    except (OSError, ValueError):
        return 32768, 60999  # the Linux default
    return low, high


def _bindable(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((LOOPBACK, port))
        except OSError:
            return False
    return True


def free_port() -> int:
    """A loopback port nobody listens on, outside the ephemeral range when possible.

    Tries up to 100 ports of FIXED_PORTS (from a per-process offset, so parallel test
    processes start apart); falls back to a kernel-chosen port.
    """
    low, high = _ephemeral_range()
    for _ in range(100):
        port = FIXED_PORTS[next(_next_port) % len(FIXED_PORTS)]
        if not low <= port <= high and _bindable(port):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((LOOPBACK, 0))
        fallback: int = probe.getsockname()[1]
    return fallback


def node_id(index: int) -> str:
    return f"{index + 1:08x}-0000-4000-8000-000000000000"


def plan_json(
    world_size: int,
    port: int,
    tensors: Sequence[TensorSpec] = MLP,
    smoke: dict[str, Any] | None = None,
    timeouts: dict[str, int] | None = None,
    attempt_id: str = "a1000000-0000-4000-8000-000000000001",
) -> dict[str, Any]:
    """An AttemptPlan JSON form for ``world_size`` local ranks (ranks assigned in reverse
    node order: nothing may assume that rank equals the member index)."""
    return {
        "kind": "attempt_plan",
        "schema_version": 1,
        "run_id": "a0000000-0000-4000-8000-000000000001",
        "attempt_id": attempt_id,
        "attempt_number": 1,
        "plan_version": 1,
        "workload": "collective_smoke",
        "world_size": world_size,
        "members": [
            {
                "node_id": node_id(i),
                "rank": world_size - 1 - i,
                "network_plan_hash": f"{i:064x}",
                "selected_device": "cpu",
            }
            for i in range(world_size)
        ],
        "rendezvous_ip": LOOPBACK,
        "rendezvous_port": port,
        "tensor_schema": {"tensors": [t.to_json() for t in tensors]},
        "tensor_schema_hash": tensor_schema_hash(tensors),
        "timeouts": dict(TEST_TIMEOUTS if timeouts is None else timeouts),
        "smoke": dict(DEFAULT_SMOKE if smoke is None else smoke),
        "preflight_round_id": "c0000000-0000-4000-8000-000000000001",
    }


def specs(plan: dict[str, Any]) -> list[TrainerSpec]:
    digest = object_hash(plan, "attempt_plan")
    return [
        TrainerSpec(plan, digest, rank, LOOPBACK if rank == 0 else "", LOOPBACK_INTERFACE, LOOPBACK)
        for rank in range(plan["world_size"])
    ]


def with_fault(spec: TrainerSpec, fault: Fault) -> TrainerSpec:
    return replace(spec, fault=fault)


@dataclass
class RankRun:
    rank: int
    returncode: int
    events: list[Event]
    stderr: str

    @property
    def final(self) -> Event:
        assert self.events, f"rank {self.rank}: no events; stderr: {self.stderr[-2000:]}"
        last = self.events[-1]
        assert last.kind in (EventKind.COMPLETED, EventKind.FAILED), (
            f"rank {self.rank}: no final event; stderr: {self.stderr[-2000:]}"
        )
        return last

    def kinds(self) -> list[EventKind]:
        return [e.kind for e in self.events]


def _environment(rank: int, world_size: int) -> dict[str, str]:
    env = {name: os.environ[name] for name in ("PATH", "TMPDIR") if name in os.environ}
    env.update(
        {
            "PYTHONPATH": str(library_path()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "LANG": "C.UTF-8",
            "OMP_NUM_THREADS": "1",
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            # This process is the trainers' parent here (the agent's role).
            AGENT_PID_ENV: str(os.getpid()),
            # The fixture's faults (T25, status faults) are admitted only with this switch.
            TEST_FAULTS_ENV: "1",
        }
    )
    return env


def launch(trainers: Sequence[TrainerSpec], timeout_s: float) -> list[RankRun]:
    """Runs every spec as its own trainer process; all of them end within ``timeout_s``."""
    processes: list[subprocess.Popen[bytes]] = []
    try:
        for spec in trainers:
            world_size = int(spec.plan["world_size"])
            # A fixed argument list: the interpreter running the tests and the module.
            process = subprocess.Popen(  # noqa: S603
                trainer_argv(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_environment(spec.rank, world_size),
                start_new_session=True,
            )
            processes.append(process)
        with ThreadPoolExecutor(max_workers=len(processes)) as pool:
            futures = [
                pool.submit(p.communicate, s.to_bytes(), timeout_s)
                for p, s in zip(processes, trainers, strict=True)
            ]
            outputs = []
            for future in futures:
                try:
                    outputs.append(future.result())
                except subprocess.TimeoutExpired:
                    _kill(processes)
                    pytest.fail(f"trainers did not end within {timeout_s} s")
    finally:
        _kill(processes)
    return [
        RankRun(
            spec.rank,
            process.returncode,
            parse_events(out.splitlines(keepends=True)),
            err.decode("utf-8", "replace"),
        )
        for spec, process, (out, err) in zip(trainers, processes, outputs, strict=True)
    ]


def _kill(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
