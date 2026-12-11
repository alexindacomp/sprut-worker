"""The trainer's guard, event writer, error classification and host readings, in-process."""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path
from typing import Any

import pytest

from sprut_worker.memory import is_out_of_memory
from sprut_worker.trainer.child import EventWriter, OpGuard
from sprut_worker.trainer.collective import TrainerFailure, check_listeners, classify
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.host import interface_counters, listening_sockets, rss_bytes
from sprut_worker.trainer.protocol import (
    EXIT_FAILED,
    PROGRESS_INTERVAL_S,
    Event,
    EventKind,
    failed,
    joined,
    parse_events,
)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Exits:
    def __init__(self) -> None:
        self.codes: list[int] = []

    def __call__(self, code: int) -> None:
        self.codes.append(code)


def _events(read: int, write: int) -> list[Event]:
    os.close(write)
    with os.fdopen(read, "rb") as out:
        return parse_events(out.read().splitlines(keepends=True))


def test_the_guard_fails_a_collective_after_its_limit_and_ends_the_process() -> None:
    read, write = os.pipe()
    clock, exits = Clock(), Exits()
    guard = OpGuard(EventWriter(write), 2000, clock=clock, exit_process=exits)

    guard.begin(41)
    clock.now += 2.9
    assert not guard.check()
    clock.now += 0.2  # collective_ms + OP_GUARD_SLACK_MS passed
    assert guard.check()

    assert exits.codes == [EXIT_FAILED]
    (event,) = _events(read, write)
    assert (event.kind, event.reason_code, event.seq) == (
        EventKind.FAILED,
        ReasonCode.COLLECTIVE_TIMEOUT,
        41,
    )


def test_the_guard_times_a_phase_with_its_own_reason() -> None:
    read, write = os.pipe()
    clock, exits = Clock(), Exits()
    guard = OpGuard(EventWriter(write), 60000, clock=clock, exit_process=exits)

    guard.phase(0, 1000, ReasonCode.RENDEZVOUS_TIMEOUT)
    clock.now += 2.0
    guard.check()

    (event,) = _events(read, write)
    assert (event.reason_code, event.seq) == (ReasonCode.RENDEZVOUS_TIMEOUT, 0)


def test_a_completed_collective_clears_the_deadline_and_reports_progress_throttled() -> None:
    read, write = os.pipe()
    clock, exits = Clock(), Exits()
    guard = OpGuard(EventWriter(write), 1000, clock=clock, exit_process=exits)

    for seq in range(1, 6):
        guard.begin(seq)
        clock.now += PROGRESS_INTERVAL_S / 2
        guard.done(seq)
    clock.now += 100
    assert not guard.check()

    assert exits.codes == []
    events = _events(read, write)
    assert [(e.kind, e.seq) for e in events] == [(EventKind.PROGRESS, 2), (EventKind.PROGRESS, 4)]
    assert guard.last_seq == 5


def test_only_one_final_event_is_written() -> None:
    read, write = os.pipe()
    writer = EventWriter(write)

    writer.write(joined())
    assert writer.write_final(failed(ReasonCode.TRAINER_FAILED, 3))
    assert not writer.write_final(failed(ReasonCode.COLLECTIVE_TIMEOUT, 4))
    writer.write(joined())

    assert [e.kind for e in _events(read, write)] == [EventKind.JOINED, EventKind.FAILED]


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        # The texts torch 2.14 / Gloo produce (checked in a two-process run).
        pytest.param(
            RuntimeError(
                "[gloo/transport/tcp/pair.cc:561] Connection closed by peer [127.0.0.1]:29590."
            ),
            ReasonCode.PEER_UNREACHABLE,
            id="peer-closed",
        ),
        pytest.param(
            RuntimeError("[../unbound_buffer.cc:78] Timed out waiting 3000ms for recv operation"),
            ReasonCode.COLLECTIVE_TIMEOUT,
            id="gloo-timeout",
        ),
        pytest.param(RuntimeError("Connection reset by peer"), ReasonCode.PEER_UNREACHABLE),
        pytest.param(MemoryError(), ReasonCode.MEMORY_BUDGET, id="memory-error"),
        pytest.param(
            RuntimeError(
                "[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: can't allocate memory"
            ),
            ReasonCode.MEMORY_BUDGET,
            id="torch-allocator",
        ),
        pytest.param(ValueError("other"), ReasonCode.TRAINER_FAILED, id="other"),
    ],
)
def test_collective_errors_map_to_their_reason(exc: BaseException, reason: ReasonCode) -> None:
    assert classify(exc) == reason


def test_out_of_memory_covers_python_and_torch_allocators() -> None:
    class OutOfMemoryError(RuntimeError):
        pass

    assert is_out_of_memory(MemoryError())
    assert is_out_of_memory(OutOfMemoryError("CUDA"))
    assert is_out_of_memory(RuntimeError("DefaultCPUAllocator: can't allocate memory: 4096 bytes"))
    assert not is_out_of_memory(RuntimeError("shape mismatch"))
    assert not is_out_of_memory(ValueError("out of memory"))


def test_interface_counters_read_the_kernel_statistics(tmp_path: Path) -> None:
    statistics = tmp_path / "eth0" / "statistics"
    statistics.mkdir(parents=True)
    (statistics / "tx_bytes").write_text("123\n", encoding="ascii")
    (statistics / "rx_bytes").write_text("456\n", encoding="ascii")

    assert interface_counters("eth0", tmp_path) == (123, 456)
    assert interface_counters("eth1", tmp_path) is None
    assert interface_counters("../eth0", tmp_path) is None
    assert interface_counters("lo") is not None


def test_rss_is_read_from_proc() -> None:
    assert rss_bytes() > 0
    assert rss_bytes(Path("/nonexistent/statm")) == 0


def _fake_proc(tmp_path: Path, tcp: str, tcp6: str | None = None) -> Path:
    proc = tmp_path / "proc"
    fd = proc / "self" / "fd"
    fd.mkdir(parents=True)
    (fd / "3").symlink_to("socket:[1001]")
    (fd / "4").symlink_to("socket:[1002]")
    (fd / "5").symlink_to("/dev/null")
    net = proc / "self" / "net"
    net.mkdir()
    header = (
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  "
        "timeout inode\n"
    )
    (net / "tcp").write_text(header + tcp, encoding="ascii")
    if tcp6 is not None:
        (net / "tcp6").write_text(header + tcp6, encoding="ascii")
    return proc


def test_listening_sockets_are_the_own_listen_rows_of_proc_net(tmp_path: Path) -> None:
    proc = _fake_proc(
        tmp_path,
        # 127.0.0.1:29500 LISTEN (own), 0.0.0.0:22 LISTEN (another process), an established one.
        "   0: 0100007F:733C 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000 0 1001\n"
        "   1: 00000000:0016 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0 0 9999\n"
        "   2: 0100007F:9C40 0100007F:733C 01 00000000:00000000 00:00000000 00000000  1000 0 "
        "1002\n",
        # ::ffff:127.0.0.1:40000 LISTEN (own).
        "   0: 0000000000000000FFFF00000100007F:9C40 00000000000000000000000000000000:0000 0A "
        "00000000:00000000 00:00000000 00000000  1000 0 1002\n",
    )

    found = listening_sockets(proc)

    assert found == [
        (ipaddress.ip_address("127.0.0.1"), 29500),
        (ipaddress.ip_address("::ffff:127.0.0.1"), 40000),
    ]
    assert listening_sockets(tmp_path / "missing") is None


@pytest.mark.parametrize(
    ("sockets", "passes"),
    [
        pytest.param([("127.0.0.1", 29500), ("::ffff:127.0.0.1", 40000)], True, id="planned"),
        pytest.param([("0.0.0.0", 40000)], False, id="wildcard"),  # noqa: S104
        pytest.param([("127.0.0.2", 40000)], False, id="another-address"),
        pytest.param(None, False, id="unreadable"),
    ],
)
def test_the_trainer_listens_only_on_its_planned_binds(
    sockets: list[tuple[str, int]] | None, passes: bool
) -> None:
    def listening() -> list[tuple[Any, int]] | None:
        if sockets is None:
            return None
        return [(ipaddress.ip_address(ip), port) for ip, port in sockets]

    if passes:
        check_listeners({"127.0.0.1"}, listening)
        return
    with pytest.raises(TrainerFailure) as error:
        check_listeners({"127.0.0.1"}, listening)
    assert error.value.reason_code == ReasonCode.TRAINER_FAILED
