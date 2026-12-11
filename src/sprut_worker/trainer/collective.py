"""TCPStore, first-message exchange and the CPU Gloo process group (docs/collectives.md 3, 5.3).

- Rank 0 hosts the TCPStore on a socket it binds itself to the exact
  ``tcpstore`` bind address and hands to torch as ``master_listen_fd``
  (without it the TCPStore server listens on every interface). The other
  ranks connect to the plan's rendezvous within store_connect_ms.
- All keys of the attempt live under the PrefixStore ``sprut/{attempt_id}``;
  torch joins prefix and key with "/", so the first message of rank r is
  ``sprut/{attempt_id}/hello/{rank}``. The process group uses the same prefix,
  so a retry never meets an old attempt's keys.
- Gloo binds the address of GLOO_SOCKET_IFNAME (set by the caller), not an
  exact address; check_listeners verifies after the init that every socket
  the trainer listens on is bound to the plan's address (#8 SEC-2).
"""

from __future__ import annotations

import contextlib
import datetime
import socket
import time
from collections.abc import Callable, Collection
from typing import Any, Final

import torch
import torch.distributed as dist

# The store classes from their typed home (torch.distributed re-exports them
# without an explicit export, which mypy --strict does not accept).
from torch._C._distributed_c10d import Store, TCPStore

from sprut_worker.addresses import IpAddress, ip_text, unmapped
from sprut_worker.agent.canonical_json import canonicalize
from sprut_worker.benchmark.protocol import ProtocolError, loads
from sprut_worker.memory import is_out_of_memory
from sprut_worker.trainer import contract as c
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.host import listening_sockets
from sprut_worker.trainer.protocol import MAX_HELLO_BYTES

HELLO_DONE_KEY: Final = "hello_done"
POLL_S: Final = 0.05

# Gloo and the TCPStore report failures only as RuntimeError text.
_TIMEOUT_MARKERS: Final = ("timed out", "timeout")
_PEER_MARKERS: Final = (
    "connection closed by peer",
    "connection reset",
    "broken pipe",
    "connection refused",
    "no route to host",
    "network is unreachable",
)


class TrainerFailure(Exception):
    """The attempt fails on this rank with ``reason_code`` at ``seq`` (0: before any collective)."""

    def __init__(self, reason_code: ReasonCode, seq: int, detail: str = "") -> None:
        super().__init__(f"{reason_code} at {seq}: {detail}")
        self.reason_code = reason_code
        self.seq = seq
        self.detail = detail


def classify(exc: BaseException) -> ReasonCode:
    """The reason code of a failed collective (failures table of docs/collectives.md 7.1)."""
    if is_out_of_memory(exc):
        return ReasonCode.MEMORY_BUDGET
    text = str(exc).lower()
    if any(m in text for m in _PEER_MARKERS):
        return ReasonCode.PEER_UNREACHABLE
    if any(m in text for m in _TIMEOUT_MARKERS):
        return ReasonCode.COLLECTIVE_TIMEOUT
    return ReasonCode.TRAINER_FAILED


def _ms(value: float) -> datetime.timedelta:
    return datetime.timedelta(milliseconds=max(1.0, value))


def store_prefix(attempt_id: str) -> str:
    return c.STORE_PREFIX.format(attempt_id=attempt_id).rstrip("/")


def hello_key(rank: int) -> str:
    return c.HELLO_KEY.format(rank=rank)


def open_store(rank: int, rendezvous_ip: str, port: int, bind_ip: str, timeout_ms: int) -> TCPStore:
    """Rank 0: the TCPStore server bound exactly to (bind_ip, port); others: a client of it."""
    timeout = _ms(timeout_ms)
    if rank != 0:
        try:
            return TCPStore(rendezvous_ip, port, None, False, timeout)
        except RuntimeError as exc:
            raise TrainerFailure(ReasonCode.RENDEZVOUS_TIMEOUT, 0, f"tcpstore: {exc}") from None
    family = socket.AF_INET6 if ":" in bind_ip else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_ip, port))
    except OSError as exc:
        sock.close()
        raise TrainerFailure(
            ReasonCode.TRAINER_FAILED, 0, f"tcpstore bind {bind_ip}:{port}: {exc.strerror}"
        ) from None
    # torch owns the descriptor from here on (it listens on it and closes it).
    fd = sock.detach()
    try:
        return TCPStore(
            bind_ip,
            port,
            None,
            True,
            timeout,
            wait_for_workers=False,
            master_listen_fd=fd,
        )
    except RuntimeError as exc:
        raise TrainerFailure(ReasonCode.TRAINER_FAILED, 0, f"tcpstore server: {exc}") from None


def _parse_hello(raw: bytes) -> dict[str, Any]:
    """A first message as read; a malformed one compares unequal in every field.

    The spec parser's ``loads`` (size first, then UTF-8 JSON object without
    NaN or duplicate members; RecursionError included) decides what is
    malformed. The TCPStore returns the whole value before the size check.
    """
    try:
        value = loads(raw, MAX_HELLO_BYTES, "first message")
    except ProtocolError:
        return {"malformed": "true"}
    if not all(isinstance(v, str) for v in value.values()):
        return {"malformed": "true"}
    return value


def exchange_hellos(
    store: Store,
    rank: int,
    world_size: int,
    hello: dict[str, str],
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
) -> list[dict[str, Any] | None]:
    """Writes this rank's first message and reads every rank's until ``deadline``.

    Returns hellos[r] (None: not there by the deadline). Then counts this rank
    as done reading under ``hello_done``.
    """
    store.set(hello_key(rank), canonicalize(hello).decode("utf-8"))
    hellos: list[dict[str, Any] | None] = []
    for peer in range(world_size):
        key = hello_key(peer)
        remaining = deadline - clock()
        try:
            if remaining > 0:
                store.wait([key], _ms(remaining * 1000))
            raw = store.get(key) if store.check([key]) else None
        except RuntimeError:
            raw = None
        hellos.append(None if raw is None else _parse_hello(bytes(raw)))
    with contextlib.suppress(RuntimeError):
        store.add(HELLO_DONE_KEY, 1)
    return hellos


def linger_until_read(
    store: Store,
    world_size: int,
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Rank 0 on a failed rendezvous: keeps the store up until every rank read the
    first messages (or the deadline), so all ranks reach the same verdict."""
    while clock() < deadline:
        try:
            if store.add(HELLO_DONE_KEY, 0) >= world_size:
                return
        except RuntimeError:
            return
        sleep(POLL_S)


def init_process_group(store: Store, rank: int, world_size: int, timeout_ms: int) -> None:
    """The CPU Gloo process group on the attempt's PrefixStore.

    Gloo takes one timeout for its connection setup and every operation; the
    trainer passes the larger of process_group_init_ms and collective_ms and
    enforces each limit itself (OpGuard).
    """
    try:
        dist.init_process_group(
            "gloo", store=store, rank=rank, world_size=world_size, timeout=_ms(timeout_ms)
        )
    except RuntimeError as exc:
        reason = classify(exc)
        if reason == ReasonCode.COLLECTIVE_TIMEOUT:
            reason = ReasonCode.RENDEZVOUS_TIMEOUT
        raise TrainerFailure(reason, 0, f"process group: {exc}") from None


def check_listeners(
    allowed: Collection[str],
    listening: Callable[[], list[tuple[IpAddress, int]] | None] = listening_sockets,
) -> None:
    """Every socket this trainer listens on is bound to one of ``allowed``; else TRAINER_FAILED.

    Gloo binds the address of GLOO_SOCKET_IFNAME, which is the plan's gloo
    bind address only when the interface holds that one address (#8 SEC-2).
    An IPv4-mapped bind counts as its IPv4 address; a wildcard never passes.
    """
    sockets = listening()
    if sockets is None:
        raise TrainerFailure(ReasonCode.TRAINER_FAILED, 0, "listening sockets are unreadable")
    for address, port in sockets:
        text = ip_text(unmapped(address))
        if text not in allowed:
            raise TrainerFailure(
                ReasonCode.TRAINER_FAILED, 0, f"listens on {text} port {port}, not a planned bind"
            )


class GlooCollective:
    """all_reduce(SUM) on the default (Gloo) process group."""

    def all_reduce(self, tensor: torch.Tensor) -> None:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    def close(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
