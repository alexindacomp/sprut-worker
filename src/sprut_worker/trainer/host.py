"""Linux facts the trainer reads about itself: interface counters, RSS, parent-death signal,
its listening sockets."""

from __future__ import annotations

import ctypes
import ipaddress
import os
import signal
from pathlib import Path
from typing import Final

from sprut_worker.addresses import IpAddress
from sprut_worker.trainer.contract import INTERFACE_PATTERN

SYS_CLASS_NET: Final = Path("/sys/class/net")
PR_SET_PDEATHSIG: Final = 1


def interface_counters(interface: str, root: Path = SYS_CLASS_NET) -> tuple[int, int] | None:
    """(tx_bytes, rx_bytes) of the kernel's interface statistics; None if unreadable.

    These are the counters the latency report may name as its ``wire``
    source (interface_statistics); they count every byte of the interface,
    not only Gloo's.
    """
    if not INTERFACE_PATTERN.fullmatch(interface):
        return None
    statistics = root / interface / "statistics"
    try:
        tx = int((statistics / "tx_bytes").read_text(encoding="ascii").strip())
        rx = int((statistics / "rx_bytes").read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    if tx < 0 or rx < 0:
        return None
    return tx, rx


def rss_bytes(statm: Path = Path("/proc/self/statm")) -> int:
    """The current resident set size of this process (0 if unreadable)."""
    try:
        resident_pages = int(statm.read_text(encoding="ascii").split()[1])
    except (OSError, ValueError, IndexError):
        return 0
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


def die_with_parent(agent_pid: int) -> bool:
    """Asks the kernel to SIGKILL this process when its parent ends (PR_SET_PDEATHSIG).

    ``agent_pid`` is the agent's pid as the agent passed it (AGENT_PID_ENV),
    not getppid() read at start: if the agent died before the prctl, the
    parent is already a reaper and the signal would never come. False if
    prctl failed or the parent is not the agent, so the caller stops instead
    of outliving its agent (#8 SEC-1).
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
            return False
    except (OSError, AttributeError):
        return False
    return os.getppid() == agent_pid


_TCP_LISTEN: Final = "0A"


def _proc_ip(text: str) -> IpAddress:
    """An address of /proc/net/tcp (one 32-bit word) or tcp6 (four), each in host byte order."""
    raw = bytes.fromhex(text)
    words = b"".join(raw[i : i + 4][::-1] for i in range(0, len(raw), 4))
    return ipaddress.ip_address(words)


def listening_sockets(proc: Path = Path("/proc")) -> list[tuple[IpAddress, int]] | None:
    """(address, port) of every TCP socket this process listens on; None if /proc is unreadable.

    The process's sockets are the ``socket:[inode]`` links of /proc/self/fd;
    their LISTEN rows in /proc/self/net/tcp and tcp6 give the bound address.
    """
    inodes: set[str] = set()
    try:
        for entry in (proc / "self" / "fd").iterdir():
            try:
                target = os.readlink(entry)
            except OSError:
                continue  # closed meanwhile
            if target.startswith("socket:[") and target.endswith("]"):
                inodes.add(target[8:-1])
    except OSError:
        return None
    found: list[tuple[IpAddress, int]] = []
    for table in ("tcp", "tcp6"):
        try:
            lines = (proc / "self" / "net" / table).read_text(encoding="ascii").splitlines()
        except FileNotFoundError:
            continue  # no IPv6 in this kernel
        except (OSError, UnicodeDecodeError):
            return None
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 10 or parts[3] != _TCP_LISTEN or parts[9] not in inodes:
                continue
            address, _, port = parts[1].partition(":")
            try:
                found.append((_proc_ip(address), int(port, 16)))
            except ValueError:
                return None
    return found
