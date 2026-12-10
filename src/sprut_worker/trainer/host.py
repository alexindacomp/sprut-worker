"""Linux facts the trainer reads about itself: interface counters, RSS, parent-death signal."""

from __future__ import annotations

import ctypes
import os
import signal
from pathlib import Path
from typing import Final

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


def die_with_parent(parent_pid: int) -> bool:
    """Asks the kernel to SIGKILL this process when its parent ends (PR_SET_PDEATHSIG).

    ``parent_pid`` is os.getppid() read at start. False if prctl failed or
    the parent is already gone (getppid changed since then: the signal would
    never come), so the caller stops instead of outliving its agent.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
            return False
    except (OSError, AttributeError):
        return False
    return os.getppid() == parent_pid
