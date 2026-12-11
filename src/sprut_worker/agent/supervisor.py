"""The supervisor: runs one child process with a deadline and bounded output (T14).

A child is started from an argument list (no shell) in a new session, so it
leads its own process group; its environment is exactly the one given. Its
stdin gets one small document, its stdout is read up to ``output_limit``
bytes, and the last STDERR_TAIL_BYTES of its stderr are kept for the log.

- Deadline: SIGTERM to the whole group, then SIGKILL after ``kill_grace_s``.
- Output above its limit: SIGKILL to the group at once.
- Once ``run`` stops collecting stdout (deadline, output above its limit,
  cancellation), the rest of it is read and dropped until the end: a paused
  pipe reader never sees its end, and ``Process.wait()`` returns only once
  every pipe of the child is closed (Python 3.12), so the reap would never end.
- Always, whatever happened (normal exit, error, cancellation of the caller):
  SIGKILL to the group, so no grandchild survives, and the child is reaped
  before ``run`` returns or raises; a cancelled ``run`` re-raises the
  cancellation only after that.

A crash, a signal or garbage from the child is the child's result, never an
exception of the supervisor; how it is judged is the caller's business
(sprut_worker.agent.profiling). Memory and CPU limits are applied by the
child itself before it runs any workload (sprut_worker.benchmark.child).

Reaping covers the child only: a grandchild orphaned by the group kill is
reparented to PID 1 of the container, which must reap it (an init process;
see Open questions of sprut-worker#2).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

STDERR_TAIL_BYTES: Final = 8192
KILL_GRACE_S: Final = 2.0
_CHUNK: Final = 65536
# How long a pipe reader may still run after the group is gone.
_DRAIN_S: Final = 1.0


class ChildEnd(StrEnum):
    EXITED = "exited"  # ended by itself (any exit code or signal)
    DEADLINE = "deadline"  # ended by the supervisor at the deadline
    OVERSIZE = "oversize"  # ended by the supervisor: output above its limit


@dataclass(frozen=True)
class ChildResult:
    end: ChildEnd
    # Exit code; negative: the signal that ended it.
    returncode: int
    # The whole stdout of an EXITED child (at most output_limit bytes); empty otherwise.
    stdout: bytes
    stderr_tail: bytes


class ChildRunner(Protocol):
    async def run(
        self,
        argv: Sequence[str],
        *,
        stdin: bytes,
        env: Mapping[str, str],
        deadline_s: float,
        output_limit: int,
    ) -> ChildResult: ...


class _OutputTooLarge(Exception):
    pass


def _signal_group(pgid: int, signum: signal.Signals) -> None:
    # The group is gone (ProcessLookupError) or never ours: nothing to end.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signum)


async def _read_capped(stream: asyncio.StreamReader, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while chunk := await stream.read(_CHUNK):
        size += len(chunk)
        if size > limit:
            raise _OutputTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_tail(stream: asyncio.StreamReader, tail: bytearray, limit: int) -> None:
    while chunk := await stream.read(_CHUNK):
        tail.extend(chunk)
        del tail[:-limit]


async def _discard(stream: asyncio.StreamReader) -> None:
    while await stream.read(_CHUNK):
        pass


async def _finish(reader: asyncio.Task[None]) -> None:
    # The pipes close when the last process of the group is gone.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(asyncio.shield(reader), _DRAIN_S)
    reader.cancel()
    await asyncio.gather(reader, return_exceptions=True)


async def _feed(stream: asyncio.StreamWriter, data: bytes) -> None:
    # A child that exits without reading its stdin is judged by its result.
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        stream.write(data)
        await stream.drain()
    stream.close()
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        await stream.wait_closed()


async def _reap(process: asyncio.subprocess.Process) -> None:
    """SIGKILL to the group and wait for the child, even if the caller is cancelled meanwhile.

    Ends only while both output pipes are being read (see the module docstring).
    """
    _signal_group(process.pid, signal.SIGKILL)
    cancelled = False
    while True:
        try:
            await process.wait()
            break
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


class Supervisor:
    def __init__(
        self, *, kill_grace_s: float = KILL_GRACE_S, stderr_tail_bytes: int = STDERR_TAIL_BYTES
    ) -> None:
        self._kill_grace_s = kill_grace_s
        self._tail_bytes = stderr_tail_bytes

    async def run(
        self,
        argv: Sequence[str],
        *,
        stdin: bytes,
        env: Mapping[str, str],
        deadline_s: float,
        output_limit: int,
    ) -> ChildResult:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=dict(env),
            start_new_session=True,
            close_fds=True,
        )
        if process.stdin is None or process.stdout is None or process.stderr is None:
            raise RuntimeError("the child has no pipes")  # pragma: no cover - PIPE was asked
        tail = bytearray()
        stderr_reader = asyncio.create_task(_read_tail(process.stderr, tail, self._tail_bytes))
        stdout_drain: asyncio.Task[None] | None = None
        end = ChildEnd.EXITED
        stdout = b""
        try:
            try:
                async with asyncio.timeout(deadline_s):
                    await _feed(process.stdin, stdin)
                    stdout = await _read_capped(process.stdout, output_limit)
                    await process.wait()
            except TimeoutError:
                end, stdout = ChildEnd.DEADLINE, b""
                stdout_drain = asyncio.create_task(_discard(process.stdout))
                await self._terminate(process)
            except _OutputTooLarge:
                end, stdout = ChildEnd.OVERSIZE, b""
        finally:
            if stdout_drain is None:  # output above its limit, cancellation, or read to its end
                stdout_drain = asyncio.create_task(_discard(process.stdout))
            try:
                await _reap(process)
            finally:
                # Also when the reap re-raises a cancellation: no reader task is left pending.
                await _finish(stdout_drain)
                await _finish(stderr_reader)
        returncode = process.returncode
        if returncode is None:  # pragma: no cover - _reap waited for it
            raise RuntimeError("the child was not reaped")
        return ChildResult(end, returncode, stdout, bytes(tail))

    async def _terminate(self, process: asyncio.subprocess.Process) -> None:
        _signal_group(process.pid, signal.SIGTERM)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), self._kill_grace_s)
