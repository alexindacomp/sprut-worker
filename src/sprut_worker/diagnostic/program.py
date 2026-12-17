"""One run of the diagnostic image, protocol version 1.

Normative: sprut-contracts docs/diagnostic-protocol.md section 4 (behaviour), 4.1 (compute), 4.2
(result line), registry/diagnostic-protocol.json (constants and limits) and
schemas/diagnostic-result.schema.json (the closed result format).

A run, in this order: the SIGTERM handler (the program is PID 1 of its container, where a signal
without a handler has no default action; ``__main__`` installs a recording one before it imports
this module, main() takes over); the arguments, exactly ``write <nonce>`` or ``read``
(anything else: nothing on stdout, exit 2); the marker line on stderr; the checks of the run; one
result line on stdout; then wait for SIGTERM and exit 0, or exit 3 when none arrives within
SELF_STOP_SECONDS after the result line (an orphaned container ends by itself).

A SIGTERM before the result line is printed is not covered by the protocol (the client stops a
container only after it read the result line, or after result_timeout_seconds, or on a cancel). The
run then ends at the next step boundary: nothing on stdout, exit 0, so a stop request is answered
promptly and never with a late result line.

A check never ends the program: any exception inside it becomes ``fail`` with a lower_snake detail
(the codes suggested in section 4.2). Nothing else is written: stdout carries only the result line;
stderr only the marker (and a usage line for refused arguments); no path outside the state
directory is written (O_NOFOLLOW, so a link in the volume cannot redirect a write); no environment
variable is read (the image also starts the interpreter with ``-I``). Standard library only.
"""

from __future__ import annotations

import enum
import errno
import hashlib
import json
import os
import re
import signal
import stat
import sys
import time
from collections.abc import Callable, Sequence, Sized
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Literal, Protocol, TextIO

# registry/diagnostic-protocol.json; tests/diagnostic compares them with the pinned contracts.
PROTOCOL_VERSION = 1
RESULT_KIND = "sprut_diagnostic_result"
COMPUTE_SEED_PREFIX = "sprut-diagnostic-compute:"
COMPUTE_ROUNDS = 100_000
LOG_MARKER_PREFIX = "SPRUT_DIAGNOSTIC_LOG "
STATE_DIR = Path("/sprut/state")  # state.mount_target
STATE_FILE_NAME = "diagnostic-token"  # state.file
STATE_TMP_NAME = "diagnostic-token.tmp"
SELF_STOP_SECONDS = 300.0  # limits.self_stop_seconds

# How often the wait looks at the stop flag. A SIGTERM interrupts the sleep, the handler sets the
# flag and the sleep resumes for at most the rest of this slice: the exit follows within 2 s.
STOP_POLL_SECONDS = 0.1

EXIT_STOPPED = 0  # SIGTERM received (also before the result line)
EXIT_RESULT_NOT_WRITTEN = 1  # stdout failed: the client sees no result line (result_missing)
EXIT_USAGE = 2  # arguments other than ``write <nonce>`` or ``read``
EXIT_SELF_STOPPED = 3  # no SIGTERM within SELF_STOP_SECONDS after the result line

_NONCE = re.compile(r"[0-9a-f]{64}")  # nonce_pattern, used with fullmatch
_TOKEN = re.compile(rb"[0-9a-f]{64}\n")  # the state file: exactly 64 lowercase hex digits and LF
_TOKEN_SIZE = 65
_USAGE = b"usage: python3 -m sprut_worker.diagnostic write <nonce> | read\n"
_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC
# O_NONBLOCK: a FIFO in place of the token never blocks the open; no effect on a regular file.
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


class Mode(enum.StrEnum):
    """The mode of a run: its first argument and ``mode`` of the result line."""

    WRITE = "write"
    READ = "read"


class Detail(enum.StrEnum):
    """``detail`` of a check: ``ok`` for a pass, otherwise the suggested codes of section 4.2."""

    OK = "ok"
    COMPUTE_ERROR = "compute_error"
    STATE_DIR_MISSING = "state_dir_missing"
    STATE_NOT_WRITABLE = "state_not_writable"
    STATE_READBACK_MISMATCH = "state_readback_mismatch"
    STATE_IO_ERROR = "state_io_error"
    STATE_MISSING = "state_missing"
    STATE_MALFORMED = "state_malformed"
    STDERR_WRITE_FAILED = "stderr_write_failed"


@dataclass(frozen=True)
class Request:
    """Accepted arguments: the mode and, for a write run, the nonce."""

    mode: Mode
    nonce: str = ""


@dataclass(frozen=True)
class Check:
    """One check of the result line; ``value`` only on a passed compute or state_read."""

    status: Literal["pass", "fail"]
    detail: Detail
    value: str | None = None

    @classmethod
    def passed(cls, value: str | None = None) -> Check:
        return cls("pass", Detail.OK, value)

    @classmethod
    def failed(cls, detail: Detail) -> Check:
        return cls("fail", detail)

    def as_json(self) -> dict[str, str]:
        member = {"status": self.status, "detail": self.detail.value}
        if self.value is not None:
            member["value"] = self.value
        return member


class BinarySink(Protocol):
    """The part of a binary stream the program uses (stdout and stderr)."""

    def write(self, data: bytes, /) -> int: ...

    def flush(self) -> None: ...


class StopFlag:
    """Set by the SIGTERM handler; the run looks at it between steps and while it waits."""

    def __init__(self) -> None:
        self._requested = False

    def install(self) -> None:
        signal.signal(signal.SIGTERM, self._on_sigterm)

    def request(self) -> None:
        self._requested = True

    def requested(self) -> bool:
        return self._requested

    def _on_sigterm(self, signum: int, frame: FrameType | None) -> None:
        self.request()


class _NotRegularFile(OSError):
    """The token path names something other than a regular file."""


def parse_arguments(argv: Sequence[str]) -> Request | None:
    """``write <nonce>`` or ``read``, nothing else (section 4 item 1); None refuses."""
    if len(argv) == 1 and argv[0] == Mode.READ.value:
        return Request(Mode.READ)
    if len(argv) == 2 and argv[0] == Mode.WRITE.value and _NONCE.fullmatch(argv[1]):
        return Request(Mode.WRITE, argv[1])
    return None


def compute(nonce: str, rounds: int = COMPUTE_ROUNDS) -> str:
    """Section 4.1: h1 = SHA-256(UTF-8(prefix + nonce)), h(k+1) = SHA-256(hk), hex of h(rounds)."""
    digest = hashlib.sha256((COMPUTE_SEED_PREFIX + nonce).encode("utf-8")).digest()
    for _ in range(rounds - 1):
        digest = hashlib.sha256(digest).digest()
    return digest.hex()


def check_compute(nonce: str) -> Check:
    try:
        return Check.passed(compute(nonce))
    except Exception:
        return Check.failed(Detail.COMPUTE_ERROR)


def write_marker(stderr: BinarySink | None, mode: Mode) -> Check:
    """Section 4 item 3: the marker line on stderr, flushed; ``logs`` passes when that succeeded."""
    if stderr is None:
        return Check.failed(Detail.STDERR_WRITE_FAILED)
    try:
        stderr.write(f"{LOG_MARKER_PREFIX}{mode.value}\n".encode("ascii"))
        stderr.flush()
    except Exception:
        return Check.failed(Detail.STDERR_WRITE_FAILED)
    return Check.passed()


def write_state(state_dir: Path, nonce: str) -> Check:
    """Section 4 item 4 ``state_write``: the token to a temporary file, fsync, rename, fsync the
    directory, then read it back and compare."""
    token = f"{nonce}\n".encode("ascii")
    tmp = state_dir / STATE_TMP_NAME
    final = state_dir / STATE_FILE_NAME
    try:
        fd = os.open(tmp, _WRITE_FLAGS, 0o600)
        try:
            _write_all(fd, token)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(tmp, final)
        _fsync_directory(state_dir)
    except Exception as exc:
        return Check.failed(_write_failure(exc))
    try:
        readback = _read_token(final)
    except Exception:
        return Check.failed(Detail.STATE_IO_ERROR)
    if readback != token:
        return Check.failed(Detail.STATE_READBACK_MISMATCH)
    return Check.passed()


def read_state(state_dir: Path) -> Check:
    """Section 4 item 5 ``state_read``: the token file must be exactly 64 lowercase hex digits and
    LF; ``value`` is the 64 digits."""
    try:
        if not stat.S_ISDIR(os.stat(state_dir).st_mode):
            return Check.failed(Detail.STATE_DIR_MISSING)
    except (FileNotFoundError, NotADirectoryError):
        return Check.failed(Detail.STATE_DIR_MISSING)
    except Exception:
        return Check.failed(Detail.STATE_IO_ERROR)
    try:
        data = _read_token(state_dir / STATE_FILE_NAME)
    except FileNotFoundError:
        return Check.failed(Detail.STATE_MISSING)
    except _NotRegularFile:
        return Check.failed(Detail.STATE_MALFORMED)
    except Exception:
        return Check.failed(Detail.STATE_IO_ERROR)
    if not _TOKEN.fullmatch(data):
        return Check.failed(Detail.STATE_MALFORMED)
    return Check.passed(data[:64].decode("ascii"))


def result_line(mode: Mode, checks: dict[str, Check]) -> bytes:
    """Section 4.2: one compact JSON object and LF; members and checks in the documented order."""
    result = {
        "kind": RESULT_KIND,
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode.value,
        "checks": {name: check.as_json() for name, check in checks.items()},
    }
    text = json.dumps(result, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return text.encode("ascii") + b"\n"


def wait_for_stop(
    stop: StopFlag,
    *,
    timeout: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> int:
    """Section 4 item 7: EXIT_STOPPED once SIGTERM arrived, EXIT_SELF_STOPPED after ``timeout``."""
    deadline = clock() + timeout
    while not stop.requested():
        remaining = deadline - clock()
        if remaining <= 0:
            return EXIT_SELF_STOPPED
        sleep(min(STOP_POLL_SECONDS, remaining))
    return EXIT_STOPPED


def run(
    argv: Sequence[str],
    *,
    stdout: BinarySink | None,
    stderr: BinarySink | None,
    stop: StopFlag,
    state_dir: Path = STATE_DIR,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    self_stop_seconds: float = SELF_STOP_SECONDS,
) -> int:
    """One run after the SIGTERM handler is installed; returns the exit status."""
    request = parse_arguments(argv)
    if request is None:
        _write_quietly(stderr, _USAGE)
        return EXIT_USAGE
    logs = write_marker(stderr, request.mode)
    if stop.requested():
        return EXIT_STOPPED
    checks: dict[str, Check]
    if request.mode is Mode.WRITE:
        compute_check = check_compute(request.nonce)
        if stop.requested():
            return EXIT_STOPPED
        checks = {
            "compute": compute_check,
            "state_write": write_state(state_dir, request.nonce),
            "logs": logs,
        }
    else:
        checks = {"state_read": read_state(state_dir), "logs": logs}
    if stop.requested():
        return EXIT_STOPPED
    if stdout is None:
        return EXIT_RESULT_NOT_WRITTEN
    try:
        stdout.write(result_line(request.mode, checks))
        stdout.flush()
    except Exception:
        return EXIT_RESULT_NOT_WRITTEN
    return wait_for_stop(stop, timeout=self_stop_seconds, clock=clock, sleep=sleep)


def main(argv: Sequence[str] | None = None, *, early_sigterms: Sized = ()) -> int:
    """The entry point: the SIGTERM handler first, then the run on the process's streams.

    ``early_sigterms`` is what the provisional handler of ``__main__`` recorded before this module
    was imported; it is looked at after the StopFlag handler replaced that one, so a SIGTERM that
    arrived at any point before is a stop request.
    """
    stop = StopFlag()
    stop.install()
    if len(early_sigterms) > 0:
        stop.request()
    return run(
        sys.argv[1:] if argv is None else argv,
        stdout=_binary(sys.stdout),
        stderr=_binary(sys.stderr),
        stop=stop,
    )


def _binary(stream: TextIO | None) -> BinarySink | None:
    # None when the descriptor was closed at start (no stream to write to).
    return None if stream is None else stream.buffer


def _write_quietly(sink: BinarySink | None, data: bytes) -> None:
    if sink is None:
        return
    try:
        sink.write(data)
        sink.flush()
    except Exception:  # noqa: S110 - best effort: the exit status already says it all
        pass


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_token(path: Path) -> bytes:
    """At most _TOKEN_SIZE + 1 bytes of a regular file (one byte more shows a longer file)."""
    fd = os.open(path, _READ_FLAGS)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _NotRegularFile(errno.EINVAL, "not a regular file", str(path))
        data = b""
        while len(data) <= _TOKEN_SIZE:
            chunk = os.read(fd, _TOKEN_SIZE + 1 - len(data))
            if not chunk:
                break
            data += chunk
        return data
    finally:
        os.close(fd)


def _write_failure(exc: Exception) -> Detail:
    if isinstance(exc, FileNotFoundError | NotADirectoryError):
        return Detail.STATE_DIR_MISSING
    if isinstance(exc, PermissionError) or (isinstance(exc, OSError) and exc.errno == errno.EROFS):
        return Detail.STATE_NOT_WRITABLE
    return Detail.STATE_IO_ERROR
