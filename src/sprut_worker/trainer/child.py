"""Entry point of the trainer child: ``python -m sprut_worker.trainer run``.

Runs one rank of one attempt (docs/collectives.md 5, 6): reads the
TrainerSpec from stdin, binds its lifetime to the agent (PR_SET_PDEATHSIG),
connects the TCPStore, exchanges and compares the first messages, joins the
CPU Gloo process group, runs the collective-smoke sequence and writes its
events to stdout (protocol). Phases and their limits, each enforced by the
OpGuard thread (the libraries' own timeouts get OP_GUARD_SLACK_MS to report
first with their more precise reason):

- TCPStore connect and first messages: store_connect_ms -> RENDEZVOUS_TIMEOUT;
- process group init: process_group_init_ms -> RENDEZVOUS_TIMEOUT;
- every collective: collective_ms -> COLLECTIVE_TIMEOUT (failed_seq = its seq).

No RLIMIT_AS is set here: torch and Gloo reserve far more address space
(thread stacks, allocator arenas) than they use, and the smoke's buffers are
bounded by the plan (at most max_buffer_elements float32); the container's
memory limit bounds the process. An allocation failure is out_of_memory in
the status table (MEMORY_BUDGET).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import BinaryIO, Final, TextIO

from sprut_worker.benchmark.protocol import ProtocolError
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.host import die_with_parent
from sprut_worker.trainer.protocol import (
    AGENT_PID_ENV,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    MAX_SPEC_BYTES,
    PROGRESS_INTERVAL_S,
    TEST_FAULTS_ENV,
    Event,
    TrainerPlan,
    TrainerSpec,
    completed,
    failed,
    joined,
    progress,
)

OP_GUARD_SLACK_MS: Final = 1000
OP_GUARD_POLL_S: Final = 0.05


class EventWriter:
    """Writes event lines to a file descriptor; at most one final (completed/failed) line."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._lock = threading.Lock()
        self._final = False

    def write(self, event: Event) -> None:
        with self._lock:
            if not self._final:
                self._write(event.to_line())

    def write_final(self, event: Event) -> bool:
        """Writes ``event`` unless a final line was written already; True if it wrote."""
        with self._lock:
            if self._final:
                return False
            self._final = True
            self._write(event.to_line())
            return True

    def _write(self, line: bytes) -> None:
        view = memoryview(line)
        while view:
            written = os.write(self._fd, view)
            view = view[written:]


class OpGuard:
    """Deadline of the current phase or collective, and the throttled progress events.

    On expiry it writes the final ``failed`` line and ends the process at once
    (os._exit): a rank blocked in Gloo cannot be interrupted otherwise.
    """

    def __init__(
        self,
        events: EventWriter,
        collective_ms: int,
        clock: Callable[[], float] = time.monotonic,
        exit_process: Callable[[int], None] = os._exit,
    ) -> None:
        self._events = events
        self._collective_ms = collective_ms
        self._clock = clock
        self._exit = exit_process
        self._lock = threading.Lock()
        self._deadline: float | None = None
        self._seq = 0
        self._reason = ReasonCode.COLLECTIVE_TIMEOUT
        self._limit_ms = 0
        self._last_progress = clock()
        self.last_seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="op-guard", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def phase(self, seq: int, limit_ms: int, reason: ReasonCode) -> None:
        with self._lock:
            self._seq, self._limit_ms, self._reason = seq, limit_ms, reason
            self._deadline = self._clock() + (limit_ms + OP_GUARD_SLACK_MS) / 1000

    def clear(self) -> None:
        with self._lock:
            self._deadline = None

    # OpObserver of the smoke runner
    def begin(self, seq: int) -> None:
        self.phase(seq, self._collective_ms, ReasonCode.COLLECTIVE_TIMEOUT)

    def done(self, seq: int) -> None:
        self.clear()
        self.last_seq = seq
        now = self._clock()
        if now - self._last_progress >= PROGRESS_INTERVAL_S:
            self._last_progress = now
            self._events.write(progress(seq))

    def check(self) -> bool:
        """Fails the process if the current deadline passed; True if it did."""
        with self._lock:
            expired = self._deadline is not None and self._clock() >= self._deadline
            seq, reason, limit = self._seq, self._reason, self._limit_ms
        if not expired:
            return False
        detail = f"no completion within {limit} ms"
        if self._events.write_final(failed(reason, seq, detail)):
            self._exit(EXIT_FAILED)
        return True

    def _watch(self) -> None:
        while not self._stop.wait(OP_GUARD_POLL_S):
            if self.check():
                return


def _env_conflicts(env: Mapping[str, str], spec: TrainerSpec, plan: TrainerPlan) -> str:
    """RANK/WORLD_SIZE, when the launcher sets them, must equal the spec's."""
    for name, value in (("RANK", spec.rank), ("WORLD_SIZE", plan.world_size)):
        if name in env and env[name] != str(value):
            return f"{name} differs from the spec"
    return ""


def _agent_pid(env: Mapping[str, str]) -> int | None:
    text = env.get(AGENT_PID_ENV, "")
    return int(text) if text.isdigit() and 0 < int(text) < 2**31 else None


def run(stdin: BinaryIO, out_fd: int, stderr: TextIO, env: Mapping[str, str]) -> int:
    try:
        spec, plan = TrainerSpec.from_bytes(
            stdin.read(MAX_SPEC_BYTES + 1), faults_allowed=env.get(TEST_FAULTS_ENV) == "1"
        )
    except ProtocolError as exc:
        stderr.write(f"malformed spec: {exc}\n")
        return EXIT_USAGE
    conflict = _env_conflicts(env, spec, plan)
    if conflict:
        stderr.write(f"malformed spec: {conflict}\n")
        return EXIT_USAGE
    events = EventWriter(out_fd)
    agent_pid = _agent_pid(env)
    if agent_pid is None or not die_with_parent(agent_pid):
        events.write_final(failed(ReasonCode.TRAINER_FAILED, 0, "parent-death signal not set"))
        return EXIT_FAILED
    # torch is imported only now: a malformed spec fails fast and cheaply.
    from sprut_worker.trainer.attempt import Attempt
    from sprut_worker.trainer.collective import TrainerFailure, classify

    guard = OpGuard(events, plan.timeouts.collective_ms)
    attempt = Attempt(spec, plan, guard, on_joined=lambda: events.write(joined()))
    guard.start()
    try:
        result = attempt.run()
    except TrainerFailure as failure:
        events.write_final(failed(failure.reason_code, failure.seq, failure.detail))
        return EXIT_FAILED
    except Exception as exc:
        events.write_final(failed(classify(exc), guard.last_seq, type(exc).__name__))
        return EXIT_FAILED
    finally:
        guard.stop()
        attempt.close()
    events.write_final(completed(result))
    return EXIT_OK


def main(argv: Sequence[str]) -> int:
    if list(argv) != ["run"]:
        sys.stderr.write("usage: python -m sprut_worker.trainer run\n")
        return EXIT_USAGE
    return run(sys.stdin.buffer, sys.stdout.fileno(), sys.stderr, os.environ)
