"""Attempts on this PC: the agent's AttemptPlan rules, its attempt book and the trainer watchdog.

docs/collectives.md 5.1 and 7.1 (references attempt_plan_verdict with the
agent's subset and agent_attempt_actions):

- ``agent_plan_violation``: the first rule of attempt_violations the agent
  applies (checked_by agent) that a delivered plan breaks.
- ``AttemptBook``: what the agent does with PrepareAttempt, StartAttempt,
  AbortAttempt and a trainer failure, after the request_id/digest dedup; one
  trainer per PC; an attempt_id, once ended, is never prepared again.
- ``AttemptRun``: one trainer child in its own process group. STARTED when
  it reports ``joined``; stall detection on its ``progress`` (no completed
  operation for collective_ms + trainer_stall_grace_ms: COLLECTIVE_TIMEOUT;
  no ``joined`` within TRAINER_STARTUP_GRACE_MS + store_connect_ms +
  process_group_init_ms + the stall grace: RENDEZVOUS_TIMEOUT); the moment of
  detection reports FAILED and starts the watchdog: SIGTERM to the process
  group, SIGKILL after half of watchdog_kill_ms, gone within watchdog_kill_ms
  (T23). An abort kills the same way, reports nothing itself and returns only
  when the trainer is gone, also when its caller is cancelled meanwhile.

The trainer sets PR_SET_PDEATHSIG itself (sprut_worker.trainer.host) and
checks that its parent is still the agent (AGENT_PID_ENV), so it never
outlives the agent; the agent never adopts a trainer of an earlier agent
process. The trainer starts no processes of its own (torch and Gloo use
threads), so its process group ends with it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Protocol

from sprut_worker.agent.collective_contract import (
    ATTEMPT_VIOLATION_REASONS,
    ATTEMPT_VIOLATIONS,
    MIN_PORT,
    PRIVATE_CLASS,
    CollectiveReason,
    IpNetwork,
    address_class,
    canonical_ip,
    inside,
)
from sprut_worker.benchmark.protocol import ProtocolError
from sprut_worker.trainer.checks import smoke_result_verdict
from sprut_worker.trainer.contract import TRAINER_STALL_GRACE_MS
from sprut_worker.trainer.protocol import (
    AGENT_PID_ENV,
    MAX_EVENT_BYTES,
    Event,
    EventKind,
    PlanError,
    SmokeResult,
    TrainerPlan,
    TrainerSpec,
    bounded_detail,
    parse_plan,
    trainer_argv,
)

_LOG = logging.getLogger("sprut_worker.agent")
STDERR_TAIL_BYTES: Final = 8192
# Ended attempts the book remembers (the oldest ended ones are forgotten first).
MAX_REMEMBERED_ATTEMPTS: Final = 1024
# Startup grace of the join deadline (#8 CR-6): the trainer's own phase timers start only
# after its interpreter started and imported torch (3-10 s cold); the agent's backstop
# for ``joined`` adds this to store_connect_ms + process_group_init_ms.
TRAINER_STARTUP_GRACE_MS: Final = 30000
# The spec write to the trainer's stdin (at most MAX_SPEC_BYTES) ends within this (#8 SEC-8).
SPEC_WRITE_TIMEOUT_S: Final = 10.0

type Sleep = Callable[[float], Awaitable[None]]
type Monotonic = Callable[[], float]


# --- the agent's AttemptPlan rules ------------------------------------------------------------


@dataclass(frozen=True)
class AgentView:
    """The receiving node's own data for its rules: node, current NetworkPlan, known attempts."""

    node_id: str
    plan_hash: str
    allowed_prefixes: tuple[IpNetwork, ...]
    # (attempt_id, attempt_number) of the earlier attempts of the plan's run.
    previous_attempts: tuple[tuple[str, int], ...] = ()
    # (advertised ip, port) of the own tcpstore endpoint; None only where it is not known
    # (the agent_cases vectors carry no own endpoint; the agent always passes its plan's).
    tcpstore: tuple[str, int] | None = None


@dataclass(frozen=True)
class PlanViolation:
    violation: str
    reason_code: CollectiveReason


_ORDER: Final = {name: index for index, (name, _, _) in enumerate(ATTEMPT_VIOLATIONS)}


def _own_rules(plan: Mapping[str, Any], view: AgentView) -> list[str]:
    """The rules that need the agent's own data and fail (any order)."""
    failed: list[str] = []
    previous = view.previous_attempts
    if plan["attempt_id"] in [attempt_id for attempt_id, _ in previous]:
        failed.append("attempt_reused")
    if plan["attempt_number"] <= max([number for _, number in previous] or [0]):
        failed.append("attempt_number_not_increasing")
    members = plan["members"]
    if view.node_id not in [m["node_id"] for m in members]:
        failed.append("not_a_member")
    if any(
        m["network_plan_hash"] != view.plan_hash for m in members if m["node_id"] == view.node_id
    ):
        failed.append("network_plan_mismatch")
    ip = canonical_ip(plan["rendezvous_ip"])
    own_rank = next((m["rank"] for m in members if m["node_id"] == view.node_id), None)
    rendezvous = (plan["rendezvous_ip"], plan["rendezvous_port"])
    if (
        ip is None
        or address_class(ip) != PRIVATE_CLASS
        or not MIN_PORT <= plan["rendezvous_port"] <= 65535
        or not inside(ip, view.allowed_prefixes)
        # Rank 0 hosts the TCPStore on its own tcpstore endpoint and nowhere else (#8 SEC-3).
        or (own_rank == 0 and view.tcpstore is not None and rendezvous != view.tcpstore)
    ):
        failed.append("rendezvous_not_allowed")
    return failed


def agent_plan_violation(plan: Mapping[str, Any], view: AgentView) -> PlanViolation | None:
    """The first rule of attempt_violations with checked_by agent that ``plan`` breaks.

    ``plan`` is the AttemptPlan's JSON form. The plan-only rules are those of
    the trainer's parse_plan (the same code checks the plan again in the
    trainer); the rules on the agent's own data are added here, and the
    first failure in the registry's order wins. A plan of the wrong shape
    (never after the bounds check) is ATTEMPT_PLAN_INVALID.
    """
    failed = _own_rules(plan, view)
    try:
        parse_plan(dict(plan))
    except PlanError as exc:
        if exc.violation == "malformed":
            return PlanViolation("malformed", CollectiveReason.ATTEMPT_PLAN_INVALID)
        failed.append(exc.violation)
    if not failed:
        return None
    first = min(failed, key=_ORDER.__getitem__)
    return PlanViolation(first, ATTEMPT_VIOLATION_REASONS[first])


# --- the attempt book (agent_attempt_actions) --------------------------------------------------


class AttemptAction(StrEnum):
    """The actions of vectors collectives/agent-attempt-actions.json."""

    PREPARE = "prepare"
    REJECT_INVALID = "reject_invalid"
    REJECT_CONFLICT = "reject_conflict"
    IGNORE = "ignore"
    LAUNCH = "launch"
    FAIL_UNKNOWN = "fail_unknown"
    ABORT = "abort"
    CONFIRM = "confirm"
    FAIL = "fail"


class AttemptState(StrEnum):
    PREPARED = "prepared"
    RUNNING = "running"
    ENDED = "ended"


@dataclass
class AttemptRecord:
    attempt_id: str
    # The plan digest the agent received for the attempt (PrepareAttempt Command.digest or
    # StartAttempt.plan_digest); None: only an AbortAttempt (docs/collectives.md 7.1).
    digest: str | None
    state: AttemptState
    run_id: str = ""
    attempt_number: int = 0
    # Only while PREPARED or RUNNING: an ENDED record keeps no plan (#8 SEC-5).
    plan: Mapping[str, Any] | None = None
    prepare_request_id: str = ""


class AttemptBook:
    """The attempts this agent process knows, and the action for each event.

    At most ``capacity`` ended attempts are remembered (each without its
    plan); an attempt_id forgotten after that is no longer refused here. The
    coordinator enforces attempt_id uniqueness beyond it: it never reuses an
    attempt_id (docs/collectives.md 7.2, Retry).
    """

    def __init__(self, capacity: int = MAX_REMEMBERED_ATTEMPTS) -> None:
        self._records: dict[str, AttemptRecord] = {}
        self._capacity = capacity

    def get(self, attempt_id: str) -> AttemptRecord | None:
        return self._records.get(attempt_id)

    def active(self) -> AttemptRecord | None:
        """The prepared or running attempt (one trainer per PC)."""
        return next((r for r in self._records.values() if r.state != AttemptState.ENDED), None)

    def previous(self, run_id: str) -> tuple[tuple[str, int], ...]:
        return tuple(
            (r.attempt_id, r.attempt_number)
            for r in self._records.values()
            if r.run_id == run_id and r.attempt_number
        )

    @staticmethod
    def _end(record: AttemptRecord) -> None:
        record.state = AttemptState.ENDED
        record.plan = None

    def _remember(self, record: AttemptRecord) -> None:
        self._records[record.attempt_id] = record
        ended = [k for k, r in self._records.items() if r.state == AttemptState.ENDED]
        for attempt_id in ended[: max(0, len(self._records) - self._capacity)]:
            del self._records[attempt_id]

    def prepare(
        self,
        attempt_id: str,
        digest: str,
        check: Callable[[], PlanViolation | None],
        *,
        run_id: str = "",
        attempt_number: int = 0,
        plan: Mapping[str, Any] | None = None,
        request_id: str = "",
    ) -> tuple[AttemptAction, PlanViolation | None]:
        known = self._records.get(attempt_id)
        if known is not None:
            action = (
                AttemptAction.IGNORE if known.digest == digest else AttemptAction.REJECT_CONFLICT
            )
            return action, None
        record = AttemptRecord(
            attempt_id, digest, AttemptState.ENDED, run_id, attempt_number, None, request_id
        )
        if self.active() is not None:
            self._remember(record)
            return AttemptAction.REJECT_CONFLICT, None
        violation = check()
        if violation is not None:
            self._remember(record)
            return AttemptAction.REJECT_INVALID, violation
        record.state = AttemptState.PREPARED
        record.plan = plan
        self._remember(record)
        return AttemptAction.PREPARE, None

    def start(self, attempt_id: str) -> AttemptAction:
        record = self._records.get(attempt_id)
        if record is None:
            return AttemptAction.FAIL_UNKNOWN
        if record.state == AttemptState.PREPARED:
            record.state = AttemptState.RUNNING
            return AttemptAction.LAUNCH
        return AttemptAction.IGNORE

    def abort(self, attempt_id: str) -> AttemptAction:
        record = self._records.get(attempt_id)
        if record is not None and record.state != AttemptState.ENDED:
            self._end(record)
            return AttemptAction.ABORT
        if record is None:
            # An aborted attempt_id is never prepared later.
            self._remember(AttemptRecord(attempt_id, None, AttemptState.ENDED))
        return AttemptAction.CONFIRM

    def failure(self, attempt_id: str) -> AttemptAction:
        """The trainer failed (or ended): FAIL once for a running attempt, IGNORE otherwise."""
        record = self._records.get(attempt_id)
        if record is not None and record.state == AttemptState.RUNNING:
            self._end(record)
            return AttemptAction.FAIL
        return AttemptAction.IGNORE

    def end_prepared(self, attempt_id: str) -> None:
        """A prepared attempt that will never start (its StartAttempt was refused)."""
        record = self._records.get(attempt_id)
        if record is not None and record.state == AttemptState.PREPARED:
            self._end(record)

    def forget_unknown(self, attempt_id: str, digest: str | None = None) -> None:
        """Records an attempt this process does not run as ended (never adopted).

        ``digest`` is the plan digest of the command received for it, so a
        later ABORTED carries it (an empty digest only after an AbortAttempt).
        """
        if attempt_id not in self._records:
            self._remember(AttemptRecord(attempt_id, digest, AttemptState.ENDED))

    def end_all(self) -> None:
        for record in self._records.values():
            self._end(record)


# --- the trainer process ------------------------------------------------------------------------


class TrainerProcess(Protocol):
    """One launched trainer: its event lines, its process group, its end."""

    @property
    def pid(self) -> int: ...

    @property
    def returncode(self) -> int | None: ...

    async def read_event(self) -> Event | None:
        """The next event; None at the end of its output; ProtocolError for a bad line."""

    def signal_group(self, signum: signal.Signals) -> None: ...

    async def wait(self) -> int: ...

    def stderr_tail(self) -> bytes: ...


class TrainerLauncher(Protocol):
    async def launch(self, spec: TrainerSpec, env: Mapping[str, str]) -> TrainerProcess: ...


class SubprocessTrainer:
    """A trainer child started from an argument list in a new session (its own process group)."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("the trainer has no pipes")  # pragma: no cover - PIPE was asked
        self._process = process
        self._stdout = process.stdout
        # Held by the one reader of stdout at a time: read_event, or wait() dropping the rest.
        self._reading = asyncio.Lock()
        self._tail = bytearray()
        self._stderr = asyncio.create_task(self._read_tail(process.stderr))

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    async def _read_tail(self, stream: asyncio.StreamReader) -> None:
        while chunk := await stream.read(65536):
            self._tail.extend(chunk)
            del self._tail[:-STDERR_TAIL_BYTES]

    async def read_event(self) -> Event | None:
        try:
            async with self._reading:
                line = await self._stdout.readline()
        except ValueError:
            raise ProtocolError("event line longer than MAX_EVENT_BYTES") from None
        if not line:
            return None
        if not line.endswith(b"\n"):
            raise ProtocolError("event line without its end")
        return Event.from_line(line)

    def signal_group(self, signum: signal.Signals) -> None:
        # Only while the leader is not reaped: its process group id is still ours then.
        # Not race-free: the child watcher may reap the leader between this check and
        # killpg, and the pid could then in theory name another group (no pidfd here).
        # The trainer has no child processes, so nothing of its group outlives the leader.
        if self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._process.pid, signum)

    async def _drop_stdout(self) -> None:
        async with self._reading:
            while await self._stdout.read(65536):
                pass

    async def wait(self) -> int:
        # The rest of stdout is read and dropped: a paused pipe reader never sees its end,
        # and Process.wait() returns only once every pipe is closed (Python 3.12).
        drain = asyncio.create_task(self._drop_stdout())
        try:
            code = await self._process.wait()
        except asyncio.CancelledError:
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)
            raise
        for reader in (drain, self._stderr):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(reader), 1.0)
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        return code

    def stderr_tail(self) -> bytes:
        return bytes(self._tail)


class SubprocessLauncher:
    """Starts ``python -m sprut_worker.trainer run`` and writes the spec to its stdin."""

    async def launch(self, spec: TrainerSpec, env: Mapping[str, str]) -> TrainerProcess:
        process = await asyncio.create_subprocess_exec(
            *trainer_argv(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=dict(env),
            start_new_session=True,
            close_fds=True,
            limit=MAX_EVENT_BYTES + 1,
        )
        trainer = SubprocessTrainer(process)
        if process.stdin is not None:
            try:
                async with asyncio.timeout(SPEC_WRITE_TIMEOUT_S):
                    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                        process.stdin.write(spec.to_bytes())
                        await process.stdin.drain()
            except TimeoutError:
                # A trainer that does not read its spec is not started: gone before the
                # failure is reported (TimeoutError is the caller's OSError).
                process.stdin.close()
                trainer.signal_group(signal.SIGKILL)
                await trainer.wait()
                raise
            process.stdin.close()
        return trainer


# --- the run of one attempt -------------------------------------------------------------------


class EndStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class AttemptEnd:
    """How a trainer ended as the agent detected it (before the watchdog kill)."""

    status: EndStatus
    reason_code: str = ""
    failed_seq: int = 0
    detail: str = ""
    smoke: SmokeResult | None = None


async def wait_first(awaitable: asyncio.Future[Any], seconds: float, sleep: Sleep) -> bool:
    """Waits for ``awaitable`` at most ``seconds`` on the injected clock; True if it is done."""
    if awaitable.done():
        return True
    timer = asyncio.ensure_future(sleep(max(0.0, seconds)))
    try:
        await asyncio.wait({awaitable, timer}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        timer.cancel()
        await asyncio.gather(timer, return_exceptions=True)
    return awaitable.done()


def cgroup_oom_kills(
    proc: Path = Path("/proc"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """``oom_kill`` of memory.events of this process's cgroup (v2); None if not readable.

    memory.events counts the cgroup and its descendants; the agent and the
    trainer share the container's cgroup.
    """
    try:
        lines = (proc / "self" / "cgroup").read_text(encoding="ascii").splitlines()
        relative = next((line[3:] for line in lines if line.startswith("0::")), None)
        if relative is None:
            return None  # cgroup v1: no memory.events
        events = (cgroup_root / relative.lstrip("/") / "memory.events").read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None
    for line in events.splitlines():
        name, _, value = line.partition(" ")
        if name == "oom_kill" and value.strip().isdigit():
            return int(value.strip())
    return None


@dataclass
class AttemptRun:
    """Watches one trainer: STARTED on ``joined``, the end on its last line, stalls, the kill."""

    process: TrainerProcess
    plan: TrainerPlan
    monotonic: Monotonic
    sleep: Sleep
    on_started: Callable[[], None]
    on_end: Callable[[AttemptEnd], None]
    stall_grace_ms: int = TRAINER_STALL_GRACE_MS
    startup_grace_ms: int = TRAINER_STARTUP_GRACE_MS
    log: logging.Logger = _LOG
    # The cgroup's OOM kill counter (cgroup_oom_kills), read at start and at the exit.
    oom_kills: Callable[[], int | None] = cgroup_oom_kills
    # The last completed sequence number the trainer reported.
    last_seq: int = field(default=0, init=False)
    detected_at: float | None = field(default=None, init=False)
    gone_at: float | None = field(default=None, init=False)
    signals: list[tuple[signal.Signals, float]] = field(default_factory=list, init=False)
    _task: asyncio.Task[None] | None = field(default=None, init=False)
    _killer: asyncio.Task[None] | None = field(default=None, init=False)
    _waiter: asyncio.Future[int] | None = field(default=None, init=False)
    _oom_baseline: int | None = field(default=None, init=False)

    def start(self) -> None:
        self._oom_baseline = self.oom_kills()
        self._task = asyncio.create_task(self._watch(), name="sprut-attempt")

    async def done(self) -> None:
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
        if self._killer is not None:
            await asyncio.gather(self._killer, return_exceptions=True)

    async def abort(self) -> None:
        """Kills the trainer's process group within watchdog_kill_ms; reports nothing.

        Returns only when the trainer is gone (reaped), also after a detection
        (the watchdog already runs then) and when the caller is cancelled
        meanwhile (#8 CR-4): ABORTED is reported only after this.
        """
        if self._killer is None and self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self._finish_kill(self.monotonic())

    def _stall_s(self) -> float:
        return (self.plan.timeouts.collective_ms + self.stall_grace_ms) / 1000

    def _join_s(self) -> float:
        timeouts = self.plan.timeouts
        return (
            self.startup_grace_ms
            + timeouts.store_connect_ms
            + timeouts.process_group_init_ms
            + self.stall_grace_ms
        ) / 1000

    async def _watch(self) -> None:
        end = await self._observe()
        self.on_end(end)
        await self._finish_kill(
            self.detected_at if self.detected_at is not None else self.monotonic()
        )

    async def _finish_kill(self, detected_at: float) -> None:
        """Starts the kill once (from ``detected_at``) and waits for it to end.

        The kill runs in its own task that callers only shield: a cancelled
        caller still waits for it (no trainer survives a cancelled agent), and
        SIGKILL follows SIGTERM even then.
        """
        if self._killer is None:
            self._killer = asyncio.create_task(self._kill(detected_at), name="sprut-attempt-kill")
        killer = self._killer
        cancelled = False
        while not killer.done():
            try:
                await asyncio.shield(killer)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError
        killer.result()

    async def _observe(self) -> AttemptEnd:
        joined = False
        last_seq = 0
        deadline = self.monotonic() + self._join_s()
        while True:
            reader = asyncio.ensure_future(self.process.read_event())
            try:
                arrived = await wait_first(reader, deadline - self.monotonic(), self.sleep)
            except asyncio.CancelledError:
                reader.cancel()
                raise
            self.detected_at = self.monotonic()
            if not arrived:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
                if joined:
                    return self._failed(CollectiveReason.COLLECTIVE_TIMEOUT, last_seq + 1, "stall")
                return self._failed(CollectiveReason.RENDEZVOUS_TIMEOUT, 0, "not joined in time")
            try:
                event = reader.result()
            except ProtocolError as exc:
                return self._failed(CollectiveReason.TRAINER_FAILED, last_seq, str(exc))
            if event is None:
                return await self._exited(joined, last_seq)
            if event.kind == EventKind.JOINED and not joined:
                joined = True
                deadline = self.monotonic() + self._stall_s()
                self.on_started()
            elif event.kind == EventKind.PROGRESS and joined:
                if event.seq > last_seq:
                    last_seq = self.last_seq = event.seq
                    deadline = self.monotonic() + self._stall_s()
            elif event.kind == EventKind.COMPLETED and joined and event.smoke is not None:
                return self._completed(event.smoke)
            elif event.kind == EventKind.FAILED:
                reason = str(event.reason_code or CollectiveReason.TRAINER_FAILED)
                return self._failed(reason, event.seq, event.detail)
            else:
                return self._failed(
                    CollectiveReason.TRAINER_FAILED, last_seq, f"event {event.kind} out of order"
                )

    def _failed(self, reason: str, seq: int, detail: str) -> AttemptEnd:
        return AttemptEnd(EndStatus.FAILED, reason, seq, bounded_detail(detail))

    def _completed(self, smoke: SmokeResult) -> AttemptEnd:
        violations = smoke_result_verdict(self.plan.smoke, smoke)
        if violations:
            # The contract has no reason code for a smoke that ran but did not pass;
            # it is never reported as COMPLETED (open question of sprut-worker#7).
            detail = "smoke result: " + ",".join(violations)
            return self._failed(CollectiveReason.TRAINER_FAILED, smoke.final_seq, detail)
        return AttemptEnd(EndStatus.COMPLETED, smoke=smoke)

    async def _exited(self, joined: bool, last_seq: int) -> AttemptEnd:
        """The output ended without a final line: the trainer exited otherwise."""
        waiter = self._wait_task()
        if not await wait_first(waiter, 1.0, self.sleep):
            return self._failed(CollectiveReason.TRAINER_FAILED, last_seq, "output closed")
        code = waiter.result()
        seq = last_seq + 1 if joined else 0
        if code == -signal.SIGKILL and self._oom_killed():
            # A SIGKILL the agent did not send, with the cgroup's OOM kill counter raised
            # since the launch: the kernel's OOM killer (MEMORY_BUDGET, #8 CR-3).
            return self._failed(CollectiveReason.MEMORY_BUDGET, seq, "killed by the OOM killer")
        return self._failed(CollectiveReason.TRAINER_FAILED, seq, f"exited with {code}")

    def _oom_killed(self) -> bool:
        before, after = self._oom_baseline, self.oom_kills()
        return before is not None and after is not None and after > before

    def _wait_task(self) -> asyncio.Future[int]:
        if self._waiter is None:
            self._waiter = asyncio.ensure_future(self.process.wait())
        return self._waiter

    async def _kill(self, detected_at: float) -> None:
        """SIGTERM to the group, SIGKILL after half of watchdog_kill_ms; gone within it."""
        watchdog_s = self.plan.timeouts.watchdog_kill_ms / 1000
        waiter = self._wait_task()
        if not waiter.done():
            self._signal(signal.SIGTERM)
            term_until = detected_at + watchdog_s / 2
            if not await wait_first(waiter, term_until - self.monotonic(), self.sleep):
                self._signal(signal.SIGKILL)
        await waiter
        self.gone_at = self.monotonic()
        if self.gone_at - detected_at > watchdog_s:
            self.log.error(
                "trainer outlived the watchdog",
                extra={"fields": {"pid": self.process.pid, "after_s": self.gone_at - detected_at}},
            )
        tail = self.process.stderr_tail()
        if tail:
            self.log.info(
                "trainer stderr",
                extra={"fields": {"tail": tail[-2048:].decode("utf-8", "replace")}},
            )

    def _signal(self, signum: signal.Signals) -> None:
        self.signals.append((signum, self.monotonic()))
        self.process.signal_group(signum)


# --- the trainer's environment and spec ---------------------------------------------------------


def trainer_environment(
    base: Mapping[str, str],
    rank: int,
    world_size: int,
    plan: TrainerPlan,
    interface: str,
    agent_pid: int | None = None,
) -> dict[str, str]:
    """The trainer's whole environment: the base allowlist plus rank, rendezvous, interface
    and the agent's pid (default: this process), which the trainer compares with its parent."""
    env = dict(base)
    env.update(
        {
            AGENT_PID_ENV: str(os.getpid() if agent_pid is None else agent_pid),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": plan.rendezvous_ip,
            "MASTER_PORT": str(plan.rendezvous_port),
            "GLOO_SOCKET_IFNAME": interface,
        }
    )
    return env


def member_rank(plan: Mapping[str, Any], node_id: str) -> int | None:
    return next((int(m["rank"]) for m in plan["members"] if m["node_id"] == node_id), None)
