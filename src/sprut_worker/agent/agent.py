"""The node agent: register, preflight, heartbeats and commands, drain and leave.

Lifecycle (docs/node-registry.md 4-6): RegisterNode, then ReportPreflight
with the agent-evaluated checks; while the registration lives, a heartbeat
loop and a command poll loop run side by side; a lost registration
(LEASE_EXPIRED) starts a new RegisterNode and preflight in the same boot; a
REJECTED registration or preflight stops the agent with its reason code (no
register loop); a stop request ends polling and any running command, then
DrainNode and LeaveNode. Everything blocking is injected (registry, clock,
sleep, jitter, preflight, command handler) so tests run on fakes.

With collectives (S2, docs/collectives.md 9) a third loop reports the
NetworkPlan after every registration and whenever it changes, the S2
commands go to the CollectiveHandler (an attempt runs while polling goes on),
heartbeats carry the current attempt_id, and a stop or a lost registration
kills the trainer and closes the probe responders first.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from google.protobuf.timestamp_pb2 import Timestamp

from sprut.v1 import registry_pb2
from sprut_worker.agent.commands import (
    COLLECTIVE_KINDS,
    CommandAction,
    CommandGate,
    CommandLedger,
    Decision,
    LedgerError,
    VerifiedProfileTask,
    profile_for,
    stamp_profile,
)
from sprut_worker.agent.contract import (
    HEARTBEAT_INTERVAL_MAX_MS,
    HEARTBEAT_INTERVAL_MIN_MS,
    HEARTBEAT_INTERVAL_MS,
    MAX_COMMANDS_PER_POLL,
    RETRY_BACKOFF_INITIAL_MS,
    RETRY_BACKOFF_MAX_MS,
    WIRE_CODE_PATTERN,
    AgentCheck,
    ReasonCode,
    RegistryState,
)
from sprut_worker.agent.rpc import CoordinatorUnreachable, Jitter, RpcError, Sleep, full_jitter

_LOG = logging.getLogger("sprut_worker.agent")
# How often the NetworkPlan is detected again (reported only when it changed).
NETWORK_PLAN_CHECK_S = 10.0


# --- Ports ------------------------------------------------------------------------


class Registry(Protocol):
    """The node-scoped RPCs (RegistryClient applies deadlines and retries)."""

    async def register_node(
        self, request: registry_pb2.RegisterNodeRequest
    ) -> registry_pb2.RegisterNodeResponse: ...

    async def report_preflight(
        self, request: registry_pb2.ReportPreflightRequest
    ) -> registry_pb2.ReportPreflightResponse: ...

    async def heartbeat(
        self, request: registry_pb2.HeartbeatRequest
    ) -> registry_pb2.HeartbeatResponse: ...

    async def poll_commands(
        self, request: registry_pb2.PollCommandsRequest
    ) -> registry_pb2.PollCommandsResponse: ...

    async def report_profile(
        self, request: registry_pb2.ReportProfileRequest
    ) -> registry_pb2.ReportProfileResponse: ...

    async def drain_node(
        self, request: registry_pb2.DrainNodeRequest
    ) -> registry_pb2.DrainNodeResponse: ...

    async def leave_node(
        self, request: registry_pb2.LeaveNodeRequest
    ) -> registry_pb2.LeaveNodeResponse: ...


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    detail: str = ""


class PreflightEvaluator(Protocol):
    """Evaluates the agent's preflight checks (``preflight_checks`` with evaluated_by agent).

    A check missing from the result is sent as missing, which the
    coordinator counts as failed (fail closed). ``versions`` cannot be
    returned: the coordinator evaluates it.
    """

    async def evaluate(
        self, capabilities: registry_pb2.NodeCapabilities
    ) -> Mapping[AgentCheck, CheckResult]: ...


class ProfileTaskHandler(Protocol):
    """Runs the benchmark of one verified ProfileTask (pass 2: supervisor and profiling).

    Returns the TaskProfile of any status (OK, UNSTABLE, FAILED, REJECTED); the
    agent sets its identity fields (schema_version, node_id, boot_id,
    request_id, benchmark_config_hash) and reports it. On cancellation (stop,
    lost registration) it must end every child process before it returns. An
    exception is reported as FAILED with BENCHMARK_FAILED.
    """

    async def run(self, command: VerifiedProfileTask) -> registry_pb2.TaskProfile: ...


class CollectiveCommands(Protocol):
    """The S2 side of the agent (sprut_worker.agent.collectives.CollectiveHandler)."""

    @property
    def attempt_id(self) -> str: ...

    async def report_plan(self, force: bool = False) -> None:
        """Reports the NetworkPlan when it changed; RpcError for a rejected call."""

    def registration_ended(self) -> None: ...

    async def handle(self, decision: Decision) -> bool:
        """One S2 command; True when it ran, was refused or a report was sent again."""

    async def release(self) -> None:
        """Kills the trainer and closes the responders."""


def _wall_time() -> Timestamp:
    stamp = Timestamp()
    stamp.GetCurrentTime()
    return stamp


def _since_boot_ms() -> int:
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME) // 1_000_000


@dataclass(frozen=True)
class AgentClock:
    """Time sources of the agent; tests replace every one of them."""

    monotonic: Callable[[], float] = time.monotonic
    sleep: Sleep = asyncio.sleep
    jitter: Jitter = full_jitter
    wall_time: Callable[[], Timestamp] = _wall_time
    since_boot_ms: Callable[[], int] = _since_boot_ms


class HeartbeatSequence:
    """Strictly increasing heartbeat sequence numbers for one boot.

    The coordinator accepts a sequence only above the last accepted one of
    the (node_id, boot_id); the value follows the milliseconds since boot, so
    an agent restarted within the same boot continues above its predecessor.
    """

    def __init__(self, since_boot_ms: Callable[[], int]) -> None:
        self._since_boot_ms = since_boot_ms
        self._last = 0

    def next(self) -> int:
        self._last = max(self._last + 1, self._since_boot_ms())
        return self._last


@dataclass(frozen=True)
class AgentOutcome:
    """Why the agent stopped.

    ``reason_code`` is the registry reason code to show (empty after a
    planned leave), ``state`` the last registry state the coordinator
    returned, ``error`` a local failure without a reason code (for the log).
    """

    reason_code: str = ""
    state: str = ""
    error: str = ""

    @property
    def clean(self) -> bool:
        return not self.reason_code and not self.error


class _RegistrationLost(Exception):
    """LEASE_EXPIRED: register (and preflight) again in the same boot."""


class _Rejoin(Exception):
    """The registration was left on purpose (a stale DRAINING record): register again."""


def wire_code(value: str) -> str:
    """A coordinator-sent state or reason code as the agent logs and keeps it (#4 SEC-1).

    Codes are ``[A-Z0-9_]{0,63}``; anything else is replaced by "" (never
    logged as sent: it could forge log lines or the host's outcome).
    """
    return value if WIRE_CODE_PATTERN.fullmatch(value) else ""


def heartbeat_seconds(interval_ms: int) -> float:
    """The coordinator's heartbeat interval within the agent's bounds (0: the contract's)."""
    if interval_ms <= 0:
        interval_ms = HEARTBEAT_INTERVAL_MS
    return min(max(interval_ms, HEARTBEAT_INTERVAL_MIN_MS), HEARTBEAT_INTERVAL_MAX_MS) / 1000


class _Stopped(Exception):
    def __init__(self, outcome: AgentOutcome) -> None:
        super().__init__(outcome.reason_code or outcome.error)
        self.outcome = outcome


@dataclass
class _Backoff:
    """Full-jitter exponential backoff of section 3 (initial, doubled, capped)."""

    ms: int = field(default=RETRY_BACKOFF_INITIAL_MS)

    def reset(self) -> None:
        self.ms = RETRY_BACKOFF_INITIAL_MS

    def take(self) -> float:
        seconds = self.ms / 1000
        self.ms = min(self.ms * 2, RETRY_BACKOFF_MAX_MS)
        return seconds


# --- Agent ------------------------------------------------------------------------


class Agent:
    def __init__(
        self,
        *,
        registry: Registry,
        capabilities: registry_pb2.NodeCapabilities,
        ledger: CommandLedger,
        preflight: PreflightEvaluator,
        handler: ProfileTaskHandler,
        owner_label: str = "",
        clock: AgentClock | None = None,
        log: logging.Logger = _LOG,
        collectives: CollectiveCommands | None = None,
    ) -> None:
        self._registry = registry
        self._capabilities = capabilities
        self._node_id = capabilities.node_id
        self._boot_id = capabilities.boot_id
        self._ledger = ledger
        self._gate = CommandGate(
            ledger, self._node_id, self._boot_id, capabilities.budget.max_microbatch
        )
        self._preflight = preflight
        self._handler = handler
        self._collectives = collectives
        self._owner_label = owner_label
        self._clock = clock or AgentClock()
        self._log = log
        self._sequence = HeartbeatSequence(self._clock.since_boot_ms)
        self._heartbeat_s = 0.0
        self._rejoin = _Backoff()
        self._registered = False
        self._state = ""
        # The latest report the coordinator has not acknowledged (at most one
        # command per node is outstanding); sent again on its redelivery.
        self._pending: registry_pb2.TaskProfile | None = None

    async def run(self, stop: asyncio.Event) -> AgentOutcome:
        """Runs until ``stop`` is set or the registration ends for good.

        RPC failures end in the returned outcome, never in an exception.
        """
        try:
            self._ledger.load()
        except LedgerError as exc:
            return self._finished(AgentOutcome(error=str(exc)))
        session = asyncio.create_task(self._session(), name="sprut-agent-session")
        stopped = asyncio.create_task(stop.wait(), name="sprut-agent-stop")
        try:
            await asyncio.wait({session, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            await _cancel(session, stopped)
        if session.done() and not session.cancelled():
            error = session.exception()
            if error is None:
                outcome = session.result()
            else:
                self._log.error("agent session failed", exc_info=error)
                outcome = AgentOutcome(
                    state=self._state, error=f"internal error: {type(error).__name__}"
                )
        else:
            outcome = AgentOutcome(state=self._state)  # stop requested
        if self._collectives is not None:
            await self._collectives.release()
        if self._should_release(outcome):
            outcome = await self._release(outcome)
        return self._finished(outcome)

    def _should_release(self, outcome: AgentOutcome) -> bool:
        """Drain and leave unless nothing is registered or the coordinator cannot take it.

        REJECTED holds no lease and stays unchanged (section 5); after
        AUTH_REJECTED or COORDINATOR_UNREACHABLE another call cannot succeed.
        """
        return (
            self._registered
            and outcome.state != RegistryState.REJECTED
            and outcome.reason_code
            not in (ReasonCode.AUTH_REJECTED, ReasonCode.COORDINATOR_UNREACHABLE)
        )

    def _finished(self, outcome: AgentOutcome) -> AgentOutcome:
        self._event(
            logging.INFO if outcome.clean else logging.ERROR,
            "agent stopped",
            reason_code=outcome.reason_code,
            state=outcome.state,
            error=outcome.error,
        )
        return outcome

    # Registration -------------------------------------------------------------

    async def _session(self) -> AgentOutcome:
        while True:
            try:
                await self._join()
                await self._serve()
            except _Stopped as stop:
                return stop.outcome
            except _Rejoin:
                await self._clock.sleep(self._clock.jitter(self._rejoin.take()))
            except _RegistrationLost:
                self._event(
                    logging.WARNING, "registration lost", reason_code=ReasonCode.LEASE_EXPIRED
                )
                if self._collectives is not None:
                    # The coordinator aborts the attempt (LEASE_EXPIRED); nothing of it lives on.
                    await self._collectives.release()
                    self._collectives.registration_ended()
                await self._clock.sleep(self._clock.jitter(self._rejoin.take()))

    async def _join(self) -> None:
        request = registry_pb2.RegisterNodeRequest(
            capabilities=self._capabilities, owner_label=self._owner_label
        )
        try:
            registered = await self._registry.register_node(request)
        except (RpcError, CoordinatorUnreachable) as exc:
            raise self._stopped_by(exc) from None
        self._registered = True
        state, reason = wire_code(registered.state), wire_code(registered.reason_code)
        self._state = state
        self._heartbeat_s = heartbeat_seconds(registered.heartbeat_interval_ms)
        self._event(logging.INFO, "registered", state=state, reason_code=reason)
        if state == RegistryState.REJECTED:
            raise _Stopped(AgentOutcome(reason, state))

        results = await self._preflight.evaluate(self._capabilities)
        checks = [
            registry_pb2.PreflightCheck(
                check=check, passed=results[check].passed, detail=results[check].detail
            )
            for check in AgentCheck
            if check in results
        ]
        try:
            preflight = await self._registry.report_preflight(
                registry_pb2.ReportPreflightRequest(
                    node_id=self._node_id, boot_id=self._boot_id, checks=checks
                )
            )
        except RpcError as exc:
            if exc.registration_lost:
                raise _RegistrationLost from None
            raise self._stopped_by(exc) from None
        except CoordinatorUnreachable as exc:
            raise self._stopped_by(exc) from None
        state, reason = wire_code(preflight.state), wire_code(preflight.reason_code)
        self._state = state
        self._event(
            logging.INFO if state == RegistryState.READY else logging.WARNING,
            "preflight reported",
            state=state,
            reason_code=reason,
        )
        if state == RegistryState.REJECTED:
            raise _Stopped(AgentOutcome(reason, state))
        if state == RegistryState.DRAINING:
            # A record left DRAINING by an earlier agent process of this boot (its LeaveNode
            # failed, restart within the lease) would never get work (#4 CR-1): leave it,
            # then register again (OFFLINE -> REGISTERED).
            await self._leave_stale()
            raise _Rejoin

    async def _leave_stale(self) -> None:
        request = registry_pb2.LeaveNodeRequest(node_id=self._node_id, boot_id=self._boot_id)
        try:
            left = await self._registry.leave_node(request)
        except RpcError as exc:
            if exc.registration_lost:
                return  # nothing left to leave: register again
            raise self._stopped_by(exc) from None
        except CoordinatorUnreachable as exc:
            raise self._stopped_by(exc) from None
        self._state = wire_code(left.state)
        self._event(logging.WARNING, "left a draining registration", state=self._state)

    async def _serve(self) -> None:
        heartbeats = asyncio.create_task(self._heartbeat_loop(), name="sprut-agent-heartbeat")
        polls = asyncio.create_task(self._poll_loop(), name="sprut-agent-poll")
        loops = [heartbeats, polls]
        if self._collectives is not None:
            loops.append(
                asyncio.create_task(
                    self._network_plan_loop(self._collectives), name="sprut-agent-network-plan"
                )
            )
        try:
            await asyncio.wait(loops, return_when=asyncio.FIRST_COMPLETED)
        finally:
            await _cancel(*loops)
        errors = [t.exception() for t in loops if t.done() and not t.cancelled()]
        for error in errors:
            if isinstance(error, _Stopped):
                raise error
        for error in errors:
            if error is not None:
                raise error
        raise AssertionError("the agent's loops never end on their own")

    async def _release(self, outcome: AgentOutcome) -> AgentOutcome:
        """DrainNode and LeaveNode of this boot; ``outcome`` unless they fail."""
        if not self._registered:
            return outcome
        request = {"node_id": self._node_id, "boot_id": self._boot_id}
        try:
            drained = await self._registry.drain_node(registry_pb2.DrainNodeRequest(**request))
            self._state = wire_code(drained.state)
        except CoordinatorUnreachable as exc:
            return _merge(outcome, self._stopped_by(exc).outcome)
        except RpcError as exc:
            # A lost registration has nothing to drain; LeaveNode accepts any state.
            if not exc.registration_lost:
                return _merge(outcome, self._stopped_by(exc).outcome)
        try:
            left = await self._registry.leave_node(registry_pb2.LeaveNodeRequest(**request))
        except (RpcError, CoordinatorUnreachable) as exc:
            return _merge(outcome, self._stopped_by(exc).outcome)
        self._registered = False
        self._state = wire_code(left.state)
        self._event(logging.INFO, "left", state=self._state)
        return AgentOutcome(outcome.reason_code, self._state, outcome.error)

    def _stopped_by(self, exc: RpcError | CoordinatorUnreachable) -> _Stopped:
        if isinstance(exc, CoordinatorUnreachable):
            self._event(
                logging.ERROR, "coordinator unreachable", rpc=exc.rpc, reason_code=exc.reason_code
            )
            return _Stopped(AgentOutcome(exc.reason_code, self._state))
        self._event(
            logging.ERROR,
            "rpc rejected",
            rpc=exc.rpc,
            code=exc.code.name,
            reason_code=exc.reason_code,
        )
        return _Stopped(
            AgentOutcome(
                exc.reason_code,
                self._state,
                "" if exc.reason_code else f"{exc.rpc} {exc.code.name}",
            )
        )

    # Heartbeats ---------------------------------------------------------------

    async def _heartbeat_loop(self) -> None:
        next_at = self._clock.monotonic()
        while True:
            request = registry_pb2.HeartbeatRequest(
                node_id=self._node_id,
                boot_id=self._boot_id,
                sequence=self._sequence.next(),
                attempt_id="" if self._collectives is None else self._collectives.attempt_id,
            )
            try:
                beat = await self._registry.heartbeat(request)
            except RpcError as exc:
                if exc.auth_rejected:
                    raise self._stopped_by(exc) from None
                if exc.registration_lost:
                    raise _RegistrationLost from None
                # Never retried: the next heartbeat replaces it.
                self._event(
                    logging.WARNING,
                    "heartbeat failed",
                    code=exc.code.name,
                    reason_code=exc.reason_code,
                )
            else:
                self._state = wire_code(beat.state)
                if beat.heartbeat_interval_ms:
                    self._heartbeat_s = heartbeat_seconds(beat.heartbeat_interval_ms)
                if beat.stale:
                    self._event(logging.WARNING, "heartbeat stale", sequence=request.sequence)
                else:
                    self._rejoin.reset()
            now = self._clock.monotonic()
            next_at = max(next_at + self._heartbeat_s, now)
            await self._clock.sleep(next_at - now)

    # NetworkPlan --------------------------------------------------------------

    async def _network_plan_loop(self, collectives: CollectiveCommands) -> None:
        """Reports the plan of this registration, then again whenever it changes."""
        force = True
        while True:
            try:
                await collectives.report_plan(force=force)
                force = False
            except RpcError as exc:
                if exc.auth_rejected:
                    raise self._stopped_by(exc) from None
                if exc.registration_lost:
                    raise _RegistrationLost from None
                # Answered but not taken (e.g. INVALID_ARGUMENT): logged, checked again later.
                self._event(
                    logging.WARNING,
                    "network plan rejected",
                    code=exc.code.name,
                    reason_code=exc.reason_code,
                )
            await self._clock.sleep(NETWORK_PLAN_CHECK_S)

    # Commands -----------------------------------------------------------------

    async def _poll_loop(self) -> None:
        backoff = _Backoff()
        request = registry_pb2.PollCommandsRequest(node_id=self._node_id, boot_id=self._boot_id)
        while True:
            progressed = False
            try:
                polled = await self._registry.poll_commands(request)
            except RpcError as exc:
                if exc.auth_rejected:
                    raise self._stopped_by(exc) from None
                if exc.registration_lost:
                    raise _RegistrationLost from None
                self._event(
                    logging.WARNING, "poll failed", code=exc.code.name, reason_code=exc.reason_code
                )
            else:
                if len(polled.commands) > MAX_COMMANDS_PER_POLL:
                    self._event(
                        logging.WARNING,
                        "poll response above its bounds",
                        commands=len(polled.commands),
                    )
                elif not polled.commands:
                    progressed = True
                else:
                    # A command runs to its end before the next poll (sprut-contracts#20).
                    progressed = await self._handle(polled.commands[0])
            if progressed:
                backoff.reset()
                continue
            # After an error, and after a response that only repeats commands the agent
            # does not run (the coordinator answers those at once), wait like a retry.
            await self._clock.sleep(self._clock.jitter(backoff.take()))

    async def _handle(self, command: registry_pb2.Command) -> bool:
        """Acts on one command; True when it ran, was rejected or its report was sent again."""
        try:
            decision = self._gate.accept(command)
        except LedgerError as exc:
            raise _Stopped(AgentOutcome(state=self._state, error=str(exc))) from None
        refused = decision.action in (CommandAction.REFUSE, CommandAction.CONFLICT)
        self._event(
            logging.WARNING if refused else logging.INFO,
            "command",
            request_id=decision.request_id,
            action=decision.action,
            detail=decision.detail,
        )
        if decision.payload in COLLECTIVE_KINDS:
            return await self._handle_collective(decision)
        task = decision.task
        if decision.action == CommandAction.START and task is not None:
            await self._report(await self._execute(task))
            return True
        if decision.action == CommandAction.REJECT and task is not None:
            await self._report(
                profile_for(
                    task,
                    registry_pb2.PROFILE_STATUS_REJECTED,
                    ReasonCode.INTEGRITY_MISMATCH,
                    self._clock.wall_time(),
                )
            )
            return True
        if (
            decision.action == CommandAction.IGNORE
            and self._pending is not None
            and self._pending.request_id == decision.request_id
        ):
            await self._report(self._pending)
            return True
        return False

    async def _handle_collective(self, decision: Decision) -> bool:
        if self._collectives is None:
            # This node reports no NetworkPlan, so it takes part in no round or attempt.
            return False
        try:
            return await self._collectives.handle(decision)
        except RpcError as exc:
            if exc.auth_rejected:
                raise self._stopped_by(exc) from None
            if exc.registration_lost:
                raise _RegistrationLost from None
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            # A fault of one command never ends the agent; the coordinator's deadline ends it.
            self._log.exception("collective command failed")
            return False

    async def _execute(self, task: VerifiedProfileTask) -> registry_pb2.TaskProfile:
        try:
            profile = await self._handler.run(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            self._log.exception("profile task handler failed")
            profile = profile_for(
                task,
                registry_pb2.PROFILE_STATUS_FAILED,
                ReasonCode.BENCHMARK_FAILED,
                self._clock.wall_time(),
            )
        return stamp_profile(task, profile)

    async def _report(self, profile: registry_pb2.TaskProfile) -> None:
        try:
            reported = await self._registry.report_profile(
                registry_pb2.ReportProfileRequest(profile=profile)
            )
        except CoordinatorUnreachable as exc:
            self._event(
                logging.ERROR,
                "report not delivered",
                request_id=profile.request_id,
                reason_code=exc.reason_code,
            )
            self._pending = profile
            return
        except RpcError as exc:
            self._pending = None
            if exc.auth_rejected:
                raise self._stopped_by(exc) from None
            if exc.registration_lost:
                raise _RegistrationLost from None
            self._event(
                logging.ERROR,
                "report rejected",
                request_id=profile.request_id,
                code=exc.code.name,
                reason_code=exc.reason_code,
            )
            return
        self._pending = None
        self._event(
            logging.INFO,
            "report",
            request_id=profile.request_id,
            outcome=registry_pb2.ReportOutcome.Name(reported.outcome),
        )

    def _event(self, level: int, event: str, **fields: object) -> None:
        self._log.log(
            level,
            event,
            extra={"fields": {"node_id": self._node_id, "boot_id": self._boot_id, **fields}},
        )


def _merge(outcome: AgentOutcome, failure: AgentOutcome) -> AgentOutcome:
    """The first failure wins; a clean stop takes the release failure."""
    return outcome if not outcome.clean else failure


async def _cancel(*tasks: asyncio.Task[Any]) -> None:
    """Cancels the tasks and waits for them; their own errors are read by the caller."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
