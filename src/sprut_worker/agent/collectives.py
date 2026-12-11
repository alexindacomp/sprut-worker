"""The agent side of the collective transport (docs/collectives.md 3, 4, 7.1 and 9).

CollectiveHandler acts on the S2 commands after the request_id/digest dedup
of the CommandGate and reports through CollectiveService:

- NetworkPlan: detected in the container and reported after every
  registration and whenever it changes; the current plan is what probes and
  attempt plans are checked against.
- NetworkProbe: any delivery closes the previous round's responders; a
  digest mismatch is refused with INTEGRITY_MISMATCH, a broken rule of
  ``network.probe_violations`` with NETWORK_PROBE_INVALID (no listening, no
  probing, no results); otherwise the responders open, every target is
  probed and one ReportNetworkProbe carries one result per target. The
  command runs to its end (at most probe_window_ms plus one try) before the
  next poll; the responders stay open after it until their lifetime ends.
- Attempt commands: any delivery closes open responders. PrepareAttempt,
  StartAttempt and AbortAttempt follow the AttemptBook; StartAttempt
  launches the trainer and returns at once, so polling goes on while the
  attempt runs (AbortAttempt preempts); STARTED, FAILED and COMPLETED are
  reported from the trainer's watcher.

Reports (sprut-contracts 0.10.1, docs/collectives.md 7.1, 7.2 and 9):
every ReportAttempt answers a command this agent received, with that
command's request_id, and carries the plan digest the agent received for the
attempt (PrepareAttempt Command.digest, StartAttempt plan_digest); only an
ABORTED of an attempt the agent knows from an AbortAttempt alone has an empty
digest. The coordinator redelivers a command (same request_id and digest) on
every poll until its report is recorded: a redelivery is a repeat (no new
trainer, no responder restart) that sends the command's undelivered reports
again. StartAttempt is redelivered only until STARTED is recorded, so the
reports of the trainer's watcher (STARTED, then COMPLETED or FAILED) are also
retried with backoff until delivered, until an AbortAttempt ends the attempt
or until the registration ends (#8 CR-2). An agent restarted within the boot
never adopts an earlier trainer: a repeated PrepareAttempt or StartAttempt of
an attempt this process does not know is FAILED with TRAINER_FAILED.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

from google.protobuf.message import Message

from sprut.v1 import collective_pb2
from sprut_worker.agent.attempts import (
    AgentView,
    AttemptAction,
    AttemptBook,
    AttemptEnd,
    AttemptRun,
    EndStatus,
    TrainerLauncher,
    agent_plan_violation,
    member_rank,
    trainer_environment,
)
from sprut_worker.agent.collective_contract import (
    CollectiveReason,
    CollectiveRpc,
    message_violation,
)
from sprut_worker.agent.commands import CollectiveCommand, CommandAction, Decision
from sprut_worker.agent.contract import RETRY_BACKOFF_INITIAL_MS, RETRY_BACKOFF_MAX_MS
from sprut_worker.agent.json_form import fill_message
from sprut_worker.agent.network import (
    OwnPlan,
    Prober,
    ProbeResponders,
    probe_violation,
)
from sprut_worker.agent.rpc import CoordinatorUnreachable, RpcError, Sleep
from sprut_worker.trainer.protocol import (
    PlanError,
    SmokeResult,
    TrainerSpec,
    bounded_detail,
    parse_plan,
)

_LOG = logging.getLogger("sprut_worker.agent")
# Undelivered reports kept for the redelivery of their command.
MAX_PENDING_REPORTS: Final = 16
_ATTEMPT_PAYLOADS: Final = ("prepare_attempt", "start_attempt", "abort_attempt")


@dataclass(eq=False)
class _Outbox:
    """The undelivered reports of one request_id, sent one at a time in their order.

    The reports of one attempt share the StartAttempt request_id (STARTED, then
    COMPLETED or FAILED); they are sent in that order (the agent keeps sending
    STARTED before COMPLETED), so a later report never overtakes or replaces an
    earlier undelivered one. ``ended``: the attempt was aborted, what is left
    is dropped unsent (the coordinator answers it ``stale``).
    """

    rpc: CollectiveRpc
    requests: list[Message] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ended: bool = False


class CollectiveService(Protocol):
    """CollectiveService RPCs (CollectiveClient applies deadlines and retries)."""

    async def report_network_plan(
        self, request: collective_pb2.ReportNetworkPlanRequest
    ) -> collective_pb2.ReportNetworkPlanResponse: ...

    async def report_network_probe(
        self, request: collective_pb2.ReportNetworkProbeRequest
    ) -> collective_pb2.ReportNetworkProbeResponse: ...

    async def report_attempt(
        self, request: collective_pb2.ReportAttemptRequest
    ) -> collective_pb2.ReportAttemptResponse: ...


class PlanSource(Protocol):
    async def detect(self) -> collective_pb2.NetworkPlan | None:
        """The container's current NetworkPlan, or None when it cannot be built."""

    def registration_ended(self) -> None:
        """The next registration may see another coordinator endpoint (resolve it again)."""


def smoke_message(smoke: SmokeResult) -> collective_pb2.SmokeResult:
    """The trainer's SmokeResult JSON as the Protobuf message of ReportAttempt."""
    message = collective_pb2.SmokeResult()
    fill_message(smoke.to_json(), message)
    return message


class CollectiveHandler:
    def __init__(
        self,
        *,
        service: CollectiveService,
        node_id: str,
        boot_id: str,
        plan_source: PlanSource,
        responders: ProbeResponders,
        prober: Prober,
        launcher: TrainerLauncher,
        trainer_env: Mapping[str, str],
        monotonic: Callable[[], float],
        sleep: Sleep,
        log: logging.Logger = _LOG,
    ) -> None:
        self._service = service
        self._node_id = node_id
        self._boot_id = boot_id
        self._plan_source = plan_source
        self._responders = responders
        self._prober = prober
        self._launcher = launcher
        self._trainer_env = dict(trainer_env)
        self._monotonic = monotonic
        self._sleep = sleep
        self._log = log
        self._book = AttemptBook()
        self._own: OwnPlan | None = None
        self._reported: collective_pb2.NetworkPlan | None = None
        self._run: AttemptRun | None = None
        self._run_attempt = ""
        self._pending: OrderedDict[str, _Outbox] = OrderedDict()
        # attempt_id -> the outbox of its watcher's reports while they are being delivered.
        self._watched: dict[str, _Outbox] = {}
        self._background: set[asyncio.Task[None]] = set()

    # State ------------------------------------------------------------------------

    @property
    def own_plan(self) -> OwnPlan | None:
        return self._own

    @property
    def attempt_id(self) -> str:
        """The attempt this node is part of (HeartbeatRequest.attempt_id), or ""."""
        active = self._book.active()
        return "" if active is None else active.attempt_id

    @property
    def book(self) -> AttemptBook:
        return self._book

    @property
    def run(self) -> AttemptRun | None:
        return self._run

    # NetworkPlan ------------------------------------------------------------------

    async def report_plan(self, force: bool = False) -> None:
        """Reports the detected plan when it changed (or ``force``: a new registration).

        Raises RpcError for a rejected call (the agent maps a lost registration
        or an authentication failure); an unreachable coordinator is logged and
        the plan is reported again on the next check.
        """
        plan = await self._plan_source.detect()
        if plan is None or (not force and plan == self._reported):
            return
        try:
            response = await self._service.report_network_plan(
                collective_pb2.ReportNetworkPlanRequest(plan=plan)
            )
        except CoordinatorUnreachable as exc:
            self._event(logging.WARNING, "network plan not delivered", reason_code=exc.reason_code)
            return
        own = OwnPlan.from_plan(plan)
        if response.plan_hash and response.plan_hash != own.plan_hash:
            self._event(
                logging.WARNING,
                "network plan hash differs from the coordinator's",
                plan_hash=own.plan_hash,
                coordinator_plan_hash=response.plan_hash,
            )
        self._own = own
        self._reported = plan
        self._event(
            logging.INFO if response.state != "REJECTED" else logging.WARNING,
            "network plan reported",
            state=response.state,
            reason_code=response.reason_code,
            violation=response.violation,
            plan_hash=own.plan_hash,
            gloo_interface=own.gloo_interface,
        )

    async def _detect_own_plan(self) -> None:
        """A command before the first plan report is checked against the plan detected now.

        The coordinator may still hold this boot's plan from an earlier agent
        process; the plan loop reports it again on its own.
        """
        if self._own is None:
            plan = await self._plan_source.detect()
            if plan is not None:
                self._own = OwnPlan.from_plan(plan)

    def registration_ended(self) -> None:
        """The next registration reports the plan again (with the endpoint resolved again)."""
        self._reported = None
        self._plan_source.registration_ended()

    # Commands ---------------------------------------------------------------------

    async def handle(self, decision: Decision) -> bool:
        """Acts on one S2 command; True when it ran, was refused or a report was sent again."""
        if decision.payload == "network_probe":
            return await self._network_probe(decision)
        if decision.payload in _ATTEMPT_PAYLOADS:
            return await self._attempt_command(decision)
        return False

    async def _network_probe(self, decision: Decision) -> bool:
        command = decision.collective
        if decision.action == CommandAction.IGNORE:
            return await self._resend(decision.request_id)
        if decision.action not in (CommandAction.START, CommandAction.REJECT) or command is None:
            if decision.action == CommandAction.REFUSE:
                # Never run; a later NetworkProbe still ends the previous round's responders.
                await self._responders.close()
            return False
        await self._responders.close()
        probe: Mapping[str, Any] = command.document
        round_id = str(probe["round_id"])
        if decision.action == CommandAction.REJECT:
            await self._report_probe(command, round_id, CollectiveReason.INTEGRITY_MISMATCH)
            return True
        await self._detect_own_plan()
        violation = probe_violation(self._own, self._node_id, probe)
        if violation is not None or self._own is None:
            self._event(
                logging.WARNING,
                "network probe refused",
                request_id=command.request_id,
                round_id=round_id,
                violation=violation,
            )
            await self._report_probe(command, round_id, CollectiveReason.NETWORK_PROBE_INVALID)
            return True
        await self._responders.open(round_id, int(probe["listen_ms"]), self._own)
        results = await self._prober.run(round_id, self._node_id, list(probe["targets"]))
        await self._report_probe(command, round_id, "", [r.to_proto() for r in results])
        return True

    async def _report_probe(
        self,
        command: CollectiveCommand,
        round_id: str,
        reason_code: str,
        results: list[collective_pb2.ProbeResult] | None = None,
    ) -> None:
        request = collective_pb2.ReportNetworkProbeRequest(
            node_id=self._node_id,
            boot_id=self._boot_id,
            request_id=command.request_id,
            round_id=round_id,
            results=results or [],
            reason_code=reason_code,
        )
        await self._send(CollectiveRpc.REPORT_NETWORK_PROBE, command.request_id, request, True)

    async def _attempt_command(self, decision: Decision) -> bool:
        # Any attempt command ends the responders, so the rank 0 TCPStore never meets one.
        await self._responders.close()
        command = decision.collective
        if command is None:
            return False
        if decision.action == CommandAction.IGNORE:
            return await self._repeated(decision, command)
        if decision.action == CommandAction.REJECT:
            return await self._integrity_mismatch(command)
        if decision.action != CommandAction.START:
            return False
        if command.payload == "prepare_attempt":
            return await self._prepare(command)
        if command.payload == "start_attempt":
            return await self._start(command)
        return await self._abort(command)

    async def _prepare(self, command: CollectiveCommand) -> bool:
        plan: Mapping[str, Any] = command.document
        attempt_id = str(plan["attempt_id"])
        run_id = str(plan["run_id"])
        await self._detect_own_plan()
        own = self._own

        def check() -> Any:
            view = AgentView(
                self._node_id,
                "" if own is None else own.plan_hash,
                () if own is None else own.allowed_prefixes,
                self._book.previous(run_id),
                None if own is None else own.tcpstore,
            )
            return agent_plan_violation(plan, view)

        action, violation = self._book.prepare(
            attempt_id,
            command.digest,
            check,
            run_id=run_id,
            attempt_number=int(plan["attempt_number"]),
            plan=plan,
            request_id=command.request_id,
        )
        self._event(
            logging.INFO,
            "prepare attempt",
            request_id=command.request_id,
            attempt_id=attempt_id,
            action=action,
            violation=None if violation is None else violation.violation,
        )
        if action == AttemptAction.PREPARE:
            await self._report_attempt(
                command, run_id, attempt_id, collective_pb2.ATTEMPT_REPORT_STATUS_PREPARED
            )
        elif action == AttemptAction.REJECT_INVALID and violation is not None:
            await self._report_attempt(
                command,
                run_id,
                attempt_id,
                collective_pb2.ATTEMPT_REPORT_STATUS_REJECTED,
                reason_code=violation.reason_code,
                detail=violation.violation,
            )
        elif action == AttemptAction.REJECT_CONFLICT:
            await self._report_attempt(
                command,
                run_id,
                attempt_id,
                collective_pb2.ATTEMPT_REPORT_STATUS_REJECTED,
                reason_code=CollectiveReason.PLAN_CONFLICT,
                detail="another attempt is active or the attempt_id is known",
            )
        else:
            return False
        return True

    async def _start(self, command: CollectiveCommand) -> bool:
        start = command.document
        attempt_id = str(start["attempt_id"])
        run_id = str(start["run_id"])
        action = self._book.start(attempt_id)
        self._event(
            logging.INFO,
            "start attempt",
            request_id=command.request_id,
            attempt_id=attempt_id,
            action=action,
        )
        if action == AttemptAction.FAIL_UNKNOWN:
            self._book.forget_unknown(attempt_id, str(start["plan_digest"]))
            await self._report_attempt(
                command,
                run_id,
                attempt_id,
                collective_pb2.ATTEMPT_REPORT_STATUS_FAILED,
                reason_code=CollectiveReason.STALE_ATTEMPT,
                detail="attempt not prepared",
            )
            return True
        if action != AttemptAction.LAUNCH:
            return False
        record = self._book.get(attempt_id)
        if record is None or record.plan is None:  # pragma: no cover - LAUNCH needs a record
            return False
        if (
            record.digest is None
            or record.digest != start["plan_digest"]
            or record.run_id != run_id
        ):
            self._book.failure(attempt_id)
            await self._report_attempt(
                command,
                run_id,
                attempt_id,
                collective_pb2.ATTEMPT_REPORT_STATUS_FAILED,
                reason_code=CollectiveReason.PLAN_CONFLICT,
                detail="plan_digest is not the prepared plan's",
            )
            return True
        await self._launch(command, record.plan, record.digest)
        return True

    async def _launch(
        self, command: CollectiveCommand, plan: Mapping[str, Any], digest: str
    ) -> None:
        attempt_id = str(plan["attempt_id"])
        run_id = str(plan["run_id"])
        own = self._own
        rank = member_rank(plan, self._node_id)
        try:
            trainer_plan = parse_plan(dict(plan))
        except PlanError:  # pragma: no cover - the plan passed the same rules on PrepareAttempt
            trainer_plan = None
        if own is None or rank is None or trainer_plan is None or not own.gloo_bind_ip:
            self._book.failure(attempt_id)
            await self._report_attempt(
                command,
                run_id,
                attempt_id,
                collective_pb2.ATTEMPT_REPORT_STATUS_FAILED,
                reason_code=CollectiveReason.TRAINER_FAILED,
                detail="no network plan or rank for the trainer",
            )
            return
        spec = TrainerSpec(
            plan,
            digest,
            rank,
            own.tcpstore_bind_ip if rank == 0 else "",
            own.gloo_interface,
            own.gloo_bind_ip,
        )
        env = trainer_environment(
            self._trainer_env, rank, trainer_plan.world_size, trainer_plan, own.gloo_interface
        )
        await self._stop_trainer()  # one trainer per PC: a dying one is gone first
        try:
            process = await self._launcher.launch(spec, env)
        except OSError as exc:
            self._book.failure(attempt_id)
            await self._report_attempt(
                command,
                run_id,
                attempt_id,
                collective_pb2.ATTEMPT_REPORT_STATUS_FAILED,
                reason_code=CollectiveReason.TRAINER_FAILED,
                detail=f"trainer not started: {type(exc).__name__}",
            )
            return

        def started() -> None:
            self._background_report(
                command, run_id, attempt_id, collective_pb2.ATTEMPT_REPORT_STATUS_STARTED
            )

        def ended(end: AttemptEnd) -> None:
            self._attempt_ended(command, run_id, attempt_id, end)

        run = AttemptRun(
            process,
            trainer_plan,
            self._monotonic,
            self._sleep,
            on_started=started,
            on_end=ended,
            log=self._log,
        )
        self._run, self._run_attempt = run, attempt_id
        self._event(
            logging.INFO, "trainer launched", attempt_id=attempt_id, rank=rank, pid=process.pid
        )
        run.start()

    def _attempt_ended(
        self, command: CollectiveCommand, run_id: str, attempt_id: str, end: AttemptEnd
    ) -> None:
        if self._book.failure(attempt_id) != AttemptAction.FAIL:
            return  # aborted meanwhile: AbortAttempt reports ABORTED
        if end.status == EndStatus.COMPLETED and end.smoke is not None:
            smoke = smoke_message(end.smoke)
            if message_violation(smoke) is None:
                self._background_report(
                    command,
                    run_id,
                    attempt_id,
                    collective_pb2.ATTEMPT_REPORT_STATUS_COMPLETED,
                    smoke=smoke,
                )
                return
            end = AttemptEnd(
                EndStatus.FAILED, CollectiveReason.TRAINER_FAILED, 0, "smoke outside its bounds"
            )
        self._event(
            logging.WARNING,
            "attempt failed",
            attempt_id=attempt_id,
            reason_code=end.reason_code,
            failed_seq=end.failed_seq,
            detail=end.detail,
        )
        self._background_report(
            command,
            run_id,
            attempt_id,
            collective_pb2.ATTEMPT_REPORT_STATUS_FAILED,
            reason_code=end.reason_code,
            failed_seq=end.failed_seq,
            detail=end.detail,
        )

    async def _abort(self, command: CollectiveCommand) -> bool:
        abort = command.document
        attempt_id = str(abort["attempt_id"])
        action = self._book.abort(attempt_id)
        self._event(
            logging.INFO,
            "abort attempt",
            request_id=command.request_id,
            attempt_id=attempt_id,
            action=action,
            reason_code=abort["reason_code"],
        )
        # The watcher's undelivered reports of the attempt are stale now: not retried.
        watched = self._watched.get(attempt_id)
        if watched is not None:
            watched.ended = True
        # A trainer of this attempt is gone before ABORTED, also when it is still being
        # killed after a detected failure (the watchdog of that failure runs on).
        await self._stop_trainer(attempt_id)
        await self._report_attempt(
            command,
            str(abort["run_id"]),
            attempt_id,
            collective_pb2.ATTEMPT_REPORT_STATUS_ABORTED,
        )
        return True

    async def _stop_trainer(self, attempt_id: str | None = None) -> None:
        run = self._run
        if run is None or (attempt_id is not None and self._run_attempt != attempt_id):
            return
        await run.abort()
        self._run, self._run_attempt = None, ""

    async def _integrity_mismatch(self, command: CollectiveCommand) -> bool:
        """The payload does not match its digest: never run (docs/node-registry.md 6)."""
        document = command.document
        attempt_id = str(document["attempt_id"])
        run_id = str(document["run_id"])
        if command.payload == "abort_attempt":
            # AbortAttempt has no report for a refusal; the coordinator's abort deadline ends it.
            self._event(logging.WARNING, "abort attempt refused", attempt_id=attempt_id)
            return False
        if command.payload == "prepare_attempt":
            self._book.forget_unknown(attempt_id, command.digest)
            status = collective_pb2.ATTEMPT_REPORT_STATUS_REJECTED
        else:
            self._book.end_prepared(attempt_id)
            self._book.forget_unknown(attempt_id, str(document["plan_digest"]))
            status = collective_pb2.ATTEMPT_REPORT_STATUS_FAILED
        await self._report_attempt(
            command,
            run_id,
            attempt_id,
            status,
            reason_code=CollectiveReason.INTEGRITY_MISMATCH,
            detail="payload does not match its digest",
        )
        return True

    async def _repeated(self, decision: Decision, command: CollectiveCommand) -> bool:
        """A redelivered attempt command: its report again, or an attempt of an earlier agent."""
        if self.undelivered(decision.request_id):
            return await self._resend(decision.request_id)
        document = command.document
        attempt_id = str(document["attempt_id"])
        if self._book.get(attempt_id) is not None:
            return False
        run_id = str(document["run_id"])
        self._book.forget_unknown(attempt_id, self._received_digest(command, attempt_id))
        if command.payload == "abort_attempt":
            status = collective_pb2.ATTEMPT_REPORT_STATUS_ABORTED
            reason = ""
        else:
            # Delivered to an earlier agent process: its trainer is gone (never adopted).
            status = collective_pb2.ATTEMPT_REPORT_STATUS_FAILED
            reason = CollectiveReason.TRAINER_FAILED
        await self._report_attempt(
            command,
            run_id,
            attempt_id,
            status,
            reason_code=reason,
            detail="unknown to this agent process" if reason else "",
        )
        return True

    # Reports ----------------------------------------------------------------------

    def _received_digest(self, command: CollectiveCommand, attempt_id: str) -> str:
        """The attempt's plan digest as this agent received it (docs/collectives.md 7.1).

        PrepareAttempt: its Command.digest (the agent recomputed it before
        PREPARED); StartAttempt: its plan_digest; AbortAttempt carries none:
        the digest of an earlier PrepareAttempt or StartAttempt of the attempt,
        empty only when the agent never received one.
        """
        if command.payload == "prepare_attempt":
            return command.digest
        if command.payload == "start_attempt":
            return str(command.document["plan_digest"])
        record = self._book.get(attempt_id)
        return "" if record is None or record.digest is None else record.digest

    def _attempt_request(
        self,
        command: CollectiveCommand,
        run_id: str,
        attempt_id: str,
        status: collective_pb2.AttemptReportStatus.ValueType,
        *,
        reason_code: str = "",
        failed_seq: int = 0,
        detail: str = "",
        smoke: collective_pb2.SmokeResult | None = None,
    ) -> collective_pb2.ReportAttemptRequest:
        """The report answering ``command`` (its request_id) with the received plan digest."""
        plan_digest = self._received_digest(command, attempt_id)
        request = collective_pb2.ReportAttemptRequest(
            node_id=self._node_id,
            boot_id=self._boot_id,
            request_id=command.request_id,
            run_id=run_id,
            attempt_id=attempt_id,
            status=status,
            reason_code=str(reason_code),
            plan_digest=plan_digest,
            failed_seq=failed_seq,
            detail=bounded_detail(detail),
        )
        if smoke is not None:
            request.smoke.CopyFrom(smoke)
        return request

    async def _report_attempt(
        self,
        command: CollectiveCommand,
        run_id: str,
        attempt_id: str,
        status: collective_pb2.AttemptReportStatus.ValueType,
        **fields: Any,
    ) -> None:
        request = self._attempt_request(command, run_id, attempt_id, status, **fields)
        await self._send(CollectiveRpc.REPORT_ATTEMPT, command.request_id, request, True)

    def _background_report(
        self,
        command: CollectiveCommand,
        run_id: str,
        attempt_id: str,
        status: collective_pb2.AttemptReportStatus.ValueType,
        **fields: Any,
    ) -> None:
        """A report from the trainer's watcher: never raises into it.

        It is queued now, behind any undelivered report of the same attempt,
        and sent in order by a task (STARTED before COMPLETED or FAILED) that
        retries until it is delivered (_deliver_until_done).
        """
        request = self._attempt_request(command, run_id, attempt_id, status, **fields)
        outbox = self._outbox(CollectiveRpc.REPORT_ATTEMPT, command.request_id)
        outbox.requests.append(request)
        self._watched[attempt_id] = outbox
        task = asyncio.create_task(
            self._deliver_until_done(attempt_id, outbox), name="sprut-attempt-report"
        )
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _deliver_until_done(self, attempt_id: str, outbox: _Outbox) -> None:
        """Sends the watcher's reports until every one is delivered or the attempt is aborted.

        The coordinator redelivers StartAttempt only until its first report
        (STARTED) is recorded (docs/collectives.md 7.2), so an undelivered
        COMPLETED or FAILED is never asked for again: it is retried here with
        the S1 backoff (initial, doubled, capped) after each unreachable round
        of the client's own retries (#8 CR-2). An AbortAttempt of the attempt
        ends the retries (``ended``); the end of the registration cancels this
        task (release).
        """
        backoff_ms = RETRY_BACKOFF_INITIAL_MS
        try:
            while not await self._flush(outbox, False):
                await self._sleep(backoff_ms / 1000)
                backoff_ms = min(backoff_ms * 2, RETRY_BACKOFF_MAX_MS)
        finally:
            if self._watched.get(attempt_id) is outbox and not outbox.requests:
                del self._watched[attempt_id]

    async def _send(
        self, rpc: CollectiveRpc, request_id: str, request: Message, raises: bool
    ) -> None:
        """Queues ``request`` behind the undelivered reports of ``request_id`` and sends them."""
        outbox = self._outbox(rpc, request_id)
        outbox.requests.append(request)
        await self._flush(outbox, raises)

    def undelivered(self, request_id: str) -> tuple[Message, ...]:
        """The reports of ``request_id`` not yet delivered, in the order they are sent."""
        outbox = self._pending.get(request_id)
        return () if outbox is None else tuple(outbox.requests)

    def _outbox(self, rpc: CollectiveRpc, request_id: str) -> _Outbox:
        outbox = self._pending.get(request_id)
        if outbox is None:
            outbox = self._pending[request_id] = _Outbox(rpc)
        self._pending.move_to_end(request_id)
        retried = list(self._watched.values())
        while len(self._pending) > MAX_PENDING_REPORTS:
            # The oldest idle request_id goes first, one with nothing left to send before.
            # A watcher's outbox is never evicted while its reports are being retried.
            idle = [
                k
                for k, o in self._pending.items()
                if not o.lock.locked() and o is not outbox and all(o is not r for r in retried)
            ]
            victim = next((k for k in idle if not self._pending[k].requests), None)
            if victim is None and idle:
                victim = idle[0]
                self._event(logging.ERROR, "undelivered report dropped", request_id=victim)
            if victim is None:
                break
            del self._pending[victim]
        return outbox

    async def _flush(self, outbox: _Outbox, raises: bool) -> bool:
        """Sends the queued reports of ``outbox`` one at a time; stops at an unreachable one.

        A delivered or rejected report leaves the queue; an undelivered one stays
        first, so the reports after it wait for the next flush (a redelivery, the
        next report of the attempt or the watcher's retry). True when nothing is
        left to send (an ended outbox drops what is left).
        """
        async with outbox.lock:
            while outbox.requests and not outbox.ended:
                request = outbox.requests[0]
                request_id = str(getattr(request, "request_id", ""))
                try:
                    delivered = await self._deliver(outbox.rpc, request_id, request, raises)
                except RpcError:
                    outbox.requests.pop(0)
                    raise
                if not delivered:
                    return False
                outbox.requests.pop(0)
            if outbox.ended and outbox.requests:
                self._event(
                    logging.INFO,
                    "reports of an aborted attempt not sent",
                    request_id=str(getattr(outbox.requests[0], "request_id", "")),
                    reports=len(outbox.requests),
                )
                outbox.requests.clear()
            return True

    async def _deliver(
        self, rpc: CollectiveRpc, request_id: str, request: Message, raises: bool
    ) -> bool:
        """One call; False when the coordinator was unreachable (the report stays queued)."""
        try:
            if isinstance(request, collective_pb2.ReportAttemptRequest):
                response: Any = await self._service.report_attempt(request)
            elif isinstance(request, collective_pb2.ReportNetworkProbeRequest):
                response = await self._service.report_network_probe(request)
            else:  # pragma: no cover - only the two reports are sent here
                raise TypeError(type(request).__name__)
        except CoordinatorUnreachable as exc:
            self._event(
                logging.ERROR,
                "report not delivered",
                rpc=rpc,
                request_id=request_id,
                reason_code=exc.reason_code,
            )
            return False
        except RpcError as exc:
            self._event(
                logging.ERROR,
                "report rejected",
                rpc=rpc,
                request_id=request_id,
                code=exc.code.name,
                reason_code=exc.reason_code,
            )
            if raises and (exc.auth_rejected or exc.registration_lost):
                raise
            return True
        self._event(
            logging.INFO,
            "report",
            rpc=rpc,
            request_id=request_id,
            outcome=collective_pb2.CollectiveReportOutcome.Name(response.outcome),
            state=getattr(response, "state", ""),
        )
        return True

    async def _resend(self, request_id: str) -> bool:
        """A redelivered command: its undelivered reports again, in order."""
        outbox = self._pending.get(request_id)
        if outbox is None or not outbox.requests:
            return False
        if not outbox.lock.locked():  # else they are being sent right now
            await self._flush(outbox, True)
        return True

    # End --------------------------------------------------------------------------

    async def release(self) -> None:
        """Kills the trainer (within its watchdog), closes the responders, ends every attempt.

        Called when the agent stops or loses its registration: the coordinator
        aborts the attempt then (LEASE_EXPIRED), and no trainer outlives it.
        """
        self._book.end_all()
        await self._stop_trainer()
        await self._responders.close()
        tasks = list(self._background)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._watched.clear()

    def _event(self, level: int, event: str, **fields: object) -> None:
        self._log.log(
            level,
            event,
            extra={"fields": {"node_id": self._node_id, "boot_id": self._boot_id, **fields}},
        )
