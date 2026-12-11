"""Formats between the node agent and the trainer child, and their bounds.

The agent starts ``python -m sprut_worker.trainer run`` in a new process
group and writes one TrainerSpec (UTF-8 JSON, at most MAX_SPEC_BYTES) to its
stdin::

    {"protocol": 1, "plan": {<AttemptPlan JSON form, kind attempt_plan>},
     "plan_digest": "<object_hash of plan>", "rank": 0,
     "tcpstore_bind_ip": "192.168.1.11", "gloo_interface": "eth0",
     "gloo_bind_ip": "192.168.1.11", "fault": null}

- ``plan`` is the AttemptPlan in its JSON form (docs/collectives.md 2 and 5.1;
  vector object-hash-attempt-plan): every field by its Protobuf name, enums
  as lowercase names, ``kind`` ``attempt_plan``. ``plan_digest`` must be its
  object_hash (the trainer recomputes it).
- ``rank`` is this PC's rank (a rank of ``plan.members``); ``world_size`` is
  the plan's.
- ``tcpstore_bind_ip``: rank 0 only, the exact bind address of its
  ``tcpstore`` endpoint (never a wildcard); empty on every other rank. The
  TCPStore listens on it at ``plan.rendezvous_port``.
- ``gloo_interface``: the NetworkPlan's ``gloo_interface``; the trainer sets
  GLOO_SOCKET_IFNAME to it.
- ``gloo_bind_ip``: the exact bind address of the NetworkPlan's ``gloo``
  endpoint. Gloo binds the address of its interface, so after the process
  group init the trainer checks that every socket it listens on is bound to
  ``gloo_bind_ip`` (or, on rank 0, ``tcpstore_bind_ip``), else TRAINER_FAILED
  (docs/collectives.md 3, exact binds).
- ``fault``: tests only, never set by the agent: ``tensors`` makes the
  trainer build another tensor list than the plan's (T25), ``status_at``
  makes it report a status code at one status collective. A spec with a
  fault is malformed unless the trainer's environment has the harness
  switch TEST_FAULTS_ENV=1, which the agent never sets (its trainer
  environment is an allowlist).

The agent also passes its own pid in AGENT_PID_ENV: the trainer compares it
with getppid() after PR_SET_PDEATHSIG, so an agent that died before the
prctl is detected (the parent is then a reaper) and the trainer stops.

The trainer writes JSON lines (Events, each at most MAX_EVENT_BYTES) to
stdout: ``joined`` once it joined the process group (TCPStore connected,
first messages equal, Gloo initialised: the agent reports STARTED),
``progress`` with the last completed sequence number (at most every
PROGRESS_INTERVAL_S while operations complete; the agent's stall detection
reads it), then exactly one final ``completed`` (with the SmokeResult) or
``failed`` (reason code, failed_seq, detail) line. Exit codes: EXIT_OK after
``completed``, EXIT_FAILED after ``failed``, EXIT_USAGE for a malformed spec
(no event). Any other end (a signal, no final line) is TRAINER_FAILED for the
agent.
"""

from __future__ import annotations

import ipaddress
import itertools
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from sprut_worker.addresses import canonical_ip
from sprut_worker.agent.canonical_json import CanonicalJsonError, object_hash
from sprut_worker.benchmark.protocol import ProtocolError, dumps, loads
from sprut_worker.trainer import contract as c
from sprut_worker.trainer.contract import ReasonCode, Status
from sprut_worker.trainer.schema import SchemaError, TensorSpec, tensor_layout

PROTOCOL_VERSION: Final = 1
# The largest AttemptPlan (1024 tensors of 8 dimensions) stays below 1 MiB.
MAX_SPEC_BYTES: Final = 2 * 1024 * 1024
# 8 series of 1000 samples of up to 20 digits, plus the rest.
MAX_EVENT_BYTES: Final = 256 * 1024
MAX_SAFE_INTEGER: Final = 2**53 - 1
MAX_HELLO_BYTES: Final = 1024
PROGRESS_INTERVAL_S: Final = 0.5

EXIT_OK: Final = 0
EXIT_USAGE: Final = 2
EXIT_FAILED: Final = 4

# The agent's pid (decimal), set by the agent in the trainer's environment.
AGENT_PID_ENV: Final = "SPRUT_AGENT_PID"
# The test harness switch that admits ``fault`` in a spec ("1"); never set by the agent.
TEST_FAULTS_ENV: Final = "SPRUT_TRAINER_TEST_FAULTS"


def trainer_argv() -> list[str]:
    """The trainer's command line (-P: no script directory on sys.path; -s: no user site)."""
    return [sys.executable, "-P", "-s", "-m", "sprut_worker.trainer", "run"]


class PlanError(ProtocolError):
    """The plan breaks a rule; ``violation``: its attempt_violations name or ``malformed``."""

    def __init__(self, violation: str) -> None:
        super().__init__(f"attempt plan: {violation}")
        self.violation = violation


# --- parsing helpers -------------------------------------------------------------------


def _int(value: Any, where: str, low: int = 0, high: int = MAX_SAFE_INTEGER) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ProtocolError(f"{where} is not an integer in {low}..{high}")
    return value


def _str(value: Any, where: str, max_chars: int = 256) -> str:
    if not isinstance(value, str) or len(value) > max_chars or not value.isprintable():
        raise ProtocolError(f"{where} is not a printable string of at most {max_chars}")
    return value


def _list(value: Any, where: str, max_items: int) -> list[Any]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ProtocolError(f"{where} is not a list of at most {max_items} items")
    return value


def _object(value: Any, where: str, names: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != names:
        raise ProtocolError(f"{where} does not have exactly the members {sorted(names)}")
    return value


def _canonical_ip(value: str) -> bool:
    return canonical_ip(value) is not None


def bounded_detail(value: str) -> str:
    """``value`` within ReportAttemptRequest.detail: printable, 256 code points, 1024 bytes."""
    clean = "".join(ch if ch.isprintable() else "?" for ch in value)[: c.MAX_DETAIL_CODE_POINTS]
    return clean.encode("utf-8")[: c.MAX_DETAIL_BYTES].decode("utf-8", "ignore")


# --- tensor schema ------------------------------------------------------------------------


def tensor_from_json(value: Any, where: str = "tensor") -> TensorSpec:
    doc = _object(value, where, {"name", "dtype", "shape"})
    shape = _list(doc["shape"], f"{where}.shape", c.MAX_DIMS + 1)
    return TensorSpec(
        _str(doc["name"], f"{where}.name", 256),
        _str(doc["dtype"], f"{where}.dtype", 16),
        tuple(_int(d, f"{where}.shape", 0) for d in shape),
    )


def tensors_from_json(value: Any, where: str) -> tuple[TensorSpec, ...]:
    items = _list(value, where, c.MAX_TENSORS + 1)
    return tuple(tensor_from_json(item, f"{where}[]") for item in items)


# --- attempt plan ---------------------------------------------------------------------


@dataclass(frozen=True)
class Timeouts:
    store_connect_ms: int
    process_group_init_ms: int
    collective_ms: int
    watchdog_kill_ms: int


@dataclass(frozen=True)
class SmokeParams:
    buffer_elements: tuple[int, ...]
    warmup_iterations: int
    measured_iterations: int
    sequence_check_ops: int
    sequence_check_elements: int


@dataclass(frozen=True)
class TrainerPlan:
    """The parts of an AttemptPlan the trainer runs on, checked by its plan-only rules."""

    run_id: str
    attempt_id: str
    world_size: int
    ranks: tuple[int, ...]
    rendezvous_ip: str
    rendezvous_port: int
    tensors: tuple[TensorSpec, ...]
    tensor_schema_hash: str
    timeouts: Timeouts
    smoke: SmokeParams
    plan_digest: str


_PLAN_MEMBERS: Final = {
    "kind",
    "schema_version",
    "run_id",
    "attempt_id",
    "attempt_number",
    "plan_version",
    "workload",
    "world_size",
    "members",
    "rendezvous_ip",
    "rendezvous_port",
    "tensor_schema",
    "tensor_schema_hash",
    "timeouts",
    "smoke",
    "preflight_round_id",
}
_MEMBER_MEMBERS: Final = {"node_id", "rank", "network_plan_hash", "selected_device"}


def _smoke(doc: Mapping[str, Any]) -> SmokeParams:
    smoke = _object(
        doc,
        "smoke",
        {
            "buffer_elements",
            "warmup_iterations",
            "measured_iterations",
            "sequence_check_ops",
            "sequence_check_elements",
        },
    )
    sizes = tuple(
        _int(n, "smoke.buffer_elements")
        for n in _list(smoke["buffer_elements"], "smoke.buffer_elements", c.MAX_BUFFER_SIZES)
    )
    return SmokeParams(
        sizes,
        _int(smoke["warmup_iterations"], "smoke.warmup_iterations"),
        _int(smoke["measured_iterations"], "smoke.measured_iterations"),
        _int(smoke["sequence_check_ops"], "smoke.sequence_check_ops"),
        _int(smoke["sequence_check_elements"], "smoke.sequence_check_elements"),
    )


def _smoke_valid(smoke: SmokeParams, schema_total: int) -> bool:
    sizes = smoke.buffer_elements
    return (
        bool(sizes)
        and all(a < b for a, b in itertools.pairwise(sizes))
        and all(1 <= n <= c.MAX_BUFFER_ELEMENTS for n in sizes)
        and schema_total in sizes
        and c.WARMUP_ITERATIONS[0] <= smoke.warmup_iterations <= c.WARMUP_ITERATIONS[1]
        and c.MEASURED_ITERATIONS[0] <= smoke.measured_iterations <= c.MEASURED_ITERATIONS[1]
        and c.SEQUENCE_CHECK_OPS[0] <= smoke.sequence_check_ops <= c.SEQUENCE_CHECK_OPS[1]
        and smoke.sequence_check_elements in sizes
    )


def parse_plan(plan: Any) -> TrainerPlan:
    """The AttemptPlan JSON form as a TrainerPlan.

    Applies, in the order of attempt_violations, the rules that need nothing
    but the plan (schema_version, workload, identity, world_size,
    members_not_sorted, ranks_invalid, selected_device, tensor_schema,
    tensor_schema_hash, timeouts, smoke) and the format of the rendezvous.
    The agent applies the full agent subset before it prepares the attempt
    (attempt_reused, not_a_member, network_plan_mismatch,
    rendezvous_not_allowed need its own records); here they are not repeated.
    Raises PlanError with the violation, ``malformed`` for a wrong shape.
    """
    try:
        doc = _object(plan, "plan", _PLAN_MEMBERS)
        if doc["kind"] != "attempt_plan":
            raise ProtocolError("plan.kind is not attempt_plan")
        schema_version = _int(doc["schema_version"], "plan.schema_version")
        workload = _str(doc["workload"], "plan.workload")
        run_id = _str(doc["run_id"], "plan.run_id")
        attempt_id = _str(doc["attempt_id"], "plan.attempt_id")
        round_id = _str(doc["preflight_round_id"], "plan.preflight_round_id")
        attempt_number = _int(doc["attempt_number"], "plan.attempt_number")
        plan_version = _int(doc["plan_version"], "plan.plan_version")
        world_size = _int(doc["world_size"], "plan.world_size")
        members = [
            _object(m, "plan.members[]", _MEMBER_MEMBERS)
            for m in _list(doc["members"], "plan.members", c.MAX_WORLD_SIZE)
        ]
        node_ids = [_str(m["node_id"], "member.node_id") for m in members]
        ranks = [_int(m["rank"], "member.rank") for m in members]
        devices = [_str(m["selected_device"], "member.selected_device") for m in members]
        _str(doc["rendezvous_ip"], "plan.rendezvous_ip", 64)
        _int(doc["rendezvous_port"], "plan.rendezvous_port", 0, 65535)
        schema = _object(doc["tensor_schema"], "plan.tensor_schema", {"tensors"})
        tensors = tensors_from_json(schema["tensors"], "plan.tensor_schema.tensors")
        schema_hash = _str(doc["tensor_schema_hash"], "plan.tensor_schema_hash", 64)
        times = _object(doc["timeouts"], "plan.timeouts", set(c.TIMEOUT_BOUNDS))
        timeouts = Timeouts(**{k: _int(times[k], f"plan.timeouts.{k}") for k in c.TIMEOUT_BOUNDS})
        smoke = _smoke(doc["smoke"])
        digest = object_hash(plan, "attempt_plan")
    except (ProtocolError, CanonicalJsonError):
        raise PlanError("malformed") from None
    if schema_version != 1:
        raise PlanError("schema_version")
    if workload != "collective_smoke":
        raise PlanError("workload")
    ids = (run_id, attempt_id, round_id)
    if not all(c.UUID_PATTERN.fullmatch(i) for i in ids) or not attempt_number or not plan_version:
        raise PlanError("identity")
    if not 2 <= world_size <= c.MAX_WORLD_SIZE or world_size != len(members):
        raise PlanError("world_size")
    if any(a >= b for a, b in itertools.pairwise(node_ids)):
        raise PlanError("members_not_sorted")
    if sorted(ranks) != list(range(world_size)):
        raise PlanError("ranks_invalid")
    if any(d != "cpu" for d in devices):
        raise PlanError("selected_device")
    try:
        layout = tensor_layout(tensors)
    except SchemaError:
        raise PlanError("tensor_schema") from None
    if layout.tensor_schema_hash != schema_hash:
        raise PlanError("tensor_schema_hash")
    for name, (low, high) in c.TIMEOUT_BOUNDS.items():
        if not low <= getattr(timeouts, name) <= high:
            raise PlanError("timeouts")
    if not _smoke_valid(smoke, layout.total_elements):
        raise PlanError("smoke")
    ip, port = doc["rendezvous_ip"], doc["rendezvous_port"]
    if not _canonical_ip(ip) or not c.MIN_PORT <= port <= 65535:
        raise PlanError("rendezvous_not_allowed")
    return TrainerPlan(
        run_id,
        attempt_id,
        world_size,
        tuple(ranks),
        ip,
        port,
        tensors,
        schema_hash,
        timeouts,
        smoke,
        digest,
    )


# --- spec ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class StatusFault:
    seq: int
    status: Status


@dataclass(frozen=True)
class Fault:
    """Test-only deviations (the agent never sets them)."""

    tensors: tuple[TensorSpec, ...] | None = None
    status_at: StatusFault | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "tensors": None if self.tensors is None else [t.to_json() for t in self.tensors],
            "status_at": None
            if self.status_at is None
            else {"seq": self.status_at.seq, "status": int(self.status_at.status)},
        }

    @classmethod
    def from_json(cls, value: Any) -> Fault:
        doc = _object(value, "fault", {"tensors", "status_at"})
        tensors = None if doc["tensors"] is None else tensors_from_json(doc["tensors"], "fault")
        status_at = None
        if doc["status_at"] is not None:
            at = _object(doc["status_at"], "fault.status_at", {"seq", "status"})
            status_at = StatusFault(
                _int(at["seq"], "fault.status_at.seq", 1),
                Status(_int(at["status"], "fault.status_at.status", 1, max(Status))),
            )
        return cls(tensors, status_at)


@dataclass(frozen=True)
class TrainerSpec:
    plan: Mapping[str, Any]
    plan_digest: str
    rank: int
    tcpstore_bind_ip: str
    gloo_interface: str
    gloo_bind_ip: str
    fault: Fault | None = None

    def to_bytes(self) -> bytes:
        return dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "plan": dict(self.plan),
                "plan_digest": self.plan_digest,
                "rank": self.rank,
                "tcpstore_bind_ip": self.tcpstore_bind_ip,
                "gloo_interface": self.gloo_interface,
                "gloo_bind_ip": self.gloo_bind_ip,
                "fault": None if self.fault is None else self.fault.to_json(),
            }
        )

    @classmethod
    def from_bytes(
        cls, raw: bytes, *, faults_allowed: bool = False
    ) -> tuple[TrainerSpec, TrainerPlan]:
        """The spec and its checked plan; ProtocolError (PlanError for the plan) otherwise.

        A ``fault`` is accepted only with ``faults_allowed`` (the test harness
        switch TEST_FAULTS_ENV): a production trainer never runs one.
        """
        doc = loads(raw, MAX_SPEC_BYTES, "spec")
        names = {
            "protocol",
            "plan",
            "plan_digest",
            "rank",
            "tcpstore_bind_ip",
            "gloo_interface",
            "gloo_bind_ip",
        }
        _object(doc, "spec", names | {"fault"})
        if doc["protocol"] != PROTOCOL_VERSION or isinstance(doc["protocol"], bool):
            raise ProtocolError("spec has another protocol version")
        plan = parse_plan(doc["plan"])
        digest = _str(doc["plan_digest"], "spec.plan_digest", 64)
        if digest != plan.plan_digest:
            raise ProtocolError("spec.plan_digest is not the object_hash of the plan")
        rank = _int(doc["rank"], "spec.rank", 0, plan.world_size - 1)
        bind_ip = _str(doc["tcpstore_bind_ip"], "spec.tcpstore_bind_ip", 64)
        if rank == 0:
            if not _canonical_ip(bind_ip) or ipaddress.ip_address(bind_ip).is_unspecified:
                raise ProtocolError("spec.tcpstore_bind_ip is not an exact address")
        elif bind_ip:
            raise ProtocolError("spec.tcpstore_bind_ip is set on a rank other than 0")
        interface = _str(doc["gloo_interface"], "spec.gloo_interface", 15)
        if not c.INTERFACE_PATTERN.fullmatch(interface):
            raise ProtocolError("spec.gloo_interface is not an interface name")
        gloo_ip = _str(doc["gloo_bind_ip"], "spec.gloo_bind_ip", 64)
        if not _canonical_ip(gloo_ip) or ipaddress.ip_address(gloo_ip).is_unspecified:
            raise ProtocolError("spec.gloo_bind_ip is not an exact address")
        if doc["fault"] is not None and not faults_allowed:
            raise ProtocolError("spec.fault is set outside the test harness")
        fault = None if doc["fault"] is None else Fault.from_json(doc["fault"])
        spec = cls(doc["plan"], digest, rank, bind_ip, interface, gloo_ip, fault)
        return spec, plan


# --- result --------------------------------------------------------------------------------


class WireSource(StrEnum):
    """WireCounterSource of collective.proto; the trainer only ever reports a named source."""

    UNSPECIFIED = "unspecified"
    INTERFACE_STATISTICS = "interface_statistics"


@dataclass(frozen=True)
class WireCounter:
    source: WireSource
    interface: str
    tx_bytes: int
    rx_bytes: int

    def to_json(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "interface": self.interface,
            "tx_bytes": self.tx_bytes,
            "rx_bytes": self.rx_bytes,
        }

    @classmethod
    def from_json(cls, value: Any) -> WireCounter:
        doc = _object(value, "wire", {"source", "interface", "tx_bytes", "rx_bytes"})
        try:
            source = WireSource(doc["source"])
        except ValueError:
            raise ProtocolError("wire.source is unknown") from None
        return cls(
            source,
            _str(doc["interface"], "wire.interface", 15),
            _int(doc["tx_bytes"], "wire.tx_bytes"),
            _int(doc["rx_bytes"], "wire.rx_bytes"),
        )


@dataclass(frozen=True)
class CollectiveLatency:
    elements: int
    payload_bytes: int
    warmup_iterations: int
    samples_us: tuple[int, ...]
    median_us: int
    p95_us: int
    wall_clock_us: int
    wire: WireCounter | None = None

    def to_json(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "elements": self.elements,
            "payload_bytes": self.payload_bytes,
            "warmup_iterations": self.warmup_iterations,
            "samples_us": list(self.samples_us),
            "median_us": self.median_us,
            "p95_us": self.p95_us,
            "wall_clock_us": self.wall_clock_us,
        }
        if self.wire is not None:
            doc["wire"] = self.wire.to_json()
        return doc

    @classmethod
    def from_json(cls, value: Any) -> CollectiveLatency:
        names = {
            "elements",
            "payload_bytes",
            "warmup_iterations",
            "samples_us",
            "median_us",
            "p95_us",
            "wall_clock_us",
        }
        if not isinstance(value, dict) or set(value) - {"wire"} != names:
            raise ProtocolError("latency does not have the expected members")
        samples = _list(value["samples_us"], "latency.samples_us", c.MEASURED_ITERATIONS[1])
        return cls(
            _int(value["elements"], "latency.elements"),
            _int(value["payload_bytes"], "latency.payload_bytes"),
            _int(value["warmup_iterations"], "latency.warmup_iterations"),
            tuple(_int(s, "latency.samples_us") for s in samples),
            _int(value["median_us"], "latency.median_us"),
            _int(value["p95_us"], "latency.p95_us"),
            _int(value["wall_clock_us"], "latency.wall_clock_us"),
            WireCounter.from_json(value["wire"]) if "wire" in value else None,
        )


@dataclass(frozen=True)
class SmokeResult:
    latencies: tuple[CollectiveLatency, ...]
    tensor_ops: int
    final_seq: int
    buffer_bytes_before: int
    buffer_bytes_after: int
    rss_bytes_before: int
    rss_bytes_after: int
    sum_mismatches: int
    unflatten_mismatches: int

    _COUNTERS = (
        "tensor_ops",
        "final_seq",
        "buffer_bytes_before",
        "buffer_bytes_after",
        "rss_bytes_before",
        "rss_bytes_after",
        "sum_mismatches",
        "unflatten_mismatches",
    )

    def to_json(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"latencies": [lat.to_json() for lat in self.latencies]}
        doc.update({name: getattr(self, name) for name in self._COUNTERS})
        return doc

    @classmethod
    def from_json(cls, value: Any) -> SmokeResult:
        doc = _object(value, "smoke", {"latencies", *cls._COUNTERS})
        latencies = _list(doc["latencies"], "smoke.latencies", c.MAX_BUFFER_SIZES)
        return cls(
            tuple(CollectiveLatency.from_json(lat) for lat in latencies),
            *(_int(doc[name], f"smoke.{name}") for name in cls._COUNTERS),
        )


# --- events -------------------------------------------------------------------------------


class EventKind(StrEnum):
    JOINED = "joined"
    PROGRESS = "progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class Event:
    kind: EventKind
    seq: int = 0
    smoke: SmokeResult | None = None
    reason_code: ReasonCode | None = None
    detail: str = ""

    def to_line(self) -> bytes:
        doc: dict[str, Any] = {"event": str(self.kind)}
        if self.kind in (EventKind.PROGRESS, EventKind.FAILED):
            doc["seq"] = self.seq
        if self.kind == EventKind.COMPLETED and self.smoke is not None:
            doc["smoke"] = self.smoke.to_json()
        if self.kind == EventKind.FAILED:
            doc["reason_code"] = str(self.reason_code)
            doc["detail"] = bounded_detail(self.detail)
        line = dumps(doc) + b"\n"
        if len(line) > MAX_EVENT_BYTES:
            raise ProtocolError("event is larger than MAX_EVENT_BYTES")
        return line

    @classmethod
    def from_line(cls, raw: bytes) -> Event:
        doc = loads(raw.rstrip(b"\n"), MAX_EVENT_BYTES, "event")
        try:
            kind = EventKind(str(doc.get("event")))
        except ValueError:
            raise ProtocolError("event kind is unknown") from None
        if kind == EventKind.JOINED:
            _object(doc, "joined", {"event"})
            return cls(kind)
        if kind == EventKind.PROGRESS:
            _object(doc, "progress", {"event", "seq"})
            return cls(kind, _int(doc["seq"], "progress.seq"))
        if kind == EventKind.COMPLETED:
            _object(doc, "completed", {"event", "smoke"})
            smoke = SmokeResult.from_json(doc["smoke"])
            return cls(kind, smoke.final_seq, smoke=smoke)
        _object(doc, "failed", {"event", "seq", "reason_code", "detail"})
        try:
            reason = ReasonCode(doc["reason_code"])
        except ValueError:
            raise ProtocolError("failed.reason_code is unknown") from None
        detail = _str(doc["detail"], "failed.detail", c.MAX_DETAIL_CODE_POINTS)
        return cls(kind, _int(doc["seq"], "failed.seq"), reason_code=reason, detail=detail)


def joined() -> Event:
    return Event(EventKind.JOINED)


def progress(seq: int) -> Event:
    return Event(EventKind.PROGRESS, seq)


def completed(smoke: SmokeResult) -> Event:
    return Event(EventKind.COMPLETED, smoke.final_seq, smoke=smoke)


def failed(reason: ReasonCode, seq: int, detail: str = "") -> Event:
    return Event(EventKind.FAILED, seq, reason_code=reason, detail=detail)


def parse_events(lines: Sequence[bytes]) -> list[Event]:
    """Every line of a trainer's stdout as an Event (ProtocolError on the first bad one)."""
    return [Event.from_line(line) for line in lines if line.strip()]
