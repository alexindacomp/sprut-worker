"""The trainer spec, plan checks and events (sprut_worker.trainer.protocol), without processes."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.benchmark.protocol import ProtocolError
from sprut_worker.trainer import child
from sprut_worker.trainer.child import run
from sprut_worker.trainer.contract import ReasonCode, Status
from sprut_worker.trainer.protocol import (
    AGENT_PID_ENV,
    EXIT_USAGE,
    MAX_EVENT_BYTES,
    CollectiveLatency,
    Event,
    Fault,
    PlanError,
    SmokeResult,
    StatusFault,
    TrainerSpec,
    WireCounter,
    WireSource,
    bounded_detail,
    completed,
    failed,
    joined,
    parse_plan,
    progress,
)
from tests.trainer import launcher

PORT = 29500


def _plan(**changes: Any) -> dict[str, Any]:
    plan = launcher.plan_json(2, PORT)
    plan.update(changes)
    return plan


def _spec_bytes(plan: dict[str, Any], **changes: Any) -> bytes:
    spec = replace(launcher.specs(plan)[0], **changes)
    return spec.to_bytes()


def test_a_spec_round_trips_with_its_checked_plan() -> None:
    plan = _plan()
    fault = Fault(tensors=launcher.MLP[::-1], status_at=StatusFault(3, Status.ERROR))
    raw = _spec_bytes(plan, fault=fault)

    spec, checked = TrainerSpec.from_bytes(raw, faults_allowed=True)

    assert spec.fault == fault
    assert spec.gloo_bind_ip == "127.0.0.1"
    assert (spec.rank, spec.tcpstore_bind_ip, spec.gloo_interface) == (0, "127.0.0.1", "lo")
    assert checked.plan_digest == object_hash(plan, "attempt_plan")
    assert checked.ranks == (1, 0)
    assert checked.smoke.buffer_elements == (1, 128, 101770, 1000000)


@pytest.mark.parametrize(
    ("changes", "violation"),
    [
        pytest.param({"schema_version": 2}, "schema_version", id="schema_version"),
        pytest.param({"workload": "training"}, "workload", id="workload"),
        pytest.param({"attempt_id": "A1000000-0000-4000-8000-000000000001"}, "identity", id="id"),
        pytest.param({"attempt_number": 0}, "identity", id="attempt_number"),
        pytest.param({"world_size": 3}, "world_size", id="world_size"),
        pytest.param({"tensor_schema_hash": "0" * 64}, "tensor_schema_hash", id="schema_hash"),
        pytest.param({"rendezvous_ip": "127.000.0.1"}, "rendezvous_not_allowed", id="ip"),
        pytest.param({"rendezvous_port": 80}, "rendezvous_not_allowed", id="port"),
        pytest.param({"kind": "profile_task"}, "malformed", id="kind"),
        pytest.param({"extra": 1}, "malformed", id="extra-member"),
    ],
)
def test_plan_rules(changes: dict[str, Any], violation: str) -> None:
    with pytest.raises(PlanError) as error:
        parse_plan(_plan(**changes))

    assert error.value.violation == violation


def test_plan_member_rules() -> None:
    plan = _plan()
    plan["members"] = list(reversed(plan["members"]))
    with pytest.raises(PlanError, match="members_not_sorted"):
        parse_plan(plan)

    plan = _plan()
    plan["members"][0]["rank"] = 0
    with pytest.raises(PlanError, match="ranks_invalid"):
        parse_plan(plan)

    plan = _plan()
    plan["members"][1]["selected_device"] = "cuda:0"
    with pytest.raises(PlanError, match="selected_device"):
        parse_plan(plan)


@pytest.mark.parametrize(
    ("timeouts", "smoke"),
    [
        pytest.param({"collective_ms": 60001}, {}, id="collective-above-60s"),
        pytest.param({"watchdog_kill_ms": 90001}, {}, id="kill-above-90s"),
        pytest.param({}, {"buffer_elements": [1, 128, 1000000]}, id="no-schema-total"),
        pytest.param({}, {"buffer_elements": [128, 1, 101770]}, id="not-ascending"),
        pytest.param({}, {"measured_iterations": 99}, id="too-few-measured"),
        pytest.param({}, {"sequence_check_ops": 999}, id="too-few-checks"),
        pytest.param({}, {"sequence_check_elements": 64}, id="check-size-not-a-buffer"),
    ],
)
def test_timeout_and_smoke_bounds(timeouts: dict[str, int], smoke: dict[str, Any]) -> None:
    plan = _plan()
    plan["timeouts"].update(timeouts)
    plan["smoke"].update(smoke)

    with pytest.raises(PlanError) as error:
        parse_plan(plan)

    assert error.value.violation == ("timeouts" if timeouts else "smoke")


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"plan_digest": "0" * 64}, id="digest-not-the-plan"),
        pytest.param({"tcpstore_bind_ip": "0.0.0.0"}, id="wildcard-bind"),  # noqa: S104
        pytest.param({"tcpstore_bind_ip": ""}, id="rank-0-without-bind"),
        pytest.param({"rank": 2}, id="rank-outside-world"),
        pytest.param({"gloo_interface": "../eth0"}, id="interface-path"),
        pytest.param({"rank": 1}, id="bind-on-rank-1"),
        pytest.param({"gloo_bind_ip": ""}, id="no-gloo-bind"),
        pytest.param({"gloo_bind_ip": "0.0.0.0"}, id="wildcard-gloo-bind"),  # noqa: S104
        pytest.param({"gloo_bind_ip": "::ffff:127.0.0.1"}, id="ipv4-mapped-gloo-bind"),
        pytest.param({"gloo_bind_ip": "127.000.0.1"}, id="non-canonical-gloo-bind"),
    ],
)
def test_malformed_specs_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ProtocolError):
        TrainerSpec.from_bytes(_spec_bytes(_plan(), **changes))


def test_a_fault_is_refused_outside_the_test_harness() -> None:
    # #8 SEC-1: the fault injection only exists for the trainer tests.
    fault = Fault(tensors=launcher.MLP[::-1], status_at=None)
    raw = _spec_bytes(_plan(), fault=fault)

    with pytest.raises(ProtocolError, match="fault"):
        TrainerSpec.from_bytes(raw)
    assert TrainerSpec.from_bytes(_spec_bytes(_plan()))[0].fault is None


@pytest.mark.parametrize(
    "agent_pid",
    [
        pytest.param(None, id="missing"),
        pytest.param("x", id="not-a-pid"),
        pytest.param("4242", id="not-the-parent"),
    ],
)
def test_a_trainer_not_started_by_its_agent_fails_before_the_rendezvous(
    agent_pid: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #8 SEC-1: the parent-death signal is armed against the agent pid from the environment;
    # a mismatch (or no pid) means the agent already died, or someone else started it.
    armed: list[int] = []

    def arm(pid: int) -> bool:
        armed.append(pid)
        return False

    monkeypatch.setattr(child, "die_with_parent", arm)
    env = {"RANK": "0", "WORLD_SIZE": "2"}
    if agent_pid is not None:
        env[AGENT_PID_ENV] = agent_pid
    read, write = os.pipe()
    try:
        code = run(io.BytesIO(_spec_bytes(_plan())), write, io.StringIO(), env)
    finally:
        os.close(write)
    with os.fdopen(read, "rb") as out:
        events = out.read()

    assert code != 0
    assert b"parent-death signal not set" in events
    assert armed == ([4242] if agent_pid == "4242" else [])


def test_the_parent_death_signal_holds_only_under_the_named_parent() -> None:
    # In a child process, so the pytest process gets no parent-death signal.
    probe = (
        "import os, sys\n"
        "from sprut_worker.trainer.host import die_with_parent\n"
        "ok = die_with_parent(os.getppid()) and not die_with_parent(os.getpid())\n"
        "sys.exit(0 if ok else 3)\n"
    )
    src = Path(__file__).resolve().parents[2] / "src"
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(src)}

    done = subprocess.run([sys.executable, "-c", probe], env=env, timeout=60, check=False)  # noqa: S603

    assert done.returncode == 0


def test_a_malformed_spec_exits_with_usage_and_writes_no_event() -> None:
    read, write = os.pipe()
    stderr = io.StringIO()
    try:
        code = run(io.BytesIO(b'{"protocol": 1}'), write, stderr, {})
    finally:
        os.close(write)
    with os.fdopen(read, "rb") as out:
        assert out.read() == b""
    assert code == EXIT_USAGE
    assert "malformed spec" in stderr.getvalue()


def test_rank_and_world_size_from_the_environment_must_match_the_spec() -> None:
    read, write = os.pipe()
    stderr = io.StringIO()
    try:
        code = run(io.BytesIO(_spec_bytes(_plan())), write, stderr, {"RANK": "1"})
    finally:
        os.close(write)
        os.close(read)

    assert code == EXIT_USAGE
    assert "RANK differs" in stderr.getvalue()


def _result() -> SmokeResult:
    wire = WireCounter(WireSource.INTERFACE_STATISTICS, "eth0", 10, 20)
    latency = CollectiveLatency(128, 512, 10, tuple(range(100, 200)), 149, 194, 20000, wire)
    return SmokeResult((latency,), 1441, 2883, 4000168, 4000168, 1 << 20, 1 << 20, 0, 0)


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(joined(), id="joined"),
        pytest.param(progress(17), id="progress"),
        pytest.param(completed(_result()), id="completed"),
        pytest.param(failed(ReasonCode.PEER_UNREACHABLE, 9, "closed"), id="failed"),
    ],
)
def test_events_round_trip(event: Any) -> None:
    line = event.to_line()

    assert line.endswith(b"\n")
    assert Event.from_line(line) == event


def test_the_largest_result_fits_one_event_line() -> None:
    latency = CollectiveLatency(
        1000000, 4000000, 100, (2**53 - 1,) * 1000, 2**53 - 1, 2**53 - 1, 2**53 - 1
    )
    result = replace(_result(), latencies=(latency,) * 8)

    assert len(completed(result).to_line()) <= MAX_EVENT_BYTES


@pytest.mark.parametrize(
    "line",
    [
        b'{"event": "done"}',
        b'{"event": "progress", "seq": -1}',
        b'{"event": "failed", "seq": 1, "reason_code": "NOT_A_CODE", "detail": ""}',
        b'{"event": "joined", "extra": 1}',
        b"not json",
    ],
)
def test_malformed_events_are_protocol_errors(line: bytes) -> None:
    with pytest.raises(ProtocolError):
        Event.from_line(line)


def test_detail_is_bounded_to_the_report_field() -> None:
    detail = bounded_detail("ж" * 600 + "\n")

    assert len(detail) == 256
    assert len(detail.encode("utf-8")) <= 1024
    assert bounded_detail("a\tb") == "a?b"
