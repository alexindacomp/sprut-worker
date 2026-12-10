"""request_id dedup across an agent restart in the same boot, and a fail-closed ledger (§6).

Each run is a new Agent with a new CommandLedger on the same file and boot_id,
as after a restart of the agent process: the redelivery of a command the
previous run received is never executed again, whatever happened to it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.agent.test_agent import FakeRegistry, Handler, command, polled, run_agent


def test_redelivered_command_is_not_run_again_after_a_restart_in_the_same_boot(
    tmp_path: Path,
) -> None:
    first = Handler()

    def deliver_p1(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1"))]

    _, before, _ = run_agent(tmp_path, deliver_p1, handler=first)
    second = Handler()

    def redeliver_p1_then_p2(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1")), polled(command("p2"))]

    outcome, after, _ = run_agent(tmp_path, redeliver_p1_then_p2, handler=second)

    assert [c.request_id for c in first.seen] == ["p1"]
    assert [r.profile.request_id for r in before.named("ReportProfile")] == ["p1"]
    assert outcome.clean
    assert [c.request_id for c in second.seen] == ["p2"]
    assert [r.profile.request_id for r in after.named("ReportProfile")] == ["p2"]


def test_command_interrupted_by_a_stop_is_not_run_again_after_the_restart(
    tmp_path: Path,
) -> None:
    interrupted = Handler("block")

    def deliver_and_stop(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1"))]
        r.stop_after_heartbeats = 3

    run_agent(tmp_path, deliver_and_stop, handler=interrupted)
    restarted = Handler()

    def redeliver(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1"))]

    outcome, registry, _ = run_agent(tmp_path, redeliver, handler=restarted)

    assert interrupted.cancelled
    assert outcome.clean
    # Recorded before it started: the redelivery is ignored, never measured twice.
    assert restarted.seen == []
    assert registry.named("ReportProfile") == []


def test_request_id_redelivered_with_another_digest_after_restart_is_not_run(
    tmp_path: Path,
) -> None:
    def deliver_p1(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1"))]

    run_agent(tmp_path, deliver_p1)
    restarted = Handler()

    def conflicting(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1", digest="2" * 64))]

    _, registry, _ = run_agent(tmp_path, conflicting, handler=restarted)

    assert restarted.seen == []
    assert registry.named("ReportProfile") == []


def test_symlinked_ledger_stops_before_any_call(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("{}", encoding="utf-8")
    (tmp_path / "commands.json").symlink_to(elsewhere)

    outcome, registry, _ = run_agent(tmp_path, lambda r: None)

    assert outcome.error
    assert not outcome.clean
    assert registry.calls == []
    assert elsewhere.read_text(encoding="utf-8") == "{}"


def test_command_that_cannot_be_recorded_is_never_run(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    state.chmod(0o500)  # the ledger file cannot be written
    if os.access(state, os.W_OK):  # pragma: no cover - only as root
        pytest.skip("the test user can write a read-only directory (root)")
    handler = Handler()

    def deliver(r: FakeRegistry) -> None:
        r.polls = [polled(command("p1"))]

    try:
        outcome, registry, _ = run_agent(state, deliver, handler=handler)
    finally:
        state.chmod(0o700)

    assert handler.seen == []
    assert registry.named("ReportProfile") == []
    assert outcome.error
    assert not outcome.clean
    assert not (state / "commands.json").exists()
