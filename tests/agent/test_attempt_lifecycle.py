"""Attempt and responder lifetimes through the CollectiveHandler, on fakes (docs 4, 7.1, 9).

Retry: a new attempt_id, a new trainer (process group) with the retry's own
plan and digest (so its own PrefixStore), and anything the earlier trainer
still writes is ignored. AbortAttempt before the trainer joined reports only
ABORTED. Probe responders end on listen_ms (tests/agent/test_network.py), on
a later NetworkProbe and on any attempt command (here).
"""

from __future__ import annotations

import asyncio
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sprut.v1 import collective_pb2
from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.agent.collectives import CollectiveHandler
from sprut_worker.agent.commands import CommandGate, CommandLedger
from sprut_worker.agent.network import Prober, ProbeResponders
from sprut_worker.trainer.collective import store_prefix
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.protocol import completed, failed, joined, progress
from tests.agent.manual_clock import ManualClock, settle
from tests.agent.test_attempts import _smoke as passing_smoke
from tests.agent.test_collectives import (
    ATTEMPT,
    BOOT,
    ME,
    PEER,
    FakeLauncher,
    FakeService,
    FixedPlan,
    Rig,
    _probe,
    abort,
    attempt_plan,
    command,
    prepare,
    start,
)
from tests.agent.test_network import ScriptedDial

RETRY = "a1000000-0000-4000-8000-000000000002"
ROUND_2 = "c0000000-0000-4000-8000-000000000002"


def run_handler(tmp_path: Path, script: Callable[[Rig], Any]) -> Rig:
    """As test_collectives.run_rig, with a prober whose every try is answered at once."""

    async def main() -> Rig:
        clock = ManualClock()
        service = FakeService()
        launcher = FakeLauncher(clock)
        handler = CollectiveHandler(
            service=service,
            node_id=ME,
            boot_id=BOOT,
            plan_source=FixedPlan(),
            responders=ProbeResponders(ME, monotonic=clock.monotonic, sleep=clock.sleep),
            prober=Prober(
                monotonic=clock.monotonic, sleep=clock.sleep, dial=ScriptedDial(clock, ["ok"])
            ),
            launcher=launcher,
            trainer_env={"PATH": "/usr/bin"},
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        ledger = CommandLedger(tmp_path / "commands.json", BOOT)
        ledger.load()
        rig = Rig(clock, service, launcher, handler, CommandGate(ledger, ME, BOOT))
        await handler.report_plan(force=True)
        await asyncio.wait_for(script(rig), 10)
        await settle()
        await handler.release()
        return rig

    return asyncio.run(main())


def _retry_digest() -> str:
    return object_hash(attempt_plan(RETRY, 2), "attempt_plan")


def test_a_retry_runs_its_own_plan_in_a_new_trainer_and_ignores_the_earlier_one(
    tmp_path: Path,
) -> None:
    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        old = rig.launcher.trainers[0]
        old.send(joined(), failed(ReasonCode.PEER_UNREACHABLE, 7, "reset"))
        await settle()
        await rig.clock.advance(5.0)
        await rig.deliver(abort())
        await rig.deliver(prepare("prep-2", attempt_id=RETRY, number=2))
        await rig.deliver(start("start-2", RETRY, _retry_digest()))
        assert rig.handler.attempt_id == RETRY  # the heartbeat names the retry
        # The earlier trainer still writes (as a late pipe would): nothing of it counts.
        old.send(progress(9), completed(passing_smoke()))
        await settle()
        new = rig.launcher.trainers[1]
        new.send(joined())
        await settle()

    rig = run_handler(tmp_path, script)

    assert rig.service.attempts() == [
        ("prep-1", "PREPARED", ""),
        ("start-1", "STARTED", ""),
        ("start-1", "FAILED", "PEER_UNREACHABLE"),
        ("abort-1", "ABORTED", ""),
        ("prep-2", "PREPARED", ""),
        ("start-2", "STARTED", ""),
    ]
    (first, _), (second, env) = rig.launcher.launched
    assert (first.plan["attempt_id"], second.plan["attempt_id"]) == (ATTEMPT, RETRY)
    assert second.plan_digest == _retry_digest() != first.plan_digest
    assert store_prefix(RETRY) != store_prefix(ATTEMPT)
    assert env["RANK"] == "1"
    assert rig.launcher.trainers[0] is not rig.launcher.trainers[1]
    assert [s for s, _ in rig.launcher.trainers[0].signals] == [signal.SIGTERM]


def test_abort_before_the_trainer_joined_reports_only_aborted(tmp_path: Path) -> None:
    async def script(rig: Rig) -> None:
        await rig.deliver(prepare())
        await rig.deliver(start())
        trainer = rig.launcher.trainers[0]
        assert await rig.deliver(abort())
        assert rig.handler.run is None
        # A join or failure the aborted trainer still wrote is not reported.
        trainer.send(joined(), failed(ReasonCode.RENDEZVOUS_TIMEOUT, 0))
        await settle()
        await rig.clock.advance(60.0)

    rig = run_handler(tmp_path, script)

    assert rig.service.attempts() == [("prep-1", "PREPARED", ""), ("abort-1", "ABORTED", "")]
    assert [s for s, _ in rig.launcher.trainers[0].signals] == [signal.SIGTERM]


# --- responder lifetime ---------------------------------------------------------------------


def _probe_round(round_id: str, probe_timeout_ms: int = 2000) -> dict[str, Any]:
    return {**_probe([ME, PEER], probe_timeout_ms=probe_timeout_ms), "round_id": round_id}


_ROUND_1 = _probe([ME, PEER])["round_id"]
CLOSERS: dict[str, Callable[[], Any]] = {
    "prepare": lambda: prepare(),
    "start-of-an-unknown-attempt": lambda: start("start-x", RETRY),
    "abort": lambda: abort(),
    "refused-probe": lambda: command(
        "probe-2", "network_probe", _probe_round(ROUND_2, probe_timeout_ms=1000)
    ),
    "probe-with-a-bad-digest": lambda: command(
        "probe-2", "network_probe", _probe_round(ROUND_2), "0" * 64
    ),
}


@pytest.mark.parametrize("closer", list(CLOSERS), ids=list(CLOSERS))
def test_responders_end_on_any_attempt_command_or_a_later_probe(
    tmp_path: Path, closer: str
) -> None:
    windows: list[Any] = []

    async def script(rig: Rig) -> None:
        assert await rig.deliver(command("probe-1", "network_probe", _probe([ME, PEER])))
        windows.append(rig.handler._responders.window)
        await rig.deliver(CLOSERS[closer]())
        windows.append(rig.handler._responders.window)

    run_handler(tmp_path, script)

    opened, after = windows
    assert opened is not None
    assert opened.round_id == _ROUND_1
    assert after is None


def test_a_later_valid_probe_replaces_the_earlier_round(tmp_path: Path) -> None:
    windows: list[Any] = []

    async def script(rig: Rig) -> None:
        await rig.deliver(command("probe-1", "network_probe", _probe([ME, PEER])))
        await rig.deliver(command("probe-2", "network_probe", _probe_round(ROUND_2)))
        windows.append(rig.handler._responders.window)

    rig = run_handler(tmp_path, script)

    assert windows[0] is not None
    assert windows[0].round_id == ROUND_2
    reports = [
        c for c in rig.service.calls if isinstance(c, collective_pb2.ReportNetworkProbeRequest)
    ]
    assert [(r.request_id, r.round_id, r.reason_code) for r in reports] == [
        ("probe-1", _ROUND_1, ""),
        ("probe-2", ROUND_2, ""),
    ]
