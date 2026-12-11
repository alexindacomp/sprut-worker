"""T14 through the agent: faults of the real benchmark child under the real supervisor.

The agent runs on the fake registry of test_agent.py; its profile handler is
SupervisedProfileHandler with the fake benchmark (fault injection), so each
command starts a real child process. Checked: after OOM, a hang that ignores
SIGTERM, a crash or a grandchild left behind, the agent keeps serving, the
next command still runs and is measured, no fault is ever reported OK, and no
child is left; a stop in the middle of a benchmark kills the child before
DrainNode/LeaveNode and reports nothing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sprut.v1 import registry_pb2
from sprut_worker.agent.agent import Agent, AgentOutcome
from sprut_worker.agent.commands import CommandLedger, VerifiedProfileTask, profile_task_digest
from sprut_worker.agent.profiling import SupervisedProfileHandler
from sprut_worker.agent.supervisor import Supervisor
from sprut_worker.benchmark.protocol import FakeBehaviour, FakeSpec
from tests.agent.profiles import BOOT_ID, NODE_ID, capabilities, fixture_task
from tests.agent.test_agent import AllPass, FakeClock, FakeRegistry, names, polled
from tests.agent.test_supervisor import live_children, no_live_children

OK = registry_pb2.PROFILE_STATUS_OK
FAILED = registry_pb2.PROFILE_STATUS_FAILED
CAPABILITIES = capabilities(registry_pb2.DEVICE_POLICY_CPU)


class PacedClock(FakeClock):
    """The fake clock, but each wait also yields ~5 ms of real time.

    The benchmark children take real time; without a real pause the heartbeat
    loop on the fake clock would spin through thousands of heartbeats meanwhile.
    """

    async def sleep(self, seconds: float) -> None:
        await super().sleep(seconds)
        await asyncio.sleep(0.005)


@dataclass
class FaultByRequest:
    """One SupervisedProfileHandler per fake behaviour, chosen by request_id; one supervisor."""

    behaviours: dict[str, FakeBehaviour]
    supervisor: Supervisor = field(default_factory=lambda: Supervisor(kill_grace_s=0.2))
    seen: list[str] = field(default_factory=list)

    async def run(self, command: VerifiedProfileTask) -> registry_pb2.TaskProfile:
        self.seen.append(command.request_id)
        handler = SupervisedProfileHandler(
            CAPABILITIES,
            self.supervisor,
            fake=FakeSpec(self.behaviours[command.request_id], 1000),
        )
        return await handler.run(command)


def _command(request_id: str, deadline_ms: int) -> registry_pb2.Command:
    task = fixture_task(deadline_ms=deadline_ms)
    return registry_pb2.Command(
        request_id=request_id, digest=profile_task_digest(task), profile_task=task
    )


def _agent(registry: FakeRegistry, handler: FaultByRequest, tmp_path: Path) -> Agent:
    return Agent(
        registry=registry,
        capabilities=CAPABILITIES,
        ledger=CommandLedger(tmp_path / "commands.json", BOOT_ID),
        preflight=AllPass(),
        handler=handler,
        owner_label="lab",
        clock=PacedClock().agent_clock(),
    )


def test_t14_agent_survives_benchmark_faults_and_runs_the_next_command(tmp_path: Path) -> None:
    behaviours = {
        "oom": FakeBehaviour.OOM,
        "hang": FakeBehaviour.HANG,  # ignores SIGTERM: killed after the grace period
        "crash": FakeBehaviour.CRASH,
        "orphan": FakeBehaviour.ORPHAN,
        "after": FakeBehaviour.OK,
    }
    handler = FaultByRequest(behaviours)
    before = set(live_children())  # #4 QR-5: only the children this test starts count

    async def main() -> tuple[AgentOutcome, FakeRegistry]:
        stop = asyncio.Event()
        registry = FakeRegistry(stop)
        registry.polls = [polled(_command(r, deadline_ms=1000)) for r in behaviours]
        outcome = await asyncio.wait_for(_agent(registry, handler, tmp_path).run(stop), 30)
        return outcome, registry

    outcome, registry = asyncio.run(main())

    assert outcome == AgentOutcome(state="OFFLINE")
    assert handler.seen == list(behaviours)
    reports = {r.profile.request_id: r.profile for r in registry.named("ReportProfile")}
    assert list(reports) == list(behaviours)
    assert (reports["oom"].status, reports["oom"].reason_code) == (FAILED, "MEMORY_BUDGET")
    for faulty in ("hang", "crash", "orphan"):
        assert (reports[faulty].status, reports[faulty].reason_code) == (
            FAILED,
            "BENCHMARK_FAILED",
        ), faulty
    assert all(not reports[r].series for r in ("oom", "hang", "crash", "orphan"))
    # The command after the faults is measured normally and stamped with the agent's identity.
    after = reports["after"]
    assert (after.status, after.node_id, after.boot_id) == (OK, NODE_ID, BOOT_ID)
    assert after.series[0].median_us == 1000
    assert names(registry)[-2:] == ["DrainNode", "LeaveNode"]
    assert no_live_children(ignore=before)


def test_t14_stop_in_the_middle_of_a_benchmark_kills_the_child_before_drain(
    tmp_path: Path,
) -> None:
    handler = FaultByRequest({"p1": FakeBehaviour.HANG})
    observed: dict[str, Any] = {}
    before = set(live_children())  # #4 QR-5: only the children this test starts count

    def new_children() -> list[int]:
        return [pid for pid in live_children() if pid not in before]

    async def main() -> tuple[AgentOutcome, FakeRegistry]:
        stop = asyncio.Event()
        registry = FakeRegistry(stop)
        # A deadline far away: only the stop can end the hanging child.
        registry.polls = [polled(_command("p1", deadline_ms=60000))]
        original_drain = registry.drain_node

        async def drain_node(request: Any) -> Any:
            observed["children_at_drain"] = new_children()
            return await original_drain(request)

        registry.drain_node = drain_node  # type: ignore[method-assign]

        async def stop_while_the_child_runs() -> None:
            while not new_children():
                await asyncio.sleep(0.01)
            observed["child_was_running"] = True
            stop.set()

        stopper = asyncio.create_task(stop_while_the_child_runs())
        outcome = await asyncio.wait_for(_agent(registry, handler, tmp_path).run(stop), 20)
        await stopper
        return outcome, registry

    outcome, registry = asyncio.run(main())

    assert observed["child_was_running"] is True
    assert outcome == AgentOutcome(state="OFFLINE")
    # Cancelled, not ended by its deadline: no profile at all, the child is gone before DrainNode.
    assert registry.named("ReportProfile") == []
    assert observed["children_at_drain"] == []
    assert names(registry)[-2:] == ["DrainNode", "LeaveNode"]
    assert no_live_children(ignore=before)
