"""Local multi-process tests of the trainer through the static launcher fixture (no coordinator).

T20 (fill r+1, sum N(N+1)/2), T21 (tensor schema flatten/unflatten), T22
(three processes), T25 (reordered or reshaped tensors on one rank: rejected
by digest before the first tensor all_reduce), T26 (1000 small-buffer
operations without buffer growth or sequence drift), plus the status-table
abort and the rendezvous timeout. Every rank runs in its own process on
127.0.0.1 with an ephemeral TCPStore port; every run is bounded.
"""

from __future__ import annotations

import socket
from typing import Any

import pytest
from torch._C._distributed_c10d import TCPStore

from sprut_worker.trainer import collective as coll
from sprut_worker.trainer.checks import latency_verdict, smoke_result_verdict
from sprut_worker.trainer.collective import TrainerFailure
from sprut_worker.trainer.contract import ReasonCode, Status
from sprut_worker.trainer.protocol import (
    EXIT_FAILED,
    EXIT_OK,
    EventKind,
    Fault,
    SmokeParams,
    StatusFault,
    WireSource,
    parse_plan,
)
from sprut_worker.trainer.schema import TensorSpec
from tests.trainer import launcher
from tests.trainer.launcher import MLP, RankRun

SMOKE_TIMEOUT_S = 180.0
FAIL_TIMEOUT_S = 60.0


def _smoke(plan: dict[str, Any]) -> SmokeParams:
    return parse_plan(plan).smoke


def _assert_all_failed(runs: list[RankRun], reason: ReasonCode, seq: int) -> None:
    for run in runs:
        final = run.final
        assert run.returncode == EXIT_FAILED, run.stderr[-2000:]
        assert (final.kind, final.reason_code, final.seq) == (EventKind.FAILED, reason, seq), (
            run.rank,
            final,
        )


@pytest.fixture(scope="module")
def three_ranks() -> tuple[dict[str, Any], list[RankRun]]:
    plan = launcher.plan_json(3, launcher.free_port())
    return plan, launcher.launch(launcher.specs(plan), SMOKE_TIMEOUT_S)


def test_t22_three_local_processes_complete_the_whole_sequence(
    three_ranks: tuple[dict[str, Any], list[RankRun]],
) -> None:
    plan, runs = three_ranks
    smoke = _smoke(plan)

    assert [r.rank for r in runs] == [0, 1, 2]
    for run in runs:
        assert run.returncode == EXIT_OK, run.stderr[-2000:]
        kinds = run.kinds()
        assert kinds[0] == EventKind.JOINED
        assert kinds[-1] == EventKind.COMPLETED
        assert set(kinds[1:-1]) <= {EventKind.PROGRESS}
        seqs = [e.seq for e in run.events if e.kind == EventKind.PROGRESS]
        assert seqs == sorted(seqs)
        result = run.final.smoke
        assert result is not None
        # 1441 tensor operations, last sequence number 2883, every series planned.
        assert smoke_result_verdict(smoke, result) == []
        assert (result.tensor_ops, result.final_seq) == (1441, 2883)


def test_t20_t21_every_sum_and_every_unflattened_tensor_is_exact(
    three_ranks: tuple[dict[str, Any], list[RankRun]],
) -> None:
    _, runs = three_ranks

    for run in runs:
        result = run.final.smoke
        assert result is not None
        assert (result.sum_mismatches, result.unflatten_mismatches) == (0, 0)


def test_t26_no_buffer_growth_over_the_sequence_checks(
    three_ranks: tuple[dict[str, Any], list[RankRun]],
) -> None:
    _, runs = three_ranks

    for run in runs:
        result = run.final.smoke
        assert result is not None
        # One float32 buffer of the largest size plus the 3 x 7 int64 status table.
        assert result.buffer_bytes_before == 1000000 * 4 + 3 * 7 * 8
        assert result.buffer_bytes_after == result.buffer_bytes_before
        assert result.rss_bytes_before > 0
        assert result.rss_bytes_after > 0


def test_latency_series_follow_the_report_rules(
    three_ranks: tuple[dict[str, Any], list[RankRun]],
) -> None:
    plan, runs = three_ranks
    smoke = _smoke(plan)

    for run in runs:
        result = run.final.smoke
        assert result is not None
        assert [lat.elements for lat in result.latencies] == list(smoke.buffer_elements)
        for lat in result.latencies:
            assert latency_verdict(smoke.warmup_iterations, smoke.measured_iterations, lat) is None
            assert lat.payload_bytes == lat.elements * 4
            # The loopback interface's kernel counters, never derived from the payload.
            assert lat.wire is not None
            assert (lat.wire.source, lat.wire.interface) == (
                WireSource.INTERFACE_STATISTICS,
                launcher.LOOPBACK_INTERFACE,
            )
            assert lat.wire.tx_bytes > 0


@pytest.mark.parametrize(
    "tensors",
    [
        pytest.param((MLP[1], MLP[0], MLP[2], MLP[3]), id="t25-reordered"),
        pytest.param(
            (TensorSpec("fc1.weight", "float32", (784, 128)), *MLP[1:]), id="t25-shape-changed"
        ),
    ],
)
def test_t25_another_schema_on_one_rank_fails_every_rank_before_any_tensor_collective(
    tensors: tuple[TensorSpec, ...],
) -> None:
    plan = launcher.plan_json(3, launcher.free_port())
    trainers = launcher.specs(plan)
    trainers[1] = launcher.with_fault(trainers[1], Fault(tensors=tensors))

    runs = launcher.launch(trainers, FAIL_TIMEOUT_S)

    _assert_all_failed(runs, ReasonCode.TENSOR_SCHEMA_MISMATCH, 0)
    for run in runs:
        # Never joined, no collective completed.
        assert run.kinds() == [EventKind.FAILED]


@pytest.mark.parametrize("faulty", [0, 2], ids=["rank-0-hosts-the-store", "last-rank"])
def test_t25_a_schema_difference_on_any_rank_fails_every_rank_before_any_tensor_collective(
    faulty: int,
) -> None:
    # Rank 0 hosts the TCPStore and is the reference of the comparison; the last rank
    # reads every other message first. Either way every rank must fail the same way.
    plan = launcher.plan_json(3, launcher.free_port())
    trainers = launcher.specs(plan)
    reordered = (MLP[1], MLP[0], MLP[2], MLP[3])
    trainers[faulty] = launcher.with_fault(trainers[faulty], Fault(tensors=reordered))

    runs = launcher.launch(trainers, FAIL_TIMEOUT_S)

    _assert_all_failed(runs, ReasonCode.TENSOR_SCHEMA_MISMATCH, 0)
    for run in runs:
        assert run.kinds() == [EventKind.FAILED]  # never joined: no Gloo group, no all_reduce


def test_a_nonfinite_status_aborts_every_rank_before_the_guarded_operation() -> None:
    plan = launcher.plan_json(3, launcher.free_port())
    trainers = launcher.specs(plan)
    trainers[2] = launcher.with_fault(
        trainers[2], Fault(status_at=StatusFault(seq=5, status=Status.NONFINITE))
    )

    runs = launcher.launch(trainers, FAIL_TIMEOUT_S)

    _assert_all_failed(runs, ReasonCode.NONFINITE_GRADIENT, 5)
    for run in runs:
        assert run.kinds()[0] == EventKind.JOINED


@pytest.mark.parametrize("present", [0, 1], ids=["rank-0-missing", "rank-1-missing"])
def test_a_missing_rank_is_a_rendezvous_timeout(present: int) -> None:
    timeouts = dict(launcher.TEST_TIMEOUTS, store_connect_ms=1000)
    plan = launcher.plan_json(2, launcher.free_port(), timeouts=timeouts)

    runs = launcher.launch([launcher.specs(plan)[present]], FAIL_TIMEOUT_S)

    _assert_all_failed(runs, ReasonCode.RENDEZVOUS_TIMEOUT, 0)


def test_the_tcpstore_listens_only_on_its_exact_bind_address() -> None:
    port = launcher.free_port()
    store = coll.open_store(0, "127.0.0.2", port, "127.0.0.2", 2000)
    try:
        client = TCPStore("127.0.0.2", port, None, False, coll._ms(2000))
        client.set("k", "v")
        with socket.socket() as other:
            other.settimeout(2)
            with pytest.raises(ConnectionRefusedError):
                other.connect(("127.0.0.1", port))
        assert store.get("k") == b"v"
    finally:
        del store


def test_a_tcpstore_port_in_use_fails_rank_0() -> None:
    with socket.socket() as taken:
        taken.bind((launcher.LOOPBACK, 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(TrainerFailure) as failure:
            coll.open_store(0, launcher.LOOPBACK, port, launcher.LOOPBACK, 1000)

    assert (failure.value.reason_code, failure.value.seq) == (ReasonCode.TRAINER_FAILED, 0)
