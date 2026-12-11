"""The smoke sequence of one rank against a simulated world (docs/collectives.md 6, 8; T26).

SmokeRunner runs as rank 0 of three; a fake collective plays the two peers:
the float buffer gets the sum every rank would contribute (rank r holds r+1,
so rank 0's values times N(N+1)/2), the status table gets the peers' rows
(equal to rank 0's unless a test makes one differ). The clock advances only
inside the collectives, so latencies are exact; the interface counters are
scripted. Covers what the multi-process run cannot observe: the identity of
the communication buffers over 1000+ operations, the exact sequence of
collectives, the stop before the guarded operation on a drifted peer, and
how latency and wire bytes are computed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
import torch

from sprut_worker.trainer.checks import (
    Phase,
    latency_verdict,
    smoke_counts,
    smoke_result_verdict,
    smoke_steps,
)
from sprut_worker.trainer.collective import TrainerFailure
from sprut_worker.trainer.contract import STATUS_FIELDS, ReasonCode
from sprut_worker.trainer.protocol import SmokeParams, SmokeResult, WireSource, parse_plan
from sprut_worker.trainer.schema import tensor_layout
from sprut_worker.trainer.smoke import SmokeRunner
from tests.trainer import launcher

WORLD = 3
RANK = 0
STATUS_NS = 7_000
WARMUP_NS = 1_000_000
INTERFACE = "eth-qa"
PLAN = parse_plan(launcher.plan_json(WORLD, 29500))
SMOKE = PLAN.smoke
LAYOUT = tensor_layout(PLAN.tensors)
STEPS, FINAL_SEQ = smoke_steps(SMOKE, LAYOUT.total_elements)
BY_REDUCE_SEQ = {step.reduce_seq: step for step in STEPS}
COLUMN = {name: i for i, name in enumerate(STATUS_FIELDS)}


def measured_us(size_index: int, iteration: int) -> int:
    """A known series per buffer size: a permutation of 1..100 times (size_index + 1)."""
    return ((iteration * 37) % 100 + 1) * (size_index + 1)


@dataclass
class Call:
    seq: int
    dtype: torch.dtype
    storage: int
    elements: int


@dataclass
class World:
    """The observer and the collective of rank 0, with the peers simulated."""

    now_ns: int = 0
    seq: int = 0
    events: list[tuple[str, int]] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    # (status seq, status field, delta): a peer's row differs from rank 0's there.
    drift: tuple[int, str, int] | None = None
    # (all_reduce seq, element index, delta): one element of the summed buffer is wrong there.
    corrupt: tuple[int, int, float] | None = None
    _measured: dict[int, int] = field(default_factory=dict)

    def begin(self, seq: int) -> None:
        self.events.append(("begin", seq))
        self.seq = seq

    def done(self, seq: int) -> None:
        self.events.append(("done", seq))

    def all_reduce(self, tensor: torch.Tensor) -> None:
        self.calls.append(
            Call(self.seq, tensor.dtype, tensor.untyped_storage().data_ptr(), tensor.numel())
        )
        if tensor.dtype == torch.int64:
            own = tensor[RANK].clone()
            for peer in range(WORLD):
                if peer != RANK:
                    tensor[peer] = own
            if self.drift is not None and self.drift[0] == self.seq:
                _, name, delta = self.drift
                tensor[WORLD - 1, COLUMN[name]] += delta
            self.now_ns += STATUS_NS
            return
        tensor.mul_(WORLD * (WORLD + 1) // 2 // (RANK + 1))
        if self.corrupt is not None and self.corrupt[0] == self.seq:
            _, index, error = self.corrupt
            tensor[index] += error
        step = BY_REDUCE_SEQ[self.seq]
        if step.phase == Phase.MEASURED:
            iteration = self._measured.get(step.size_index, 0)
            self._measured[step.size_index] = iteration + 1
            self.now_ns += measured_us(step.size_index, iteration) * 1000
        else:
            self.now_ns += WARMUP_NS


def _runner(
    world: World,
    counters: Callable[[str], tuple[int, int] | None] = lambda _: None,
    smoke: SmokeParams = SMOKE,
) -> SmokeRunner:
    return SmokeRunner(
        world,
        world,
        RANK,
        WORLD,
        LAYOUT,
        smoke,
        INTERFACE,
        clock_ns=lambda: world.now_ns,
        counters=counters,
        rss=lambda: 4096,
    )


Completed = tuple[World, SmokeRunner, SmokeResult]


@pytest.fixture(scope="module")
def completed() -> Completed:
    world = World()
    runner = _runner(world)
    return world, runner, runner.run()


def test_t26_every_collective_runs_once_in_sequence_order(completed: Completed) -> None:
    world, _, result = completed
    tensor_ops, final_seq = smoke_counts(SMOKE)

    assert SMOKE.sequence_check_ops >= 1000
    assert (result.tensor_ops, result.final_seq) == (tensor_ops, final_seq)
    expected = [(kind, seq) for seq in range(1, final_seq + 1) for kind in ("begin", "done")]
    assert world.events == expected  # no gap, no repeat, no drift over 2883 collectives
    reduces = [c for c in world.calls if c.dtype == torch.float32]
    assert [(c.seq, c.elements) for c in reduces] == [(s.reduce_seq, s.elements) for s in STEPS]
    assert [c.seq for c in world.calls if c.dtype == torch.int64] == [
        *(s.status_seq for s in STEPS),
        final_seq,
    ]


def test_t26_the_communication_buffers_are_the_same_storage_for_every_operation(
    completed: Completed,
) -> None:
    world, runner, result = completed

    float_storages = {c.storage for c in world.calls if c.dtype == torch.float32}
    table_storages = {c.storage for c in world.calls if c.dtype == torch.int64}
    assert len(float_storages) == 1
    assert len(table_storages) == 1
    assert float_storages != table_storages
    held = max(SMOKE.buffer_elements) * 4 + WORLD * len(STATUS_FIELDS) * 8
    assert result.buffer_bytes_before == result.buffer_bytes_after == held
    assert runner.buffer_bytes() == held
    assert (result.sum_mismatches, result.unflatten_mismatches) == (0, 0)
    assert smoke_result_verdict(SMOKE, result) == []


def test_latency_series_are_the_measured_collectives_with_nearest_rank_statistics(
    completed: Completed,
) -> None:
    _, _, result = completed

    assert [lat.elements for lat in result.latencies] == list(SMOKE.buffer_elements)
    for index, lat in enumerate(result.latencies):
        expected = tuple(measured_us(index, i) for i in range(SMOKE.measured_iterations))
        assert lat.samples_us == expected
        # Nearest rank on 1..100 (scaled): sorted[49] and sorted[94], not the mean 50.5.
        assert (lat.median_us, lat.p95_us) == (50 * (index + 1), 95 * (index + 1))
        # The wall clock spans the measured steps: every status collective and every sample.
        statuses_us = SMOKE.measured_iterations * STATUS_NS // 1000
        assert lat.wall_clock_us == sum(expected) + statuses_us
        assert lat.payload_bytes == lat.elements * 4
        assert lat.warmup_iterations == SMOKE.warmup_iterations
        assert lat.wire is None  # no interface counter: wire stays absent
        assert latency_verdict(SMOKE.warmup_iterations, SMOKE.measured_iterations, lat) is None


class Counters:
    """Scripted (tx, rx) readings in call order; the runner reads twice per buffer size."""

    def __init__(self, readings: list[tuple[int, int] | None]) -> None:
        self.readings = list(readings)
        self.interfaces: list[str] = []

    def __call__(self, interface: str) -> tuple[int, int] | None:
        self.interfaces.append(interface)
        return self.readings.pop(0)


_SIZES = len(SMOKE.buffer_elements)


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        pytest.param(
            [
                r
                for k in range(_SIZES)
                for r in ((10**6 * k, 10**7), (10**6 * k + 777 + k, 10**7 + 55))
            ],
            [(777 + k, 55) for k in range(_SIZES)],
            id="deltas-of-the-counters",
        ),
        pytest.param(
            [(5000, 6000)] * (2 * _SIZES),
            [(0, 0)] * _SIZES,
            id="idle-counters-are-zero-not-payload",
        ),
        pytest.param(
            [(5000, 6000), (4000, 7000)] * _SIZES, [None] * _SIZES, id="counter-reset-is-absent"
        ),
        pytest.param([(5000, 6000), None] * _SIZES, [None] * _SIZES, id="counter-gone-is-absent"),
    ],
)
def test_wire_bytes_come_only_from_the_interface_counters(
    readings: list[tuple[int, int] | None], expected: list[tuple[int, int] | None]
) -> None:
    counters = Counters(readings)

    result = _runner(World(), counters).run()

    assert counters.readings == []
    assert set(counters.interfaces) == {INTERFACE}
    got = [
        None if lat.wire is None else (lat.wire.tx_bytes, lat.wire.rx_bytes)
        for lat in result.latencies
    ]
    assert got == expected
    for lat in result.latencies:
        assert lat.payload_bytes == lat.elements * 4
        if lat.wire is not None:
            assert (lat.wire.source, lat.wire.interface) == (
                WireSource.INTERFACE_STATISTICS,
                INTERFACE,
            )


_FIRST_CHECK = next(s for s in STEPS if s.phase == Phase.SEQUENCE_CHECK).status_seq


@pytest.mark.parametrize(
    ("drift", "reason"),
    [
        pytest.param(
            (_FIRST_CHECK + 2 * 500, "seq", 2),
            ReasonCode.COLLECTIVE_SEQUENCE_MISMATCH,
            id="peer-ahead-mid-sequence-check",
        ),
        pytest.param(
            (_FIRST_CHECK + 2 * 999, "element_count", 1),
            ReasonCode.COLLECTIVE_SEQUENCE_MISMATCH,
            id="peer-other-size-on-the-last-op",
        ),
        pytest.param((3, "count", 1), ReasonCode.COUNT_MISMATCH, id="count-on-the-first-warmup"),
        pytest.param(
            (FINAL_SEQ, "seq", -2), ReasonCode.COLLECTIVE_SEQUENCE_MISMATCH, id="final-status"
        ),
    ],
)
def test_a_drifted_peer_stops_every_operation_before_the_guarded_one(
    drift: tuple[int, str, int], reason: ReasonCode
) -> None:
    world = World(drift=drift)
    seq = drift[0]

    with pytest.raises(TrainerFailure) as failure:
        _runner(world).run()

    assert (failure.value.reason_code, failure.value.seq) == (reason, seq)
    # The status collective at seq was the last one: the all_reduce it guards never ran.
    assert world.calls[-1].seq == seq
    assert world.calls[-1].dtype == torch.int64
    assert world.events[-1] == ("done", seq)


def _first(phase: Phase, size_index: int = -1) -> int:
    return next(s.reduce_seq for s in STEPS if s.phase == phase and s.size_index == size_index)


@pytest.mark.parametrize(
    ("corrupt", "mismatches"),
    [
        pytest.param((_first(Phase.WARMUP, 0), 0, 1.0), (1, 0), id="warmup"),
        pytest.param((_first(Phase.MEASURED, 3), 999_999, -2.0), (1, 0), id="measured-1m"),
        pytest.param((STEPS[-1].reduce_seq, 127, 0.5), (1, 0), id="last-sequence-check"),
        # The T21 step: the flat check and the unflattened tensor at its own offset both see it.
        pytest.param((STEPS[0].reduce_seq, 0, 1.0), (1, 1), id="schema-first-tensor"),
        pytest.param(
            (STEPS[0].reduce_seq, LAYOUT.total_elements - 1, 3.0), (1, 1), id="schema-last-tensor"
        ),
    ],
)
def test_a_wrong_sum_is_counted_and_fails_the_smoke(
    corrupt: tuple[int, int, float], mismatches: tuple[int, int]
) -> None:
    result = _runner(World(corrupt=corrupt)).run()

    assert (result.sum_mismatches, result.unflatten_mismatches) == mismatches
    violations = smoke_result_verdict(SMOKE, result)
    assert "sum_mismatch" in violations
    assert ("unflatten_mismatch" in violations) == (mismatches[1] > 0)


def test_a_short_local_buffer_is_a_count_mismatch_before_the_guarded_reduce() -> None:
    # count is what this rank holds (view.numel()), not the planned size: a short buffer
    # fails at the status collective, and the guarded all_reduce never runs (#8 CR-8).
    largest = max(step.elements for step in STEPS)
    first = next(step for step in STEPS if step.elements == largest)
    world = World()
    runner = _runner(world)
    runner._buffer = runner._buffer[: largest - 1]

    with pytest.raises(TrainerFailure) as error:
        runner.run()

    assert (error.value.reason_code, error.value.seq) == (
        ReasonCode.COUNT_MISMATCH,
        first.status_seq,
    )
    assert first.reduce_seq not in {call.seq for call in world.calls}
