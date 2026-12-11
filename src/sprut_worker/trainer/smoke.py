"""The collective-smoke sequence of one rank (docs/collectives.md 6, 8; T20, T21, T26).

Every tensor all_reduce(SUM) is preceded by the status/count collective that
names it; every rank checks the table and aborts before the guarded
operation on any difference. The communication buffers (one float32 buffer
of the largest size, views of it for smaller sizes, and the int64 status
table) are allocated once, so the bytes held before and after the
sequence-check operations show any growth.

Fill values: T20 and every buffer of steps 2-3, rank r holds r+1 in every
element (expected sum N(N+1)/2); T21, element i of rank r is
(r+1) x ((i mod 7) + 1). The T21 tensors are separate tensors of the
schema's shapes, flattened into the buffer before the all_reduce and
unflattened from it afterwards; every tensor is compared at its own offset
and shape.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import torch

from sprut_worker.memory import is_out_of_memory
from sprut_worker.trainer.checks import (
    Phase,
    TensorStep,
    latency_statistics,
    smoke_steps,
    status_row,
    status_table_verdict,
)
from sprut_worker.trainer.collective import TrainerFailure, classify
from sprut_worker.trainer.contract import STATUS_FIELDS, DtypeCode, OpKind, Status
from sprut_worker.trainer.host import interface_counters, rss_bytes
from sprut_worker.trainer.protocol import (
    CollectiveLatency,
    SmokeParams,
    SmokeResult,
    StatusFault,
    WireCounter,
    WireSource,
)
from sprut_worker.trainer.schema import TensorLayout


class Collective(Protocol):
    def all_reduce(self, tensor: torch.Tensor) -> None:
        """In-place all_reduce(SUM) over every rank."""


class OpObserver(Protocol):
    def begin(self, seq: int) -> None:
        """Collective ``seq`` starts."""

    def done(self, seq: int) -> None:
        """Collective ``seq`` completed."""


def _t21_values(offset: int, elements: int, factor: int) -> torch.Tensor:
    index = torch.arange(offset, offset + elements, dtype=torch.int64)
    return index.remainder_(7).add_(1).mul_(factor).to(torch.float32)


class _Series:
    def __init__(self) -> None:
        self.samples: list[int] = []
        self.start_ns = 0
        self.end_ns = 0
        self.wire_before: tuple[int, int] | None = None
        self.wire_after: tuple[int, int] | None = None


class SmokeRunner:
    def __init__(
        self,
        collective: Collective,
        observer: OpObserver,
        rank: int,
        world_size: int,
        layout: TensorLayout,
        smoke: SmokeParams,
        interface: str,
        fault: StatusFault | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        counters: Callable[[str], tuple[int, int] | None] = interface_counters,
        rss: Callable[[], int] = rss_bytes,
    ) -> None:
        self._collective = collective
        self._observer = observer
        self._rank = rank
        self._world_size = world_size
        self._layout = layout
        self._smoke = smoke
        self._interface = interface
        self._fault = fault
        self._clock_ns = clock_ns
        self._counters = counters
        self._rss = rss
        self._sum = world_size * (world_size + 1) // 2
        self._buffer = torch.zeros(max(smoke.buffer_elements), dtype=torch.float32)
        self._table = torch.zeros((world_size, len(STATUS_FIELDS)), dtype=torch.int64)
        self._tensors = [
            _t21_values(slot.offset, slot.elements, rank + 1).reshape(slot.shape)
            for slot in layout.slots
        ]

    def buffer_bytes(self) -> int:
        """Bytes of the communication buffers this rank holds (data buffer and status table)."""
        return int(self._buffer.untyped_storage().nbytes() + self._table.untyped_storage().nbytes())

    def run(self) -> SmokeResult:
        steps, final_seq = smoke_steps(self._smoke, self._layout.total_elements)
        series = [_Series() for _ in self._smoke.buffer_elements]
        sum_mismatches = unflatten_mismatches = tensor_ops = 0
        buffer_before = rss_before = buffer_after = rss_after = 0
        last = len(steps) - 1
        for index, step in enumerate(steps):
            first_check = step.phase == Phase.SEQUENCE_CHECK and (
                steps[index - 1].phase != Phase.SEQUENCE_CHECK
            )
            if first_check:
                buffer_before, rss_before = self.buffer_bytes(), self._rss()
            view = self._buffer[: step.elements]
            status = self._prepare(step, view)
            measured = series[step.size_index] if step.phase == Phase.MEASURED else None
            if measured is not None and not measured.samples:
                measured.wire_before = self._counters(self._interface)
                measured.start_ns = self._clock_ns()
            self._status(
                step.status_seq,
                OpKind.ALL_REDUCE_SUM,
                DtypeCode.FLOAT32,
                step,
                status,
                view.numel(),
            )
            start = self._clock_ns()
            self._reduce(step.reduce_seq, view)
            end = self._clock_ns()
            tensor_ops += 1
            if measured is not None:
                measured.samples.append((end - start) // 1000)
                if len(measured.samples) == self._smoke.measured_iterations:
                    measured.end_ns = end
                    measured.wire_after = self._counters(self._interface)
            if step.phase == Phase.SCHEMA:
                sum_mismatches += self._check_schema(view)
                unflatten_mismatches += self._unflatten()
            else:
                sum_mismatches += int(torch.count_nonzero(view != self._sum))
            if index == last:
                buffer_after, rss_after = self.buffer_bytes(), self._rss()
        self._status(final_seq, OpKind.NONE, DtypeCode.NONE, None, Status.OK, 0)
        return SmokeResult(
            latencies=tuple(
                self._latency(n, s)
                for n, s in zip(self._smoke.buffer_elements, series, strict=True)
            ),
            tensor_ops=tensor_ops,
            final_seq=final_seq,
            buffer_bytes_before=buffer_before,
            buffer_bytes_after=buffer_after,
            rss_bytes_before=rss_before,
            rss_bytes_after=rss_after,
            sum_mismatches=sum_mismatches,
            unflatten_mismatches=unflatten_mismatches,
        )

    # --- one step ----------------------------------------------------------------------------

    def _prepare(self, step: TensorStep, view: torch.Tensor) -> Status:
        """Fills the local buffer of ``step``; its status for the status table."""
        try:
            if step.phase == Phase.SCHEMA:
                for slot, tensor in zip(self._layout.slots, self._tensors, strict=True):
                    view[slot.offset : slot.offset + slot.elements].copy_(tensor.reshape(-1))
            else:
                view.fill_(self._rank + 1)
            if self._fault is not None and self._fault.seq == step.status_seq:
                return self._fault.status
            if not bool(torch.isfinite(view).all()):
                return Status.NONFINITE
        except Exception as exc:
            return Status.OUT_OF_MEMORY if is_out_of_memory(exc) else Status.ERROR
        return Status.OK

    def _status(
        self,
        seq: int,
        op_kind: OpKind,
        dtype: DtypeCode,
        step: TensorStep | None,
        status: Status,
        count: int,
    ) -> None:
        """The status/count collective of ``seq``; ``count`` = the local buffer's element count.

        ``element_count`` is the guarded operation's planned size; ``count`` is
        what this rank actually holds (view.numel()), so a short local buffer
        is COUNT_MISMATCH before the guarded all_reduce (docs/collectives.md 6.2).
        """
        elements = 0 if step is None else step.elements
        table = self._table
        table.zero_()
        row = status_row(seq, op_kind, dtype, elements, int(status), count)
        for column, value in enumerate(row):
            table[self._rank, column] = value
        self._reduce(seq, table)
        abort = status_table_verdict(table.tolist(), self._world_size * elements)
        if abort is not None:
            raise TrainerFailure(
                abort.reason_code, seq, f"status table: rank {abort.rank} field {abort.field}"
            )

    def _reduce(self, seq: int, tensor: torch.Tensor) -> None:
        self._observer.begin(seq)
        try:
            self._collective.all_reduce(tensor)
        except Exception as exc:
            raise TrainerFailure(classify(exc), seq, f"all_reduce: {exc}") from None
        self._observer.done(seq)

    def _check_schema(self, view: torch.Tensor) -> int:
        expected = _t21_values(0, view.numel(), self._sum)
        return int(torch.count_nonzero(view != expected))

    def _unflatten(self) -> int:
        mismatches = 0
        for slot, tensor in zip(self._layout.slots, self._tensors, strict=True):
            flat = self._buffer[slot.offset : slot.offset + slot.elements]
            tensor.copy_(flat.view(slot.shape))
            expected = _t21_values(slot.offset, slot.elements, self._sum).reshape(slot.shape)
            mismatches += int(torch.count_nonzero(tensor != expected))
        return mismatches

    def _latency(self, elements: int, series: _Series) -> CollectiveLatency:
        median, p95 = latency_statistics(series.samples)
        wire = None
        if series.wire_before is not None and series.wire_after is not None:
            tx = series.wire_after[0] - series.wire_before[0]
            rx = series.wire_after[1] - series.wire_before[1]
            if tx >= 0 and rx >= 0:
                wire = WireCounter(WireSource.INTERFACE_STATISTICS, self._interface, tx, rx)
        return CollectiveLatency(
            elements=elements,
            payload_bytes=elements * 4,
            warmup_iterations=self._smoke.warmup_iterations,
            samples_us=tuple(series.samples),
            median_us=median,
            p95_us=p95,
            wall_clock_us=(series.end_ns - series.start_ns) // 1000,
            wire=wire,
        )
