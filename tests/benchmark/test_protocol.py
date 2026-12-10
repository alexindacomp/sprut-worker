"""The supervisor <-> child formats: round trips, bounds and refusals."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from sprut_worker.agent import contract
from sprut_worker.benchmark import protocol as p
from sprut_worker.benchmark.protocol import (
    BenchmarkResult,
    BenchmarkSpec,
    DeviceKind,
    FakeBehaviour,
    FakeSpec,
    GlooCheck,
    Metric,
    Outcome,
    ProbedDevice,
    ProbeResult,
    ProtocolError,
    Series,
    SeriesKey,
)

SPEC = BenchmarkSpec(
    workload="mlp-fixture-v1",
    device_type=DeviceKind.CPU,
    device_id="cpu",
    cpu_threads=2,
    ram_bytes=1 << 30,
    microbatches=(8, 16),
    local_batches=(8, 24),
    warmup_iterations=10,
    measured_iterations=30,
    fake=FakeSpec(FakeBehaviour.UNSTABLE, 500),
)


def _measured(spec: BenchmarkSpec = SPEC) -> BenchmarkResult:
    return BenchmarkResult(
        Outcome.MEASURED,
        tuple(Series(k, (100,) * spec.measured_iterations) for k in spec.series_keys()),
        peak_ram_bytes=1000,
    )


def test_bounds_equal_the_contract() -> None:
    assert p.MAX_SERIES == contract.MAX_PROFILE_SERIES
    assert p.MAX_SAMPLES == contract.MAX_MEASURED_ITERATIONS
    assert p.MAX_DEVICES == contract.MAX_DEVICES
    assert p.MAX_SAFE_INTEGER == contract.MAX_SAFE_INTEGER


def test_series_keys_per_microbatch_compute_then_copy_and_local_step_per_local_batch() -> None:
    assert SPEC.series_keys() == [
        SeriesKey(Metric.COMPUTE, 8),
        SeriesKey(Metric.COPY, 8, 8),
        SeriesKey(Metric.LOCAL_STEP, 8, 8),
        SeriesKey(Metric.COPY, 8, 24),
        SeriesKey(Metric.LOCAL_STEP, 8, 24),
        SeriesKey(Metric.COMPUTE, 16),
        SeriesKey(Metric.COPY, 16, 8),
        SeriesKey(Metric.LOCAL_STEP, 16, 8),
        SeriesKey(Metric.COPY, 16, 24),
        SeriesKey(Metric.LOCAL_STEP, 16, 24),
    ]


def test_spec_round_trip() -> None:
    assert BenchmarkSpec.from_bytes(SPEC.to_bytes()) == SPEC
    plain = replace(SPEC, fake=None)
    assert BenchmarkSpec.from_bytes(plain.to_bytes()) == plain


def _spec_document(**changes: Any) -> bytes:
    document = json.loads(SPEC.to_bytes())
    document.update(changes)
    return json.dumps(document).encode()


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"\xff", id="not-utf8"),
        pytest.param(b"[]", id="not-object"),
        pytest.param(_spec_document(protocol=2), id="other-protocol"),
        pytest.param(_spec_document(protocol=True), id="protocol-bool"),
        pytest.param(_spec_document(extra=1), id="unknown-member"),
        pytest.param(_spec_document(device_type="tpu"), id="unknown-device"),
        pytest.param(_spec_document(cpu_threads=0), id="no-threads"),
        pytest.param(_spec_document(ram_bytes=True), id="bool-as-int"),
        pytest.param(_spec_document(measured_iterations=201), id="too-many-samples"),
        pytest.param(_spec_document(microbatches=[]), id="no-microbatch"),
        pytest.param(
            _spec_document(microbatches=[8, 16, 32, 64, 128], local_batches=list(range(8, 264, 8))),
            id="too-many-series",
        ),
        pytest.param(_spec_document(workload="a\u202eb"), id="bidi-text"),
        pytest.param(_spec_document(fake={"behaviour": "fly", "compute_us": 1}), id="bad-fake"),
        pytest.param(b'{"protocol": 1, "protocol": 1}', id="duplicate-member"),
        pytest.param(b'{"protocol": NaN}', id="nan"),
        pytest.param(b" " * (p.MAX_SPEC_BYTES + 1), id="oversize"),
    ],
)
def test_malformed_spec_is_refused(raw: bytes) -> None:
    with pytest.raises(ProtocolError):
        BenchmarkSpec.from_bytes(raw)


def test_result_round_trip() -> None:
    result = _measured()

    assert BenchmarkResult.from_bytes(result.to_bytes(), SPEC) == result
    failed = BenchmarkResult(Outcome.OUT_OF_MEMORY, detail="out of memory")
    assert BenchmarkResult.from_bytes(failed.to_bytes(), SPEC) == failed


def _result_document(change: Any) -> bytes:
    document = json.loads(_measured().to_bytes())
    change(document)
    return json.dumps(document).encode()


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(_result_document(lambda d: d["series"].pop()), id="missing-series"),
        pytest.param(
            _result_document(lambda d: d["series"].reverse()), id="series-in-another-order"
        ),
        pytest.param(
            _result_document(lambda d: d["series"][0]["samples_us"].pop()), id="short-series"
        ),
        pytest.param(
            _result_document(lambda d: d["series"][0]["samples_us"].__setitem__(0, -1)),
            id="negative-sample",
        ),
        pytest.param(
            _result_document(lambda d: d["series"][0]["samples_us"].__setitem__(0, 2**53)),
            id="sample-above-safe-integer",
        ),
        pytest.param(
            _result_document(lambda d: d["series"][0]["samples_us"].__setitem__(0, 1.5)),
            id="float-sample",
        ),
        pytest.param(
            _result_document(lambda d: d.update(outcome="failed")), id="failed-with-series"
        ),
        pytest.param(_result_document(lambda d: d.update(outcome="great")), id="unknown-outcome"),
        pytest.param(_result_document(lambda d: d.pop("detail")), id="missing-member"),
        pytest.param(b"[" * 100_000, id="deeply-nested"),
        pytest.param(b" " * (p.MAX_RESULT_BYTES + 1), id="oversize"),
    ],
)
def test_malformed_result_is_refused(raw: bytes) -> None:
    with pytest.raises(ProtocolError):
        BenchmarkResult.from_bytes(raw, SPEC)


def test_probe_round_trip_and_text_is_made_printable() -> None:
    probe = ProbeResult(
        devices=(
            ProbedDevice(DeviceKind.CPU, "cpu", available=True),
            ProbedDevice(
                DeviceKind.CUDA,
                "cuda:0",
                available=True,
                gpu_model="RTX",
                memory_bytes=8 << 30,
                free_memory_bytes=7 << 30,
            ),
        ),
        gloo=GlooCheck(evaluated=True, passed=False, detail="line\nbreak"),
    )

    parsed = ProbeResult.from_bytes(probe.to_bytes())

    assert parsed.devices == probe.devices
    assert parsed.gloo == GlooCheck(evaluated=True, passed=False, detail="line?break")


def test_probe_cannot_pass_gloo_without_evaluating_it() -> None:
    document = json.loads(
        ProbeResult(devices=(), gloo=GlooCheck(evaluated=True, passed=True)).to_bytes()
    )
    document["gloo"]["evaluated"] = False

    with pytest.raises(ProtocolError):
        ProbeResult.from_bytes(json.dumps(document).encode())


def test_probe_device_list_is_bounded() -> None:
    device = ProbedDevice(DeviceKind.CPU, "cpu", available=True)
    probe = ProbeResult(devices=(device,) * 17, gloo=GlooCheck(evaluated=False, passed=False))

    with pytest.raises(ProtocolError):
        ProbeResult.from_bytes(probe.to_bytes())
