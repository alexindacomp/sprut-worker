"""The child entry point in-process (the supervised runs are in tests/agent/test_supervisor.py)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from sprut_worker.agent.profiling import library_path
from sprut_worker.benchmark import child
from sprut_worker.benchmark.probe import (
    NO_TORCH,
    nvidia_device_nodes,
    probe_cpu,
    probe_cuda,
    probe_gloo,
)
from sprut_worker.benchmark.protocol import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    BenchmarkResult,
    BenchmarkSpec,
    DeviceKind,
    FakeBehaviour,
    FakeSpec,
    Outcome,
)
from sprut_worker.benchmark.workloads import MLP_FIXTURE

SPEC = BenchmarkSpec(
    workload=MLP_FIXTURE.name,
    device_type=DeviceKind.CPU,
    device_id="cpu",
    cpu_threads=1,
    ram_bytes=1 << 40,
    microbatches=(8,),
    local_batches=(8,),
    warmup_iterations=10,
    measured_iterations=30,
    fake=FakeSpec(FakeBehaviour.OK, 1000),
)


@pytest.fixture(autouse=True)
def no_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The limits would apply to the test process itself."""
    monkeypatch.setattr(child, "apply_limits", lambda spec: None)


def _run(spec: bytes) -> tuple[int, bytes, bytes]:
    stdout, stderr = io.BytesIO(), io.BytesIO()
    code = child.run(io.BytesIO(spec), stdout, stderr)
    return code, stdout.getvalue(), stderr.getvalue()


def test_fake_benchmark_is_measured() -> None:
    code, out, _ = _run(SPEC.to_bytes())

    assert code == EXIT_OK
    result = BenchmarkResult.from_bytes(out, SPEC)
    assert result.outcome == Outcome.MEASURED
    assert result.series[0].samples_us == (1000,) * 30


def test_pure_python_benchmark_is_measured() -> None:
    spec = replace(SPEC, fake=None)

    code, out, _ = _run(spec.to_bytes())

    assert code == EXIT_OK
    result = BenchmarkResult.from_bytes(out, spec)
    assert result.outcome == Outcome.MEASURED
    assert result.peak_ram_bytes > 0


def test_malformed_spec_exits_with_usage() -> None:
    code, out, err = _run(b"{}")

    assert code == EXIT_USAGE
    assert out == b""
    assert b"malformed spec" in err


def test_unknown_workload_is_a_failed_result() -> None:
    spec = replace(SPEC, workload="other", fake=None)

    code, out, _ = _run(spec.to_bytes())

    assert code == EXIT_FAILED
    assert BenchmarkResult.from_bytes(out, spec).outcome == Outcome.FAILED


def test_cuda_with_the_cpu_only_torch_is_a_failed_result() -> None:
    spec = replace(SPEC, device_type=DeviceKind.CUDA, device_id="cuda:0", fake=None)

    code, out, _ = _run(spec.to_bytes())

    assert code == EXIT_FAILED
    result = BenchmarkResult.from_bytes(out, spec)
    assert (result.outcome, result.detail) == (Outcome.FAILED, "torch sees no CUDA device")


def test_out_of_memory_is_reported_as_such(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_memory(*args: object) -> object:
        raise MemoryError

    monkeypatch.setattr(child, "measure", no_memory)

    code, out, _ = _run(replace(SPEC, fake=None).to_bytes())

    assert code == 3
    assert BenchmarkResult.from_bytes(out, SPEC).outcome == Outcome.OUT_OF_MEMORY


def test_a_torch_allocator_failure_is_out_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    # Under RLIMIT_AS torch's CPU allocator raises RuntimeError, not MemoryError.
    def allocator_failure(*args: object) -> object:
        raise RuntimeError(
            "[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: "
            "can't allocate memory: you tried to allocate 4194304 bytes."
        )

    monkeypatch.setattr(child, "measure", allocator_failure)

    code, out, _ = _run(replace(SPEC, fake=None).to_bytes())

    assert code == 3
    assert BenchmarkResult.from_bytes(out, SPEC).outcome == Outcome.OUT_OF_MEMORY


def test_a_cpu_run_never_imports_torch() -> None:
    # RLIMIT_AS stays on CPU runs because they never load torch (benchmark.child).
    code = (
        "import io, sys\n"
        "from sprut_worker.benchmark import child\n"
        "child.apply_limits = lambda spec: None\n"
        "out = io.BytesIO()\n"
        "child.run(io.BytesIO(sys.stdin.buffer.read()), out, io.BytesIO())\n"
        "print('torch' in sys.modules)\n"
    )
    done = subprocess.run(  # noqa: S603 - a fixed argument list
        [sys.executable, "-c", code],
        input=SPEC.to_bytes(),
        capture_output=True,
        timeout=60,
        check=True,
        env={**os.environ, "PYTHONPATH": str(library_path())},
    )

    assert done.stdout.decode().strip() == "False"


def test_cpu_probe_trains_one_step() -> None:
    device = probe_cpu()

    assert (device.device_type, device.device_id, device.available) == (DeviceKind.CPU, "cpu", True)


def test_without_torch_an_nvidia_node_is_an_unusable_cuda_device(tmp_path: Path) -> None:
    for name in ("nvidia1", "nvidia0", "nvidiactl", "nvidia-uvm", "null"):
        (tmp_path / name).touch()

    devices = probe_cuda(None, tmp_path)

    assert nvidia_device_nodes(tmp_path) == ["nvidia0", "nvidia1"]
    assert [(d.device_id, d.available, d.failure) for d in devices] == [
        ("cuda:0", False, NO_TORCH),
        ("cuda:1", False, NO_TORCH),
    ]


def test_without_torch_and_without_nvidia_no_cuda_is_listed(tmp_path: Path) -> None:
    assert probe_cuda(None, tmp_path) == []
    assert probe_cuda(None, tmp_path / "missing") == []


def test_with_torch_the_cpu_gloo_check_passes() -> None:
    import torch

    check = probe_gloo(torch)

    assert (check.evaluated, check.passed, check.detail) == (True, True, "")


def test_without_torch_gloo_is_not_evaluated() -> None:
    check = probe_gloo(None)

    assert (check.evaluated, check.passed) == (False, False)
    assert "not evaluated" in check.detail


def test_main_refuses_unknown_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert child.main(["measure"]) == EXIT_USAGE
    assert "usage" in capsys.readouterr().err


def test_the_benchmark_child_asks_to_be_the_first_oom_victim(tmp_path: Path) -> None:
    adj = tmp_path / "oom_score_adj"
    adj.write_text("0\n", encoding="ascii")

    assert child.prefer_oom_kill(str(adj))

    assert adj.read_text(encoding="ascii").strip() == "1000"
