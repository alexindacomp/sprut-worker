"""The CUDA smoke program (sprut-contracts docs/diagnostic-protocol.md section 7) against the
registry, the result schema, the cuda-smoke-runs vectors and the reference verdict of the pinned
contracts (tools/validate.py, standard library only).

No test needs a GPU: the device is a fake in front of the CPU build of torch, and the train step
and the check product run on the CPU by injecting the device.
"""

from __future__ import annotations

import copy
import io
import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from sprut_worker.cuda_smoke import program as p
from sprut_worker.cuda_smoke.program import Check, Detail
from sprut_worker.diagnostic.program import (
    EXIT_RESULT_NOT_WRITTEN,
    EXIT_SELF_STOPPED,
    EXIT_STOPPED,
    EXIT_USAGE,
    BinarySink,
    StopFlag,
)
from tests.conformance.vectors import CONTRACTS_DIR, load, parametrize_cases
from tests.diagnostic.test_program import Failing, FakeClock

SRC = Path(__file__).resolve().parents[2] / "src"
RUNS = "cuda-smoke-runs/cases.json"
MIB = 1024 * 1024
ALL_CHECKS = ["cuda_device", "train_step", "compute", "logs"]


def _json(relative: str) -> dict[str, Any]:
    data = json.loads((CONTRACTS_DIR / relative).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


PROTOCOL = _json("registry/cuda-smoke-protocol.json")
SCHEMA = _json("schemas/cuda-smoke-result.schema.json")
PROFILE = next(
    x for x in _json("registry/run-profiles.json")["profiles"] if x["id"] == "cuda_smoke"
)
NAMESPACE = _json("registry/ownership.json")["label_namespace"]
PASS: dict[str, Any] = next(c for c in load(RUNS)["cases"] if c["name"] == "cuda-pass")
NONCE: str = PASS["nonce"]


class FakeGpu:
    """torch with one CUDA device: the facts of the passing vector, everything else is CPU torch.

    ``overrides`` replace attributes of torch, ``properties`` members of the device properties.
    """

    def __init__(
        self,
        *,
        available: bool = True,
        count: int = 1,
        cuda: str | None = "12.4",
        version: str = "2.5.1+cu124",
        overrides: dict[str, Any] | None = None,
        **properties: Any,
    ) -> None:
        facts = {
            "uuid": PASS["recorded"]["gpu_device"].removeprefix("GPU-"),
            "name": "NVIDIA GeForce RTX 4070",
            "major": 8,
            "minor": 9,
            "total_memory": 12282 * MIB + 12345,
        }
        self.cuda = SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: count,
            get_device_properties=lambda device: SimpleNamespace(**(facts | properties)),
        )
        self.version = SimpleNamespace(cuda=cuda)
        self.__version__ = version
        self._overrides = overrides or {}

    def zeros(self, *shape: int, device: str) -> torch.Tensor:
        assert device == p.DEVICE
        return torch.zeros(*shape)

    def __getattr__(self, name: str) -> Any:
        overrides = self.__dict__.get("_overrides", {})
        return overrides[name] if name in overrides else getattr(torch, name)


def _raise(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("CUDA error: device lost\nsecond line")


def _run(
    argv: list[str] | None = None,
    *,
    load: Callable[[], Any] = FakeGpu,
    stop: StopFlag | None = None,
    stderr: BinarySink | None = None,
    stderr_closed: bool = False,
    captured: bytes = b"",
    sigterm_after_sleeps: int | None = 1,
) -> tuple[int, bytes, bytes, FakeClock]:
    """One run with a fake clock; SIGTERM arrives during the given sleep of the wait."""
    out = io.BytesIO()
    err = io.BytesIO() if stderr is None else stderr
    flag = StopFlag() if stop is None else stop
    clock = FakeClock()
    if sigterm_after_sleeps is not None:
        after = sigterm_after_sleeps

        def deliver(count: int) -> None:
            if count >= after:
                flag.request()

        clock.on_sleep = deliver
    code = p.run(
        ["cuda", NONCE] if argv is None else argv,
        stdout=out,
        stderr=None if stderr_closed else err,
        stop=flag,
        captured=lambda: captured,
        load=load,
        device="cpu",
        clock=clock,
        sleep=clock.sleep,
    )
    return code, out.getvalue(), err.getvalue() if isinstance(err, io.BytesIO) else b"", clock


def _result(reference: ModuleType, stdout: bytes) -> dict[str, Any]:
    """The single result line: LF-terminated, strict JSON, valid and closed under the schema."""
    assert stdout.endswith(b"\n")
    assert stdout.count(b"\n") == 1
    assert len(stdout) <= PROTOCOL["limits"]["stdout_max_bytes"]
    value = reference.parse_hashable_bytes(stdout[:-1])
    assert isinstance(value, dict)
    assert reference.schema_errors(value, SCHEMA, SCHEMA) == []
    assert list(value["checks"]) == ALL_CHECKS
    assert ("device" in value) == (value["checks"]["cuda_device"]["status"] == "pass")
    return value


def _verdict(reference: ModuleType, case: dict[str, Any], stdout: bytes, stderr: bytes) -> object:
    """The client's verdict on this output, everything else as in the vector."""
    case = copy.deepcopy(case)
    case["observed"].pop("stdout_base64", None)
    case["observed"]["stdout"] = stdout.decode("utf-8")
    case["observed"]["stderr"] = stderr.decode("utf-8")
    verdict: object = reference.cuda_smoke_run_verdict(PROTOCOL, SCHEMA, PROFILE, case, NAMESPACE)
    return verdict


# The constants are the registry's, the patterns the schema's.


def test_constants_are_the_registry_values() -> None:
    compute = PROTOCOL["compute"]

    assert PROTOCOL["protocol_version"] == p.PROTOCOL_VERSION
    assert SCHEMA["properties"]["kind"]["const"] == p.RESULT_KIND
    assert SCHEMA["properties"]["mode"]["const"] == p.MODE
    assert PROTOCOL["run"]["mode"] == p.MODE
    assert PROTOCOL["run"]["checks"] == ALL_CHECKS
    assert compute["seed_prefix"] == p.COMPUTE_SEED_PREFIX
    assert compute["size"] == p.COMPUTE_SIZE
    assert tuple(compute["values"]) == p.COMPUTE_VALUES
    assert PROTOCOL["log_marker_prefix"] == p.LOG_MARKER_PREFIX
    assert PROTOCOL["limits"]["self_stop_seconds"] == p.SELF_STOP_SECONDS
    assert int(PROFILE["limits"]["cpus"]) == p.CPU_THREADS


def test_the_captured_output_leaves_room_for_the_marker() -> None:
    assert PROTOCOL["limits"]["stderr_max_bytes"] >= 2 * p.CAPTURE_MAX_BYTES


def test_device_patterns_are_those_of_the_result_schema() -> None:
    members = SCHEMA["properties"]["device"]["properties"]

    ours = {
        "uuid": p._UUID,
        "name": p._NAME,
        "capability": p._MAJOR_MINOR,
        "cuda_runtime": p._MAJOR_MINOR,
        "torch": p._TORCH,
    }
    assert {k: f"^{v.pattern}$" for k, v in ours.items()} == {
        k: v["pattern"] for k, v in members.items() if "pattern" in v
    }
    assert members["memory_mib"]["maximum"] == p._MEMORY_MIB_MAX
    assert list(p.DeviceFacts.__dataclass_fields__) == list(members)


# Arguments.


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([], id="none"),
        pytest.param(["cuda"], id="without-nonce"),
        pytest.param([NONCE], id="nonce-only"),
        pytest.param(["cuda", NONCE, "extra"], id="extra-argument"),
        pytest.param(["cuda", NONCE.upper()], id="uppercase-nonce"),
        pytest.param(["cuda", NONCE[:-1]], id="63-digits"),
        pytest.param(["cuda", NONCE + "0"], id="65-digits"),
        pytest.param(["cuda", NONCE + "\n"], id="nonce-with-line-end"),
        pytest.param(["write", NONCE], id="diagnostic-mode"),
        pytest.param(["CUDA", NONCE], id="uppercase-mode"),
        pytest.param(["--help"], id="help"),
    ],
)
def test_refused_arguments_print_nothing_on_stdout_and_exit_2(argv: list[str]) -> None:
    code, stdout, stderr, clock = _run(argv, load=_raise)

    assert code == EXIT_USAGE
    assert stdout == b""
    assert p.LOG_MARKER_PREFIX.encode() not in stderr
    assert clock.sleeps == []


# The check product (section 7.4), computed by torch on the CPU.


@pytest.mark.parametrize("nonce", [NONCE, "0" * 64, "f" * 64, "0" * 63 + "1", "5a" * 32])
def test_compute_equals_the_reference(reference: ModuleType, nonce: str) -> None:
    c = PROTOCOL["compute"]

    a, b = reference.cuda_smoke_matrices(c["seed_prefix"], nonce, c["size"], c["values"])
    assert p.matrices(nonce) == ([x for row in a for x in row], [x for row in b for x in row])
    expected = reference.cuda_smoke_compute(c["seed_prefix"], nonce, c["size"], c["values"])
    assert p.compute(torch, "cpu", nonce) == expected


def test_the_largest_entries_are_encoded_and_nothing_beyond() -> None:
    zeros = [0.0] * 4094

    assert len(p.encode_product([256.0, -256.0, *zeros])) == 64
    assert p.encode_product([-0.0, 0.0, *zeros]) == p.encode_product([0.0] * 4096)
    for entries in (
        [256.5, 0.0, *zeros],
        [257.0, 0.0, *zeros],
        [-257.0, 0.0, *zeros],
        [float("nan"), 0.0, *zeros],
        [float("inf"), 0.0, *zeros],
        [0.0, *zeros],
    ):
        with pytest.raises(ValueError, match="entr"):
            p.encode_product(entries)


# The vectors: every verdict of the reference, and the program's own output in place of the line.


@parametrize_cases(RUNS)
def test_the_reference_verdict_of_every_vector(reference: ModuleType, case: dict[str, Any]) -> None:
    verdict = reference.cuda_smoke_run_verdict(PROTOCOL, SCHEMA, PROFILE, case, NAMESPACE)

    assert (verdict is None) == (case["expected"] == "pass")
    if case.get("reason_code") == "ENGINE_COMMAND_FAILED":
        assert verdict == reference.ENGINE_TIME_UNREADABLE
    else:
        assert verdict == case.get("detail")


@parametrize_cases(RUNS, where=lambda c: c["observed"].get("stdout") == PASS["observed"]["stdout"])
def test_the_programs_output_gets_the_verdict_of_a_conforming_vector(
    reference: ModuleType, case: dict[str, Any]
) -> None:
    # These vectors hold the output of a conforming image: passing runs, and runs that fail for
    # what the client or the engine did. The program's output must not change their verdict.
    _, stdout, stderr, _ = _run(["cuda", case["nonce"]])

    assert stdout == PASS["observed"]["stdout"].encode()
    if case["name"] in ("cuda-logs-missing", "cuda-marker-without-line-end"):
        assert _verdict(reference, case, stdout, stderr) is None  # the program writes the marker
    elif case.get("reason_code") == "ENGINE_COMMAND_FAILED":
        assert _verdict(reference, case, stdout, stderr) == reference.ENGINE_TIME_UNREADABLE
    else:
        assert _verdict(reference, case, stdout, stderr) == case.get("detail")


def test_a_passing_run_is_byte_for_byte_the_passing_vector(reference: ModuleType) -> None:
    code, stdout, stderr, _ = _run()

    assert code == EXIT_STOPPED
    assert stdout == PASS["observed"]["stdout"].encode()
    assert stderr == PASS["observed"]["stderr"].encode()
    _result(reference, stdout)


# cuda_device: the failures and the facts.


@pytest.mark.parametrize(
    ("load", "detail"),
    [
        pytest.param(_raise, Detail.TORCH_IMPORT_FAILED, id="torch-does-not-load"),
        pytest.param(lambda: FakeGpu(available=False), Detail.CUDA_UNAVAILABLE, id="no-cuda"),
        pytest.param(lambda: torch, Detail.CUDA_UNAVAILABLE, id="the-cpu-build"),
        pytest.param(lambda: FakeGpu(count=0), Detail.DEVICE_COUNT_NOT_ONE, id="no-device"),
        pytest.param(lambda: FakeGpu(count=2), Detail.DEVICE_COUNT_NOT_ONE, id="two-devices"),
        pytest.param(
            lambda: FakeGpu(total_memory=None), Detail.DEVICE_OPEN_FAILED, id="unreadable-facts"
        ),
        pytest.param(lambda: FakeGpu(uuid="1a2b"), Detail.DEVICE_UUID_INVALID, id="uuid"),
        pytest.param(
            lambda: FakeGpu(uuid="MIG-1a2b3c4d-5e6f-4a1b-9c2d-3e4f5a6b7c8d"),
            Detail.DEVICE_UUID_INVALID,
            id="mig-uuid",
        ),
        pytest.param(lambda: FakeGpu(name="GPU\n"), Detail.DEVICE_NAME_INVALID, id="name-lf"),
        pytest.param(lambda: FakeGpu(name="x" * 65), Detail.DEVICE_NAME_INVALID, id="name-long"),
        pytest.param(lambda: FakeGpu(name=""), Detail.DEVICE_NAME_INVALID, id="name-empty"),
        pytest.param(lambda: FakeGpu(major=0), Detail.DEVICE_CAPABILITY_INVALID, id="capability"),
        pytest.param(lambda: FakeGpu(total_memory=1), Detail.DEVICE_MEMORY_INVALID, id="memory"),
        pytest.param(lambda: FakeGpu(cuda=None), Detail.CUDA_RUNTIME_INVALID, id="runtime"),
        pytest.param(
            lambda: FakeGpu(version="2.14.1.dev1+cu130"), Detail.TORCH_VERSION_INVALID, id="torch"
        ),
    ],
)
def test_a_device_that_does_not_qualify(
    reference: ModuleType, load: Callable[[], Any], detail: Detail
) -> None:
    code, stdout, stderr, _ = _run(load=load)

    not_run = {"status": "fail", "detail": "not_run_after_failure"}
    assert code == EXIT_STOPPED
    assert _result(reference, stdout)["checks"] == {
        "cuda_device": {"status": "fail", "detail": detail.value},
        "train_step": not_run,
        "compute": not_run,
        "logs": {"status": "pass", "detail": "ok"},
    }
    assert _verdict(reference, PASS, stdout, stderr) == "cuda_device_failed"


def test_a_device_that_does_not_open(reference: ModuleType) -> None:
    class Broken(FakeGpu):
        zeros = _raise

    _, stdout, _, _ = _run(load=Broken)

    checks = _result(reference, stdout)["checks"]
    assert checks["cuda_device"] == {"status": "fail", "detail": "device_open_failed"}


@pytest.mark.parametrize("prefix", ["", "GPU-", "gpu-"])
def test_the_uuid_is_printed_as_nvidia_smi_does(prefix: str) -> None:
    bare = "1A2B3C4D-5E6F-4A1B-9C2D-3E4F5A6B7C8D"

    assert p.device_facts(FakeGpu(uuid=prefix + bare)).uuid == f"GPU-{bare.lower()}"


# train_step and compute: the failures.


def test_the_train_step_passes_on_a_working_device() -> None:
    assert p.check_train_step(torch, "cpu") == Check.passed()


def test_the_gpu_steps_never_fall_back_to_the_cpu() -> None:
    # The CPU build has no CUDA: naming the device makes both fail instead of running elsewhere.
    assert p.check_train_step(torch, p.DEVICE) == Check.failed(Detail.TRAIN_STEP_ERROR)
    assert p.check_compute(torch, p.DEVICE, NONCE) == Check.failed(Detail.COMPUTE_ERROR)


@pytest.mark.parametrize(
    ("randn", "detail"),
    [
        pytest.param(_raise, "train_step_error", id="error"),
        pytest.param(
            lambda *shape, **placed: torch.full(shape, float("inf"), **placed),
            "train_step_not_finite",
            id="not-finite",
        ),
    ],
)
def test_a_failed_train_step(reference: ModuleType, randn: Any, detail: str) -> None:
    _, stdout, stderr, _ = _run(load=lambda: FakeGpu(overrides={"randn": randn}))

    result = _result(reference, stdout)
    assert result["checks"]["train_step"] == {"status": "fail", "detail": detail}
    assert result["checks"]["compute"] == {"status": "fail", "detail": "not_run_after_failure"}
    assert result["device"]["uuid"] == PASS["recorded"]["gpu_device"]
    assert _verdict(reference, PASS, stdout, stderr) == "train_step_failed"


def test_parameters_that_are_not_finite_after_the_step_fail(reference: ModuleType) -> None:
    class Overflowing(torch.optim.SGD):
        def step(self, closure: Any = None) -> None:  # type: ignore[override]
            with torch.no_grad():
                self.param_groups[0]["params"][-1].fill_(float("nan"))

    optim = SimpleNamespace(SGD=Overflowing)

    _, stdout, _, _ = _run(load=lambda: FakeGpu(overrides={"optim": optim}))

    checks = _result(reference, stdout)["checks"]
    assert checks["train_step"] == {"status": "fail", "detail": "train_step_not_finite"}


@pytest.mark.parametrize(
    ("matmul", "detail"),
    [
        pytest.param(_raise, "compute_error", id="error"),
        pytest.param(lambda a, b: a @ b + 0.25, "compute_not_exact", id="not-an-integer"),
        pytest.param(lambda a, b: a @ b * float("nan"), "compute_not_exact", id="nan"),
        pytest.param(lambda a, b: a @ b + 1000, "compute_not_exact", id="out-of-range"),
    ],
)
def test_a_failed_compute(reference: ModuleType, matmul: Any, detail: str) -> None:
    _, stdout, stderr, _ = _run(load=lambda: FakeGpu(overrides={"matmul": matmul}))

    checks = _result(reference, stdout)["checks"]
    assert checks["compute"] == {"status": "fail", "detail": detail}
    assert _verdict(reference, PASS, stdout, stderr) == "compute_failed"


def test_a_wrong_but_exact_product_is_the_clients_compute_mismatch(reference: ModuleType) -> None:
    _, stdout, stderr, _ = _run(
        load=lambda: FakeGpu(overrides={"matmul": lambda a, b: (b @ a).clamp(-256, 256)})
    )

    assert _result(reference, stdout)["checks"]["compute"]["status"] == "pass"
    assert _verdict(reference, PASS, stdout, stderr) == "compute_mismatch"


# logs, stderr and a stdout that fails.


@pytest.mark.parametrize("sink", ["failing", "closed"])
def test_a_marker_that_cannot_be_written_fails_logs(reference: ModuleType, sink: str) -> None:
    code, stdout, _, _ = _run(stderr=Failing(), stderr_closed=sink == "closed")

    checks = _result(reference, stdout)["checks"]
    assert code == EXIT_STOPPED
    assert checks["logs"] == {"status": "fail", "detail": "stderr_write_failed"}
    assert checks["compute"]["status"] == "pass"


def test_the_captured_output_follows_the_marker() -> None:
    _, _, stderr, _ = _run(captured=b"warning\n")

    assert stderr == b"SPRUT_CUDA_SMOKE_LOG cuda\nwarning\n"


@pytest.mark.parametrize("sink", ["failing", "closed"])
def test_a_result_that_cannot_be_written_exits_1_without_waiting(sink: str) -> None:
    clock = FakeClock()

    code = p.run(
        ["cuda", NONCE],
        stdout=Failing() if sink == "failing" else None,
        stderr=io.BytesIO(),
        stop=StopFlag(),
        load=lambda: FakeGpu(available=False),
        clock=clock,
        sleep=clock.sleep,
    )

    assert code == EXIT_RESULT_NOT_WRITTEN
    assert clock.sleeps == []


# Stop.


def test_without_sigterm_the_run_ends_by_itself_after_self_stop_seconds() -> None:
    code, stdout, _, clock = _run(load=lambda: FakeGpu(available=False), sigterm_after_sleeps=None)

    assert code == EXIT_SELF_STOPPED
    assert stdout.count(b"\n") == 1
    assert clock.now - 1000.0 == pytest.approx(PROTOCOL["limits"]["self_stop_seconds"])


STEPS = ["load_torch", "check_cuda_device", "check_train_step", "check_compute", "write_marker"]


@pytest.mark.parametrize("step", STEPS)
def test_a_sigterm_before_the_result_line_ends_the_run_at_the_next_boundary(
    monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    flag = StopFlag()
    ran: list[str] = []

    def wrap(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any) -> Any:
            ran.append(name)
            if name == step:
                flag.request()
            return real(*args)

        return wrapped

    for name in STEPS[1:]:
        monkeypatch.setattr(p, name, wrap(name, getattr(p, name)))

    code, stdout, _, clock = _run(stop=flag, load=wrap("load_torch", FakeGpu))

    assert code == EXIT_STOPPED
    assert stdout == b""
    assert clock.sleeps == []
    assert ran == STEPS[: STEPS.index(step) + 1]


# The module as a process: python -m sprut_worker.cuda_smoke.


def _env(*first: Path) -> dict[str, str]:
    path = os.pathsep.join(str(x) for x in (*first, SRC))
    return {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": path}


def _fake_torch(directory: Path, source: str) -> Path:
    (directory / "torch").mkdir()
    (directory / "torch" / "__init__.py").write_text(source, encoding="utf-8")
    return directory


@pytest.fixture
def process() -> Iterator[Callable[..., subprocess.Popen[bytes]]]:
    started: list[subprocess.Popen[bytes]] = []

    def start(*first: Path, argv: Sequence[str | bytes] = ("cuda", NONCE)) -> Any:
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-m", "sprut_worker.cuda_smoke", *argv],
            env=_env(*first),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        started.append(proc)
        return proc

    yield start
    for proc in started:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def _line_then_stop(
    proc: subprocess.Popen[bytes], *, after_line: Callable[[], None] = lambda: None
) -> tuple[bytes, bytes]:
    """The result line, then SIGTERM: exit 0 within 2 s and nothing more on stdout."""
    assert proc.stdout is not None
    assert proc.stderr is not None
    readable, _, _ = select.select([proc.stdout], [], [], 60)
    assert readable, "no result line within 60 s"
    line = proc.stdout.readline()
    after_line()
    proc.send_signal(signal.SIGTERM)
    start = time.monotonic()
    assert proc.wait(timeout=10) == EXIT_STOPPED
    assert time.monotonic() - start < 2
    assert proc.stdout.read() == b""
    return line, proc.stderr.read()


def test_the_process_with_the_cpu_build_reports_no_device(
    reference: ModuleType, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    line, stderr = _line_then_stop(process())

    checks = _result(reference, line)["checks"]
    assert checks["cuda_device"] == {"status": "fail", "detail": "cuda_unavailable"}
    assert stderr.startswith(b"SPRUT_CUDA_SMOKE_LOG cuda\n")


def test_only_the_result_line_reaches_stdout_and_stderr_stays_bounded(
    reference: ModuleType, tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    # A library that prints on both streams, past the buffers of Python and of the C library.
    noisy = _fake_torch(
        tmp_path,
        "import ctypes, os, sys\n"
        "print('python stdout')\n"
        "print('python stderr', file=sys.stderr)\n"
        "ctypes.CDLL(None).puts(b'C stdout')\n"
        "for fd in (1, 2):\n"
        "    os.write(fd, b'native noise without an end ' * 10000)\n"
        "raise ImportError('libtorch_cuda.so: cannot open shared object file')\n",
    )

    line, stderr = _line_then_stop(process(noisy))

    checks = _result(reference, line)["checks"]
    assert checks["cuda_device"] == {"status": "fail", "detail": "torch_import_failed"}
    assert stderr.startswith(b"SPRUT_CUDA_SMOKE_LOG cuda\n")
    assert b"native noise" in stderr
    assert len(stderr) < 2 * p.CAPTURE_MAX_BYTES
    assert _verdict(reference, PASS, line, stderr) == "cuda_device_failed"


# A torch that steps aside for the CPU build and makes it look like one GPU, with libraries that
# write straight to descriptor 1 while torch is imported, in every torch call of the checks, and
# from a thread after the result line (once the test creates "print-now").
_NOISY_GPU = """
import ctypes, os, sys, threading, time
from types import SimpleNamespace

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.remove(here)
del sys.modules["torch"]
libc = ctypes.CDLL(None)

def noise(text):
    os.write(1, text + b"\\n")
    os.write(2, text + b"\\n")
    libc.puts(text)  # stays in the buffer of the C library
    print(text)  # stays in the buffer of Python

noise(b"import noise" * 10000)
import torch
from torch.overrides import TorchFunctionMode

def holds_a_tensor(value):
    if isinstance(value, (list, tuple)):
        return any(map(holds_a_tensor, value))
    return isinstance(value, torch.Tensor)

class Gpu(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        given = kwargs or {}
        kwargs = {**given, "device": "cpu"} if given.get("device") == "cuda:0" else given
        noise(b"check noise")
        ON_CALL
        result = func(*args, **kwargs)
        if holds_a_tensor(result) and not holds_a_tensor([*args, *given.values()]):
            assert given.get("device") == "cuda:0", func  # made from no tensor: names the GPU
        return result

torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 1
torch.cuda.get_device_properties = lambda device: SimpleNamespace(
    uuid="UUID", name="NVIDIA GeForce RTX 4070", major=8, minor=9, total_memory=12282 << 20)
torch.version.cuda = "13.0"
Gpu().__enter__()

def late():
    while not os.path.exists(here + "/print-now"):
        time.sleep(0.005)
    noise(b"late noise")
    libc.fflush(None)
    sys.stdout.flush()
    os.mkdir(here + "/printed")

threading.Thread(target=late, daemon=True).start()
""".replace("UUID", PASS["recorded"]["gpu_device"].removeprefix("GPU-"))


def test_native_noise_in_every_phase_of_a_passing_run_stays_off_stdout(
    reference: ModuleType, tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    def late_noise() -> None:
        (tmp_path / "print-now").touch()
        deadline = time.monotonic() + 30
        while not (tmp_path / "printed").exists():
            assert time.monotonic() < deadline, "the thread did not print"
            time.sleep(0.005)

    noisy = _fake_torch(tmp_path, _NOISY_GPU.replace("ON_CALL", ""))

    line, stderr = _line_then_stop(process(noisy), after_line=late_noise)

    result = _result(reference, line)
    assert [check["status"] for check in result["checks"].values()] == ["pass"] * 4
    assert result["device"]["uuid"] == PASS["recorded"]["gpu_device"]
    assert stderr.startswith(b"SPRUT_CUDA_SMOKE_LOG cuda\n")
    assert b"import noise" in stderr
    assert len(stderr) <= PROTOCOL["limits"]["stderr_max_bytes"]
    assert _verdict(reference, PASS, line, stderr) is None


def test_a_sigterm_inside_a_check_of_the_process_ends_it_without_a_line(
    tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    signalled = _NOISY_GPU.replace("ON_CALL", "'randn' in repr(func) and os.kill(os.getpid(), 15)")

    proc = process(_fake_torch(tmp_path, signalled))
    stdout, stderr = proc.communicate(timeout=60)

    # Exit 0 without the marker: the run ended after the train step, before the logs step.
    assert (proc.returncode, stdout, stderr) == (EXIT_STOPPED, b"", b"")


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([], id="none"),
        pytest.param(["cuda", b"\xff" * 64], id="not-utf-8"),
        pytest.param(["cuda", NONCE, ""], id="empty-extra"),
        pytest.param(["cuda", "٣" * 64], id="other-digits"),
    ],
)
def test_the_process_refuses_arguments_before_it_loads_torch(
    tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]], argv: list[str | bytes]
) -> None:
    proc = process(_fake_torch(tmp_path, "import os\nos._exit(99)\n"), argv=argv)

    stdout, stderr = proc.communicate(timeout=30)

    assert (proc.returncode, stdout) == (EXIT_USAGE, b"")
    assert stderr.startswith(b"usage: ")


def test_the_reason_of_a_failed_check_is_on_stderr(
    tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    broken = _fake_torch(tmp_path, "raise ImportError('libcublas.so.13: missing')\n")

    _, stderr = _line_then_stop(process(broken))

    assert stderr == (
        b"SPRUT_CUDA_SMOKE_LOG cuda\ncuda_device: ImportError: libcublas.so.13: missing\n"
    )


def test_a_native_crash_leaves_no_result_line_and_is_reported(
    tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    proc = process(_fake_torch(tmp_path, "import os\nos.abort()\n"))

    stdout, stderr = proc.communicate(timeout=30)

    assert proc.returncode == -signal.SIGABRT
    assert stdout == b""
    assert b"Fatal Python error: Aborted" in stderr


def test_a_sigterm_while_torch_is_imported_ends_the_run_after_the_import(
    tmp_path: Path, process: Callable[..., subprocess.Popen[bytes]]
) -> None:
    proc = process(
        _fake_torch(
            tmp_path,
            "import os, signal\n"
            "os.kill(os.getpid(), signal.SIGTERM)\n"
            "raise ImportError('after the signal')\n",
        )
    )

    stdout, stderr = proc.communicate(timeout=30)

    assert (proc.returncode, stdout, stderr) == (EXIT_STOPPED, b"", b"")


def test_the_process_keeps_a_sigterm_that_arrives_while_the_program_is_imported() -> None:
    # As for the diagnostic program: only the handler that __main__ installs first can catch it.
    probe = (
        "import os, runpy, signal, sys\n"
        "class Hook:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'sprut_worker.cuda_smoke.program':\n"
        "            sys.meta_path.remove(self)\n"
        "            os.kill(os.getpid(), signal.SIGTERM)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Hook())\n"
        f"sys.argv = ['sprut_worker.cuda_smoke', 'cuda', '{NONCE}']\n"
        "runpy.run_module('sprut_worker.cuda_smoke', run_name='__main__', alter_sys=True)\n"
    )

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe], env=_env(), capture_output=True, timeout=60, check=False
    )

    assert (done.returncode, done.stdout) == (EXIT_STOPPED, b""), done.stderr


@pytest.mark.parametrize(("closed", "code"), [(1, EXIT_RESULT_NOT_WRITTEN), (2, EXIT_USAGE)])
def test_a_stream_closed_at_start_never_receives_the_other_one(closed: int, code: int) -> None:
    argv = ["cuda", NONCE] if closed == 1 else ["cuda"]
    command = [sys.executable, "-m", "sprut_worker.cuda_smoke", *argv]

    done = subprocess.run(  # noqa: S603
        ["/bin/sh", "-c", f'exec "$@" {closed}>&-', "sh", *command],
        env=_env(),
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == code
    assert done.stdout == b""
    assert b"sprut_cuda_smoke_result" not in done.stderr


def test_the_program_loads_torch_only_inside_the_run() -> None:
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import sprut_worker.cuda_smoke.program\n"
        "names = {m.split('.')[0] for m in sys.modules}\n"
        "print('\\n'.join(sorted(names - set(sys.stdlib_module_names) - {'__main__'})))\n"
    )

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-S", "-c", probe],
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert done.stdout.split() == [b"sprut_worker"], done.stderr


def test_torch_is_limited_to_the_cpus_of_the_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, int] = {}
    fake = SimpleNamespace(
        set_num_threads=lambda n: calls.update(intra=n),
        set_num_interop_threads=lambda n: calls.update(inter=n),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_CACHE_DISABLE", "TMPDIR"):
        monkeypatch.setenv(name, "64")

    assert p.load_torch() is fake

    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "2"
    assert os.environ["CUDA_CACHE_DISABLE"] == "1"
    assert os.environ["TMPDIR"] == "/dev/shm"  # noqa: S108
    assert calls == {"intra": 2, "inter": 1}
