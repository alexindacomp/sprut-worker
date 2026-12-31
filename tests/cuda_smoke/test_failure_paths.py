"""The CUDA smoke program when something is wrong with the GPU (TC19, TC22): every fact, every
non-finite value and every wrong product on its own, and every combination of outcomes, judged by
the result schema and the reference verdict of the pinned contracts. No test needs a GPU
(test_program.py: FakeGpu).
"""

from __future__ import annotations

import io
import itertools
import re
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch.overrides import TorchFunctionMode

from sprut_worker.cuda_smoke import program as p
from sprut_worker.cuda_smoke.program import Check, Detail
from sprut_worker.diagnostic.program import EXIT_STOPPED, StopFlag
from tests.conformance.vectors import REPO_ROOT, parametrize_cases
from tests.cuda_smoke.test_program import (
    ALL_CHECKS,
    MIB,
    NONCE,
    PASS,
    RUNS,
    FakeGpu,
    _raise,
    _result,
    _run,
    _verdict,
)
from tests.diagnostic.test_program import FakeClock

GPU_UUID: str = PASS["recorded"]["gpu_device"]
OK = {"status": "pass", "detail": "ok"}
NOT_RUN = {"status": "fail", "detail": "not_run_after_failure"}


def _gpu(**overrides: Any) -> Callable[[], FakeGpu]:
    return lambda: FakeGpu(overrides=overrides)


# The vectors whose stdout is not that of a conforming image; test_program.py has the others.


@parametrize_cases(RUNS, where=lambda c: c["observed"].get("stdout") != PASS["observed"]["stdout"])
def test_the_programs_output_removes_the_image_fault_of_a_vector(
    reference: ModuleType, case: dict[str, Any]
) -> None:
    _, stdout, stderr, _ = _run(["cuda", case["nonce"]])

    # Only a container that never started keeps its verdict: nothing it could print is looked at.
    expected = "gpu_start_refused" if case["observed"].get("start_refused") else None
    assert case["expected"] != "pass"
    assert _verdict(reference, case, stdout, stderr) == expected


# cuda_device: facts of real GPUs with the pinned build, then every fact that does not fit.


def _pinned_torch() -> tuple[str, str]:
    """The torch version of the CUDA lock and the CUDA version its variant names."""
    lock = (REPO_ROOT / "requirements" / "pytorch-cuda.txt").read_text(encoding="utf-8")
    found = re.findall(r"^torch==(\S+\+cu([0-9]+)([0-9])) ", lock, flags=re.MULTILINE)
    assert len(found) == 1
    version, major, minor = found[0]
    return version, f"{major}.{minor}"


@pytest.mark.parametrize(
    ("name", "major", "minor", "mib"),
    [
        ("NVIDIA GeForce RTX 4060 Laptop GPU", 8, 9, 8188),
        ("NVIDIA GeForce RTX 5090", 12, 0, 32607),
        ("Quadro RTX 5000 with Max-Q Design", 7, 5, 16384),
        ("NVIDIA A100-SXM4-80GB", 8, 0, 81920),
        ("x" * 64, 99, 99, 16777216),  # the bounds of the schema
    ],
)
def test_the_facts_of_a_gpu_with_the_pinned_build(
    reference: ModuleType, name: str, major: int, minor: int, mib: int
) -> None:
    version, cuda = _pinned_torch()

    _, stdout, stderr, _ = _run(
        load=lambda: FakeGpu(
            name=name,
            major=major,
            minor=minor,
            total_memory=mib * MIB,
            version=version,
            cuda=cuda,
        )
    )

    assert _result(reference, stdout)["device"] == {
        "uuid": GPU_UUID,
        "name": name,
        "capability": f"{major}.{minor}",
        "memory_mib": mib,
        "cuda_runtime": cuda,
        "torch": version,
    }
    assert _verdict(reference, PASS, stdout, stderr) is None


BARE_UUID = GPU_UUID.removeprefix("GPU-")


@pytest.mark.parametrize(
    ("facts", "detail"),
    [
        ({"uuid": BARE_UUID + "\n"}, "device_uuid_invalid"),
        ({"uuid": "GPU-GPU-" + BARE_UUID}, "device_uuid_invalid"),
        ({"uuid": BARE_UUID.replace("-", "")}, "device_uuid_invalid"),
        ({"uuid": "g" + BARE_UUID[1:]}, "device_uuid_invalid"),
        ({"uuid": None}, "device_uuid_invalid"),
        ({"name": "\x1b[2J\x1b[31mGPU"}, "device_name_invalid"),
        ({"name": "GPU\x00"}, "device_name_invalid"),
        ({"name": 'GPU"}}\r\n{"kind":"sprut_cuda_smoke_result"}'}, "device_name_invalid"),
        ({"name": "Видеокарта"}, "device_name_invalid"),
        ({"name": "GPU \u202e0704"}, "device_name_invalid"),
        ({"name": " GPU"}, "device_name_invalid"),
        ({"major": 100}, "device_capability_invalid"),
        ({"minor": 100}, "device_capability_invalid"),
        ({"minor": -1}, "device_capability_invalid"),
        ({"total_memory": 0}, "device_memory_invalid"),
        ({"total_memory": -MIB}, "device_memory_invalid"),
        ({"total_memory": 16777217 * MIB}, "device_memory_invalid"),
        ({"cuda": "13"}, "cuda_runtime_invalid"),
        ({"cuda": "13.0.1"}, "cuda_runtime_invalid"),
        ({"cuda": "0.1"}, "cuda_runtime_invalid"),
        ({"version": "2.14"}, "torch_version_invalid"),
        ({"version": "2.14.1+CU130"}, "torch_version_invalid"),
        ({"version": "2.14.1+cu130\n"}, "torch_version_invalid"),
        ({"version": "2.14.1+" + "a" * 17}, "torch_version_invalid"),
    ],
    ids=ascii,
)
def test_a_fact_outside_the_schema_fails_the_device(
    reference: ModuleType,
    capsys: pytest.CaptureFixture[str],
    facts: dict[str, Any],
    detail: str,
) -> None:
    code, stdout, stderr, _ = _run(load=lambda: FakeGpu(**facts))

    assert code == EXIT_STOPPED
    assert _result(reference, stdout)["checks"] == {
        "cuda_device": {"status": "fail", "detail": detail},
        "train_step": NOT_RUN,
        "compute": NOT_RUN,
        "logs": OK,
    }
    assert _verdict(reference, PASS, stdout, stderr) == "cuda_device_failed"
    # The reason goes to stderr as one line; a hostile fact cannot send control characters there.
    note = capsys.readouterr().err
    assert note.startswith("cuda_device: ValueError: ")
    assert note.endswith("\n")
    assert note[:-1].isprintable()


@pytest.mark.parametrize("call", ["is_available", "device_count", "get_device_properties"])
def test_a_device_query_that_raises_fails_the_device(reference: ModuleType, call: str) -> None:
    gpu = FakeGpu()
    setattr(gpu.cuda, call, _raise)

    _, stdout, _, _ = _run(load=lambda: gpu)

    checks = _result(reference, stdout)["checks"]
    assert checks["cuda_device"] == {"status": "fail", "detail": "device_open_failed"}


# train_step and compute.


def _out_of_memory(*args: Any, **kwargs: Any) -> Any:
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB. GPU 0 ...")


@pytest.mark.parametrize(
    ("call", "check", "detail"),
    [
        ("zeros", "cuda_device", "device_open_failed"),
        ("randn", "train_step", "train_step_error"),
        ("tensor", "compute", "compute_error"),
        ("matmul", "compute", "compute_error"),
    ],
)
def test_out_of_gpu_memory_fails_the_check_that_met_it(
    reference: ModuleType, call: str, check: str, detail: str
) -> None:
    gpu = FakeGpu(overrides={call: _out_of_memory})
    if call == "zeros":  # a method of the fake, not looked up in the overrides
        gpu.zeros = _out_of_memory  # type: ignore[method-assign]

    code, stdout, stderr, _ = _run(load=lambda: gpu)

    checks = _result(reference, stdout)["checks"]
    at = ALL_CHECKS.index(check)
    assert code == EXIT_STOPPED
    assert checks[check] == {"status": "fail", "detail": detail}
    assert all(checks[name]["status"] == "pass" for name in ALL_CHECKS[:at])
    assert all(checks[name] == NOT_RUN for name in ALL_CHECKS[at + 1 : 3])
    assert _verdict(reference, PASS, stdout, stderr) == f"{check}_failed"


def test_nothing_runs_on_the_gpu_after_a_failed_check() -> None:
    calls: list[str] = []

    def traced(name: str, result: Any = None) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return getattr(torch, name)(*args, **kwargs) if result is None else result

        return call

    names = ("manual_seed", "randn", "tensor", "matmul")
    _run(load=lambda: FakeGpu(count=2, overrides={n: traced(n) for n in names}))
    assert calls == []

    not_finite = torch.full((32, 64), float("nan"))
    _run(load=_gpu(randn=traced("randn", not_finite), **{n: traced(n) for n in names[2:]}))
    assert set(calls) == {"randn"}


def _holds_a_tensor(value: Any) -> bool:
    if isinstance(value, list | tuple):
        return any(map(_holds_a_tensor, value))
    return isinstance(value, torch.Tensor)


class _OnlyDevice(TorchFunctionMode):
    """A device that exists only here: every call that makes a tensor from no tensor (randn, the
    parameters of a layer, tensor, or any added later) must name it and float32; the CPU does it."""

    NAME = "cuda:7"

    def __init__(self) -> None:
        super().__init__()
        self.made: list[tuple[str, tuple[int, ...]]] = []

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        given = kwargs or {}
        moved = given | {"device": "cpu"} if given.get("device") == self.NAME else given
        result = func(*args, **moved)
        if isinstance(result, torch.Tensor) and not _holds_a_tensor([*args, *given.values()]):
            made = (func.__name__, tuple(result.shape))
            assert (given.get("device"), given.get("dtype")) == (self.NAME, torch.float32), made
            self.made.append(made)
        return result


def test_every_tensor_of_the_gpu_steps_is_made_on_the_given_device_in_float32() -> None:
    # Called below the check functions, which would turn the assertion into a failed check.
    with _OnlyDevice() as device:
        assert p.train_step(torch, device.NAME)
        layers = [("empty", s) for s in ((128, 64), (128,), (8, 128), (8,))]
        assert device.made == [*layers, ("randn", (32, 64)), ("randn", (32, 8))]
        device.made.clear()

        value = p.compute(torch, device.NAME, NONCE)
        assert device.made == [("tensor", (4096,)), ("tensor", (4096,))]

    assert value == p.compute(torch, "cpu", NONCE)


def _sequential(outputs: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    class Model(torch.nn.Sequential):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return outputs(super().forward(input))  # type: ignore[no-untyped-call]

    return Model


def _mse(loss: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    def mse_loss(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return loss(torch.nn.functional.mse_loss(torch.nan_to_num(outputs), targets))

    return mse_loss


def _bad_gradient(loss: torch.Tensor) -> torch.Tensor:
    loss.register_hook(lambda g: g * float("nan"))  # type: ignore[no-untyped-call]
    return loss


class _Idle(torch.optim.SGD):
    """Leaves the parameters as they are, so that nothing but the gradients is not finite."""

    def step(self, closure: Any = None) -> None:  # type: ignore[override]
        """No update."""


class _LastParameterOverflows(torch.optim.SGD):
    def step(self, closure: Any = None) -> None:  # type: ignore[override]
        with torch.no_grad():
            self.param_groups[0]["params"][0][-1, -1] = float("-inf")


def _same(value: torch.Tensor) -> torch.Tensor:
    return value


@pytest.mark.parametrize(
    ("outputs", "loss", "optimizer", "detail"),
    [
        pytest.param(_same, _same, torch.optim.SGD, "ok", id="nothing"),
        pytest.param(
            # NaN in one output of eight; _mse keeps the loss and every gradient finite.
            lambda t: t + torch.tensor([0.0] * 7 + [float("nan")]),
            _same,
            torch.optim.SGD,
            "train_step_not_finite",
            id="outputs",
        ),
        pytest.param(
            _same, lambda t: t + float("inf"), torch.optim.SGD, "train_step_not_finite", id="loss"
        ),
        pytest.param(_same, _bad_gradient, _Idle, "train_step_not_finite", id="gradients"),
        pytest.param(
            _same, _same, _LastParameterOverflows, "train_step_not_finite", id="one-parameter"
        ),
    ],
)
def test_each_value_of_the_train_step_must_be_finite_on_its_own(
    reference: ModuleType, outputs: Any, loss: Any, optimizer: Any, detail: str
) -> None:
    nn = SimpleNamespace(
        Linear=torch.nn.Linear,
        ReLU=torch.nn.ReLU,
        Sequential=_sequential(outputs),
        functional=SimpleNamespace(mse_loss=_mse(loss)),
    )

    _, stdout, _, _ = _run(load=_gpu(nn=nn, optim=SimpleNamespace(SGD=optimizer)))

    assert _result(reference, stdout)["checks"]["train_step"]["detail"] == detail


def _entry(value: Callable[[torch.Tensor], Any], row: int = 63, column: int = 63) -> Any:
    """A x B with one entry replaced."""

    def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        product = a @ b
        product[row, column] = value(product[row, column])
        return product

    return matmul


@pytest.mark.parametrize(
    "matmul",
    [
        pytest.param(_entry(lambda x: x + 0.5), id="one-half"),
        pytest.param(_entry(lambda x: x + 2**-10), id="one-nearly-exact"),
        pytest.param(_entry(lambda x: 257.0), id="one-above-the-range"),
        pytest.param(_entry(lambda x: -1e30), id="one-below-int16"),
        pytest.param(_entry(lambda x: float("-inf")), id="one-infinite"),
        pytest.param(lambda a, b: (a @ b)[:63], id="a-row-missing"),
        pytest.param(lambda a, b: torch.cat((a @ b, a[:1])), id="a-row-too-many"),
    ],
)
def test_a_product_that_cannot_be_encoded_exactly(reference: ModuleType, matmul: Any) -> None:
    _, stdout, stderr, _ = _run(load=_gpu(matmul=matmul))

    checks = _result(reference, stdout)["checks"]
    assert checks["compute"] == {"status": "fail", "detail": "compute_not_exact"}
    assert _verdict(reference, PASS, stdout, stderr) == "compute_failed"


@pytest.mark.parametrize("nonce", [NONCE, "0" * 64])
@pytest.mark.parametrize(
    "matmul",
    [
        pytest.param(_entry(lambda x: x - torch.sign(x) if x else 1.0, 0, 0), id="first-entry"),
        pytest.param(_entry(lambda x: x - torch.sign(x) if x else 1.0), id="last-entry"),
        pytest.param(lambda a, b: a.T @ b.T, id="inputs-transposed"),
        pytest.param(lambda a, b: (a @ b).T, id="result-transposed"),
        pytest.param(lambda a, b: b @ a, id="inputs-swapped"),
        pytest.param(lambda a, b: (a @ b).flip(0), id="rows-reversed"),
        pytest.param(lambda a, b: (a @ b).roll(1, dims=0), id="rows-shifted"),
        pytest.param(lambda a, b: torch.zeros(64, 64), id="zeros"),
    ],
)
def test_a_wrong_product_never_has_the_expected_value(
    reference: ModuleType, nonce: str, matmul: Any
) -> None:
    case = {**PASS, "nonce": nonce}
    container = {**PASS["observed"]["container"], "cmd": ["cuda", nonce]}
    case["observed"] = {**PASS["observed"], "container": container}

    right = _run(["cuda", nonce])
    wrong = _run(["cuda", nonce], load=_gpu(matmul=matmul))

    assert _verdict(reference, case, right[1], right[2]) is None
    assert _result(reference, wrong[1])["checks"]["compute"]["status"] == "pass"
    assert _verdict(reference, case, wrong[1], wrong[2]) == "compute_mismatch"


# Every line the program can print.


def test_every_combination_of_outcomes_prints_a_valid_line(
    reference: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    device_details = [
        Detail.TORCH_IMPORT_FAILED,
        Detail.CUDA_UNAVAILABLE,
        Detail.DEVICE_COUNT_NOT_ONE,
        Detail.DEVICE_OPEN_FAILED,
        Detail.DEVICE_UUID_INVALID,
        Detail.DEVICE_NAME_INVALID,
        Detail.DEVICE_CAPABILITY_INVALID,
        Detail.DEVICE_MEMORY_INVALID,
        Detail.CUDA_RUNTIME_INVALID,
        Detail.TORCH_VERSION_INVALID,
    ]
    largest = p.DeviceFacts(
        GPU_UUID, "x" * 64, "99.99", 16777216, "99.99", "999.999.999+" + "a" * 16
    )
    smallest = p.DeviceFacts(GPU_UUID, "x", "1.0", 1, "1.0", "0.0.0")
    assert largest.invalid() is None
    assert smallest.invalid() is None
    value = p.compute(torch, "cpu", NONCE)
    devices: list[tuple[Check, p.DeviceFacts | None]] = [
        (Check.failed(detail), None) for detail in device_details
    ]
    devices += [(Check.passed(), facts) for facts in (smallest, largest)]
    steps = [Check.passed(), *map(Check.failed, (Detail.TRAIN_STEP_ERROR,))]
    steps.append(Check.failed(Detail.TRAIN_STEP_NOT_FINITE))
    products = [Check.passed(value), Check.failed(Detail.COMPUTE_ERROR)]
    products.append(Check.failed(Detail.COMPUTE_NOT_EXACT))
    logs = [Check.passed(), Check.failed(Detail.STDERR_WRITE_FAILED)]
    printed: set[str] = set()

    for device, step, product, log in itertools.product(devices, steps, products, logs):
        monkeypatch.setattr(p, "check_cuda_device", lambda torch, d=device: d)
        monkeypatch.setattr(p, "check_train_step", lambda torch, device, s=step: s)
        monkeypatch.setattr(p, "check_compute", lambda torch, device, nonce, c=product: c)
        monkeypatch.setattr(p, "write_marker", lambda stderr, m=log: m)

        code, stdout, _, _ = _run(load=object)

        what = (device[0].detail, step.detail, product.detail, log.detail)
        checks = _result(reference, stdout)["checks"]
        printed |= {check["detail"] for check in checks.values()}
        failed = [name for name in ALL_CHECKS if checks[name]["status"] == "fail"]
        assert code == EXIT_STOPPED, what
        assert checks["cuda_device"]["detail"] == device[0].detail, what
        assert checks["train_step"] == (step.as_json() if device[0].ok else NOT_RUN), what
        ran = device[0].ok and step.ok
        assert checks["compute"] == (product.as_json() if ran else NOT_RUN), what
        assert checks["logs"] == log.as_json(), what
        verdict = _verdict(reference, PASS, stdout, PASS["observed"]["stderr"].encode())
        assert verdict == (f"{failed[0]}_failed" if failed else None), what

    assert printed == {detail.value for detail in Detail}


# Stop.


def test_a_sigterm_while_the_line_is_written_keeps_the_line_and_ends_at_once(
    reference: ModuleType,
) -> None:
    flag = StopFlag()
    clock = FakeClock()

    class Sink(io.BytesIO):
        def write(self, data: Any, /) -> int:
            flag.request()
            return super().write(data)

    out = Sink()
    code = p.run(
        ["cuda", NONCE],
        stdout=out,
        stderr=io.BytesIO(),
        stop=flag,
        load=FakeGpu,
        device="cpu",
        clock=clock,
        sleep=clock.sleep,
    )

    assert code == EXIT_STOPPED
    assert clock.sleeps == []
    assert out.getvalue() == PASS["observed"]["stdout"].encode()
    _result(reference, out.getvalue())
