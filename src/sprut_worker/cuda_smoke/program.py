"""One run of the CUDA smoke image, CUDA smoke protocol version 1.

Normative: sprut-contracts docs/diagnostic-protocol.md section 7 (7.3 behaviour, 7.4 check
product), registry/cuda-smoke-protocol.json (constants and limits) and
schemas/cuda-smoke-result.schema.json (the closed result format).

A run, in this order: the SIGTERM handler (``__main__`` installs a recording one before it imports
this module); the arguments, exactly ``cuda <nonce>`` (anything else: nothing on stdout, exit 2);
``cuda_device`` (torch loads, exactly one CUDA device is visible and opens, every fact of it fits
the result schema); ``train_step``; ``compute``; the marker line on stderr (``logs``); one result
line on stdout; then the wait for SIGTERM of the diagnostic program (exit 0, or 3 after
SELF_STOP_SECONDS). A SIGTERM before the result line ends the run at the next step boundary:
nothing on stdout, exit 0.

A check never ends the program: any exception inside it becomes ``fail`` with a lower_snake detail,
and the GPU checks after a failed one are not run and fail with their own detail. Every GPU step
names the device explicitly; nothing falls back to the CPU.

stdout carries only the result line, also when a native library prints: the run keeps private
copies of stdout and stderr, and descriptors 1 and 2 point to a file in memory while torch and the
CUDA libraries run. The first CAPTURE_MAX_BYTES of it follow the marker on stderr, so the marker is
always within the first bytes of stderr and stderr stays bounded. A crash of a native library is
still reported there (faulthandler). No file is written, no network is used and no environment
variable is read for behaviour.
"""

from __future__ import annotations

import enum
import faulthandler
import fcntl
import hashlib
import json
import os
import re
import struct
import sys
import time
from collections.abc import Callable, Sequence, Sized
from dataclasses import asdict, dataclass
from typing import Any, Literal

from sprut_worker.diagnostic.program import (
    EXIT_RESULT_NOT_WRITTEN,
    EXIT_STOPPED,
    EXIT_USAGE,
    BinarySink,
    StopFlag,
    wait_for_stop,
)

# registry/cuda-smoke-protocol.json; tests/cuda_smoke compares them with the pinned contracts.
PROTOCOL_VERSION = 1
RESULT_KIND = "sprut_cuda_smoke_result"
MODE = "cuda"
COMPUTE_SEED_PREFIX = "sprut-cuda-smoke-compute:"
COMPUTE_SIZE = 64
COMPUTE_VALUES = (-2, -1, 0, 1, 2)
LOG_MARKER_PREFIX = "SPRUT_CUDA_SMOKE_LOG "
SELF_STOP_SECONDS = 300.0  # limits.self_stop_seconds

DEVICE = "cuda:0"
# The CPUs of the run profile (registry/run-profiles.json, cuda_smoke limits.cpus): torch would
# otherwise start one thread per CPU of the host.
CPU_THREADS = 2
# What torch and the CUDA libraries printed, repeated on stderr up to this size (stderr_max_bytes
# is 65536).
CAPTURE_MAX_BYTES = 16 * 1024

_COMPUTE_MAX = COMPUTE_SIZE * max(COMPUTE_VALUES) ** 2  # the largest possible entry of A x B
_NOTE_MAX_CHARS = 1000
_NONCE = re.compile(r"[0-9a-f]{64}")  # nonce_pattern, used with fullmatch
_USAGE = b"usage: python3 -m sprut_worker.cuda_smoke cuda <nonce>\n"

# The closed patterns of ``device`` in schemas/cuda-smoke-result.schema.json, used with fullmatch.
_UUID = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,63}")
_MAJOR_MINOR = re.compile(r"[1-9][0-9]?\.[0-9]{1,2}")
_TORCH = re.compile(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(\+[a-z0-9]{1,16})?")
_MEMORY_MIB_MAX = 16777216


class Detail(enum.StrEnum):
    """``detail`` of a check: ``ok`` for a pass, otherwise why it failed (informational)."""

    OK = "ok"
    # cuda_device
    TORCH_IMPORT_FAILED = "torch_import_failed"
    CUDA_UNAVAILABLE = "cuda_unavailable"  # no driver, no device, or a driver too old for torch
    DEVICE_COUNT_NOT_ONE = "device_count_not_one"
    DEVICE_OPEN_FAILED = "device_open_failed"
    DEVICE_UUID_INVALID = "device_uuid_invalid"
    DEVICE_NAME_INVALID = "device_name_invalid"
    DEVICE_CAPABILITY_INVALID = "device_capability_invalid"
    DEVICE_MEMORY_INVALID = "device_memory_invalid"
    CUDA_RUNTIME_INVALID = "cuda_runtime_invalid"
    TORCH_VERSION_INVALID = "torch_version_invalid"
    # train_step and compute
    NOT_RUN = "not_run_after_failure"  # an earlier GPU check failed
    TRAIN_STEP_ERROR = "train_step_error"
    TRAIN_STEP_NOT_FINITE = "train_step_not_finite"
    COMPUTE_ERROR = "compute_error"
    COMPUTE_NOT_EXACT = "compute_not_exact"  # an entry that is no integer or out of range
    # logs
    STDERR_WRITE_FAILED = "stderr_write_failed"


@dataclass(frozen=True)
class Check:
    """One check of the result line; ``value`` only on a passed compute."""

    status: Literal["pass", "fail"]
    detail: Detail
    value: str | None = None

    @classmethod
    def passed(cls, value: str | None = None) -> Check:
        return cls("pass", Detail.OK, value)

    @classmethod
    def failed(cls, detail: Detail) -> Check:
        return cls("fail", detail)

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def as_json(self) -> dict[str, str]:
        member = {"status": self.status, "detail": self.detail.value}
        if self.value is not None:
            member["value"] = self.value
        return member


@dataclass(frozen=True)
class DeviceFacts:
    """``device`` of the result line, in the order of the schema."""

    uuid: str
    name: str
    capability: str
    memory_mib: int
    cuda_runtime: str
    torch: str

    def invalid(self) -> Detail | None:
        """The first fact that does not fit the closed schema; None when the line may carry it."""
        for ok, detail in (
            (_UUID.fullmatch(self.uuid), Detail.DEVICE_UUID_INVALID),
            (_NAME.fullmatch(self.name), Detail.DEVICE_NAME_INVALID),
            (_MAJOR_MINOR.fullmatch(self.capability), Detail.DEVICE_CAPABILITY_INVALID),
            (1 <= self.memory_mib <= _MEMORY_MIB_MAX, Detail.DEVICE_MEMORY_INVALID),
            (_MAJOR_MINOR.fullmatch(self.cuda_runtime), Detail.CUDA_RUNTIME_INVALID),
            (_TORCH.fullmatch(self.torch), Detail.TORCH_VERSION_INVALID),
        ):
            if not ok:
                return detail
        return None


class _NotExactError(ValueError):
    """An entry of the product that is not an integer of the possible range."""


def parse_arguments(argv: Sequence[str]) -> str | None:
    """The nonce of ``cuda <nonce>``; None refuses anything else."""
    if len(argv) == 2 and argv[0] == MODE and _NONCE.fullmatch(argv[1]):
        return argv[1]
    return None


def load_torch() -> Any:
    """Imports torch with its thread pools limited to the CPUs of the container."""
    # Read by OpenMP and MKL when their libraries load. The CUDA JIT cache would go to $HOME,
    # which does not exist; the kernels used here are compiled in for every supported GPU.
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    # torch.optim imports torch's compiler, which asks for a temporary directory while it loads and
    # raises without one. The root is read-only and the state volume is not for this; the
    # container's own /dev/shm is the only other writable place.
    os.environ["TMPDIR"] = "/dev/shm"  # noqa: S108
    import torch

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    return torch


def device_facts(torch: Any) -> DeviceFacts:
    properties = torch.cuda.get_device_properties(DEVICE)
    # torch gives the UUID without the prefix that nvidia-smi (and the client) uses.
    uuid = str(properties.uuid).lower().removeprefix("gpu-")
    return DeviceFacts(
        uuid=f"GPU-{uuid}",
        name=str(properties.name),
        capability=f"{properties.major}.{properties.minor}",
        memory_mib=int(properties.total_memory) // (1024 * 1024),
        cuda_runtime=str(torch.version.cuda),
        torch=str(torch.__version__),
    )


def check_cuda_device(torch: Any) -> tuple[Check, DeviceFacts | None]:
    """Section 7.3 item 1; the facts are given exactly when the check passed."""
    try:
        if not torch.cuda.is_available():
            return Check.failed(Detail.CUDA_UNAVAILABLE), None
        if torch.cuda.device_count() != 1:
            return Check.failed(Detail.DEVICE_COUNT_NOT_ONE), None
        torch.zeros(1, device=DEVICE).item()
        facts = device_facts(torch)
    except Exception as exc:
        _note("cuda_device", exc)
        return Check.failed(Detail.DEVICE_OPEN_FAILED), None
    invalid = facts.invalid()
    if invalid is not None:
        _note("cuda_device", ValueError(repr(facts)))
        return Check.failed(invalid), None
    return Check.passed(), facts


def train_step(torch: Any, device: str) -> bool:
    """One forward, backward and optimizer step of a small fixed model in float32; whether the
    outputs, the loss, the gradients and the updated parameters are all finite."""
    torch.manual_seed(0)
    placed = {"device": device, "dtype": torch.float32}
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128, **placed),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 8, **placed),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    inputs = torch.randn(32, 64, **placed)
    targets = torch.randn(32, 8, **placed)
    outputs = model(inputs)
    loss = torch.nn.functional.mse_loss(outputs, targets)
    loss.backward()
    gradients = [p.grad for p in model.parameters()]
    finite = all(bool(torch.isfinite(t).all()) for t in (outputs, loss, *gradients))
    optimizer.step()
    return finite and all(bool(torch.isfinite(p).all()) for p in model.parameters())


def check_train_step(torch: Any, device: str) -> Check:
    try:
        finite = train_step(torch, device)
    except Exception as exc:
        _note("train_step", exc)
        return Check.failed(Detail.TRAIN_STEP_ERROR)
    return Check.passed() if finite else Check.failed(Detail.TRAIN_STEP_NOT_FINITE)


def matrices(nonce: str) -> tuple[list[int], list[int]]:
    """Section 7.4: the entries of A and B, row by row, from the SHA-256 blocks of the nonce."""
    seed = (COMPUTE_SEED_PREFIX + nonce).encode("utf-8")
    size = COMPUTE_SIZE * COMPUTE_SIZE
    stream = b"".join(
        hashlib.sha256(seed + block.to_bytes(4, "big")).digest()
        for block in range(-(-2 * size // hashlib.sha256().digest_size))
    )
    entries = [COMPUTE_VALUES[byte % len(COMPUTE_VALUES)] for byte in stream[: 2 * size]]
    return entries[:size], entries[size:]


def encode_product(entries: Sequence[float]) -> str:
    """Section 7.4 ``value``: the SHA-256 of the entries as int16 big-endian. Only exact integers
    of the possible range are encoded; anything else (NaN included) raises _NotExactError."""
    if len(entries) != COMPUTE_SIZE * COMPUTE_SIZE:
        raise _NotExactError(f"{len(entries)} entries")
    for entry in entries:
        if not entry.is_integer() or abs(entry) > _COMPUTE_MAX:
            raise _NotExactError(f"entry {entry!r}")
    return hashlib.sha256(struct.pack(f">{len(entries)}h", *map(int, entries))).hexdigest()


def compute(torch: Any, device: str, nonce: str) -> str:
    """Section 7.4: C = A x B on the device in float32, then the value of its entries."""
    a, b = (
        torch.tensor(m, device=device, dtype=torch.float32).reshape(COMPUTE_SIZE, COMPUTE_SIZE)
        for m in matrices(nonce)
    )
    return encode_product(torch.matmul(a, b).flatten().tolist())


def check_compute(torch: Any, device: str, nonce: str) -> Check:
    try:
        return Check.passed(compute(torch, device, nonce))
    except _NotExactError as exc:
        _note("compute", exc)
        return Check.failed(Detail.COMPUTE_NOT_EXACT)
    except Exception as exc:
        _note("compute", exc)
        return Check.failed(Detail.COMPUTE_ERROR)


def write_marker(stderr: BinarySink | None) -> Check:
    """Section 7.3 item 4: the marker line on stderr; ``logs`` passes when that succeeded."""
    if stderr is None:
        return Check.failed(Detail.STDERR_WRITE_FAILED)
    try:
        stderr.write(f"{LOG_MARKER_PREFIX}{MODE}\n".encode("ascii"))
        stderr.flush()
    except Exception:
        return Check.failed(Detail.STDERR_WRITE_FAILED)
    return Check.passed()


def result_line(checks: dict[str, Check], device: DeviceFacts | None) -> bytes:
    """Section 7.3 item 5: one compact JSON object and LF."""
    result: dict[str, Any] = {
        "kind": RESULT_KIND,
        "protocol_version": PROTOCOL_VERSION,
        "mode": MODE,
        "checks": {name: check.as_json() for name, check in checks.items()},
    }
    if device is not None:
        result["device"] = asdict(device)
    text = json.dumps(result, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return text.encode("ascii") + b"\n"


def run(
    argv: Sequence[str],
    *,
    stdout: BinarySink | None,
    stderr: BinarySink | None,
    stop: StopFlag,
    captured: Callable[[], bytes] = lambda: b"",
    load: Callable[[], Any] = load_torch,
    device: str = DEVICE,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    self_stop_seconds: float = SELF_STOP_SECONDS,
) -> int:
    """One run after the SIGTERM handler is installed; returns the exit status.

    ``captured`` gives what the native libraries printed; ``load`` and ``device`` are replaced
    only by tests, which have no GPU.
    """
    nonce = parse_arguments(argv)
    if nonce is None:
        _write_quietly(stderr, _USAGE)
        return EXIT_USAGE

    torch: Any = None
    facts: DeviceFacts | None = None
    cuda_device = Check.failed(Detail.TORCH_IMPORT_FAILED)
    try:
        torch = load()
    except Exception as exc:
        _note("cuda_device", exc)
    if stop.requested():
        return EXIT_STOPPED
    if torch is not None:
        cuda_device, facts = check_cuda_device(torch)
    if stop.requested():
        return EXIT_STOPPED

    not_run = Check.failed(Detail.NOT_RUN)
    step = check_train_step(torch, device) if cuda_device.ok else not_run
    if stop.requested():
        return EXIT_STOPPED
    product = check_compute(torch, device, nonce) if step.ok else not_run
    if stop.requested():
        return EXIT_STOPPED

    logs = write_marker(stderr)
    _write_quietly(stderr, captured())
    if stop.requested():
        return EXIT_STOPPED
    if stdout is None:
        return EXIT_RESULT_NOT_WRITTEN
    checks = {"cuda_device": cuda_device, "train_step": step, "compute": product, "logs": logs}
    try:
        stdout.write(result_line(checks, facts))
        stdout.flush()
    except Exception:
        return EXIT_RESULT_NOT_WRITTEN
    return wait_for_stop(stop, timeout=self_stop_seconds, clock=clock, sleep=sleep)


class Descriptor:
    """A BinarySink that writes straight to a file descriptor."""

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def write(self, data: bytes, /) -> int:
        view = memoryview(data)
        while view:
            view = view[os.write(self.fd, view) :]
        return len(data)

    def flush(self) -> None:
        """Nothing is buffered."""


def take_streams() -> tuple[Descriptor | None, Descriptor | None, Callable[[], bytes]]:
    """Private copies of stdout and stderr (None: closed at start), then descriptors 1 and 2 on a
    file in memory; the last value reads the first CAPTURE_MAX_BYTES of that file."""
    stdout, stderr = _private_copy(1), _private_copy(2)
    try:
        fd = os.memfd_create("captured-output")
    except OSError:  # nothing to repeat then, but still not on stdout
        fd = os.open(os.devnull, os.O_RDWR | os.O_CLOEXEC)
    capture = _from_3(fd)
    os.close(fd)
    os.dup2(capture, 1)
    os.dup2(capture, 2)

    def captured() -> bytes:
        data = os.pread(capture, CAPTURE_MAX_BYTES, 0)
        return data if not data or data.endswith(b"\n") else data + b"\n"

    return stdout, stderr, captured


def main(argv: Sequence[str] | None = None, *, early_sigterms: Sized = ()) -> int:
    """The entry point: the SIGTERM handler first, then the run on private copies of the streams.

    ``early_sigterms`` is what the provisional handler of ``__main__`` recorded before this module
    was imported; a SIGTERM that arrived at any point before is a stop request.
    """
    stop = StopFlag()
    stop.install()
    if len(early_sigterms) > 0:
        stop.request()
    stdout, stderr, captured = take_streams()
    if stderr is not None:
        faulthandler.enable(file=stderr.fd)
    return run(
        sys.argv[1:] if argv is None else argv,
        stdout=stdout,
        stderr=stderr,
        stop=stop,
        captured=captured,
    )


def _private_copy(fd: int) -> Descriptor | None:
    try:
        return Descriptor(_from_3(fd))
    except OSError:
        return None


def _from_3(fd: int) -> int:
    """A copy that never lands on a standard descriptor that was closed at start."""
    return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)


def _write_quietly(sink: BinarySink | None, data: bytes) -> None:
    if sink is None or not data:
        return
    try:
        sink.write(data)
        sink.flush()
    except Exception:  # noqa: S110 - best effort: the checks and the exit status say it all
        pass


def _note(check: str, exc: Exception) -> None:
    """Why a check failed, for whoever reads the container's stderr (into the captured output)."""
    try:
        text = f"{check}: {type(exc).__name__}: {exc}"[:_NOTE_MAX_CHARS]
        print(text, file=sys.stderr, flush=True)
    except Exception:  # noqa: S110 - best effort: the detail is in the result line
        pass
