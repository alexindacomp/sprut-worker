"""Formats between the supervisor and the benchmark child, and their bounds.

Both sides use this module; the parsers validate everything they read, so a
broken or hostile child output is a ProtocolError, never a crash or an
unbounded allocation in the agent.

Spec (stdin of ``run``, at most MAX_SPEC_BYTES)::

    {"protocol": 1, "workload": "mlp-fixture-v1", "device_type": "cpu",
     "device_id": "cpu", "cpu_threads": 4, "ram_bytes": 1073741824,
     "microbatches": [8], "local_batches": [8, 16], "warmup_iterations": 10,
     "measured_iterations": 30, "fake": null}

Result (stdout of ``run``, at most MAX_RESULT_BYTES)::

    {"protocol": 1, "outcome": "measured", "series": [{"metric": "compute",
     "microbatch": 8, "local_batch": 0, "samples_us": [...]}, ...],
     "peak_ram_bytes": 123, "peak_vram_bytes": 0, "detail": ""}

``series`` are in the order of BenchmarkSpec.series_keys: per microbatch m
the COMPUTE series, then per local batch n the COPY and LOCAL_STEP series
of a local step of n examples in microbatches of m. ``detail`` is a short
diagnostic for the agent log only.

Probe (stdout of ``probe``, at most MAX_PROBE_BYTES): see ProbeResult.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

PROTOCOL_VERSION: Final = 1
MAX_SPEC_BYTES: Final = 64 * 1024
# 260 series x 200 samples of up to 16 digits is about 0.9 MB.
MAX_RESULT_BYTES: Final = 2 * 1024 * 1024
MAX_PROBE_BYTES: Final = 64 * 1024
MAX_TEXT_CHARS: Final = 256
MAX_SAFE_INTEGER: Final = 2**53 - 1
MAX_SERIES: Final = 260
MAX_SAMPLES: Final = 200
MAX_DEVICES: Final = 16
MAX_LIST_ITEMS: Final = 32

# Exit codes of the child.
EXIT_OK: Final = 0
EXIT_USAGE: Final = 2
EXIT_OUT_OF_MEMORY: Final = 3
EXIT_FAILED: Final = 4


class ProtocolError(ValueError):
    """A spec, result or probe document outside this format (never echoes its content)."""


class DeviceKind(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


class Metric(StrEnum):
    COMPUTE = "compute"
    COPY = "copy"
    LOCAL_STEP = "local_step"


class Outcome(StrEnum):
    MEASURED = "measured"
    OUT_OF_MEMORY = "out_of_memory"
    FAILED = "failed"


class FakeBehaviour(StrEnum):
    """What a fake benchmark does (tests and the integration test only)."""

    OK = "ok"
    UNSTABLE = "unstable"
    OOM = "oom"
    HANG = "hang"
    CRASH = "crash"
    EXIT = "exit"
    MALFORMED = "malformed"
    OVERSIZE = "oversize"
    ORPHAN = "orphan"


def text(value: str) -> str:
    """``value`` made safe for a diagnostic: printable characters only, at most 256."""
    return "".join(ch if ch.isprintable() else "?" for ch in value)[:MAX_TEXT_CHARS]


# --- parsing helpers ----------------------------------------------------------------


def _reject_constant(name: str) -> Any:
    raise ProtocolError(f"non-finite number {name}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("duplicate member")
        result[key] = value
    return result


def loads(raw: bytes, limit: int, what: str) -> dict[str, Any]:
    """One UTF-8 JSON object of at most ``limit`` bytes (no NaN, no duplicate members)."""
    if len(raw) > limit:
        raise ProtocolError(f"{what} is larger than {limit} bytes")
    try:
        document = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError(f"{what} is not UTF-8 JSON") from None
    if not isinstance(document, dict):
        raise ProtocolError(f"{what} is not a JSON object")
    return document


def dumps(document: Mapping[str, Any]) -> bytes:
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _members(document: Mapping[str, Any], where: str, names: set[str]) -> None:
    if set(document) != names:
        raise ProtocolError(f"{where} does not have exactly the members {sorted(names)}")


def _int(value: Any, where: str, low: int = 0, high: int = MAX_SAFE_INTEGER) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ProtocolError(f"{where} is not an integer in {low}..{high}")
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ProtocolError(f"{where} is not a boolean")
    return value


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or len(value) > MAX_TEXT_CHARS or not value.isprintable():
        raise ProtocolError(f"{where} is not a printable string of at most {MAX_TEXT_CHARS}")
    return value


def _ints(value: Any, where: str, max_items: int, low: int = 0) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ProtocolError(f"{where} is not a list of at most {max_items} items")
    return tuple(_int(item, where, low) for item in value)


def _version(document: Mapping[str, Any], where: str) -> None:
    if document.get("protocol") != PROTOCOL_VERSION or isinstance(document.get("protocol"), bool):
        raise ProtocolError(f"{where} has another protocol version")


# --- spec -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FakeSpec:
    """A fake benchmark: the fake backend and clock, or one fault (FakeBehaviour)."""

    behaviour: FakeBehaviour = FakeBehaviour.OK
    # Simulated duration of one forward/backward of 8 examples.
    compute_us: int = 1000

    def to_json(self) -> dict[str, Any]:
        return {"behaviour": self.behaviour.value, "compute_us": self.compute_us}

    @classmethod
    def from_json(cls, value: Any, where: str = "fake") -> FakeSpec:
        if not isinstance(value, dict):
            raise ProtocolError(f"{where} is not an object")
        _members(value, where, {"behaviour", "compute_us"})
        try:
            behaviour = FakeBehaviour(value["behaviour"])
        except ValueError:
            raise ProtocolError(f"{where}.behaviour is unknown") from None
        return cls(behaviour, _int(value["compute_us"], f"{where}.compute_us", 1, 10_000_000))


@dataclass(frozen=True)
class SeriesKey:
    metric: Metric
    microbatch: int
    local_batch: int = 0


_SPEC_MEMBERS: Final = {
    "protocol",
    "workload",
    "device_type",
    "device_id",
    "cpu_threads",
    "ram_bytes",
    "microbatches",
    "local_batches",
    "warmup_iterations",
    "measured_iterations",
    "fake",
}


@dataclass(frozen=True)
class BenchmarkSpec:
    """What the child measures and the limits it applies to itself before measuring."""

    workload: str
    device_type: DeviceKind
    device_id: str
    cpu_threads: int
    ram_bytes: int
    microbatches: tuple[int, ...]
    local_batches: tuple[int, ...]
    warmup_iterations: int
    measured_iterations: int
    fake: FakeSpec | None = None

    def series_keys(self) -> list[SeriesKey]:
        keys = []
        for microbatch in self.microbatches:
            keys.append(SeriesKey(Metric.COMPUTE, microbatch))
            for local_batch in self.local_batches:
                keys.append(SeriesKey(Metric.COPY, microbatch, local_batch))
                keys.append(SeriesKey(Metric.LOCAL_STEP, microbatch, local_batch))
        return keys

    def to_bytes(self) -> bytes:
        return dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "workload": self.workload,
                "device_type": self.device_type.value,
                "device_id": self.device_id,
                "cpu_threads": self.cpu_threads,
                "ram_bytes": self.ram_bytes,
                "microbatches": list(self.microbatches),
                "local_batches": list(self.local_batches),
                "warmup_iterations": self.warmup_iterations,
                "measured_iterations": self.measured_iterations,
                "fake": None if self.fake is None else self.fake.to_json(),
            }
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> BenchmarkSpec:
        document = loads(raw, MAX_SPEC_BYTES, "spec")
        _members(document, "spec", _SPEC_MEMBERS)
        _version(document, "spec")
        try:
            device_type = DeviceKind(document["device_type"])
        except ValueError:
            raise ProtocolError("spec.device_type is unknown") from None
        fake = document["fake"]
        spec = cls(
            workload=_str(document["workload"], "spec.workload"),
            device_type=device_type,
            device_id=_str(document["device_id"], "spec.device_id"),
            cpu_threads=_int(document["cpu_threads"], "spec.cpu_threads", 1, 4096),
            ram_bytes=_int(document["ram_bytes"], "spec.ram_bytes", 1),
            microbatches=_ints(document["microbatches"], "spec.microbatches", MAX_LIST_ITEMS, 1),
            local_batches=_ints(document["local_batches"], "spec.local_batches", MAX_LIST_ITEMS, 1),
            warmup_iterations=_int(document["warmup_iterations"], "spec.warmup_iterations"),
            measured_iterations=_int(
                document["measured_iterations"], "spec.measured_iterations", 1, MAX_SAMPLES
            ),
            fake=None if fake is None else FakeSpec.from_json(fake, "spec.fake"),
        )
        if not spec.microbatches or len(spec.series_keys()) > MAX_SERIES:
            raise ProtocolError("spec has no microbatch or too many series")
        return spec


# --- result ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Series:
    key: SeriesKey
    samples_us: tuple[int, ...]


@dataclass(frozen=True)
class BenchmarkResult:
    outcome: Outcome
    series: tuple[Series, ...] = ()
    peak_ram_bytes: int = 0
    peak_vram_bytes: int = 0
    detail: str = ""

    def to_bytes(self) -> bytes:
        return dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "outcome": self.outcome.value,
                "series": [
                    {
                        "metric": s.key.metric.value,
                        "microbatch": s.key.microbatch,
                        "local_batch": s.key.local_batch,
                        "samples_us": list(s.samples_us),
                    }
                    for s in self.series
                ],
                "peak_ram_bytes": self.peak_ram_bytes,
                "peak_vram_bytes": self.peak_vram_bytes,
                "detail": text(self.detail),
            }
        )

    @classmethod
    def from_bytes(cls, raw: bytes, spec: BenchmarkSpec) -> BenchmarkResult:
        """The result of ``spec``; a measured result must hold exactly the spec's series."""
        document = loads(raw, MAX_RESULT_BYTES, "result")
        _members(
            document,
            "result",
            {"protocol", "outcome", "series", "peak_ram_bytes", "peak_vram_bytes", "detail"},
        )
        _version(document, "result")
        try:
            outcome = Outcome(document["outcome"])
        except ValueError:
            raise ProtocolError("result.outcome is unknown") from None
        raw_series = document["series"]
        if not isinstance(raw_series, list) or len(raw_series) > MAX_SERIES:
            raise ProtocolError("result.series is not a bounded list")
        series = tuple(_series(item) for item in raw_series)
        if outcome == Outcome.MEASURED:
            if [s.key for s in series] != spec.series_keys():
                raise ProtocolError("result.series are not the series of the spec")
            if any(len(s.samples_us) != spec.measured_iterations for s in series):
                raise ProtocolError("a series does not have measured_iterations samples")
        elif series:
            raise ProtocolError("an unmeasured result has series")
        return cls(
            outcome=outcome,
            series=series,
            peak_ram_bytes=_int(document["peak_ram_bytes"], "result.peak_ram_bytes"),
            peak_vram_bytes=_int(document["peak_vram_bytes"], "result.peak_vram_bytes"),
            detail=_str(document["detail"], "result.detail"),
        )


def _series(value: Any) -> Series:
    if not isinstance(value, dict):
        raise ProtocolError("a series is not an object")
    _members(value, "series", {"metric", "microbatch", "local_batch", "samples_us"})
    try:
        metric = Metric(value["metric"])
    except ValueError:
        raise ProtocolError("series.metric is unknown") from None
    return Series(
        SeriesKey(
            metric,
            _int(value["microbatch"], "series.microbatch"),
            _int(value["local_batch"], "series.local_batch"),
        ),
        _ints(value["samples_us"], "series.samples_us", MAX_SAMPLES),
    )


# --- probe ----------------------------------------------------------------------------

_DEVICE_TEXT: Final = (
    "device_id",
    "failure",
    "gpu_uuid",
    "gpu_model",
    "compute_capability",
    "driver_version",
    "cuda_runtime_version",
)


_DEVICE_INTS: Final = ("memory_bytes", "free_memory_bytes")


@dataclass(frozen=True)
class ProbedDevice:
    """One device as the probe saw it; ``available`` only after a real training step on it."""

    device_type: DeviceKind
    device_id: str
    available: bool
    # Why it is not available (diagnostic text, not a reason code); "" when available.
    failure: str = ""
    gpu_uuid: str = ""
    gpu_model: str = ""
    compute_capability: str = ""
    driver_version: str = ""
    cuda_runtime_version: str = ""
    # Device memory (VRAM for CUDA, 0 for the CPU) and the part free at probe time.
    memory_bytes: int = 0
    free_memory_bytes: int = 0

    def to_json(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "device_type": self.device_type.value,
            "available": self.available,
        }
        document.update({name: getattr(self, name) for name in _DEVICE_INTS})
        document.update({name: text(getattr(self, name)) for name in _DEVICE_TEXT})
        return document

    @classmethod
    def from_json(cls, value: Any) -> ProbedDevice:
        if not isinstance(value, dict):
            raise ProtocolError("a device is not an object")
        _members(value, "device", {"device_type", "available", *_DEVICE_INTS, *_DEVICE_TEXT})
        try:
            device_type = DeviceKind(value["device_type"])
        except ValueError:
            raise ProtocolError("device.device_type is unknown") from None
        texts = {name: _str(value[name], f"device.{name}") for name in _DEVICE_TEXT}
        return cls(
            device_type=device_type,
            available=_bool(value["available"], "device.available"),
            memory_bytes=_int(value["memory_bytes"], "device.memory_bytes"),
            free_memory_bytes=_int(value["free_memory_bytes"], "device.free_memory_bytes"),
            **texts,
        )


@dataclass(frozen=True)
class GlooCheck:
    """The CPU Gloo check: ``evaluated`` is False when it could not run (no torch)."""

    evaluated: bool
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class ProbeResult:
    """The devices of the worker and the CPU Gloo check."""

    devices: tuple[ProbedDevice, ...]
    gloo: GlooCheck

    def to_bytes(self) -> bytes:
        return dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "devices": [d.to_json() for d in self.devices],
                "gloo": {
                    "evaluated": self.gloo.evaluated,
                    "passed": self.gloo.passed,
                    "detail": text(self.gloo.detail),
                },
            }
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> ProbeResult:
        document = loads(raw, MAX_PROBE_BYTES, "probe")
        _members(document, "probe", {"protocol", "devices", "gloo"})
        _version(document, "probe")
        devices = document["devices"]
        if not isinstance(devices, list) or len(devices) > MAX_DEVICES:
            raise ProtocolError("probe.devices is not a bounded list")
        gloo = document["gloo"]
        if not isinstance(gloo, dict):
            raise ProtocolError("probe.gloo is not an object")
        _members(gloo, "probe.gloo", {"evaluated", "passed", "detail"})
        check = GlooCheck(
            evaluated=_bool(gloo["evaluated"], "gloo.evaluated"),
            passed=_bool(gloo["passed"], "gloo.passed"),
            detail=_str(gloo["detail"], "gloo.detail"),
        )
        if check.passed and not check.evaluated:
            raise ProtocolError("probe.gloo passed without being evaluated")
        return cls(devices=tuple(ProbedDevice.from_json(d) for d in devices), gloo=check)
