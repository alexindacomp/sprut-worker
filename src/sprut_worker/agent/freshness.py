"""Profile keys, freshness and invalidation (docs/node-registry.md 7 Retention, 8; T17).

The reference ``profile_freshness`` (vectors task-profiles/freshness.json):
a stored OK or UNSTABLE profile may be used only while ``now - received_at
<= freshness_ms`` (15 minutes on the coordinator's monotonic clock) and the
fields it was measured with equal the current ones. Each difference names
its reason (``invalidated_by``, sorted): age; device (device_type,
device_id); threads (cpu_threads); limits (ram_bytes, vram_bytes); image
(image_digest); task (task_hash, model_hash, data_hash, dtype). A profile
that is not fresh gives PROFILE_EXPIRED and its times are not used.

The coordinator stores profiles and decides freshness for planning; the
agent itself never keeps or reuses a measured time (every ProfileTask runs
a fresh benchmark child), so ProfileKey and ``profile_freshness`` serve the
conformance vectors and any local caller that holds a profile.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from sprut.v1 import registry_pb2
from sprut_worker.agent.contract import FRESHNESS_MS, Invalidation, ReasonCode


@dataclass(frozen=True)
class ProfileKey:
    """The retention key: CPU and CUDA profiles of one task are separate records."""

    task_hash: str
    model_hash: str
    data_hash: str
    dtype: str
    device_type: registry_pb2.DeviceType.ValueType
    device_id: str


@dataclass(frozen=True)
class MeasuredWith:
    """Everything a profile was measured with (its key and the inputs that invalidate it)."""

    task_hash: str
    model_hash: str
    data_hash: str
    dtype: str
    device_type: registry_pb2.DeviceType.ValueType
    device_id: str
    cpu_threads: int
    ram_bytes: int
    vram_bytes: int
    image_digest: str

    @classmethod
    def of(cls, source: registry_pb2.TaskProfile | registry_pb2.ProfileTask) -> MeasuredWith:
        """Of a reported profile or of the task that is to be planned."""
        return cls(**{f.name: getattr(source, f.name) for f in fields(cls)})

    @property
    def key(self) -> ProfileKey:
        return ProfileKey(
            self.task_hash,
            self.model_hash,
            self.data_hash,
            self.dtype,
            self.device_type,
            self.device_id,
        )


_GROUPS: dict[Invalidation, tuple[str, ...]] = {
    Invalidation.DEVICE: ("device_type", "device_id"),
    Invalidation.IMAGE: ("image_digest",),
    Invalidation.LIMITS: ("ram_bytes", "vram_bytes"),
    Invalidation.TASK: ("task_hash", "model_hash", "data_hash", "dtype"),
    Invalidation.THREADS: ("cpu_threads",),
}


@dataclass(frozen=True)
class Freshness:
    fresh: bool
    invalidated_by: tuple[Invalidation, ...]
    reason_code: ReasonCode | None


def profile_freshness(
    measured: MeasuredWith, received_at_ms: int, current: MeasuredWith, now_ms: int
) -> Freshness:
    """Whether a profile measured with ``measured`` may still be used for ``current``."""
    reasons = set()
    if now_ms - received_at_ms > FRESHNESS_MS:
        reasons.add(Invalidation.AGE)
    for reason, names in _GROUPS.items():
        if any(getattr(measured, n) != getattr(current, n) for n in names):
            reasons.add(reason)
    ordered = tuple(sorted(reasons))
    if ordered:
        return Freshness(False, ordered, ReasonCode.PROFILE_EXPIRED)
    return Freshness(True, (), None)
