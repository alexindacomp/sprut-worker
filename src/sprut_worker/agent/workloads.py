"""Which ProfileTask this worker can run: its image and its pre-approved workloads.

The hashes of a workload are the object_hash of its documents
(sprut_worker.benchmark.workloads). A task for another image or with
another task hash, model hash or dtype is REJECTED with VERSION_MISMATCH;
another data hash is DATA_HASH_MISMATCH (docs/node-registry.md 7, REJECTED;
T13).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import cast

from sprut.v1 import registry_pb2
from sprut_worker.agent.canonical_json import JsonValue, object_hash
from sprut_worker.agent.contract import ReasonCode
from sprut_worker.benchmark.workloads import WORKLOADS, MlpWorkload


@dataclass(frozen=True)
class KnownWorkload:
    name: str
    task_hash: str
    model_hash: str
    data_hash: str
    dtype: str


def known_workload(workload: MlpWorkload) -> KnownWorkload:
    return KnownWorkload(
        name=workload.name,
        task_hash=object_hash(cast(JsonValue, workload.task_document())),
        model_hash=object_hash(cast(JsonValue, workload.model_document())),
        data_hash=object_hash(cast(JsonValue, workload.data_document())),
        dtype=workload.dtype,
    )


@cache
def known_workloads() -> dict[str, KnownWorkload]:
    """The workloads of this image by task hash."""
    known = (known_workload(w) for w in WORKLOADS.values())
    return {w.task_hash: w for w in known}


def workload_refusal(
    task: registry_pb2.ProfileTask, image_digest: str
) -> tuple[KnownWorkload | None, ReasonCode | None]:
    """The workload of ``task``, or the reason code of its refusal."""
    if not image_digest or task.image_digest != image_digest:
        return None, ReasonCode.VERSION_MISMATCH
    workload = known_workloads().get(task.task_hash)
    if workload is None or task.model_hash != workload.model_hash or task.dtype != workload.dtype:
        return None, ReasonCode.VERSION_MISMATCH
    if task.data_hash != workload.data_hash:
        return None, ReasonCode.DATA_HASH_MISMATCH
    return workload, None
