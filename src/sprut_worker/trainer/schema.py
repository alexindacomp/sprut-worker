"""Tensor schema rules, flatten offsets and tensor_schema_hash (docs/collectives.md 5.2).

Pure Python (no torch): the agent and the conformance tests use it as well.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sprut_worker.agent.canonical_json import object_hash
from sprut_worker.trainer import contract as c


class SchemaError(ValueError):
    """The tensor list breaks a rule; ``violation`` is its name in tensor_schema.violations."""

    def __init__(self, violation: str) -> None:
        super().__init__(f"tensor schema: {violation}")
        self.violation = violation


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "shape": list(self.shape)}


@dataclass(frozen=True)
class TensorSlot:
    """One tensor in the flat buffer: elements offset..offset+elements-1, row-major."""

    name: str
    offset: int
    elements: int
    shape: tuple[int, ...]


@dataclass(frozen=True)
class TensorLayout:
    slots: tuple[TensorSlot, ...]
    total_elements: int
    tensor_schema_hash: str


def tensor_schema_hash(tensors: Sequence[TensorSpec]) -> str:
    """object_hash of {"kind": "tensor_schema", "tensors": [...]} in list order."""
    return object_hash(
        {"kind": "tensor_schema", "tensors": [t.to_json() for t in tensors]}, "tensor_schema"
    )


def tensor_layout(tensors: Sequence[TensorSpec]) -> TensorLayout:
    """The flatten layout of a valid tensor list; SchemaError with the first broken rule."""
    names = [t.name for t in tensors]
    sizes = [math.prod(t.shape) for t in tensors]
    rules: tuple[tuple[str, Callable[[], bool]], ...] = (
        ("tensor_count", lambda: not 1 <= len(tensors) <= c.MAX_TENSORS),
        ("tensor_name", lambda: any(not c.TENSOR_NAME_PATTERN.fullmatch(n) for n in names)),
        ("tensor_name_duplicate", lambda: len(set(names)) != len(names)),
        ("tensor_dtype", lambda: any(t.dtype not in c.TENSOR_DTYPE_BYTES for t in tensors)),
        (
            "tensor_shape",
            lambda: any(
                not 1 <= len(t.shape) <= c.MAX_DIMS or any(d < 1 for d in t.shape) for t in tensors
            ),
        ),
        ("tensor_total", lambda: sum(sizes) > c.MAX_TOTAL_ELEMENTS),
    )
    for violation, broken in rules:
        if broken():
            raise SchemaError(violation)
    slots, offset = [], 0
    for tensor, size in zip(tensors, sizes, strict=True):
        slots.append(TensorSlot(tensor.name, offset, size, tensor.shape))
        offset += size
    return TensorLayout(tuple(slots), offset, tensor_schema_hash(tensors))
