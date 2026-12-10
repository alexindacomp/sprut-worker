"""Out-of-memory classification shared by the benchmark child and the trainer.

Python raises MemoryError; torch's CPU allocator raises a RuntimeError
("DefaultCPUAllocator: can't allocate memory", also when RLIMIT_AS refuses
the mapping) and torch.OutOfMemoryError (a RuntimeError) for device memory.
All of them are out of memory (MEMORY_BUDGET), not a generic failure. torch
is not imported here, so the benchmark child stays torch-free.
"""

from __future__ import annotations

from typing import Final

_ALLOCATOR_MESSAGES: Final = ("can't allocate memory", "out of memory")


def is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return any(message in text for message in _ALLOCATOR_MESSAGES)
