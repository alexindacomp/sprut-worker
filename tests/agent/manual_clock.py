"""A monotonic clock whose sleeps end only when the test advances it."""

from __future__ import annotations

import asyncio

_SETTLE_ROUNDS = 50


async def settle() -> None:
    """Lets every ready task run until the loop is idle (bounded)."""
    for _ in range(_SETTLE_ROUNDS):
        await asyncio.sleep(0)


class ManualClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (self.now + seconds, future)
        self._sleepers.append(entry)
        try:
            await future
        finally:
            if entry in self._sleepers:
                self._sleepers.remove(entry)

    @property
    def sleeping(self) -> int:
        return sum(1 for _, f in self._sleepers if not f.done())

    async def advance(self, seconds: float) -> None:
        """Moves the clock forward, waking every sleeper whose time came, in order."""
        await self.advance_to(self.now + seconds)

    async def advance_to(self, target: float) -> None:
        await settle()
        while True:
            due = [(t, f) for t, f in self._sleepers if t <= target and not f.done()]
            if not due:
                break
            at, _ = min(due, key=lambda entry: entry[0])
            self.now = max(self.now, at)
            for t, f in due:
                if t <= self.now and not f.done():
                    f.set_result(None)
            await settle()
        self.now = max(self.now, target)
        await settle()
