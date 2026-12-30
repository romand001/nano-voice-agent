'''
Voice timers: the pending timers, each waiting in its own task, held in memory only.
'''

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Timer:
    """An active in-memory voice timer with a monotonic ID and timezone-aware due time."""

    id: int
    due: datetime   # local, timezone-aware


class Timers:
    """Manages pending in-memory voice timers and fires `on_elapsed` when each comes due."""

    def __init__(self):
        # the runtime sets what an elapsed timer does; until then it is only logged
        self.on_elapsed: Callable[[], Awaitable[None]] | None = None
        self._tasks: dict[Timer, asyncio.Task] = {}
        self._ids = itertools.count(1)

    @staticmethod
    def now() -> datetime:
        """Return the current local timezone-aware datetime."""
        return datetime.now().astimezone()

    def pending(self) -> list[Timer]:
        """Return all pending timers ordered soonest-due first."""
        return sorted(self._tasks, key=lambda timer: timer.due)

    def add(self, due: datetime) -> Timer:
        """Schedule a new timer for `due` and return it."""
        timer = Timer(next(self._ids), due)
        self._tasks[timer] = asyncio.get_running_loop().create_task(self._wait(timer))
        print(f'Timer {timer.id} set for {due:%H:%M:%S}')
        return timer

    def cancel(self, timer_id: int) -> Timer | None:
        """Cancel and remove the pending timer with `timer_id`, or return `None` if not found."""
        for timer in list(self._tasks):
            if timer.id == timer_id:
                self._tasks.pop(timer).cancel()
                print(f'Timer {timer.id} cancelled')
                return timer
        return None

    def cancel_next(self) -> Timer | None:
        """Cancel and remove the soonest pending timer, or return `None` when none exist."""
        pending = self.pending()
        if not pending:
            return None
        return self.cancel(pending[0].id)

    def modify_next(self, due: datetime) -> Timer | None:
        """Replace the soonest pending timer with one due at `due`, or return `None` when none exist."""
        if self.cancel_next() is None:
            return None
        return self.add(due)

    async def _wait(self, timer: Timer) -> None:
        await asyncio.sleep(max(0.0, (timer.due - self.now()).total_seconds()))
        del self._tasks[timer]
        print(f'Timer {timer.id} elapsed')

        # a failure to play is logged, never raised
        try:
            if self.on_elapsed:
                await self.on_elapsed()
        except Exception as e:
            print(f'Timer {timer.id} alarm failed: {e}')
