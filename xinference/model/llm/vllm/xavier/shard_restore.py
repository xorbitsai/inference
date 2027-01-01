# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""A bounded, shared read of one replica's own LMCache snapshots."""

import asyncio
from typing import Any, Callable, Coroutine, Optional

# Bound the wait for a worker that exited without returning its lease.
_SHARD_BARRIER_TIMEOUT = 5.0


class ShardRestore:
    """All TP/PP workers read one window while the actor fetches the next.

    The actor runs on one event loop. Advancing the cursor, releasing the old
    lease and notifying waiters must happen together, without yielding. A worker
    requesting the next window has finished both receive lanes of this one.
    """

    def __init__(
        self,
        lease: str,
        keys: list[int],
        shards: int,
        size: int,
        reserve: Callable[[str, list[int]], Coroutine[Any, Any, bool]],
        release: Callable[[str], None],
        *,
        lookahead: bool = True,
    ) -> None:
        self.keys = keys
        self._lease = lease
        self._shards = shards
        self._expected = [0] * shards
        self._size = size
        self._reserve = reserve
        self._release = release
        self._lookahead = lookahead
        self._start = 0
        self._end = min(size, len(keys))
        self._current = self._fetch(0)
        self._ahead: Optional[asyncio.Task[bool]] = None
        self._finished: set[int] = set()
        self._advanced = asyncio.Event()
        self._stopped = False

    def _fetch(self, start: int) -> asyncio.Task[bool]:
        return asyncio.create_task(
            self._reserve(
                f"{self._lease}:{start}", self.keys[start : start + self._size]
            )
        )

    async def acquire(self, shard: int, start: int) -> int:
        """Return the exclusive end offset, or zero for local recomputation."""
        if self._stopped or not 0 <= shard < self._shards:
            return 0
        if start < 0 or self._expected[shard] != start or start >= len(self.keys):
            return 0
        self._expected[shard] = -1  # Reject out-of-order or duplicate calls.
        if start == self._end:
            self._finished.add(shard)
            if len(self._finished) < self._shards:
                try:
                    await asyncio.wait_for(
                        self._advanced.wait(), _SHARD_BARRIER_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    self.worker_left()
                    return 0
            else:
                self._release(f"{self._lease}:{self._start}")
                self._start = start
                self._end = min(start + self._size, len(self.keys))
                self._current = (
                    self._ahead if self._ahead is not None else self._fetch(start)
                )
                self._ahead = None
                self._finished.clear()
                self._advanced.set()
                self._advanced = asyncio.Event()
        if start != self._start or self._stopped:
            return 0
        if not await asyncio.shield(self._current) or self._stopped:
            return 0
        if self._lookahead and self._ahead is None and self._end < len(self.keys):
            self._ahead = self._fetch(self._end)
        self._expected[shard] = self._end
        return self._end

    def worker_left(self) -> None:
        # A failed worker will never join the next barrier. On the final
        # window other workers can still be entering the same successful read.
        if self._end < len(self.keys):
            self._stopped = True
            self._advanced.set()

    async def close(self) -> None:
        self._stopped = True
        self._advanced.set()
        # An in-flight prefetch may yet install a read lock. Do not cancel it
        # or release a lease until the storage operation has actually finished.
        reads = {self._start: self._current}
        if self._ahead is not None:
            reads[self._end] = self._ahead
        await asyncio.gather(*reads.values(), return_exceptions=True)
        for start in reads:
            self._release(f"{self._lease}:{start}")
