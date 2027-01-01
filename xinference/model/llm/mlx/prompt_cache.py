# Copyright 2022-2026 Xinference Holdings Pte. Ltd
"""Independent lifetimes for explicit MLX prompt-cache checkpoints."""

import copy
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Checkpoint:
    cache: Any
    ttl: int
    expires: float
    nbytes: int


class TimedPromptCache:
    def __init__(self, max_size: int = 4, max_bytes: Optional[int] = None):
        self.max_size = max_size
        self.max_bytes = max_bytes
        self.entries: OrderedDict[Tuple[int, ...], Checkpoint] = OrderedDict()
        self._known: OrderedDict[Tuple[int, ...], None] = OrderedDict()

    def _remember(self, key: Tuple[int, ...]) -> None:
        self._known[key] = None
        self._known.move_to_end(key)
        while len(self._known) > max(4, self.max_size * 4):
            self._known.popitem(last=False)

    def _purge_expired(self, now: float) -> None:
        for key in list(self.entries):
            if self.entries[key].expires <= now:
                del self.entries[key]

    def _matches(
        self, tokens: List[int], checkpoints: Optional[List[int]], now: float
    ) -> List[Tuple[int, ...]]:
        missing = [
            end for end in checkpoints or [] if tuple(tokens[:end]) not in self._known
        ]
        limit = min(missing) if missing else len(tokens)
        return [
            key
            for key, entry in self.entries.items()
            if entry.expires > now
            and len(key) < len(tokens)
            and len(key) <= limit
            and tuple(tokens[: len(key)]) == key
        ]

    def resident_prefix(self, tokens: List[int], checkpoints: List[int]) -> int:
        """Estimate reuse without copying KV, renewing leases or changing LRU order."""
        matches = self._matches(tokens, checkpoints, time.monotonic())
        return max(map(len, matches), default=0)

    def fetch(
        self,
        tokens: List[int],
        checkpoints: Optional[List[int]] = None,
        lifetimes: Optional[Dict[int, int]] = None,
    ) -> Tuple[Optional[Any], int]:
        now = time.monotonic()
        self._purge_expired(now)
        matches = self._matches(tokens, checkpoints, now)
        if not matches:
            return None, 0
        longest = max(matches, key=len)
        for end in checkpoints or []:
            if end <= len(longest):
                self._remember(tuple(tokens[:end]))
        # Reading a later checkpoint also reads all its earlier cached prefixes.
        for key in matches:
            entry = self.entries[key]
            entry.ttl = (lifetimes or {}).get(len(key), entry.ttl)
            # A shorter new lease must not revoke an existing longer lease.
            entry.expires = max(entry.expires, now + entry.ttl)
            self.entries.move_to_end(key)
        return copy.deepcopy(self.entries[longest].cache), len(longest)

    def store(
        self, tokens: List[int], cache: Any, ttl: int, started: Optional[float] = None
    ) -> bool:
        def nbytes(value):
            if isinstance(value, (list, tuple)):
                return sum(nbytes(item) for item in value)
            return getattr(value, "nbytes", 0)

        now = time.monotonic()
        self._purge_expired(now)
        expires = (now if started is None else started) + ttl
        if expires <= now:
            return False
        size = 0
        for entry in cache:
            # mlx-lm 0.31 slices state to the live tokens, but deepcopy retains
            # the entire allocation. Use the cache's own accounting when available.
            try:
                size += entry.nbytes
            except (AttributeError, NotImplementedError):
                size += nbytes(entry.state)
        if self.max_bytes is not None and size > self.max_bytes:
            return False
        key = tuple(tokens)
        self._remember(key)
        if key in self.entries:
            expires = max(expires, self.entries[key].expires)
        self.entries[key] = Checkpoint(copy.deepcopy(cache), ttl, expires, size)
        self.entries.move_to_end(key)
        while self.entries and (
            len(self.entries) > self.max_size
            or (
                self.max_bytes is not None
                and sum(entry.nbytes for entry in self.entries.values())
                > self.max_bytes
            )
        ):
            self.entries.popitem(last=False)
        return key in self.entries
