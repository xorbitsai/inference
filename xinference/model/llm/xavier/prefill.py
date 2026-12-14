# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Short-lived, per-deployment coordination of competing cold chat prefills."""

import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class _Producer:
    reservation: str
    replica: int
    started: float
    joined: bool = False


class PrefillFlights:
    """The Supervisor owns these hints. They never convey permission to read KV."""

    MAX_PENDING = 1024
    LEASE_SECONDS = 1.0
    # Give independent GPUs a head start on simultaneous arrivals. This is a
    # minimum age of existing work, never a timer that delays a new request.
    MIN_HEAD_START = 0.05

    def __init__(self):
        self._pending: OrderedDict[str, _Producer] = OrderedDict()

    def _expire(self, now: float) -> None:
        while (
            self._pending
            and now - next(iter(self._pending.values())).started >= self.LEASE_SECONDS
        ):
            self._pending.popitem(last=False)

    def start(self, prefix: str, reservation: str, replica: int) -> None:
        now = time.monotonic()
        self._expire(now)
        if prefix not in self._pending and len(self._pending) < self.MAX_PENDING:
            self._pending[prefix] = _Producer(reservation, replica, now)

    def finish(self, prefix: str, reservation: str) -> None:
        current = self._pending.get(prefix)
        if current is not None and current.reservation == reservation:
            del self._pending[prefix]

    def join(self, prefix: str, loads: dict[int, int]) -> int | None:
        now = time.monotonic()
        self._expire(now)
        current = self._pending.get(prefix)
        if (
            current is None
            or current.joined
            or current.replica not in loads
            or now - current.started < self.MIN_HEAD_START
        ):
            return None
        # Join at most one request per producer. Never convert an entire burst
        # into a serial queue or wait for the producer's decode to finish.
        if (
            not loads[current.replica]
            or loads[current.replica] > min(loads.values()) + 1
        ):
            return None
        current.joined = True
        return current.replica
