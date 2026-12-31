# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Short-lived, per-deployment coordination of competing cold chat prefills."""

import time
from collections import Counter, OrderedDict
from dataclasses import dataclass


@dataclass
class _Producer:
    reservation: str
    replica: int
    started: float
    follower: str | None = None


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

    def settle(self, prefix: str, reservation: str, replica: int | None) -> None:
        """Commit the selected replica, or roll back a failed follower claim."""
        now = time.monotonic()
        self._expire(now)
        current = self._pending.get(prefix)
        if current is not None:
            if current.follower == reservation and current.replica != replica:
                current.follower = None
        elif replica is not None and len(self._pending) < self.MAX_PENDING:
            self._pending[prefix] = _Producer(reservation, replica, now)

    def owns(self, prefix: str, reservation: str) -> bool:
        self._expire(time.monotonic())
        current = self._pending.get(prefix)
        return current is not None and current.reservation == reservation

    def can_redirect(self, prefix: str, reservation: str) -> bool:
        """Do not move a live producer away from an assigned follower."""
        self._expire(time.monotonic())
        owner = self._pending.get(prefix)
        return owner is None or (
            owner.reservation == reservation and owner.follower is None
        )

    def finish(self, prefix: str, reservation: str) -> None:
        if self.owns(prefix, reservation):
            del self._pending[prefix]

    def match_burst(
        self, slots: list[tuple[str, int]], loads: dict[int, int]
    ) -> dict[str, tuple[int, str]]:
        """Reuse concurrent producers only when the burst keeps the slot budget."""
        if (
            len(slots) < 2
            or not loads
            or min(loads.values()) <= 0
            or max(loads.values()) - min(loads.values()) > 1
        ):
            return {}
        self._expire(time.monotonic())
        owners = {}
        for prefix, _ in slots:
            producer = self._pending.get(prefix)
            if producer is None or producer.replica not in loads:
                return {}
            owners[prefix] = (producer.replica, producer.reservation)
        # A single popular document must never serialize a batch on one GPU.
        assigned = Counter(owners[p][0] for p, _ in slots)
        if len(assigned) < 2:
            return {}
        if assigned != Counter(r for _, r in slots):
            return {}
        return owners

    def join(self, prefix: str, loads: dict[int, int], reservation: str) -> int | None:
        now = time.monotonic()
        self._expire(now)
        current = self._pending.get(prefix)
        if (
            current is None
            or current.follower is not None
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
        # Claim before awaiting admission so two followers cannot race.
        current.follower = reservation
        return current.replica
