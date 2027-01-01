# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Ephemeral coordination for one pair of ordinary vLLM replicas."""

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional

# No admission state here. Lost events must never pin routing indefinitely.
LEASE_SECONDS = 3.0
SAMPLE_SECONDS = 0.9


# Export only this bounded set of numeric fields, never per-request keys.
XL_PREFILL_FIELDS = {
    "active": "Admitted XL prefills still awaiting first output.",
    "started": "XL prefills admitted since replica start.",
    "first_outputs": "Admitted XL prefills reaching first output since replica start.",
    "reselect_attempts": "Peer reservation RPCs counted at completion, including failures.",
    "reselect_timeouts": "Peer reservation RPCs that timed out.",
    "reselect_errors": "Peer reservation RPCs failing for a reason other than timeout.",
    "reselect_rpc_seconds": "Cumulative source time in peer reservation RPCs, including failures.",
    "reselect_redirects": "Source waiters withdrawn for an actual redirect.",
    "redirect_log_dropped": "Source redirect diagnostics dropped at enqueue time.",
    "target_arrivals": "Peer reservations consumed by incoming chats.",
    "handoff_seconds": "Cumulative target reservation to arrival time, overlapping the RPC.",
    "target_admissions": "Transferred requests admitted on the target.",
    "target_wait_seconds": "Cumulative local admission wait on the target, excluding source wait.",
    "target_first_outputs": "Transferred requests reaching first output on the target.",
    "blocked_actor": "Capacity checks blocked by actor headroom or lifecycle.",
    "blocked_engine_queue": "Capacity checks blocked by queued engine requests.",
    "blocked_engine_capacity": "Capacity checks blocked by running engine requests.",
    "blocked_kv": "Capacity checks blocked by high KV cache usage.",
    "blocked_pending": "Capacity checks blocked by pending prefill work.",
    "blocked_slow": "Capacity checks blocked by slow short requests.",
    "blocked_unknown": "Capacity checks without usable engine capacity or KV data.",
}


def spare_slots(
    waiting: int,
    running: int,
    capacity: Optional[int],
    peak_kv: Optional[float],
    pending: int,
    slow: bool,
    *,
    stats: Optional[dict[str, float]] = None,
) -> int:
    """Classify each blocked capacity check once, in guard order."""
    if slow:
        reason = "blocked_slow"
    elif waiting:
        reason = "blocked_engine_queue"
    elif not capacity or peak_kv is None or not 0 <= peak_kv <= 1:
        reason = "blocked_unknown"
    elif peak_kv >= 0.85:
        reason = "blocked_kv"
    elif not 0 <= running < capacity * 0.75:
        reason = "blocked_engine_capacity"
    elif not 0 <= pending < 32768:
        reason = "blocked_pending"
    else:
        return min(capacity - running, 1 if pending >= 16384 or peak_kv >= 0.75 else 2)
    if stats is not None:
        stats[reason] = stats.get(reason, 0) + 1
    return 0


@dataclass(frozen=True)
class PrefillRoute:
    # Source authorization is issued only by the original ranker. On the
    # destination, both timestamps are local monotonic times.
    pair: tuple = ()
    prefix: str = ""
    reservation: str = ""
    deadline: Optional[float] = None
    reserved_at: Optional[float] = None
    handoff_seconds: Optional[float] = None


chat_route: ContextVar[Optional[PrefillRoute]] = ContextVar("chat_route", default=None)


class LargePrefillGroup:
    """Synchronous transitions on the Supervisor loop. Never queue requests."""

    def __init__(self, instances: tuple):
        self.instances = instances
        self.probe: Optional[asyncio.Task[None]] = None
        self._active: dict[tuple[int, str], float] = {}
        self._finished: dict[tuple[int, str], float] = {}
        self._measured = -1.0
        self._slots = 0

    def _forget(self, key: tuple[int, str]) -> None:
        if self._active.pop(key, None) is not None:
            self._slots = 0

    def _expire(self, now: float) -> None:
        while self._finished:
            first = next(iter(self._finished))
            if self._finished[first] > now:
                break
            del self._finished[first]
        for key, until in list(self._active.items()):
            if until <= now:
                self._forget(key)

    def event(self, replica: int, ticket: str, action: str, now: float) -> str:
        self._expire(now)
        key = (replica, ticket)
        if key in self._finished:
            return "skip"
        if action == "finish":
            # Fence late start events after cancellation.
            if len(self._finished) >= 256:
                del self._finished[next(iter(self._finished))]
            self._finished[key] = now + LEASE_SECONDS
            self._forget(key)
            return "skip"
        if action != "start" and (action != "renew" or key not in self._active):
            return "skip"
        if key not in self._active:
            self._slots = 0
        self._active[key] = now + LEASE_SECONDS
        return "grant"

    def sampling(self, replica: int, ticket: str) -> bool:
        return len(self._active) == 1 and (replica, ticket) in self._active

    def sample(self, replica: int, ticket: str, at: float, slots: int) -> None:
        if not self.sampling(replica, ticket) or at <= self._measured:
            return
        self._measured = at
        self._slots = max(0, min(slots, 2))

    def redirect(self, preferred: int, now: float) -> bool:
        age = now - self._measured
        if not self._slots or not 0 <= age < SAMPLE_SECONDS:
            return False
        self._expire(now)
        if (
            not self._slots
            or len(self._active) != 1
            or next(iter(self._active))[0] != preferred
        ):
            return False
        self._slots -= 1
        return True
