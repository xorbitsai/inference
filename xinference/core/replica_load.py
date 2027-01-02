# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

"""The load contract between engine adapters, model actors, and replica policy."""

import asyncio
import math
import time
from collections import OrderedDict
from contextvars import ContextVar
from typing import Awaitable, Dict, NamedTuple, Optional, Protocol, Tuple, Union

from ..constants import XINFERENCE_PREFILL_ROUTING
from .exceptions import BatchRequestRedirect, RequestQueueFullError

batch_queue_budget: ContextVar[Optional[float]] = ContextVar(
    "batch_queue_budget", default=None
)


class ReplicaRequestQueue(asyncio.Queue):
    # asyncio.Queue supplies the wakeup for the batch processor. OrderedDict
    # lets cancellation and work redistribution remove entries by identity.
    _queue: OrderedDict
    waiting: Dict[asyncio.Future, Tuple[float, asyncio.TimerHandle, bool]]

    def _init(self, maxsize):
        self._queue = OrderedDict()

    def _put(self, item):
        payload, future = item
        self._queue[future] = payload

    def _get(self):
        future, payload = self._queue.popitem(last=False)
        self.waiting.pop(future)[1].cancel()
        self.task_done()
        if self.empty():
            self._has_waiters.clear()
        return payload, future

    def __init__(self, capacity: int, timeout: float, *, label: str = "batch"):
        super().__init__(maxsize=capacity)
        self.timeout = timeout
        self.label = label
        self.waiting = {}
        self._has_waiters = asyncio.Event()

    async def wait_for_item(self):
        while self.empty():
            await self._has_waiters.wait()

    def peek(self):
        return next(iter(self._queue.values()))

    def add(self, payload, future, can_redirect, remaining):
        if self.full():
            raise RequestQueueFullError(f"Replica {self.label} queue is full")
        budget = self.timeout if remaining is None else min(self.timeout, remaining)
        if budget <= 0:
            raise RequestQueueFullError(f"Timed out waiting for a {self.label}")
        timer = asyncio.get_running_loop().call_later(budget, self.expire, future)
        self.waiting[future] = time.monotonic(), timer, can_redirect
        self.put_nowait((payload, future))
        self._has_waiters.set()

    def discard(self, future):
        entry = self.waiting.pop(future, None)
        if entry is None:
            return False
        entry[1].cancel()
        self._queue.pop(future)
        self.task_done()
        if self.empty():
            self._has_waiters.clear()
        return True

    def expire(self, future):
        if self.discard(future) and not future.done():
            future.set_exception(
                RequestQueueFullError(f"Timed out waiting for a {self.label}")
            )

    def oldest_wait(self):
        oldest = next(iter(self.waiting.values()), None)
        return time.monotonic() - oldest[0] if oldest else 0.0

    def redirect(self, target, limit, min_wait):
        now = time.monotonic()
        moved = 0
        for future, (queued_at, timer, can_redirect) in list(self.waiting.items()):
            if now - queued_at < min_wait or moved >= limit:
                break
            if can_redirect and not future.done() and self.discard(future):
                future.set_exception(BatchRequestRedirect(target, timer.when()))
                moved += 1
        return moved


class SerializedReplicaAdmission:
    """Bounded, transferable waiters for one or more execution slots.

    Serialized adapters use one slot. Native HTTP adapters can admit concurrent
    calls while keeping overflow requests movable until they reach the engine.
    """

    def __init__(self, capacity: int, timeout: float, *, slots: int = 1):
        self.queue = ReplicaRequestQueue(capacity, timeout, label="generation")
        self.slots = slots
        self.running = 0

    async def __aenter__(self) -> None:
        if self.running < self.slots:
            self.running += 1
            return
        future = asyncio.get_running_loop().create_future()
        remaining = batch_queue_budget.get()
        self.queue.add(None, future, remaining is None, remaining)
        try:
            await future
        except asyncio.CancelledError:
            if not self.queue.discard(future) and not future.cancelled():
                # Release a slot granted immediately before cancellation.
                if future.exception() is None:
                    self.release()
            raise

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        self.release()

    def release(self) -> None:
        while not self.queue.empty():
            _, future = self.queue.get_nowait()
            if not future.done():
                future.set_result(None)
                return
        self.running -= 1


class BacklogTimer:
    """Measure the current uninterrupted period with queued work."""

    def __init__(self) -> None:
        self._since: Optional[float] = None

    def update(self, waiting: int, now: float) -> None:
        if not waiting:
            self._since = None
        elif self._since is None:
            self._since = now

    def age(self, now: float) -> float:
        return 0.0 if self._since is None else max(0.0, now - self._since)


class EngineLoad(NamedTuple):
    """Backend work counts in engine units, such as sequences or decode jobs."""

    waiting: int = 0
    backlog_seconds: float = 0.0
    running: int = 0


class RuntimeLoad(NamedTuple):
    """Optional engine observations for diagnostics, never proof of idle.

    Waiting/running count distinct scheduler jobs. Adapters without a reliable
    split report owned work instead. Never add these to actor reservations.
    Age is measured on the producer's monotonic clock.
    """

    source: str
    waiting: Optional[int] = None
    running: Optional[int] = None
    owned: Optional[int] = None
    kv_usage: Optional[float] = None
    age_seconds: float = 0.0

    def as_dict(self) -> dict:
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("Invalid runtime load source")
        for value in (self.waiting, self.running, self.owned):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Invalid runtime count")
        if self.kv_usage is not None and (
            type(self.kv_usage) not in (int, float) or not 0 <= self.kv_usage <= 1
        ):
            raise ValueError("Invalid KV utilization")
        if (
            type(self.age_seconds) not in (int, float)
            or not math.isfinite(self.age_seconds)
            or self.age_seconds < 0
        ):
            raise ValueError("Invalid sample age")
        return self._asdict()


class EngineLoadReporter(Protocol):
    """Implement on a concrete adapter with `replica_autoscaling = "native"`."""

    def enable_engine_load_reporting(self) -> None:
        """Enable instrumentation before the engine loads."""
        ...

    def get_engine_load(
        self,
    ) -> Union[Optional[EngineLoad], Awaitable[Optional[EngineLoad]]]:
        """Report native work, including waiting inputs hidden from REST admission.

        Keep sampling cheap and non-blocking. Return None when unavailable.
        Provide a sample at startup once initialized, including when idle.
        Report work until the engine releases it, including after cancellation.
        When an engine cannot distinguish waiting work from running work,
        include both in running so they still prevent scale-in.
        """
        ...


def validate_engine_load(load: EngineLoad) -> None:
    if (
        not isinstance(load, EngineLoad)
        or type(load.waiting) is not int
        or type(load.running) is not int
        or min(load.waiting, load.running) < 0
        or not math.isfinite(load.backlog_seconds)
        or load.backlog_seconds < 0
        or (not load.waiting and load.backlog_seconds != 0)
    ):
        raise ValueError("Invalid autoscaling engine load snapshot")


class ReplicaLoad(NamedTuple):
    queued: int
    oldest_wait: float
    spare: int
    engine_waiting: int = 0
    engine_backlog_seconds: float = 0.0
    engine_running: int = 0


# A plan lives for at most two sampler ticks, measured from *before* the RPCs.
LOAD_SAMPLE_INTERVAL = 0.5
_LOAD_MAX_AGE = 2 * LOAD_SAMPLE_INTERVAL


def _routing_work(row: dict, age: float) -> Tuple[int, float]:
    """Approximate outstanding work in requests, including hidden engine jobs."""
    work = row["in_flight"]
    if type(work) is not int or work < 0:
        raise ValueError("Invalid in-flight count")
    native = row.get("native")
    native_age = 0.0
    if native and native["age_seconds"] + age <= _LOAD_MAX_AGE:
        native_age = native["age_seconds"]
        # Actor and engine counts overlap. Include reservations without
        # charging a request again when it enters the engine.
        waiting = native["waiting"] or 0
        running = native["running"] or 0
        work = max(work, native["owned"] or 0, waiting + running)
        # One extra turn for an actual queue or KV pressure during decode.
        # An idle engine can retain a full prefix cache.
        if waiting or (running and (native["kv_usage"] or 0) >= 0.9):
            work += 1
    prefill = row.get("prefill")
    if XINFERENCE_PREFILL_ROUTING and prefill:
        # Same 8K step as the live prefill scorer. The first step is
        # already counted by the actor.
        work = max(work, math.ceil(prefill.get("pending_prefill_tokens", 0) / 8192))
    return work, native_age


class LoadPlan:
    """Supervisor-local hints for an already capability-filtered candidate list.

    Round robin still advances once. Moving a turn cancels one unit on the
    source and spends one on the destination. A single observation therefore
    cannot steer a whole burst to the same idle replica.
    """

    def __init__(self, work: Dict[int, int], spare: Dict[int, int], expires: float):
        self.work = work
        self.spare = spare
        self.expires = expires
        threshold = min(work.values()) + 2
        self.sources = {i for i, count in work.items() if count >= threshold}

    @classmethod
    def build(cls, rows: Dict[int, dict], started: float) -> Optional["LoadPlan"]:
        age = time.monotonic() - started
        if len(rows) < 2 or not 0 <= age < _LOAD_MAX_AGE:
            return None
        work = {}
        oldest = 0.0
        for i, row in rows.items():
            work[i], sample_age = _routing_work(row, age)
            oldest = max(oldest, sample_age)
        spare = {
            i: row["request_limit"] - row["in_flight"]
            for i, row in rows.items()
            if row.get("request_limit") is not None
        }
        for i, slots in spare.items():
            if slots <= 0:
                work[i] += 1
        if max(work.values()) - min(work.values()) < 2:
            return None
        return cls(work, spare, started + _LOAD_MAX_AGE - oldest)

    def prefer(self, candidates: list[int]) -> None:
        first = candidates[0]
        work = self.work
        if first not in self.sources or time.monotonic() >= self.expires:
            return
        # Compare only eligible replicas. A missing observation is not idle.
        if len(candidates) == 2:
            best, position = candidates[1], 1
            if best not in work or self.spare.get(best, 1) <= 0:
                return
        elif not self.spare:
            # Ordinary unlimited replicas need no per-candidate policy checks.
            # min keeps the round-robin ordering for equal costs.
            try:
                best = min(candidates, key=work.__getitem__)
            except KeyError:
                return
            position = candidates.index(best)
        else:
            best = first
            position = 0
            for pos, index in enumerate(candidates):
                if index not in work:
                    return
                if work[index] < work[best] and self.spare.get(index, 1) > 0:
                    best, position = index, pos
        if work[first] - work[best] >= 2:
            work[first] -= 1
            work[best] += 1
            candidates.insert(0, candidates.pop(position))

    def charge(self, replica: int) -> None:
        # Ordinary turns and sticky requests also consume available slots.
        # These hints can only suppress extra diversions, never reject a request.
        if replica in self.spare:
            self.spare[replica] -= 1
