# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Per-replica admission by service tier.

Online (``default``) requests are never delayed here. ``flex`` and ``batch``
requests are admitted only while the replica keeps headroom for online work:
``batch`` is refused at once, ``flex`` waits up to ``flex_queue_timeout``.
"""

import asyncio
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from ..service_tier import TIER_BATCH, TIER_DEFAULT, TIER_FLEX, TIER_RANK
from .exceptions import ModelAtCapacityError

ENV_ONLINE_HEADROOM = "XINFERENCE_TIER_ONLINE_HEADROOM"
ENV_FLEX_MAX_IN_FLIGHT = "XINFERENCE_TIER_FLEX_MAX_IN_FLIGHT"
ENV_BATCH_MAX_IN_FLIGHT = "XINFERENCE_TIER_BATCH_MAX_IN_FLIGHT"
ENV_FLEX_QUEUE_TIMEOUT = "XINFERENCE_TIER_FLEX_QUEUE_TIMEOUT"
ENV_PREFILL_WAITING_LIMIT = "XINFERENCE_TIER_PREFILL_WAITING_LIMIT"
ENV_PREFILL_TOKENS_LIMIT = "XINFERENCE_TIER_PREFILL_PENDING_TOKENS_LIMIT"
DEFAULT_FLEX_QUEUE_TIMEOUT = 120.0
DEFAULT_HEADROOM_FRACTION = 0.25
DEFAULT_PREFILL_WAITING_LIMIT = 0


def _env_number(name: str, cast: Callable, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


@dataclass(frozen=True)
class TierAdmissionConfig:
    """Thresholds; ``None`` means derived from the replica capacity or off."""

    online_headroom: Optional[int] = None
    flex_max_in_flight: Optional[int] = None
    batch_max_in_flight: Optional[int] = None
    flex_queue_timeout: float = DEFAULT_FLEX_QUEUE_TIMEOUT
    prefill_waiting_limit: int = DEFAULT_PREFILL_WAITING_LIMIT
    prefill_tokens_limit: Optional[int] = None

    @classmethod
    def from_env(cls) -> "TierAdmissionConfig":
        return cls(
            online_headroom=_env_number(ENV_ONLINE_HEADROOM, int, None),
            flex_max_in_flight=_env_number(ENV_FLEX_MAX_IN_FLIGHT, int, None),
            batch_max_in_flight=_env_number(ENV_BATCH_MAX_IN_FLIGHT, int, None),
            flex_queue_timeout=_env_number(
                ENV_FLEX_QUEUE_TIMEOUT, float, DEFAULT_FLEX_QUEUE_TIMEOUT
            ),
            prefill_waiting_limit=_env_number(
                ENV_PREFILL_WAITING_LIMIT, int, DEFAULT_PREFILL_WAITING_LIMIT
            ),
            prefill_tokens_limit=_env_number(ENV_PREFILL_TOKENS_LIMIT, int, None),
        )


class _Waiter:
    __slots__ = ("tier", "seq", "future")

    def __init__(self, tier: str, seq: int, future: "asyncio.Future[None]"):
        self.tier = tier
        self.seq = seq
        self.future = future


class TierAdmission:
    """Tracks in-flight work per tier and gates the low-priority tiers.

    ``load`` returns the replica's total current work (all tiers and anything
    else it serves); ``capacity`` its serving limit, or ``None`` when
    unbounded; ``prefill`` the engine's prefill snapshot, if it has one.
    """

    def __init__(
        self,
        config: TierAdmissionConfig,
        load: Callable[[], int],
        capacity: Callable[[], Optional[int]],
        prefill: Callable[[], Optional[Dict[str, float]]] = lambda: None,
    ) -> None:
        self.config = config
        self._load = load
        self._capacity = capacity
        self._prefill = prefill
        self.in_flight: Dict[str, int] = {t: 0 for t in TIER_RANK}
        self._waiters: List[_Waiter] = []
        self._granted = 0
        self._seq = 0

    # ---- limits -----------------------------------------------------------
    def _limit(self) -> Optional[int]:
        capacity = self._capacity()
        if capacity is None or capacity == math.inf:
            return None
        return int(capacity)

    def headroom(self) -> int:
        configured = self.config.online_headroom
        if configured is not None:
            return configured
        limit = self._limit()
        if limit is None:
            return 0
        return max(1, math.ceil(limit * DEFAULT_HEADROOM_FRACTION))

    def tier_cap(self, tier: str) -> Optional[int]:
        configured = (
            self.config.flex_max_in_flight
            if tier == TIER_FLEX
            else self.config.batch_max_in_flight
        )
        if configured is not None:
            return configured
        limit = self._limit()
        if limit is None:
            return None
        return max(1, limit - self.headroom())

    def _prefill_busy(self) -> bool:
        snapshot = self._prefill()
        if not snapshot:
            return False
        waiting = snapshot.get("waiting_long_prefills", 0)
        if waiting > self.config.prefill_waiting_limit:
            return True
        tokens_limit = self.config.prefill_tokens_limit
        return (
            tokens_limit is not None
            and snapshot.get("pending_prefill_tokens", 0) > tokens_limit
        )

    def has_headroom(self, tier: str) -> bool:
        cap = self.tier_cap(tier)
        if cap is not None and self.in_flight[tier] >= cap:
            return False
        limit = self._limit()
        if limit is not None and (
            self._load() + self._granted + 1 > limit - self.headroom()
        ):
            return False
        return not self._prefill_busy()

    # ---- admission --------------------------------------------------------
    def snapshot(self) -> Dict[str, Dict[str, int]]:
        waiting = {t: 0 for t in TIER_RANK}
        for waiter in self._waiters:
            waiting[waiter.tier] += 1
        return {"in_flight": dict(self.in_flight), "waiting": waiting}

    async def admit(self, tier: str) -> None:
        """Count one request in ``tier``, waiting or refusing for flex/batch."""
        if tier == TIER_DEFAULT or tier not in TIER_RANK:
            self.in_flight[TIER_DEFAULT] += 1
            return
        if not self._waiters and self.has_headroom(tier):
            self.in_flight[tier] += 1
            return
        if tier == TIER_BATCH:
            raise ModelAtCapacityError(
                "Model is at capacity for batch requests", retry_after=self._retry()
            )
        await self._wait(tier)

    def _retry(self) -> int:
        return max(1, int(min(self.config.flex_queue_timeout, 30)))

    async def _wait(self, tier: str) -> None:
        self._seq += 1
        waiter = _Waiter(tier, self._seq, asyncio.get_running_loop().create_future())
        self._waiters.append(waiter)
        self._waiters.sort(key=lambda w: (TIER_RANK[w.tier], w.seq))
        # Prefill pressure and external load change without a release here.
        poller = asyncio.get_running_loop().create_task(self._poll())
        deadline = time.monotonic() + self.config.flex_queue_timeout
        try:
            done, _ = await asyncio.wait(
                {waiter.future}, timeout=max(0.0, deadline - time.monotonic())
            )
            if not done:
                raise ModelAtCapacityError(
                    "Timed out waiting for headroom for a flex request",
                    retry_after=self._retry(),
                )
            waiter.future.result()
            self._granted -= 1
        except BaseException:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            elif waiter.future.done() and not waiter.future.cancelled():
                # Granted but never consumed: hand the slot back.
                self.in_flight[tier] -= 1
                self._granted -= 1
            waiter.future.cancel()
            self._wake()
            raise
        finally:
            poller.cancel()

    async def _poll(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            self._wake()

    def release(self, tier: str) -> None:
        tier = tier if tier in TIER_RANK else TIER_DEFAULT
        self.in_flight[tier] = max(0, self.in_flight[tier] - 1)
        self._wake()

    def _wake(self) -> None:
        while self._waiters:
            head = self._waiters[0]
            if head.future.done():
                self._waiters.pop(0)
                continue
            if not self.has_headroom(head.tier):
                return
            self._waiters.pop(0)
            self.in_flight[head.tier] += 1
            self._granted += 1
            head.future.set_result(None)
