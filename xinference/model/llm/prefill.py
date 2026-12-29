# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bound cold prefills before native submission. All state is replica-local."""

import asyncio
import hashlib
import json
import time
import warnings
from collections import OrderedDict, deque
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, fields
from typing import (
    Any,
    AsyncContextManager,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Optional,
    cast,
)

from ...core.exceptions import PrefillRedirect, RequestQueueFullError
from ...core.large_prefill import XL_PREFILL_FIELDS, PrefillRoute
from ...inference_diagnostics import ChatDiagnostics, engine_timings, record_redirect
from .large_prefill import (
    XL_TOKENS,
    LargePrefillClient,
    LargePrefillLease,
    release_offer,
)

RECOVERY_SECONDS = 1.0
_RATE_MAX_AGE = 30.0


@dataclass(frozen=True)
class PrefillPolicy:
    # Threshold on the uncached remainder, including for queue and TTFT metrics.
    long_tokens: int = 16384
    # Optional operator ceiling, independent of automatic congestion control.
    max_long: Optional[int] = None
    short_ttft_target_ms: Optional[int] = None
    kv_high_percent: int = 90
    queue_capacity: int = 64
    timeout_ms: int = 30000
    # Opt-in replica-local work limits for verified multimodal prefixes.
    # Replay is a scheduling estimate, never a change to the cache hit count.
    mm_inflight_tokens: Optional[int] = None
    mm_hot_inflight_tokens: Optional[int] = None
    mm_replay_tokens: Optional[int] = None
    mm_hot_wait_ms: Optional[int] = None
    mm_hot_overflow_tokens: Optional[int] = None
    mm_share_preflight: Optional[int] = None
    mm_reuse_token_ids: Optional[int] = None

    @classmethod
    def parse(cls, raw: Any) -> "PrefillPolicy":
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, dict) and "prefix_ttl_seconds" in raw:
            raw = raw.copy()
            legacy = raw.pop("prefix_ttl_seconds")
            if type(legacy) is not int or legacy < 0:
                raise ValueError("Invalid prefill_admission.prefix_ttl_seconds")
            warnings.warn(
                "prefill_admission.prefix_ttl_seconds is obsolete and ignored. "
                "Admission now checks cache residency.",
                FutureWarning,
                stacklevel=2,
            )
        if not isinstance(raw, dict) or raw.keys() - {f.name for f in fields(cls)}:
            raise ValueError("Invalid prefill_admission settings")
        for key, value in raw.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"Invalid prefill_admission.{key}")
        if raw.get("kv_high_percent", 90) > 100:
            raise ValueError("Invalid prefill_admission.kv_high_percent")
        for flag in ("mm_share_preflight", "mm_reuse_token_ids"):
            if raw.get(flag, 1) != 1:
                raise ValueError(f"Invalid prefill_admission.{flag}")
        return cls(**raw)


def uncached_input_tokens(total: int, cached: int) -> int:
    """Do not treat an inconsistent cache count as a fully cached prompt."""
    if type(cached) is not int or not 0 <= cached <= total:
        return total
    return total - cached


def _prefill_class(total: int, uncached: int, long_tokens: int) -> str:
    if uncached >= XL_TOKENS:
        return "xl"
    if uncached >= long_tokens:
        return "long_cold"
    return "long_hot" if total >= long_tokens else "short"


@dataclass(frozen=True)
class EnginePressure:
    """Fresh scheduler feedback. Unknown capacity never implies an idle GPU."""

    waiting: int = 0
    kv_usage: float = 0.0
    kv_tokens: Optional[int] = None
    max_sequences: Optional[int] = None
    # Only populated for a complete, queue-free sample from this probe interval.
    peak_kv_usage: Optional[float] = None
    running: int = 0
    # Verified capacity per destination, only with a spare native running slot.
    rank_kv_tokens: Optional[int] = None
    kv_watermark: float = 0.0


@dataclass
class _Waiter:
    since: float
    cost: int
    scope: bytes
    ready: asyncio.Future[int]
    tokens: int
    allow_fast: bool
    request_id: str = ""


class PrefillAdmission:
    """One controller per replica. Account cold work until first output.

    The engine owns actual batch formation. Use its KV capacity as a guard
    against large bursts. When congested, drain in-flight work without
    preemption. Reserve an opportunity for an oversized head to progress.
    """

    def __init__(
        self,
        policy: PrefillPolicy,
        pressure: Optional[Callable[[], EnginePressure]] = None,
        *,
        incremental: bool = False,
    ):
        self.policy = policy
        self.pressure = pressure or EnginePressure
        self._incremental = incremental
        self._large_prefill: Optional[LargePrefillClient] = None
        self.xl_stats = dict.fromkeys(XL_PREFILL_FIELDS, 0.0)
        self.waiting: OrderedDict[str, _Waiter] = OrderedDict()
        self.max_long = policy.max_long
        self._actor_limit: Optional[int] = None
        self._max_sequences: Optional[int] = None
        self.active = 0
        self.active_tokens = 0
        self._fixed_active_tokens = 0
        self._submitted: set[str] = set()
        self._last_submission = 0.0
        self.pending = 0
        self.short_pending = 0
        self._decoding = 0
        # A busy scope pays for admitted tokens until its backlog has drained.
        # With no competitor it can borrow all available capacity.
        self._service: dict[bytes, int] = {}
        self._running: dict[bytes, int] = {}
        self._budget: Optional[int] = None
        # Recovery can raise this ceiling above the regular window. It
        # never changes the regular budget or bypasses a per-head check.
        self._fast_budget = 0
        self._unverified = 0
        self._effective_budget: Optional[int] = None
        self._rate = 0.0
        self._rate_updated = 0.0
        # Cumulative per replica. Export through the existing scheduler gauges.
        self._stats: dict[str, float] = {
            "prefill_budget_backlog_cuts": 0,
            "prefill_budget_kv_cuts": 0,
            "prefill_budget_short_cuts": 0,
            "prefill_budget_recoveries": 0,
            "prefill_budget_fast_recoveries": 0,
            "long_prefill_admissions": 0,
            "long_prefill_admission_wait_seconds": 0,
            "long_prefill_queue_timeouts": 0,
            "long_prefill_reclassified_short": 0,
            "long_prefill_engine_queue_samples": 0,
            "long_prefill_engine_queue_seconds": 0,
        }
        self._sample_seconds = self._sample_tokens = 0.0
        self._busy_since: Optional[float] = None
        self._busy_tokens = 0
        self._baseline = 0.0
        self._slow_until = 0.0
        self._last_progress = 0.0
        self._timer: Optional[asyncio.TimerHandle] = None
        self._refresh_lock = asyncio.Lock()
        self.completed: deque[tuple[float, int]] = deque()
        self.last_ttft = {"short": 0.0, "long": 0.0}

    def limit_capacity(self, request_limit: int) -> None:
        # Waiting and running requests both own actor slots.
        limit = max(1, request_limit - 1)
        # A shared priority queue can impose a second, tighter capacity.
        if self._incremental and self._actor_limit is not None:
            limit = min(self._actor_limit, limit)
        self._actor_limit = limit

    def _target(self) -> float:
        if self.policy.short_ttft_target_ms is not None:
            return self.policy.short_ttft_target_ms / 1000
        return self._baseline * 2

    def _record_short(self, elapsed: float, now: float) -> None:
        target = self._target()
        if target and elapsed > target:
            self._slow_until = now + target
        if not self.active and not self.waiting:
            self._baseline = (
                0.9 * self._baseline + 0.1 * elapsed if self._baseline else elapsed
            )

    def _record_long(self, tokens: int, now: float) -> None:
        # Sample aggregate cold throughput over busy time. Concurrent prefills
        # share one interval. Never count time spent idle between bursts.
        if self._busy_since is None:
            return
        self._busy_tokens += tokens
        duration = now - self._busy_since
        if duration > 0 and (self.active == 1 or duration >= 1):
            # Smooth time and tokens separately. Two completions during
            # one engine step must not imply an arbitrarily high rate.
            self._sample_tokens = 0.8 * self._sample_tokens + self._busy_tokens
            self._sample_seconds = 0.8 * self._sample_seconds + duration
            self._rate = self._sample_tokens / self._sample_seconds
            self._rate_updated = now
            self._busy_since = now
            self._busy_tokens = 0
        self._last_progress = now

    def matches_scheduler(self, active_ids: set[str], sampled_at: float) -> bool:
        # A cancellation can leave the same running count with different
        # requests. Also exclude native calls that bypass this gate.
        return (
            sampled_at > self._last_submission
            and len(self._submitted) == self.active
            and self._submitted == active_ids
        )

    def _can_accelerate(
        self,
        now: float,
        load: EnginePressure,
        head_cost: int,
        head_tokens: int,
        capacity: Optional[int],
    ) -> bool:
        # A claim is visible to the gate before the next engine sample. Count
        # mismatches, multi-sample requests and live decode rule out a boost.
        if (
            not head_cost
            or not self.active
            or self.short_pending
            or self._unverified
            or self._decoding
            or load.running != self.active
            or capacity is None
            or not self._fits(head_cost, capacity)
            or load.peak_kv_usage is None
            or load.rank_kv_tokens is None
            or now - self._rate_updated > _RATE_MAX_AGE
            # A newly cached waiter may be awake but not yet in short_pending.
            or any(
                item.cost < self.policy.long_tokens for item in self.waiting.values()
            )
        ):
            return False
        # Reusing a prefix can pin previously free cache blocks. Only charge
        # uncached work to the scheduler, but check KV for the full input.
        limit = min(
            load.rank_kv_tokens * self.policy.kv_high_percent // 100,
            load.rank_kv_tokens * (1 - load.kv_watermark),
        )
        return load.rank_kv_tokens * load.peak_kv_usage <= limit - head_tokens

    def _window(
        self,
        now: float,
        *,
        progress: bool = False,
        head_cost: int = 0,
        head_tokens: Optional[int] = None,
    ) -> Optional[int]:
        load = self.pressure()
        previous = self._budget
        self._max_sequences = load.max_sequences
        high = self.policy.kv_high_percent / 100
        # Reserve headroom for decode even before the first scheduler update.
        # Live KV use can already include admitted work. Subtract only
        # occupancy beyond that work so the same tokens are not charged twice.
        capacity = None
        if load.kv_tokens:
            used = max(0, int(load.kv_tokens * load.kv_usage) - self.active_tokens)
            capacity = max(0, int(load.kv_tokens * high) - used)
        # Keep fixed-step credit separate. Revalidate any extra at the point
        # of use, including arrivals or fair-head changes between probes.
        probe = progress or now - self._last_progress >= RECOVERY_SECONDS
        accelerate = (
            self._budget is not None
            and (probe or self._fast_budget > self._budget)
            and not load.waiting
            and load.kv_usage < high
            and now >= self._slow_until
            and self._can_accelerate(
                now,
                load,
                head_cost,
                head_tokens if head_tokens is not None else head_cost,
                capacity,
            )
        )
        if not accelerate:
            self._fast_budget = 0
        if load.waiting or load.kv_usage >= high:
            # Do not inject more long work behind a congested scheduler.
            self._budget = 0
        else:
            # Bound cold work by what this replica can prefill within the
            # short request latency target. With no samples allow one head.
            target = int(self._rate * self._target())
            if now < self._slow_until:
                target = min(target, self.active_tokens // 2)
                self._budget = (
                    min(self._budget, target) if self._budget is not None else target
                )
            elif self.short_pending and (
                self._budget is None or self._budget >= target
            ):
                self._budget = target
            elif self._budget is None and self._incremental:
                # Without native KV capacity an unlimited initial window would
                # submit the entire burst before the first short prompt arrives.
                # Start with one quantum and grow on progress or periodic probes.
                self._budget = self.policy.long_tokens
            elif self._budget is not None:
                if not self.active and not self.waiting and not self.short_pending:
                    self._budget = None
                elif probe:
                    base = max(self._fixed_active_tokens, self._budget)
                    self._budget = base + self.policy.long_tokens
                    if accelerate:
                        fast_base = max(base, self.active_tokens, self._fast_budget)
                        gap = self.active_tokens + head_cost - fast_base
                        step = min(gap, int(self._rate * RECOVERY_SECONDS))
                        self._fast_budget = fast_base + max(
                            self.policy.long_tokens, step
                        )
                        if step > self.policy.long_tokens:
                            self._stats["prefill_budget_fast_recoveries"] += 1
                    self._last_progress = now
                    if self.short_pending:
                        self._budget = min(self._budget, target)
                    elif capacity is not None and self._budget >= capacity:
                        self._budget = None
                    self._stats["prefill_budget_recoveries"] += 1
        if self._budget is not None and (previous is None or self._budget < previous):
            if load.waiting:
                self._stats["prefill_budget_backlog_cuts"] += 1
            elif load.kv_usage >= high:
                self._stats["prefill_budget_kv_cuts"] += 1
            elif not self._incremental or self.short_pending or now < self._slow_until:
                self._stats["prefill_budget_short_cuts"] += 1
        self._effective_budget = self._budget
        if self._budget is None:
            self._fast_budget = 0
        elif self._fast_budget > self._budget:
            # The loop may admit several waiters. Expose only enough extra
            # for this head, so the next one can spend fixed credit only.
            self._effective_budget = max(
                self._budget, min(self._fast_budget, self.active_tokens + head_cost)
            )
        if capacity is not None:
            self._effective_budget = (
                min(capacity, self._effective_budget)
                if self._effective_budget is not None
                else capacity
            )
        return self._effective_budget

    def _reprice(self, item: _Waiter, cost: int) -> None:
        if self._large_prefill is not None and self._large_prefill.waiting:
            for future, (waiter, _, _) in list(self._large_prefill.waiting.items()):
                if waiter is item:
                    del self._large_prefill.waiting[future]
        self.pending += cost - item.cost
        item.cost = cost
        if cost < self.policy.long_tokens:
            # No capacity was claimed. The resumed caller takes the
            # same path as a small input arriving with a warm prefix.
            item.ready.set_result(0)

    async def _refresh_resident(
        self, item: _Waiter, probe: Callable[[], Awaitable[int]]
    ) -> None:
        # GPU blocks and external snapshots can change while waiting.
        # Serialize refresh RPCs per replica and back off for long waits.
        delay = min(0.1, self.policy.timeout_ms / 2000)
        while not item.ready.done():
            await asyncio.sleep(delay)
            delay = min(1.0, delay * 2)
            async with self._refresh_lock:
                if item.ready.done():
                    return
                resident = await probe()
            # A grant or abort during the RPC owns the original charge.
            if item.ready.done():
                return
            cost = uncached_input_tokens(item.tokens, resident)
            if cost != item.cost:
                self._reprice(item, cost)
                self._wake()

    def _forget(self, scope: bytes) -> None:
        if scope not in self._running and not any(
            entry.scope == scope for entry in self.waiting.values()
        ):
            self._service.pop(scope, None)

    def _claim(
        self, scope: bytes, cost: int, now: float, *, allow_fast: bool = True
    ) -> int:
        if not allow_fast:
            self._unverified += 1
        if not self.active:
            self._busy_since = self._last_progress = now
            self._busy_tokens = 0
        self.active += 1
        self.active_tokens += cost
        # Keep this claim's extra charge until its own release. Prefills can
        # finish out of order, including after a later cut to the budget.
        extra = 0
        if self.active > 1 and self._budget is not None:
            extra = min(cost, max(0, self.active_tokens - self._budget))
        self._fixed_active_tokens += cost - extra
        self._running[scope] = self._running.get(scope, 0) + 1
        self._service[scope] = self._service.get(scope, 0) + cost
        return extra

    def _release(
        self,
        scope: bytes,
        cost: int,
        *,
        extra: int = 0,
        progress: bool = False,
        allow_fast: bool = True,
    ) -> None:
        if not allow_fast:
            self._unverified -= 1
        self.active -= 1
        self.active_tokens -= cost
        self._fixed_active_tokens -= cost - extra
        self._running[scope] -= 1
        if not self._running[scope]:
            del self._running[scope]
        self._forget(scope)
        self._wake(progress=progress)

    def _fits(
        self, cost: int, window: Optional[int], request_id: Optional[str] = None
    ) -> bool:
        if self.max_long is not None and self.active >= self.max_long:
            return False
        if self._max_sequences is not None and self.active >= self._max_sequences:
            return False
        coordinator = getattr(self, "_mm_admission", None)
        if (
            self.active
            and self.policy.mm_inflight_tokens
            and coordinator is not None
            and coordinator.defer_cold(self, request_id, cost)
        ):
            return False
        if not self.active or window is None or self.active_tokens + cost <= window:
            return True
        return coordinator is not None and coordinator.reserve(self, request_id, cost)

    def _head(self, now: float) -> Optional[_Waiter]:
        # Choose the least-served scope. Stable iteration preserves FIFO
        # within a scope. Old waiters take precedence to avoid starvation.
        head = None
        for item in self.waiting.values():
            if item.ready.done():
                continue
            if now - item.since >= self.policy.timeout_ms / 2000:
                return item
            if head is None or self._service.get(item.scope, 0) < self._service.get(
                head.scope, 0
            ):
                head = item
        return head

    def _wake(self, *, progress: bool = False) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        now = time.monotonic()
        head = self._head(now)
        window = self._window(
            now,
            progress=progress,
            head_cost=head.cost if head and head.allow_fast else 0,
            head_tokens=head.tokens if head else 0,
        )
        while head is not None:
            if not self._fits(head.cost, window, head.request_id):
                # Telemetry may recover without a new arrival or completion.
                if self.max_long is None or self.active < self.max_long:
                    self._timer = asyncio.get_running_loop().call_later(0.1, self._wake)
                break
            extra = self._claim(head.scope, head.cost, now, allow_fast=head.allow_fast)
            head.ready.set_result(extra)
            head = self._head(now)

    async def _acquire(
        self,
        request_id: str,
        now: float,
        cost: int,
        scope: bytes,
        tokens: int,
        resident_probe: Optional[Callable[[], Awaitable[int]]],
        allow_fast: bool,
        route: Optional[PrefillRoute] = None,
    ) -> tuple[int, int]:
        if request_id in self.waiting:
            raise ValueError("Duplicate queued request ID")
        queued = sum(not w.ready.done() for w in self.waiting.values())
        coordinator = getattr(self, "_mm_admission", None)
        followers = len(coordinator.followers) if coordinator is not None else 0
        if (
            self._actor_limit is not None
            and self.active + queued + followers >= self._actor_limit
        ):
            raise RequestQueueFullError("Long prefill queue full")
        if not queued and self._fits(
            cost,
            self._window(now, head_cost=cost if allow_fast else 0, head_tokens=tokens),
            request_id,
        ):
            return cost, self._claim(scope, cost, now, allow_fast=allow_fast)
        if queued >= self.policy.queue_capacity:
            raise RequestQueueFullError("Long prefill queue full")
        future = asyncio.get_running_loop().create_future()
        waiter = _Waiter(now, cost, scope, future, tokens, allow_fast, request_id)
        self.waiting[request_id] = waiter
        self._wake()
        refresh = None
        if resident_probe is not None and not future.done():
            refresh = asyncio.create_task(
                self._refresh_resident(waiter, resident_probe)
            )
        deadline = now + self.policy.timeout_ms / 1000
        client = self._large_prefill
        transfer = None
        taken = False
        if (
            route is not None
            and route.pair
            and client is not None
            and client.reselect is not None
            and not future.done()
            and allow_fast
            and tokens < XL_TOKENS
        ):
            transfer = asyncio.get_running_loop().create_future()
            client.waiting[transfer] = (waiter, route, deadline)
        try:
            # On Python 3.10/3.11 wait_for can swallow cancellation when
            # the grant completes in the same turn. Keep the grant separate
            # so cleanup can tell whether it must return a claimed slot.
            while True:
                done, _ = await asyncio.wait(
                    {future, transfer} if transfer is not None else {future},
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=max(0, deadline - time.monotonic()),
                )
                if not done:
                    raise asyncio.TimeoutError
                # A concurrent local grant, repricing to hot or cancellation
                # wins. Only this task can commit a handoff before submit().
                if future.done():
                    break
                if (
                    transfer is not None
                    and client is not None
                    and transfer in client.waiting
                    and self.waiting.get(request_id) is waiter
                    and waiter.cost == cost
                    and time.monotonic() < deadline
                ):
                    # Count only a handoff that won the race with local admission.
                    self.xl_stats["reselect_redirects"] += 1
                    taken = True
                    raise transfer.result()
                if transfer is not None and client is not None:
                    client.waiting.pop(transfer, None)
                    client.spawn(release_offer(transfer.result()))
                    transfer = None
            extra = future.result()
            if self.waiting.get(request_id) is not waiter:
                raise asyncio.CancelledError
        except BaseException as exc:
            if self.waiting.get(request_id) is waiter:
                del self.waiting[request_id]
            # submit() still holds the original estimate on cancellation.
            self.pending += cost - waiter.cost
            if (
                future.done()
                and not future.cancelled()
                and waiter.cost >= self.policy.long_tokens
            ):
                self._release(
                    scope, waiter.cost, extra=future.result(), allow_fast=allow_fast
                )
            else:
                future.cancel()
                self._forget(scope)
                self._wake()
            if isinstance(exc, asyncio.TimeoutError):
                self._stats["long_prefill_queue_timeouts"] += 1
                raise RequestQueueFullError("Long prefill queue timed out") from exc
            raise
        else:
            del self.waiting[request_id]
            if waiter.cost < self.policy.long_tokens:
                self._forget(scope)
            return waiter.cost, extra
        finally:
            if transfer is not None and client is not None:
                client.waiting.pop(transfer, None)
                if not transfer.done():
                    transfer.cancel()
                elif not taken:
                    client.spawn(release_offer(transfer.result()))
            if refresh is not None:
                refresh.cancel()

    def abort(self, request_id: str) -> bool:
        coordinator = getattr(self, "_mm_admission", None)
        if coordinator is not None and coordinator.abort(request_id):
            return True
        queued = self.waiting.pop(request_id, None)
        if queued is None:
            return False
        queued.ready.cancel()
        return True

    def _record_engine_queue(self, output: Any) -> bool:
        # Use vLLM's own timestamps. Missing timings are not zero-duration samples.
        try:
            metrics = getattr(output, "metrics", None)
            if metrics is None:
                return False
            queue_ms = engine_timings(metrics).get("queue_ms")
        except Exception:
            return False
        if queue_ms is None:
            return False
        self._stats["long_prefill_engine_queue_samples"] += 1
        self._stats["long_prefill_engine_queue_seconds"] += queue_ms / 1000
        return True

    def large_prefill_capacity(self) -> int:
        """Spare routing slots while the other replica prefills a large input."""
        from ...core.large_prefill import spare_slots

        load = self.pressure()
        return spare_slots(
            load.waiting,
            load.running,
            load.max_sequences,
            load.peak_kv_usage,
            self.pending,
            time.monotonic() < self._slow_until,
            stats=self.xl_stats,
        )

    def xl_metrics(self) -> dict[str, float]:
        """Only the periodic exporter needs these, never a chat routing probe."""
        rpc = self._large_prefill.rpc_stats if self._large_prefill else {}
        return {
            f"xl_prefill_{key}": rpc.get(key, value)
            for key, value in self.xl_stats.items()
        }

    def snapshot(self) -> dict[str, float]:
        now = time.monotonic()
        while self.completed and self.completed[0][0] <= now - 30:
            self.completed.popleft()
        waiting = [w for w in self.waiting.values() if not w.ready.done()]
        return {
            **self._stats,
            "pending_prefill_tokens": self.pending,
            "active_long_prefill_tokens": self.active_tokens,
            "prefill_budget_tokens": (
                self._effective_budget if self._effective_budget is not None else -1
            ),
            "active_long_prefills": self.active,
            "waiting_long_prefills": len(waiting),
            "oldest_prefill_wait_seconds": (now - waiting[0].since if waiting else 0.0),
            "prefill_tokens_per_second": sum(count for _, count in self.completed) / 30,
            "short_prompt_ttft_seconds": self.last_ttft["short"],
            "long_prompt_ttft_seconds": self.last_ttft["long"],
        }

    @asynccontextmanager
    async def admit(
        self,
        request_id: str,
        tokens: int,
        resident: int = 0,
        scope: bytes = b"",
        resident_probe: Optional[Callable[[], Awaitable[int]]] = None,
        allow_fast: bool = True,
        shadow: Optional[dict] = None,
        queued_at: Optional[float] = None,
        on_reprice: Optional[Callable[[int], None]] = None,
        route: Optional[PrefillRoute] = None,
        diagnostics: Optional[ChatDiagnostics] = None,
    ) -> AsyncIterator[Optional[Callable[..., None]]]:
        """Hold a claim until first output. A repriced multimodal retry yields None."""
        started = time.monotonic() if queued_at is None else queued_at
        local_started = started
        cost = uncached_input_tokens(tokens, resident)
        if diagnostics is not None:
            diagnostics.prefill_started = local_started
            diagnostics.fields["admission_class"] = _prefill_class(
                tokens, cost, self.policy.long_tokens
            )
            diagnostics.fields.setdefault(
                "xl_active_at_entry", self.xl_stats["active"] > 0
            )
        lease = None
        xl = False
        expires = route.deadline if route is not None else None
        if expires is not None:
            if started >= expires:
                raise RequestQueueFullError("Long prefill queue timed out")
            started = min(started, expires - self.policy.timeout_ms / 1000)
        heavy = cost >= self.policy.long_tokens
        self.pending += cost
        if not heavy:
            self.short_pending += 1
        held = False
        extra = 0
        released = False
        decoding = False

        def release(*, progress: bool = False) -> None:
            nonlocal released
            if released:
                return
            released = True
            if xl:
                self.xl_stats["active"] -= 1
            if lease is not None:
                lease.close()
            self.pending -= cost
            if held:
                self._submitted.discard(request_id)
                self._release(
                    scope, cost, extra=extra, progress=progress, allow_fast=allow_fast
                )
            elif not heavy:
                self.short_pending -= 1
                if self.waiting:
                    self._wake()

        try:
            if heavy:
                original_cost = cost
                cost, extra = await self._acquire(
                    request_id,
                    started,
                    cost,
                    scope,
                    tokens,
                    resident_probe,
                    allow_fast,
                    route,
                )
                heavy = held = cost >= self.policy.long_tokens
                if diagnostics is not None and cost != original_cost:
                    diagnostics.fields["admission_class"] = _prefill_class(
                        tokens, cost, self.policy.long_tokens
                    )
                if not heavy:
                    self.short_pending += 1
                    if on_reprice is not None:
                        # Release queue bookkeeping before re-entering the
                        # verified hot path. No engine request was submitted.
                        on_reprice(tokens - cost)
                        yield None
                        return
            if expires is not None and time.monotonic() >= expires:
                raise RequestQueueFullError("Long prefill queue timed out")
            xl = cost >= XL_TOKENS
            if xl:
                self.xl_stats["active"] += 1
                self.xl_stats["started"] += 1
                if self._large_prefill is not None:
                    lease = LargePrefillLease(self._large_prefill)
            submitted = time.monotonic()
            if expires is not None:
                self.xl_stats["target_admissions"] += 1
                self.xl_stats["target_wait_seconds"] += submitted - local_started
            if diagnostics is not None:
                diagnostics.fields["local_admission_ms"] = round(
                    (submitted - local_started) * 1000, 3
                )
            if shadow is not None:
                shadow["charged_tokens"] = cost
                shadow["admission_wait_ms"] = round((submitted - started) * 1000, 3)
            if held:
                self._submitted.add(request_id)
                self._last_submission = submitted
                self._stats["long_prefill_admissions"] += 1
                self._stats["long_prefill_admission_wait_seconds"] += (
                    submitted - started
                )

            def observe(
                total: Optional[int],
                cached: Optional[int],
                *,
                finished: bool = True,
                timed: bool = True,
                has_tokens: bool = True,
            ) -> None:
                nonlocal decoding
                if released:
                    # Some vLLM streams report cache hits only in the final
                    # usage. Correct the class without changing first-token time.
                    if (
                        finished
                        and diagnostics is not None
                        and "local_first_output_ms" in diagnostics.fields
                        and type(total) is int
                        and type(cached) is int
                        and 0 <= cached <= total
                    ):
                        diagnostics.fields["prefill_cache_reported"] = True
                        diagnostics.fields["prefill_class"] = _prefill_class(
                            total, total - cached, self.policy.long_tokens
                        )
                    if decoding and finished:
                        decoding = False
                        self._decoding -= 1
                    return
                now = time.monotonic()
                if type(total) is not int or total < 0:
                    total = tokens
                count = (
                    uncached_input_tokens(total, cached)
                    if cached is not None
                    else max(0, total - (tokens - cost))
                )
                # Admission is predictive. Correct both directions when
                # the engine reports a cache eviction or an unexpected hit.
                actual_heavy = count >= self.policy.long_tokens
                if timed and has_tokens:
                    if xl:
                        self.xl_stats["first_outputs"] += 1
                    if expires is not None:
                        self.xl_stats["target_first_outputs"] += 1
                    if diagnostics is not None:
                        fields = diagnostics.fields
                        fields["local_first_output_ms"] = round(
                            (now - local_started) * 1000, 3
                        )
                        reported = type(cached) is int and 0 <= cached <= total
                        fields["prefill_cache_reported"] = reported
                        fields["prefill_class"] = _prefill_class(
                            total,
                            count if reported else max(0, total - (tokens - cost)),
                            self.policy.long_tokens,
                        )
                if timed:
                    self.last_ttft["long" if actual_heavy else "short"] = now - started
                if held:
                    self._service[scope] += count - cost
                elif actual_heavy and (
                    scope in self._service
                    or any(w.scope == scope for w in self.waiting.values())
                ):
                    self._service[scope] = self._service.get(scope, 0) + count
                if actual_heavy:
                    if held and timed:
                        self._record_long(count, now)
                else:
                    if held and cached is not None and total >= self.policy.long_tokens:
                        self._stats["long_prefill_reclassified_short"] += 1
                    # A cache hit held behind heavy work must not teach
                    # the controller that the engine itself was slow.
                    if timed:
                        self._record_short(now - submitted, now)
                # Keep at most 31 buckets even if metrics are disabled.
                timestamp = int(now)
                if self.completed and self.completed[-1][0] == timestamp:
                    count += self.completed.pop()[1]
                self.completed.append((timestamp, count))
                while self.completed[0][0] <= timestamp - 30:
                    self.completed.popleft()
                # A new claim can mask this decoder in the scheduler's
                # running count. Mark it before release wakes the queue.
                if not finished:
                    decoding = True
                    self._decoding += 1
                release(progress=True)

            yield observe
        except PrefillRedirect:
            # A withdrawn source never emits a successful engine record.
            if diagnostics is not None and not record_redirect(
                inference_id=diagnostics.key,
                replica=diagnostics.fields.get("replica"),
                xl_active_at_entry=diagnostics.fields["xl_active_at_entry"],
                admission_class=diagnostics.fields["admission_class"],
                local_admission_ms=round((time.monotonic() - local_started) * 1000, 3),
            ):
                self.xl_stats["redirect_log_dropped"] += 1
            raise
        finally:
            if decoding:
                self._decoding -= 1
            release()

    async def submit(
        self,
        request_id: str,
        tokens: int,
        generate: Callable[[], AsyncIterator[Any]],
        resident: int = 0,
        scope: bytes = b"",
        resident_probe: Optional[Callable[[], Awaitable[int]]] = None,
        allow_fast: bool = True,
        shadow: Optional[dict] = None,
        queued_at: Optional[float] = None,
        on_reprice: Optional[Callable[[int], None]] = None,
        route: Optional[PrefillRoute] = None,
        diagnostics: Optional[ChatDiagnostics] = None,
    ) -> AsyncGenerator[Any, None]:
        """Adapt vLLM's native output and scheduler timing events."""
        iterator: Optional[AsyncIterator[Any]] = None
        try:
            async with self.admit(
                request_id,
                tokens,
                resident,
                scope,
                resident_probe,
                allow_fast,
                shadow=shadow,
                queued_at=queued_at,
                on_reprice=on_reprice,
                route=route,
                diagnostics=diagnostics,
            ) as observe:
                if observe is None:
                    return
                need_queue_sample = request_id in self._submitted
                first = True
                iterator = generate()
                async for output in iterator:
                    finished = getattr(output, "finished", False)
                    if need_queue_sample and (first or finished):
                        need_queue_sample = not self._record_engine_queue(output)
                    # A terminal response can release the gate without a token.
                    has_tokens = first and any(
                        len(getattr(choice, "token_ids", ()))
                        for choice in getattr(output, "outputs", ())
                    )
                    if finished or has_tokens:
                        actual = getattr(output, "prompt_token_ids", None)
                        cached = getattr(output, "num_cached_tokens", None)
                        if first and shadow is not None:
                            from .vllm import mm_shadow

                            mm_shadow.finish(shadow, actual, cached)
                        observe(
                            len(actual) if actual is not None else tokens,
                            cached,
                            finished=finished,
                            has_tokens=has_tokens,
                        )
                        first = False
                    yield output
        finally:
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()


class PrefillMixin:
    """Shared entry points for replicas without a native KV capacity probe."""

    _prefill: Optional[PrefillAdmission] = None

    def _init_prefill(self, config: dict) -> None:
        self._prefill = None
        raw = config.pop("prefill_admission", None)
        if isinstance(raw, str):
            raw = json.loads(raw)
        if raw is False:
            return
        for name in ("_xavier_cache_config", "_nixl_config"):
            if (config.get(name) or {}).get("role") in ("prefill", "decode"):
                if raw is not None:
                    raise ValueError("prefill_admission requires ordinary replicas")
                return
        policy = (
            PrefillPolicy() if raw is None or raw is True else PrefillPolicy.parse(raw)
        )
        self._prefill = PrefillAdmission(
            policy, self._prefill_pressure, incremental=True
        )

    def _prefill_pressure(self) -> EnginePressure:
        return EnginePressure()

    def limit_prefill_capacity(self, request_limit: int) -> None:
        if self._prefill is not None:
            self._prefill.limit_capacity(request_limit)

    def prefill_metrics(self) -> Optional[dict[str, float]]:
        return self._prefill.snapshot() if self._prefill is not None else None

    def _admit_prefill(
        self,
        request_id: str,
        tokens: int,
        salt: Optional[str],
        resident: int = 0,
    ) -> AsyncContextManager[Callable[..., None]]:
        if self._prefill is None:
            return nullcontext(lambda *args, **kwargs: None)
        scope = hashlib.blake2b(salt.encode(), digest_size=16).digest() if salt else b""
        # Only the vLLM adapter supplies on_reprice and can receive None.
        return cast(
            AsyncContextManager[Callable[..., None]],
            self._prefill.admit(request_id, tokens, resident, scope, allow_fast=False),
        )
