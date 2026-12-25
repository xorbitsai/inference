# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Optional replica-local limits for tagged multimodal prefills on vLLM V1."""

import time
from typing import Any

STEP_KEY = "_xinference_mm_step"


def _hint(request):
    params = getattr(request, "sampling_params", None)
    hint = (getattr(params, "extra_args", None) or {}).get(STEP_KEY)
    if (
        not isinstance(hint, (list, tuple))
        or len(hint) not in (4, 7)
        or not all(type(n) is int and n >= 0 for n in hint)
        or (len(hint) == 7 and hint[4] > 1)
        or request.num_preemptions
        or request.num_computed_tokens >= request.num_prompt_tokens
        or not request.has_encoder_inputs
        or request.status.name
        not in ("WAITING", "RUNNING", "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR")
    ):
        return None
    return hint


class _Step:
    """One scheduling decision, never shared with outstanding async steps."""

    def __init__(self, scheduler):
        self.hot = {}
        self.new_hot = set()
        self.cold = set()
        self.admitted = 0
        self.cursor = None
        self.used_cold = 0
        self.ready_only = self.age_ms = self.saved_hold = 0
        self.aged = self.raised = self.max_wait_ms = self.cold_ready = 0
        self.since = {}
        self.candidates = {}
        self.history = {}
        previous = getattr(scheduler, "_mm_history", {})
        self.hot_limit = ceiling = floor = 0
        self.held_hot = self.held_floor = self.cut_cold = 0
        cfg = scheduler.scheduler_config
        self.free = min(scheduler.max_num_scheduled_tokens, cfg.max_num_batched_tokens)
        self.capacity = self.free
        spec = getattr(
            getattr(scheduler, "vllm_config", None), "speculative_config", None
        )
        self.drafts = getattr(spec, "max_num_new_slots_for_drafting", 0)
        for req in scheduler.requests.values():
            hint = _hint(req)
            if hint is None:
                continue
            cost, self.hot_limit, ceiling, floor = hint[:4]
            if len(hint) == 7:
                self.ready_only, self.age_ms, since = hint[4:]
                if not cost and self.age_ms:
                    self.since[id(req)] = since
                    last = previous.get(id(req))
                    if (
                        last
                        and last[0] == req.request_id
                        and last[1] == req.num_computed_tokens
                        and req.status.name == "RUNNING"
                    ):
                        self.history[id(req)] = last
            if cost:
                self.hot[id(req)] = cost
                if req.status.name != "RUNNING" and not req.num_computed_tokens:
                    self.new_hot.add(id(req))
            else:
                self.cold.add(id(req))
        self.hot_demand = sum(self.hot.values())
        self.base_limit = self.cold_limit = self.cold_floor = 0
        self.now_ms = int(time.monotonic() * 1000) if self.since else 0
        if (
            self.cold
            and self.hot
            and ceiling >= floor >= max(1, scheduler.num_prefill_lookahead)
            and cfg.enable_chunked_prefill
            and not cfg.disable_chunked_mm_input
            and not scheduler.need_mamba_block_aligned_split
        ):
            # Reserve a share for cached arrivals without making every
            # cold-only step pay the mixed-batch penalty.
            self.cold_floor = min(floor, self.free)
            self.base_limit = max(self.cold_floor, ceiling - self.hot_demand)
            if not self.ready_only:
                self.cold_limit = self.base_limit

    def cold_budget(self, request, start, count):
        # The native scheduler has already checked queue, transfers and slots.
        # Never run a second KV lookup or touch the encoder twice.
        key = id(request)
        remaining = max(0, request.num_prompt_tokens - start)
        self.candidates[request.request_id] = (key, start, remaining)
        if not self.base_limit:
            return
        self.cold_limit = max(self.cold_limit, self.base_limit)
        if key not in self.since or not remaining:
            return
        waited = max(0, self.now_ms - self.since[key])
        self.max_wait_ms = max(self.max_wait_ms, waited)
        aged = waited >= self.age_ms
        self.aged += int(aged)
        last = self.history.get(key)
        initial, done = last[2:] if last else (remaining, 0)
        # Allow one extra split on a young request. Older requests aim for
        # the native minimum. Native budgets can still force more splits.
        target = (initial + self.capacity - 1) // self.capacity + int(not aged)
        slots = max(1, target - done)
        share = (remaining + slots - 1) // slots
        # This is a shared budget, not a separate grant for each candidate.
        limit = min(share, count, self.capacity - self.hot_demand)
        if limit > self.cold_limit:
            self.raised += 1
            self.cold_limit = limit

    def commit(self, output):
        # KV allocation, preemption or encoder clipping can undo a candidate.
        # Count only work in the final scheduler output, never pending probes.
        for rid, (key, start, remaining) in self.candidates.items():
            count = min(remaining, output.num_scheduled_tokens.get(rid, 0))
            if not count:
                continue
            self.cold_ready += 1
            if key in self.since and count < remaining:
                last = self.history.get(key)
                initial, done = last[2:] if last else (remaining, 0)
                self.history[key] = (rid, start + count, initial, done + 1)
            else:
                self.history.pop(key, None)
        if self.ready_only and not self.cold_ready:
            self.cold_floor = self.cold_limit = 0

    def admit(self, running, request):
        # vLLM appends to running only after readiness, encoder and KV
        # allocation succeed. Skipped or asynchronously loading candidates
        # must not consume the per-step count.
        if self.cursor is not None:
            for i in range(self.cursor, len(running)):
                if id(running[i]) in self.new_hot:
                    self.admitted += 1
        self.cursor = len(running)
        cost = self.hot.get(id(request))
        if cost is None or id(request) not in self.new_hot:
            return True
        if self.hot_limit and self.admitted >= self.hot_limit:
            self.held_hot += 1
            return False
        reserved = self.cold_floor - self.used_cold
        if reserved > 0 and self.free < cost + reserved + 2 * self.drafts:
            # With demand-based reservation cold work consumes its share
            # inline, when selected by vLLM. No speculative claim for queued
            # requests or for the unused part of a completed tail.
            if self.ready_only:
                self.saved_hold += 1
                return True
            self.held_floor += 1
            return False
        return True

    def stats(self):
        return {
            "revision": 3,
            "cold_seen": len(self.candidates),
            **{
                k: getattr(self, k)
                for k in (
                    "hot_limit",
                    "cold_limit",
                    "cold_floor",
                    "hot_demand",
                    "held_hot",
                    "held_floor",
                    "cut_cold",
                    "base_limit",
                    "ready_only",
                    "age_ms",
                    "saved_hold",
                    "cold_ready",
                    "aged",
                    "raised",
                    "max_wait_ms",
                )
            },
        }


class StepLimits:
    """Cooperate with the native scheduler; never edit a committed batch."""

    _mm_step: Any = None

    def schedule(self, *args, **kwargs):
        step = self._mm_step = _Step(self)
        try:
            # An ineligible cold waiter must not stall a whole replica.
            # After an otherwise empty step, allow native scheduling once.
            if getattr(self, "_mm_stalled", False):
                step.base_limit = step.cold_floor = step.cold_limit = 0
            output = super().schedule(*args, **kwargs)
            step.commit(output)
            self._mm_history = step.history
            self._mm_stalled = bool(
                (step.held_floor or step.cut_cold) and not output.num_scheduled_tokens
            )
            if getattr(self, "_trace", None) is not None:
                if not hasattr(self, "_mm_plans"):
                    self._mm_plans: dict = {}
                if len(self._mm_plans) >= 128:
                    self._mm_plans.pop(next(iter(self._mm_plans)))
                self._mm_plans[id(output)] = step.stats()
            return output
        finally:
            self._mm_step = None

    def _handle_blocked_waiting_request(self, request):
        if not super()._handle_blocked_waiting_request(request):
            return False
        step = self._mm_step
        return step is None or step.admit(self.running, request)

    def _try_schedule_encoder_inputs(
        self, request, num_computed_tokens, num_new_tokens, *args, **kwargs
    ):
        # Bound the candidate BEFORE the encoder makes cache reservations.
        step = self._mm_step
        if step and id(request) in step.cold:
            step.cold_budget(request, num_computed_tokens, num_new_tokens)
        if step and step.cold_limit and id(request) in step.cold:
            left = max(0, step.cold_limit - step.used_cold)
            # A fresh one-token cache hit may have speculative padding.
            # Its draft rows are indivisible and are not prompt work.
            prompt = request.num_prompt_tokens - num_computed_tokens
            if min(num_new_tokens, prompt) > left:
                step.cut_cold += 1
                num_new_tokens = left
        return super()._try_schedule_encoder_inputs(
            request, num_computed_tokens, num_new_tokens, *args, **kwargs
        )

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        count = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        step = self._mm_step
        if step and step.base_limit and count > 0:
            # Count after both encoder clipping and MTP adjustment. A failed
            # later allocation can only reduce the usable budget this step.
            step.free -= count + step.drafts
            if id(request) in step.cold:
                step.used_cold += min(
                    count, request.num_prompt_tokens - num_computed_tokens
                )
        return count
