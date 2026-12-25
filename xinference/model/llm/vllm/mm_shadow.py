# Licensed under the Apache License, Version 2.0
"""Observe multimodal hits and optionally discount verified local prefixes."""

import asyncio
import hashlib
import json
import time
import uuid
import weakref
from array import array

import xoscar as xo

from .... import inference_diagnostics as diagnostics
from ....core.exceptions import RequestQueueFullError
from ..xavier.constants import DEFAULT_TRANSFER_ACTOR_UID
from .prefill_cache import SnapshotPrefix

_MAX_BYTES = 32 << 20
# Cover a full 128-sequence batch without raising the metadata byte budget.
_MAX_HANDLES = 128
# A full image batch may spend tens of seconds between preflight and chat.
# Only the input layout survives this handoff. Residency is queried at chat.
_TTL = 45 if diagnostics.MM_ADMISSION else 10


def _ms(start):
    return round(1000 * (time.perf_counter() - start), 3)


def _fingerprint(ids, prompt):
    h = hashlib.sha256(array("I", ids))
    h.update(
        json.dumps(prompt.get("mm_processor_kwargs") or {}, sort_keys=True).encode()
    )
    return h.digest()


def _tokenization_key(model, text, config):
    # Mirror _tokenize. In particular a negative truncation length uses the
    # current model context. Never retain the rendered prompt or the config.
    special = config.get("add_special_tokens", True)
    truncate = config.get("truncate_prompt_tokens")
    if type(special) is not bool or (
        truncate is not None and type(truncate) is not int
    ):
        raise ValueError("unsupported tokenizer options")
    return (
        model._scheduler_generation,
        getattr(model, "_context_length", None),
        special,
        truncate,
        hashlib.sha256(text.encode()).digest(),
    )


def remember_ids(model, capture, text, ids, tokenizer, config):
    """Optionally preserve pre-expansion token IDs for this admission only."""
    try:
        capture.pop("_raw_ids", None)
        if len(ids) * 4 <= _MAX_BYTES:
            capture["_raw_ids"] = (
                weakref.ref(tokenizer),
                _tokenization_key(model, text, config),
                array("I", ids),
            )
    except Exception:
        # Unsupported tokenizers and token IDs must not disable normal capture.
        return


def _pop_raw(data):
    raw = data.pop("_raw_ids", None)
    if raw is not None:
        data["size"] -= len(raw[2]) * 4
    return raw


def reuse_ids(model, handle, text, tokenizer, config, salt):
    """Consume only the optional estimate. observe still verifies the layout."""
    try:
        data = model.__dict__.get("_mm_shadow_pending", {}).get(handle)
        if not data:
            return None
        raw = _pop_raw(data)
        if (
            raw is not None
            and time.monotonic() - data["created"] < _TTL
            and data["salt"] == salt
            and data["generation"] == model._scheduler_generation
            and tokenizer is not None
            and raw[0]() is tokenizer
            and raw[1] == _tokenization_key(model, text, config)
        ):
            data["mm_reused_ids"] = 1
            return raw[2]
    except Exception:
        pass
    return None


def capture(target, processed, prompt):
    # Do not keep a reference to EngineCoreRequest, mm_features or pixel tensors.
    started = time.perf_counter()
    try:
        ids = array("I", processed.prompt_token_ids)
        images = []
        end = 0
        for item in processed.mm_features:
            pos = item.mm_position
            if (
                item.modality != "image"
                or not isinstance(item.identifier, str)
                or not 0 < len(item.identifier) <= 256
                or pos.offset < end
                or pos.length <= 0
            ):
                return
            end = pos.offset + pos.length
            images.append((pos.offset, pos.length, item.identifier))
        if not images or end > len(ids) or len(images) > 256:
            return
        target.update(
            ids=ids,
            images=tuple(images),
            base=_fingerprint(prompt["prompt_token_ids"], prompt),
            capture_ms=_ms(started),
        )
    except Exception:
        target.clear()


def store(model, data, messages, config):
    """Only associate immutable inline media with this actor's next chat RPC."""
    try:
        urls = [
            p["image_url"]["url"]
            for m in messages
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if p.get("type") == "image_url"
        ]
        if len(urls) != len(data["images"]) or not all(
            url.startswith("data:image/") for url in urls
        ):
            return None
        pool = model.__dict__.setdefault("_mm_shadow_pending", {})
        size = len(data["ids"]) * 4 + len(urls) * 1024
        if len(pool) >= _MAX_HANDLES or size > _MAX_BYTES:
            return None
        free = _MAX_BYTES - sum(v["size"] for v in pool.values())
        if size > free:
            # Optional IDs must not displace later expanded layouts.
            for pending in pool.values():
                raw = _pop_raw(pending)
                if raw is not None:
                    free += len(raw[2]) * 4
                    if size <= free:
                        break
            if size > free:
                return None
        if "_raw_ids" in data:
            extra = len(data["_raw_ids"][2]) * 4
            if size + extra <= free:
                size += extra
            else:
                del data["_raw_ids"]
        key = uuid.uuid4().hex
        data.update(
            created=time.monotonic(),
            size=size,
            salt=config.get("cache_salt"),
            generation=model._scheduler_generation,
        )
        pool[key] = data
        asyncio.get_running_loop().call_later(_TTL, pool.pop, key, None)
        return key
    except Exception:
        return None


async def _probe(model, data, salt, row):
    ids, images = data["ids"], data["images"]
    probe_start = time.perf_counter()
    engine = model._engine
    events = getattr(model, "_prefill_events", None)
    local = 0
    cfg = model._xavier_config or {}
    config = engine.vllm_config
    connector = getattr(config.kv_transfer_config, "kv_connector", None)
    row["connector"] = connector
    if events and events.mm_blocks and not events._stop.is_set():
        groups = getattr(events, "_shadow_meta", None)
        if groups is None:
            meta = await engine.engine_core.call_utility_async(
                "get_kv_cache_group_metadata"
            )
            groups = {g["group_idx"]: g["block_size"] for g in meta}
            if (
                not groups
                or len(groups) != len(meta)
                or any(type(v) != int or v <= 0 for v in groups.values())
            ):
                raise ValueError("bad groups")
            events._shadow_meta = groups
        if (
            diagnostics.MM_ADMISSION
            and connector == "XavierConnector"
            and cfg.get("rank")
        ):
            selected = getattr(events, "_admission_groups", None)
            if selected is None:
                transfer = await xo.actor_ref(
                    address=cfg["rank_address"],
                    uid=f"{DEFAULT_TRANSFER_ACTOR_UID}-{cfg['rank']}",
                )
                selected = await transfer.get_admission_groups_v1()
                if not selected or any(
                    type(g) is not int or g not in groups for g in selected
                ):
                    row["fallback"] = "groups_unready"
                    return
                events._admission_groups = tuple(selected)
            groups = {g: groups[g] for g in selected}
            row["verified_groups"] = sorted(groups)
        local = await asyncio.to_thread(
            events.mm_blocks.match, ids, salt, groups, images
        )
        if events._stop.is_set():
            row.pop("verified_groups", None)
            local = 0
        row["gpu_tokens"] = local
        row["groups"] = len(groups)
        row["gpu_probe_ms"] = _ms(probe_start)
        if row.get("verified_groups"):
            # A remote directory hit is not locally resident. Keep RPCs off
            # the live admission path, including on a local miss.
            return
    if (
        connector == "XavierConnector"
        and cfg.get("block_tracker_uid")
        and cfg.get("rank")
        and (
            cfg.get("world_size", 0) > 2
            or cfg.get("cache_backend", {}).get("name") == "lmcache"
        )
    ):
        size = getattr(events, "_shadow_size", None)
        if size is None:
            ref = await xo.actor_ref(
                address=cfg["rank_address"],
                uid=f"{DEFAULT_TRANSFER_ACTOR_UID}-{cfg['rank']}",
            )
            size = await ref.get_snapshot_block_size_v1()
            if events and type(size) is int and size > 0:
                events._shadow_size = size
        if type(size) != int or size <= 0:
            row["fallback"] = "snapshot_unready"
            return
        tracker = await xo.actor_ref(
            address=cfg["block_tracker_address"], uid=cfg["block_tracker_uid"]
        )
        prefix = SnapshotPrefix(ids, salt, config.parallel_config, images)
        combined = await prefix.match(tracker, cfg, size, local)
        row["snapshot_tokens"] = combined - local
    if "gpu_tokens" not in row and "snapshot_tokens" not in row:
        row["fallback"] = "unavailable"


async def observe(model, ids, prompt, salt, params, lora, handle, request_id):
    started = time.perf_counter()
    row = {"inference_id": diagnostics.chat_inference_id(request_id)}
    try:
        data = model.__dict__.get("_mm_shadow_pending", {}).pop(handle, None)
        if not data:
            row["fallback"] = "no_preflight"
        elif time.monotonic() - data["created"] >= _TTL:
            row["fallback"] = "expired"
        elif (
            lora
            or getattr(params, "prompt_logprobs", None) is not None
            or getattr(params, "skip_reading_prefix_cache", False)
            or not model._engine.vllm_config.cache_config.enable_prefix_caching
        ):
            row["fallback"] = "unsupported"
        elif (
            data["generation"] != model._scheduler_generation
            or data["salt"] != salt
            or ids is None
            or data["base"] != _fingerprint(ids, prompt)
            or len(prompt["multi_modal_data"]["image"]) != len(data["images"])
        ):
            row["fallback"] = "input_changed"
        else:
            _pop_raw(data)
            for key in ("mm_joined", "mm_reused_ids"):
                if type(data.get(key)) in (bool, int) and data[key] in (0, 1):
                    row[key] = int(data[key])
            row.update(
                handoff_ms=round((time.monotonic() - data["created"]) * 1000, 3),
                input_tokens=len(data["ids"]),
                images=len(data["images"]),
                capture_ms=data["capture_ms"],
                metadata_bytes=data["size"],
                _expected=hashlib.sha256(data["ids"]).digest(),
            )
            events = getattr(model, "_prefill_events", None)
            try:
                await asyncio.wait_for(_probe(model, data, salt, row), 0.1)
            except asyncio.TimeoutError:
                row.update(probe_timeout=True, fallback="timeout")
                # A timed-out lookup is not evidence of residency. Only
                # retry a local read after the connector verified its groups.
                if diagnostics.MM_ADMISSION and row.get("verified_groups"):
                    row["_retry_events"] = events
                    row["_refresh_data"] = data
            else:
                if row.get("verified_groups") and "fallback" not in row:
                    row["_refresh_data"] = data
    except Exception as e:
        row["fallback"] = type(e).__name__
    row["probe_ms"] = _ms(started)
    return row


def admit(model, row, original, params, salt):
    """Only discount a prefix proven by the local event index."""
    data = row.pop("_refresh_data", None)
    retry_events = row.pop("_retry_events", None)
    retry = retry_events is not None and row.get("fallback") == "timeout"
    row["original_tokens"] = original
    if (
        not diagnostics.MM_ADMISSION
        or not data
        or not row.get("verified_groups")
        or ("fallback" in row and not retry)
        or getattr(params, "n", 1) != 1
        or getattr(params, "best_of", None) not in (None, 1)
    ):
        return original, 0, None
    events = getattr(model, "_prefill_events", None)
    if (
        not events
        or (retry and (events is not retry_events or salt != data["salt"]))
        or events._stop.is_set()
        or data["generation"] != model._scheduler_generation
    ):
        row["fallback"] = "generation_changed"
        return original, 0, None
    total = row["input_tokens"]
    initial = 0 if retry else row["gpu_tokens"]
    row["active"] = True
    # Group a long common prefix even when the final question differs. This
    # key controls waiting only. Every follower rechecks its own complete input.
    boundary = ((total - 1) // 1024) * 1024 or total - 1
    row["_prefix"] = (
        data["generation"],
        salt,
        data["images"],
        hashlib.sha256(memoryview(data["ids"])[:boundary]).digest(),
    )
    groups = {g: events._shadow_meta[g] for g in row["verified_groups"]}
    index = events.mm_blocks

    def current():
        return (
            model._scheduler_generation == data["generation"]
            and events is model._prefill_events
            and not events._stop.is_set()
            and index is events.mm_blocks
            and all(events._shadow_meta.get(g) == size for g, size in groups.items())
        )

    async def read():
        if not current():
            return None
        try:
            hit = await asyncio.wait_for(
                asyncio.to_thread(
                    index.match, data["ids"], salt, groups, data["images"]
                ),
                0.1,
            )
            return hit if current() else None
        except Exception:
            return None

    async def refresh():
        return await read() or 0

    refresh.work_index = (id(index), tuple(groups.items()), current)
    if retry:
        row["_retry"] = (id(index), tuple(groups.items()), current, read)
    return total, initial, refresh


def finish(row, actual, cached):
    try:
        started = time.perf_counter()
        row.pop("_prefix", None)
        row.pop("_retry", None)
        row.pop("_retry_events", None)
        row.pop("_refresh_data", None)
        expected = row.pop("_expected", None)
        if expected and (
            actual is None or hashlib.sha256(array("I", actual)).digest() != expected
        ):
            row["fallback"] = "layout_changed"
        if type(cached) is not int or actual is None or not 0 <= cached <= len(actual):
            row.setdefault("fallback", "missing_usage")
        if "fallback" not in row:
            estimate = row.get("retry_tokens", row.get("gpu_tokens", 0)) + row.get(
                "snapshot_tokens", 0
            )
            row.update(
                estimated_cached_tokens=estimate,
                compute_tokens=row["input_tokens"] - estimate,
            )
        row["compare_ms"] = _ms(started)
        diagnostics.record("mm_shadow", actual_cached_tokens=cached, **row)
    except Exception:
        pass


class _HotWork:
    """FIFO reservations through first output, including revalidation in flight."""

    def __init__(self):
        self.used = 0
        self.waiters = {}

    def claim(self, cost: int, limit: int) -> asyncio.Event:
        ticket = asyncio.Event()
        self.waiters[ticket] = (cost, 0)
        self._wake(limit)
        return ticket

    def _wake(self, limit: int) -> None:
        while self.waiters:
            ticket = next(iter(self.waiters))
            cost, overflow = self.waiters[ticket]
            # An oversized head must still make progress on an idle replica.
            if self.used and self.used + cost > limit + overflow:
                break
            del self.waiters[ticket]
            self.used += cost
            ticket.set()

    def release(self, ticket: asyncio.Event, cost: int, limit: int) -> None:
        if ticket.is_set():
            self.used -= cost
        else:
            del self.waiters[ticket]
        self._wake(limit)

    def admit_overdue(self, ticket: asyncio.Event, limit: int, overflow) -> None:
        if ticket.is_set():
            return
        cost, _ = self.waiters[ticket]
        if overflow is None:
            # Preserve the original unbounded soft-deadline behavior.
            del self.waiters[ticket]
            self.used += cost
            ticket.set()
        else:
            # Extend only this waiter's ceiling. Later arrivals cannot
            # borrow its headroom or jump the queue on simultaneous expiry.
            self.waiters[ticket] = (cost, overflow)
            self._wake(limit)


class _YieldEvent(asyncio.Event):
    progress = False


class _Admission:
    """Replica-local synchronization. Never share model outputs or KV claims."""

    def __init__(self):
        self.leaders = {}
        self.followers = {}
        self.follower_bytes = 0
        self.probes = {}
        self.cold = {}
        self.cold_completed = 0
        self.last_cold_chunk = None
        self.yield_event = _YieldEvent()
        self.warm = 0
        self.work = _HotWork()

    def resume_yields(self, *, progress=False):
        # Prefix followers must wait for the leader's output even when a
        # partial cold chunk suffices to resume unrelated cached requests.
        self.yield_event.progress = progress
        self.yield_event.set()
        self.yield_event = _YieldEvent()

    def yield_signal(self, gate, queued_at, shadow, adaptive):
        if not self.cold_backlog(gate, queued_at):
            return None
        leader = next(iter(self.leaders.values()))
        if not adaptive:
            return leader
        # Progress on one running prompt may hide a starving cold queue.
        # If a leader has already missed two intervals, retain the ordinary
        # yield until first output or expiry, including for later chunks.
        now = time.monotonic()
        if self.cold_backlog(gate, now, intervals=2):
            shadow["yield_cold_aged"] = True
            return leader
        if self.last_cold_chunk is not None:
            age = now - self.last_cold_chunk
            if age < self.yield_interval(gate):
                shadow["yield_progress_skip"] = True
                return None
        return self.yield_event

    def defer_cold(self, gate, request_id, cost):
        # Only restrict *additional* cold claims during hot contention.
        # Once the fair head ages, restore the original window/reservation.
        if request_id not in self.cold or not self.work.used:
            return False
        item = gate.waiting.get(request_id)
        if item and time.monotonic() - item.since >= self.yield_interval(gate):
            return False
        projected = gate.active_tokens - self.cold_completed + self.work.used + cost
        if projected <= gate.policy.mm_inflight_tokens:
            return False
        self.cold[request_id][1]["work_deferred"] = True
        return True

    async def recheck(self, key, row, probe):
        # A release can wake a whole batch of identical prompts. Join only
        # requests queued BEFORE the read begins. Never retain a hit for a
        # later request or share a result between different prompt tails.
        if not row.get("_expected"):
            return await probe()
        identity = (key, row["_expected"])
        task = self.probes.get(identity)
        if task is None:

            async def read():
                self.probes.pop(identity, None)
                return await probe()

            task = self.probes[identity] = asyncio.create_task(read())
        else:
            row["joined_probe"] = True
        return await asyncio.shield(task)

    def abort(self, request_id):
        task = self.followers.pop(request_id, None)
        if task is None:
            return False
        task.cancel()
        return True

    @staticmethod
    def yield_interval(gate):
        return min(1.5, gate.policy.timeout_ms / 8000)

    def cold_backlog(self, gate, now, *, intervals=1):
        # An in-flight prefill alone is normal during a burst. Only defer
        # hits if a cold leader is still queued after one yield interval.
        delay = intervals * self.yield_interval(gate)
        return any(
            rid in self.cold
            and not item.ready.done()
            and item.cost >= gate.policy.long_tokens
            and now - item.since >= delay
            for rid, item in gate.waiting.items()
        )

    def reserve(self, gate, request_id, cost):
        # A burst of true hits can collapse the adaptive cold budget to zero.
        # Keep the cold share bounded by both count and tokens. Two 53k
        # requests need more than the normal four-way window. Only the
        # second cold request may use the larger token budget.
        limit = gate.policy.long_tokens * (8 if gate.active == 1 else 5)
        if (
            request_id not in self.cold
            or gate.policy.short_ttft_target_ms is not None
            or (not self.warm and len(self.cold) < 2)
            or self.warm != gate.short_pending
            or gate.active >= 4
            or gate.active_tokens + cost > limit
            # Allow one pair to make progress immediately. Additional
            # cold slots compete with hits only under sustained backlog.
            or (
                self.warm
                and gate.active >= 2
                and not self.cold_backlog(gate, time.monotonic())
            )
        ):
            return False
        load = gate.pressure()
        if (
            load.waiting
            or load.peak_kv_usage is None
            or not load.kv_tokens
            or not load.max_sequences
            or max(load.running, gate.active + gate.short_pending) >= load.max_sequences
        ):
            return False
        free = load.kv_tokens * (
            gate.policy.kv_high_percent / 100 - max(load.peak_kv_usage, load.kv_usage)
        )
        tokens, row = self.cold[request_id]
        if free < tokens + gate.active_tokens:
            return False
        row["cold_reservation"] = True
        return True


async def submit(
    gate, request_id, tokens, generate, resident, *, shadow, resident_probe, **kwargs
):
    """Wait for the first usable output, then independently verify residency."""
    key = shadow.pop("_prefix")
    queued_at = time.monotonic()
    limit = gate.policy.mm_hot_inflight_tokens or gate.policy.mm_inflight_tokens
    while True:
        repriced = []
        if limit:
            kwargs["on_reprice"] = repriced.append
        stream = _submit_once(
            gate,
            request_id,
            tokens,
            generate,
            resident,
            key,
            queued_at,
            limit,
            shadow=shadow,
            resident_probe=resident_probe,
            **kwargs,
        )
        try:
            async for output in stream:
                yield output
        finally:
            await stream.aclose()
        if not repriced:
            return
        resident = repriced[0]
        shadow["work_repriced"] = True
        if time.monotonic() >= queued_at + gate.policy.timeout_ms / 1000:
            raise RequestQueueFullError("Multimodal work wait timed out")


async def _submit_once(
    gate,
    request_id,
    tokens,
    generate,
    resident,
    key,
    queued_at,
    limit,
    *,
    shadow,
    resident_probe,
    **kwargs,
):
    state = getattr(gate, "_mm_admission", None)
    if state is None:
        state = gate._mm_admission = _Admission()
    retry = shadow.pop("_retry", None)
    deadline = queued_at + gate.policy.timeout_ms / 1000
    wait_ms = gate.policy.mm_hot_wait_ms
    overflow = gate.policy.mm_hot_overflow_tokens
    adaptive = gate.policy.mm_progress_yield and gate.policy.mm_chunk_progress
    hot_deadline = queued_at + wait_ms / 1000 if wait_ms else None
    leader = None
    warm = False
    stream = None
    ticket = None
    charge = 0
    work_index = getattr(resident_probe, "work_index", None)

    def work_cost(hit: int) -> int:
        replay = min(hit, gate.policy.mm_replay_tokens or 0)
        return max(1, tokens - hit + replay)

    def watch_work(cost):
        # Start after final repricing, immediately before engine submission.
        # Only this soft work ledger can be reduced. Keep the full cold claim
        # for KV capacity, fairness and rate accounting until first output.
        hot_work = ticket is not None
        reserved = charge if hot_work else cost
        live = True
        credited = last_done = 0

        def advance(done, remaining):
            nonlocal charge, credited, last_done
            if (
                not live
                or type(done) is not int
                or type(remaining) is not int
                or not last_done < done <= tokens
                or not 0 <= remaining <= tokens - done
            ):
                return
            last_done = done
            shadow["work_chunks"] = shadow.get("work_chunks", 0) + 1
            # Missing chunks or a changed cache estimate must not give
            # credit for unconfirmed work, even when remaining reaches zero.
            delta = min(done, reserved - remaining) - credited
            if delta <= 0:
                return
            credited += delta
            shadow["work_released_tokens"] = credited
            if remaining:
                shadow["work_partial_tokens"] = credited
            if hot_work:
                charge -= delta
                state.work.used -= delta
                waiting = len(state.work.waiters)
                state.work._wake(limit)
                if waiting > len(state.work.waiters):
                    shadow["work_hot_woken"] = (
                        shadow.get("work_hot_woken", 0)
                        + waiting
                        - len(state.work.waiters)
                    )
            else:
                state.cold_completed += delta
                if adaptive:
                    state.last_cold_chunk = time.monotonic()
                    state.resume_yields(progress=True)
            if gate.waiting and gate.policy.mm_inflight_tokens:
                active = gate.active
                gate._wake()
                if gate.active > active:
                    shadow["work_long_woken"] = (
                        shadow.get("work_long_woken", 0) + gate.active - active
                    )

        try:
            unwatch = gate._mm_progress.watch(request_id, advance)
        except Exception:
            # Optional telemetry is never a prerequisite to generation.
            live = False
            return lambda: None

        def stop():
            nonlocal live
            live = False
            if not hot_work:
                state.cold_completed -= credited
            try:
                unwatch()
            except Exception:
                pass

        return stop

    def release_work():
        nonlocal ticket
        if ticket is not None:
            state.work.release(ticket, charge, limit)
            ticket = None
            if charge and gate.waiting and gate.policy.mm_inflight_tokens:
                gate._wake()

    def release():
        nonlocal leader, warm
        if leader is not None:
            state.cold.pop(request_id, None)
            if adaptive and leader is next(iter(state.leaders.values())):
                state.resume_yields()
            state.leaders.pop(key, None)
            if not state.leaders:
                state.last_cold_chunk = None
            leader.set()
            leader = None
        if warm:
            state.warm -= 1
            warm = False
        release_work()

    try:
        if (
            request_id in state.followers
            or request_id in state.cold
            or request_id in gate.waiting
        ):
            raise ValueError("Duplicate queued request ID")
        revalidated = False
        while True:
            hot = tokens - resident < gate.policy.long_tokens
            work_wait = False
            if retry:
                index_id, groups, current, read = retry
                # Use the bounded, abortable wait path before claiming a
                # long queue slot. The original admission deadline applies.
                event = None
            elif hot:
                # Leave room for the oldest cold request to make progress.
                # The optional work limit applies even without cold arrivals.
                event = None
                if (
                    state.leaders
                    and state.warm >= 8
                    and tokens >= gate.policy.long_tokens
                    and gate.policy.short_ttft_target_ms is None
                    and "prefix_wait_ms" not in shadow
                    and "yield_ms" not in shadow
                ):
                    event = state.yield_signal(gate, queued_at, shadow, adaptive)
                if event is None:
                    if not limit or tokens < gate.policy.long_tokens:
                        break
                    charge = work_cost(resident)
                    ticket = state.work.claim(charge, limit)
                    if ticket.is_set():
                        break
                    if (
                        revalidated
                        and hot_deadline is not None
                        and time.monotonic() >= hot_deadline
                    ):
                        # Reuse the last probe only for immediate admission.
                        # A capped FIFO wait requires another residency check.
                        state.work.admit_overdue(ticket, limit, overflow)
                        shadow["hot_wait_expired"] = True
                        if ticket.is_set():
                            break
                    event = ticket
                    work_wait = True
                    wait_started = time.monotonic()
            else:
                event = state.leaders.get(key)
            if not retry and event is None:
                leader = state.leaders[key] = asyncio.Event()
                state.cold[request_id] = (tokens, shadow)
                break
            # Duplicate requests do not consume independent cold queue slots.
            # Still bound memory, actor slots and total admission time.
            size = shadow["metadata_bytes"]
            if (
                state.follower_bytes + size > _MAX_BYTES
                or len(state.followers) >= _MAX_HANDLES
                or (
                    gate._actor_limit is not None
                    and len(state.followers) + len(gate.waiting) + gate.active
                    >= gate._actor_limit
                )
            ):
                if retry:
                    retry = None
                    continue
                if hot and not work_wait:
                    if limit:
                        # Bypass the optional courtesy yield, not the work cap.
                        shadow["yield_ms"] = 0
                        continue
                    break
                raise RequestQueueFullError("Multimodal prefix wait queue full")

            async def recheck():
                if retry:
                    return await state.recheck((key, index_id, groups), shadow, read)
                if hot and (not work_wait or hot_deadline is not None):
                    # One absolute deadline across courtesy yield, FIFO
                    # wait and reclassification. Never skip revalidation.
                    started = time.monotonic()
                    delay = (
                        deadline - started if work_wait else state.yield_interval(gate)
                    )
                    if hot_deadline is not None:
                        delay = min(delay, hot_deadline - started)
                    try:
                        if delay > 0:
                            await asyncio.wait_for(event.wait(), delay)
                    except asyncio.TimeoutError:
                        pass
                    if isinstance(event, _YieldEvent) and event.progress:
                        shadow["yield_progress_wake"] = True
                    if hot_deadline is not None:
                        now = time.monotonic()
                        if (
                            state.followers.get(request_id)
                            is not asyncio.current_task()
                        ):
                            raise asyncio.CancelledError
                        shadow["hot_wait_ms"] = round(
                            shadow.get("hot_wait_ms", 0) + (now - started) * 1000, 3
                        )
                        if now >= deadline:
                            return 0  # The outer hard timeout owns the error.
                        if now >= hot_deadline or (work_wait and not event.is_set()):
                            shadow["hot_wait_expired"] = True
                            if work_wait:
                                state.work.admit_overdue(event, limit, overflow)
                                if not event.is_set():
                                    # The original hard deadline and abort
                                    # handler still own this follower task.
                                    blocked = time.perf_counter()
                                    await event.wait()
                                    shadow["hot_overflow_wait_ms"] = shadow.get(
                                        "hot_overflow_wait_ms", 0
                                    ) + _ms(blocked)
                else:
                    await event.wait()
                if work_wait:
                    if not isinstance(work_index, tuple):
                        return await resident_probe()
                    return await state.recheck(
                        (key, *work_index[:2]), shadow, resident_probe
                    )
                return await state.recheck(key, shadow, resident_probe)

            task = asyncio.create_task(recheck())
            state.followers[request_id] = task
            state.follower_bytes += size
            try:
                done, _ = await asyncio.wait(
                    {task}, timeout=max(0, deadline - time.monotonic())
                )
                if state.followers.get(request_id) is not task:
                    raise asyncio.CancelledError
                if not done or time.monotonic() >= deadline:
                    raise RequestQueueFullError("Multimodal prefix wait timed out")
                if retry:
                    hit = task.result()
                    shadow["retry_ms"] = _ms(queued_at)
                    if hit is not None and current():
                        resident = hit
                        shadow["retry_tokens"] = hit
                        shadow.pop("fallback", None)
                    retry = None
                    continue
                resident = task.result()
                revalidated = True
                if work_wait:
                    if isinstance(work_index, tuple) and not work_index[2]():
                        resident = 0
                    shadow["work_wait_ms"] = shadow.get("work_wait_ms", 0) + _ms(
                        wait_started
                    )
                    # A waiting hit may have been evicted or lost its group.
                    # Never use its earlier discount or undercharge a new cost.
                    if (
                        tokens - resident < gate.policy.long_tokens
                        and work_cost(resident) <= charge
                    ):
                        break
                    release_work()
                    continue
                shadow["yield_ms" if hot else "prefix_wait_ms"] = _ms(queued_at)
            finally:
                state.follower_bytes -= size
                if state.followers.get(request_id) is task:
                    state.followers.pop(request_id)
                task.cancel()
        if leader is None and tokens >= gate.policy.long_tokens:
            state.warm += 1
            warm = True
        if limit:
            shadow["hot_work_tokens"] = charge if ticket is not None else 0
            shadow["hot_inflight_tokens"] = state.work.used
            if (
                gate.policy.mm_chunk_progress
                and gate._mm_progress is not None
                and (ticket is not None or leader is not None)
            ):
                kwargs["on_submit"] = watch_work
        stream = gate.submit(
            request_id,
            tokens,
            generate,
            resident,
            shadow=shadow,
            resident_probe=resident_probe,
            queued_at=queued_at,
            **kwargs,
        )
        async for output in stream:
            if getattr(output, "finished", False) or any(
                len(getattr(choice, "token_ids", ()))
                for choice in getattr(output, "outputs", ())
            ):
                release()
            yield output
    finally:
        release()
        if stream is not None:
            await stream.aclose()
