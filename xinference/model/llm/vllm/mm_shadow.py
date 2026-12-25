# Licensed under the Apache License, Version 2.0
"""Observe multimodal hits and optionally discount verified local prefixes."""

import asyncio
import hashlib
import json
import time
import uuid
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
        if (
            len(pool) >= _MAX_HANDLES
            or size + sum(v["size"] for v in pool.values()) > _MAX_BYTES
        ):
            return None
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


class _Admission:
    """Replica-local synchronization. Never share model outputs or KV claims."""

    def __init__(self):
        self.leaders = {}
        self.followers = {}
        self.follower_bytes = 0
        self.probes = {}
        self.cold = {}
        self.warm = 0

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

    def cold_backlog(self, gate, now):
        # An in-flight prefill alone is normal during a burst. Only defer
        # hits if a cold leader is still queued after one yield interval.
        delay = self.yield_interval(gate)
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
    state = getattr(gate, "_mm_admission", None)
    if state is None:
        state = gate._mm_admission = _Admission()
    key = shadow.pop("_prefix")
    retry = shadow.pop("_retry", None)
    queued_at = time.monotonic()
    deadline = queued_at + gate.policy.timeout_ms / 1000
    leader = None
    warm = False
    stream = None

    def release():
        nonlocal leader, warm
        if leader is not None:
            state.cold.pop(request_id, None)
            state.leaders.pop(key, None)
            leader.set()
            leader = None
        if warm:
            state.warm -= 1
            warm = False

    try:
        if (
            request_id in state.followers
            or request_id in state.cold
            or request_id in gate.waiting
        ):
            raise ValueError("Duplicate queued request ID")
        while True:
            hot = tokens - resident < gate.policy.long_tokens
            if retry:
                index_id, groups, current, read = retry
                # Use the bounded, abortable wait path before claiming a
                # long queue slot. The original admission deadline applies.
                event = None
            elif hot:
                # Leave room for the oldest cold request to make progress.
                # Yield at most once; pure hits without competition never wait.
                if (
                    not state.leaders
                    or state.warm < 8
                    or tokens < gate.policy.long_tokens
                    or gate.policy.short_ttft_target_ms is not None
                    or "prefix_wait_ms" in shadow
                    or "yield_ms" in shadow
                    or not state.cold_backlog(gate, queued_at)
                ):
                    break
                event = next(iter(state.leaders.values()))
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
                if hot:
                    break
                raise RequestQueueFullError("Multimodal prefix wait queue full")

            async def recheck():
                if retry:
                    return await state.recheck((key, index_id, groups), shadow, read)
                if hot:
                    delay = state.yield_interval(gate)
                    try:
                        await asyncio.wait_for(event.wait(), delay)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await event.wait()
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
                shadow["yield_ms" if hot else "prefix_wait_ms"] = _ms(queued_at)
            finally:
                state.follower_bytes -= size
                if state.followers.get(request_id) is task:
                    state.followers.pop(request_id)
                task.cancel()
        if leader is None and tokens >= gate.policy.long_tokens:
            state.warm += 1
            warm = True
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
