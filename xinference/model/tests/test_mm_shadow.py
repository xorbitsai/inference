# Licensed under the Apache License, Version 2.0
# CI: linux
import asyncio
import threading
import weakref
from array import array
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from ..llm.vllm import mm_shadow as shadow
from ..llm.vllm.mm_blocks import ImageBlocks
from ..llm.vllm.prefill import PrefillAdmission, PrefillPolicy
from ..llm.vllm.prefill_cache import GPUBlocks, SnapshotPrefix


def stored(group=0):
    return dict(
        type="BlockStored",
        group_idx=group,
        medium="GPU",
        block_size=4,
        block_hashes=[1, 2, 3],
        parent_block_hash=None,
        token_ids=[7] * 12,
        extra_keys=[[["a", 2], "tenant"], [["a", -2], ["b", 3]], None],
    )


def test_image_overlaps_scope_eviction_and_gap():
    table = ImageBlocks()
    images = ((2, 5, "a"), (7, 1, "b"))
    ids = [7] * 13

    def hit(keys=images, salt="tenant"):
        return table.match(ids, salt, {0: 4, 1: 4}, keys)

    table.observe(1, [stored()])
    assert hit() == 0
    table.observe(2, [stored(1)])
    assert hit() == 12
    assert hit(salt="other") == 0
    assert hit(((2, 5, "a"), (7, 1, "c"))) == 4
    assert hit(((1, 6, "a"), (7, 1, "b"))) == 0
    assert hit(((2, 2, "a"), (7, 1, "b"))) == 4
    assert hit(()) == 0
    table.observe(
        3, [dict(type="BlockRemoved", medium="GPU", group_idx=1, block_hashes=[2])]
    )
    assert hit() == 4
    table.observe(5, [])
    assert hit() == 0
    plain = GPUBlocks()
    plain.apply(1, [stored()])
    assert plain.match(ids, "tenant", {0: 4}) == 0


def test_snapshot_includes_image_identity():
    def blocks(salt, name):
        return SnapshotPrefix([4] * 17, salt, images=((5, 4, name),))._build(4)

    original = blocks("x", "a")
    assert original[0] == blocks("x", "b")[0]
    assert original[1:] != blocks("x", "b")[1:]
    assert original[0] != blocks("y", "a")[0]


def setup():
    blocks = ImageBlocks()
    blocks.observe(0, [stored()])
    model = NS(
        _scheduler_generation=1,
        _xavier_config=None,
        _prefill_events=NS(
            mm_blocks=blocks, _shadow_meta={0: 4}, _stop=threading.Event()
        ),
        _engine=NS(
            vllm_config=NS(
                kv_transfer_config=None, cache_config=NS(enable_prefix_caching=True)
            )
        ),
    )
    prompt = {
        "prompt_token_ids": [1, 2],
        "multi_modal_data": {"image": [object(), object()]},
    }
    msgs = [
        dict(
            content=[
                dict(type="image_url", image_url={"url": "data:image/png;base64,AA=="})
            ]
            * 2
        )
    ]
    features = [
        NS(modality="image", identifier=n, mm_position=NS(offset=i, length=l))
        for i, l, n in [(2, 5, "a"), (7, 1, "b")]
    ]
    capture = {}
    shadow.capture(capture, NS(prompt_token_ids=[7] * 13, mm_features=features), prompt)
    return model, prompt, msgs, capture


class _Tokenizer:
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("joined", [None, 0, 1])
async def test_reuse_raw_ids_once_preserves_layout_and_private_data(joined):
    model, prompt, msgs, data = setup()
    tokenizer = _Tokenizer()
    config = {"cache_salt": "tenant", "truncate_prompt_tokens": -1}
    model._context_length = 4096
    ids = prompt["prompt_token_ids"].copy()
    shadow.remember_ids(model, data, "private text", ids, tokenizer, config)
    ids[0] = 99
    if joined is not None:
        data["mm_joined"] = joined
    data["mm_private"] = "sensitive"
    key = shadow.store(model, data, msgs, config)
    assert data["size"] == (13 + 2) * 4 + 2 * 1024
    assert "private text" not in repr(data)

    def reuse():
        return shadow.reuse_ids(
            model,
            key,
            "private text",
            tokenizer,
            {"truncate_prompt_tokens": -1},
            "tenant",
        )

    raw = reuse()
    assert raw == array("I", [1, 2]) and raw.typecode == "I"
    assert reuse() is None
    assert "_raw_ids" not in data and data["size"] == 13 * 4 + 2 * 1024
    row = await shadow.observe(model, raw, prompt, "tenant", NS(), None, key, "r")
    assert row["mm_reused_ids"] == 1
    assert row.get("mm_joined") == joined
    assert row["input_tokens"] == 13 and row["gpu_tokens"] == 12
    assert "sensitive" not in repr(row) and "_raw_ids" not in row
    assert not model._mm_shadow_pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "text",
        "tokenizer",
        "dead",
        "no_weakref",
        "expired",
        "salt",
        "generation",
        "before_store",
        "context",
        "special",
        "truncate",
        "invalid_ids",
    ],
)
async def test_raw_id_miss_preserves_observe_checks(mode):
    model, prompt, msgs, data = setup()
    tokenizer = NS() if mode == "no_weakref" else _Tokenizer()
    config = {"cache_salt": "tenant"}
    text, salt = "prompt", "tenant"
    model._context_length = 4096
    ids = [-1] if mode == "invalid_ids" else [1, 2]
    shadow.remember_ids(model, data, text, ids, tokenizer, config)
    if mode == "before_store":
        model._scheduler_generation += 1
    key = shadow.store(model, data, msgs, config)
    assert key
    if mode == "text":
        text += "!"
    elif mode == "tokenizer":
        other = _Tokenizer()
        tokenizer, other = other, tokenizer
    elif mode == "dead":
        ref = weakref.ref(tokenizer)
        tokenizer = None
        assert ref() is None
    elif mode == "expired":
        data["created"] -= shadow._TTL + 1
    elif mode == "salt":
        salt = "other"
    elif mode == "generation":
        model._scheduler_generation += 1
    elif mode == "context":
        model._context_length += 1
    elif mode == "special":
        config["add_special_tokens"] = False
    elif mode == "truncate":
        config["truncate_prompt_tokens"] = -1
    assert shadow.reuse_ids(model, key, text, tokenizer, config, salt) is None
    assert "mm_reused_ids" not in data
    row = await shadow.observe(model, [1, 2], prompt, salt, NS(), None, key, "r")
    assert "mm_reused_ids" not in row and "mm_joined" not in row
    if mode in ("generation", "salt"):
        assert row["fallback"] == "input_changed"
    elif mode == "expired":
        assert row["fallback"] == "expired"
    else:
        assert row["gpu_tokens"] == 12


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["kwargs", "images", "lora", "ids"])
async def test_raw_id_hit_does_not_bypass_observe_checks(change):
    model, prompt, msgs, data = setup()
    tokenizer = _Tokenizer()
    shadow.remember_ids(model, data, "text", [1, 2], tokenizer, {})
    key = shadow.store(model, data, msgs, {})
    raw = shadow.reuse_ids(model, key, "text", tokenizer, {}, None)
    assert raw is not None
    if change == "kwargs":
        prompt["mm_processor_kwargs"] = {"size": 128}
    elif change == "images":
        prompt["multi_modal_data"]["image"].pop()
    elif change == "ids":
        raw[0] = 9
    row = await shadow.observe(
        model, raw, prompt, None, NS(), change == "lora", key, "r"
    )
    assert row["fallback"] == ("unsupported" if change == "lora" else "input_changed")
    assert "gpu_tokens" not in row and "mm_reused_ids" not in row


@pytest.mark.asyncio
@pytest.mark.parametrize("handles", [1, 2])
async def test_expanded_layout_takes_priority_over_optional_ids(handles, monkeypatch):
    model, prompt, msgs, data = setup()
    tokenizer = _Tokenizer()
    base = len(data["ids"]) * 4 + 2 * 1024
    monkeypatch.setattr(shadow, "_MAX_BYTES", handles * base)
    shadow.remember_ids(model, data, "text", [1, 2], tokenizer, {})
    keys = [
        shadow.store(model, data.copy(), msgs, {"cache_salt": "tenant"})
        for _ in range(handles)
    ]
    assert all(keys)
    assert sum(d["size"] for d in model._mm_shadow_pending.values()) == handles * base
    for key in keys:
        assert shadow.reuse_ids(model, key, "text", tokenizer, {}, "tenant") is None
        row = await shadow.observe(
            model, [1, 2], prompt, "tenant", NS(), None, key, "r"
        )
        assert row["gpu_tokens"] == 12


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["ok", "generation", "salt", "template", "remote", "timeout", "disabled", "cancel"],
)
async def test_preflight_binding_and_fallback(mode, monkeypatch):
    model, prompt, msgs, data = setup()
    if mode == "remote":
        msgs[0]["content"][0]["image_url"]["url"] = "https://example.org/a"
    key = shadow.store(model, data, msgs, {"cache_salt": "tenant"})
    if mode == "remote":
        assert key is None
        return
    if mode == "generation":
        model._scheduler_generation += 1
    if mode == "template":
        prompt["prompt_token_ids"].append(4)
    if mode in ("timeout", "cancel"):
        exc = asyncio.TimeoutError if mode == "timeout" else asyncio.CancelledError
        monkeypatch.setattr(shadow, "_probe", AsyncMock(side_effect=exc))
    if mode == "disabled":
        model._engine.vllm_config.cache_config.enable_prefix_caching = False

    async def observe():
        return await shadow.observe(
            model,
            prompt["prompt_token_ids"],
            prompt,
            "other" if mode == "salt" else "tenant",
            NS(),
            None,
            key,
            "secret",
        )

    if mode == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await observe()
        assert not model._mm_shadow_pending
        return
    row = await observe()
    assert (await observe())["fallback"] == "no_preflight"
    if mode == "ok":
        assert row["gpu_tokens"] == 12 and "fallback" not in row
    else:
        assert "fallback" in row
    monkeypatch.setattr(shadow.diagnostics, "record", lambda *a, **kw: None)
    shadow.finish(row, [7] * 13, 12)
    assert "_expected" not in row and "secret" not in str(row)
    assert row.get("estimated_cached_tokens") == (12 if mode == "ok" else None)


@pytest.mark.asyncio
async def test_shadow_never_discounts_or_reorders(monkeypatch):
    gate = PrefillAdmission(PrefillPolicy(max_long=1))
    records = []
    monkeypatch.setattr(
        shadow.diagnostics, "record", lambda stage, **kv: records.append(kv)
    )

    async def hold():
        yield NS(outputs=[], finished=False)

    async def run():
        yield NS(
            outputs=[],
            finished=True,
            num_cached_tokens=19968,
            prompt_token_ids=[1] * 20000,
        )

    busy = gate.submit("first", 20000, hold)
    await anext(busy)
    probe = {"gpu_tokens": 19968, "input_tokens": 20000}
    task = asyncio.create_task(anext(gate.submit("other", 20000, run, shadow=probe)))
    await asyncio.sleep(0)
    assert gate.waiting["other"].cost == 20000 and not task.done()
    await busy.aclose()
    await task
    assert records[0]["compute_tokens"] == 32
    assert records[0]["admission_wait_ms"] >= 0


@pytest.mark.asyncio
async def test_unconsumed_handles_are_bounded_and_expire(monkeypatch):
    model, _, msgs, data = setup()
    monkeypatch.setattr(shadow, "_TTL", 0.01)
    monkeypatch.setattr(shadow, "_MAX_HANDLES", 1)
    assert shadow.store(model, data, msgs, {})
    assert shadow.store(model, data.copy(), msgs, {}) is None
    await asyncio.sleep(0.04)
    assert not model._mm_shadow_pending
    monkeypatch.setattr(shadow, "_MAX_BYTES", 4)
    assert shadow.store(model, data.copy(), msgs, {}) is None


@pytest.mark.asyncio
async def test_probe_combines_gpu_and_snapshot_prefix(monkeypatch):
    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", False)
    model, prompt, msgs, data = setup()
    model._xavier_config = dict(
        rank=1,
        world_size=3,
        block_tracker_uid="b",
        rank_address="r",
        block_tracker_address="t",
        cache_backend={"name": "lmcache"},
    )
    config = model._engine.vllm_config
    config.kv_transfer_config = NS(kv_connector="XavierConnector")
    config.parallel_config = NS(tensor_parallel_size=4)
    data["ids"].extend([7] * 8)
    tracker = NS(match_snapshot_prefix=AsyncMock(return_value=1))
    monkeypatch.setattr(
        shadow.xo,
        "actor_ref",
        AsyncMock(
            side_effect=[
                NS(get_snapshot_block_size_v1=AsyncMock(return_value=4)),
                tracker,
            ]
        ),
    )
    handle = shadow.store(model, data, msgs, {"cache_salt": "tenant"})
    row = await shadow.observe(
        model, prompt["prompt_token_ids"], prompt, "tenant", NS(), None, handle, "test"
    )
    assert row["gpu_tokens"] == 12 and row["snapshot_tokens"] == 4
    assert len(tracker.match_snapshot_prefix.call_args.args[1]) == 2
    monkeypatch.setattr(shadow.diagnostics, "record", lambda *a, **kw: None)
    shadow.finish(row, [8] * 21, 16)
    assert row["fallback"] == "layout_changed"
    assert "estimated_cached_tokens" not in row


@pytest.mark.asyncio
async def test_shadow_does_not_guess_groups_and_cold_directory_falls_back(monkeypatch):
    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", False)
    model, _, _, data = setup()
    events = model._prefill_events
    del events._shadow_meta
    events._groups = {0: 4, 1: 4}
    model._engine.engine_core = NS(
        call_utility_async=AsyncMock(
            return_value=[
                dict(group_idx=0, kind="mla_attention", block_size=4),
                dict(group_idx=1, kind="unknown", block_size=4),
            ]
        )
    )
    model._xavier_config = dict(
        rank=1, world_size=3, block_tracker_uid="b", rank_address="r"
    )
    model._engine.vllm_config.kv_transfer_config = NS(kv_connector="XavierConnector")
    monkeypatch.setattr(
        shadow.xo,
        "actor_ref",
        AsyncMock(
            return_value=NS(get_snapshot_block_size_v1=AsyncMock(return_value=None))
        ),
    )
    row = {}
    await shadow._probe(model, data, "tenant", row)
    assert row["gpu_tokens"] == 0
    assert row["fallback"] == "snapshot_unready"
    assert "estimated_cached_tokens" not in row


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [None, (), (2,), (0,), (0, 1)])
async def test_active_verified_groups_and_eviction(monkeypatch, selected):
    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", True)
    model, prompt, msgs, data = setup()
    model._prefill_events._shadow_meta = {0: 4, 1: 4}
    model._xavier_config = dict(
        rank=1, rank_address="r", world_size=3, block_tracker_uid="b"
    )
    model._engine.vllm_config.kv_transfer_config = NS(kv_connector="XavierConnector")
    rpc = AsyncMock(
        return_value=NS(get_admission_groups_v1=AsyncMock(return_value=selected))
    )
    monkeypatch.setattr(shadow.xo, "actor_ref", rpc)
    handle = shadow.store(model, data, msgs, {"cache_salt": "tenant"})
    row = await shadow.observe(
        model, [1, 2], prompt, "tenant", NS(), None, handle, "id"
    )
    total, hit, refresh = shadow.admit(model, row, 2, NS(), "tenant")
    assert "_refresh_data" not in row
    if selected not in [(0,), (0, 1)]:
        assert row["fallback"] == "groups_unready" and (total, hit, refresh) == (
            2,
            0,
            None,
        )
        return
    assert total == 13 and hit == (12 if selected == (0,) else 0)
    assert await refresh() == hit
    model._prefill_events.mm_blocks.reset()
    assert await refresh() == 0
    model._prefill_events.mm_blocks.observe(3, [stored()])
    model._scheduler_generation += 1
    assert await refresh() == 0
    assert rpc.await_count == 1


@pytest.mark.parametrize("mode", ["off", "multi", "snapshot_only", "timeout"])
def test_admission_requires_local_evidence(monkeypatch, mode):
    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", mode != "off")
    model, _, _, data = setup()
    row = dict(input_tokens=13, gpu_tokens=0, snapshot_tokens=12, _refresh_data=data)
    if mode != "snapshot_only":
        row["verified_groups"] = [0]
    if mode == "timeout":
        row["fallback"] = "timeout"
    assert shadow.admit(model, row, 2, NS(n=2 if mode == "multi" else 1), "tenant") == (
        2,
        0,
        None,
    )
    assert "_refresh_data" not in row


@pytest.mark.asyncio
async def test_warm_image_bypasses_and_cold_waiter_rechecks(monkeypatch):
    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", True)
    model, _, _, data = setup()
    data["generation"] = model._scheduler_generation
    gate = PrefillAdmission(PrefillPolicy(max_long=1, long_tokens=8))

    async def hold():
        yield NS(outputs=[], finished=False)

    busy = gate.submit("busy", 13, hold)
    await anext(busy)

    def submit(name, hit):
        row = dict(
            _refresh_data=data, verified_groups=[0], input_tokens=13, gpu_tokens=hit
        )
        total, resident, refresh = shadow.admit(model, row, 13, NS(), "tenant")
        return gate.submit(
            name,
            total,
            hold,
            resident,
            resident_probe=refresh,
            allow_fast=False,
            shadow=row,
        )

    warm = submit("warm", 12)
    await asyncio.wait_for(anext(warm), 1)
    assert gate.active == 1 and gate.short_pending == 1
    await warm.aclose()
    cold = submit("cold", 0)
    task = asyncio.create_task(anext(cold))
    await asyncio.sleep(0)
    assert not task.done() and gate.waiting["cold"].cost == 13
    await asyncio.wait_for(task, 1)
    assert gate.active == 1 and gate.short_pending == 1
    await cold.aclose()
    await busy.aclose()
    assert gate.active == gate.short_pending == gate.pending == 0


@pytest.mark.asyncio
async def test_full_batch_can_keep_one_handle_per_sequence():
    model, _, msgs, data = setup()
    data["ids"] = array("I", [7]) * 53000
    keys = [shadow.store(model, data.copy(), msgs, {}) for _ in range(128)]
    assert None not in keys and len(set(keys)) == 128
    assert shadow.store(model, data.copy(), msgs, {}) is None
    assert sum(d["size"] for d in model._mm_shadow_pending.values()) <= 32 << 20


@pytest.mark.asyncio
async def test_expired_handle_rejected_even_before_delayed_timer():
    model, prompt, msgs, data = setup()
    key = shadow.store(model, data, msgs, {"cache_salt": "tenant"})
    data["created"] -= shadow._TTL + 1
    row = await shadow.observe(model, [1, 2], prompt, "tenant", NS(), None, key, "r")
    assert row["fallback"] == "expired"
    assert not model._mm_shadow_pending


def _stream(gate, name, key, generate, probe, hit=0, **fields):
    row = dict(
        input_tokens=13, gpu_tokens=hit, _prefix=key, metadata_bytes=64, **fields
    )
    return (
        shadow.submit(
            gate,
            name,
            13,
            generate,
            hit,
            shadow=row,
            resident_probe=probe,
            allow_fast=False,
        ),
        row,
    )


async def _hold():
    yield NS(outputs=[], finished=False)
    yield NS(outputs=[], finished=True, prompt_token_ids=[7] * 13, num_cached_tokens=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end", ["output", "close", "failure", "abort", "timeout", "cancel"]
)
async def test_prefix_wait_lifecycle(end):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8, queue_capacity=1, timeout_ms=30 if end == "timeout" else 2000
        )
    )

    async def leader_generate():
        yield NS(outputs=[], finished=False)
        if end == "failure":
            raise RuntimeError("failed leader")
        yield NS(
            outputs=[NS(token_ids=[1])],
            finished=False,
            prompt_token_ids=[7] * 13,
            num_cached_tokens=0,
        )

    probe = AsyncMock(return_value=12 if end == "output" else 0)
    lead, _ = _stream(gate, "l", "match", leader_generate, probe)
    await anext(lead)
    follower, row = _stream(gate, "f", "match", _hold, probe)
    task = asyncio.create_task(anext(follower))
    await asyncio.sleep(0)
    state = gate._mm_admission
    assert not task.done() and "f" in state.followers and not gate.waiting
    assert gate.active == 1 and gate.pending == 13
    if end in ("abort", "cancel"):
        if end == "abort":
            assert gate.abort("f")
        else:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif end == "timeout":
        with pytest.raises(shadow.RequestQueueFullError, match="timed out"):
            await task
    else:
        if end == "output":
            await anext(lead)
        elif end == "close":
            await lead.aclose()
        else:
            with pytest.raises(RuntimeError):
                await anext(lead)
        await asyncio.wait_for(task, 1)
        probe.assert_awaited_once()
        assert row["charged_tokens"] == (1 if end == "output" else 13)
        assert row["prefix_wait_ms"] >= 0 and "_prefix" not in row
    await lead.aclose()
    await follower.aclose()
    assert not state.leaders and not state.followers and not state.cold
    assert (
        state.follower_bytes
        == state.warm
        == gate.active
        == gate.short_pending
        == gate.pending
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 8])
async def test_many_followers_generate_independent_outputs(limit):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            queue_capacity=1,
            mm_hot_inflight_tokens=limit,
            mm_replay_tokens=3 if limit else None,
        )
    )
    start = asyncio.Event()
    calls = []

    async def run(i):
        async def gen():
            calls.append(i)
            await start.wait()
            if limit and i:
                assert 0 < gate._mm_admission.work.used <= limit
                await asyncio.sleep(0)
            yield NS(
                outputs=[],
                finished=True,
                prompt_token_ids=[7] * 13,
                num_cached_tokens=12 if i else 0,
                answer=i,
            )

        stream, row = _stream(gate, str(i), "same", gen, AsyncMock(return_value=12))
        outputs = [x.answer async for x in stream]
        assert row["charged_tokens"] == (1 if i else 13)
        return outputs

    tasks = [asyncio.create_task(run(i)) for i in range(100)]
    await asyncio.sleep(0)
    assert calls == [0] and len(gate._mm_admission.followers) == 99
    start.set()
    assert await asyncio.gather(*tasks) == [[i] for i in range(100)]
    assert not gate._mm_admission.followers and gate.pending == 0
    assert not gate._mm_admission.work.waiters and not gate._mm_admission.work.used


@pytest.mark.asyncio
async def test_prefix_wait_limits_and_distinct_keys(monkeypatch):
    gate = PrefillAdmission(PrefillPolicy(long_tokens=8))
    lead, _ = _stream(gate, "l", "tenant A", _hold, AsyncMock())
    await anext(lead)
    other, _ = _stream(gate, "o", "tenant B", _hold, AsyncMock())
    await asyncio.wait_for(anext(other), 1)
    assert gate.active == 2
    monkeypatch.setattr(shadow, "_MAX_BYTES", 63)
    follower, _ = _stream(gate, "f", "tenant A", _hold, AsyncMock())
    with pytest.raises(shadow.RequestQueueFullError):
        await anext(follower)
    await lead.aclose()
    await other.aclose()


def test_wait_key_includes_media_and_scope_but_tolerates_different_tails(monkeypatch):
    from array import array

    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", True)
    model, _, _, data = setup()

    def key(salt="one", images=data["images"], head=7, tail=7):
        data.update(
            generation=model._scheduler_generation,
            images=images,
            ids=array("I", [head] * 18432 + [tail] * 40),
        )
        row = dict(
            input_tokens=len(data["ids"]),
            gpu_tokens=0,
            _refresh_data=data,
            verified_groups=[0],
        )
        shadow.admit(model, row, 2, NS(), salt)
        return row["_prefix"]

    assert key() == key(tail=1)
    assert key() != key("two")
    assert key() != key(head=3)
    assert key() != key(images=((2, 5, "x"),))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["available", "kv", "backlog", "stale", "max_long", "latency", "text", "native"],
)
async def test_cold_reservation_is_bounded(case):
    from ..llm.vllm.prefill import EnginePressure

    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            max_long=1 if case == "max_long" else None,
            short_ttft_target_ms=30 if case == "latency" else None,
        ),
        pressure=lambda: EnginePressure(
            kv_tokens=1000,
            kv_usage=0.95 if case == "kv" else 0,
            peak_kv_usage=None if case == "stale" else 0.1,
            waiting=int(case == "backlog"),
            max_sequences=2 if case == "native" else 128,
        ),
    )
    warm, _ = _stream(gate, "w", "hot", _hold, AsyncMock(), hit=12)
    if case == "text":
        warm = gate.submit("text", 1, _hold)
    await anext(warm)
    a, _ = _stream(gate, "a", "one", _hold, AsyncMock())
    b, row = _stream(gate, "b", "two", _hold, AsyncMock())
    await anext(a)
    task = asyncio.create_task(anext(b))
    await asyncio.sleep(0)
    assert task.done() == (case == "available")
    if case == "available":
        await task
        assert row["cold_reservation"] and gate.active == 2
        third, extra = _stream(gate, "c", "three", _hold, AsyncMock(return_value=0))
        queued = asyncio.create_task(anext(third))
        await asyncio.sleep(0)
        assert not queued.done()
        gate.waiting["c"].since -= 1.5
        gate._wake()
        await asyncio.wait_for(queued, 1)
        assert extra["cold_reservation"] and gate.active == 3
        await third.aclose()
    else:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await a.aclose()
    await b.aclose()
    await warm.aclose()
    assert gate.pending == gate.active == gate.short_pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["hit", "evicted", "limit", "abort", "fresh", "running"]
)
async def test_warm_burst_yields_once_and_revalidates(outcome):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8, max_long=1, timeout_ms=400 if outcome == "limit" else 2000
        )
    )
    cold, _ = _stream(gate, "cold", "cold", _hold, AsyncMock())
    await anext(cold)
    if outcome != "running":
        waiting, _ = _stream(gate, "waiting", "other", _hold, AsyncMock(return_value=0))
        queued = asyncio.create_task(anext(waiting))
        await asyncio.sleep(0)
        if outcome != "fresh":
            gate.waiting["waiting"].since -= 0.3
    active = []
    for i in range(8):
        w, _ = _stream(gate, str(i), "hot", _hold, AsyncMock(), hit=12)
        await anext(w)
        active.append(w)
    probe = AsyncMock(return_value=0 if outcome == "evicted" else 12)
    tail, row = _stream(gate, "tail", "hot", _hold, probe, hit=12)
    task = asyncio.create_task(anext(tail))
    await asyncio.sleep(0)
    if outcome in ("fresh", "running"):
        await asyncio.wait_for(task, 1)
        probe.assert_not_awaited()
        assert "yield_ms" not in row
    elif outcome == "abort":
        assert gate.abort("tail")
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert not task.done()
        if outcome != "limit":
            await cold.aclose()
            await queued
            await waiting.aclose()
        await asyncio.wait_for(task, 1)
        probe.assert_awaited_once()
        assert row["yield_ms"] >= 0 and row["charged_tokens"] == (
            13 if outcome == "evicted" else 1
        )
    await tail.aclose()
    if outcome in ("limit", "abort", "fresh"):
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        await waiting.aclose()
    await cold.aclose()
    for w in active:
        await w.aclose()
    assert not gate._mm_admission.followers and not gate._mm_admission.leaders
    assert gate.pending == gate.short_pending == gate.active == 0


def test_large_cold_heads_get_at_most_two_reserved_slots():
    from ..llm.vllm.prefill import EnginePressure

    gate = PrefillAdmission(
        PrefillPolicy(),
        pressure=lambda: EnginePressure(
            kv_tokens=2000000, peak_kv_usage=0.1, max_sequences=128
        ),
    )
    state = shadow._Admission()
    state.warm = gate.short_pending = 1
    state.cold["head"] = (53113, {})
    gate.active, gate.active_tokens = 1, 53113
    assert state.reserve(gate, "head", 53113)
    assert not state.reserve(gate, "head", 100000)
    gate.active, gate.active_tokens = 2, 106226
    assert not state.reserve(gate, "head", 20000)


@pytest.mark.asyncio
async def test_batch_recheck_only_joins_before_read_and_separates_tails():
    state = shadow._Admission()
    release = asyncio.Event()
    reading = asyncio.Event()

    async def delayed():
        reading.set()
        await release.wait()
        return 12

    first = asyncio.create_task(state.recheck("scope", dict(_expected=b"a"), delayed))
    row = dict(_expected=b"a")
    second = asyncio.create_task(state.recheck("scope", row, AsyncMock(return_value=0)))
    other = asyncio.create_task(
        state.recheck("scope", dict(_expected=b"b"), AsyncMock(return_value=4))
    )
    await reading.wait()
    assert await other == 4 and row["joined_probe"]
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert (
        await state.recheck("scope", dict(_expected=b"a"), AsyncMock(return_value=8))
        == 8
    )
    release.set()
    assert await second == 12 and not state.probes


@pytest.mark.asyncio
async def test_yield_requires_ungranted_cold_leader_at_threshold():
    gate = PrefillAdmission(PrefillPolicy(long_tokens=8))
    state = shadow._Admission()
    ready = asyncio.get_running_loop().create_future()
    item = NS(since=10, cost=8, ready=ready)
    gate.waiting["request"] = item
    # An unrelated queued text request cannot hold back a cache hit.
    assert not state.cold_backlog(gate, 12)
    state.cold["request"] = (13, {})
    assert not state.cold_backlog(gate, 11.49)
    assert state.cold_backlog(gate, 11.5)
    item.cost = 7
    assert not state.cold_backlog(gate, 12)
    item.cost = 8
    ready.set_result(0)
    assert not state.cold_backlog(gate, 12)


async def _timed_out(monkeypatch, model, prompt, msgs, data, *, verified=True):
    async def timeout(model, data, salt, row):
        if verified:
            # A partial initial result must never count as a fresh hit.
            row.update(verified_groups=[0], gpu_tokens=12)
        raise asyncio.TimeoutError

    monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", True)
    monkeypatch.setattr(shadow, "_probe", timeout)
    key = shadow.store(model, data, msgs, {"cache_salt": "tenant"})
    row = await shadow.observe(model, [1, 2], prompt, "tenant", NS(), None, key, "r")
    assert row["probe_timeout"] and row["fallback"] == "timeout"
    return row


def _retry_stream(model, gate, row, name="r"):
    total, hit, probe = shadow.admit(model, row, 10, NS(), "tenant")
    assert (total, hit) == (13, 0)
    return shadow.submit(
        gate, name, total, _hold, hit, shadow=row, resident_probe=probe
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["hot", "evicted", "new_engine", "stop", "replaced", "error", "groups"]
)
async def test_timeout_revalidates_before_long_queue(case, monkeypatch):
    model, prompt, msgs, data = setup()
    gate = PrefillAdmission(PrefillPolicy(long_tokens=8, max_long=1))
    row = await _timed_out(monkeypatch, model, prompt, msgs, data)
    stream = _retry_stream(model, gate, row)
    events = model._prefill_events
    match = events.mm_blocks.match

    def lookup(*args):
        if case == "error":
            raise RuntimeError
        hit = match(*args)
        if case == "new_engine":
            model._scheduler_generation += 1
        if case == "stop":
            events._stop.set()
        if case == "replaced":
            events.mm_blocks = ImageBlocks()
        if case == "groups":
            events._shadow_meta.clear()
        return hit

    monkeypatch.setattr(events.mm_blocks, "match", lookup)
    if case == "evicted":
        events.mm_blocks.reset()
    if case == "hot":
        busy = gate.submit("busy", 13, _hold)
        await anext(busy)
    await asyncio.wait_for(anext(stream), 1)
    assert row["charged_tokens"] == (1 if case == "hot" else 13)
    assert row["retry_ms"] >= 0
    if case == "hot":
        assert gate.short_pending == gate.active == 1
        await busy.aclose()
    if case in ("hot", "evicted"):
        assert row["retry_tokens"] == (12 if case == "hot" else 0)
        assert "fallback" not in row
    else:
        assert row["fallback"] == "timeout" and "retry_tokens" not in row
    await stream.aclose()
    assert not gate.waiting and not gate._mm_admission.followers
    assert gate._mm_admission.follower_bytes == gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["unverified", "salt", "multi", "generation", "disabled"]
)
async def test_timeout_does_not_extend_trust(case, monkeypatch):
    model, prompt, msgs, data = setup()
    row = await _timed_out(
        monkeypatch, model, prompt, msgs, data, verified=case != "unverified"
    )
    if case == "generation":
        model._scheduler_generation += 1
    if case == "disabled":
        monkeypatch.setattr(shadow.diagnostics, "MM_ADMISSION", False)
    assert shadow.admit(
        model,
        row,
        10,
        NS(n=2 if case == "multi" else 1),
        "other" if case == "salt" else "tenant",
    ) == (10, 0, None)
    assert not row.get("active")
    assert not any(k in row for k in ("_retry", "_retry_events", "_refresh_data"))


@pytest.mark.asyncio
async def test_timeout_batch_coalesces_identical_inputs(monkeypatch):
    model, prompt, msgs, data = setup()
    gate = PrefillAdmission(PrefillPolicy(long_tokens=8))
    streams, rows = [], []
    calls = []
    match = model._prefill_events.mm_blocks.match

    def counted(*args):
        calls.append(1)
        return match(*args)

    monkeypatch.setattr(model._prefill_events.mm_blocks, "match", counted)
    for i in range(8):
        row = await _timed_out(monkeypatch, model, prompt, msgs, data.copy())
        streams.append(_retry_stream(model, gate, row, str(i)))
        rows.append(row)
    await asyncio.gather(*(anext(s) for s in streams))
    assert calls == [1]
    assert all(r["charged_tokens"] == 1 for r in rows)
    assert sum(bool(r.get("joined_probe")) for r in rows) == 7
    for s in streams:
        await s.aclose()
    assert gate.pending == 0 and not gate._mm_admission.probes


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["abort", "deadline", "cancel"])
async def test_timeout_retry_cleanup(case, monkeypatch):
    from ...core.exceptions import RequestQueueFullError

    model, prompt, msgs, data = setup()
    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, timeout_ms=30 if case == "deadline" else 2000)
    )
    row = await _timed_out(monkeypatch, model, prompt, msgs, data)
    stream = _retry_stream(model, gate, row)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked(*args):
        entered.set()
        await release.wait()
        return 12

    monkeypatch.setattr(shadow.asyncio, "to_thread", blocked)
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(entered.wait(), 1)
    if case == "abort":
        assert gate.abort("r")
    elif case == "cancel":
        task.cancel()
    try:
        with pytest.raises(
            RequestQueueFullError if case == "deadline" else asyncio.CancelledError
        ):
            await task
    finally:
        release.set()
        await stream.aclose()
    assert not gate._mm_admission.followers
    assert gate._mm_admission.follower_bytes == gate.pending == 0
    assert "charged_tokens" not in row


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["timeout", "capacity", "success"])
async def test_retry_is_bounded_and_observable(monkeypatch, case):
    model, prompt, msgs, data = setup()
    row = await _timed_out(monkeypatch, model, prompt, msgs, data)
    gate = PrefillAdmission(PrefillPolicy(long_tokens=8))
    stream = _retry_stream(model, gate, row)
    records = []
    monkeypatch.setattr(
        shadow.diagnostics, "record", lambda stage, **kw: records.append(kw)
    )
    if case == "capacity":
        monkeypatch.setattr(shadow, "_MAX_HANDLES", 0)
    called = 0
    original = shadow.asyncio.to_thread

    async def slow(*args):
        nonlocal called
        called += 1
        if case == "timeout":
            await asyncio.sleep(1)
        return await original(*args)

    monkeypatch.setattr(shadow.asyncio, "to_thread", slow)
    await asyncio.wait_for(anext(stream), 0.8)
    assert called == (0 if case == "capacity" else 1)
    assert row["charged_tokens"] == (1 if case == "success" else 13)
    await stream.aclose()
    shadow.finish(row, [7] * 13, 12)
    assert records[0]["probe_timeout"]
    assert not any(k.startswith("_") for k in records[0])
    if case == "success":
        assert records[0]["estimated_cached_tokens"] == 12
    else:
        assert records[0]["fallback"] == "timeout"
        assert "estimated_cached_tokens" not in records[0]


def test_work_policy_and_fifo():
    for key in (
        "mm_inflight_tokens",
        "mm_hot_inflight_tokens",
        "mm_replay_tokens",
        "mm_hot_wait_ms",
        "mm_hot_overflow_tokens",
        "mm_chunk_progress",
        "mm_progress_yield",
    ):
        assert getattr(PrefillPolicy(), key) is None
        assert getattr(PrefillPolicy.parse({key: 1}), key) == 1
        for bad in [False, 0, -1, 1.5]:
            with pytest.raises(ValueError):
                PrefillPolicy.parse({key: bad})
    for key in ("mm_chunk_progress", "mm_progress_yield"):
        with pytest.raises(ValueError):
            PrefillPolicy.parse({key: 2})
    work = shadow._HotWork()
    first = work.claim(3, 5)
    second = work.claim(4, 5)
    third = work.claim(1, 5)
    assert first.is_set() and not second.is_set() and not third.is_set()
    work.release(second, 4, 5)
    assert third.is_set() and work.used == 4
    huge = work.claim(10, 5)
    work.release(first, 3, 5)
    assert not huge.is_set()
    work.release(third, 1, 5)
    assert huge.is_set() and work.used == 10
    work.release(huge, 10, 5)
    assert not work.waiters and work.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("hit", [12, 10, 0])
async def test_work_releases_on_first_token_and_rechecks(hit):
    policy = PrefillPolicy.parse(
        dict(long_tokens=8, mm_hot_inflight_tokens=4, mm_replay_tokens=3)
    )
    gate = PrefillAdmission(policy)

    async def stream():
        yield NS(outputs=[], finished=False)
        yield NS(
            outputs=[NS(token_ids=[4])],
            finished=False,
            prompt_token_ids=[7] * 13,
            num_cached_tokens=12,
        )

    first, row = _stream(gate, "a", "a", stream, AsyncMock(), hit=12)
    await anext(first)
    assert row["hot_work_tokens"] == 4 and row["charged_tokens"] == 1
    assert gate.pending == 1
    probe = AsyncMock(return_value=hit)
    second, next_row = _stream(gate, "b", "b", _hold, probe, hit=12)
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    state = gate._mm_admission
    assert state.work.used == 4 and not task.done()
    await anext(first)
    await asyncio.wait_for(task, 1)
    probe.assert_awaited_once()
    assert next_row["work_wait_ms"] >= 0
    assert next_row["charged_tokens"] == 13 - hit
    assert state.work.used == (13 - hit + 3 if hit else 0)
    assert gate.active == int(hit == 0)
    await second.aclose()
    await first.aclose()
    assert state.work.used == gate.pending == 0 and not state.work.waiters


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["abort", "cancel", "timeout", "probe_error", "limit", "grant_cancel"]
)
async def test_work_cancel_and_failure(case, monkeypatch):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            mm_hot_inflight_tokens=1,
            timeout_ms=30 if case == "timeout" else 5000,
        )
    )
    first, _ = _stream(gate, "a", "a", _hold, AsyncMock(), hit=12)
    await anext(first)
    state = gate._mm_admission
    if case == "limit":
        monkeypatch.setattr(shadow, "_MAX_BYTES", 1)
    probe = AsyncMock(side_effect=RuntimeError("probe_error"))
    second, _ = _stream(gate, "b", "b", _hold, probe, hit=12)
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    if case in ("probe_error", "grant_cancel"):
        await first.aclose()
    if case == "abort":
        assert gate.abort("b")
    if case in ("cancel", "grant_cancel"):
        task.cancel()
    expected = {
        "timeout": shadow.RequestQueueFullError,
        "limit": shadow.RequestQueueFullError,
        "probe_error": RuntimeError,
    }.get(case, asyncio.CancelledError)
    with pytest.raises(expected):
        await asyncio.wait_for(task, 1)
    await first.aclose()
    assert not state.work.waiters and not state.followers
    assert state.work.used == state.follower_bytes == gate.pending == 0
    again, _ = _stream(gate, "b", "b", _hold, AsyncMock(), hit=12)
    await anext(again)
    await again.aclose()
    assert not state.work.used


@pytest.mark.asyncio
async def test_total_work_limits_additional_cold_and_allows_aging():
    from ..llm.vllm.prefill import EnginePressure

    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, mm_inflight_tokens=26, mm_replay_tokens=128),
        pressure=lambda: EnginePressure(
            kv_tokens=1000, peak_kv_usage=0.1, max_sequences=128
        ),
    )
    warm, row = _stream(gate, "warm", "warm", _hold, AsyncMock(), hit=12)
    await anext(warm)
    assert row["hot_work_tokens"] == 13
    first, _ = _stream(gate, "first", "one", _hold, AsyncMock())
    await anext(first)
    second, cold = _stream(gate, "second", "two", _hold, AsyncMock(return_value=0))
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    assert not task.done() and gate.active == 1 and cold["work_deferred"]
    assert not gate._fits(13, None, "second")
    assert gate._fits(13, None, "text")
    gate.waiting["second"].since -= 2
    gate._wake()
    await asyncio.wait_for(task, 1)
    assert gate.active == 2
    await second.aclose()
    await first.aclose()
    await warm.aclose()
    assert gate.active == gate._mm_admission.work.used == 0


@pytest.mark.asyncio
async def test_queued_cold_repriced_hot_reenters_budget():
    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, mm_hot_inflight_tokens=1, max_long=1)
    )
    warm, _ = _stream(gate, "hot", "hot", _hold, AsyncMock(), hit=12)
    cold, _ = _stream(gate, "cold", "cold", _hold, AsyncMock())
    await anext(warm)
    await anext(cold)
    probe = AsyncMock(return_value=12)
    tail, row = _stream(gate, "tail", "other", _hold, probe)
    task = asyncio.create_task(anext(tail))

    async def repriced():
        while not row.get("work_repriced") and not task.done():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(repriced(), 1)
    assert not task.done() and gate.short_pending == 1
    assert gate._mm_admission.work.used == 1 and not gate.waiting
    await warm.aclose()
    await asyncio.wait_for(task, 1)
    assert probe.await_count >= 2
    assert row["hot_work_tokens"] == row["charged_tokens"] == 1
    await tail.aclose()
    await cold.aclose()
    assert gate.pending == gate._mm_admission.work.used == 0


@pytest.mark.asyncio
async def test_work_credit_returns_before_cold_timer():
    from ..llm.vllm.prefill import EnginePressure

    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, mm_inflight_tokens=26),
        pressure=lambda: EnginePressure(
            kv_tokens=1000, peak_kv_usage=0.1, max_sequences=128
        ),
    )

    async def stream():
        yield NS(outputs=[], finished=False)
        yield NS(
            outputs=[NS(token_ids=[1])],
            finished=False,
            prompt_token_ids=[7] * 13,
            num_cached_tokens=12,
        )

    warm, _ = _stream(gate, "w", "warm", stream, AsyncMock(), hit=12)
    cold, _ = _stream(gate, "c", "first", _hold, AsyncMock())
    await anext(cold)
    await anext(warm)
    other, _ = _stream(gate, "d", "second", _hold, AsyncMock(return_value=0))
    task = asyncio.create_task(anext(other))
    await asyncio.sleep(0)
    assert not gate.waiting["d"].ready.done()
    await anext(warm)
    assert gate.waiting["d"].ready.done()
    await task
    await other.aclose()
    await warm.aclose()
    await cold.aclose()
    assert gate.pending == gate.active == gate._mm_admission.work.used == 0


@pytest.mark.asyncio
async def test_work_recheck_lost_generation():
    gate = PrefillAdmission(PrefillPolicy(long_tokens=8, mm_hot_inflight_tokens=1))
    first, _ = _stream(gate, "first", "first", _hold, AsyncMock(), hit=12)
    await anext(first)
    probe = AsyncMock(return_value=12)
    probe.work_index = (1, ((0, 4),), lambda: False)
    second, row = _stream(gate, "second", "next", _hold, probe, hit=12, _expected=b"a")
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    await first.aclose()
    await asyncio.wait_for(task, 1)
    assert row["charged_tokens"] == 13 and not gate._mm_admission.work.used
    await second.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed", [0.99, 1.01])
async def test_hot_yield_and_work_share_one_deadline(monkeypatch, elapsed):
    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, mm_hot_inflight_tokens=8, mm_hot_wait_ms=1000)
    )
    active = []
    for i in range(8):
        stream, _ = _stream(gate, str(i), "warm", _hold, AsyncMock(), hit=12)
        await anext(stream)
        active.append(stream)
    state = gate._mm_admission
    leader = state.leaders["cold"] = asyncio.Event()
    monkeypatch.setattr(state, "cold_backlog", lambda gate, now: True)
    # Advance only the admission clock. Neither the global asyncio clock nor
    # the original hard deadline should change when the cold leader completes.
    clock = shadow.time
    now = clock.monotonic()
    monkeypatch.setattr(
        shadow, "time", NS(monotonic=lambda: now, perf_counter=lambda: now)
    )
    probe = AsyncMock(return_value=12)
    tail, row = _stream(gate, "tail", "warm", _hold, probe, hit=12)
    task = asyncio.create_task(anext(tail))
    await asyncio.sleep(0)
    await asyncio.sleep(0)  # Let the recheck task begin its courtesy wait.
    assert "tail" in state.followers and not state.work.waiters
    now += elapsed
    del state.leaders["cold"]
    leader.set()
    await asyncio.wait_for(task, 0.5)
    assert row["yield_ms"] == row["hot_wait_ms"] == elapsed * 1000
    assert row["hot_wait_expired"]
    assert probe.await_count and row["charged_tokens"] == 1
    assert state.work.used == 9 and not state.work.waiters
    await tail.aclose()
    for stream in active:
        await stream.aclose()
    assert not state.followers and state.work.used == gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["hot", "evicted", "hard_timeout", "cancel"])
async def test_hot_wait_cap_rechecks_before_admitting(case):
    hard = case == "hard_timeout"
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            mm_hot_inflight_tokens=1,
            mm_hot_wait_ms=500 if hard or case == "cancel" else 10,
            timeout_ms=20 if hard else 3000,
        )
    )
    first, _ = _stream(gate, "first", "one", _hold, AsyncMock(), hit=12)
    await anext(first)
    state = gate._mm_admission
    hit = 0 if case == "evicted" else 12
    probe = AsyncMock(return_value=hit)
    tail, row = _stream(gate, "tail", "two", _hold, probe, hit=12)
    task = asyncio.create_task(anext(tail))
    await asyncio.sleep(0)
    assert state.work.waiters
    if hard or case == "cancel":
        if not hard:
            assert gate.abort("tail")
        with pytest.raises(
            shadow.RequestQueueFullError if hard else asyncio.CancelledError
        ):
            await asyncio.wait_for(task, 1)
        probe.assert_not_awaited()
    else:
        await asyncio.wait_for(task, 1)
        probe.assert_awaited_once()
        assert row["charged_tokens"] == 13 - hit
        assert gate.active == int(not hit)
        if hit:
            assert row["hot_wait_expired"] and state.work.used == 2
        else:
            assert state.work.used == 1
    await tail.aclose()
    assert state.work.used == 1 and not state.work.waiters and not state.followers
    await first.aclose()
    assert state.work.used == state.follower_bytes == gate.pending == 0


@pytest.mark.asyncio
async def test_abort_during_overdue_recheck_returns_credit():
    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, mm_hot_inflight_tokens=1, mm_hot_wait_ms=10)
    )
    first, _ = _stream(gate, "first", "one", _hold, AsyncMock(), hit=12)
    await anext(first)
    state = gate._mm_admission
    checking = asyncio.Event()

    async def probe():
        checking.set()
        await asyncio.Event().wait()

    tail, row = _stream(gate, "tail", "two", _hold, probe, hit=12)
    task = asyncio.create_task(anext(tail))
    await asyncio.wait_for(checking.wait(), 1)
    assert row["hot_wait_expired"] and state.work.used == 2
    assert gate.abort("tail")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "charged_tokens" not in row and state.work.used == 1
    assert not state.followers and not state.work.waiters
    await first.aclose()
    assert gate.pending == state.work.used == state.follower_bytes == 0


def _watch_chunks(gate):
    callbacks = {}

    def watch(name, callback):
        assert name not in callbacks
        callbacks[name] = callback
        return lambda: callbacks.pop(name)

    gate._mm_progress = NS(watch=watch)
    return callbacks


@pytest.mark.asyncio
@pytest.mark.parametrize("enable", [None, 1])
async def test_chunk_feedback_disabled_or_unavailable(enable):
    gate = PrefillAdmission(
        PrefillPolicy(long_tokens=8, mm_inflight_tokens=4, mm_chunk_progress=enable)
    )
    calls = []

    def fail(name, callback):
        calls.append(name)
        raise OSError("feedback unavailable")

    gate._mm_progress = NS(watch=fail)
    stream, row = _stream(gate, "one", "one", _hold, AsyncMock(), hit=12)
    await anext(stream)
    assert calls == (["one"] if enable else [])
    assert gate._mm_admission.work.used == 1 and "work_chunks" not in row
    await anext(stream)
    assert gate._mm_admission.work.used == gate.pending == 0
    await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("hit", [0, 12])
@pytest.mark.parametrize("done", [0, 2])
async def test_cancel_prefill_before_or_after_chunk(hit, done):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            mm_inflight_tokens=20,
            mm_chunk_progress=1,
            mm_replay_tokens=3,
        )
    )
    callbacks = _watch_chunks(gate)
    started = asyncio.Event()

    async def generate():
        started.set()
        await asyncio.Event().wait()
        yield NS(finished=True)

    stream, row = _stream(gate, "r", "prefix", generate, AsyncMock(), hit=hit)
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(started.wait(), 1)
    state = gate._mm_admission
    report = callbacks["r"]
    for invalid in [(True, 0), (2, -1), (2, 12), (14, 0)]:
        report(*invalid)
    assert "work_chunks" not in row
    if done:
        # Missing reports must not be inferred from a zero remainder.
        report(done, 0)
        assert row["work_chunks"] == 1 and row["work_released_tokens"] == done
    assert state.work.used == (4 - done if hit else 0)
    assert state.cold_completed == (0 if hit else done)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    report(4, 0)
    assert not callbacks and not state.leaders
    assert state.work.used == state.cold_completed == state.warm == 0
    assert gate.pending == gate.active_tokens == gate.short_pending == 0


@pytest.mark.asyncio
async def test_hot_chunk_completion_wakes_fifo_and_ignores_late_reports():
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            mm_hot_inflight_tokens=6,
            mm_replay_tokens=3,
            mm_chunk_progress=1,
        )
    )
    callbacks = _watch_chunks(gate)
    first, row = _stream(gate, "first", "one", _hold, AsyncMock(), hit=12)
    await anext(first)
    work = gate._mm_admission.work
    report = callbacks["first"]
    second, _ = _stream(gate, "second", "two", _hold, AsyncMock(return_value=12), 12)
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    assert work.used == 4 and "second" not in callbacks
    # More work remains than the original estimate suggested. Keep it reserved.
    report(2, 3)
    report(2, 3)
    report(1, 4)
    assert work.used == 3 and not task.done()
    assert row["work_chunks"] == row["work_partial_tokens"] == 1
    report(3, 1)
    await asyncio.wait_for(task, 1)
    assert work.used == 5 and row["work_released_tokens"] == 3
    assert row["work_hot_woken"] == 1
    assert row["charged_tokens"] == 1
    report(4, 0)
    assert work.used == 4
    await anext(first)
    await first.aclose()
    assert work.used == 4 and "first" not in callbacks
    await second.aclose()
    again, _ = _stream(gate, "first", "new", _hold, AsyncMock(), hit=12)
    await anext(again)
    report(5, 0)
    assert work.used == 4
    callbacks["first"](1, 3)
    assert work.used == 3
    await again.aclose()
    assert not callbacks and work.used == gate.pending == 0


@pytest.mark.asyncio
async def test_cold_chunks_only_relieve_combined_work_limit():
    from ..llm.vllm.prefill import EnginePressure

    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8, mm_inflight_tokens=20, max_long=2, mm_chunk_progress=1
        ),
        pressure=lambda: EnginePressure(
            kv_tokens=1000, peak_kv_usage=0.1, max_sequences=128
        ),
    )
    callbacks = _watch_chunks(gate)
    warm, _ = _stream(gate, "warm", "warm", _hold, AsyncMock(), hit=12)
    first, row = _stream(gate, "first", "one", _hold, AsyncMock())
    await anext(warm)
    await anext(first)
    second, _ = _stream(gate, "second", "two", _hold, AsyncMock(return_value=0))
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    state = gate._mm_admission
    report = callbacks["first"]
    report(6, 7)
    report(6, 7)
    assert state.cold_completed == 6 and not gate.waiting["second"].ready.done()
    report(7, 6)
    assert gate.waiting["second"].ready.done()
    await asyncio.wait_for(task, 1)
    assert gate.active == 2 and gate.active_tokens == 26
    assert row["charged_tokens"] == 13 and state.cold_completed == 7
    third, _ = _stream(gate, "third", "three", _hold, AsyncMock(return_value=0))
    task = asyncio.create_task(anext(third))
    await asyncio.sleep(0)
    assert not gate.waiting["third"].ready.done()
    # Releasing the native claim wakes the queue. Its chunk credit must no
    # longer be counted in that same turn or the third request slips through.
    await anext(first)
    report(13, 0)
    assert state.cold_completed == 0 and gate.active_tokens == 13
    assert row["work_long_woken"] == 1
    assert not gate.waiting["third"].ready.done()
    callbacks["second"](7, 6)
    await asyncio.wait_for(task, 1)
    await first.aclose()
    await second.aclose()
    await third.aclose()
    await warm.aclose()
    assert not callbacks and gate.active_tokens == gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_head", [False, True])
async def test_overdue_hot_fifo_waits_for_credit_or_abort(abort_head):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            mm_hot_inflight_tokens=2,
            mm_hot_overflow_tokens=1,
            mm_hot_wait_ms=5,
            mm_chunk_progress=1,
        )
    )
    callbacks = _watch_chunks(gate)
    active, _ = _stream(gate, "active", "a", _hold, AsyncMock(), hit=11)
    await anext(active)
    state = gate._mm_admission
    # Only the smaller tail fits the extra token. Expiry may not jump the FIFO.
    head, first = _stream(gate, "head", "h", _hold, AsyncMock(return_value=11), 11)
    tail, last = _stream(gate, "tail", "t", _hold, AsyncMock(return_value=12), 12)
    head_task = asyncio.create_task(anext(head))
    tail_task = asyncio.create_task(anext(tail))

    async def expired():
        while not (first.get("hot_wait_expired") and last.get("hot_wait_expired")):
            await asyncio.sleep(0.001)

    await asyncio.wait_for(expired(), 1)
    assert state.work.used == 2 and len(state.work.waiters) == 2
    assert not head_task.done() and not tail_task.done()
    if abort_head:
        assert gate.abort("head")
        with pytest.raises(asyncio.CancelledError):
            await head_task
    else:
        callbacks["active"](1, 1)
        await asyncio.wait_for(head_task, 1)
        assert state.work.used == 3 and not tail_task.done()
        callbacks["head"](1, 1)
    await asyncio.wait_for(tail_task, 1)
    assert last["hot_inflight_tokens"] == state.work.used == 3
    assert last["hot_overflow_wait_ms"] >= 0
    await head.aclose()
    await tail.aclose()
    await active.aclose()
    assert not state.followers and not state.work.waiters and not callbacks
    assert state.follower_bytes == state.work.used == gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_overdue_hot_reprice_still_obeys_capacity_and_timeout(timeout):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            mm_hot_inflight_tokens=2,
            mm_hot_overflow_tokens=1,
            mm_hot_wait_ms=5,
            timeout_ms=100 if timeout else 5000,
        )
    )
    active, _ = _stream(gate, "active", "a", _hold, AsyncMock(), hit=11)
    await anext(active)
    state = gate._mm_admission
    # The one-token estimate fits after expiry. The refreshed charge does not.
    probe = AsyncMock(return_value=11)
    tail, row = _stream(gate, "tail", "t", _hold, probe, hit=12)
    task = asyncio.create_task(anext(tail))

    async def repriced():
        while not (probe.await_count and state.work.waiters) and not task.done():
            await asyncio.sleep(0.001)

    if timeout:
        with pytest.raises(shadow.RequestQueueFullError):
            await asyncio.wait_for(task, 1)
        assert "charged_tokens" not in row and state.work.used == 2
    else:
        await asyncio.wait_for(repriced(), 1)
        assert not task.done() and state.work.used == 2
        await active.aclose()
        await asyncio.wait_for(task, 1)
        assert probe.await_count == 2
        assert row["charged_tokens"] == state.work.used == 2
    assert row["hot_wait_expired"] and not state.work.waiters and not state.followers
    await active.aclose()
    await tail.aclose()
    assert state.work.used == state.follower_bytes == gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,early", [(None, False), (1, False), (1, True)])
async def test_only_confirmed_recent_cold_work_shortens_yield(
    monkeypatch, enabled, early
):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            max_long=1,
            mm_hot_inflight_tokens=32,
            mm_chunk_progress=1,
            mm_progress_yield=enabled,
        )
    )
    callbacks = _watch_chunks(gate)
    cold, _ = _stream(gate, "cold", "cold", _hold, AsyncMock())
    await anext(cold)
    same_probe = AsyncMock(return_value=12)
    same, _ = _stream(gate, "same", "cold", _hold, same_probe)
    follower = asyncio.create_task(anext(same))
    queued, _ = _stream(gate, "queued", "other", _hold, AsyncMock(return_value=0))
    waiting = asyncio.create_task(anext(queued))
    await asyncio.sleep(0)
    gate.waiting["queued"].since -= 2
    active = []
    for i in range(8):
        hot, _ = _stream(gate, str(i), "warm", _hold, AsyncMock(), hit=12)
        await anext(hot)
        active.append(hot)
    now = shadow.time.monotonic()
    monkeypatch.setattr(
        shadow, "time", NS(monotonic=lambda: now, perf_counter=lambda: now)
    )
    probe = AsyncMock(return_value=12)
    tail, row = _stream(gate, "tail", "warm", _hold, probe, 12)
    task = asyncio.create_task(anext(tail))
    await asyncio.sleep(0)
    assert "tail" in gate._mm_admission.followers
    if not early:
        callbacks["0"](1, 0)
        callbacks["cold"](7, 7)  # Invalid report for a 13-token request.
        done, _ = await asyncio.wait({task, follower}, timeout=0.02)
        assert not done
    # Feedback can land between registering the waiter and starting its task.
    callbacks["cold"](6, 7)
    now += 0.01
    if enabled:
        await asyncio.wait_for(task, 0.5)
        probe.assert_awaited_once()
        assert "yield_ms" in row and row["yield_progress_wake"]
        assert not waiting.done()
        fresh, fresh_row = _stream(gate, "fresh", "warm", _hold, probe, 12)
        await asyncio.wait_for(anext(fresh), 0.5)
        assert "yield_ms" not in fresh_row and fresh_row["yield_progress_skip"]
        probe.assert_awaited_once()
        await fresh.aclose()
        await tail.aclose()
        # An old or duplicated report cannot cover a newer stalled interval.
        now += 2
        gate.waiting["queued"].since = now - 2  # Still below the aging guard.
        callbacks["cold"](6, 7)
        tail, row = _stream(gate, "late", "warm", _hold, probe, 12)
        task = asyncio.create_task(anext(tail))
    done, _ = await asyncio.wait({task, follower}, timeout=0.02)
    assert not done
    # A partial chunk wakes courtesy waiters only, never a same-prefix follower.
    same_probe.assert_not_awaited()
    await cold.aclose()
    await asyncio.wait_for(follower, 1)
    same_probe.assert_awaited_once()
    await same.aclose()
    await asyncio.wait_for(task, 0.5)
    assert "yield_ms" in row and "yield_progress_wake" not in row
    await asyncio.wait_for(waiting, 1)
    await queued.aclose()
    await tail.aclose()
    for hot in active:
        await hot.aclose()
    assert not callbacks and not gate._mm_admission.followers
    assert gate.pending == gate._mm_admission.work.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("expire", [False, True])
async def test_aged_cold_queue_keeps_original_yield_despite_progress(
    monkeypatch, expire
):
    gate = PrefillAdmission(
        PrefillPolicy(
            long_tokens=8,
            max_long=1,
            mm_hot_inflight_tokens=32,
            mm_hot_wait_ms=100 if expire else None,
            mm_chunk_progress=1,
            mm_progress_yield=1,
        )
    )
    callbacks = _watch_chunks(gate)
    cold, _ = _stream(gate, "cold", "cold", _hold, AsyncMock())
    await anext(cold)
    queued, _ = _stream(gate, "queued", "other", _hold, AsyncMock(return_value=0))
    waiting = asyncio.create_task(anext(queued))
    await asyncio.sleep(0)
    active = []
    for i in range(8):
        hot, _ = _stream(gate, str(i), "warm", _hold, AsyncMock(), hit=12)
        await anext(hot)
        active.append(hot)
    state = gate._mm_admission
    now = shadow.time.monotonic()
    monkeypatch.setattr(
        shadow, "time", NS(monotonic=lambda: now, perf_counter=lambda: now)
    )
    gate.waiting["queued"].since = now - 2 * state.yield_interval(gate)
    callbacks["cold"](3, 10)
    probe = AsyncMock(return_value=12)
    tail, row = _stream(gate, "tail", "warm", _hold, probe, hit=12)
    task = asyncio.create_task(anext(tail))
    await asyncio.sleep(0)
    assert row["yield_cold_aged"] and "yield_progress_skip" not in row
    assert "tail" in state.followers
    # The busy leader made progress again, but the aged cold request is still waiting.
    callbacks["cold"](6, 7)
    done, _ = await asyncio.wait({task, waiting}, timeout=0.02)
    assert not done and state.cold_completed == 6
    probe.assert_not_awaited()
    if expire:
        now += 0.101
    else:
        await anext(cold)
    await asyncio.wait_for(task, 0.5)
    probe.assert_awaited_once()
    assert "yield_ms" in row and "yield_progress_wake" not in row
    assert bool(row.get("hot_wait_expired")) is expire
    await cold.aclose()
    await asyncio.wait_for(waiting, 1)
    await queued.aclose()
    await tail.aclose()
    for hot in active:
        await hot.aclose()
    assert not callbacks and not state.leaders and not state.followers
    assert gate.pending == state.work.used == state.cold_completed == 0
