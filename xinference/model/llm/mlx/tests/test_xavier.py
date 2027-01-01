# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
import asyncio
import importlib
import json
import os
import platform
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import xoscar as xo

from ...xavier.backends.bytes.storage import (
    XavierBytesCacheActor,
    XavierReplicaCacheActor,
)
from ...xavier.contract import KVCacheContract
from ..xavier import MLXXavierCache, configure_xavier

metal = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Requires Apple Metal",
)


def _kv_tensors(entry):
    # Compare only live tokens, regardless of the backing buffer capacity.
    if hasattr(entry, "keys_and_values"):
        return entry.keys_and_values()
    return entry.state


def contract():
    return KVCacheContract(
        *["0" * 64] * 4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=64,
        logical_dtype="float16",
    )


@pytest.mark.asyncio
async def test_pd_history_configuration_fails_before_ready_without_write_retry():
    client = MLXXavierCache(
        contract(), dict(role="prefill", prefix_cache={"shared_prefix": True})
    )
    client._ensure_configured = AsyncMock()
    history = client._history
    history.initialize = AsyncMock(side_effect=ValueError("history contract mismatch"))
    with pytest.raises(ValueError, match="history contract mismatch"):
        await client.initialize()
    # A failed lookup/initialization cannot trigger another remote configuration
    # round trip while publishing optional history on the live P/D path.
    history._call = AsyncMock(
        side_effect=AssertionError("unconfigured history must not write")
    )
    await client._publish_history(list(range(129)), [b"", b""])
    history.initialize.assert_awaited_once()
    history._call.assert_not_called()


@pytest.mark.parametrize("length", [1, 63, 64, 65, 128, 130])
def test_salt_isolates_complete_and_partial_pages(length):
    client = MLXXavierCache(contract(), {})
    tokens = list(range(length))
    a, b, public = [client.keys(tokens, salt) for salt in ("a", "b", None)]
    assert not (set(a) & set(b + public))
    assert a == client.keys(tokens, "a")


@metal
@pytest.mark.asyncio
async def test_salted_metal_pages_share_only_with_same_scope():
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    tokens = [i % 128 for i in range(130)]
    m = model()
    cache = make_prompt_cache(m)
    m(mx.array([tokens[:-1]]), cache=cache)
    mx.eval([entry.state for entry in cache])
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor,
            1024 * 1024,
            address=pool.external_address,
            uid="salted-cache",
        )
        cfg = dict(address=ref.address, uid=ref.uid)
        writer, reader = MLXXavierCache(contract(), cfg), MLXXavierCache(
            contract(), cfg
        )
        task = writer.publish(cache, tokens[:-1], cache_salt="a")
        await writer.flush([task])
        assert await reader.fetch(tokens, cache_salt="b") == (None, 0)
        assert await reader.fetch(tokens) == (None, 0)
        restored, count = await reader.fetch(tokens, cache_salt="a")
        assert count == len(tokens) - 1

        for expected, actual in zip(cache, restored):
            for left, right in zip(_kv_tensors(expected), _kv_tensors(actual)):
                assert mx.all(left[:, :, :count] == right).item()
        p = MLXXavierCache(contract(), dict(cfg, role="prefill"))
        d = MLXXavierCache(contract(), dict(cfg, role="decode"))
        transfer = await p.prefill(m, tokens, generate_config={"cache_salt": "a"})
        with pytest.raises(ValueError, match="scope mismatch"):
            await d.fetch(tokens, transfer, cache_salt="b")
        _, count = await d.fetch(tokens, transfer, cache_salt="a")
        assert count == len(tokens) - 1


@pytest.mark.asyncio
async def test_native_handoff_requires_complete_inventory_and_live_lease():
    cache = MLXXavierCache(contract(), {"native_scale_in": True})
    cache._call = AsyncMock(side_effect=[True, False])
    with pytest.raises(RuntimeError, match="inventory"):
        await cache.preserve("lease", [object()])
    cache._call.assert_not_awaited()
    with pytest.raises(RuntimeError, match="lost scale-in"):
        await cache.preserve("lease", None)
    cache._call.assert_awaited_with(
        "reserve_scale_in", cache.contract.fingerprint, (), "lease"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity,length,retained", [(3, 73, 2), (4, 255, 3), (4, 300, 3)]
)
async def test_native_suffix_keeps_imported_tail_and_fitting_pages(
    capacity, length, retained
):
    c = contract()
    page = bytes(c.num_layers * c.layer_nbytes)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierReplicaCacheActor, capacity * len(page), address=pool.external_address
        )
        client = MLXXavierCache(
            c, dict(native_scale_in=True, address=ref.address, uid=ref.uid)
        )
        client.decode = Mock(return_value=[])
        client.encode = lambda cache, tokens, start: [page] * len(
            client.keys(tokens[start:])
        )
        await client.initialize()
        tokens = list(range(length))
        prefix = client.keys(tokens[:69], "tenant")
        other = client.keys([999] * 64)
        await ref.put(c.fingerprint, prefix, [page, page])
        await ref.put(c.fingerprint, other, [page])
        _, reused = await client.fetch(tokens + [0], cache_salt="tenant", prefix_len=69)
        assert reused == 69
        # A sibling read makes the partial page the oldest eviction candidate.
        await ref.get(c.fingerprint, [prefix[0], *other])
        await client.publish([], tokens, reused, "tenant")
        assert await ref.get(c.fingerprint, prefix) == [page, page]
        assert (
            await ref.get(c.fingerprint, client.keys(tokens, "tenant"))
            == [page] * retained
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary,reads", [(69, 2), (128, 1)])
async def test_missing_segment_tail_keeps_full_page_hit(boundary, reads):
    client = MLXXavierCache(contract(), {"native_scale_in": True})
    client._call = AsyncMock(side_effect=[[b"page"], []])
    client.decode = Mock(return_value=[])
    assert await client.fetch(list(range(140)), prefix_len=boundary) == ([], 64)
    assert client._call.await_count == reads


@metal
def test_handoff_inventory_follows_prefix_pruning_and_byte_eviction():
    from mlx_lm.models.cache import LRUPromptCache

    client = MLXXavierCache(contract(), {"native_scale_in": True})
    # The first two entries fit together, so only prefix pruning can
    # remove the first. The unrelated third entry exceeds the byte budget.
    lru = LRUPromptCache(max_size=4, max_bytes=3)
    for tokens in ([1], [1, 2], [3, 4]):
        layer = SimpleNamespace(nbytes=len(tokens), is_trimmable=lambda: True)
        lru.insert_cache("model", tokens, client.track_prefix([layer], tokens, None))
        assert list(client._resident) == [(len(tokens), tuple(client.keys(tokens)))]


@metal
@pytest.mark.asyncio
async def test_native_replica_handoff_preserves_resident_segments(monkeypatch):
    import mlx.core as mx

    from ..core import MLXBatchModel, MLXModel

    monkeypatch.setattr(MLXBatchModel, "_batch_generators", {})
    monkeypatch.setattr(MLXBatchModel, "_lock", None)
    c = contract()
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierReplicaCacheActor,
            2 * c.num_layers * c.layer_nbytes,
            address=pool.external_address,
            uid="mlx-replica-cache",
        )
        donor = object.__new__(MLXModel)
        donor._xavier_config = None
        donor._n_worker = 1
        donor.set_xavier_config(
            dict(
                native_scale_in=True,
                cpu_prefix_cache=dict(address=ref.address, uid=ref.uid),
            )
        )
        donor.enable_engine_load_reporting()
        donor._xavier = cache = MLXXavierCache(c, donor._xavier_config)
        tokenizer = SimpleNamespace(eos_token_ids=[], decode=lambda *a, **kw: "token")
        native = model()
        donor._batch_model = batch = MLXBatchModel(
            native, tokenizer, prompt_cache_size=1, xavier=cache
        )
        prefix = list(range(69))
        try:
            # The second segment evicts the first from the local LRU. The
            # ordinary publication also has a different partial page.
            for salt in ("old", "current"):
                await batch.generate(
                    "",
                    max_tokens=2,
                    prompt_token_ids=prefix + [1, 2, 3],
                    prompt_cache_prefix_len=len(prefix),
                    cache_salt=salt,
                )
            local, _, count = batch._fetch_prompt_cache(prefix + [4], "current")
            assert count == len(prefix)
            expected = cache.encode(local, prefix)
            keys = cache.keys(prefix, "current")
            assert await ref.contains(c.fingerprint, keys) == [True, False]
            # A competing drain pins the other slot. A failed attempt must
            # leave the local cache intact for serving and retry.
            other = await ref.begin_scale_in()
            other_keys = cache.keys(prefix + [1, 2], "current")
            assert await ref.prepare_scale_in(c.fingerprint, other_keys, other)
            lease = await ref.begin_scale_in()
            with pytest.raises(RuntimeError, match="capacity"):
                await donor.preserve_replica_prefix_cache(lease)
            await ref.release_scale_in(lease)
            await ref.release_scale_in(other)
            assert batch._fetch_prompt_cache(prefix + [4], "current")[2] == count
            lease = await ref.begin_scale_in()
            cache._encode_range = Mock(wraps=cache._encode_range)
            await donor.preserve_replica_prefix_cache(lease)
            assert cache._encode_range.call_count == 1
            assert cache._encode_range.call_args.args[1:] == (69, 64)
            assert await ref.get(c.fingerprint, keys) == expected
            assert not any(
                await ref.put(c.fingerprint, cache.keys(prefix, "old"), expected)
            )
            survivor = MLXXavierCache(c, donor._xavier_config)
            await ref.release_scale_in(lease)
            restored, reused = await survivor.fetch(
                prefix + [7, 8, 9], cache_salt="current", prefix_len=count
            )
            assert reused == count
            # The survivor's suffix must not evict the shared partial page
            # when the deployment budget fits just the retained prefix.
            mx.eval(native(mx.array([[7, 8]]), cache=restored))
            await survivor.publish(restored, prefix + [7, 8], reused, "current")
            new = MLXXavierCache(c, donor._xavier_config)
            for salt, reused in (("old", 0), ("current", count)):
                _, actual = await new.fetch(
                    prefix + [10, 11], cache_salt=salt, prefix_len=count
                )
                assert actual == reused
        finally:
            tasks = [g["task"] for g in batch._batch_generators.values() if g["task"]]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@metal
def test_salted_native_mlx_lru_cache():
    import mlx.core as mx
    from mlx_lm.models.cache import LRUPromptCache, make_prompt_cache

    from ..core import MLXBatchModel, MLXModel, PromptCache

    m = model()
    tokens = list(range(64))
    cache = make_prompt_cache(m)
    m(mx.array([tokens]), cache=cache)
    mx.eval([entry.state for entry in cache])
    batch = object.__new__(MLXBatchModel)
    batch._prompt_cache = LRUPromptCache(max_size=4)
    batch._prompt_cache_model_key = id(m)
    batch._prompt_cache.insert_cache(batch._scoped_prompt_cache_key("a"), tokens, cache)
    assert batch._fetch_prompt_cache(tokens + [1], "b")[2] == 0
    assert batch._fetch_prompt_cache(tokens + [1])[2] == 0
    assert batch._fetch_prompt_cache(tokens + [1], "a")[2] == 64

    serial = object.__new__(MLXModel)
    serial._prompt_cache = PromptCache()
    serial._model, serial._max_kv_size, serial.model_path, serial.model_uid = (
        m,
        None,
        "model",
        "m",
    )
    assert serial._get_prompt_cache([1, 2], cache_salt="a") == [1, 2]
    assert serial._get_prompt_cache([1, 2, 3], cache_salt="a") == [3]
    assert serial._get_prompt_cache([1, 2, 3, 4], cache_salt="b") == [1, 2, 3, 4]
    serial._model_config = {}
    tokens = [1, 2, 3]
    for salt, expected in (("a", 0), ("a", 2), ("b", 0), ("b", 2), (None, 0)):
        config = {"cache_salt": salt}
        assert (
            serial._prepare_explicit_prompt_cache(tokens, [(2, 300)], config)[2]
            == expected
        )


def model(model_type="qwen2"):
    import mlx.core as mx

    module = importlib.import_module(f"mlx_lm.models.{model_type}")
    mx.random.seed(42)
    args = dict(
        model_type=model_type,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
    )
    if model_type == "qwen3":
        args.update(
            head_dim=8,
            max_position_embeddings=2048,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
    value = module.Model(module.ModelArgs(**args))
    value.set_dtype(mx.float16)
    mx.eval(value.parameters())
    return value


async def _get_external_history_actor(address: str) -> xo.ActorRef:
    # Bound the RPC wait even if the remote actor cannot acknowledge cancellation.
    store = await xo.wait_for(xo.actor_ref(address=address, uid="mlx-history-live"), 5)
    await xo.wait_for(store.get_stats(), 5)
    return store


@metal
@pytest.mark.asyncio
async def test_ordinary_replica_restores_lmcache_prefix(monkeypatch):
    from uuid import uuid4

    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from ...xavier.backends.bytes.history import XavierHistoryCacheActor
    from ...xavier.tests.utils import mock_lmcache_backend

    external = os.environ.get("XINFERENCE_TEST_MLX_HISTORY_ADDRESS")
    replica_model = model()
    cache_contract = contract()
    tokens = [index % 128 for index in range(129)]
    salt = uuid4().hex

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        if external:
            store = await _get_external_history_actor(external)
        else:
            backend, _ = mock_lmcache_backend(monkeypatch, cpu_bytes=32768)
            store = await xo.create_actor(
                XavierHistoryCacheActor, backend, address=pool.external_address
            )

        config = dict(address=store.address, uid=store.uid)
        writer = MLXXavierCache(cache_contract, config)
        assert await writer.fetch(tokens, cache_salt=salt) == (None, 0)
        cache = make_prompt_cache(replica_model)
        mx.eval(replica_model(mx.array(tokens[:-1])[None], cache=cache))
        await writer.flush([writer.publish(cache, tokens[:-1], cache_salt=salt)])
        if external:
            await store.force_disk_reads()
        before = await store.get_stats()

        reader = MLXXavierCache(cache_contract, config)
        assert await reader.fetch(tokens, cache_salt=salt + "-other") == (None, 0)
        restored, reused = await reader.fetch(tokens, cache_salt=salt)
        assert reused == len(tokens) - 1
        actual = replica_model(mx.array(tokens[reused:])[None], cache=restored)[:, -1]
        expected = replica_model(
            mx.array(tokens)[None], cache=make_prompt_cache(replica_model)
        )[:, -1]
        mx.eval(actual, expected)
        assert float(mx.max(mx.abs(actual.astype(mx.float32) - expected))) < 0.02
        after = await store.get_stats()
        assert after["read_pages"] - before["read_pages"] == 2
        if external:
            assert (
                after["backend_stats"]["l2_hits"] - before["backend_stats"]["l2_hits"]
                == 2
            )


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("host", [False, True])
async def test_pd_prefill_restores_l2_history_after_live_cache_is_recreated(
    monkeypatch, host
):
    """Optionally use a Linux actor at XINFERENCE_TEST_MLX_HISTORY_ADDRESS."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from xinference.cache_isolation import cache_scope

    from ...xavier.backends.bytes.history import XavierHistoryCacheActor
    from ...xavier.history import XavierHistoryProxy
    from ...xavier.tests.utils import mock_lmcache_backend

    external = os.environ.get("XINFERENCE_TEST_MLX_HISTORY_ADDRESS")
    backend = None
    if not external:
        backend, _ = mock_lmcache_backend(monkeypatch, cpu_bytes=32768)
    m, c = model(), contract()
    tokens = [i % 128 for i in range(130)]
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        if external:
            store = await _get_external_history_actor(external)
        else:
            store = await xo.create_actor(
                XavierHistoryCacheActor, backend, address=pool.external_address
            )
        proxy = await xo.create_actor(
            XavierHistoryProxy,
            dict(address=store.address, uid=store.uid),
            4 * c.num_layers * c.layer_nbytes,
            address=pool.external_address,
        )
        history = dict(address=proxy.address, uid=proxy.uid, shared_prefix=True)
        from uuid import uuid4

        scope = uuid4().hex if external else ""
        for index, salt in enumerate(
            [scope + "customer-a", scope + "customer-a", scope + "customer-b"]
        ):
            # Recreate the live cache: a warm hit must come from LMCache, not P/D.
            live = await xo.create_actor(
                XavierBytesCacheActor, address=pool.external_address
            )
            config = dict(
                address=live.address, uid=live.uid, role="prefill", prefix_cache=history
            )
            if host:
                config.update(
                    heterogeneous=True,
                    host_handoff=True,
                    rank=1,
                    source_address="mac",
                    source_uid="source",
                )
            p = MLXXavierCache(c, config)
            before = await proxy.get_stats()
            if not host:
                await p.initialize()
            source = AsyncMock()
            if host:
                original_ref = xo.actor_ref

                async def actor_ref(*args, **kwargs):
                    return (
                        source
                        if kwargs.get("uid") == "source"
                        else await original_ref(*args, **kwargs)
                    )

                with monkeypatch.context() as patch:
                    patch.setattr(xo, "actor_ref", actor_ref)
                    p._call = AsyncMock(return_value=True)
                    transfer = dict(
                        sglang_xavier=dict(
                            room=index + 1,
                            mode="host",
                            address=live.address,
                            uid=live.uid,
                            heterogeneous=True,
                            cache_scope=cache_scope(salt),
                        )
                    )
                    await p.prefill(
                        m,
                        tokens,
                        transfer=transfer,
                        generate_config=dict(cache_salt=salt),
                    )
                pages = source.publish.call_args.args[2]
                cache, reused = p.decode(pages, len(tokens)), len(tokens)
            else:
                transfer = await p.prefill(
                    m, tokens, generate_config=dict(cache_salt=salt)
                )
                d = MLXXavierCache(
                    c, dict(address=live.address, uid=live.uid, role="decode")
                )
                assert d._history is None
                cache, reused = await d.fetch(tokens, transfer, cache_salt=salt)
            after = await proxy.get_stats()
            assert after["imported_pages"] - before["imported_pages"] == (
                2 if index == 1 else 0
            )
            assert after["enqueued_pages"] - before["enqueued_pages"] == (
                0 if index == 1 else 2
            )
            expected = m(mx.array(tokens)[None], cache=make_prompt_cache(m))[:, -1]
            if host:
                assert source.publish.call_args.args[3] == int(
                    mx.argmax(expected).item()
                )
            else:
                actual = m(mx.array(tokens[reused:])[None], cache=cache)[:, -1]
                mx.eval(actual, expected)
                assert bool(
                    mx.array_equal(mx.argmax(actual, -1), mx.argmax(expected, -1))
                )
                assert (
                    float(mx.max(mx.abs(actual.astype(mx.float32) - expected))) < 0.02
                )
            await proxy.flush()
            if external:
                await store.force_disk_reads()
            await xo.destroy_actor(live)
        stats = await store.get_stats()
        assert stats["backend_stats"]["l2_hits"] >= 2
        assert (await proxy.get_stats())["imported_pages"] == 2


@metal
@pytest.mark.asyncio
async def test_history_append_keeps_native_offset_when_import_counter_fails():
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    c, m = contract(), model()
    tokens = [i % 128 for i in range(130)]
    cache = make_prompt_cache(m)
    mx.eval(m(mx.array(tokens[:128])[None], cache=cache))
    p = MLXXavierCache(c, dict(role="prefill", prefix_cache=dict(shared_prefix=True)))
    page = p.encode(cache, tokens[:128], start=64)
    prefix = make_prompt_cache(m)
    for entry, source in zip(prefix, cache):
        entry.update_and_fetch(source.keys[:, :, :64], source.values[:, :, :64])
        assert entry.keys.shape[2] > entry.offset
    p._history.initialize = AsyncMock()
    p._history._capacity_pages = 4
    p._history._call = AsyncMock(
        side_effect=[page, RuntimeError("metrics unavailable")]
    )
    restored, cached = await p._fetch_history(tokens, cache=prefix, cached=64)
    assert cached == 128 and all(entry.offset == 128 for entry in restored)
    assert all(entry.offset == 64 for entry in prefix)
    for expected, actual in zip(cache, restored):
        assert all(
            bool(mx.array_equal(a[:, :, :128], b))
            for a, b in zip(_kv_tensors(expected), _kv_tensors(actual))
        )


@pytest.mark.parametrize("role", [None, "prefill", "decode"])
def test_vision_model_rejects_xavier_before_loading(role):
    from ..core import MLXVisionModel

    family = SimpleNamespace(
        model_specs=[SimpleNamespace(quantization="bf16", model_revision=None)],
        model_ability=["chat", "vision"],
        has_architecture=lambda _: False,
    )
    with pytest.raises(ValueError, match="does not support vision"):
        MLXVisionModel(
            "vision-rep0",
            family,
            "unused",
            {"_xavier_cache_config": dict(address="address", uid="cache", role=role)},
        )
    vision = MLXVisionModel("vision-rep0", family, "unused", {})
    with pytest.raises(ValueError, match="native Xavier text"):
        vision.set_xavier_config(dict(native_scale_in=True, cpu_prefix_cache={}))
    assert vision._xavier_config is None


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("length", [1, 64, 65, 130])
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("logical_dtype", ["float16", "bfloat16"])
async def test_host_prefill_full_kv_and_first_token(
    length, monkeypatch, biased, logical_dtype
):
    import mlx.core as mx
    from mlx_lm.generate import PromptProcessingBatch
    from mlx_lm.models.cache import make_prompt_cache

    m = model()
    m.set_dtype(getattr(mx, logical_dtype))
    mx.eval(m.parameters())
    tokens = [i % 128 for i in range(length)]
    reference = PromptProcessingBatch(m, [0], [make_prompt_cache(m)])
    if length > 1:
        reference.prompt([tokens[:-1]])
    generation = reference.generate([[tokens[-1]]])
    expected_token = int(generation._next_tokens.item())
    expected_cache = generation.extract_cache(0)
    config = dict(
        address="directory",
        uid="cache",
        role="prefill",
        rank=1,
        heterogeneous=True,
        host_handoff=True,
        source_address="mac",
        source_uid="source",
    )
    client = MLXXavierCache(replace(contract(), logical_dtype=logical_dtype), config)
    client._call = AsyncMock(return_value=True)
    source_ref = AsyncMock()
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=source_ref))
    transfer = dict(
        sglang_xavier=dict(
            room=1, mode="host", address="directory", uid="cache", heterogeneous=True
        )
    )
    config = dict(temperature=0)
    if biased:
        config["logit_bias"] = {17: 1000}
        expected_token = 17
    result = await client.prefill(m, tokens, transfer=transfer, generate_config=config)
    assert result == transfer
    room, metadata, pages, first_token, count = source_ref.publish.call_args.args
    assert first_token == expected_token and count == length
    actual = client.decode(pages, length)
    for expected, value in zip(expected_cache, actual):
        for a, b in zip(_kv_tensors(expected), _kv_tensors(value)):
            assert mx.all(a[:, :, :length] == b).item()
    source_ref.release.assert_awaited_once_with(1)


@metal
@pytest.mark.asyncio
async def test_host_prefill_abort_releases_cpu_pages(monkeypatch):
    client = MLXXavierCache(
        contract(),
        dict(
            address="directory",
            uid="cache",
            role="prefill",
            rank=1,
            heterogeneous=True,
            source_address="mac",
            source_uid="source",
        ),
    )

    async def call(method, *args, **kwargs):
        if method == "wait_complete":
            raise asyncio.CancelledError()
        return True

    client._call = AsyncMock(side_effect=call)
    source_ref = AsyncMock()
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=source_ref))
    transfer = dict(
        sglang_xavier=dict(
            room=1, mode="host", address="directory", uid="cache", heterogeneous=True
        )
    )
    with pytest.raises(asyncio.CancelledError):
        await client.prefill(model(), [1, 2, 3], transfer=transfer)
    source_ref.abort.assert_awaited_once_with(1)
    assert client._call.call_args.args == ("release", 1)


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["budget", "abort"])
async def test_host_prefill_reserves_before_metal_and_releases_after_abort_failure(
    monkeypatch, failure
):
    client = MLXXavierCache(
        contract(),
        dict(
            address="directory",
            uid="cache",
            role="prefill",
            rank=1,
            heterogeneous=True,
            source_address="mac",
            source_uid="source",
        ),
    )

    async def call(method, *args, **kwargs):
        if method == "wait_complete":
            raise RuntimeError("consumer failed")
        return True

    client._call = AsyncMock(side_effect=call)
    source_ref = AsyncMock()
    source_ref.abort.side_effect = RuntimeError("abort failed")
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=source_ref))
    if failure == "budget":
        source_ref.reserve.side_effect = ValueError("prompt exceeds byte budget")
        batch = Mock(side_effect=AssertionError("prefill ran before admission"))
        monkeypatch.setattr(
            importlib.import_module("mlx_lm.generate"), "PromptProcessingBatch", batch
        )
    transfer = dict(
        sglang_xavier=dict(
            room=1, mode="host", address="directory", uid="cache", heterogeneous=True
        )
    )
    with pytest.raises((ValueError, RuntimeError), match="byte budget|consumer failed"):
        await client.prefill(model(), [1, 2, 3], transfer=transfer)
    source_ref.reserve.assert_awaited_once_with(1, client.contract.to_dict(), 3)
    client._call.assert_any_await("release", 1)
    if failure == "budget":
        batch.assert_not_called()
        source_ref.publish.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["multiple", "excess", "incomplete"])
async def test_host_fetch_multiple_chunks_and_prefix_geometry(monkeypatch, kind):
    c = contract()
    client = MLXXavierCache(
        c, dict(address="directory", uid="cache", role="decode", heterogeneous=True)
    )
    client.decode = Mock(return_value="restored")
    client._call = AsyncMock(
        side_effect=lambda method, *args, **kwargs: (
            dict(address="gpu", rank=1) if method == "wait_source" else None
        )
    )
    count = {"multiple": 3, "excess": 4, "incomplete": 2}[kind]
    pages = [bytes([i]) * c.num_layers * c.layer_nbytes for i in range(count)]
    sender = SimpleNamespace(
        wait_chunk=AsyncMock(
            side_effect=lambda room, index: dict(
                ticket=f"1:{index}", pages=[index], final=index == count - 1
            )
        ),
        export_host_pages=AsyncMock(
            side_effect=lambda room, index, start: dict(pages=[pages[index]], next=1)
        ),
        release_chunk=AsyncMock(),
        abort=AsyncMock(),
    )
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=sender))
    transfer = dict(
        sglang_xavier=dict(
            room=1, mode="host", address="directory", uid="cache", heterogeneous=True
        )
    )
    tokens = [1] * 130
    if kind == "multiple":
        assert await client.fetch(tokens, transfer) == ("restored", 129)
        client.decode.assert_called_once_with(pages, 129)
        assert sender.wait_chunk.await_count == 3
        client._call.assert_any_await("complete", 1, 0, 129, sum(map(len, pages)))
        sender.abort.assert_not_awaited()
    else:
        with pytest.raises(ValueError, match="page count differs|Incomplete.*prefix"):
            await client.fetch(tokens, transfer)
        client.decode.assert_not_called()
        assert not any(
            call.args[0] == "complete" for call in client._call.await_args_list
        )
        sender.abort.assert_awaited_once_with(1)
        client._call.assert_any_await("release", 1)


@pytest.mark.asyncio
async def test_host_fetch_cleanup_survives_repeated_cancel_and_source_failure(
    monkeypatch,
):
    client = MLXXavierCache(
        contract(),
        dict(address="directory", uid="cache", role="decode", heterogeneous=True),
    )
    abort_started, finish_abort, released = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def call(method, *args, **kwargs):
        if method == "wait_source":
            return dict(address="gpu", rank=1)
        if method == "release":
            released.set()

    async def abort(room):
        abort_started.set()
        await finish_abort.wait()
        raise RuntimeError("source unreachable")

    client._call = AsyncMock(side_effect=call)
    sender = SimpleNamespace(
        wait_chunk=AsyncMock(side_effect=asyncio.CancelledError()),
        abort=AsyncMock(side_effect=abort),
    )
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=sender))
    transfer = dict(
        sglang_xavier=dict(
            room=1, mode="host", address="directory", uid="cache", heterogeneous=True
        )
    )
    task = asyncio.create_task(client.fetch([1, 2], transfer))
    await asyncio.wait_for(abort_started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not released.is_set()
    finish_abort.set()
    await asyncio.wait_for(released.wait(), 2)
    client._call.assert_any_await("release", 1)


@pytest.mark.asyncio
async def test_host_initialize_passes_full_contract(monkeypatch):
    c = contract()
    client = MLXXavierCache(
        c, dict(address="directory", uid="cache", heterogeneous=True)
    )
    directory = AsyncMock()
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=directory))
    await client.initialize()
    directory.configure.assert_awaited_once_with(c.fingerprint, c.to_dict())


@pytest.mark.asyncio
async def test_pd_metadata_is_checked_before_reading():
    client = MLXXavierCache(
        contract(), dict(address="address", uid="cache", role="decode")
    )
    client._call = AsyncMock()
    with pytest.raises(ValueError, match="handoff"):
        await client.fetch(
            [1, 2, 3], {"mlx_xavier": dict(engine="mlx", address="wrong")}
        )
    client._call.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["decode", None])
async def test_xavier_fetches_before_returning_lazy_stream(role):
    from ..core import MLXModel

    wrapper = object.__new__(MLXModel)
    wrapper._model = object()
    wrapper._tokenizer = SimpleNamespace(encode=lambda prompt: [1, 2, 3])
    wrapper._xavier = SimpleNamespace(role=role, fetch=AsyncMock(return_value=([], 2)))
    wrapper._model_generation_config = {}
    wrapper.model_uid = "mlx"
    wrapper._batch_model = SimpleNamespace(generate_stream=AsyncMock())
    transfer = {"do_remote_prefill": True} if role else None
    config = {"stream": True, "max_tokens": 2, "_pd_kv_transfer_params": transfer}
    if not role:
        config.update(prompt_cache_prefix_len=2, cache_salt="tenant")
    stream = await wrapper.async_generate("prompt", config)
    wrapper._xavier.fetch.assert_awaited_once_with(
        [1, 2, 3],
        transfer,
        cache_salt=None if role else "tenant",
        prefix_len=None if role else 2,
    )
    wrapper._batch_model.generate_stream.assert_not_called()
    await stream.aclose()


@pytest.mark.asyncio
async def test_decode_passes_prepared_cache_and_tokens_to_batch_stream():
    from ..core import MLXModel

    wrapper = object.__new__(MLXModel)
    wrapper._model = object()
    wrapper._tokenizer = SimpleNamespace(encode=lambda prompt: [1, 2, 3])
    prepared = ([object()], 2)
    wrapper._xavier = SimpleNamespace(
        role="decode", fetch=AsyncMock(return_value=prepared)
    )
    wrapper._model_generation_config = {}
    wrapper.model_uid = "mlx"

    async def chunks(**kwargs):
        yield {"choices": [{"text": "token"}]}

    wrapper._batch_model = SimpleNamespace(
        generate_stream=MagicMock(side_effect=chunks)
    )
    transfer = {"do_remote_prefill": True}
    stream = await wrapper.async_generate(
        "prompt", {"stream": True, "max_tokens": 2, "_pd_kv_transfer_params": transfer}
    )
    assert [c["model"] async for c in stream] == ["mlx"]
    kwargs = wrapper._batch_model.generate_stream.call_args.kwargs
    assert kwargs["prepared_cache"] is prepared and kwargs["prompt_token_ids"] == [
        1,
        2,
        3,
    ]
    wrapper._xavier.fetch.assert_awaited_once_with(
        [1, 2, 3], transfer, cache_salt=None, prefix_len=None
    )


@pytest.mark.asyncio
async def test_chat_prefill_preserves_handoff_metadata():
    from ..core import MLXChatModel

    wrapper = object.__new__(MLXChatModel)
    wrapper._model = object()
    wrapper._tokenizer = SimpleNamespace(encode=lambda prompt: [1, 2, 3])
    wrapper._model_generation_config = {}
    wrapper.model_uid = "mlx"
    wrapper.model_family = SimpleNamespace(
        model_family="qwen2",
        model_name="qwen2",
        chat_template="template",
        stop=None,
        stop_token_ids=None,
    )
    wrapper.reasoning_parser = None
    wrapper.get_full_context = MagicMock(return_value="chat prompt")
    wrapper._get_reusable_prompt_prefix_len = MagicMock(return_value=2)
    transfer = {"do_remote_prefill": True, "mlx_xavier": {"ticket": "ticket"}}
    wrapper._xavier = SimpleNamespace(
        role="prefill", prefill=AsyncMock(return_value=transfer)
    )
    result = await wrapper.async_chat(
        [{"role": "user", "content": "hello"}],
        {"_pd_kv_transfer_params": {"do_remote_decode": True}},
    )
    assert (
        result["object"] == "chat.completion"
        and result["_pd_kv_transfer_params"] is transfer
    )
    wrapper._xavier.prefill.assert_awaited_once_with(wrapper._model, [1, 2, 3], 2)


@pytest.mark.asyncio
async def test_publication_failure_does_not_drop_batch_results(monkeypatch, caplog):
    from ..core import MLXBatchModel

    monkeypatch.setattr(MLXBatchModel, "_lock", None)
    monkeypatch.setattr(MLXBatchModel, "_is_new_mlx_lm", lambda: True)
    wrapper = object.__new__(MLXBatchModel)
    wrapper._prompt_cache = None
    wrapper._xavier = SimpleNamespace(
        publish=MagicMock(side_effect=[ValueError("bad cache"), None])
    )
    prompts = [SimpleNamespace(uid=i, end_of_prompt=True) for i in (1, 2)]
    results = [SimpleNamespace(uid=i, finish_reason="stop", token=7) for i in (1, 2)]
    generator = SimpleNamespace(
        sampler="test",
        next=MagicMock(side_effect=[(prompts, results)]),
        extract_cache=lambda uids: {uids[0]: ([], [])},
    )
    queues = {i: asyncio.Queue() for i in (1, 2)}
    state = dict(
        generator=generator,
        queues=queues,
        pending={},
        active={1, 2},
        cache_boundaries={},
        xavier_prompts={i: ([1, 2], 0) for i in (1, 2)},
        xavier_writes={},
    )
    task = asyncio.create_task(wrapper._background_worker(state))
    try:
        delivered = await asyncio.wait_for(
            asyncio.gather(*(q.get() for q in queues.values())), 1
        )
        assert delivered == results and not state["active"]
        assert wrapper._xavier.publish.call_count == 2
        assert "prefix publication failed" in caplog.text
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_flush_keeps_other_requests_writes_independent():
    client = MLXXavierCache(contract(), {})
    client._ref = SimpleNamespace(
        configure=AsyncMock(return_value={"capacity_pages": 4096, "max_keys": 4096})
    )
    client.encode = MagicMock(return_value=[b"page"])
    gates = {client.keys([i])[0]: asyncio.Event() for i in (1, 2)}

    async def put(method, namespace, keys, pages, start):
        await gates[keys[0]].wait()

    client._call = put
    first, second = (client.publish([], [i]) for i in (1, 2))
    flush = asyncio.create_task(client.flush([first]))
    await asyncio.sleep(0)
    flush.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush
    assert not first.cancelled() and not second.cancelled()
    gates[client.keys([2])[0]].set()
    await asyncio.wait_for(client.flush([second]), 1)
    assert not first.done()
    gates[client.keys([1])[0]].set()
    await asyncio.wait_for(client.flush([first]), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity,length", [(2, 129), (4097, 4096 * 64 + 1)])
async def test_oversized_shared_prompt_skips_encoding_and_publication(capacity, length):
    c = contract()
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor,
            capacity * c.layer_nbytes * c.num_layers,
            address=pool.external_address,
        )
        client = MLXXavierCache(c, dict(address=ref.address, uid=ref.uid))
        client.encode = MagicMock(side_effect=AssertionError("must not encode"))
        client.keys = MagicMock(side_effect=AssertionError("must not build keys"))
        for _ in range(2):
            await client.publish([], [1] * length)
        client.encode.assert_not_called()
        client.keys.assert_not_called()
        assert client._capacity_pages == min(capacity, 4096)
        stats = await ref.get_stats()
        assert stats["stored_pages"] == 0 and stats["pages"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("decode_error", [False, True])
async def test_failed_release_keeps_decode_result_or_original_error(
    decode_error, caplog
):
    cfg = dict(address="address", uid="cache", role="decode")
    client = MLXXavierCache(contract(), cfg)
    tokens = [1, 2, 3]
    transfer = {
        "mlx_xavier": dict(
            engine="mlx",
            address="address",
            uid="cache",
            namespace=client.contract.fingerprint,
            keys=client.keys(tokens[:-1]),
            tokens=2,
            ticket="ticket",
        )
    }
    client._call = AsyncMock(side_effect=[[b"page"], TimeoutError("release failed")])
    client.decode = MagicMock(
        side_effect=ValueError("decode failed") if decode_error else None,
        return_value="cache",
    )
    if decode_error:
        with pytest.raises(ValueError, match="decode failed"):
            await client.fetch(tokens, transfer)
    else:
        assert await client.fetch(tokens, transfer) == ("cache", 2)
    assert "handoff release failed" in caplog.text


@metal
@pytest.mark.asyncio
async def test_load_registers_contract_and_rejects_incompatible_replica(tmp_path):
    from ..core import MLXModel

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor, address=pool.external_address, uid="mlx-cache"
        )
        for i in (0, 1):
            path = tmp_path / str(i)
            path.mkdir()
            (path / "config.json").write_text(
                json.dumps({"model_type": "qwen2", "max_position_embeddings": 2048})
            )
            (path / "tokenizer.json").write_text("{}")
            (path / "model.safetensors").write_bytes(bytes([i]))
            wrapper = object.__new__(MLXModel)
            wrapper._model = model()
            wrapper._loading_thread = None
            wrapper._model_config = {}
            wrapper._xavier_config = dict(
                address=ref.address, uid=ref.uid, role="prefill" if i == 0 else "decode"
            )
            wrapper._n_worker = 1
            wrapper._batch_model = object()
            wrapper.allow_batch = True
            wrapper._loop = asyncio.get_running_loop()
            wrapper.model_path = str(path)
            wrapper._update_model_generation_config = MagicMock()
            if i == 0:
                await asyncio.to_thread(wrapper.wait_for_load)
                assert (await ref.get_stats())[
                    "namespace"
                ] == wrapper._xavier.contract.fingerprint
            else:
                with pytest.raises(ValueError, match="weights_fingerprint"):
                    await asyncio.to_thread(wrapper.wait_for_load)


@metal
def test_weight_fingerprint_cache_avoids_rehash_and_invalidates_changes(
    tmp_path, monkeypatch
):
    from pathlib import Path

    import xinference.model.llm.mlx.xavier as module

    monkeypatch.setattr(module, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (tmp_path / "tokenizer.json").write_text("{}")
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"first")
    reads = []
    saved = Path.open

    def tracked(path, mode="r", *args, **kwargs):
        if path == weight and mode == "rb":
            reads.append(path)
        return saved(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked)
    first = configure_xavier(model(), tmp_path, {}, {}, 1).contract
    second = configure_xavier(model(), tmp_path, {}, {}, 1).contract
    assert first.weights_fingerprint == second.weights_fingerprint and len(reads) == 1
    weight.write_bytes(b"changed")
    third = configure_xavier(model(), tmp_path, {}, {}, 1).contract
    assert third.weights_fingerprint != first.weights_fingerprint and len(reads) == 2


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [0, 64, 65, 128])
async def test_publish_encodes_only_pages_beyond_remote_prefix(cached):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    m = model()
    tokens = [i % 128 for i in range(130)]
    cache = make_prompt_cache(m)
    mx.eval(m(mx.array(tokens)[None], cache=cache))
    client = MLXXavierCache(contract(), {})
    complete = client.encode(cache, tokens)
    client._ref = SimpleNamespace(
        configure=AsyncMock(return_value={"capacity_pages": 4096, "max_keys": 4096})
    )
    client._call = AsyncMock()
    await client.publish(cache, tokens, cached_tokens=cached)
    client._call.assert_awaited_once_with(
        "put",
        client.contract.fingerprint,
        client.keys(tokens),
        complete[cached // 64 :],
        cached // 64,
    )


@metal
@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "qwen3_5"},
        {"model_type": "qwen2", "quantization": {"bits": 4}},
        {"model_type": "qwen2", "use_sliding_window": True},
        {"model_type": "qwen2", "layer_types": ["linear_attention"]},
    ],
)
def test_unsupported_model_contract_rejected(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="full-attention"):
        configure_xavier(model(), tmp_path, {}, {}, 1)


@metal
def test_effective_model_overrides_change_namespace(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (tmp_path / "model.safetensors").write_bytes(b"fingerprint-fixture")
    (tmp_path / "tokenizer.json").write_text("{}")
    m = model()
    first = configure_xavier(m, tmp_path, {}, {}, 1).contract
    m.args.rope_theta *= 2
    second = configure_xavier(m, tmp_path, {}, {}, 1).contract
    with pytest.raises(ValueError, match="fingerprint"):
        first.require_match(second)


@metal
@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_supported_architectures_use_actual_kv_geometry(tmp_path, model_type):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (tmp_path / "model.safetensors").write_bytes(b"fingerprint-fixture")
    (tmp_path / "tokenizer.json").write_text("{}")
    m = model(model_type)
    client = configure_xavier(m, tmp_path, {}, {}, 1)
    cache = make_prompt_cache(m)
    tokens = [1, 2, 3]
    mx.eval(m(mx.array(tokens)[None], cache=cache))
    restored = client.decode(client.encode(cache, tokens), len(tokens))
    assert client.contract.head_dim == 8
    assert all(
        bool(mx.array_equal(a, b))
        for old, new in zip(cache, restored)
        for a, b in zip(_kv_tensors(old), _kv_tensors(new))
    )


@metal
@pytest.mark.parametrize("length", [0, 1, 63, 64, 65, 129])
def test_real_metal_canonical_roundtrip(length):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    m = model()
    cache = make_prompt_cache(m)
    tokens = [i % 128 for i in range(length)]
    if length:
        mx.eval(m(mx.array(tokens)[None], cache=cache))
    client = MLXXavierCache(contract(), {})
    pages = client.encode(cache, tokens)
    restored = client.decode(pages, length)
    assert [c.offset for c in restored] == [length] * 2
    if length:
        assert all(
            bool(mx.array_equal(a, b))
            for old, new in zip(cache, restored)
            for a, b in zip(_kv_tensors(old), _kv_tensors(new))
        )
        cache[0].keys = cache[0].keys.astype(mx.bfloat16)
        with pytest.raises(ValueError, match="dtype"):
            client.encode(cache, tokens)


@metal
@pytest.mark.asyncio
async def test_real_pd_import_skips_prefill_and_matches_logits():
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import make_prompt_cache

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor, address=pool.external_address, uid="mlx-cache"
        )
        cfg = dict(address=ref.address, uid="mlx-cache")
        p = MLXXavierCache(contract(), dict(cfg, role="prefill"))
        d = MLXXavierCache(contract(), dict(cfg, role="decode"))
        tokens = [i % 128 for i in range(130)]
        m = model()
        transfer = await p.prefill(m, tokens, prefix_length=24)
        cache, reused = await d.fetch(tokens, transfer)
        assert reused == len(tokens) - 1 and d.imported_tokens == reused
        reference = BatchGenerator(m)
        uid = reference.insert_segments([[tokens[:24], tokens[24:]]], max_tokens=[1])[0]
        while True:
            prompts, _ = reference.next()
            if any(r.end_of_prompt for r in prompts):
                break
        native_cache, _ = reference.extract_cache([uid])[uid]
        assert all(
            bool(mx.array_equal(a[:, :, :reused], b))
            for native, restored in zip(native_cache, cache)
            for a, b in zip(_kv_tensors(native), _kv_tensors(restored))
        )
        # D evaluates exactly one prompt token against imported cache state.
        actual = m(mx.array(tokens[reused:])[None], cache=cache)[:, -1]
        expected = m(mx.array(tokens)[None], cache=make_prompt_cache(m))[:, -1]
        mx.eval(actual, expected)
        assert bool(mx.array_equal(mx.argmax(actual, -1), mx.argmax(expected, -1)))
        assert (
            float(
                mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)))
            )
            < 0.02
        )
        stats = await ref.get_stats()
        assert (
            stats["handoff_reads"] == 1
            and stats["read_pages"] == 3
            and stats["active_handoffs"] == 0
        )
        with pytest.raises(ValueError, match="handoff"):
            await d.fetch(tokens, transfer)
        p.imported_tokens = 0
        next_transfer = await p.prefill(m, tokens, prefix_length=24)
        assert p.imported_tokens == 0  # Complete warm pages stay on CPU until D reads.
        await d.fetch(tokens, next_transfer)
        assert (await ref.get_stats())["active_handoffs"] == 0


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [64, 128])
async def test_partial_hit_prefill_computes_and_publishes_only_missing_suffix(cached):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor, address=pool.external_address, uid="mlx-cache"
        )
        cfg = dict(address=ref.address, uid=ref.uid)
        p = MLXXavierCache(contract(), dict(cfg, role="prefill"))
        d = MLXXavierCache(contract(), dict(cfg, role="decode"))
        tokens = [i % 128 for i in range(130)]
        m = model()
        seed = await p.prefill(m, tokens[: cached + 1], prefix_length=24)
        await d.fetch(tokens[: cached + 1], seed)
        p.imported_tokens = 0
        p.encode = MagicMock(wraps=p.encode)
        transfer = await p.prefill(m, tokens, prefix_length=24)
        assert p.imported_tokens == cached
        p.encode.assert_called_once()
        assert p.encode.call_args.args[1:] == (tokens[:-1], cached)
        cache, reused = await d.fetch(tokens, transfer)
        assert reused == len(tokens) - 1
        actual = m(mx.array(tokens[reused:])[None], cache=cache)[:, -1]
        expected = m(mx.array(tokens)[None], cache=make_prompt_cache(m))[:, -1]
        mx.eval(actual, expected)
        assert bool(mx.array_equal(mx.argmax(actual, -1), mx.argmax(expected, -1)))
        assert float(mx.max(mx.abs(actual.astype(mx.float32) - expected))) < 0.02
        assert (await ref.get_stats())["active_handoffs"] == 0


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("release_fails", [False, True])
async def test_pd_failed_prefill_releases_reserved_pages(release_fails):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor, address=pool.external_address, uid="mlx-cache"
        )
        p = MLXXavierCache(
            contract(), dict(address=ref.address, uid="mlx-cache", role="prefill")
        )
        if release_fails:
            original_call = p._call

            async def call(method, *args):
                if method == "release_handoff":
                    raise TimeoutError("cleanup failed")
                return await original_call(method, *args)

            p._call = call
        m = model()

        def fail(*args, **kwargs):
            raise RuntimeError("prefill failed")

        m.__class__.__call__, saved = fail, m.__class__.__call__
        try:
            with pytest.raises(RuntimeError, match="prefill failed"):
                await p.prefill(m, [1, 2, 3])
        finally:
            m.__class__.__call__ = saved
        assert (await ref.get_stats())["active_handoffs"] == int(release_fails)


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_real_batch_generation_reuses_remote_cache(monkeypatch, stream):
    from ..core import MLXBatchModel, MLXModel

    class Tokenizer:
        eos_token_ids = []

        def encode(self, text):
            return list(text.encode())

        def decode(self, tokens, **kwargs):
            return "".join(f"<{t}>" for t in tokens)

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        ref = await xo.create_actor(
            XavierBytesCacheActor, address=pool.external_address, uid="mlx-cache"
        )
        cfg = dict(address=ref.address, uid="mlx-cache")
        clients = []

        async def generate(role=None, transfer=None):
            monkeypatch.setattr(MLXBatchModel, "_batch_generators", {})
            monkeypatch.setattr(MLXBatchModel, "_lock", None)
            client = MLXXavierCache(contract(), dict(cfg, role=role))
            client.publish = MagicMock(wraps=client.publish)
            clients.append(client)
            native_model = model()
            wrapper = MLXBatchModel(
                native_model, Tokenizer(), prompt_cache_size=0, xavier=client
            )
            adapter = object.__new__(MLXModel)
            adapter.model_uid = "mlx-cache-test"
            adapter._model = native_model
            adapter._tokenizer = Tokenizer()
            adapter._model_generation_config = {}
            adapter._batch_model = wrapper
            adapter._xavier = client
            try:
                result = await adapter.async_generate(
                    "a" * 70,
                    dict(
                        max_tokens=8,
                        temperature=0,
                        stream=stream,
                        stream_options={"include_usage": True},
                        **({"_pd_kv_transfer_params": transfer} if transfer else {}),
                    ),
                )
                if stream:
                    chunks = [chunk async for chunk in result]
                    assert chunks[-1]["choices"] == []
                    text = "".join(
                        choice["text"]
                        for chunk in chunks
                        for choice in chunk["choices"]
                    )
                    return text, chunks[-1]["usage"]
                return result["choices"][0]["text"], result["usage"]
            finally:
                tasks = [
                    g["task"] for g in wrapper._batch_generators.values() if g["task"]
                ]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        cold, cold_usage = await generate()
        warm, warm_usage = await generate()
        assert (
            warm == cold and cold_usage["prompt_tokens_details"]["cached_tokens"] == 0
        )
        assert warm_usage["prompt_tokens_details"]["cached_tokens"] == 69
        p = MLXXavierCache(contract(), dict(cfg, role="prefill"))
        transfer = await p.prefill(model(), Tokenizer().encode("a" * 70))
        pd, pd_usage = await generate("decode", transfer)
        assert pd == cold and pd_usage["prompt_tokens_details"]["cached_tokens"] == 69
        assert [c.publish.call_count for c in clients] == [1, 0, 0]
        assert (await ref.get_stats())["handoff_reads"] == 1


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("length", [1, 64, 65, 130])
async def test_host_pd_imports_real_metal_prefix_and_records_transfer(
    monkeypatch, length
):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from ...sglang.xavier.directory import XavierPDDirectory
    from ...xavier.pd_contract import prompt_digest

    m = model()
    c = contract()
    tokens = [i % 128 for i in range(length)]
    native = make_prompt_cache(m)
    mx.eval(m(mx.array(tokens)[None], cache=native))
    encoded = MLXXavierCache(c, {}).encode(native, tokens)
    directory = XavierPDDirectory()
    directory.configure(c.fingerprint)
    directory.prepare(
        123, c.fingerprint, prompt_digest(tokens), "prefill", prompt_tokens=length
    )
    directory.publish_source(123, dict(address="gpu", rank=1))
    cfg = dict(
        address="directory",
        uid="cache",
        role="decode",
        rank=2,
        heterogeneous=True,
        host_handoff=True,
    )
    client = MLXXavierCache(c, cfg)

    async def call(method, *args, **kwargs):
        result = getattr(directory, method)(*args)
        return await result if asyncio.iscoroutine(result) else result

    client._call = call
    sender = SimpleNamespace(
        wait_chunk=AsyncMock(
            return_value=dict(
                ticket="123:0", pages=list(range(len(encoded))), final=True
            )
        ),
        export_host_pages=AsyncMock(
            side_effect=lambda room, index, start: dict(
                pages=encoded[start : start + 1], next=start + 1
            )
        ),
        release_chunk=AsyncMock(),
        abort=AsyncMock(),
    )
    monkeypatch.setattr(
        "xinference.model.llm.mlx.xavier.xo.actor_ref", AsyncMock(return_value=sender)
    )
    restored, reused = await client.fetch(
        tokens,
        dict(
            sglang_xavier=dict(
                mode="host",
                heterogeneous=True,
                room=123,
                address="directory",
                uid="cache",
            )
        ),
    )
    assert reused == length - 1 and client.imported_tokens == reused
    assert all(entry.offset == reused for entry in restored)
    if reused:
        assert all(
            bool(mx.array_equal(a[:, :, :reused], b))
            for old, new in zip(native, restored)
            for a, b in zip(_kv_tensors(old), _kv_tensors(new))
        )
    actual = m(mx.array(tokens[-1:])[None], cache=restored)
    expected = m(mx.array(tokens)[None], cache=make_prompt_cache(m))[:, -1:]
    mx.eval(actual, expected)
    assert bool(mx.allclose(actual, expected, atol=0.02, rtol=0.02))
    stats = directory.get_stats()
    assert stats["gpu_bytes"] == 0
    assert stats["host_bytes"] == sum(map(len, encoded))
    assert stats["imported_tokens"] == reused and stats["completed_requests"] == 1
    sender.release_chunk.assert_awaited_once_with("123:0")
    sender.abort.assert_not_awaited()
    directory.release(123, "prefill")
    assert directory.get_stats()["active_handoffs"] == 0


@pytest.mark.asyncio
async def test_host_pd_truncated_payload_aborts_without_local_prefill(monkeypatch):
    c = contract()
    client = MLXXavierCache(
        c,
        dict(
            address="directory",
            uid="cache",
            role="decode",
            heterogeneous=True,
            host_handoff=True,
        ),
    )
    client._call = AsyncMock(
        side_effect=lambda method, *args, **kwargs: (
            dict(address="gpu", rank=1) if method == "wait_source" else None
        )
    )
    sender = SimpleNamespace(
        wait_chunk=AsyncMock(return_value=dict(ticket="123:0", pages=[1], final=True)),
        export_host_pages=AsyncMock(return_value=dict(pages=[b"truncated"], next=1)),
        release_chunk=AsyncMock(),
        abort=AsyncMock(),
    )
    monkeypatch.setattr(
        "xinference.model.llm.mlx.xavier.xo.actor_ref", AsyncMock(return_value=sender)
    )
    with pytest.raises(ValueError, match="Incomplete"):
        await client.fetch(
            [1, 2],
            dict(
                sglang_xavier=dict(
                    mode="host",
                    heterogeneous=True,
                    room=123,
                    address="directory",
                    uid="cache",
                )
            ),
        )
    assert client.imported_tokens == 0
    sender.abort.assert_awaited_once_with(123)
    client._call.assert_any_await("release", 123)
    sender.release_chunk.assert_not_awaited()


@metal
@pytest.mark.asyncio
async def test_bf16_conversion_in_load_thread_is_eager_before_generation(tmp_path):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.generate import BatchGenerator

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")

    def load():
        m = model()
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        configure_xavier(m, tmp_path, {"dtype": "bfloat16"}, {}, 1)
        assert all(p.dtype == mx.float16 for _, p in tree_flatten(m.parameters()))
        return m

    m = await asyncio.to_thread(load)
    gen = BatchGenerator(m)
    gen.insert([[1, 2, 3]], max_tokens=[1])
    for _ in range(10):
        _, results = gen.next()
        if results:
            break
    assert results and results[0].finish_reason
    gen.close()


@metal
def test_host_contract_rejects_effective_geometry_not_in_checkpoint(tmp_path):
    from dataclasses import asdict

    m = model("qwen3")
    cfg = asdict(m.args)
    cfg.pop("head_dim")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    m.args.head_dim = 16
    with pytest.raises(ValueError, match="effective KV geometry"):
        configure_xavier(
            m,
            tmp_path,
            {},
            dict(heterogeneous=True, host_handoff=True, role="decode"),
            1,
        )


@metal
@pytest.mark.parametrize("length", [1, 64, 65, 130])
def test_bf16_pages_preserve_bits_and_clear_padding(length):
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import KVCache

    c = replace(contract(), logical_dtype="bfloat16")
    cache = []
    for layer in range(c.num_layers):
        entry = KVCache()
        # Include BF16 bit patterns that would lose data if interpreted as FP16.
        bits = np.arange(c.num_kv_heads * length * c.head_dim, dtype=np.uint16)
        bits = (bits % 256 + 16000).reshape(1, c.num_kv_heads, length, c.head_dim)
        entry.update_and_fetch(
            mx.array(bits + layer).view(mx.bfloat16),
            mx.array(bits + layer + 1).view(mx.bfloat16),
        )
        cache.append(entry)
    client = MLXXavierCache(c, {})
    pages = client.encode(cache, list(range(length)))
    restored = client.decode(pages, length)
    for old, new in zip(cache, restored):
        for expected, actual in zip(_kv_tensors(old), _kv_tensors(new)):
            assert actual.dtype == mx.bfloat16
            assert bool(
                mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16))
            )
    raw = np.frombuffer(pages[-1], dtype="<u2").reshape(
        c.num_layers, 2, c.block_size, c.num_kv_heads, c.head_dim
    )
    assert not raw[:, :, (length - 1) % 64 + 1 :].any()


@metal
def test_bf16_host_contract_and_explicit_fp16_rejection(tmp_path):
    from dataclasses import asdict

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from ...xavier.pd_contract import build_pd_contract

    m = model("qwen3")
    (tmp_path / "config.json").write_text(json.dumps(asdict(m.args)))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    cfg = dict(
        heterogeneous=True, host_handoff=True, role="decode", logical_dtype="bfloat16"
    )
    with pytest.raises(ValueError, match="requires bfloat16"):
        configure_xavier(m, tmp_path, dict(dtype="float16"), cfg, 1)
    cache = configure_xavier(m, tmp_path, dict(context_length=1024), cfg, 1)
    assert cache.contract == build_pd_contract(
        str(tmp_path), 1024, logical_dtype="bfloat16"
    )
    assert all(p.dtype == mx.bfloat16 for _, p in tree_flatten(m.parameters()))


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("trt_prefill", [False, True])
@pytest.mark.parametrize("length", [64, 65, 130])
async def test_trt_metal_bf16_host_handoff_round_trip(monkeypatch, trt_prefill, length):
    import inspect

    import mlx.core as mx
    import torch
    from mlx_lm.models.cache import make_prompt_cache

    from ...sglang.xavier.directory import XavierPDDirectory
    from ...trt_llm.cross_engine import TRTCrossEngineGPUActor, canonical_trt_views
    from ...xavier.backends.bytes.pd import XavierHostPDSource
    from ...xavier.pd_contract import prompt_digest

    # Mock the RPC boundary and CUDA ownership only. Both adapters, wire
    # layout conversion, Metal KV and directory lifecycle run unchanged.
    class Ref:
        def __init__(self, target):
            self.target = target

        def __getattr__(self, name):
            async def invoke(*args, **kwargs):
                result = getattr(self.target, name)(*args, **kwargs)
                return await result if inspect.isawaitable(result) else result

            return invoke

    c = replace(contract(), logical_dtype="bfloat16")
    m = model()
    m.set_dtype(mx.bfloat16)
    tokens = [i % 128 for i in range(length)]
    native = make_prompt_cache(m)
    mx.eval(m(mx.array(tokens)[None], cache=native))
    pages = MLXXavierCache(c, {}).encode(native, tokens)
    directory = XavierPDDirectory()
    directory.configure(c.fingerprint, c.to_dict())
    directory_ref = Ref(directory)
    trt = TRTCrossEngineGPUActor({}, 0, c, directory_ref, 1 if trt_prefill else 2)
    trt.address = "trt"
    pool = torch.zeros(
        4,
        c.num_layers,
        2,
        c.block_size * c.num_kv_heads * c.head_dim,
        dtype=torch.bfloat16,
    )
    trt.caches = canonical_trt_views(pool, c)
    direct, finished = {}, set()

    def register(ticket, request, slots, **kwargs):
        direct[ticket] = SimpleNamespace(
            reading=False,
            claimed=False,
            released=False,
            layer_blocks={k: set(slots) for k in trt.caches},
        )

    def release(ticket):
        if direct.pop(ticket, None) is not None:
            finished.add("request")

    def poll():
        result = set(finished)
        finished.clear()
        return result

    trt.transfer = SimpleNamespace(
        metrics={},
        send_lock=asyncio.Lock(),
        register_direct=register,
        release_direct=release,
        _live_direct=direct.get,
        direct_requests=direct,
        poll_direct=poll,
    )
    source = XavierHostPDSource(directory_ref, 1)
    source.address, source.uid = "mac", "source"
    cfg = dict(
        address="directory",
        uid="cache",
        role="decode" if trt_prefill else "prefill",
        rank=2 if trt_prefill else 1,
        heterogeneous=True,
        host_handoff=True,
        logical_dtype="bfloat16",
        source_address="mac",
        source_uid="source",
    )
    client = MLXXavierCache(c, cfg)
    client._call = lambda method, *args, **kwargs: getattr(directory_ref, method)(*args)
    monkeypatch.setattr(
        "xoscar.actor_ref", AsyncMock(return_value=Ref(trt if trt_prefill else source))
    )
    transfer = dict(
        sglang_xavier=dict(
            room=123, mode="host", heterogeneous=True, address="directory", uid="cache"
        )
    )
    if trt_prefill:
        directory.prepare(
            123,
            c.fingerprint,
            prompt_digest(tokens),
            "prefill",
            rank=1,
            prompt_tokens=length,
        )
        trt._import_host_pages(pages, list(range(len(pages))))
        await trt.publish(123, "request", list(range(len(pages))))
        trt.finalize(123, 7)
        restored, imported = await client.fetch(tokens, transfer)
        assert imported == length - 1
        await trt.poll_direct_gpu_v1()
        assert not direct and not trt.rooms
    else:
        directory.prepare(
            123,
            c.fingerprint,
            prompt_digest(tokens),
            "decode",
            rank=2,
            prompt_tokens=length,
        )
        prefill = asyncio.create_task(
            client.prefill(
                m, tokens, transfer=transfer, generate_config=dict(temperature=0)
            )
        )
        destinations = list(range((length - 2 + c.block_size) // c.block_size))
        receiving = asyncio.create_task(trt.receive(123, destinations, 0))
        try:
            _, imported = await asyncio.wait_for(asyncio.gather(prefill, receiving), 5)
            assert imported == set()
        finally:
            for task in (prefill, receiving):
                if not task.done():
                    task.cancel()
            await asyncio.gather(prefill, receiving, return_exceptions=True)
        restored = client.decode(
            trt._export_host_pages(destinations, 0, length - 1), length - 1
        )
        assert source.get_stats()["active_bytes"] == 0
    for old, new in zip(native, restored):
        for expected, actual in zip(_kv_tensors(old), _kv_tensors(new)):
            assert bool(
                mx.array_equal(
                    expected[:, :, : length - 1].view(mx.uint16), actual.view(mx.uint16)
                )
            )
    stats = directory.get_stats()
    assert stats["imported_tokens"] == length - 1 and stats["completed_requests"] == 1
    assert stats["host_bytes"] == sum(map(len, pages))
    assert stats["gpu_bytes"] == stats["active_handoffs"] == 0


@metal
@pytest.mark.asyncio
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
async def test_shared_prefix_metal_imports_and_exports_foreign_canonical_pages(dtype):
    import torch

    from ...xavier.backends.torch.prefix import pack_pages
    from ...xavier.prefix import prefix_keys

    c = replace(contract(), logical_dtype=dtype)
    tokens = list(range(129))
    views = {
        str(i): torch.arange(2 * 64 * 2 * 8, dtype=torch.int32)
        .to(torch.int16)
        .view(getattr(torch, dtype))
        .reshape(2, 64, 2, 8)
        for i in range(4)
    }
    pages = pack_pages(views, [0, 1], c)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierBytesCacheActor,
            4 * c.num_layers * c.layer_nbytes,
            address=pool.external_address,
        )
        await actor.configure(c.to_dict())
        await actor.put(c.fingerprint, prefix_keys(tokens[:-1], cache_salt="a"), pages)
        client = MLXXavierCache(
            c, dict(address=actor.address, uid=actor.uid, shared_prefix=True)
        )
        assert await client.fetch(tokens, cache_salt="b") == (None, 0)
        cache, count = await client.fetch(tokens, cache_salt="a")
        assert count == 128
        assert client.encode(cache, tokens[:-1]) == pages
        write = client.publish(cache, tokens[:-1], cache_salt="b")
        await client.flush([write])
        assert (
            await actor.get(c.fingerprint, prefix_keys(tokens[:-1], cache_salt="b"))
            == pages
        )


@pytest.mark.asyncio
async def test_lifecycle_binds_mlx_salted_pages_before_fetch(monkeypatch):
    from ...xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag
    from ..core import MLXModel

    model = MLXModel.__new__(MLXModel)
    model.model_uid = "model"
    model._model = object()
    model._tokenizer = SimpleNamespace(encode=lambda p: list(range(129)))
    model._model_generation_config = {}
    model._batch_model = SimpleNamespace(generate_stream=MagicMock())
    model._xavier = MLXXavierCache(contract(), {"address": "storage", "uid": "cache"})
    model._xavier.fetch = AsyncMock(return_value=([], 0))
    actor = SimpleNamespace(bind_cache_session=AsyncMock(return_value=True))
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=actor))
    session = CacheSessionTag("scoped", 0)
    stream = await model.async_generate(
        "prompt",
        {
            CACHE_SESSION_ARG: session,
            "cache_salt": "tenant",
            "stream": True,
            "max_tokens": 2,
        },
    )
    actor.bind_cache_session.assert_awaited_once_with(
        session.to_dict(), model._xavier.keys(list(range(128)), "tenant")
    )
    model._xavier.fetch.assert_awaited_once()
    await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [64, 65, 128, 129])
async def test_lifecycle_binds_mlx_native_prefix_under_pressure(length):
    from ...xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag
    from ..core import MLXModel

    tokens = list(range(length))
    c = contract()
    page = bytes(c.layer_nbytes * c.num_layers)
    prefix_pages = (length - 2) // c.block_size + 1
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierBytesCacheActor,
            (prefix_pages + 1) * len(page),
            address=pool.external_address,
        )
        client = MLXXavierCache(c, dict(address=actor.address, uid=actor.uid))
        # Exercise native key construction and real actor fetches without Metal.
        client.decode = Mock(return_value=[])
        await client.initialize()
        prefix_keys = client.keys(tokens[:-1], "tenant")
        other_keys = client.keys([999] * c.block_size, "other")
        incoming_keys = client.keys([1000] * c.block_size, "other")
        assert len(prefix_keys) == prefix_pages
        await actor.put(c.fingerprint, prefix_keys, [page] * prefix_pages)
        await actor.put(c.fingerprint, other_keys, [page])

        model = MLXModel.__new__(MLXModel)
        model.model_uid = "model"
        model._model = object()
        model._tokenizer = SimpleNamespace(encode=lambda p: tokens)
        model._model_generation_config = {}
        model._batch_model = SimpleNamespace(generate_stream=MagicMock())
        model._xavier = client
        session = CacheSessionTag("scoped", 0)
        stream = await model.async_generate(
            "prompt",
            {
                CACHE_SESSION_ARG: session,
                "cache_salt": "tenant",
                "stream": True,
                "max_tokens": 2,
            },
        )
        await stream.aclose()
        client.decode.assert_called_once_with([page] * prefix_pages, length - 1)
        assert await actor.update_cache_session(
            dict(session.to_dict(), revision=1, phase="waiting")
        )
        # Make the waiting prefix older than unrelated work, then exceed capacity.
        assert await actor.get(c.fingerprint, other_keys) == [page]
        assert await actor.put(c.fingerprint, incoming_keys, [page]) == [True]
        assert await client.fetch(tokens, cache_salt="tenant") == ([], length - 1)
        assert await actor.get(c.fingerprint, other_keys) == []

        # Retention remains soft: finishing makes the prefix evictable again.
        assert await actor.update_cache_session(
            dict(session.to_dict(), revision=2, phase="finished")
        )
        await actor.get(c.fingerprint, incoming_keys)
        await actor.put(c.fingerprint, other_keys, [page])
        assert (await client.fetch(tokens, cache_salt="tenant"))[1] < length - 1


@metal
@pytest.mark.asyncio
async def test_local_cached_remainder_bypasses_long_queue_only_in_its_scope(
    monkeypatch,
):
    from ..core import MLXBatchModel, MLXModel

    class Tokenizer:
        eos_token_ids = []

        def encode(self, text):
            return list(text.encode())

        def decode(self, tokens, **kwargs):
            return "".join(f"<{t}>" for t in tokens)

    monkeypatch.setattr(MLXBatchModel, "_batch_generators", {})
    monkeypatch.setattr(MLXBatchModel, "_lock", None)
    adapter = object.__new__(MLXModel)
    adapter.model_uid = "tiny"
    adapter._model = model()
    adapter._tokenizer = Tokenizer()
    adapter._model_generation_config = {}
    batch = adapter._batch_model = MLXBatchModel(
        adapter._model, adapter._tokenizer, prompt_cache_size=4
    )
    adapter._init_prefill({"prefill_admission": {"long_tokens": 64, "max_long": 1}})
    prompt = "a" * 128 + "b" * 12
    config = dict(
        max_tokens=4, prompt_cache_prefix_len=128, temperature=0, cache_salt="a"
    )
    other = None
    try:
        cold = await adapter.async_generate(prompt, dict(config))
        assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        async with adapter._admit_prefill("busy", 200, "c"):
            other = asyncio.create_task(
                adapter.async_generate(prompt, dict(config, cache_salt="b"))
            )
            async with asyncio.timeout(2):
                while not adapter.prefill_metrics()["waiting_long_prefills"]:
                    await asyncio.sleep(0)
            assert adapter.prefill_metrics()["waiting_long_prefills"] == 1
            stream = await adapter.async_generate(prompt, dict(config, stream=True))
            async with asyncio.timeout(5):
                chunks = [chunk async for chunk in stream]
            assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 128
            assert not other.done()
            assert cold["choices"][0]["text"] == "".join(
                chunk["choices"][0]["text"] for chunk in chunks
            )
        assert (await other)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert adapter.prefill_metrics()["pending_prefill_tokens"] == 0
    finally:
        tasks = [g["task"] for g in batch._batch_generators.values() if g["task"]]
        if other is not None:
            tasks.append(other)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
