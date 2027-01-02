# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
import xoscar as xo

from ...xavier.backends.torch.storage import XavierCacheActor
from ...xavier.contract import KVCacheContract
from ...xavier.tests.utils import mock_lmcache_backend
from ..xavier import CONFIG_ENV, configure_xavier


@pytest.fixture
def connector(monkeypatch):
    class Base:
        def __init__(self, args):
            self._metadata = None

        def get_connector_meta(self):
            return self._metadata

        def bind_connector_meta(self, metadata):
            self._metadata = metadata

    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.pyexecutor.kv_cache_connector",
        SimpleNamespace(KvCacheConnectorScheduler=Base, KvCacheConnectorWorker=Base),
    )
    name = "xinference.model.llm.trt_llm._test_connector"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "connector.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    yield module
    module.close_clients()


def test_pd_prefill_imports_history_and_still_pins_live_gpu_pages(
    monkeypatch, connector
):
    from ...xavier.backends.torch.prefix import pack_pages
    from ...xavier.prefix import prefix_keys
    from .. import gpu
    from ..cross_engine import canonical_trt_views
    from ..pd import XavierRequest

    c = KVCacheContract("a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 1, 2, 64, "bfloat16")
    tokens = tuple(range(130))
    state = XavierRequest("prefill", tokens, 12)
    source = torch.arange(3 * 2 * 2 * 128, dtype=torch.bfloat16).reshape(3, 2, 2, 128)
    seed = pack_pages(canonical_trt_views(source, c), [1], c)
    calls = []

    def rpc(method, *args):
        calls.append((method, args))
        if method == "pending_prefix":
            return 0
        if method == "exists":
            raise AssertionError("Publication must not wait for remote LMCache")
        if method == "put":
            assert all(type(page) is bytes for page in args[2])
            return [True] * len(args[1])

    main = SimpleNamespace(
        contract=c,
        config=dict(role="prefill", prefix_cache={}),
        pd_gpu=True,
        tensor_parallel_size=1,
        shared=None,
    )
    history = SimpleNamespace(
        contract=c,
        config=dict(shared_prefix=True),
        namespace=c.fingerprint,
        capacity_bytes=4 * c.num_layers * c.layer_nbytes,
        read_prefix=lambda keys: seed,
        rpc=rpc,
        tensor_parallel_size=1,
        shared=None,
    )
    monkeypatch.setattr(
        connector,
        "XavierClient",
        lambda config=None: main if config is None else history,
    )
    # A nonempty nested config activates only P's history adapter.
    main.config["prefix_cache"] = dict(shared_prefix=True)
    monkeypatch.setattr(connector, "request_state", lambda request: state)
    publications = []
    monkeypatch.setattr(
        gpu,
        "service",
        lambda: SimpleNamespace(rpc=lambda *args: publications.append(args)),
    )
    scheduler, worker = connector.XavierConnectorScheduler(
        None
    ), connector.XavierConnectorWorker(None)
    worker.pool = torch.zeros_like(source)
    request = SimpleNamespace(request_id=101, get_tokens=lambda beam: tokens)
    build = Mock(wraps=scheduler._keys)
    monkeypatch.setattr(scheduler, "_keys", build)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
    scheduler.update_state_after_alloc(request, [2, 0, 1])
    build.assert_called_once_with(list(tokens))
    output = SimpleNamespace(
        new_requests=[
            SimpleNamespace(
                request_id=101,
                new_block_ids=[],
                computed_position=0,
                num_scheduled_tokens=66,
            )
        ]
    )
    meta = scheduler.build_connector_meta(output)
    assert meta.loads == [(2, seed[0])]
    assert meta.pd_saves == [(state, [2, 0, 1])]
    assert meta.saves == list(zip(prefix_keys(list(tokens[:-1])), [2, 0]))
    worker.bind_connector_meta(meta)
    worker.start_load_kv(None)
    assert torch.equal(worker.pool[2], source[1])
    worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    assert publications == [("publish", 12, 101, [2, 0, 1])]
    assert state.registered and scheduler.request_finished(request, [2, 0, 1])
    assert ("record_import", (c.fingerprint, 1)) in calls
    assert any(method == "put" for method, _ in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("logical_dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("backend", ["native", "lmcache"])
async def test_two_instances_restore_owned_prefix_after_eviction(
    monkeypatch, connector, logical_dtype, backend
):
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 2, 4, 4, logical_dtype
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    options = {}
    storages = []
    if backend == "lmcache":
        config, storages = mock_lmcache_backend(monkeypatch)
        options["cache_backend"] = config
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor,
            2 * page_bytes,
            **options,
            address=pool.external_address,
            uid="trt-cache",
        )
        monkeypatch.setenv(
            CONFIG_ENV,
            json.dumps(
                {
                    "address": actor.address,
                    "uid": "trt-cache",
                    "contract": contract.to_dict(),
                }
            ),
        )
        a, b = [
            await asyncio.to_thread(connector.XavierConnectorScheduler, None)
            for _ in range(2)
        ]
        source, target = [
            await asyncio.to_thread(connector.XavierConnectorWorker, None)
            for _ in range(2)
        ]
        source_pool = torch.arange(384, dtype=getattr(torch, logical_dtype)).reshape(
            3, 2, 2, 32
        )
        target_pool = torch.zeros_like(source_pool)
        source.register_kv_caches(source_pool)
        target.register_kv_caches(target_pool)
        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(10)))
        assert await asyncio.to_thread(a.get_num_new_matched_tokens, request, 0) == (
            0,
            False,
        )
        a.update_state_after_alloc(request, [0, 1, 2])
        metadata = a.build_connector_meta(
            SimpleNamespace(
                new_requests=[
                    SimpleNamespace(
                        request_id=1,
                        new_block_ids=[0, 1, 2],
                        computed_position=0,
                        num_scheduled_tokens=10,
                    )
                ]
            )
        )
        source.bind_connector_meta(metadata)
        await asyncio.to_thread(
            source.wait_for_save, SimpleNamespace(synchronize=lambda: None)
        )
        # Uploads leave the engine thread; wait for this one to finish.
        assert await asyncio.to_thread(source._publisher.flush, 10)
        stats = await actor.get_stats()
        assert stats["stored_pages"] == 2
        assert stats["backend"] == backend
        request.request_id = 2
        request.get_tokens = lambda beam: [*range(10), 100]
        assert await asyncio.to_thread(b.get_num_new_matched_tokens, request, 0) == (
            8,
            False,
        )
        if storages:
            assert (await actor.get_stats())["backend_stats"]["l2_hits"] == 2
            storages[0].pages.clear()
        b.update_state_after_alloc(request, [2, 0, 1])
        # Remove source data and evict the shared pages after the admission query.
        expected = source_pool[:2].clone()
        source_pool.zero_()
        namespace = stats["namespace"]
        await actor.put(
            namespace,
            ["evict-a", "evict-b"],
            [torch.zeros(page_bytes, dtype=torch.uint8)] * 2,
        )
        metadata = b.build_connector_meta(
            SimpleNamespace(
                new_requests=[
                    SimpleNamespace(
                        request_id=2,
                        new_block_ids=[2, 0, 1],
                        computed_position=0,
                        num_scheduled_tokens=3,
                    )
                ]
            )
        )
        target.bind_connector_meta(metadata)
        await asyncio.to_thread(target.start_load_kv, None)
        assert torch.equal(target_pool[2], expected[0])
        assert torch.equal(target_pool[0], expected[1])
        assert not target_pool[1].any()
        assert (await actor.get_stats())["imported_pages"] == 2
        # Pending owned copies also share a budget: concurrent queries cannot
        # multiply the shared-cache capacity without a bound.
        b._pending[9] = (0, [expected[0].view(torch.uint8).flatten()] * 2)
        assert await asyncio.to_thread(b.get_num_new_matched_tokens, request, 0) == (
            0,
            False,
        )
        b._pending.clear()
        # Equal block tokens behind different causal prefixes must never match.
        assert a._keys(list(range(8)))[1] != a._keys([9, 8, 7, 6, 4, 5, 6, 7])[1]
        assert await asyncio.to_thread(b.get_num_new_matched_tokens, request, 1) == (
            0,
            False,
        )
        await xo.destroy_actor(actor)
        if storages:
            assert storages[0].closed and storages[0].stopped
        assert await asyncio.to_thread(b.get_num_new_matched_tokens, request, 0) == (
            0,
            False,
        )
        await asyncio.to_thread(connector.close_clients)
        for client in (a.client, b.client, source.client, target.client):
            assert not client._thread.is_alive() and client._loop.is_closed()


def test_bad_page_slots_cannot_address_another_requests_last_page(connector):
    worker = connector.XavierConnectorWorker.__new__(connector.XavierConnectorWorker)
    worker._history = None
    worker.pool = torch.zeros(2, 1, 2, 8, dtype=torch.float16)
    worker.bind_connector_meta(
        connector.XavierMetadata(loads=[(-1, torch.zeros(32, dtype=torch.uint8))])
    )
    with pytest.raises(ValueError, match="page slots"):
        worker.start_load_kv(None)
    assert not worker.pool.any()


@pytest.fixture
def prefix_scheduler(connector, monkeypatch):
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 1, 4, "float16"
    )
    client = SimpleNamespace(
        contract=contract,
        pd_gpu=False,
        capacity_bytes=4096,
        read_prefix=Mock(return_value=[]),
        config={},
        tensor_parallel_size=1,
        shared=None,
    )
    monkeypatch.setattr(connector, "XavierClient", lambda: client)
    return connector.XavierConnectorScheduler(None)


def test_prefix_lookup_leaves_last_token_and_respects_local_hits(prefix_scheduler):
    scheduler = prefix_scheduler
    read = scheduler.client.read_prefix
    read.side_effect = lambda keys: [torch.zeros(16, dtype=torch.uint8) for _ in keys]
    request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(12)))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (8, False)
    keys = scheduler._keys(list(range(12)))
    read.assert_called_once_with(keys[:2])
    assert scheduler.get_num_new_matched_tokens(request, 4) == (4, False)
    read.assert_called_with(keys[1:2])
    scheduler.request_finished(request, [])
    assert not scheduler._pending and not scheduler._prefixes


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "length,local,hits",
    [(3, 0, 0), (8, 0, 0), (9, 4, 1), (12, 4, 1), (12, 8, 0), (12, 1, 0)],
)
def test_prefix_keys_built_once_for_lookup_and_publication(
    prefix_scheduler, monkeypatch, shared, length, local, hits
):
    scheduler = prefix_scheduler
    scheduler.client.config["shared_prefix"] = shared
    tokens = list(range(length))
    request = SimpleNamespace(request_id=7, get_tokens=lambda _: tokens)
    expected = scheduler._keys(tokens)
    build = Mock(wraps=scheduler._keys)
    monkeypatch.setattr(scheduler, "_keys", build)
    scheduler.client.read_prefix.return_value = [b"page"] * hits
    assert scheduler.get_num_new_matched_tokens(request, local) == (hits * 4, False)
    slots = [3, 0, 2]
    scheduler.update_state_after_alloc(request, slots)
    if not hits:
        assert not scheduler._prefixes
    request.computed_position = local
    request.num_scheduled_tokens = length - local - hits * 4
    meta = scheduler.build_connector_meta(SimpleNamespace(new_requests=[request]))
    build.assert_called_once_with(tokens)
    assert meta.saves == list(zip(expected, slots))
    assert meta.loads == ([(slots[local // 4], b"page")] if hits else [])
    assert not scheduler._prefixes and not scheduler._allocations


def test_prefix_keys_follow_interleaved_allocations(prefix_scheduler):
    scheduler = prefix_scheduler
    tokens = list(range(9))
    first = SimpleNamespace(request_id=1, get_tokens=lambda _: tokens)
    second = SimpleNamespace(request_id=2, get_tokens=lambda _: list(range(10, 19)))
    for request in (first, second):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    # Mutating a prompt after a miss cannot publish stale keys.
    tokens[0] = 99
    for request in (second, first):
        scheduler.update_state_after_alloc(request, [0, 1, 2])
        request.computed_position, request.num_scheduled_tokens = 0, 9
    meta = scheduler.build_connector_meta(SimpleNamespace(new_requests=[first, second]))
    assert [key for key, _ in meta.saves] == scheduler._keys(tokens) + scheduler._keys(
        second.get_tokens(0)
    )
    assert not scheduler._prefixes


def test_changed_admitted_prefix_releases_pin(prefix_scheduler):
    scheduler = prefix_scheduler
    scheduler.client.shared = object()
    scheduler.client.pin_sharded_prefix = Mock(return_value=(1, "ticket", None))
    scheduler.client.release = Mock()
    tokens = list(range(8))
    request = SimpleNamespace(request_id=1, get_tokens=lambda _: tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (4, False)
    scheduler.client.pin_sharded_prefix.assert_called_once_with(
        scheduler._keys(tokens)[:1]
    )
    # Reassigning slots for the same admission must keep its pin valid.
    scheduler.update_state_after_alloc(request, [2, 3])
    scheduler.update_state_after_alloc(request, [0, 1])
    scheduler.client.release.assert_not_called()
    tokens[0] = 99
    with pytest.raises(ValueError, match="prompt changed"):
        scheduler.update_state_after_alloc(request, [0, 1])
    scheduler.request_finished(request, [])
    scheduler.client.release.assert_called_once_with("ticket")
    assert not scheduler._prefixes and not scheduler._pending


def test_pd_history_miss_cannot_rebind_the_prompt(
    prefix_scheduler, connector, monkeypatch
):
    from ..pd import XavierRequest

    scheduler = prefix_scheduler
    scheduler.client.pd_gpu = True
    scheduler._history = scheduler.client
    tokens = list(range(9))
    state = XavierRequest("prefill", tuple(tokens), 12)
    monkeypatch.setattr(connector, "request_state", lambda _: state)
    request = SimpleNamespace(request_id=1, get_tokens=lambda _: tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    tokens[0] = 99
    with pytest.raises(ValueError, match="P/D scheduler prompt differs"):
        scheduler.update_state_after_alloc(request, [0, 1, 2])
    assert not scheduler._allocations and not scheduler._prefixes
    assert not scheduler.request_finished(request, [])


def test_lookup_without_allocation_does_not_publish(prefix_scheduler):
    scheduler = prefix_scheduler
    request = SimpleNamespace(
        request_id=1,
        get_tokens=lambda _: list(range(9)),
        new_block_ids=[0, 1, 2],
        computed_position=0,
        num_scheduled_tokens=9,
    )
    scheduler.get_num_new_matched_tokens(request, 0)
    output = SimpleNamespace(new_requests=[request])
    assert not scheduler.build_connector_meta(output).saves
    assert not scheduler._prefixes
    scheduler.update_state_after_alloc(request, [])
    assert scheduler.build_connector_meta(output).saves == list(
        zip(scheduler._keys(request.get_tokens(0)), request.new_block_ids)
    )


@pytest.fixture
def tracked_prompt(prefix_scheduler):
    from .. import scale_in

    scheduler = prefix_scheduler
    scheduler._tracker = scale_in.PageTracker(scheduler.contract)
    return SimpleNamespace(
        request_id=1,
        get_tokens=lambda _: list(range(11)),
        new_tokens=list(range(11)),
        new_block_ids=[2, 0, 1],
        cache_salt=None,
        computed_position=0,
        num_scheduled_tokens=11,
    )


def test_tracker_continues_prompt_keys_during_decode(
    prefix_scheduler, tracked_prompt, monkeypatch
):
    from .. import scale_in

    scheduler, prompt = prefix_scheduler, tracked_prompt
    build = Mock(wraps=scale_in.build_block_key)
    monkeypatch.setattr(scale_in, "build_block_key", build)
    scheduler.get_num_new_matched_tokens(prompt, 0)
    scheduler.update_state_after_alloc(prompt, prompt.new_block_ids)
    meta = scheduler.build_connector_meta(
        SimpleNamespace(new_requests=[prompt], cached_requests=[])
    )
    keys = scheduler._keys(list(range(12)))
    assert meta.complete == meta.saves == [(keys[0], 2), (keys[1], 0)]
    build.assert_not_called()
    delta = SimpleNamespace(
        request_id=1, new_tokens=[11], new_block_ids=[], cache_salt=None
    )
    meta = scheduler.build_connector_meta(
        SimpleNamespace(new_requests=[], cached_requests=[delta])
    )
    assert meta.complete == [(keys[2], 1)]
    assert build.call_count == 1
    scheduler.request_finished(prompt, [])
    assert not scheduler._tracker.requests


@pytest.mark.parametrize("error", ["too few prompt blocks", "prompt changed"])
def test_failed_tracker_releases_admitted_prefix(
    prefix_scheduler, tracked_prompt, error
):
    scheduler, prompt = prefix_scheduler, tracked_prompt
    scheduler.client.shared = object()
    scheduler.client.pin_sharded_prefix = Mock(return_value=(1, "ticket", None))
    scheduler.client.release = Mock()
    assert scheduler.get_num_new_matched_tokens(prompt, 0) == (4, False)
    prompt.num_scheduled_tokens -= 4
    scheduler.update_state_after_alloc(prompt, prompt.new_block_ids)
    if error == "too few prompt blocks":
        prompt.new_block_ids = [2]
    else:
        prompt.new_tokens[0] = 99
    with pytest.raises(ValueError, match=error):
        scheduler.build_connector_meta(
            SimpleNamespace(new_requests=[prompt], cached_requests=[])
        )
    assert not scheduler._prefixes and not scheduler._pending
    assert not scheduler._allocations and not scheduler._tracker.requests
    scheduler.client.release.assert_called_once_with("ticket")
    scheduler.request_finished(prompt, [])
    scheduler.client.release.assert_called_once_with("ticket")


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "torch_dtype": "bfloat16",
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "hidden_size": 16,
                "max_position_embeddings": 1024,
            }
        )
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    return str(tmp_path)


def test_config_sets_versioned_native_pool_and_fingerprints(monkeypatch, checkpoint):
    monkeypatch.setenv(CONFIG_ENV, "")
    config = {"max_seq_len": 512}
    configure_xavier(checkpoint, config, {"address": "worker:123", "uid": "cache"})
    shared = json.loads(__import__("os").environ[CONFIG_ENV])
    assert shared["contract"]["block_size"] == 64
    assert shared["contract"]["logical_dtype"] == "bfloat16"
    assert config["disable_overlap_scheduler"] and not config["enable_chunked_prefill"]
    assert (
        config["kv_connector_config"]["connector_worker_class"]
        == "XavierConnectorWorker"
    )


@pytest.mark.parametrize("shared", [True, False])
def test_only_native_store_needs_read_pin_owner(monkeypatch, checkpoint, shared):
    monkeypatch.delenv(CONFIG_ENV, raising=False)
    cache = {"shared_prefix": shared}
    configure_xavier(checkpoint, {}, cache)
    assert ("owner" in cache) is not shared


@pytest.mark.parametrize(
    "options",
    [
        {"tensor_parallel_size": 2},
        {"dtype": "float16"},
        {"enable_chunked_prefill": True},
        {"disable_overlap_scheduler": False},
        {"speculative_config": {}},
        {"kv_cache_config": {"host_cache_size": 100}},
        {"kv_cache_config": {"enable_block_reuse": False}},
        {"kv_cache_config": {"tokens_per_block": 32}},
    ],
)
def test_incompatible_execution_options_are_rejected(checkpoint, options):
    with pytest.raises(ValueError):
        configure_xavier(checkpoint, options, {})


@pytest.mark.asyncio
async def test_trt_imports_foreign_shared_prefix_after_storage_eviction(
    connector, monkeypatch
):
    from ...xavier.backends.bytes.storage import XavierBytesCacheActor
    from ...xavier.backends.torch.prefix import pack_pages
    from ...xavier.prefix import prefix_keys
    from ..cross_engine import canonical_trt_views

    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 2, 4, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierBytesCacheActor,
            2 * page_bytes,
            address=pool.external_address,
            uid="cross-prefix",
        )
        await actor.configure(contract.to_dict())
        monkeypatch.setenv(
            CONFIG_ENV,
            json.dumps(
                dict(
                    address=actor.address,
                    uid="cross-prefix",
                    contract=contract.to_dict(),
                    shared_prefix=True,
                )
            ),
        )
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
        native = (
            torch.arange(3 * 2 * 2 * 32, dtype=torch.int32)
            .to(torch.bfloat16)
            .reshape(3, 2, 2, 32)
        )
        pages = pack_pages(canonical_trt_views(native, contract), [0, 1], contract)
        keys = prefix_keys(list(range(9)), 4)
        await actor.put(contract.fingerprint, keys, pages)
        request = SimpleNamespace(request_id=7, get_tokens=lambda beam: list(range(9)))
        assert await asyncio.to_thread(
            scheduler.get_num_new_matched_tokens, request, 0
        ) == (8, False)
        await actor.put(contract.fingerprint, prefix_keys([5] * 8, 4), pages)
        assert await actor.get(contract.fingerprint, keys) == []
        scheduler.update_state_after_alloc(request, [2, 0, 1])
        metadata = scheduler.build_connector_meta(
            SimpleNamespace(
                new_requests=[
                    SimpleNamespace(
                        request_id=7,
                        new_block_ids=[2, 0, 1],
                        computed_position=0,
                        num_scheduled_tokens=1,
                    )
                ]
            )
        )
        worker.register_kv_caches(torch.zeros_like(native))
        worker.bind_connector_meta(metadata)
        await asyncio.to_thread(worker.start_load_kv, None)
        assert (
            pack_pages(canonical_trt_views(worker.pool, contract), [2, 0], contract)
            == pages
        )
        await asyncio.to_thread(
            worker.wait_for_save, SimpleNamespace(synchronize=lambda: None)
        )
        assert await actor.get(contract.fingerprint, keys) == pages
        scheduler.client.close()
        worker.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [128, 200])
@pytest.mark.parametrize("local_pages", [0, 32])
async def test_shared_prefix_gap_stops_admission_before_later_read_batch(
    connector, monkeypatch, capacity, local_pages
):
    from ...xavier.backends.bytes.storage import XavierBytesCacheActor
    from ...xavier.backends.torch.prefix import pack_pages
    from ...xavier.prefix import prefix_keys
    from ..cross_engine import canonical_trt_views

    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 1, 64, "bfloat16"
    )
    tokens = list(range(256 * contract.block_size + 1))
    keys = prefix_keys(tokens, contract.block_size)
    source = (
        torch.arange(257, dtype=torch.bfloat16)[:, None, None, None]
        .expand(257, 1, 2, 64)
        .contiguous()
    )
    pages = pack_pages(
        canonical_trt_views(source, contract), list(range(256)), contract
    )
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierBytesCacheActor,
            capacity * contract.num_layers * contract.layer_nbytes,
            address=pool.external_address,
            uid="gap-prefix",
        )
        await actor.configure(contract.to_dict())
        # Normal 128-page publication batches leave a hole after a retained head.
        for start in (0, 128):
            await actor.put(
                contract.fingerprint,
                keys[start : start + 128],
                pages[start : start + 128],
            )
        retained_head = capacity - 128
        assert len(await actor.get(contract.fingerprint, keys[:128])) == retained_head
        assert len(await actor.get(contract.fingerprint, keys[128:])) == 128
        monkeypatch.setenv(
            CONFIG_ENV,
            json.dumps(
                dict(
                    address=actor.address,
                    uid="gap-prefix",
                    contract=contract.to_dict(),
                    shared_prefix=True,
                )
            ),
        )
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
        reads = []
        original_rpc = scheduler.client.rpc

        def rpc(method, *args):
            if method == "get":
                reads.append(args[1])
            return original_rpc(method, *args)

        scheduler.client.rpc = rpc
        assert (
            await asyncio.to_thread(scheduler.client.read_prefix, keys)
            == pages[:retained_head]
        )
        assert reads == [keys[:128]]
        reads.clear()
        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: tokens)
        expected_pages = max(retained_head - local_pages, 0)
        computed = local_pages * contract.block_size
        assert await asyncio.to_thread(
            scheduler.get_num_new_matched_tokens, request, computed
        ) == (expected_pages * contract.block_size, False)
        assert reads == [keys[local_pages : local_pages + 128]]
        # Imported pages retain their original logical positions despite shuffled slots.
        slots = list(reversed(range(257)))
        scheduler.update_state_after_alloc(request, slots)
        metadata = scheduler.build_connector_meta(
            SimpleNamespace(
                new_requests=[
                    SimpleNamespace(
                        request_id=1,
                        new_block_ids=slots,
                        computed_position=computed,
                        num_scheduled_tokens=len(tokens)
                        - computed
                        - expected_pages * contract.block_size,
                    )
                ]
            )
        )
        imported_slots = slots[local_pages : local_pages + expected_pages]
        assert [slot for slot, _ in metadata.loads] == imported_slots
        assert [page for _, page in metadata.loads] == pages[
            local_pages : local_pages + expected_pages
        ]
        worker.register_kv_caches(torch.zeros_like(source))
        worker.bind_connector_meta(metadata)
        await asyncio.to_thread(worker.start_load_kv, None)
        if imported_slots:
            assert (
                pack_pages(
                    canonical_trt_views(worker.pool, contract), imported_slots, contract
                )
                == pages[local_pages:retained_head]
            )
        untouched = sorted(set(slots) - set(imported_slots))
        assert torch.count_nonzero(worker.pool[untouched]) == 0
        scheduler.client.close()
        worker.client.close()


@pytest.mark.parametrize("shared_prefix", [False, True])
def test_shared_prefix_save_avoids_discarded_native_cpu_copies(
    connector, monkeypatch, shared_prefix
):
    from ...xavier.backends.torch.prefix import pack_pages
    from ...xavier.prefix import prefix_keys
    from ..cross_engine import canonical_trt_views

    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 2, 4, 4, "bfloat16"
    )
    native = (
        torch.arange(3 * 2 * 2 * 32, dtype=torch.int32)
        .to(torch.bfloat16)
        .reshape(3, 2, 2, 32)
    )
    slots = [2, 0]
    expected = pack_pages(canonical_trt_views(native, contract), slots, contract)
    keys = prefix_keys(list(range(8)), 4)
    published = []
    worker = connector.XavierConnectorWorker.__new__(connector.XavierConnectorWorker)
    worker._history = None
    worker.contract = contract
    worker.pool = native
    worker._metadata = connector.XavierMetadata(saves=list(zip(keys, slots)))

    def rpc(method, namespace, out_keys=None, *args):
        if method == "eviction_count":
            return 0
        if method == "exists":
            return 0
        pages, *start = args
        published.append((out_keys, pages))
        return [True] * len(out_keys)

    worker.client = SimpleNamespace(
        config={"shared_prefix": shared_prefix},
        namespace=contract.fingerprint,
        capacity_bytes=3 * contract.num_layers * contract.layer_nbytes,
        rpc=rpc,
        tensor_parallel_size=1,
        pages=lambda: None,
        evictions=lambda: None,
    )
    worker.rank = 0
    worker._publisher = None
    worker._hints = connector._StoredHints(16)
    copies = []
    original_cpu = torch.Tensor.cpu

    def cpu(tensor, *args, **kwargs):
        copies.append(tuple(tensor.shape))
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    if not shared_prefix:
        # Native pages are staged with one copy each, then uploaded off-thread.
        assert worker._publisher.flush(10)
        worker._publisher.close()
    assert len(copies) == (1 if shared_prefix else 0)
    assert published[0][0] == keys
    if shared_prefix:
        assert published[0][1] == expected
    else:
        assert all(
            torch.equal(page, native[slot].view(torch.uint8).reshape(-1))
            for page, slot in zip(published[0][1], slots)
        )


@pytest.mark.parametrize("oom", [False, True])
def test_shared_prefix_publication_bounds_bytes_and_contains_pack_failure(
    connector, monkeypatch, oom
):
    from ...xavier.backends.torch import prefix
    from .. import cross_engine

    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 20, 32, 128, 64, "bfloat16"
    )
    worker = connector.XavierConnectorWorker.__new__(connector.XavierConnectorWorker)
    worker._history = None
    worker.contract = contract
    worker.pool = torch.zeros(3)
    keys = [f"{i:064x}" for i in range(3)]
    worker._metadata = connector.XavierMetadata(saves=list(zip(keys, range(3))))
    published, batches = [], []
    worker.client = SimpleNamespace(
        config={"shared_prefix": True},
        namespace=contract.fingerprint,
        capacity_bytes=3 * contract.num_layers * contract.layer_nbytes,
        rpc=lambda method, *args: 0 if method == "exists" else published.append(args),
    )
    monkeypatch.setattr(cross_engine, "canonical_trt_views", lambda *args: {})

    def pack(views, slots, c):
        batches.append(slots)
        assert len(slots) * c.num_layers * c.layer_nbytes <= 32 * 1024**2
        if oom:
            raise torch.cuda.OutOfMemoryError("snapshot allocation failed")
        return [b"page"] * len(slots)

    monkeypatch.setattr(prefix, "pack_pages", pack)
    worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    assert batches == ([[0]] if oom else [[0], [1], [2]])
    assert len(published) == (0 if oom else 3)


@pytest.fixture
def shared_worker(connector, monkeypatch):
    from ...xavier.backends.bytes.storage import XavierBytesCacheActor

    def create(capacity=6, blocks=7):
        c = KVCacheContract(
            "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 1, 64, "bfloat16"
        )
        store = XavierBytesCacheActor(capacity * c.num_layers * c.layer_nbytes)
        store.configure(c.to_dict())
        client = SimpleNamespace(
            contract=c,
            config={"shared_prefix": True},
            pd_gpu=False,
            namespace=c.fingerprint,
            capacity_bytes=store.capacity_bytes,
            rpc=lambda method, *args: getattr(store, method)(*args),
            pages=lambda: None,
        )
        monkeypatch.setattr(connector, "XavierClient", lambda: client)
        worker = connector.XavierConnectorWorker(None)
        native = (
            torch.arange(blocks, dtype=torch.bfloat16)[:, None, None, None]
            .expand(blocks, 1, 2, 64)
            .contiguous()
        )
        worker.register_kv_caches(native)
        return worker, store

    return create


@pytest.mark.parametrize("cached", [0, 1, 3])
def test_burst_shared_prefix_publication_deduplicates_and_skips_cached_pages(
    connector, shared_worker, monkeypatch, cached
):
    from ...xavier.backends.torch import prefix
    from ..cross_engine import canonical_trt_views

    worker, store = shared_worker()
    scheduler = connector.XavierConnectorScheduler(None)
    requests = [
        SimpleNamespace(request_id=i, get_tokens=lambda beam, tokens=t: tokens)
        for i, t in enumerate((list(range(129)), list(range(64)) + [7] * 65))
    ]
    for request, slots in zip(requests, ([0, 1], [2, 3])):
        scheduler.update_state_after_alloc(request, slots)
    meta = scheduler.build_connector_meta(
        SimpleNamespace(
            new_requests=[
                SimpleNamespace(
                    request_id=i,
                    new_block_ids=slots,
                    computed_position=0,
                    num_scheduled_tokens=129,
                )
                for i, slots in enumerate(([0, 1], [2, 3]))
            ]
        )
    )
    assert len(meta.saves) == 4 and meta.saves[0][0] == meta.saves[2][0]
    keys = [meta.saves[i][0] for i in (0, 1, 3)]
    expected = prefix.pack_pages(
        canonical_trt_views(worker.pool, worker.contract), [0, 1, 3], worker.contract
    )
    store.put(worker.client.namespace, keys[:cached], expected[:cached])
    copied = []
    pack = prefix.pack_pages

    def capture(views, slots, c):
        copied.extend(slots)
        return pack(views, slots, c)

    monkeypatch.setattr(prefix, "pack_pages", capture)
    worker.bind_connector_meta(meta)
    worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    assert copied == [0, 1, 3][cached:]
    assert store.get(worker.client.namespace, keys) == expected
    # The duplicate key must use the first request's slot, not slot 2.
    assert store.get(
        worker.client.namespace, scheduler._keys(list(requests[1].get_tokens(0)))
    ) == [expected[0], expected[2]]
    copied.clear()
    worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    assert not copied


def test_trt_batched_prefix_publication_preserves_heads_and_capacity(
    connector, shared_worker
):
    from ...xavier.prefix import prefix_keys

    worker, store = shared_worker(capacity=140, blocks=130)
    c = worker.contract
    keys = prefix_keys(list(range(129 * 64)))
    worker.bind_connector_meta(
        connector.XavierMetadata(saves=list(zip(keys, range(129))))
    )
    worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    assert len(store.get(c.fingerprint, keys)) == 129
    others = prefix_keys([7] * (20 * 64))
    store.put(c.fingerprint, others, [bytes(c.num_layers * c.layer_nbytes)] * 20)
    assert len(store.get(c.fingerprint, keys)) == 120
    limited, small = shared_worker(capacity=2)
    limited.bind_connector_meta(
        connector.XavierMetadata(saves=list(zip(keys[:5], range(5))))
    )
    limited.wait_for_save(SimpleNamespace(synchronize=lambda: None))
    assert len(small.get(c.fingerprint, keys[:5])) == 2


def test_trt_parallel_save_batches_use_full_canonical_page_size(connector, monkeypatch):
    from ...xavier.backends.bytes.fragments import select_fragment
    from ...xavier.backends.bytes.storage import XavierBytesCacheActor
    from ...xavier.backends.torch.prefix import pack_pages
    from ...xavier.parallel import ParallelKV
    from .. import compat
    from ..cross_engine import canonical_trt_views

    c = KVCacheContract("a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 2, 4, 64, "bfloat16")
    plan = ParallelKV(2, 2)
    store = XavierBytesCacheActor(12 * c.num_layers * c.layer_nbytes)
    store.configure(c.to_dict())
    keys = [f"{i:064x}" for i in range(4)]
    batches = []

    def rpc(method, *args):
        if method == "put_fragment":
            batches.append((args[3], len(args[6])))
        return getattr(store, method)(*args)

    client = SimpleNamespace(
        contract=c,
        parallel=plan,
        namespace=c.fingerprint,
        config={"shared_prefix": True, "uid": "test-cache", "writer": "replica"},
        capacity_bytes=store.capacity_bytes,
        pd_gpu=False,
        pages=lambda: None,
        rpc=rpc,
    )
    monkeypatch.setattr(connector, "XavierClient", lambda: client)
    monkeypatch.setattr(compat, "initialize_pd_connector", lambda: None)
    expected = []
    for rank in range(plan.size):
        monkeypatch.setattr(connector, "_local_rank", lambda: rank)
        worker = connector.XavierConnectorWorker(None)
        local = worker.contract
        native = (
            (torch.arange(4, dtype=torch.bfloat16) + 10 * rank)[:, None, None, None]
            .expand(
                4,
                local.num_layers,
                2,
                local.block_size * local.num_kv_heads * local.head_dim,
            )
            .contiguous()
        )
        worker.register_kv_caches(native)
        worker.bind_connector_meta(
            connector.XavierMetadata(saves=list(zip(keys, range(4))))
        )
        worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
        assert store.exists(c.fingerprint, keys) == (
            len(keys) if rank == plan.size - 1 else 0
        )
        expected.append(
            (
                worker._coverage,
                pack_pages(canonical_trt_views(native, local), list(range(4)), local),
            )
        )
    assert batches == [(rank, 2) for rank in range(4) for _ in range(2)]
    complete = store.get(c.fingerprint, keys)
    for coverage, local_pages in expected:
        assert [select_fragment(page, c, coverage) for page in complete] == local_pages


@pytest.mark.parametrize("cached", [6, 65])
def test_trt_large_shared_reads_are_byte_bounded_and_stop_at_a_gap(connector, cached):
    c = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 28, 8, 128, 64, "bfloat16"
    )
    client = connector.XavierClient.__new__(connector.XavierClient)
    client.contract = c
    client.config = {"shared_prefix": True}
    client.namespace = c.fingerprint
    keys = [f"{i:064x}" for i in range(65)]
    page_bytes = c.num_layers * c.layer_nbytes
    page = bytes(page_bytes)
    reads = []

    def rpc(method, namespace, batch):
        assert method == "get" and len(batch) * page_bytes <= 32 * 1024**2
        start = keys.index(batch[0])
        reads.append(batch)
        return [page] * max(0, min(len(batch), cached - start))

    client.rpc = rpc
    assert client.read_prefix(keys) == [page] * cached
    assert len(reads) == (2 if cached == 6 else 17)


@pytest.mark.asyncio
async def test_lifecycle_binds_connector_keys_before_lazy_stream(monkeypatch):
    from ...xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag
    from ...xavier.contract import build_prefix_keys
    from ..core import TRTLLMModel

    c = KVCacheContract("a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 2, 4, 4, "bfloat16")
    tokens = list(range(10))
    model = TRTLLMModel.__new__(TRTLLMModel)
    model._engine = SimpleNamespace(generate_async=Mock())
    model._pd = None
    model._xavier_cache_config = {
        "address": "storage",
        "uid": "cache",
        "contract": c.to_dict(),
    }
    model._sampling_params = Mock(return_value=(tokens, object()))
    actor = SimpleNamespace(bind_cache_session=AsyncMock(return_value=True))
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=actor))
    session = CacheSessionTag("scoped", 0)
    stream = await model.async_generate(
        "prompt", {CACHE_SESSION_ARG: session, "stream": True}
    )
    actor.bind_cache_session.assert_awaited_once_with(
        session.to_dict(), [key.digest for key in build_prefix_keys(c, tokens)]
    )
    model._engine.generate_async.assert_not_called()
    await stream.aclose()
