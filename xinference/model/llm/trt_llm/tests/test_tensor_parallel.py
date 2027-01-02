# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import xoscar as xo

from ...xavier.backends.torch.storage import XavierCacheActor
from ...xavier.contract import KVCacheContract
from ..compat import prepare_runtime, supports_tensor_parallel, validate_runtime_version
from ..xavier import CONFIG_ENV, WORKER_CONFIG_ENV, configure_xavier

NEW = "1.4.0rc3"


@pytest.fixture
def connector(monkeypatch):
    monkeypatch.setattr(
        "xinference.model.llm.trt_llm.compat.initialize_pd_connector", lambda: None
    )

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
    name = "xinference.model.llm.trt_llm._test_tp_connector"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "connector.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    yield module
    module.close_clients()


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


@pytest.mark.parametrize("version", [NEW, "1.4.0", "1.4.2"])
def test_parallel_runtime_versions_are_accepted(version):
    assert supports_tensor_parallel(version)
    validate_runtime_version({}, version)
    validate_runtime_version({"_xavier_cache_config": {}}, version)


@pytest.mark.parametrize(
    "config",
    [
        {"_xavier_cache_config": {"role": "prefill"}},
        {"_xavier_cache_config": {"heterogeneous": True}},
        {"_nixl_config": {"role": "decode"}},
        {
            "kv_connector_config": {
                "connector_module": "xinference.model.llm.trt_llm.connector"
            }
        },
    ],
)
def test_pd_accepts_the_mpi_worker_runtime(config):
    validate_runtime_version(config, NEW)


@pytest.mark.parametrize("version", ["1.4.0rc2", "1.5.0", "1.3.0"])
def test_tensor_parallelism_requires_the_parallel_runtime(monkeypatch, version):
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    if version == "1.5.0":
        with pytest.raises(ValueError, match="requires"):
            validate_runtime_version({}, version)
    with pytest.raises(ValueError, match="tensor parallelism requires"):
        prepare_runtime({"tensor_parallel_size": 2}, engine_version=version)


def test_tensor_parallel_runtime_spawns_rank_workers(monkeypatch):
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    prepare_runtime({"tensor_parallel_size": 2}, engine_version=NEW)
    assert "TLLM_WORKER_USE_SINGLE_PROCESS" not in os.environ
    prepare_runtime({}, engine_version=NEW)
    assert os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] == "1"
    prepare_runtime({"pipeline_parallel_size": 2}, engine_version=NEW)
    assert "TLLM_WORKER_USE_SINGLE_PROCESS" not in os.environ
    for options in (
        {"tensor_parallel_size": 0},
        {"pipeline_parallel_size": 0},
        {"context_parallel_size": 2},
    ):
        with pytest.raises(ValueError):
            prepare_runtime(options, engine_version=NEW)


def test_ordinary_xavier_shards_the_contract_per_rank(monkeypatch, checkpoint):
    monkeypatch.delenv(WORKER_CONFIG_ENV, raising=False)
    config = {"tensor_parallel_size": 2, "max_seq_len": 512}
    cache = {"address": "worker:123", "uid": "cache"}
    configure_xavier(checkpoint, config, cache, engine_version=NEW)
    shared = json.loads(os.environ[WORKER_CONFIG_ENV])
    assert shared == json.loads(os.environ[CONFIG_ENV])
    assert shared["tensor_parallel_size"] == 2
    assert shared["contract"]["num_kv_heads"] == 1
    assert cache["contract"]["num_kv_heads"] == 1
    assert config["kv_cache_config"]["host_cache_size"] == 0
    # A TP1 relaunch in the same process must not inherit the rank config.
    configure_xavier(checkpoint, {}, {"address": "a", "uid": "b"}, engine_version=NEW)
    assert WORKER_CONFIG_ENV not in os.environ
    assert json.loads(os.environ[CONFIG_ENV])["contract"]["num_kv_heads"] == 2


@pytest.mark.parametrize(
    "options, cache, version, match",
    [
        ({"tensor_parallel_size": 2}, {}, "1.2.1", "TP>1"),
        ({}, {"scale_in_path": "/tmp/handoff"}, "1.2.1", "replica handoff"),
        ({"tensor_parallel_size": 3}, {}, NEW, "divisible"),
        ({"context_parallel_size": 2}, {}, NEW, "CP=1"),
        ({"kv_cache_config": {"host_cache_size": 1}}, {}, NEW, "offload"),
    ],
)
def test_unsupported_parallel_xavier_options(
    monkeypatch, checkpoint, options, cache, version, match
):
    monkeypatch.setattr(
        "xinference.model.llm.xavier.transport.gpu_pool_options", lambda *_: None
    )
    with pytest.raises(ValueError, match=match):
        configure_xavier(checkpoint, options, cache, engine_version=version)


def _meta(request_id, blocks, computed, scheduled):
    return SimpleNamespace(
        new_requests=[
            SimpleNamespace(
                request_id=request_id,
                new_block_ids=blocks,
                computed_position=computed,
                num_scheduled_tokens=scheduled,
            )
        ]
    )


def _flushed(worker):
    return worker._publisher is None or worker._publisher.flush(10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,backend,expected_pages",
    [
        ("1.2.1", "native", 2),
        (NEW, "native", 2),
        (NEW, "lmcache", 2),
        (NEW, "lmcache", 1),
    ],
)
async def test_tensor_parallel_replicas_exchange_rank_shards(
    monkeypatch, tmp_path, connector, version, backend, expected_pages
):
    # TRT 1.4 maps the cache actor's shared-memory pages; older versions and
    # remote actors exchange the same pages through actor RPC.
    from ...xavier.backends.torch import shared_pages

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    # One rank holds one of two KV heads: 2 layers x K/V x 4 tokens x 1 head x 4.
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 1, 4, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    options = {}
    if backend == "lmcache":
        from ...xavier.tests.utils import mock_lmcache_backend

        options["cache_backend"], _ = mock_lmcache_backend(
            monkeypatch, cpu_bytes=2 * expected_pages * 4096
        )
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor,
            8 * page_bytes,
            address=pool.external_address,
            uid="trt-tp-cache",
            **options,
        )
        monkeypatch.delenv(CONFIG_ENV, raising=False)
        monkeypatch.setenv(
            WORKER_CONFIG_ENV,
            json.dumps(
                {
                    "address": actor.address,
                    "uid": "trt-tp-cache",
                    "contract": contract.to_dict(),
                    "tensor_parallel_size": 2,
                    "engine_version": version,
                    **({"read_timeout": 5} if backend == "lmcache" else {}),
                }
            ),
        )

        async def replica():
            scheduler = await asyncio.to_thread(
                connector.XavierConnectorScheduler, None
            )
            workers = []
            for rank in range(2):
                monkeypatch.setattr(connector, "_local_rank", lambda rank=rank: rank)
                worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
                worker.register_kv_caches(
                    torch.zeros(3, 2, 2, 16, dtype=torch.bfloat16)
                )
                workers.append(worker)
            return scheduler, workers

        (a, source), (b, target) = [await replica() for _ in range(2)]
        for rank, worker in enumerate(source):
            worker.pool.copy_(
                torch.arange(192, dtype=torch.bfloat16).reshape(3, 2, 2, 16)
                + 1000 * rank
            )
        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(10)))
        assert await asyncio.to_thread(a.get_num_new_matched_tokens, request, 0) == (
            0,
            False,
        )
        a.update_state_after_alloc(request, [0, 1, 2])
        metadata = a.build_connector_meta(_meta(1, [0, 1, 2], 0, 10))
        # Only rank 0 publishes first: half a page set is never a hit.
        source[0].bind_connector_meta(metadata)
        await asyncio.to_thread(
            source[0].wait_for_save, SimpleNamespace(synchronize=lambda: None)
        )
        assert await asyncio.to_thread(_flushed, source[0])
        request.request_id = 2
        request.get_tokens = lambda beam: [*range(10), 100]
        assert await asyncio.to_thread(b.get_num_new_matched_tokens, request, 0) == (
            0,
            False,
        )
        source[1].bind_connector_meta(metadata)
        await asyncio.to_thread(
            source[1].wait_for_save, SimpleNamespace(synchronize=lambda: None)
        )
        assert await asyncio.to_thread(_flushed, source[1])
        assert (await actor.get_stats())["stored_pages"] == 4
        # Republishing an already stored prefix copies nothing to the host.
        for worker in source:
            worker.bind_connector_meta(metadata)
            await asyncio.to_thread(
                worker.wait_for_save, SimpleNamespace(synchronize=lambda: None)
            )
            assert worker._publisher is None or worker._publisher.in_flight == 0
        assert (await actor.get_stats())["stored_pages"] == 4

        request.request_id = 3
        assert await asyncio.to_thread(b.get_num_new_matched_tokens, request, 0) == (
            expected_pages * 4,
            False,
        )
        store = actor  # Pinned pages survive eviction pressure before the copy.
        namespace = (await store.get_stats())["namespace"]
        await store.put(
            namespace,
            [f"evict-{i}" for i in range(8)],
            [torch.zeros(page_bytes, dtype=torch.uint8)] * 8,
        )
        b.update_state_after_alloc(request, [2, 0, 1])
        metadata = b.build_connector_meta(_meta(3, [2, 0, 1], 0, 3))
        assert [slot for slot, _, _, _ in metadata.shard_loads] == [2, 0][
            :expected_pages
        ]
        shared = version == NEW and backend == "native"
        assert all(
            (slots is not None) == shared for _, _, slots, _ in metadata.shard_loads
        )
        assert (await actor.get_stats())["backend_stats"].get("shared_memory") == (
            shared or None
        )
        assert not metadata.loads
        for worker in target:
            worker.bind_connector_meta(metadata)
            await asyncio.to_thread(worker.start_load_kv, None)
        for rank in range(2):
            expected = source[rank].pool
            assert torch.equal(target[rank].pool[2], expected[0])
            if expected_pages == 2:
                assert torch.equal(target[rank].pool[0], expected[1])
            else:
                assert not target[rank].pool[0].any()
            assert not target[rank].pool[1].any()
        # Imported pages are known to be stored: no host copy, no store RPC.
        stored = (await actor.get_stats())["stored_pages"]
        for worker in target:
            await asyncio.to_thread(
                worker.wait_for_save, SimpleNamespace(synchronize=lambda: None)
            )
            assert worker._publisher is None
        stats = await actor.get_stats()
        assert stats["stored_pages"] == stored
        assert stats["imported_pages"] == expected_pages  # Counted once per page.
        assert stats["active_handoffs"] == 1
        if backend == "lmcache":
            assert stats["backend_stats"]["l2_hits"] == 2 * expected_pages
        # The next scheduler step follows every rank's copy and drops the pin.
        b.build_connector_meta(SimpleNamespace(new_requests=[]))
        assert (await actor.get_stats())["active_handoffs"] == 0

        # A lookup whose request ends before allocation releases its pin too.
        request.request_id = 4
        assert (await asyncio.to_thread(b.get_num_new_matched_tokens, request, 0))[
            0
        ] in (0, expected_pages * 4)
        b.request_finished(request, [])
        assert (await actor.get_stats())["active_handoffs"] == 0
        await asyncio.to_thread(connector.close_clients)


@pytest.mark.asyncio
async def test_cancelled_lmcache_read_does_not_pin_shards(monkeypatch):
    from ...xavier.tests.utils import mock_lmcache_backend

    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = XavierCacheActor(8192, cache_backend=backend)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 4, 4, "bfloat16"
    )
    namespace = actor.configure(contract.to_dict(), {"layout": "layer_first"})
    page = torch.zeros(contract.layer_nbytes, dtype=torch.uint8)
    keys = ["rank-0", "rank-1"]
    assert actor.put(namespace, keys, [page, page]) == [True, True]
    staged = asyncio.Event()
    finish = asyncio.Event()
    prefetch = actor._store.prefetch
    batches = []

    async def wait_after_prefetch(keys):
        batches.append(keys)
        ready = await prefetch(keys)
        if len(batches) == 2:
            staged.set()
            await finish.wait()
        return ready

    monkeypatch.setattr(actor._store, "prefetch", wait_after_prefetch)
    task = asyncio.create_task(
        actor.reserve_backend_prefix(namespace, keys, "ticket", "owner", 1)
    )
    try:
        await asyncio.wait_for(staged.wait(), 5)
        assert [len(batch) for batch in batches] == [1, 1]
        assert len(actor._store.leases) == 1
        actor.release_handoff("ticket")
        finish.set()
        assert await task is None
        assert actor.get_stats()["active_handoffs"] == 0
        assert not actor._store.leases
        with pytest.raises(ValueError, match="no longer pinned"):
            actor.get_pinned(namespace, keys, "ticket")
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        await actor.__pre_destroy__()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["other_pin", "missing_shard", "timeout"])
async def test_lmcache_retains_complete_groups_before_staging_stops(monkeypatch, limit):
    from ...xavier.tests.utils import mock_lmcache_backend

    # The missing shard case starts with two groups per batch, so the actor
    # must retry the leading group of a failed batch.
    capacity = 32 if limit == "missing_shard" else 4
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=capacity * 4096)
    actor = XavierCacheActor(capacity * 4096, cache_backend=backend)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 4, 4, "bfloat16"
    )
    namespace = actor.configure(contract.to_dict(), {"layout": "layer_first"})
    keys = [f"shard-{i}" for i in range(6)]
    pages = [
        torch.full((contract.layer_nbytes,), i + 1, dtype=torch.uint8)
        for i in range(len(keys))
    ]
    try:
        assert all(actor.put(namespace, keys, pages))
        if limit == "other_pin":
            assert (
                await actor.reserve_backend_prefix(
                    namespace, keys[4:], "other", "owner", 2
                )
                == 1
            )
        elif limit == "missing_shard":
            # Keep the directory hint while evicting one shard from L2.
            del storages[0].pages[actor._keys(namespace, keys[3:4])[0]]
        else:
            actor._backend_options["read_timeout"] = 0.5
            prefetch = actor._store.prefetch
            second_group = actor._keys(namespace, keys[2:4])

            async def slow_prefetch(batch):
                if batch == second_group:
                    await asyncio.Event().wait()
                return await prefetch(batch)

            monkeypatch.setattr(actor._store, "prefetch", slow_prefetch)

        assert (
            await actor.reserve_backend_prefix(
                namespace, keys[:4], "ticket", "owner", 2
            )
            == 1
        )
        pinned = actor.get_pinned(namespace, keys[:2], "ticket")
        assert torch.equal(torch.stack(pinned), torch.stack(pages[:2]))
        with pytest.raises(ValueError, match="no longer pinned"):
            actor.get_pinned(namespace, keys[4:], "ticket")
        assert actor.get_stats()["backend_stats"]["timeouts"] == (limit == "timeout")
        actor.release_handoff("ticket")
        with pytest.raises(ValueError, match="no longer pinned"):
            actor.get_pinned(namespace, keys[:2], "ticket")
        assert set(actor._store.leases) == (
            {"other"} if limit == "other_pin" else set()
        )
    finally:
        await actor.__pre_destroy__()


def test_publication_is_bounded_and_survives_store_failures(connector):
    calls = []

    def rpc(method, namespace, keys=None, pages=None):
        if method == "eviction_count":
            return 0
        if method == "exists":
            # "e" is already stored by another replica.
            return int(keys[0] == "e")
        calls.append((keys, [bytes(page) for page in pages]))
        if len(calls) == 1:
            raise RuntimeError("store unavailable")
        return [True] * len(keys)

    pool = torch.arange(24, dtype=torch.bfloat16).reshape(3, 1, 2, 4)
    page_bytes = pool[0].numel() * pool.element_size()
    publisher = connector._Publisher(
        SimpleNamespace(rpc=rpc, namespace="ns"), budget=2 * page_bytes
    )
    try:
        # Only two pages fit; the third is skipped instead of blocking TRT.
        assert publisher.submit(pool, [("a", 2), ("b", 0), ("c", 1)]) == 2
        assert publisher.flush(10)
        assert publisher.submit(pool, [("d", 1)]) == 1
        assert publisher.flush(10)
        assert publisher.submit(pool, [("e", 0), ("f", 2)]) == 2
        assert publisher.flush(10)
    finally:
        publisher.close()
    assert [keys for keys, _ in calls] == [["a", "b"], ["d"], ["f"]]
    assert calls[1][1] == [bytes(pool[1].view(torch.uint8).reshape(-1))]


@pytest.mark.parametrize(
    "version, devices, expected", [(NEW, 4, 4), ("1.2.1", 4, None), (NEW, 1, None)]
)
def test_tensor_parallel_defaults_to_allocated_gpus(
    monkeypatch, version, devices, expected
):
    from .. import core

    seen = {}

    class Stop(Exception):
        pass

    def configure(config, **kwargs):
        seen.update(config)
        raise Stop

    monkeypatch.setattr(core.importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr("xinference.utils.cuda_count", lambda: devices)
    monkeypatch.setattr(
        "xinference.model.llm.trt_llm.compat.prepare_runtime", configure
    )
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm", SimpleNamespace(LLM=SimpleNamespace)
    )
    model = core.TRTLLMModel.__new__(core.TRTLLMModel)
    model._model_config = {"max_seq_len": 128}
    model._engine = model._pd = None
    model._requests = {}
    model._cache_enabled = False
    model.model_path = "/model"
    model.model_family = SimpleNamespace(context_length=128)
    model.prepare_parse_reasoning_content = lambda *args: None
    with pytest.raises(Stop):
        model.load()
    assert seen.get("tensor_parallel_size") == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_staged_publication_copies_pages_after_the_engine_stream(connector, tmp_path):
    from ...xavier.backends.torch.shared_pages import SharedPageArena

    pool = torch.arange(4 * 2048, dtype=torch.float32, device="cuda").reshape(4, 2048)
    page_bytes = pool[0].numel() * pool.element_size()
    arena = SharedPageArena(str(tmp_path), "pages", page_bytes, 4)
    allocated = {}

    def rpc(method, namespace, keys, *args):
        if method == "allocate_shared":
            slots = arena.allocate([hash(key) for key in keys], *args)
            allocated.update(zip(keys, slots))
            return slots
        assert method == "commit_shared"
        slots, ok = args
        assert ok
        return arena.commit([hash(key) for key in keys], slots)

    client = SimpleNamespace(
        namespace="ns",
        rpc=rpc,
        writer="w",
        pages=lambda: arena.pages,
        evictions=lambda: arena.evictions,
        writing=lambda delta: None,
    )
    writer = connector._StagedWriter(client, pool, budget=2 * page_bytes)
    try:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(50_000_000)  # A long forward pass still writing.
            pool[3].fill_(7)
        # Two rows: the third page is left to the synchronous fallback.
        assert writer.submit(pool, stream, [("a", 3), ("b", 1), ("c", 2)]) == 2
        # The engine reuses slot 3 right after; the staged copy keeps old bytes.
        with torch.cuda.stream(stream):
            pool[3].fill_(-1)
        assert writer.flush(30)
        expected = torch.full((2048,), 7, dtype=torch.float32)
        page = arena.pages[allocated["a"]].view(torch.float32)
        assert torch.equal(page, expected)
        assert torch.equal(
            arena.pages[allocated["b"]].view(torch.float32), pool[1].cpu()
        )
        assert len(arena.ready) == 2
    finally:
        writer.close()
        arena.pages = None


@pytest.mark.asyncio
async def test_a_page_evicted_by_another_writer_is_published_again(
    monkeypatch, tmp_path, connector
):
    from ...xavier.backends.torch import shared_pages

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        # The store holds a single page.
        actor = await xo.create_actor(
            XavierCacheActor, page_bytes, address=pool.external_address, uid="one"
        )
        monkeypatch.delenv(WORKER_CONFIG_ENV, raising=False)
        monkeypatch.setenv(
            CONFIG_ENV,
            json.dumps(
                {
                    "address": actor.address,
                    "uid": "one",
                    "contract": contract.to_dict(),
                    "engine_version": NEW,
                }
            ),
        )
        worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
        worker.register_kv_caches(torch.ones(2, 1, 2, 8, dtype=torch.bfloat16))
        assert worker.client.pages() is not None
        namespace = (await actor.get_stats())["namespace"]

        async def save():
            worker.bind_connector_meta(connector.XavierMetadata(saves=[("A", 1)]))
            await asyncio.to_thread(
                worker.wait_for_save, SimpleNamespace(synchronize=lambda: None)
            )
            return (await actor.get_stats())["stored_pages"]

        assert await save() == 1
        assert await save() == 1  # A known page is not copied again.
        # Another writer evicts A from the one-page store.
        await actor.put(namespace, ["B"], [torch.zeros(page_bytes, dtype=torch.uint8)])
        assert await actor.exists(namespace, ["A"]) == 0
        assert await save() == 3  # The stale hint is dropped; A is stored again.
        assert await actor.exists(namespace, ["A"]) == 1
        await asyncio.to_thread(connector.close_clients)


def test_failed_shared_writes_return_slots_only_after_draining(connector, tmp_path):
    from ...xavier.backends.torch.shared_pages import SharedPageArena

    arena = SharedPageArena(str(tmp_path), "pages", 4, 2)
    calls = []

    def rpc(method, namespace, *args):
        calls.append(method)
        if method == "allocate_shared":
            keys, writer = args
            return arena.allocate(keys, writer)
        if method == "commit_shared":
            keys, slots, ok = args
            if ok:
                return arena.commit(keys, slots)
            return arena.abort(keys, slots)
        assert method == "release_writer"
        return arena.release_writer(args[0])

    client = SimpleNamespace(
        namespace="ns",
        rpc=rpc,
        writer="w",
        pages=lambda: arena.pages,
        evictions=lambda: arena.evictions,
        writing=lambda delta: None,
    )

    def broken(index, target):
        raise RuntimeError("copy failed")

    # Drained copies: the writer gives the slot back at once.
    with pytest.raises(RuntimeError):
        connector._store_shared(client, ["a"], broken, lambda: None)
    assert calls[-1] == "commit_shared" and len(arena.free) == 2

    # A copy that may still be running keeps its slot reserved.
    def stuck():
        raise RuntimeError("device lost")

    with pytest.raises(RuntimeError):
        connector._store_shared(client, ["b"], broken, stuck)
    (spare,) = arena.free
    assert arena.allocate(["c"], "x") == [spare]
    assert arena.allocate(["d"], "x") == [None]
    # Only the writer's own release returns it.
    assert arena.release_writer("w") == 1
    arena.pages = None


def test_stored_hints_expire_on_eviction_and_age(connector, monkeypatch):
    hints = connector._StoredHints(limit=2, ttl=10)
    now = [100.0]
    monkeypatch.setattr(connector.time, "monotonic", lambda: now[0])
    hints.add(["a", "b"], 5)
    assert hints.unknown(["a", "b", "c"], 5) == ["c"]
    assert hints.unknown(["a"], 6) == ["a"]  # Any eviction invalidates it.
    hints.add(["a"], 6)
    now[0] += 11
    assert hints.unknown(["a"], 6) == ["a"]  # Too old.
    hints.add(["x", "y", "z"], 6)
    assert hints.unknown(["x", "y", "z"], 6) == ["x"]  # Bounded size.


@pytest.mark.asyncio
async def test_undrained_writes_keep_their_slots_after_client_shutdown(
    monkeypatch, tmp_path, connector
):
    from ...xavier.backends.torch import shared_pages

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        # A single slot: whoever reuses it would overwrite the stalled copy.
        actor = await xo.create_actor(
            XavierCacheActor, page_bytes, address=pool.external_address, uid="w"
        )
        config = {
            "address": actor.address,
            "uid": "w",
            "contract": contract.to_dict(),
            "engine_version": NEW,
        }
        first, second = [
            await asyncio.to_thread(connector.XavierClient, config) for _ in range(2)
        ]
        pending = []

        def deferred(index, target):
            pending.append(target)  # The copy has not run yet.

        def lost():
            raise RuntimeError("device lost")

        with pytest.raises(RuntimeError):
            await asyncio.to_thread(
                connector._store_shared, first, ["A"], deferred, lost
            )
        await asyncio.to_thread(first.close)
        # The first writer never confirmed its copy: its slot stays reserved.
        assert await asyncio.to_thread(
            second.rpc, "allocate_shared", second.namespace, ["B"], second.writer
        ) == [None]
        pending[0].fill_(7)  # The stalled copy lands harmlessly.
        await asyncio.to_thread(second.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["1.2.1", NEW])
async def test_admitted_pages_stay_pinned_for_a_slow_rank(
    monkeypatch, tmp_path, connector, version
):
    from ...xavier.backends.torch import shared_pages, storage

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        # Room for exactly the two shards of one page.
        actor = await xo.create_actor(
            XavierCacheActor, 2 * page_bytes, address=pool.external_address, uid="p"
        )
        monkeypatch.delenv(CONFIG_ENV, raising=False)
        monkeypatch.setenv(
            WORKER_CONFIG_ENV,
            json.dumps(
                {
                    "address": actor.address,
                    "uid": "p",
                    "contract": contract.to_dict(),
                    "tensor_parallel_size": 2,
                    "engine_version": version,
                }
            ),
        )
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        ranks = []
        for rank in range(2):
            monkeypatch.setattr(connector, "_local_rank", lambda rank=rank: rank)
            worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
            worker.register_kv_caches(torch.zeros(2, 1, 2, 8, dtype=torch.bfloat16))
            ranks.append(worker)
        namespace = (await actor.get_stats())["namespace"]
        key = scheduler._keys(list(range(4)))[0]
        shards = [f"{key}@tp{rank}" for rank in range(2)]
        await actor.put(
            namespace, shards, [torch.full((page_bytes,), 7, dtype=torch.uint8)] * 2
        )
        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(5)))
        assert await asyncio.to_thread(
            scheduler.get_num_new_matched_tokens, request, 0
        ) == (4, False)
        scheduler.update_state_after_alloc(request, [1, 0])
        metadata = scheduler.build_connector_meta(_meta(1, [1, 0], 0, 1))
        ranks[0].bind_connector_meta(metadata)
        await asyncio.to_thread(ranks[0].start_load_kv, None)
        # Rank 1 stalls past every handoff deadline while another replica
        # publishes; the admitted pages must not be evicted under it.
        later = time.monotonic() + 3600
        monkeypatch.setattr(storage.time, "monotonic", lambda: later)
        others = [f"other@tp{rank}" for rank in range(2)]
        await actor.put(
            namespace, others, [torch.full((page_bytes,), 99, dtype=torch.uint8)] * 2
        )
        ranks[1].bind_connector_meta(metadata)
        await asyncio.to_thread(ranks[1].start_load_kv, None)
        for worker in ranks:
            assert worker.pool[1].view(torch.uint8).unique().tolist() == [7]
        # The next scheduler step follows every rank's copy and releases.
        scheduler.build_connector_meta(SimpleNamespace(new_requests=[]))
        assert (await actor.get_stats())["active_handoffs"] == 0
        await asyncio.to_thread(connector.close_clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["1.2.1", NEW])
async def test_pins_survive_lost_rpcs_until_released(
    monkeypatch, tmp_path, connector, version
):
    from ...xavier.backends.torch import shared_pages

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        # Room for the two shards of one page.
        actor = await xo.create_actor(
            XavierCacheActor, 2 * page_bytes, address=pool.external_address, uid="r"
        )
        monkeypatch.delenv(CONFIG_ENV, raising=False)
        monkeypatch.setenv(
            WORKER_CONFIG_ENV,
            json.dumps(
                {
                    "address": actor.address,
                    "uid": "r",
                    "contract": contract.to_dict(),
                    "tensor_parallel_size": 2,
                    "engine_version": version,
                }
            ),
        )
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        client = scheduler.client
        namespace = (await actor.get_stats())["namespace"]
        key = scheduler._keys(list(range(4)))[0]
        page = torch.full((page_bytes,), 7, dtype=torch.uint8)
        await actor.put(namespace, [f"{key}@tp{r}" for r in range(2)], [page] * 2)
        real = client.rpc
        faults = {}

        def flaky(method, *args):
            queued = faults.get(method) or [None]
            fault = queued.pop(0)
            if fault == "before":
                raise TimeoutError(f"{method} did not reach the actor")
            result = real(method, *args)
            if fault == "after":
                raise TimeoutError(f"{method} reply was lost")
            return result

        monkeypatch.setattr(client, "rpc", flaky)

        async def pins():
            return (await actor.get_stats())["active_handoffs"]

        serial = iter(range(100))

        stored = []

        async def replace():
            others = [f"x{next(serial)}-{r}" for r in range(2)]
            stored[:] = others
            return await actor.put(namespace, others, [page] * 2)

        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(5)))

        async def admit():
            return await asyncio.to_thread(
                scheduler.get_num_new_matched_tokens, request, 0
            )

        # 1. The reserve reply is lost: a miss, and the pin is released.
        faults["reserve_shared" if version == NEW else "reserve_handoff"] = ["after"]
        assert await admit() == (0, False)
        assert await pins() == 0
        # 2. A release that fails keeps the admitted pages pinned until a
        #    later step retries it.
        assert await admit() == (4, False)
        scheduler.update_state_after_alloc(request, [1, 0])
        scheduler.build_connector_meta(_meta(1, [1, 0], 0, 1))
        # The release and its immediate retry both fail.
        faults["release_handoff"] = ["before", "before"]
        scheduler.build_connector_meta(SimpleNamespace(new_requests=[]))
        assert await pins() == 1
        assert await replace() == [False, False]  # Pinned pages cannot go.
        scheduler.build_connector_meta(SimpleNamespace(new_requests=[]))
        assert await pins() == 0
        # 3. A release lost at shutdown: closing releases by owner.
        request.request_id = 2
        assert await admit() == (4, False)
        faults["release_handoff"] = ["before"]
        scheduler.request_finished(request, [])
        assert await pins() == 1
        await asyncio.to_thread(client.close)
        assert await pins() == 0
        assert await replace() == [True, True]
        # A reserve still in flight from the closed owner is refused.
        method = "reserve_shared" if version == NEW else "reserve_handoff"
        args = (False,) if version != NEW else ()
        late = await getattr(actor, method)(
            namespace, stored, *args, "late", client.writer
        )
        assert late is None and await pins() == 0
        assert await actor.exists(namespace, stored) == 2  # Refused, not missing.
        await asyncio.to_thread(connector.close_clients)


@pytest.mark.asyncio
async def test_a_reserve_arriving_after_its_release_is_refused(tmp_path, monkeypatch):
    from ...xavier.backends.torch import shared_pages

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, page_bytes, address=pool.external_address
        )
        namespace = await actor.configure(
            contract.to_dict(), {"layout": "layer_first", "shared_memory": True}
        )
        await actor.put(namespace, ["A"], [torch.zeros(page_bytes, dtype=torch.uint8)])
        await actor.release_handoff("t1")  # The release overtakes the reserve.
        assert await actor.reserve_shared(namespace, ["A"], "t1", "o") is None
        assert await actor.reserve_handoff(namespace, ["A"], False, "t1", "o") is None
        assert (await actor.get_stats())["active_handoffs"] == 0
        pinned = await actor.reserve_shared(namespace, ["A"], "t2", "o")
        assert pinned is not None and (await actor.get_stats())["active_handoffs"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tp, version, cleanup",
    [
        (1, NEW, "close"),
        (2, NEW, "close"),
        (2, "1.2.1", "close"),
        (2, NEW, "model"),
        (2, "1.2.1", "model"),
    ],
)
async def test_owner_cleanup_is_retried_after_the_replica_stops(
    monkeypatch, tmp_path, connector, tp, version, cleanup
):
    from ...xavier.backends.torch import shared_pages
    from ..xavier import release_owner

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, tp * page_bytes, address=pool.external_address, uid="o"
        )
        cache_config = {
            "address": actor.address,
            "uid": "o",
            "contract": contract.to_dict(),
            "tensor_parallel_size": tp,
            "engine_version": version,
            "owner": "replica-a",
        }
        monkeypatch.delenv(CONFIG_ENV, raising=False)
        monkeypatch.setenv(WORKER_CONFIG_ENV, json.dumps(cache_config))
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        client = scheduler.client
        namespace = (await actor.get_stats())["namespace"]
        key = scheduler._keys(list(range(4)))[0]
        shards = [connector.shard_key(key, r, tp) for r in range(tp)]
        page = torch.full((page_bytes,), 7, dtype=torch.uint8)
        await actor.put(namespace, shards, [page] * tp)
        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(5)))
        assert await asyncio.to_thread(
            scheduler.get_num_new_matched_tokens, request, 0
        ) == (4, False)
        assert (await actor.get_stats())["active_handoffs"] == 1

        # The replica stops while the store is unreachable.
        real = client.rpc
        reachable = [False]

        def flaky(method, *args):
            if not reachable[0] and method == "release_owner":
                raise TimeoutError("release_owner did not reach the actor")
            return real(method, *args)

        monkeypatch.setattr(client, "rpc", flaky)
        monkeypatch.setattr(connector.time, "sleep", lambda seconds: None)
        await asyncio.to_thread(client.close)
        assert not client._closed  # Cleanup is still owed.
        assert (await actor.get_stats())["active_handoffs"] == 1

        others = [f"other@{r}" for r in range(tp)]
        assert await actor.put(namespace, others, [page] * tp) == [False] * tp
        reachable[0] = True
        if cleanup == "close":
            await asyncio.to_thread(client.close)
            assert client._closed
        else:
            # The ranks are gone; the model process cleans up after them.
            assert await asyncio.to_thread(release_owner, cache_config, 1, 0)
            assert await asyncio.to_thread(release_owner, cache_config, 1, 0)
        assert (await actor.get_stats())["active_handoffs"] == 0
        # The surviving replica can publish again.
        assert await actor.put(namespace, others, [page] * tp) == [True] * tp
        await asyncio.to_thread(connector.close_clients)


def test_model_stop_releases_the_replica_pins_after_the_engine(monkeypatch):
    from .. import core, xavier

    events = []
    monkeypatch.setattr(xavier, "release_owner", lambda config: events.append(config))
    monkeypatch.setattr("xinference.model.llm.trt_llm.gpu.close_service", lambda: None)
    model = core.TRTLLMModel.__new__(core.TRTLLMModel)
    model._pd = None
    model._requests = {}
    model._cache_enabled = True
    model._engine = SimpleNamespace(shutdown=lambda: events.append("engine"))
    model._xavier_cache_config = {"address": "a", "uid": "u", "owner": "replica"}
    model.stop()
    assert events == ["engine", model._xavier_cache_config]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["1.2.1", NEW])
@pytest.mark.parametrize("teardown", ["direct", "model-actor"])
async def test_failed_engine_shutdown_keeps_admitted_pages_pinned(
    monkeypatch, tmp_path, connector, version, teardown
):
    from ...xavier.backends.torch import shared_pages
    from .. import core

    monkeypatch.setattr(shared_pages, "shared_directory", lambda: str(tmp_path))
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 2, 4, "bfloat16"
    )
    page_bytes = contract.num_layers * contract.layer_nbytes
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, 2 * page_bytes, address=pool.external_address, uid="s"
        )
        cache_config = {
            "address": actor.address,
            "uid": "s",
            "contract": contract.to_dict(),
            "tensor_parallel_size": 2,
            "engine_version": version,
            "owner": "replica-a",
        }
        monkeypatch.delenv(CONFIG_ENV, raising=False)
        monkeypatch.setenv(WORKER_CONFIG_ENV, json.dumps(cache_config))
        # stop() closes the clients of this connector module.
        monkeypatch.setitem(
            sys.modules, "xinference.model.llm.trt_llm.connector", connector
        )
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        ranks = []
        for rank in range(2):
            monkeypatch.setattr(connector, "_local_rank", lambda rank=rank: rank)
            worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
            worker.register_kv_caches(torch.zeros(2, 1, 2, 8, dtype=torch.bfloat16))
            ranks.append(worker)
        namespace = (await actor.get_stats())["namespace"]
        key = scheduler._keys(list(range(4)))[0]
        page = torch.full((page_bytes,), 7, dtype=torch.uint8)
        await actor.put(namespace, [f"{key}@tp{r}" for r in range(2)], [page] * 2)
        request = SimpleNamespace(request_id=1, get_tokens=lambda beam: list(range(5)))
        assert await asyncio.to_thread(
            scheduler.get_num_new_matched_tokens, request, 0
        ) == (4, False)
        scheduler.update_state_after_alloc(request, [1, 0])
        metadata = scheduler.build_connector_meta(_meta(1, [1, 0], 0, 1))
        ranks[0].bind_connector_meta(metadata)
        await asyncio.to_thread(ranks[0].start_load_kv, None)

        def fail():
            raise RuntimeError("executor shutdown failed before joining ranks")

        # Rank 1 runs in its own MPI process: the model process cannot close it.
        connector._clients.discard(ranks[1].client)
        model = core.TRTLLMModel.__new__(core.TRTLLMModel)
        model._pd = None
        model._requests = {}
        model._cache_enabled = True
        model._engine = SimpleNamespace(shutdown=fail)
        model._xavier_cache_config = cache_config
        if teardown == "direct":
            with pytest.raises(RuntimeError, match="shutdown failed"):
                await asyncio.to_thread(model.stop)
            # Actor teardown calls stop() again on the same model.
            await asyncio.to_thread(model.stop)
        else:
            from .....core.model import ModelActor

            model.model_family = SimpleNamespace(to_description=dict)

            class TRTModelActor(ModelActor):
                def __init__(self):
                    super().__init__(
                        supervisor_address="test:1",
                        worker_address="test:2",
                        model=model,
                        replica_model_uid="trt-rep0",
                    )
                    self._model_state = "ready"

                async def record_metrics(self, name, op, kwargs):
                    pass  # No worker actor in this test.

            ref = await xo.create_actor(
                TRTModelActor, address=pool.external_address, uid="trt-model"
            )
            # WorkerActor stops the model, then destroys its actor.
            with pytest.raises(RuntimeError, match="shutdown failed"):
                await ref.stop()
            await xo.destroy_actor(ref)
        # Rank 1 may still be running: the admitted pages stay pinned.
        assert (await actor.get_stats())["active_handoffs"] == 1
        others = [f"other@{r}" for r in range(2)]
        big = torch.full((page_bytes,), 99, dtype=torch.uint8)
        assert await actor.put(namespace, others, [big] * 2) == [False, False]
        ranks[1].bind_connector_meta(metadata)
        await asyncio.to_thread(ranks[1].start_load_kv, None)
        for worker in ranks:
            assert worker.pool[1].view(torch.uint8).unique().tolist() == [7]
        ranks[1].client.close()


@pytest.mark.parametrize(
    "kind,arch",
    [
        ("qwen2", "Qwen2ForCausalLM"),
        ("llama", "LlamaForCausalLM"),
        ("glm4_moe", "Glm4MoeForCausalLM"),
    ],
)
def test_dense_handoff_contract(monkeypatch, checkpoint, kind, arch):
    path = Path(checkpoint) / "config.json"
    config = dict(json.loads(path.read_text()), model_type=kind, architectures=[arch])
    path.write_text(json.dumps(config))
    monkeypatch.setenv(WORKER_CONFIG_ENV, "")
    monkeypatch.setenv(CONFIG_ENV, "")
    for tp, pp in [(2, 1), (1, 2)]:
        options = dict(tensor_parallel_size=tp, pipeline_parallel_size=pp)
        cache = dict(scale_in_path="/tmp/handoff")
        configure_xavier(checkpoint, options, cache, engine_version=NEW)
        assert cache["contract"]["num_layers"] == 2 // pp
        assert cache["contract"]["num_kv_heads"] == 2 // tp
        assert "mla_model" not in cache
    if kind == "glm4_moe":
        with pytest.raises(ValueError, match="full-attention"):
            configure_xavier(checkpoint, {}, {}, engine_version=NEW)


def _mla_layout(layers, dsa):
    regions = []
    widths = [("key", 1152)]
    if dsa:
        widths.append(("index_key", 132))
    for role, width in widths:
        size = 64 * len(layers) * width
        data = torch.randint(256, (3, size + 16), dtype=torch.uint8)
        regions.append(
            SimpleNamespace(
                buffers=[
                    SimpleNamespace(role=role, layer_id=i, expansion=1) for i in layers
                ],
                size=size,
                stride=size + 16,
                num_slots=3,
                as_tensor=lambda data=data, size=size: data[:, :size],
            )
        )
    group = SimpleNamespace(layer_ids=layers, regions=regions[::-1], window_size=None)
    return SimpleNamespace(tokens_per_block=64, groups=[group], dtype=torch.bfloat16)


def _mla_checkpoint(checkpoint, dsa, **overrides):
    path = Path(checkpoint) / "config.json"
    config = dict(
        json.loads(path.read_text()),
        model_type="deepseek_v32" if dsa else "deepseek_v3",
        architectures=["DeepseekV32ForCausalLM" if dsa else "DeepseekV3ForCausalLM"],
        num_hidden_layers=3,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quantization_config={"quant_method": "fp8"},
    )
    if dsa:
        config.update(index_head_dim=128, index_topk=2048)
    config.update(overrides)
    path.write_text(json.dumps(config))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(architectures=["GlmMoeDsaForCausalLM"]),
        dict(kv_lora_rank=256),
        dict(index_head_dim=64),
        dict(index_topk=None),
        dict(quantization_config={"quant_method": "fp8", "kv_cache_quant_algo": "FP8"}),
    ],
)
def test_unsupported_mla_checkpoint(checkpoint, overrides):
    _mla_checkpoint(checkpoint, True, **overrides)
    with pytest.raises(ValueError, match="Unsupported TRT-LLM"):
        configure_xavier(
            checkpoint, {}, {"scale_in_path": "/tmp/rank"}, engine_version=NEW
        )


@pytest.mark.parametrize("missing", ["model.safetensors", "tokenizer.json"])
def test_handoff_missing_assets(checkpoint, missing):
    _mla_checkpoint(checkpoint, True)
    (Path(checkpoint) / missing).unlink()
    with pytest.raises(
        ValueError,
        match="^TRT-LLM Xavier handoff requires local weights and tokenizer assets$",
    ):
        configure_xavier(
            checkpoint, {}, {"scale_in_path": "/tmp/rank"}, engine_version=NEW
        )


def test_mla_requires_replica_handoff(checkpoint):
    _mla_checkpoint(checkpoint, False)
    for cache in [{}, {"shared_prefix": True, "scale_in_path": "/tmp/rank"}]:
        with pytest.raises(ValueError, match="full-attention"):
            configure_xavier(checkpoint, {}, cache, engine_version=NEW)


@pytest.mark.parametrize("dsa", [False, True])
@pytest.mark.parametrize("tp,pp", [(1, 1), (2, 1), (1, 2), (2, 2)])
@pytest.mark.asyncio
async def test_mla_replica_handoff(monkeypatch, checkpoint, connector, dsa, tp, pp):
    from ..scale_in import TRTReplicaCacheActor, preserve

    _mla_checkpoint(checkpoint, dsa)
    monkeypatch.setenv(CONFIG_ENV, "")
    monkeypatch.setenv(WORKER_CONFIG_ENV, "")
    options = dict(tensor_parallel_size=tp, pipeline_parallel_size=pp)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool, AsyncExitStack() as stack:
        root = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
        actor = await xo.create_actor(
            TRTReplicaCacheActor, 4 << 20, address=pool.external_address, uid="mla"
        )
        cache = dict(scale_in_path=f"{root}/rank", address=actor.address, uid="mla")
        configure_xavier(checkpoint, options, cache, engine_version=NEW)
        assert options["kv_cache_config"]["use_kv_cache_manager_v2"]
        scheduler = await asyncio.to_thread(connector.XavierConnectorScheduler, None)
        key = "a" * 64
        published = "b" * 64
        ranks = []
        for rank in range(tp * pp):
            monkeypatch.setattr(connector, "_local_rank", lambda rank=rank: rank)
            worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
            layers = range(3) if pp == 1 else (range(2) if rank < tp else range(2, 3))
            layout = _mla_layout(layers, dsa)
            with pytest.raises(ValueError, match="V2"):
                worker.register_kv_caches(torch.empty(0))
            with pytest.raises(ValueError, match="partition"):
                worker.register_kv_cache_layout(_mla_layout(range(4), dsa))
            if dsa:
                with pytest.raises(ValueError, match="indexer"):
                    worker.register_kv_cache_layout(_mla_layout(layers, False))
                invalid = _mla_layout(layers, True)
                invalid.groups[0].regions[0].buffers[0].role = "key"
                with pytest.raises(ValueError, match="region"):
                    worker.register_kv_cache_layout(invalid)
            worker.register_kv_cache_layout(layout)
            worker.bind_connector_meta(
                connector.XavierMetadata(complete=[(key, 1)], saves=[(published, 1)])
            )
            worker.wait_for_save(SimpleNamespace(synchronize=lambda: None))
            assert await asyncio.to_thread(_flushed, worker)
            ranks.append((worker, layout.groups[0].regions))
        lease = await actor.begin_scale_in()
        await preserve(cache, lease)
        await actor.release_scale_in(lease)
        if tp * pp > 1:
            count, ticket, _ = await asyncio.to_thread(
                scheduler.client.pin_sharded_prefix, [key]
            )
            assert count == 1
            loads = connector.XavierMetadata(shard_loads=[(2, key, None, ticket)])
        else:
            pages = await asyncio.to_thread(scheduler.client.read_prefix, [key])
            loads = connector.XavierMetadata(loads=[(2, pages[0])])
        for worker, regions in ranks:
            saved, handed_off = await actor.get(
                scheduler.client.namespace,
                [
                    connector.shard_key(k, worker.rank, tp * pp)
                    for k in (published, key)
                ],
            )
            assert torch.equal(saved, handed_off)
            worker.bind_connector_meta(loads)
            await asyncio.to_thread(worker.start_load_kv, None)
            for region in regions:
                data = region.as_tensor()
                assert torch.equal(data[2], data[1])
        if tp * pp > 1:
            await asyncio.to_thread(scheduler.client.release, ticket)


@pytest.mark.asyncio
@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2)])
async def test_replica_handoff_restores_evicted_and_decoded_pages(
    monkeypatch, connector, tp, pp
):
    from xoscar.backends.allocate_strategy import ProcessIndex

    from ...xavier.contract import build_prefix_keys
    from ..scale_in import TRTReplicaCacheActor, preserve

    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 2, 1, 4, 4, "bfloat16"
    )
    page_bytes = contract.layer_nbytes * contract.num_layers
    # Run all store operations on the cache actor's own loop, as in a
    # deployment with separate model processes for the MPI ranks.
    pool = await xo.create_actor_pool("127.0.0.1", n_process=1)
    async with pool:
        actor = await xo.create_actor(
            TRTReplicaCacheActor,
            4 * page_bytes,
            address=pool.external_address,
            uid="retire",
            allocate_strategy=ProcessIndex(1),
        )
        with tempfile.TemporaryDirectory(dir="/tmp") as root:
            config = dict(
                address=actor.address,
                uid="retire",
                engine_version=NEW,
                tensor_parallel_size=tp,
                pipeline_parallel_size=pp,
                contract=contract.to_dict(),
                global_contract=dict(
                    contract.to_dict(), num_kv_heads=tp, num_layers=2 * pp
                ),
                scale_in_path=f"{root}/handoff",
            )
            monkeypatch.setenv(WORKER_CONFIG_ENV, json.dumps(config))
            scheduler = await asyncio.to_thread(
                connector.XavierConnectorScheduler, None
            )
            ranks = []
            for rank in range(2):
                monkeypatch.setattr(connector, "_local_rank", lambda rank=rank: rank)
                worker = await asyncio.to_thread(connector.XavierConnectorWorker, None)
                worker.register_kv_caches(
                    torch.full((3, 2, 2, 16), rank + 1, dtype=torch.bfloat16)
                )
                ranks.append(worker)

            # The second page completes in decode and has never been published.
            scheduler.update_state_after_alloc(
                SimpleNamespace(request_id=1, get_tokens=lambda _: list(range(7))),
                [0, 1],
            )
            prompt = _meta(1, [0, 1], 0, 7)
            prompt.cached_requests = []
            prompt.new_requests[0].new_tokens = list(range(7))
            prompt.new_requests[0].cache_salt = None
            decode = SimpleNamespace(
                new_requests=[],
                cached_requests=[
                    SimpleNamespace(
                        request_id=1, new_tokens=[7], new_block_ids=[], cache_salt=None
                    )
                ],
            )
            for step in (prompt, decode):
                meta = scheduler.build_connector_meta(step)
                for worker in ranks:
                    worker.bind_connector_meta(meta)
                    worker.start_load_kv(None)
                    await asyncio.to_thread(
                        worker.wait_for_save, SimpleNamespace(synchronize=lambda: None)
                    )
            ns = scheduler.client.namespace
            keys = [k.digest for k in build_prefix_keys(contract, list(range(8)))]
            for worker in ranks:
                assert await asyncio.to_thread(_flushed, worker)
            assert (await actor.get_stats())["pages"] == 2
            # Evict the best-effort publications. None of the four shards
            # needed for the handoff can come from the shared cache.
            other = torch.zeros(page_bytes, dtype=torch.uint8)
            assert all(await actor.put(ns, list("abcd"), [other] * 4))
            assert not await actor.exists(ns, [connector.shard_key(keys[0], 0, 2)])
            lease = await actor.begin_scale_in()
            await preserve(config, lease)
            assert (await actor.get_stats())["pages"] == 4
            with pytest.raises(RuntimeError, match="capacity"):
                await actor.prepare_scale_in(ns, ["extra"], lease)
            assert await actor.put(ns, ["extra"], [other]) == [False]
            await actor.release_scale_in(lease)
            assert not await actor.renew_scale_in(lease)
            assert not await actor.put_scale_in(ns, ["late"], [other], lease)
            count, ticket, _ = await asyncio.to_thread(
                scheduler.client.pin_sharded_prefix, keys
            )
            assert count == 2
            for rank, worker in enumerate(ranks):
                shards = [connector.shard_key(k, rank, 2) for k in keys]
                pages = await asyncio.to_thread(
                    worker.client.read_pinned, shards, ticket
                )
                assert all(
                    torch.all(page.view(torch.bfloat16) == rank + 1) for page in pages
                )
            await asyncio.to_thread(scheduler.client.release, ticket)
            # Once both pins are gone, every preserved shard is evictable.
            assert all(await actor.put(ns, list("wxyz"), [other] * 4))
            assert not await actor.exists(ns, [connector.shard_key(keys[0], 0, 2)])

            # Reusing a slot even for a partial tail must invalidate the old page.
            ranks[0].bind_connector_meta(connector.XavierMetadata(allocated=[1]))
            ranks[0].start_load_kv(None)
            lease = await actor.begin_scale_in()
            with pytest.raises(RuntimeError, match="disagree"):
                await preserve(config, lease)
            await actor.release_scale_in(lease)
            assert not (await actor.get_stats())["active_handoffs"]
            with pytest.raises(FileNotFoundError):
                await preserve(dict(config, scale_in_path=f"{root}/gone"), lease)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["capacity", "disagree"])
async def test_replica_handoff_cancels_slow_rank_on_failure(monkeypatch, failure):
    from ..scale_in import RankPages, preserve

    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def export(self, lease, wait_for_peers):
        if self.rank == 0:
            started.set()
            try:
                if failure == "capacity":
                    await wait_for_peers()
                else:
                    await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        await started.wait()
        if failure == "capacity":
            raise RuntimeError("insufficient capacity")
        return str(self.rank) * 64

    monkeypatch.setattr(RankPages, "export", export)
    size = 2 if failure == "capacity" else 3
    async with AsyncExitStack() as stack:
        root = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
        path = f"{root}/handoff"
        for rank in range(size):
            pages = RankPages.__new__(RankPages)
            pages.rank = rank
            server = await asyncio.start_unix_server(pages._serve, f"{path}.{rank}")
            await stack.enter_async_context(server)
        config = dict(scale_in_path=path, tensor_parallel_size=size)
        with pytest.raises(RuntimeError, match=failure):
            await asyncio.wait_for(preserve(config, "lease"), 5)
        await asyncio.wait_for(cancelled.wait(), 5)


@pytest.mark.asyncio
async def test_lmcache_replica_handoff_verifies_and_protects_rank_shards(monkeypatch):
    from ...xavier.backends import lmcache
    from ...xavier.tests.utils import mock_lmcache_backend
    from ..scale_in import TRTLMCacheActor
    from ..xavier import shard_key

    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=8192)
    monkeypatch.setattr(lmcache, "check_lmcache_scale_in_available", lambda: None)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 4, 4, "bfloat16"
    )
    layout = dict(
        layout="layer_first", engine="trt-llm", shard="kv-heads", tensor_parallel_size=2
    )
    actor = TRTLMCacheActor(backend)
    actor.enable_scale_in()
    ns = actor.configure(contract.to_dict(), layout)
    assert actor._store._config["_protect_scale_in"] is True
    storage = storages[0]
    held = set()

    async def lock(keys, *, probe_only=False):
        assert keys  # LMCache rejects empty filesystem lookups.
        found = storage.pages.keys() & set(keys)
        held.update(found)
        return found, lmcache.ScaleInReservation(
            lambda: None, lambda: held.difference_update(found)
        )

    storage.lock_scale_in_pages = lock
    keys = [shard_key(k, r, 2) for k in ("a", "b") for r in range(2)]
    pages = [
        torch.full((contract.layer_nbytes,), i, dtype=torch.uint8) for i in range(4)
    ]
    try:
        # A stale directory entry must not suppress the donor's rewrite.
        assert all(actor.put(ns, keys[:2], pages[:2]))
        storage.pages.pop(actor._keys(ns, keys[1:2])[0])
        lease = actor.begin_scale_in()
        assert await actor.reserve_scale_in(ns, [], lease)
        assert await actor.prepare_scale_in(ns, keys, lease) == [
            True,
            False,
            False,
            False,
        ]
        assert not held
        assert not await actor.reserve_scale_in(ns, keys, lease)
        assert not held

        # L1 can temporarily reject a shard while earlier writes drain to L2.
        store = storage.store_pages
        attempts = []

        def busy_once(batch):
            attempts.append(batch[0][0])
            return [] if len(attempts) == 1 else store(batch)

        storage.store_pages = busy_once
        with monkeypatch.context() as patch:
            patch.setitem(actor._backend_options, "read_timeout", 0.001)
            assert await actor.put_scale_in(ns, keys[1:], pages[1:], lease, timeout=1)
        assert attempts == actor._keys(ns, keys[1:] + keys[1:2])
        assert await actor.reserve_scale_in(ns, keys, lease)
        assert held == set(actor._keys(ns, keys))
        assert await actor.renew_scale_in(lease)
        await actor.release_scale_in(lease)
        assert not held
        assert not await actor.reserve_scale_in(ns, [], lease)
        with pytest.raises(RuntimeError, match="Expired"):
            await actor.prepare_scale_in(ns, [], lease)
        assert not await actor.put_scale_in(ns, ["late"], pages[:1], lease, timeout=1)
        assert not await actor.reserve_scale_in(ns, keys, lease)

        # The inventory is twice the staging budget. Each rank group must
        # remain readable through the ordinary TRT tensor interface.
        for i in (0, 2):
            group = keys[i : i + 2]
            ticket = f"ticket-{i}"
            assert (
                await actor.reserve_backend_prefix(ns, group, ticket, "owner", 2) == 1
            )
            assert torch.equal(
                torch.stack(actor.get_pinned(ns, group, ticket)),
                torch.stack(pages[i : i + 2]),
            )
            actor.release_handoff(ticket)
        assert actor.get_stats()["backend_stats"]["l2_hits"] == 4
    finally:
        await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_lmcache_replica_requires_capacity_for_one_rank_group(monkeypatch):
    from ...xavier.tests.utils import mock_lmcache_backend
    from ..scale_in import TRTLMCacheActor

    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=4096)
    actor = TRTLMCacheActor(backend)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 4, 4, "bfloat16"
    )
    try:
        with pytest.raises(ValueError, match="cpu_bytes"):
            actor.configure(
                contract.to_dict(), dict(layout="layer_first", tensor_parallel_size=2)
            )
        assert not storages
        assert actor._namespace is None and actor._store is None
    finally:
        await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_lmcache_replica_handoff_waits_for_all_rank_uploads(
    monkeypatch, connector
):
    from ...xavier.backends import lmcache
    from ...xavier.tests.utils import mock_lmcache_backend
    from .. import scale_in
    from ..scale_in import RankPages, TRTLMCacheActor, preserve

    # Exercise the 4096-key loops with two batches per rank.
    monkeypatch.setattr(scale_in, "_KEY_BATCH", 1)
    monkeypatch.setattr(scale_in, "_RANK_EXPORT_TIMEOUT", 1)
    # Enough L1 for one group. Force rank 0 to fill it before rank 1 writes.
    backend, storages = mock_lmcache_backend(monkeypatch, cpu_bytes=8192)
    monkeypatch.setattr(lmcache, "check_lmcache_scale_in_available", lambda: None)
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 1, 1, 4, 4, "bfloat16"
    )

    uploaded = threading.Event()
    budgets = {}
    calls = []
    put = TRTLMCacheActor.put_scale_in

    async def stagger(self, namespace, keys, pages, lease, *, timeout):
        budgets[keys[0]] = timeout
        if keys == ["a@tp1"]:
            assert await asyncio.to_thread(uploaded.wait, 3)
            await asyncio.sleep(0.05)
        result = await put(self, namespace, keys, pages, lease, timeout=timeout)
        calls.append("put")
        if keys == ["b@tp0"]:
            uploaded.set()
        return result

    reserve = TRTLMCacheActor.reserve_scale_in
    reject = False

    async def slow_reserve(self, namespace, keys, lease):
        if keys == ["b@tp1"]:
            if reject:
                return False
            # All uploads finished in time, but the last reservation
            # completes after the upload deadline.
            await asyncio.sleep(scale_in._RANK_EXPORT_TIMEOUT + 0.05)
        return await reserve(self, namespace, keys, lease)

    async def lock(keys, *, probe_only=False):
        if not probe_only:
            calls.append("reserve")
        return storages[0].pages.keys() & set(keys), lmcache.ScaleInReservation(
            lambda: None, lambda: None
        )

    monkeypatch.setattr(TRTLMCacheActor, "put_scale_in", stagger)
    monkeypatch.setattr(TRTLMCacheActor, "reserve_scale_in", slow_reserve)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        async with pool:
            cache = await xo.create_actor(
                TRTLMCacheActor, backend, address=pool.external_address, uid="trt"
            )
            await cache.enable_scale_in()
            config = dict(
                address=cache.address,
                uid="trt",
                engine_version=NEW,
                contract=contract.to_dict(),
                tensor_parallel_size=2,
                scale_in_path=f"{root}/handoff",
                read_timeout=1,
            )
            ranks = []
            for rank in range(2):
                client = await asyncio.to_thread(connector.XavierClient, config)
                pages = torch.full((2, contract.layer_nbytes), rank, dtype=torch.uint8)
                ranks.append(await asyncio.to_thread(RankPages, client, rank, pages))
            storages[0].lock_scale_in_pages = lock
            lease = await cache.begin_scale_in()
            await asyncio.wait_for(preserve(config, lease), 5)
            await cache.release_scale_in(lease)
            assert not calls

            for rank_pages in ranks:
                rank_pages.record([("a", 0), ("b", 1)])
            for _ in range(2):
                # The second handoff sees stale directory entries.
                storages[0].pages.clear()
                calls.clear()
                budgets.clear()
                uploaded.clear()
                lease = await cache.begin_scale_in()
                await asyncio.wait_for(preserve(config, lease), 5)
                assert calls == ["put"] * 4 + ["reserve"] * 4
                assert 0 < budgets["b@tp1"] < budgets["a@tp1"] <= 1
                assert len(storages[0].pages) == 4
                await cache.release_scale_in(lease)

            # Losing even one reservation must fail the entire handoff.
            reject = True
            lease = await cache.begin_scale_in()
            with pytest.raises(RuntimeError, match="Could not verify"):
                await asyncio.wait_for(preserve(config, lease), 5)
            await cache.release_scale_in(lease)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["release", "timeout"])
async def test_lmcache_replica_stops_retrying_rejected_writes(monkeypatch, stop):
    from ...xavier.tests.utils import mock_lmcache_backend
    from .. import scale_in

    backend, _ = mock_lmcache_backend(monkeypatch)
    actor = scale_in.TRTLMCacheActor(backend)
    lease = actor.begin_scale_in()
    attempts = []

    def busy(*args):
        attempts.append(True)
        if stop == "release":
            asyncio.create_task(actor.release_scale_in(lease))
        return [False]

    monkeypatch.setattr(actor, "put", busy)
    timeout = 0.01 if stop == "timeout" else 10
    try:
        assert not await asyncio.wait_for(
            actor.put_scale_in("ns", ["k"], [None], lease, timeout=timeout), 1
        )
        assert len(attempts) == 1
    finally:
        await actor.__pre_destroy__()
