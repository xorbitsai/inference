# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import asyncio
import importlib.metadata
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import xoscar as xo

from ...xavier.backends.bytes.history import XavierHistoryCacheActor
from ...xavier.backends.bytes.storage import XavierBytesCacheActor
from ...xavier.backends.torch.storage import XavierCacheActor
from ...xavier.contract import KVCacheContract
from ...xavier.history import XavierHistoryProxy
from ...xavier.prefix import prefix_keys
from ...xavier.tests.utils import mock_lmcache_backend
from ..xavier.config import configure_xavier


@pytest.fixture
def contract():
    return KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 3, 2, 4, 4, "float16"
    )


def test_cpu_cache_get_keeps_hot_pages_in_lru(contract):
    page_bytes = contract.layer_nbytes * contract.num_layers
    actor = XavierCacheActor(2 * page_bytes)
    ns = actor.configure(contract.to_dict(), {"layout": "layer_first"})
    page = torch.zeros(page_bytes, dtype=torch.uint8)
    assert actor.put(ns, ["hot", "cold"], [page, page]) == [True, True]
    assert actor.get(ns, ["missing", "hot"])[0] is None
    assert actor.put(ns, ["new"], [page]) == [True]
    hot, cold, new = actor.get(ns, ["hot", "cold", "new"])
    assert hot is not None and cold is None and new is not None
    assert actor.get_stats()["evicted_pages"] == 1


@pytest.fixture
def storage_class(monkeypatch):
    class Base:
        def register_mem_pool_host(self, pool):
            self.mem_pool_host = pool

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.hicache_storage",
        SimpleNamespace(HiCacheStorage=Base),
    )
    version = importlib.metadata.version
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda name: "0.5.21" if name == "sglang" else version(name),
    )
    name = "xinference.model.llm.sglang.xavier._test_storage"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "xavier/storage.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module.XavierHiCacheStorage


class HostPool:
    dtype = torch.float16
    page_size = 4
    layer_num = 3
    head_num = 2
    head_dim = 4
    layout = "layer_first"

    def __init__(self, num_pages=3):
        self.data = (
            (torch.arange(192 * num_pages, dtype=torch.int64) % 1024)
            .to(self.dtype)
            .reshape(2, 3, num_pages * self.page_size, 2, 4)
        )
        if num_pages > 3:
            # Keep pages in different RPC batches distinguishable in FP16.
            tags = torch.arange(num_pages, dtype=self.dtype).repeat_interleave(
                self.page_size
            )
            self.data.div_(1024).add_(2 * tags.reshape(1, 1, -1, 1, 1))

    def get_data_page(self, index, flat=True):
        return self.data[:, :, index : index + self.page_size].flatten()

    def set_from_flat_data_page(self, index, page):
        self.data[:, :, index : index + self.page_size].copy_(
            page.reshape(2, 3, 4, 2, 4)
        )


@pytest.fixture
def shared_storage(contract, storage_class, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.utils",
        SimpleNamespace(
            get_storage_hash_str=lambda tokens, page_size: prefix_keys(
                tokens, page_size, getattr(tokens, "cache_salt", None)
            )
        ),
    )
    storage = storage_class(
        SimpleNamespace(
            tp_size=1,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=False,
            extra_config={"contract": contract.to_dict(), "shared_prefix": True},
        )
    )
    calls = []
    rpc = storage._rpc

    def record(method, *args, **kwargs):
        calls.append((method, args))
        return rpc(method, *args, **kwargs)

    monkeypatch.setattr(storage, "_rpc", record)
    yield storage, calls
    storage.close()


@pytest.mark.asyncio
async def test_shared_prefix_history_batches_fit_queue(
    contract, shared_storage, monkeypatch, tmp_path
):
    storage, calls = shared_storage
    page_bytes = contract.num_layers * contract.layer_nbytes
    config, _ = mock_lmcache_backend(monkeypatch, cpu_bytes=100 * page_bytes)
    config["config"].update(disk_bytes=4 * 1024**2, disk_path=str(tmp_path / "kv"))
    keys = prefix_keys(list(range(1200)), contract.block_size)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierHistoryCacheActor, config, address=pool.external_address
        )
        proxy = await xo.create_actor(
            XavierHistoryProxy,
            {"address": actor.address, "uid": actor.uid},
            100 * page_bytes,
            address=pool.external_address,
        )
        storage._config.update(address=proxy.address, uid=proxy.uid)
        await asyncio.to_thread(storage.register_mem_pool_host, HostPool(300))
        rpc = storage._rpc

        def drain(method, *args):
            result = rpc(method, *args)
            if method == "put":
                # Keep backpressure deterministic while exercising the real writer.
                rpc("flush")
            return result

        monkeypatch.setattr(storage, "_rpc", drain)
        assert (
            await asyncio.to_thread(storage.batch_set_v1, keys, torch.arange(1200))
            == [True] * 300
        )
        writes = [args for method, args in calls if method == "put"]
        assert [len(args[2]) for args in writes] == [100, 100, 100]
        assert [args[1] for args in writes] == [keys[:100], keys[:200], keys]
        assert [args[3] for args in writes] == [0, 100, 200]
        stats = await proxy.get_stats()
        assert stats["written_pages"] == 300 and stats["dropped_pages"] == 0
        expected = storage.mem_pool_host.data.clone()
        storage.mem_pool_host.data.zero_()
        assert (
            await asyncio.to_thread(storage.batch_get_v1, keys, torch.arange(1200))
            == [True] * 300
        )
        assert torch.equal(storage.mem_pool_host.data, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("evict_prefix", [False, True])
async def test_shared_prefix_across_sglang_backup_callbacks(
    contract, shared_storage, monkeypatch, tmp_path, evict_prefix
):
    storage, calls = shared_storage
    page_bytes = contract.num_layers * contract.layer_nbytes
    config, backends = mock_lmcache_backend(monkeypatch, cpu_bytes=128 * page_bytes)
    config["config"].update(disk_bytes=4 * 1024**2, disk_path=str(tmp_path / "kv"))
    keys = prefix_keys(list(range(560)), contract.block_size)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierHistoryCacheActor, config, address=pool.external_address
        )
        proxy = await xo.create_actor(
            XavierHistoryProxy,
            {"address": actor.address, "uid": actor.uid},
            128 * page_bytes,
            address=pool.external_address,
        )
        storage._config.update(address=proxy.address, uid=proxy.uid)
        host = HostPool(140)
        await asyncio.to_thread(storage.register_mem_pool_host, host)
        expected = host.data.clone()
        assert (
            await asyncio.to_thread(
                storage.batch_set_v1,
                keys[:128],
                torch.arange(512),
                SimpleNamespace(prefix_keys=[]),
            )
            == [True] * 128
        )
        await asyncio.to_thread(storage._rpc, "flush")
        if evict_prefix:
            backends[0].pages.clear()
        assert (
            await asyncio.to_thread(
                storage.batch_set_v1,
                keys[128:],
                torch.arange(512, 560),
                SimpleNamespace(prefix_keys=keys[:128]),
            )
            == [True] * 12
        )
        await asyncio.to_thread(storage._rpc, "flush")
        host.data.zero_()
        restored = await asyncio.to_thread(
            storage.batch_get_v1, keys, torch.arange(560)
        )
        stats = await proxy.get_stats()
        stored_count = len(backends[0].pages)
        print(
            f"evict_prefix={evict_prefix}: stored={stored_count}, "
            f"restored={sum(restored)}, written={stats['written_pages']}, "
            f"dropped={stats['dropped_pages']}"
        )
        assert stored_count == (0 if evict_prefix else 140)
        assert restored == [not evict_prefix] * 140
        writes = [args for method, args in calls if method == "put"]
        assert [args[1] for args in writes] == [keys[:128], keys]
        assert [args[3] for args in writes] == [0, 128]
        assert stats["dropped_pages"] == (12 if evict_prefix else 0)
        # History retains its two-argument get calls and per-batch refresh.
        assert all(len(args) == 2 for method, args in calls if method == "get")
        assert not any(method == "touch" for method, _ in calls)
        if not evict_prefix:
            assert torch.equal(host.data, expected)


@pytest.mark.parametrize("evict_prefix", [False, True])
def test_bytes_continuation_requires_resident_prefix(
    contract, shared_storage, monkeypatch, evict_prefix
):
    storage, _ = shared_storage
    page_bytes = contract.num_layers * contract.layer_nbytes
    actor = XavierBytesCacheActor(140 * page_bytes)
    monkeypatch.setattr(
        storage,
        "_rpc",
        lambda method, *args, **kwargs: getattr(actor, method)(*args, **kwargs),
    )
    storage.register_mem_pool_host(HostPool(140))
    namespace = storage._namespace
    keys = prefix_keys(list(range(560)), contract.block_size)
    other = prefix_keys(list(range(560, 1120)), contract.block_size)
    assert storage.batch_set_v1(keys[:128], torch.arange(512)) == [True] * 128
    if evict_prefix:
        assert storage.batch_set_v1(other, torch.arange(560)) == [True] * 140
        assert actor.contains(namespace, keys[:128]) == [False] * 128
        assert actor.exists(namespace, other) == 140
    before = list(actor._pages.items())
    stats = actor.get_stats()
    stored = storage.batch_set_v1(
        keys[128:], torch.arange(512, 560), SimpleNamespace(prefix_keys=keys[:128])
    )
    assert stored == [not evict_prefix] * 12
    if evict_prefix:
        assert actor.contains(namespace, keys[128:]) == [False] * 12
        # Rejection must preserve payloads, sizes and the complete eviction order.
        assert list(actor._pages.items()) == before
        assert actor.get_stats() == stats
        assert actor.contains(namespace, other) == [True] * 140
        assert actor.exists(namespace, other) == 140
    else:
        assert actor.contains(namespace, keys) == [True] * 140
        assert actor.exists(namespace, keys) == 140
        assert list(actor._pages) == list(reversed(keys))


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_at_miss", [False, True])
async def test_shared_prefix_split_reads_preserve_eviction_order(
    contract, shared_storage, monkeypatch, stop_at_miss
):
    storage, _ = shared_storage
    c = replace(contract, num_layers=1, num_kv_heads=1, head_dim=1024**2)
    storage._contract = c
    page_bytes = c.num_layers * c.layer_nbytes
    assert page_bytes == 16 * 1024**2
    capacity = 5 if stop_at_miss else 3
    control = XavierBytesCacheActor(capacity * page_bytes)
    namespace = control.configure(c.to_dict())["namespace"]
    keys = [f"{i:064x}" for i in range(8)]
    initial = keys[:3] + (keys[6:7] + keys[4:5] if stop_at_miss else [])
    read_keys = keys[:3] + (["f" * 64, keys[4]] if stop_at_miss else [])
    page = bytes(page_bytes)
    control.put(namespace, initial, [page] * capacity)
    assert len(control.get(namespace, read_keys)) == 3
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierBytesCacheActor, capacity * page_bytes, address=pool.external_address
        )
        storage._config.update(address=actor.address, uid=actor.uid)
        copied = []
        host = SimpleNamespace(
            dtype=torch.float16,
            page_size=c.block_size,
            layer_num=c.num_layers,
            head_num=c.num_kv_heads,
            head_dim=c.head_dim,
            layout="layer_first",
            set_from_flat_data_page=lambda index, data: copied.append(index),
        )
        await asyncio.to_thread(storage.register_mem_pool_host, host)
        assert storage._batch_size == 2
        assert (
            await actor.put(namespace, initial, [page] * capacity) == [True] * capacity
        )
        events = []
        rpc = storage._rpc

        def record(method, *args, **kwargs):
            events.append((method, args, kwargs))
            return rpc(method, *args, **kwargs)

        monkeypatch.setattr(storage, "_rpc", record)
        restored = await asyncio.to_thread(
            storage.batch_get_v1, read_keys, torch.arange(len(read_keys) * c.block_size)
        )
        assert restored == [True] * 3 + ([False] * 2 if stop_at_miss else [])
        assert copied == [0, c.block_size, 2 * c.block_size]
        assert await actor.put(namespace, keys[3:4], [page]) == [True]
        control.put(namespace, keys[3:4], [page])
        if stop_at_miss:
            # E follows the miss; G is an unrequested bystander. Touching E
            # would make G older, so E must be the first eviction victim.
            assert await actor.contains(namespace, keys[4:5]) == [False]
            assert await actor.contains(namespace, keys[:3]) == [True] * 3
            assert await actor.put(namespace, keys[5:6], [page]) == [True]
            control.put(namespace, keys[5:6], [page])
            assert await actor.contains(namespace, keys[6:7]) == [False]
            # After both untouched pages, eviction must reach the prefix tail.
            assert await actor.put(namespace, keys[7:8], [page]) == [True]
            control.put(namespace, keys[7:8], [page])
        checked = keys if stop_at_miss else keys[:4]
        survivors = await actor.contains(namespace, checked)
        expected = control.contains(namespace, checked)
        split_prefix = await actor.exists(namespace, keys[:3])
        single_prefix = control.exists(namespace, keys[:3])
        print(
            f"16 MiB pages, stop_at_miss={stop_at_miss}: "
            f"split={survivors}, single={expected}, "
            f"split_prefix={split_prefix}, single_prefix={single_prefix}"
        )
        assert (
            survivors
            == expected
            == [True, True, False, True]
            + ([False, True, False, True] if stop_at_miss else [])
        )
        assert split_prefix == single_prefix == 2
        reads = [
            (args[1], kwargs) for method, args, kwargs in events if method == "get"
        ]
        assert reads == [
            (read_keys[:2], {"refresh": False}),
            (read_keys[2:4], {"refresh": False}),
        ]
        touches = [args for method, args, _ in events if method == "touch"]
        assert touches == [(namespace, keys[:3])]


@pytest.mark.parametrize(
    "shared,method,missing",
    [
        (True, "put", 0),
        (True, "put", 128),
        (True, "get", 145),
        (False, "put", 0),
        (False, "get", 17),
    ],
)
def test_storage_continues_past_holes_only_for_native(
    contract, shared_storage, monkeypatch, shared, method, missing
):
    storage, _ = shared_storage
    storage._config["shared_prefix"] = shared
    page = torch.zeros(contract.num_layers * contract.layer_nbytes, dtype=torch.uint8)
    calls = []

    def rpc(op, *args):
        if op == "configure":
            return {"namespace": "test", "capacity_pages": 300} if shared else "test"
        calls.append(args[1])
        if method == "put":
            # A rejected canonical put can return False for the entire chain.
            return [len(calls) != missing // 128 + 1] * len(args[1])
        if shared:
            # Canonical reads return only the prefix before the first miss.
            count = min(len(args[1]), max(0, missing - int(args[1][0])))
            return [storage._to_canonical(page)] * count
        return [page if key != str(missing) else None for key in args[1]]

    monkeypatch.setattr(storage, "_rpc", rpc)
    storage.register_mem_pool_host(HostPool())
    keys = [str(index) for index in range(300)]
    fallback = [None if method == "get" else False] * 300
    args = ([page] * 300,) if method == "put" else ()
    result = storage._request(method, keys, fallback, *args)
    present = [value is not None for value in result] if method == "get" else result
    if shared:
        expected = [True] * missing + [False] * (300 - missing)
    elif method == "put":
        expected = [False] * 128 + [True] * 172
    else:
        expected = [key != str(missing) for key in keys]
    assert present == expected
    assert len(calls) == (missing // 128 + 1 if shared else 3)


@pytest.mark.parametrize("capacity", [7, 1000])
def test_shared_prefix_batches_respect_byte_limits(
    contract, shared_storage, monkeypatch, capacity
):
    storage, _ = shared_storage
    contract = replace(contract, head_dim=8192)
    storage._contract = contract
    page_bytes = contract.num_layers * contract.layer_nbytes
    storage._config["capacity_bytes"] = capacity * page_bytes
    sizes = []

    def rpc(method, *args):
        if method == "configure":
            return {"namespace": "test", "capacity_pages": 1000}
        sizes.append(len(args[2]))
        return [True] * len(args[1])

    monkeypatch.setattr(storage, "_rpc", rpc)
    monkeypatch.setattr(storage, "_to_canonical", lambda page: b"page")
    storage.register_mem_pool_host(
        SimpleNamespace(
            dtype=torch.float16,
            page_size=contract.block_size,
            layer_num=contract.num_layers,
            head_num=contract.num_kv_heads,
            head_dim=contract.head_dim,
            layout="layer_first",
        )
    )
    keys = [str(index) for index in range(100)]
    assert storage._request("put", keys, [False] * 100, [None] * 100) == [True] * 100
    limit = min(128, capacity, 32 * 1024**2 // page_bytes)
    assert sizes == [limit] * (100 // limit) + ([100 % limit] if 100 % limit else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["native", "lmcache"])
async def test_two_adapters_restore_remote_pages_and_fail_closed(
    contract, storage_class, monkeypatch, backend
):
    options = {}
    storages = []
    if backend == "lmcache":
        config, storages = mock_lmcache_backend(monkeypatch)
        options["cache_backend"] = config
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, 768, **options, address=pool.external_address, uid="cache"
        )
        config = SimpleNamespace(
            tp_size=1,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=False,
            extra_config={
                "address": actor.address,
                "uid": actor.uid,
                "contract": contract.to_dict(),
            },
        )
        source, target = storage_class(config), storage_class(config)
        source_pool, target_pool = HostPool(), HostPool()
        target_pool.data.zero_()
        await asyncio.to_thread(source.register_mem_pool_host, source_pool)
        await asyncio.to_thread(target.register_mem_pool_host, target_pool)
        indices = torch.arange(8)
        expected = source_pool.data[:, :, :8].clone()
        assert await asyncio.to_thread(source.batch_set_v1, ["a", "b"], indices) == [
            True,
            True,
        ]
        source_pool.data.zero_()
        assert await asyncio.to_thread(target.batch_exists, ["a", "missing", "b"]) == 1
        assert await asyncio.to_thread(target.batch_get_v1, ["a", "b"], indices) == [
            True,
            True,
        ]
        assert torch.equal(target_pool.data[:, :, :8], expected)
        stats = await actor.get_stats()
        assert stats["read_pages"] == 2
        assert stats["backend"] == backend
        assert stats["used_bytes"] == (768 if backend == "native" else 0)
        if backend == "lmcache":
            assert stats["backend_stats"]["l2_hits"] == 2
        assert await asyncio.to_thread(
            target.batch_get_v1, ["missing"], torch.arange(4)
        ) == [False]
        # Snapshot eviction and remote loss both become misses, preserving local computation.
        assert await asyncio.to_thread(
            source.batch_set_v1, ["c"], torch.arange(8, 12)
        ) == [True]
        if backend == "native":
            assert (await actor.get_stats())["evicted_pages"] == 1
        else:
            storages[0].pages.clear()
            assert await asyncio.to_thread(
                target.batch_get_v1, ["b"], torch.arange(4)
            ) == [False]
        await xo.destroy_actor(actor)
        if storages:
            assert storages[0].closed and storages[0].stopped
        assert await asyncio.to_thread(target.batch_get_v1, ["b"], torch.arange(4)) == [
            False
        ]
        source.close()
        target.close()
        for storage in (source, target):
            assert not storage._rpc_thread.is_alive()
            assert storage._rpc_loop.is_closed()
            storage.close()
        assert await asyncio.to_thread(target.batch_exists, ["b"]) == 0


def test_namespace_mismatch_and_bad_pages_do_not_mutate_cache(contract):
    actor = XavierCacheActor(768)
    fmt = {"engine": "sglang", "version": "0.5.21", "layout": "layer_first"}
    namespace = actor.configure(contract.to_dict(), fmt)
    with pytest.raises(ValueError, match="namespace"):
        actor.configure(
            replace(contract, tokenizer_fingerprint="e" * 64).to_dict(), fmt
        )
    with pytest.raises(ValueError, match="geometry"):
        actor.put(namespace, ["a"], [torch.zeros(192, dtype=torch.bfloat16)])
    with pytest.raises(ValueError, match="geometry"):
        actor.put(namespace, ["a"], [torch.zeros(191, dtype=torch.float16)])
    assert actor.get_stats()["pages"] == 0


def test_pd_lease_pins_complete_prefix_until_release(contract, monkeypatch):
    actor = XavierCacheActor(768)
    namespace = actor.configure(contract.to_dict(), {"layout": "layer_first"})
    page = torch.zeros(384, dtype=torch.uint8)
    assert actor.reserve_handoff(namespace, ["a", "b"]) is None
    actor.put(namespace, ["a", "b"], [page, page])
    ticket = actor.reserve_handoff(namespace, ["a", "b"])
    assert actor.validate_handoff(namespace, ["a", "b"], ticket)
    assert not actor.validate_handoff(namespace, ["b", "a"], ticket)
    assert actor.put(namespace, ["c"], [page]) == [False]
    actor.release_handoff(ticket)
    actor.release_handoff(ticket)
    assert actor.put(namespace, ["c"], [page]) == [True]
    assert not actor.validate_handoff(namespace, ["a", "b"], ticket)
    ticket = actor.reserve_handoff(namespace, ["c"])
    monkeypatch.setattr(
        "xinference.model.llm.xavier.backends.torch.storage.time.monotonic",
        lambda: float("inf"),
    )
    assert actor.get_stats()["active_handoffs"] == 0
    assert not actor.validate_handoff(namespace, ["c"], ticket)
    with pytest.raises(ValueError, match="budget"):
        actor.reserve_handoff(namespace, ["a", "b", "c"])


def test_pd_capacity_is_reserved_before_publication(contract, monkeypatch):
    actor = XavierCacheActor(768)
    namespace = actor.configure(contract.to_dict(), {"layout": "layer_first"})
    page = torch.zeros(384, dtype=torch.uint8)
    ticket = actor.prepare_handoff(namespace, ["a", "b"])
    assert not actor.validate_handoff(namespace, ["a", "b"], ticket)
    with pytest.raises(RuntimeError, match="active PD"):
        actor.prepare_handoff(namespace, ["other"])
    with pytest.raises(ValueError, match="budget"):
        actor.prepare_handoff(namespace, ["a", "b", "c"])
    # Backup may include an extra decode/tail page. It must not evict the
    # leased prompt prefix even if the budget holds exactly that prefix.
    assert actor.put(namespace, ["a", "b", "tail"], [page] * 3) == [True, True, False]
    assert actor.validate_handoff(namespace, ["a", "b"], ticket)
    actor.release_handoff(ticket)
    assert actor.get_stats()["pages"] == 0
    assert actor.put(namespace, ["other"], [page]) == [True]
    ticket = actor.prepare_handoff(namespace, ["pending"])
    assert actor.put(namespace, ["pending"], [page]) == [True]
    monkeypatch.setattr(
        "xinference.model.llm.xavier.backends.torch.storage.time.monotonic",
        lambda: float("inf"),
    )
    assert actor.get_stats()["active_handoffs"] == 0
    assert actor.exists(namespace, ["pending"]) == 0
    assert actor.exists(namespace, ["other"]) == 1


@pytest.fixture
def model_path(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "hidden_size": 16,
            }
        )
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    return str(tmp_path)


@pytest.mark.parametrize("field", ["layer_types", "head_dim", "num_key_value_heads"])
def test_null_optional_model_geometry_uses_defaults(model_path, field):
    path = Path(model_path) / "config.json"
    config = json.loads(path.read_text())
    config[field] = None
    path.write_text(json.dumps(config))
    cache = dict(role="decode")
    configure_xavier(model_path, {}, cache)
    contract = KVCacheContract.from_dict(cache["contract"])
    assert contract.head_dim == 4
    assert contract.num_kv_heads == (4 if field == "num_key_value_heads" else 2)


@pytest.mark.parametrize("field", ["head_dim", "num_key_value_heads"])
def test_zero_model_geometry_is_rejected(model_path, field):
    path = Path(model_path) / "config.json"
    config = json.loads(path.read_text())
    config[field] = 0
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Invalid"):
        configure_xavier(model_path, {}, dict(role="decode"))


@pytest.mark.asyncio
async def test_storage_reuses_one_thread_affine_loop_across_calling_threads(
    contract, storage_class, monkeypatch
):
    import concurrent.futures
    import threading

    config = SimpleNamespace(
        tp_size=1,
        pp_size=1,
        attn_cp_size=1,
        is_mla_model=False,
        extra_config=dict(address="unused", uid="unused", contract=contract.to_dict()),
    )
    from unittest.mock import AsyncMock

    calls = []

    async def stats():
        calls.append((threading.get_ident(), asyncio.get_running_loop()))
        return {"pages": 0}

    ref = SimpleNamespace(get_stats=stats)
    lookup = AsyncMock(return_value=ref)
    monkeypatch.setattr(xo, "actor_ref", lookup)
    storage = storage_class(config)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            assert executor.submit(storage.get_stats).result() == {"pages": 0}
            assert executor.submit(storage.get_stats).result() == {"pages": 0}
        assert calls[0] == calls[1]
        assert calls[0][0] == storage._rpc_thread.ident
        lookup.assert_awaited_once()
    finally:
        storage.close()
    assert storage._rpc_loop.is_closed()


def test_cross_engine_cannot_select_unfingerprinted_pt_weights(model_path):
    with pytest.raises(ValueError, match="automatic or safetensors"):
        configure_xavier(model_path, {"load_format": "pt"}, {"heterogeneous": True})


def test_launch_configuration_consumes_adapter_options(model_path):
    config = {"tp_size": 1, "page_size": 4}
    configure_xavier(model_path, config, {"address": "worker:1234", "uid": "cache"})
    extra = json.loads(config["hicache_storage_backend_extra_config"])
    assert (
        extra["interface_v1"] is True and extra["class_name"] == "XavierHiCacheStorage"
    )
    assert config["hicache_storage_backend"] == "dynamic"
    assert config["dtype"] == "float16" and config["enable_hierarchical_cache"] is True
    assert not extra.get("hicache_storage_pass_prefix_keys", False)
    assert KVCacheContract.from_dict(extra["contract"]).block_size == 4


def test_pd_uses_gpu_slots_and_rejects_cpu_hicache(model_path):
    cache = {"address": "worker:1234", "uid": "cache", "role": "decode"}
    config = {}
    configure_xavier(model_path, config, cache)
    assert config["disaggregation_mode"] == "decode"
    assert config["disaggregation_transfer_backend"] == "xavier"
    assert "enable_hierarchical_cache" not in config
    assert "hicache_storage_backend" not in config
    assert config["disaggregation_decode_enable_radix_cache"] is False
    with pytest.raises(ValueError, match="CPU HiCache"):
        configure_xavier(model_path, {"hicache_host_memory_mode": "cache"}, cache)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_rejects_decode_radix_cache_at_launch(model_path, role):
    with pytest.raises(ValueError, match="decode radix cache"):
        configure_xavier(
            model_path,
            {"disaggregation_decode_enable_radix_cache": True},
            {"address": "worker:1234", "uid": "cache", "role": role},
        )


@pytest.mark.parametrize("option,value", [("quantization", "awq")])
def test_pd_keeps_single_pool_requirements(model_path, option, value):
    # Replica sharing stores SGLang's own host pools; P/D still moves
    # canonical single-GPU pages and rejects what that contract cannot hold.
    with pytest.raises(ValueError):
        configure_xavier(
            model_path,
            {option: value},
            {"address": "worker:1234", "uid": "cache", "role": "decode"},
        )


@pytest.mark.parametrize(
    "option,value",
    [
        ("dp_size", 2),
        ("nnodes", 2),
        ("attn_cp_size", 2),
        ("dcp_size", 2),
        ("load_format", "dummy"),
        ("model_impl", "transformers"),
        ("tokenizer_mode", "slow"),
        ("tokenizer_backend", "fastokens"),
        ("model_loader_extra_config", '{"custom": true}'),
        ("dtype", "bfloat16"),
        ("kv_cache_dtype", "fp8"),
        ("enable_lora", True),
        ("speculative_algorithm", "EAGLE"),
        ("hicache_mem_layout", "page_first"),
        ("hicache_storage_backend", "file"),
    ],
)
def test_unsupported_engine_options_are_rejected(model_path, option, value):
    with pytest.raises(ValueError):
        configure_xavier(
            model_path, {option: value}, {"address": "worker:1234", "uid": "cache"}
        )


@pytest.mark.asyncio
async def test_large_hicache_batches_preserve_remote_pages_and_prefix_misses(
    contract, storage_class
):
    count = 259
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor,
            count * (contract.num_layers * contract.layer_nbytes),
            address=pool.external_address,
            uid="large-cache",
        )
        cfg = SimpleNamespace(
            tp_size=1,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=False,
            extra_config=dict(
                address=actor.address, uid=actor.uid, contract=contract.to_dict()
            ),
        )
        source, target = storage_class(cfg), storage_class(cfg)
        try:
            for adapter in (source, target):
                await asyncio.to_thread(adapter.register_mem_pool_host, HostPool())
            keys = [f"{i:064x}" for i in range(count)]
            pages = [
                torch.full(
                    ((contract.num_layers * contract.layer_nbytes) // 2,),
                    i,
                    dtype=torch.float16,
                )
                for i in range(count)
            ]
            assert await asyncio.to_thread(source.batch_set, keys, pages)
            assert await asyncio.to_thread(target.batch_exists, keys) == count
            restored = await asyncio.to_thread(target.batch_get, keys)
            assert all(torch.equal(a, b) for a, b in zip(restored, pages))
            missing = list(keys)
            missing[130] = "f" * 64
            assert await asyncio.to_thread(target.batch_exists, missing) == 130
            restored = await asyncio.to_thread(target.batch_get, missing)
            assert restored[130] is None and torch.equal(restored[258], pages[258])
        finally:
            source.close()
            target.close()


def test_bf16_checkpoint_cast_is_visible(model_path, caplog):
    import logging

    cfg_path = Path(model_path) / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["torch_dtype"] = "bfloat16"
    cfg_path.write_text(json.dumps(cfg))
    output = {"dtype": "auto"}
    with caplog.at_level(logging.WARNING):
        configure_xavier(str(model_path), output, {"address": "a", "uid": "u"})
    assert output["dtype"] == "float16"
    assert "BF16 checkpoint to FP16" in caplog.text


def test_inactive_plugin_does_not_import_or_patch_optional_sglang(monkeypatch):
    import builtins

    from ..xavier.plugin import register
    from ..xavier.settings import GPU_CONFIG_ENV

    monkeypatch.delenv(GPU_CONFIG_ENV, raising=False)
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("sglang"):
            raise ImportError("old or absent SGLang")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    register()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_shared_prefix_reads_foreign_pages_and_publishes_canonical_bytes(
    storage_class, monkeypatch, dtype
):
    from ...xavier.backends.bytes.storage import XavierBytesCacheActor
    from ...xavier.prefix import prefix_keys

    c = KVCacheContract("a" * 64, "b" * 64, "c" * 64, "d" * 64, 3, 2, 4, 4, dtype)
    actor = XavierBytesCacheActor(3 * c.num_layers * c.layer_nbytes)
    namespace = actor.configure(c.to_dict())["namespace"]
    adapter = storage_class(
        SimpleNamespace(
            tp_size=1,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=False,
            extra_config={"contract": c.to_dict(), "shared_prefix": True},
        )
    )
    adapter._namespace = namespace
    adapter.mem_pool_host = HostPool()
    adapter.mem_pool_host.data = adapter.mem_pool_host.data.to(getattr(torch, dtype))
    keys = prefix_keys(list(range(8)), 4, "customer-a")
    # Foreign page: layer-major, then K/V. HiCache uses K/V, then layers.
    expected = adapter.mem_pool_host.data[:, :, :4].clone()
    page = (
        expected.permute(1, 0, 2, 3, 4).contiguous().view(torch.uint8).numpy().tobytes()
    )
    actor.put(namespace, keys[:1], [page])
    adapter._rpc = lambda method, *args, **kwargs: getattr(actor, method)(
        *args, **kwargs
    )
    adapter.mem_pool_host.data.zero_()
    assert adapter.batch_get_v1(keys, torch.arange(8)) == [True, False]
    assert torch.equal(adapter.mem_pool_host.data[:, :, :4], expected)
    assert adapter.batch_set_v1(keys[:1], torch.arange(4)) == [True]
    assert actor.get(namespace, keys[:1]) == [page]
    assert adapter.batch_exists(prefix_keys(list(range(8)), 4, "customer-b")) == 0
    adapter.close()


@pytest.mark.parametrize("error", [ConnectionError, TimeoutError])
@pytest.mark.parametrize("method", ["get", "batch_get", "batch_get_v1"])
def test_shared_prefix_rpc_failure_returns_misses_and_next_read_recovers(
    storage_class, contract, error, method
):
    adapter = storage_class(
        SimpleNamespace(
            tp_size=1,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=False,
            extra_config={"contract": contract.to_dict(), "shared_prefix": True},
        )
    )
    adapter._namespace = contract.fingerprint
    adapter.mem_pool_host = HostPool()
    adapter.mem_pool_host.data.fill_(-1)
    untouched = adapter.mem_pool_host.data.clone()
    page = bytes(contract.num_layers * contract.layer_nbytes)
    fail_next = True

    def rpc(operation, namespace, keys):
        nonlocal fail_next
        assert operation == "get" and namespace == contract.fingerprint
        if fail_next:
            fail_next = False
            raise error("storage unavailable")
        return [page] * len(keys)

    adapter._rpc = rpc
    try:
        if method == "get":
            assert adapter.get("a") is None
            assert adapter.get("a") is not None
        elif method == "batch_get":
            assert adapter.batch_get(["a", "b"]) == [None, None]
            assert all(p is not None for p in adapter.batch_get(["a", "b"]))
        else:
            indices = torch.arange(2 * contract.block_size)
            assert adapter.batch_get_v1(["a", "b"], indices) == [False, False]
            assert torch.equal(adapter.mem_pool_host.data, untouched)
            assert adapter.batch_get_v1(["a", "b"], indices) == [True, True]
            assert torch.count_nonzero(adapter.mem_pool_host.data[:, :, :8]) == 0
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "dtype,other", [("float16", "bfloat16"), ("bfloat16", "float16")]
)
def test_host_page_dtype_error_names_contract_dtype(storage_class, dtype, other):
    c = KVCacheContract("a" * 64, "b" * 64, "c" * 64, "d" * 64, 3, 2, 4, 4, dtype)
    adapter = storage_class(
        SimpleNamespace(
            tp_size=1,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=False,
            extra_config={"contract": c.to_dict(), "shared_prefix": True},
        )
    )
    try:
        with pytest.raises(ValueError, match=f"requires {dtype} host pages"):
            adapter.batch_set(["key"], [torch.zeros(1, dtype=getattr(torch, other))])
    finally:
        adapter.close()


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_history_keeps_gpu_transport_and_enables_only_p_hicache(model_path, role):
    model_config = {}
    cache_config = dict(
        address="pd:1",
        uid="pd",
        role=role,
        heterogeneous=True,
        prefix_cache=dict(
            address="worker:1", uid="history", shared_prefix=True, write_behind=True
        ),
    )
    if role == "decode":
        with pytest.raises(ValueError, match="Only the prefill"):
            configure_xavier(str(model_path), model_config, cache_config)
        return
    configure_xavier(str(model_path), model_config, cache_config)
    assert model_config["disaggregation_mode"] == "prefill"
    assert model_config["disaggregation_transfer_backend"] == "xavier"
    assert model_config["enable_hierarchical_cache"]
    assert not model_config["disaggregation_decode_enable_radix_cache"]
    history = json.loads(model_config["hicache_storage_backend_extra_config"])
    assert history["address"] == "worker:1" and history["uid"] == "history"
    assert history["shared_prefix"] and "role" not in history
    assert history["hicache_storage_pass_prefix_keys"] is True
    assert history["contract"] == cache_config["contract"]


@pytest.mark.asyncio
async def test_lifecycle_binds_exact_salted_tokens_before_generation(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from ...xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag
    from ...xavier.prefix import prefix_keys
    from ..core import SGLANGModel

    tokens = list(range(129))
    model = SGLANGModel.__new__(SGLANGModel)
    model.model_uid = "model"
    model._engine = SimpleNamespace(
        get_tokenizer=lambda: SimpleNamespace(encode=lambda p: tokens)
    )
    model._xavier_cache_config = {
        "address": "storage",
        "uid": "cache",
        "contract": {"block_size": 64},
    }
    model._active_request_ids = set()
    model._model_config = {}
    model._non_stream_generate = AsyncMock(return_value={"text": "ok", "meta_info": {}})
    model._convert_state_to_completion = Mock(return_value="done")
    actor = SimpleNamespace(bind_cache_session=AsyncMock(return_value=True))
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=actor))
    session = CacheSessionTag("scoped", 0)
    assert (
        await model.async_generate(
            "prompt", {CACHE_SESSION_ARG: session, "cache_salt": "tenant"}
        )
        == "done"
    )
    actor.bind_cache_session.assert_awaited_once_with(
        session.to_dict(), prefix_keys(tokens, 64, "tenant")
    )
    args = model._non_stream_generate.call_args.kwargs
    assert args["_xavier_input_ids"] == tokens
    assert CACHE_SESSION_ARG not in args


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_parallel_host_pools_reassemble_and_restore_canonical_pages(
    storage_class, monkeypatch, dtype
):
    from ...xavier.parallel import ParallelKV

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.utils",
        SimpleNamespace(
            get_storage_hash_str=lambda tokens, page_size: prefix_keys(
                tokens, page_size, getattr(tokens, "cache_salt", None)
            )
        ),
    )
    model = KVCacheContract("a" * 64, "b" * 64, "c" * 64, "d" * 64, 4, 4, 8, 4, dtype)
    plan = ParallelKV(2, 2)
    actor = XavierBytesCacheActor(8 * model.num_layers * model.layer_nbytes)
    namespace = actor.configure(model.to_dict())["namespace"]
    keys = prefix_keys(list(range(8)), 4, "customer-a")
    full = (torch.arange(2 * 4 * 8 * 4 * 8).reshape(2, 4, 8, 4, 8) % 64).to(
        getattr(torch, dtype)
    )
    adapters = []
    try:
        for shard in range(plan.size):
            stage, rank = divmod(shard, 2)
            data = full[
                :, stage * 2 : (stage + 1) * 2, :, rank * 2 : (rank + 1) * 2
            ].clone()
            pool = SimpleNamespace(
                data=data,
                dtype=data.dtype,
                page_size=4,
                layer_num=2,
                start_layer=stage * 2,
                head_num=2,
                head_dim=8,
                layout="layer_first",
            )
            pool.get_data_page = lambda index, flat=True, data=data: data[
                :, :, index : index + 4
            ].flatten()
            pool.set_from_flat_data_page = lambda index, page, data=data: data[
                :, :, index : index + 4
            ].copy_(page.reshape(2, 2, 4, 2, 8))
            adapter = storage_class(
                SimpleNamespace(
                    tp_size=2,
                    tp_rank=rank,
                    pp_size=2,
                    pp_rank=stage,
                    attn_cp_size=1,
                    is_mla_model=False,
                    extra_config={
                        "contract": model.to_dict(),
                        "shared_prefix": True,
                        "writer": "replica-a",
                        "uid": "cache",
                    },
                )
            )
            adapter._rpc = lambda method, *args, **kwargs: getattr(actor, method)(
                *args, **kwargs
            )
            adapter.register_mem_pool_host(pool)
            adapters.append(adapter)
            assert adapter.batch_set_v1(keys, torch.arange(8)) == [True, True]
            if shard < plan.size - 1:
                assert actor.get(namespace, keys) == []
        assert len(actor.get(namespace, keys)) == 2
        for shard, adapter in enumerate(adapters):
            adapter.mem_pool_host.data.zero_()
            assert adapter.batch_get_v1(keys, torch.arange(8)) == [True, True]
            stage, rank = divmod(shard, 2)
            assert torch.equal(
                adapter.mem_pool_host.data,
                full[:, stage * 2 : (stage + 1) * 2, :, rank * 2 : (rank + 1) * 2],
            )
    finally:
        for adapter in adapters:
            adapter.close()
