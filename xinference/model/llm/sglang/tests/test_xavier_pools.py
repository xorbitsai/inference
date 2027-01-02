# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Multi-pool SGLang Xavier: tensor-parallel, quantized and DeepSeek-V4 models."""

import asyncio
import enum
import importlib.util
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest
import torch
import xoscar as xo

from ...xavier.backends.bytes.pools import PoolPageStore
from ...xavier.backends.torch.storage import XavierCacheActor
from ...xavier.contract import KVCacheContract
from ..xavier import config as xavier_config
from ..xavier.config import configure_xavier


class PoolName(str, enum.Enum):
    KV = "kv"
    SWA = "swa"
    C4 = "deepseek_v4_c4"

    def __str__(self):
        return self.value


class PoolHitPolicy(str, enum.Enum):
    ALL_PAGES = "all_pages"
    TRAILING_PAGES = "trailing_pages"
    BLOCK_GROUPS = "block_groups"


@dataclass
class PoolTransferResult:
    kv_hit_pages: int
    extra_pool_hit_pages: dict
    restorable_prefix_pages: Optional[List[int]] = None


@dataclass
class PoolTransfer:
    name: Any
    host_indices: Optional[torch.Tensor] = None
    keys: Optional[List[str]] = None
    hit_policy: PoolHitPolicy = PoolHitPolicy.ALL_PAGES
    extra: dict = field(default_factory=dict)


@pytest.fixture
def storage_class(monkeypatch):
    class Base:
        def register_mem_pool_host(self, pool):
            self.mem_pool_host = pool

        def register_mem_host_pool_v2(self, pool, name):
            if not hasattr(self, "registered_pools"):
                self.registered_pools = {}
            self.registered_pools[name] = pool

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.hicache_storage",
        SimpleNamespace(
            HiCacheStorage=Base,
            PoolHitPolicy=PoolHitPolicy,
            PoolTransferResult=PoolTransferResult,
        ),
    )
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.5.23")
    name = "xinference.model.llm.sglang.xavier._test_pool_storage"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "xavier/storage.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module.XavierHiCacheStorage


class LogicalPool:
    """DeepSeek-V4's KV anchor: allocation indices only, no bytes."""

    page_size = 4
    layout = "layer_first"
    layer_num = 0

    def get_dummy_flat_data_page(self):
        return torch.empty(0, dtype=torch.uint8)


class BytePool:
    layout = "layer_first"

    def __init__(self, page_size=4, item_bytes=6, pages=4, dtype=torch.uint8, layers=2):
        self.page_size = page_size
        self.layer_num = layers
        self.dtype = dtype
        self.data = torch.zeros(pages, self.layer_num, item_bytes, dtype=torch.uint8)

    def fill(self, seed):
        self.data.copy_(
            torch.arange(self.data.numel(), dtype=torch.int64)
            .add(seed)
            .remainder(251)
            .to(torch.uint8)
            .reshape(self.data.shape)
        )

    def get_dummy_flat_data_page(self):
        return torch.zeros(self.data[0].numel(), dtype=torch.uint8).view(self.dtype)

    def get_data_page(self, index, flat=True):
        return self.data[index // self.page_size].flatten().view(self.dtype)

    def set_from_flat_data_page(self, index, page):
        assert page.dtype == self.dtype
        self.data[index // self.page_size].copy_(
            page.view(torch.uint8).reshape(self.data[0].shape)
        )


def make_storage(
    storage_class, actor, replica, rank=0, size=2, mla=True, stage=0, stages=1
):
    config = SimpleNamespace(
        tp_rank=rank,
        tp_size=size,
        pp_rank=stage,
        pp_size=stages,
        attn_cp_size=1,
        dcp_size=1,
        is_mla_model=mla,
        extra_config={
            "address": actor.address,
            "uid": actor.uid,
            "pools": True,
            "replica": replica,
            "identity": {"weights": "w", "config": "c"},
        },
    )
    storage = storage_class(config)
    pools = {
        PoolName.KV: LogicalPool(),
        PoolName.C4: BytePool(item_bytes=6 + stage * 2),
        PoolName.SWA: BytePool(item_bytes=4, dtype=torch.bfloat16),
    }
    storage.register_mem_pool_host(pools[PoolName.KV])
    for name, pool in pools.items():
        storage.register_mem_host_pool_v2(pool, name)
    storage.on_host_pools_registered()
    return storage, pools


def transfers(keys, swa_keys=None):
    indices = torch.arange(len(keys) * 4)
    swa_keys = keys if swa_keys is None else swa_keys
    return [
        PoolTransfer(PoolName.C4, indices, list(keys), PoolHitPolicy.ALL_PAGES),
        PoolTransfer(
            PoolName.SWA,
            torch.arange(len(swa_keys) * 4),
            list(swa_keys),
            PoolHitPolicy.TRAILING_PAGES,
        ),
    ]


@pytest.mark.asyncio
async def test_replicas_share_mla_pools_across_tensor_parallel_ranks(
    storage_class, caplog
):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, 4096, address=pool.external_address, uid="cache"
        )
        writer, source = await asyncio.to_thread(
            make_storage, storage_class, actor, "replica-a"
        )
        reader, target = await asyncio.to_thread(
            make_storage, storage_class, actor, "replica-b", rank=1
        )
        source[PoolName.C4].fill(3)
        source[PoolName.SWA].fill(7)
        keys = ["p0", "p1"]
        indices = torch.arange(8)
        # Side pools first, then the anchor marker (SGLang's backup order).
        assert await asyncio.to_thread(writer.batch_set_v2, transfers(keys)) == {
            PoolName.C4: [True, True],
            PoolName.SWA: [True, True],
        }
        assert await asyncio.to_thread(writer.batch_set_v1, keys, indices) == [
            True,
            True,
        ]
        hit = await asyncio.to_thread(
            reader.batch_exists_v2, keys + ["missing"], transfers(keys, ["p1"])
        )
        assert hit.kv_hit_pages == 2 and hit.restorable_prefix_pages == [1, 2]
        assert await asyncio.to_thread(reader.batch_exists, keys) == 2
        caplog.set_level("DEBUG")
        assert await asyncio.to_thread(reader.batch_get_v2, transfers(keys)) == {
            PoolName.C4: [True, True],
            PoolName.SWA: [True, True],
        }
        assert torch.equal(target[PoolName.C4].data[:2], source[PoolName.C4].data[:2])
        assert torch.equal(target[PoolName.SWA].data[:2], source[PoolName.SWA].data[:2])
        assert "written by replica-a:4" in caplog.text
        # The logical anchor transfers nothing and reports success.
        assert await asyncio.to_thread(reader.batch_get_v1, keys, indices) == [
            True,
            True,
        ]
        stats = await actor.get_stats()
        assert stats["read_pages"] == 6 and stats["pools"] == {
            "kv": 0,
            "deepseek_v4_c4": 12,
            "swa": 8,
        }


@pytest.mark.asyncio
async def test_missing_side_pools_and_sharded_ranks_are_misses(storage_class):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, 4096, address=pool.external_address, uid="cache"
        )
        writer, _ = await asyncio.to_thread(
            make_storage, storage_class, actor, "a", mla=False
        )
        same_rank, _ = await asyncio.to_thread(
            make_storage, storage_class, actor, "b", mla=False
        )
        other_rank, _ = await asyncio.to_thread(
            make_storage, storage_class, actor, "b", rank=1, mla=False
        )
        keys = ["p0", "p1", "p2"]
        # Only the last page carries sliding-window state.
        await asyncio.to_thread(
            writer.batch_set_v2,
            [
                PoolTransfer(PoolName.C4, torch.arange(12), keys),
                PoolTransfer(PoolName.SWA, torch.arange(4), ["p2"]),
            ],
        )
        await asyncio.to_thread(writer.batch_set_v1, keys, torch.arange(12))
        hit = await asyncio.to_thread(
            same_rank.batch_exists_v2,
            keys,
            [
                PoolTransfer(PoolName.C4, None, keys),
                PoolTransfer(PoolName.SWA, None, ["p2"], PoolHitPolicy.TRAILING_PAGES),
            ],
        )
        # A window can restore only the prefix that ends on its stored page.
        assert hit.kv_hit_pages == 3 and hit.restorable_prefix_pages == [3]
        # TP-sharded pages are per rank: another rank's shard never matches.
        assert await asyncio.to_thread(other_rank.batch_exists, keys) == 0
        with pytest.raises(ValueError, match="hit policy"):
            await asyncio.to_thread(
                same_rank.batch_exists_v2,
                keys,
                [PoolTransfer(PoolName.C4, None, keys, PoolHitPolicy.BLOCK_GROUPS)],
            )
        # A mismatched host index count fails only that pool.
        assert await asyncio.to_thread(
            same_rank.batch_get_v2, [PoolTransfer(PoolName.C4, torch.arange(3), keys)]
        ) == {PoolName.C4: [False, False, False]}


@pytest.mark.asyncio
async def test_replicas_with_different_pool_layouts_cannot_share(storage_class):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, 4096, address=pool.external_address, uid="cache"
        )
        await asyncio.to_thread(make_storage, storage_class, actor, "a")
        config = SimpleNamespace(
            tp_rank=0,
            tp_size=2,
            pp_size=1,
            attn_cp_size=1,
            is_mla_model=True,
            extra_config={
                "address": actor.address,
                "uid": actor.uid,
                "pools": True,
                "identity": {"weights": "w", "config": "c"},
            },
        )
        storage = storage_class(config)
        storage.register_mem_pool_host(LogicalPool())
        storage.register_mem_host_pool_v2(BytePool(item_bytes=8), PoolName.C4)
        with pytest.raises(ValueError, match="differs between replicas"):
            await asyncio.to_thread(storage.on_host_pools_registered)
        # A single-pool contract cannot share the multi-pool namespace.
        contract = KVCacheContract(
            "a" * 64, "b" * 64, "c" * 64, "d" * 64, 3, 2, 4, 4, "float16"
        )
        with pytest.raises(ValueError, match="multi-pool"):
            await actor.configure(contract.to_dict(), {"layout": "layer_first"})


def test_context_parallel_storage_is_rejected(storage_class):
    config = SimpleNamespace(
        tp_rank=0,
        tp_size=4,
        pp_size=2,
        attn_cp_size=2,
        is_mla_model=True,
        extra_config={"pools": True, "identity": {}},
    )
    with pytest.raises(ValueError, match="CP"):
        storage_class(config)


@pytest.mark.asyncio
async def test_pipeline_ranks_share_one_budget_and_require_every_stage(storage_class):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        actor = await xo.create_actor(
            XavierCacheActor, 4096, address=pool.external_address, uid="pipeline-cache"
        )
        writers = await asyncio.gather(
            *(
                asyncio.to_thread(
                    make_storage,
                    storage_class,
                    actor,
                    "a",
                    rank=rank,
                    mla=False,
                    stage=stage,
                    stages=2,
                )
                for stage in range(2)
                for rank in range(2)
            )
        )
        try:
            keys, indices = ["p0", "p1"], torch.arange(8)
            first, source = writers[0]
            source[PoolName.C4].fill(17)
            await asyncio.to_thread(
                first.batch_set_v2, [PoolTransfer(PoolName.C4, indices, keys)]
            )
            await asyncio.to_thread(first.batch_set_v1, keys, indices)
            # A local anchor cannot skip prefill if the other PP stage is cold.
            assert await asyncio.to_thread(first.batch_exists, keys) == 0
            second, other = writers[2]
            other[PoolName.C4].fill(91)
            await asyncio.to_thread(
                second.batch_set_v2, [PoolTransfer(PoolName.C4, indices, keys)]
            )
            await asyncio.to_thread(second.batch_set_v1, keys, indices)
            assert await asyncio.to_thread(first.batch_exists, keys) == 2
            # A different TP slice still cannot read rank zero's pages.
            assert await asyncio.to_thread(writers[1][0].batch_exists, keys) == 0
            reader, target = await asyncio.to_thread(
                make_storage, storage_class, actor, "b", mla=False, stage=1, stages=2
            )
            try:
                result = await asyncio.to_thread(
                    reader.batch_get_v2, [PoolTransfer(PoolName.C4, indices, keys)]
                )
                assert result == {PoolName.C4: [True, True]}
                assert torch.equal(
                    target[PoolName.C4].data[:2], other[PoolName.C4].data[:2]
                )
                stats = await actor.get_stats()
                assert stats["capacity_bytes"] == 4096
                assert stats["used_bytes"] <= 4096
            finally:
                await asyncio.to_thread(reader.close)
        finally:
            await asyncio.gather(
                *(asyncio.to_thread(storage.close) for storage, _ in writers)
            )


def test_pipeline_registration_never_exposes_partial_or_changed_layout():
    actor = XavierCacheActor(64)
    identity = {"model": "verified"}
    first = actor.configure_pipeline_pools(identity, {"kv": {"page_bytes": 8}}, 0, 2)
    assert first is None and actor._pools is None
    namespace = actor.configure_pipeline_pools(
        identity, {"kv": {"page_bytes": 16}}, 1, 2
    )
    assert (
        actor.configure_pipeline_pools(identity, {"kv": {"page_bytes": 8}}, 0, 2)
        == namespace
    )
    with pytest.raises(ValueError, match="stage layout differs"):
        actor.configure_pipeline_pools(identity, {"kv": {"page_bytes": 4}}, 1, 2)
    with pytest.raises(ValueError, match="identity differs"):
        actor.configure_pipeline_pools(
            {"model": "different"}, {"kv": {"page_bytes": 8}}, 0, 2
        )


def test_pool_store_budget_keeps_chain_heads():
    store = PoolPageStore(10)
    namespace = store.configure({"model": 1}, {"a": {"page_bytes": 4}})
    entries = [["a", "h"], ["a", "m"], ["a", "t"]]
    # Only two pages fit: the head of the chain is kept, not the tail.
    assert store.put(namespace, entries, [b"0000", b"1111", b"2222"], "r") == [
        True,
        True,
        False,
    ]
    assert store.get(namespace, [["a", "h"]]) == {
        "pages": [b"0000"],
        "writers": {"r": 1},
    }
    # New pages evict the least recently used one first.
    assert store.put(namespace, [["a", "n"]], [b"3333"]) == [True]
    assert store.contains(namespace, entries) == [True, False, False]
    assert store.get_stats()["used_bytes"] == 8
    with pytest.raises(ValueError, match="geometry"):
        store.put(namespace, [["a", "x"]], [b"0"])
    with pytest.raises(ValueError, match="pool page key"):
        store.contains(namespace, [["b", "x"]])
    with pytest.raises(ValueError, match="cannot hold one complete page"):
        PoolPageStore(2).configure({}, {"a": {"page_bytes": 4}})


@pytest.mark.asyncio
async def test_lmcache_pool_store_preserves_sizes_shards_and_misses(monkeypatch):
    from ...xavier.tests.utils import mock_lmcache_backend

    config, storages = mock_lmcache_backend(monkeypatch)
    actor = XavierCacheActor(4096, cache_backend=config)
    schema = {
        "kv": {"page_bytes": 4},
        "swa": {"page_bytes": 7},
        "empty": {"page_bytes": 0},
    }
    entries = [
        ("kv", "hash@tp0"),
        ("kv", "hash@tp1"),
        ("swa", "hash@tp0"),
        ("empty", "hash"),
    ]
    pages = [b"tp-0", b"tp-1", b"swa-tp0", b""]
    namespace = actor.configure_pools({"model": 1}, schema)
    assert actor.configure_pools({"model": 1}, schema) == namespace
    with pytest.raises(ValueError, match="identity differs"):
        actor.configure_pools({"model": 2}, schema)
    assert len(storages) == 1
    storage = storages[0]
    try:
        assert actor.put_pool_pages(namespace, entries[:1], pages[:1], "a") == [True]
        assert (
            actor.put_pool_pages(namespace, entries[1:], pages[1:], "b") == [True] * 3
        )
        assert actor.contains_pool_pages(namespace, entries) == [True] * 4
        assert await actor.get_pool_pages(namespace, entries) == {
            "pages": pages,
            "writers": {"a": 1, "b": 3},
        }
        stats = actor.get_stats()
        assert stats["backend_stats"]["l2_hits"] == 3

        del storage.pages[next(iter(storage.pages))]
        assert await actor.get_pool_pages(namespace, entries) == {
            "pages": [None, *pages[1:]],
            "writers": {"b": 3},
        }
        assert actor.contains_pool_pages(namespace, entries) == [
            False,
            True,
            True,
            True,
        ]
    finally:
        await actor.__pre_destroy__()
    assert storage.stopped and storage.closed


@pytest.mark.asyncio
async def test_lmcache_pool_timeout_leaves_one_read_to_drain(monkeypatch):
    from ...xavier.tests.utils import mock_lmcache_backend

    config, storages = mock_lmcache_backend(monkeypatch)
    config["config"]["read_timeout"] = 0.05
    actor = XavierCacheActor(4096, cache_backend=config)
    namespace = actor.configure_pools({}, {"kv": {"page_bytes": 4}})
    entries = [("kv", "hash")]
    assert actor.put_pool_pages(namespace, entries, [b"data"]) == [True]
    release = threading.Event()
    original = storages[0].load
    reads = []

    def blocked_load(keys, *, page_bytes):
        reads.append(keys)
        release.wait(timeout=5)
        return original(keys, page_bytes=page_bytes)

    monkeypatch.setattr(storages[0], "load", blocked_load)
    try:
        for _ in range(2):
            assert await actor.get_pool_pages(namespace, entries) == {
                "pages": [None],
                "writers": {},
            }
        assert len(reads) == 1
        assert actor.contains_pool_pages(namespace, entries) == [True]
        assert actor.get_stats()["backend_stats"]["timeouts"] == 1
    finally:
        release.set()
        await actor.__pre_destroy__()
    assert storages[0].closed


@pytest.fixture
def deepseek_path(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v41",
                "quantization_config": {"quant_method": "fp8"},
                "vision_config": {"model_type": "deepseek_v41_vision"},
            }
        )
    )
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"one")
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"two")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}})
    )
    (tmp_path / "tokenizer.json").write_text("{}")
    return tmp_path


def _storage_config(model_config):
    return json.loads(model_config["hicache_storage_backend_extra_config"])


@pytest.fixture(autouse=True)
def fingerprint_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(xavier_config, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))


def test_deepseek_v41_shares_quantized_multimodal_pools_at_tp4(deepseek_path):
    model_config = {"tp_size": 4}
    cache = {
        "address": "worker:1234",
        "uid": "cache",
        "replica": "rep0",
        "sglang_version": "0.5.23",
    }
    configure_xavier(str(deepseek_path), model_config, cache)
    storage = _storage_config(model_config)
    assert storage["pools"] is True and storage["replica"] == "rep0"
    assert storage["prefetch_threshold"] == 256 and "contract" not in storage
    # SGLang chooses DeepSeek-V4's page size, dtype and attention backend.
    assert "page_size" not in model_config and "dtype" not in model_config
    assert model_config["enable_hierarchical_cache"] is True
    # DeepSeek-V4 host pools cannot be auto-sized; Xavier sets a ratio.
    assert model_config["hicache_ratio"] == 0.5
    assert "hicache_host_memory_fraction" not in model_config
    assert cache["pools"] is True and cache["identity"] == storage["identity"]
    changed = {"tp_size": 4}
    configure_xavier(str(deepseek_path), changed, {**cache, "replicas": 2})
    assert _storage_config(changed)["identity"] == storage["identity"]
    assert changed["hicache_ratio"] == 0.25


def test_checkpoints_with_equal_sizes_but_different_tensors_cannot_share(
    deepseek_path, tmp_path
):
    # Same file names, sizes, shard index, config and tokenizer; other tensors.
    other = tmp_path / "other-copy"
    other.mkdir()
    for file in deepseek_path.iterdir():
        if file.is_file():
            (other / file.name).write_bytes(file.read_bytes())
    (other / "model-00002-of-00002.safetensors").write_bytes(b"TWO")
    cache = {"address": "a", "uid": "c"}
    first, second = {"tp_size": 4}, {"tp_size": 4}
    configure_xavier(str(deepseek_path), first, dict(cache))
    configure_xavier(str(other), second, dict(cache))
    first_id = _storage_config(first)["identity"]
    second_id = _storage_config(second)["identity"]
    assert first_id["weights"] != second_id["weights"]
    store = PoolPageStore(4096)
    schema = {"kv": {"page_bytes": 0}}
    store.configure(first_id, schema)
    with pytest.raises(ValueError, match="differs between replicas"):
        store.configure(second_id, schema)


def test_checkpoints_whose_index_selects_other_shards_cannot_share(
    deepseek_path, tmp_path
):
    # Identical shard files; only the index changes which shard is loaded.
    other = tmp_path / "other-index"
    other.mkdir()
    for file in deepseek_path.iterdir():
        if file.is_file():
            (other / file.name).write_bytes(file.read_bytes())
    (other / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00002-of-00002.safetensors"}})
    )
    cache = {"address": "a", "uid": "c"}
    first, second = {"tp_size": 4}, {"tp_size": 4}
    configure_xavier(str(deepseek_path), first, dict(cache))
    configure_xavier(str(other), second, dict(cache))
    first_id = _storage_config(first)["identity"]
    second_id = _storage_config(second)["identity"]
    assert first_id["weights"] == second_id["weights"]
    assert first_id["weight_map"] != second_id["weight_map"]
    store = PoolPageStore(4096)
    schema = {"kv": {"page_bytes": 0}}
    store.configure(first_id, schema)
    with pytest.raises(ValueError, match="differs between replicas"):
        store.configure(second_id, schema)


def test_pool_sharing_rejects_loading_weights_outside_the_fingerprint(
    deepseek_path, tmp_path
):
    # Identical safetensors and index, different .pt weights: SGLang loads the
    # .pt files with load_format="pt", which the namespace does not cover.
    other = tmp_path / "other-pt"
    other.mkdir()
    for file in deepseek_path.iterdir():
        if file.is_file():
            (other / file.name).write_bytes(file.read_bytes())
    (deepseek_path / "model.pt").write_bytes(b"one")
    (other / "model.pt").write_bytes(b"two")
    for path in (deepseek_path, other):
        with pytest.raises(ValueError, match="automatic or safetensors"):
            configure_xavier(
                str(path),
                {"tp_size": 2, "load_format": "pt"},
                {"address": "a", "uid": "c"},
            )
    # Under "auto" SGLang selects the fingerprinted safetensors shards.
    configure_xavier(
        str(deepseek_path),
        {"tp_size": 2, "load_format": "auto"},
        {"address": "a", "uid": "c"},
    )


def test_malformed_safetensors_index_is_rejected(deepseek_path):
    (deepseek_path / "model.safetensors.index.json").write_text('{"weight_map": []}')
    with pytest.raises(ValueError, match="Invalid safetensors index"):
        configure_xavier(
            str(deepseek_path), {"tp_size": 4}, {"address": "a", "uid": "c"}
        )


def test_pinned_handoff_build_keeps_regular_xavier_version_floor(deepseek_path):
    cache = {"sglang_version": "0.5.6.post3.dev15657+gb69214f35e"}
    with pytest.raises(ValueError, match="SGLang >= 0.5.21"):
        configure_xavier(str(deepseek_path), {}, cache)
    with pytest.raises(ValueError, match="requires SGLang 0.5.23"):
        configure_xavier(str(deepseek_path), {}, dict(cache, scale_in="native"))


@pytest.mark.parametrize("version", ["0.5.21", "0.5.22"])
def test_pool_sharing_requires_the_host_pool_callback(deepseek_path, version):
    # These releases never call on_host_pools_registered(), which publishes
    # the shared namespace, so multi-pool sharing is refused at launch.
    with pytest.raises(ValueError, match="0.5.23"):
        configure_xavier(
            str(deepseek_path),
            {"tp_size": 4},
            {"address": "a", "uid": "c", "sglang_version": version},
        )


def test_tensor_parallel_text_models_use_pools_with_64_token_pages(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    model_config = {"tp_size": 2, "quantization": "fp8"}
    cache = {"address": "a", "uid": "c", "replicas": 2}
    configure_xavier(str(tmp_path), model_config, cache)
    assert model_config["page_size"] == 64
    assert _storage_config(model_config)["prefetch_threshold"] == 64
    # Replicas on one host split SGLang's per-engine host-memory share.
    assert model_config["hicache_host_memory_fraction"] == 0.25
    explicit = {"tp_size": 2, "hicache_ratio": 3.0}
    configure_xavier(str(tmp_path), explicit, dict(cache))
    assert explicit["hicache_ratio"] == 3.0
    assert "hicache_host_memory_fraction" not in explicit
    single = {"tp_size": 2}
    configure_xavier(str(tmp_path), single, {"address": "a", "uid": "c"})
    assert "hicache_host_memory_fraction" not in single


@pytest.mark.parametrize(
    "config,options,message",
    [
        ({"model_type": "gemma3"}, {"tp_size": 2}, "Qwen2, Qwen3, Llama and DeepSeek"),
        (
            {"model_type": "qwen3", "use_sliding_window": True},
            {"tp_size": 2},
            "full-attention",
        ),
        ({"model_type": "deepseek_v41"}, {"dp_size": 2}, "without DP"),
        (
            {"model_type": "deepseek_v41"},
            {"speculative_algorithm": "EAGLE"},
            "speculation",
        ),
        (
            {"model_type": "deepseek_v41"},
            {"hicache_storage_backend": "file"},
            "another HiCache",
        ),
    ],
)
def test_pool_mode_rejects_unvalidated_models_and_options(
    tmp_path, config, options, message
):
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match=message):
        configure_xavier(str(tmp_path), dict(options), {"address": "a", "uid": "c"})


def test_single_pool_path_accepts_sglang_v2_kv_registration(storage_class):
    # SGLang >= 0.5.23 registers ordinary models' KV pool through v2 as well.
    contract = KVCacheContract(
        "a" * 64, "b" * 64, "c" * 64, "d" * 64, 3, 2, 4, 4, "float16"
    )
    config = SimpleNamespace(
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        attn_cp_size=1,
        is_mla_model=False,
        extra_config={"address": "a", "uid": "c", "contract": contract.to_dict()},
    )
    storage = storage_class(config)
    pool = BytePool()
    storage.register_mem_host_pool_v2(pool, PoolName.KV)
    storage.on_host_pools_registered()
    assert storage.registered_pools[PoolName.KV] is pool


def test_scale_in_requires_supported_srt_layout(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 3})
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    cache = dict(address="a", uid="c", scale_in="native", sglang_version="0.5.23")
    single = {"tp_size": 1}
    configure_xavier(str(tmp_path), single, dict(cache, replicas=3))
    assert single["hicache_host_memory_fraction"] == 0.1667
    assert _storage_config(single)["scale_in"] == "native"
    assert _storage_config(single)["pools"]
    with pytest.raises(ValueError, match="max_replicas"):
        configure_xavier(str(tmp_path), {}, dict(cache))
    manual = {"hicache_ratio": 1.5}
    configure_xavier(str(tmp_path), manual, dict(cache, replicas=None))
    assert manual["hicache_ratio"] == 1.5
    assert "hicache_host_memory_fraction" not in manual
    pipeline = {"pp_size": 2}
    configure_xavier(str(tmp_path), pipeline, dict(cache, replicas=3))
    assert _storage_config(pipeline)["identity"]["num_hidden_layers"] == 3
    for options in (
        {"pp_size": 0},
        {"pp_size": 4},
        {"hicache_host_memory_mode": "buffer_only"},
    ):
        with pytest.raises(ValueError, match="SGLang Xavier scale-in"):
            configure_xavier(str(tmp_path), options, dict(cache))
    with pytest.raises(ValueError, match="0.5.23"):
        configure_xavier(str(tmp_path), {}, dict(cache, sglang_version="0.5.22"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
    with pytest.raises(ValueError, match="full-attention"):
        configure_xavier(str(tmp_path), {}, cache)


@pytest.mark.parametrize(
    "kind,arch",
    [
        ("deepseek_v2", "DeepseekV2ForCausalLM"),
        ("deepseek_v3", "DeepseekV3ForCausalLM"),
        ("glm_moe_dsa", "GlmMoeDsaForCausalLM"),
        ("deepseek_v4", "DeepseekV4ForCausalLM"),
        ("deepseek_v41", "DeepseekV41ForCausalLM"),
    ],
)
def test_mla_handoff_config(deepseek_path, kind, arch):
    config = dict(
        model_type=kind, architectures=[arch], kv_lora_rank=512, num_hidden_layers=4
    )
    if kind == "glm_moe_dsa":
        config.update(
            index_topk=2048, index_head_dim=128, indexer_types=["full"] * 3 + ["shared"]
        )
    if kind == "deepseek_v41":
        config["text_config"] = {"num_hidden_layers": 4}
    (deepseek_path / "config.json").write_text(json.dumps(config))
    cache = dict(
        address="a", uid="c", scale_in="lmcache", sglang_version="0.5.23", replicas=3
    )
    compressed = kind.startswith("deepseek_v4")
    options = dict(tp_size=2, pp_size=1 if compressed else 2)
    configure_xavier(str(deepseek_path), options, cache.copy())
    assert _storage_config(options)["identity"]["mla_model"] == kind
    if kind == "glm_moe_dsa":
        assert (
            _storage_config(options)["identity"]["indexer_types"]
            == config["indexer_types"]
        )
        with pytest.raises(ValueError, match="layer splitting"):
            configure_xavier(
                str(deepseek_path), {"enable_dsa_cache_layer_split": True}, cache.copy()
            )
    if compressed:
        assert "page_size" not in options
        with pytest.raises(ValueError, match="PP=1"):
            configure_xavier(str(deepseek_path), {"pp_size": 2}, cache.copy())
    else:
        assert options["page_size"] == 64
        with pytest.raises(ValueError, match="native MLA"):
            configure_xavier(str(deepseek_path), {"disable_mla": True}, cache.copy())
    with pytest.raises(ValueError, match="0.5.23"):
        configure_xavier(str(deepseek_path), {}, dict(cache, sglang_version="0.5.22"))


@pytest.mark.parametrize(
    "kind,arch",
    [
        ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
        ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
        ("qwen3_5_moe_text", "Qwen3_5MoeForCausalLM"),
        ("qwen4_exp", "Qwen4ExpForConditionalGeneration"),
        ("qwen4_moe", "Qwen4MoeForConditionalGeneration"),
    ],
)
def test_hybrid_handoff_config(deepseek_path, kind, arch, monkeypatch):
    qsa = kind.startswith("qwen4")
    layers = (["linear_attention"] * 3 + ["full_attention"]) * 2
    text = dict(layer_types=layers, num_hidden_layers=len(layers))
    if qsa:
        text.update(indexer_compress_ratio=4, ple_layer_ids=[2], hidden_size=8)
    config = dict(model_type=kind, architectures=[arch])
    config.update(text if kind.endswith("_text") else dict(text_config=text))
    (deepseek_path / "config.json").write_text(json.dumps(config))
    version = "1.0.1" if kind == "qwen4_moe" else "0.5.23"
    cache = dict(scale_in="lmcache", sglang_version=version, replicas=3)
    options = dict(tp_size=2, mamba_scheduler_strategy="extra_buffer")
    configure_xavier(str(deepseek_path), options, cache.copy())
    identity = _storage_config(options)["identity"]
    assert identity["hybrid_layers"] == layers and identity["qsa"] == qsa
    if qsa:
        assert identity["ple"] == dict(layers=[1], shape=[32, 9], context=2)
    assert not options["enable_multimodal"] and not options.get("language_model_only")
    assert options["page_size"] == options["mamba_track_interval"] == 64
    assert options["hicache_mem_layout"] == "page_first"
    assert options["mamba_radix_cache_strategy"] == "extra_buffer"
    assert "mamba_scheduler_strategy" not in options
    if kind == "qwen4_moe":
        import importlib.metadata

        dist = SimpleNamespace(read_text=lambda name: None)
        monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
        with pytest.raises(ValueError, match="pinned Qwen4"):
            configure_xavier(
                str(deepseek_path), {}, dict(cache, sglang_version="0.5.23")
            )
    for dtype in ("auto", "bf16", "bfloat16", "fp8_e4m3", "fp8_e5m2"):
        configure_xavier(str(deepseek_path), {"kv_cache_dtype": dtype}, cache.copy())
    for invalid in (
        {"mamba_radix_cache_strategy": "no_buffer"},
        {"mamba_scheduler_strategy": "no_buffer"},
        {"mamba_track_interval": 128},
        {"hicache_io_backend": "direct"},
        {"page_size": 1},
        {"enable_int8_mamba_checkpoint": True},
        {"enable_unified_memory": True},
        {"enable_multimodal": True},
        {"hicache_mem_layout": "layer_first"},
        {"enable_kv_cache_sharding": True},
        {"kv_cache_dtype": "mxfp8"},
        {"kv_cache_dtype": "nvfp4"},
        {"kv_cache_dtype": "fp4_mx_block16"},
        {"kv_cache_dtype": "fp4_e4m3_block16"},
    ):
        with pytest.raises(ValueError, match="hybrid Qwen|page_first"):
            configure_xavier(str(deepseek_path), invalid, cache.copy())
    with pytest.raises(ValueError, match="SGLang"):
        configure_xavier(str(deepseek_path), {}, dict(cache, scale_in=None))
    for invalid in (
        {"num_hidden_layers": len(layers) + 1},
        {"layer_types": ["full_attention"] * len(layers)},
        {"use_sliding_window": True},
        {"indexer_compress_ratio": 2},
    ):
        bad = dict(config)
        if "text_config" in bad:
            bad["text_config"] = dict(text, **invalid)
        else:
            bad.update(invalid)
        (deepseek_path / "config.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="layer or index layout"):
            configure_xavier(str(deepseek_path), {}, cache.copy())
    config["architectures"] = ["Unknown"]
    (deepseek_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="scale-in"):
        configure_xavier(str(deepseek_path), {}, dict(cache, sglang_version="0.5.23"))


@pytest.mark.asyncio
async def test_hybrid_handoff_rejects_media_before_prefill():
    from ..core import InvalidModelRequestError, SGLANGVisionModel

    model = object.__new__(SGLANGVisionModel)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "test.png"}}],
        }
    ]
    model._validate_hybrid_handoff_input(messages)
    model._xavier_cache_config = {
        "identity": {"hybrid_layers": ["linear_attention", "full_attention"]}
    }
    model._validate_hybrid_handoff_input(
        [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    )
    with pytest.raises(InvalidModelRequestError, match="text input only"):
        await model.async_chat(messages)
    with pytest.raises(InvalidModelRequestError, match="text input only"):
        await model.async_count_tokens(messages)
    with pytest.raises(InvalidModelRequestError, match="text input only"):
        await model.async_generate("hello", image_data=["test.png"])


def test_qwen4_handoff_source_build(monkeypatch):
    import importlib.metadata

    revision = "b69214f35e86050e9e7663fefb0836c2b630b323"
    source = {"vcs_info": {"commit_id": revision}}
    dist = SimpleNamespace(read_text=lambda name: json.dumps(source))
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
    assert xavier_config._qwen4_handoff_build("0.5.25.dev123")
    source = {"dir_info": {"editable": True}}
    for length in (7, 8, 10, 40):
        assert xavier_config._qwen4_handoff_build(f"0.5.25.dev123+g{revision[:length]}")
    assert not xavier_config._qwen4_handoff_build("0.5.25.dev123+gb69214")
    assert not xavier_config._qwen4_handoff_build(f"0.5.25.dev123+g{revision[:9]}0")
    assert not xavier_config._qwen4_handoff_build("0.5.23")


@pytest.fixture
def scale_in_command(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.unified_cache.component_type",
        SimpleNamespace(ComponentType=SimpleNamespace(FULL=0, SWA=1, MAMBA=2)),
    )
    command = tmp_path / "command"
    command.touch()
    return command


@pytest.mark.parametrize("qsa,pp", [(False, 1), (True, 1), (True, 2)])
def test_hybrid_handoff_checkpoints(
    storage_class, scale_in_command, monkeypatch, qsa, pp
):
    from ...xavier.backends.bytes.storage import XavierReplicaCacheActor
    from ..xavier.scale_in import hybrid_layouts, preserve

    # Uneven stages have different maxima for KV and recurrent state.
    layers = (["linear_attention"] * 3 + ["full_attention"]) * 3
    spans = [(0, 12)] if pp == 1 else [(0, 6), (6, 12)]
    identity = dict(hybrid_layers=layers, qsa=qsa)
    if qsa:
        identity["ple"] = dict(layers=[1], shape=[32, 9], context=2)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.distributed.utils",
        SimpleNamespace(get_pp_indices=lambda count, stage, size: spans[stage]),
    )
    actor = XavierReplicaCacheActor(1 << 20)
    lease = actor.begin_scale_in()

    def replica(rank):
        stage = rank if pp == 2 else 0
        start, end = spans[stage]
        full = layers[start:end].count("full_attention")
        linear = end - start - full
        storage = storage_class(
            SimpleNamespace(
                tp_size=2 // pp,
                tp_rank=rank % (2 // pp),
                pp_size=pp,
                pp_rank=stage,
                is_mla_model=False,
                extra_config=dict(
                    pools=True,
                    scale_in="native",
                    identity=identity,
                ),
            )
        )
        storage._rpc = lambda method, *args, deadline=None: getattr(actor, method)(
            *args
        )
        kv = BytePool(page_size=64, layers=full, item_bytes=128)
        extras = []
        if qsa and stage == 0:
            extras = [
                torch.full((4, 32, 9), rank + 7, dtype=torch.int16),
                torch.arange(8, dtype=torch.long).reshape(4, 2),
            ]
        size = linear * 8 + sum(b[0].nbytes for b in extras)
        state = BytePool(page_size=1, layers=1, item_bytes=size)
        state.size = 4
        state.num_mamba_layers = linear
        state.buffer_info = SimpleNamespace(
            temporal=torch.full((linear, 4, 1), rank + 1, dtype=torch.float32),
            conv=(torch.arange(linear * 8, dtype=torch.int16).reshape(linear, 4, 2),),
        )
        state.slot_state_device_tensors = extras
        pools = {"kv": kv, "mamba": state}
        if qsa:
            pools["indexer"] = BytePool(page_size=64, layers=full)
        for name, pool in pools.items():
            pool.layout = "page_first"
            if name == "kv":
                storage.register_mem_pool_host(pool)
            storage.register_mem_host_pool_v2(pool, name)
        storage.on_host_pools_registered()
        return storage, pools

    registrations = set()
    for rank in range(2):
        storage, pools = replica(rank)
        registrations.add((storage._namespace, storage._slot_bytes))
        if qsa:
            assert storage._slot_bytes == (9 if pp == 1 else 5) * 8 + 32 * 9 * 2 + 16
        for pool in pools.values():
            pool.fill(rank + 1)
        depth = pools["kv"].layer_num
        kv = (
            torch.arange(2 * depth * 128, dtype=torch.uint8).reshape(2, 128, depth)
            + rank
        )
        if qsa:
            pools["indexer"].device_buffers = list(pools["indexer"].data.unbind(1))
        device = SimpleNamespace(
            full_kv_pool=SimpleNamespace(
                get_cpu_copy=lambda indices: [[kv[:, indices, i]] for i in range(depth)]
            ),
            _mamba_translate=lambda slots: slots,
        )
        host = SimpleNamespace(host_value=torch.arange(64), value=None)
        checkpoint = SimpleNamespace(host_value=torch.tensor([0]), value=None)
        gpu = SimpleNamespace(host_value=None, value=torch.arange(128))
        last = SimpleNamespace(host_value=None, value=torch.tensor([2]))
        tail = SimpleNamespace(
            key=range(128),
            hash_value=["b", "c"],
            children={},
            component=lambda ct: gpu if ct == 0 else last,
        )
        head = SimpleNamespace(
            key=range(64),
            hash_value=["a"],
            children={1: tail},
            component=lambda ct: host if ct == 0 else checkpoint,
        )
        tree = SimpleNamespace(
            tree_core=SimpleNamespace(root_node=SimpleNamespace(children={1: head})),
            page_size=64,
            cache_controller=SimpleNamespace(storage_backend=storage),
            sidecar_pool_specs=(
                [SimpleNamespace(pool_name="indexer", indices_from_pool="kv")]
                if qsa
                else []
            ),
        )
        scheduler = SimpleNamespace(
            tree_cache=tree,
            is_fully_idle=lambda: True,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: device),
        )
        args = (scheduler, lease, time.monotonic() + 90, scale_in_command)
        result = preserve(*args)
        assert result["blocks"] == 3
        # Evicted state leaves the same KV keys, but a different rank inventory.
        last.value = None
        assert preserve(*args)["digest"] != result["digest"]
        last.value = torch.tensor([1, 2])
        with pytest.raises(ValueError, match="checkpoint slot"):
            preserve(*args)
        if pp == 2:
            # A valid local stage must still reject a peer missing either pool.
            start, end = spans[1 - rank]
            for kind, pool_name in (
                ("linear_attention", "kv"),
                ("full_attention", "mamba"),
            ):
                invalid = layers.copy()
                invalid[start:end] = [kind] * (end - start)
                with pytest.raises(
                    ValueError,
                    match=f"Invalid SGLang hybrid Qwen pipeline pool: {pool_name}",
                ):
                    hybrid_layouts(storage, dict(identity, hybrid_layers=invalid))
        if qsa:
            last.value = torch.tensor([2])
            pools["mamba"].slot_state_device_tensors = [torch.zeros(4, 2)]
            with pytest.raises(ValueError, match="PLE checkpoint"):
                storage.on_host_pools_registered()
            tree.sidecar_pool_specs.clear()
            with pytest.raises(ValueError, match="sidecar"):
                preserve(*args)
            del storage._layouts["indexer"]
            with pytest.raises(ValueError, match="hybrid Qwen pools"):
                storage.on_host_pools_registered()

    assert len(registrations) == 1
    actor.release_scale_in(lease)
    for rank in range(2):
        reader, pools = replica(rank)
        keys = ["a", "b", "c"]
        transfers = [
            PoolTransfer(
                "mamba", torch.arange(2), ["a", "c"], PoolHitPolicy.TRAILING_PAGES
            )
        ]
        if qsa:
            transfers.append(PoolTransfer("indexer", torch.arange(192), keys))
        lookup = [
            PoolTransfer("mamba", keys=[""], hit_policy=PoolHitPolicy.TRAILING_PAGES),
            *transfers[1:],
        ]
        full = reader.batch_exists_v2(keys, lookup)
        assert full.restorable_prefix_pages == [1, 3]
        expected = {"kv": 3, "mamba": 3}
        if qsa:
            expected["indexer"] = 3
        assert full.extra_pool_hit_pages == expected
        partial = reader.batch_exists_v2(keys[:2], lookup)
        assert partial.kv_hit_pages == 1
        expected = {"kv": 2, "mamba": 1}
        if qsa:
            expected["indexer"] = 2
        assert partial.extra_pool_hit_pages == expected
        miss = reader.batch_exists_v2(["other"], lookup)
        assert miss.kv_hit_pages == 0
        assert miss.extra_pool_hit_pages == {}
        assert reader.batch_get_v1(keys, torch.arange(192)) == [True] * 3
        assert all(all(ok) for ok in reader.batch_get_v2(transfers).values())
        depth = pools["kv"].layer_num
        expected = (
            torch.arange(2 * depth * 128, dtype=torch.uint8).reshape(2, 128, depth)
            + rank
        )
        assert torch.equal(pools["kv"].get_data_page(64), expected[:, :64].flatten())
        state = pools["mamba"].buffer_info
        fields = [t[:, 2] for t in (state.temporal, *state.conv)]
        fields.extend(t[2] for t in pools["mamba"].slot_state_device_tensors)
        raw = torch.cat([t.contiguous().view(torch.uint8).flatten() for t in fields])
        assert torch.equal(pools["mamba"].get_data_page(1), raw)
        for pool in pools.values():
            assert pool.get_data_page(0)[0].item() == rank + 1
        if qsa:
            assert pools["indexer"].get_data_page(128)[0].item() == rank + 1 + 6 * depth


def _mla_scheduler(storage, sources, host_window=False):
    host = SimpleNamespace(host_value=torch.arange(4), value=None)
    gpu = SimpleNamespace(host_value=None, value=torch.arange(8, 12))
    window = SimpleNamespace(host_value=None, value=torch.arange(12, 16))
    if host_window:
        window.host_value, window.value = window.value, None
    evicted = SimpleNamespace(host_value=None, value=None)
    leaf = SimpleNamespace(
        hash_value=["b"],
        key=range(4),
        children={},
        component=lambda ct: (gpu, window)[ct],
    )
    head = SimpleNamespace(
        hash_value=["a"],
        key=range(4),
        children={1: leaf},
        component=lambda ct: (host, evicted)[ct],
    )
    tree = SimpleNamespace(
        tree_core=SimpleNamespace(root_node=SimpleNamespace(children={1: head})),
        page_size=4,
        sidecar_pool_specs=[
            SimpleNamespace(pool_name=k, indices_from_pool=v)
            for k, v in sources.items()
        ],
        cache_controller=SimpleNamespace(storage_backend=storage),
    )
    return SimpleNamespace(
        tree_cache=tree,
        is_fully_idle=lambda: True,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: None),
    )


@pytest.mark.parametrize(
    "kind,host_window",
    [
        ("deepseek_v3", False),
        ("glm_moe_dsa", False),
        ("deepseek_v4", False),
        ("deepseek_v4", True),
        ("deepseek_v41", False),
    ],
)
def test_scale_in_replicated_pools(storage_class, scale_in_command, kind, host_window):
    from ...xavier.backends.bytes.storage import XavierReplicaCacheActor
    from ..xavier import scale_in

    actor = XavierReplicaCacheActor(4096)
    lease = actor.begin_scale_in()
    compressed = kind.startswith("deepseek_v4")
    glm = kind == "glm_moe_dsa"
    sources = {}
    if glm:
        sources["indexer"] = "kv"
    if kind == "deepseek_v41":
        sources = {
            "deepseek_v4_c2": "kv",
            "deepseek_v4_c2_indexer": "kv",
        }
    if kind == "deepseek_v4":
        sources = {"deepseek_v4_c4": "kv", "deepseek_v4_c4_state": "swa"}

    def replica(rank):
        identity = {"mla_model": kind}
        pools = {"kv": LogicalPool() if compressed else BytePool(item_bytes=8)}
        if compressed:
            pools["swa"] = BytePool()
        for name in sources:
            pools[name] = BytePool(item_bytes=4, layers=1)
        if glm:
            identity["indexer_types"] = ["full", "shared"]
            idx = pools["indexer"]
            idx.start_layer, idx.end_layer, idx._live_target_layers = 0, 2, [0]
        config = dict(pools=True, scale_in="native", identity=identity)
        storage = storage_class(
            SimpleNamespace(
                tp_rank=rank, tp_size=2, is_mla_model=True, extra_config=config
            )
        )
        storage._rpc = lambda method, *args, deadline=None: getattr(actor, method)(
            *args
        )
        storage.register_mem_pool_host(pools["kv"])
        for name, pool in pools.items():
            storage.register_mem_host_pool_v2(pool, name)
        storage.on_host_pools_registered()
        return storage, pools

    donor, pools = replica(0)
    reader, target = replica(1)
    expected = {}
    for i, (name, pool) in enumerate(pools.items()):
        if not pool.layer_num:
            continue
        pool.fill(i * 29)
        data = pool.data.clone().add_(11)
        if name == "kv":
            pool.device_kv_buffers = [t.reshape(-1, 1, 2) for t in data.unbind(1)]
        elif name == "indexer":
            pool.packed_device_index_buffers = data.unbind(1)
        elif name.endswith("_state"):
            pool.device_page_views = data.unbind(1)
        else:
            pool.device_buffers = data.unbind(1)
        # FULL and SWA page numbers are independent.
        if sources.get(name, name) == "swa":
            expected[name] = pool.data[3] if host_window else data[3]
        else:
            expected[name] = data[2]

    scheduler = _mla_scheduler(donor, sources, host_window)
    tree = scheduler.tree_cache

    def preserve(storage):
        tree.cache_controller.storage_backend = storage
        return scale_in.preserve(
            scheduler, lease, time.monotonic() + 90, scale_in_command
        )

    # A budget one slot short must fail before writing even the anchor.
    count = sum(1 if sources.get(name, name) == "swa" else 2 for name in pools)
    actor._capacity = count - 1
    with pytest.raises(RuntimeError, match="cannot reserve"):
        preserve(donor)
    actor._capacity = count
    # Non-writers still report their inventories for the all-rank check.
    other = preserve(reader)
    assert actor.get_stats()["stored_pages"] == 0
    assert preserve(donor) == other and other["blocks"] == 2
    transfers = []
    for name in pools:
        trailing = sources.get(name, name) == "swa"
        keys = ["b"] if trailing else ["a", "b"]
        transfers.append(
            PoolTransfer(
                name,
                torch.arange(len(keys) * 4),
                keys,
                PoolHitPolicy.TRAILING_PAGES if trailing else PoolHitPolicy.ALL_PAGES,
            )
        )
    assert actor.get_stats()["stored_pages"] == sum(len(t.keys) for t in transfers)
    assert reader.batch_exists_v2(
        ["a", "b"], transfers[1:]
    ).restorable_prefix_pages == ([2] if compressed else [1, 2])
    assert all(all(hits) for hits in reader.batch_get_v2(transfers).values())
    for name, data in expected.items():
        trailing = sources.get(name, name) == "swa"
        if not trailing:
            assert torch.equal(target[name].data[0], pools[name].data[0])
        assert torch.equal(target[name].data[0 if trailing else 1], data)
    if sources:
        actor.release_scale_in(lease)
        name = next(reversed(sources))
        key = donor._page_keys([donor._entry(name, "b")])[0]
        del actor._pages[key]
        # The anchor is present but its sidecar is missing.
        assert reader.batch_exists_v2(
            ["a", "b"], transfers[1:]
        ).restorable_prefix_pages == ([] if compressed else [1])
        tree.sidecar_pool_specs.pop()
        with pytest.raises(ValueError, match="sidecar"):
            preserve(donor)


def test_swa_suffix_uses_only_trailing_hashes():
    from ..xavier.scale_in import _inventory, _mla_page

    suffix = SimpleNamespace(host_value=torch.arange(4), value=None)
    node = SimpleNamespace(
        hash_value=["a", "b"],
        key=range(8),
        children={},
        component=lambda _: suffix,
    )
    root = SimpleNamespace(children={1: node})
    pages = _inventory(root, 4, 1, lambda: None, window=True)
    assert list(pages) == ["b"]
    with pytest.raises(ValueError, match="Incomplete"):
        _inventory(root, 4, 0, lambda: None)
    suffix.host_value[1] = 3
    with pytest.raises(ValueError, match="contiguous"):
        _mla_page(BytePool(), pages["b"])


def test_glm_uneven_pipeline_handoff(
    storage_class, scale_in_command, monkeypatch, caplog
):
    from ...xavier.backends.bytes.storage import XavierReplicaCacheActor
    from ..xavier import scale_in

    spans = [(0, 3), (3, 5)]
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.distributed.utils",
        SimpleNamespace(get_pp_indices=lambda n, stage, size: spans[stage]),
    )
    actor = XavierReplicaCacheActor(512)
    lease = actor.begin_scale_in()
    identity = dict(
        mla_model="glm_moe_dsa",
        num_hidden_layers=5,
        indexer_types=["full", "full", "shared", "full", "shared"],
    )

    def register(stage, live):
        storage = storage_class(
            SimpleNamespace(
                tp_rank=0,
                tp_size=1,
                pp_rank=stage,
                pp_size=2,
                is_mla_model=True,
                extra_config=dict(pools=True, scale_in="native", identity=identity),
            )
        )
        storage._rpc = lambda method, *args, deadline=None: getattr(actor, method)(
            *args
        )
        start, end = spans[stage]
        kv = BytePool(item_bytes=8, layers=end - start, dtype=torch.bfloat16)
        index = BytePool(item_bytes=4, layers=len(live))
        kv.start_layer = index.start_layer = start
        index.end_layer = end
        index._live_target_layers = live
        storage.register_mem_pool_host(kv)
        storage.register_mem_host_pool_v2(index, "indexer")
        storage.on_host_pools_registered()
        return storage

    with pytest.raises(ValueError, match="indexer layers"):
        register(1, [1])

    live_layers = [[0, 1], [0]]
    donors = [register(stage, live) for stage, live in enumerate(live_layers)]
    assert donors[0]._namespace == donors[1]._namespace
    caplog.set_level("INFO", logger=scale_in.__name__)
    expected = {}
    results = []
    for stage, donor in enumerate(donors):
        for i, name in enumerate(("kv", "indexer")):
            assert donor._entry(name, "a") == [f"{name}@pp{stage}", "a"]
            pool = donor._registered(name)
            pool.fill(stage * 64 + i * 32)
            device = pool.data + 11
            if name == "kv":
                pool.device_kv_buffers = [
                    t.contiguous().view(pool.dtype).reshape(-1, 1, 1)
                    for t in device.unbind(1)
                ]
            else:
                pool.packed_device_index_buffers = device.unbind(1)
            expected[stage, name] = torch.stack([pool.data[0], device[2]])
        scheduler = _mla_scheduler(donor, {"indexer": "kv"})
        results.append(
            scale_in.preserve(scheduler, lease, time.monotonic() + 90, scale_in_command)
        )

    assert results[0] == results[1] and results[0]["blocks"] == 2
    assert actor.get_stats()["stored_pages"] == 8
    message = (
        "Confirmed 2 reusable KV blocks before scale-in (4 of 4 pool pages backfilled)"
    )
    assert caplog.messages.count(message) == 2
    actor.release_scale_in(lease)
    # Restore both stages after both writes so a key collision cannot go unnoticed.
    for stage, live in enumerate(live_layers):
        reader = register(stage, live)
        assert reader._namespace == donors[stage]._namespace
        transfers = [
            PoolTransfer(name, torch.arange(8), ["a", "b"])
            for name in ("kv", "indexer")
        ]
        assert reader.batch_get_v2(transfers) == {
            "kv": [True, True],
            "indexer": [True, True],
        }
        for name in ("kv", "indexer"):
            assert torch.equal(reader._registered(name).data[:2], expected[stage, name])


@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2), (2, 2)])
def test_scale_in_preserves_device_and_host_pages_per_rank(
    storage_class, scale_in_command, monkeypatch, tp, pp
):
    from functools import partial

    from ...xavier.backends.bytes.storage import XavierReplicaCacheActor
    from ..xavier import scale_in

    preserve = partial(
        scale_in.preserve, deadline=time.monotonic() + 90, command=scale_in_command
    )
    spans = [(0, 2)] if pp == 1 else [(0, 1), (1, 3)]
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.distributed.utils",
        SimpleNamespace(get_pp_indices=lambda count, stage, size: spans[stage]),
    )
    actor = XavierReplicaCacheActor(tp * pp * 2 * 16)
    lease = actor.begin_scale_in()

    def replica(rank):
        stage, lane = divmod(rank, tp)
        start, end = spans[stage]
        storage = storage_class(
            SimpleNamespace(
                tp_rank=lane,
                tp_size=tp,
                pp_rank=stage,
                pp_size=pp,
                is_mla_model=False,
                extra_config=dict(
                    pools=True,
                    scale_in="native",
                    identity={"weights": "w", "num_hidden_layers": spans[-1][1]},
                ),
            )
        )
        storage._rpc = lambda method, *args, deadline=None: getattr(actor, method)(
            *args
        )
        pool = BytePool(item_bytes=8, layers=end - start)
        pool.start_layer = start
        storage.register_mem_pool_host(pool)
        storage.on_host_pools_registered()
        assert storage.get_stats() is None
        return storage

    def node(key, host, **children):
        data = SimpleNamespace(
            host_value=torch.arange(4) if host else None,
            value=None if host else torch.arange(4),
        )
        return SimpleNamespace(
            hash_value=[key], component=lambda _: data, key=range(4), children=children
        )

    head = node("head", True, leaf=node("tail", False))
    tree = SimpleNamespace(
        tree_core=SimpleNamespace(root_node=SimpleNamespace(children={1: head})),
        page_size=4,
        cache_controller=SimpleNamespace(),
    )
    device = SimpleNamespace()
    scheduler = SimpleNamespace(
        is_fully_idle=lambda: True,
        tree_cache=tree,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: device),
    )
    results = []
    for rank in range(tp * pp):
        storage = tree.cache_controller.storage_backend = replica(rank)
        storage.mem_pool_host.fill(rank)
        # Layer-major SRT CPU copies, each with multiple chunks.
        layers = storage.mem_pool_host.layer_num
        expected = (
            torch.arange(layers * 8, dtype=torch.uint8).reshape(2, layers, 4) + rank
        )
        device.get_cpu_copy = lambda indices: [
            [list(expected[:, layer, i : i + 2]) for i in (0, 2)]
            for layer in range(layers)
        ]
        if rank == 0:
            assert storage.batch_set_v1(["head"], torch.arange(4)) == [True]
        results.append(preserve(scheduler, lease))
    assert all(r == results[0] for r in results) and results[0]["blocks"] == 2
    # All shards must remain pinned even under unrelated writes.
    assert storage.batch_set_v1(["other"], torch.arange(4)) == [False]
    for rank in range(tp * pp):
        reader = replica(rank)
        assert reader.batch_get_v1(["head", "tail"], torch.arange(8)) == [True, True]
        for page in reader.mem_pool_host.data[:2]:
            assert torch.equal(page.flatten(), torch.arange(page.numel()) + rank)
        assert reader.batch_exists(["other-salt"]) == 0
    if pp > 1:
        spans[:] = [(0, 2), (2, 3)]
        with pytest.raises(ValueError, match="namespace differs"):
            replica(0)
        with pytest.raises(ValueError, match="pipeline partition"):
            reader.on_host_pools_registered()

    actor.release_scale_in(lease)
    assert storage.batch_set_v1(["other"], torch.arange(4)) == [True]
    with pytest.raises(RuntimeError, match="cannot reserve"):
        preserve(scheduler, lease)
    scheduler.is_fully_idle = lambda: False
    with pytest.raises(RuntimeError, match="pending"):
        preserve(scheduler, lease)
    scheduler.is_fully_idle = lambda: True
    head.hash_value = []
    with pytest.raises(ValueError, match="Incomplete"):
        preserve(scheduler, lease)


@pytest.mark.parametrize(
    "expire", ["prepare_scale_in", "reserve_scale_in", "copy", "revoke", None]
)
def test_scale_in_storage_budget(scale_in_command, monkeypatch, expire):
    from unittest.mock import Mock

    from ..xavier import scale_in

    command = scale_in_command
    now = 0
    calls = []

    def rpc(method, namespace, keys, *args, deadline):
        nonlocal now
        assert deadline == 90
        calls.append(method)
        if method == expire:
            now = deadline
        if method == "verified_pages":
            if expire == "revoke":
                command.unlink()
            if expire == "copy":
                return [False] * len(keys)
            return [False] + [True] * (len(keys) - 1)
        if method == "put":
            return [calls.count("put") > 1]  # LMCache L1 pressure
        return True

    # Two reservation chunks, one missing page, one rejected LMCache write.
    scheduler = Mock()
    storage = scheduler.tree_cache.cache_controller.storage_backend
    backend = "native" if expire == "prepare_scale_in" else "lmcache"
    storage._config = {"scale_in": backend}
    storage._rpc = rpc
    storage._batch_size = 4097
    keys = list(map(str, range(4097)))
    storage._page_keys.return_value = keys
    storage._entry = lambda pool, key: key
    storage.mem_pool_host = BytePool()
    pages = dict.fromkeys(keys, (True, torch.tensor([0])))
    monkeypatch.setattr(scale_in, "_inventory", lambda *args: pages)
    monkeypatch.setattr(
        scale_in, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None)
    )
    if expire == "copy":

        def slow_copy(*args):
            nonlocal now
            calls.append("copy")
            now = 90
            return b"page"

        monkeypatch.setattr(scale_in, "_read_page", slow_copy)
    if expire is None:
        assert scale_in.preserve(scheduler, "lease", 90, command)["blocks"] == 4097
        assert calls == [
            "verified_pages",
            "put",
            "put",
            "reserve_scale_in",
            "reserve_scale_in",
        ]
    elif expire == "revoke":
        with pytest.raises(RuntimeError, match="cancelled"):
            scale_in.preserve(scheduler, "lease", 90, command)
        assert calls == ["verified_pages"]
    else:
        with pytest.raises(TimeoutError, match="timed out"):
            scale_in.preserve(scheduler, "lease", 90, command)
        assert calls[-1] == expire and calls.count(expire) == 1


@pytest.fixture
def scale_in_model(tmp_path, monkeypatch):
    from .. import kv_handoff, kv_rank
    from ..core import SGLANGModel

    pytest.importorskip("fcntl")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(SetInternalStateReqOutput=SimpleNamespace),
    )
    monkeypatch.setattr(
        kv_handoff,
        "entry_points",
        lambda group: [SimpleNamespace(name=kv_handoff.PLUGIN)],
    )
    monkeypatch.setattr(kv_rank, "_rank", lambda: (0, 0, 0))
    model = object.__new__(SGLANGModel)
    model._model_config = {"tp_size": 2}
    model._init_weight_cache(model._model_config)
    model._engine = SimpleNamespace(url="http://localhost")
    model.set_xavier_config(
        dict(
            autoscaling_lmcache=True,
            cpu_prefix_cache={"uid": b"cache"},
            scale_in_path=str(tmp_path / "command"),
        )
    )
    assert model._model_config["_xavier_cache_config"] == {
        "uid": "cache",
        "scale_in": "lmcache",
    }
    with kv_handoff._rank_environment(model):
        yield model
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "pp,watchdog,budget", [(1, 300, 115), (2, 60, 115), (2, 30, 60)]
)
def test_scale_in_requires_all_rank_replies_without_weight_cache(
    scale_in_model, monkeypatch, pp, watchdog, budget
):
    import requests

    from .. import kv_handoff, kv_rank
    from ..xavier import scale_in

    model = scale_in_model
    model._model_config.update(pp_size=pp, watchdog_timeout=watchdog)
    start = 100.0
    monkeypatch.setattr(kv_handoff, "time", SimpleNamespace(monotonic=lambda: start))
    outcomes = ["ok"] * (2 * pp)
    outcomes[-1] = "other"

    def post(url, **kwargs):
        assert kwargs["timeout"] == budget
        req = SimpleNamespace(**kwargs["json"])
        for rank in range(len(outcomes)):
            monkeypatch.setattr(kv_rank, "_rank", lambda: (rank // 2, rank % 2, rank))
            kv_rank._dispatch(None, rank, req)
        return SimpleNamespace(raise_for_status=lambda: None)

    def preserve(rank, lease, deadline, command):
        assert lease == "lease"
        assert command.exists() and deadline == start + min(90, budget)
        if outcomes[rank] == "fail":
            raise RuntimeError("lost reservation")
        return {"blocks": 1, "digest": outcomes[rank]}

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(scale_in, "preserve", preserve)
    with pytest.raises(RuntimeError, match="ranks disagree"):
        kv_handoff._send(model, "scale_in", "lease")
    outcomes[-1] = "fail"
    with pytest.raises(RuntimeError, match=f"rank {2 * pp - 1}: lost reservation"):
        kv_handoff._send(model, "scale_in", "lease")
    outcomes[-1] = "ok"
    assert kv_handoff._send(model, "scale_in", "lease")["blocks"] == 1
    outcomes.pop()
    ticks = iter([start, start + budget + 1])
    monkeypatch.setattr(
        kv_handoff, "time", SimpleNamespace(monotonic=lambda: next(ticks))
    )
    with pytest.raises(TimeoutError, match="Missing SGLang KV rank response"):
        kv_handoff._send(model, "scale_in", "lease")


@pytest.mark.asyncio
async def test_scale_in_lost_response_waits_for_active_rank(
    scale_in_model, monkeypatch
):
    import requests

    from .. import kv_rank
    from ..xavier import scale_in

    entered, release = threading.Event(), threading.Event()
    marker = None
    worker = None

    def preserve(rank, lease, deadline, command):
        nonlocal marker
        marker = command
        entered.set()
        assert release.wait(5)
        return {}

    def post(url, **kwargs):
        nonlocal worker
        worker = threading.Thread(
            target=kv_rank._dispatch, args=(None, 0, SimpleNamespace(**kwargs["json"]))
        )
        worker.start()
        assert entered.wait(5)
        raise requests.Timeout

    monkeypatch.setattr(scale_in, "preserve", preserve)
    monkeypatch.setattr(requests, "post", post)
    task = asyncio.create_task(scale_in_model.preserve_replica_prefix_cache("lease"))
    try:
        for _ in range(500):
            if entered.is_set() and not marker.exists():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set() and not marker.exists()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        if worker is not None:
            worker.join(5)
            assert not worker.is_alive()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_scale_in_lmcache_retries_only_resident_suffix(storage_class, monkeypatch):
    from unittest.mock import Mock, call

    storage = object.__new__(storage_class)
    storage._namespace = "ns"
    storage._config = {"scale_in": "lmcache", "read_timeout": 30}
    ticks = iter([0, 0, 0])
    clock = SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None)
    monkeypatch.setattr(sys.modules[storage_class.__module__], "time", clock)
    storage._rpc = Mock(side_effect=[[b"first"], [True], [b"second"], [False]])
    assert storage._get_replica_pages(["a", "b", "c"]) == [b"first", b"second", None]
    assert storage._rpc.call_args_list == [
        call("get", "ns", ["a", "b", "c"]),
        call("contains", "ns", ["b"]),
        call("get", "ns", ["b", "c"]),
        call("contains", "ns", ["c"]),
    ]
    ticks = iter([0, 1.5])
    storage._rpc = Mock(return_value=[])
    assert storage._get_replica_pages(["a"]) == [None]
    storage._rpc.assert_called_once_with("get", "ns", ["a"])
