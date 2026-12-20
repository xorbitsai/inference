# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import sys
from types import SimpleNamespace

import pytest

from ..vllm.kv_handoff import (
    configure,
    generation,
    restore,
    snapshot,
    validated_entries,
    write_record,
)

KEY = b"x" * 32 + bytes(4)


class Pool:
    def __init__(self):
        self.blocks = [
            SimpleNamespace(
                block_id=i, ref_cnt=0, block_hash=None, block_hash_num_tokens=None
            )
            for i in range(5)
        ]
        self.free = self.blocks[1:]
        self.free_block_queue = SimpleNamespace(get_all_free_blocks=lambda: self.free)

    def touch(self, blocks):
        for block in blocks:
            self.free.remove(block)
            block.ref_cnt += 1

    def _insert_block_hash(self, key, block, num_tokens):
        block.block_hash = key
        block.block_hash_num_tokens = num_tokens

    def free_blocks(self, blocks):
        for block in blocks:
            block.ref_cnt -= 1
            self.free.append(block)


def test_handoff_moves_only_full_blocks_in_eviction_order():
    source = Pool()
    source._insert_block_hash(KEY, source.blocks[1], 16)
    source._insert_block_hash(KEY, source.blocks[2], 8)
    source._insert_block_hash(b"y" * 32 + bytes(4), source.blocks[4], 32)
    source.free.reverse()
    entries = snapshot(source, 16)
    assert [entry[0] for entry in entries] == [4, 1]
    target = Pool()
    restore(target, entries, 16)
    assert snapshot(target, 16) == entries
    assert [b.block_id for b in target.free] == [2, 3, 4, 1]
    with pytest.raises(RuntimeError, match="not empty"):
        restore(target, entries, 16)


def test_handoff_requires_drain():
    pool = Pool()
    pool.touch([pool.blocks[1]])
    with pytest.raises(RuntimeError, match="active blocks"):
        snapshot(pool, 16)


@pytest.mark.parametrize(
    "invalid",
    [
        [0, KEY.hex(), 16],
        [5, KEY.hex(), 16],
        [1, KEY.hex(), 32],
        [2, KEY.hex(), 15],
        [2, "ab", 16],
        [2, "01" * 36, 16],
    ],
)
def test_invalid_index_does_not_publish_earlier_blocks(invalid):
    pool = Pool()
    with pytest.raises(ValueError):
        restore(pool, [[1, KEY.hex(), 16], invalid], 16)
    assert snapshot(pool, 16) == []


@pytest.mark.parametrize(
    "error",
    ["missing", "layout", "checksum", "rank", "layers", "overlap", "geometry", None],
)
def test_all_tensor_and_pipeline_ranks_required(tmp_path, error):
    source = generation(tmp_path, {}, None)
    target = generation(tmp_path, {}, source.name)
    geometry = dict(tp=2, pp=2, blocks=5)
    entries = [[1, KEY.hex(), 16]]
    write_record(source / "index.json", dict(geometry=geometry, entries=entries))
    for rank in range(4):
        pp, tp = divmod(rank, 2)
        item = dict(
            rank=[pp, tp, rank], layers=[str(pp)], layout="shape", checksum="value"
        )
        if error == "overlap":
            item["layers"] = ["0"]
        if rank == 3 and error == "layers":
            item["layers"] = ["2"]
        write_record(source / f"{rank}.closed", item)
        if rank == 3:
            if error == "missing":
                continue
            if error in ("layout", "checksum", "rank"):
                item[error] = "changed"
        write_record(target / f"{rank}.ready", item)
    if error == "geometry":
        geometry["blocks"] += 1
    if error:
        with pytest.raises((ValueError, FileNotFoundError)):
            validated_entries(target, geometry, 2, 2)
    else:
        assert validated_entries(target, geometry, 2, 2) == entries


def test_only_fixed_eager_engine_supported(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    config = dict(kv_cache_memory_bytes=1024)
    configure(config, "0.34.0")
    assert config["enforce_eager"] and config["enable_prefix_caching"]
    assert config["distributed_executor_backend"] == "mp"
    assert not config["async_scheduling"]
    for key, value in dict(
        kv_cache_memory_bytes=1025,
        enable_prefix_caching=False,
        enforce_eager=False,
        enable_extensible_kv_cache=True,
        enable_lora=True,
        kv_cache_dtype="fp8",
        data_parallel_size=2,
        worker_cls="other",
        scheduler_cls="other",
        kv_transfer_config={"kv_connector": "custom"},
        prefix_caching_hash_algo="xxhash",
    ).items():
        with pytest.raises(ValueError):
            configure({**config, key: value}, "0.34.0")
    with pytest.raises(ValueError):
        configure(config, "0.35.0")


@pytest.fixture
def handoff_engine():
    if (
        sys.platform != "linux"
        or pytest.importorskip("vllm").__version__.split("+")[0] != "0.34.0"
    ):
        pytest.skip("Requires the Linux vLLM 0.34.0 worker API")
    from ..vllm import kv_handoff_engine

    return kv_handoff_engine


def test_fixed_pool_preserves_vllm_memory_check(handoff_engine, monkeypatch):
    import math

    gpu_worker = handoff_engine.gpu_worker
    gib = 1024**3
    snapshot = SimpleNamespace(
        device_="cuda:0", total_memory=24 * gib, free_memory=9 * gib
    )
    config = SimpleNamespace(
        resolved_gpu_memory_utilization=0.3,
        kv_cache_memory_bytes=12 * gib,
        enable_extensible_kv_cache=False,
    )
    original = gpu_worker.request_memory
    monkeypatch.setattr(
        gpu_worker.Worker,
        "init_device",
        lambda self: gpu_worker.request_memory(snapshot, config, gib),
    )
    worker = object.__new__(handoff_engine.HandoffWorker)
    for fraction in (0.3, 0.9):
        config.resolved_gpu_memory_utilization = fraction
        assert worker.init_device() == math.ceil(24 * gib * fraction) - gib
        assert snapshot.free_memory == 9 * gib
    snapshot.free_memory = 2 * gib
    with pytest.raises(ValueError, match="Free memory"):
        worker.init_device()
    assert gpu_worker.request_memory is original


@pytest.mark.parametrize("fail", [False, True])
def test_flashinfer_warmup_preserves_all_pages(
    handoff_engine, monkeypatch, tmp_path, fail
):
    import torch
    from vllm.v1.worker.gpu.block_table import BlockTables

    # Exercise the installed block table's real write redirection with two
    # kernel pages per manager block, using CPU storage for this test.
    cache = torch.arange(32).reshape(4, 8).T
    original = cache.clone()
    ids = []
    table = SimpleNamespace(
        gpu=SimpleNamespace(shape=(1, 4)),
        stage_write=lambda row, start, blocks: ids.extend(blocks),
    )
    tables = object.__new__(BlockTables)
    tables.num_kv_cache_groups = 1
    tables.block_tables = [table]
    tables.num_blocks = SimpleNamespace(np={})
    worker = object.__new__(handoff_engine.HandoffWorker)
    worker._path = tmp_path
    (tmp_path / "source").touch()
    worker.model_runner = SimpleNamespace(
        block_tables=tables,
        kv_block_zeroer=None,
        req_states=SimpleNamespace(req_id_to_index={}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=32))
            ]
        ),
        kernel_block_sizes=[16],
        kv_caches_by_layer={"layer": cache},
    )
    records = []
    worker._record = records.append

    def warmup(self):
        tables.append_block_ids(0, ([1, 2],), overwrite=True)
        for block in ids:
            cache[2 * block : 2 * block + 2].fill_(-1)
        if fail:
            raise RuntimeError("warmup failed")
        return 42

    monkeypatch.setattr(
        handoff_engine.gpu_worker.Worker, "compile_or_warm_up_model", warmup
    )
    if fail:
        with pytest.raises(RuntimeError, match="warmup failed"):
            worker.compile_or_warm_up_model()
        assert not records
    else:
        assert worker.compile_or_warm_up_model() == 42
        assert records == ["ready"]
    assert ids == [0, 0] and not tables.redirect_writes_to_null_block
    assert torch.equal(cache, original)
