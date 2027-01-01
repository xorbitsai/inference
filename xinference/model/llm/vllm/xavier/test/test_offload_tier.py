# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import json
import os
import threading
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import numpy as np
import pytest
from packaging.version import Version


def _make_tier(rows, address, uid, **options):
    from ..offload_tier import XavierOffloadTier

    config = SimpleNamespace(
        model=SimpleNamespace(name="hybrid", dtype="bfloat16"),
        groups=(
            SimpleNamespace(tokens_per_block=16, layer_names=("attention",)),
            SimpleNamespace(tokens_per_block=64, layer_names=("recurrent",)),
        ),
        cache=SimpleNamespace(tokens_per_hash=16),
        parallel=SimpleNamespace(tp_size=1, pp_size=1, dcp_size=1, pcp_size=1, rank=0),
        canonical_layout=False,
        kv_cache_layout="NHD",
        worker_kv_bytes_per_block=rows.shape[1],
    )
    from vllm.v1.kv_offload.tiering import base

    if hasattr(base, "ParentContext"):
        options["parent_ctx"] = base.ParentContext(threading.Lock(), memoryview(rows))
    else:
        options["primary_kv_view"] = memoryview(rows)
    return XavierOffloadTier(
        SimpleNamespace(config=config, _scheduler_mmap=options.pop("region", Mock())),
        "test",
        address,
        uid,
        "model",
        ["auto", "auto"],
        **options,
    )


def _transfer(tier, keys, ids, promote, context):
    from vllm.v1.kv_offload.tiering.base import TransferJob

    if hasattr(TransferJob, "materialize"):
        from vllm.v1.kv_offload.tiering.manager import TieringTransferJob

        job = TieringTransferJob(
            0,
            context,
            keys,
            promote,
            alloc_fn=(lambda k, ctx: (k, np.array(ids))) if promote else None,
            chunk_ids=None if promote else np.array(ids),
        )
    else:
        job = TransferJob(0, keys, np.array(ids), promote, context)
    if promote:
        tier.submit_load(job)
    else:
        tier.submit_store(job)
    tier.drain_jobs()
    return next(iter(tier.get_finished_jobs()))


@pytest.fixture
def offload_runtime():
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    from ....xavier.backends.bytes.storage import XavierBytesCacheActor

    cache = XavierBytesCacheActor(16)
    rows = np.arange(32, dtype=np.uint8).reshape(4, 8)
    tier = _make_tier(rows, "unused", b"cache")
    cache.configure_pages(tier._namespace, rows.shape[1])
    tier._rpc = lambda method, *args: getattr(cache, method)(tier._namespace, *args)
    keys = [make_offload_key(b"same-prefix", group) for group in (0, 1)]
    context = ReqContext(req_id="request")

    def transfer(ids, promote, keys=keys):
        return _transfer(tier, keys, ids, promote, context)

    try:
        yield tier, rows, keys, context, transfer
    finally:
        tier.shutdown()


def test_offload_preserves_distinct_groups_for_same_prefix(offload_runtime):
    tier, rows, keys, _, transfer = offload_runtime
    expected = rows[:2].copy()
    assert transfer([0, 1], promote=False).success
    assert tier._contains(keys) == [True, True]

    rows[:2] = 0
    assert transfer([2, 3], promote=True).success
    np.testing.assert_array_equal(rows[2:], expected)


def test_declined_promotion_skips_transfer(offload_runtime, monkeypatch):
    tier, *_ = offload_runtime
    transfer = Mock()
    monkeypatch.setattr(tier, "_transfer", transfer)
    job = SimpleNamespace(
        job_id=7, is_promotion=True, materialize=Mock(return_value=False)
    )
    tier.submit_load(job)
    (result,) = tier.get_finished_jobs()
    assert result.job_id == 7 and result.success
    job.materialize.assert_called_once_with()
    transfer.assert_not_called()


def test_eviction_during_promotion_does_not_publish_rows(offload_runtime):
    tier, rows, keys, _, transfer = offload_runtime
    assert transfer([0], promote=False, keys=keys[:1]).success
    assert tier._contains(keys) == [True, False]

    before = rows[2:].copy()
    result = transfer([2, 3], promote=True)
    assert not result.success
    np.testing.assert_array_equal(rows[2:], before)


def test_scale_in_storage_rejection_exhausts_its_budget(offload_runtime, monkeypatch):
    from .. import offload_tier

    tier, _, keys, _, _ = offload_runtime
    calls = []
    now = 0.0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        offload_tier, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance)
    )

    def reject(method, deadline, hashes, pages):
        calls.append((method, hashes, deadline))
        return [False] * len(pages)

    # Run the RPC inline so Future.result cannot use a wall-clock deadline.
    tier._scale_in_rpc = reject
    deadline = 0.25
    with pytest.raises(TimeoutError, match="Shared Xavier storage could not store"):
        tier.scale_in_publish(keys, [0, 1], deadline)
    assert calls == [("put", [tier._key(key) for key in keys], deadline)] * 3
    assert now == deadline


def _scale_in_module(*, legacy_groups=False):
    installed = Version(pytest.importorskip("vllm").__version__)
    if installed.release[:2] != (0, 34) and (
        legacy_groups or installed.public not in ("0.35.0", "0.36.0")
    ):
        pytest.skip("requires a compatible vLLM replica handoff API")
    from .. import scale_in

    return scale_in


@pytest.mark.parametrize("outcome", ["success", "refused", "unsettled"])
def test_scale_in_scheduler_records_outcome_before_barrier(
    monkeypatch, tmp_path, outcome
):
    scale_in = _scale_in_module()

    marker = tmp_path / "handoff"
    marker.write_text(json.dumps(["lease", 100]))
    scheduler = scale_in.ScaleInScheduler.__new__(scale_in.ScaleInScheduler)
    scheduler._handoff_path = marker
    monkeypatch.setattr(scale_in.Scheduler, "set_pause_state", lambda *_: None)

    def handoff(lease, deadline):
        assert (lease, deadline) == ("lease", 100)
        if outcome == "refused":
            raise TimeoutError("storage full")
        if outcome == "unsettled":
            raise scale_in._UnsettledCopy("rank unavailable")

    scheduler._handoff = handoff
    if outcome == "unsettled":
        with pytest.raises(scale_in._UnsettledCopy):
            scheduler.set_pause_state(scale_in.PauseState.PAUSED_NEW)
        assert json.loads(marker.read_text()) == ["lease", 100]
    else:
        scheduler.set_pause_state(scale_in.PauseState.PAUSED_NEW)
        assert json.loads(marker.read_text()) == {
            "lease": "lease",
            "error": "storage full" if outcome == "refused" else None,
        }


@pytest.mark.parametrize(
    "native_scale_in, rejection",
    [(False, None), (True, None), (True, "prepare_scale_in"), (True, "put")],
)
def test_scale_in_batches_only_misses_and_reserves_all_pages(
    request, native_scale_in, rejection
):
    scale_in = _scale_in_module()
    rows = np.zeros((4, 8), dtype=np.uint8)
    tier = _make_tier(rows, "unused", b"cache", native_scale_in=native_scale_in)
    request.addfinalizer(tier.shutdown)
    scheduler = scale_in.ScaleInScheduler.__new__(scale_in.ScaleInScheduler)
    scheduler.has_requests = lambda: False
    scheduler.connector = MagicMock()
    manager = scheduler.connector.scheduler.manager
    manager.secondary_tiers = [tier]
    primary = manager.primary_tier
    primary._num_chunks = len(rows)
    primary.prepare_write.side_effect = lambda keys, ctx: Mock(keys_to_store=keys)
    primary.prepare_read.side_effect = lambda keys, ctx: Mock(
        chunk_ids=range(len(keys))
    )
    scheduler._executor = Mock()
    scheduler._executor.collective_rpc.return_value = [True]
    scheduler.kv_cache_manager = Mock()
    pool = scheduler.kv_cache_manager.block_pool
    scheduler._group_sizes = {0: 16}
    keys = [i.to_bytes(8, "big") + bytes(4) for i in range(4100)]
    blocks = [
        SimpleNamespace(block_hash=key, block_id=i, block_hash_num_tokens=16, ref_cnt=0)
        for i, key in enumerate(keys)
    ]
    pool.blocks = [None, *blocks]
    pool.free_block_queue.get_all_free_blocks.return_value = blocks
    hashes = [tier._key(key) for key in keys]
    missing = {0, 3, 5, 8, 4095, 4096, 4099}
    misses = {hashes[i] for i in missing}
    batches = [hashes[:4096], hashes[4096:]]
    prepares = (
        [("prepare_scale_in", batch) for batch in batches] if native_scale_in else []
    )
    first = [hashes[i] for i in (0, 3, 5, 8)]
    prefix = [*prepares, ("verified_pages", batches[0]), ("put", first)]
    events = []

    def rpc(method, deadline, batch, *args):
        events.append((method, batch))
        if method == "verified_pages":
            return [key not in misses for key in batch]
        if method == "put":
            if rejection == "put":
                assert (
                    events == prefix
                ), "Native writes must not retry a lost reservation"
                return [False] * len(batch)
            return [True] * len(batch)
        assert method in ("prepare_scale_in", "reserve_scale_in") and args == ("lease",)
        # Fail the second reservation so an early copy of the first batch is visible.
        return not (method == rejection and batch == batches[1])

    tier._scale_in_rpc = rpc
    if rejection == "prepare_scale_in":
        with pytest.raises(RuntimeError, match="Native Xavier cannot reserve"):
            scheduler._handoff("lease", float("inf"))
        assert events == prepares
        primary.prepare_write.assert_not_called()
        scheduler._executor.collective_rpc.assert_not_called()
        return

    if rejection == "put":
        with pytest.raises(RuntimeError, match="Native Xavier lost its KV reservation"):
            scheduler._handoff("lease", float("inf"))
        assert events == prefix
        primary.complete_read.assert_called_once()
        return

    scheduler._handoff("lease", float("inf"))
    assert events == [
        *prefix,
        ("put", [hashes[4095]]),
        ("verified_pages", batches[1]),
        ("put", [hashes[4096], hashes[4099]]),
        ("reserve_scale_in", batches[0]),
        ("reserve_scale_in", batches[1]),
    ]
    calls = scheduler._executor.collective_rpc.call_args_list
    assert [call.kwargs["args"][0] for call in calls] == [
        [0, 3, 5, 8],
        [4095],
        [4096, 4099],
    ]


def test_scale_in_qwen_group_boundaries():
    scale_in = _scale_in_module(legacy_groups=True)
    import torch
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    state = dict(
        block_size=128,
        shapes=((16,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    attention = dict(num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    backend = scale_in.MambaAttentionBackendEnum
    groups = [
        KVCacheGroupSpec(
            ["gdn"], scale_in.MambaSpec(**state, mamba_type=backend.GDN_ATTN)
        ),
        KVCacheGroupSpec(
            ["kv"], scale_in.FullAttentionSpec(block_size=64, **attention)
        ),
    ]
    cache = SimpleNamespace(kv_cache_groups=groups)
    handoff = scale_in._handoff_groups
    for arch in (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    ):
        assert handoff(arch, cache, 32) == {0: 128, 1: 64}
    groups[0].enable_kv_transfer = False
    with pytest.raises(ValueError, match="Unsupported Qwen"):
        handoff(arch, cache, 32)
    groups[0].enable_kv_transfer = True
    with pytest.raises(ValueError, match="Unsupported Qwen"):
        handoff(arch, cache, 48)
    exp = "Qwen4ExpForConditionalGeneration"
    groups.append(
        KVCacheGroupSpec(
            ["scratch"], scale_in.CircularBufferSpec(block_size=4, **attention)
        )
    )
    groups.append(
        KVCacheGroupSpec(
            ["index"],
            scale_in.MLAAttentionSpec(block_size=64, tokens_per_state=4, **attention),
        )
    )
    with pytest.raises(ValueError, match="Incomplete"):
        handoff(exp, cache, 32)
    groups.append(
        KVCacheGroupSpec(
            ["conv"],
            scale_in.MambaSpec(
                **state, mamba_type=backend.SHORT_CONV, tp_replicated=True
            ),
        )
    )
    assert handoff(exp, cache, 32) == {0: 128, 1: 64, 3: 64, 4: 128}
    groups.pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        handoff(exp, cache, 32)


def test_scale_in_qwen4_mixed_attention_group():
    version = Version(pytest.importorskip("vllm").__version__).public
    if version not in ("0.35.0", "0.36.0"):
        pytest.skip("requires per-layer cache groups")
    import torch
    from vllm.v1.kv_cache_interface import KVCacheGroup, SparseCacheRole

    from .. import scale_in

    def recurrent(kind, replicated=False, enabled=True):
        state = scale_in.MambaSpec(
            block_size=64,
            shapes=((16,),),
            dtypes=(torch.float32,),
            mamba_type=kind,
            tp_replicated=replicated,
        )
        layer = scale_in.MambaManager.layer_config(state, enable_prefix_caching=enabled)
        return KVCacheGroup.from_layers({"layer": layer})

    backend = scale_in.MambaAttentionBackendEnum
    params = dict(block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    full = scale_in.FullAttentionManager.layer_config
    kv = full(scale_in.AttentionSpec(**params))
    qsa = full(scale_in.AttentionSpec(**params, cache_role=SparseCacheRole.SPARSE))
    scratch = scale_in.CircularBufferManager.layer_config(
        scale_in.AttentionSpec(**params)
    )
    index = full(
        scale_in.MLAAttentionSpec(
            **params, tokens_per_state=4, cache_role=SparseCacheRole.INDEXER
        )
    )
    groups = [
        recurrent(backend.GDN_ATTN),
        recurrent(backend.SHORT_CONV, replicated=True),
        KVCacheGroup.from_layers({"scratch": scratch}),
        KVCacheGroup.from_layers({"attention": qsa, "indexer": index}),
    ]
    cache = SimpleNamespace(kv_cache_groups=groups)
    hybrid = SimpleNamespace(
        kv_cache_groups=[groups[0], KVCacheGroup.from_layers({"attention": kv})]
    )
    assert scale_in._handoff_groups("Qwen3_5ForConditionalGeneration", hybrid, 64) == {
        0: 64,
        1: 64,
    }
    arch = "Qwen4ExpForConditionalGeneration"
    assert scale_in._handoff_groups(arch, cache, 64) == {0: 64, 1: 64, 3: 64}
    if version == "0.36.0":
        arch = "Qwen4MoeForConditionalGeneration"
        assert scale_in._handoff_groups(arch, cache, 64) == {0: 64, 1: 64, 3: 64}
    groups[-1] = KVCacheGroup.from_layers({"attention": kv})
    with pytest.raises(ValueError, match="Incomplete"):
        scale_in._handoff_groups(arch, cache, 64)
    groups[0] = recurrent(backend.GDN_ATTN, enabled=False)
    with pytest.raises(ValueError, match="Unsupported Qwen"):
        scale_in._handoff_groups(arch, cache, 64)


def test_scale_in_per_layer_attention_groups():
    version = Version(pytest.importorskip("vllm").__version__).public
    if version not in ("0.35.0", "0.36.0"):
        pytest.skip("requires per-layer cache groups")
    import torch
    from vllm.v1.kv_cache_interface import KVCacheGroup, SparseCacheRole

    from .. import scale_in

    def handoff(arch, *groups, size=64):
        return scale_in._handoff_groups(
            arch, SimpleNamespace(kv_cache_groups=groups), size
        )

    common = dict(num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    group = KVCacheGroup.from_layers
    full = scale_in.FullAttentionManager.layer_config
    mla = scale_in.MLAAttentionSpec
    kv = full(scale_in.AttentionSpec(block_size=64, **common))
    dense = group({"kv": kv})
    arch = "Qwen3ForCausalLM"
    assert handoff(arch, dense) == {0: 64}
    with pytest.raises(ValueError, match="full-attention"):
        handoff(arch, dense, size=32)
    with pytest.raises(ValueError, match="full-attention"):
        handoff(arch, group({"kv": kv}, enable_kv_transfer=False))

    glm = "GlmMoeDsaForCausalLM"
    index = full(mla(block_size=64, cache_role=SparseCacheRole.INDEXER, **common))
    sparse = full(mla(block_size=64, cache_role=SparseCacheRole.SPARSE, **common))
    combined = group({"mla": sparse, "index": index})
    assert handoff(glm, combined) == {0: 64}
    if version == "0.35.0":
        # 0.35 can project the scheduler's groups onto the first PP stage.
        projected = group({"index": index}, unprojected_specs=combined.distinct_specs)
        assert handoff(glm, projected) == {0: 64}
    with pytest.raises(ValueError, match="Missing MLA"):
        handoff(glm, group({"index": index}))
    with pytest.raises(ValueError, match="Unsupported sparse"):
        handoff(glm, group({"mla": sparse, "kv": kv}))
    with pytest.raises(ValueError, match="Unsupported sparse"):
        handoff(glm, group({"mla": sparse}, host_resident=True))

    v41 = "DeepseekV41ForCausalLM"
    scratch = group(
        {
            "scratch": scale_in.CircularBufferManager.layer_config(
                scale_in.AttentionSpec(block_size=8, **common)
            )
        }
    )
    compressed = group({"mla": full(mla(block_size=64, tokens_per_state=2, **common))})
    for replay, expected in [(True, {2: 64}), (False, {1: 32, 2: 64})]:
        layer = scale_in.SlidingWindowManager.layer_config(
            mla(block_size=32, **common), sliding_window=128, bounded_replay=replay
        )
        assert (
            handoff(v41, scratch, group({"window": layer}), compressed, size=32)
            == expected
        )


def test_scale_in_sparse_group_boundaries():
    scale_in = _scale_in_module(legacy_groups=True)
    import torch
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec, SparseCacheRole

    common = dict(num_kv_heads=1, head_size=128, dtype=torch.uint8)
    window = scale_in.SlidingWindowMLASpec(block_size=32, sliding_window=128, **common)
    scratch = scale_in.CircularBufferSpec(block_size=8, **common)
    mla = scale_in.MLAAttentionSpec(block_size=64, tokens_per_state=2, **common)
    cfg = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroupSpec([name], spec)
            for name, spec in [
                ("state", scratch),
                ("window", window),
                ("compressed", mla),
            ]
        ]
    )
    arch = "DeepseekV41ForCausalLM"
    sizes = scale_in._handoff_groups(arch, cfg, 32)
    assert sizes == {1: 32, 2: 64}
    with pytest.raises(ValueError, match="full-attention"):
        scale_in._handoff_groups("Qwen3ForCausalLM", cfg, 32)
    cfg.kv_cache_groups[1].kv_cache_spec = scale_in.SlidingWindowMLASpec(
        block_size=32, sliding_window=128, bounded_replay=True, **common
    )
    assert scale_in._handoff_groups(arch, cfg, 64) == {2: 64}

    glm = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["mla"], scale_in.MLAAttentionSpec(block_size=64, **common)
            ),
            KVCacheGroupSpec(
                ["index"],
                scale_in.MLAAttentionSpec(
                    block_size=64, cache_role=SparseCacheRole.INDEXER, **common
                ),
            ),
        ]
    )
    assert scale_in._handoff_groups("GlmMoeDsaForCausalLM", glm, 32) == {0: 64, 1: 64}
    glm.kv_cache_groups[1].host_resident = True
    with pytest.raises(ValueError, match="Unsupported sparse"):
        scale_in._handoff_groups("GlmMoeDsaForCausalLM", glm, 32)


def test_scale_in_sparse_block_selection(monkeypatch):
    scale_in = _scale_in_module()
    from vllm.v1.kv_offload.base import make_offload_key

    sizes = {1: 32, 2: 64}
    # The same prefix has two different group keys. A partial compressed
    # page also ends on a hash boundary, but cannot back a 64-token hit.
    keys = [make_offload_key(b"prefix", i) for i in sizes]
    blocks = [
        SimpleNamespace(block_id=i, block_hash=key, block_hash_num_tokens=n, ref_cnt=0)
        for i, key, n in [
            (4, keys[1], 64),
            (3, keys[0], 64),
            (5, make_offload_key(b"tail", 2), 96),
        ]
    ]
    scheduler = scale_in.ScaleInScheduler.__new__(scale_in.ScaleInScheduler)
    scheduler.has_requests = lambda: False
    scheduler._group_sizes = sizes
    scheduler.kv_cache_manager = Mock()
    pool = scheduler.kv_cache_manager.block_pool
    pool.blocks = [None, *blocks]
    pool.free_block_queue.get_all_free_blocks.return_value = blocks
    scheduler.connector = MagicMock()
    scheduler._executor = Mock()
    scheduler._executor.collective_rpc.return_value = [True, True]
    manager = scheduler.connector.scheduler.manager
    tier = Mock(spec=scale_in.XavierOffloadTier, scale_in_batch_size=2)
    manager.secondary_tiers = [tier]
    tier.scale_in_missing.side_effect = lambda batch, _: batch
    primary = manager.primary_tier
    primary._num_chunks = 2
    primary.prepare_write.side_effect = lambda batch, _: Mock(keys_to_store=batch)
    scheduler._handoff("lease", float("inf"))
    tier.scale_in_prepare.assert_called_once_with(keys, "lease", float("inf"))
    tier.scale_in_confirm.assert_called_once_with(keys, "lease", float("inf"))
    assert [
        (c.kwargs["args"][0], c.kwargs["args"][2])
        for c in scheduler._executor.collective_rpc.call_args_list
    ] == [([3], 1), ([4], 2)]

    tier.scale_in_confirm.reset_mock()
    scheduler._executor.collective_rpc.side_effect = [[True, True], [True, False]]
    with pytest.raises(RuntimeError, match="copy every GPU shard"):
        scheduler._handoff("lease", float("inf"))
    tier.scale_in_confirm.assert_not_called()

    # The connector omits group 0. Its compact pointer index for group 2 is 1.
    worker = Mock()
    worker.spec.config.groups = [SimpleNamespace(group_id=g) for g in sizes]
    worker.worker.get_finished.return_value = [SimpleNamespace(job_id=-1, success=True)]
    monkeypatch.setattr(
        scale_in,
        "get_kv_transfer_group",
        lambda: SimpleNamespace(connector_worker=worker),
    )
    pointers = Mock()
    monkeypatch.setattr(scale_in, "resolve_device_pointers", pointers)
    assert scale_in._copy_to_cpu(None, [4], Mock(), 2)
    assert pointers.call_args.args[0].group_sizes == [0, 1]
    assert not scale_in._copy_to_cpu(None, [4], Mock(), 0)


def _staging_config(extra, width, layers):
    from vllm.v1.kv_offload.config import OffloadingConfig, OffloadingGroupConfig

    return OffloadingConfig(
        groups=(OffloadingGroupConfig(64, layers, 0),),
        worker_kv_bytes_per_block=width,
        enable_kv_cache_events=False,
        extra_config=extra,
        engine_id="test",
        model=SimpleNamespace(max_model_len=0),
        cache=SimpleNamespace(tokens_per_hash=64, blocks_per_chunk=1),
        parallel=SimpleNamespace(world_size=2, local_world_size=2, rank=0),
    )


@pytest.mark.parametrize("slot_bytes", [None, 8192, 2048])
def test_scale_in_tiering_slot_width(slot_bytes):
    scale_in = _scale_in_module()
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import config
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    extra = dict(
        spec_name="PaddedTieringSpec",
        spec_module_path=scale_in.__name__,
        cpu_bytes_to_use=1 << 20,
        xavier_scale_in_path="/test/scale-in",
    )
    if slot_bytes is not None:
        extra["xavier_slot_bytes"] = slot_bytes
    original = _staging_config(extra, 4096, ("attention",))
    if hasattr(config, "validate_extra_config"):  # vLLM 0.36
        config.validate_extra_config(original)
    if slot_bytes is not None and slot_bytes < 4096:
        with pytest.raises(ValueError, match="Invalid Xavier pipeline KV slot width"):
            OffloadingSpecFactory.create_spec(original)
        return
    spec = OffloadingSpecFactory.create_spec(original)
    assert isinstance(spec, scale_in.PaddedTieringSpec)
    assert spec.cpu_page_size_per_worker == (slot_bytes or 4096)
    assert original.worker_kv_bytes_per_block == 4096


@pytest.mark.parametrize(
    "architecture",
    [
        "GlmMoeDsaForCausalLM",
        "DeepseekV41ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
    ],
)
def test_scale_in_sparse_pp_staging(monkeypatch, architecture):
    scale_in = _scale_in_module()
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    native_padding = hasattr(scale_in.KVCacheConfig, "max_stage_bytes_per_block")

    def rank():
        extra = dict(
            secondary_tiers=[dict(model_hash="same")], cpu_bytes_to_use=1 << 20
        )
        if native_padding:
            # XavierEngine registers the spec before vLLM 0.36 validates the keys.
            extra.update(
                spec_name="PaddedTieringSpec", spec_module_path=scale_in.__name__
            )
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra),
            model_config=SimpleNamespace(architecture=architecture),
        )

    executor = scale_in.ScaleInMultiprocExecutor.__new__(
        scale_in.ScaleInMultiprocExecutor
    )
    workers = [SimpleNamespace(), SimpleNamespace()]

    def initialize(stages):
        # Workers build their connector during parent initialization.
        width = max(size for size, _ in stages)
        for worker, stage in zip([executor, *workers], [stages[0], *stages]):
            original = scale_in.build_offloading_config(worker.vllm_config, stage)
            assert original.extra_config["spec_name"] == "PaddedTieringSpec"
            if native_padding:
                assert original.worker_kv_bytes_per_block == width
                assert "xavier_slot_bytes" not in original.extra_config
            else:
                assert original.worker_kv_bytes_per_block == stage[0]
                assert original.extra_config["xavier_slot_bytes"] == width
            spec = OffloadingSpecFactory.create_spec(original)
            assert spec.cpu_page_size_per_worker == width
            assert spec.num_chunks == 5

    parent = Mock(side_effect=initialize)
    monkeypatch.setattr(scale_in.MultiprocExecutor, "initialize_from_config", parent)
    set_slot_width = Mock(wraps=scale_in._set_slot_width)
    monkeypatch.setattr(scale_in, "_set_slot_width", set_slot_width)
    executor.collective_rpc = Mock(
        side_effect=lambda fn, args: [fn(worker, *args) for worker in workers]
    )

    def layout_hash(stages):
        # 0.36 advertises the maximum width on every rank, while earlier
        # releases report each stage's own allocation.
        def config(v, stage):
            size, layers = stage
            if native_padding:
                size = max(width for width, _ in stages)
            return _staging_config(
                v.kv_transfer_config.kv_connector_extra_config, size, layers
            )

        monkeypatch.setattr(scale_in, "build_offloading_config", config)
        for worker in [executor, *workers]:
            worker.vllm_config = rank()
        executor.initialize_from_config(stages)
        extra = executor.vllm_config.kv_transfer_config.kv_connector_extra_config
        return extra["secondary_tiers"][0]["model_hash"]

    first = (57600, ("mla.0", "index.0"))
    second = (99072, ("mla.1", "index.1"))
    with pytest.raises(ValueError, match="prefix-cacheable KV layers"):
        layout_hash([(first[0], ()), second])
    executor.collective_rpc.assert_not_called()
    parent.assert_not_called()

    identity = layout_hash([first, second])
    parent.assert_called_once_with([first, second])
    if not native_padding:
        executor.collective_rpc.assert_called_once_with(
            set_slot_width, args=(second[0],)
        )
    assert layout_hash([first, second]) == identity
    assert layout_hash([first, (second[0] - 256, second[1])]) != identity
    assert layout_hash([first, (second[0], ("mla.1", "index.2"))]) != identity
    assert layout_hash([second, first]) != identity
    if native_padding:
        executor.collective_rpc.assert_not_called()
        set_slot_width.assert_not_called()


def test_scale_in_rejects_uneven_pp_before_worker_init(monkeypatch):
    scale_in = _scale_in_module()

    executor = scale_in.ScaleInMultiprocExecutor.__new__(
        scale_in.ScaleInMultiprocExecutor
    )
    executor.vllm_config = Mock()
    initialize = Mock()
    monkeypatch.setattr(
        scale_in.MultiprocExecutor, "initialize_from_config", initialize
    )
    monkeypatch.setattr(
        scale_in,
        "build_offloading_config",
        lambda _, layers: SimpleNamespace(worker_kv_bytes_per_block=layers * 256),
    )
    # Both widths can round up to the same aligned stride.
    with pytest.raises(ValueError, match="equal KV bytes"):
        executor.initialize_from_config([11, 13])
    initialize.assert_not_called()
    executor.initialize_from_config([12, 12])
    initialize.assert_called_once_with([12, 12])

    # 0.36 advertises the maximum width to both offload workers.
    stages = [SimpleNamespace(bytes_per_block=n * 256) for n in (11, 13)]
    cache = SimpleNamespace(pipeline_stages=stages)
    monkeypatch.setattr(
        scale_in,
        "build_offloading_config",
        lambda *_: SimpleNamespace(worker_kv_bytes_per_block=13 * 256),
    )
    with pytest.raises(ValueError, match="equal KV bytes"):
        executor.initialize_from_config([cache, cache])
    initialize.assert_called_once()


def test_scale_in_unlinks_native_region_before_forced_exit(monkeypatch):
    _scale_in_module()
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    from ..offload_tier import XavierOffloadTier

    monkeypatch.setattr(XavierOffloadTier, "_rpc", lambda *a, **kw: [])
    engine = uuid4().hex
    with ExitStack() as stack:
        worker = SharedOffloadRegion(engine, 2, 0, 4096, 4096)
        stack.callback(worker.cleanup)
        scheduler = SharedOffloadRegion(engine, 2, None, 4096, 4096)
        stack.callback(scheduler.cleanup)
        tier = _make_tier(
            scheduler.create_kv_memoryview(),
            "unused",
            b"cache",
            region=scheduler,
            checkpoint_identity="verified",
        )
        stack.callback(tier.shutdown)
        # A killed creator will never run cleanup. The open mappings
        # must already be anonymous and still share their contents.
        assert os.fstat(worker.fd).st_nlink == 0
        worker.mmap_obj[0] = 17
        assert tier._rows[0, 0] == 17


def test_scale_in_namespace_uses_algorithm_and_seed_before_serving(monkeypatch):
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    from ..offload_tier import XavierOffloadTier

    namespace = None

    def register(tier, method, keys, *, deadline):
        nonlocal namespace
        assert deadline > 0
        assert (method, keys) == ("contains", [])
        if namespace is None:
            namespace = tier._namespace
        if tier._namespace != namespace:
            raise ValueError("Xavier cache namespace differs between replicas")

    monkeypatch.setattr(XavierOffloadTier, "_rpc", register)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    rows = np.zeros((4, 8), dtype=np.uint8)

    def replica(algorithm):
        return _make_tier(
            rows,
            "unused",
            b"cache",
            checkpoint_identity="verified",
            prefix_hash_algorithm=algorithm,
        )

    replica("sha256").shutdown()
    replica("sha256").shutdown()
    with pytest.raises(ValueError, match="namespace differs"):
        replica("sha256_cbor")
    monkeypatch.setenv("PYTHONHASHSEED", "7")
    with pytest.raises(ValueError, match="namespace differs"):
        replica("sha256")


def test_scale_in_startup_bounds_unresponsive_cache(monkeypatch):
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    from .. import offload_tier

    started, closed = threading.Event(), threading.Event()
    release = offload_tier.release_actor_loop

    async def stuck(**kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # A remote CancelMessage can itself hang until loop teardown.
            await asyncio.Event().wait()

    def close(loop):
        release(loop)
        if loop.is_closed():
            closed.set()

    monkeypatch.setattr(offload_tier.xo, "actor_ref", stuck)
    monkeypatch.setattr(offload_tier, "release_actor_loop", close)
    monkeypatch.setattr(offload_tier, "_RPC_TIMEOUT", 1)
    with pytest.raises(TimeoutError):
        _make_tier(
            np.zeros((4, 8), dtype=np.uint8),
            "unused",
            b"cache",
            checkpoint_identity="verified",
        )
    assert started.is_set()
    assert closed.wait(10)


@pytest.mark.asyncio
async def test_offload_republishes_partially_evicted_disk_prefix(tmp_path):
    import xoscar as xo
    from xoscar.backends.allocate_strategy import ProcessIndex

    from ....xavier.tests.test_backends import _require_real_lmcache
    from ....xavier.tests.utils import DiskHistoryCacheActor

    _require_real_lmcache()
    pytest.importorskip("vllm.v1.kv_offload.tiering.base")
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    page_bytes = 2 << 20
    rows = np.zeros((4, page_bytes), dtype=np.uint8)
    rows[0].fill(17)
    rows[1].fill(29)
    other_rows = rows.copy()
    keys = [make_offload_key(b"same-prefix", group) for group in (0, 1)]
    context = ReqContext(req_id="request")
    pool = await xo.create_actor_pool(
        "127.0.0.1", n_process=1, subprocess_start_method="spawn"
    )
    async with pool:
        address, uid = pool.external_address, b"offload-disk-republish"
        actor = await xo.create_actor(
            DiskHistoryCacheActor,
            dict(
                name="lmcache",
                namespace="offload-disk-republish",
                config=dict(
                    cpu_bytes=16 << 20,
                    disk_bytes=64 << 20,
                    disk_path=str(tmp_path),
                    read_timeout=10,
                ),
            ),
            address=address,
            allocate_strategy=ProcessIndex(1),
            uid=uid,
        )
        writer = _make_tier(rows, actor.address, uid)
        reader = _make_tier(other_rows, actor.address, uid)
        try:
            assert (
                await asyncio.to_thread(_transfer, writer, keys, [0, 1], False, context)
            ).success
            await actor.evict_l2_pages(writer._namespace, [writer._key(keys[0])])
            stored = await actor.get_stats()
            assert await actor.contains(
                writer._namespace, [writer._key(k) for k in keys]
            ) == [True, True]

            # Two replicas may export the recomputed page before either
            # attempts a read that would reconcile Xavier's directory.
            republished = await asyncio.gather(
                asyncio.to_thread(_transfer, writer, keys, [0, 1], False, context),
                asyncio.to_thread(_transfer, reader, keys, [0, 1], False, context),
            )
            assert all(result.success for result in republished)
            stats = await actor.get_stats()
            assert (
                stats["backend_stats"]["stored_pages"]
                > stored["backend_stats"]["stored_pages"]
            )
            await actor.force_disk_reads()
            result = await asyncio.to_thread(
                _transfer, reader, keys, [2, 3], True, context
            )
            assert result.success
            np.testing.assert_array_equal(other_rows[2:], rows[:2])
            assert (await actor.get_stats())["backend_stats"]["l2_hits"] == 2
        finally:
            await asyncio.to_thread(writer.shutdown)
            await asyncio.to_thread(reader.shutdown)
            await xo.destroy_actor(actor)


@pytest.mark.asyncio
async def test_scale_in_renews_cpu_only_reservation_past_native_ttl(tmp_path):
    from ....xavier.backends.lmcache import check_lmcache_scale_in_available
    from ....xavier.tests.test_backends import _require_real_lmcache
    from ....xavier.tests.utils import DiskHistoryCacheActor

    _require_real_lmcache()
    try:
        check_lmcache_scale_in_available()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    from lmcache.v1.distributed.error import L1Error

    actor = DiskHistoryCacheActor(
        dict(
            name="lmcache",
            namespace="scale-in-cpu-hold",
            config=dict(
                cpu_bytes=16 << 20, disk_bytes=64 << 20, disk_path=str(tmp_path)
            ),
        )
    )
    actor.enable_scale_in()
    namespace, key = "a" * 64, "c" * 64
    actor.configure_pages(namespace, 2 << 20)
    try:
        store = actor._store
        storage = store._storage
        (l1,) = storage.manager.l1_managers()
        (number,) = actor._keys(namespace, [key])
        obj = storage._key(number)
        # Temporary objects never go to L2 and disappear on the last unlock.
        # Shorten the native lock lifetime to exercise several renewals.
        l1._read_ttl_seconds = 3
        status, page = l1.reserve_write([obj], [True], storage._layout)[obj]
        assert status == L1Error.SUCCESS
        page.tensor.zero_()
        assert l1.finish_write([obj])[obj] == L1Error.SUCCESS
        store._known[number] = None
        assert await actor.verified_pages(namespace, [key]) == [True]
        lease = actor.begin_scale_in()
        assert await actor.reserve_scale_in(namespace, [key], lease)
        for _ in range(4):
            await asyncio.sleep(1)
            assert l1.delete([obj])[obj] == L1Error.KEY_IS_LOCKED
            assert await actor.renew_scale_in(lease) is True
        await actor.release_scale_in(lease)
        assert await actor.renew_scale_in(lease) is False
        assert l1.delete([obj])[obj] == L1Error.KEY_NOT_EXIST
        assert not store._scale_in_protected
    finally:
        await actor.__pre_destroy__()


@pytest.mark.asyncio
async def test_scale_in_reservation_blocks_native_disk_eviction(tmp_path, monkeypatch):
    from ....xavier.backends.lmcache import check_lmcache_scale_in_available
    from ....xavier.tests.test_backends import _require_real_lmcache
    from ....xavier.tests.utils import DiskHistoryCacheActor

    _require_real_lmcache()
    try:
        check_lmcache_scale_in_available()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    actor = DiskHistoryCacheActor(
        dict(
            name="lmcache",
            namespace="scale-in-disk-eviction",
            config=dict(
                cpu_bytes=16 << 20, disk_bytes=64 << 20, disk_path=str(tmp_path)
            ),
        )
    )
    actor.enable_scale_in()
    namespace = "a" * 64
    keys = ["c" * 64, "d" * 64]
    page = bytes([17]) * (2 << 20)
    actor.configure_pages(namespace, len(page))
    try:
        assert actor.put(namespace, keys, [page, page]) == [True, True]
        await actor.force_disk_reads()
        storage = actor._store._storage
        with monkeypatch.context() as patch:
            load = Mock(side_effect=AssertionError("unexpected payload read"))
            patch.setattr(storage, "load", load)
            assert await actor.verified_pages(namespace, keys) == [True, True]
            load.assert_not_called()
        cancelled = actor.begin_scale_in()
        await actor.release_scale_in(cancelled)
        assert not await actor.reserve_scale_in(namespace, keys[:1], cancelled)
        lease = actor.begin_scale_in()
        assert not await actor.reserve_scale_in(namespace, [keys[0], "f" * 64], lease)
        assert await actor.reserve_scale_in(namespace, keys[:1], lease)

        # A second handoff can see this disk page in L1 too. Its duplicate
        # must remain evictable so a survivor can stage another disk read.
        assert await actor.get(namespace, keys[:1]) == [page]
        assert await actor.reserve_scale_in(namespace, keys[:1], lease)
        obj = storage._key(actor._keys(namespace, keys[:1])[0])
        assert storage.manager.delete_l1_keys([obj]) == (1, 0)
        (state,) = storage.manager._l2_eviction_controller._adapter_states
        actions = state.eviction_policy.get_eviction_actions(1.0)
        assert [key for action in actions for key in action.keys] == [
            storage._key(actor._keys(namespace, keys[1:])[0])
        ]

        # Exercise the same native adapter deletion that the LRU calls.
        await actor.evict_l2_pages(namespace, keys)
        assert await actor.verified_pages(namespace, keys) == [True, False]
        assert actor.contains(namespace, keys) == [True, False]
        assert not await actor.reserve_scale_in(namespace, keys, lease)

        await actor.release_scale_in(lease)
        # A delayed donor RPC cannot reacquire a released reservation.
        assert not await actor.reserve_scale_in(namespace, keys[:1], lease)
        await actor.evict_l2_pages(namespace, keys[:1])
        assert await actor.verified_pages(namespace, keys) == [False, False]
    finally:
        await actor.__pre_destroy__()


def test_filesystem_handoff_waits_for_native_delete_completion():
    pytest.importorskip(
        "lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter"
    )
    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
        _object_key_to_string,
    )

    from ....xavier.backends.lmcache import _FilesystemHandoffGuard

    page = ObjectKey(chunk_hash=b"a" * 32, model_name="model", kv_rank=0)
    native = SimpleNamespace(
        submit_batch_delete=lambda _: 1,
        drain_completions=lambda: [(1, True, None, [True])],
    )
    adapter = SimpleNamespace(_client=native)
    # Model the adapter returning before its native delete has completed.
    adapter.delete = lambda keys: adapter._client.submit_batch_delete(
        [_object_key_to_string(key) for key in keys]
    )
    guard = _FilesystemHandoffGuard(adapter)
    adapter.delete([page])
    assert guard.hold([page]) is None
    adapter._client.drain_completions()
    release = guard.hold([page])
    assert release is not None
    release()
