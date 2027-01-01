# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import hashlib
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from ..vllm.kv_handoff import (
    SUPPORTED_VLLM_VERSIONS,
    KVPool,
    LivePartition,
    configure,
    decode_entries,
    generation,
    idle_blocks,
    read_slot,
    write_record,
    writer_lease,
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
            if not block.ref_cnt:
                self.free.remove(block)
            block.ref_cnt += 1

    def evict_blocks(self, ids):
        for i in ids:
            self.blocks[i].block_hash = None
            self.blocks[i].block_hash_num_tokens = None

    def _insert_block_hash(self, key, block, num_tokens):
        block.block_hash = key
        block.block_hash_num_tokens = num_tokens

    def free_blocks(self, blocks):
        for block in blocks:
            block.ref_cnt -= 1
            if not block.ref_cnt:
                self.free.append(block)


def test_handoff_requires_empty_destination():
    pool = Pool()
    pool.touch([pool.blocks[1]])
    with pytest.raises(RuntimeError, match="active blocks"):
        idle_blocks(pool)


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
        decode_entries(pool, [[1, KEY.hex(), 16], invalid], (16,))
    assert all(b.block_hash is None for b in idle_blocks(pool))


@pytest.mark.parametrize(
    "error",
    ["missing", "layout", "device", "rank", "layers", "overlap", "geometry", None],
)
def test_all_tensor_and_pipeline_ranks_required(tmp_path, error):
    source = generation(tmp_path, {}, None)
    target = generation(tmp_path, {}, source.name)
    geometry = dict(tp=2, pp=2, blocks=5, block_size=16)
    write_record(target / "ready.json", dict(geometry=geometry, minimum=1))
    partition = LivePartition(source, Pool(), geometry, 1)
    for rank in range(4):
        pp, tp = divmod(rank, 2)
        item = dict(rank=[pp, tp, rank], layers=[str(pp)], layout="shape", device="gpu")
        if error == "overlap":
            item["layers"] = ["0"]
        if rank == 3 and error == "layers":
            item["layers"] = ["2"]
        write_record(source / f"{rank}.ready", item)
        if rank == 3:
            if error == "missing":
                continue
            if error in ("layout", "device", "rank"):
                item[error] = "changed"
        write_record(target / f"{rank}.ready", item)
    if error == "geometry":
        geometry["blocks"] += 1
    if error:
        with pytest.raises((ValueError, FileNotFoundError)):
            partition.lend(target.name)
    else:
        assert partition.lend(target.name)["blocks"] == 0


@pytest.mark.parametrize("version", ["0.34.0", "0.35.0", "0.36.0", "0.36.0+cu130"])
def test_handoff_preserves_native_execution_defaults(monkeypatch, version):
    monkeypatch.setattr(sys, "platform", "linux")
    config = {}
    configure(config, version)
    assert "kv_cache_memory_bytes" not in config
    assert "enable_extensible_kv_cache" not in config
    assert config["enable_prefix_caching"]
    assert config["distributed_executor_backend"] == "mp"
    assert "enforce_eager" not in config and "async_scheduling" not in config
    for key, value in dict(
        kv_cache_memory_bytes=1025,
        enable_prefix_caching=False,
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
            configure({**config, key: value}, version)
    for unsupported in ("0.33.0", "0.35.0rc1", "0.35.1", "0.36.1", "0.37.0"):
        with pytest.raises(ValueError):
            configure({}, unsupported)


def test_profiled_pool_preserves_asymmetric_stage_sizes_and_waits_for_all(tmp_path):
    pool = object.__new__(KVPool)
    pool._provision_lock = threading.Lock()
    pool._ranks = 4
    pool._allocations = []
    sizes = [8192, 8192, 20480, 20480]
    for rank in range(3):
        write_record(tmp_path / f"{rank}.bytes", sizes[rank])

    def last_rank(timeout):
        assert not pool._allocations and not (tmp_path / "pool_ready").exists()
        write_record(tmp_path / "3.bytes", sizes[3])

    pool._allocate = pool._allocations.append
    thread = SimpleNamespace(is_alive=lambda: True, join=last_rank)
    assert pool.provision(tmp_path, thread)
    assert pool.provision(tmp_path, thread)
    assert pool._allocations == [sizes]


def test_profiled_pool_never_publishes_partial_allocation(tmp_path):
    pool = object.__new__(KVPool)
    pool._provision_lock = threading.Lock()
    pool._ranks = 1
    pool._allocations = []
    write_record(tmp_path / "0.bytes", 0)
    thread = SimpleNamespace(is_alive=lambda: True)
    with pytest.raises(ValueError, match="No GPU memory"):
        pool.provision(tmp_path, thread)
    assert (tmp_path / "allocation_failed").exists()
    assert not (tmp_path / "pool_ready").exists()


@pytest.fixture
def handoff_engine(monkeypatch):
    if (
        sys.platform != "linux"
        or pytest.importorskip("vllm").__version__.split("+")[0]
        not in SUPPORTED_VLLM_VERSIONS
    ):
        pytest.skip("Requires a supported Linux vLLM worker API")
    from vllm.compilation.backends import CompilerManager

    from ..vllm import kv_handoff_engine

    # Worker construction normally runs in a dedicated MP rank.
    monkeypatch.setattr(CompilerManager, "save_to_file", CompilerManager.save_to_file)
    return kv_handoff_engine


def _attention_groups(h):
    import torch
    from vllm.v1.kv_cache_interface import KVCacheGroup

    def spec(size):
        return h.AttentionSpec(
            block_size=size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )

    return [
        KVCacheGroup.from_layers(
            {"layer": h.FullAttentionManager.layer_config(spec(32))}
        ),
        KVCacheGroup.from_layers(
            {
                "sliding": h.SlidingWindowManager.layer_config(
                    spec(64), sliding_window=512
                )
            }
        ),
    ]


def test_handoff_scheduler_group_geometry(handoff_engine, monkeypatch, tmp_path):
    h = handoff_engine
    if not h._LAYER_CONFIGS:
        pytest.skip("Requires vLLM 0.35+ layer configs")
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_interface import KVCacheGroup

    groups = _attention_groups(h)
    ring = h.CircularBufferManager.layer_config(groups[0].kv_cache_specs["layer"])
    groups.append(KVCacheGroup.from_layers({"ring": ring}))
    launch = {}
    path = generation(tmp_path, launch, None)
    config = SimpleNamespace(
        additional_config=launch["additional_config"],
        scheduler_config=SimpleNamespace(async_scheduling=False),
        cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(
            max_model_len=4096,
            dtype="auto",
            hf_config=SimpleNamespace(to_json_string=lambda use_diff: "{}"),
        ),
        max_in_flight_tokens=128,
        kv_transfer_config=None,
    )

    def init(self, **kwargs):
        self.kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
        self.kv_cache_manager = SimpleNamespace(
            block_pool=SimpleNamespace(
                blocks=range(512), hash_block_size=32, num_hash_lookahead_tokens=0
            ),
            watermark_blocks=7,
        )

    monkeypatch.setattr(Scheduler, "__init__", init)
    monkeypatch.setattr(EngineCore, "xinference_kv_overlap", None, raising=False)
    scheduler = h.HandoffScheduler(vllm_config=config, block_size=32)
    ready = json.loads((path / "ready.json").read_text())
    assert ready["geometry"]["groups"] == [[32, None], [64, 512], [32, None]]
    assert ready["geometry"]["group_types"] == [
        "full_attention",
        "sliding_window",
        "circular_buffer",
    ]
    assert ready["geometry"]["private_groups"] == [2]
    assert scheduler._group_capacities == (128, 11, 1)
    assert ready["minimum"] == scheduler.partition.minimum == 128 + 11 + 1 + 7
    assert ready["ranks"] == 4


@pytest.mark.parametrize("asynchronous", [True, False])
def test_handoff_uses_resolved_scheduler(
    handoff_engine, monkeypatch, tmp_path, asynchronous
):
    from vllm.config import SchedulerConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    launch = {}
    path = generation(tmp_path, launch, None)
    (path / "unsupported").touch()
    config = SchedulerConfig(
        scheduler_cls=launch["scheduler_cls"],
        async_scheduling=asynchronous,
        max_model_len=4096,
        is_encoder_decoder=False,
    )
    engine = SimpleNamespace(
        additional_config=launch["additional_config"],
        scheduler_config=config,
    )

    def init(self, **kwargs):
        self.parallel_config = SimpleNamespace(pipeline_parallel_size=2)

    monkeypatch.setattr(Scheduler, "__init__", init)
    scheduler = config.get_scheduler_cls()(vllm_config=engine)
    assert isinstance(scheduler, AsyncScheduler) is asynchronous
    assert isinstance(scheduler, handoff_engine.HandoffScheduler)
    assert scheduler.partition is None
    if asynchronous:
        assert scheduler.decode_stagger == 2


@pytest.fixture
def handoff_worker_cls(handoff_engine, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "0")

    def init(self, vllm_config):
        self.vllm_config = vllm_config

    monkeypatch.setattr(handoff_engine.gpu_worker.Worker, "__init__", init)
    return handoff_engine.HandoffWorker


@pytest.mark.parametrize("save_format", ["binary", "unpacked"])
def test_handoff_compile_cache_isolation(
    handoff_worker_cls, tmp_path, save_format, monkeypatch
):
    from vllm import envs
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig
    from vllm.config.utils import hash_factors

    def config(extra):
        return VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            compilation_config=CompilationConfig(compile_cache_save_format=save_format),
            additional_config=extra.copy(),
        )

    shared = str(tmp_path / "shared")
    monkeypatch.setenv("VLLM_CACHE_ROOT", shared)
    options = {"custom_option": 42}
    native = hash_factors(config(options).compile_factors())
    keys = []
    source = None
    for _ in range(2):
        launch = {"additional_config": options}
        path = generation(tmp_path, launch, source)
        rank = config(launch["additional_config"])
        if source and save_format == "unpacked":
            rank.compilation_config.cache_dir = shared
        worker = handoff_worker_cls(vllm_config=rank)
        assert worker._path == path
        if save_format == "unpacked":
            assert envs.VLLM_CACHE_ROOT == str(path / "vllm")
            assert not rank.compilation_config.cache_dir
        else:
            assert envs.VLLM_CACHE_ROOT == shared
        assert rank.additional_config["custom_option"] == 42
        assert launch["additional_config"]["xinference_kv_generation"] == str(path)
        keys.append(hash_factors(rank.compile_factors()))
        source = path.name
    assert native not in keys
    assert (keys[0] == keys[1]) == (save_format == "binary")


def test_shared_compiler_index_is_published_atomically(
    handoff_worker_cls, monkeypatch, tmp_path
):
    from unittest.mock import Mock

    from vllm.compilation import backends
    from vllm.config.utils import Range

    launch = {}
    generation(tmp_path, launch, None)
    handoff_worker_cls(
        vllm_config=SimpleNamespace(
            **launch,
            compilation_config=SimpleNamespace(compile_cache_save_format="binary"),
        )
    )

    def replica():
        manager = object.__new__(backends.CompilerManager)
        manager.compiler = Mock()
        manager.use_aot_compile = True
        manager.initialize_cache(str(tmp_path))
        return manager

    writer = replica()
    key = (Range(start=1, end=8), 0, "inductor")
    writer.is_cache_updated = True
    writer.cache = {key: "old"}
    writer.save_to_file()
    writer.cache = {key: "new"}

    # Pause the second replica between opening the index and parsing it.
    def open_during_publish(path, mode="r"):
        stream = open(path, mode)
        if mode == "r":
            writer.save_to_file()
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(backends, "open", open_during_publish, raising=False)
        assert replica().cache == {key: "old"}
    assert replica().cache == {key: "new"}


def test_lower_budget_ignores_persisted_startup_plan(
    handoff_engine, monkeypatch, tmp_path
):
    from vllm.config import CacheConfig
    from vllm.config.utils import hash_config
    from vllm.v1.worker import startup_plan

    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    monkeypatch.setattr(startup_plan.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    # Keep hardware and the other compile factors constant across launches.
    monkeypatch.setattr(
        startup_plan,
        "compute_plan_fingerprint",
        lambda config, rank, world, *transport: hash_config(config.cache_config),
    )

    def init(self, vllm_config):
        self.vllm_config = vllm_config
        self.cache_config = vllm_config.cache_config
        self.rank = 0
        self.parallel_config = SimpleNamespace(world_size=1)
        self._pp_transport = None
        self.init_snapshot = SimpleNamespace(free_memory=24 * 1024**3)

    monkeypatch.setattr(handoff_engine.gpu_worker.Worker, "__init__", init)
    previous = SimpleNamespace()
    init(
        previous, SimpleNamespace(cache_config=CacheConfig(gpu_memory_utilization=0.9))
    )
    startup_plan.maybe_save_startup_plan(previous, 18 * 1024**3)

    launch = {}
    generation(tmp_path, launch, None)
    config = SimpleNamespace(
        cache_config=CacheConfig(gpu_memory_utilization=0.3),
        compilation_config=SimpleNamespace(compile_cache_save_format="binary"),
        additional_config=launch["additional_config"],
    )
    # vLLM 0.34 omits the fraction from its key and would skip profiling.
    init(previous, config)
    startup_plan.maybe_apply_startup_plan(previous)
    assert config.cache_config.kv_cache_memory_bytes == 18 * 1024**3
    config.cache_config.kv_cache_memory_bytes = None
    worker = handoff_engine.HandoffWorker(vllm_config=config)
    startup_plan.maybe_apply_startup_plan(worker)
    assert worker.cache_config.kv_cache_memory_bytes is None


def test_flashinfer_waits_only_for_pending_plan_copies(handoff_engine, monkeypatch):
    import weakref
    from unittest.mock import Mock

    from vllm.v1.attention.backends.flashinfer import FlashInferMetadataBuilder

    order = []
    event = Mock()
    event.query.side_effect = [True, False, True]
    event.synchronize.side_effect = lambda: order.append("wait")
    event.record.side_effect = lambda: order.append("record")
    monkeypatch.setattr(handoff_engine.torch.cuda, "Event", lambda: event)

    def build(self, n, *, value):
        order.append("plan")
        return n + value

    monkeypatch.setattr(FlashInferMetadataBuilder, "build", build)
    builder = object.__new__(FlashInferMetadataBuilder)
    other = SimpleNamespace(build=build)
    group = SimpleNamespace(metadata_builders=[builder, other])
    handoff_engine._fence_flashinfer_plans(SimpleNamespace(attn_groups=[[group]]))
    assert other.build is build
    assert [builder.build(n, value=1) for n in range(3)] == [1, 2, 3]
    assert order == ["plan", "record", "wait", "plan", "record", "plan", "record"]
    ref = weakref.ref(builder)
    del group, builder
    assert ref() is None


@pytest.fixture
def check_handoff_layout(tmp_path, handoff_engine):
    """Check the launch guide's layouts against both metadata and rank specs."""
    from ..vllm.core import VLLMModel

    def check(arch, metadata, *specs, supported=True, model_name=None, **config):
        model = object.__new__(VLLMModel)
        model.model_family = SimpleNamespace(
            model_name=model_name, architectures=[arch]
        )
        model.model_path = str(tmp_path)
        model._model_config = config
        model._xavier_config = None
        (tmp_path / "config.json").write_text(json.dumps(metadata))
        assert (not model._has_unsupported_kv_layout()) is supported, arch
        assert (
            all(handoff_engine._supports_handoff(s, arch) for s in specs) is supported
        ), arch

    return check


@pytest.fixture
def legacy_specs(handoff_engine):
    if handoff_engine._LAYER_CONFIGS:
        pytest.skip("vLLM 0.34 embeds the allocation policy in the tensor spec")


@pytest.mark.usefixtures("legacy_specs")
def test_full_and_sliding_handoff_layouts(handoff_engine, check_handoff_layout):
    import torch

    args = dict(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    full = handoff_engine.FullAttentionSpec(**args)
    sliding = handoff_engine.SlidingWindowSpec(**args, sliding_window=512)
    check_handoff_layout("Qwen3ForCausalLM", {}, full)
    check_handoff_layout("Gemma3ForCausalLM", {"sliding_window": 512}, full, sliding)


@pytest.mark.usefixtures("legacy_specs")
def test_dense_mla_and_aligned_gdn(handoff_engine, check_handoff_layout):
    from dataclasses import replace

    import torch

    supports = handoff_engine._supports_handoff
    mla = handoff_engine.MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    for arch in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"):
        check_handoff_layout(arch, {"kv_lora_rank": 512}, mla)
    for kwargs in (
        dict(topk_buffer_width=128),
        dict(tokens_per_state=4),
        dict(model_version="deepseek_v4"),
        dict(non_causal=True),
        dict(non_causal_multi_token_decode=True),
        dict(is_index_group_leader=True),
    ):
        assert not supports(replace(mla, **kwargs))
    backend = handoff_engine.MambaAttentionBackendEnum
    gdn = handoff_engine.MambaSpec(
        block_size=512,
        shapes=((64, 3), (4, 16, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=backend.GDN_ATTN,
        mamba_cache_mode="align",
    )
    hybrid = {"text_config": {"layer_types": ["linear_attention", "full_attention"]}}
    for arch in ("Qwen3_5ForConditionalGeneration", "Qwen3NextForCausalLM"):
        check_handoff_layout(
            arch, hybrid, gdn, mamba_cache_mode="align", language_model_only=True
        )
        check_handoff_layout(
            arch,
            hybrid,
            replace(gdn, mamba_cache_mode="none"),
            mamba_cache_mode="none",
            language_model_only=True,
            supported=False,
        )
    for kwargs in (
        dict(mamba_cache_mode="none"),
        dict(mamba_cache_mode="all"),
        dict(mamba_type=backend.MAMBA2),
        dict(num_speculative_blocks=1),
        dict(tp_replicated=True),
    ):
        assert not supports(replace(gdn, **kwargs))


@pytest.mark.usefixtures("legacy_specs")
def test_sparse_mla_validates_each_layer_and_model(
    handoff_engine, check_handoff_layout
):
    from dataclasses import replace

    import torch

    h = handoff_engine
    v41, glm = "DeepseekV41ForCausalLM", "GlmMoeDsaForCausalLM"
    common = dict(block_size=64, num_kv_heads=1, head_size=512, dtype=torch.uint8)
    mla = h.MLAAttentionSpec(**common, model_version="deepseek_v4", tokens_per_state=2)
    keys = replace(mla, model_version=None, head_size=132)
    layers = {"kv": mla, "index": keys}
    group = h.UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=layers)
    assert not h._supports_handoff(group, glm)
    bad = replace(keys, tokens_per_state=4)
    assert not h._supports_handoff(
        replace(group, kv_cache_specs={"kv": mla, "index": bad}), v41
    )
    dsa = h.MLAAttentionSpec(
        **common, topk_buffer_width=2048, is_index_group_leader=True
    )
    indexed = dict(kv_lora_rank=512, index_topk=2048, index_head_dim=128)
    check_handoff_layout(glm, indexed, dsa, model_name="glm-5.3")
    check_handoff_layout("DeepseekV32ForCausalLM", indexed, dsa, supported=False)
    assert not h._supports_handoff(dsa, v41)
    assert not h._supports_handoff(
        replace(dsa, non_causal_multi_token_decode=True), glm
    )
    window = h.SlidingWindowMLASpec(
        **common, model_version="deepseek_v4", sliding_window=128, bounded_replay=True
    )
    ring = h.CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=1024, head_size_v=0, dtype=torch.float32
    )
    compressed = dict(
        compress_ratios=[0, 2, 1],
        kv_source_layer_ids=[1, 2],
        index_source_layer_ids=[1, 2],
        index_topk=512,
        sliding_window=128,
    )
    check_handoff_layout(v41, {"text_config": compressed}, group, window, ring)
    check_handoff_layout("DeepseekV4ForCausalLM", compressed, mla, supported=False)
    for spec in (window, ring):
        assert not spec.prefix_cacheable
        assert not h._supports_handoff(spec, glm)


def test_layer_manager_policies(handoff_engine, check_handoff_layout):
    from dataclasses import replace

    import torch

    h = handoff_engine
    if not h._LAYER_CONFIGS:
        pytest.skip("Requires vLLM 0.35+ layer configs")

    args = dict(block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
    full = h.FullAttentionManager.layer_config
    sliding = h.SlidingWindowManager.layer_config
    dense = h.AttentionSpec(**args)
    window = sliding(dense, sliding_window=512)
    check_handoff_layout(
        "Gemma3ForCausalLM", {"sliding_window": 512}, full(dense), window
    )
    assert not h._supports_handoff(replace(window, is_draft=True))
    assert not h._supports_handoff(
        sliding(dense, sliding_window=512, extra_retained_tokens=1)
    )
    assert not h._supports_handoff(h.CircularBufferManager.layer_config(dense))

    gdn = h.MambaSpec(
        block_size=512,
        shapes=((64, 3), (4, 16, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=h.MambaAttentionBackendEnum.GDN_ATTN,
    )
    recurrent = h.MambaManager.layer_config
    check_handoff_layout(
        "Qwen3_5ForConditionalGeneration",
        {"text_config": {"layer_types": ["linear_attention", "full_attention"]}},
        recurrent(gdn, enable_prefix_caching=True),
        full(dense),
        language_model_only=True,
    )
    assert not h._supports_handoff(recurrent(gdn))
    assert not h._supports_handoff(
        recurrent(gdn, enable_prefix_caching=True, num_speculative_blocks=1)
    )
    assert not h._supports_handoff(
        recurrent(replace(gdn, tp_replicated=True), enable_prefix_caching=True)
    )


def test_layer_manager_sparse_mla(handoff_engine, check_handoff_layout):
    from dataclasses import replace

    import torch

    h = handoff_engine
    if not h._LAYER_CONFIGS:
        pytest.skip("Requires vLLM 0.35+ layer configs")
    from vllm.v1.kv_cache_interface import KVCacheGroup, SparseCacheRole

    args = dict(block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
    full = h.FullAttentionManager.layer_config
    sliding = h.SlidingWindowManager.layer_config
    dense = h.AttentionSpec(**args)
    v41, glm = "DeepseekV41ForCausalLM", "GlmMoeDsaForCausalLM"
    mla = h.MLAAttentionSpec(**args)
    assert h._supports_handoff(full(mla))
    keys = replace(mla, cache_role=SparseCacheRole.INDEXER)
    latent = replace(
        mla,
        cache_role=SparseCacheRole.SPARSE,
        topk_buffer_width=2048,
        is_index_group_leader=True,
    )
    check_handoff_layout(
        glm,
        dict(kv_lora_rank=512, index_topk=2048, index_head_dim=128),
        full(latent),
        full(keys),
        model_name="glm-5.3",
    )
    assert not h._supports_handoff(full(keys), v41)
    compressed = replace(mla, model_version="deepseek_v4", tokens_per_state=2)
    group = KVCacheGroup.from_layers(
        {"kv": full(compressed), "index": full(replace(mla, tokens_per_state=2))}
    )
    assert h._group_kind(group) == "mla_attention"
    assert h._supports_group(group, v41)
    assert not h._supports_group(group, glm)
    assert not h._supports_group(replace(group, host_resident=True), v41)
    assert h._supports_group(replace(group, kv_cache_specs={}), v41)
    group.kv_cache_specs["index"] = replace(mla, tokens_per_state=4)
    assert not h._supports_group(group, v41)
    for layer in (
        sliding(
            replace(mla, model_version="deepseek_v4"),
            sliding_window=128,
            bounded_replay=True,
        ),
        h.CircularBufferManager.layer_config(dense),
    ):
        assert h._supports_handoff(layer, v41)
        assert not h._supports_handoff(layer, glm)
        assert not KVCacheGroup.from_layers({"state": layer}).prefix_cacheable


def test_unsupported_attention_never_joins_a_live_pool(
    handoff_engine, monkeypatch, tmp_path
):
    base = handoff_engine.gpu_worker.Worker
    worker = object.__new__(handoff_engine.HandoffWorker)
    worker._path = tmp_path
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architecture="unknown"),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    specs = {"layer": object()}
    getter = (
        "get_kv_cache_layer_configs"
        if hasattr(base, "get_kv_cache_layer_configs")
        else "get_kv_cache_spec"
    )
    monkeypatch.setattr(base, getter, lambda self: specs)
    monkeypatch.setattr(base, "determine_available_memory", lambda self: 8192)
    assert getattr(worker, getter)() is specs
    assert (tmp_path / "unsupported").is_file()
    assert worker.determine_available_memory() == 8192
    assert not list(tmp_path.glob("*.bytes"))
    (tmp_path / "unsupported").unlink()
    (tmp_path / "source").touch()
    with pytest.raises(ValueError, match="cannot share"):
        getattr(worker, getter)()
    assert not (tmp_path / "unsupported").exists()

    if handoff_engine._LAYER_CONFIGS:
        import torch

        mla = handoff_engine.MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
        )
        specs["layer"] = handoff_engine.FullAttentionManager.layer_config(mla)
        assert getattr(worker, getter)() is specs
        worker.vllm_config.compilation_config.static_forward_context["layer"] = (
            SimpleNamespace(non_causal_multi_token_decode=True)
        )
        with pytest.raises(ValueError, match="cannot share"):
            getattr(worker, getter)()


def test_aliased_layout_verifies_group_ownership(handoff_engine, tmp_path, monkeypatch):
    import torch

    worker = object.__new__(handoff_engine.HandoffWorker)
    worker.rank = 0
    worker.device = torch.device("cpu")
    worker._path = tmp_path
    worker._used = 64
    worker._raw = torch.arange(worker._used, dtype=torch.uint8)
    modern = handoff_engine._LAYER_CONFIGS
    if modern:
        from vllm.v1.kv_cache_interface import KVCacheGroup

        def group(name, spec):
            layer = handoff_engine.FullAttentionManager.layer_config(spec)
            return KVCacheGroup.from_layers({name: layer})

        dense = handoff_engine.AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        groups = [group(name, dense) for name in ("full", "sliding")]
    else:
        groups = [
            SimpleNamespace(layer_names=[name], kv_cache_spec=object())
            for name in ("full", "sliding")
        ]
    worker.model_runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        kernel_block_sizes=[16, 16],
        kv_caches_by_layer={"full": worker._raw, "sliding": worker._raw},
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(uuid="gpu")
    )
    for fn in ("get_pp_group", "get_tp_group"):
        monkeypatch.setattr(
            handoff_engine, fn, lambda: SimpleNamespace(rank_in_group=0)
        )

    def layout():
        worker._record()
        return json.loads((tmp_path / "0.ready").read_text())["layout"]

    original = layout()
    groups.reverse()
    assert layout() != original
    groups.reverse()
    assert layout() == original
    worker.model_runner.kernel_block_sizes[1] = 8
    assert layout() != original
    # Packed GDN state can change shape without moving its raw byte view.
    from dataclasses import replace

    state = handoff_engine.MambaSpec(
        block_size=512,
        shapes=((4, 4),),
        dtypes=(torch.float32,),
        mamba_type=handoff_engine.MambaAttentionBackendEnum.GDN_ATTN,
        **({} if modern else dict(mamba_cache_mode="align")),
    )
    if modern:
        layer = handoff_engine.MambaManager.layer_config(
            state, enable_prefix_caching=True
        )
        groups[1] = KVCacheGroup.from_layers({"sliding": layer})
        fingerprint = layout()
        groups[1].kv_cache_specs["sliding"] = replace(state, shapes=((2, 8),))
        assert layout() != fingerprint
        groups[1].kv_cache_specs["sliding"] = state
        groups[1].manager_config = layer.manager_config.replace_params(
            enable_prefix_caching=False
        )
        assert layout() != fingerprint
    else:
        groups[1].kv_cache_spec = state
        fingerprint = layout()
        groups[1].kv_cache_spec = replace(state, shapes=((2, 8),))
        assert layout() != fingerprint

    # Packed MLA caches can alias the same bytes with different logical
    # index/latent interpretations. Check the layer, not just the group.
    mla = handoff_engine.MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=132, dtype=torch.uint8
    )
    if modern:
        groups[1] = group("sliding", mla)
    else:
        groups[1].kv_cache_spec = handoff_engine.UniformTypeKVCacheSpecs(
            block_size=16, kv_cache_specs={"sliding": mla}
        )
    fingerprint = layout()
    packed = groups[1] if modern else groups[1].kv_cache_spec
    packed.kv_cache_specs["sliding"] = replace(mla, tokens_per_state=2)
    assert layout() != fingerprint


def test_explicit_budget_preserves_uneven_pp_plan(handoff_engine, tmp_path):
    gib = 1024**3
    cap = 12 * gib
    # 8 and 20 layers, 16 tokens per block, 4 KiB per layer/token.
    blocks = cap // (20 * 16 * 4096)
    (tmp_path / "pool_ready").touch()
    for rank, (layers, free) in enumerate(((8, 6 * gib), (20, 14 * gib))):
        size = blocks * layers * 16 * 4096
        worker = object.__new__(handoff_engine.HandoffWorker)
        worker._path = tmp_path
        worker.rank = rank
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=cap)
        plan = SimpleNamespace(kv_cache_tensors=[SimpleNamespace(size=size)] * layers)
        assert worker._provision_kv(plan) == size
        assert int((tmp_path / f"{rank}.bytes").read_text()) == size <= free
        assert worker.cache_config.kv_cache_memory_bytes == cap
    (tmp_path / "source").touch()
    assert worker._provision_kv(plan) == size


@pytest.mark.parametrize("free,kv,weights", [(9, 12, 1), (18, 12, 1), (18, 2, 2)])
def test_fixed_pool_preserves_vllm_memory_check(
    handoff_engine, monkeypatch, tmp_path, free, kv, weights
):
    import math
    import os

    from .. import weight_cache

    gpu_worker = handoff_engine.gpu_worker
    gib = 1024**3
    snapshot = SimpleNamespace(
        device_="cuda:0", total_memory=24 * gib, free_memory=free * gib
    )
    config = SimpleNamespace(
        resolved_gpu_memory_utilization=0.9,
        kv_cache_memory_bytes=kv * gib,
        enable_extensible_kv_cache=False,
    )
    original = gpu_worker.request_memory
    usage = {os.getpid(): gib}
    monkeypatch.setattr(
        weight_cache, "_gpu_memory_snapshot", lambda: {0: (24 * gib, free * gib, usage)}
    )

    def init_device(self):
        usage[os.getpid()] = gib
        requested = gpu_worker.request_memory(snapshot, config, weights * gib)
        usage[os.getpid()] += 2 * gib  # Runner buffers allocated after the check.
        return requested

    monkeypatch.setattr(gpu_worker.Worker, "init_device", init_device)
    worker = object.__new__(handoff_engine.HandoffWorker)
    path = tmp_path / "generation"
    path.mkdir()
    worker.rank = 0
    worker._path = path
    with pytest.raises(ValueError, match="Free memory"):
        worker.init_device()
    # A native launch with an extensible cache can still serve. Every
    # rank observes this marker before vLLM decides whether to disable it.
    config.kv_cache_memory_bytes = None
    config.enable_extensible_kv_cache = True
    monkeypatch.setattr(
        gpu_worker.Worker, "extensible_kv_cache_unsupported_reason", lambda self: None
    )
    assert worker.extensible_kv_cache_unsupported_reason()
    assert worker.init_device() > snapshot.free_memory
    assert worker.extensible_kv_cache_unsupported_reason() is None
    (path / "unsupported").unlink()
    config.enable_extensible_kv_cache = False
    (path / "source").touch()
    (tmp_path / "0.ipc").write_bytes((kv * gib).to_bytes(8, "little"))
    config.kv_cache_memory_bytes = (kv - 1) * gib
    with pytest.raises(ValueError, match="KV allocation size"):
        worker.init_device()
    for fraction in (0.3, 0.9):
        config.kv_cache_memory_bytes = (kv + 8) * gib
        config.resolved_gpu_memory_utilization = fraction
        assert worker.init_device() == math.ceil(24 * gib * fraction) - weights * gib
        assert config.kv_cache_memory_bytes == (kv + 8) * gib
        assert worker._startup_baseline == gib
        assert snapshot.free_memory == free * gib
    config.kv_cache_memory_bytes = None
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

    # Use different numbers of kernel pages for each group's null block.
    cache = torch.arange(32).reshape(4, 8).T
    original = cache.clone()
    sliding = torch.arange(64).reshape(8, 8)
    original_sliding = sliding.clone()
    ids = []
    table = SimpleNamespace(
        gpu=SimpleNamespace(shape=(1, 4)),
        stage_write=lambda row, start, blocks: ids.extend(blocks),
    )
    tables = object.__new__(BlockTables)
    tables.num_kv_cache_groups = 2
    tables.block_tables = [table, table]
    tables.num_blocks = SimpleNamespace(np={})
    worker = object.__new__(handoff_engine.HandoffWorker)
    worker._path = tmp_path
    (tmp_path / "source").touch()
    worker.model_runner = SimpleNamespace(
        block_tables=tables,
        kv_block_zeroer=None,
        attn_groups=[],
        req_states=SimpleNamespace(req_id_to_index={}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["layer"], kv_cache_spec=SimpleNamespace(block_size=32)
                ),
                SimpleNamespace(
                    layer_names=["sliding"],
                    kv_cache_spec=SimpleNamespace(block_size=64),
                ),
            ]
        ),
        kernel_block_sizes=[16, 16],
        kv_caches_by_layer={"layer": cache, "sliding": sliding},
    )

    if handoff_engine._LAYER_CONFIGS:
        worker.model_runner.kv_cache_config.kv_cache_groups = _attention_groups(
            handoff_engine
        )

    def warmup(self):
        tables.append_block_ids(0, ([1, 2], [1, 2]), overwrite=True)
        for block in ids:
            cache[2 * block : 2 * block + 2].fill_(-1)
            sliding[4 * block : 4 * block + 4].fill_(-1)
        if fail:
            raise RuntimeError("warmup failed")
        return 42

    monkeypatch.setattr(
        handoff_engine.gpu_worker.Worker, "compile_or_warm_up_model", warmup
    )
    if fail:
        with pytest.raises(RuntimeError, match="warmup failed"):
            worker.compile_or_warm_up_model()
    else:
        assert worker.compile_or_warm_up_model() == 42
    assert ids == [0, 0, 0, 0] and not tables.redirect_writes_to_null_block
    assert torch.equal(cache, original)
    assert torch.equal(sliding, original_sliding)


def _live_pair(root, minimum=1, tp=2, pp=2, groups=None, private_groups=None):
    old = generation(root, {}, None)
    new = generation(root, {}, old.name)
    geometry = dict(tp=tp, pp=pp, blocks=5, block_size=16)
    if groups:
        geometry["groups"] = groups
    if private_groups:
        geometry["private_groups"] = private_groups
    write_record(new / "ready.json", dict(geometry=geometry, minimum=minimum))
    for rank in range(tp * pp):
        stage, shard = divmod(rank, tp)
        record = dict(rank=[stage, shard, rank], layers=[str(stage)], layout="test")
        for path in (old, new):
            write_record(path / f"{rank}.ready", record)
    return (
        LivePartition(old, Pool(), geometry, minimum),
        LivePartition(new, Pool(), geometry, minimum),
    )


@pytest.mark.parametrize(
    "failure,reason",
    [("timeout", "timed out"), ("rank", "CUDA error"), ("short", "Incomplete KV rank")],
)
def test_failed_fence_stops_executor_and_engine_loop(
    handoff_engine, tmp_path, failure, reason
):
    from collections import deque
    from queue import Queue
    from unittest.mock import Mock

    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc

    source, target = _live_pair(tmp_path)
    executor = object.__new__(MultiprocExecutor)
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = Mock()
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    replies = [Mock() for _ in range(4)]
    # vLLM 0.36 tags each worker response with the RPC sequence number.
    call_id = (1,) if hasattr(executor, "_next_rpc_id") else ()
    for rank, reply in enumerate(replies):
        reply.dequeue.return_value = (*call_id, WorkerProc.ResponseStatus.SUCCESS, rank)
    if failure == "timeout":
        replies[0].dequeue.side_effect = TimeoutError
    elif failure == "rank":
        replies[0].dequeue.return_value = (
            *call_id,
            WorkerProc.ResponseStatus.FAILURE,
            "CUDA error",
        )
    executor.response_mqs = replies[:-1] if failure == "short" else replies
    core = object.__new__(EngineCoreProc)
    core.model_executor = executor
    core.scheduler = SimpleNamespace(partition=source)
    core.shutdown_state = EngineShutdownState.RUNNING
    core.input_queue, core.output_queue = Queue(), Queue()
    executor.register_failure_callback(
        lambda: core.input_queue.put_nowait(
            (EngineCoreRequestType.EXECUTOR_FAILED, b"")
        )
    )
    core.xinference_kv_overlap = handoff_engine._kv_operation.__get__(core)
    core._handle_client_request(
        EngineCoreRequestType.UTILITY,
        (0, 1, "xinference_kv_overlap", ("lend", target.path.name)),
    )
    assert (
        0
        < replies[0].dequeue.call_args.kwargs["timeout"]
        <= handoff_engine.envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
    )
    assert executor.is_failed and source.peer is None
    output = core.output_queue.get_nowait()[1].utility_output
    assert reason in output.result.result["fence_error"]
    with pytest.raises(RuntimeError, match="Executor failed"):
        core._handle_client_request(*core.input_queue.get_nowait())
    with pytest.raises(RuntimeError, match="Executor failed"):
        core.collective_rpc("check_health")
    replies[0].dequeue.assert_called_once()
    # The later PP output rank's stale integer must never reach another RPC.
    replies[-1].dequeue.assert_not_called()


@pytest.mark.parametrize(
    "failure,index",
    [(stage, i) for stage in ("execute", "sample", "missing") for i in (0, 1)]
    + [(None, None)],
)
def test_lend_checks_outstanding_batch_after_prompt_abort(
    handoff_engine, tmp_path, failure, index
):
    from collections import deque

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.executor.multiproc_executor import FutureWrapper

    source, target = _live_pair(tmp_path, tp=1, pp=2)
    pool = source.pool = BlockPool(5, True, 16)
    blocks = pool.get_new_blocks(1)
    pool.cache_full_blocks(
        SimpleNamespace(block_hashes=[KEY[:32]]), blocks, 0, 1, 16, 0
    )
    replies = deque()

    def batch(error):
        def reply(stage, value):
            if error == stage:
                raise RuntimeError(f"{stage} failed")
            return value

        execute = FutureWrapper(replies, lambda: reply("execute", None))
        output = FutureWrapper(
            replies, lambda: reply("sample", None if error else object())
        )
        return output, object(), execute

    batches = [batch(failure if i == index else None) for i in (0, 1)]
    # Abort frees the hashed block before the scheduler sees the batch result.
    pool.free_blocks(blocks)
    assert blocks[0].ref_cnt == 0 and blocks[0].block_hash == KEY
    core = SimpleNamespace(
        batch_queue=deque(batches),
        scheduler=SimpleNamespace(
            partition=source,
            handoff_plan=lambda: ((), 0),
            get_request_counts=lambda: (0, 0),
        ),
        model_executor=SimpleNamespace(is_failed=False, failure_callback=None),
        collective_rpc=lambda *a, **kw: FutureWrapper(replies, lambda: [0, 1]).result(),
    )
    grant = handoff_engine._kv_operation(core, "lend", target.path.name)
    assert not replies and list(core.batch_queue) == batches
    for i, (output, _, execute) in enumerate(batches):
        if i != index:
            assert execute.result() is None and output.result() is not None
    if failure:
        reason = (
            "Missing vLLM batch output" if failure == "missing" else f"{failure} failed"
        )
        assert reason in grant["fence_error"] and core.model_executor.is_failed
        assert source.peer is None and not (target.path / "partition.json").exists()
    else:
        assert target.accept(grant) == 1


def test_live_prefix_readers_and_disjoint_writers(tmp_path):
    source, target = _live_pair(tmp_path)
    old, new = source.pool, target.pool
    old.touch([old.blocks[4]])
    old._insert_block_hash(KEY, old.blocks[1], 8)
    old._insert_block_hash(KEY, old.blocks[3], 16)
    offer = source.lend(target.path.name)
    assert target.accept(offer) == 1
    assert not old.blocks[1].block_hash
    assert [b.block_id for b in old.free] == [2]
    assert [b.block_id for b in new.free] == [1]
    for pool in (old, new):
        prefix = pool.blocks[3]
        assert prefix.block_hash == KEY and prefix.ref_cnt == 1
        pool.touch([prefix])
        assert prefix.ref_cnt == 2
    # Releasing an old reader never returns its page to either writer.
    old.free_blocks([old.blocks[3], old.blocks[4]])
    assert old.blocks[3] not in old.free and new.blocks[3] not in new.free
    with pytest.raises(RuntimeError, match="partitioned"):
        source.lend(target.path.name)
    with pytest.raises(RuntimeError, match="already accepted"):
        target.accept(offer)
    target.reclaim()
    assert new.blocks[3].ref_cnt == 1
    new.free_blocks([new.blocks[3]])
    assert len(new.free) == 4 and new.blocks[3].block_hash == KEY
    target.reclaim()
    assert len(new.free) == 4


@pytest.mark.parametrize("legacy_target", [False, True])
def test_full_pool_keeps_donated_prefixes_evictable(tmp_path, legacy_target):
    source, target = _live_pair(tmp_path, minimum=2)
    if not legacy_target:
        write_record(
            target.path / "ready.json",
            dict(geometry=target.geometry, minimum=2, supports_writable_prefixes=True),
        )
    old, new = source.pool, target.pool
    for i in range(1, 5):
        old._insert_block_hash(bytes([i]) * 32 + bytes(4), old.blocks[i], 16)
    grant = source.lend(target.path.name)
    assert target.accept(grant) == grant["blocks"] == (0 if legacy_target else 2)
    assert [b.block_id for b in old.free] == [3, 4]
    assert [b.block_id for b in new.free] == [1, 2]
    for i in (1, 2):
        assert old.blocks[i].block_hash is None and old.blocks[i].ref_cnt == 1
        expected = None if legacy_target else bytes([i]) * 32 + bytes(4)
        assert new.blocks[i].block_hash == expected and new.blocks[i].ref_cnt == 0
    assert all(new.blocks[i].block_hash is None for i in (3, 4))


@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2)])
def test_lend_preserves_queued_prefill_admission(handoff_engine, tmp_path, tp, pp):
    import torch
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    source, target = _live_pair(tmp_path, minimum=256, tp=tp, pp=pp)
    source.geometry["blocks"] = 1025
    write_record(
        target.path / "ready.json",
        dict(geometry=target.geometry, minimum=256, supports_writable_prefixes=True),
    )
    old = source.pool = BlockPool(1025, True, 16)
    target.pool = BlockPool(1025, True, 16)
    # Both ADDs arrived before LEND, but no scheduler step has run yet.
    scheduler = object.__new__(handoff_engine.HandoffScheduler)
    scheduler.partition = source
    scheduler.running = []
    scheduler.waiting = ["first", "second"]
    scheduler.kv_holding_waiting = scheduler.async_kv_waiting = []
    scheduler._group_block_sizes = (16,)
    core = SimpleNamespace(
        scheduler=scheduler, batch_queue=None, collective_rpc=lambda *a, **kw: [0, 1]
    )
    target.accept(handoff_engine._kv_operation(core, "lend", target.path.name))

    # After one 512-token chunk, the second cold prompt still needs all
    # 3,840 tokens admitted even though prefill is chunked.
    args = dict(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    if handoff_engine._LAYER_CONFIGS:
        from vllm.v1.kv_cache_interface import KVCacheGroup

        layer = FullAttentionManager.layer_config(handoff_engine.AttentionSpec(**args))
        spec = KVCacheGroup.from_layers({"layer": layer})
    else:
        spec = handoff_engine.FullAttentionSpec(**args)
    manager = FullAttentionManager(spec, old, True, 0, 16)
    old.get_new_blocks(512 // 16)
    needed = manager.get_num_blocks_to_allocate(
        "second", 3840, [], 0, 0, 3840, apply_admission_cap=True
    )
    assert needed == 240
    assert old.get_num_free_blocks() >= needed
    assert target.pool.get_num_free_blocks() == 512


@pytest.mark.parametrize("remaining", [1, 2, 100])
def test_draining_writer_uses_idle_pages_before_cached_prefixes(
    handoff_engine, tmp_path, remaining
):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(tmp_path, minimum=2)
    write_record(
        target.path / "ready.json",
        dict(
            geometry=target.geometry,
            minimum=2,
            supports_writable_prefixes=True,
            supports_retired_prefixes=True,
        ),
    )
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    blocks = old.get_new_blocks(4)
    # The old FIFO interleaves uncached space with a complete prefix.
    old._insert_block_hash(KEY, blocks[1], num_tokens=16)
    old._insert_block_hash(b"y" * 32 + bytes(4), blocks[3], num_tokens=32)
    old.free_blocks(blocks)
    target.accept(source.lend(target.path.name, drain_blocks=remaining))
    assert old.get_num_free_blocks() == new.get_num_free_blocks() == 2
    count = min(2, remaining)
    writing = old.get_new_blocks(count)
    assert all(b.block_hash is None for b in writing)
    assert [b.block_id for b in writing] == [1, 3][:count]
    assert not {b.block_id for b in writing}.intersection(
        b.block_id for b in new.free_block_queue.get_all_free_blocks()
    )
    old.free_blocks(writing)
    source.publish_retired_prefixes()
    target.reclaim()
    assert new.get_cached_block(KEY[:32], [0]) is not None
    assert new.get_cached_block(b"y" * 32, [0]) is not None
    # The released decode workspace must be reused before either prefix.
    assert {b.block_id for b in new.get_new_blocks(2)} == {1, 3}


def test_accept_legacy_offer_without_writable_prefixes(tmp_path):
    source, target = _live_pair(tmp_path)
    index = target.path / "partition.json"
    write_record(
        index,
        dict(
            source=source.path.name,
            target=target.path.name,
            geometry=target.geometry,
            writable=[1],
            entries=[[3, KEY.hex(), 16]],
        ),
    )
    grant = dict(digest=hashlib.sha256(index.read_bytes()).hexdigest(), blocks=1)
    assert target.accept(grant) == 1
    assert target.pool.blocks[3].block_hash == KEY
    assert target.pool.blocks[3].ref_cnt == 1
    assert target.pool.free == [target.pool.blocks[1]]


@pytest.mark.parametrize("pp,index", [(2, 0), (3, 0), (3, 1)])
@pytest.mark.parametrize("failure", ["execute", "sample", "missing", None])
def test_donation_checks_pending_sync_pp_batch(
    handoff_engine, tmp_path, failure, pp, index
):
    from collections import deque

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.executor.multiproc_executor import FutureWrapper

    source, target = _live_pair(tmp_path, minimum=2, tp=1, pp=pp)
    write_record(
        target.path / "ready.json",
        dict(geometry=target.geometry, minimum=2, supports_writable_prefixes=True),
    )
    pool = source.pool = BlockPool(5, True, 16)
    blocks = pool.get_new_blocks(4)
    keys = [bytes([i]) * 32 for i in range(4)]
    for key, block in zip(keys, blocks):
        pool.cache_full_blocks(
            SimpleNamespace(block_hashes=[key]), [block], 0, 1, 16, 0
        )

    # Synchronous PP can leave pp - 1 batches pending. Aborting the requests
    # returns exactly 2 * minimum pages, with no read-only pins.
    replies = deque()

    def batch(error):
        def reply(stage, value):
            if stage == error:
                raise RuntimeError(f"{stage} failed")
            return value

        execute = FutureWrapper(replies, lambda: reply("execute", None))
        output = FutureWrapper(
            replies, lambda: reply("sample", None if error else object())
        )
        return output, object(), execute

    batches = [batch(failure if i == index else None) for i in range(pp - 1)]
    pool.free_blocks(blocks)
    core = SimpleNamespace(
        batch_queue=deque(batches),
        scheduler=SimpleNamespace(
            partition=source,
            handoff_plan=lambda: ((), 0),
            get_request_counts=lambda: (0, 0),
        ),
        model_executor=SimpleNamespace(is_failed=False, failure_callback=None),
        collective_rpc=lambda *a, **kw: FutureWrapper(
            replies, lambda: list(range(pp))
        ).result(),
    )
    grant = handoff_engine._kv_operation(core, "lend", target.path.name)
    assert not replies and list(core.batch_queue) == batches
    if failure:
        reason = (
            "Missing vLLM batch output" if failure == "missing" else f"{failure} failed"
        )
        assert reason in grant["fence_error"] and core.model_executor.is_failed
        assert source.peer is None and not (target.path / "partition.json").exists()
        assert pool.get_num_free_blocks() == 4
    else:
        assert target.accept(grant) == 2
        assert target.pool.blocks[1].block_hash == keys[0] + bytes(4)
        assert all(output.result() is not None for output, _, _ in batches)


def test_reject_writable_prefix_outside_grant(tmp_path):
    source, target = _live_pair(tmp_path, minimum=2)
    grant = source.lend(target.path.name)
    index = target.path / "partition.json"
    offer = json.loads(index.read_bytes())
    offer["writable_prefixes"] = [[3, KEY.hex(), 16]]
    write_record(index, offer)
    grant.update(digest=hashlib.sha256(index.read_bytes()).hexdigest(), blocks=1)
    with pytest.raises(ValueError):
        target.accept(grant)
    assert not target.active and len(idle_blocks(target.pool)) == 4


@pytest.mark.parametrize("rollback", [False, True])
def test_donated_prefix_follows_native_eviction(handoff_engine, tmp_path, rollback):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(tmp_path, minimum=2)
    write_record(
        target.path / "ready.json",
        dict(geometry=target.geometry, minimum=2, supports_writable_prefixes=True),
    )
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    # Reverse physical order. The only uncached block must be reused first.
    blocks = old.get_new_blocks(4)
    old._insert_block_hash(KEY, blocks[2], num_tokens=16)
    old._insert_block_hash(b"y" * 32 + bytes(4), blocks[1], num_tokens=32)
    old._insert_block_hash(b"z" * 32 + bytes(4), blocks[0], num_tokens=48)
    old.free_blocks(reversed(blocks))
    assert target.accept(source.lend(target.path.name)) == 1
    assert old.get_cached_block(KEY[:32], [0]) is None
    hit = new.get_cached_block(KEY[:32], [0])
    assert hit == [new.blocks[3]] and new.get_num_free_blocks() == 2
    assert new.get_new_blocks(1) == [new.blocks[4]]
    new.touch(hit)
    new.free_blocks(hit)
    assert new.get_new_blocks(1) == hit
    assert new.get_cached_block(KEY[:32], [0]) is None
    survivor = source if rollback else target
    survivor.reclaim(target.path.name if rollback else None)
    assert survivor.pool.get_cached_block(KEY[:32], [0]) is None
    assert survivor.pool.get_num_free_blocks() == (4 if rollback else 2)


@pytest.mark.parametrize(
    "case", ["idle", "rewrite", "missing", "corrupt", "stale", "rollback"]
)
def test_retirement_only_restores_untouched_prefixes(handoff_engine, tmp_path, case):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(tmp_path, minimum=2)
    write_record(
        target.path / "ready.json",
        dict(
            geometry=target.geometry,
            minimum=2,
            supports_writable_prefixes=True,
            supports_retired_prefixes=True,
        ),
    )
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    blocks = old.get_new_blocks(4)
    keys = [bytes([n]) * 32 for n in range(1, 5)]
    for key, block in zip(keys, blocks):
        old._insert_block_hash(key + bytes(4), block, num_tokens=16)
    old.free_blocks(blocks)
    grant = source.lend(target.path.name)
    if case == "stale":
        # An intact retirement record from another grant must be ignored.
        grant["return_key"] = "00" * 32
    assert target.accept(grant) == 2
    assert new.get_cached_block(keys[2], [0]) is None
    if case == "rewrite":
        # A scheduled but aborted batch may even put the same hash back.
        reused = old.get_new_blocks(1)
        assert reused == [blocks[2]]
        old._insert_block_hash(keys[2] + bytes(4), reused[0], num_tokens=16)
        old.free_blocks(reused)
    if case == "rollback":
        source.reclaim(target.path.name)
        source.publish_retired_prefixes()
        assert not (target.path / "retired").exists()
        assert old.get_num_free_blocks() == 4
        return
    if case != "missing":
        core = SimpleNamespace(scheduler=SimpleNamespace(partition=source))
        handoff_engine._kv_operation(core, "retire", None)
        assert old.get_num_free_blocks() == (1 if case == "rewrite" else 0)
    if case == "corrupt":
        path = target.path / "retired"
        path.write_bytes(path.read_bytes()[:-1])
    with writer_lease(tmp_path, read_slot(source.path), 3):
        with pytest.raises(BlockingIOError):
            target.reclaim()
        assert new.get_cached_block(keys[3], [0]) is None
    target.reclaim()
    assert new.get_num_free_blocks() == 4
    assert bool(new.get_cached_block(keys[2], [0])) == (case == "idle")
    assert bool(new.get_cached_block(keys[3], [0])) == (case in ("idle", "rewrite"))
    assert len(new.get_new_blocks(4)) == 4
    assert all(new.get_cached_block(k, [0]) is None for k in keys)


@pytest.mark.parametrize("donated", [False, True])
def test_retired_prefix_evicts_tail_before_head(handoff_engine, tmp_path, donated):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(tmp_path, minimum=2)
    write_record(
        target.path / "ready.json",
        dict(
            geometry=target.geometry,
            minimum=2,
            supports_retired_prefixes=True,
            supports_writable_prefixes=True,
        ),
    )
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    blocks = old.get_new_blocks(4)
    if donated:
        for key, block in zip((b"a", b"b"), blocks[:2]):
            old._insert_block_hash(key * 32 + bytes(4), block, num_tokens=16)
    head, tail = blocks[2:]
    keys = [b"h" * 32, b"t" * 32]
    old.cache_full_blocks(SimpleNamespace(block_hashes=keys), [head, tail], 0, 2, 16, 0)
    old.free_blocks(blocks)
    assert target.accept(source.lend(target.path.name)) == (2 if donated else 0)
    # The successor warms a disjoint prefix before the lender retires.
    warm = new.get_new_blocks(1)
    new._insert_block_hash(KEY, warm[0], num_tokens=16)
    new.free_blocks(warm)
    # A hit on the lender moves the head behind the tail before retirement.
    old.touch([head])
    old.free_blocks([head])
    source.publish_retired_prefixes()
    target.reclaim()
    assert new.get_cached_block(keys[1], [0]) == [new.blocks[tail.block_id]]
    # Use the uncached or untouched donated page first, then the returned
    # tail and head, preserving the newly warmed prefix until last.
    assert new.get_new_blocks(1) == [new.blocks[2]]
    assert new.get_new_blocks(1) == [new.blocks[tail.block_id]]
    assert new.get_cached_block(keys[1], [0]) is None
    assert new.get_cached_block(keys[0], [0]) == [new.blocks[head.block_id]]
    assert new.get_new_blocks(1) == [new.blocks[head.block_id]]
    assert new.get_cached_block(KEY[:32], [0]) == warm


@pytest.mark.skipif(sys.platform != "linux", reason="Linux flock leases")
@pytest.mark.parametrize("rollback", [True, False])
def test_live_reclaim_waits_for_every_peer_rank(tmp_path, rollback):
    source, target = _live_pair(tmp_path)
    target.accept(source.lend(target.path.name))
    survivor, retiring = (source, target) if rollback else (target, source)
    slot = read_slot(retiring.path)
    with writer_lease(tmp_path, slot, 3):
        with pytest.raises(BlockingIOError):
            survivor.reclaim()
        assert len(survivor.pool.free) == 2
        assert not (retiring.path / "revoked").exists()
    survivor.reclaim()
    assert len(survivor.pool.free) == 4
    assert (retiring.path / "revoked").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["load", "rollback", "retire"])
async def test_reclaim_retries_on_delayed_rank_exit(tmp_path, handoff_engine, stage):
    from ....core.model_generation import ModelGenerationMixin

    source, target = _live_pair(tmp_path)
    if stage != "load":
        target.accept(source.lend(target.path.name))
    survivor, retired = (target, source) if stage == "retire" else (source, target)
    failed = None if stage == "retire" else target.path.name
    core = SimpleNamespace(scheduler=SimpleNamespace(partition=survivor))
    attempts = []

    async def call(name, operation, payload):
        result = handoff_engine._kv_operation(core, operation, payload)
        attempts.append(result)
        return result

    model = SimpleNamespace(
        _kv_handoff=True,
        _kv_generation=survivor.path,
        _engine=SimpleNamespace(engine_core=SimpleNamespace(call_utility_async=call)),
    )
    actor = SimpleNamespace(_get_weight_cached_model=lambda: model)
    with writer_lease(tmp_path, read_slot(retired.path), 3):
        task = asyncio.create_task(
            ModelGenerationMixin.kv_overlap_operation(actor, "reclaim", failed)
        )
        await asyncio.sleep(0)
        assert attempts == [False]
        assert retired.path.exists() and not (retired.path / "revoked").exists()
        assert len(survivor.pool.free) == (4 if stage == "load" else 2)
    await asyncio.wait_for(task, 2)
    assert attempts == [False, retired.path.name]
    assert not retired.path.exists() and survivor.path.exists()
    assert len(survivor.pool.free) == 4


@pytest.mark.parametrize(
    "invalid", ["duplicate", "active", "shared", "source", "target", "geometry"]
)
def test_live_offer_validation_before_mutation(tmp_path, invalid):
    source, target = _live_pair(tmp_path)
    source.pool._insert_block_hash(KEY, source.pool.blocks[3], 16)
    grant = source.lend(target.path.name)
    index = target.path / "partition.json"
    offer = json.loads(index.read_bytes())
    if invalid == "duplicate":
        offer["writable"] *= 2
    elif invalid == "active":
        offer["writable"] = [0]
    elif invalid == "shared":
        offer["writable"] = [3]
    else:
        offer[invalid] = None
    write_record(index, offer)
    grant["digest"] = hashlib.sha256(index.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        target.accept(grant)
    assert not target.active and all(
        b.block_hash is None for b in idle_blocks(target.pool)
    )
    source.reclaim()
    assert [b.block_id for b in idle_blocks(source.pool) if b.block_hash == KEY] == [3]


@pytest.mark.parametrize("source_min,target_min", [(1, 3), (3, 1), (2, 3)])
def test_hybrid_admission_and_group_hashes(
    handoff_engine, tmp_path, source_min, target_min
):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(
        tmp_path, minimum=source_min, groups=[[16, None], [32, 512]]
    )
    target.minimum = target_min
    write_record(
        target.path / "ready.json",
        dict(
            geometry=target.geometry,
            minimum=target_min,
            supports_writable_prefixes=True,
            supports_retired_prefixes=True,
        ),
    )
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    blocks = old.get_new_blocks(4)
    # The same token digest must recover two distinct physical blocks.
    old._insert_block_hash(KEY, blocks[0], num_tokens=32)
    sliding_key = KEY[:32] + (1).to_bytes(4, "big")
    old._insert_block_hash(sliding_key, blocks[3], num_tokens=32)
    old.free_blocks(blocks)
    if source_min + target_min > 4:
        with pytest.raises(ValueError, match="Insufficient idle"):
            source.lend(target.path.name)
        assert old.get_num_free_blocks() == 4
        assert old.get_cached_block(KEY[:32], [0, 1]) == [blocks[0], blocks[3]]
        return
    target.accept(source.lend(target.path.name))
    assert old.get_num_free_blocks() == source_min
    assert new.get_num_free_blocks() == target_min
    source.publish_retired_prefixes()
    target.reclaim()
    assert new.get_cached_block(KEY[:32], [0, 1]) == [new.blocks[1], new.blocks[4]]
    assert new.get_num_free_blocks() == 4


@pytest.mark.parametrize("group,tokens", [(1, 16), (2, 32)])
def test_hybrid_rejects_partial_or_unknown_group(group, tokens):
    key = KEY[:32] + group.to_bytes(4, "big")
    with pytest.raises(ValueError, match="Invalid prefix"):
        decode_entries(Pool(), [[1, key.hex(), tokens]], (16, 32))


def test_sparse_handoff_keeps_replay_windows_and_rings_private(tmp_path):
    source, target = _live_pair(
        tmp_path, groups=[[32, 128], [64, None], [8, None]], private_groups=[0, 2]
    )
    pool = source.pool
    for group, length in enumerate([32, 64, 8]):
        key = KEY[:32] + group.to_bytes(4, "big")
        pool._insert_block_hash(key, pool.blocks[group + 1], length)
        if group in (0, 2):
            with pytest.raises(ValueError):
                decode_entries(
                    target.pool, [[group + 1, key.hex(), length]], target._block_sizes
                )
    ring = pool.blocks[3]
    pool.touch([ring])
    grant = source.lend(target.path.name, [ring])
    assert target.accept(grant) == 1
    assert target.pool.blocks[2].block_hash == pool.blocks[2].block_hash
    for i in (1, 3):
        assert target.pool.blocks[i].block_hash is None
    target.reclaim()


def test_gdn_handoff_excludes_partial_recurrent_state(handoff_engine, tmp_path):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(tmp_path, groups=[[16, None], [512, None]])
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    full, checkpoint, tail = old.get_new_blocks(3)
    group = (1).to_bytes(4, "big")
    old._insert_block_hash(KEY, full, num_tokens=512)
    old._insert_block_hash(KEY[:32] + group, checkpoint, num_tokens=512)
    old._insert_block_hash(b"t" * 32 + group, tail, num_tokens=528)
    old.free_blocks([full, checkpoint, tail])
    assert target.accept(source.lend(target.path.name)) == 2
    assert new.get_cached_block(KEY[:32], [0, 1]) == [
        new.blocks[full.block_id],
        new.blocks[checkpoint.block_id],
    ]
    assert new.get_cached_block(b"t" * 32, [1]) is None
    target.reclaim()
    assert new.get_cached_block(b"t" * 32, [1]) is None


def test_hybrid_active_prefix_skips_null_and_unconfirmed_blocks(handoff_engine):
    import torch

    def block(index, group, tokens):
        return SimpleNamespace(
            is_null=False,
            ref_cnt=1,
            block_id=index,
            block_hash=KEY[:32] + group.to_bytes(4, "big"),
            block_hash_num_tokens=tokens,
        )

    groups = (
        [block(i, 0, i * 16) for i in range(1, 6)],
        [SimpleNamespace(is_null=True), block(6, 1, 64), block(7, 1, 96)],
    )
    request = SimpleNamespace(
        request_id="a",
        num_prompt_tokens=64,
        max_tokens=33,
        num_computed_tokens=96,
        num_in_flight_tokens=17,
    )
    if handoff_engine._LAYER_CONFIGS:
        manager = handoff_engine.SlidingWindowManager
        cap = manager.max_admission_blocks(
            manager.config(sliding_window=32), 32, 32, 1024
        )
    else:
        sliding = handoff_engine.SlidingWindowSpec(
            block_size=32,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
            sliding_window=32,
        )
        cap = sliding.max_admission_blocks_per_request(
            max_in_flight_tokens=32, max_model_len=1024
        )
    scheduler = SimpleNamespace(
        running=[request],
        max_model_len=1024,
        _group_block_sizes=(16, 32),
        _group_capacities=(64, cap),
        kv_cache_manager=SimpleNamespace(
            get_blocks=lambda uid: SimpleNamespace(blocks=groups)
        ),
    )
    readers, drain = handoff_engine.HandoffScheduler.handoff_plan(scheduler)
    assert [b.block_id for b in readers] == [1, 2, 3, 4, 6]
    assert drain == 3
    # An extended decode recycles the sliding window. Pinned reader pages
    # remain unavailable, so the full residency cap can be needed again.
    request.max_tokens = 961
    _, drain = handoff_engine.HandoffScheduler.handoff_plan(scheduler)
    assert drain == 2 + (64 - 5) + cap


def test_lend_rejects_replacement_that_drops_xavier(tmp_path):
    source, target = _live_pair(tmp_path)
    # The source is using Xavier and the replacement has no connector.
    source.geometry["xavier"] = ["XavierConnector", "replica", 1, "lmcache"]
    with pytest.raises(ValueError, match="Incompatible live KV geometry"):
        source.lend(target.path.name)
    assert source.peer is None and len(source.pool.free) == 4


def test_live_lend_refuses_missing_capacity_or_rank(tmp_path):
    source, target = _live_pair(tmp_path, minimum=2)
    source.pool.touch([source.pool.blocks[4]])
    with pytest.raises(ValueError, match="Insufficient idle"):
        source.lend(target.path.name)
    source.pool.free_blocks([source.pool.blocks[4]])
    (target.path / "3.ready").unlink()
    with pytest.raises(FileNotFoundError):
        source.lend(target.path.name)
    assert source.peer is None and len(source.pool.free) == 4


@pytest.mark.parametrize("invalid", ["stale", "private", "count"])
def test_live_grant_identifies_exact_source_reservation(tmp_path, invalid):
    source, target = _live_pair(tmp_path)
    source.pool.touch([source.pool.blocks[4]])
    grant = source.lend(target.path.name)
    if invalid == "stale":
        source.reclaim()
    elif invalid == "count":
        grant["blocks"] += 1
    else:
        # An in-range block can still be in live use on the peer.
        path = target.path / "partition.json"
        manifest = json.loads(path.read_bytes())
        manifest["writable"] = [4]
        write_record(path, manifest)
    with pytest.raises(ValueError, match="Invalid live KV offer"):
        target.accept(grant)
    assert not target.active and len(target.pool.free) == 4


def test_overlap_only_shares_acknowledged_active_blocks(handoff_engine, tmp_path):
    from vllm.v1.core.block_pool import BlockPool

    source, target = _live_pair(tmp_path)
    old = source.pool = BlockPool(5, True, 16)
    new = target.pool = BlockPool(5, True, 16)
    first, tail = old.get_new_blocks(2)
    old._insert_block_hash(KEY, first, num_tokens=16)
    old._insert_block_hash(b"y" * 32 + bytes(4), tail, num_tokens=32)
    # Two requests share the first block. PP has scheduled the end of the
    # second block but not yet returned its output.
    old.touch([first])
    requests = [
        SimpleNamespace(
            request_id="a",
            num_computed_tokens=32,
            num_in_flight_tokens=1,
            num_prompt_tokens=32,
            max_tokens=50,
        ),
        SimpleNamespace(
            request_id="b",
            num_computed_tokens=16,
            num_in_flight_tokens=0,
            num_prompt_tokens=16,
            max_tokens=1,
        ),
    ]
    blocks = {"a": [first, tail], "b": [first]}
    scheduler = SimpleNamespace(
        running=requests,
        _group_block_sizes=(16,),
        _group_capacities=(4,),
        max_model_len=64,
        kv_cache_manager=SimpleNamespace(
            get_blocks=lambda uid: SimpleNamespace(blocks=(blocks[uid],))
        ),
    )
    readers, drain = handoff_engine.HandoffScheduler.handoff_plan(scheduler)
    assert drain == 3
    scheduler.running = []
    assert handoff_engine.HandoffScheduler.handoff_plan(scheduler)[1] == 1
    assert target.accept(source.lend(target.path.name, readers)) == 1
    assert first.ref_cnt == 3 and tail.ref_cnt == 1
    original = new.blocks[first.block_id]
    assert original.block_hash == KEY and not new.is_block_writable(original)
    assert new.blocks[tail.block_id].block_hash is None
    old.free_blocks([first, tail])
    old.free_blocks([first])
    assert first.ref_cnt == 1
    new_ids = {b.block_id for b in new.get_new_blocks(new.get_num_free_blocks())}
    old_ids = {b.block_id for b in old.get_new_blocks(old.get_num_free_blocks())}
    assert new_ids and old_ids and new_ids.isdisjoint(old_ids)
    assert first.block_id not in new_ids | old_ids and tail.block_id in old_ids
