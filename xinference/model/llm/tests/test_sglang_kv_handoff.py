# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""SGLang KV sharing contracts. No SGLang installation or GPU is required."""

import json
import os
import sys
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ....core import model_generation
from ....core.model_reload import normalize_reload_config
from ..sglang import kv_handoff, kv_layout, kv_rank, kv_window
from ..weight_cache import WeightCachedModel


def generation(root, slot):
    path = root / uuid.uuid4().hex
    path.mkdir()
    (path / "slot").write_text(str(slot))
    return path


def test_replacement_reuses_rank_budget(tmp_path, monkeypatch):
    source = generation(tmp_path, 0)
    target = generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    monkeypatch.setattr(kv_rank, "_rank", lambda: (1, 1, 3))
    profile = Mock(return_value=987654)
    for path in (source, target):
        monkeypatch.setenv(kv_handoff.GENERATION, str(path))
        assert kv_rank._budget(profile, None) == 987654
        assert (path / "3.budget").read_text() == "987654"
    profile.assert_called_once()


def test_startup_rejects_changed_pipeline_layout_and_restores_env(
    tmp_path, monkeypatch
):
    root = tmp_path / "sglang-kv"
    root.mkdir()
    source = generation(root, 0)
    monkeypatch.delenv(kv_handoff.GENERATION, raising=False)
    monkeypatch.setenv("SGLANG_PLUGINS", "other")
    model = SimpleNamespace(
        _weight_cache=SimpleNamespace(directory=tmp_path),
        _model_config=dict(tp_size=2, pp_size=2),
        _kv_source=source.name,
    )
    runtime = Mock()

    def launch():
        assert os.environ[kv_handoff.GENERATION] == str(model._kv_generation)
        assert kv_handoff.PLUGIN in os.environ["SGLANG_PLUGINS"]
        for rank in range(4):
            layout = dict(rank=[rank // 2, rank % 2, rank], layers=[rank // 2])
            kv_handoff.write_record(source / f"{rank}.ready", layout)
            if rank == 3:
                layout["layers"] = [0]
            kv_handoff.write_record(model._kv_generation / f"{rank}.ready", layout)
        return runtime

    with pytest.raises(ValueError, match="rank 3"):
        kv_handoff.start_runtime(model, launch)
    runtime.shutdown.assert_called_once()
    assert os.environ["SGLANG_PLUGINS"] == "other"
    assert kv_handoff.GENERATION not in os.environ


@pytest.mark.parametrize("replacement", [False, True])
def test_incomplete_rank_records_never_use_native_fallback(
    tmp_path, monkeypatch, replacement
):
    root = tmp_path / "sglang-kv"
    root.mkdir()
    model = SimpleNamespace(
        _model_config=dict(tp_size=2),
        _weight_cache=SimpleNamespace(directory=tmp_path),
        _kv_source=generation(root, 0).name if replacement else None,
    )
    monkeypatch.setattr(kv_handoff, "KVPool", Mock(return_value=Mock()))
    runtime = Mock()

    def launch():
        if not replacement:
            (model._kv_generation / "0.bytes").write_text("1024")
        return runtime

    with pytest.raises(FileNotFoundError):
        kv_handoff.start_runtime(model, launch)
    runtime.shutdown.assert_called_once()


def test_shutdown_waits_for_last_mapping(monkeypatch):
    monkeypatch.setattr(kv_handoff.time, "sleep", Mock())
    pool = SimpleNamespace(close=Mock(side_effect=[BlockingIOError(), None]))
    kv_handoff.close_pool(pool)
    assert pool.close.call_count == 2


@pytest.mark.parametrize("page", [1, 16, 64, 128, 256, 512])
@pytest.mark.parametrize("slot", [0, 1])
def test_partition_protects_peer_during_warmup_and_drain(tmp_path, page, slot):
    pytest.importorskip("torch")
    source = generation(tmp_path, slot)
    replacement = generation(tmp_path, 1 - slot)
    (replacement / "source").write_text(source.name)
    a, b = [kv_rank.Rank(directory, 8192, page) for directory in (source, replacement)]
    left, right = SimpleNamespace(device="cpu"), SimpleNamespace(device="cpu")
    a.reset(left)
    b.reset(right)

    def physical(rank, allocator):
        return set(i + rank.slot * rank.guard for i in allocator.free_pages.tolist())

    assert not physical(a, left) & physical(b, right)
    # SRT charges an extra page and requires strictly more tokens than
    # the prompt and completion need, even for the private warmup request.
    for allocator in (left, right):
        available = allocator.free_pages.numel() * page
        assert 8 + 8 + page < available  # Startup generation.
        assert 1 + 1 + page < available  # /health.
    b.staging = False
    b.reset(right)
    assert physical(a, left) == physical(b, right)
    assert max(physical(a, left)) == 8192 // page
    a.peer = replacement.name
    a.held = left.free_pages[:3]
    a.pins = [1, 2]
    left.free_page_ids = Mock()
    unpin = Mock()
    scheduler = SimpleNamespace(
        invariant_checker=SimpleNamespace(),
        tree_cache=SimpleNamespace(tree_core=SimpleNamespace(dec_full_pin=unpin)),
        token_to_kv_pool_allocator=left,
    )
    a.capacity(scheduler)
    assert scheduler.invariant_checker.max_total_num_tokens == (a.count - 3) * page
    with pytest.raises(RuntimeError, match="Cannot clear"):
        a.reset(left)
    with pytest.raises(ValueError, match="different generation"):
        a.reclaim(scheduler, source.name)
    assert a.reclaim(scheduler, replacement.name) == {"peer": replacement.name}
    assert a.reclaim(scheduler, None) == {}
    assert unpin.call_count == 2
    left.free_page_ids.assert_called_once()
    assert scheduler.invariant_checker.max_total_num_tokens == a.count * page


def test_shared_prefix_and_namespace():
    entries = [
        [-1, [0, 1], None, "A", [0]],
        [0, [2, 3], None, "A", [1]],
        [0, [2, 4], None, "A", [2]],
        [-1, [0, 1], None, "B", [3]],
    ]
    offer = dict(page=2, count=8, free=[4, 5], entries=entries)
    assert list(kv_rank.leaves(entries)) == [1, 2, 3]
    assert kv_rank.validate_offer(offer, 8, 2) == 4
    for bad in ([0], [8], [-1], [4, 4], []):
        with pytest.raises(ValueError):
            kv_rank.validate_offer(dict(offer, free=bad), 8, 2)
    for bad in (
        [2, [1, 2], None, "A", [2]],
        [0, [2, 3], None, "A", [2]],
        [0, [2, 4], None, "B", [2]],
        [0, [2], None, "A", [2]],
    ):
        with pytest.raises(ValueError):
            kv_rank.validate_offer(dict(offer, entries=entries[:2] + [bad]), 8, 2)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
def test_tp_pp_fences_all_writers_before_reclaim(tmp_path, monkeypatch):
    source = generation(tmp_path, 0)
    replacement = generation(tmp_path, 1)
    model = SimpleNamespace(_kv_generation=source, _device_count=4)
    send = Mock(return_value={})
    monkeypatch.setattr(kv_handoff, "_send", send)
    with kv_handoff.writer_lease(tmp_path, 1, 3):
        with pytest.raises(BlockingIOError):
            kv_handoff._reclaim(model, replacement.name)
    send.assert_not_called()
    send.side_effect = lambda *_: (replacement / "revoked").read_text()
    kv_handoff._reclaim(model, replacement.name)
    assert not replacement.exists()
    send.assert_called_once_with(model, "reclaim", replacement.name)


def test_rank_agreement_and_partial_rollback(tmp_path, monkeypatch):
    import requests

    path = generation(tmp_path, 0)
    model = SimpleNamespace(
        _kv_generation=path,
        _device_count=4,
        _engine=SimpleNamespace(url="http://localhost"),
        _model_config={},
    )

    def post(url, **kwargs):
        key = next(iter(kwargs["json"]["server_args"])).split("_")[-1]
        for rank in range(4):
            kv_handoff.write_record(
                path / f"{key}.{rank}.result", {"peer": "failed"} if rank else {}
            )
        return Mock()

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(RuntimeError, match="ranks disagree"):
        kv_handoff._send(model, "lend", "failed")
    assert kv_handoff._send(model, "reclaim", "failed") == {"peer": "failed"}
    assert list(path.iterdir()) == [path / "slot"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
def test_sglang_eligibility(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        kv_handoff,
        "entry_points",
        lambda **kw: [SimpleNamespace(name=kv_handoff.PLUGIN)],
    )
    config = {"tp_size": 2, "pp_size": 2, "enable_hierarchical_cache": True}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    assert kv_handoff.supported(str(tmp_path), config, "0.5.23")
    for dtype in ("auto", "bf16", "bfloat16"):
        assert kv_handoff.supported(
            str(tmp_path), dict(config, kv_cache_dtype=dtype), "0.5.23"
        )
    assert not kv_handoff.supported(str(tmp_path), config, "0.5.22")
    for unsupported in (
        dict(dp_size=2),
        dict(pp_size=3),
        dict(tp_size=1),
        dict(tp_size="2"),
        dict(page_size="64", max_total_tokens=8192),
        dict(page_size=0),
        dict(max_total_tokens="8192"),
        dict(max_total_tokens=512, page_size=64),
        dict(max_total_tokens=1024, page_size=256),
        dict(max_total_tokens=1536, page_size=256),
        dict(kv_cache_dtype="fp8_e4m3"),
        dict(kv_cache_dtype="float16"),
        dict(enable_lmcache=True),
        dict(disaggregation_mode="decode"),
        dict(disable_radix_cache=True),
        dict(speculative_algorithm="EAGLE"),
    ):
        assert not kv_handoff.supported(
            str(tmp_path), {**config, **unsupported}, "0.5.23"
        )
    assert kv_handoff.supported(str(tmp_path), {"pp_size": 2}, "0.5.23")
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "rust")
    assert not kv_handoff.supported(str(tmp_path), config, "0.5.23")
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND")
    for key in ("SGLANG_USE_HND_KVCACHE", "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING"):
        for value in ("1", "Y"):
            monkeypatch.setenv(key, value)
            assert not kv_handoff.supported(str(tmp_path), config, "0.5.23")
        monkeypatch.delenv(key)
    monkeypatch.setattr(torch.version, "hip", "rocm")
    assert not kv_handoff.supported(str(tmp_path), config, "0.5.23")
    monkeypatch.setattr(torch.version, "hip", None)
    for spec in (
        dict(layer_types=["sliding_attention"]),
        dict(vision_config={"width": 1}),
        dict(use_sliding_window=True),
        dict(quantization_config={"kv_cache_quant_algo": "FP8"}),
    ):
        (tmp_path / "config.json").write_text(
            json.dumps(dict(model_type="qwen3", **spec))
        )
        assert not kv_handoff.supported(str(tmp_path), config, "0.5.23")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
@pytest.mark.parametrize(
    "model_type,architecture,dtype",
    [
        ("deepseek_v2", "DeepseekV2ForCausalLM", "auto"),
        ("deepseek_v3", "DeepseekV3ForCausalLM", "bfloat16"),
        ("glm_moe_dsa", "GlmMoeDsaForCausalLM", "fp8_e4m3"),
        ("deepseek_v41", "DeepseekV41ForCausalLM", "fp8_e4m3"),
    ],
)
def test_stage_local_eligibility(
    tmp_path, monkeypatch, model_type, architecture, dtype
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        kv_handoff,
        "entry_points",
        lambda **kw: [SimpleNamespace(name=kv_handoff.PLUGIN)],
    )
    spec = dict(model_type=model_type, architectures=[architecture])
    if model_type == "glm_moe_dsa":
        spec.update(index_topk=2048, kv_lora_rank=512, index_head_dim=128)
    elif model_type == "deepseek_v41":
        spec["text_config"] = dict(
            compress_ratios=[2, 1],
            kv_source_layer_ids=[0, 1],
            index_source_layer_ids=[0, 1],
            index_topk=512,
            sliding_window=128,
        )
    (tmp_path / "config.json").write_text(json.dumps(spec))
    config = dict(tp_size=2, pp_size=2, kv_cache_dtype=dtype)
    if model_type == "deepseek_v41":
        assert not kv_handoff.supported(str(tmp_path), config, "0.5.23")
        config.update(tp_size=4, pp_size=1)
    assert kv_handoff.supported(str(tmp_path), config, "0.5.23")
    # SRT overrides page sizes for DSA and V4.1 even if omitted.
    minimum = {"deepseek_v41": 1792, "glm_moe_dsa": 832}.get(model_type, 769)
    for limit in (512, minimum - 1, minimum):
        assert kv_handoff.supported(
            str(tmp_path), dict(config, max_total_tokens=limit), "0.5.23"
        ) is (limit == minimum)
    for key, value in (
        ("pp_size", 3),
        ("kv_cache_dtype", "int4"),
        ("enable_hisparse", True),
        ("enable_kv_cache_sharding", True),
    ):
        assert not kv_handoff.supported(str(tmp_path), {**config, key: value}, "0.5.23")


@pytest.mark.parametrize(
    "model_format,quantization", [("fp8", "FP8"), ("pytorch", "none")]
)
def test_glm53_handoff_engine(monkeypatch, model_format, quantization):
    from packaging.version import Version

    from ..llm_family import match_llm
    from ..sglang import core

    family = match_llm("glm-5.3", model_format=model_format, quantization=quantization)
    assert family is not None
    monkeypatch.setattr(core, "_virtual_env_allows_missing_sglang", lambda: False)
    monkeypatch.setattr(core, "SGLANG_INSTALLED", True)
    for version in ("0.5.22", "0.5.23"):
        monkeypatch.setattr(core, "_get_sglang_version", lambda: Version(version))
        result = core.SGLANGChatModel.match_json(
            family, family.model_specs[0], quantization
        )
        assert (result is True) == (version == "0.5.23")


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("kind", ["mla", "dsa", "compressed"])
def test_stage_local_kv_views(tmp_path, slot, kind):
    torch = pytest.importorskip("torch")
    page = 256
    size = 16 * page

    def buffers(n, rows=1):
        return [
            torch.empty(
                ((size // page + 1) * rows, 8), device="meta", dtype=torch.uint8
            )
            for _ in range(n)
        ]

    def plan(path):
        layout = kv_layout.Layout(kv_rank.Rank(path, size, page))
        if kind == "compressed":
            encoding = SimpleNamespace(name="v41")
            main = SimpleNamespace(
                kv_buffer=buffers(1), page_size=128, kv_layout=encoding
            )
            index = SimpleNamespace(
                index_k_with_scale_buffer=buffers(1, 2),
                page_size=64,
                use_fp4_indexer=True,
            )
            window = SimpleNamespace(kv_buffer=buffers(2, 4), page_size=64)
            private = SimpleNamespace(request_scoped=True)
            pool = SimpleNamespace(
                _unified_kv=False,
                swa_req_ring_size=None,
                needs_paged_swa_allocator=True,
                swa_size=size,
                swa_page_size=page,
                swa_kv_pool=window,
                kv_pools={2: main},
                index_pools={2: index},
                compression_ratios=[2, 2],
                kv_source_layers=[0],
                sliding_window=128,
                kv_layout=encoding,
                compress_state_pools=[private, None],
                indexer_compress_state_pools=[],
            )
            kv_layout._v41(layout, pool)
            assert [g[0] for g in layout.groups] == ["swa", "kv/2/v41", "index/2/fp4"]
        else:
            pool = SimpleNamespace(
                kv_buffer=buffers(2, page),
                page_size=page,
                size=size,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                dsa_kv_cache_store_fp8=False,
                use_dsa=kind == "dsa",
                index_buf_size=size,
                index_page_size=page,
                index_kpool=1,
                index_kpool_compress=False,
                index_head_dim=128,
                index_key_cache=SimpleNamespace(buffer=buffers(1) + buffers(1, 0)),
            )
            kv_layout._mla(layout, pool)
            if pool.use_dsa:
                pool.index_buf_size //= 2
                with pytest.raises(ValueError, match="sharded"):
                    kv_layout._mla(kv_layout.Layout(layout.rank), pool)
        return layout

    source = plan(generation(tmp_path, slot))
    target = plan(generation(tmp_path, 1 - slot))
    assert source.groups == target.groups and source.size == target.size
    raw = torch.zeros(source.size, dtype=torch.uint8)
    for layout in (source, target):
        layout.bind(raw)

    def pages(layout):
        views = iter(layout.views)
        for name, rows, shapes in layout.groups:
            owner = layout.rank.window if name == "swa" else layout.rank
            for _ in shapes:
                tensors, index, _ = next(views)
                tensor = tensors[index]
                if tensor.numel():
                    data = tensor.reshape(-1, rows, 8)
                    yield data[: owner.guard], data[
                        owner.first : owner.first + owner.count
                    ]

    for i, (_, shared) in enumerate(pages(source), 1):
        shared.fill_(i)
    for i, (private, shared) in enumerate(pages(target), 1):
        private.fill_(255)
        assert (shared == i).all()
    for i, (_, shared) in enumerate(pages(source), 1):
        assert (shared == i).all()


@pytest.fixture
def pool_factory_torch(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(kv_rank, "_rank", lambda: (0, 0, 0))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(
            get_exec=lambda: SimpleNamespace(
                features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
            )
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="gpu")
    )
    return torch


@pytest.mark.parametrize("size,window", [(512, 0), (3072, 2304), (16384, 1536)])
def test_small_pool_falls_back_only_on_first_launch(
    tmp_path, monkeypatch, pool_factory_torch, size, window
):
    torch = pool_factory_torch
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    kwargs = (
        {"full_max_total_num_tokens": size}
        if window
        else {"max_total_num_tokens": size}
    )

    def build(_, **options):
        pool = SimpleNamespace(
            size=size,
            full_size=size,
            page_size=256 if window else 1,
            device="cpu",
            needs_paged_swa_allocator=True,
            swa_size=window,
            swa_page_size=256,
            swa_kv_pool=SimpleNamespace(page_size=256),
            _unified_kv=False,
            swa_req_ring_size=None,
        )

        def allocate(p):
            p.buffer = torch.empty((1, 8), device=p.device)

        # A native retry must also disable meta planning in nested pools.
        if window:
            kv_layout._compressed(lambda p: kv_layout._shapes(allocate, p), pool)
        else:
            kv_layout._shapes(allocate, pool)
        return pool

    monkeypatch.setenv(kv_handoff.GENERATION, str(source))
    pool = kv_layout._build(build, None, **kwargs)
    assert not pool.buffer.is_meta and not hasattr(pool, "_xinference_rank")
    assert (source / "unsupported").exists() and not (source / "0.bytes").exists()
    monkeypatch.setenv(kv_handoff.GENERATION, str(target))
    with pytest.raises(kv_rank.UnsupportedLayout, match="warmup"):
        kv_layout._build(build, None, **kwargs)
    assert not (target / "unsupported").exists()


@pytest.mark.parametrize("slot", [0, 1])
def test_paged_compressor_sentinel_and_peer_fallback(
    tmp_path, monkeypatch, pool_factory_torch, slot
):
    torch = pool_factory_torch
    source = generation(tmp_path, slot)
    monkeypatch.setenv(kv_handoff.GENERATION, str(source))

    class Scores:
        def __getitem__(self, i):
            return SimpleNamespace(clear=self.kv_score[i].zero_)

    def make_state():
        state = SimpleNamespace(
            request_scoped=False,
            swa_page_size=256,
            ring_size=2,
            kv_score_buffer=Scores(),
        )

        def allocate(s, device):
            s.kv_score_buffer.kv_score = torch.empty(
                (35, 8), device=device, dtype=torch.uint8
            )

        kv_layout._state_shapes(allocate, state, device="cpu")
        return state

    def build(_, *, full_max_total_num_tokens):
        return SimpleNamespace(
            full_size=full_max_total_num_tokens,
            page_size=256,
            start_layer=0,
            layer_num=2,
            dtype=torch.uint8,
            _unified_kv=False,
            swa_req_ring_size=None,
            needs_paged_swa_allocator=True,
            swa_size=4096,
            swa_page_size=256,
            swa_kv_pool=SimpleNamespace(page_size=256, kv_buffer=[]),
            kv_pools={},
            index_pools={},
            kv_layout=SimpleNamespace(name="v41"),
            compression_ratios=[4, 4],
            kv_source_layers=[],
            sliding_window=128,
            compress_state_pools=[make_state(), make_state()],
            indexer_compress_state_pools=[None, make_state()],
        )

    # A peer that rejected its geometry unblocks ranks waiting in _map_pool.
    (source / "unsupported").touch()
    native = kv_layout._build(build, None, full_max_total_num_tokens=4096)
    assert not native.compress_state_pools[0].kv_score_buffer.kv_score.is_meta
    assert not (source / "0.ready").exists()
    (source / "unsupported").unlink()
    # Each 256-byte aligned group holds 17 two-row pages, a sentinel
    # and four private pages for the second writer.
    guard = 4 * 2 * 8
    size = 35 * 8 + guard
    stride = (size + 255) // 256 * 256
    raw = torch.ones(2 * stride + size, dtype=torch.uint8)
    monkeypatch.setattr(kv_rank, "_map_pool", lambda *_: raw)
    pool = kv_layout._build(build, None, full_max_total_num_tokens=4096)
    manifest = json.loads((source / "0.ready").read_text())
    assert [g[0] for g in manifest["groups"]] == [
        "swa",
        "state/0",
        "state/1",
        "index_state/1",
    ]
    states = [*pool.compress_state_pools, pool.indexer_compress_state_pools[1]]
    for i, state in enumerate(states):
        values = state.kv_score_buffer.kv_score
        assert values.data_ptr() == raw.data_ptr() + i * stride + slot * guard
        assert values[:-1].all() and not values[-1].any()
    scores = pool.compress_state_pools[0].kv_score_buffer
    scores.kv_score = scores.kv_score[:-1]
    with pytest.raises(kv_rank.UnsupportedLayout, match="sentinel"):
        kv_layout._v41(kv_layout.Layout(pool._xinference_rank), pool)


def test_v41_replay_shares_only_compressed_pages(
    tmp_path, monkeypatch, pool_factory_torch
):
    torch = pool_factory_torch
    path = generation(tmp_path, 0)
    monkeypatch.setenv(kv_handoff.GENERATION, str(path))
    runtime = sys.modules["sglang.srt.runtime_context"]
    features = SimpleNamespace(enable_encoder_swa_bounded_replay=True)
    monkeypatch.setattr(runtime, "get_exec", lambda: SimpleNamespace(features=features))
    raw = torch.ones((17 + 3) * 8, dtype=torch.uint8)
    monkeypatch.setattr(kv_rank, "_map_pool", lambda *_: raw)

    def build(_, *, full_max_total_num_tokens):
        encoding = SimpleNamespace(name="v41")
        kv = SimpleNamespace(device="cpu", page_size=128, kv_layout=encoding)
        state = SimpleNamespace(request_scoped=True)

        def allocate(p):
            p.kv_buffer = [torch.empty((17, 8), device=p.device, dtype=torch.uint8)]

        kv_layout._compressed(lambda p: kv_layout._shapes(allocate, p), kv)
        state.buffer = kv_layout._state_shapes(
            lambda _, device: torch.zeros(8, device=device), state, device="cpu"
        )
        return SimpleNamespace(
            full_size=full_max_total_num_tokens,
            page_size=256,
            start_layer=0,
            layer_num=1,
            dtype=torch.uint8,
            _unified_kv=False,
            swa_req_ring_size=None,
            needs_paged_swa_allocator=False,
            swa_size=0,
            kv_pools={2: kv},
            index_pools={},
            kv_layout=encoding,
            compression_ratios=[2],
            kv_source_layers=[0],
            sliding_window=128,
            compress_state_pools=[state],
            indexer_compress_state_pools=[],
        )

    pool = kv_layout._build(build, None, full_max_total_num_tokens=4096)
    assert pool._xinference_rank.window is None
    assert pool.kv_pools[2].kv_buffer[0].data_ptr() == raw.data_ptr()
    assert not pool.compress_state_pools[0].buffer.is_meta
    assert json.loads((path / "0.ready").read_text())["window"] is None


def test_dsa_tp2_pp2_stage_manifest(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="gpu")
    )
    allocations = {}

    def map_pool(state, rank, manifest, size, device):
        if not state.staging:
            allocations[rank] = torch.zeros(size, dtype=torch.uint8)
        return allocations[rank]

    monkeypatch.setattr(kv_rank, "_map_pool", map_pool)

    def build(stage):
        # Same full KV shape on both stages. Only stage one reuses an index.
        def tensor(rows):
            return torch.empty((rows, 8), device="meta", dtype=torch.uint8)

        return SimpleNamespace(
            device="cpu",
            dtype=torch.bfloat16,
            start_layer=stage * 2,
            layer_num=2,
            size=4096,
            page_size=64,
            kv_buffer=[tensor(4160), tensor(4160)],
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            dsa_kv_cache_store_fp8=False,
            use_dsa=True,
            index_buf_size=4096,
            index_page_size=64,
            index_head_dim=128,
            index_kpool=1,
            index_kpool_compress=False,
            index_key_cache=SimpleNamespace(
                buffer=[tensor(65), tensor(0 if stage else 65)]
            ),
        )

    for path in (source, target):
        monkeypatch.setenv(kv_handoff.GENERATION, str(path))
        for rank in range(4):
            stage, shard = divmod(rank, 2)
            monkeypatch.setattr(
                kv_rank, "_rank", Mock(return_value=(stage, shard, rank))
            )
            pool = kv_layout._build(build, stage)
            assert pool.data_ptrs.tolist() == [buf.data_ptr() for buf in pool.kv_buffer]
            state = pool._xinference_rank
            index = pool.index_key_cache.buffer[0][state.first]
            if path == source:
                index.fill_(rank + 1)
            else:
                assert (index == rank + 1).all()
    assert allocations[0].numel() > allocations[2].numel()
    kv_handoff.validate_ranks(source, target, 2, 2)
    file = target / "3.ready"
    manifest = json.loads(file.read_text())
    manifest["groups"][1][2][1][0][0] = 65
    kv_handoff.write_record(file, manifest)
    with pytest.raises(ValueError, match="rank 3"):
        kv_handoff.validate_ranks(source, target, 2, 2)


def test_ipc_projection_rebuild_is_stage_local():
    torch = pytest.importorskip("torch")
    projection = SimpleNamespace(weight_scale_inv=torch.tensor([1.0]))
    attention = SimpleNamespace(w_kc=None, w_vc=None, kv_b_proj=projection)
    ready = SimpleNamespace(w_kc=object(), w_vc=object())
    model = type("GlmMoeDsaForCausalLM", (), {})()
    model.model = SimpleNamespace(
        start_layer=1,
        end_layer=3,
        layers=[
            None,
            SimpleNamespace(self_attn=attention),
            SimpleNamespace(self_attn=ready),
        ],
    )
    model.post_load_weights = Mock()
    load = Mock(return_value=model)
    assert kv_layout._load_weights(load, None) is model
    model.post_load_weights.assert_called_once_with(
        weight_names=["model.layers.1.self_attn.kv_b_proj.weight"]
    )
    assert not projection.weight_scale_inv.format_ue8m0
    projection.weight_scale = torch.tensor([1], dtype=torch.uint8)
    with pytest.raises(ValueError, match="projection scale"):
        kv_layout._load_weights(load, None)
    model.post_load_weights.assert_called_once()
    projection.weight_scale.format_ue8m0 = True
    kv_layout._load_weights(load, None)
    assert projection.weight_scale.format_ue8m0
    attention.w_kc = object()
    with pytest.raises(ValueError, match="Incomplete"):
        kv_layout._load_weights(load, None)


def test_v41_ipc_refreshes_only_private_weight_views():
    layer = Mock()
    layer.self_attn.use_mega_attention = False
    model = type("DeepseekV4ForCausalLM", (), {})()
    model.model = SimpleNamespace(start_layer=1, end_layer=2, layers=[None, layer])
    load = Mock(return_value=model)
    assert kv_layout._load_weights(load, None) is model
    layer.self_attn.refresh_attn_sink_cache.assert_called_once_with()
    layer.refresh_mhc_norm_weight_cache.assert_called_once_with()
    layer.self_attn.use_mega_attention = True
    with pytest.raises(ValueError, match="Mega Attention"):
        kv_layout._load_weights(load, None)


def test_window_agreement_rejects_tombstones_and_overlap(tmp_path):
    import hashlib

    window = SimpleNamespace(page=2, count=8)
    nodes = [SimpleNamespace(key=[1, 2]), SimpleNamespace(key=[3, 4])]
    offer = dict(
        entries=[[-1, [1, 2], None, "salt", [0]], [0, [3, 4], None, "salt", [1]]],
        page=2,
        free=[3],
    )

    def layout(pages):
        mapping = dict(count=8, free=[4], pages=pages)
        kv_window._validate(window, mapping, nodes)
        path = tmp_path / "offer"
        data = json.dumps(dict(offer, window=mapping)).encode()
        path.write_bytes(data)
        return kv_rank.offer_layout(path, hashlib.sha256(data).hexdigest())

    assert layout([[], [0]]) == layout([[], [3]])
    assert layout([[0], []]) != layout([[], [0]])
    shared = layout([[], [0]])
    offer["shared"] = 1
    assert layout([[], [0]]) != shared
    with pytest.raises(ValueError, match="Overlapping"):
        layout([[1], [1]])
    with pytest.raises(ValueError, match="Overlapping"):
        layout([[4], []])
    with pytest.raises(ValueError, match="Incomplete"):
        layout([[], [1, 3]])


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [None, 30])
async def test_sglang_health_waits_for_scheduler(monkeypatch, window):
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from ..sglang.core import SGLANGModel

    if window is None:
        monkeypatch.delenv("SGLANG_HEALTH_CHECK_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("SGLANG_HEALTH_CHECK_TIMEOUT", str(window))
    # Move only this test loop's clock forward while the HTTP client waits.
    loop = asyncio.get_running_loop()
    clock = loop.time
    elapsed = 0
    monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)

    async def health(request):
        nonlocal elapsed
        elapsed += window or 20
        await asyncio.sleep(0)
        return web.Response()

    app = web.Application()
    app.router.add_get("/health", health)
    async with TestServer(app) as server:
        model = object.__new__(SGLANGModel)
        model._engine = SimpleNamespace(url=str(server.make_url("")).rstrip("/"))
        model._model_config = {}
        await model.check_kv_health()


@pytest.mark.parametrize(
    "layout",
    [{}, {"ratios": [2, 1], "window": 4096}, {"ratios": [2, 1], "window": None}],
)
def test_sglang_shared_handoff_validates_reload_settings(tmp_path, monkeypatch, layout):
    from ..sglang.core import SGLANGModel

    model = object.__new__(SGLANGModel)
    model._init_weight_cache(dict(enable_weight_cache=True))
    model._kv_handoff = True
    model._weight_cache = SimpleNamespace(client_config=dict)
    model.model_path = "/model"
    model._sanitize_model_config = dict
    model._kv_pool = Mock()
    path = generation(tmp_path, 0)
    kv_handoff.write_record(
        path / "0.ready", dict(rank=[0, 0, 0], layers=[0], **layout)
    )
    kv_handoff._launch(model, Mock(), path, 0, None, 1, 1)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.server_args", SimpleNamespace(ServerArgs=dict)
    )
    patch = dict(
        max_running_requests=8,
        max_prefill_tokens=4096,
        chunked_prefill_size=1024,
        schedule_conservativeness=0.8,
    )
    if "ratios" in layout:
        for key in ("max_running_requests", "chunked_prefill_size"):
            with pytest.raises(ValueError, match="SGLang KV handoff"):
                model.validate_reload({key: patch.pop(key)})
    assert set(model.get_reload_config()["parameters"]) == set(patch)
    assert model.validate_reload(patch) == patch
    for setting in (
        dict(context_length=4096),
        dict(mem_fraction_static=0.8),
        dict(disable_cuda_graph=True),
        dict(cuda_graph_max_bs_decode=8),
        dict(cuda_graph_max_bs_prefill=4),
    ):
        with pytest.raises(
            ValueError, match="Unsupported execution setting for SGLang KV handoff"
        ):
            model.validate_reload(setting)


@pytest.mark.asyncio
async def test_sglang_preflight_requires_shared_runtime(monkeypatch):
    model = WeightCachedModel()
    model._weight_cache_engine = "sglang"
    model._enable_weight_cache = True
    model._reload_config = {}
    model._kv_handoff = True
    metadata = model.get_reload_config()
    assert set(metadata["parameters"]) == {
        "max_running_requests",
        "max_prefill_tokens",
        "chunked_prefill_size",
        "schedule_conservativeness",
    }
    protocol = model_generation.ModelGenerationMixin.sglang_kv_handoff_protocol
    metadata["kv_handoff_protocol"] = protocol
    assert normalize_reload_config(dict(metadata), worker_protocol=protocol)["enabled"]
    assert not normalize_reload_config(dict(metadata), worker_protocol=0)["enabled"]
    snapshot = dict(
        engine="sglang",
        kv_source="old",
        kv_handoff_protocol=protocol,
        python_executable=sys.executable,
        engine_version="0.5.23",
        torch_version="2.14",
        env={},
    )
    worker = SimpleNamespace(_model_uid_to_launch_args={"replica": {}})
    versions = dict(sglang="0.5.23", torch="2.14", kv_handoff_protocol=protocol)
    probe = AsyncMock(return_value=versions)
    monkeypatch.setattr(model_generation, "probe_environment", probe)

    async def prepare():
        return await model_generation._prepare_generation_environment(
            worker, "replica", snapshot, None
        )

    assert (await prepare())[2]
    for change in (
        dict(sglang="0.5.24"),
        dict(torch="2.13"),
        dict(kv_handoff_protocol=0),
    ):
        probe.return_value = {**versions, **change}
        with pytest.raises(ValueError, match="matching SGLang"):
            await prepare()


def test_lend_reserves_strict_prefill_budget_on_both_sides(tmp_path, rank_scheduler):
    scheduler, Key = rank_scheduler
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    page = 64
    # 128 usable pages fit both contexts but not SRT's admission overhead.
    rank = kv_rank.Rank(source, 8768, page)
    src = scheduler(rank, context=4096)
    allocator = src.token_to_kv_pool_allocator
    src.tree_cache.evictable_size = lambda: 0
    assert allocator.available_size() == 2 * 4096
    with pytest.raises(ValueError, match="Insufficient free"):
        rank.lend(src, target.name)
    assert rank.peer is rank.held is None
    assert allocator.available_size() == 2 * 4096

    # With two evictable pages, both schedulers can admit a 4000-token
    # prompt and its maximum completion, including SRT's page overhead.
    capacity = 8768 + 2 * page
    rank = kv_rank.Rank(source, capacity, page)
    src = scheduler(rank, context=4096)
    allocator = src.token_to_kv_pool_allocator
    before = sorted(allocator.free_pages.tolist())
    idle = allocator.alloc(2 * page)
    core = src.tree_cache.tree_core
    core._add_new_node(core.root_node, Key(range(2 * page)), idle)
    src.tree_cache.evictable_size = lambda: 2 * page

    def evict(params):
        assert params["num_tokens"] == 2 * page
        core.root_node.children.clear()
        core.nodes.clear()
        allocator.free_page_ids(idle[::page] // page)

    src.tree_cache.evict = evict
    assert rank.lend(src, target.name)["blocks"] == 0
    max_new = src.max_req_len - 4000 - 1
    assert max_new == 94
    assert (
        4000 + max_new + page < allocator.available_size() == rank.held.numel() * page
    )
    # The target fails before publication. Only capacity can be recovered.
    replacement = kv_rank.Rank(target, capacity, page)
    dst = scheduler(replacement, context=4096)
    dst.flush_cache.return_value = False
    with pytest.raises(RuntimeError, match="not idle"):
        replacement.accept(dst, source.name)
    assert rank.reclaim(src, target.name) == {"peer": target.name}
    assert sorted(allocator.free_pages.tolist()) == before
    assert not core.root_node.children and not rank.pins and rank.held is None


@pytest.mark.parametrize(
    "before,shared,recovered,free,reserve",
    [
        # The surviving root moves to index 0. The recovered child must
        # follow its own parent to index 1.
        (
            [(-1, [1]), (0, [2]), (-1, [0])],
            [(-1, [0])],
            [(-1, [1]), (1, [2])],
            [],
            [3, 4],
        ),
        # Truncating the middle edge must exclude its descendant.
        ([(-1, [0]), (0, [1, 2, 3]), (1, [4])], [(-1, [0])], [(0, [1, 2])], [], [3, 4]),
        # All roots evicted. Nothing remains for the sibling or next root.
        (
            [(-1, [0]), (0, [1]), (0, [2]), (-1, [3])],
            [],
            [(-1, [0]), (0, [1])],
            [],
            [2, 3],
        ),
        # Mild pressure leaves both a writable prefix and a free target page.
        ([(-1, [0]), (0, [1])], [(-1, [0])], [(0, [1])], [4], [2, 3]),
    ],
)
def test_recover_prefix_partitions(before, shared, recovered, free, reserve):
    def entries(edges):
        return [
            [parent, [t for p in pages for t in (2 * p, 2 * p + 1)], "a", "salt", pages]
            for parent, pages in edges
        ]

    # Four available pages after eviction, with two required by each engine.
    offered = entries(shared)
    pinned = [p for _, pages in shared for p in pages]
    count = len(pinned) + 4
    available = [p for p in range(count) if p not in pinned]
    original = available.copy()
    target, source = kv_rank.recover_prefixes(
        entries(before), offered, available, minimum=2, page=2
    )
    assert offered == entries(shared + recovered)
    assert (target, source) == (free, reserve)
    writable = [p for edge in offered[len(shared) :] for p in edge[4]]
    assert sorted(target + writable + source) == original
    offer = dict(entries=offered, shared=len(shared), free=target, count=count, page=2)
    assert kv_rank.validate_offer(offer, count, 2) == len(pinned) + len(writable)


@pytest.mark.parametrize("outcome", ["accept", "rollback", "reject"])
def test_pressure_preserves_writable_prefixes(tmp_path, rank_scheduler, outcome):
    scheduler, Key = rank_scheduler
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    (target / "writable_prefixes").touch()
    page = 64
    rank = kv_rank.Rank(source, 8960, page)
    replacement = kv_rank.Rank(target, 8960, page)
    src, dst = scheduler(rank, 4096), scheduler(replacement, 4096)
    allocator = src.token_to_kv_pool_allocator
    all_pages = set(allocator.free_pages.tolist())
    tree = src.tree_cache
    core = tree.tree_core
    root = core._add_new_node(core.root_node, Key(range(page)), allocator.alloc(page))
    tokens = allocator.alloc(80 * page)
    core._add_new_node(root, Key(range(page, 81 * page)), tokens)
    tree.evictable_size = lambda: len(tokens)

    def evict(params):
        root.children.clear()
        core.nodes.pop()
        allocator.free_page_ids(tokens[::page] // page)

    tree.evict = evict
    result = rank.lend(src, target.name)
    # One shared page and 65 evictable pages on the target. The source
    # keeps another 65 pages to admit a full context during the overlap.
    assert result["blocks"] == 66
    assert allocator.available_size() == 65 * page
    assert set(rank.held.tolist()).isdisjoint(allocator.free_pages.tolist())
    if outcome == "reject":
        dst.max_req_len = 64 * page + 1
        with pytest.raises(ValueError, match="Insufficient writable"):
            replacement.accept(dst, source.name)
        dst.flush_cache.assert_not_called()
        assert replacement.staging and replacement.peer is None
        rank.reclaim(src, target.name)
        assert set(allocator.free_pages.tolist()) == all_pages - {rank.first}
        return
    dst.tree_cache.protected_size = lambda: page
    dst.tree_cache.evictable_size = lambda: 65 * page
    assert replacement.accept(dst, source.name) == result
    shared, writable = dst.tree_cache.tree_core.nodes
    assert writable.parent is shared
    assert writable.key == list(range(page, 66 * page))
    assert replacement.pins == [shared.id]
    assert dst.token_to_kv_pool_allocator.available_size() == 0
    assert (
        writable.component(1).value.tolist()
        == (tokens[: 65 * page] + (replacement.first - rank.first) * page).tolist()
    )
    if outcome == "rollback":
        rank.reclaim(src, target.name)
        assert set(allocator.free_pages.tolist()) == all_pages - {rank.first}
    else:
        replacement.reclaim(dst, source.name)
        assert dst.token_to_kv_pool_allocator.available_size() == 65 * page
        assert not replacement.pins


@pytest.fixture
def rank_scheduler(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(kv_rank, "_rank", lambda: (0, 0, 0))

    class Key(list):
        is_bigram = False

        def __init__(self, ids, extra_key="adapter", cache_salt="A"):
            super().__init__(ids)
            self.extra_key = extra_key
            self.cache_salt = cache_salt

        def raw_token_ids(self):
            return self

    for module, fields in (
        ("base_prefix_cache", dict(EvictParams=dict)),
        ("radix_cache", dict(RadixKey=Key)),
        ("unified_cache.component_type", dict(ComponentType=SimpleNamespace(FULL=1))),
    ):
        monkeypatch.setitem(
            sys.modules, "sglang.srt.mem_cache." + module, SimpleNamespace(**fields)
        )

    def scheduler(rank, context=1024):
        page = rank.page
        pool = SimpleNamespace(_xinference_rank=rank)
        worker = SimpleNamespace(model_runner=SimpleNamespace(token_to_kv_pool=pool))
        info = (rank.count * page, context, 4, None, context - 1, context - 6)
        allocator = SimpleNamespace(device="cpu", free_group=None)
        rank.reset(allocator)

        def alloc(count):
            pages = allocator.free_pages[: count // page]
            allocator.free_pages = allocator.free_pages[count // page :]
            return (pages[:, None] * page + torch.arange(page)).flatten()

        def free(pages):
            allocator.free_pages = torch.cat((allocator.free_pages, pages))

        allocator.alloc = alloc
        allocator.free_page_ids = free
        allocator.available_size = lambda: page * len(allocator.free_pages)
        nodes = []

        def add(parent, key, value):
            node = SimpleNamespace(
                id=len(nodes),
                key=key,
                children={},
                parent=parent,
                component=lambda _: SimpleNamespace(value=value),
            )
            parent.children[node.id] = node
            nodes.append(node)
            return node

        core = SimpleNamespace(
            root_node=SimpleNamespace(children={}),
            _add_new_node=add,
            inc_full_pin=Mock(),
            dec_full_pin=Mock(),
            nodes=nodes,
        )
        return SimpleNamespace(
            max_req_len=kv_rank._worker_info(lambda _: info, worker)[4],
            invariant_checker=SimpleNamespace(),
            token_to_kv_pool_allocator=allocator,
            flush_cache=Mock(return_value=True),
            tree_cache=SimpleNamespace(
                tree_core=core, protected_size=lambda: sum(len(n.key) for n in nodes)
            ),
        )

    return scheduler, Key


@pytest.mark.parametrize("larger_chunk", [False, True])
def test_swa_handoff_admission_and_release(
    tmp_path, rank_scheduler, monkeypatch, larger_chunk
):
    torch = pytest.importorskip("torch")
    build, Key = rank_scheduler
    modules = "sglang.srt.mem_cache."
    monkeypatch.setattr(
        sys.modules[modules + "unified_cache.component_type"].ComponentType,
        "SWA",
        2,
        raising=False,
    )

    @dataclass(frozen=True, slots=True)
    class Observer:
        full_tokens_per_layer: int
        swa_tokens_per_layer: int
        max_total_num_tokens: int

    @dataclass(frozen=True, slots=True)
    class Inquirer:
        pool_stats_observer: Observer
        max_total_num_tokens: int

    class LockResult:
        def to_dec_params(self):
            return self.receipt

    class Windows:
        def __init__(self):
            self.locks = {}

        def acquire_component_lock(self, node, result):
            assert node.component(2).value is not None
            assert node.id not in self.locks
            self.locks[node.id] = result.receipt = object()
            return result

        def release_component_lock(self, node, receipt):
            expected = self.locks.pop(node.id)
            assert expected is receipt

    monkeypatch.setattr(
        sys.modules[modules + "base_prefix_cache"],
        "IncLockRefResult",
        LockResult,
        raising=False,
    )

    def estimate(length, output, *, allocation_limit, page_size, **kw):
        return min(length, allocation_limit) + page_size

    monkeypatch.setitem(
        sys.modules,
        modules + "prefill_budget",
        SimpleNamespace(estimate_swa_kv_tokens=estimate),
    )
    page = 256
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)

    def make(path):
        rank = kv_rank.Rank(path, 8192, page)
        rank.window = kv_rank.Rank(path, 4096, page, paged_swa=True)
        sched = build(rank)
        full = sched.token_to_kv_pool_allocator
        swa = build(rank.window).token_to_kv_pool_allocator
        mapping = torch.zeros(8192 + page, dtype=torch.long)
        sched.token_to_kv_pool_allocator = SimpleNamespace(
            _kvcache=SimpleNamespace(_xinference_rank=rank),
            full_attn_allocator=full,
            swa_attn_allocator=swa,
            free_group=None,
            translate_loc_from_full_to_swa=mapping.__getitem__,
            set_full_to_swa_mapping=mapping.__setitem__,
        )

        def clear(pool):
            pool.full_attn_allocator.free_pages = None
            pool.swa_attn_allocator.free_pages = None

        kv_rank._clear(clear, sched.token_to_kv_pool_allocator)
        assert full.available_size() == rank.tokens()
        assert swa.available_size() == rank.window.tokens()
        startup = rank.count * page
        sched.pool_stats_observer = Observer(8192, 4096, startup)
        sched.load_inquirer = Inquirer(sched.pool_stats_observer, startup)
        rank.capacity(sched)
        check_capacity(sched, rank)
        sched.chunked_prefill_size = 512
        tree = sched.tree_cache
        tree.sliding_window_size = 128
        core = tree.tree_core
        windows = Windows()
        core.components_by_type = {2: windows}
        add = core._add_new_node

        def add_node(parent, key, value):
            node = add(parent, key, value)
            node.component = {
                1: SimpleNamespace(value=value),
                2: SimpleNamespace(value=None),
            }.__getitem__
            return node

        def set_value(node_id, kind, value):
            core.nodes[node_id].component(kind).value = value

        core._add_new_node = add_node
        core.set_component_device_value = set_value
        tree.swa_protected_size = lambda: sum(
            core.nodes[i].component(2).value.numel() for i in windows.locks
        )
        return rank, sched, full, swa, windows

    def check_capacity(sched, rank):
        observer = sched.pool_stats_observer
        checker = sched.invariant_checker
        assert (
            checker.pool_stats_observer
            is sched.load_inquirer.pool_stats_observer
            is observer
        )
        assert (
            sched.full_tokens_per_layer
            == checker.full_tokens_per_layer
            == observer.full_tokens_per_layer
            == checker.max_total_num_tokens
            == observer.max_total_num_tokens
            == sched.load_inquirer.max_total_num_tokens
            == rank.tokens()
        )
        assert (
            sched.swa_tokens_per_layer
            == checker.swa_tokens_per_layer
            == observer.swa_tokens_per_layer
            == rank.window.tokens()
        )

    rank, src, full, swa, src_lock = make(source)
    replacement, dst, _, dst_swa, dst_lock = make(target)
    assert dst_swa.available_size() > 2 * page
    slots = full.alloc(page)
    window = swa.alloc(page)
    src.token_to_kv_pool_allocator.set_full_to_swa_mapping(slots, window)
    core = src.tree_cache.tree_core
    node = core._add_new_node(core.root_node, Key(range(page)), slots)
    core.set_component_device_value(node.id, 2, window)
    before = swa.available_size()
    # One more page in use forces prepare() to evict exactly one window.
    evictable = swa.alloc(page)
    src.tree_cache.swa_evictable_size = lambda: evictable.numel()

    def evict(params):
        assert params == {"swa_num_tokens": page}
        swa.free_page_ids(evictable[::page] // page)

    src.tree_cache.evict = evict
    result = rank.lend(src, target.name)
    check_capacity(src, rank)
    assert src.tree_cache.swa_protected_size() == page
    assert swa.available_size() == 4 * page
    if larger_chunk:
        dst.chunked_prefill_size = 768
        with pytest.raises(ValueError, match="Insufficient SGLang SWA"):
            replacement.accept(dst, source.name)
        rank.reclaim(src, target.name)
        assert swa.available_size() == before
        assert not src_lock.locks
        check_capacity(src, rank)
    else:
        assert replacement.accept(dst, source.name) == result
        slots = dst.tree_cache.tree_core.nodes[0].component(1).value
        assert (
            dst.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
                slots
            ).tolist()
            == (window - page * rank.window.guard).tolist()
        )
        check_capacity(dst, replacement)
        assert dst.tree_cache.swa_protected_size() == page
        assert dst.invariant_checker.swa_tokens_per_layer == 5 * page
        replacement.reclaim(dst, source.name)
        assert dst_swa.available_size() == before
        assert dst.pool_stats_observer.swa_tokens_per_layer == before + page
        assert not dst_lock.locks
        check_capacity(dst, replacement)


def test_snapshot_skips_host_only_hicache_subtree(tmp_path, rank_scheduler):
    scheduler, Key = rank_scheduler
    rank = kv_rank.Rank(generation(tmp_path, 0), 8192, 2)
    src = scheduler(rank)
    core = src.tree_cache.tree_core
    pages = src.token_to_kv_pool_allocator.alloc(2)
    prefix = core._add_new_node(core.root_node, Key([1, 2]), pages)
    host = core._add_new_node(prefix, Key([3, 4]), None)
    core._add_new_node(host, Key([5, 6]), None)
    assert rank.snapshot(core) == [[-1, [1, 2], "adapter", "A", [0]]]
    assert rank.pins == [prefix.id]
    core.inc_full_pin.assert_called_once_with(prefix.id)


def test_branching_tree_round_trip(tmp_path, rank_scheduler):
    import torch

    scheduler, Key = rank_scheduler
    source = generation(tmp_path, 0)
    target = generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    a, b = [kv_rank.Rank(path, 65536, 2) for path in (source, target)]
    src, dst = scheduler(a), scheduler(b)
    tree = src.tree_cache.tree_core
    alloc = src.token_to_kv_pool_allocator.alloc
    prefix = tree._add_new_node(tree.root_node, Key(range(32768)), alloc(32768))
    for i in range(1024):
        tree._add_new_node(prefix, Key([i, i]), alloc(2))
    tree._add_new_node(tree.root_node, Key([0, 1], cache_salt="B"), alloc(2))
    summary = a.lend(src, target.name)
    manifest = target / "0.offer"
    data = manifest.read_bytes()
    busy = scheduler(kv_rank.Rank(target, 65536, 2))
    busy.tree_cache.tree_core.root_node.children[1] = object()
    with pytest.raises(RuntimeError, match="not empty"):
        kv_rank.Rank(target, 65536, 2).accept(busy, source.name)
    manifest.write_bytes(data)
    assert b.accept(dst, source.name) == summary
    imported = dst.tree_cache.tree_core
    assert len(a.pins) == len(b.pins) == 1025
    assert len(imported.nodes) == len(tree.nodes) == 1026
    assert sum(len(n.key) for n in imported.nodes) == 32768 + 2050
    assert {n.key.cache_salt for n in imported.root_node.children.values()} == {
        "A",
        "B",
    }
    assert all(n.key.extra_key == "adapter" for n in imported.nodes)
    parent = next(n for n in imported.nodes if n.children)
    assert len(parent.children) == 1024
    assert torch.equal(
        parent.component(1).value + b.guard * 2, prefix.component(1).value
    )
    assert torch.equal(dst.token_to_kv_pool_allocator.free_pages + b.guard, a.held)
    assert torch.equal(b.held + b.guard, src.token_to_kv_pool_allocator.free_pages)

    prefix.key.is_bigram = True
    with pytest.raises(ValueError, match="incomplete"):
        a.snapshot(tree)
    prefix.key.is_bigram = False
    prefix.component(1).value[1] += 1
    with pytest.raises(ValueError, match="Noncontiguous"):
        a.snapshot(tree)
    prefix.key.pop()
    with pytest.raises(ValueError, match="incomplete"):
        a.snapshot(tree)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["pages", "swap", "salt", "capacity"])
async def test_pp_pairs_rank_manifests(tmp_path, monkeypatch, rank_scheduler, change):
    import requests

    scheduler, Key = rank_scheduler
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)

    def model(path):
        return SimpleNamespace(
            _kv_generation=path,
            _device_count=4,
            _model_config=dict(pp_size=2),
            _engine=SimpleNamespace(url=path.name),
        )

    def post(url, **kwargs):
        path = source if url.startswith(source.name) else target
        key = next(iter(kwargs["json"]["server_args"])).split("_")[-1]
        op, peer = json.loads((path / key).read_text())
        for i in range(4):
            monkeypatch.setattr(kv_rank, "_rank", lambda i=i: (i // 2, i % 2, i))
            rank = kv_rank.Rank(path, 8192, 2)
            engine = scheduler(rank)
            if op == "lend":
                pool = engine.token_to_kv_pool_allocator
                pool.free_pages = pool.free_pages.roll(i)
                core = engine.tree_cache.tree_core
                salt = "B" if i == 3 and change == "salt" else "A"
                # Same logical prefix, different physical pages and edge splits.
                parent = core.root_node
                for ids in [[1, 2], [3, 4]] if i >= 2 else [[1, 2, 3, 4]]:
                    parent = core._add_new_node(
                        parent, Key(ids, cache_salt=salt), pool.alloc(len(ids))
                    )
                if i == 3 and change == "capacity":
                    pool.alloc(4)
            result = getattr(rank, op)(engine, peer)
            kv_handoff.write_record(path / f"{key}.{i}.result", result)
        return Mock()

    monkeypatch.setattr(requests, "post", post)
    if change in ("salt", "capacity"):
        with pytest.raises(RuntimeError, match="prefixes or capacity"):
            await kv_handoff.operate(model(source), "lend", target.name)
        return
    offer = await kv_handoff.operate(model(source), "lend", target.name)
    assert len(set(offer["digest"])) == 4
    if change == "swap":
        first, last = target / "0.offer", target / "3.offer"
        data = first.read_bytes()
        first.write_bytes(last.read_bytes())
        last.write_bytes(data)
        with pytest.raises(RuntimeError, match="manifest mismatch"):
            await kv_handoff.operate(model(target), "accept", offer)
    else:
        assert await kv_handoff.operate(model(target), "accept", offer) == 2


@pytest.mark.parametrize("failure", ["alloc", "snapshot", "pins", "accept"])
def test_reclaim_after_partial_handoff(tmp_path, monkeypatch, rank_scheduler, failure):
    scheduler, Key = rank_scheduler
    source, target = generation(tmp_path, 0), generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    rank = kv_rank.Rank(source, 8192, 2)
    src = scheduler(rank)
    pool = src.token_to_kv_pool_allocator
    core = src.tree_cache.tree_core
    core._add_new_node(core.root_node, Key([1, 2]), pool.alloc(2))
    before = sorted(pool.free_pages.tolist())
    with monkeypatch.context() as patch:
        if failure == "alloc":
            patch.setattr(pool, "alloc", lambda _: None)
        elif failure == "snapshot":
            patch.setattr(rank, "snapshot", Mock(side_effect=RuntimeError("snapshot")))
        elif failure == "pins":
            patch.setattr(src.tree_cache, "protected_size", lambda: 0)
        with pytest.raises(RuntimeError, match="reserve|snapshot|pin all|ownership"):
            rank.lend(src, target.name)
            if failure == "accept":
                replacement = kv_rank.Rank(target, 8192, 2)
                dst = scheduler(replacement)
                dst.tree_cache.protected_size = lambda: 0
                replacement.accept(dst, source.name)
    assert rank.reclaim(src, target.name) == {"peer": target.name}
    assert not rank.reclaim(src, target.name)
    assert sorted(pool.free_pages.tolist()) == before
    assert not rank.pins and rank.held is None
    assert core.inc_full_pin.call_count == core.dec_full_pin.call_count
    summary = rank.lend(src, target.name)
    retry = kv_rank.Rank(target, 8192, 2)
    assert retry.accept(scheduler(retry), source.name) == summary


def test_worker_info_reports_usable_capacity(tmp_path):
    state = kv_rank.Rank(generation(tmp_path, 0), 8192, 64)
    pool = SimpleNamespace(_xinference_rank=state)
    worker = SimpleNamespace(model_runner=SimpleNamespace(token_to_kv_pool=pool))
    info = (8192, 128, 4, None, 8191, 8186, 7, "cuda", None, 8, 8192, 8192)
    result = kv_rank._worker_info(lambda _: info, worker)
    usable = state.count * state.page
    assert (result[0], result[4], result[5]) == (usable, usable - 1, usable - 6)
    assert result[6:] == info[6:]


def test_pp_waits_for_late_scheduler(tmp_path, monkeypatch):
    import requests

    path = generation(tmp_path, 0)
    model = SimpleNamespace(
        _kv_generation=path,
        _device_count=2,
        _engine=SimpleNamespace(url="http://localhost"),
        _model_config=dict(pp_size=2, watchdog_timeout=60),
    )
    now = 0

    def post(url, **kwargs):
        nonlocal now
        assert kwargs["timeout"] == 60
        key = next(iter(kwargs["json"]["server_args"])).split("_")[-1]
        kv_handoff.write_record(path / f"{key}.0.result", {})
        now = 50

        def relay(_):
            nonlocal now
            now += 20
            if now >= 90:
                assert (path / key).is_file()
                kv_handoff.write_record(path / f"{key}.1.result", {})

        monkeypatch.setattr(kv_handoff.time, "sleep", relay)
        return Mock()

    monkeypatch.setattr(kv_handoff.time, "monotonic", lambda: now)
    monkeypatch.setattr(requests, "post", post)
    assert kv_handoff._send(model, "accept", "peer") == {}
    assert list(path.iterdir()) == [path / "slot"]


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
async def test_idle_reclaim_retries_orphan_cleanup(tmp_path, monkeypatch):
    current = generation(tmp_path, 0)
    orphan = generation(tmp_path, 1)
    (orphan / "revoked").touch()
    unrelated = tmp_path / "other"
    unrelated.mkdir()
    link = tmp_path / uuid.uuid4().hex
    link.symlink_to(unrelated)
    model = SimpleNamespace(_kv_generation=current, _device_count=2)
    send = Mock(side_effect=[RuntimeError("not ready"), {}])
    monkeypatch.setattr(kv_handoff, "_send", send)
    with pytest.raises(RuntimeError, match="not ready"):
        await kv_handoff.operate(model, "reclaim", None)
    assert orphan.exists()
    await kv_handoff.operate(model, "reclaim", None)
    assert not orphan.exists()
    assert current.exists() and link.is_symlink() and not list(unrelated.iterdir())
    await kv_handoff.operate(model, "reclaim", None)
    assert send.call_count == 2


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA IPC")
async def test_rollback_retries_and_idle_preflight(tmp_path, monkeypatch):
    source = generation(tmp_path, 0)
    model = SimpleNamespace(_kv_generation=source, _device_count=2)
    send = Mock(return_value={})
    monkeypatch.setattr(kv_handoff, "_send", send)
    await kv_handoff.operate(model, "reclaim", None)
    send.assert_not_called()
    peer = generation(tmp_path, 1)
    with pytest.raises(ValueError, match="Unknown"):
        await kv_handoff.operate(model, "wrong", None)
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        await kv_handoff.operate(model, "accept", dict(source=peer.name, digest="bad"))
    lock = kv_handoff.writer_lease(tmp_path, 1, 1)
    retry = AsyncMock(side_effect=lambda _: lock.close())
    monkeypatch.setattr(kv_handoff.asyncio, "sleep", retry)
    await kv_handoff.operate(model, "reclaim", peer.name)
    retry.assert_awaited_once()
    assert not peer.exists() and source.exists()
    monkeypatch.setattr(
        kv_handoff, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 31]))
    )
    with kv_handoff.writer_lease(tmp_path, 1, 1):
        with pytest.raises(TimeoutError, match="writer lease"):
            await kv_handoff.operate(model, "reclaim", None)


@pytest.mark.parametrize("failure", ["context", "launch", "provision"])
def test_first_load_retry_reuses_daemon(tmp_path, monkeypatch, failure):
    from ..sglang.core import SGLANGModel

    model = object.__new__(SGLANGModel)
    model._model_config = dict(tp_size=1, _xavier_cache_config={})
    model._weight_cache = SimpleNamespace(directory=tmp_path)
    model._kv_handoff = True
    pool, runtime = Mock(), Mock()
    root = tmp_path / "sglang-kv"
    error = RuntimeError("CUDA busy or unavailable")

    def init(directory, size):
        directory.mkdir()
        if failure == "context":
            raise error
        return pool

    def launch():
        if failure == "launch":
            raise error
        kv_handoff.write_record(
            model._kv_generation / "0.ready", dict(rank=[0, 0, 0], layers=[0])
        )
        return runtime

    def load():
        assert model._model_config.pop("_xavier_cache_config") == {}
        model._engine = kv_handoff.start_runtime(model, launch)

    monkeypatch.setattr(kv_handoff, "KVPool", init)
    monkeypatch.setattr(model, "_load_runtime", load)
    if failure == "provision":
        pool.provision.side_effect = error
    with pytest.raises(RuntimeError, match="busy or unavailable"):
        model.load()
    if failure == "provision":
        runtime.shutdown.assert_called_once()
    assert not root.exists() and kv_handoff.GENERATION not in os.environ
    pool.provision.side_effect = None
    failure = None
    model.load()
    assert model._engine is runtime and model._kv_generation.parent == root


@pytest.mark.parametrize("failure", ["close", "reset", "target"])
def test_failed_cleanup_stops_busy_launch_retry(tmp_path, monkeypatch, failure):
    from ..sglang.core import SGLANGModel

    model = object.__new__(SGLANGModel)
    model._model_config = dict(tp_size=1)
    model._weight_cache = SimpleNamespace(directory=tmp_path)
    root = tmp_path / "sglang-kv"
    root.mkdir()
    pool = Mock()
    monkeypatch.setattr(kv_handoff, "KVPool", Mock(return_value=pool))
    if failure == "target":
        model._kv_source = generation(root, 0).name
        model._kv_target = uuid.uuid4().hex
        target = root / model._kv_target
        monkeypatch.setattr(kv_handoff, "writer_lease", Mock(side_effect=TimeoutError))
    elif failure == "reset":
        monkeypatch.setattr(
            kv_handoff, "reset_retired_pool", Mock(side_effect=BlockingIOError)
        )
    else:
        pool.close.side_effect = TimeoutError

    launch = Mock(side_effect=RuntimeError("CUDA busy or unavailable"))
    monkeypatch.setattr(
        model, "_load_runtime", lambda: kv_handoff.start_runtime(model, launch)
    )
    with pytest.raises(RuntimeError, match="cleanup failed") as error:
        model.load()
    # ModelActor retries only when this string occurs in the top-level error.
    assert "busy or unavailable" not in str(error.value)
    assert model._kv_generation is model._kv_target is None
    if failure == "target":
        assert (target / "revoked").exists()
    elif failure == "close":
        assert model._kv_pool is pool  # stop() still owns the allocation
    else:
        assert model._kv_pool is None


def test_native_buffers_only_on_first_launch(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source = generation(tmp_path, 0)
    target = generation(tmp_path, 1)
    (target / "source").write_text(source.name)
    monkeypatch.setattr(kv_rank, "_rank", lambda: (0, 0, 0))
    pool = SimpleNamespace(
        size=8192,
        page_size=1,
        kv_cache_layout="nhd",
        head_dim=4,
        v_head_dim=4,
        store_dtype=torch.uint8,
    )
    native = Mock()
    monkeypatch.setenv(kv_handoff.GENERATION, str(source))
    kv_rank._buffers(native, pool)
    assert (source / "unsupported").exists()
    monkeypatch.setenv(kv_handoff.GENERATION, str(target))
    with pytest.raises(ValueError, match="dense FP16"):
        kv_rank._buffers(native, pool)
    native.assert_called_once_with(pool)


def test_daemon_stops_on_pool_close_timeout(monkeypatch):
    from ..sglang.core import SGLANGModel

    pool = SimpleNamespace(close=Mock(side_effect=BlockingIOError))
    cache = Mock()
    model = SimpleNamespace(_stop_engine=Mock(), _kv_pool=pool, _weight_cache=cache)
    monkeypatch.setattr(kv_handoff.time, "monotonic", Mock(side_effect=[0, 31]))
    with pytest.raises(TimeoutError, match="hold KV mappings"):
        SGLANGModel.stop(model)
    cache.stop.assert_called_once()
    assert model._kv_pool is pool


@pytest.mark.parametrize(
    "limit,page,eligible",
    [(512, None, False), (640, None, False), (832, None, True), (800, 4, True)],
)
@pytest.mark.parametrize("scale_in", [False, True])
def test_xavier_retention_probe_matches_load(
    tmp_path, monkeypatch, limit, page, eligible, scale_in
):
    from .. import weight_cache
    from ..sglang.core import SGLANGModel
    from ..sglang.xavier.config import configure_xavier

    torch = pytest.importorskip("torch")
    for module in (kv_handoff, weight_cache):
        monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(weight_cache, "package_version", lambda _: "0.5.23")
    monkeypatch.setattr(
        kv_handoff,
        "entry_points",
        lambda **kw: [SimpleNamespace(name=kv_handoff.PLUGIN)],
    )
    spec = dict(
        model_type="qwen2", num_hidden_layers=2, num_attention_heads=4, hidden_size=16
    )
    (tmp_path / "config.json").write_text(json.dumps(spec))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    model = object.__new__(SGLANGModel)
    model.model_path = str(tmp_path)
    model._n_worker = 1
    config = model._model_config = dict(max_total_tokens=limit)
    if not scale_in:
        config["_xavier_cache_config"] = {}
    if page is not None:
        config["page_size"] = page
    model._init_weight_cache(config)
    if scale_in:
        model.set_xavier_config(
            dict(
                native_scale_in=True,
                cpu_prefix_cache={"uid": "cache", "address": "a", "replicas": 2},
                scale_in_path=str(tmp_path / "command"),
            )
        )
    model._resolve_weight_cache()
    probed = model._enable_weight_cache
    assert config.get("page_size") == page
    cache = config.pop("_xavier_cache_config")
    cache["sglang_version"] = "0.5.23"
    configure_xavier(model.model_path, config, cache)
    model._resolve_weight_cache()
    assert config["page_size"] == (page or 64)
    assert model._enable_weight_cache is probed is eligible
    assert getattr(model, "_kv_handoff", False) is eligible
    if not eligible:
        assert not model.get_reload_config()["enabled"]
        model._weight_cache_option = True
        with pytest.raises(ValueError, match="SGLang Xavier.*shared GPU KV pool"):
            model._resolve_weight_cache()


def test_pp_retention_probe_before_load_and_tp_default(monkeypatch):
    from .. import weight_cache
    from ..sglang.core import SGLANGModel

    model = object.__new__(SGLANGModel)
    model._n_worker = 1
    model.model_family = SimpleNamespace(has_architecture=lambda *args: False)
    model.model_spec = SimpleNamespace(model_format="pytorch")
    model.model_path = "/model"
    model._model_config = dict(pp_size=2, _xavier_cache_config={})
    model._init_weight_cache(model._model_config)
    monkeypatch.setattr(model, "_get_cuda_count", lambda: 4)
    monkeypatch.setattr(weight_cache, "package_version", lambda _: "0.5.23")
    monkeypatch.setattr(model, "_weight_cache_unavailable_reason", lambda: None)
    monkeypatch.setattr(kv_handoff, "supported", lambda *args: True)
    model._resolve_weight_cache()
    assert model._kv_handoff and model._enable_weight_cache
    assert model._sanitize_model_config(dict(pp_size=2))["tp_size"] == 2
    with pytest.raises(ValueError, match="pp_size must divide"):
        model._sanitize_model_config(dict(pp_size=3))
    for config in ({"_nixl_config": {}}, {"_xavier_cache_config": {"role": "decode"}}):
        model._reload_config = config
        assert not model._supports_kv_handoff("0.5.23")
    model._reload_config = {}
    model._n_worker = 2
    assert not model._supports_kv_handoff("0.5.23")
    model._n_worker = 1
    monkeypatch.setattr(kv_handoff, "supported", lambda *args: False)
    model._resolve_weight_cache()
    assert not hasattr(model, "_kv_handoff")


@pytest.mark.parametrize(
    "case", ["disabled", "unavailable", "weights_only", "shared", "incompatible_target"]
)
def test_load_selects_sglang_runtime(monkeypatch, case):
    from .. import weight_cache
    from ..sglang import core, runtime

    family = SimpleNamespace(
        model_name="qwen3",
        model_ability=["chat", "hybrid"],
        has_architecture=lambda *args: False,
        model_specs=[SimpleNamespace(model_format="pytorch", quantization="none")],
        reasoning_start_tag=None,
        reasoning_end_tag=None,
        tool_parser=None,
        stop=None,
    )
    config = {"enable_weight_cache": False} if case == "disabled" else {}
    model = core.SGLANGModel("qwen3", family, "/model", config)
    monkeypatch.setitem(
        sys.modules, "sglang", SimpleNamespace(__version__="0.5.23", Runtime=Mock())
    )
    monkeypatch.setattr(core, "get_next_port", lambda: 30000)
    monkeypatch.setattr(core.multiprocessing, "set_start_method", Mock())
    monkeypatch.setattr(runtime, "prepare_jit_cache", Mock())
    monkeypatch.setattr(model, "_get_cuda_count", lambda: 1)
    monkeypatch.setattr(weight_cache, "package_version", lambda _: "0.5.23")
    reason = "no CUDA" if case == "unavailable" else None
    monkeypatch.setattr(model, "_weight_cache_unavailable_reason", lambda: reason)
    supported = Mock(return_value=case not in ("weights_only", "incompatible_target"))
    monkeypatch.setattr(kv_handoff, "supported", supported)
    shared, native = Mock(), Mock()
    monkeypatch.setattr(kv_handoff, "start_runtime", shared)
    monkeypatch.setattr(runtime, "create_runtime", native)
    model._borrow_weights = Mock(return_value=SimpleNamespace(client_config=dict))
    if case == "incompatible_target":
        model._kv_source = uuid.uuid4().hex
        model._kv_handoff = True
        with pytest.raises(ValueError, match="serving SGLang KV pool"):
            model.load()
        model._borrow_weights.assert_not_called()
        native.assert_not_called()
        shared.assert_not_called()
        return
    model.load()
    assert model._borrow_weights.called == (case in ("weights_only", "shared"))
    if case == "disabled":
        supported.assert_not_called()
    if case == "shared":
        assert model._engine is shared.return_value
        native.assert_not_called()
    else:
        assert model._engine is native.return_value
        assert not hasattr(model, "_kv_handoff")
        shared.assert_not_called()


@pytest.mark.parametrize("unsupported", [True, False])
def test_initial_native_layout_preserves_runtime(tmp_path, monkeypatch, unsupported):
    pool, runtime = Mock(), Mock()

    def init(root, ranks):
        root.mkdir()
        return pool

    monkeypatch.setattr(kv_handoff, "KVPool", init)
    model = WeightCachedModel()
    model._weight_cache_engine = "sglang"
    model._model_config = dict(tp_size=1, pp_size=2)
    model._init_weight_cache(dict(enable_weight_cache=True, **model._model_config))
    model._weight_cache = SimpleNamespace(directory=tmp_path, client_config=lambda: {})
    model._kv_handoff = True
    model.model_path = "/model"
    model._sanitize_model_config = dict
    monkeypatch.setitem(
        sys.modules, "sglang.srt.server_args", SimpleNamespace(ServerArgs=dict)
    )

    def launch():
        if unsupported:
            (model._kv_generation / "unsupported").touch()
        return runtime

    assert kv_handoff.start_runtime(model, launch) is runtime
    metadata = normalize_reload_config(model.get_reload_config())
    assert metadata["enabled"] and "kv_cache_handoff" not in metadata
    assert "context_length" in metadata["parameters"]
    assert model.validate_reload({"context_length": 4096})["context_length"] == 4096
    assert model._kv_generation is model._kv_pool is None
    assert not (tmp_path / "sglang-kv").exists()
    pool.close.assert_called_once()
    runtime.shutdown.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_target_preserves_launch_error_and_fences_writers(
    tmp_path, monkeypatch, timeout
):
    root = tmp_path / "sglang-kv"
    root.mkdir()
    source = generation(root, 0)
    model = SimpleNamespace(
        _model_config=dict(tp_size=1, pp_size=2),
        _weight_cache=SimpleNamespace(directory=tmp_path),
        _kv_source=source.name,
        _kv_target=uuid.uuid4().hex,
    )
    target = root / model._kv_target
    lease = Mock(
        side_effect=(
            [BlockingIOError(), BlockingIOError()]
            if timeout
            else [BlockingIOError(), nullcontext(), nullcontext()]
        )
    )
    monkeypatch.setattr(kv_handoff, "writer_lease", lease)
    monkeypatch.setattr(
        kv_handoff,
        "time",
        SimpleNamespace(monotonic=Mock(side_effect=[0, 1, 31]), sleep=Mock()),
    )
    with pytest.raises(ValueError, match="rank layout"):
        kv_handoff.start_runtime(model, Mock(side_effect=ValueError("rank layout")))
    assert source.exists() and model._kv_generation is None
    assert (target / "revoked").exists() is timeout
    assert target.exists() is timeout
    assert lease.call_count == (2 if timeout else 3)


def test_native_hooks_and_expired_reply(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(SetInternalStateReqOutput=SimpleNamespace),
    )
    monkeypatch.setattr(kv_rank, "_rank", lambda: (0, 0, 0))
    pool = SimpleNamespace()
    allocator = SimpleNamespace(_kvcache=pool)
    scheduler = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    key = uuid.uuid4().hex
    req = SimpleNamespace(server_args={f"{kv_handoff.PLUGIN}_{key}": 1})
    original = Mock(return_value=allocator)
    assert kv_rank._allocator(original, None) is allocator
    kv_rank._init(original, scheduler)
    original.assert_called_with(scheduler)
    assert kv_rank._flush(original, scheduler) is allocator
    assert kv_rank._dispatch(original, scheduler, req) is allocator

    command = tmp_path / key
    kv_handoff.write_record(command, ["reclaim", None])
    state = pool._xinference_rank = Mock(path=tmp_path)
    state.reclaim.side_effect = lambda *_: command.unlink() or {}
    assert kv_rank._dispatch(original, scheduler, req).updated
    assert not list(tmp_path.iterdir())
    assert not kv_rank._dispatch(original, scheduler, req).updated
    state.reclaim.assert_called_once_with(scheduler, None)


@pytest.mark.asyncio
async def test_sglang_probe_requires_plugin_entrypoint(tmp_path, monkeypatch):
    # Probe a minimal target without relying on installed engine packages.
    monkeypatch.chdir(tmp_path)
    core = tmp_path / "xinference/core"
    core.mkdir(parents=True)
    (core.parent / "__init__.py").touch()
    (core / "__init__.py").touch()
    (core / "model_generation.py").write_text(
        "class ModelGenerationMixin:\n"
        "    sglang_kv_handoff_protocol = 1\n"
        "    def model_generation_protocol(self): return 1\n"
    )
    for name in ("xinference", "xoscar", "torch", "sglang"):
        info = tmp_path / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    entry = tmp_path / "xinference-1.0.dist-info/entry_points.txt"
    for expected in (0, 1):
        if expected:
            entry.write_text(
                "[sglang.srt.plugins]\nxinference_kv_handoff = package:register\n"
            )
        versions = await model_generation.probe_environment(
            sys.executable, "sglang", env
        )
        assert versions["kv_handoff_protocol"] == expected
