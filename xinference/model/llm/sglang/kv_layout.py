# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Plan SRT's latent and compressed KV tensors without a second GPU allocation."""

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

from ..vllm.kv_handoff import write_record
from .kv_handoff import GENERATION
from .kv_rank import Rank, UnsupportedLayout

# SRT constructs nested pools before it knows the complete rank layout. Only
# ask it for shapes inside a supported factory. Request-local buffers, model
# weights and other threads always use the original allocator.
# None denotes a native build. False plans only the compressed subpools
# when SRT owns a private request window for bounded replay.
_planning: ContextVar[Optional[bool]] = ContextVar("sglang_kv_planning", default=None)


def _shapes(original, pool, *args, **kwargs):
    if not _planning.get():
        return original(pool, *args, **kwargs)
    device = pool.device
    try:
        pool.device = "meta"
        return original(pool, *args, **kwargs)
    finally:
        pool.device = device


def _state_shapes(original, pool, **kwargs):
    if _planning.get() and not pool.request_scoped:
        kwargs["device"] = "meta"
    return original(pool, **kwargs)


def _compressed(original, pool, *args, **kwargs):
    if _planning.get() is not False:
        return original(pool, *args, **kwargs)
    token = _planning.set(True)
    try:
        return original(pool, *args, **kwargs)
    finally:
        _planning.reset(token)


def _load_weights(original, loader, *args, **kwargs):
    """Rebuild rank-local attention views omitted by SRT's weight IPC."""
    model = original(loader, *args, **kwargs)
    if type(model).__name__ == "DeepseekV4ForCausalLM":
        # Do not repeat the in-place weight conversions on daemon memory.
        for i in range(model.model.start_layer, model.model.end_layer):
            layer = model.model.layers[i]
            if layer.self_attn.use_mega_attention:
                raise ValueError(
                    "SGLang Mega Attention requires private weight transforms"
                )
            layer.self_attn.refresh_attn_sink_cache()
            layer.refresh_mhc_norm_weight_cache()
    if type(model).__name__ in (
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "GlmMoeDsaForCausalLM",
    ):
        # SRT exports registered tensors only. Its MLA projection split is a
        # model-local step, independent of quantization in the weight daemon.
        # Never run it over existing views: bind_or_assign would write to them.
        layers = model.model
        missing = []
        for i in range(layers.start_layer, layers.end_layer):
            attn = layers.layers[i].self_attn
            if attn.w_kc is None and attn.w_vc is None:
                # IpcModelLoader replaces parameters, losing SRT's FP8 scale
                # metadata. Only dense FP32 block scales are unambiguous.
                projection = attn.kv_b_proj
                scale = getattr(projection, "weight_scale", None)
                if scale is None:
                    scale = getattr(projection, "weight_scale_inv", None)
                if scale is not None and not hasattr(scale, "format_ue8m0"):
                    import torch

                    if scale.dtype != torch.float32:
                        raise ValueError("Unsupported SGLang MLA projection scale")
                    scale.format_ue8m0 = False
                missing.append(f"model.layers.{i}.self_attn.kv_b_proj.weight")
            elif attn.w_kc is None or attn.w_vc is None:
                raise ValueError("Incomplete SGLang MLA projection")
        if missing:
            model.post_load_weights(weight_names=missing)
    return model


class Layout:
    """Map native tensor rows to the same logical pages in both writer slots."""

    def __init__(self, rank):
        self.rank = rank
        self.size = 0
        self.groups = []
        self.views = []
        self.states = []

    def add(self, name, tensors, rows_per_page, *, window=False):
        owner = self.rank.window if window else self.rank
        if rows_per_page <= 0 or owner is None:
            raise UnsupportedLayout(f"Invalid page geometry for {name}")
        shapes = []
        for index, tensor in enumerate(tensors):
            if not tensor.is_meta or tensor.ndim < 2 or not tensor.is_contiguous():
                raise UnsupportedLayout(f"Unexpected SGLang storage for {name}")
            shape = list(tensor.shape)
            shapes.append([shape, str(tensor.dtype)])
            # Some DSA layers reuse the previous layer's top-k index.
            if not shape[0]:
                self.views.append((tensors, index, 0))
                continue
            needed = (
                owner.first + owner.count + owner.slot * owner.guard
            ) * rows_per_page
            if shape[0] < needed:
                raise UnsupportedLayout(f"Short SGLang KV buffer for {name}")
            row_bytes = tensor[0].nbytes
            guard = owner.guard * rows_per_page * row_bytes
            self.size = (self.size + 255) // 256 * 256
            self.views.append((tensors, index, self.size + owner.slot * guard))
            self.size += tensor.nbytes + guard
        self.groups.append([name, rows_per_page, shapes])

    def bind(self, raw):
        if raw.numel() != self.size:
            raise ValueError("SGLang KV allocation size mismatch")
        for tensors, index, start in self.views:
            spec = tensors[index]
            tensors[index] = (
                raw[start : start + spec.nbytes].view(spec.dtype).view(spec.shape)
            )


def _mla(layout, pool):
    layout.add("mla", pool.kv_buffer, pool.page_size)
    metadata = dict(
        latent=pool.kv_lora_rank,
        rope=pool.qk_rope_head_dim,
        packed=pool.dsa_kv_cache_store_fp8,
    )
    if pool.use_dsa:
        if (
            pool.index_buf_size != pool.size
            or pool.index_page_size * pool.index_kpool != pool.page_size
        ):
            raise UnsupportedLayout("Unsupported sharded SGLang indexer")
        layout.add("index", pool.index_key_cache.buffer, 1)
        metadata.update(
            index=[pool.index_head_dim, pool.index_kpool, pool.index_kpool_compress]
        )
    return metadata


def _v41(layout, pool):
    rank = layout.rank
    if pool._unified_kv or pool.swa_req_ring_size is not None:
        raise UnsupportedLayout("Unsupported SGLang unified KV or draft SWA pool")
    if pool.needs_paged_swa_allocator:
        window = pool.swa_kv_pool
        if pool.swa_page_size != rank.page or rank.page % window.page_size:
            raise UnsupportedLayout("Incompatible SGLang SWA page size")
        rank.window = Rank(rank.path, pool.swa_size, rank.page, paged_swa=True)
        layout.add("swa", window.kv_buffer, rank.page // window.page_size, window=True)
    for kind, groups in (("kv", pool.kv_pools), ("index", pool.index_pools)):
        for ratio, group in sorted(groups.items()):
            if group is None:
                continue
            divisor = group.page_size * ratio
            if rank.page % divisor:
                raise UnsupportedLayout(
                    f"Unaligned SGLang {kind} compression ratio {ratio}"
                )
            if kind == "kv":
                tensors = group.kv_buffer
                encoding = group.kv_layout.name
            else:
                tensors = group.index_k_with_scale_buffer
                encoding = "fp4" if group.use_fp4_indexer else "fp8"
            layout.add(f"{kind}/{ratio}/{encoding}", tensors, rank.page // divisor)
    for name, states in (
        ("state", pool.compress_state_pools),
        ("index_state", pool.indexer_compress_state_pools),
    ):
        for layer, state in enumerate(states):
            if state is None or state.request_scoped:
                continue
            if state.swa_page_size != rank.page:
                raise UnsupportedLayout("Incompatible SGLang compressor page size")
            # The sentinel is outside all usable pages, including the peer's.
            if (
                state.kv_score_buffer.kv_score.shape[0]
                <= (pool.swa_size // rank.page + 1) * state.ring_size
            ):
                raise UnsupportedLayout("Missing SGLang compressor sentinel")
            holder = [state.kv_score_buffer.kv_score]
            layout.add(f"{name}/{layer}", holder, state.ring_size, window=True)
            layout.states.append((state, holder))
    return dict(
        ratios=list(pool.compression_ratios),
        sources=list(pool.kv_source_layers),
        window=pool.swa_size if rank.window else None,
        window_tokens=pool.sliding_window,
        encoding=pool.kv_layout.name,
    )


def _build(original, configurator, *args, **kwargs):
    path = Path(os.environ[GENERATION])
    try:
        return _build_shared(path, original, configurator, *args, **kwargs)
    except UnsupportedLayout:
        if (path / "source").exists():
            raise
        # Geometry checks precede publication of this rank's byte count.
        # Release waiting peers before rebuilding all pools natively.
        (path / "unsupported").touch()
    # Drop the plan and its private buffers before constructing a native pool.
    return original(configurator, *args, **kwargs)


def _build_shared(path, original, configurator, *args, **kwargs):
    import torch

    from .kv_rank import _map_pool, _rank

    v41 = "full_max_total_num_tokens" in kwargs
    if v41:
        from sglang.srt.runtime_context import get_exec

        replay = get_exec().features.enable_encoder_swa_bounded_replay
    else:
        replay = False
    token = _planning.set(not replay)
    try:
        pool = original(configurator, *args, **kwargs)
    finally:
        _planning.reset(token)
    stage, shard, rank = _rank()
    size = pool.full_size if v41 else pool.size
    state = Rank(path, size, pool.page_size)
    layout = Layout(state)
    metadata = _v41(layout, pool) if v41 else _mla(layout, pool)
    device = torch.cuda.current_device()
    manifest = dict(
        rank=[stage, shard, rank],
        layers=list(range(pool.start_layer, pool.start_layer + pool.layer_num)),
        shape=[size, pool.page_size],
        dtype=str(pool.dtype),
        device=str(torch.cuda.get_device_properties(device).uuid),
        groups=layout.groups,
        **metadata,
    )
    raw = _map_pool(state, rank, manifest, layout.size, device)
    if raw is None:
        raise UnsupportedLayout("Another SGLang rank needs native KV buffers")
    layout.bind(raw)
    for compressor, holder in layout.states:
        compressor.kv_score_buffer.kv_score = holder[0]
        compressor.kv_score_buffer[-1].clear()
    if not v41:
        pool.data_ptrs = torch.tensor(
            [buf.data_ptr() for buf in pool.kv_buffer],
            dtype=torch.uint64,
            device=pool.device,
        )
    pool._xinference_rank = state
    write_record(path / f"{os.getpid()}.startup", [0, layout.size])
    write_record(path / f"{rank}.ready", manifest)
    return pool


_CONFIG = "mem_cache.kv_cache_configurator.KVCacheConfigurator."
_V4 = "mem_cache.deepseek_v4_memory_pool."
HOOKS = {
    "weight_cache.ipc_loader.IpcModelLoader._load_zero_copy_mode": _load_weights,
    _CONFIG + "_build_mla_kv_pool": _build,
    _CONFIG + "_build_dsa_kv_pool": _build,
    _CONFIG + "_build_dsv4_kv_pool": _build,
    "mem_cache.memory_pool.MLATokenToKVPool._create_buffers": _shapes,
    "mem_cache.memory_pool.DSATokenToKVPool._create_index_key_cache": _shapes,
    _V4 + "DeepSeekV4SingleKVPool._create_buffers": _shapes,
    _V4 + "DeepSeekV4IndexerPool._create_buffer": _shapes,
    _V4 + "DeepSeekV4TokenToKVPool._init_compressed_pools": _compressed,
    "mem_cache.deepseek_v4_compress_state.CompressStatePool._alloc_kv_score_buffer": _state_shapes,
}
