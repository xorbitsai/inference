# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""TRT-LLM replica-only model layouts. Never used for cross-engine or P/D KV."""

from dataclasses import replace
from pathlib import Path

import torch

from ..xavier.contract import KVCacheContract
from ..xavier.pd_contract import build_text_contract

_ARCHITECTURES = {
    "glm4_moe": "Glm4MoeForCausalLM",
    "deepseek_v3": "DeepseekV3ForCausalLM",
    "deepseek_v32": "DeepseekV32ForCausalLM",
}
# Per token, V3 stores the BF16 latent and RoPE key. V3.2 also stores an
# FP8 index key with one FP32 scale per 128 values, in its own GPU region.
_KEY_BYTES = (512 + 64) * 2
_INDEX_BYTES = 128 + 4


def handoff_contract(
    path: Path, config: dict, context_length: int | None
) -> KVCacheContract:
    kind = config["model_type"]
    quant = config.get("quantization_config") or {}
    if (
        config.get("architectures") != [_ARCHITECTURES[kind]]
        or config.get("use_sliding_window")
        or config.get("vision_config")
        or config.get("quantization")
        or any(k != "full_attention" for k in (config.get("layer_types") or []))
        or not isinstance(quant, dict)
        or (
            quant
            and (
                kind == "glm4_moe"
                or quant.get("quant_method") != "fp8"
                or quant.get("kv_cache_quant_algo")
            )
        )
    ):
        raise ValueError("Unsupported TRT-LLM Xavier handoff checkpoint")
    dsa = kind == "deepseek_v32"
    if kind != "glm4_moe" and (
        config.get("kv_lora_rank") != 512
        or config.get("qk_rope_head_dim") != 64
        or bool(config.get("index_topk")) != dsa
        or (not dsa and config.get("index_head_dim"))
        or (dsa and config.get("index_head_dim") != 128)
    ):
        raise ValueError("Unsupported TRT-LLM MLA or indexer layout")
    contract = build_text_contract(
        path, config, context_length, "bfloat16", feature="TRT-LLM Xavier handoff"
    )
    if kind == "glm4_moe":
        return contract
    # The single-pool actor sizes its opaque slots in pairs of BF16 values.
    # Each TP rank holds the entire latent, independent of query head count.
    width = _KEY_BYTES + (_INDEX_BYTES if dsa else 0)
    return replace(contract, num_kv_heads=1, head_dim=width // 4)


class MLAPages:
    """One storage row per GPU slot, including every index key for that slot."""

    def __init__(self, layout, client, rank: int):
        if not 0 <= rank < client.parallel.size:
            raise ValueError("Invalid TRT-LLM MLA rank")
        pp = client.parallel.pp
        stage = rank // client.parallel.tp
        n, extra = divmod(client.global_contract.num_layers, pp)
        start = stage * n + min(stage, extra)
        layers = tuple(range(start, start + n + int(stage < extra)))
        block = client.contract.block_size
        if (
            layout.tokens_per_block != block
            or layout.dtype != torch.bfloat16
            or len(layout.groups) != 1
        ):
            raise ValueError("Expected a single BF16 TRT-LLM MLA layer group")
        group = layout.groups[0]
        widths = {"key": _KEY_BYTES}
        if client.config["mla_model"] == "deepseek_v32":
            widths["index_key"] = _INDEX_BYTES
        if (
            group.window_size is not None
            or tuple(sorted(group.layer_ids)) != layers
            or len(group.regions) != len(widths)
        ):
            raise ValueError(
                "Invalid TRT-LLM MLA pipeline partition or missing indexer"
            )
        self.rows: list[torch.Tensor] = []
        self.page_bytes = client.contract.layer_nbytes * client.contract.num_layers
        # The engine may list regions in either order. Store key before index.
        for role, width in widths.items():
            matches = [
                region
                for region in group.regions
                if tuple((b.layer_id, b.role, b.expansion) for b in region.buffers)
                == tuple((i, role, 1) for i in layers)
            ]
            if len(matches) != 1 or matches[0].size != len(layers) * block * width:
                raise ValueError(f"Unexpected TRT-LLM MLA region: {role}")
            region = matches[0]
            if region.num_slots <= 0 or region.stride < region.size:
                raise ValueError("Invalid TRT-LLM MLA slot geometry")
            row = region.as_tensor()
            if row.dtype != torch.uint8 or row.shape != (region.num_slots, region.size):
                raise ValueError("Unexpected TRT-LLM MLA slot view")
            if self.rows and (
                len(row) != len(self) or row.device != self.rows[0].device
            ):
                raise ValueError("TRT-LLM MLA and indexer slots differ")
            self.rows.append(row)
        self.device = self.rows[0].device
        self.is_cuda = self.rows[0].is_cuda

    def __len__(self) -> int:
        return len(self.rows[0])


def page_nbytes(pool) -> int:
    if isinstance(pool, MLAPages):
        return pool.page_bytes
    return pool[0].numel() * pool.element_size()


def read_page(pool, slot: int, *, pin: bool = False) -> torch.Tensor:
    page = torch.empty(page_nbytes(pool), dtype=torch.uint8, pin_memory=pin)
    if isinstance(pool, MLAPages):
        offset = 0
        for rows in pool.rows:
            end = offset + rows.size(1)
            page[offset:end].copy_(rows[slot], non_blocking=pin)
            offset = end
        page[offset:].zero_()
    else:
        page.copy_(pool[slot].view(torch.uint8).reshape(-1), non_blocking=pin)
    return page


def write_page(
    pool, slot: int, page: torch.Tensor, *, non_blocking: bool = False
) -> None:
    if isinstance(pool, MLAPages):
        data = page.view(torch.uint8).reshape(pool.page_bytes)
        offset = 0
        for rows in pool.rows:
            end = offset + rows.size(1)
            rows[slot].copy_(data[offset:end], non_blocking=non_blocking)
            offset = end
    else:
        pool[slot].copy_(
            page.view(pool.dtype).reshape(pool.shape[1:]), non_blocking=non_blocking
        )
