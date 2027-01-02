# SPDX-License-Identifier: Apache-2.0
# Adapted from Zyphra/ZONOS3-Small-Modal (main): sglang_omni/models/zonos3/nvfp4_moe_prefill.py;
# changes: replaced CUDA C++ extension (nvfp4_moe_prefill.cu) with CuTe DSL kernels in
# nvfp4_moe_prefill_cute.py, added optional out= buffer argument.
"""NVFP4 (W4A16) routed-expert prefill for Zonos3-Small on H100: a grouped GEMM that reads the decode kernel's blob.

nvfp4_moe_grouped_prefill computes the MoE layer for any number of tokens from the weights that
prepare_nvfp4_moe_weights (nvfp4_moe.py) repacked for the decode kernel, so the model holds one copy of the experts.
Four CuTe DSL launches (``nvfp4_moe_prefill_cute.py``): the routing in two (a stable sort of the (token, k) pairs by
expert, on the device, in chunks of 128 tokens), gate/up with SiLU-and-mul (wgmma with the decoded FP4 weights as the
register operand), and down (fp32 partial outputs along a cost line, then a fixed-order sum per token). No host syncs
and fixed-size scratch, so it is CUDA-graph capturable, and it is deterministic.
"""

from __future__ import annotations

import torch

from zonos3.kernels.nvfp4_moe import HIDDEN_SIZE, TOP_K
from zonos3.kernels.nvfp4_moe_prefill_cute import (
    PREFILL_MAX_TOKENS,
    act_elements,
    nvfp4_moe_prefill_forward_cute,
    partial_output_floats,
    precompile_prefill,
    routing_ints,
)

WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}


def nvfp4_moe_prefill_workspace(device: torch.device) -> dict[str, torch.Tensor]:
    """Per-device scratch shared by every layer, sized for PREFILL_MAX_TOKENS tokens. Allocated on first use, which
    must happen outside CUDA graph capture (call this at load time); also precompiles/loads the CuTe DSL kernels."""
    device = torch.device(device)
    if device not in WORKSPACES:
        assert not torch.cuda.is_current_stream_capturing(), "allocate the NVFP4 MoE prefill workspace before capture"
        precompile_prefill(PREFILL_MAX_TOKENS)
        ctas = torch.cuda.get_device_properties(device).multi_processor_count
        WORKSPACES[device] = {
            "x_permuted": torch.empty(PREFILL_MAX_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            "routing": torch.empty(routing_ints(PREFILL_MAX_TOKENS), dtype=torch.int32, device=device),
            "act": torch.empty(act_elements(PREFILL_MAX_TOKENS), dtype=torch.bfloat16, device=device),
            "partial_output": torch.empty(
                partial_output_floats(PREFILL_MAX_TOKENS, ctas), dtype=torch.float32, device=device
            ),
            "ctas": torch.tensor(ctas),
        }
    return WORKSPACES[device]


def nvfp4_moe_grouped_prefill(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prepared: dict[str, torch.Tensor],
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """x bf16 [T, 640], topk_ids int32 [T, 8], topk_weights float32 [T, 8] -> bf16 [T, 640], any T.

    prepared is the dict prepare_nvfp4_moe_weights returns (its blob and global scales are read). Graph capturable once
    nvfp4_moe_prefill_workspace has run for the device; T above PREFILL_MAX_TOKENS runs in several launches.
    """
    assert x.dtype == torch.bfloat16 and x.shape[1] == HIDDEN_SIZE and topk_ids.shape[1] == TOP_K
    workspace = nvfp4_moe_prefill_workspace(x.device)
    x = x.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    if x.data_ptr() % 16 != 0:
        x = x.clone()
    if topk_ids.data_ptr() % 16 != 0:
        topk_ids = topk_ids.clone()
    output = torch.empty_like(x) if out is None else out
    ctas = int(workspace["ctas"])
    for first in range(0, x.shape[0], PREFILL_MAX_TOKENS):
        last = min(x.shape[0], first + PREFILL_MAX_TOKENS)
        nvfp4_moe_prefill_forward_cute(
            x[first:last],
            topk_ids[first:last],
            topk_weights[first:last],
            prepared["blob"],
            prepared["gate_up_scale"],
            prepared["down_scale"],
            workspace["x_permuted"],
            workspace["routing"],
            workspace["act"],
            workspace["partial_output"],
            output[first:last],
            PREFILL_MAX_TOKENS,
            ctas,
        )
    return output
