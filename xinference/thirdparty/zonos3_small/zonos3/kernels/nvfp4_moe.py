# SPDX-License-Identifier: Apache-2.0
# Adapted from Zyphra/ZONOS3-Small-Modal (main): sglang_omni/models/zonos3/nvfp4_moe.py;
# changes: replaced CUDA C++ extension (nvfp4_moe.cu) with CuTe DSL kernels in nvfp4_moe_cute.py,
# inlined prefetch schedule constants, added interleaved_up_gate option and out= buffer argument.
"""Fused NVFP4 (W4A16) routed-expert decode kernel for Zonos3-Small on H100 (CuTe DSL).

One persistent CuTe DSL kernel launch (``nvfp4_moe_cute.py``) computes a whole MoE layer for up to 64 tokens:
  out[t] = sum_k topk_weights[t, k] * W2[e] @ (silu(W13[e][:2560] @ x[t]) * (W13[e][2560:] @ x[t])),  e = topk_ids[t, k]
with the weights held in NVFP4 (e2m1 codes, one e4m3 scale per 16 inputs, one fp32 scale per expert matrix).

Decode launches of the token counts in SMALL_BATCH_TOKENS use a second specialization for at most 8 tokens whose
shared memory holds a 6-stage gate/up ring instead of 4; its outputs are bitwise equal to the default build's.

prepare_nvfp4_moe_weights repacks the checkpoint tensors once at load time into the order the kernel streams them;
the repacked layout holds exactly the same bytes per weight as the checkpoint (half a byte per code plus one byte
per 16 codes, plus the two fp32 scales per expert).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from .nvfp4_moe_cute import (
    ACCUMULATOR_ELEMENTS,
    HISTORY_EXPERTS,
    LAYER_RECORD_WORDS,
    MAX_SEGMENTS,
    NEXT_WEIGHT_WORDS,
    ONE_BARRIER_MAX_TOKENS,
    THREADS,
    _DecodeSmemLayout,
    _dummies,
    dequantize_experts_cute,
    nvfp4_moe_decode_cute,
)

HIDDEN_SIZE = 640
INTERMEDIATE_SIZE = 2560
NUM_EXPERTS = 256
TOP_K = 8
GROUP_SIZE = 16
UNITS_PER_EXPERT = INTERMEDIATE_SIZE // 16
TILE_BYTES = 5760
TILE_CODE_BYTES = 5120
UNIT_BYTES = 3 * TILE_BYTES
MAX_TOKENS = 64
MAX_SEGMENTS_PER_CTA = MAX_SEGMENTS
SEGMENT_TOKENS = 16
TEAMS = 2
MAX_VIRTUAL_EXPERTS = NUM_EXPERTS + MAX_TOKENS * TOP_K // (SEGMENT_TOKENS + 1) + 1
WEIGHT_EXPONENT_SHIFT = 8
SCALE_EXPONENT_OFFSET = 10
MIN_CTAS = 106
PREFILL_EXPERT_GROUP = 32
NEXT_WEIGHT_ROWS_PER_CTA = 24
PREFETCH_EXPERTS = {tokens: (8 if tokens == 8 else 16) for tokens in range(8, 17)}
SMALL_BATCH_MAX_TOKENS = 8
SMALL_BATCH_TOKENS = frozenset({4, 5, 6, 7, 8})
# Prefetch schedule thresholds (matches decode_gemv.py in ZONOS3-Small-Modal).
TILE_ROWS = 16
DYNAMIC_TILES_PER_MULTIPROCESSOR = 2


def code_source_bit(register: int, target_bit: int) -> int:
    """Bit of the packed 32-bit code word that the kernel's unpack_codes moves to bit target_bit of register
    a{register} (a bf16x2: sign at 15 / 31, exponent low bits at 8:7 / 24:23, mantissa top bit at 6 / 22)."""
    if register == 0:
        return target_bit
    elif register == 1:
        return (target_bit + 4) % 32
    elif register == 2:
        return (target_bit + 10) % 32
    elif target_bit in (6, 22):
        return (target_bit + 14) % 32
    else:
        return (target_bit + 6) % 32


CODE_BIT_TARGET = {3: 15, 2: 8, 1: 7, 0: 6}
CODE_SOURCE_BIT = {
    (register, half, code_bit): code_source_bit(register, CODE_BIT_TARGET[code_bit] + 16 * half)
    for register in range(4)
    for half in range(2)
    for code_bit in range(4)
}
assert sorted(CODE_SOURCE_BIT.values()) == list(range(32)), "code word bit placement must be a permutation"


def encode_code_words(registers: torch.Tensor) -> torch.Tensor:
    """registers [..., 4, 2] uint8 e2m1 codes (A-fragment register, low/high half) -> int32 code words [...]."""
    codes = registers.to(torch.int64)
    word = torch.zeros(codes.shape[:-2], dtype=torch.int64, device=codes.device)
    for (register, half, code_bit), source_bit in CODE_SOURCE_BIT.items():
        word |= ((codes[..., register, half] >> code_bit) & 1) << source_bit
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def scale_code_table(device: torch.device) -> torch.Tensor:
    """uint8 [256]: kernel scale byte for each float8 e4m3 bit pattern (non-negative, finite patterns only)."""
    table = torch.zeros(256, dtype=torch.uint8)
    values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    for pattern in range(256):
        value = values[pattern].item()
        if value > 0 and math.isfinite(value):
            exponent = math.floor(math.log2(value))
            mantissa = round((value / 2.0**exponent - 1.0) * 8)
            assert (1 + mantissa / 8) * 2.0**exponent == value and 0 <= mantissa < 8
            table[pattern] = ((exponent + SCALE_EXPONENT_OFFSET) << 3) | mantissa
    return table.to(device)


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """packed [..., columns / 2] uint8 -> codes [..., columns] (even column in the low nibble)."""
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def scale_bytes_and_codes(
    packed: torch.Tensor, block_scale: torch.Tensor, table: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(kernel scale bytes, e2m1 codes with the codes of zero-scale blocks cleared) for one weight chunk."""
    assert not torch.signbit(block_scale.float()).any(), "negative NVFP4 block scales are not supported"
    scale_pattern = block_scale.view(torch.uint8)
    scale_codes = table[scale_pattern.long()]
    codes = unpack_codes(packed)
    is_zero_block = (scale_codes == 0).repeat_interleave(GROUP_SIZE, dim=-1)
    codes = torch.where(is_zero_block, torch.zeros_like(codes), codes)
    return scale_codes, codes


def pack_gate_up_tiles(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    table: torch.Tensor,
    *,
    interleaved_up_gate: bool = False,
) -> torch.Tensor:
    """W13 chunk [E, 5120, 320] codes + [E, 5120, 40] scales -> [E, 160 units, 2 tiles, 5760] bytes.

    By default rows 0..2559 are gate and 2560..5119 are up; with ``interleaved_up_gate=True`` (zonos3 artifact order),
    row 2i is up_i and row 2i+1 is gate_i.
    """
    experts = packed.shape[0]
    scale_codes, codes = scale_bytes_and_codes(packed, block_scale, table)
    # column = 64 * group + 16 * lane_column + 4 * k_tile + 2 * pair + element
    shape = (experts, UNITS_PER_EXPERT, 2, 8, 10, 4, 4, 2, 2)
    if interleaved_up_gate:
        gate = codes[:, 1::2].reshape(shape)
        up = codes[:, 0::2].reshape(shape)
        scale_gate = scale_codes[:, 1::2]
        scale_up = scale_codes[:, 0::2]
    else:
        gate = codes[:, :INTERMEDIATE_SIZE].reshape(shape)
        up = codes[:, INTERMEDIATE_SIZE:].reshape(shape)
        scale_gate = scale_codes[:, :INTERMEDIATE_SIZE]
        scale_up = scale_codes[:, INTERMEDIATE_SIZE:]
    registers = torch.stack(
        (gate[..., 0, :], up[..., 0, :], gate[..., 1, :], up[..., 1, :]), dim=-2
    )  # [E, unit, tile, row, group, lane_column, k_tile, register, element]
    words = encode_code_words(registers)  # [E, unit, tile, row, group, lane_column, k_tile]
    words = words.reshape(experts, UNITS_PER_EXPERT, 2, 8, 2, 5, 4, 4)  # group -> (half, group in half)
    words = words.permute(0, 1, 2, 4, 5, 3, 6, 7).contiguous()  # [E, unit, tile, half, group, row, lane_col, k]
    code_bytes = words.view(torch.uint8).reshape(experts, UNITS_PER_EXPERT, 2, TILE_CODE_BYTES)
    scale_shape = (experts, UNITS_PER_EXPERT, 2, 8, 10, 4)
    scales = torch.stack(
        (scale_gate.reshape(scale_shape), scale_up.reshape(scale_shape)),
        dim=-1,
    )  # [E, unit, tile, row, group, lane_column, gate/up]
    scales = scales.reshape(experts, UNITS_PER_EXPERT, 2, 8, 2, 5, 4, 2).permute(0, 1, 2, 4, 5, 3, 6, 7)
    scale_bytes = scales.contiguous().reshape(experts, UNITS_PER_EXPERT, 2, TILE_BYTES - TILE_CODE_BYTES)
    return torch.cat((code_bytes, scale_bytes), dim=-1)


def pack_down_tiles(packed: torch.Tensor, block_scale: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """W2 chunk [E, 640, 1280] codes + [E, 640, 160] scales -> [E, 160 units, 5760] bytes."""
    experts = packed.shape[0]
    scale_codes, codes = scale_bytes_and_codes(packed, block_scale, table)
    # row = 80 * warp + 16 * m_tile + 8 * row_half + row
    # column = 16 * unit + 8 * pair + 2 * lane_column + element
    codes = codes.reshape(experts, 8, 5, 2, 8, UNITS_PER_EXPERT, 2, 4, 2)
    registers = torch.stack(
        (codes[:, :, :, 0, :, :, 0], codes[:, :, :, 1, :, :, 0], codes[:, :, :, 0, :, :, 1], codes[:, :, :, 1, :, :, 1]),
        dim=-2,
    )  # [E, warp, m_tile, row, unit, lane_column, register, element]
    words = encode_code_words(registers).permute(0, 4, 1, 3, 5, 2)  # [E, unit, warp, row, lane_column, m_tile]
    first_four = words[..., :4].contiguous().view(torch.uint8).reshape(experts, UNITS_PER_EXPERT, 8, 512)
    last = words[..., 4].contiguous().view(torch.uint8).reshape(experts, UNITS_PER_EXPERT, 8, 128)
    code_bytes = torch.cat((first_four, last), dim=-1).reshape(experts, UNITS_PER_EXPERT, TILE_CODE_BYTES)
    scales = scale_codes.reshape(experts, 8, 5, 2, 8, UNITS_PER_EXPERT).permute(0, 5, 1, 2, 4, 3)
    scale_bytes = scales.contiguous().reshape(experts, UNITS_PER_EXPERT, TILE_BYTES - TILE_CODE_BYTES)
    return torch.cat((code_bytes, scale_bytes), dim=-1)


WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}


def nvfp4_moe_workspace(device: torch.device) -> dict[str, torch.Tensor]:
    """Per-device scratch shared by every layer (layers run one after another): the two fixed-point top-k sum
    accumulators (int64, used on alternate launches; each launch clears the other), bf16 expert-output scratch for the
    latent_up path, and the two grid barriers' arrival counters (only ever incremented). Allocated on first use, which
    must happen outside CUDA graph capture (prepare does it)."""
    device = torch.device(device)
    if device not in WORKSPACES:
        assert not torch.cuda.is_current_stream_capturing(), "allocate the NVFP4 MoE workspace before graph capture"
        ctas = torch.cuda.get_device_properties(device).multi_processor_count
        assert ctas >= MIN_CTAS, f"{ctas} SMs is fewer than the {MIN_CTAS} CTAs the kernel's segment bound assumes"
        _dummies(device)
        WORKSPACES[device] = {
            "accumulator": torch.zeros(2 * MAX_TOKENS * HIDDEN_SIZE, dtype=torch.int64, device=device),
            "expert_scratch": torch.empty(MAX_TOKENS * HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            "counters": torch.zeros(2, dtype=torch.int64, device=device),
            "ctas": torch.tensor(ctas),
        }
    return WORKSPACES[device]


def prepare_nvfp4_moe_weights(
    w13_packed: torch.Tensor,
    w13_block_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_block_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    device: torch.device | None = None,
    experts_per_chunk: int = 16,
    interleaved_up_gate: bool = False,
) -> dict[str, torch.Tensor]:
    """Repack one layer's NVFP4 experts for nvfp4_moe_forward.

    Inputs: w13 [E, 5120, 320] uint8 / [E, 5120, 40] float8 e4m3 / [E] float32, w2 [E, 640, 1280] / [E, 640, 160] /
    [E]. They may live on the CPU; work happens on `device` (default: the inputs' device if CUDA, else the current
    CUDA device) a few experts at a time.
    """
    experts = w13_packed.shape[0]
    assert 0 < experts <= NUM_EXPERTS
    assert w13_packed.shape == (experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
    assert w13_block_scale.shape == (experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // GROUP_SIZE)
    assert w2_packed.shape == (experts, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2)
    assert w2_block_scale.shape == (experts, HIDDEN_SIZE, INTERMEDIATE_SIZE // GROUP_SIZE)
    if device is None:
        device = w13_packed.device if w13_packed.is_cuda else torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    table = scale_code_table(device)
    gate_up_bytes = UNITS_PER_EXPERT * 2 * TILE_BYTES
    blob = torch.empty(experts, UNITS_PER_EXPERT * UNIT_BYTES, dtype=torch.uint8, device=device)
    for first in range(0, experts, experts_per_chunk):
        last = min(experts, first + experts_per_chunk)
        gate_up = pack_gate_up_tiles(
            w13_packed[first:last].to(device),
            w13_block_scale[first:last].to(device),
            table,
            interleaved_up_gate=interleaved_up_gate,
        )
        down = pack_down_tiles(w2_packed[first:last].to(device), w2_block_scale[first:last].to(device), table)
        blob[first:last, :gate_up_bytes] = gate_up.reshape(last - first, gate_up_bytes)
        blob[first:last, gate_up_bytes:] = down.reshape(last - first, UNITS_PER_EXPERT * TILE_BYTES)
    workspace = nvfp4_moe_workspace(device)
    multiplier = float(2**WEIGHT_EXPONENT_SHIFT)
    return {
        "blob": blob,
        "gate_up_scale": (w13_global_scale.to(device=device, dtype=torch.float32) * multiplier).contiguous(),
        "down_scale": (w2_global_scale.to(device=device, dtype=torch.float32) * multiplier).contiguous(),
        "expert_history": torch.cat(
            [
                torch.full((HISTORY_EXPERTS,), -1, dtype=torch.int32, device=device),
                torch.zeros(NEXT_WEIGHT_WORDS, dtype=torch.int32, device=device),
            ]
        ),
        "accumulator": workspace["accumulator"],
        "expert_scratch": workspace["expert_scratch"],
        "counters": workspace["counters"],
        "ctas": workspace["ctas"],
    }


def set_next_weight_prefetch(
    prepared: dict[str, torch.Tensor], weight: torch.Tensor | None, rows_per_cta: int = NEXT_WEIGHT_ROWS_PER_CTA
) -> None:
    """At load time: the layer's decode launches prefetch into L2, at their grid barrier arrival, the rows of weight
    (bf16 [rows, columns], contiguous) that the next projection reads first; None or rows_per_cta 0 turns it off.
    Only a hint: the outputs never depend on it."""
    record = prepared["expert_history"]
    ctas = int(prepared["ctas"])
    if weight is None or rows_per_cta == 0:
        descriptor = [0, 0, 0, 0]
    else:
        assert (
            weight.dtype == torch.bfloat16 and weight.dim() == 2 and weight.is_contiguous()
        ), "a contiguous bf16 weight"
        assert weight.device == record.device, "the weight on the layer's device"
        rows, columns = weight.shape
        # The bulk prefetch faults on an address or size that is not a multiple of 16 bytes.
        assert weight.data_ptr() % 16 == 0 and columns * weight.element_size() % 16 == 0, "16-byte aligned rows"
        multiprocessors = torch.cuda.get_device_properties(weight.device).multi_processor_count
        is_dynamic = -(-rows // TILE_ROWS) >= DYNAMIC_TILES_PER_MULTIPROCESSOR * multiprocessors
        if is_dynamic or min(multiprocessors, rows) != ctas:
            span_rows = ctas * rows_per_cta
        else:
            span_rows = rows
        rows_per_cta = min(rows_per_cta, rows - (ctas - 1) * span_rows // ctas)
        assert rows_per_cta > 0, f"{rows} rows are too few for {ctas} CTAs of the prefetch"
        descriptor = [weight.data_ptr(), columns * weight.element_size(), span_rows, rows_per_cta]
    record[HISTORY_EXPERTS:].view(torch.int64).copy_(torch.tensor(descriptor, dtype=torch.int64))


def dequantize_experts(
    blob: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    experts: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> None:
    """Unpack repacked NVFP4 expert weights to bf16 ``w13 [G, 5120, 640]`` and ``w2 [G, 640, 2560]``."""
    dequantize_experts_cute(blob, gate_up_scale, down_scale, experts, w13, w2)


def nvfp4_moe_extension(small_batch: bool = False):
    """Compatibility handle exposing the CuTe DSL decode and dequantize kernels."""
    layout = _DecodeSmemLayout(small_batch)
    return SimpleNamespace(
        dequantize_experts=dequantize_experts,
        shared_memory_bytes=lambda: layout.total_bytes,
        accumulator_elements=lambda: 2 * ACCUMULATOR_ELEMENTS,
        one_barrier_max_tokens=lambda: ONE_BARRIER_MAX_TOKENS,
        threads_per_cta=lambda: THREADS,
        history_experts=lambda: HISTORY_EXPERTS,
        layer_record_words=lambda: LAYER_RECORD_WORDS,
        batch_tokens=lambda: layout.batch_tokens,
    )


def nvfp4_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prepared: dict[str, torch.Tensor],
    *,
    latent_up_weight: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    stream_only: bool = False,
    timings: torch.Tensor | None = None,
    variant: int | None = None,
    programmatic_launch: bool = True,
    one_barrier_max_tokens: int | None = None,
    prefetch_experts: int | None = None,
    small_batch: bool | None = None,
) -> torch.Tensor:
    """x bf16 [T, 640], topk_ids int32 [T, 8], topk_weights float32 [T, 8] -> bf16 [T, 640], T <= 64.

    With latent_up_weight (bf16 [2560, 640]) the same launch also applies the layer's latent_up projection and returns
    bf16 [T, 2560]: bf16(expert_output @ latent_up_weight^T) with expert_output the bf16 [T, 640] result above, or with
    residual (bf16 [T, 2560], unit column stride) bf16(that + residual), the rounding of a bf16 linear followed by a
    bf16 add.
    """
    if stream_only or timings is not None or variant not in (None, 0):
        raise NotImplementedError("diagnostic variants (stream_only / timings / variant != 0) are not implemented in CuTe DSL")
    if small_batch is None:
        small_batch = x.shape[0] in SMALL_BATCH_TOKENS
    else:
        assert not small_batch or x.shape[0] <= SMALL_BATCH_MAX_TOKENS, "the small-batch build takes at most 8 tokens"
    if x.shape[0] > MAX_TOKENS:
        assert latent_up_weight is None, "latent_up is fused for at most MAX_TOKENS tokens"
        return nvfp4_moe_prefill(x, topk_ids, topk_weights, prepared, out=out)
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()
    x = x.contiguous()
    if prefetch_experts is None:
        prefetch_experts = PREFETCH_EXPERTS.get(x.shape[0], 0)
    if latent_up_weight is None:
        output = torch.empty_like(x) if out is None else out
        expert_output = output
    else:
        output = (
            torch.empty((x.shape[0], latent_up_weight.shape[0]), dtype=torch.bfloat16, device=x.device)
            if out is None
            else out
        )
        expert_output = prepared["expert_scratch"]
    nvfp4_moe_decode_cute(
        x,
        topk_ids.contiguous(),
        topk_weights.contiguous(),
        prepared["blob"],
        prepared["gate_up_scale"],
        prepared["down_scale"],
        prepared["accumulator"],
        prepared["counters"],
        expert_output,
        latent_up_weight,
        residual,
        None if latent_up_weight is None else output,
        int(prepared["ctas"]),
        small_batch=small_batch,
        programmatic_launch=programmatic_launch,
        one_barrier_max_tokens=ONE_BARRIER_MAX_TOKENS if one_barrier_max_tokens is None else one_barrier_max_tokens,
        expert_history=prepared["expert_history"],
        prefetch_experts=prefetch_experts,
    )
    return output


def nvfp4_moe_prefill(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prepared: dict[str, torch.Tensor],
    *,
    method: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The MoE layer for any number of tokens (meant for prefill)."""
    tokens = x.shape[0]
    if method is None:
        method = "chunked"
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    x = x.contiguous()
    if method == "chunked":
        output = torch.empty_like(x) if out is None else out
        for first in range(0, tokens, MAX_TOKENS):
            last = min(tokens, first + MAX_TOKENS)
            nvfp4_moe_forward(
                x[first:last],
                topk_ids[first:last],
                topk_weights[first:last],
                prepared,
                out=output[first:last],
            )
        return output
    assert method == "grouped", f"unknown prefill method {method}"
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=NUM_EXPERTS)
    counts_host = counts.tolist()
    active = [expert for expert in range(NUM_EXPERTS) if counts_host[expert] > 0]
    pair_outputs = torch.empty(tokens * TOP_K, HIDDEN_SIZE, dtype=torch.float32, device=x.device)
    group_size = min(PREFILL_EXPERT_GROUP, len(active))
    w13 = torch.empty(group_size, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device=x.device)
    w2 = torch.empty(group_size, HIDDEN_SIZE, INTERMEDIATE_SIZE, dtype=torch.bfloat16, device=x.device)
    first_pair = 0
    for first in range(0, len(active), group_size):
        group = active[first : first + group_size]
        group_counts = [counts_host[expert] for expert in group]
        pairs = order[first_pair : first_pair + sum(group_counts)]
        first_pair += sum(group_counts)
        experts = torch.tensor(group, dtype=torch.int32, device=x.device)
        ends = torch.tensor(group_counts, dtype=torch.int32).cumsum(0).to(torch.int32).to(x.device)
        dequantize_experts(prepared["blob"], prepared["gate_up_scale"], prepared["down_scale"], experts, w13, w2)
        rows = x[pairs // TOP_K]
        hidden = torch._grouped_mm(rows, w13[: len(group)].transpose(1, 2), offs=ends)
        act = torch.nn.functional.silu(hidden[:, :INTERMEDIATE_SIZE].float()) * hidden[:, INTERMEDIATE_SIZE:].float()
        down = torch._grouped_mm(act.to(torch.bfloat16), w2[: len(group)].transpose(1, 2), offs=ends)
        pair_outputs[pairs] = down.float()
    weighted = pair_outputs.view(tokens, TOP_K, HIDDEN_SIZE) * topk_weights.unsqueeze(-1)
    res = weighted.sum(dim=1).to(torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res
