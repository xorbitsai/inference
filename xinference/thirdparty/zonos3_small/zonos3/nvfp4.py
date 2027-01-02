# SPDX-License-Identifier: Apache-2.0
# Vendored from Zyphra/ZONOS3-Small-Modal (main): sglang_omni/models/zonos3/nvfp4.py;
# changes: dropped sglang/Marlin NvFp4Experts wrapper, keeping the pure-torch NVFP4 codec and constants.
"""NVFP4 routed experts: weights in e2m1 with one float8 e4m3 scale per 16 consecutive input columns and one float32
scale per expert matrix, the format of NVIDIA ModelOpt NVFP4 checkpoints.

A matrix W [rows, columns] is held as
  packed [rows, columns / 2] uint8: two e2m1 codes per byte, the even column in the low nibble;
  block_scale [rows, columns / 16] float8 e4m3;
  global_scale [] float32;
with W[r, c] ~= E2M1[code[r, c]] * block_scale[r, c // 16] * global_scale.
"""

from __future__ import annotations

import torch

GROUP_SIZE = 16
# From 72 tokens the grouped prefill GEMM beats nvfp4_moe's 64-row chunks on H100.
GROUPED_PREFILL_MIN_TOKENS = 72
E2M1_MAX = 6.0
E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
# Floor of a matrix's absolute maximum, so an all-zero matrix still gets a positive global scale.
ABSOLUTE_MAXIMUM_FLOOR = 1e-12
# The eight magnitudes of e2m1; a code's low three bits index them and bit 3 is the sign.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Rounding thresholds between consecutive magnitudes; a tie rounds to the even code (round half to even, as the
# hardware conversion does).
E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Multipliers of the absmax-derived block scale tried by the error search: a block may trade a clipped peak for finer
# steps everywhere else, or (1.25, 1.5) put its peak on 4 or 5 instead of 6, where e2m1's last gap (4 to 6) is widest.
SCALE_SEARCH_MULTIPLIERS = (1.0, 0.9375, 0.875, 0.8125, 0.75, 1.0625, 1.25, 1.5)


def e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """uint8 e2m1 codes (sign in bit 3) of float values already divided by their scale; magnitudes past 6 clip to 6."""
    magnitude = values.abs()
    thresholds = torch.tensor(E2M1_THRESHOLDS, device=values.device, dtype=values.dtype)
    # bucketize(right=False) puts a value equal to a threshold in the lower bucket; ties then move to the even code.
    magnitude_index = torch.bucketize(magnitude, thresholds, right=False)
    is_tie = (magnitude_index < len(E2M1_THRESHOLDS)) & (
        magnitude == thresholds[magnitude_index.clamp(max=len(E2M1_THRESHOLDS) - 1)]
    )
    magnitude_index = torch.where(
        is_tie & (magnitude_index % 2 == 1), magnitude_index + 1, magnitude_index
    )
    sign = (values < 0) & (magnitude_index > 0)
    return (magnitude_index + 8 * sign.to(magnitude_index.dtype)).to(torch.uint8)


def e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    """float32 values of uint8 e2m1 codes."""
    magnitudes = torch.tensor(E2M1_MAGNITUDES, device=codes.device, dtype=torch.float32)
    magnitude = magnitudes[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -magnitude, magnitude)


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """codes [..., columns] uint8 -> [..., columns / 2] with the even column in the low nibble."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """packed [..., columns / 2] uint8 -> codes [..., columns]."""
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def quantize_nvfp4(
    weight: torch.Tensor, *, search: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """weight [matrices, rows, columns] -> (packed uint8 [matrices, rows, columns / 2],
    block_scale float8 e4m3 [matrices, rows, columns / 16], global_scale float32 [matrices]).

    The global scale maps the matrix's absolute maximum to the largest block scale (448) times the largest e2m1
    magnitude (6), as ModelOpt does. Each block scale starts from the block's absolute maximum over 6; with search,
    it then takes, of a few multiples of that start rounded to e4m3, the one with the least squared error over the
    block.
    """
    matrices, rows, columns = weight.shape
    assert columns % GROUP_SIZE == 0, f"{columns} columns are not a multiple of {GROUP_SIZE}"
    blocks = weight.float().view(matrices, rows, columns // GROUP_SIZE, GROUP_SIZE)
    global_scale = (
        weight.float().abs().amax(dim=(1, 2)).clamp(min=ABSOLUTE_MAXIMUM_FLOOR)
        / (E4M3_MAX * E2M1_MAX)
    )
    block_absolute_maximum = blocks.abs().amax(dim=-1)
    base_scale = block_absolute_maximum / E2M1_MAX / global_scale[:, None, None]
    multipliers = SCALE_SEARCH_MULTIPLIERS if search else SCALE_SEARCH_MULTIPLIERS[:1]
    best_scale = None
    best_codes = None
    best_error = None
    for multiplier in multipliers:
        candidate_scale = (
            (base_scale * multiplier).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
        )
        effective_scale = candidate_scale.float() * global_scale[:, None, None]
        divisor_scale = torch.where(
            effective_scale > 0, effective_scale, torch.ones_like(effective_scale)
        )
        codes = e2m1_codes(blocks / divisor_scale[..., None])
        restored = e2m1_values(codes) * effective_scale[..., None]
        error = (restored - blocks).square().sum(dim=-1)
        if best_error is None:
            best_scale, best_codes, best_error = candidate_scale, codes, error
        else:
            is_better = error < best_error
            if best_scale.dtype == torch.float8_e4m3fn:
                best_scale = torch.where(
                    is_better, candidate_scale.view(torch.uint8), best_scale.view(torch.uint8)
                ).view(torch.float8_e4m3fn)
            else:
                best_scale = torch.where(is_better, candidate_scale, best_scale)
            best_codes = torch.where(is_better[..., None], codes, best_codes)
            best_error = torch.where(is_better, error, best_error)
    packed = pack_codes(best_codes.view(matrices, rows, columns))
    return packed, best_scale, global_scale


def dequantize_nvfp4(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """The [matrices, rows, columns] weight that NVFP4 tensors stand for, in dtype."""
    matrices, rows, half_columns = packed.shape
    values = e2m1_values(unpack_codes(packed)).view(
        matrices, rows, half_columns * 2 // GROUP_SIZE, GROUP_SIZE
    )
    scale = block_scale.float() * global_scale.float()[:, None, None]
    return (values * scale[..., None]).view(matrices, rows, half_columns * 2).to(dtype)
