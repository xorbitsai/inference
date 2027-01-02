# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (Zyphra zonos3 port): sglang_omni/models/zonos3/components/encoder_norm_kernels.py;
# changes: the Triton kernel is rewritten as a CuTe DSL kernel (same grid, Welford order of torch's layer norm),
# the platform check is the tensor's device.
"""Residual layer norm of the Zonos3 reference encoder's transformer stages, as scaled_residual followed by the
float32 nn.LayerNorm that bf16 autocast runs."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import BFloat16, Float32, const_expr
from cutlass.memory import SmemAllocator
from torch import nn

from zonos3.codec.kernels.codec_kernels import (
    add_rn,
    div_rn,
    fma_rn,
    mul_rn,
    rsqrt_approx,
    scaled_residual,
    sub_rn,
)
from zonos3.kernels import common

# note (zhaochenyang20): torch's vectorized CUDA layer norm reduces a row with 4 warps of 32 lanes, each lane
# folding float4 loads into a Welford partial; the norm kernel replays that order.
TORCH_LAYER_NORM_WARPS = 4
TORCH_LAYER_NORM_VECTOR_SIZE = 4
TORCH_LAYER_NORM_THREADS = 128


@cute.jit
def welford_combine(mean_b: Float32, m2_b: Float32, count_b: Float32, mean_a: Float32, m2_a: Float32,
                    count_a: Float32):
    """torch's cuWelfordCombine(dataB, dataA): dataB is the merging lane's own partial, dataA its partner's."""
    delta = sub_rn(mean_b, mean_a)
    count = add_rn(count_a, count_b)
    mean = Float32(0.0)
    m2 = Float32(0.0)
    if count > Float32(0.0):
        coefficient = div_rn(Float32(1.0), count)
        weight_a = mul_rn(count_a, coefficient)
        weight_b = mul_rn(count_b, coefficient)
        mean = fma_rn(weight_a, mean_a, mul_rn(weight_b, mean_b))
        m2 = fma_rn(mul_rn(mul_rn(delta, delta), count_a), weight_b, add_rn(m2_a, m2_b))
    return mean, m2, count


class ResidualNorm:
    """One row: the float32 sum, stored with an update, then its layer norm in torch's reduction order, stored in
    bfloat16.

    Thread t folds float4 vectors t, t + 128, ... into its Welford partial lane by lane; the partials merge as
    torch's shuffle-down tree does, then across the four warps.
    """

    def __init__(self, width: int, has_update: bool):
        assert width % TORCH_LAYER_NORM_VECTOR_SIZE == 0
        self.width = width
        self.vectors = width // TORCH_LAYER_NORM_VECTOR_SIZE
        self.iterations = -(-self.vectors // TORCH_LAYER_NORM_THREADS)
        self.has_update = has_update

    @cute.jit
    def __call__(self, residual, update, scale, summed, weight, bias, normalized, epsilon: Float32, stream):
        self.kernel(residual, update, scale, summed, weight, bias, normalized, epsilon).launch(
            grid=[residual.shape[0], 1, 1], block=[TORCH_LAYER_NORM_THREADS, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, residual, update, scale, summed, weight, bias, normalized, epsilon: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        vec: cutlass.Constexpr = TORCH_LAYER_NORM_VECTOR_SIZE
        iterations: cutlass.Constexpr = self.iterations
        shared = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((3, TORCH_LAYER_NORM_WARPS), stride=(TORCH_LAYER_NORM_WARPS, 1)),
            byte_alignment=16,
        )
        states = cute.make_rmem_tensor((vec, iterations), Float32)
        states.fill(0.0)
        cute.arch.griddepcontrol_wait()
        mean = Float32(0.0)
        m2 = Float32(0.0)
        count = Float32(0.0)
        for iteration in cutlass.range_constexpr(iterations):
            v = tidx + iteration * TORCH_LAYER_NORM_THREADS
            if v < self.vectors:
                for j in cutlass.range_constexpr(vec):
                    column = v * vec + j
                    x = residual[row, column].to(Float32)
                    if const_expr(self.has_update):
                        x = add_rn(x, mul_rn(update[row, column].to(Float32), scale[column]))
                        summed[row, column] = x
                    states[j, iteration] = x
                    # Column pairs (0, 2) and (1, 3) are split by the original, then folded in column order.
                    delta = sub_rn(x, mean)
                    mean = fma_rn(delta, div_rn(Float32(1.0), Float32(iteration * vec + j + 1)), mean)
                    m2 = fma_rn(delta, sub_rn(x, mean), m2)
                    count = add_rn(count, Float32(1.0))
        for offset in cutlass.range_constexpr(5):
            shift = 16 >> offset
            partner_mean = cute.arch.shuffle_sync_down(mean, shift)
            partner_m2 = cute.arch.shuffle_sync_down(m2, shift)
            partner_count = cute.arch.shuffle_sync_down(count, shift)
            mean, m2, count = welford_combine(mean, m2, count, partner_mean, partner_m2, partner_count)
        if lane == 0:
            shared[0, warp] = mean
            shared[1, warp] = m2
            shared[2, warp] = count
        cute.arch.sync_threads()
        # torch's inter-warp tree: warps 0, 1 merge warps 2, 3, then warp 0 merges warp 1.
        mean_0, m2_0, count_0 = welford_combine(
            shared[0, 0], shared[1, 0], shared[2, 0], shared[0, 2], shared[1, 2], shared[2, 2]
        )
        mean_1, m2_1, count_1 = welford_combine(
            shared[0, 1], shared[1, 1], shared[2, 1], shared[0, 3], shared[1, 3], shared[2, 3]
        )
        row_mean, row_m2, _ = welford_combine(mean_0, m2_0, count_0, mean_1, m2_1, count_1)
        reciprocal_deviation = rsqrt_approx(add_rn(div_rn(row_m2, Float32(self.width)), epsilon))
        for iteration in cutlass.range_constexpr(iterations):
            v = tidx + iteration * TORCH_LAYER_NORM_THREADS
            if v < self.vectors:
                for j in cutlass.range_constexpr(vec):
                    column = v * vec + j
                    normalized[row, column] = fma_rn(
                        weight[column],
                        mul_rn(reciprocal_deviation, sub_rn(states[j, iteration], row_mean)),
                        bias[column],
                    ).to(BFloat16)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile(width: int, residual_dtype: torch.dtype, update_dtype: torch.dtype | None):
    f32 = Float32
    vector = lambda: common.fake(f32, (width,), 4)  # noqa: E731
    return common.compile(
        ResidualNorm(width, update_dtype is not None),
        common.fake(common.DTYPES[residual_dtype], (None, width), 4),
        common.fake(common.DTYPES[update_dtype or residual_dtype], (None, width), 4),
        vector(),
        common.fake(f32, (None, width), 4),
        vector(),
        vector(),
        common.fake(BFloat16, (None, width), 4),
        Float32(0.0),
        common.fake_stream(),
    )


def residual_norm(
    residual: torch.Tensor,
    layer_norm: nn.LayerNorm,
    update: torch.Tensor | None,
    update_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(sum, bfloat16 norm of the sum) over the last dimension; the sum is scaled_residual(residual, update,
    update_scale) in float32, or the residual itself without an update.

    The norm is the float32 nn.LayerNorm that bf16 autocast runs, cast to the bfloat16 its next projection reads.
    """
    width = residual.shape[-1]
    if update is None:
        pass
    else:
        assert update_scale is not None and update_scale.dtype == torch.float32, update_scale
    if residual.is_cuda:
        assert layer_norm.weight.dtype == torch.float32 and width % TORCH_LAYER_NORM_VECTOR_SIZE == 0, (
            layer_norm.weight.dtype,
            width,
        )
        residual = residual.contiguous()
        if update is None:
            summed = residual
        else:
            update = update.contiguous()
            summed = torch.empty(residual.shape, dtype=torch.float32, device=residual.device)
        normalized_states = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
        _compile(width, residual.dtype, None if update is None else update.dtype)(
            residual.view(-1, width),
            (residual if update is None else update).view(-1, width),
            layer_norm.weight if update_scale is None else update_scale,
            residual.new_empty((0, width), dtype=torch.float32) if update is None else summed.view(-1, width),
            layer_norm.weight,
            layer_norm.bias,
            normalized_states.view(-1, width),
            layer_norm.eps,
        )
        return summed, normalized_states
    else:
        if update is None:
            summed = residual
        else:
            summed = scaled_residual(residual, update, update_scale)
        return summed, F.layer_norm(
            summed.float(), (width,), layer_norm.weight, layer_norm.bias, layer_norm.eps
        ).to(torch.bfloat16)
