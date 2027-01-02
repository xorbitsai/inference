# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (Zyphra zonos3 port): sglang_omni/models/zonos3/components/teacher_norm_kernels.py;
# changes: the Triton kernel is rewritten as a CuTe DSL kernel (same grid and arithmetic).
"""Residual layer norm of the w2v-BERT teacher layer: the residual add, its float32 layer norm and an optional SiLU
or second norm in one CuTe DSL kernel."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from torch import nn

from zonos3.codec.kernels.codec_kernels import div_full, fma_rn
from zonos3.kernels import common

# note (zhaochenyang20): Triton's default 4 warps.
NORM_WARPS = 4
NORM_THREADS = NORM_WARPS * 32
LOG2_E = 1.4426950408889634


@cute.jit
def _row_sum(value: Float32, buffer: cute.Tensor, slot: cutlass.Constexpr) -> Float32:
    """Sum over the CTA: butterfly within each warp, then across the warps; every thread gets the total."""
    for offset in cutlass.range_constexpr(5):
        value = value + cute.arch.shuffle_sync_bfly(value, 16 >> offset)
    # warp_idx() is a warp-wide shuffle, so it is read by every lane before the lane-0 branch.
    warp = cute.arch.warp_idx()
    if cute.arch.lane_idx() == 0:
        buffer[slot, warp] = value
    cute.arch.sync_threads()
    # The warps' partials combine as a butterfly over the four of them, as Triton's cross-warp step does.
    return (buffer[slot, 0] + buffer[slot, 2]) + (buffer[slot, 1] + buffer[slot, 3])


def _approx(ptx: str, a, loc, ip) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], ptx, "=f,f", has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def sqrt_approx(a, *, loc=None, ip=None) -> Float32:
    """Triton's ``tl.sqrt`` (``sqrt.approx.f32``)."""
    return _approx("sqrt.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def exp_approx(a, *, loc=None, ip=None) -> Float32:
    """Triton's float32 ``tl.exp``: ``ex2.approx`` of a * log2(e)."""
    return _approx("ex2.approx.f32 $0, $1;", Float32(a) * Float32(LOG2_E), loc, ip)


class ResidualLayerNorm:
    """One row: sum = update * update_scale + residual, rounded to the sum's dtype, then its layer norm and
    optional SiLU. With a second norm, the first norm's float32 output is normalized again.

    Thread t owns the contiguous columns [t * per_thread, (t + 1) * per_thread) of the power-of-two padded row.
    """

    def __init__(self, width: int, residual_dtype, normalized_dtype, has_update: bool, has_second_norm: bool,
                 should_apply_silu: bool):
        block_width = 1 << (width - 1).bit_length()
        self.width = width
        self.per_thread = max(1, block_width // NORM_THREADS)
        self.residual_dtype = residual_dtype
        self.normalized_dtype = normalized_dtype
        self.has_update = has_update
        self.has_second_norm = has_second_norm
        self.should_apply_silu = should_apply_silu

    @cute.jit
    def __call__(self, update, residual, sums, weight, bias, normalized, second_weight, second_bias,
                 second_normalized, epsilon: Float32, update_scale: Float32, stream):
        self.kernel(update, residual, sums, weight, bias, normalized, second_weight, second_bias,
                    second_normalized, epsilon, update_scale).launch(
            grid=[residual.shape[0], 1, 1], block=[NORM_THREADS, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, update, residual, sums, weight, bias, normalized, second_weight, second_bias,
               second_normalized, epsilon: Float32, update_scale: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        per: cutlass.Constexpr = self.per_thread
        width: cutlass.Constexpr = self.width
        buffer = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((4, NORM_WARPS), stride=(NORM_WARPS, 1)), byte_alignment=16
        )
        values = cute.make_rmem_tensor((per,), Float32)
        values.fill(0.0)
        cute.arch.griddepcontrol_wait()
        total = Float32(0.0)
        for j in cutlass.range_constexpr(per):
            column = tidx * per + j
            if column < width:
                x = residual[row, column].to(Float32)
                if const_expr(self.has_update):
                    x = fma_rn(update[row, column].to(Float32), update_scale, x)
                    x = x.to(self.residual_dtype).to(Float32)
                    sums[row, column] = x.to(self.residual_dtype)
                values[j] = x
                total = total + x
        mean = div_full(_row_sum(total, buffer, 0), Float32(width))
        squares = Float32(0.0)
        for j in cutlass.range_constexpr(per):
            if tidx * per + j < width:
                values[j] = values[j] - mean
                squares = squares + values[j] * values[j]
            else:
                values[j] = Float32(0.0)
        reciprocal_deviation = div_full(
            Float32(1.0), sqrt_approx(div_full(_row_sum(squares, buffer, 1), Float32(width)) + epsilon)
        )
        second_total = Float32(0.0)
        for j in cutlass.range_constexpr(per):
            column = tidx * per + j
            if column < width:
                y = fma_rn(weight[column].to(Float32), reciprocal_deviation * values[j], bias[column].to(Float32))
                if const_expr(self.should_apply_silu):
                    y = div_full(y, Float32(1.0) + exp_approx(-y))
                normalized[row, column] = y.to(self.normalized_dtype)
                values[j] = y
                second_total = second_total + y
        if const_expr(self.has_second_norm):
            second_mean = div_full(_row_sum(second_total, buffer, 2), Float32(width))
            second_squares = Float32(0.0)
            for j in cutlass.range_constexpr(per):
                if tidx * per + j < width:
                    values[j] = values[j] - second_mean
                    second_squares = second_squares + values[j] * values[j]
            second_reciprocal_deviation = div_full(
                Float32(1.0),
                sqrt_approx(div_full(_row_sum(second_squares, buffer, 3), Float32(width)) + epsilon),
            )
            for j in cutlass.range_constexpr(per):
                column = tidx * per + j
                if column < width:
                    second_normalized[row, column] = fma_rn(
                        second_weight[column].to(Float32),
                        second_reciprocal_deviation * values[j],
                        second_bias[column].to(Float32),
                    ).to(cutlass.BFloat16)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile(width: int, update_dtype: torch.dtype, residual_dtype: torch.dtype, normalized_dtype: torch.dtype,
             weight_dtype: torch.dtype, has_update: bool, has_second_norm: bool, should_apply_silu: bool):
    dt = common.DTYPES
    rows = lambda dtype: common.fake(dt[dtype], (None, width), 1)  # noqa: E731
    vector = lambda: common.fake(dt[weight_dtype], (width,), 1)  # noqa: E731
    return common.compile(
        ResidualLayerNorm(width, dt[residual_dtype], dt[normalized_dtype], has_update, has_second_norm,
                          should_apply_silu),
        rows(update_dtype),
        rows(residual_dtype),
        rows(residual_dtype),
        vector(),
        vector(),
        rows(normalized_dtype),
        vector(),
        vector(),
        rows(torch.bfloat16 if has_second_norm else normalized_dtype),
        Float32(0.0),
        Float32(0.0),
        common.fake_stream(),
    )


def residual_layer_norm(
    residual: torch.Tensor,
    layer_norm: nn.LayerNorm,
    normalized_dtype: torch.dtype,
    update: torch.Tensor | None = None,
    update_scale: float = 1.0,
    second_layer_norm: nn.LayerNorm | None = None,
    should_apply_silu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """(sum, layer_norm(sum) in normalized_dtype, second_layer_norm(layer_norm(sum)) in bfloat16) over the last
    dimension.

    The sum is update * update_scale + residual in residual's dtype, or residual itself without an update; norms
    are float32, and SiLU, when applied, acts on the first norm's float32 output. Non-CUDA tensors run the same
    math in torch ops.
    """
    width = residual.shape[-1]
    if residual.is_cuda:
        residual = residual.contiguous()
        if update is None:
            sum_states = residual
        else:
            update = update.contiguous()
            sum_states = torch.empty_like(residual)
        normalized_states = torch.empty(residual.shape, dtype=normalized_dtype, device=residual.device)
        if second_layer_norm is None:
            second_normalized_states = None
            second_weight, second_bias = layer_norm.weight, layer_norm.bias
        else:
            second_normalized_states = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
            second_weight, second_bias = second_layer_norm.weight, second_layer_norm.bias
        assert second_weight.dtype == layer_norm.weight.dtype, (second_weight.dtype, layer_norm.weight.dtype)
        source = residual if update is None else update
        _compile(
            width,
            source.dtype,
            residual.dtype,
            normalized_dtype,
            layer_norm.weight.dtype,
            update is not None,
            second_layer_norm is not None,
            should_apply_silu,
        )(
            source.view(-1, width),
            residual.view(-1, width),
            sum_states.view(-1, width),
            layer_norm.weight,
            layer_norm.bias,
            normalized_states.view(-1, width),
            second_weight,
            second_bias,
            (normalized_states if second_normalized_states is None else second_normalized_states).view(-1, width),
            layer_norm.eps,
            update_scale,
        )
        return sum_states, normalized_states, second_normalized_states
    else:
        if update is None:
            sum_states = residual
        else:
            sum_states = (update.float() * update_scale + residual.float()).to(residual.dtype)
        float_normalized_states = F.layer_norm(
            sum_states.float(), (width,), layer_norm.weight, layer_norm.bias, layer_norm.eps
        )
        if should_apply_silu:
            float_normalized_states = F.silu(float_normalized_states)
        else:
            pass
        if second_layer_norm is None:
            second_normalized_states = None
        else:
            second_normalized_states = F.layer_norm(
                float_normalized_states,
                (width,),
                second_layer_norm.weight,
                second_layer_norm.bias,
                layer_norm.eps,
            ).to(torch.bfloat16)
        return sum_states, float_normalized_states.to(normalized_dtype), second_normalized_states
