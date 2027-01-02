# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (zyphra_routes, 2026-11-03): sglang_omni/models/zonos3/components/codec_decoder_kernels.py;
# changes: the Triton kernels are rewritten in CuTe DSL (one class per original, same host-wrapper signatures, launch
# grids and arithmetic), FA3 flash_attn_with_kvcache replaced by FA4 _flash_attn_fwd, the sglang platform check
# replaced by the tensor device check.
"""Fused CUDA paths of the Zonos3 codec decoder: CuTe DSL norm kernels, FA4 local-window attention, matmul resampling."""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32
from flash_attn.cute.interface import _flash_attn_fwd
from torch import nn

from zonos3.codec.codec_layers import ConvNeXtBlock
from zonos3.codec.codec_transformer import (
    ProjectedTransformer,
    rotary_tables,
)
from zonos3.codec.kernels.codec_kernels import (
    add_rn,
    block_sum,
    div_full,
    fma_rn,
    is_kernel_device,
    mul_rn,
    row_threads,
    rsqrt_approx,
    scaled_residual,
    write_rotary_states,
)
from zonos3.kernels import common

# note (zhaochenyang20): 4 frames and 4 warps per program ran the iSTFT head's eight blocks over 1200 frames in 258 us instead of 506 us eager on one H100; 1 to 8 frames and 8 warps were no faster.
CONVNEXT_BLOCK_FRAMES = 4
CONVNEXT_WARPS = 4


class ScaledResidualNorm:
    """One row of hidden_states + update * scale, rounded like the eager ops, and its layer norm."""

    def __init__(self, dtype, norm_dtype, model_dimension: int):
        self.dtype = dtype
        self.norm_dtype = norm_dtype
        self.model_dimension = model_dimension
        self.threads, self.iterations = row_threads(model_dimension)

    @cute.jit
    def __call__(
        self,
        hidden_states: cute.Tensor,
        update: cute.Tensor,
        scale: cute.Tensor,
        norm_weight: cute.Tensor,
        norm_bias: cute.Tensor,
        output: cute.Tensor,
        normalized: cute.Tensor,
        epsilon: Float32,
        stream,
    ):
        self.kernel(hidden_states, update, scale, norm_weight, norm_bias, output, normalized, epsilon).launch(
            grid=[hidden_states.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        hidden_states: cute.Tensor,
        update: cute.Tensor,
        scale: cute.Tensor,
        norm_weight: cute.Tensor,
        norm_bias: cute.Tensor,
        output: cute.Tensor,
        normalized: cute.Tensor,
        epsilon: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        model_dimension: cutlass.Constexpr = self.model_dimension
        iterations: cutlass.Constexpr = self.iterations
        warps: cutlass.Constexpr = self.threads // 32
        buffer = common_reduction_buffer(2, warps)
        values = cute.make_rmem_tensor((iterations,), Float32)
        scales = cute.make_rmem_tensor((iterations,), Float32)
        for iteration in cutlass.range_constexpr(iterations):
            channel = tidx + iteration * self.threads
            scales[iteration] = Float32(0.0)
            if channel < model_dimension:
                scales[iteration] = Float32(scale[channel])
        cute.arch.griddepcontrol_wait()
        total = Float32(0.0)
        for iteration in cutlass.range_constexpr(iterations):
            channel = tidx + iteration * self.threads
            values[iteration] = Float32(0.0)
            if channel < model_dimension:
                product = Float32(mul_rn(Float32(update[row, channel]), scales[iteration]).to(self.dtype))
                rounded = add_rn(Float32(hidden_states[row, channel]), product).to(self.dtype)
                output[row, channel] = rounded
                values[iteration] = Float32(rounded)
                total += values[iteration]
        mean = div_full(block_sum(total, buffer, 0, warps), Float32(model_dimension))
        squares = Float32(0.0)
        for iteration in cutlass.range_constexpr(iterations):
            channel = tidx + iteration * self.threads
            if channel < model_dimension:
                values[iteration] = values[iteration] - mean
                squares += values[iteration] * values[iteration]
        variance = div_full(block_sum(squares, buffer, 1, warps), Float32(model_dimension))
        inverse_deviation = rsqrt_approx(variance + epsilon)
        for iteration in cutlass.range_constexpr(iterations):
            channel = tidx + iteration * self.threads
            if channel < model_dimension:
                normalized[row, channel] = fma_rn(
                    Float32(norm_weight[channel]),
                    mul_rn(inverse_deviation, values[iteration]),
                    Float32(norm_bias[channel]),
                ).to(self.dtype)
        cute.arch.griddepcontrol_launch_dependents()


def common_reduction_buffer(slots: int, warps: int):
    return cutlass.utils.SmemAllocator().allocate_tensor(
        Float32, cute.make_layout((slots, warps), stride=(warps, 1)), byte_alignment=16
    )


@common.kernel_cache
def _compile_scaled_residual_norm(dtype, norm_dtype, model_dimension: int):
    element = common.DTYPES[dtype]
    norm = common.DTYPES[norm_dtype]
    return common.compile(
        ScaledResidualNorm(element, norm, model_dimension),
        common.fake(element, (None, model_dimension)),
        common.fake(element, (None, model_dimension)),
        common.fake(element, (model_dimension,)),
        common.fake(norm, (model_dimension,)),
        common.fake(norm, (model_dimension,)),
        common.fake(element, (None, model_dimension)),
        common.fake(element, (None, model_dimension)),
        Float32(1e-5),
        common.fake_stream(),
    )


def scaled_residual_norm(
    hidden_states: torch.Tensor,
    update: torch.Tensor,
    scale: torch.Tensor,
    layer_norm: nn.LayerNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T, D) hidden_states + update * scale and its layer norm, which the next projection reads."""
    assert hidden_states.dtype == update.dtype == scale.dtype, (
        hidden_states.dtype,
        update.dtype,
        scale.dtype,
    )
    hidden_states = hidden_states.contiguous()
    update = update.contiguous()
    model_dimension = hidden_states.shape[-1]
    output = torch.empty_like(hidden_states)
    normalized = torch.empty_like(hidden_states)
    if output.numel():
        _compile_scaled_residual_norm(hidden_states.dtype, layer_norm.weight.dtype, model_dimension)(
            hidden_states.view(-1, model_dimension),
            update.view(-1, model_dimension),
            scale,
            layer_norm.weight,
            layer_norm.bias,
            output.view(-1, model_dimension),
            normalized.view(-1, model_dimension),
            layer_norm.eps,
        )
    return output, normalized


class DepthwiseNorm:
    """Causal depthwise convolution of CONVNEXT_BLOCK_FRAMES frames of (B, T, C) states, rounded to their dtype, then
    layer norm over C. Grid (B, ceil(T / CONVNEXT_BLOCK_FRAMES)); warp w of a CTA owns frame block * 4 + w."""

    def __init__(self, dtype, weight_dtype, norm_dtype, channels: int, kernel_size: int):
        self.dtype = dtype
        self.weight_dtype = weight_dtype
        self.norm_dtype = norm_dtype
        self.channels = channels
        self.kernel_size = kernel_size
        self.iterations = -(-channels // 32)

    @cute.jit
    def __call__(
        self,
        hidden_states: cute.Tensor,
        convolution_weight: cute.Tensor,
        convolution_bias: cute.Tensor,
        norm_weight: cute.Tensor,
        norm_bias: cute.Tensor,
        normalized: cute.Tensor,
        frame_count: Int32,
        epsilon: Float32,
        stream,
    ):
        self.kernel(
            hidden_states, convolution_weight, convolution_bias, norm_weight, norm_bias, normalized,
            frame_count, epsilon,
        ).launch(
            grid=[hidden_states.shape[0], (frame_count + CONVNEXT_BLOCK_FRAMES - 1) // CONVNEXT_BLOCK_FRAMES, 1],
            block=[CONVNEXT_WARPS * 32, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        hidden_states: cute.Tensor,
        convolution_weight: cute.Tensor,
        convolution_bias: cute.Tensor,
        norm_weight: cute.Tensor,
        norm_bias: cute.Tensor,
        normalized: cute.Tensor,
        frame_count: Int32,
        epsilon: Float32,
    ):
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        batch_index, frame_block, _ = cute.arch.block_idx()
        channels: cutlass.Constexpr = self.channels
        kernel_size: cutlass.Constexpr = self.kernel_size
        iterations: cutlass.Constexpr = self.iterations
        frame = frame_block * CONVNEXT_BLOCK_FRAMES + warp
        convolved = cute.make_rmem_tensor((iterations,), Float32)
        cute.arch.griddepcontrol_wait()
        if frame < frame_count:
            total = Float32(0.0)
            for iteration in cutlass.range_constexpr(iterations):
                channel = lane + iteration * 32
                convolved[iteration] = Float32(0.0)
                if channel < channels:
                    accumulator = Float32(convolution_bias[channel])
                    for tap in cutlass.range_constexpr(kernel_size):
                        source_frame = frame + (tap - (kernel_size - 1))
                        if source_frame >= 0:
                            accumulator = fma_rn(
                                Float32(convolution_weight[channel * kernel_size + tap]),
                                Float32(hidden_states[batch_index, source_frame, channel]),
                                accumulator,
                            )
                    convolved[iteration] = Float32(accumulator.to(self.dtype))
                    total += convolved[iteration]
            mean = div_full(cute.arch.warp_reduction_sum(total), Float32(channels))
            squares = Float32(0.0)
            for iteration in cutlass.range_constexpr(iterations):
                channel = lane + iteration * 32
                if channel < channels:
                    convolved[iteration] = convolved[iteration] - mean
                    squares += convolved[iteration] * convolved[iteration]
            variance = div_full(cute.arch.warp_reduction_sum(squares), Float32(channels))
            inverse_deviation = rsqrt_approx(variance + epsilon)
            for iteration in cutlass.range_constexpr(iterations):
                channel = lane + iteration * 32
                if channel < channels:
                    normalized[batch_index, frame, channel] = fma_rn(
                        Float32(norm_weight[channel]),
                        mul_rn(inverse_deviation, convolved[iteration]),
                        Float32(norm_bias[channel]),
                    ).to(self.dtype)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_depthwise_norm(dtype, weight_dtype, norm_dtype, channels: int, kernel_size: int):
    element, weight, norm = (common.DTYPES[d] for d in (dtype, weight_dtype, norm_dtype))
    return common.compile(
        DepthwiseNorm(element, weight, norm, channels, kernel_size),
        common.fake(element, (None, None, channels)),
        common.fake(weight, (channels * kernel_size,)),
        common.fake(weight, (channels,)),
        common.fake(norm, (channels,)),
        common.fake(norm, (channels,)),
        common.fake(element, (None, None, channels)),
        Int32(1),
        Float32(1e-6),
        common.fake_stream(),
    )


def convnext_stack(
    blocks: nn.Sequential | nn.ModuleList, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Run ConvNeXt blocks over (B, C, T) states and return the (B, T, C) result.

    On SM90 devices the states stay frame-major and one kernel convolves and normalizes each block's input.
    """
    if is_kernel_device(hidden_states):
        frame_major_states = hidden_states.transpose(1, 2).contiguous()
        batch_size, frame_count, channel_count = frame_major_states.shape
        for block in blocks:
            assert isinstance(block, ConvNeXtBlock)
            normalized = torch.empty_like(frame_major_states)
            if normalized.numel():
                _compile_depthwise_norm(
                    frame_major_states.dtype,
                    block.dwconv.weight.dtype,
                    block.norm.weight.dtype,
                    channel_count,
                    block.dwconv.kernel_size[0],
                )(
                    frame_major_states,
                    block.dwconv.weight.view(-1),
                    block.dwconv.bias,
                    block.norm.weight,
                    block.norm.bias,
                    normalized,
                    frame_count,
                    block.norm.eps,
                )
            frame_major_states = frame_major_states + block.pwconv2(
                F.gelu(block.pwconv1(normalized))
            )
        return frame_major_states
    else:
        for block in blocks:
            hidden_states = block(hidden_states)
        return hidden_states.transpose(1, 2)


# note (zhaochenyang20): the strided convolution ran as a 0.44 ms TF32 cuDNN implicit GEMM per 5 s decode on one H100; the float32 window matmul takes 0.02 ms.
def polyphase_resample(
    waveform: torch.Tensor,
    kernel: torch.Tensor,
    input_ratio: int,
    output_ratio: int,
) -> torch.Tensor:
    """sinc_resample of (B, samples) by output_ratio / input_ratio as one matmul of strided input windows by the (output_ratio, 1, taps) kernel."""
    batch_size, sample_count = waveform.shape
    tap_count = kernel.shape[-1]
    kernel_half_width = (tap_count - input_ratio) // 2
    windows = F.pad(
        waveform, (kernel_half_width, kernel_half_width + input_ratio)
    ).unfold(-1, tap_count, input_ratio)
    resampled = torch.matmul(windows, kernel[:, 0].t()).reshape(batch_size, -1)
    return resampled[:, : math.ceil(output_ratio * sample_count / input_ratio)]


def fused_transformer_forward(
    stage: ProjectedTransformer, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Map (B, C_in, T) to (B, C_out, T) as ProjectedTransformer.forward does, with fused residual norms and FA4 attention."""
    hidden_states = stage.input_proj(hidden_states.transpose(1, 2)).contiguous()
    batch_size, frame_count, model_dimension = hidden_states.shape
    head_count = stage.spec.head_count
    head_dimension = model_dimension // head_count
    rotary_cos, rotary_signed_sin = rotary_tables(
        torch.arange(frame_count, device=hidden_states.device, dtype=torch.float32),
        head_dimension,
    )
    # Key frames (query - context, query] are visible: the left window excludes the query's own frame.
    window_size_left = stage.spec.context_frames - 1
    normalized_states = stage.layers[0].norm1(hidden_states)
    for layer_index, layer in enumerate(stage.layers):
        query_key_value = layer.qkv(normalized_states)
        query_key_value_states = query_key_value.new_empty(
            (3, batch_size, head_count, frame_count, head_dimension)
        )
        write_rotary_states(
            query_key_value, rotary_cos, rotary_signed_sin, query_key_value_states, 0
        )
        query, key, value = query_key_value_states.transpose(2, 3)
        attention_output = _flash_attn_fwd(
            query,
            key,
            value,
            causal=True,
            window_size_left=window_size_left,
            window_size_right=0,
        )[0]
        hidden_states, normalized_states = scaled_residual_norm(
            hidden_states,
            layer.attention_out(
                attention_output.reshape(batch_size, frame_count, model_dimension)
            ),
            layer.attention_scale,
            layer.norm2,
        )
        feedforward = layer.ffn_output(F.gelu(layer.ffn_input(normalized_states)))
        if layer_index + 1 < len(stage.layers):
            hidden_states, normalized_states = scaled_residual_norm(
                hidden_states,
                feedforward,
                layer.ffn_scale,
                stage.layers[layer_index + 1].norm1,
            )
        else:
            hidden_states = scaled_residual(hidden_states, feedforward, layer.ffn_scale)
    if stage.output_proj is None:
        pass
    else:
        hidden_states = stage.output_proj(hidden_states)
    return hidden_states.transpose(1, 2)
