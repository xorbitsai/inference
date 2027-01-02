# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (Zyphra zonos3 port): sglang_omni/models/zonos3/components/teacher_kernels.py;
# changes: rewritten in CuTe DSL. The gated causal depthwise convolution keeps the original grid and arithmetic.
# The relative-key attention is split into a CuTe DSL kernel computing the bfloat16 distance logits the original
# gathered (q . E[clamp(j - i)]) and the FA4 SM90 attention kernel, which adds them through a score_mod.
"""CuTe DSL kernels of the w2v-BERT teacher layer: relative-key attention and the gated causal depthwise
convolution."""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass.memory import SmemAllocator

from zonos3.codec.kernels.codec_kernels import div_full
from zonos3.codec.kernels.teacher_norm_kernels import exp_approx
from zonos3.kernels import common

# Query rows per distance-logit CTA, as the original's query blocks.
ATTENTION_BLOCK_QUERIES = 64
DISTANCE_THREADS = 256
# Distance-logit rows are padded to a multiple of 8 elements (16 bytes).
DISTANCE_ROW_ALIGN = 8
# note (zhaochenyang20): between GEMMs a gathered window runs the GLU and depthwise convolution in 12 us per layer.
CONVOLUTION_BLOCK_FRAMES = 64
CONVOLUTION_BLOCK_CHANNELS = 64
CONVOLUTION_WARPS = 8
CONVOLUTION_THREADS = CONVOLUTION_WARPS * 32


# ------------------------------------------------------------------------------------------- distance logits
class DistanceLogits:
    """One (query block, batch * head): logits[b, h, i, r] = bf16(q[b, i, h] . E[r]) for every distance index r.

    Thread t owns query t % 64 and the distance indices r = t // 64 + 4k; the distance table is staged in shared
    memory as float32 and read as a warp-wide broadcast.
    """

    def __init__(self, head_count: int, head_size: int, distances: int):
        self.head_count = head_count
        self.head_size = head_size
        self.distances = distances
        self.groups = DISTANCE_THREADS // ATTENTION_BLOCK_QUERIES

    @cute.jit
    def __call__(self, qkv, embedding, logits, frame_count: Int32, stream):
        blocks = (frame_count + ATTENTION_BLOCK_QUERIES - 1) // ATTENTION_BLOCK_QUERIES
        self.kernel(qkv, embedding, logits, frame_count).launch(
            grid=[blocks, qkv.shape[0] * self.head_count, 1], block=[DISTANCE_THREADS, 1, 1], stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, qkv, embedding, logits, frame_count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        block, batch_head, _ = cute.arch.block_idx()
        head_size: cutlass.Constexpr = self.head_size
        distances: cutlass.Constexpr = self.distances
        b = batch_head // self.head_count
        h = batch_head % self.head_count
        table = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((distances, head_size), stride=(head_size, 1)), byte_alignment=16
        )
        for k in cutlass.range_constexpr(-(-(distances * head_size) // DISTANCE_THREADS)):
            e = tidx + k * DISTANCE_THREADS
            if e < distances * head_size:
                table[e // head_size, e % head_size] = embedding[e // head_size, e % head_size].to(Float32)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        query_index = block * ATTENTION_BLOCK_QUERIES + tidx % ATTENTION_BLOCK_QUERIES
        group = tidx // ATTENTION_BLOCK_QUERIES
        if query_index < frame_count:
            query = cute.make_rmem_tensor((head_size,), Float32)
            for d in cutlass.range_constexpr(head_size):
                query[d] = qkv[b, query_index, h * head_size + d].to(Float32)
            for k in cutlass.range_constexpr(-(-distances // self.groups)):
                r = group + k * self.groups
                if r < distances:
                    accumulator = Float32(0.0)
                    for d in cutlass.range_constexpr(head_size):
                        accumulator = accumulator + query[d] * table[r, d]
                    logits[b, h, query_index, r] = accumulator.to(BFloat16)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_distance_logits(head_count: int, head_size: int, distances: int, padded_distances: int):
    bf = BFloat16
    return common.compile(
        DistanceLogits(head_count, head_size, distances),
        common.fake(bf, (None, None, 3 * head_count * head_size), 8),
        common.fake(bf, (distances, head_size), 8),
        common.fake(bf, (None, head_count, None, padded_distances), 8),
        Int32(0),
        common.fake_stream(),
    )


@functools.cache
def _relative_key_score_mod(left_distances: int, right_distances: int, scaling: float):
    """FA4 score_mod adding scaling * logits[b, h, i, clamp(j - i, -LEFT, RIGHT) + LEFT] to the scaled scores."""

    @cute.jit
    def score_mod(score, batch_index, head_index, q_idx, kv_idx, seqlen_info, aux_tensors):
        logits = aux_tensors[0]
        b = cute.make_rmem_tensor(1, Int32)
        b.store(batch_index)
        h = cute.make_rmem_tensor(1, Int32)
        h.store(head_index)
        q = cute.make_rmem_tensor(1, Int32)
        q.store(q_idx)
        k = cute.make_rmem_tensor(1, Int32)
        k.store(kv_idx)
        distance = cutlass.min(cutlass.max(k[0] - q[0], -left_distances), right_distances) + left_distances
        bias = cute.make_rmem_tensor(1, Float32)
        bias[0] = logits[b[0], h[0], q[0], distance].to(Float32) * Float32(scaling)
        return score + bias.load()

    return score_mod


def relative_key_attention(
    query_key_value_states: torch.Tensor,
    distance_embedding: torch.Tensor,
    output: torch.Tensor,
    scaling: float,
    head_count: int,
    head_size: int,
    left_distances: int,
    right_distances: int,
) -> torch.Tensor:
    """Softmax((q k^T + bias) * scaling) v of fused (B, frames, 3 * hidden) projections into the (B, frames, hidden)
    output; the bias of query i and key j is the query's bfloat16 dot product with the distance embedding at
    clamp(j - i, -LEFT, RIGHT)."""
    from flash_attn.cute.interface import _flash_attn_fwd

    batch_size, frame_count, fused = query_key_value_states.shape
    hidden = head_count * head_size
    distances = left_distances + right_distances + 1
    assert fused == 3 * hidden and distance_embedding.shape == (distances, head_size), (
        query_key_value_states.shape,
        distance_embedding.shape,
    )
    assert query_key_value_states.is_contiguous() and output.is_contiguous()
    padded = -(-distances // DISTANCE_ROW_ALIGN) * DISTANCE_ROW_ALIGN
    logits = torch.empty(
        (batch_size, head_count, frame_count, padded), dtype=torch.bfloat16, device=query_key_value_states.device
    )
    _compile_distance_logits(head_count, head_size, distances, padded)(
        query_key_value_states, distance_embedding, logits, frame_count
    )
    query, key, value = (
        query_key_value_states[..., i * hidden : (i + 1) * hidden].view(batch_size, frame_count, head_count, head_size)
        for i in range(3)
    )
    _flash_attn_fwd(
        query,
        key,
        value,
        softmax_scale=scaling,
        score_mod=_relative_key_score_mod(left_distances, right_distances, float(scaling)),
        aux_tensors=[logits],
        out=output.view(batch_size, frame_count, head_count, head_size),
    )
    return output


# ----------------------------------------------------------------------------- gated causal depthwise conv
class GatedCausalDepthwiseConvolution:
    """Causal depthwise convolution of GLU(projected) for one (frame block, channel block, batch).

    The block's GLU window, its frames and the KERNEL_SIZE - 1 before them, is loaded once and rounded to the input
    dtype in shared memory; each tap reads its shifted frames from it. Thread t owns channel t % 64 and 16 frames.
    """

    def __init__(self, channels: int, kernel_size: int):
        assert channels % CONVOLUTION_BLOCK_CHANNELS == 0
        self.channels = channels
        self.kernel_size = kernel_size
        self.window = CONVOLUTION_BLOCK_FRAMES + kernel_size - 1
        self.frame_groups = CONVOLUTION_THREADS // CONVOLUTION_BLOCK_CHANNELS
        self.frames_per_thread = CONVOLUTION_BLOCK_FRAMES // self.frame_groups

    @cute.jit
    def __call__(self, projected, weight, output, frame_count: Int32, stream):
        blocks = (frame_count + CONVOLUTION_BLOCK_FRAMES - 1) // CONVOLUTION_BLOCK_FRAMES
        self.kernel(projected, weight, output, frame_count).launch(
            grid=[blocks, self.channels // CONVOLUTION_BLOCK_CHANNELS, projected.shape[0]],
            block=[CONVOLUTION_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, projected, weight, output, frame_count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        block, channel_block, b = cute.arch.block_idx()
        window_frames: cutlass.Constexpr = self.window
        kernel_size: cutlass.Constexpr = self.kernel_size
        block_channels: cutlass.Constexpr = CONVOLUTION_BLOCK_CHANNELS
        window = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((window_frames, block_channels), stride=(block_channels, 1)),
            byte_alignment=16,
        )
        channel = tidx % block_channels
        global_channel = channel_block * block_channels + channel
        taps = cute.make_rmem_tensor((kernel_size,), Float32)
        for tap in cutlass.range_constexpr(kernel_size):
            taps[tap] = weight[global_channel, tap].to(Float32)
        cute.arch.griddepcontrol_wait()
        frame_start = block * CONVOLUTION_BLOCK_FRAMES
        for k in cutlass.range_constexpr(-(-(window_frames * block_channels) // CONVOLUTION_THREADS)):
            e = tidx + k * CONVOLUTION_THREADS
            if e < window_frames * block_channels:
                row = e // block_channels
                c = channel_block * block_channels + e % block_channels
                source = frame_start - (kernel_size - 1) + row
                gated = Float32(0.0)
                if source >= 0:
                    if source < frame_count:
                        gate = projected[b, source, self.channels + c].to(Float32)
                        gated = (
                            projected[b, source, c].to(Float32)
                            * div_full(Float32(1.0), Float32(1.0) + exp_approx(-gate))
                        ).to(BFloat16).to(Float32)
                window[row, e % block_channels] = gated
        cute.arch.sync_threads()
        first = (tidx // block_channels) * self.frames_per_thread
        accumulator = cute.make_rmem_tensor((self.frames_per_thread,), Float32)
        accumulator.fill(0.0)
        for tap in cutlass.range_constexpr(kernel_size):
            for i in cutlass.range_constexpr(self.frames_per_thread):
                accumulator[i] = accumulator[i] + window[first + i + tap, channel] * taps[tap]
        for i in cutlass.range_constexpr(self.frames_per_thread):
            frame = frame_start + first + i
            if frame < frame_count:
                output[b, frame, global_channel] = accumulator[i].to(BFloat16)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_convolution(channels: int, kernel_size: int, weight_dtype: torch.dtype):
    bf = BFloat16
    return common.compile(
        GatedCausalDepthwiseConvolution(channels, kernel_size),
        common.fake(bf, (None, None, 2 * channels), 8),
        common.fake(common.DTYPES[weight_dtype], (channels, kernel_size), 1),
        common.fake(bf, (None, None, channels), 8),
        Int32(0),
        common.fake_stream(),
    )


def gated_causal_depthwise_convolution(
    projected: torch.Tensor, weight: torch.Tensor, output: torch.Tensor
) -> torch.Tensor:
    """Causal depthwise convolution (weight (C, 1, K)) of GLU(projected (B, T, 2C)) into output (B, T, C)."""
    batch_size, frame_count, double_channels = projected.shape
    channels, _, kernel_size = weight.shape
    assert double_channels == 2 * channels and output.shape == (batch_size, frame_count, channels)
    assert projected.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
    _compile_convolution(channels, kernel_size, weight.dtype)(
        projected.contiguous(), weight.reshape(channels, kernel_size), output, frame_count
    )
    return output
