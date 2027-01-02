# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (Zyphra zonos3 port): sglang_omni/models/zonos3/components/codec_encoder_kernels.py;
# changes: the Triton kernels are rewritten as CuTe DSL kernels (same grids, same rounding points); the
# round-to-nearest PTX helpers of codec_kernels replace libdevice's *_rn functions.
"""CuTe DSL kernels of the Zonos3 reference encoder's convolution stack: one kernel where the encoder runs fused,
the eager ops elsewhere.

Each kernel rounds exactly where the eager chain rounds, so the outputs match the eager ops.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.memory import SmemAllocator

from zonos3.codec.kernels.codec_kernels import add_rn, div_rn, mul_rn
from zonos3.kernels import common

SNAKE_EPSILON = 1e-9
# note (zhaochenyang20): a snake program covers this many (sample, channel) elements, 32 samples of 64 channels or 16
# of 128.
SNAKE_TILE_ELEMENTS = 2048
# note (zhaochenyang20): a full 300-frame lane's patch-down took 40.8 us with 32-frame blocks (one H100).
PATCH_DOWN_BLOCK_FRAMES = 32
# Triton's default 4 warps, the launch shape of the originals.
THREADS = 128


def bf16_round(x: Float32) -> Float32:
    return x.to(BFloat16).to(Float32)


# ------------------------------------------------------------------------------------------------ biased snake
class BiasedSnake:
    """One (batch row, block of output samples) over all channels: states = skip + (convolved + bias), each sum
    rounded to bfloat16, then x + sin(alpha x)^2 / (alpha + epsilon) in float32, left zero padded, in bfloat16.

    The skip, states and activation are (B, T, C) memory; the convolution output may have any strides.
    """

    def __init__(self, channels: int, has_skip: bool, keep_states: bool):
        assert SNAKE_TILE_ELEMENTS % channels == 0 and SNAKE_TILE_ELEMENTS % THREADS == 0
        self.channels = channels
        self.has_skip = has_skip
        self.keep_states = keep_states
        self.block_samples = SNAKE_TILE_ELEMENTS // channels
        self.per_thread = SNAKE_TILE_ELEMENTS // THREADS

    @cute.jit
    def __call__(self, convolved, bias, skip, alpha, states, activated, sample_count: Int32, left_padding: Int32,
                 stream):
        blocks = (left_padding + sample_count + self.block_samples - 1) // self.block_samples
        self.kernel(convolved, bias, skip, alpha, states, activated, sample_count, left_padding).launch(
            grid=[convolved.shape[0], blocks, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, convolved, bias, skip, alpha, states, activated, sample_count: Int32, left_padding: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        b, block, _ = cute.arch.block_idx()
        channels: cutlass.Constexpr = self.channels
        total = left_padding + sample_count
        cute.arch.griddepcontrol_wait()
        for k in cutlass.range_constexpr(self.per_thread):
            e = tidx + k * THREADS
            c = e % channels
            position = block * self.block_samples + e // channels
            if position < total:
                sample = position - left_padding
                activated_value = Float32(0.0)
                if sample >= 0:
                    x = bf16_round(add_rn(convolved[b, c, sample].to(Float32), bias[c].to(Float32)))
                    if const_expr(self.has_skip):
                        x = bf16_round(add_rn(skip[b, sample, c].to(Float32), x))
                    if const_expr(self.keep_states):
                        states[b, sample, c] = x.to(BFloat16)
                    a = alpha[c].to(Float32)
                    inverse_alpha = div_rn(Float32(1.0), add_rn(a, Float32(SNAKE_EPSILON)))
                    sine = cute.math.sin(mul_rn(a, x), fastmath=False)
                    activated_value = add_rn(x, mul_rn(inverse_alpha, mul_rn(sine, sine)))
                activated[b, position, c] = activated_value.to(BFloat16)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_snake(channels: int, has_skip: bool, keep_states: bool, bias_dtype: torch.dtype,
                   alpha_dtype: torch.dtype):
    bf = BFloat16
    btc = lambda: common.fake(bf, (None, None, channels), 1)  # noqa: E731
    return common.compile(
        BiasedSnake(channels, has_skip, keep_states),
        common.fake(bf, (None, channels, None), 1, leading_dim=None),
        common.fake(common.DTYPES[bias_dtype], (channels,), 1),
        btc(),
        common.fake(common.DTYPES[alpha_dtype], (channels,), 1),
        btc(),
        btc(),
        Int32(0),
        Int32(0),
        common.fake_stream(),
    )


def biased_snake(
    convolved: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    left_padding: int,
    skip_states: torch.Tensor | None,
    should_keep_states: bool,
    uses_fused_encoder: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The states skip_states + (convolved + bias) of a (B, C, T) bias-free convolution and a (C,) bias, and their
    snake with a (1, C, 1) alpha, zero padded on the left by left_padding samples; the states come back only when
    kept.

    Each sum rounds to the convolution's dtype as the eager bias and skip adds do. When the encoder runs fused the
    states and the activation are bfloat16 (B, C, T) views of (B, T, C) memory, which the next channels-last
    convolution reads without a transpose; otherwise the snake keeps the eager float32 result.
    """
    if uses_fused_encoder and convolved.dtype == torch.bfloat16:
        batch_size, channel_count, sample_count = convolved.shape
        assert skip_states is None or skip_states.stride(1) == 1, skip_states.stride()
        activated = torch.empty(
            (batch_size, left_padding + sample_count, channel_count), dtype=torch.bfloat16, device=convolved.device
        )
        states = (
            torch.empty((batch_size, sample_count, channel_count), dtype=torch.bfloat16, device=convolved.device)
            if should_keep_states
            else None
        )
        _compile_snake(channel_count, skip_states is not None, should_keep_states, bias.dtype, alpha.dtype)(
            convolved,
            bias,
            activated if skip_states is None else skip_states.transpose(1, 2),
            alpha.reshape(-1),
            activated if states is None else states,
            activated,
            sample_count,
            left_padding,
        )
        return (None if states is None else states.transpose(1, 2)), activated.transpose(1, 2)
    else:
        states = convolved + bias[:, None]
        if skip_states is None:
            pass
        else:
            states = skip_states + states
        periodic = torch.sin(alpha * states).pow(2)
        activated = F.pad(states + (alpha + SNAKE_EPSILON).reciprocal() * periodic, (left_padding, 0))
        return (states if should_keep_states else None), activated


# ------------------------------------------------------------------------------------------- biased patch-down
class BiasedPatchDown:
    """One (batch, patched frame block, phase): convolved + bias of (B, T, C) memory, rounded to bfloat16, stored
    at channel c * PATCH_SIZE + phase of the (B, C * p, T / p) output (staged through shared memory so both the
    load and the store are coalesced)."""

    def __init__(self, channels: int, patch_size: int):
        assert (PATCH_DOWN_BLOCK_FRAMES * channels) % THREADS == 0
        self.channels = channels
        self.patch_size = patch_size
        self.per_thread = PATCH_DOWN_BLOCK_FRAMES * channels // THREADS

    @cute.jit
    def __call__(self, convolved, bias, patched, patched_frame_count: Int32, stream):
        blocks = (patched_frame_count + PATCH_DOWN_BLOCK_FRAMES - 1) // PATCH_DOWN_BLOCK_FRAMES
        self.kernel(convolved, bias, patched, patched_frame_count).launch(
            grid=[convolved.shape[0], blocks, self.patch_size], block=[THREADS, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, convolved, bias, patched, patched_frame_count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        b, block, phase = cute.arch.block_idx()
        channels: cutlass.Constexpr = self.channels
        frames: cutlass.Constexpr = PATCH_DOWN_BLOCK_FRAMES
        tile = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((frames, channels), stride=(channels + 1, 1)), byte_alignment=16
        )
        cute.arch.griddepcontrol_wait()
        first = block * frames
        for k in cutlass.range_constexpr(self.per_thread):
            e = tidx + k * THREADS
            f = e // channels
            c = e % channels
            if first + f < patched_frame_count:
                tile[f, c] = bf16_round(
                    add_rn(
                        convolved[b, (first + f) * self.patch_size + phase, c].to(Float32), bias[c].to(Float32)
                    )
                )
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(self.per_thread):
            e = tidx + k * THREADS
            f = e % frames
            c = e // frames
            if first + f < patched_frame_count:
                patched[b, c * self.patch_size + phase, first + f] = tile[f, c].to(BFloat16)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_patch_down(channels: int, patch_size: int, bias_dtype: torch.dtype):
    bf = BFloat16
    return common.compile(
        BiasedPatchDown(channels, patch_size),
        common.fake(bf, (None, None, channels), 1),
        common.fake(common.DTYPES[bias_dtype], (channels,), 1),
        common.fake(bf, (None, channels * patch_size, None), 1),
        Int32(0),
        common.fake_stream(),
    )


def biased_patch_down(
    convolved: torch.Tensor,
    bias: torch.Tensor,
    patch_size: int,
    uses_fused_encoder: bool,
) -> torch.Tensor:
    """patch_down of a (B, C, T) bias-free convolution plus its (C,) bias, the sum rounded as the eager add; when
    the encoder runs fused the convolution is (B, T, C) memory."""
    if uses_fused_encoder and convolved.dtype == torch.bfloat16:
        batch_size, channel_count, sample_count = convolved.shape
        assert convolved.stride() == (sample_count * channel_count, 1, channel_count), convolved.stride()
        assert sample_count % patch_size == 0, (sample_count, patch_size)
        patched = torch.empty(
            (batch_size, channel_count * patch_size, sample_count // patch_size),
            dtype=torch.bfloat16,
            device=convolved.device,
        )
        _compile_patch_down(channel_count, patch_size, bias.dtype)(
            convolved.transpose(1, 2), bias, patched, sample_count // patch_size
        )
        return patched
    else:
        batch_size, channel_count, sample_count = convolved.shape
        states = (convolved + bias[:, None]).reshape(
            batch_size, channel_count, sample_count // patch_size, patch_size
        )
        return states.permute(0, 1, 3, 2).reshape(batch_size, channel_count * patch_size, sample_count // patch_size)
