# SPDX-License-Identifier: Apache-2.0
# Vendored from sglang-omni (zyphra_routes, 2026-11-03): sglang_omni/models/zonos3/components/codec_kernels.py;
# changes: the Triton kernels are rewritten in CuTe DSL (one class per original, same host-wrapper signatures,
# launch grids and rounding points), the sglang platform check is replaced by the tensor device check.
"""CuTe DSL kernels shared by the Zonos3 codec modules: transformer elementwise chains and the quantizers' nearest-code search.

Each kernel rounds exactly where the eager chain rounds (explicit round-to-nearest PTX arithmetic, no contraction into
fused multiply-adds where the Triton originals disabled it), so its outputs match the eager ops bit for bit.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator

from zonos3.kernels import common

# F.normalize's default floor on the norm.
NORMALIZE_EPSILON = 1e-12
# note (zhaochenyang20): one program per frame scanning all 4096 entries with 8 warps found a 4.8 s reference's codes in 3.9 us per codebook on one H100; frame blocks rescanned the codebook in serial chunks and ran 5-20 us.
NEAREST_CODE_WARPS = 8
ROW_THREADS = 256


# ------------------------------------------------------------------------------------------ exact float32 arithmetic
def _f32(value, loc, ip):
    return Float32(value).ir_value(loc=loc, ip=ip)


def _asm(ptx: str, constraints: str, args) -> Float32:
    return Float32(llvm.inline_asm(T.f32(), args, ptx, constraints, has_side_effects=False, is_align_stack=False))


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _asm("mul.rn.f32 $0, $1, $2;", "=f,f,f", [_f32(a, loc, ip), _f32(b, loc, ip)])


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _asm("add.rn.f32 $0, $1, $2;", "=f,f,f", [_f32(a, loc, ip), _f32(b, loc, ip)])


@dsl_user_op
def sub_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _asm("sub.rn.f32 $0, $1, $2;", "=f,f,f", [_f32(a, loc, ip), _f32(b, loc, ip)])


@dsl_user_op
def div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _asm("div.rn.f32 $0, $1, $2;", "=f,f,f", [_f32(a, loc, ip), _f32(b, loc, ip)])


@dsl_user_op
def div_full(a, b, *, loc=None, ip=None) -> Float32:
    """Triton's float32 ``/``."""
    return _asm("div.full.f32 $0, $1, $2;", "=f,f,f", [_f32(a, loc, ip), _f32(b, loc, ip)])


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None) -> Float32:
    return _asm("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [_f32(a, loc, ip), _f32(b, loc, ip), _f32(c, loc, ip)])


@dsl_user_op
def sqrt_rn(a, *, loc=None, ip=None) -> Float32:
    return _asm("sqrt.rn.f32 $0, $1;", "=f,f", [_f32(a, loc, ip)])


@dsl_user_op
def rsqrt_approx(a, *, loc=None, ip=None) -> Float32:
    """libdevice ``rsqrt`` (``__nv_rsqrtf`` without flush-to-zero)."""
    return _asm("rsqrt.approx.f32 $0, $1;", "=f,f", [_f32(a, loc, ip)])


@cute.jit
def block_sum(value: Float32, buffer: cute.Tensor, slot: cutlass.Constexpr, warps: cutlass.Constexpr) -> Float32:
    """Sum of ``value`` over the CTA, returned to every thread; ``buffer[slot]`` holds one partial per warp."""
    value = cute.arch.warp_reduction_sum(value)
    # warp_idx() is a full-warp shuffle: read it outside the lane-0 branch.
    warp_index = cute.arch.warp_idx()
    if cute.arch.lane_idx() == 0:
        buffer[slot, warp_index] = value
    cute.arch.sync_threads()
    total = Float32(0.0)
    for warp in cutlass.range_constexpr(warps):
        total += buffer[slot, warp]
    return total


def row_threads(channels: int) -> tuple[int, int]:
    """(threads, iterations) of a one-CTA-per-row kernel over ``channels`` scalar channels."""
    threads = min(ROW_THREADS, -(-channels // 32) * 32)
    return threads, -(-channels // threads)


def is_kernel_device(tensor: torch.Tensor) -> bool:
    """The CuTe DSL kernels run on the SM90 CUDA devices they are compiled for."""
    return tensor.is_cuda and torch.cuda.get_device_capability(tensor.device)[0] == 9


# ------------------------------------------------------------------------------------------------ rotary_states
class RotaryStates:
    """One (batch, frame) row of the query, key or value projection into its (B, H, state frames, head) states.

    Grid (batch * frames, 3). A batch row's rotary tables start rotary_batch_frames frames after the previous row's: 0
    when the batch shares them.
    """

    def __init__(self, projection_dtype, states_dtype, model_dimension: int, head_dimension: int):
        assert model_dimension % head_dimension == 0 and head_dimension % 2 == 0
        self.projection_dtype = projection_dtype
        self.states_dtype = states_dtype
        self.model_dimension = model_dimension
        self.head_dimension = head_dimension
        self.head_count = model_dimension // head_dimension
        self.threads, self.iterations = row_threads(model_dimension)

    @cute.jit
    def __call__(
        self,
        query_key_value: cute.Tensor,
        rotary_cos: cute.Tensor,
        rotary_signed_sin: cute.Tensor,
        states: cute.Tensor,
        batch_size: Int32,
        frame_count: Int32,
        state_frames: Int32,
        leading_frames: Int32,
        rotary_batch_frames: Int32,
        stream,
    ):
        self.kernel(
            query_key_value, rotary_cos, rotary_signed_sin, states,
            batch_size, frame_count, state_frames, leading_frames, rotary_batch_frames,
        ).launch(grid=[batch_size * frame_count, 3, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        query_key_value: cute.Tensor,
        rotary_cos: cute.Tensor,
        rotary_signed_sin: cute.Tensor,
        states: cute.Tensor,
        batch_size: Int32,
        frame_count: Int32,
        state_frames: Int32,
        leading_frames: Int32,
        rotary_batch_frames: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, projection_index, _ = cute.arch.block_idx()
        model_dimension: cutlass.Constexpr = self.model_dimension
        head_dimension: cutlass.Constexpr = self.head_dimension
        batch_index = row // frame_count
        frame = row - batch_index * frame_count
        cute.arch.griddepcontrol_wait()
        for iteration in cutlass.range_constexpr(self.iterations):
            channel = tidx + iteration * self.threads
            if channel < model_dimension:
                head = channel // head_dimension
                head_channel = channel - head * head_dimension
                value = Float32(query_key_value[row, projection_index * model_dimension + channel])
                if projection_index < 2:
                    partner = Float32(query_key_value[row, projection_index * model_dimension + (channel ^ 1)])
                    rotary_offset = (batch_index * rotary_batch_frames + frame) * head_dimension + head_channel
                    value = add_rn(
                        mul_rn(value, rotary_cos[rotary_offset]),
                        mul_rn(partner, rotary_signed_sin[rotary_offset]),
                    )
                head_row = (projection_index * batch_size + batch_index) * self.head_count + head
                states[(head_row * state_frames + leading_frames + frame) * head_dimension + head_channel] = (
                    value.to(self.states_dtype)
                )
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_rotary_states(projection_dtype, states_dtype, model_dimension: int, head_dimension: int):
    projection = common.DTYPES[projection_dtype]
    state = common.DTYPES[states_dtype]
    return common.compile(
        RotaryStates(projection, state, model_dimension, head_dimension),
        common.fake(projection, (None, 3 * model_dimension)),
        common.fake(Float32, (None,)),
        common.fake(Float32, (None,)),
        common.fake(state, (None,)),
        Int32(1), Int32(1), Int32(1), Int32(0), Int32(0),
        common.fake_stream(),
    )


def write_rotary_states(
    query_key_value: torch.Tensor,
    rotary_cos: torch.Tensor,
    rotary_signed_sin: torch.Tensor,
    states: torch.Tensor,
    leading_frames: int,
) -> None:
    """Write (B, T, 3 * D) projections into frames [leading_frames, leading_frames + T) of (3, B, H, frames, head) states.

    Query and key are rotated in float32: each channel times rotary_cos plus its (real, imaginary) partner channel times rotary_signed_sin, tables of (T, head) shared by the batch or (B, 1, T, head) per batch row; the three are then copied into the states' dtype.
    """
    batch_size, frame_count, _ = query_key_value.shape
    _, _, head_count, state_frames, head_dimension = states.shape
    if is_kernel_device(query_key_value):
        # note (zhaochenyang20): one kernel instead of six per layer; with the fused residual adds a 4.8 s reference's 80 encoder transformer layers run in 6.5 ms instead of 8.8 ms on one H100, bit for bit.
        assert query_key_value.is_contiguous() and states.is_contiguous()
        assert states.numel() < 2**31
        if rotary_cos.dim() == 2:
            rotary_batch_frames = 0
        else:
            assert rotary_cos.shape == (batch_size, 1, frame_count, head_dimension)
            rotary_batch_frames = frame_count
        if batch_size * frame_count == 0:
            return
        model_dimension = head_count * head_dimension
        _compile_rotary_states(query_key_value.dtype, states.dtype, model_dimension, head_dimension)(
            query_key_value.view(-1, 3 * model_dimension),
            rotary_cos.contiguous().view(-1),
            rotary_signed_sin.contiguous().view(-1),
            states.view(-1),
            batch_size,
            frame_count,
            state_frames,
            leading_frames,
            rotary_batch_frames,
        )
    else:
        query_key_value = query_key_value.view(
            batch_size, frame_count, 3, head_count, head_dimension
        ).permute(2, 0, 3, 1, 4)
        query_key = query_key_value[:2]
        rotated_query_key = torch.empty(
            query_key.shape, dtype=torch.float32, device=query_key.device
        )
        torch.mul(query_key, rotary_cos, out=rotated_query_key)
        rotated_query_key.add_(
            query_key.unflatten(-1, (head_dimension // 2, 2)).flip(-1).flatten(-2)
            * rotary_signed_sin
        )
        frame_states = states[:, :, :, leading_frames : leading_frames + frame_count]
        frame_states[:2].copy_(rotated_query_key)
        frame_states[2].copy_(query_key_value[2])


# ---------------------------------------------------------------------------------------------- scaled_residual
class ScaledResidual:
    """One row of hidden_states + update * scale, the product rounded to the product dtype as eager type promotion does."""

    def __init__(self, hidden_dtype, update_dtype, scale_dtype, product_dtype, output_dtype, model_dimension: int):
        self.hidden_dtype = hidden_dtype
        self.update_dtype = update_dtype
        self.scale_dtype = scale_dtype
        self.product_dtype = product_dtype
        self.output_dtype = output_dtype
        self.model_dimension = model_dimension
        self.threads, self.iterations = row_threads(model_dimension)

    @cute.jit
    def __call__(self, hidden_states: cute.Tensor, update: cute.Tensor, scale: cute.Tensor, output: cute.Tensor, stream):
        self.kernel(hidden_states, update, scale, output).launch(
            grid=[hidden_states.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, hidden_states: cute.Tensor, update: cute.Tensor, scale: cute.Tensor, output: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        model_dimension: cutlass.Constexpr = self.model_dimension
        scales = cute.make_rmem_tensor((self.iterations,), Float32)
        for iteration in cutlass.range_constexpr(self.iterations):
            channel = tidx + iteration * self.threads
            if channel < model_dimension:
                scales[iteration] = Float32(scale[channel])
        cute.arch.griddepcontrol_wait()
        for iteration in cutlass.range_constexpr(self.iterations):
            channel = tidx + iteration * self.threads
            if channel < model_dimension:
                product = Float32(
                    mul_rn(Float32(update[row, channel]), scales[iteration]).to(self.product_dtype)
                )
                output[row, channel] = add_rn(Float32(hidden_states[row, channel]), product).to(self.output_dtype)
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_scaled_residual(hidden_dtype, update_dtype, scale_dtype, product_dtype, output_dtype, model_dimension):
    dtypes = [common.DTYPES[d] for d in (hidden_dtype, update_dtype, scale_dtype, product_dtype, output_dtype)]
    return common.compile(
        ScaledResidual(*dtypes, model_dimension),
        common.fake(dtypes[0], (None, model_dimension)),
        common.fake(dtypes[1], (None, model_dimension)),
        common.fake(dtypes[2], (model_dimension,)),
        common.fake(dtypes[4], (None, model_dimension)),
        common.fake_stream(),
    )


def scaled_residual(
    hidden_states: torch.Tensor, update: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """hidden_states + update * scale for (..., D) states and a (D,) scale, in the eager ops' dtypes and rounding."""
    if is_kernel_device(hidden_states):
        product_dtype = torch.result_type(update, scale)
        hidden_states = hidden_states.contiguous()
        update = update.contiguous()
        output = torch.empty(
            hidden_states.shape,
            dtype=torch.promote_types(hidden_states.dtype, product_dtype),
            device=hidden_states.device,
        )
        model_dimension = hidden_states.shape[-1]
        if output.numel():
            _compile_scaled_residual(
                hidden_states.dtype, update.dtype, scale.dtype, product_dtype, output.dtype, model_dimension
            )(
                hidden_states.view(-1, model_dimension),
                update.view(-1, model_dimension),
                scale,
                output.view(-1, model_dimension),
            )
        return output
    else:
        return hidden_states + update * scale


# ------------------------------------------------------------------------------------------------ nearest_codes
class NearestCode:
    """One (frame, batch): the cosine nearest code of an 8-dimensional projection and its straight-through latent.

    The norm, square sum and dot products replay the eager reductions: four accumulators over elements i and i + 4
    combined in order, and one fused multiply-add chain per dot product. Each thread scans every NEAREST_CODE_WARPS *
    32-th entry; the lowest index wins ties, as argmax's left tie break does.
    """

    def __init__(self, codebook_size: int, epsilon: float):
        self.codebook_size = codebook_size
        self.epsilon = epsilon
        self.threads = NEAREST_CODE_WARPS * 32
        self.iterations = -(-codebook_size // self.threads)

    @cute.jit
    def __call__(
        self,
        projected: cute.Tensor,
        codebook_columns: cute.Tensor,
        codebook_squares: cute.Tensor,
        codebook: cute.Tensor,
        codes: cute.Tensor,
        straight_through: cute.Tensor,
        stream,
    ):
        self.kernel(projected, codebook_columns, codebook_squares, codebook, codes, straight_through).launch(
            grid=[projected.shape[2], projected.shape[0], 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        projected: cute.Tensor,
        codebook_columns: cute.Tensor,
        codebook_squares: cute.Tensor,
        codebook: cute.Tensor,
        codes: cute.Tensor,
        straight_through: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        frame, batch_index, _ = cute.arch.block_idx()
        codebook_size: cutlass.Constexpr = self.codebook_size
        warps: cutlass.Constexpr = NEAREST_CODE_WARPS
        cute.arch.griddepcontrol_wait()
        x = cute.make_rmem_tensor((8,), Float32)
        q = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            x[i] = Float32(projected[batch_index, i, frame])
        norm_squared = add_rn(
            add_rn(
                add_rn(
                    fma_rn(x[4], x[4], mul_rn(x[0], x[0])),
                    fma_rn(x[5], x[5], mul_rn(x[1], x[1])),
                ),
                fma_rn(x[6], x[6], mul_rn(x[2], x[2])),
            ),
            fma_rn(x[7], x[7], mul_rn(x[3], x[3])),
        )
        denominator = cute.arch.fmax(sqrt_rn(norm_squared), Float32(self.epsilon))
        for i in cutlass.range_constexpr(8):
            q[i] = div_rn(x[i], denominator)
        query_squares = add_rn(
            add_rn(
                add_rn(
                    add_rn(mul_rn(q[0], q[0]), mul_rn(q[4], q[4])),
                    add_rn(mul_rn(q[1], q[1]), mul_rn(q[5], q[5])),
                ),
                add_rn(mul_rn(q[2], q[2]), mul_rn(q[6], q[6])),
            ),
            add_rn(mul_rn(q[3], q[3]), mul_rn(q[7], q[7])),
        )
        best_distance = Float32(float("inf"))
        best_code = Int32(codebook_size)
        for iteration in cutlass.range_constexpr(self.iterations):
            entry = tidx + iteration * self.threads
            if entry < codebook_size:
                dot = mul_rn(mul_rn(Float32(2.0), q[0]), codebook_columns[0, entry])
                for i in cutlass.range_constexpr(1, 8):
                    dot = fma_rn(mul_rn(Float32(2.0), q[i]), codebook_columns[i, entry], dot)
                distance = add_rn(sub_rn(query_squares, dot), codebook_squares[entry])
                if distance < best_distance:
                    best_distance = distance
                    best_code = entry
        for offset in cutlass.range_constexpr(5):
            other_distance = cute.arch.shuffle_sync_bfly(best_distance, offset=16 >> offset)
            other_code = cute.arch.shuffle_sync_bfly(best_code, offset=16 >> offset)
            if (other_distance < best_distance) | ((other_distance == best_distance) & (other_code < best_code)):
                best_distance = other_distance
                best_code = other_code
        smem = SmemAllocator()
        distances = smem.allocate_tensor(Float32, cute.make_layout((warps,)), byte_alignment=16)
        indices = smem.allocate_tensor(Int32, cute.make_layout((warps,)), byte_alignment=16)
        warp_index = cute.arch.warp_idx()
        if cute.arch.lane_idx() == 0:
            distances[warp_index] = best_distance
            indices[warp_index] = best_code
        cute.arch.sync_threads()
        if tidx == 0:
            best_distance = distances[0]
            best_code = indices[0]
            for warp in cutlass.range_constexpr(1, warps):
                if (distances[warp] < best_distance) | (
                    (distances[warp] == best_distance) & (indices[warp] < best_code)
                ):
                    best_distance = distances[warp]
                    best_code = indices[warp]
            codes[batch_index, frame] = Int64(best_code)
            for i in cutlass.range_constexpr(8):
                straight_through[batch_index, i, frame] = add_rn(x[i], sub_rn(codebook[best_code, i], x[i]))
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_nearest_code(codebook_size: int, epsilon: float):
    return common.compile(
        NearestCode(codebook_size, epsilon),
        common.fake(Float32, (None, 8, None)),
        common.fake(Float32, (8, codebook_size)),
        common.fake(Float32, (codebook_size,)),
        common.fake(Float32, (codebook_size, 8)),
        common.fake(Int64, (None, None)),
        common.fake(Float32, (None, 8, None)),
        common.fake_stream(),
    )


def nearest_codes(
    projected: torch.Tensor,
    codebook_columns: torch.Tensor,
    codebook_squares: torch.Tensor,
    codebook: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T) cosine nearest codes of (B, 8, T) float32 projections and their (B, 8, T) straight-through latents projected + (selected - projected).

    codebook_columns is the (8, codebook size) transpose of the L2-normalized codebook and codebook_squares its squared entry norms; distances are |q|^2 - 2 q e + |e|^2 of the normalized projection q, as the eager chain computes them.
    """
    batch_size, codebook_dimension, frame_count = projected.shape
    codebook_size = codebook.shape[0]
    assert codebook_dimension == 8 and projected.dtype == torch.float32, projected.shape
    if is_kernel_device(projected):
        # note (zhaochenyang20): one kernel replaces the normalize, square-sum, matmul, distance, argmax, gather and straight-through kernels of each codebook; a 4.8 s reference's ten codebooks with the semantic head replayed in 0.43 ms instead of 0.90 ms on one H100, bit for bit.
        codes = torch.empty(
            (batch_size, frame_count), dtype=torch.int64, device=projected.device
        )
        straight_through = torch.empty(
            projected.shape, dtype=torch.float32, device=projected.device
        )
        if codes.numel():
            _compile_nearest_code(codebook_size, NORMALIZE_EPSILON)(
                projected.contiguous(),
                codebook_columns.contiguous(),
                codebook_squares.contiguous(),
                codebook.contiguous(),
                codes,
                straight_through,
            )
        return codes, straight_through
    else:
        queries = F.normalize(
            projected.transpose(1, 2).reshape(-1, codebook_dimension), dim=-1
        )
        squared_distances = (
            queries.pow(2).sum(1, keepdim=True)
            - 2 * queries @ codebook_columns
            + codebook_squares[None]
        )
        codes = (-squared_distances).argmax(1).view(batch_size, -1)
        selected_entries = F.embedding(codes, codebook).transpose(1, 2)
        return codes, projected + (selected_entries - projected)


__all__ = [
    "NORMALIZE_EPSILON",
    "add_rn",
    "block_sum",
    "div_full",
    "fma_rn",
    "is_kernel_device",
    "mul_rn",
    "nearest_codes",
    "row_threads",
    "rsqrt_approx",
    "scaled_residual",
    "sub_rn",
    "write_rotary_states",
]
