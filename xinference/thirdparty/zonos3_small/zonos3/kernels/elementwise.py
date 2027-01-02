"""Row-wise elementwise kernels (``pair_silu_mul``, ``gather_rows``) and the row helpers the
other per-row kernels of this package share (vector copy atoms, block reductions, thread counts).

Every kernel here runs one CTA per row; a thread owns 16-byte vectors ``tidx + i·threads``.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.memory import SmemAllocator

from . import common

MAX_THREADS = 512


def row_threads(vectors: int) -> tuple[int, int]:
    """(threads, iterations) for a row of ``vectors`` 16-byte vectors: whole warps, ≤ 512 threads."""
    threads = min(MAX_THREADS, -(-vectors // 32) * 32)
    return threads, -(-vectors // threads)


def copy_atom(dtype, elems: int, streaming: bool = False):
    """Global↔register copy of ``elems`` contiguous elements (weights stream past L1/L2 reuse)."""
    mode = cute.nvgpu.LoadCacheMode.STREAMING if streaming else cute.nvgpu.LoadCacheMode.ALWAYS
    return cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(), dtype, num_bits_per_copy=elems * dtype.width, load_cache_mode=mode
    )


def store_atom(dtype, elems: int):
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=elems * dtype.width)


def reduction_buffer(slots: int, warps: int):
    """Shared fp32 buffer ``[slots, warps]``; each ``block_sum`` uses its own slot (one barrier each)."""
    return SmemAllocator().allocate_tensor(
        Float32, cute.make_layout((slots, warps), stride=(warps, 1)), byte_alignment=16
    )


@cute.jit
def block_sum(val: Float32, buf: cute.Tensor, slot: cutlass.Constexpr, warps: cutlass.Constexpr) -> Float32:
    """Sum of ``val`` over the CTA, returned to every thread."""
    val = cute.arch.warp_reduction_sum(val)
    warp = cute.arch.warp_idx()  # warp-collective: keep it out of the lane-0 branch
    if cute.arch.lane_idx() == 0:
        buf[slot, warp] = val
    cute.arch.sync_threads()
    total = Float32(0.0)
    for w in cutlass.range_constexpr(warps):
        total += buf[slot, w]
    return total


@cute.jit
def silu(x: Float32) -> Float32:
    return x / (Float32(1.0) + cute.math.exp(-x))


# ------------------------------------------------------------------------------------------- pair_silu_mul
class PairSiluMul:
    """``out[n, i] = x[n, 2i]·silu(x[n, 2i+1])``; one CTA per row, 8 outputs per vector."""

    def __init__(self, hidden: int):
        assert hidden % 8 == 0
        self.hidden = hidden
        self.nv = hidden // 8
        self.threads, self.iters = row_threads(self.nv)

    @cute.jit
    def __call__(self, x: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(x, out).launch(
            grid=[x.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, out: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        bf = cutlass.BFloat16
        ld = copy_atom(bf, 8)
        st = store_atom(bf, 8)
        src = cute.zipped_divide(x[n, None], (8,))
        dst = cute.zipped_divide(out[n, None], (8,))
        a = cute.make_rmem_tensor((8, 2), bf)  # (element, half): x index 16v + 8·half + element
        r = cute.make_rmem_tensor((8,), Float32)
        o = cute.make_rmem_tensor((8,), bf)
        cute.arch.griddepcontrol_wait()
        for i in cutlass.range_constexpr(self.iters):
            v = tidx + i * self.threads
            if v < self.nv:
                cute.copy(ld, src[None, 2 * v], a[None, 0])
                cute.copy(ld, src[None, 2 * v + 1], a[None, 1])
                for j in cutlass.range_constexpr(8):
                    u = a[2 * (j % 4), j // 4].to(Float32)
                    g = a[2 * (j % 4) + 1, j // 4].to(Float32)
                    r[j] = u * silu(g)
                o.store(r.load().to(bf))
                cute.copy(st, o, dst[None, v])
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_pair_silu_mul(hidden: int):
    bf = cutlass.BFloat16
    return common.compile(
        PairSiluMul(hidden),
        common.fake(bf, (None, 2 * hidden), 8),
        common.fake(bf, (None, hidden), 8),
        common.fake_stream(),
    )


def pair_silu_mul(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[n, i] = x[n, 2i]·silu(x[n, 2i+1])`` (bf16 in/out, fp32 math)."""
    n, h = out.shape
    assert x.dtype == out.dtype == torch.bfloat16 and x.shape == (n, 2 * h)
    if n:
        _compile_pair_silu_mul(h)(x, out)
    return out


# ------------------------------------------------------------------------------------------- gather_rows
class GatherRows:
    """``out[m] = src[index[m]]``; one CTA per output row."""

    def __init__(self, dtype, cols: int):
        self.dtype = dtype
        self.vec = math.gcd(128 // dtype.width, cols)
        self.nv = cols // self.vec
        self.threads, self.iters = row_threads(self.nv)

    @cute.jit
    def __call__(self, src: cute.Tensor, index: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(src, index, out).launch(
            grid=[out.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, src: cute.Tensor, index: cute.Tensor, out: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        ld = copy_atom(self.dtype, self.vec)
        st = store_atom(self.dtype, self.vec)
        frag = cute.make_rmem_tensor((self.vec,), self.dtype)
        cute.arch.griddepcontrol_wait()
        row = index[m]
        s = cute.zipped_divide(src[row, None], (self.vec,))
        d = cute.zipped_divide(out[m, None], (self.vec,))
        for i in cutlass.range_constexpr(self.iters):
            v = tidx + i * self.threads
            if v < self.nv:
                cute.copy(ld, s[None, v], frag)
                cute.copy(st, frag, d[None, v])
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_gather_rows(dtype: torch.dtype, cols: int):
    cdt = common.DTYPES[dtype]
    kernel = GatherRows(cdt, cols)
    return common.compile(
        kernel,
        common.fake(cdt, (None, cols), kernel.vec),
        common.fake(Int32, (None,)),
        common.fake(cdt, (None, cols), kernel.vec),
        common.fake_stream(),
    )


def gather_rows(src: torch.Tensor, index: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[m] = src[index[m]]`` for bf16 or fp32 rows."""
    assert src.dtype == out.dtype and src.dtype in (torch.bfloat16, torch.float32)
    assert index.dtype == torch.int32 and out.shape == (index.shape[0], src.shape[1])
    if out.shape[0]:
        _compile_gather_rows(src.dtype, src.shape[1])(src, index, out)
    return out
