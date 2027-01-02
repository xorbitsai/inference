"""Global-attention layer kernels: ``attn_prep`` (QK RMSNorm, RoPE, paged K/V write, head gate),
``head_gate`` and ``attention`` (FA4 ``_flash_attn_fwd`` over the paged pool).

``raw`` columns = ``q (H·HD) | k (KVH·HD) | v (KVH·HD) | gate (H)``. One CTA per row; a group of
``HD/8`` threads owns one head of q, k or v, each thread 8 contiguous elements (4 RoPE pairs).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from flash_attn.cute.interface import _flash_attn_fwd

from . import common
from .elementwise import copy_atom, store_atom

SOFTMAX_SCALE = 128**-0.5


class AttnPrep:
    def __init__(self, n_heads: int, n_kv_heads: int, head_dim: int, page_size: int):
        assert head_dim % 8 == 0 and 32 % (head_dim // 8) == 0
        self.h, self.kvh, self.hd, self.page = n_heads, n_kv_heads, head_dim, page_size
        self.lanes = head_dim // 8  # threads per head
        self.groups = n_heads + 2 * n_kv_heads
        self.threads = self.groups * self.lanes
        assert self.threads % 32 == 0 and self.threads <= 1024 and n_heads <= self.threads
        # warps hold heads of one kind only, so the per-head shuffles never straddle kinds
        assert (n_heads * self.lanes) % 32 == 0 and (n_kv_heads * self.lanes) % 32 == 0

    @cute.jit
    def __call__(self, raw, temp_abs, rope, pos, slots, page_table, pool_k, pool_v, q, gate,
                 eps: Float32, stream):
        self.kernel(raw, temp_abs, rope, pos, slots, page_table, pool_k, pool_v, q, gate, eps).launch(
            grid=[raw.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, raw, temp_abs, rope, pos, slots, page_table, pool_k, pool_v, q, gate, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        bf = cutlass.BFloat16
        ld = copy_atom(bf, 8)
        st = store_atom(bf, 8)
        g = tidx // self.lanes  # head group: q heads, then k heads, then v heads
        lane = tidx % self.lanes
        frag = cute.make_rmem_tensor((8,), bf)
        x = cute.make_rmem_tensor((8,), Float32)

        scale = Float32(1.0)
        if g < self.h:
            scale = temp_abs[g]

        cute.arch.griddepcontrol_wait()
        src = cute.zipped_divide(raw[n, None], (8,))
        cute.copy(ld, src[None, g * self.lanes + lane], frag)
        x.store(frag.load().to(Float32))
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(8):
            ss += x[j] * x[j]
        ss = cute.arch.warp_reduction_sum(ss, threads_in_group=self.lanes)
        p = pos[n]
        if g < self.h + self.kvh:
            r = cute.math.rsqrt(ss / self.hd + eps) * scale
            for j in cutlass.range_constexpr(4):
                c = rope[p, lane * 4 + j, 0]
                s = rope[p, lane * 4 + j, 1]
                x0 = x[2 * j] * r
                x1 = x[2 * j + 1] * r
                x[2 * j] = x0 * c - x1 * s
                x[2 * j + 1] = x0 * s + x1 * c
        frag.store(x.load().to(bf))
        page = page_table[slots[n], p // self.page]
        off = p % self.page
        if g < self.h:
            cute.copy(st, frag, cute.zipped_divide(q[n, g, None], (8,))[None, lane])
        elif g < self.h + self.kvh:
            cute.copy(st, frag, cute.zipped_divide(pool_k[page, off, g - self.h, None], (8,))[None, lane])
        else:
            cute.copy(st, frag, cute.zipped_divide(pool_v[page, off, g - self.h - self.kvh, None], (8,))[None, lane])
        if tidx < self.h:
            z = raw[n, (self.h + 2 * self.kvh) * self.hd + tidx].to(Float32)
            gate[n, tidx] = Float32(1.0) / (Float32(1.0) + cute.math.exp(-z))
        cute.arch.griddepcontrol_launch_dependents()


class HeadGate:
    """``out[n, h·HD + d] = o[n, h, d]·gate[n, h]``."""

    def __init__(self, n_heads: int, head_dim: int):
        assert head_dim % 8 == 0
        self.h, self.hd = n_heads, head_dim
        self.lanes = head_dim // 8
        self.nv = n_heads * self.lanes
        self.threads = min(1024, -(-self.nv // 32) * 32)
        self.iters = -(-self.nv // self.threads)

    @cute.jit
    def __call__(self, o, gate, out, stream):
        self.kernel(o, gate, out).launch(
            grid=[o.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, o, gate, out):
        tidx, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        bf = cutlass.BFloat16
        ld = copy_atom(bf, 8)
        st = store_atom(bf, 8)
        frag = cute.make_rmem_tensor((8,), bf)
        cute.arch.griddepcontrol_wait()
        dst = cute.zipped_divide(out[n, None], (8,))
        for i in cutlass.range_constexpr(self.iters):
            v = tidx + i * self.threads
            if v < self.nv:
                h = v // self.lanes
                cute.copy(ld, cute.zipped_divide(o[n, h, None], (8,))[None, v % self.lanes], frag)
                frag.store((frag.load().to(Float32) * gate[n, h]).to(bf))
                cute.copy(st, frag, dst[None, v])
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_prep(n_heads: int, n_kv_heads: int, head_dim: int, page_size: int):
    bf = cutlass.BFloat16
    width = (n_heads + 2 * n_kv_heads) * head_dim + n_heads
    pool = lambda: common.fake(bf, (None, page_size, n_kv_heads, head_dim), 8)  # noqa: E731
    return common.compile(
        AttnPrep(n_heads, n_kv_heads, head_dim, page_size),
        common.fake(bf, (None, width), 8),
        common.fake(Float32, (n_heads,)),
        common.fake(Float32, (None, head_dim // 2, 2)),
        common.fake(Int32, (None,)),
        common.fake(Int32, (None,)),
        common.fake(Int32, (None, None)),
        pool(), pool(),
        common.fake(bf, (None, n_heads, head_dim), 8),
        common.fake(Float32, (None, n_heads)),
        Float32(0.0),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_gate(n_heads: int, head_dim: int):
    bf = cutlass.BFloat16
    return common.compile(
        HeadGate(n_heads, head_dim),
        common.fake(bf, (None, n_heads, head_dim), 8),
        common.fake(Float32, (None, n_heads)),
        common.fake(bf, (None, n_heads * head_dim), 8),
        common.fake_stream(),
    )


def attn_prep(raw: torch.Tensor, temp_abs: torch.Tensor, rope: torch.Tensor, pos: torch.Tensor,
              slots: torch.Tensor, page_table: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
              q: torch.Tensor, gate: torch.Tensor, eps: float = 1e-6) -> None:
    """Per row ``n``: ``q[n] = rope(rmsnorm(raw_q)·temp_abs[h], pos[n])``; ``rope(rmsnorm(raw_k))`` and
    ``raw_v`` written to pool row ``page_table[slots[n], pos[n] // page]``, offset ``pos[n] % page``;
    ``gate[n] = sigmoid(raw_gate)``. ``rope`` f32 ``[L, HD/2, 2]`` = (cos, sin) of interleaved pairs."""
    n, h, hd = q.shape
    _, page, kvh, _ = pool_k.shape
    assert raw.dtype == q.dtype == pool_k.dtype == pool_v.dtype == torch.bfloat16
    assert raw.shape == (n, (h + 2 * kvh) * hd + h) and pool_v.shape == pool_k.shape
    assert temp_abs.shape == (h,) and rope.shape[1:] == (hd // 2, 2) and gate.shape == (n, h)
    assert temp_abs.dtype == rope.dtype == gate.dtype == torch.float32
    assert pos.dtype == slots.dtype == page_table.dtype == torch.int32 and pos.shape == slots.shape == (n,)
    if n:
        _compile_prep(h, kvh, hd, page)(raw, temp_abs, rope, pos, slots, page_table, pool_k, pool_v, q, gate, eps)


def head_gate(o: torch.Tensor, gate: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[n] = (o[n, h]·gate[n, h]).flatten()`` (bf16 ``[N, H, HD]`` → ``[N, H·HD]``)."""
    n, h, hd = o.shape
    assert o.dtype == out.dtype == torch.bfloat16 and gate.dtype == torch.float32
    assert gate.shape == (n, h) and out.shape == (n, h * hd)
    if n:
        _compile_gate(h, hd)(o, gate, out)
    return out


def attention(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor, page_table: torch.Tensor,
              seqused_k: torch.Tensor, cu_seqlens_q: torch.Tensor | None = None,
              max_seqlen_q: int | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """Causal paged attention (end-aligned mask, GQA packed) with the new K/V rows already in the pool.

    Decode: ``q [B, 1, H, HD]``; prefill: ``q [N, H, HD]`` with ``cu_seqlens_q i32 [n+1]`` and
    ``max_seqlen_q``. ``page_table i32 [n, pages]`` = the batch's page rows; ``seqused_k i32 [n]`` =
    each sequence's length including its new rows. Returns ``out`` (allocated when not given).
    """
    return _flash_attn_fwd(
        q, pool_k, pool_v,
        cu_seqlens_q=cu_seqlens_q, seqused_k=seqused_k, max_seqlen_q=max_seqlen_q,
        page_table=page_table, softmax_scale=SOFTMAX_SCALE, causal=True, pack_gqa=True, out=out,
    )[0]
