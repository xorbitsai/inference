"""Block Attention Residuals: ``bank_store`` (store a completed block and its logits against every
query) and ``mix_norm`` (softmax mix of the stored blocks and the partial block, then RMSNorm).

Rule of the sglang-omni Zonos3 kernels: the logit of a source against query ``q`` is
``(source·q)·rsqrt(mean(source²)+eps)``, computed for stored blocks once at store time.
One CTA per row; a thread owns 8-element vectors of the row.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.memory import SmemAllocator

from . import common
from .elementwise import block_sum, copy_atom, reduction_buffer, row_threads, store_atom


class BankStore:
    """``bank[n, index] = x[n]``; ``bank_logits[n, index, q] = (x[n]·queries[q])·rsqrt(mean(x[n]²)+eps)``."""

    def __init__(self, dim: int, n_bank: int, n_queries: int):
        assert dim % 8 == 0
        self.dim, self.n_bank, self.n_queries = dim, n_bank, n_queries
        self.nv = dim // 8
        self.threads, self.iters = row_threads(self.nv)
        self.warps = self.threads // 32

    @cute.jit
    def __call__(self, x, bank, bank_logits, queries, index: Int32, eps: Float32, stream):
        self.kernel(x, bank, bank_logits, queries, index, eps).launch(
            grid=[x.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, x, bank, bank_logits, queries, index: Int32, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        bf = cutlass.BFloat16
        ld = copy_atom(bf, 8)
        ld_q = copy_atom(Float32, 4)
        st = store_atom(Float32, 4)
        buf = reduction_buffer(1, self.warps)
        xs = SmemAllocator().allocate_tensor(Float32, cute.make_layout((self.dim,)), byte_alignment=16)
        xs4 = cute.zipped_divide(xs, (4,))
        frag = cute.make_rmem_tensor((8,), bf)
        xf = cute.make_rmem_tensor((8,), Float32)
        xf4 = cute.zipped_divide(xf, (4,))

        cute.arch.griddepcontrol_wait()
        src = cute.zipped_divide(x[n, None], (8,))
        dst = cute.zipped_divide(bank[n, index, None], (4,))
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(self.iters):
            v = tidx + i * self.threads
            if v < self.nv:
                cute.copy(ld, src[None, v], frag)
                xf.store(frag.load().to(Float32))
                for j in cutlass.range_constexpr(8):
                    ss += xf[j] * xf[j]
                for h in cutlass.range_constexpr(2):
                    cute.copy(st, xf4[None, h], dst[None, 2 * v + h])
                    cute.autovec_copy(xf4[None, h], xs4[None, 2 * v + h])
        r = cute.math.rsqrt(block_sum(ss, buf, 0, self.warps) / self.dim + eps)  # barrier: xs complete

        # One warp per query; lanes stride over the row in 4-float vectors.
        nq4 = self.dim // 4
        q_it = -(-nq4 // 32)
        qf = cute.make_rmem_tensor((4,), Float32)
        xr = cute.make_rmem_tensor((4,), Float32)
        for q in cutlass.range(warp, self.n_queries, self.warps):
            qrow = cute.zipped_divide(queries[q, None], (4,))
            dot = Float32(0.0)
            for i in cutlass.range_constexpr(q_it):
                c = lane + 32 * i
                if c < nq4:
                    cute.copy(ld_q, qrow[None, c], qf)
                    cute.autovec_copy(xs4[None, c], xr)
                    for j in cutlass.range_constexpr(4):
                        dot += xr[j] * qf[j]
            dot = cute.arch.warp_reduction_sum(dot)
            if lane == 0:
                bank_logits[n, index, q] = dot * r
        cute.arch.griddepcontrol_launch_dependents()


class MixNorm:
    """Softmax mix of ``bank[n, :n_completed]`` and ``partial[n]`` with weights from the stored logits
    and the partial logit for query ``q_index``; then ``out = rmsnorm(mixed)·gain`` and optionally
    ``rstd[n] = rsqrt(mean(out²)+eps)`` on the rounded output."""

    def __init__(self, dim: int, n_bank: int, n_queries: int, has_rstd: bool):
        assert dim % 8 == 0
        self.dim, self.n_bank, self.n_queries, self.has_rstd = dim, n_bank, n_queries, has_rstd
        self.nv = dim // 8
        self.threads, self.iters = row_threads(self.nv)
        self.warps = self.threads // 32

    @cute.jit
    def __call__(self, partial, bank, bank_logits, queries, q_index: Int32, n_completed: Int32,
                 gain, out, rstd, eps: Float32, stream):
        self.kernel(partial, bank, bank_logits, queries, q_index, n_completed, gain, out, rstd, eps).launch(
            grid=[partial.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, partial, bank, bank_logits, queries, q_index: Int32, n_completed: Int32,
               gain, out, rstd, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        bf = cutlass.BFloat16
        ld = copy_atom(bf, 8)
        ld_f = copy_atom(Float32, 4)
        ld_w = copy_atom(Float32, 4, streaming=True)
        st = store_atom(bf, 8)
        buf = reduction_buffer(4, self.warps)
        it = self.iters
        # (element, iteration) register tiles; [None, i] is the vector of iteration i.
        qv = cute.make_rmem_tensor((8, it), Float32)
        gv = cute.make_rmem_tensor((8, it), Float32)
        acc = cute.make_rmem_tensor((8, it), Float32)
        tmp = cute.make_rmem_tensor((8,), Float32)
        tmp4 = cute.zipped_divide(tmp, (4,))
        frag = cute.make_rmem_tensor((8,), bf)
        qv.fill(0.0)
        gv.fill(0.0)
        acc.fill(0.0)

        # Weights first: this query row and the gain.
        qrow = cute.zipped_divide(queries[q_index, None], (4,))
        grow = cute.zipped_divide(gain, (4,))
        for i in cutlass.range_constexpr(it):
            v = tidx + i * self.threads
            if v < self.nv:
                for h in cutlass.range_constexpr(2):
                    cute.copy(ld_w, qrow[None, 2 * v + h], tmp4[None, h])
                qv[None, i].store(tmp.load())
                for h in cutlass.range_constexpr(2):
                    cute.copy(ld_w, grow[None, 2 * v + h], tmp4[None, h])
                gv[None, i].store(tmp.load())

        cute.arch.griddepcontrol_wait()
        src = cute.zipped_divide(partial[n, None], (8,))
        p = cute.make_rmem_tensor((8, it), Float32)
        p.fill(0.0)
        dot = Float32(0.0)
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(it):
            v = tidx + i * self.threads
            if v < self.nv:
                cute.copy(ld, src[None, v], frag)
                p[None, i].store(frag.load().to(Float32))
                for j in cutlass.range_constexpr(8):
                    dot += p[j, i] * qv[j, i]
                    ss += p[j, i] * p[j, i]
        dot = block_sum(dot, buf, 0, self.warps)
        ss = block_sum(ss, buf, 1, self.warps)
        lp = dot * cute.math.rsqrt(ss / self.dim + eps)

        m = lp
        for b in cutlass.range(n_completed):
            m = cute.arch.fmax(m, bank_logits[n, b, q_index])
        wp = cute.math.exp(lp - m)
        denom = wp
        for i in cutlass.range_constexpr(it):
            acc[None, i].store(p[None, i].load() * wp)
        for b in cutlass.range(n_completed):
            wb = cute.math.exp(bank_logits[n, b, q_index] - m)
            denom += wb
            brow = cute.zipped_divide(bank[n, b, None], (4,))
            for i in cutlass.range_constexpr(it):
                v = tidx + i * self.threads
                if v < self.nv:
                    for h in cutlass.range_constexpr(2):
                        cute.copy(ld_f, brow[None, 2 * v + h], tmp4[None, h])
                    acc[None, i].store(acc[None, i].load() + tmp.load() * wb)
        inv = Float32(1.0) / denom

        ss = Float32(0.0)
        for i in cutlass.range_constexpr(it):
            acc[None, i].store(acc[None, i].load() * inv)
            for j in cutlass.range_constexpr(8):
                ss += acc[j, i] * acc[j, i]
        r = cute.math.rsqrt(block_sum(ss, buf, 2, self.warps) / self.dim + eps)

        dst = cute.zipped_divide(out[n, None], (8,))
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(it):
            v = tidx + i * self.threads
            if v < self.nv:
                frag.store((acc[None, i].load() * r * gv[None, i].load()).to(bf))
                cute.copy(st, frag, dst[None, v])
                if const_expr(self.has_rstd):
                    tmp.store(frag.load().to(Float32))
                    for j in cutlass.range_constexpr(8):
                        ss += tmp[j] * tmp[j]
        if const_expr(self.has_rstd):
            ss = block_sum(ss, buf, 3, self.warps)
            if tidx == 0:
                rstd[n] = cute.math.rsqrt(ss / self.dim + eps)
        cute.arch.griddepcontrol_launch_dependents()


def _fakes(dim: int, n_bank: int, n_queries: int):
    return (
        common.fake(Float32, (None, n_bank, dim), 4),
        common.fake(Float32, (None, n_bank, n_queries), 1),
        common.fake(Float32, (n_queries, dim), 4),
    )


@common.kernel_cache
def _compile_store(dim: int, n_bank: int, n_queries: int):
    bank, logits, queries = _fakes(dim, n_bank, n_queries)
    return common.compile(
        BankStore(dim, n_bank, n_queries),
        common.fake(cutlass.BFloat16, (None, dim), 8), bank, logits, queries,
        Int32(0), Float32(0.0), common.fake_stream(),
    )


@common.kernel_cache
def _compile_mix(dim: int, n_bank: int, n_queries: int, has_rstd: bool):
    bf = cutlass.BFloat16
    bank, logits, queries = _fakes(dim, n_bank, n_queries)
    return common.compile(
        MixNorm(dim, n_bank, n_queries, has_rstd),
        common.fake(bf, (None, dim), 8), bank, logits, queries, Int32(0), Int32(0),
        common.fake(Float32, (dim,), 4),
        common.fake(bf, (None, dim), 8),
        common.fake(Float32, (None,), 1) if has_rstd else None,
        Float32(0.0), common.fake_stream(),
    )


def _check_bank(n: int, dim: int, bank: torch.Tensor, bank_logits: torch.Tensor, queries: torch.Tensor):
    assert bank.dtype == bank_logits.dtype == queries.dtype == torch.float32
    assert bank.shape[0] >= n and bank.shape[2] == dim and queries.shape[1] == dim
    assert bank_logits.shape[0] >= n and bank_logits.shape[1:] == (bank.shape[1], queries.shape[0])


def bank_store(x: torch.Tensor, bank: torch.Tensor, bank_logits: torch.Tensor, queries: torch.Tensor,
               index: int, eps: float = 1e-5) -> None:
    """Store ``x`` (bf16 ``[N, D]``) as block ``index`` of rows ``0..N-1`` of ``bank`` (f32 ``[*, 12, D]``)
    with its logits against all queries in ``bank_logits`` (f32 ``[*, 12, 97]``)."""
    n, dim = x.shape
    assert x.dtype == torch.bfloat16
    _check_bank(n, dim, bank, bank_logits, queries)
    assert 0 <= index < bank.shape[1]
    if n:
        _compile_store(dim, bank.shape[1], queries.shape[0])(x, bank, bank_logits, queries, index, eps)


def mix_norm(partial: torch.Tensor, bank: torch.Tensor, bank_logits: torch.Tensor, queries: torch.Tensor,
             q_index: int, n_completed: int, gain: torch.Tensor, out: torch.Tensor,
             rstd: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    """``out = rmsnorm(Σ softmax(logits)·sources)·gain`` over ``bank[:, :n_completed]`` ⊕ ``partial``
    for query ``q_index``; ``rstd[n] = rsqrt(mean(out[n]²)+eps)`` on the bf16 output when given."""
    n, dim = partial.shape
    assert partial.dtype == out.dtype == torch.bfloat16 and out.shape == (n, dim)
    assert gain.dtype == torch.float32 and gain.shape == (dim,)
    _check_bank(n, dim, bank, bank_logits, queries)
    assert 0 <= q_index < queries.shape[0] and 0 <= n_completed <= bank.shape[1]
    if rstd is not None:
        assert rstd.dtype == torch.float32 and rstd.shape[0] >= n
    if n:
        _compile_mix(dim, bank.shape[1], queries.shape[0], rstd is not None)(
            partial, bank, bank_logits, queries, q_index, n_completed, gain, out, rstd, eps
        )
    return out
