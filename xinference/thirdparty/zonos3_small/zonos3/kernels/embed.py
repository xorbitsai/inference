"""``embed_norm``: embedding sum of audio codebooks 0, 1 and the text id, or a reference row, then a
non-affine RMSNorm. One CTA per row; a thread owns 16-byte vectors of the row."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32

from . import common
from .elementwise import block_sum, copy_atom, reduction_buffer, row_threads, store_atom

_TEXT_COL = 10


class EmbedNorm:
    def __init__(self, dim: int):
        assert dim % 8 == 0
        self.dim = dim
        self.nv = dim // 8
        self.threads, self.iters = row_threads(self.nv)
        self.warps = self.threads // 32

    @cute.jit
    def __call__(self, rows, emb_a0, emb_a1, emb_t, override, override_index, out, eps: Float32, stream):
        self.kernel(rows, emb_a0, emb_a1, emb_t, override, override_index, out, eps).launch(
            grid=[rows.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, rows, emb_a0, emb_a1, emb_t, override, override_index, out, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        bf = cutlass.BFloat16
        ld = copy_atom(bf, 8)
        ld_w = copy_atom(bf, 8, streaming=True)
        st = store_atom(bf, 8)
        buf = reduction_buffer(1, self.warps)
        acc = cute.make_rmem_tensor((8, self.iters), Float32)
        acc.fill(0.0)
        frag = cute.make_rmem_tensor((8,), bf)

        # The table rows depend on the ids, which come from the host or the previous kernel.
        cute.arch.griddepcontrol_wait()
        o = override_index[n]
        if o >= 0:
            src = cute.zipped_divide(override[o, None], (8,))
            for i in cutlass.range_constexpr(self.iters):
                v = tidx + i * self.threads
                if v < self.nv:
                    cute.copy(ld, src[None, v], frag)
                    acc[None, i].store(frag.load().to(Float32))
        else:
            s0 = cute.zipped_divide(emb_a0[rows[n, 0], None], (8,))
            s1 = cute.zipped_divide(emb_a1[rows[n, 1], None], (8,))
            st_ = cute.zipped_divide(emb_t[rows[n, _TEXT_COL], None], (8,))
            for i in cutlass.range_constexpr(self.iters):
                v = tidx + i * self.threads
                if v < self.nv:
                    cute.copy(ld_w, s0[None, v], frag)
                    x = frag.load().to(Float32)
                    cute.copy(ld_w, s1[None, v], frag)
                    x = x + frag.load().to(Float32)
                    cute.copy(ld_w, st_[None, v], frag)
                    acc[None, i].store(x + frag.load().to(Float32))

        ss = Float32(0.0)
        for i in cutlass.range_constexpr(self.iters):
            for j in cutlass.range_constexpr(8):
                ss += acc[j, i] * acc[j, i]
        r = cute.math.rsqrt(block_sum(ss, buf, 0, self.warps) / self.dim + eps)

        dst = cute.zipped_divide(out[n, None], (8,))
        for i in cutlass.range_constexpr(self.iters):
            v = tidx + i * self.threads
            if v < self.nv:
                frag.store((acc[None, i].load() * r).to(bf))
                cute.copy(st, frag, dst[None, v])
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile(dim: int):
    bf = cutlass.BFloat16
    table = lambda: common.fake(bf, (None, dim), 8)  # noqa: E731
    return common.compile(
        EmbedNorm(dim),
        common.fake(cutlass.Int64, (None, 11)),
        table(), table(), table(), table(),
        common.fake(Int32, (None,)),
        table(),
        Float32(0.0),
        common.fake_stream(),
    )


def embed_norm(
    rows: torch.Tensor,
    emb_a0: torch.Tensor,
    emb_a1: torch.Tensor,
    emb_t: torch.Tensor,
    override: torch.Tensor,
    override_index: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """``out[n] = rmsnorm(E0[c0] + E1[c1] + Et[text])`` or ``rmsnorm(override[override_index[n]])``
    when that index is ≥ 0. ``rows`` i64 ``[N, 11]``; tables, ``override`` (≥ 1 row) and ``out`` bf16."""
    n, dim = out.shape
    assert rows.dtype == torch.int64 and rows.shape == (n, 11)
    assert override_index.dtype == torch.int32 and override_index.shape == (n,)
    assert all(t.dtype == torch.bfloat16 and t.shape[1] == dim for t in (emb_a0, emb_a1, emb_t, override, out))
    if n:
        _compile(dim)(rows, emb_a0, emb_a1, emb_t, override, override_index, out, eps)
    return out
