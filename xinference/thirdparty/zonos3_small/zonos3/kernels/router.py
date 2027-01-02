"""MoE router: ``route`` picks each row's ``top_k`` experts and their mixing weights.

``logit[e] = raw[n, latent + e]·rstd[n]`` (fp32; the router matrix with the ``rmsnorm_eda`` gain folded in is
fused behind the latent projection, so ``raw`` holds the un-normalised projection and ``rstd`` the RMS factor of
its input). Selection = the ``top_k`` largest ``logit − bias`` in descending order, ties to the lowest expert
index; weights = softmax over the selected *unbiased* logits.

One warp (CTA) per row; lane ``l`` owns the ``v = ceil(E/32)`` experts ``v·l .. v·l+v-1`` (one vector load;
16 bytes at E = 256), ``top_k`` rounds of a butterfly arg-max pick the experts in order. The expert count is a
compile-time constant.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32

from . import common


class Route:
    def __init__(self, latent: int, experts: int, top_k: int):
        self.v = max(1, -(-experts // 32))  # experts per lane
        assert self.v in (1, 2, 4, 8) and experts % self.v == 0, "E must be ≤ 32 or 32·{2,4,8}"
        assert top_k <= experts and top_k <= 32 and 32 % top_k == 0
        assert latent % self.v == 0
        self.latent = latent
        self.experts = experts
        self.lanes = experts // self.v  # lanes holding experts
        self.top_k = top_k

    @cute.jit
    def __call__(self, raw: cute.Tensor, rstd: cute.Tensor, bias: cute.Tensor, w: cute.Tensor,
                 ids: cute.Tensor, stream):
        self.kernel(raw, rstd, bias, w, ids).launch(
            grid=[raw.shape[0], 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, raw: cute.Tensor, rstd: cute.Tensor, bias: cute.Tensor, w: cute.Tensor, ids: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        v = self.v
        bf = cutlass.BFloat16
        ld_bf = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), bf, num_bits_per_copy=16 * v)
        neg_inf = Float32(-float("inf"))
        active = lane < self.lanes

        b = cute.make_rmem_tensor((v,), Float32)
        for j in cutlass.range_constexpr(v):
            b[j] = 0.0
            if active:
                b[j] = bias[v * lane + j]

        cute.arch.griddepcontrol_wait()
        r = cute.make_rmem_tensor((v,), bf)
        vals = cute.make_rmem_tensor((v,), Float32)
        scale = rstd[n]
        for j in cutlass.range_constexpr(v):
            vals[j] = neg_inf
        if active:
            row = cute.zipped_divide(raw[n, None], (v,))
            cute.copy(ld_bf, row[None, self.latent // v + lane], r)
            for j in cutlass.range_constexpr(v):
                vals[j] = r[j].to(Float32) * scale - b[j]

        mine = Int32(0)
        for k in cutlass.range_constexpr(self.top_k):
            best = vals[0]
            best_i = lane * v
            for j in cutlass.range_constexpr(1, v):
                if vals[j] > best:
                    best = vals[j]
                    best_i = lane * v + j
            for s in cutlass.range_constexpr(5):
                off = 16 >> s
                ov = cute.arch.shuffle_sync_bfly(best, offset=off)
                oi = cute.arch.shuffle_sync_bfly(best_i, offset=off)
                if (ov > best) | ((ov == best) & (oi < best_i)):
                    best = ov
                    best_i = oi
            if best_i // v == lane:
                for j in cutlass.range_constexpr(v):
                    if best_i % v == j:
                        vals[j] = neg_inf
            if lane == k:
                mine = best_i

        # Softmax of the unbiased logits over lanes 0..top_k-1 (recomputed exactly as above, minus the bias).
        logit = neg_inf
        if lane < self.top_k:
            logit = raw[n, self.latent + mine].to(Float32) * scale
        m = cute.arch.warp_reduction_max(logit, threads_in_group=self.top_k)
        p = cute.math.exp(logit - m)
        total = cute.arch.warp_reduction_sum(p, threads_in_group=self.top_k)
        if lane < self.top_k:
            w[n, lane] = p / total
            ids[n, lane] = mine
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile(latent: int, experts: int, top_k: int):
    v = Route(latent, experts, top_k).v
    return common.compile(
        Route(latent, experts, top_k),
        common.fake(cutlass.BFloat16, (None, latent + experts), v),
        common.fake(Float32, (None,)),
        common.fake(Float32, (experts,)),
        common.fake(Float32, (None, top_k)),
        common.fake(Int32, (None, top_k)),
        common.fake_stream(),
    )


def route(raw: torch.Tensor, rstd: torch.Tensor, bias: torch.Tensor, w: torch.Tensor, ids: torch.Tensor):
    """Top-k expert selection of each row (see module docstring).

    ``raw`` bf16[N, latent + E] (rows may be strided), ``rstd`` f32[N], ``bias`` f32[E]; writes ``w`` f32[N, k]
    and ``ids`` i32[N, k]. ``E`` = ``len(bias)`` is a compile-time constant.
    """
    n, top_k = ids.shape
    experts = bias.shape[0]
    latent = raw.shape[1] - experts
    assert raw.dtype == torch.bfloat16 and raw.shape[0] == n and latent > 0
    assert rstd.dtype == bias.dtype == w.dtype == torch.float32 and ids.dtype == torch.int32
    assert rstd.shape == (n,) and w.shape == (n, top_k)
    if n:
        _compile(latent, experts, top_k)(raw, rstd, bias, w, ids)
    return w, ids
