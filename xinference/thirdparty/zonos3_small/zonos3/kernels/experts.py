"""Routed experts of the latent MoE.

For a row ``n`` with experts ``ids[n, :]`` and weights ``w[n, :]`` (from ``router.route``) and the latent
``x = raw[n, :latent]``::

    up_i, gate_i = s13[e,2i]·(w13[e,2i]·x), s13[e,2i+1]·(w13[e,2i+1]·x)     (checkpoint row order: up, gate)
    act[8n+j, i] = up_i·silu(gate_i)                                         (rounded to bf16 once)
    y[n, m]      = Σ_j w[n,j]·s2[e_j,m]·(w2[e_j,m]·act[8n+j])                (rounded to bf16 once)

Weights are int8 with one fp32 scale per output row (``q8``) or bf16 with no scales (``s = None``); the weight
dtype is a compile-time constant. Two paths share these semantics:

* dot-product kernels ``expert_up`` / ``expert_down`` (this file) for decode-sized batches: one CTA per (route,
  block of weight rows) resp. (row, block of outputs), every weight byte read once per route with coalesced
  16-byte streaming loads, fp32 FMA;
* tensor-core kernels (``experts_mma.py``) for prefill-sized batches, which sort the routes by expert so each
  expert's weights are read once per tile of up to 64 routes.

``expert_ffn`` picks the path by row count (``tuning.json["expert_fma_max_rows"]``, default 96).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator

from . import common

TOP_K = 8
EXPERTS = 256
TILE_ROUTES = 64
"""Routes of one expert per tensor-core tile (``sort_routes``)."""


# ------------------------------------------------------------------------------------------- device helpers
@dsl_user_op
def i8x4_to_f32x4(word, *, loc=None, ip=None):
    """Four signed bytes of ``word`` (little-endian) as exact fp32 values.

    ``float(0x4B000000 | (b ^ 0x80)) = 2**23 + b + 128``; one ``prmt`` and one ``sub`` per element instead of the
    quarter-rate integer→float conversion.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(word).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 t, u0, u1, u2, u3;\n\t"
        "xor.b32 t, $4, 0x80808080;\n\t"
        "prmt.b32 u0, t, 0x4B000000, 0x7440;\n\t"
        "prmt.b32 u1, t, 0x4B000000, 0x7441;\n\t"
        "prmt.b32 u2, t, 0x4B000000, 0x7442;\n\t"
        "prmt.b32 u3, t, 0x4B000000, 0x7443;\n\t"
        "sub.f32 $0, u0, 0f4B000080;\n\t"
        "sub.f32 $1, u1, 0f4B000080;\n\t"
        "sub.f32 $2, u2, 0f4B000080;\n\t"
        "sub.f32 $3, u3, 0f4B000080;\n\t}",
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def silu(x: Float32) -> Float32:
    return x / (Float32(1.0) + cute.math.exp(-x))


def weight_copy_atom(dtype):
    """16-byte global→register load of weights, streaming (read once, do not keep in L1)."""
    return cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(), dtype, num_bits_per_copy=128,
        load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
    )


def act_copy_atom(dtype):
    return cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), dtype, num_bits_per_copy=128)


@cute.jit
def chunk_to_f32(chunk: cute.Tensor, out: cute.Tensor, q8: cutlass.Constexpr):
    """A 16-byte weight chunk (16 int8 or 8 bf16 in registers) → fp32 registers ``out``."""
    if const_expr(q8):
        words = cute.recast_tensor(chunk, Int32)
        for v in cutlass.range_constexpr(4):
            f = i8x4_to_f32x4(words[v])
            for b in cutlass.range_constexpr(4):
                out[4 * v + b] = f[b]
    else:
        out.store(chunk.load().to(Float32))


# ------------------------------------------------------------------------------------------- expert_up
class ExpertUp:
    """``act[r] = up·silu(gate)`` for route ``r = top_k·n + j``.

    Grid (routes, rows / rows_per_cta), 4 warps. A row of ``w13`` is ``cpr`` 16-byte chunks read by ``lpr``
    lanes (``cpl`` chunks each, coalesced across the group), so a warp covers ``32 / lpr`` adjacent rows = whole
    (up, gate) pairs per step; the latent ``x`` stays in registers at the lane's fixed K positions.
    """

    warps = 4

    def __init__(self, q8: bool, latent: int, rows: int, top_k: int, rows_per_cta: int = 128, unroll: int = 2):
        self.q8 = q8
        self.wdtype = cutlass.Int8 if q8 else cutlass.BFloat16
        self.ce = 16 if q8 else 8  # weight elements per 16-byte chunk
        assert latent % self.ce == 0
        self.latent = latent
        self.cpr = latent // self.ce
        self.lpr = math.gcd(self.cpr, 16)
        self.cpl = self.cpr // self.lpr
        self.rpi = 32 // self.lpr  # rows per warp step (even: whole pairs)
        assert rows % rows_per_cta == 0 and rows_per_cta % (self.warps * self.rpi) == 0
        self.rows = rows
        self.rows_per_cta = rows_per_cta
        self.steps = rows_per_cta // (self.warps * self.rpi)
        self.pairs_per_warp = self.steps * self.rpi // 2
        assert self.pairs_per_warp <= 32
        self.unroll = math.gcd(unroll, self.steps)
        self.top_k = top_k

    @cute.jit
    def __call__(self, raw: cute.Tensor, ids: cute.Tensor, w13: cute.Tensor, s13: cute.Tensor,
                 act: cute.Tensor, stream):
        self.kernel(raw, ids, w13, s13, act).launch(
            grid=[act.shape[0], self.rows // self.rows_per_cta, 1], block=[32 * self.warps, 1, 1],
            stream=stream, use_pdl=True,
        )

    @cute.kernel
    def kernel(self, raw: cute.Tensor, ids: cute.Tensor, w13: cute.Tensor, s13: cute.Tensor, act: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        r, blk, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        q = lane // self.lpr
        sub = lane % self.lpr
        n = r // self.top_k
        j = r % self.top_k
        bf = cutlass.BFloat16
        ld_w = weight_copy_atom(self.wdtype)
        ld_a = act_copy_atom(bf)

        # Latent at this lane's K positions (produced two kernels back: safe before the dependency wait).
        x = cute.make_rmem_tensor((self.ce, self.cpl), Float32)
        xb = cute.make_rmem_tensor((8,), bf)
        xrow = cute.zipped_divide(raw[n, None], (8,))
        for c in cutlass.range_constexpr(self.cpl):
            for h in cutlass.range_constexpr(self.ce // 8):
                cute.copy(ld_a, xrow[None, (sub + self.lpr * c) * (self.ce // 8) + h], xb)
                for v in cutlass.range_constexpr(8):
                    x[8 * h + v, c] = xb[v].to(Float32)

        cute.arch.griddepcontrol_wait()
        e = ids[n, j]
        row0 = blk * self.rows_per_cta + warp * (self.steps * self.rpi)
        wch = cute.make_rmem_tensor((self.ce, self.cpl, self.unroll), self.wdtype)
        wf = cute.make_rmem_tensor((self.ce,), Float32)
        mine = Float32(0.0)
        for s0 in cutlass.range_constexpr(0, self.steps, self.unroll):
            for u in cutlass.range_constexpr(self.unroll):
                wrow = cute.zipped_divide(w13[e, row0 + (s0 + u) * self.rpi + q, None], (self.ce,))
                for c in cutlass.range_constexpr(self.cpl):
                    cute.copy(ld_w, wrow[None, sub + self.lpr * c], wch[None, c, u])
            for u in cutlass.range_constexpr(self.unroll):
                row = row0 + (s0 + u) * self.rpi + q
                acc = Float32(0.0)
                for c in cutlass.range_constexpr(self.cpl):
                    chunk_to_f32(wch[None, c, u], wf, self.q8)
                    for v in cutlass.range_constexpr(self.ce):
                        acc += wf[v] * x[v, c]
                for k in cutlass.range_constexpr(int(math.log2(self.lpr))):
                    acc += cute.arch.shuffle_sync_bfly(acc, offset=self.lpr >> (k + 1))
                if const_expr(self.q8):
                    acc *= s13[e, row]
                gate = cute.arch.shuffle_sync_bfly(acc, offset=self.lpr)
                o = acc * silu(gate)
                for p in cutlass.range_constexpr(self.rpi // 2):
                    vp = cute.arch.shuffle_sync(o, offset=2 * p * self.lpr)
                    if lane == (s0 + u) * (self.rpi // 2) + p:
                        mine = vp
        if lane < self.pairs_per_warp:
            act[r, row0 // 2 + lane] = mine.to(bf)
        cute.arch.griddepcontrol_launch_dependents()


# ------------------------------------------------------------------------------------------- expert_down
class ExpertDown:
    """``y[n, m0:m0+opc]``: one CTA per (row, block of ``opc`` outputs); thread ``t`` owns the 16-byte K chunk
    ``t`` of every (route, output) weight row, so each load instruction of the CTA is one contiguous segment.
    Weights, ids and routing weights are read before the dependency wait (they do not come from ``expert_up``).
    """

    def __init__(self, q8: bool, hidden: int, outputs: int, top_k: int, opc: int = 2):
        self.q8 = q8
        self.wdtype = cutlass.Int8 if q8 else cutlass.BFloat16
        self.ce = 16 if q8 else 8
        assert hidden % (32 * self.ce) == 0 and outputs % opc == 0
        self.hidden = hidden
        self.threads = hidden // self.ce
        self.warps = self.threads // 32
        self.outputs = outputs
        self.opc = opc
        self.top_k = top_k

    @cute.jit
    def __call__(self, act: cute.Tensor, ids: cute.Tensor, w: cute.Tensor, w2: cute.Tensor, s2: cute.Tensor,
                 y: cute.Tensor, stream):
        self.kernel(act, ids, w, w2, s2, y).launch(
            grid=[y.shape[0], self.outputs // self.opc, 1], block=[self.threads, 1, 1],
            stream=stream, use_pdl=True,
        )

    @cute.kernel
    def kernel(self, act: cute.Tensor, ids: cute.Tensor, w: cute.Tensor, w2: cute.Tensor, s2: cute.Tensor,
               y: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        n, blk, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        m0 = blk * self.opc
        bf = cutlass.BFloat16
        ld_w = weight_copy_atom(self.wdtype)
        ld_a = act_copy_atom(bf)
        smem = SmemAllocator()
        coef = smem.allocate_tensor(Float32, cute.make_layout((self.top_k, self.opc)), byte_alignment=16)
        part = smem.allocate_tensor(
            Float32, cute.make_layout((self.opc, self.warps), stride=(self.warps, 1)), byte_alignment=16
        )

        wch = cute.make_rmem_tensor((self.ce, self.opc, self.top_k), self.wdtype)
        for j in cutlass.range_constexpr(self.top_k):
            e = ids[n, j]
            for o in cutlass.range_constexpr(self.opc):
                wrow = cute.zipped_divide(w2[e, m0 + o, None], (self.ce,))
                cute.copy(ld_w, wrow[None, tidx], wch[None, o, j])
        if tidx < self.top_k * self.opc:
            jj = tidx // self.opc
            oo = tidx % self.opc
            c = w[n, jj]
            if const_expr(self.q8):
                c *= s2[ids[n, jj], m0 + oo]
            coef[jj, oo] = c
        cute.arch.sync_threads()

        cute.arch.griddepcontrol_wait()
        acc = cute.make_rmem_tensor((self.opc,), Float32)
        acc.fill(0.0)
        a = cute.make_rmem_tensor((self.ce,), bf)
        af = cute.make_rmem_tensor((self.ce,), Float32)
        wf = cute.make_rmem_tensor((self.ce,), Float32)
        for j in cutlass.range_constexpr(self.top_k):
            arow = cute.zipped_divide(act[n * self.top_k + j, None], (8,))
            for h in cutlass.range_constexpr(self.ce // 8):
                cute.copy(ld_a, arow[None, tidx * (self.ce // 8) + h], cute.local_tile(a, (8,), (h,)))
            af.store(a.load().to(Float32))
            for o in cutlass.range_constexpr(self.opc):
                chunk_to_f32(wch[None, o, j], wf, self.q8)
                d = Float32(0.0)
                for v in cutlass.range_constexpr(self.ce):
                    d += wf[v] * af[v]
                acc[o] += coef[j, o] * d
        for o in cutlass.range_constexpr(self.opc):
            t = cute.arch.warp_reduction_sum(acc[o])
            if lane == 0:
                part[o, warp] = t
        cute.arch.sync_threads()
        if tidx < self.opc:
            total = Float32(0.0)
            for k in cutlass.range_constexpr(self.warps):
                total += part[tidx, k]
            y[n, m0 + tidx] = total.to(bf)
        cute.arch.griddepcontrol_launch_dependents()


# ------------------------------------------------------------------------------------------- compile + wrappers
@common.kernel_cache
def _compile_up(q8: bool, latent: int, rows: int, top_k: int, rows_per_cta: int, unroll: int):
    wdt = cutlass.Int8 if q8 else cutlass.BFloat16
    hidden = rows // 2
    return common.compile(
        ExpertUp(q8, latent, rows, top_k, rows_per_cta, unroll),
        common.fake(cutlass.BFloat16, (None, None), 8),
        common.fake(Int32, (None, top_k)),
        common.fake(wdt, (None, rows, latent), 16),
        common.fake(Float32, (None, rows)),
        common.fake(cutlass.BFloat16, (None, hidden), 8),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_down(q8: bool, hidden: int, outputs: int, top_k: int, opc: int):
    wdt = cutlass.Int8 if q8 else cutlass.BFloat16
    return common.compile(
        ExpertDown(q8, hidden, outputs, top_k, opc),
        common.fake(cutlass.BFloat16, (None, hidden), 8),
        common.fake(Int32, (None, top_k)),
        common.fake(Float32, (None, top_k)),
        common.fake(wdt, (None, outputs, hidden), 16),
        common.fake(Float32, (None, outputs)),
        common.fake(cutlass.BFloat16, (None, outputs)),
        common.fake_stream(),
    )


def _check_weights(w: torch.Tensor, s: torch.Tensor | None):
    if w.dtype == torch.int8:
        assert s is not None and s.dtype == torch.float32 and s.shape == w.shape[:2] and s.is_contiguous()
        return True
    assert w.dtype == torch.bfloat16 and s is None
    return False


def _dummy_scale(w: torch.Tensor) -> torch.Tensor:
    # The bf16 variant never reads the scales; any f32 tensor of the right rank satisfies the compiled signature.
    return torch.empty((1, w.shape[1]), dtype=torch.float32, device=w.device)


_DUMMY: dict = {}


def _scale_arg(w: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
    if s is not None:
        return s
    key = (w.device, w.shape[1])
    if key not in _DUMMY:
        _DUMMY[key] = _dummy_scale(w)
    return _DUMMY[key]


def expert_up(raw: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor, s13: torch.Tensor | None,
              act: torch.Tensor) -> torch.Tensor:
    """``act[top_k·n + j] = up·silu(gate)`` of expert ``ids[n, j]`` on ``x = raw[n, :latent]`` (dot-product path).

    ``raw`` bf16[N, latent+256], ``ids`` i32[N, k], ``w13`` i8|bf16[E, 2H, latent] (rows ``2i`` up, ``2i+1``
    gate), ``s13`` f32[E, 2H] | None, ``act`` bf16[k·N, H].
    """
    q8 = _check_weights(w13, s13)
    n, top_k = ids.shape
    _, rows, latent = w13.shape
    assert raw.dtype == act.dtype == torch.bfloat16 and ids.dtype == torch.int32
    assert raw.shape[0] == n and raw.shape[1] > latent and act.shape == (top_k * n, rows // 2)
    if n:
        _compile_up(q8, latent, rows, top_k, 128, 4)(raw, ids, w13, _scale_arg(w13, s13), act)
    return act


def expert_down(act: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor | None,
                y: torch.Tensor) -> torch.Tensor:
    """``y[n] = Σ_j w[n,j]·s2[e_j]·(w2[e_j] @ act[k·n+j])`` (dot-product path).

    ``act`` bf16[k·N, H], ``ids`` i32[N, k], ``w`` f32[N, k], ``w2`` i8|bf16[E, latent, H],
    ``s2`` f32[E, latent] | None, ``y`` bf16[N, latent].
    """
    q8 = _check_weights(w2, s2)
    n, top_k = ids.shape
    _, outputs, hidden = w2.shape
    assert act.dtype == y.dtype == torch.bfloat16 and w.dtype == torch.float32 and ids.dtype == torch.int32
    assert act.shape == (top_k * n, hidden) and w.shape == (n, top_k) and y.shape == (n, outputs)
    if n:
        _compile_down(q8, hidden, outputs, top_k, 2)(act, ids, w, w2, _scale_arg(w2, s2), y)
    return y


# ------------------------------------------------------------------------------------------- expert_ffn
class ExpertWorkspace:
    """Preallocated intermediates of ``expert_ffn`` for up to ``max_rows`` rows (CUDA-graph safe)."""

    def __init__(self, max_rows: int, device, *, hidden: int = 2560, latent: int = 640, top_k: int = TOP_K,
                 experts: int = EXPERTS):
        routes = top_k * max_rows
        self.max_rows = max_rows
        self.top_k = top_k
        self.experts = experts
        dev = torch.device(device)
        self.w = torch.empty((max_rows, top_k), dtype=torch.float32, device=dev)
        self.ids = torch.empty((max_rows, top_k), dtype=torch.int32, device=dev)
        self.act = torch.empty((routes, hidden), dtype=torch.bfloat16, device=dev)
        self.order = torch.empty((routes,), dtype=torch.int32, device=dev)
        tiles = num_tiles(max_rows, top_k, experts)
        self.tile_expert = torch.empty((tiles,), dtype=torch.int32, device=dev)
        self.tile_start = torch.empty((tiles,), dtype=torch.int32, device=dev)
        self.tile_rows = torch.empty((tiles,), dtype=torch.int32, device=dev)
        self.yr = torch.empty((routes, latent), dtype=torch.float32, device=dev)
        self.x_routed = torch.empty((max_rows, latent), dtype=torch.bfloat16, device=dev)


def num_tiles(rows: int, top_k: int = TOP_K, experts: int = EXPERTS) -> int:
    """Upper bound on tensor-core tiles: every expert's last tile may be partial."""
    return experts + -(-top_k * rows // TILE_ROUTES)


_FMA_MAX_ROWS: int | None = None


def fma_max_rows() -> int:
    """``tuning.json["expert_fma_max_rows"]`` (default 96): the largest batch served by the dot-product path."""
    global _FMA_MAX_ROWS
    if _FMA_MAX_ROWS is None:
        path = Path(__file__).with_name("tuning.json")
        value = 96
        if path.exists():
            value = int(json.loads(path.read_text()).get("expert_fma_max_rows", value))
        _FMA_MAX_ROWS = value
    return _FMA_MAX_ROWS


def expert_ffn(raw: torch.Tensor, rstd: torch.Tensor, bias: torch.Tensor, w13: torch.Tensor,
               s13: torch.Tensor | None, w2: torch.Tensor, s2: torch.Tensor | None, ws: ExpertWorkspace,
               y: torch.Tensor, *, fma_rows: int | None = None) -> torch.Tensor:
    """Routed-expert output ``y`` bf16[N, latent] of the MoE layer (before ``latent_up``).

    ``raw`` bf16[N, latent+256] = [latent projection | router logits before the RMS factor], ``rstd`` f32[N],
    ``bias`` f32[256] (balancing biases). Routing goes to ``ws.w`` / ``ws.ids``; the dot-product path serves
    ``N ≤ fma_rows`` (default: tuning table), the tensor-core path larger batches.
    """
    from .experts_mma import expert_down_mma, expert_up_mma, route_sum, sort_routes
    from .router import route

    n = raw.shape[0]
    assert n <= ws.max_rows
    k = ws.top_k
    w, ids = ws.w[:n], ws.ids[:n]
    act = ws.act[: k * n]
    route(raw, rstd, bias, w, ids)
    if n <= (fma_max_rows() if fma_rows is None else fma_rows):
        expert_up(raw, ids, w13, s13, act)
        expert_down(act, ids, w, w2, s2, y)
    else:
        t = num_tiles(n, k, ws.experts)
        te, ts, tr = ws.tile_expert[:t], ws.tile_start[:t], ws.tile_rows[:t]
        order = ws.order[: k * n]
        yr = ws.yr[: k * n]
        sort_routes(ids, order, te, ts, tr)
        expert_up_mma(raw, order, te, ts, tr, w13, s13, act)
        expert_down_mma(act, order, te, ts, tr, w, w2, s2, yr)
        route_sum(yr, y)
    return y


def nvfp4_expert_ffn(
    raw: torch.Tensor,
    rstd: torch.Tensor,
    bias: torch.Tensor,
    prepared: dict[str, torch.Tensor],
    ws: ExpertWorkspace,
    out: torch.Tensor,
    *,
    latent_up: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed-expert output using the fused NVFP4 kernels (decode / small prefill ``nvfp4_moe`` for ``N < 72``,
    grouped prefill ``nvfp4_moe_prefill`` for ``N >= 72``).

    When ``latent_up`` (and optional ``residual``) is given (requires ``N <= 64``), ``nvfp4_moe`` fuses
    ``latent_up`` and the residual add directly into ``out`` bf16[N, 2560]; otherwise ``out`` is bf16[N, 640].
    """
    from zonos3.nvfp4 import GROUPED_PREFILL_MIN_TOKENS

    from .nvfp4_moe import MAX_TOKENS, nvfp4_moe_forward
    from .nvfp4_moe_prefill import nvfp4_moe_grouped_prefill
    from .router import route

    n = raw.shape[0]
    assert n <= ws.max_rows
    w, ids = ws.w[:n], ws.ids[:n]
    route(raw, rstd, bias, w, ids)
    latent = ws.x_routed.shape[1]
    x = ws.x_routed[:n]
    x.copy_(raw[:, :latent])
    if n >= GROUPED_PREFILL_MIN_TOKENS:
        assert latent_up is None, "fused latent_up is only supported up to 64 rows"
        nvfp4_moe_grouped_prefill(x, ids, w, prepared, out=out)
    elif n <= MAX_TOKENS:
        nvfp4_moe_forward(x, ids, w, prepared, latent_up_weight=latent_up, residual=residual, out=out)
    else:
        assert latent_up is None, "fused latent_up is only supported up to 64 rows"
        nvfp4_moe_forward(x, ids, w, prepared, out=out)
    return out
