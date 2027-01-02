"""Tensor-core path of the routed experts (prefill-sized batches); same semantics as ``experts.py``.

1. ``sort_routes``: stable counting sort of the ``top_k·N`` routes by expert and one tile per run of at most
   ``TILE_ROUTES`` routes of an expert (``T = 256 + ceil(top_k·N / 64)`` tiles; unused tiles have 0 rows and come
   last). One CTA: ids staged in shared memory, per-warp histograms, CTA scans, per-warp stable scatter.
2. ``expert_up_mma``: work item (tile, 128 rows of ``w13``) → ``act[r] = up·silu(gate)`` for the tile's routes
   ``r``, the latent of token ``r // top_k`` gathered row by row.
3. ``expert_down_mma``: work item (tile, 128 outputs) → ``yr[r, m] = w[r]·s2[e, m]·(w2[e, m]·act[r])`` (fp32).
4. ``route_sum``: ``y[n] = Σ_j yr[top_k·n + j]``, rounded to bf16 once.

GEMM structure (warp specialisation of ``_ll_bf16_splitk.py``): one persistent CTA per SM walks the tile-major
work-item list; 4 DMA warps stage 64-wide K steps of the weight block and the gathered activation rows with
``cp.async`` into a ``stages``-deep ``PipelineCpAsync`` that runs across item boundaries (item metadata and route
ids are prefetched one item ahead); 8 MMA warps run ``mma.sync.m16n8k16`` (bf16 in, fp32 accumulate) with the
*weights as the M operand* (16 rows per warp) and the routes as N in 8-route atoms. Each item branches once on
its atom count (1, 2, 4 or 8) into a straight-line K loop, so a 3-route tile costs one atom, not 64 rows.
Within a K step, MMA operand index ``k`` is mapped to memory column
``16·(k%8//2) + 4·(k//16) + 2·(k%16//8) + k%2``; every lane's operands for the four k16 sub-steps are then one
contiguous 16-element run per row, so fragments come from plain 16-byte shared loads (no ``ldmatrix``) and int8
weights are widened to bf16 in registers by the MMA warps (exact: |q| ≤ 127), which keeps the DMA warps pure
``cp.async`` producers. Shared rows are XOR-swizzled so those loads are bank-conflict free. In the up kernel the
MMA rows ``g`` / ``g+8`` of an atom are weight rows ``2i`` / ``2i+1`` of one (up, gate) pair, so the epilogue has
both operands of a pair in one thread.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator

from . import common
from .experts import TILE_ROUTES, _check_weights, _scale_arg, silu

TILE_W = 128  # weight rows (MMA M) per CTA
TILE_K = 64  # K elements per pipeline stage


# ------------------------------------------------------------------------------------------- PTX helpers
def _asm(types, args, ptx: str, constraints: str, side_effects: bool, loc=None, ip=None):
    ir_args = [a.ir_value(loc=loc, ip=ip) for a in args]
    if len(types) == 1:
        return [llvm.inline_asm(types[0], ir_args, ptx, constraints, has_side_effects=side_effects,
                                is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)]
    res = llvm.inline_asm(llvm.StructType.get_literal(types), ir_args, ptx, constraints,
                          has_side_effects=side_effects, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return [llvm.extractvalue(t, res, [i], loc=loc, ip=ip) for i, t in enumerate(types)]


@dsl_user_op
def cp_async_16(smem_addr, gmem_addr, *, loc=None, ip=None):
    """16-byte ``cp.async`` global→shared, cached in L2 only."""
    cute.arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
        read_only_args=[Int32(smem_addr), Int64(gmem_addr)], loc=loc, ip=ip,
    )


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None):
    """Four 32-bit words from a 16-byte aligned shared address (ordered against the pipeline barriers)."""
    out = _asm([T.i32()] * 4, [Int32(addr)], "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
               "=r,=r,=r,=r,r", True, loc, ip)
    return tuple(Int32(v) for v in out)


@dsl_user_op
def i8x4_to_bf16x2x2(word, *, loc=None, ip=None):
    """Bytes (b0, b1, b2, b3) of ``word`` → bf16x2 words (b0, b1), (b2, b3); exact via the fp32 magic number."""
    out = _asm(
        [T.i32()] * 2, [Int32(word)],
        "{\n\t.reg .b32 t, u0, u1, u2, u3;\n\t"
        "xor.b32 t, $2, 0x80808080;\n\t"
        "prmt.b32 u0, t, 0x4B000000, 0x7440;\n\t"
        "prmt.b32 u1, t, 0x4B000000, 0x7441;\n\t"
        "prmt.b32 u2, t, 0x4B000000, 0x7442;\n\t"
        "prmt.b32 u3, t, 0x4B000000, 0x7443;\n\t"
        "sub.f32 u0, u0, 0f4B000080;\n\t"
        "sub.f32 u1, u1, 0f4B000080;\n\t"
        "sub.f32 u2, u2, 0f4B000080;\n\t"
        "sub.f32 u3, u3, 0f4B000080;\n\t"
        "prmt.b32 $0, u0, u1, 0x7632;\n\t"
        "prmt.b32 $1, u2, u3, 0x7632;\n\t}",
        "=r,=r,r", False, loc, ip,
    )
    return Int32(out[0]), Int32(out[1])


@dsl_user_op
def mma_16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` on raw fragment registers."""
    out = _asm(
        [T.f32()] * 4,
        [Int32(a0), Int32(a1), Int32(a2), Int32(a3), Int32(b0), Int32(b1),
         Float32(c0), Float32(c1), Float32(c2), Float32(c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", False, loc, ip,
    )
    return tuple(Float32(v) for v in out)


@cute.jit
def match_any(value: Int32, bits: cutlass.Constexpr) -> Int32:
    """Lanes whose ``value`` (``bits``-bit, non-negative) equals this lane's: one ballot per bit, which is much
    cheaper than ``match.any.sync``."""
    peers = Int32(-1)
    for b in cutlass.range_constexpr(bits):
        bit = (value >> b) & 1
        peers = peers & (cute.arch.vote_ballot_sync(bit == 1) ^ (bit - 1))
    return peers


@dsl_user_op
def lanemask_lt(*, loc=None, ip=None):
    return Int32(_asm([T.i32()], [], "mov.u32 $0, %lanemask_lt;", "=r", False, loc, ip)[0])


@cute.jit
def swz128(row: Int32) -> Int32:
    """Chunk XOR of a 128-byte shared row: rows r, r^1 and 2m, 2m+2 land in opposite bank parities."""
    return (row ^ (row >> 1)) & 1


@cute.jit
def addr64(row: Int32, chunk: Int32) -> Int32:
    """Byte offset of 16-byte chunk ``chunk`` (0..3) of 64-byte row ``row`` (two rows per 128-byte line)."""
    return (row >> 1) * 128 + swz128(row) * 64 + chunk * 16


# ------------------------------------------------------------------------------------------- sort_routes
class SortRoutes:
    threads = 256
    warps = 8

    def __init__(self, experts: int, top_k: int, tile: int, capacity: int):
        assert experts == self.threads and top_k % 4 == 0 and capacity % (4 * self.threads) == 0
        self.experts = experts
        self.top_k = top_k
        self.tile = tile
        self.capacity = capacity  # routes staged in shared memory (≥ top_k·N)

    @cute.jit
    def __call__(self, ids: cute.Tensor, order: cute.Tensor, tile_expert: cute.Tensor, tile_start: cute.Tensor,
                 tile_rows: cute.Tensor, stream):
        self.kernel(ids, order, tile_expert, tile_start, tile_rows).launch(
            grid=[1, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, ids: cute.Tensor, order: cute.Tensor, tile_expert: cute.Tensor, tile_start: cute.Tensor,
               tile_rows: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = SmemAllocator()
        # hist[w, e]: routes of warp w's segment with expert e; later the warp's write cursor for e.
        hist = smem.allocate_tensor(Int32, cute.make_layout((self.warps, self.experts), stride=(self.experts, 1)),
                                    byte_alignment=16)
        wsum = smem.allocate_tensor(Int32, cute.make_layout((2, self.warps), stride=(self.warps, 1)),
                                    byte_alignment=16)
        total_tiles = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)
        sid = smem.allocate_tensor(Int32, cute.make_layout(self.capacity), byte_alignment=16)
        for w in cutlass.range_constexpr(self.warps):
            hist[w, tid] = 0
        routes = ids.shape[0] * self.top_k
        seg = cute.ceil_div(cute.ceil_div(routes, self.warps), 32) * 32
        lo = warp * seg
        hi = cutlass.min(lo + seg, routes)
        cute.arch.griddepcontrol_wait()
        # Stage the ids in shared memory: 16-byte loads, all of a thread's loads in flight at once.
        per: cutlass.Constexpr = self.capacity // (4 * self.threads)
        chunks = routes // 4
        src = cute.zipped_divide(cute.make_tensor(ids.iterator, cute.make_layout(routes)), (4,))
        dst = cute.zipped_divide(sid, (4,))
        ld = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Int32, num_bits_per_copy=128)
        buf = cute.make_rmem_tensor((4, per), Int32)
        for i in cutlass.range_constexpr(per):
            if tid + i * self.threads < chunks:
                cute.copy(ld, src[None, tid + i * self.threads], buf[None, i])
        for i in cutlass.range_constexpr(per):
            if tid + i * self.threads < chunks:
                cute.autovec_copy(buf[None, i], dst[None, tid + i * self.threads])
        cute.arch.sync_threads()

        # Per-warp histogram: lanes holding the same expert are grouped with match.any; the group's lowest lane
        # adds the group size (only this warp writes its row: no atomics).
        lt = lanemask_lt()
        for base in cutlass.range(lo, hi, 32, unroll=1):
            r = base + lane
            e = Int32(self.experts)  # sentinel for lanes past the segment
            if r < hi:
                e = sid[r]
            peers = match_any(e, self.experts.bit_length())
            if (r < hi) & ((peers & lt) == 0):
                hist[warp, e] = hist[warp, e] + cute.arch.popc(peers)
            cute.arch.sync_warp()
        cute.arch.sync_threads()

        # Thread e: per-warp exclusive prefix of its column, then CTA-wide scans of counts and tile counts.
        e = tid
        count = Int32(0)
        for w in cutlass.range_constexpr(self.warps):
            c = hist[w, e]
            hist[w, e] = count
            count += c
        ntiles = cute.ceil_div(count, self.tile)
        incl_c = count
        incl_t = ntiles
        for i in cutlass.range_constexpr(5):
            off = 1 << i
            uc = cute.arch.shuffle_sync_up(incl_c, offset=off, mask_and_clamp=0)
            ut = cute.arch.shuffle_sync_up(incl_t, offset=off, mask_and_clamp=0)
            if lane >= off:
                incl_c += uc
                incl_t += ut
        if lane == 31:
            wsum[0, warp] = incl_c
            wsum[1, warp] = incl_t
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(self.warps - 1):
            if warp > w:
                incl_c += wsum[0, w]
                incl_t += wsum[1, w]
        base_c = incl_c - count
        base_t = incl_t - ntiles
        for w in cutlass.range_constexpr(self.warps):
            hist[w, e] = hist[w, e] + base_c
        n_tiles = tile_rows.shape[0]
        for k in cutlass.range(ntiles, unroll=1):
            t = base_t + k
            if t < n_tiles:
                tile_expert[t] = e
                tile_start[t] = base_c + k * self.tile
                tile_rows[t] = cutlass.min(self.tile, count - k * self.tile)
        if tid == self.threads - 1:
            total_tiles[0] = incl_t
        cute.arch.sync_threads()
        for t in cutlass.range(total_tiles[0] + tid, n_tiles, self.threads, unroll=1):
            tile_expert[t] = 0
            tile_start[t] = 0
            tile_rows[t] = 0

        # Stable scatter: walk the segment in order; rank within a 32-route batch from the match mask.
        for base in cutlass.range(lo, hi, 32, unroll=1):
            r = base + lane
            e2 = Int32(self.experts)
            if r < hi:
                e2 = sid[r]
            peers = match_any(e2, self.experts.bit_length())
            pos = Int32(0)
            if r < hi:
                pos = hist[warp, e2] + cute.arch.popc(peers & lt)
                order[pos] = r
            cute.arch.sync_warp()
            if (r < hi) & ((peers & lt) == 0):
                hist[warp, e2] = hist[warp, e2] + cute.arch.popc(peers)
            cute.arch.sync_warp()
        cute.arch.griddepcontrol_launch_dependents()


# ------------------------------------------------------------------------------------------- grouped GEMM
class ExpertMMA:
    """Grouped GEMM over route tiles; ``up=True`` → ``expert_up_mma``, ``up=False`` → ``expert_down_mma``."""

    dma_warps = 4

    def __init__(self, up: bool, q8: bool, latent: int, hidden: int, top_k: int, stages: int, mma_warps: int):
        assert TILE_W % (16 * mma_warps) == 0
        self.mma_warps = mma_warps
        self.ma = TILE_W // (16 * mma_warps)  # 16-row MMA atoms of weights per MMA warp
        self.up = up
        self.q8 = q8
        self.eb = 1 if q8 else 2  # weight bytes per element
        self.top_k = top_k
        self.latent = latent
        self.hidden = hidden
        if up:
            self.k = latent
            self.w_rows = 2 * hidden
        else:
            self.k = hidden
            self.w_rows = latent
        assert self.k % TILE_K == 0 and self.w_rows % TILE_W == 0
        self.k_steps = self.k // TILE_K
        self.x_stage = TILE_ROUTES * TILE_K * 2
        self.w_stage = TILE_W * TILE_K * self.eb
        self.stages = stages
        self.blocks = self.w_rows // TILE_W  # weight blocks per tile (work items per tile)

    @cute.jit
    def __call__(self, x: cute.Tensor, order: cute.Tensor, tile_expert: cute.Tensor, tile_start: cute.Tensor,
                 tile_rows: cute.Tensor, wq: cute.Tensor, scale: cute.Tensor, rw: cute.Tensor, out: cute.Tensor,
                 ctas: Int32, stream):
        self.kernel(x, order, tile_expert, tile_start, tile_rows, wq, scale, rw, out).launch(
            grid=[ctas, 1, 1],
            block=[32 * (self.dma_warps + self.mma_warps), 1, 1],
            stream=stream, use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, order: cute.Tensor, tile_expert: cute.Tensor, tile_start: cute.Tensor,
               tile_rows: cute.Tensor, wq: cute.Tensor, scale: cute.Tensor, rw: cute.Tensor, out: cute.Tensor):
        """Persistent: CTA ``c`` takes work items ``c, c + G, …`` of the tile-major list (tile, weight block)
        over the used tiles; both roles walk the same list, the pipeline runs across item boundaries."""
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32

        smem = SmemAllocator()
        sx = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(self.stages * self.x_stage), byte_alignment=128)
        sw = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(self.stages * self.w_stage), byte_alignment=128)
        bars = smem.allocate_array(Int64, 2 * self.stages, byte_alignment=8)
        pipe = pipeline.PipelineCpAsync.create(
            barrier_storage=bars,
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * self.dma_warps),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * self.mma_warps),
        )
        sx_base = sx.iterator.toint()
        sw_base = sw.iterator.toint()

        cute.arch.griddepcontrol_wait()
        # Used tiles form a prefix (sort_routes writes the empty ones last).
        n_tiles = tile_rows.shape[0]
        used = Int32(0)
        for c0 in cutlass.range(0, n_tiles, 32, unroll=1):
            t = c0 + lane
            nz = False
            if t < n_tiles:
                nz = tile_rows[t] > 0
            used += cute.arch.popc(cute.arch.vote_ballot_sync(nz))
        items = used * self.blocks
        if warp < self.dma_warps:
            self.dma(x, order, tile_expert, tile_start, tile_rows, wq, cta, ctas, items, tid, pipe, sx_base,
                     sw_base)
        else:
            self.mma(order, tile_expert, tile_start, tile_rows, scale, rw, out, cta, ctas, items,
                     warp - self.dma_warps, lane, pipe, sx_base, sw_base)
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def load_meta(self, tile_expert: cute.Tensor, tile_start: cute.Tensor, tile_rows: cute.Tensor, item: Int32,
                  items: Int32):
        """(rows, expert, start) of the item's tile; zeros past the end (the loads are issued early and only
        consumed one item later, hiding their latency)."""
        rows = Int32(0)
        e = Int32(0)
        t0 = Int32(0)
        if item < items:
            tile = item // self.blocks
            rows = tile_rows[tile]
            e = tile_expert[tile]
            t0 = tile_start[tile]
        return rows, e, t0

    @cute.jit
    def dma(self, x: cute.Tensor, order: cute.Tensor, tile_expert: cute.Tensor, tile_start: cute.Tensor,
            tile_rows: cute.Tensor, wq: cute.Tensor, cta: Int32, ctas: Int32, items: Int32, tid: Int32, pipe,
            sx_base: Int32, sw_base: Int32):
        x_iters: cutlass.Constexpr = TILE_ROUTES * 8 // 128  # 16-byte chunks of a 64-wide bf16 row: 8
        w_cpr: cutlass.Constexpr = TILE_K * self.eb // 16
        w_iters: cutlass.Constexpr = TILE_W * w_cpr // 128
        # Activation rows: chunk c = tid % 8 of rows tid // 8 + 16 i.
        xc = tid % 8
        xsrc = cute.make_rmem_tensor((x_iters,), Int64)
        xdst = cute.make_rmem_tensor((x_iters,), Int32)
        xok = cute.make_rmem_tensor((x_iters,), cutlass.Boolean)
        x_addr = x.iterator.toint()
        # Row strides are runtime values (e.g. ``raw`` is a column slice of a wider activation buffer).
        x_row_bytes = Int64(x.layout.stride[0]) * 2
        w_row_bytes = Int64(wq.layout.stride[1]) * self.eb
        w_expert_bytes = Int64(wq.layout.stride[0]) * self.eb
        wc = tid % w_cpr
        wsrc = cute.make_rmem_tensor((w_iters,), Int64)
        wdst = cute.make_rmem_tensor((w_iters,), Int32)
        for i in cutlass.range_constexpr(w_iters):
            row = tid // w_cpr + (128 // w_cpr) * i
            if const_expr(self.q8):
                wdst[i] = addr64(row, wc)
            else:
                wdst[i] = row * 128 + ((wc ^ swz128(row)) * 16)
        for i in cutlass.range_constexpr(x_iters):
            row = tid // 8 + 16 * i
            xdst[i] = row * 128 + ((xc ^ swz128(row)) * 16)

        # Two-deep metadata prefetch: tile info two items ahead, gathered route ids one item ahead.
        cur_routes = cute.make_rmem_tensor((x_iters,), Int32)
        nxt_routes = cute.make_rmem_tensor((x_iters,), Int32)
        rows, e, t0 = self.load_meta(tile_expert, tile_start, tile_rows, cta, items)
        n_rows, n_e, n_t0 = self.load_meta(tile_expert, tile_start, tile_rows, cta + ctas, items)
        for i in cutlass.range_constexpr(x_iters):
            row = tid // 8 + 16 * i
            cur_routes[i] = 0
            if row < rows:
                cur_routes[i] = order[t0 + row]

        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
        for item in cutlass.range(cta, items, ctas, unroll=1):
            for i in cutlass.range_constexpr(x_iters):
                row = tid // 8 + 16 * i
                nxt_routes[i] = 0
                if row < n_rows:
                    nxt_routes[i] = order[n_t0 + row]
            nn_rows, nn_e, nn_t0 = self.load_meta(tile_expert, tile_start, tile_rows, item + 2 * ctas, items)

            blk = item % self.blocks
            for i in cutlass.range_constexpr(x_iters):
                row = tid // 8 + 16 * i
                xok[i] = row < rows
                src_row = cur_routes[i]
                if const_expr(self.up):
                    src_row = src_row // self.top_k
                xsrc[i] = x_addr + Int64(src_row) * x_row_bytes + xc * 16
            w_addr = wq.iterator.toint() + Int64(e) * w_expert_bytes
            for i in cutlass.range_constexpr(w_iters):
                row = tid // w_cpr + (128 // w_cpr) * i
                wsrc[i] = w_addr + Int64(blk * TILE_W + row) * w_row_bytes + wc * 16

            for kt in cutlass.range(self.k_steps, unroll=1):
                pipe.producer_acquire(state)
                s = state.index
                for i in cutlass.range_constexpr(w_iters):
                    cp_async_16(sw_base + s * self.w_stage + wdst[i], wsrc[i] + kt * (TILE_K * self.eb))
                for i in cutlass.range_constexpr(x_iters):
                    if xok[i]:
                        cp_async_16(sx_base + s * self.x_stage + xdst[i], xsrc[i] + kt * (TILE_K * 2))
                pipe.producer_commit(state)
                state.advance()

            rows, e, t0 = n_rows, n_e, n_t0
            n_rows, n_e, n_t0 = nn_rows, nn_e, nn_t0
            for i in cutlass.range_constexpr(x_iters):
                cur_routes[i] = nxt_routes[i]
        pipe.producer_tail(state)

    @cute.jit
    def mma(self, order: cute.Tensor, tile_expert: cute.Tensor, tile_start: cute.Tensor, tile_rows: cute.Tensor,
            scale: cute.Tensor, rw: cute.Tensor, out: cute.Tensor, cta: Int32, ctas: Int32, items: Int32,
            mw: Int32, lane: Int32, pipe, sx_base: Int32, sw_base: Int32):
        g = lane // 4
        tq = lane % 4
        acc = cute.make_rmem_tensor((4, 8, self.ma), Float32)  # (c-register, n-atom, m-atom)
        a = cute.make_rmem_tensor((2, 4, 2, self.ma), Int32)  # (lo|hi k-pair, sub-step, row g|g+8, m-atom)
        # Epilogue operands, loaded when an item starts: route of column (c, na), per-row scales, route weights.
        col_route = cute.make_rmem_tensor((2, 8), Int32)
        col_w = cute.make_rmem_tensor((2, 8), Float32)
        row_s = cute.make_rmem_tensor((2, self.ma), Float32)  # (row g|g+8 [up|gate in the up kernel], m-atom)
        # Shared byte offsets of this lane's weight rows: (row half h, m-atom mi).
        woff = cute.make_rmem_tensor((2, self.ma), Int32)
        for mi in cutlass.range_constexpr(self.ma):
            for h in cutlass.range_constexpr(2):
                row = 16 * (self.ma * mw + mi) + g + 8 * h
                if const_expr(self.up):
                    row = 16 * (self.ma * mw + mi) + 2 * g + h
                if const_expr(self.q8):
                    woff[h, mi] = addr64(row, tq)
                else:
                    woff[h, mi] = row * 128
        xrow_sw = swz128(g)  # route rows na*8 + g share g's swizzle parity (na*8 is a multiple of 4)

        n_rows, n_e, n_t0 = self.load_meta(tile_expert, tile_start, tile_rows, cta, items)
        consumed = Int32(0)  # K steps consumed so far (pipeline position at the start of an item)
        for item in cutlass.range(cta, items, ctas, unroll=1):
            rows, e, t0 = n_rows, n_e, n_t0
            n_rows, n_e, n_t0 = self.load_meta(tile_expert, tile_start, tile_rows, item + ctas, items)
            blk = item % self.blocks
            for na in cutlass.range_constexpr(8):
                for c in cutlass.range_constexpr(2):
                    col = na * 8 + 2 * tq + c
                    col_route[c, na] = 0
                    col_w[c, na] = 1.0
                    if col < rows:
                        r = order[t0 + col]
                        col_route[c, na] = r
                        if const_expr(not self.up):
                            col_w[c, na] = rw[r // self.top_k, r % self.top_k]
            for mi in cutlass.range_constexpr(self.ma):
                for h in cutlass.range_constexpr(2):
                    row_s[h, mi] = 1.0
                    if const_expr(self.q8):
                        wrow = blk * TILE_W + 16 * (self.ma * mw + mi) + g + 8 * h
                        if const_expr(self.up):
                            wrow = blk * TILE_W + 16 * (self.ma * mw + mi) + 2 * g + h
                        row_s[h, mi] = scale[e, wrow]
            acc.fill(0.0)
            # One branch per item (not per K step) on the number of live route atoms, so each K loop is
            # straight-line code over a static atom count.
            n_atoms = (rows + 7) // 8
            if n_atoms > 4:
                self.k_loop(pipe, consumed, a, acc, woff, sw_base, sx_base, g, tq, xrow_sw, 8)
            elif n_atoms > 2:
                self.k_loop(pipe, consumed, a, acc, woff, sw_base, sx_base, g, tq, xrow_sw, 4)
            elif n_atoms > 1:
                self.k_loop(pipe, consumed, a, acc, woff, sw_base, sx_base, g, tq, xrow_sw, 2)
            else:
                self.k_loop(pipe, consumed, a, acc, woff, sw_base, sx_base, g, tq, xrow_sw, 1)
            consumed += self.k_steps
            self.epilogue(out, acc, col_route, col_w, row_s, rows, blk, mw, g, tq)

    @cute.jit
    def k_loop(self, pipe, consumed: Int32, a: cute.Tensor, acc: cute.Tensor, woff: cute.Tensor, sw_base: Int32,
               sx_base: Int32, g: Int32, tq: Int32, xrow_sw: Int32, n_atoms: cutlass.Constexpr):
        state = pipeline.PipelineState(
            self.stages, consumed, consumed % self.stages, (consumed // self.stages) % 2
        )
        for kt in cutlass.range(self.k_steps, unroll=1):
            pipe.consumer_wait(state)
            s = state.index
            self.load_a(a, sw_base + s * self.w_stage, woff, tq)
            self.mma_atoms(a, acc, sx_base + s * self.x_stage, g, tq, xrow_sw, n_atoms)
            pipe.consumer_release(state)
            state.advance()

    @cute.jit
    def load_a(self, a: cute.Tensor, wbase: Int32, woff: cute.Tensor, tq: Int32):
        """This lane's weight fragments of one K step (int8 widened to bf16 here)."""
        for mi in cutlass.range_constexpr(self.ma):
            for h in cutlass.range_constexpr(2):
                if const_expr(self.q8):
                    wv = ld_shared_v4(wbase + woff[h, mi])
                    for st in cutlass.range_constexpr(4):
                        lo, hi = i8x4_to_bf16x2x2(wv[st])
                        a[0, st, h, mi] = lo
                        a[1, st, h, mi] = hi
                else:
                    sz = swz128(woff[h, mi] // 128)
                    w0 = ld_shared_v4(wbase + woff[h, mi] + (((2 * tq) ^ sz) * 16))
                    w1 = ld_shared_v4(wbase + woff[h, mi] + (((2 * tq + 1) ^ sz) * 16))
                    for st in cutlass.range_constexpr(2):
                        a[0, st, h, mi] = w0[2 * st]
                        a[1, st, h, mi] = w0[2 * st + 1]
                        a[0, st + 2, h, mi] = w1[2 * st]
                        a[1, st + 2, h, mi] = w1[2 * st + 1]

    @cute.jit
    def mma_atoms(self, a: cute.Tensor, acc: cute.Tensor, xbase: Int32, g: Int32, tq: Int32, xrow_sw: Int32,
                  n_atoms: cutlass.Constexpr):
        """One K step over the first ``n_atoms`` route atoms; independent MMAs interleaved for ILP."""
        bfr = cute.make_rmem_tensor((8, n_atoms), Int32)
        for na in cutlass.range_constexpr(n_atoms):
            xr = xbase + (na * 8 + g) * 128
            x0 = ld_shared_v4(xr + (((2 * tq) ^ xrow_sw) * 16))
            x1 = ld_shared_v4(xr + (((2 * tq + 1) ^ xrow_sw) * 16))
            for v in cutlass.range_constexpr(4):
                bfr[v, na] = x0[v]
                bfr[4 + v, na] = x1[v]
        for st in cutlass.range_constexpr(4):
            for na in cutlass.range_constexpr(n_atoms):
                for mi in cutlass.range_constexpr(self.ma):
                    d = mma_16816(
                        a[0, st, 0, mi], a[0, st, 1, mi], a[1, st, 0, mi], a[1, st, 1, mi],
                        bfr[2 * st, na], bfr[2 * st + 1, na],
                        acc[0, na, mi], acc[1, na, mi], acc[2, na, mi], acc[3, na, mi],
                    )
                    for v in cutlass.range_constexpr(4):
                        acc[v, na, mi] = d[v]

    @cute.jit
    def epilogue(self, out: cute.Tensor, acc: cute.Tensor, col_route: cute.Tensor, col_w: cute.Tensor,
                 row_s: cute.Tensor, rows: Int32, blk: Int32, mw: Int32, g: Int32, tq: Int32):
        """Columns ``na·8 + 2tq + {0,1}`` are tile routes; accumulator rows ``g`` / ``g+8`` of atom ``b``."""
        bf = cutlass.BFloat16
        for mi in cutlass.range_constexpr(self.ma):
            b = self.ma * mw + mi
            for na in cutlass.range_constexpr(8):
                for c in cutlass.range_constexpr(2):
                    if na * 8 + 2 * tq + c < rows:
                        route = col_route[c, na]
                        if const_expr(self.up):
                            up = acc[c, na, mi] * row_s[0, mi]
                            gate = acc[2 + c, na, mi] * row_s[1, mi]
                            out[route, blk * (TILE_W // 2) + 8 * b + g] = (up * silu(gate)).to(bf)
                        else:
                            m_lo = blk * TILE_W + 16 * b + g
                            out[route, m_lo] = acc[c, na, mi] * (row_s[0, mi] * col_w[c, na])
                            out[route, m_lo + 8] = acc[2 + c, na, mi] * (row_s[1, mi] * col_w[c, na])


# ------------------------------------------------------------------------------------------- route_sum
class RouteSum:
    """``y[n] = Σ_j yr[top_k·n + j]`` (fp32 sum, one bf16 rounding); one CTA per row, 4 outputs per thread."""

    def __init__(self, cols: int, top_k: int):
        assert cols % 4 == 0
        self.cols = cols
        self.top_k = top_k
        self.threads = min(512, -(-(cols // 4) // 32) * 32)

    @cute.jit
    def __call__(self, yr: cute.Tensor, y: cute.Tensor, stream):
        self.kernel(yr, y).launch(grid=[y.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream,
                                  use_pdl=True)

    @cute.kernel
    def kernel(self, yr: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        ld = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=128)
        st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=64)
        v = cute.make_rmem_tensor((4,), Float32)
        acc = cute.make_rmem_tensor((4,), Float32)
        o = cute.make_rmem_tensor((4,), cutlass.BFloat16)
        cute.arch.griddepcontrol_wait()
        for c0 in cutlass.range_constexpr(0, self.cols // 4, self.threads):
            c = c0 + tid
            if c < self.cols // 4:
                acc.fill(0.0)
                for j in cutlass.range_constexpr(self.top_k):
                    cute.copy(ld, cute.zipped_divide(yr[n * self.top_k + j, None], (4,))[None, c], v)
                    acc.store(acc.load() + v.load())
                o.store(acc.load().to(cutlass.BFloat16))
                cute.copy(st, o, cute.zipped_divide(y[n, None], (4,))[None, c])
        cute.arch.griddepcontrol_launch_dependents()


# ------------------------------------------------------------------------------------------- compile + wrappers
SORT_BINS = 256
"""Expert-id bins of ``sort_routes`` (one thread per bin): any expert count up to 256."""

SORT_CAPACITY = 8192
"""Routes staged in shared memory by one ``sort_routes`` variant (top_k·N ≤ 8192: N ≤ 1024 rows); larger calls
compile a variant with the next multiple."""


@common.kernel_cache
def _compile_sort(experts: int, top_k: int, tile: int, capacity: int):
    return common.compile(
        SortRoutes(experts, top_k, tile, capacity),
        common.fake(Int32, (None, top_k), 4),
        common.fake(Int32, (None,)),
        *(common.fake(Int32, (None,)) for _ in range(3)),
        common.fake_stream(),
    )


MMA_CONFIG = {True: (8, 8), False: (6, 8)}
"""(pipeline stages, MMA warps) per weight dtype (q8: 16 KiB per stage, bf16: 24 KiB); one persistent CTA per SM."""


def _sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@common.kernel_cache
def _compile_mma(up: bool, q8: bool, latent: int, hidden: int, top_k: int, stages: int, mma_warps: int):
    wdt = cutlass.Int8 if q8 else cutlass.BFloat16
    bf = cutlass.BFloat16
    if up:
        x = common.fake(bf, (None, None), 8)
        w = common.fake(wdt, (None, 2 * hidden, latent), 16)
        s = common.fake(Float32, (None, 2 * hidden))
        out = common.fake(bf, (None, hidden), 8)
    else:
        x = common.fake(bf, (None, hidden), 8)
        w = common.fake(wdt, (None, latent, hidden), 16)
        s = common.fake(Float32, (None, latent))
        out = common.fake(Float32, (None, latent), 4)
    return common.compile(
        ExpertMMA(up, q8, latent, hidden, top_k, stages, mma_warps),
        x,
        common.fake(Int32, (None,)),
        *(common.fake(Int32, (None,)) for _ in range(3)),
        w, s,
        common.fake(Float32, (None, top_k)),
        out,
        Int32(1),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_route_sum(cols: int, top_k: int):
    return common.compile(
        RouteSum(cols, top_k),
        common.fake(Float32, (None, cols), 4),
        common.fake(cutlass.BFloat16, (None, cols), 4),
        common.fake_stream(),
    )


def _check_tiles(order, tile_expert, tile_start, tile_rows):
    t = tile_rows.shape[0]
    assert order.dtype == tile_expert.dtype == tile_start.dtype == tile_rows.dtype == torch.int32
    assert tile_expert.shape == tile_start.shape == (t,)


def sort_routes(ids: torch.Tensor, order: torch.Tensor, tile_expert: torch.Tensor, tile_start: torch.Tensor,
                tile_rows: torch.Tensor):
    """Stable sort of routes ``r = top_k·n + j`` by expert ``ids[n, j]`` (< 256) into ``order`` i32[k·N]; tile
    ``t`` = routes ``order[tile_start[t] : tile_start[t] + tile_rows[t]]`` of expert ``tile_expert[t]``. Tiles
    are in expert order, ≤ 64 routes each; trailing tiles up to ``T = len(tile_rows)`` get 0 rows. ``T`` must be
    at least ``num_tiles(N, k, E)`` = ``E + ceil(k·N / 64)`` for ids in ``[0, E)``."""
    n, top_k = ids.shape
    _check_tiles(order, tile_expert, tile_start, tile_rows)
    assert ids.dtype == torch.int32 and order.shape == (top_k * n,)
    assert tile_rows.shape[0] > -(-top_k * n // TILE_ROUTES)
    capacity = -(-top_k * n // SORT_CAPACITY) * SORT_CAPACITY
    assert capacity * 4 <= 160 * 1024, "sort_routes stages at most 40960 routes in shared memory"
    _compile_sort(SORT_BINS, top_k, TILE_ROUTES, capacity)(ids, order, tile_expert, tile_start, tile_rows)


def expert_up_mma(raw: torch.Tensor, order: torch.Tensor, tile_expert: torch.Tensor, tile_start: torch.Tensor,
                  tile_rows: torch.Tensor, w13: torch.Tensor, s13: torch.Tensor | None, act: torch.Tensor):
    """Tensor-core ``expert_up`` over the tiles of ``sort_routes`` (same output ``act`` bf16[k·N, H])."""
    q8 = _check_weights(w13, s13)
    _check_tiles(order, tile_expert, tile_start, tile_rows)
    _, rows, latent = w13.shape
    routes = order.shape[0]
    top_k = routes // raw.shape[0]
    assert raw.dtype == act.dtype == torch.bfloat16 and raw.shape[1] > latent
    assert act.shape == (routes, rows // 2) and routes == top_k * raw.shape[0]
    dummy_w = _route_weight_dummy(raw.device, top_k)
    _compile_mma(True, q8, latent, rows // 2, top_k, *MMA_CONFIG[q8])(
        raw, order, tile_expert, tile_start, tile_rows, w13, _scale_arg(w13, s13), dummy_w, act,
        _sm_count(raw.device),
    )


def expert_down_mma(act: torch.Tensor, order: torch.Tensor, tile_expert: torch.Tensor, tile_start: torch.Tensor,
                    tile_rows: torch.Tensor, w: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor | None,
                    yr: torch.Tensor):
    """Tensor-core ``expert_down`` per route: ``yr[r, m] = w[r // k, r % k]·s2[e, m]·(w2[e, m]·act[r])`` f32."""
    q8 = _check_weights(w2, s2)
    _check_tiles(order, tile_expert, tile_start, tile_rows)
    _, latent, hidden = w2.shape
    routes = order.shape[0]
    n, top_k = w.shape
    assert act.dtype == torch.bfloat16 and act.shape == (routes, hidden) and routes == top_k * n
    assert w.dtype == yr.dtype == torch.float32 and yr.shape == (routes, latent)
    _compile_mma(False, q8, latent, hidden, top_k, *MMA_CONFIG[q8])(
        act, order, tile_expert, tile_start, tile_rows, w2, _scale_arg(w2, s2), w, yr, _sm_count(act.device)
    )


def route_sum(yr: torch.Tensor, y: torch.Tensor):
    """``y[n] = Σ_j yr[k·n + j]`` (bf16 out)."""
    n, cols = y.shape
    assert yr.dtype == torch.float32 and y.dtype == torch.bfloat16 and yr.shape[1] == cols
    top_k = yr.shape[0] // n
    assert yr.shape[0] == top_k * n
    _compile_route_sum(cols, top_k)(yr, y)


_RW_DUMMY: dict = {}


def _route_weight_dummy(device, top_k: int) -> torch.Tensor:
    key = (device, top_k)
    if key not in _RW_DUMMY:
        _RW_DUMMY[key] = torch.zeros((1, top_k), dtype=torch.float32, device=device)
    return _RW_DUMMY[key]
