"""CuTe DSL (sm_90a) NVFP4 (W4A16) routed-expert grouped-prefill kernels.

Implements the exact four-kernel grouped prefill pipeline from ``nvfp4_moe_prefill.cu`` in CuTe DSL, reading
the repacked weight blob produced by ``prepare_nvfp4_moe_weights``:
1. ``RoutingCount``: per-chunk stable ranking of (token, k) pairs by expert + K-order permutation of ``x``.
2. ``RoutingPlace``: global expert prefix scans, tile records, cost lines, and pair placement.
3. ``PrefillGateUp``: persistent CTA-per-SM ``wgmma.m64nNk16`` gate/up + SiLU-and-mul into swizzled ``act``
   chunks, plus CTA ``ctas`` building the longest-first ``down_order`` work queue.
4. ``PrefillDown``: persistent warp-specialized ``wgmma.m64nNk16`` down projection (``setmaxnreg`` 40/232/168)
   with dynamic ticket scheduling, release-decrement token completion tracking, and deterministic in-order
   fixed-order reduction into ``output``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import common
from .nvfp4_moe_cute import (
    EXPERT_BYTES,
    EXPERT_GATE_UP_BYTES,
    HIDDEN_SIZE,
    NUM_EXPERTS,
    TILE_BYTES,
    TILE_CODE_BYTES,
    TOP_K,
    UNITS_PER_EXPERT,
    _asm,
    atom_add_gmem_i32,
    atom_add_smem_i32,
    bulk_copy_to_shared_plain,
    cp_async_16,
    cp_async_wait_all,
    decode_fragment,
    f32x2_to_bf16x2,
    fence_async_shared,
    lanemask_lt_u32,
    ld_gmem_acq_i32,
    ld_gmem_cg_i32,
    ld_gmem_cg_v4_f32,
    ld_gmem_cg_v4_u32,
    ld_gmem_f32,
    ld_gmem_i32,
    ld_gmem_v2_i32,
    ld_gmem_v4_u32,
    ld_smem_u8,
    ld_smem_u16,
    ld_smem_u32,
    ld_smem_v4_u32,
    match_any_sync,
    mbarrier_arrive,
    mbarrier_arrive_expect_tx,
    mbarrier_init,
    mbarrier_init_fence,
    mbarrier_wait,
    nanosleep,
    popc_u32,
    prefetch_to_l2,
    red_rel_dec_gmem_i32,
    scale_halves,
    shfl_idx_i32,
    shfl_up_i32,
    silu_approx_f32,
    st_gmem_f32,
    st_gmem_u32,
    st_gmem_v2_u32,
    st_gmem_v4_u32,
    st_smem_u16,
    st_smem_u32,
)

# ------------------------------------------------------------------------------------------- constants
PREFILL_MAX_TOKENS = 4096

SWIZZLE_ROW_BYTES = 128
SWIZZLE_ATOM_BYTES = 1024
COLUMN_CHUNKS = 2560 // 64  # 40

THREADS = 384  # warpgroup 0: producers; warpgroups 1 and 2: consumers
CONSUMER_WARPS = 8

GATE_UP_TILE_TOKENS = 64
BLOCKS_PER_EXPERT = 80
BLOCK_BYTES = 4 * TILE_BYTES  # 23040
HALF_CODE_BYTES = 2560
HALF_SCALE_BYTES = 320
STAGE_TILE_BYTES = HALF_CODE_BYTES + HALF_SCALE_BYTES  # 2880
GATE_UP_STAGE_BYTES = 4 * STAGE_TILE_BYTES  # 11520
GATE_UP_STAGES = 12
X_GROUP_BYTES = GATE_UP_TILE_TOKENS * SWIZZLE_ROW_BYTES  # 8192
GATHER_THREADS = 96
GATE_UP_SMEM_RING = 10 * X_GROUP_BYTES  # 81920
GATE_UP_SMEM_BARRIERS = GATE_UP_SMEM_RING + GATE_UP_STAGES * GATE_UP_STAGE_BYTES
GATE_UP_SMEM_TOKENS = GATE_UP_SMEM_BARRIERS + (2 * GATE_UP_STAGES + 2) * 8
GATE_UP_SMEM_BYTES = GATE_UP_SMEM_TOKENS + 2 * GATE_UP_TILE_TOKENS * 4
assert GATE_UP_SMEM_BYTES <= 227 * 1024

DOWN_TILE_TOKENS = 64
DOWN_UNITS_PER_STAGE = 4
CHUNKS_PER_EXPERT = UNITS_PER_EXPERT // DOWN_UNITS_PER_STAGE  # 40
ACT_STAGE_BYTES = DOWN_TILE_TOKENS * SWIZZLE_ROW_BYTES  # 8192
DOWN_STAGE_WEIGHT_BYTES = DOWN_UNITS_PER_STAGE * TILE_BYTES  # 23040
DOWN_STAGES = 7
DOWN_SMEM_WEIGHTS = DOWN_STAGES * ACT_STAGE_BYTES
PIECE_RING = 4
DOWN_SMEM_BARRIERS = DOWN_SMEM_WEIGHTS + DOWN_STAGES * DOWN_STAGE_WEIGHT_BYTES
DOWN_SMEM_PIECES = DOWN_SMEM_BARRIERS + (2 * DOWN_STAGES + 3 * PIECE_RING) * 8
DOWN_SMEM_BYTES = DOWN_SMEM_PIECES + PIECE_RING * 32
assert DOWN_SMEM_PIECES % 16 == 0 and DOWN_SMEM_BYTES <= 227 * 1024

PARTIAL_SLOT_FLOATS = DOWN_TILE_TOKENS * HIDDEN_SIZE  # 40960
LAUNCH_REGISTERS = 168
PRODUCER_REGISTERS = 40
CONSUMER_REGISTERS = 232
REGISTER_BARRIER = 1
QUEUE_BARRIER = 2
GATHER_BARRIER = 3

GATE_UP_BLOCK_MEM_COST = 12
GATE_UP_SEGMENT_COST = 24
DOWN_CHUNK_MEM_COST = 12
DOWN_SEGMENT_COST = 64

FULL_DOWN_TILE_COST = (DOWN_SEGMENT_COST + DOWN_TILE_TOKENS // 2) + CHUNKS_PER_EXPERT * (
    DOWN_CHUNK_MEM_COST + DOWN_TILE_TOKENS // 8
)

MAX_DOWN_SLOTS = 2048
QUEUE_BUCKETS = 32
QUEUE_BUCKET_COST = 32

ROUTING_CHUNK_TOKENS = 128
ROUTING_CHUNK_PAIRS = ROUTING_CHUNK_TOKENS * TOP_K  # 1024
ROUTING_THREADS = NUM_EXPERTS  # 256
ROUTING_WARPS = ROUTING_THREADS // 32  # 8
ROUTING_WARP_PAIRS = ROUTING_CHUNK_PAIRS // ROUTING_WARPS  # 128
SUM_UNITS_PER_TOKEN = HIDDEN_SIZE // 128  # 5


class RoutingLayout:
    """Compile-time offsets (in ints) of all scratch arrays inside the routing buffer."""

    def __init__(self, max_tokens: int = PREFILL_MAX_TOKENS):
        r4 = lambda v: (v + 3) // 4 * 4  # noqa: E731
        self.max_tokens = max_tokens
        self.max_pairs = max_tokens * TOP_K
        self.max_positions = self.max_pairs + 7 * NUM_EXPERTS
        self.max_gate_up_tiles = self.max_pairs // GATE_UP_TILE_TOKENS + NUM_EXPERTS
        self.max_down_tiles = self.max_pairs // DOWN_TILE_TOKENS + NUM_EXPERTS
        off = 0
        self.pair_position = off; off += r4(self.max_pairs)
        self.position_token = off; off += r4(self.max_positions)
        self.gate_up_tiles = off; off += 4 * self.max_gate_up_tiles
        self.gate_up_cost_start = off; off += r4(self.max_gate_up_tiles + 1)
        self.down_tiles = off; off += 4 * self.max_down_tiles
        self.down_cost_start = off; off += r4(self.max_down_tiles + 1)
        self.expert_position = off; off += NUM_EXPERTS
        self.expert_down_tile = off; off += NUM_EXPERTS
        self.expert_count = off; off += NUM_EXPERTS
        self.expert_down_cost = off; off += NUM_EXPERTS
        self.pair_combine = off; off += 2 * r4(self.max_pairs)
        self.totals = off; off += 4
        self.max_chunks = (max_tokens + ROUTING_CHUNK_TOKENS - 1) // ROUTING_CHUNK_TOKENS
        self.chunk_counts = off; off += self.max_chunks * NUM_EXPERTS
        self.token_remaining = off; off += r4(max_tokens)
        self.down_order = off; off += 8 * MAX_DOWN_SLOTS
        self.down_queue = off; off += 4
        self.ints = off
        self.chunk_rows = self.max_positions + DOWN_TILE_TOKENS


def routing_ints(max_tokens: int = PREFILL_MAX_TOKENS) -> int:
    return RoutingLayout(max_tokens).ints


def act_elements(max_tokens: int = PREFILL_MAX_TOKENS) -> int:
    return COLUMN_CHUNKS * RoutingLayout(max_tokens).chunk_rows * 64


def partial_output_floats(max_tokens: int, ctas: int) -> int:
    return (ctas + RoutingLayout(max_tokens).max_down_tiles) * PARTIAL_SLOT_FLOATS


# ------------------------------------------------------------------------------------------- WGMMA & PTX helpers
@dsl_user_op
def swizzled_descriptor(smem_addr: Int32, *, loc=None, ip=None) -> Int64:
    """128-byte-swizzled K-major bf16 shared-memory matrix descriptor for wgmma."""
    return Int64(
        _asm(
            [T.i64()],
            [Int32(smem_addr)],
            "{\n.reg .u32 t;\n.reg .u64 q;\n"
            "and.b32 t, $1, 0x3FFFF;\n"
            "shr.u32 t, t, 4;\n"
            "cvt.u64.u32 q, t;\n"
            "or.b64 $0, q, 0x4000004000010000;\n}",
            "=l,r",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def advance_descriptor(desc: Int64, nbytes: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            [T.i64()],
            [Int64(desc), Int32(nbytes)],
            "{\n.reg .u32 s;\n.reg .u64 q;\n"
            "shr.u32 s, $2, 4;\n"
            "cvt.u64.u32 q, s;\n"
            "add.u64 $0, $1, q;\n}",
            "=l,l,r",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def wgmma_fence(*, loc=None, ip=None):
    _asm([], [], "wgmma.fence.sync.aligned;", "~{memory}", True, loc, ip)


@dsl_user_op
def wgmma_commit(*, loc=None, ip=None):
    _asm([], [], "wgmma.commit_group.sync.aligned;", "~{memory}", True, loc, ip)


@dsl_user_op
def wgmma_wait(pending: cutlass.Constexpr[int], *, loc=None, ip=None):
    _asm([], [], f"wgmma.wait_group.sync.aligned {int(pending)};", "~{memory}", True, loc, ip)


@dsl_user_op
def fence_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm([T.f32()], [Float32(val)], "", "=f,0,~{memory}", True, loc, ip)[0])


@dsl_user_op
def swap_bf16_pair(mine: Int32, odd: Int32, *, loc=None, ip=None) -> Int32:
    """Exchange one bf16 half between lanes g and g^1 (lane ^ 4) so each holds two adjacent columns."""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(mine), Int32(odd)],
            "{\n.reg .pred is_odd;\n.reg .u32 hi, lo, sent, recv, p_odd, p_even;\n"
            "setp.ne.u32 is_odd, $2, 0;\n"
            "and.b32 lo, $1, 0xFFFF;\n"
            "shr.u32 hi, $1, 16;\n"
            "selp.u32 sent, lo, hi, is_odd;\n"
            "shfl.sync.bfly.b32 recv, sent, 4, 0x1f, 0xffffffff;\n"
            "and.b32 p_odd, $1, 0xFFFF0000;\n"
            "or.b32 p_odd, p_odd, recv;\n"
            "shl.b32 p_even, recv, 16;\n"
            "or.b32 p_even, p_even, lo;\n"
            "selp.u32 $0, p_odd, p_even, is_odd;\n}",
            "=r,r,r",
            True,
            loc,
            ip,
        )[0]
    )


def _make_wgmma_op(n: int):
    k = n // 2
    d_out = ", ".join(f"${i}" for i in range(k))
    a_base = 2 * k
    a_ops = f"${a_base}, ${a_base + 1}, ${a_base + 2}, ${a_base + 3}"
    desc_op = f"${a_base + 4}"
    acc_op = f"${a_base + 5}"
    ptx = (
        f"{{\n.reg .pred p;\nsetp.ne.b32 p, {acc_op}, 0;\n"
        f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
        f"{{{d_out}}}, {{{a_ops}}}, {desc_op}, p, 1, 1, 0;\n}}"
    )
    constraints = ",".join(["=f"] * k + [str(i) for i in range(k)] + ["r", "r", "r", "r", "l", "r"])

    @dsl_user_op
    def _op(d_list, a0: Int32, a1: Int32, a2: Int32, a3: Int32, desc: Int64, acc_flag: Int32, *, loc=None, ip=None):
        args = [Float32(v) for v in d_list] + [Int32(a0), Int32(a1), Int32(a2), Int32(a3), Int64(desc), Int32(acc_flag)]
        out = _asm([T.f32()] * k, args, ptx, constraints, True, loc, ip)
        return tuple(Float32(v) for v in out)

    return _op


wgmma_m64n16 = _make_wgmma_op(16)
wgmma_m64n32 = _make_wgmma_op(32)
wgmma_m64n48 = _make_wgmma_op(48)
wgmma_m64n64 = _make_wgmma_op(64)


@cute.jit
def wgmma_m64_tensor(acc: cute.Tensor, a0: Int32, a1: Int32, a2: Int32, a3: Int32,
                     desc: Int64, acc_flag: Int32, n: cutlass.Constexpr[int]):
    k: cutlass.Constexpr = n // 2
    vals = [acc[i] for i in range(k)]
    if const_expr(n == 16):
        out = wgmma_m64n16(vals, a0, a1, a2, a3, desc, acc_flag)
    elif const_expr(n == 32):
        out = wgmma_m64n32(vals, a0, a1, a2, a3, desc, acc_flag)
    elif const_expr(n == 48):
        out = wgmma_m64n48(vals, a0, a1, a2, a3, desc, acc_flag)
    else:
        out = wgmma_m64n64(vals, a0, a1, a2, a3, desc, acc_flag)
    for i in cutlass.range_constexpr(k):
        acc[i] = out[i]


@cute.jit
def wgmma_m64_row(acc: cute.Tensor, row: cutlass.Constexpr[int], a0: Int32, a1: Int32, a2: Int32, a3: Int32,
                  desc: Int64, acc_flag: Int32, n: cutlass.Constexpr[int]):
    k: cutlass.Constexpr = n // 2
    vals = [acc[row, i] for i in range(k)]
    if const_expr(n == 16):
        out = wgmma_m64n16(vals, a0, a1, a2, a3, desc, acc_flag)
    elif const_expr(n == 32):
        out = wgmma_m64n32(vals, a0, a1, a2, a3, desc, acc_flag)
    elif const_expr(n == 48):
        out = wgmma_m64n48(vals, a0, a1, a2, a3, desc, acc_flag)
    else:
        out = wgmma_m64n64(vals, a0, a1, a2, a3, desc, acc_flag)
    for i in cutlass.range_constexpr(k):
        acc[row, i] = out[i]


# ------------------------------------------------------------------------------------------- cost-line helpers
@cute.jit
def gate_up_block_cost(tokens: Int32) -> Int32:
    return Int32(GATE_UP_BLOCK_MEM_COST) + tokens // Int32(5)


@cute.jit
def gate_up_segment_cost(tokens: Int32) -> Int32:
    return Int32(GATE_UP_SEGMENT_COST) + (tokens >> 1)


@cute.jit
def down_chunk_cost(tokens: Int32) -> Int32:
    return Int32(DOWN_CHUNK_MEM_COST) + (tokens >> 3)


@cute.jit
def down_segment_cost(tokens: Int32) -> Int32:
    return Int32(DOWN_SEGMENT_COST) + (tokens >> 1)


@cute.jit
def range_start(cta: Int32, total_cost: Int32, ctas: Int32) -> Int32:
    return Int32((Int64(cta) * Int64(total_cost)) // Int64(ctas))


@cute.jit
def cta_at(position: Int32, total_cost: Int32, ctas: Int32) -> Int32:
    return Int32(((Int64(position) + Int64(1)) * Int64(ctas) - Int64(1)) // Int64(total_cost))


@cute.jit
def first_tile_after(cost_start_addr: Int64, num_tiles: Int32, begin: Int32) -> Int32:
    lo = Int32(0)
    hi = num_tiles
    while lo < hi:
        mid = (lo + hi) >> 1
        if ld_gmem_i32(cost_start_addr + Int64((mid + 1) * 4)) > begin:
            hi = mid
        else:
            lo = mid + 1
    return lo


@cute.jit
def next_gate_up_piece(tiles_addr: Int64, cost_start_addr: Int64, num_tiles: Int32,
                       begin: Int32, end: Int32, tile: Int32):
    """Returns ``(found, tile, item_begin, item_end)``."""
    found = Int32(0)
    ib = Int32(0)
    ie = Int32(0)
    while (tile < num_tiles) & (found == 0):
        cs = ld_gmem_i32(cost_start_addr + Int64(tile * 4))
        if cs >= end:
            tile = num_tiles
        else:
            tokens = ld_gmem_i32(tiles_addr + Int64(tile * 16 + 12))
            first = cs + gate_up_segment_cost(tokens)
            ic = gate_up_block_cost(tokens)
            ib = Int32(0) if begin <= first else cutlass.min(Int32(BLOCKS_PER_EXPERT), (begin - first + ic - 1) // ic)
            ie = Int32(0) if end <= first else cutlass.min(Int32(BLOCKS_PER_EXPERT), (end - first + ic - 1) // ic)
            if ib < ie:
                found = Int32(1)
            else:
                tile = tile + 1
    return found, tile, ib, ie


@cute.jit
def exclusive_scan_experts(val: Int32, warp_sums_addr: Int32, thread: Int32):
    """Exclusive scan over 256 threads; returns ``(prefix, total)``."""
    lane = thread & 31
    warp = thread >> 5
    incl = val
    for s in cutlass.range_constexpr(5):
        off: cutlass.Constexpr = 1 << s
        other = shfl_up_i32(incl, off)
        if lane >= off:
            incl = incl + other
    if (warp < NUM_EXPERTS // 32) & (lane == 31):
        st_smem_u32(warp_sums_addr + warp * 4, incl)
    cute.arch.sync_threads()
    base = Int32(0)
    total = Int32(0)
    for w in cutlass.range_constexpr(NUM_EXPERTS // 32):
        ws = ld_smem_u32(warp_sums_addr + w * 4)
        if w < warp:
            base = base + ws
        total = total + ws
    cute.arch.sync_threads()
    return base + incl - val, total


# ------------------------------------------------------------------------------------------- 1. RoutingCount
class RoutingCount:
    """Rank (token, k) pairs within each 128-token chunk and permute ``x`` columns into blob K order."""

    def __init__(self, max_tokens: int = PREFILL_MAX_TOKENS):
        self.R = RoutingLayout(max_tokens)
        self.smem_hist = 0
        self.smem_pair_expert = ROUTING_WARPS * NUM_EXPERTS * 4  # 8192
        self.smem_bytes = self.smem_pair_expert + ROUTING_CHUNK_PAIRS  # 9216

    @cute.jit
    def __call__(self, topk_ids: cute.Tensor, x: cute.Tensor, routing: cute.Tensor,
                 x_permuted: cute.Tensor, stream):
        num_tokens = cute.size(x, mode=[0])
        chunks = (num_tokens + ROUTING_CHUNK_TOKENS - 1) // ROUTING_CHUNK_TOKENS
        permute_ctas = (num_tokens * 40 + ROUTING_THREADS - 1) // ROUTING_THREADS
        self.kernel(topk_ids, x, routing, x_permuted, chunks).launch(
            grid=[chunks + permute_ctas, 1, 1],
            block=[ROUTING_THREADS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, topk_ids: cute.Tensor, x: cute.Tensor, routing: cute.Tensor,
               x_permuted: cute.Tensor, chunks: Int32):
        cute.arch.griddepcontrol_launch_dependents()
        R = self.R
        cta, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        num_tokens = cute.size(x, mode=[0])

        if cta >= chunks:
            item = (cta - chunks) * ROUTING_THREADS + thread
            if item < num_tokens * 40:
                token = item // 40
                group = (item // 4) % 10
                lane_col = item % 4
                src = x.iterator.toint() + Int64((token * HIDDEN_SIZE + group * 64 + lane_col * 16) * 2)
                w0, w1, w2, w3 = ld_gmem_v4_u32(src)
                w4, w5, w6, w7 = ld_gmem_v4_u32(src + Int64(16))
                words = (w0, w1, w2, w3, w4, w5, w6, w7)
                dst = x_permuted.iterator.toint() + Int64((token * HIDDEN_SIZE + group * 64) * 2)
                for kt in cutlass.range_constexpr(4):
                    for pair in cutlass.range_constexpr(2):
                        st_gmem_u32(dst + Int64((kt * 8 + pair * 4 + lane_col) * 4), words[kt * 2 + pair])
        else:
            smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16).toint()
            warp = thread >> 5
            lane = thread & 31
            first_pair = cta * ROUTING_CHUNK_PAIRS
            pairs = cutlass.min(Int32(ROUTING_CHUNK_TOKENS), num_tokens - cta * ROUTING_CHUNK_TOKENS) * TOP_K

            for w in cutlass.range_constexpr(ROUTING_WARPS):
                st_smem_u32(smem + self.smem_hist + (w * NUM_EXPERTS + thread) * 4, Int32(0))

            ids_base = topk_ids.iterator.toint() + Int64(first_pair * 4)
            q_pairs = pairs >> 2
            i = thread
            while i < q_pairs:
                ix, iy, iz, iw = ld_gmem_v4_u32(ids_base + Int64(i * 16))
                packed = (ix & 0xFF) | ((iy & 0xFF) << 8) | ((iz & 0xFF) << 16) | ((iw & 0xFF) << 24)
                st_smem_u32(smem + self.smem_pair_expert + i * 4, packed)
                i = i + ROUTING_THREADS
            cute.arch.sync_threads()

            pair_begin = cutlass.min(pairs, warp * ROUTING_WARP_PAIRS)
            pair_end = cutlass.min(pairs, (warp + 1) * ROUTING_WARP_PAIRS)
            lt = lanemask_lt_u32()
            experts = cute.make_rmem_tensor((ROUTING_WARP_PAIRS // 32,), Int32)
            ranks = cute.make_rmem_tensor((ROUTING_WARP_PAIRS // 32,), Int32)
            hist_warp = smem + self.smem_hist + warp * NUM_EXPERTS * 4

            for r in cutlass.range_constexpr(ROUTING_WARP_PAIRS // 32):
                pair = pair_begin + r * 32 + lane
                valid = pair < pair_end
                e = ld_smem_u8(smem + self.smem_pair_expert + pair) if valid else (NUM_EXPERTS + lane)
                experts[r] = e
                same = match_any_sync(e)
                lower = same & lt
                if valid:
                    ranks[r] = ld_smem_u32(hist_warp + e * 4) + popc_u32(lower)
                else:
                    ranks[r] = Int32(0)
                cute.arch.sync_warp()
                if valid & (lower == 0):
                    st_smem_u32(hist_warp + e * 4, ld_smem_u32(hist_warp + e * 4) + popc_u32(same))
                cute.arch.sync_warp()
            cute.arch.sync_threads()

            count = Int32(0)
            for w in cutlass.range_constexpr(ROUTING_WARPS):
                haddr = smem + self.smem_hist + (w * NUM_EXPERTS + thread) * 4
                val = ld_smem_u32(haddr)
                st_smem_u32(haddr, count)
                count = count + val
            r_addr = routing.iterator.toint()
            st_gmem_u32(r_addr + Int64((R.chunk_counts + cta * NUM_EXPERTS + thread) * 4), count)
            cute.arch.sync_threads()

            for r in cutlass.range_constexpr(ROUTING_WARP_PAIRS // 32):
                pair = pair_begin + r * 32 + lane
                if pair < pair_end:
                    e = experts[r]
                    st_gmem_u32(
                        r_addr + Int64((R.pair_position + first_pair + pair) * 4),
                        ld_smem_u32(hist_warp + e * 4) + ranks[r],
                    )


# ------------------------------------------------------------------------------------------- 2. RoutingPlace
class RoutingPlace:
    """Global expert scans, tile records, cost lines, pair placement, and per-token combine counts."""

    def __init__(self, max_tokens: int = PREFILL_MAX_TOKENS):
        self.R = RoutingLayout(max_tokens)
        self.off_ec = 0
        self.off_ep = NUM_EXPERTS * 4
        self.off_edt = 2 * NUM_EXPERTS * 4
        self.off_edc = 3 * NUM_EXPERTS * 4
        self.off_ecf = 4 * NUM_EXPERTS * 4
        self.off_ws = 5 * NUM_EXPERTS * 4
        self.off_ts = self.off_ws + (NUM_EXPERTS // 32) * 4
        self.smem_bytes = self.off_ts + ROUTING_CHUNK_TOKENS * 4

    @cute.jit
    def __call__(self, topk_ids: cute.Tensor, routing: cute.Tensor, num_tokens: Int32, ctas: Int32, stream):
        chunks = (num_tokens + ROUTING_CHUNK_TOKENS - 1) // ROUTING_CHUNK_TOKENS
        self.kernel(topk_ids, routing, num_tokens, chunks, ctas).launch(
            grid=[chunks, 1, 1],
            block=[ROUTING_THREADS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, topk_ids: cute.Tensor, routing: cute.Tensor, num_tokens: Int32, chunks: Int32, ctas: Int32):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        R = self.R
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16).toint()
        cta, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        r_addr = routing.iterator.toint()

        if thread < ROUTING_CHUNK_TOKENS:
            st_smem_u32(smem + self.off_ts + thread * 4, Int32(0))

        count = Int32(0)
        before = Int32(0)
        ch = Int32(0)
        while ch < chunks:
            val = ld_gmem_i32(r_addr + Int64((R.chunk_counts + ch * NUM_EXPERTS + thread) * 4))
            if ch < cta:
                before = before + val
            count = count + val
            ch = ch + 1

        gu_tile_cnt = (count + GATE_UP_TILE_TOKENS - 1) // GATE_UP_TILE_TOKENS
        dn_tile_cnt = (count + DOWN_TILE_TOKENS - 1) // DOWN_TILE_TOKENS
        gu_cost = Int32(0)
        i = Int32(0)
        while i < gu_tile_cnt:
            toks = ((cutlass.min(Int32(GATE_UP_TILE_TOKENS), count - i * GATE_UP_TILE_TOKENS) + 15) // 16) * 16
            gu_cost = gu_cost + gate_up_segment_cost(toks) + BLOCKS_PER_EXPERT * gate_up_block_cost(toks)
            i = i + 1
        dn_cost = Int32(0)
        i = Int32(0)
        while i < dn_tile_cnt:
            toks = ((cutlass.min(Int32(DOWN_TILE_TOKENS), count - i * DOWN_TILE_TOKENS) + 15) // 16) * 16
            dn_cost = dn_cost + down_segment_cost(toks) + CHUNKS_PER_EXPERT * down_chunk_cost(toks)
            i = i + 1

        ws_addr = smem + self.off_ws
        position, _ = exclusive_scan_experts((count + 7) & Int32(-8), ws_addr, thread)
        gu_tile, tot_gu_tiles = exclusive_scan_experts(gu_tile_cnt, ws_addr, thread)
        gu_cost_first, tot_gu_cost = exclusive_scan_experts(gu_cost, ws_addr, thread)
        dn_tile, tot_dn_tiles = exclusive_scan_experts(dn_tile_cnt, ws_addr, thread)
        dn_cost_first, tot_dn_cost = exclusive_scan_experts(dn_cost, ws_addr, thread)
        tot_dn_cost = cutlass.max(tot_dn_cost, ctas * down_chunk_cost(Int32(DOWN_TILE_TOKENS)))

        st_smem_u32(smem + self.off_ec + thread * 4, count)
        st_smem_u32(smem + self.off_ep + thread * 4, position)
        st_smem_u32(smem + self.off_edt + thread * 4, dn_tile)
        st_smem_u32(smem + self.off_edc + thread * 4, dn_cost_first)
        st_smem_u32(smem + self.off_ecf + thread * 4, before)

        if cta == 0:
            st_gmem_u32(r_addr + Int64((R.expert_position + thread) * 4), position)
            st_gmem_u32(r_addr + Int64((R.expert_down_tile + thread) * 4), dn_tile)
            st_gmem_u32(r_addr + Int64((R.expert_count + thread) * 4), count)
            st_gmem_u32(r_addr + Int64((R.expert_down_cost + thread) * 4), dn_cost_first)
            gu_tiles_addr = r_addr + Int64(R.gate_up_tiles * 4)
            dn_tiles_addr = r_addr + Int64(R.down_tiles * 4)
            cur_guc = gu_cost_first
            j = Int32(0)
            while j < gu_tile_cnt:
                fp = position + j * GATE_UP_TILE_TOKENS
                cnt = cutlass.min(Int32(GATE_UP_TILE_TOKENS), count - j * GATE_UP_TILE_TOKENS)
                toks = ((cnt + 15) // 16) * 16
                st_gmem_v4_u32(gu_tiles_addr + Int64((gu_tile + j) * 16), thread, fp, cnt, toks)
                st_gmem_u32(r_addr + Int64((R.gate_up_cost_start + gu_tile + j) * 4), cur_guc)
                cur_guc = cur_guc + gate_up_segment_cost(toks) + BLOCKS_PER_EXPERT * gate_up_block_cost(toks)
                j = j + 1
            cur_dnc = dn_cost_first
            j = Int32(0)
            while j < dn_tile_cnt:
                fp = position + j * DOWN_TILE_TOKENS
                cnt = cutlass.min(Int32(DOWN_TILE_TOKENS), count - j * DOWN_TILE_TOKENS)
                toks = ((cnt + 15) // 16) * 16
                st_gmem_v4_u32(dn_tiles_addr + Int64((dn_tile + j) * 16), thread, fp, cnt, toks)
                st_gmem_u32(r_addr + Int64((R.down_cost_start + dn_tile + j) * 4), cur_dnc)
                cur_dnc = cur_dnc + down_segment_cost(toks) + CHUNKS_PER_EXPERT * down_chunk_cost(toks)
                j = j + 1
            if thread == 0:
                st_gmem_u32(r_addr + Int64((R.gate_up_cost_start + tot_gu_tiles) * 4), tot_gu_cost)
                st_gmem_u32(r_addr + Int64((R.down_cost_start + tot_dn_tiles) * 4), tot_dn_cost)
                st_gmem_v4_u32(r_addr + Int64(R.totals * 4), tot_gu_tiles, tot_gu_cost, tot_dn_tiles, tot_dn_cost)
        cute.arch.sync_threads()

        ids_addr = topk_ids.iterator.toint()
        first_pair = cta * ROUTING_CHUNK_PAIRS
        pairs = cutlass.min(Int32(ROUTING_CHUNK_TOKENS), num_tokens - cta * ROUTING_CHUNK_TOKENS) * TOP_K
        k = thread
        while k < pairs:
            pair = first_pair + k
            e = ld_gmem_i32(ids_addr + Int64(pair * 4)) & (NUM_EXPERTS - 1)
            tok = pair // TOP_K
            local = ld_smem_u32(smem + self.off_ecf + e * 4) + ld_gmem_i32(r_addr + Int64((R.pair_position + pair) * 4))
            sorted_pos = ld_smem_u32(smem + self.off_ep + e * 4) + local
            st_gmem_u32(r_addr + Int64((R.pair_position + pair) * 4), sorted_pos)
            st_gmem_u32(r_addr + Int64((R.position_token + sorted_pos) * 4), tok)
            tidx = local // DOWN_TILE_TOKENS
            ec = ld_smem_u32(smem + self.off_ec + e * 4)
            toks = ((cutlass.min(Int32(DOWN_TILE_TOKENS), ec - tidx * DOWN_TILE_TOKENS) + 15) // 16) * 16
            fc = ld_smem_u32(smem + self.off_edc + e * 4) + tidx * FULL_DOWN_TILE_COST + down_segment_cost(toks)
            cta_first = cta_at(fc, tot_dn_cost, ctas)
            cta_last = cta_at(fc + (CHUNKS_PER_EXPERT - 1) * down_chunk_cost(toks), tot_dn_cost, ctas)
            nslots = cta_last - cta_first + 1
            first_slot_row = (cta_first + ld_smem_u32(smem + self.off_edt + e * 4) + tidx) * DOWN_TILE_TOKENS + (
                local % DOWN_TILE_TOKENS
            )
            st_gmem_v2_u32(r_addr + Int64((R.pair_combine + 2 * pair) * 4), first_slot_row, nslots)
            atom_add_smem_i32(smem + self.off_ts + (tok - cta * ROUTING_CHUNK_TOKENS) * 4, nslots)
            k = k + ROUTING_THREADS
        cute.arch.sync_threads()

        first_tok = cta * ROUTING_CHUNK_TOKENS
        if thread < cutlass.min(Int32(ROUTING_CHUNK_TOKENS), num_tokens - first_tok):
            st_gmem_u32(
                r_addr + Int64((R.token_remaining + first_tok + thread) * 4),
                ld_smem_u32(smem + self.off_ts + thread * 4),
            )


# ------------------------------------------------------------------------------------------- 3. PrefillGateUp
class PrefillGateUp:
    """Persistent wgmma gate/up + SiLU-and-mul kernel; CTA ``ctas`` builds the longest-first down queue."""

    def __init__(self, max_tokens: int = PREFILL_MAX_TOKENS):
        self.R = RoutingLayout(max_tokens)

    @cute.jit
    def __call__(self, x_permuted: cute.Tensor, routing: cute.Tensor, blob: cute.Tensor,
                 gate_up_scale: cute.Tensor, act: cute.Tensor, ctas: Int32, stream):
        self.kernel(x_permuted, routing, blob, gate_up_scale, act, ctas).launch(
            grid=[ctas + 1, 1, 1],
            block=[THREADS, 1, 1],
            max_number_threads=(THREADS, 1, 1),
            smem=GATE_UP_SMEM_BYTES,
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def queue_tile(self, smem_ec: Int32, smem_ep: Int32, smem_edt: Int32, smem_edc: Int32, tile: Int32):
        lo = Int32(0)
        hi = Int32(NUM_EXPERTS - 1)
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if ld_smem_u32(smem_edt + mid * 4) <= tile:
                lo = mid
            else:
                hi = mid - 1
        idx = tile - ld_smem_u32(smem_edt + lo * 4)
        fp = ld_smem_u32(smem_ep + lo * 4) + idx * DOWN_TILE_TOKENS
        cnt = cutlass.min(Int32(DOWN_TILE_TOKENS), ld_smem_u32(smem_ec + lo * 4) - idx * DOWN_TILE_TOKENS)
        toks = ((cnt + 15) // 16) * 16
        fc = ld_smem_u32(smem_edc + lo * 4) + idx * FULL_DOWN_TILE_COST + down_segment_cost(toks)
        return lo, fp, cnt, toks, fc

    @cute.jit
    def share_chunks(self, cta_i: Int32, fc: Int32, item: Int32, tot_cost: Int32, ctas: Int32):
        b = range_start(cta_i, tot_cost, ctas)
        e = range_start(cta_i + 1, tot_cost, ctas)
        cb = Int32(0) if b <= fc else cutlass.min(Int32(CHUNKS_PER_EXPERT), (b - fc + item - 1) // item)
        ce = Int32(0) if e <= fc else cutlass.min(Int32(CHUNKS_PER_EXPERT), (e - fc + item - 1) // item)
        return cb, ce

    @cute.jit
    def queue_bucket(self, toks: Int32, nchunks: Int32) -> Int32:
        cost = down_segment_cost(toks) + nchunks * down_chunk_cost(toks)
        return Int32(QUEUE_BUCKETS - 1) - cutlass.min(Int32(QUEUE_BUCKETS - 1), cost // QUEUE_BUCKET_COST)

    @cute.jit
    def build_down_queue(self, smem: Int32, r_addr: Int64, thread: Int32, ctas: Int32):
        R = self.R
        smem_ec = smem
        smem_ep = smem_ec + NUM_EXPERTS * 4
        smem_edt = smem_ep + NUM_EXPERTS * 4
        smem_edc = smem_edt + NUM_EXPERTS * 4
        smem_bs = smem_edc + NUM_EXPERTS * 4
        smem_cnts = smem_bs + QUEUE_BUCKETS * 4  # u16 [QUEUE_BUCKETS, ROUTING_THREADS]

        st_smem_u32(smem_ec + thread * 4, ld_gmem_i32(r_addr + Int64((R.expert_count + thread) * 4)))
        st_smem_u32(smem_ep + thread * 4, ld_gmem_i32(r_addr + Int64((R.expert_position + thread) * 4)))
        st_smem_u32(smem_edt + thread * 4, ld_gmem_i32(r_addr + Int64((R.expert_down_tile + thread) * 4)))
        st_smem_u32(smem_edc + thread * 4, ld_gmem_i32(r_addr + Int64((R.expert_down_cost + thread) * 4)))
        tot_dn_tiles = ld_gmem_i32(r_addr + Int64((R.totals + 2) * 4))
        tot_dn_cost = ld_gmem_i32(r_addr + Int64((R.totals + 3) * 4))
        cute.arch.barrier(barrier_id=QUEUE_BARRIER, number_of_threads=ROUTING_THREADS)

        lane = thread & 31
        warp = thread >> 5
        tpt = (tot_dn_tiles + ROUTING_THREADS - 1) // ROUTING_THREADS
        t_begin = cutlass.min(tot_dn_tiles, thread * tpt)
        t_end = cutlass.min(tot_dn_tiles, t_begin + tpt)

        for b in cutlass.range_constexpr(QUEUE_BUCKETS):
            st_smem_u16(smem_cnts + (b * ROUTING_THREADS + thread) * 2, Int32(0))

        t = t_begin
        while t < t_end:
            _, _, _, toks, fc = self.queue_tile(smem_ec, smem_ep, smem_edt, smem_edc, t)
            item = down_chunk_cost(toks)
            c_first = cta_at(fc, tot_dn_cost, ctas)
            c_last = cta_at(fc + (CHUNKS_PER_EXPERT - 1) * item, tot_dn_cost, ctas)
            ci = c_first
            while ci <= c_last:
                cb, ce = self.share_chunks(ci, fc, item, tot_dn_cost, ctas)
                if cb < ce:
                    bkt = self.queue_bucket(toks, ce - cb)
                    caddr = smem_cnts + (bkt * ROUTING_THREADS + thread) * 2
                    st_smem_u16(caddr, ld_smem_u16(caddr) + 1)
                ci = ci + 1
            t = t + 1
        cute.arch.barrier(barrier_id=QUEUE_BARRIER, number_of_threads=ROUTING_THREADS)

        tpl: cutlass.Constexpr = ROUTING_THREADS // 32  # 8
        bkt = warp
        while bkt < QUEUE_BUCKETS:
            col_addr = smem_cnts + (bkt * ROUTING_THREADS + lane * tpl) * 2
            s_sum = Int32(0)
            for i in cutlass.range_constexpr(tpl):
                s_sum = s_sum + ld_smem_u16(col_addr + i * 2)
            incl = s_sum
            for s in cutlass.range_constexpr(5):
                off: cutlass.Constexpr = 1 << s
                other = shfl_up_i32(incl, off)
                if lane >= off:
                    incl = incl + other
            run = incl - s_sum
            for i in cutlass.range_constexpr(tpl):
                v = ld_smem_u16(col_addr + i * 2)
                st_smem_u16(col_addr + i * 2, run)
                run = run + v
            if lane == 31:
                st_smem_u32(smem_bs + bkt * 4, incl)
            bkt = bkt + ROUTING_WARPS
        cute.arch.barrier(barrier_id=QUEUE_BARRIER, number_of_threads=ROUTING_THREADS)

        if warp == 0:
            tot = ld_smem_u32(smem_bs + lane * 4)
            incl = tot
            for s in cutlass.range_constexpr(5):
                off: cutlass.Constexpr = 1 << s
                other = shfl_up_i32(incl, off)
                if lane >= off:
                    incl = incl + other
            cute.arch.sync_warp()
            st_smem_u32(smem_bs + lane * 4, incl - tot)
            if lane == 31:
                st_gmem_u32(r_addr + Int64((R.down_queue + 0) * 4), Int32(0))
                st_gmem_u32(r_addr + Int64((R.down_queue + 1) * 4), incl)
                st_gmem_u32(r_addr + Int64((R.down_queue + 2) * 4), Int32(0))
        cute.arch.barrier(barrier_id=QUEUE_BARRIER, number_of_threads=ROUTING_THREADS)

        order_addr = r_addr + Int64(R.down_order * 4)
        t = t_begin
        while t < t_end:
            e, fp, cnt, toks, fc = self.queue_tile(smem_ec, smem_ep, smem_edt, smem_edc, t)
            item = down_chunk_cost(toks)
            c_first = cta_at(fc, tot_dn_cost, ctas)
            c_last = cta_at(fc + (CHUNKS_PER_EXPERT - 1) * item, tot_dn_cost, ctas)
            ci = c_first
            while ci <= c_last:
                cb, ce = self.share_chunks(ci, fc, item, tot_dn_cost, ctas)
                if cb < ce:
                    bkt = self.queue_bucket(toks, ce - cb)
                    caddr = smem_cnts + (bkt * ROUTING_THREADS + thread) * 2
                    cur = ld_smem_u16(caddr)
                    st_smem_u16(caddr, cur + 1)
                    pos = ld_smem_u32(smem_bs + bkt * 4) + cur
                    paddr = order_addr + Int64(pos * 32)
                    st_gmem_v4_u32(paddr, e, fp, cnt, toks)
                    st_gmem_v4_u32(paddr + Int64(16), ci + t, cb, ce, Int32(0))
                ci = ci + 1
            t = t + 1

    @cute.jit
    def gate_up_block(self, smem: Int32, full_addr: Int32, empty_addr: Int32, first_stage: Int32,
                      warp_in_group: Int32, lane: Int32, acc: cute.Tensor, n: cutlass.Constexpr[int]):
        a = cute.make_rmem_tensor((2, 4, 4), Int32)
        x_desc = swizzled_descriptor(smem)
        slot = first_stage % GATE_UP_STAGES
        mbarrier_wait(full_addr + slot * 8, (first_stage // GATE_UP_STAGES) & 1)
        tile = smem + GATE_UP_SMEM_RING + slot * GATE_UP_STAGE_BYTES + warp_in_group * STAGE_TILE_BYTES
        w0, w1, w2, w3 = ld_smem_v4_u32(tile + lane * 16)
        scale_bits = ld_smem_u16(tile + HALF_CODE_BYTES + lane * 2)

        for index in cutlass.range_constexpr(10):
            group: cutlass.Constexpr = index % 5
            c0, c1, c2, c3 = w0, w1, w2, w3
            scales = scale_halves(scale_bits)
            cur_slot = slot
            if const_expr(index == 4):
                slot = (first_stage + 1) % GATE_UP_STAGES
                mbarrier_wait(full_addr + slot * 8, ((first_stage + 1) // GATE_UP_STAGES) & 1)
                tile = smem + GATE_UP_SMEM_RING + slot * GATE_UP_STAGE_BYTES + warp_in_group * STAGE_TILE_BYTES
            if const_expr(index < 9):
                next_group: cutlass.Constexpr = (index + 1) % 5
                w0, w1, w2, w3 = ld_smem_v4_u32(tile + next_group * 512 + lane * 16)
                scale_bits = ld_smem_u16(tile + HALF_CODE_BYTES + next_group * 64 + lane * 2)
            buf: cutlass.Constexpr = index & 1
            cur_words = (c0, c1, c2, c3)
            for kt in cutlass.range_constexpr(4):
                f0, f1, f2, f3 = decode_fragment(cur_words[kt], scales)
                a[buf, kt, 0] = f0
                a[buf, kt, 1] = f1
                a[buf, kt, 2] = f2
                a[buf, kt, 3] = f3
            if const_expr(group == 4):
                cute.arch.sync_warp()
                if lane == 0:
                    mbarrier_arrive(empty_addr + cur_slot * 8)
            wgmma_fence()
            for kt in cutlass.range_constexpr(4):
                acc_flag = Int32(1) if const_expr(index > 0 or kt > 0) else Int32(0)
                wgmma_m64_tensor(
                    acc,
                    a[buf, kt, 0], a[buf, kt, 1], a[buf, kt, 2], a[buf, kt, 3],
                    advance_descriptor(x_desc, Int32(index * X_GROUP_BYTES + kt * 32)),
                    acc_flag,
                    n,
                )
            wgmma_commit()
            wgmma_wait(1)
        wgmma_wait(0)
        for i in cutlass.range_constexpr(n // 2):
            acc[i] = fence_f32(acc[i])

    @cute.jit
    def gate_up_epilogue(self, acc: cute.Tensor, mult: Float32, column: Int32,
                         rec_fp: Int32, rec_cnt: Int32, lane: Int32, act_addr: Int64,
                         n: cutlass.Constexpr[int]):
        chunk_rows: cutlass.Constexpr = self.R.chunk_rows
        t = lane & 3
        odd = (lane >> 2) & 1
        pair_col = column & Int32(-2)
        chunk_base = act_addr + Int64(pair_col >> 6) * Int64(chunk_rows * SWIZZLE_ROW_BYTES)
        col_chunk = (pair_col & 63) >> 3
        col_byte = (pair_col & 7) * 2
        first_tok = t * 2 + odd
        first_pos = rec_fp + first_tok
        dst = (
            chunk_base
            + Int64(first_pos) * Int64(SWIZZLE_ROW_BYTES)
            + Int64(((col_chunk ^ (first_pos & 7)) << 4) + col_byte)
        )
        toks_left = rec_cnt - first_tok
        for c in cutlass.range_constexpr(n // 8):
            a0 = silu_approx_f32(acc[4 * c] * mult) * (acc[4 * c + 2] * mult)
            a1 = silu_approx_f32(acc[4 * c + 1] * mult) * (acc[4 * c + 3] * mult)
            mine = f32x2_to_bf16x2(a0, a1)
            packed = swap_bf16_pair(mine, odd)
            if c * 8 < toks_left:
                st_gmem_u32(dst + Int64(c * 8 * SWIZZLE_ROW_BYTES), packed)

    @cute.jit
    def gate_up_piece(self, smem: Int32, full_addr: Int32, empty_addr: Int32, block_begin: Int32, block_end: Int32,
                      block_counter: Int32, consumer: Int32, warp_in_group: Int32, lane: Int32,
                      rec_fp: Int32, rec_cnt: Int32, mult: Float32, act_addr: Int64, x_empty_addr: Int32,
                      n: cutlass.Constexpr[int]):
        acc = cute.make_rmem_tensor((n // 2,), Float32)
        acc.fill(0.0)
        skip = Int32(1) if ((block_counter & 1) != consumer) else Int32(0)
        if block_begin + skip >= block_end:
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(x_empty_addr)
        blk = block_begin
        while blk < block_end:
            seq = block_counter + blk - block_begin
            if (seq & 1) == consumer:
                self.gate_up_block(smem, full_addr, empty_addr, 2 * seq, warp_in_group, lane, acc, n)
                col = (2 * blk + (warp_in_group >> 1)) * 16 + (warp_in_group & 1) * 8 + (lane >> 2)
                cute.arch.sync_warp()
                if (blk + 2 >= block_end) & (lane == 0):
                    mbarrier_arrive(x_empty_addr)
                self.gate_up_epilogue(acc, mult, col, rec_fp, rec_cnt, lane, act_addr, n)
            blk = blk + 1

    @cute.kernel
    def kernel(self, x_permuted: cute.Tensor, routing: cute.Tensor, blob: cute.Tensor,
               gate_up_scale: cute.Tensor, act: cute.Tensor, ctas: Int32):
        R = self.R
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024).toint()
        cta, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        r_addr = routing.iterator.toint()

        if cta == ctas:
            if thread < ROUTING_THREADS:
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
                self.build_down_queue(smem, r_addr, thread, ctas)
        else:
            full_addr = smem + GATE_UP_SMEM_BARRIERS
            empty_addr = full_addr + GATE_UP_STAGES * 8
            x_full_addr = empty_addr + GATE_UP_STAGES * 8
            x_empty_addr = x_full_addr + 8
            warp = cute.arch.make_warp_uniform(thread >> 5)
            lane = thread & 31

            if thread == 0:
                for i in cutlass.range_constexpr(GATE_UP_STAGES):
                    mbarrier_init(full_addr + i * 8, Int32(1))
                    mbarrier_init(empty_addr + i * 8, Int32(4))
                mbarrier_init(x_full_addr, Int32(GATHER_THREADS))
                mbarrier_init(x_empty_addr, Int32(CONSUMER_WARPS))
                mbarrier_init_fence()
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

            tiles_addr = r_addr + Int64(R.gate_up_tiles * 4)
            cost_start_addr = r_addr + Int64(R.gate_up_cost_start * 4)
            pos_tok_addr = r_addr + Int64(R.position_token * 4)
            num_tiles = ld_gmem_i32(r_addr + Int64((R.totals + 0) * 4))
            total_cost = ld_gmem_i32(r_addr + Int64((R.totals + 1) * 4))
            begin = range_start(cta, total_cost, ctas)
            end = range_start(cta + 1, total_cost, ctas)
            tile = first_tile_after(cost_start_addr, num_tiles, begin)

            if warp == 0:
                if lane == 0:
                    blob_addr = blob.iterator.toint()
                    blk_cnt = Int32(0)
                    found, tile, bb, be = next_gate_up_piece(tiles_addr, cost_start_addr, num_tiles, begin, end, tile)
                    while found != 0:
                        e = ld_gmem_i32(tiles_addr + Int64(tile * 16 + 0))
                        e_blob = blob_addr + Int64(e) * Int64(EXPERT_BYTES)
                        blk = bb
                        while blk < be:
                            for half in cutlass.range_constexpr(2):
                                stage = 2 * blk_cnt + half
                                slot = stage % GATE_UP_STAGES
                                if stage >= GATE_UP_STAGES:
                                    mbarrier_wait(empty_addr + slot * 8, ((stage // GATE_UP_STAGES) - 1) & 1)
                                mbar = full_addr + slot * 8
                                mbarrier_arrive_expect_tx(mbar, Int32(GATE_UP_STAGE_BYTES))
                                dst = smem + GATE_UP_SMEM_RING + slot * GATE_UP_STAGE_BYTES
                                for i in cutlass.range_constexpr(4):
                                    src = e_blob + Int64(blk) * Int64(BLOCK_BYTES) + Int64(i * TILE_BYTES)
                                    bulk_copy_to_shared_plain(
                                        dst + i * STAGE_TILE_BYTES,
                                        src + Int64(half * HALF_CODE_BYTES),
                                        Int32(HALF_CODE_BYTES),
                                        mbar,
                                    )
                                    bulk_copy_to_shared_plain(
                                        dst + i * STAGE_TILE_BYTES + HALF_CODE_BYTES,
                                        src + Int64(TILE_CODE_BYTES + half * HALF_SCALE_BYTES),
                                        Int32(HALF_SCALE_BYTES),
                                        mbar,
                                    )
                            blk = blk + 1
                            blk_cnt = blk_cnt + 1
                        tile = tile + 1
                        found, tile, bb, be = next_gate_up_piece(tiles_addr, cost_start_addr, num_tiles, begin, end, tile)
            elif warp < 4:
                gthr = thread - 32
                tok_bufs = smem + GATE_UP_SMEM_TOKENS
                xp_addr = x_permuted.iterator.toint()
                piece = Int32(0)
                found, tile, bb, be = next_gate_up_piece(tiles_addr, cost_start_addr, num_tiles, begin, end, tile)
                while found != 0:
                    _, rec_fp, rec_cnt, _ = ld_gmem_v4_u32(tiles_addr + Int64(tile * 16))
                    toks_smem = tok_bufs + (piece & 1) * (GATE_UP_TILE_TOKENS * 4)
                    if gthr < rec_cnt:
                        st_smem_u32(toks_smem + gthr * 4, ld_gmem_i32(pos_tok_addr + Int64((rec_fp + gthr) * 4)))
                    cute.arch.barrier(barrier_id=GATHER_BARRIER, number_of_threads=GATHER_THREADS)
                    if piece > 0:
                        mbarrier_wait(x_empty_addr, (piece - 1) & 1)
                    n_items = rec_cnt * 80
                    it = gthr
                    while it < n_items:
                        row = it // 80
                        group = (it % 80) >> 3
                        chunk = it & 7
                        tok = ld_smem_u32(toks_smem + row * 4)
                        dst_s = (
                            smem
                            + group * X_GROUP_BYTES
                            + (row >> 3) * SWIZZLE_ATOM_BYTES
                            + (row & 7) * SWIZZLE_ROW_BYTES
                            + ((chunk ^ (row & 7)) << 4)
                        )
                        src_g = xp_addr + Int64((tok * HIDDEN_SIZE + group * 64 + chunk * 8) * 2)
                        cp_async_16(dst_s, src_g)
                        it = it + GATHER_THREADS
                    cp_async_wait_all()
                    fence_async_shared()
                    mbarrier_arrive(x_full_addr)
                    piece = piece + 1
                    tile = tile + 1
                    found, tile, bb, be = next_gate_up_piece(tiles_addr, cost_start_addr, num_tiles, begin, end, tile)
            else:
                consumer = (warp >> 2) - 1
                warp_in_group = warp & 3
                act_addr = act.iterator.toint()
                blk_cnt = Int32(0)
                piece = Int32(0)
                found, tile, bb, be = next_gate_up_piece(tiles_addr, cost_start_addr, num_tiles, begin, end, tile)
                while found != 0:
                    rec_e, rec_fp, rec_cnt, rec_toks = ld_gmem_v4_u32(tiles_addr + Int64(tile * 16))
                    mult = gate_up_scale[rec_e]
                    mbarrier_wait(x_full_addr, piece & 1)
                    if rec_toks == 16:
                        self.gate_up_piece(
                            smem, full_addr, empty_addr, bb, be, blk_cnt, consumer, warp_in_group, lane,
                            rec_fp, rec_cnt, mult, act_addr, x_empty_addr, 16,
                        )
                    elif rec_toks == 32:
                        self.gate_up_piece(
                            smem, full_addr, empty_addr, bb, be, blk_cnt, consumer, warp_in_group, lane,
                            rec_fp, rec_cnt, mult, act_addr, x_empty_addr, 32,
                        )
                    elif rec_toks == 48:
                        self.gate_up_piece(
                            smem, full_addr, empty_addr, bb, be, blk_cnt, consumer, warp_in_group, lane,
                            rec_fp, rec_cnt, mult, act_addr, x_empty_addr, 48,
                        )
                    else:
                        self.gate_up_piece(
                            smem, full_addr, empty_addr, bb, be, blk_cnt, consumer, warp_in_group, lane,
                            rec_fp, rec_cnt, mult, act_addr, x_empty_addr, 64,
                        )
                    blk_cnt = blk_cnt + (be - bb)
                    piece = piece + 1
                    tile = tile + 1
                    found, tile, bb, be = next_gate_up_piece(tiles_addr, cost_start_addr, num_tiles, begin, end, tile)


# ------------------------------------------------------------------------------------------- 4. PrefillDown
class PrefillDown:
    """Persistent warp-specialized wgmma down projection + dynamic queue + fused token combine."""

    def __init__(self, max_tokens: int = PREFILL_MAX_TOKENS):
        self.R = RoutingLayout(max_tokens)

    @cute.jit
    def __call__(self, act: cute.Tensor, routing: cute.Tensor, blob: cute.Tensor,
                 down_scale: cute.Tensor, partial_output: cute.Tensor, topk_weights: cute.Tensor,
                 output: cute.Tensor, num_tokens: Int32, ctas: Int32, stream):
        self.kernel(act, routing, blob, down_scale, partial_output, topk_weights, output, num_tokens).launch(
            grid=[ctas, 1, 1],
            block=[THREADS, 1, 1],
            max_number_threads=(THREADS, 1, 1),
            smem=DOWN_SMEM_BYTES,
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def down_piece(self, smem: Int32, full_addr: Int32, empty_addr: Int32,
                   chunk_begin: Int32, chunk_end: Int32, stage_counter: Int32,
                   warp_block: Int32, lane: Int32, rec_cnt: Int32, mult: Float32,
                   partial_slot_addr: Int64, n: cutlass.Constexpr[int]) -> Int32:
        k_bufs: cutlass.Constexpr = 2 if n <= 48 else 1
        acc = cute.make_rmem_tensor((5, n // 2), Float32)
        acc.fill(0.0)
        a = cute.make_rmem_tensor((k_bufs, 5, 4), Int32)
        group_row = lane >> 2
        wlist = cute.make_rmem_tensor((5,), Int32)
        pscales = cute.make_rmem_tensor((5,), Int32)

        chunk = chunk_begin
        while chunk < chunk_end:
            stage = stage_counter
            stage_counter = stage_counter + 1
            slot = stage % DOWN_STAGES
            mbarrier_wait(full_addr + slot * 8, (stage // DOWN_STAGES) & 1)
            weights = smem + DOWN_SMEM_WEIGHTS + slot * DOWN_STAGE_WEIGHT_BYTES
            act_smem = smem + slot * ACT_STAGE_BYTES
            for i in cutlass.range_constexpr(DOWN_UNITS_PER_STAGE):
                tile = weights + i * TILE_BYTES + warp_block * 640
                f0, f1, f2, f3 = ld_smem_v4_u32(tile + lane * 16)
                wlist[0] = f0
                wlist[1] = f1
                wlist[2] = f2
                wlist[3] = f3
                wlist[4] = ld_smem_u32(tile + 512 + lane * 4)
                s_base = weights + i * TILE_BYTES + TILE_CODE_BYTES + warp_block * 80 + group_row * 2
                for b in cutlass.range_constexpr(5):
                    pscales[b] = ld_smem_u16(s_base + b * 16)
                bi: cutlass.Constexpr = i % k_bufs
                for b in cutlass.range_constexpr(5):
                    d0, d1, d2, d3 = decode_fragment(wlist[b], scale_halves(pscales[b]))
                    a[bi, b, 0] = d0
                    a[bi, b, 1] = d1
                    a[bi, b, 2] = d2
                    a[bi, b, 3] = d3
                desc = swizzled_descriptor(act_smem + i * 32)
                wgmma_fence()
                acc_flag = Int32(1) if const_expr(i > 0) else (Int32(1) if chunk > chunk_begin else Int32(0))
                for b in cutlass.range_constexpr(5):
                    wgmma_m64_row(acc, b, a[bi, b, 0], a[bi, b, 1], a[bi, b, 2], a[bi, b, 3], desc, acc_flag, n)
                wgmma_commit()
                wgmma_wait(k_bufs - 1)
            wgmma_wait(0)
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(empty_addr + slot * 8)
            chunk = chunk + 1

        t = lane & 3
        for b in cutlass.range_constexpr(5):
            for i in cutlass.range_constexpr(n // 2):
                acc[b, i] = fence_f32(acc[b, i])
            row = warp_block * 80 + b * 16 + group_row
            for c in cutlass.range_constexpr(n // 8):
                for e in cutlass.range_constexpr(2):
                    ni = c * 8 + t * 2 + e
                    if ni < rec_cnt:
                        st_gmem_f32(partial_slot_addr + Int64((ni * HIDDEN_SIZE + row) * 4), acc[b, 4 * c + e] * mult)
                        st_gmem_f32(
                            partial_slot_addr + Int64((ni * HIDDEN_SIZE + row + 8) * 4),
                            acc[b, 4 * c + 2 + e] * mult,
                        )
        return stage_counter

    @cute.jit
    def prefetch_first_down_piece(self, r_addr: Int64, blob_addr: Int64, cta: Int32):
        R = self.R
        if cta < ld_gmem_cg_i32(r_addr + Int64((R.down_queue + 1) * 4)):
            entry = r_addr + Int64(R.down_order * 4) + Int64(cta * 32)
            e0, _, _, _ = ld_gmem_cg_v4_u32(entry)
            _, cb_raw, ce_raw, _ = ld_gmem_cg_v4_u32(entry + Int64(16))
            expert = e0 & (NUM_EXPERTS - 1)
            cb = cutlass.min(cutlass.max(cb_raw, Int32(0)), Int32(CHUNKS_PER_EXPERT))
            ce = cutlass.min(cutlass.min(ce_raw, cb + DOWN_STAGES), Int32(CHUNKS_PER_EXPERT))
            e_down = blob_addr + Int64(expert) * Int64(EXPERT_BYTES) + Int64(EXPERT_GATE_UP_BYTES)
            ch = cb
            while ch < ce:
                prefetch_to_l2(e_down + Int64(ch) * Int64(DOWN_STAGE_WEIGHT_BYTES), Int32(DOWN_STAGE_WEIGHT_BYTES))
                ch = ch + 1

    @cute.jit
    def count_down_tokens(self, piece_full: Int32, piece_empty: Int32, piece_done: Int32,
                          piece_info: Int32, pos_tok_addr: Int64, tok_rem_addr: Int64, lane: Int32):
        seq = Int32(0)
        alive = Int32(1)
        while alive != 0:
            entry = seq % PIECE_RING
            par = (seq // PIECE_RING) & 1
            mbarrier_wait(piece_full + entry * 8, par)
            p_addr = piece_info + entry * 32
            _, fp, cnt, _ = ld_smem_v4_u32(p_addr)
            slot = ld_smem_u32(p_addr + 16)
            if slot < 0:
                alive = Int32(0)
            else:
                mbarrier_wait(piece_done + entry * 8, par)
                row = lane
                while row < cnt:
                    tok = ld_gmem_i32(pos_tok_addr + Int64((fp + row) * 4))
                    red_rel_dec_gmem_i32(tok_rem_addr + Int64(tok * 4))
                    row = row + 32
                cute.arch.sync_warp()
                if lane == 0:
                    mbarrier_arrive(piece_empty + entry * 8)
                seq = seq + 1

    @cute.jit
    def sum_ready_tokens(self, topk_w_addr: Int64, r_addr: Int64, partial_addr: Int64,
                         out_addr: Int64, next_unit_addr: Int64, num_tokens: Int32, lane: Int32):
        R = self.R
        pair_comb = r_addr + Int64(R.pair_combine * 4)
        tok_rem = r_addr + Int64(R.token_remaining * 4)
        units = num_tokens * SUM_UNITS_PER_TOKEN

        info_x = cute.make_rmem_tensor((TOP_K,), Int32)
        info_y = cute.make_rmem_tensor((TOP_K,), Int32)
        weights = cute.make_rmem_tensor((TOP_K,), Float32)
        first = cute.make_rmem_tensor((TOP_K, 4), Float32)
        second = cute.make_rmem_tensor((TOP_K, 4), Float32)

        alive = Int32(1)
        while alive != 0:
            unit = Int32(0)
            if lane == 0:
                unit = atom_add_gmem_i32(next_unit_addr, Int32(1))
            unit = shfl_idx_i32(unit, Int32(0))
            if unit >= units:
                alive = Int32(0)
            else:
                tok = unit // SUM_UNITS_PER_TOKEN
                col = (unit % SUM_UNITS_PER_TOKEN) * 128 + lane * 4
                rem_ptr = tok_rem + Int64(tok * 4)
                if lane == 0:
                    while ld_gmem_acq_i32(rem_ptr) != 0:
                        nanosleep(64)
                cute.arch.sync_warp()
                _ = ld_gmem_acq_i32(rem_ptr)

                for k in cutlass.range_constexpr(TOP_K):
                    weights[k] = ld_gmem_f32(topk_w_addr + Int64((tok * TOP_K + k) * 4))
                    ix, iy = ld_gmem_v2_i32(pair_comb + Int64((tok * TOP_K + k) * 8))
                    info_x[k] = ix
                    info_y[k] = iy

                for k in cutlass.range_constexpr(TOP_K):
                    base = partial_addr + (Int64(info_x[k]) * Int64(HIDDEN_SIZE) + Int64(col)) * Int64(4)
                    f0, f1, f2, f3 = ld_gmem_cg_v4_f32(base)
                    first[k, 0] = f0
                    first[k, 1] = f1
                    first[k, 2] = f2
                    first[k, 3] = f3
                    if info_y[k] > 1:
                        s0, s1, s2, s3 = ld_gmem_cg_v4_f32(base + Int64(PARTIAL_SLOT_FLOATS * 4))
                        second[k, 0] = s0
                        second[k, 1] = s1
                        second[k, 2] = s2
                        second[k, 3] = s3
                    else:
                        second[k, 0] = Float32(0.0)
                        second[k, 1] = Float32(0.0)
                        second[k, 2] = Float32(0.0)
                        second[k, 3] = Float32(0.0)

                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                for k in cutlass.range_constexpr(TOP_K):
                    sx = first[k, 0]
                    sy = first[k, 1]
                    sz = first[k, 2]
                    sw = first[k, 3]
                    ny = info_y[k]
                    if ny > 1:
                        sx = sx + second[k, 0]
                        sy = sy + second[k, 1]
                        sz = sz + second[k, 2]
                        sw = sw + second[k, 3]
                    if ny > 2:
                        base = partial_addr + (Int64(info_x[k]) * Int64(HIDDEN_SIZE) + Int64(col)) * Int64(4)
                        sl = Int32(2)
                        while sl < ny:
                            v0, v1, v2, v3 = ld_gmem_cg_v4_f32(base + Int64(sl) * Int64(PARTIAL_SLOT_FLOATS * 4))
                            sx = sx + v0
                            sy = sy + v1
                            sz = sz + v2
                            sw = sw + v3
                            sl = sl + 1
                    wk = weights[k]
                    t0 = t0 + wk * sx
                    t1 = t1 + wk * sy
                    t2 = t2 + wk * sz
                    t3 = t3 + wk * sw

                dst = out_addr + Int64((tok * HIDDEN_SIZE + col) * 2)
                st_gmem_v2_u32(dst, f32x2_to_bf16x2(t0, t1), f32x2_to_bf16x2(t2, t3))

    @cute.kernel
    def kernel(self, act: cute.Tensor, routing: cute.Tensor, blob: cute.Tensor,
               down_scale: cute.Tensor, partial_output: cute.Tensor, topk_weights: cute.Tensor,
               output: cute.Tensor, num_tokens: Int32):
        R = self.R
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024).toint()
        cta, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(thread >> 5)
        lane = thread & 31

        if thread == 0:
            fa = smem + DOWN_SMEM_BARRIERS
            ea = fa + DOWN_STAGES * 8
            pf = ea + DOWN_STAGES * 8
            pe = pf + PIECE_RING * 8
            pd = pe + PIECE_RING * 8
            for i in cutlass.range_constexpr(DOWN_STAGES):
                mbarrier_init(fa + i * 8, Int32(1))
                mbarrier_init(ea + i * 8, Int32(CONSUMER_WARPS))
            for i in cutlass.range_constexpr(PIECE_RING):
                mbarrier_init(pf + i * 8, Int32(1))
                mbarrier_init(pe + i * 8, Int32(CONSUMER_WARPS + 1))
                mbarrier_init(pd + i * 8, Int32(CONSUMER_WARPS))
            mbarrier_init_fence()
            self.prefetch_first_down_piece(routing.iterator.toint(), blob.iterator.toint(), cta)
        cute.arch.sync_threads()

        if warp < 4:
            cute.arch.setmaxregister_decrease(PRODUCER_REGISTERS)
            full_addr = smem + DOWN_SMEM_BARRIERS
            empty_addr = full_addr + DOWN_STAGES * 8
            piece_full = empty_addr + DOWN_STAGES * 8
            piece_empty = piece_full + PIECE_RING * 8
            piece_done = piece_empty + PIECE_RING * 8
            piece_info = smem + DOWN_SMEM_PIECES
            r_addr = routing.iterator.toint()
            if (warp == 0) & (lane == 0):
                stage_counter = Int32(0)
                order_addr = r_addr + Int64(R.down_order * 4)
                queue_addr = r_addr + Int64(R.down_queue * 4)
                total = ld_gmem_i32(queue_addr + Int64(4))
                blob_addr = blob.iterator.toint()
                act_addr = act.iterator.toint()
                chunk_rows: cutlass.Constexpr = R.chunk_rows
                seq = Int32(0)
                alive = Int32(1)
                while alive != 0:
                    entry = seq % PIECE_RING
                    if seq >= PIECE_RING:
                        mbarrier_wait(piece_empty + entry * 8, ((seq // PIECE_RING) - 1) & 1)
                    ticket = atom_add_gmem_i32(queue_addr, Int32(1))
                    p_smem = piece_info + entry * 32
                    if ticket < total:
                        src_p = order_addr + Int64(ticket * 32)
                        e, fp, cnt, toks = ld_gmem_v4_u32(src_p)
                        pslot, cb, ce, _ = ld_gmem_v4_u32(src_p + Int64(16))
                        st_smem_u32(p_smem + 0, e)
                        st_smem_u32(p_smem + 4, fp)
                        st_smem_u32(p_smem + 8, cnt)
                        st_smem_u32(p_smem + 12, toks)
                        st_smem_u32(p_smem + 16, pslot)
                        st_smem_u32(p_smem + 20, cb)
                        st_smem_u32(p_smem + 24, ce)
                        st_smem_u32(p_smem + 28, Int32(0))
                        mbarrier_arrive(piece_full + entry * 8)
                        e_down = blob_addr + Int64(e) * Int64(EXPERT_BYTES) + Int64(EXPERT_GATE_UP_BYTES)
                        ch = cb
                        while ch < ce:
                            stage = stage_counter
                            stage_counter = stage_counter + 1
                            slot = stage % DOWN_STAGES
                            if stage >= DOWN_STAGES:
                                mbarrier_wait(empty_addr + slot * 8, ((stage // DOWN_STAGES) - 1) & 1)
                            act_bytes = toks * SWIZZLE_ROW_BYTES
                            mbar = full_addr + slot * 8
                            mbarrier_arrive_expect_tx(mbar, Int32(DOWN_STAGE_WEIGHT_BYTES) + act_bytes)
                            bulk_copy_to_shared_plain(
                                smem + DOWN_SMEM_WEIGHTS + slot * DOWN_STAGE_WEIGHT_BYTES,
                                e_down + Int64(ch) * Int64(DOWN_STAGE_WEIGHT_BYTES),
                                Int32(DOWN_STAGE_WEIGHT_BYTES),
                                mbar,
                            )
                            bulk_copy_to_shared_plain(
                                smem + slot * ACT_STAGE_BYTES,
                                act_addr + (Int64(ch) * Int64(chunk_rows) + Int64(fp)) * Int64(SWIZZLE_ROW_BYTES),
                                act_bytes,
                                mbar,
                            )
                            ch = ch + 1
                        seq = seq + 1
                    else:
                        st_smem_u32(p_smem + 16, Int32(-1))
                        mbarrier_arrive(piece_full + entry * 8)
                        alive = Int32(0)
            elif warp == 1:
                self.count_down_tokens(
                    piece_full, piece_empty, piece_done, piece_info,
                    r_addr + Int64(R.position_token * 4),
                    r_addr + Int64(R.token_remaining * 4),
                    lane,
                )
            cute.arch.barrier(barrier_id=REGISTER_BARRIER, number_of_threads=THREADS)
            cute.arch.setmaxregister_increase(LAUNCH_REGISTERS)
        else:
            cute.arch.setmaxregister_increase(CONSUMER_REGISTERS)
            cute.arch.barrier_arrive(barrier_id=REGISTER_BARRIER, number_of_threads=THREADS)
            full_addr = smem + DOWN_SMEM_BARRIERS
            empty_addr = full_addr + DOWN_STAGES * 8
            piece_full = empty_addr + DOWN_STAGES * 8
            piece_empty = piece_full + PIECE_RING * 8
            piece_done = piece_empty + PIECE_RING * 8
            piece_info = smem + DOWN_SMEM_PIECES
            stage_counter = Int32(0)
            warp_block = warp - 4
            partial_addr = partial_output.iterator.toint()
            seq = Int32(0)
            alive = Int32(1)
            while alive != 0:
                entry = seq % PIECE_RING
                mbarrier_wait(piece_full + entry * 8, (seq // PIECE_RING) & 1)
                p_smem = piece_info + entry * 32
                rec_e, _, rec_cnt, rec_toks = ld_smem_v4_u32(p_smem)
                pslot, cb, ce, _ = ld_smem_v4_u32(p_smem + 16)
                cute.arch.sync_warp()
                if lane == 0:
                    mbarrier_arrive(piece_empty + entry * 8)
                if pslot < 0:
                    alive = Int32(0)
                else:
                    mult = down_scale[rec_e]
                    ps_addr = partial_addr + Int64(pslot) * Int64(PARTIAL_SLOT_FLOATS * 4)
                    if rec_toks == 16:
                        stage_counter = self.down_piece(
                            smem, full_addr, empty_addr, cb, ce, stage_counter, warp_block, lane,
                            rec_cnt, mult, ps_addr, 16,
                        )
                    elif rec_toks == 32:
                        stage_counter = self.down_piece(
                            smem, full_addr, empty_addr, cb, ce, stage_counter, warp_block, lane,
                            rec_cnt, mult, ps_addr, 32,
                        )
                    elif rec_toks == 48:
                        stage_counter = self.down_piece(
                            smem, full_addr, empty_addr, cb, ce, stage_counter, warp_block, lane,
                            rec_cnt, mult, ps_addr, 48,
                        )
                    else:
                        stage_counter = self.down_piece(
                            smem, full_addr, empty_addr, cb, ce, stage_counter, warp_block, lane,
                            rec_cnt, mult, ps_addr, 64,
                        )
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbarrier_arrive(piece_done + entry * 8)
                    seq = seq + 1
            cute.arch.setmaxregister_decrease(LAUNCH_REGISTERS)

        r_addr2 = routing.iterator.toint()
        self.sum_ready_tokens(
            topk_weights.iterator.toint(),
            r_addr2,
            partial_output.iterator.toint(),
            output.iterator.toint(),
            r_addr2 + Int64((R.down_queue + 2) * 4),
            num_tokens,
            lane,
        )


# ------------------------------------------------------------------------------------------- compile + launch
@common.kernel_cache
def _compile_routing_count(max_tokens: int):
    return common.compile(
        RoutingCount(max_tokens),
        common.fake(Int32, (None, TOP_K), 4),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE), 8),
        common.fake(Int32, (None,), 4),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE), 8),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_routing_place(max_tokens: int):
    return common.compile(
        RoutingPlace(max_tokens),
        common.fake(Int32, (None, TOP_K), 4),
        common.fake(Int32, (None,), 4),
        Int32(1),
        Int32(132),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_prefill_gate_up(max_tokens: int):
    return common.compile(
        PrefillGateUp(max_tokens),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE), 8),
        common.fake(Int32, (None,), 4),
        common.fake(cutlass.Uint8, (None, EXPERT_BYTES), 16),
        common.fake(Float32, (None,)),
        common.fake(cutlass.BFloat16, (None,), 8),
        Int32(132),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_prefill_down(max_tokens: int):
    return common.compile(
        PrefillDown(max_tokens),
        common.fake(cutlass.BFloat16, (None,), 8),
        common.fake(Int32, (None,), 4),
        common.fake(cutlass.Uint8, (None, EXPERT_BYTES), 16),
        common.fake(Float32, (None,)),
        common.fake(Float32, (None,), 4),
        common.fake(Float32, (None, TOP_K), 4),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE), 8),
        Int32(1),
        Int32(132),
        common.fake_stream(),
    )


def precompile_prefill(max_tokens: int = PREFILL_MAX_TOKENS) -> None:
    """Compile (or load from disk cache) all four prefill kernels before CUDA graph capture."""
    _compile_routing_count(max_tokens)
    _compile_routing_place(max_tokens)
    _compile_prefill_gate_up(max_tokens)
    _compile_prefill_down(max_tokens)


def nvfp4_moe_prefill_forward_cute(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    blob: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    x_permuted: torch.Tensor,
    routing: torch.Tensor,
    act: torch.Tensor,
    partial_output: torch.Tensor,
    output: torch.Tensor,
    max_tokens: int,
    ctas: int,
) -> None:
    num_tokens = x.shape[0]
    if num_tokens == 0:
        return
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == HIDDEN_SIZE
    assert x.data_ptr() % 16 == 0, "x must be 16-byte aligned"
    assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() and topk_ids.shape == (num_tokens, TOP_K)
    assert topk_weights.dtype == torch.float32 and topk_weights.is_contiguous() and topk_weights.shape == (num_tokens, TOP_K)
    assert blob.dtype == torch.uint8 and blob.is_contiguous() and blob.dim() == 2
    assert 0 < blob.shape[0] <= NUM_EXPERTS and blob.shape[1] == EXPERT_BYTES
    assert output.dtype == torch.bfloat16 and output.is_contiguous() and output.shape == (num_tokens, HIDDEN_SIZE)
    assert num_tokens <= max_tokens
    layout = RoutingLayout(max_tokens)
    assert routing.dtype == torch.int32 and routing.numel() >= layout.ints
    assert x_permuted.dtype == torch.bfloat16 and x_permuted.numel() >= max_tokens * HIDDEN_SIZE
    assert act.dtype == torch.bfloat16 and act.numel() >= COLUMN_CHUNKS * layout.chunk_rows * 64
    assert partial_output.dtype == torch.float32 and partial_output.numel() >= (ctas + layout.max_down_tiles) * PARTIAL_SLOT_FLOATS
    assert ctas + layout.max_down_tiles <= MAX_DOWN_SLOTS

    _compile_routing_count(max_tokens)(topk_ids, x, routing, x_permuted)
    _compile_routing_place(max_tokens)(topk_ids, routing, int(num_tokens), int(ctas))
    _compile_prefill_gate_up(max_tokens)(x_permuted, routing, blob, gate_up_scale, act, int(ctas))
    _compile_prefill_down(max_tokens)(act, routing, blob, down_scale, partial_output, topk_weights, output, int(num_tokens), int(ctas))
