"""CuTe DSL (sm_90a) fused NVFP4 (W4A16) routed-expert decode kernel and shared PTX primitives.

Implements the exact persistent warp-specialized H100 kernel from ``nvfp4_moe.cu`` in CuTe DSL:
* One persistent launch (1 CTA per SM, 20 warps = 640 threads, ``setmaxnreg`` 32/112/96) computes a whole
  MoE layer for up to 64 tokens (and a 6-stage small-batch variant for <= 8 tokens), optionally fusing
  ``latent_up`` + ``residual``.
* Deterministic top-k reduction via int64 fixed-point (2^-40) ``red.global.add.u64`` with alternating
  accumulators and a single grid barrier (two barriers for fused ``latent_up`` with T > 16).
* Also provides ``DequantizeExperts`` (the exact fragment-decode kernel for the repacked weight blob) and
  reusable PTX/NVFP4 primitives imported by ``nvfp4_moe_prefill_cute.py``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import common

# ------------------------------------------------------------------------------------------- constants
HIDDEN_SIZE = 640
INTERMEDIATE_SIZE = 2560
NUM_EXPERTS = 256
TOP_K = 8
MAX_TOKENS = 64
UNITS_PER_EXPERT = 160
TILE_BYTES = 5760
TILE_CODE_BYTES = 5120
UNIT_GATE_UP_BYTES = 2 * TILE_BYTES
UNIT_DOWN_BYTES = TILE_BYTES
EXPERT_GATE_UP_BYTES = UNITS_PER_EXPERT * UNIT_GATE_UP_BYTES
EXPERT_BYTES = UNITS_PER_EXPERT * (UNIT_GATE_UP_BYTES + UNIT_DOWN_BYTES)
UNITS_PER_STAGE = 2
GATE_UP_STAGE_BYTES = UNITS_PER_STAGE * UNIT_GATE_UP_BYTES
DOWN_STAGE_BYTES = UNITS_PER_STAGE * UNIT_DOWN_BYTES
DOWN_STAGES = 4
TEAMS = 2
MAX_SEGMENTS = 4
LIGHT_UNIT_COST = 8
HEAVY_UNIT_COST = 12
SEGMENT_COST = 48
MIN_CTAS = 106
LIGHT_VIRTUAL_COST = SEGMENT_COST + UNITS_PER_EXPERT * LIGHT_UNIT_COST
WARP_ROUTING_TOKENS = 4
VIRTUAL_BITS = 9
VIRTUAL_MASK = (1 << VIRTUAL_BITS) - 1
X_ROW_BYTES = HIDDEN_SIZE * 2
X_ROW_STRIDE = X_ROW_BYTES + 16  # 1296 bytes (padded for bank-conflict-free 128-bit B loads)
ACT_ROW_STRIDE = 80  # 32 bf16 columns + 16 bytes padding
ACT_BUFFERS = 4
TEAM_WARPS = 8
CONSUMER_WARPS = TEAMS * TEAM_WARPS  # 16
PRODUCER_WARP = CONSUMER_WARPS  # 16
HELPER_WARP = CONSUMER_WARPS + 1  # 17
DOWN_PRODUCER_WARP = CONSUMER_WARPS + 2  # 18
IDLE_WARP = CONSUMER_WARPS + 3  # 19
SERVICE_WARPS = 4
THREADS = (CONSUMER_WARPS + SERVICE_WARPS) * 32  # 640
LAUNCH_REGISTERS = 96
SERVICE_REGISTERS = 32
CONSUMER_REGISTERS = 112
HISTORY_EXPERTS = 32
NEXT_WEIGHT_WORDS = 8
LAYER_RECORD_WORDS = HISTORY_EXPERTS + NEXT_WEIGHT_WORDS
REGISTER_BARRIER = 2
TOKEN_LIST_BARRIER = 1
TOKEN_LIST_THREADS = (CONSUMER_WARPS + 1) * 32
ACCUMULATOR_ELEMENTS = MAX_TOKENS * HIDDEN_SIZE
MODEL_HIDDEN = 2560
UP_TILE_ROWS = 16
UP_TILES = MODEL_HIDDEN // UP_TILE_ROWS  # 160
MAX_UP_TILES = (UP_TILES + MIN_CTAS - 1) // MIN_CTAS  # 2
UP_SPLITS = 8
UP_STEPS_PER_SPLIT = HIDDEN_SIZE // 16 // UP_SPLITS  # 5
ONE_BARRIER_MAX_TOKENS = 16
SMALL_BATCH_MAX_TOKENS = 8


# ------------------------------------------------------------------------------------------- PTX helpers
def _asm(types, args, ptx: str, constraints: str, side_effects: bool, loc=None, ip=None):
    ir_args = [a.ir_value(loc=loc, ip=ip) for a in args]
    if len(types) == 0:
        llvm.inline_asm(
            None,
            ir_args,
            ptx,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return None
    if len(types) == 1:
        return [
            llvm.inline_asm(
                types[0],
                ir_args,
                ptx,
                constraints,
                has_side_effects=side_effects,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal(types),
        ir_args,
        ptx,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [llvm.extractvalue(t, res, [i], loc=loc, ip=ip) for i, t in enumerate(types)]


# -- Shared memory loads / stores (32-bit shared byte address) --
@dsl_user_op
def ld_smem_u8(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(addr)], "ld.shared.u8 $0, [$1];", "=r,r", True, loc, ip)[0])


@dsl_user_op
def ld_smem_s16(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(addr)], "ld.shared.s16 $0, [$1];", "=r,r", True, loc, ip)[0])


@dsl_user_op
def ld_smem_u16(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(addr)], "ld.shared.u16 $0, [$1];", "=r,r", True, loc, ip)[0])


@dsl_user_op
def ld_smem_u32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(addr)], "ld.shared.b32 $0, [$1];", "=r,r", True, loc, ip)[0])


@dsl_user_op
def ld_smem_volatile_i32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(addr)], "ld.volatile.shared.s32 $0, [$1];", "=r,r,~{memory}", True, loc, ip)[0])


@dsl_user_op
def ld_smem_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm([T.f32()], [Int32(addr)], "ld.shared.f32 $0, [$1];", "=f,r", True, loc, ip)[0])


@dsl_user_op
def ld_smem_i64(addr: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_asm([T.i64()], [Int32(addr)], "ld.shared.b64 $0, [$1];", "=l,r", True, loc, ip)[0])


@dsl_user_op
def ld_smem_v4_u32(addr: Int32, *, loc=None, ip=None):
    out = _asm([T.i32()] * 4, [Int32(addr)], "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", True, loc, ip)
    return Int32(out[0]), Int32(out[1]), Int32(out[2]), Int32(out[3])


@dsl_user_op
def st_smem_u8(addr: Int32, val: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int32(val)], "st.shared.u8 [$0], $1;", "r,r", True, loc, ip)


@dsl_user_op
def st_smem_s16(addr: Int32, val: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int32(val)], "st.shared.s16 [$0], $1;", "r,r", True, loc, ip)


@dsl_user_op
def st_smem_u16(addr: Int32, val: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int32(val)], "st.shared.u16 [$0], $1;", "r,r", True, loc, ip)


@dsl_user_op
def st_smem_u32(addr: Int32, val: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int32(val)], "st.shared.b32 [$0], $1;", "r,r", True, loc, ip)


@dsl_user_op
def st_smem_volatile_i32(addr: Int32, val: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int32(val)], "st.volatile.shared.s32 [$0], $1;", "r,r,~{memory}", True, loc, ip)


@dsl_user_op
def st_smem_f32(addr: Int32, val: Float32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Float32(val)], "st.shared.f32 [$0], $1;", "r,f", True, loc, ip)


@dsl_user_op
def st_smem_i64(addr: Int32, val: Int64, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int64(val)], "st.shared.b64 [$0], $1;", "r,l", True, loc, ip)


@dsl_user_op
def st_smem_v4_u32(addr: Int32, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None):
    _asm(
        [],
        [Int32(addr), Int32(v0), Int32(v1), Int32(v2), Int32(v3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def atom_add_smem_i32(addr: Int32, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm([T.i32()], [Int32(addr), Int32(val)], "atom.shared.add.s32 $0, [$1], $2;", "=r,r,r,~{memory}", True, loc, ip)[
            0
        ]
    )


# -- Global memory loads / stores (64-bit generic address) --
@dsl_user_op
def ld_gmem_u16(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int64(addr)], "ld.global.u16 $0, [$1];", "=r,l", True, loc, ip)[0])


@dsl_user_op
def ld_gmem_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int64(addr)], "ld.global.s32 $0, [$1];", "=r,l", True, loc, ip)[0])


@dsl_user_op
def ld_gmem_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_asm([T.f32()], [Int64(addr)], "ld.global.f32 $0, [$1];", "=f,l", True, loc, ip)[0])


@dsl_user_op
def ld_gmem_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_asm([T.i64()], [Int64(addr)], "ld.global.s64 $0, [$1];", "=l,l", True, loc, ip)[0])


@dsl_user_op
def ld_gmem_v2_i32(addr: Int64, *, loc=None, ip=None):
    out = _asm([T.i32(), T.i32()], [Int64(addr)], "ld.global.v2.b32 {$0, $1}, [$2];", "=r,=r,l", True, loc, ip)
    return Int32(out[0]), Int32(out[1])


@dsl_user_op
def ld_gmem_v4_u32(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        [T.i32()] * 4, [Int64(addr)], "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", True, loc, ip
    )
    return Int32(out[0]), Int32(out[1]), Int32(out[2]), Int32(out[3])


@dsl_user_op
def ld_gmem_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int64(addr)], "ld.global.cg.s32 $0, [$1];", "=r,l", True, loc, ip)[0])


@dsl_user_op
def ld_gmem_cg_v4_u32(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        [T.i32()] * 4, [Int64(addr)], "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", True, loc, ip
    )
    return Int32(out[0]), Int32(out[1]), Int32(out[2]), Int32(out[3])


@dsl_user_op
def ld_gmem_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        [T.f32()] * 4, [Int64(addr)], "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", True, loc, ip
    )
    return Float32(out[0]), Float32(out[1]), Float32(out[2]), Float32(out[3])


@dsl_user_op
def ld_gmem_cg_v2_i64(addr: Int64, *, loc=None, ip=None):
    out = _asm([T.i64(), T.i64()], [Int64(addr)], "ld.global.cg.v2.s64 {$0, $1}, [$2];", "=l,=l,l", True, loc, ip)
    return Int64(out[0]), Int64(out[1])


@dsl_user_op
def ld_gmem_acq_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_asm([T.i64()], [Int64(addr)], "ld.acquire.gpu.global.u64 $0, [$1];", "=l,l,~{memory}", True, loc, ip)[0])


@dsl_user_op
def ld_gmem_acq_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int64(addr)], "ld.acquire.gpu.global.b32 $0, [$1];", "=r,l,~{memory}", True, loc, ip)[0])


@dsl_user_op
def st_gmem_u16(addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm([], [Int64(addr), Int32(val)], "st.global.u16 [$0], $1;", "l,r", True, loc, ip)


@dsl_user_op
def st_gmem_u32(addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm([], [Int64(addr), Int32(val)], "st.global.b32 [$0], $1;", "l,r", True, loc, ip)


@dsl_user_op
def st_gmem_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    _asm([], [Int64(addr), Float32(val)], "st.global.f32 [$0], $1;", "l,f", True, loc, ip)


@dsl_user_op
def st_gmem_v2_u32(addr: Int64, v0: Int32, v1: Int32, *, loc=None, ip=None):
    _asm([], [Int64(addr), Int32(v0), Int32(v1)], "st.global.v2.b32 [$0], {$1, $2};", "l,r,r", True, loc, ip)


@dsl_user_op
def st_gmem_v4_u32(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None):
    _asm(
        [],
        [Int64(addr), Int32(v0), Int32(v1), Int32(v2), Int32(v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_gmem_v2_i64(addr: Int64, v0: Int64, v1: Int64, *, loc=None, ip=None):
    _asm([], [Int64(addr), Int64(v0), Int64(v1)], "st.global.v2.s64 [$0], {$1, $2};", "l,l,l", True, loc, ip)


@dsl_user_op
def atom_add_rel_gmem_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            [T.i64()],
            [Int64(addr), Int64(val)],
            "atom.add.release.gpu.global.u64 $0, [$1], $2;",
            "=l,l,l,~{memory}",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def atom_add_gmem_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int64(addr), Int32(val)],
            "atom.global.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def red_rel_dec_gmem_i32(addr: Int64, *, loc=None, ip=None):
    _asm([], [Int64(addr)], "red.release.gpu.global.add.s32 [$0], -1;", "l,~{memory}", True, loc, ip)


@dsl_user_op
def accumulate_fixed_point(addr: Int64, val: Float32, *, loc=None, ip=None):
    """Exact int64 atomic add of round(val * 2^40) into global address ``addr``."""
    _asm(
        [],
        [Int64(addr), Float32(val)],
        "{\n.reg .f32 s;\n.reg .s64 q;\n"
        "mul.f32 s, $1, 0f53800000;\n"
        "cvt.rni.s64.f32 q, s;\n"
        "red.global.add.u64 [$0], q;\n}",
        "l,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def fixed_point_pair_to_bf16x2(lo_i64: Int64, hi_i64: Int64, *, loc=None, ip=None) -> Int32:
    """Convert two int64 fixed-point (2^-40) values to a packed bf16x2 word (lo in low 16 bits)."""
    return Int32(
        _asm(
            [T.i32()],
            [Int64(lo_i64), Int64(hi_i64)],
            "{\n.reg .f64 d0, d1;\n.reg .f32 f0, f1;\n"
            "cvt.rn.f64.s64 d0, $1;\n"
            "cvt.rn.f64.s64 d1, $2;\n"
            "mul.rn.f64 d0, d0, 0d3D70000000000000;\n"
            "mul.rn.f64 d1, d1, 0d3D70000000000000;\n"
            "cvt.rn.f32.f64 f0, d0;\n"
            "cvt.rn.f32.f64 f1, d1;\n"
            "cvt.rn.bf16x2.f32 $0, f1, f0;\n}",
            "=r,l,l",
            False,
            loc,
            ip,
        )[0]
    )


# -- Synchronization, mbarrier, TMA bulk copy, prefetch --
@dsl_user_op
def mbarrier_init(addr: Int32, count: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr), Int32(count)], "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r,~{memory}", True, loc, ip)


@dsl_user_op
def mbarrier_init_fence(*, loc=None, ip=None):
    _asm([], [], "fence.mbarrier_init.release.cluster;", "~{memory}", True, loc, ip)


@dsl_user_op
def mbarrier_arrive(addr: Int32, *, loc=None, ip=None):
    _asm([], [Int32(addr)], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", True, loc, ip)


@dsl_user_op
def mbarrier_arrive_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    _asm(
        [],
        [Int32(addr), Int32(nbytes)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbarrier_try_wait(addr: Int32, parity: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int32(addr), Int32(parity)],
            "{\n.reg .pred done;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 done, [$1], $2;\n"
            "selp.u32 $0, 1, 0, done;\n}",
            "=r,r,r,~{memory}",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def mbarrier_test_wait(addr: Int32, parity: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int32(addr), Int32(parity)],
            "{\n.reg .pred done;\n"
            "mbarrier.test_wait.parity.shared::cta.b64 done, [$1], $2;\n"
            "selp.u32 $0, 1, 0, done;\n}",
            "=r,r,r,~{memory}",
            True,
            loc,
            ip,
        )[0]
    )


@cute.jit
def mbarrier_wait(addr: Int32, parity: Int32):
    while mbarrier_try_wait(addr, parity) == Int32(0):
        pass


@dsl_user_op
def evict_first_policy(*, loc=None, ip=None) -> Int64:
    return Int64(_asm([T.i64()], [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", False, loc, ip)[0])


@dsl_user_op
def bulk_copy_to_shared(dst_smem: Int32, src_gmem: Int64, nbytes: Int32, mbar_smem: Int32, policy: Int64, *, loc=None, ip=None):
    _asm(
        [],
        [Int32(dst_smem), Int64(src_gmem), Int32(nbytes), Int32(mbar_smem), Int64(policy)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def bulk_copy_to_shared_plain(dst_smem: Int32, src_gmem: Int64, nbytes: Int32, mbar_smem: Int32, *, loc=None, ip=None):
    _asm(
        [],
        [Int32(dst_smem), Int64(src_gmem), Int32(nbytes), Int32(mbar_smem)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def cp_async_16(dst_smem: Int32, src_gmem: Int64, *, loc=None, ip=None):
    _asm([], [Int32(dst_smem), Int64(src_gmem)], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l,~{memory}", True, loc, ip)


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    _asm([], [], "cp.async.wait_all;", "~{memory}", True, loc, ip)


@dsl_user_op
def fence_async_shared(*, loc=None, ip=None):
    _asm([], [], "fence.proxy.async.shared::cta;", "~{memory}", True, loc, ip)


@dsl_user_op
def prefetch_to_l2(src_gmem: Int64, nbytes: Int32, *, loc=None, ip=None):
    _asm([], [Int64(src_gmem), Int32(nbytes)], "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r,~{memory}", True, loc, ip)


@dsl_user_op
def nanosleep(ns: cutlass.Constexpr[int], *, loc=None, ip=None):
    _asm([], [], f"nanosleep.u32 {int(ns)};", "~{memory}", True, loc, ip)


# -- Warp intrinsics --
@dsl_user_op
def match_any_sync(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(val)], "match.any.sync.b32 $0, $1, 0xffffffff;", "=r,r", True, loc, ip)[0])


@dsl_user_op
def ballot_sync(pred: cutlass.Boolean, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int32(pred)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nvote.sync.ballot.b32 $0, p, 0xffffffff;\n}",
            "=r,r",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def ffs_u32(mask: Int32, *, loc=None, ip=None) -> Int32:
    """1-based index of lowest set bit in ``mask`` (0 if ``mask == 0``), matching CUDA ``__ffs``."""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(mask)],
            "{\n.reg .b32 r;\n.reg .pred z;\n"
            "brev.b32 r, $1;\nclz.b32 r, r;\nadd.u32 r, r, 1;\n"
            "setp.eq.u32 z, $1, 0;\nselp.u32 $0, 0, r, z;\n}",
            "=r,r",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def popc_u32(mask: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(mask)], "popc.b32 $0, $1;", "=r,r", False, loc, ip)[0])


@dsl_user_op
def lanemask_lt_u32(*, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [], "mov.u32 $0, %lanemask_lt;", "=r", False, loc, ip)[0])


@dsl_user_op
def shfl_idx_i32(val: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int32(val), Int32(src_lane)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def shfl_up_i32(val: Int32, offset: cutlass.Constexpr[int], *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int32(val)],
            f"shfl.sync.up.b32 $0, $1, {int(offset)}, 0, 0xffffffff;",
            "=r,r",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def shfl_xor_u32(val: Int32, mask: cutlass.Constexpr[int], *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Int32(val)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=r,r",
            True,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def redux_max_s32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm([T.i32()], [Int32(val)], "redux.sync.max.s32 $0, $1, 0xffffffff;", "=r,r", True, loc, ip)[0])


# -- NVFP4 decode, BF16 math, MMA, ldmatrix --
@dsl_user_op
def scale_halves(packed: Int32, *, loc=None, ip=None) -> Int32:
    """Two scale bytes in the low 16 bits of ``packed`` -> bf16x2 block scales."""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(packed)],
            "{\n.reg .u32 p, s, gy;\n"
            "mov.u32 gy, %nctaid.y;\n"
            "sub.u32 gy, gy, 1;\n"
            "or.b32 s, gy, 16;\n"
            "prmt.b32 p, $1, 0, 0x4140;\n"
            "mad.lo.u32 $0, p, s, 0x75807580;\n}",
            "=r,r",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def scale_halves_const(packed: Int32, *, loc=None, ip=None) -> Int32:
    """Two scale bytes in the low 16 bits of ``packed`` -> bf16x2 block scales (safe for any gridDim.y)."""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(packed)],
            "{\n.reg .u32 p;\n"
            "prmt.b32 p, $1, 0, 0x4140;\n"
            "mad.lo.u32 $0, p, 16, 0x75807580;\n}",
            "=r,r",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def decode_fragment(q: Int32, scales: Int32, *, loc=None, ip=None):
    """Eight e2m1 codes in ``q`` * bf16x2 ``scales`` (low=rows g, high=rows g+8) -> four bf16x2 A registers."""
    out = _asm(
        [T.i32()] * 4,
        [Int32(q), Int32(scales)],
        "{\n.reg .b32 r0, r1, r2, r3, t3a, t3b, lo_b, hi_b;\n"
        ".reg .b16 sl, sh;\n"
        "mov.b32 {sl, sh}, $5;\n"
        "mov.b32 lo_b, {sl, sl};\n"
        "mov.b32 hi_b, {sh, sh};\n"
        "and.b32 r0, $4, 0x81C081C0;\n"
        "shf.r.wrap.b32 r1, $4, $4, 4;\n"
        "and.b32 r1, r1, 0x81C081C0;\n"
        "shf.r.wrap.b32 r2, $4, $4, 10;\n"
        "and.b32 r2, r2, 0x81C081C0;\n"
        "shf.r.wrap.b32 t3a, $4, $4, 14;\n"
        "and.b32 t3a, t3a, 0x00400040;\n"
        "shf.r.wrap.b32 t3b, $4, $4, 6;\n"
        "and.b32 t3b, t3b, 0x81808180;\n"
        "or.b32 r3, t3a, t3b;\n"
        "mul.rn.bf16x2 $0, r0, lo_b;\n"
        "mul.rn.bf16x2 $1, r1, hi_b;\n"
        "mul.rn.bf16x2 $2, r2, lo_b;\n"
        "mul.rn.bf16x2 $3, r3, hi_b;\n}",
        "=r,=r,=r,=r,r,r",
        False,
        loc,
        ip,
    )
    return Int32(out[0]), Int32(out[1]), Int32(out[2]), Int32(out[3])


@dsl_user_op
def mma_bf16(a0: Int32, a1: Int32, a2: Int32, a3: Int32, b0: Int32, b1: Int32,
             c0: Float32, c1: Float32, c2: Float32, c3: Float32, *, loc=None, ip=None):
    out = _asm(
        [T.f32()] * 4,
        [Int32(a0), Int32(a1), Int32(a2), Int32(a3), Int32(b0), Int32(b1),
         Float32(c0), Float32(c1), Float32(c2), Float32(c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc,
        ip,
    )
    return Float32(out[0]), Float32(out[1]), Float32(out[2]), Float32(out[3])


@dsl_user_op
def ldmatrix_x4(smem_addr: Int32, *, loc=None, ip=None):
    out = _asm(
        [T.i32()] * 4,
        [Int32(smem_addr)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc,
        ip,
    )
    return Int32(out[0]), Int32(out[1]), Int32(out[2]), Int32(out[3])


@dsl_user_op
def ldmatrix_x2(smem_addr: Int32, *, loc=None, ip=None):
    out = _asm(
        [T.i32()] * 2,
        [Int32(smem_addr)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r,~{memory}",
        True,
        loc,
        ip,
    )
    return Int32(out[0]), Int32(out[1])


@dsl_user_op
def silu_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """``x / (1.0f + __expf(-x))`` (decode precision)."""
    return Float32(
        _asm(
            [T.f32()],
            [Float32(x)],
            "{\n.reg .f32 t, e, d;\n"
            "mul.f32 t, $1, 0fBFB8AA3B;\n"  # -log2(e) = -1.4426950408889634
            "ex2.approx.ftz.f32 e, t;\n"
            "add.f32 d, e, 0f3F800000;\n"
            "div.rn.f32 $0, $1, d;\n}",
            "=f,f",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def silu_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """``__fdividef(x, 1.0f + __expf(-x))`` (prefill fast path)."""
    return Float32(
        _asm(
            [T.f32()],
            [Float32(x)],
            "{\n.reg .f32 t, e, d;\n"
            "mul.f32 t, $1, 0fBFB8AA3B;\n"
            "ex2.approx.ftz.f32 e, t;\n"
            "add.f32 d, e, 0f3F800000;\n"
            "div.approx.f32 $0, $1, d;\n}",
            "=f,f",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def f32_to_bf16_u16(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [T.i32()],
            [Float32(x)],
            "{\n.reg .b16 b;\ncvt.rn.bf16.f32 b, $1;\ncvt.u32.u16 $0, b;\n}",
            "=r,f",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm([T.i32()], [Float32(lo), Float32(hi)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", False, loc, ip)[0]
    )


@dsl_user_op
def bf16_u16_to_f32(bits: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            [T.f32()],
            [Int32(bits)],
            "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}",
            "=f,r",
            False,
            loc,
            ip,
        )[0]
    )


@dsl_user_op
def bf16x2_scale_to_bf16x2(bf2: Int32, mult: Float32, *, loc=None, ip=None) -> Int32:
    """Multiply a packed bf16x2 word by fp32 ``mult`` in fp32 and round back to bf16x2."""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(bf2), Float32(mult)],
            "{\n.reg .b32 l_b, h_b;\n.reg .f32 fl, fh;\n"
            "shl.b32 l_b, $1, 16;\n"
            "and.b32 h_b, $1, 0xFFFF0000;\n"
            "mov.b32 fl, l_b;\n"
            "mov.b32 fh, h_b;\n"
            "mul.f32 fl, fl, $2;\n"
            "mul.f32 fh, fh, $2;\n"
            "cvt.rn.bf16x2.f32 $0, fh, fl;\n}",
            "=r,r,f",
            False,
            loc,
            ip,
        )[0]
    )


@cute.jit
def grid_barrier(counter_addr: Int64, ctas: Int32):
    before = atom_add_rel_gmem_u64(counter_addr, Int64(1))
    target = (before // Int64(ctas) + Int64(1)) * Int64(ctas)
    while ld_gmem_acq_u64(counter_addr) < target:
        pass


# ------------------------------------------------------------------------------------------- DequantizeExperts
class DequantizeExperts:
    """Unpack repacked NVFP4 expert weights to bf16 ``w13 [G, 5120, 640]`` and ``w2 [G, 640, 2560]``."""

    @cute.jit
    def __call__(self, blob: cute.Tensor, gate_up_scale: cute.Tensor, down_scale: cute.Tensor,
                 experts: cute.Tensor, w13: cute.Tensor, w2: cute.Tensor, stream):
        count = cute.size(experts, mode=[0])
        self.kernel(blob, gate_up_scale, down_scale, experts, w13, w2).launch(
            grid=[UNITS_PER_EXPERT, count, 1], block=[256, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, blob: cute.Tensor, gate_up_scale: cute.Tensor, down_scale: cute.Tensor,
               experts: cute.Tensor, w13: cute.Tensor, w2: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        unit, slot, _ = cute.arch.block_idx()
        warp = tidx >> 5
        lane = tidx & 31
        group_row = lane >> 2
        thread_in_group = lane & 3

        expert = experts[slot]
        expert_blob = blob.iterator.toint() + Int64(expert) * Int64(EXPERT_BYTES)
        gate_up_tiles = expert_blob + Int64(unit) * Int64(UNIT_GATE_UP_BYTES)
        down_tile = expert_blob + Int64(EXPERT_GATE_UP_BYTES) + Int64(unit) * Int64(UNIT_DOWN_BYTES)
        gu_mult = gate_up_scale[expert]
        dn_mult = down_scale[expert]
        w13_base = w13.iterator.toint() + Int64(slot) * Int64(2 * INTERMEDIATE_SIZE * HIDDEN_SIZE * 2)
        w2_base = w2.iterator.toint() + Int64(slot) * Int64(HIDDEN_SIZE * INTERMEDIATE_SIZE * 2)

        job = warp
        while job < 20:
            tile = job // 10
            half_group = job % 10
            tile_addr = gate_up_tiles + Int64(tile * TILE_BYTES)
            w0, w1, w2w, w3 = ld_gmem_v4_u32(tile_addr + Int64((half_group * 32 + lane) * 16))
            packed = ld_gmem_u16(tile_addr + Int64(TILE_CODE_BYTES + (half_group * 32 + lane) * 2))
            scales = scale_halves_const(packed)
            wlist = (w0, w1, w2w, w3)
            gate = cute.make_rmem_tensor((8,), Int32)
            up = cute.make_rmem_tensor((8,), Int32)
            for k in cutlass.range_constexpr(4):
                a0, a1, a2, a3 = decode_fragment(wlist[k], scales)
                gate[2 * k] = bf16x2_scale_to_bf16x2(a0, gu_mult)
                gate[2 * k + 1] = bf16x2_scale_to_bf16x2(a2, gu_mult)
                up[2 * k] = bf16x2_scale_to_bf16x2(a1, gu_mult)
                up[2 * k + 1] = bf16x2_scale_to_bf16x2(a3, gu_mult)
            column = (half_group // 5) * 320 + (half_group % 5) * 64 + thread_in_group * 16
            gate_row = unit * 16 + tile * 8 + group_row
            gate_dst = w13_base + Int64((gate_row * HIDDEN_SIZE + column) * 2)
            up_dst = w13_base + Int64(((INTERMEDIATE_SIZE + gate_row) * HIDDEN_SIZE + column) * 2)
            st_gmem_v4_u32(gate_dst, gate[0], gate[1], gate[2], gate[3])
            st_gmem_v4_u32(gate_dst + Int64(16), gate[4], gate[5], gate[6], gate[7])
            st_gmem_v4_u32(up_dst, up[0], up[1], up[2], up[3])
            st_gmem_v4_u32(up_dst + Int64(16), up[4], up[5], up[6], up[7])
            job = job + 8

        codes = down_tile + Int64(warp * 640)
        for m in cutlass.range_constexpr(5):
            if const_expr(m < 4):
                word = ld_gmem_i32(codes + Int64(lane * 16 + m * 4))
            else:
                word = ld_gmem_i32(codes + Int64(512 + lane * 4))
            packed = ld_gmem_u16(down_tile + Int64(TILE_CODE_BYTES + warp * 80 + m * 16 + group_row * 2))
            scales = scale_halves_const(packed)
            a0, a1, a2, a3 = decode_fragment(word, scales)
            vals = (a0, a1, a2, a3)
            row = warp * 80 + m * 16 + group_row
            for r in cutlass.range_constexpr(4):
                res = bf16x2_scale_to_bf16x2(vals[r], dn_mult)
                out_row = row + (r & 1) * 8
                out_col = unit * 16 + (r >> 1) * 8 + thread_in_group * 2
                st_gmem_u32(w2_base + Int64((out_row * INTERMEDIATE_SIZE + out_col) * 2), res)


# ------------------------------------------------------------------------------------------- shared layout
class _DecodeSmemLayout:
    """Exact byte offsets of all dynamic shared-memory regions for ``Nvfp4MoeDecode``."""

    def __init__(self, small_batch: bool):
        self.small_batch = small_batch
        self.batch_tokens = SMALL_BATCH_MAX_TOKENS if small_batch else MAX_TOKENS
        self.max_pairs = self.batch_tokens * TOP_K
        self.gate_up_stages = 6 if small_batch else 4
        self.segment_tokens = 8 if small_batch else 16
        self.max_virtual = NUM_EXPERTS + self.max_pairs // (self.segment_tokens + 1) + 1
        self.act_buffer_bytes = self.segment_tokens * ACT_ROW_STRIDE
        self.pair_lane_bytes = 8 if small_batch else 16
        self.pair_half_bytes = 32 * self.pair_lane_bytes
        self.pair_team_bytes = 2 * 4 * 2 * self.pair_half_bytes
        self.up_token_tiles_per_pass = 1 if small_batch else 2

        self.smem_gate_up = 0
        self.smem_down = self.smem_gate_up + self.gate_up_stages * GATE_UP_STAGE_BYTES
        self.smem_x = self.smem_down + DOWN_STAGES * DOWN_STAGE_BYTES
        self.smem_act = self.smem_x + 2 * self.segment_tokens * X_ROW_STRIDE
        self.smem_pair = self.smem_act + TEAMS * ACT_BUFFERS * self.act_buffer_bytes
        self.smem_small = self.smem_pair + TEAMS * self.pair_team_bytes

        # End-phase aliases
        self.smem_expert_rows = self.smem_down
        self.smem_up_partials = self.smem_act
        assert self.smem_expert_rows + self.batch_tokens * X_ROW_STRIDE <= self.smem_act
        assert self.smem_up_partials + CONSUMER_WARPS * self.up_token_tiles_per_pass * 4 * 32 * 4 <= self.smem_small
        assert UP_TILE_ROWS * X_ROW_STRIDE <= GATE_UP_STAGE_BYTES

        off = self.smem_small
        def alloc(nbytes: int, align: int = 16) -> int:
            nonlocal off
            off = (off + align - 1) // align * align
            res = off
            off += nbytes
            return res

        self.residual_stride = MAX_UP_TILES * UP_TILE_ROWS * 2  # 64 bytes per token
        self.off_residual = alloc(self.batch_tokens * self.residual_stride, 16)
        self.off_gate_up_full = alloc(self.gate_up_stages * 8, 8)
        self.off_gate_up_empty = alloc(self.gate_up_stages * 8, 8)
        self.off_down_full = alloc(DOWN_STAGES * 8, 8)
        self.off_down_empty = alloc(DOWN_STAGES * 8, 8)
        self.off_act_ready = alloc(TEAMS * ACT_BUFFERS * 8, 8)
        self.off_x_full = alloc(2 * 8, 8)
        self.off_x_empty = alloc(2 * 8, 8)
        self.off_latent_up_full = alloc(8, 8)
        self.off_residual_full = alloc(8, 8)
        self.off_ids = alloc(self.max_pairs * 4, 16)
        self.off_weights = alloc(self.max_pairs * 4, 16)
        self.off_counts = alloc(NUM_EXPERTS * 4, 16)
        self.off_virtual_start = alloc(NUM_EXPERTS * 4, 16)
        self.off_virtual_expert = alloc((self.max_virtual + 1) * 2, 4)
        self.off_virtual_cost_start = alloc((self.max_virtual + 1) * 4, 4)
        self.off_virtual_unit_cost = alloc(self.max_virtual, 4)
        self.off_warp_sums = alloc(8 * 4, 4)
        self.off_num_virtual = alloc(4, 4)
        self.off_total_cost = alloc(4, 4)
        self.off_num_segments = alloc(4, 4)
        self.off_parity = alloc(4, 4)
        self.off_gate_up_issued = alloc(4, 4)
        self.off_latent_up_slot = alloc(MAX_UP_TILES * 4, 4)
        # SegmentInfo: 5 ints (expert, virtual_index, unit_begin, unit_end, count) = 20 bytes
        self.off_segments = alloc(MAX_SEGMENTS * 20, 4)
        self.off_tokens = alloc(MAX_SEGMENTS * self.segment_tokens, 4)
        self.off_token_weights = alloc(MAX_SEGMENTS * self.segment_tokens * 4, 4)
        self.off_next_weight_source = alloc(8, 8)
        self.off_next_weight_bytes = alloc(4, 4)
        self.total_bytes = (off + 15) // 16 * 16
        assert self.total_bytes <= 227 * 1024, f"smem {self.total_bytes} exceeds 227 KB"


# ------------------------------------------------------------------------------------------- Nvfp4MoeDecode
class Nvfp4MoeDecode:
    """Persistent fused NVFP4 MoE decode kernel (exact CuTe DSL translation of ``nvfp4_moe.cu``)."""

    def __init__(
        self,
        small_batch: bool,
        has_latent_up: bool,
        has_residual: bool,
        prefetch_experts: int,
        use_pdl: bool = True,
    ):
        assert prefetch_experts in (0, 8, 16)
        assert not has_residual or has_latent_up
        self.small_batch = small_batch
        self.has_latent_up = has_latent_up
        self.has_residual = has_residual
        self.prefetch_experts = prefetch_experts
        self.use_pdl = use_pdl
        self.L = _DecodeSmemLayout(small_batch)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        blob: cute.Tensor,
        gate_up_scale: cute.Tensor,
        down_scale: cute.Tensor,
        accumulator: cute.Tensor,
        counters: cute.Tensor,
        expert_output: cute.Tensor,
        latent_up: cute.Tensor,
        residual: cute.Tensor,
        output: cute.Tensor,
        expert_history: cute.Tensor,
        residual_stride: Int32,
        one_barrier_max_tokens: Int32,
        ctas: Int32,
        stream,
    ):
        self.kernel(
            x,
            topk_ids,
            topk_weights,
            blob,
            gate_up_scale,
            down_scale,
            accumulator,
            counters,
            expert_output,
            latent_up,
            residual,
            output,
            expert_history,
            residual_stride,
            one_barrier_max_tokens,
        ).launch(
            grid=[ctas, 1, 1],
            block=[THREADS, 1, 1],
            max_number_threads=(THREADS, 1, 1),
            smem=self.L.total_bytes,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def gate_up_half(self, tile_addr: Int32, half: Int32, x_rows: Int32, lane: Int32,
                     acc: cute.Tensor, nt: cutlass.Constexpr[int]):
        chains: cutlass.Constexpr = 4 if nt == 1 else 2
        group_row = lane >> 2
        thread_in_group = lane & 3
        codes = tile_addr + half * (5 * 512) + lane * 16
        scales_base = tile_addr + TILE_CODE_BYTES + half * (5 * 64) + lane * 2
        x_lane = x_rows + group_row * X_ROW_STRIDE + thread_in_group * 32 + half * (5 * 128)

        chain = cute.make_rmem_tensor((chains, nt, 4), Float32)
        chain.fill(0.0)

        x_lo = cute.make_rmem_tensor((nt, 4), Int32)
        x_hi = cute.make_rmem_tensor((nt, 4), Int32)
        wlist = cute.make_rmem_tensor((4,), Int32)

        for group in cutlass.range_constexpr(5):
            w0, w1, w2, w3 = ld_smem_v4_u32(codes + group * 512)
            wlist[0] = w0
            wlist[1] = w1
            wlist[2] = w2
            wlist[3] = w3
            packed_scales = ld_smem_u16(scales_base + group * 64)
            for n in cutlass.range_constexpr(nt):
                xl0, xl1, xl2, xl3 = ld_smem_v4_u32(x_lane + n * (8 * X_ROW_STRIDE) + group * 128)
                xh0, xh1, xh2, xh3 = ld_smem_v4_u32(x_lane + n * (8 * X_ROW_STRIDE) + group * 128 + 16)
                x_lo[n, 0] = xl0
                x_lo[n, 1] = xl1
                x_lo[n, 2] = xl2
                x_lo[n, 3] = xl3
                x_hi[n, 0] = xh0
                x_hi[n, 1] = xh1
                x_hi[n, 2] = xh2
                x_hi[n, 3] = xh3
            gu_scales = scale_halves(packed_scales)
            for k_tile in cutlass.range_constexpr(4):
                a0, a1, a2, a3 = decode_fragment(wlist[k_tile], gu_scales)
                ci: cutlass.Constexpr = k_tile % chains
                for n in cutlass.range_constexpr(nt):
                    if const_expr(k_tile == 0):
                        b0, b1 = x_lo[n, 0], x_lo[n, 1]
                    elif const_expr(k_tile == 1):
                        b0, b1 = x_lo[n, 2], x_lo[n, 3]
                    elif const_expr(k_tile == 2):
                        b0, b1 = x_hi[n, 0], x_hi[n, 1]
                    else:
                        b0, b1 = x_hi[n, 2], x_hi[n, 3]
                    d0, d1, d2, d3 = mma_bf16(
                        a0, a1, a2, a3, b0, b1,
                        chain[ci, n, 0], chain[ci, n, 1], chain[ci, n, 2], chain[ci, n, 3],
                    )
                    chain[ci, n, 0] = d0
                    chain[ci, n, 1] = d1
                    chain[ci, n, 2] = d2
                    chain[ci, n, 3] = d3

        for n in cutlass.range_constexpr(nt):
            for i in cutlass.range_constexpr(4):
                total = chain[0, n, i]
                for c in cutlass.range_constexpr(1, chains):
                    total = total + chain[c, n, i]
                acc[n, i] = total

    @cute.jit
    def down_stage(self, down_slot: Int32, act_addr: Int32, warp_in_team: Int32, lane: Int32,
                   output: cute.Tensor, nt: cutlass.Constexpr[int], units: cutlass.Constexpr[int]):
        group_row = lane >> 2
        thread_in_group = lane & 3
        words = cute.make_rmem_tensor((units, 5), Int32)
        packed_scales = cute.make_rmem_tensor((units, 5), Int32)
        b0 = cute.make_rmem_tensor((units, nt), Int32)
        b1 = cute.make_rmem_tensor((units, nt), Int32)

        for u in cutlass.range_constexpr(units):
            tile = down_slot + u * UNIT_DOWN_BYTES
            codes = tile + warp_in_team * 640
            w0, w1, w2, w3 = ld_smem_v4_u32(codes + lane * 16)
            words[u, 0] = w0
            words[u, 1] = w1
            words[u, 2] = w2
            words[u, 3] = w3
            words[u, 4] = ld_smem_u32(codes + 512 + lane * 4)
            scales = tile + TILE_CODE_BYTES + warp_in_team * 80 + group_row * 2
            for m in cutlass.range_constexpr(5):
                packed_scales[u, m] = ld_smem_u16(scales + m * 16)
            for n in cutlass.range_constexpr(nt):
                act_lane = act_addr + (n * 8 + group_row) * ACT_ROW_STRIDE + (u * 16 + thread_in_group * 2) * 2
                b0[u, n] = ld_smem_u32(act_lane)
                b1[u, n] = ld_smem_u32(act_lane + 16)

        for m in cutlass.range_constexpr(5):
            for u in cutlass.range_constexpr(units):
                row_scales = scale_halves(packed_scales[u, m])
                a0, a1, a2, a3 = decode_fragment(words[u, m], row_scales)
                for n in cutlass.range_constexpr(nt):
                    d0, d1, d2, d3 = mma_bf16(
                        a0, a1, a2, a3, b0[u, n], b1[u, n],
                        output[m, n, 0], output[m, n, 1], output[m, n, 2], output[m, n, 3],
                    )
                    output[m, n, 0] = d0
                    output[m, n, 1] = d1
                    output[m, n, 2] = d2
                    output[m, n, 3] = d3

    @cute.jit
    def pending_down(self, smem: Int32, stage_iter: Int32, units: Int32, team: Int32,
                     warp_in_team: Int32, lane: Int32, output: cute.Tensor, nt: cutlass.Constexpr[int]):
        L = self.L
        team_stage = stage_iter >> 1
        act_buf = team_stage % ACT_BUFFERS
        down_slot = stage_iter % DOWN_STAGES
        mbarrier_wait(smem + L.off_act_ready + (team * ACT_BUFFERS + act_buf) * 8, (team_stage // ACT_BUFFERS) & 1)
        mbarrier_wait(smem + L.off_down_full + down_slot * 8, (stage_iter // DOWN_STAGES) & 1)
        act_addr = smem + L.smem_act + (team * ACT_BUFFERS + act_buf) * L.act_buffer_bytes
        slot_addr = smem + L.smem_down + down_slot * DOWN_STAGE_BYTES
        if units == UNITS_PER_STAGE:
            self.down_stage(slot_addr, act_addr, warp_in_team, lane, output, nt, 2)
        else:
            self.down_stage(slot_addr, act_addr, warp_in_team, lane, output, nt, 1)
        cute.arch.sync_warp()
        if lane == 0:
            mbarrier_arrive(smem + L.off_down_empty + down_slot * 8)

    @cute.jit
    def run_segment(
        self,
        smem: Int32,
        seg_unit_begin: Int32,
        seg_unit_end: Int32,
        seg_count: Int32,
        seg_idx: Int32,
        stage_iter: Int32,
        layer_sum: Int64,
        team: Int32,
        warp_in_team: Int32,
        lane: Int32,
        gu_mult: Float32,
        dn_mult: Float32,
        nt: cutlass.Constexpr[int],
    ) -> Int32:
        L = self.L
        x_buf = seg_idx & 1
        output = cute.make_rmem_tensor((5, nt, 4), Float32)
        output.fill(0.0)
        group_row = lane >> 2
        thread_in_group = lane & 3
        tile_group = warp_in_team >> 1
        half = warp_in_team & 1
        x_rows = smem + L.smem_x + x_buf * (L.segment_tokens * X_ROW_STRIDE)
        pending_stage = Int32(-1)
        pending_units = Int32(0)

        unit = seg_unit_begin
        while unit < seg_unit_end:
            if (stage_iter & 1) == team:
                units = cutlass.min(Int32(UNITS_PER_STAGE), seg_unit_end - unit)
                team_stage = stage_iter >> 1
                gu_slot = stage_iter % L.gate_up_stages
                act_buf = team_stage % ACT_BUFFERS
                mbarrier_wait(smem + L.off_gate_up_full + gu_slot * 8, (stage_iter // L.gate_up_stages) & 1)
                act_addr = smem + L.smem_act + (team * ACT_BUFFERS + act_buf) * L.act_buffer_bytes
                if (tile_group >> 1) < units:
                    tile_addr = (
                        smem + L.smem_gate_up + gu_slot * GATE_UP_STAGE_BYTES
                        + (tile_group >> 1) * UNIT_GATE_UP_BYTES + (tile_group & 1) * TILE_BYTES
                    )
                    acc = cute.make_rmem_tensor((nt, 4), Float32)
                    self.gate_up_half(tile_addr, half, x_rows, lane, acc, nt)
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbarrier_arrive(smem + L.off_gate_up_empty + gu_slot * 8)
                    pair_base = (
                        smem + L.smem_pair + team * L.pair_team_bytes
                        + ((team_stage & 1) * 4 + tile_group) * (2 * L.pair_half_bytes)
                    )
                    mine_addr = pair_base + half * L.pair_half_bytes + lane * L.pair_lane_bytes
                    partner_addr = pair_base + (1 - half) * L.pair_half_bytes + lane * L.pair_lane_bytes
                    for n in cutlass.range_constexpr(nt):
                        v0 = acc[n, 1] if half == 0 else acc[n, 0]
                        v1 = acc[n, 3] if half == 0 else acc[n, 2]
                        st_smem_f32(mine_addr + (2 * n) * 4, v0)
                        st_smem_f32(mine_addr + (2 * n + 1) * 4, v1)
                    cute.arch.barrier(barrier_id=3 + team * 4 + tile_group, number_of_threads=64)
                    col = tile_group * 8 + group_row
                    for n in cutlass.range_constexpr(nt):
                        gate_mine = acc[n, 0] if half == 0 else acc[n, 1]
                        up_mine = acc[n, 2] if half == 0 else acc[n, 3]
                        gate = (gate_mine + ld_smem_f32(partner_addr + (2 * n) * 4)) * gu_mult
                        up = (up_mine + ld_smem_f32(partner_addr + (2 * n + 1) * 4)) * gu_mult
                        tok = n * 8 + thread_in_group * 2 + half
                        st_smem_u16(act_addr + tok * ACT_ROW_STRIDE + col * 2, f32_to_bf16_u16(silu_f32(gate) * up))
                else:
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbarrier_arrive(smem + L.off_gate_up_empty + gu_slot * 8)
                cute.arch.sync_warp()
                if lane == 0:
                    mbarrier_arrive(smem + L.off_act_ready + (team * ACT_BUFFERS + act_buf) * 8)
                if pending_stage >= 0:
                    self.pending_down(smem, pending_stage, pending_units, team, warp_in_team, lane, output, nt)
                pending_stage = stage_iter
                pending_units = units
            unit = unit + UNITS_PER_STAGE
            stage_iter = stage_iter + 1

        if pending_stage >= 0:
            self.pending_down(smem, pending_stage, pending_units, team, warp_in_team, lane, output, nt)
            for n in cutlass.range_constexpr(nt):
                for tp in cutlass.range_constexpr(2):
                    slot = n * 8 + thread_in_group * 2 + tp
                    if slot < seg_count:
                        tok_id = ld_smem_u8(smem + L.off_tokens + seg_idx * L.segment_tokens + slot)
                        tw = ld_smem_f32(smem + L.off_token_weights + (seg_idx * L.segment_tokens + slot) * 4)
                        tok_sum = layer_sum + Int64(tok_id * HIDDEN_SIZE) * Int64(8)
                        scale = dn_mult * tw
                        for m in cutlass.range_constexpr(5):
                            row = warp_in_team * 80 + m * 16 + group_row
                            accumulate_fixed_point(tok_sum + Int64(row * 8), output[m, n, tp] * scale)
                            accumulate_fixed_point(tok_sum + Int64((row + 8) * 8), output[m, n, 2 + tp] * scale)
        return stage_iter

    @cute.jit
    def warp_routing(self, smem: Int32, ids_addr: Int64, w_addr: Int64, pairs: Int32, cta: Int32, ctas: Int32, lane: Int32):
        L = self.L
        valid = lane < pairs
        expert = Int32(-1)
        weight = Float32(0.0)
        if valid:
            expert = ld_gmem_i32(ids_addr + Int64(lane * 4))
            weight = ld_gmem_f32(w_addr + Int64(lane * 4))
        valid_lanes = ballot_sync(valid)
        same_expert = match_any_sync(expert) & valid_lanes
        leader = (ffs_u32(same_expert) - Int32(1)) if valid else lane
        leaders = ballot_sync(valid & (leader == lane))
        virtual_index = Int32(0)
        rest = leaders
        while rest != Int32(0):
            other_e = shfl_idx_i32(expert, ffs_u32(rest) - Int32(1))
            if other_e < expert:
                virtual_index = virtual_index + 1
            rest = rest & (rest - Int32(1))
        total_cost = popc_u32(leaders) * LIGHT_VIRTUAL_COST
        begin = (cta * total_cost) // ctas
        end = ((cta + 1) * total_cost) // ctas
        first = virtual_index * LIGHT_VIRTUAL_COST + SEGMENT_COST
        u_begin = Int32(0) if begin <= first else cutlass.min(Int32(UNITS_PER_EXPERT), (begin - first + LIGHT_UNIT_COST - 1) // LIGHT_UNIT_COST)
        u_end = Int32(0) if end <= first else cutlass.min(Int32(UNITS_PER_EXPERT), (end - first + LIGHT_UNIT_COST - 1) // LIGHT_UNIT_COST)
        has_units = valid & (leader == lane) & (u_begin < u_end)
        members = ballot_sync(has_units)
        seg_idx = Int32(0)
        rest2 = members
        while rest2 != Int32(0):
            other_v = shfl_idx_i32(virtual_index, ffs_u32(rest2) - Int32(1))
            if other_v < virtual_index:
                seg_idx = seg_idx + 1
            rest2 = rest2 & (rest2 - Int32(1))
        kept = has_units & (seg_idx < MAX_SEGMENTS)
        if kept:
            sbase = smem + L.off_segments + seg_idx * 20
            st_smem_u32(sbase + 0, expert)
            st_smem_u32(sbase + 4, virtual_index)
            st_smem_u32(sbase + 8, u_begin)
            st_smem_u32(sbase + 12, u_end)
            st_smem_u32(sbase + 16, popc_u32(same_expert))
        pair_seg = shfl_idx_i32(seg_idx if kept else Int32(-1), leader)
        if valid & (pair_seg >= 0):
            pos = popc_u32(same_expert & lanemask_lt_u32())
            st_smem_u8(smem + L.off_tokens + pair_seg * L.segment_tokens + pos, lane // TOP_K)
            st_smem_f32(smem + L.off_token_weights + (pair_seg * L.segment_tokens + pos) * 4, weight)
        if lane == 0:
            st_smem_u32(smem + L.off_num_segments, cutlass.min(Int32(MAX_SEGMENTS), popc_u32(members)))

    @cute.jit
    def convert_slice(self, layer_sum: Int64, dst_addr: Int64, elements: Int32, cta: Int32, ctas: Int32, thread: Int32):
        pairs = elements // 2
        pairs_per_cta = (pairs + ctas - 1) // ctas
        end = cutlass.min(pairs, (cta + 1) * pairs_per_cta)
        pair = cta * pairs_per_cta + thread
        while pair < end:
            vx, vy = ld_gmem_cg_v2_i64(layer_sum + Int64(pair) * Int64(16))
            st_gmem_u32(dst_addr + Int64(pair) * Int64(4), fixed_point_pair_to_bf16x2(vx, vy))
            pair = pair + THREADS

    @cute.jit
    def latent_up_tiles(self, smem: Int32, num_tokens: Int32, out_addr: Int64,
                        tile_begin: Int32, tiles: Int32, warp: Int32, lane: Int32, thread: Int32):
        L = self.L
        expert_rows = smem + L.smem_expert_rows
        partials = smem + L.smem_up_partials
        tile = warp // UP_SPLITS
        split = warp % UP_SPLITS
        tpp: cutlass.Constexpr = L.up_token_tiles_per_pass

        first_tok_tile = Int32(0)
        while first_tok_tile * 8 < num_tokens:
            tok_tiles = cutlass.min(Int32(tpp), (num_tokens - first_tok_tile * 8 + 7) // 8)
            if tile < tiles:
                lu_slot = ld_smem_u32(smem + L.off_latent_up_slot + tile * 4)
                tile_rows = smem + L.smem_gate_up + lu_slot * GATE_UP_STAGE_BYTES
                acc = cute.make_rmem_tensor((tpp, 4), Float32)
                acc.fill(0.0)
                for step in cutlass.range_constexpr(UP_STEPS_PER_SPLIT):
                    col = (split * UP_STEPS_PER_SPLIT + step) * 16
                    a0, a1, a2, a3 = ldmatrix_x4(
                        tile_rows + (((lane >> 3) & 1) * 8 + (lane & 7)) * X_ROW_STRIDE + (col + (lane >> 4) * 8) * 2
                    )
                    for n in cutlass.range_constexpr(tpp):
                        if n < tok_tiles:
                            b0, b1 = ldmatrix_x2(
                                expert_rows
                                + ((first_tok_tile + n) * 8 + (lane & 7)) * X_ROW_STRIDE
                                + (col + ((lane >> 3) & 1) * 8) * 2
                            )
                            d0, d1, d2, d3 = mma_bf16(
                                a0, a1, a2, a3, b0, b1,
                                acc[n, 0], acc[n, 1], acc[n, 2], acc[n, 3],
                            )
                            acc[n, 0] = d0
                            acc[n, 1] = d1
                            acc[n, 2] = d2
                            acc[n, 3] = d3
                for n in cutlass.range_constexpr(tpp):
                    for i in cutlass.range_constexpr(4):
                        st_smem_f32(partials + (((warp * tpp + n) * 4 + i) * 32 + lane) * 4, acc[n, i])
            cute.arch.sync_threads()
            tile_rows_count = tiles * UP_TILE_ROWS
            pass_tokens = tok_tiles * 8
            total_items = tile_rows_count * pass_tokens
            item = thread
            while item < total_items:
                local_row = item % tile_rows_count
                tok_in_pass = item // tile_rows_count
                token = first_tok_tile * 8 + tok_in_pass
                if token < num_tokens:
                    item_tile = local_row // UP_TILE_ROWS
                    row = local_row % UP_TILE_ROWS
                    n_idx = tok_in_pass >> 3
                    frag_lane = (row & 7) * 4 + ((tok_in_pass & 7) >> 1)
                    frag_val = (row >> 3) * 2 + (tok_in_pass & 1)
                    s_sum = Float32(0.0)
                    for s in cutlass.range_constexpr(UP_SPLITS):
                        p_idx = (((item_tile * UP_SPLITS + s) * tpp + n_idx) * 4 + frag_val) * 32 + frag_lane
                        s_sum = s_sum + ld_smem_f32(partials + p_idx * 4)
                    res_bits = f32_to_bf16_u16(s_sum)
                    if const_expr(self.has_residual):
                        r_bits = ld_smem_u16(smem + L.off_residual + token * L.residual_stride + local_row * 2)
                        res_bits = f32_to_bf16_u16(bf16_u16_to_f32(res_bits) + bf16_u16_to_f32(r_bits))
                    dst = out_addr + (Int64(token) * Int64(MODEL_HIDDEN) + Int64(tile_begin * UP_TILE_ROWS + local_row)) * Int64(2)
                    st_gmem_u16(dst, res_bits)
                item = item + THREADS
            cute.arch.sync_threads()
            first_tok_tile = first_tok_tile + tpp

    @cute.jit
    def prefetch_history_experts(self, blob_addr: Int64, history_addr: Int64, cta: Int32, ctas: Int32, lane: Int32):
        expert = ld_gmem_i32(history_addr + Int64(lane * 4))
        listed_lanes = ballot_sync((lane < self.prefetch_experts) & (expert >= 0))
        listed = Int32(32) if listed_lanes == Int32(-1) else (ffs_u32(listed_lanes ^ Int32(-1)) - Int32(1))
        total = Int64(listed) * Int64(EXPERT_BYTES)
        share = ((total + Int64(ctas) - Int64(1)) // Int64(ctas) + Int64(15)) // Int64(16) * Int64(16)
        begin = cutlass.min(total, Int64(cta) * share)
        end = cutlass.min(total, begin + share)
        e_begin = Int64(lane) * Int64(EXPERT_BYTES)
        low = cutlass.max(begin, e_begin)
        high = cutlass.min(end, e_begin + Int64(EXPERT_BYTES))
        if (lane < listed) & (low < high):
            e_clamped = expert & (NUM_EXPERTS - 1)
            prefetch_to_l2(blob_addr + Int64(e_clamped) * Int64(EXPERT_BYTES) + (low - e_begin), Int32(high - low))

    @cute.jit
    def write_expert_history(self, smem: Int32, history_addr: Int64, ids_addr: Int64, num_tokens: Int32, lane: Int32):
        L = self.L
        pairs = num_tokens * TOP_K
        keys = cute.make_rmem_tensor((8,), Int32)
        if num_tokens <= WARP_ROUTING_TOKENS:
            valid = lane < pairs
            expert = (ld_gmem_i32(ids_addr + Int64(lane * 4)) & (NUM_EXPERTS - 1)) if valid else Int32(-1)
            same = match_any_sync(expert) & ballot_sync(valid)
            is_leader = valid & ((ffs_u32(same) - Int32(1)) == lane)
            keys[0] = ((popc_u32(same) << 8) + Int32(255) - expert) if is_leader else Int32(0)
            for slot in cutlass.range_constexpr(1, 8):
                keys[slot] = Int32(0)
        else:
            for slot in cutlass.range_constexpr(8):
                e = lane * 8 + slot
                cnt = ld_smem_u32(smem + L.off_counts + e * 4)
                keys[slot] = ((cnt << 8) + Int32(255) - e) if cnt > 0 else Int32(0)
        entry = Int32(-1)
        rank = Int32(0)
        done = Int32(0)
        while (rank < HISTORY_EXPERTS) & (done == 0):
            best = keys[0]
            for slot in cutlass.range_constexpr(1, 8):
                best = cutlass.max(best, keys[slot])
            warp_best = redux_max_s32(best)
            if warp_best == 0:
                done = Int32(1)
            else:
                for slot in cutlass.range_constexpr(8):
                    if keys[slot] == warp_best:
                        keys[slot] = Int32(0)
                if lane == rank:
                    entry = Int32(255) - (warp_best & Int32(255))
                rank = rank + 1
        st_gmem_u32(history_addr + Int64(lane * 4), entry)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        blob: cute.Tensor,
        gate_up_scale: cute.Tensor,
        down_scale: cute.Tensor,
        accumulator: cute.Tensor,
        counters: cute.Tensor,
        expert_output: cute.Tensor,
        latent_up: cute.Tensor,
        residual: cute.Tensor,
        output: cute.Tensor,
        expert_history: cute.Tensor,
        residual_stride: Int32,
        one_barrier_max_tokens: Int32,
    ):
        L = self.L
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024).toint()
        thread, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(thread >> 5)
        lane = thread & 31
        ctas, _, _ = cute.arch.grid_dim()
        cta, _, _ = cute.arch.block_idx()
        num_tokens = cute.size(x, mode=[0])
        pairs = num_tokens * TOP_K

        up_tile_begin = (cta * UP_TILES) // ctas
        up_tiles = ((cta + 1) * UP_TILES) // ctas - up_tile_begin
        up_rows = up_tiles * UP_TILE_ROWS

        # ---- shared-memory setup (overlaps previous kernel under PDL) ----
        if thread < NUM_EXPERTS:
            st_smem_u32(smem + L.off_counts + thread * 4, Int32(0))
        x_vec_count: cutlass.Constexpr = 2 * L.segment_tokens * X_ROW_STRIDE // 16
        i = thread
        while i < x_vec_count:
            st_smem_v4_u32(smem + L.smem_x + i * 16, Int32(0), Int32(0), Int32(0), Int32(0))
            i = i + THREADS

        if thread == 0:
            for k in cutlass.range_constexpr(L.gate_up_stages):
                mbarrier_init(smem + L.off_gate_up_full + k * 8, Int32(1))
                mbarrier_init(smem + L.off_gate_up_empty + k * 8, Int32(TEAM_WARPS))
            for k in cutlass.range_constexpr(DOWN_STAGES):
                mbarrier_init(smem + L.off_down_full + k * 8, Int32(1))
                mbarrier_init(smem + L.off_down_empty + k * 8, Int32(TEAM_WARPS))
            for t in cutlass.range_constexpr(TEAMS):
                for k in cutlass.range_constexpr(ACT_BUFFERS):
                    mbarrier_init(smem + L.off_act_ready + (t * ACT_BUFFERS + k) * 8, Int32(TEAM_WARPS))
            for k in cutlass.range_constexpr(2):
                mbarrier_init(smem + L.off_x_full + k * 8, Int32(1))
                mbarrier_init(smem + L.off_x_empty + k * 8, Int32(CONSUMER_WARPS))
            mbarrier_init(smem + L.off_latent_up_full, Int32(1))
            mbarrier_init(smem + L.off_residual_full, Int32(1))
            st_smem_u32(smem + L.off_gate_up_issued, Int32(0))
            mbarrier_init_fence()
            if const_expr(self.has_latent_up):
                if up_rows > 0:
                    prefetch_to_l2(
                        latent_up.iterator.toint() + Int64(up_tile_begin * UP_TILE_ROWS * HIDDEN_SIZE) * Int64(2),
                        up_rows * X_ROW_BYTES,
                    )

        if (warp == IDLE_WARP) & (lane == 0):
            desc_addr = expert_history.iterator.toint() + Int64(HISTORY_EXPERTS * 4)
            nw_base = ld_gmem_i64(desc_addr + Int64(0))
            nw_row_bytes = ld_gmem_i64(desc_addr + Int64(8))
            nw_span = ld_gmem_i64(desc_addr + Int64(16))
            nw_rpc = ld_gmem_i64(desc_addr + Int64(24))
            nw_src = Int64(0)
            nw_bytes = Int32(0)
            if (nw_base != Int64(0)) & (nw_rpc > Int64(0)):
                nw_src = nw_base + ((Int64(cta) * nw_span) // Int64(ctas)) * nw_row_bytes
                nw_bytes = Int32(nw_rpc * nw_row_bytes)
            st_smem_i64(smem + L.off_next_weight_source, nw_src)
            st_smem_u32(smem + L.off_next_weight_bytes, nw_bytes)

        if const_expr(self.prefetch_experts > 0):
            if warp == IDLE_WARP:
                self.prefetch_history_experts(blob.iterator.toint(), expert_history.iterator.toint(), cta, ctas, lane)

        fence_async_shared()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # ---- routing compaction ----
        routed_by_warp = num_tokens <= WARP_ROUTING_TOKENS
        if routed_by_warp:
            if warp == 0:
                self.warp_routing(smem, topk_ids.iterator.toint(), topk_weights.iterator.toint(), pairs, cta, ctas, lane)
        else:
            p = thread
            while p < pairs:
                st_smem_u32(smem + L.off_ids + p * 4, ld_gmem_i32(topk_ids.iterator.toint() + Int64(p * 4)))
                st_smem_f32(smem + L.off_weights + p * 4, ld_gmem_f32(topk_weights.iterator.toint() + Int64(p * 4)))
                p = p + THREADS

        if thread == CONSUMER_WARPS * 32:
            par = Int32((ld_gmem_acq_u64(counters.iterator.toint()) // Int64(ctas)) & Int64(1))
            st_smem_u32(smem + L.off_parity, par)
        cute.arch.sync_threads()

        parity = ld_smem_u32(smem + L.off_parity)
        if const_expr(self.has_latent_up):
            if warp == HELPER_WARP:
                if lane == 0:
                    tx = (num_tokens * up_rows * 2) if const_expr(self.has_residual) else Int32(0)
                    mbarrier_arrive_expect_tx(smem + L.off_residual_full, tx)
                cute.arch.sync_warp()
                if const_expr(self.has_residual):
                    if up_rows > 0:
                        tok = lane
                        while tok < num_tokens:
                            bulk_copy_to_shared_plain(
                                smem + L.off_residual + tok * L.residual_stride,
                                residual.iterator.toint()
                                + (Int64(tok) * Int64(residual_stride) + Int64(up_tile_begin * UP_TILE_ROWS)) * Int64(2),
                                up_rows * 2,
                                smem + L.off_residual_full,
                            )
                            tok = tok + 32

        # Clear the alternate accumulator for the next launch.
        acc_pairs: cutlass.Constexpr = ACCUMULATOR_ELEMENTS // 2
        acc_per_cta = (acc_pairs + ctas - 1) // ctas
        acc_end = cutlass.min(Int32(acc_pairs), (cta + 1) * acc_per_cta)
        other_acc = accumulator.iterator.toint() + Int64((1 - parity) * ACCUMULATOR_ELEMENTS) * Int64(8)
        ai = cta * acc_per_cta + thread
        while ai < acc_end:
            st_gmem_v2_i64(other_acc + Int64(ai) * Int64(16), Int64(0), Int64(0))
            ai = ai + THREADS

        if not routed_by_warp:
            p = thread
            while p < pairs:
                eid = ld_smem_u32(smem + L.off_ids + p * 4)
                atom_add_smem_i32(smem + L.off_counts + eid * 4, Int32(1))
                p = p + THREADS
            cute.arch.sync_threads()

            parts = Int32(0)
            last_part_tokens = Int32(0)
            packed = Int32(0)
            inclusive = Int32(0)
            if thread < NUM_EXPERTS:
                cnt = ld_smem_u32(smem + L.off_counts + thread * 4)
                parts = (cnt + L.segment_tokens - 1) // L.segment_tokens
                if parts > 0:
                    last_part_tokens = cnt - (parts - 1) * L.segment_tokens
                    last_uc = Int32(HEAVY_UNIT_COST) if last_part_tokens > 8 else Int32(LIGHT_UNIT_COST)
                    cost = parts * SEGMENT_COST + UNITS_PER_EXPERT * ((parts - 1) * HEAVY_UNIT_COST + last_uc)
                    packed = (cost << VIRTUAL_BITS) + parts
                inclusive = packed
                for s in cutlass.range_constexpr(5):
                    off: cutlass.Constexpr = 1 << s
                    val = shfl_up_i32(inclusive, off)
                    if lane >= off:
                        inclusive = inclusive + val
                if lane == 31:
                    st_smem_u32(smem + L.off_warp_sums + warp * 4, inclusive)
            cute.arch.sync_threads()

            if thread < NUM_EXPERTS:
                base = Int32(0)
                for w in cutlass.range_constexpr(8):
                    if w < warp:
                        base = base + ld_smem_u32(smem + L.off_warp_sums + w * 4)
                start_packed = base + inclusive - packed
                v_start = start_packed & VIRTUAL_MASK
                v_cost = start_packed >> VIRTUAL_BITS
                st_smem_u32(smem + L.off_virtual_start + thread * 4, v_start)
                pp = Int32(0)
                while pp < parts:
                    uc = Int32(HEAVY_UNIT_COST) if ((pp + 1 < parts) | (last_part_tokens > 8)) else Int32(LIGHT_UNIT_COST)
                    st_smem_s16(smem + L.off_virtual_expert + (v_start + pp) * 2, thread)
                    st_smem_u32(smem + L.off_virtual_cost_start + (v_start + pp) * 4, v_cost)
                    st_smem_u8(smem + L.off_virtual_unit_cost + (v_start + pp), uc)
                    v_cost = v_cost + SEGMENT_COST + UNITS_PER_EXPERT * uc
                    pp = pp + 1
                if thread == NUM_EXPERTS - 1:
                    tot = base + inclusive
                    nv = tot & VIRTUAL_MASK
                    tc = tot >> VIRTUAL_BITS
                    st_smem_u32(smem + L.off_num_virtual, nv)
                    st_smem_u32(smem + L.off_total_cost, tc)
                    st_smem_u32(smem + L.off_virtual_cost_start + nv * 4, tc)
            cute.arch.sync_threads()

            total_cost = ld_smem_u32(smem + L.off_total_cost)
            num_virtual = ld_smem_u32(smem + L.off_num_virtual)
            if thread == 0:
                begin = (cta * total_cost) // ctas
                end = ((cta + 1) * total_cost) // ctas
                lo = Int32(0)
                hi = num_virtual - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if ld_smem_u32(smem + L.off_virtual_cost_start + (mid + 1) * 4) > begin:
                        hi = mid
                    else:
                        lo = mid + 1
                scount = Int32(0)
                v = lo
                while (v < num_virtual) & (scount < MAX_SEGMENTS):
                    vcs = ld_smem_u32(smem + L.off_virtual_cost_start + v * 4)
                    if vcs >= end:
                        v = num_virtual
                    else:
                        first = vcs + SEGMENT_COST
                        uc = ld_smem_u8(smem + L.off_virtual_unit_cost + v)
                        u_begin = Int32(0) if begin <= first else cutlass.min(Int32(UNITS_PER_EXPERT), (begin - first + uc - 1) // uc)
                        u_end = Int32(0) if end <= first else cutlass.min(Int32(UNITS_PER_EXPERT), (end - first + uc - 1) // uc)
                        if u_begin < u_end:
                            ve = ld_smem_s16(smem + L.off_virtual_expert + v * 2)
                            part = v - ld_smem_u32(smem + L.off_virtual_start + ve * 4)
                            ecnt = ld_smem_u32(smem + L.off_counts + ve * 4)
                            sc = cutlass.min(Int32(L.segment_tokens), ecnt - part * L.segment_tokens)
                            sbase = smem + L.off_segments + scount * 20
                            st_smem_u32(sbase + 0, ve)
                            st_smem_u32(sbase + 4, v)
                            st_smem_u32(sbase + 8, u_begin)
                            st_smem_u32(sbase + 12, u_end)
                            st_smem_u32(sbase + 16, sc)
                            scount = scount + 1
                        v = v + 1
                st_smem_u32(smem + L.off_num_segments, scount)
            cute.arch.sync_threads()

            num_seg_tmp = ld_smem_u32(smem + L.off_num_segments)
            if warp < num_seg_tmp:
                sbase = smem + L.off_segments + warp * 20
                seg_e = ld_smem_u32(sbase + 0)
                seg_v = ld_smem_u32(sbase + 4)
                part = seg_v - ld_smem_u32(smem + L.off_virtual_start + seg_e * 4)
                found = Int32(0)
                chunk = Int32(0)
                while chunk * 32 < num_tokens:
                    tok = chunk * 32 + lane
                    epair = Int32(-1)
                    if tok < num_tokens:
                        for k in cutlass.range_constexpr(TOP_K):
                            if ld_smem_u32(smem + L.off_ids + (tok * TOP_K + k) * 4) == seg_e:
                                epair = tok * TOP_K + k
                    has_e = epair >= 0
                    mask = ballot_sync(has_e)
                    pos = found + popc_u32(mask & lanemask_lt_u32()) - part * L.segment_tokens
                    if has_e & (pos >= 0) & (pos < L.segment_tokens):
                        st_smem_u8(smem + L.off_tokens + warp * L.segment_tokens + pos, tok)
                        st_smem_f32(
                            smem + L.off_token_weights + (warp * L.segment_tokens + pos) * 4,
                            ld_smem_f32(smem + L.off_weights + epair * 4),
                        )
                    found = found + popc_u32(mask)
                    chunk = chunk + 1

            if (warp < CONSUMER_WARPS) | (warp == HELPER_WARP):
                cute.arch.barrier(barrier_id=TOKEN_LIST_BARRIER, number_of_threads=TOKEN_LIST_THREADS)

        # ---- warp-specialized compute & TMA streaming ----
        if warp >= CONSUMER_WARPS:
            cute.arch.setmaxregister_decrease(SERVICE_REGISTERS)
            if (warp == PRODUCER_WARP) | (warp == DOWN_PRODUCER_WARP):
                if lane == 0:
                    policy = evict_first_policy()
                    gu_part = warp == PRODUCER_WARP
                    stage_iter = Int32(0)
                    num_segs = ld_smem_u32(smem + L.off_num_segments)
                    blob_addr = blob.iterator.toint()
                    s = Int32(0)
                    while s < num_segs:
                        sbase = smem + L.off_segments + s * 20
                        seg_e = ld_smem_u32(sbase + 0)
                        seg_ub = ld_smem_u32(sbase + 8)
                        seg_ue = ld_smem_u32(sbase + 12)
                        e_gu = blob_addr + Int64(seg_e) * Int64(EXPERT_BYTES)
                        e_dn = e_gu + Int64(EXPERT_GATE_UP_BYTES)
                        u = seg_ub
                        while u < seg_ue:
                            units = cutlass.min(Int32(UNITS_PER_STAGE), seg_ue - u)
                            if gu_part:
                                slot = stage_iter % L.gate_up_stages
                                if stage_iter >= L.gate_up_stages:
                                    mbarrier_wait(
                                        smem + L.off_gate_up_empty + slot * 8,
                                        ((stage_iter // L.gate_up_stages) - 1) & 1,
                                    )
                                nbytes = units * UNIT_GATE_UP_BYTES
                                mbar = smem + L.off_gate_up_full + slot * 8
                                mbarrier_arrive_expect_tx(mbar, nbytes)
                                bulk_copy_to_shared(
                                    smem + L.smem_gate_up + slot * GATE_UP_STAGE_BYTES,
                                    e_gu + Int64(u) * Int64(UNIT_GATE_UP_BYTES),
                                    nbytes,
                                    mbar,
                                    policy,
                                )
                                st_smem_volatile_i32(smem + L.off_gate_up_issued, stage_iter + 1)
                            else:
                                # wait_gate_up_landed
                                gu_slot = stage_iter % L.gate_up_stages
                                gu_par = (stage_iter // L.gate_up_stages) & 1
                                while (mbarrier_test_wait(smem + L.off_gate_up_full + gu_slot * 8, gu_par) == 0) & (
                                    ld_smem_volatile_i32(smem + L.off_gate_up_issued) <= stage_iter + L.gate_up_stages
                                ):
                                    pass
                                dn_slot = stage_iter % DOWN_STAGES
                                if stage_iter >= DOWN_STAGES:
                                    mbarrier_wait(
                                        smem + L.off_down_empty + dn_slot * 8,
                                        ((stage_iter // DOWN_STAGES) - 1) & 1,
                                    )
                                nbytes = units * UNIT_DOWN_BYTES
                                mbar = smem + L.off_down_full + dn_slot * 8
                                mbarrier_arrive_expect_tx(mbar, nbytes)
                                bulk_copy_to_shared(
                                    smem + L.smem_down + dn_slot * DOWN_STAGE_BYTES,
                                    e_dn + Int64(u) * Int64(UNIT_DOWN_BYTES),
                                    nbytes,
                                    mbar,
                                    policy,
                                )
                            u = u + UNITS_PER_STAGE
                            stage_iter = stage_iter + 1
                        s = s + 1
                    if const_expr(self.has_latent_up):
                        if gu_part:
                            mbarrier_arrive_expect_tx(smem + L.off_latent_up_full, up_rows * X_ROW_BYTES)
                            lu_base = latent_up.iterator.toint()
                            t = Int32(0)
                            while t < up_tiles:
                                next_stage = stage_iter + t
                                slot = next_stage % L.gate_up_stages
                                if next_stage >= L.gate_up_stages:
                                    mbarrier_wait(
                                        smem + L.off_gate_up_empty + slot * 8,
                                        ((next_stage // L.gate_up_stages) - 1) & 1,
                                    )
                                st_smem_u32(smem + L.off_latent_up_slot + t * 4, slot)
                                for row in cutlass.range_constexpr(UP_TILE_ROWS):
                                    bulk_copy_to_shared(
                                        smem + L.smem_gate_up + slot * GATE_UP_STAGE_BYTES + row * X_ROW_STRIDE,
                                        lu_base + Int64(((up_tile_begin + t) * UP_TILE_ROWS + row) * HIDDEN_SIZE) * Int64(2),
                                        X_ROW_BYTES,
                                        smem + L.off_latent_up_full,
                                        policy,
                                    )
                                t = t + 1
            elif warp == HELPER_WARP:
                num_segs = ld_smem_u32(smem + L.off_num_segments)
                x_base = x.iterator.toint()
                s = Int32(0)
                while s < num_segs:
                    seg_cnt = ld_smem_u32(smem + L.off_segments + s * 20 + 16)
                    x_buf = s & 1
                    if s >= 2:
                        mbarrier_wait(smem + L.off_x_empty + x_buf * 8, ((s >> 1) - 1) & 1)
                    if lane == 0:
                        mbarrier_arrive_expect_tx(smem + L.off_x_full + x_buf * 8, seg_cnt * X_ROW_BYTES)
                    cute.arch.sync_warp()
                    if lane < seg_cnt:
                        tok_id = ld_smem_u8(smem + L.off_tokens + s * L.segment_tokens + lane)
                        bulk_copy_to_shared_plain(
                            smem + L.smem_x + (x_buf * L.segment_tokens + lane) * X_ROW_STRIDE,
                            x_base + Int64(tok_id * HIDDEN_SIZE) * Int64(2),
                            X_ROW_BYTES,
                            smem + L.off_x_full + x_buf * 8,
                        )
                    s = s + 1
            else:
                if const_expr(self.prefetch_experts > 0):
                    if (warp == IDLE_WARP) & (cta == 0):
                        self.write_expert_history(smem, expert_history.iterator.toint(), topk_ids.iterator.toint(), num_tokens, lane)
            cute.arch.barrier(barrier_id=REGISTER_BARRIER, number_of_threads=THREADS)
            cute.arch.setmaxregister_increase(LAUNCH_REGISTERS)
        else:
            cute.arch.setmaxregister_increase(CONSUMER_REGISTERS)
            cute.arch.barrier_arrive(barrier_id=REGISTER_BARRIER, number_of_threads=THREADS)
            team = warp // TEAM_WARPS
            warp_in_team = warp % TEAM_WARPS
            stage_iter = Int32(0)
            num_segs = ld_smem_u32(smem + L.off_num_segments)
            cur_par = ld_smem_u32(smem + L.off_parity)
            layer_sum = accumulator.iterator.toint() + Int64(cur_par * ACCUMULATOR_ELEMENTS) * Int64(8)
            s = Int32(0)
            while s < num_segs:
                sbase = smem + L.off_segments + s * 20
                seg_e = ld_smem_u32(sbase + 0)
                seg_ub = ld_smem_u32(sbase + 8)
                seg_ue = ld_smem_u32(sbase + 12)
                seg_cnt = ld_smem_u32(sbase + 16)
                gu_mult = gate_up_scale[seg_e]
                dn_mult = down_scale[seg_e]
                buf = s & 1
                mbarrier_wait(smem + L.off_x_full + buf * 8, (s >> 1) & 1)
                if const_expr(self.small_batch):
                    stage_iter = self.run_segment(
                        smem, seg_ub, seg_ue, seg_cnt, s, stage_iter, layer_sum,
                        team, warp_in_team, lane, gu_mult, dn_mult, 1,
                    )
                else:
                    if seg_cnt <= 8:
                        stage_iter = self.run_segment(
                            smem, seg_ub, seg_ue, seg_cnt, s, stage_iter, layer_sum,
                            team, warp_in_team, lane, gu_mult, dn_mult, 1,
                        )
                    else:
                        stage_iter = self.run_segment(
                            smem, seg_ub, seg_ue, seg_cnt, s, stage_iter, layer_sum,
                            team, warp_in_team, lane, gu_mult, dn_mult, 2,
                        )
                cute.arch.sync_warp()
                if lane == 0:
                    mbarrier_arrive(smem + L.off_x_empty + buf * 8)
                s = s + 1
            cute.arch.setmaxregister_decrease(LAUNCH_REGISTERS)

        # ---- grid barrier ----
        cute.arch.sync_threads()
        if thread == 0:
            nw_bytes = ld_smem_u32(smem + L.off_next_weight_bytes)
            if nw_bytes > 0:
                prefetch_to_l2(ld_smem_i64(smem + L.off_next_weight_source), nw_bytes)
            grid_barrier(counters.iterator.toint(), ctas)
        cute.arch.sync_threads()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        # ---- end phase: convert accumulator (and optional fused latent_up + residual) ----
        elements = num_tokens * HIDDEN_SIZE
        cur_par2 = ld_smem_u32(smem + L.off_parity)
        layer_sum2 = accumulator.iterator.toint() + Int64(cur_par2 * ACCUMULATOR_ELEMENTS) * Int64(8)
        if const_expr(not self.has_latent_up):
            self.convert_slice(layer_sum2, expert_output.iterator.toint(), elements, cta, ctas, thread)
        else:
            expert_rows = smem + L.smem_expert_rows
            if num_tokens <= one_barrier_max_tokens:
                pair = thread
                half_el = elements // 2
                while pair < half_el:
                    vx, vy = ld_gmem_cg_v2_i64(layer_sum2 + Int64(pair) * Int64(16))
                    tok = pair // (HIDDEN_SIZE // 2)
                    col = (pair % (HIDDEN_SIZE // 2)) * 2
                    st_smem_u32(expert_rows + tok * X_ROW_STRIDE + col * 2, fixed_point_pair_to_bf16x2(vx, vy))
                    pair = pair + THREADS
            else:
                self.convert_slice(layer_sum2, expert_output.iterator.toint(), elements, cta, ctas, thread)
                cute.arch.sync_threads()
                if thread == 0:
                    grid_barrier(counters.iterator.toint() + Int64(8), ctas)
                cute.arch.sync_threads()
                chunk = thread
                n_chunks = elements // 8
                eo_addr = expert_output.iterator.toint()
                while chunk < n_chunks:
                    tok = chunk // (HIDDEN_SIZE // 8)
                    col = (chunk % (HIDDEN_SIZE // 8)) * 8
                    v0, v1, v2, v3 = ld_gmem_cg_v4_u32(eo_addr + Int64(chunk) * Int64(16))
                    st_smem_v4_u32(expert_rows + tok * X_ROW_STRIDE + col * 2, v0, v1, v2, v3)
                    chunk = chunk + THREADS
            mbarrier_wait(smem + L.off_latent_up_full, Int32(0))
            mbarrier_wait(smem + L.off_residual_full, Int32(0))
            cute.arch.sync_threads()
            self.latent_up_tiles(smem, num_tokens, output.iterator.toint(), up_tile_begin, up_tiles, warp, lane, thread)


# ------------------------------------------------------------------------------------------- compile + launch
@common.kernel_cache
def _compile_dequantize():
    return common.compile(
        DequantizeExperts(),
        common.fake(cutlass.Uint8, (None, EXPERT_BYTES), 16),
        common.fake(Float32, (None,)),
        common.fake(Float32, (None,)),
        common.fake(Int32, (None,)),
        common.fake(cutlass.BFloat16, (None, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE), 8),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE, INTERMEDIATE_SIZE), 8),
        common.fake_stream(),
    )


@common.kernel_cache
def _compile_decode(
    small_batch: bool,
    has_latent_up: bool,
    has_residual: bool,
    prefetch_experts: int,
    use_pdl: bool,
):
    return common.compile(
        Nvfp4MoeDecode(small_batch, has_latent_up, has_residual, prefetch_experts, use_pdl),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE), 8),
        common.fake(Int32, (None, TOP_K), 4),
        common.fake(Float32, (None, TOP_K), 4),
        common.fake(cutlass.Uint8, (None, EXPERT_BYTES), 16),
        common.fake(Float32, (None,)),
        common.fake(Float32, (None,)),
        common.fake(Int64, (None,), 2),
        common.fake(Int64, (None,)),
        common.fake(cutlass.BFloat16, (None,), 8),
        common.fake(cutlass.BFloat16, (None, HIDDEN_SIZE), 8),
        common.fake(cutlass.BFloat16, (None,), 8),
        common.fake(cutlass.BFloat16, (None, MODEL_HIDDEN), 8),
        common.fake(Int32, (LAYER_RECORD_WORDS,)),
        Int32(0),
        Int32(ONE_BARRIER_MAX_TOKENS),
        Int32(132),
        common.fake_stream(),
    )


_DUMMY_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _dummies(device: torch.device) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    if dev not in _DUMMY_CACHE:
        assert not torch.cuda.is_current_stream_capturing(), "allocate NVFP4 dummy buffers before graph capture"
        _DUMMY_CACHE[dev] = {
            "latent_up": torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev),
            "residual": torch.empty((8,), dtype=torch.bfloat16, device=dev),
            "output": torch.empty((1, MODEL_HIDDEN), dtype=torch.bfloat16, device=dev),
            "history": torch.cat(
                [
                    torch.full((HISTORY_EXPERTS,), -1, dtype=torch.int32, device=dev),
                    torch.zeros(NEXT_WEIGHT_WORDS, dtype=torch.int32, device=dev),
                ]
            ),
        }
    return _DUMMY_CACHE[dev]


def dequantize_experts_cute(
    blob: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    experts: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> None:
    assert experts.is_cuda and experts.dtype == torch.int32 and experts.is_contiguous()
    count = experts.numel()
    if count == 0:
        return
    assert w13.dtype == torch.bfloat16 and w13.is_contiguous() and w13.numel() >= count * 2 * INTERMEDIATE_SIZE * HIDDEN_SIZE
    assert w2.dtype == torch.bfloat16 and w2.is_contiguous() and w2.numel() >= count * HIDDEN_SIZE * INTERMEDIATE_SIZE
    _compile_dequantize()(
        blob,
        gate_up_scale,
        down_scale,
        experts,
        w13.view(-1)[: count * 2 * INTERMEDIATE_SIZE * HIDDEN_SIZE].view(count, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE),
        w2.view(-1)[: count * HIDDEN_SIZE * INTERMEDIATE_SIZE].view(count, HIDDEN_SIZE, INTERMEDIATE_SIZE),
    )


def nvfp4_moe_decode_cute(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    blob: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    accumulator: torch.Tensor,
    counters: torch.Tensor,
    expert_output: torch.Tensor,
    latent_up: torch.Tensor | None,
    residual: torch.Tensor | None,
    output: torch.Tensor | None,
    ctas: int,
    *,
    small_batch: bool = False,
    programmatic_launch: bool = True,
    one_barrier_max_tokens: int = ONE_BARRIER_MAX_TOKENS,
    expert_history: torch.Tensor | None = None,
    prefetch_experts: int = 0,
) -> None:
    num_tokens = x.shape[0]
    if num_tokens == 0:
        return
    batch_limit = SMALL_BATCH_MAX_TOKENS if small_batch else MAX_TOKENS
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == HIDDEN_SIZE
    assert x.data_ptr() % 16 == 0, "x must be 16-byte aligned"
    assert topk_ids.device == x.device and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    assert topk_ids.shape == (num_tokens, TOP_K)
    assert topk_weights.device == x.device and topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
    assert topk_weights.shape == (num_tokens, TOP_K)
    assert blob.dtype == torch.uint8 and blob.is_contiguous()
    assert accumulator.dtype == torch.int64 and accumulator.numel() >= 2 * ACCUMULATOR_ELEMENTS
    assert counters.dtype == torch.int64 and counters.numel() >= 2
    assert ctas >= MIN_CTAS and num_tokens <= batch_limit
    assert expert_output.dtype == torch.bfloat16 and expert_output.is_contiguous()
    assert expert_output.numel() >= num_tokens * HIDDEN_SIZE and expert_output.data_ptr() % 16 == 0

    has_latent_up = latent_up is not None
    has_residual = residual is not None
    assert not has_residual or has_latent_up, "a residual goes with latent_up"
    dummies = _dummies(x.device)

    if has_latent_up:
        assert latent_up.dtype == torch.bfloat16 and latent_up.is_contiguous()
        assert latent_up.shape == (MODEL_HIDDEN, HIDDEN_SIZE) and latent_up.data_ptr() % 16 == 0
        assert output is not None and output.dtype == torch.bfloat16 and output.is_contiguous()
        assert output.shape == (num_tokens, MODEL_HIDDEN)
        lu_arg = latent_up
        out_arg = output
        if has_residual:
            assert residual.dtype == torch.bfloat16 and residual.shape == (num_tokens, MODEL_HIDDEN)
            assert residual.stride(1) == 1 and residual.stride(0) % 8 == 0 and residual.data_ptr() % 16 == 0
            res_stride = int(residual.stride(0))
            res_arg = torch.as_strided(residual, (MODEL_HIDDEN,), (1,))
        else:
            res_stride = 0
            res_arg = dummies["residual"]
    else:
        lu_arg = dummies["latent_up"]
        out_arg = dummies["output"]
        res_arg = dummies["residual"]
        res_stride = 0

    if expert_history is not None:
        assert expert_history.device == x.device and expert_history.dtype == torch.int32
        assert expert_history.is_contiguous() and expert_history.numel() == LAYER_RECORD_WORDS
        hist_arg = expert_history
        pe = int(prefetch_experts)
        assert pe in (0, 8, 16)
    else:
        hist_arg = dummies["history"]
        pe = 0

    fn = _compile_decode(small_batch, has_latent_up, has_residual, pe, programmatic_launch)
    fn(
        x,
        topk_ids,
        topk_weights,
        blob,
        gate_up_scale,
        down_scale,
        accumulator,
        counters,
        expert_output.view(-1),
        lu_arg,
        res_arg,
        out_arg,
        hist_arg,
        res_stride,
        int(one_barrier_max_tokens),
        int(ctas),
    )
