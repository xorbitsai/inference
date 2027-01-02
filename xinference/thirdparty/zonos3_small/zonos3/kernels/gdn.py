"""Gated DeltaNet (GDN) mixer kernels: one-launch decode step and the prefill pre/post kernels.

Columns of ``mixed`` (the fused ``in_proj``/``ab_proj`` output, ``[rows, 9264]`` bf16):
``q 1536 | k 1536 | v 3072 | z 3072 | a 24 | b 24``. The first 6144 columns go through a causal
depthwise convolution (k = 4, no bias) followed by SiLU; q and k form 12 key heads, v 24 value heads
of 128; value head ``h`` reads key head ``h // 2``.

Recurrent state per slot (shared by prefill and decode):

* ``state f32[S, 24, 128, 128]``, V-major ``[HV, V, K]`` (the delta-rule pool layout);
* ``ring bf16[S, 4, 6144]``: the last pre-convolution inputs, entry ``p & 3`` holds position ``p``.

Decode (``gdn_step``) runs the convolution, gates, the delta rule and the gated RMSNorm in one launch.
Prefill runs ``gdn_prefill_prep`` -> ``delta_rule_prefill_dsl_sm90`` -> ``gdn_ring_update`` ->
``gdn_norm_gate``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32
from cutlass.cute.nvgpu import cpasync

from . import common

HEAD = 128
QK_HEADS = 12
V_HEADS = 24
QK_DIM = QK_HEADS * HEAD  # 1536
V_DIM = V_HEADS * HEAD  # 3072
CONV_DIM = 2 * QK_DIM + V_DIM  # 6144
Z_OFF = CONV_DIM  # 6144
A_OFF = Z_OFF + V_DIM  # 9216
B_OFF = A_OFF + V_HEADS  # 9240
MIXED = B_OFF + V_HEADS  # 9264
TAPS = 4
SCALE = HEAD**-0.5
L2_EPS = 1e-6
NORM_EPS = 1e-5
SOFTPLUS_THRESHOLD = 20.0

_STATE_PITCH = HEAD + 4  # padded smem row (floats): 16-byte row reads are bank-conflict free
_STEP_THREADS = HEAD
_ROW_THREADS = 256
_ROW_WARPS = _ROW_THREADS // 32


def _fake(dtype, shape, align: int = 16):
    """Fake contiguous tensor; ``None`` (only the leading dim) is symbolic."""
    shape = tuple(cute.sym_int() if s is None else s for s in shape)
    stride, acc = [], 1
    for s in reversed(shape):
        stride.append(acc)
        acc = acc * s if isinstance(s, int) else None
    stride = tuple(reversed(stride))
    assert all(s is not None for s in stride), "only the leading dim may be symbolic"
    return cute.runtime.make_fake_tensor(common.DTYPES[dtype], shape, stride=stride, assumed_align=align)


@cute.jit
def _silu(x: Float32) -> Float32:
    return x / (1.0 + cute.exp(-x))


@cute.jit
def _decay(a: Float32, A_log: Float32, dt_bias: Float32) -> Float32:
    """exp(-exp(A_log) * softplus(a + dt_bias)), softplus threshold 20 (as FLA)."""
    x = a + dt_bias
    sp = x
    if x <= SOFTPLUS_THRESHOLD:
        sp = cute.log(1.0 + cute.exp(x))
    return cute.exp(-cute.exp(A_log) * sp)


@cute.jit
def _block_sum3(a: Float32, b: Float32, c: Float32, scratch: cute.Tensor, num_warps: cutlass.Constexpr[int]):
    """Sum three values over the CTA (``scratch`` = 3 * num_warps floats). Ends with a barrier."""
    lane = cute.arch.lane_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    a = cute.arch.warp_reduction_sum(a)
    b = cute.arch.warp_reduction_sum(b)
    c = cute.arch.warp_reduction_sum(c)
    if lane == 0:
        scratch[warp] = a
        scratch[num_warps + warp] = b
        scratch[2 * num_warps + warp] = c
    cute.arch.barrier()
    sa = Float32(0.0)
    sb = Float32(0.0)
    sc = Float32(0.0)
    for w in cutlass.range_constexpr(num_warps):
        sa += scratch[w]
        sb += scratch[num_warps + w]
        sc += scratch[2 * num_warps + w]
    return sa, sb, sc


class GdnStep:
    """Decode: CTA per (value head, row), 128 threads; thread ``t`` owns V-row ``t`` of the state.

    The state tile is staged in shared memory with ``cp.async`` before the dependency wait. Each thread
    reads its row once for ``S.k`` and ``S.q`` (``o = alpha*(S.q) + v'*(k.q)`` uses the old state), and
    the update ``S <- alpha*S + v' k`` is applied while the tile is written back with coalesced stores.
    """

    @cute.jit
    def __call__(self, mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out,
                 stream: CUstream):
        rows = cute.size(mixed, mode=[0])
        load = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float32, num_bits_per_copy=128)
        thr = cute.make_layout((4, 32), stride=(32, 1))  # a warp moves one 512-byte state row
        tiled_load = cute.make_tiled_copy_tv(load, thr, cute.make_layout((1, 4)))
        smem = (HEAD * _STATE_PITCH + 3 * HEAD + 16) * 4 + 4 * 128
        self.kernel(mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out,
                    tiled_load).launch(
            grid=[V_HEADS, rows, 1], block=[_STEP_THREADS, 1, 1], smem=smem, stream=stream,
            use_pdl=True)

    @cute.kernel
    def kernel(self, mixed: cute.Tensor, pos: cute.Tensor, slots: cute.Tensor, conv_w: cute.Tensor,
               ring: cute.Tensor, A_log: cute.Tensor, dt_bias: cute.Tensor, state: cute.Tensor,
               out_weight: cute.Tensor, out: cute.Tensor, tiled_load: cute.TiledCopy):
        t, _, _ = cute.arch.thread_idx()
        h, b, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        alloc = cutlass.utils.SmemAllocator()
        sS = alloc.allocate_tensor(Float32, cute.make_layout((HEAD, HEAD), stride=(_STATE_PITCH, 1)), 128)
        sQ = alloc.allocate_tensor(Float32, cute.make_layout(HEAD), 128)
        sK = alloc.allocate_tensor(Float32, cute.make_layout(HEAD), 128)
        sV = alloc.allocate_tensor(Float32, cute.make_layout(HEAD), 128)  # v'
        scratch = alloc.allocate_tensor(Float32, cute.make_layout(16), 128)

        # Recurrent state, weights and host-written metadata do not depend on the previous kernel.
        slot = slots[b]
        p = pos[b]
        gS = state[slot, h, None, None]
        thr_load = tiled_load.get_slice(t)
        cute.copy(tiled_load, thr_load.partition_S(gS), thr_load.partition_D(sS))
        cute.arch.cp_async_commit_group()

        kh = h // 2
        cq = kh * HEAD + t
        ck = QK_DIM + cq
        cv = 2 * QK_DIM + h * HEAD + t
        chans = (cq, ck, cv)
        w = cute.make_rmem_tensor(cute.make_layout((3, TAPS), stride=(TAPS, 1)), Float32)
        hist = cute.make_rmem_tensor(cute.make_layout((3, TAPS - 1), stride=(TAPS - 1, 1)), Float32)
        for i in cutlass.range_constexpr(3):
            cute.autovec_copy(cute.local_tile(conv_w, (1, TAPS), (chans[i], 0))[0, None], w[i, None])
            for j in cutlass.range_constexpr(TAPS - 1):
                tp = p - (TAPS - 1) + j
                hv = Float32(0.0)
                if tp >= 0:
                    hv = Float32(ring[slot, tp & 3, chans[i]])
                hist[i, j] = hv
        r_alog = Float32(A_log[h])
        r_dtb = Float32(dt_bias[h])
        r_ow = Float32(out_weight[t])

        cute.arch.griddepcontrol_wait()

        xq = mixed[b, cq]
        xk = mixed[b, ck]
        xv = mixed[b, cv]
        z = Float32(mixed[b, Z_OFF + h * HEAD + t])
        alpha = _decay(Float32(mixed[b, A_OFF + h]), r_alog, r_dtb)
        beta = 1.0 / (1.0 + cute.exp(-Float32(mixed[b, B_OFF + h])))
        e = p & 3
        if h % 2 == 0:  # the two value heads of a key head carry the same q/k inputs
            ring[slot, e, cq] = xq
            ring[slot, e, ck] = xk
        ring[slot, e, cv] = xv

        y = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        cur = (xq, xk, xv)
        for i in cutlass.range_constexpr(3):
            acc = w[i, TAPS - 1] * Float32(cur[i])
            for j in cutlass.range_constexpr(TAPS - 1):
                acc += w[i, j] * hist[i, j]
            y[i] = _silu(acc)
        sq, sk, sqk = _block_sum3(y[0] * y[0], y[1] * y[1], y[0] * y[1], scratch, _STEP_THREADS // 32)
        rq = cute.rsqrt(sq + L2_EPS)
        rk = cute.rsqrt(sk + L2_EPS)
        sQ[t] = y[0] * rq
        sK[t] = y[1] * rk
        kq = sqk * rq * rk

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # Old-state dot products of V-row t: S.k and S.q.
        sr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        kr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        qr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        dk = Float32(0.0)
        dq = Float32(0.0)
        for c in cutlass.range_constexpr(HEAD // 4):
            cute.autovec_copy(cute.local_tile(sS, (1, 4), (t, c))[0, None], sr)
            cute.autovec_copy(cute.local_tile(sK, (4,), (c,)), kr)
            cute.autovec_copy(cute.local_tile(sQ, (4,), (c,)), qr)
            for i in cutlass.range_constexpr(4):
                dk += sr[i] * kr[i]
                dq += sr[i] * qr[i]
        vn = (y[2] - alpha * dk) * beta
        o = (alpha * dq + vn * kq) * SCALE
        sV[t] = vn

        # Gated RMSNorm over the head (the block sum's barrier also publishes v').
        so, _, _ = _block_sum3(o * o, Float32(0.0), Float32(0.0), scratch, _STEP_THREADS // 32)
        res = o * cute.rsqrt(so * (1.0 / HEAD) + NORM_EPS) * r_ow * _silu(z)
        out[b, h * HEAD + t] = res.to(out.element_type)
        cute.arch.griddepcontrol_launch_dependents()

        # S <- alpha*S + v' k, written back row by row (a warp stores one contiguous 512-byte row).
        cute.autovec_copy(cute.local_tile(sK, (4,), (lane,)), kr)
        for it in cutlass.range_constexpr(HEAD // 4):
            r = 4 * it + warp
            cute.autovec_copy(cute.local_tile(sS, (1, 4), (r, lane))[0, None], sr)
            vr = sV[r]
            for i in cutlass.range_constexpr(4):
                sr[i] = alpha * sr[i] + vr * kr[i]
            cute.autovec_copy(sr, cute.local_tile(gS, (1, 4), (r, lane))[0, None])


class GdnPrefillPrep:
    """Prefill: convolution + SiLU, L2-normalised q/k, v, alpha/beta. CTA per row, 8 warps; a warp handles
    one 128-channel head block at a time (blocks 0..11 = q heads, 12..23 = k heads, 24..47 = v heads)."""

    @cute.jit
    def __call__(self, mixed, row_slot, row_pos, row_start, conv_w, ring, A_log, dt_bias, q, k, v, alpha,
                 beta, stream: CUstream):
        rows = cute.size(mixed, mode=[0])
        self.kernel(mixed, row_slot, row_pos, row_start, conv_w, ring, A_log, dt_bias, q, k, v, alpha,
                    beta).launch(grid=[rows, 1, 1], block=[_ROW_THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mixed: cute.Tensor, row_slot: cute.Tensor, row_pos: cute.Tensor, row_start: cute.Tensor,
               conv_w: cute.Tensor, ring: cute.Tensor, A_log: cute.Tensor, dt_bias: cute.Tensor,
               q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, alpha: cute.Tensor, beta: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        slot = row_slot[n]
        p = row_pos[n]
        start = row_start[n]
        r_alog = Float32(0.0)
        r_dtb = Float32(0.0)
        if t < V_HEADS:
            r_alog = Float32(A_log[t])
            r_dtb = Float32(dt_bias[t])

        cute.arch.griddepcontrol_wait()

        if t < V_HEADS:
            alpha[n, t] = _decay(Float32(mixed[n, A_OFF + t]), r_alog, r_dtb)
            beta[n, t] = 1.0 / (1.0 + cute.exp(-Float32(mixed[n, B_OFF + t])))

        w = cute.make_rmem_tensor(cute.make_layout((4, TAPS), stride=(TAPS, 1)), Float32)
        xb = cute.make_rmem_tensor(cute.make_layout(4), mixed.element_type)
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        ob = cute.make_rmem_tensor(cute.make_layout(4), q.element_type)
        for it in cutlass.range_constexpr(CONV_DIM // HEAD // _ROW_WARPS):
            blk = warp + _ROW_WARPS * it
            col = blk * (HEAD // 4) + lane  # index of this lane's 4-channel group
            cute.autovec_copy(cute.local_tile(conv_w, (4, TAPS), (col, 0)), w)
            cute.autovec_copy(cute.local_tile(mixed, (1, 4), (n, col))[0, None], xb)
            for i in cutlass.range_constexpr(4):
                acc[i] = w[i, TAPS - 1] * Float32(xb[i])
            for j in cutlass.range_constexpr(TAPS - 1):
                tp = p - (TAPS - 1) + j
                if tp >= start:
                    cute.autovec_copy(cute.local_tile(mixed, (1, 4), (n - (p - tp), col))[0, None], xb)
                elif tp >= 0:
                    cute.autovec_copy(cute.local_tile(ring, (1, 1, 4), (slot, tp & 3, col))[0, 0, None], xb)
                else:
                    xb.fill(0.0)
                for i in cutlass.range_constexpr(4):
                    acc[i] += w[i, j] * Float32(xb[i])
            ss = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                acc[i] = _silu(acc[i])
                ss += acc[i] * acc[i]
            ss = cute.arch.warp_reduction_sum(ss)
            if blk < 2 * QK_HEADS:
                inv = cute.rsqrt(ss + L2_EPS)
                for i in cutlass.range_constexpr(4):
                    acc[i] = acc[i] * inv
            ob.store(acc.load().to(q.element_type))
            if blk < QK_HEADS:
                cute.autovec_copy(ob, cute.local_tile(q, (1, 1, 4), (n, blk, lane))[0, 0, None])
            elif blk < 2 * QK_HEADS:
                cute.autovec_copy(ob, cute.local_tile(k, (1, 1, 4), (n, blk - QK_HEADS, lane))[0, 0, None])
            else:
                cute.autovec_copy(ob, cute.local_tile(v, (1, 1, 4), (n, blk - 2 * QK_HEADS, lane))[0, 0, None])
        cute.arch.griddepcontrol_launch_dependents()


class GdnRingUpdate:
    """Prefill: rows among the last three positions of their sequence store their inputs in the ring."""

    @cute.jit
    def __call__(self, mixed, row_slot, row_pos, row_end, ring, stream: CUstream):
        rows = cute.size(mixed, mode=[0])
        self.kernel(mixed, row_slot, row_pos, row_end, ring).launch(
            grid=[rows, 1, 1], block=[_ROW_THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mixed: cute.Tensor, row_slot: cute.Tensor, row_pos: cute.Tensor, row_end: cute.Tensor,
               ring: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        n, _, _ = cute.arch.block_idx()
        slot = row_slot[n]
        p = row_pos[n]
        end = row_end[n]
        cute.arch.griddepcontrol_wait()
        if p >= end - (TAPS - 1):
            buf = cute.make_rmem_tensor(cute.make_layout(8), mixed.element_type)
            for it in cutlass.range_constexpr(CONV_DIM // 8 // _ROW_THREADS):
                col = t + _ROW_THREADS * it
                cute.autovec_copy(cute.local_tile(mixed, (1, 8), (n, col))[0, None], buf)
                cute.autovec_copy(buf, cute.local_tile(ring, (1, 1, 8), (slot, p & 3, col))[0, 0, None])
        cute.arch.griddepcontrol_launch_dependents()


class GdnNormGate:
    """Prefill: ``out = o * rsqrt(mean(o^2) + 1e-5) * out_weight * silu(z)`` per value head. CTA per row."""

    @cute.jit
    def __call__(self, o, mixed, out_weight, out, stream: CUstream):
        rows = cute.size(o, mode=[0])
        self.kernel(o, mixed, out_weight, out).launch(
            grid=[rows, 1, 1], block=[_ROW_THREADS, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, o: cute.Tensor, mixed: cute.Tensor, out_weight: cute.Tensor, out: cute.Tensor):
        n, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        ow = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        cute.autovec_copy(cute.local_tile(out_weight, (4,), (lane,)), ow)
        cute.arch.griddepcontrol_wait()
        ob = cute.make_rmem_tensor(cute.make_layout(4), o.element_type)
        zb = cute.make_rmem_tensor(cute.make_layout(4), mixed.element_type)
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        res = cute.make_rmem_tensor(cute.make_layout(4), out.element_type)
        for it in cutlass.range_constexpr(V_HEADS // _ROW_WARPS):
            h = warp + _ROW_WARPS * it
            col = h * (HEAD // 4) + lane
            cute.autovec_copy(cute.local_tile(o, (1, 1, 4), (n, h, lane))[0, 0, None], ob)
            cute.autovec_copy(cute.local_tile(mixed, (1, 4), (n, Z_OFF // 4 + col))[0, None], zb)
            ss = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                acc[i] = Float32(ob[i])
                ss += acc[i] * acc[i]
            ss = cute.arch.warp_reduction_sum(ss)
            r = cute.rsqrt(ss * (1.0 / HEAD) + NORM_EPS)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] * r * ow[i] * _silu(Float32(zb[i]))
            res.store(acc.load().to(out.element_type))
            cute.autovec_copy(res, cute.local_tile(out, (1, 4), (n, col))[0, None])
        cute.arch.griddepcontrol_launch_dependents()


def _rows_fake(*shape):
    return _fake(torch.bfloat16, (None, *shape))


def _i32():
    return _fake(torch.int32, (None,), 4)


@common.kernel_cache
def _compile_step():
    return common.compile(
        GdnStep(), _rows_fake(MIXED), _i32(), _i32(),
        _fake(torch.float32, (CONV_DIM, TAPS)), _fake(torch.bfloat16, (None, TAPS, CONV_DIM)),
        _fake(torch.float32, (V_HEADS,)), _fake(torch.float32, (V_HEADS,)),
        _fake(torch.float32, (None, V_HEADS, HEAD, HEAD)), _fake(torch.float32, (HEAD,)),
        _rows_fake(V_DIM), common.fake_stream(),
    )


@common.kernel_cache
def _compile_prep():
    return common.compile(
        GdnPrefillPrep(), _rows_fake(MIXED), _i32(), _i32(), _i32(),
        _fake(torch.float32, (CONV_DIM, TAPS)), _fake(torch.bfloat16, (None, TAPS, CONV_DIM)),
        _fake(torch.float32, (V_HEADS,)), _fake(torch.float32, (V_HEADS,)),
        _rows_fake(QK_HEADS, HEAD), _rows_fake(QK_HEADS, HEAD), _rows_fake(V_HEADS, HEAD),
        _fake(torch.float32, (None, V_HEADS)), _fake(torch.float32, (None, V_HEADS)), common.fake_stream(),
    )


@common.kernel_cache
def _compile_ring_update():
    return common.compile(
        GdnRingUpdate(), _rows_fake(MIXED), _i32(), _i32(), _i32(),
        _fake(torch.bfloat16, (None, TAPS, CONV_DIM)), common.fake_stream(),
    )


@common.kernel_cache
def _compile_norm_gate():
    return common.compile(
        GdnNormGate(), _rows_fake(V_HEADS, HEAD), _rows_fake(MIXED), _fake(torch.float32, (HEAD,)),
        _rows_fake(V_DIM), common.fake_stream(),
    )


def _check(x: torch.Tensor, dtype: torch.dtype, shape: tuple, name: str):
    if x.dtype != dtype or tuple(x.shape) != shape or not x.is_contiguous():
        raise ValueError(f"{name}: expected contiguous {dtype} {shape}, got {x.dtype} {tuple(x.shape)}")


def _check_weights(conv_w, ring, A_log, dt_bias):
    _check(conv_w, torch.float32, (CONV_DIM, TAPS), "conv_w")
    _check(ring, torch.bfloat16, (ring.shape[0], TAPS, CONV_DIM), "ring")
    _check(A_log, torch.float32, (V_HEADS,), "A_log")
    _check(dt_bias, torch.float32, (V_HEADS,), "dt_bias")


def gdn_step(mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out):
    """One decode step of a GDN layer for ``B`` rows (distinct slots).

    ``mixed bf16[B,9264]``, ``pos i32[B]`` (position of the row in its sequence), ``slots i32[B]``,
    ``conv_w f32[6144,4]``, ``ring bf16[S,4,6144]`` and ``state f32[S,24,128,128]`` (both updated in
    place), ``A_log``, ``dt_bias f32[24]``, ``out_weight f32[128]``; writes ``out bf16[B,3072]``.
    """
    b = mixed.shape[0]
    _check(mixed, torch.bfloat16, (b, MIXED), "mixed")
    _check(pos, torch.int32, (b,), "pos")
    _check(slots, torch.int32, (b,), "slots")
    _check_weights(conv_w, ring, A_log, dt_bias)
    _check(state, torch.float32, (ring.shape[0], V_HEADS, HEAD, HEAD), "state")
    _check(out_weight, torch.float32, (HEAD,), "out_weight")
    _check(out, torch.bfloat16, (b, V_DIM), "out")
    _compile_step()(mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out)
    return out


def gdn_prefill_prep(mixed, row_slot, row_pos, row_start, conv_w, ring, A_log, dt_bias, q, k, v, alpha, beta):
    """Inputs of the delta rule for ``N`` packed prefill rows (each sequence's rows contiguous, in order).

    Per row: ``row_slot``, ``row_pos`` (position in the sequence), ``row_start`` (position of the sequence's
    first row in this call), all ``i32[N]``; convolution taps before ``row_start`` come from ``ring``.
    Writes ``q, k bf16[N,12,128]`` (L2-normalised), ``v bf16[N,24,128]``, ``alpha`` (decay multiplier)
    and ``beta`` ``f32[N,24]``.
    """
    n = mixed.shape[0]
    _check(mixed, torch.bfloat16, (n, MIXED), "mixed")
    for x, name in ((row_slot, "row_slot"), (row_pos, "row_pos"), (row_start, "row_start")):
        _check(x, torch.int32, (n,), name)
    _check_weights(conv_w, ring, A_log, dt_bias)
    _check(q, torch.bfloat16, (n, QK_HEADS, HEAD), "q")
    _check(k, torch.bfloat16, (n, QK_HEADS, HEAD), "k")
    _check(v, torch.bfloat16, (n, V_HEADS, HEAD), "v")
    _check(alpha, torch.float32, (n, V_HEADS), "alpha")
    _check(beta, torch.float32, (n, V_HEADS), "beta")
    _compile_prep()(mixed, row_slot, row_pos, row_start, conv_w, ring, A_log, dt_bias, q, k, v, alpha, beta)


def gdn_ring_update(mixed, row_slot, row_pos, row_end, ring):
    """After ``gdn_prefill_prep``: rows with ``row_pos >= row_end - 3`` store their convolution inputs at
    ``ring[slot, pos & 3]`` (``row_end i32[N]`` = one past the sequence's last position in this call)."""
    n = mixed.shape[0]
    _check(mixed, torch.bfloat16, (n, MIXED), "mixed")
    for x, name in ((row_slot, "row_slot"), (row_pos, "row_pos"), (row_end, "row_end")):
        _check(x, torch.int32, (n,), name)
    _check(ring, torch.bfloat16, (ring.shape[0], TAPS, CONV_DIM), "ring")
    _compile_ring_update()(mixed, row_slot, row_pos, row_end, ring)


def gdn_norm_gate(o, mixed, out_weight, out):
    """Gated RMSNorm of the delta-rule output ``o bf16[N,24,128]`` with ``z`` from ``mixed``; writes
    ``out bf16[N,3072]``."""
    n = o.shape[0]
    _check(o, torch.bfloat16, (n, V_HEADS, HEAD), "o")
    _check(mixed, torch.bfloat16, (n, MIXED), "mixed")
    _check(out_weight, torch.float32, (HEAD,), "out_weight")
    _check(out, torch.bfloat16, (n, V_DIM), "out")
    _compile_norm_gate()(o, mixed, out_weight, out)
