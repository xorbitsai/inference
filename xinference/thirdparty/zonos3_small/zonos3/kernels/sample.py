"""Token sampling (``sample``) and the audio repetition window update (``recent_push``).

``sample`` follows the pipeline of vLLM-Omni's Zonos3 sampler (``apply_repetition_penalty`` + ``sample_codes`` in
``vllm_omni/model_executor/models/zonos3/sampling.py``, as driven by ``zonos3_talker.py``), one CTA per (row, column):

1. ``x = 15·tanh(logit/15)`` in fp32 (the head's soft cap);
2. masked ids → −inf: audio ids ``>= 4097`` (pad) always and EOA (4096) where ``allow_eoa == 0``; text ids whose bit is
   clear in ``mask_bits[mask_id[m]]`` (``mask_id < 0`` = no mask);
3. audio codebooks 0–5: repetition penalty on every distinct code ``0 <= id < 4096`` of the row's ``recent`` window
   (−1 entries ignored): ``x > 0 → x / penalty`` else ``x · penalty``, once per distinct id;
4. ``temperature <= 0`` → arg-max of ``x`` (lowest index on ties);
5. else ``y = x / max(temperature, 1e-8)``; the ``K = min(top_k if top_k > 0 else 128, 128)`` largest ``y`` (ties to
   the lowest index) sorted descending; softmax over them; top-p by the mass-before rule (a candidate is kept while
   the probability mass before it is ``<= top_p``; the first is always kept); inverse-CDF draw with ``u`` over the kept
   candidates in sorted order (the first candidate whose inclusive cumulative kept mass exceeds ``u·Σ kept``);
6. ``force >= 0`` overrides everything.

Intentional difference from vLLM-Omni: the candidate set is capped at the 128 highest values (vLLM-Omni takes
``top_k <= 0`` as the whole vocabulary). The draw is an inverse CDF on a caller-supplied uniform instead of
``torch.multinomial``, so results do not depend on batch composition.

Top-K selection is exact: a lower bound ``tau`` = K-th largest of 256 group maxima of order-preserving int32 keys
leaves typically 1–2·K candidates (keys >= tau), which are ranked directly by counting; when ties leave more than one
candidate per thread, a 4-pass radix select finds the K-th largest key and the lowest-index ties are taken. quack's
``bitonic_topk`` is not used: it packs the column index into the low mantissa bits of the fp32 value, which truncates
the values (13 bits for the audio vocabulary, 16 for text) and changes which candidates are kept and in which order.
CTA size: 256 threads for audio, 1024 for text (one row's 41088 logits spread over four times more threads; at most
16 text CTAs run per call).

``recent_push`` shifts a slot's 96-row window by one and appends codebooks 0–5 of the sampled audio row (codes
``>= 4096`` stored as −1). It is a separate launch so that every column CTA of ``sample`` has read the window first.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from quack.utils import warp_prefix_sum

from . import common

MAX_CANDIDATES = 128
GROUPS = 256          # per-group maxima ranked for the radix-select lower bound (= radix bins)
WINDOW = 96
PENALTY_CODEBOOKS = 6
SOFTCAP = 15.0
MIN_TEMPERATURE = 1e-8
_INT_MIN = -(2**31)


class SampleSpec(NamedTuple):
    columns: int      # C: codebooks sampled per row
    vocab: int        # V: logits per column
    valid: int        # ids >= valid are never sampled
    eoa: int          # id masked where allow_eoa == 0 and the penalty's code bound (-1: none)
    penalty: bool     # repetition penalty on columns < PENALTY_CODEBOOKS
    use_mask: bool    # vocabulary mask rows
    threads: int      # CTA size
    vec: int          # logits per vector load (row starts are vec-aligned)


AUDIO = SampleSpec(columns=10, vocab=4098, valid=4097, eoa=4096, penalty=True, use_mask=False, threads=256, vec=2)
TEXT = SampleSpec(columns=1, vocab=41088, valid=41088, eoa=-1, penalty=False, use_mask=True, threads=1024, vec=8)


@dsl_user_op
def _f2i(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.bitcast(T.i32(), Float32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def _i2f(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.bitcast(T.f32(), Int32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@cute.jit
def _order_key(bits: Int32) -> Int32:
    """Signed-int key with the order of the float whose bits these are (involution)."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


@cute.jit
def _block_scan(val: Int32, buf: cute.Tensor, lane: Int32, warp: Int32, warps: cutlass.Constexpr):
    """(inclusive prefix sum over the CTA in thread order, CTA total); one barrier. ``buf`` holds one Int32 per warp;
    back-to-back scans must alternate buffers."""
    incl = warp_prefix_sum(val, lane)
    if lane == 31:
        buf[warp] = incl
    cute.arch.sync_threads()
    total = Int32(0)
    for w in cutlass.range_constexpr(warps):
        x = buf[w]
        if w < warp:
            incl += x
        total += x
    return incl, total


@cute.jit
def _count_ge(gmax: cute.Tensor, mine: Int32, part: Int32, share: cutlass.Constexpr) -> Int32:
    """#{g : gmax[g] >= mine}, counted by ``share`` adjacent lanes with 16-byte loads, returned on all of them."""
    gv = cute.zipped_divide(gmax, (4,))
    r4 = cute.make_rmem_tensor((4,), Int32)
    cnt = Int32(0)
    for q in cutlass.range_constexpr(GROUPS // 4 // share):
        cute.autovec_copy(gv[None, part + q * share], r4)
        for j in cutlass.range_constexpr(4):
            if r4[j] >= mine:
                cnt += 1
    for o in cutlass.range_constexpr(int(math.log2(share))):
        cnt += cute.arch.shuffle_sync_bfly(cnt, offset=1 << o)
    return cnt


@cute.jit
def _count_greater(items: cute.Tensor, n: Int32, mine: Int64) -> Int32:
    r = Int32(0)
    for s in cutlass.range(n, unroll=4):
        if items[s] > mine:
            r += 1
    return r


@cute.jit
def _capped(logit: Float32) -> Float32:
    return Float32(SOFTCAP) * cute.math.tanh(logit / Float32(SOFTCAP))


@cute.jit
def _key(x: Float32, temp: Float32, tdiv: Float32) -> Int32:
    y = x
    if temp > Float32(0.0):
        y = x / tdiv
    y = y + Float32(0.0)  # -0 -> +0, so that zeros tie as in torch
    return _order_key(_f2i(y))


@cute.jit
def _pack(key: Int32, index: Int32, vocab: cutlass.Constexpr) -> Int64:
    """Unique 64-bit sort key: larger value first, then lower index first."""
    return (Int64(key) << 32) | Int64(vocab - 1 - index)


class Sample:
    def __init__(self, spec: SampleSpec, indexed: bool, apply_softcap: bool = True):
        self.spec = spec
        self.indexed = indexed
        self.apply_softcap = apply_softcap
        self.threads = spec.threads
        self.warps = spec.threads // 32
        assert spec.vocab % spec.vec == 0 and spec.threads % GROUPS == 0 and spec.threads >= MAX_CANDIDATES
        self.nvec = spec.vocab // spec.vec
        self.load_iters = -(-self.nvec // spec.threads)

    @cute.jit
    def __call__(self, logits, u, temperature, top_k, top_p, penalty, recent, recent_slots, allow_eoa, force,
                 mask_bits, mask_id, out, stream):
        self.kernel(logits, u, temperature, top_k, top_p, penalty, recent, recent_slots, allow_eoa, force,
                    mask_bits, mask_id, out).launch(
            grid=[self.spec.columns, logits.shape[0], 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, logits: cute.Tensor, u: cute.Tensor, temperature: cute.Tensor, top_k: cute.Tensor,
               top_p: cute.Tensor, penalty: cute.Tensor, recent: cute.Tensor, recent_slots: cute.Tensor,
               allow_eoa: cute.Tensor, force: cute.Tensor, mask_bits: cute.Tensor, mask_id: cute.Tensor,
               out: cute.Tensor):
        spec = self.spec
        V: cutlass.Constexpr = spec.vocab
        W: cutlass.Constexpr = spec.vec
        NT: cutlass.Constexpr = self.threads
        NI: cutlass.Constexpr = self.load_iters
        NV: cutlass.Constexpr = self.nvec
        G: cutlass.Constexpr = NT // GROUPS  # lanes per group maximum
        CAP: cutlass.Constexpr = NT          # candidates ranked directly (one per thread)
        tidx, _, _ = cute.arch.thread_idx()
        c, m, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(V), byte_alignment=16)  # order keys
        gmax = smem.allocate_tensor(Int32, cute.make_layout(GROUPS), byte_alignment=16)
        hist = smem.allocate_tensor(Int32, cute.make_layout(GROUPS), byte_alignment=16)
        cand = smem.allocate_tensor(Int64, cute.make_layout(CAP), byte_alignment=16)
        sval = smem.allocate_tensor(Float32, cute.make_layout(MAX_CANDIDATES), byte_alignment=16)
        sidx = smem.allocate_tensor(Int32, cute.make_layout(MAX_CANDIDATES), byte_alignment=16)
        rid = smem.allocate_tensor(Int32, cute.make_layout(WINDOW), byte_alignment=16)
        owner = smem.allocate_tensor(Int32, cute.make_layout(max(spec.eoa, 1)), byte_alignment=16)
        wsum = smem.allocate_tensor(Int32, cute.make_layout((2, self.warps), stride=(self.warps, 1)),
                                    byte_alignment=16)
        scal = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)  # tau, digit, remaining, count
        bvec = cute.zipped_divide(buf, (W,))  # thread `t` owns the key vectors t + it·NT

        in_dtype = cutlass.BFloat16 if self.apply_softcap else cutlass.Float32
        in_bits = 16 if self.apply_softcap else 32
        ld = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), in_dtype, num_bits_per_copy=W * in_bits,
                                 load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS)
        frag = cute.make_rmem_tensor((W, NI), in_dtype)
        words = cute.make_rmem_tensor((NI,), Int32)
        rk = cute.make_rmem_tensor((W,), Int32)

        cute.arch.griddepcontrol_wait()
        forced = force[m, c]
        if forced >= 0:
            if tidx == 0:
                out[m, c] = forced
        else:
            # Issue every logits load first (one memory latency per CTA).
            row = cute.zipped_divide(logits[m, c, None], (W,))
            mrow = Int32(-1)
            if const_expr(spec.use_mask):
                mrow = mask_id[m]
            for it in cutlass.range_constexpr(NI):
                v = tidx + it * NT
                if v < NV:
                    cute.copy(ld, row[None, v], frag[None, it])
                    if const_expr(spec.use_mask):
                        if mrow >= 0:
                            words[it] = mask_bits[mrow, (v * W) >> 5]
            if const_expr(spec.penalty):
                if tidx < WINDOW:
                    rrow = m
                    if const_expr(self.indexed):
                        rrow = recent_slots[m]
                    code = Int32(-1)
                    if c < PENALTY_CODEBOOKS:
                        code = recent[rrow, tidx, c]
                    rid[tidx] = code
                    if code >= 0:
                        if code < spec.eoa:
                            owner[code] = Int32(WINDOW)
            temp = temperature[m]
            kk = Int32(MAX_CANDIDATES)
            tk = top_k[m]
            if tk > 0:
                kk = cutlass.min(tk, Int32(MAX_CANDIDATES))
            if temp <= Float32(0.0):
                kk = Int32(1)
            tdiv = cutlass.max(temp, Float32(MIN_TEMPERATURE))
            neg_inf = Float32(-math.inf)
            eoa_blocked = Int32(0)
            if const_expr(spec.eoa >= 0):
                if allow_eoa[m, c] == 0:
                    eoa_blocked = Int32(1)
            if tidx == 0:
                scal[0] = Int32(_INT_MIN)
                scal[3] = Int32(0)

            # Soft cap, masks, temperature -> order keys in shared memory; per-thread maximum.
            my_max = Int32(_INT_MIN)
            for it in cutlass.range_constexpr(NI):
                v = tidx + it * NT
                if v < NV:
                    for e in cutlass.range_constexpr(W):
                        i = v * W + e
                        raw_x = frag[e, it].to(Float32)
                        x = _capped(raw_x) if const_expr(self.apply_softcap) else raw_x
                        if const_expr(spec.valid < V):
                            if i >= spec.valid:
                                x = neg_inf
                        if const_expr(spec.eoa >= 0):
                            if i == spec.eoa:
                                if eoa_blocked != 0:
                                    x = neg_inf
                        if const_expr(spec.use_mask):
                            if mrow >= 0:
                                if ((words[it] >> (i & 31)) & 1) == 0:
                                    x = neg_inf
                        key = _key(x, temp, tdiv)
                        rk[e] = key
                        my_max = cutlass.max(my_max, key)
                    cute.autovec_copy(rk, bvec[None, v])
            cute.arch.sync_threads()

            # Repetition penalty, once per distinct code of the window (the lowest window row holding a code applies
            # it); the penalised entries' keys are recomputed from their logits, then the maxima.
            if const_expr(spec.penalty):
                if c < PENALTY_CODEBOOKS:
                    code = Int32(-1)
                    if tidx < WINDOW:
                        code = rid[tidx]
                        if code >= spec.eoa:
                            code = Int32(-1)
                        if code >= 0:
                            cute.arch.atomic_min(owner.iterator + code, Int32(tidx))
                    cute.arch.sync_threads()
                    if code >= 0:
                        if owner[code] == tidx:
                            raw_x = logits[m, c, code].to(Float32)
                            x = _capped(raw_x) if const_expr(self.apply_softcap) else raw_x
                            p = penalty[m]
                            if x > Float32(0.0):
                                x = x / p
                            else:
                                x = x * p
                            buf[code] = _key(x, temp, tdiv)
                    cute.arch.sync_threads()
                    my_max = Int32(_INT_MIN)
                    for it in cutlass.range_constexpr(NI):
                        v = tidx + it * NT
                        if v < NV:
                            cute.autovec_copy(bvec[None, v], rk)
                            for e in cutlass.range_constexpr(W):
                                my_max = cutlass.max(my_max, rk[e])

            # tau = K-th largest of the GROUPS group maxima: at least K keys are >= tau.
            for o in cutlass.range_constexpr(int(math.log2(G))):
                my_max = cutlass.max(my_max, cute.arch.shuffle_sync_bfly(my_max, offset=1 << o))
            if tidx % G == 0:
                gmax[tidx // G] = my_max
            cute.arch.sync_threads()
            cnt = _count_ge(gmax, my_max, tidx % G, G)
            if tidx % G == 0:
                if cnt >= kk:
                    cute.arch.atomic_max(scal.iterator, my_max)
            cute.arch.sync_threads()
            tau = scal[0]

            # Candidates = keys >= tau, compacted in index order.
            n_ge = Int32(0)
            for it in cutlass.range_constexpr(NI):
                v = tidx + it * NT
                if v < NV:
                    cute.autovec_copy(bvec[None, v], rk)
                    for e in cutlass.range_constexpr(W):
                        if rk[e] >= tau:
                            n_ge += 1
            incl, total = _block_scan(n_ge, wsum[0, None], lane, warp, self.warps)
            if total <= CAP:
                off = incl - n_ge
                for it in cutlass.range_constexpr(NI):
                    v = tidx + it * NT
                    if v < NV:
                        cute.autovec_copy(bvec[None, v], rk)
                        for e in cutlass.range_constexpr(W):
                            if rk[e] >= tau:
                                cand[off] = _pack(rk[e], v * W + e, V)
                                off += 1
            else:
                # Too many (ties): radix select of the K-th largest key among keys >= tau (8-bit digits, most
                # significant first), then the keys above it and the lowest-index keys equal to it.
                prefix = Int32(0)
                rem = kk
                for p in cutlass.range_constexpr(4):
                    shift = 24 - 8 * p
                    pmask = (0xFFFFFFFF << (32 - 8 * p)) & 0xFFFFFFFF if p else 0
                    pmask = pmask - (1 << 32) if pmask >= 1 << 31 else pmask
                    if tidx < GROUPS:
                        hist[tidx] = Int32(0)
                    cute.arch.sync_threads()
                    for it in cutlass.range_constexpr(NI):
                        v = tidx + it * NT
                        if v < NV:
                            cute.autovec_copy(bvec[None, v], rk)
                            for e in cutlass.range_constexpr(W):
                                key = rk[e]
                                if key >= tau:
                                    ukey = key ^ Int32(_INT_MIN)
                                    if (ukey & Int32(pmask)) == prefix:
                                        cute.arch.atomic_add(hist.iterator + ((ukey >> shift) & 0xFF), Int32(1))
                    cute.arch.sync_threads()
                    b = GROUPS - 1 - tidx
                    h = Int32(0)
                    if tidx < GROUPS:
                        h = hist[b]
                    hi, _ = _block_scan(h, wsum[0, None], lane, warp, self.warps)
                    if hi - h < rem:
                        if hi >= rem:
                            scal[1] = b
                            scal[2] = rem - (hi - h)
                    cute.arch.sync_threads()
                    prefix = prefix | (scal[1] << shift)
                    rem = scal[2]
                thr = prefix ^ Int32(_INT_MIN)  # the K-th largest key; take the `rem` lowest-index keys equal to it
                seen = Int32(0)  # keys == thr in earlier load iterations (whole CTA)
                for it in cutlass.range_constexpr(NI):
                    v = tidx + it * NT
                    n_eq = Int32(0)
                    if v < NV:
                        cute.autovec_copy(bvec[None, v], rk)
                        for e in cutlass.range_constexpr(W):
                            if rk[e] == thr:
                                n_eq += 1
                    ei, et = _block_scan(n_eq, wsum[(it + 1) % 2, None], lane, warp, self.warps)
                    eq_rank = seen + ei - n_eq
                    if v < NV:
                        for e in cutlass.range_constexpr(W):
                            key = rk[e]
                            if key >= thr:
                                take = Int32(1)
                                if key == thr:
                                    if eq_rank >= rem:
                                        take = Int32(0)
                                    eq_rank += 1
                                if take != 0:
                                    slot = cute.arch.atomic_add(scal.iterator + 3, Int32(1))
                                    cand[slot] = _pack(key, v * W + e, V)
                    seen += et
                total = kk
            cute.arch.sync_threads()

            # Rank the candidates (unique keys); the K best land sorted in sval/sidx.
            if tidx < total:
                me = cand[tidx]
                r = _count_greater(cand, total, me)
                if r < kk:
                    sval[r] = _i2f(_order_key(Int32(me >> 32)))
                    sidx[r] = Int32(V - 1) - Int32(me & Int64(0xFFFFFFFF))
            cute.arch.sync_threads()

            # Softmax, top-p and inverse-CDF draw on warp 0; lane l holds sorted candidates 4l..4l+3.
            if warp == 0:
                top = sval[0]
                ev = cute.make_rmem_tensor((4,), Float32)
                local = Float32(0.0)
                for q in cutlass.range_constexpr(4):
                    pos = lane * 4 + q
                    e = Float32(0.0)
                    if pos < kk:
                        e = cute.math.exp(sval[pos] - top)
                    ev[q] = e
                    local += e
                denom = cute.arch.warp_reduction_sum(local)
                run = Float32(0.0)
                for q in cutlass.range_constexpr(4):
                    ev[q] = ev[q] / denom
                    run += ev[q]
                cum = warp_prefix_sum(run, lane) - run  # mass of earlier lanes
                p_top = top_p[m]
                kept = Float32(0.0)
                for q in cutlass.range_constexpr(4):
                    pos = lane * 4 + q
                    pr = ev[q]
                    cum = cum + pr
                    keep = Int32(0)
                    if pos < kk:
                        if pos == 0:
                            keep = Int32(1)
                        if cum - pr <= p_top:  # mass before, computed as vLLM-Omni does (cumsum - p)
                            keep = Int32(1)
                    if keep == 0:
                        ev[q] = Float32(0.0)
                    kept += ev[q]
                kept_total = cute.arch.warp_reduction_sum(kept)
                target = u[m, c] * kept_total
                run2 = warp_prefix_sum(kept, lane) - kept
                found = Int32(MAX_CANDIDATES)
                last = Int32(-1)
                for q in cutlass.range_constexpr(4):
                    pos = lane * 4 + q
                    run2 = run2 + ev[q]
                    if ev[q] > Float32(0.0):
                        last = pos
                        if run2 > target:
                            found = cutlass.min(found, pos)
                found = cute.arch.warp_reduction(found, lambda a, b: cutlass.min(a, b))
                last = cute.arch.warp_reduction(last, lambda a, b: cutlass.max(a, b))
                if found == MAX_CANDIDATES:
                    found = cutlass.max(last, Int32(0))
                if lane == 0:
                    out[m, c] = Int64(sidx[found])
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_sample(spec: SampleSpec, indexed: bool, apply_softcap: bool = True):
    i32, f32 = cutlass.Int32, cutlass.Float32
    C = spec.columns
    in_dtype = cutlass.BFloat16 if apply_softcap else cutlass.Float32
    return common.compile(
        Sample(spec, indexed, apply_softcap),
        common.fake(in_dtype, (None, C, spec.vocab), spec.vec),
        common.fake(f32, (None, C)),
        common.fake(f32, (None,)),
        common.fake(i32, (None,)),
        common.fake(f32, (None,)),
        common.fake(f32, (None,)),
        common.fake(i32, (None, WINDOW, PENALTY_CODEBOOKS)),
        common.fake(i32, (None,)),
        common.fake(cutlass.Uint8, (None, C)),
        common.fake(cutlass.Int64, (None, C)),
        common.fake(i32, (None, None)),
        common.fake(i32, (None,)),
        common.fake(cutlass.Int64, (None, C)),
        common.fake_stream(),
    )


def sample(logits: torch.Tensor, u: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor,
           top_p: torch.Tensor, penalty: torch.Tensor, recent: torch.Tensor, allow_eoa: torch.Tensor,
           force: torch.Tensor, mask_bits: torch.Tensor, mask_id: torch.Tensor, out: torch.Tensor,
           recent_slots: torch.Tensor | None = None, *, apply_softcap: bool = True) -> torch.Tensor:
    """Sample ``out i64[M,C]`` from ``logits bf16[M,C,V]`` (or ``fp32[M,C,V]`` when ``apply_softcap=False``,
    for already soft-capped/guided logits; module docstring for the pipeline).

    The variant follows ``logits``: ``[M,10,4098]`` audio, ``[M,1,41088]`` text. Per row: ``u f32[M,C]`` uniforms in
    [0,1), ``temperature f32[M]``, ``top_k i32[M]`` (``<= 0``: 128), ``top_p f32[M]``, ``penalty f32[M]``,
    ``allow_eoa u8[M,C]``, ``force i64[M,C]`` (``>= 0`` overrides), ``mask_id i32[M]`` (row of ``mask_bits``,
    ``-1`` = none). ``recent i32[M,96,6]`` is the window of row ``m``; with ``recent_slots i32[M]`` it is instead the
    slot pool ``[S,96,6]`` read at ``recent_slots[m]``. ``mask_bits u32|i32[R, ceil(V/32)]`` (``pack_mask_bits``).
    Arguments a variant does not use (text: ``penalty``, ``recent``, ``allow_eoa``; audio: ``mask_bits``,
    ``mask_id``) are still passed (any tensor of the documented dtype) and never read.
    """
    m, c, v = logits.shape
    spec = AUDIO if (c, v) == (AUDIO.columns, AUDIO.vocab) else TEXT
    assert (c, v) == (spec.columns, spec.vocab), f"no sample variant for logits {tuple(logits.shape)}"
    expected_dtype = torch.bfloat16 if apply_softcap else torch.float32
    elem_bytes = 2 if apply_softcap else 4
    assert logits.dtype == expected_dtype and logits.is_contiguous()
    assert logits.data_ptr() % (elem_bytes * spec.vec) == 0, "logits rows must start vector-aligned"
    assert u.dtype == torch.float32 and u.shape == (m, c)
    assert temperature.dtype == top_p.dtype == penalty.dtype == torch.float32 and top_k.dtype == torch.int32
    assert temperature.shape == top_k.shape == top_p.shape == penalty.shape == mask_id.shape == (m,)
    assert recent.dtype == torch.int32 and recent.shape[1:] == (WINDOW, PENALTY_CODEBOOKS)
    assert allow_eoa.dtype == torch.uint8 and allow_eoa.shape == (m, c)
    assert force.dtype == out.dtype == torch.int64 and force.shape == out.shape == (m, c)
    assert mask_bits.dtype in (torch.uint32, torch.int32) and mask_bits.dim() == 2 and mask_id.dtype == torch.int32
    if spec.use_mask:
        assert mask_bits.shape[1] == -(-v // 32)
    if recent_slots is None:
        assert not spec.penalty or recent.shape[0] == m
        slots_arg = mask_id
    else:
        assert recent_slots.dtype == torch.int32 and recent_slots.shape == (m,)
        slots_arg = recent_slots
    if m:
        _compile_sample(spec, recent_slots is not None, apply_softcap)(
            logits, u, temperature, top_k, top_p, penalty, recent, slots_arg, allow_eoa, force,
            mask_bits.view(torch.int32), mask_id, out,
        )
    return out


# ------------------------------------------------------------------------------------------- recent_push
class RecentPush:
    """``recent[s] = recent[s, 1:] ⊕ row[:6]`` (codes >= ``eoa`` stored as -1) for ``s = slots[m]``; CTA per row."""

    def __init__(self, eoa: int):
        self.eoa = eoa
        self.threads = WINDOW * PENALTY_CODEBOOKS

    @cute.jit
    def __call__(self, recent, slots, rows, stream):
        self.kernel(recent, slots, rows).launch(
            grid=[rows.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, recent: cute.Tensor, slots: cute.Tensor, rows: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        m, _, _ = cute.arch.block_idx()
        r = tidx // PENALTY_CODEBOOKS
        c = tidx - r * PENALTY_CODEBOOKS
        cute.arch.griddepcontrol_wait()
        s = slots[m]
        val = Int32(-1)
        if r < WINDOW - 1:
            val = recent[s, r + 1, c]
        else:
            code = rows[m, c]
            if code >= 0:
                if code < self.eoa:
                    val = Int32(code)
        cute.arch.sync_threads()
        recent[s, r, c] = val
        cute.arch.griddepcontrol_launch_dependents()


@common.kernel_cache
def _compile_recent_push(eoa: int, columns: int):
    i32 = cutlass.Int32
    return common.compile(
        RecentPush(eoa),
        common.fake(i32, (None, WINDOW, PENALTY_CODEBOOKS)),
        common.fake(i32, (None,)),
        common.fake(cutlass.Int64, (None, columns)),
        common.fake_stream(),
    )


def recent_push(recent: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Shift the windows ``recent i32[S,96,6]`` of ``slots i32[M]`` by one row and append ``rows i64[M,10]``
    codebooks 0–5 (codes ``>= 4096`` stored as -1). Slots must be distinct."""
    m = rows.shape[0]
    assert recent.dtype == torch.int32 and recent.shape[1:] == (WINDOW, PENALTY_CODEBOOKS) and recent.is_contiguous()
    assert slots.dtype == torch.int32 and slots.shape == (m,)
    assert rows.dtype == torch.int64 and rows.dim() == 2 and rows.shape[1] >= PENALTY_CODEBOOKS
    if m:
        _compile_recent_push(AUDIO.eoa, rows.shape[1])(recent, slots, rows)
    return recent
