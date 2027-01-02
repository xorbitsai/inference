"""Fast LM: weights, state pools, prefill, decode step, heads, prefix snapshots.

Execution model (plan step 10):
* One or two *segments* (contiguous layer ranges, each on one GPU). q8 = one segment; bf16 = two segments split at
  ``n_layers // 2``. Embeddings and the reference encoder live on the first segment, heads on the last.
* Per segment and slot: fp32 GDN state ``[n_gdn, S, 24, 128, 128]`` (V-major), the last pre-conv inputs
  ``ring [n_gdn, S, 4, 6144]`` (entry ``p & 3`` holds position ``p``), paged K/V pools ``[n_attn, pages, 128, 4, 128]``.
* Decode: one CUDA graph per batch size per segment (inputs in static device buffers filled by one H2D copy);
  prefill: eager, up to ``max_prefill_rows`` packed rows per call.
* Heads: one CUDA graph per (kind, rows) gathering final hidden rows, projecting with the head, sampling.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import safetensors
from .config import ModelConfig

PAGE = 128
AUDIO, TEXT = "audio", "text"


class OutOfPages(RuntimeError):
    pass


def rope_table(cfg: ModelConfig, device) -> torch.Tensor:
    """fp32 [max_seqlen, head_dim/2, 2] (cos, sin), computed as the training code does."""
    inv = (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)) ** -1
    t = torch.arange(cfg.max_seqlen, dtype=torch.float32)
    cis = torch.polar(torch.ones(cfg.max_seqlen, cfg.head_dim // 2), torch.outer(t, inv))
    return torch.view_as_real(cis).contiguous().to(device)


# ----------------------------------------------------------------------------------------------------- weights
@dataclass
class LayerWeights:
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    mixer_in: torch.Tensor                 # gdn_in [9264, D] or attn_in [5152, D]
    wo: torch.Tensor
    ffn_in: torch.Tensor                   # MoE [896, D] or layer-0 dense [10240, D]
    ffn_out: torch.Tensor                  # MoE latent_up [D, 640] or layer-0 w_out [D, 5120]
    # GDN
    conv: torch.Tensor | None = None
    A_log: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    out_weight: torch.Tensor | None = None
    # attention
    temp_abs: torch.Tensor | None = None
    # MoE
    router_bias: torch.Tensor | None = None
    w13: torch.Tensor | None = None
    s13: torch.Tensor | None = None
    w2: torch.Tensor | None = None
    s2: torch.Tensor | None = None
    nvfp4: dict[str, torch.Tensor] | None = None


def _load(f: safetensors.File, name: str, device) -> torch.Tensor:
    info = f.info(name)
    t = torch.empty(info.shape, dtype=info.dtype, device=device)
    return f.read_into(name, t)


# ----------------------------------------------------------------------------------------------------- buffers
class Workspace:
    """Activation buffers for up to ``rows`` rows on one device; ``view(n)`` gives row-prefix views."""

    def __init__(self, cfg: ModelConfig, rows: int, device, prefill: bool):
        from .kernels.experts import ExpertWorkspace

        d, bf, f32 = cfg.dim, torch.bfloat16, torch.float32
        z = lambda *s, dtype=bf: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        self.rows = rows
        self.x = z(rows, d)
        self.h = z(rows, d)
        self.a_in = z(rows, d)
        self.f_in = z(rows, d)
        self.rstd = z(rows, dtype=f32)
        self.bank = z(rows, cfg.n_blocks, d, dtype=f32)
        self.bank_logits = z(rows, cfg.n_blocks, cfg.n_queries, dtype=f32)
        self._mixed = z(rows * max(cfg.gdn_in_dim, cfg.attn_in_dim, cfg.moe_in_dim, 2 * cfg.ffn_hidden))
        self._mix_out = z(rows * max(cfg.gdn_value_dim, cfg.n_heads * cfg.head_dim, cfg.ffn_hidden))
        self.q = z(rows, cfg.n_heads, cfg.head_dim)
        self.attn_o = z(rows, cfg.n_heads, cfg.head_dim)
        self.gate = z(rows, cfg.n_heads, dtype=f32)
        self.y = z(rows, cfg.routed_dim)
        self.experts = ExpertWorkspace(rows, device, hidden=cfg.expert_hidden, latent=cfg.routed_dim,
                                       top_k=cfg.moe_router_topk, experts=cfg.moe_n_experts)
        if prefill:
            hq, hv, hd = cfg.gdn_qk_heads, cfg.gdn_v_heads, cfg.gdn_head_dim
            self.gq = z(rows, hq, hd)
            self.gk = z(rows, hq, hd)
            self.gv = z(rows, hv, hd)
            self.go = z(rows, hv, hd)
            self.alpha = z(rows, hv, dtype=f32)
            self.beta = z(rows, hv, dtype=f32)


    def mixed(self, n: int, width: int) -> torch.Tensor:
        """Contiguous [n, width] view of the projection-output scratch."""
        return self._mixed[: n * width].view(n, width)

    def mix_out(self, n: int, width: int) -> torch.Tensor:
        """Contiguous [n, width] view of the mixer-output scratch."""
        return self._mix_out[: n * width].view(n, width)


class StepInputs:
    """Decode inputs for up to ``rows`` rows packed in one pinned host buffer and one device buffer.

    Layout (bytes): tokens i64[rows,11] | pos i32[rows] | slots i32[rows] | seqused i32[rows] | pages i32[rows,128].
    """

    def __init__(self, rows: int, max_pages: int, devices: Sequence[torch.device]):
        self.rows, self.max_pages = rows, max_pages
        sizes = [rows * 11 * 8, rows * 4, rows * 4, rows * 4, rows * max_pages * 4]
        self.offsets = [0]
        for s in sizes:
            self.offsets.append(self.offsets[-1] + s)
        self.host = torch.zeros(self.offsets[-1], dtype=torch.uint8, pin_memory=True)
        self.dev = {d: torch.zeros(self.offsets[-1], dtype=torch.uint8, device=d) for d in devices}

    def _views(self, buf: torch.Tensor):
        o = self.offsets
        r = self.rows
        return (
            buf[o[0]:o[1]].view(torch.int64).view(r, 11),
            buf[o[1]:o[2]].view(torch.int32),
            buf[o[2]:o[3]].view(torch.int32),
            buf[o[3]:o[4]].view(torch.int32),
            buf[o[4]:o[5]].view(torch.int32).view(r, self.max_pages),
        )

    def host_views(self):
        return self._views(self.host)

    def device_views(self, device):
        return self._views(self.dev[device])

    def upload(self) -> None:
        for buf in self.dev.values():
            buf.copy_(self.host, non_blocking=True)


# ----------------------------------------------------------------------------------------------------- segment
class Segment:
    """Layers ``[first, last)`` on one device with their state pools."""

    def __init__(self, cfg: ModelConfig, device: torch.device, first: int, last: int, slots: int, kv_pages: int):
        self.cfg, self.device, self.first, self.last = cfg, device, first, last
        self.layers: dict[int, LayerWeights] = {}
        gdn = [l for l in range(first, last) if cfg.is_gdn(l)]
        attn = [l for l in range(first, last) if not cfg.is_gdn(l)]
        self.gdn_index = {l: i for i, l in enumerate(gdn)}
        self.attn_index = {l: i for i, l in enumerate(attn)}
        hv, hd = cfg.gdn_v_heads, cfg.gdn_head_dim
        self.gdn_state = torch.zeros(len(gdn), slots, hv, hd, hd, dtype=torch.float32, device=device)
        self.gdn_ring = torch.zeros(len(gdn), slots, 4, cfg.gdn_conv_dim, dtype=torch.bfloat16, device=device)
        kv = (len(attn), kv_pages, PAGE, cfg.n_kv_heads, cfg.head_dim)
        self.pool_k = torch.zeros(kv, dtype=torch.bfloat16, device=device)
        self.pool_v = torch.zeros(kv, dtype=torch.bfloat16, device=device)
        self.page_table = torch.zeros(slots, cfg.max_seqlen // PAGE, dtype=torch.int32, device=device)
        self.queries: torch.Tensor | None = None
        self.rope = rope_table(cfg, device)

    # -------------------------------------------------------------------------------------------- layer pass
    def layer(self, l: int, ws: Workspace, n: int, meta: "PassMeta") -> None:
        """One transformer layer on rows ``[0, n)`` of ``ws`` (x in, x out)."""
        from .kernels import attnres
        from .kernels.linear import linear

        cfg, w = self.cfg, self.layers[l]
        x, h, a_in, f_in = ws.x[:n], ws.h[:n], ws.a_in[:n], ws.f_in[:n]
        bank, logits = ws.bank[:n], ws.bank_logits[:n]
        boundary = cfg.starts_block(l)
        if boundary:
            attnres.bank_store(x, bank, logits, self.queries, l // cfg.layers_per_block, cfg.norm_eps)
        attnres.mix_norm(x, bank, logits, self.queries, 2 * l, cfg.bank_before_attn(l), w.attn_norm, a_in, None,
                         cfg.norm_eps)
        residual = None if boundary else x
        if cfg.is_gdn(l):
            o = self._gdn(l, w, ws, n, meta)
        else:
            o = self._attention(l, w, ws, n, meta)
        linear(o, w.wo, residual, h)
        attnres.mix_norm(h, bank, logits, self.queries, 2 * l + 1, cfg.bank_before_ffn(l), w.ffn_norm, f_in,
                         ws.rstd[:n], cfg.norm_eps)
        if cfg.is_moe(l):
            raw = ws.mixed(n, cfg.moe_in_dim)
            linear(f_in, w.ffn_in, None, raw)
            if w.nvfp4 is not None:
                from .kernels.experts import nvfp4_expert_ffn
                from .kernels.nvfp4_moe import MAX_TOKENS

                if n <= MAX_TOKENS and cfg.dim == 2560 and cfg.routed_dim == 640:
                    nvfp4_expert_ffn(raw, ws.rstd[:n], w.router_bias, w.nvfp4, ws.experts, x,
                                     latent_up=w.ffn_out, residual=h)
                else:
                    y = ws.y[:n]
                    nvfp4_expert_ffn(raw, ws.rstd[:n], w.router_bias, w.nvfp4, ws.experts, y)
                    linear(y, w.ffn_out, h, x)
            else:
                from .kernels.experts import expert_ffn

                y = ws.y[:n]
                expert_ffn(raw, ws.rstd[:n], w.router_bias, w.w13, w.s13, w.w2, w.s2, ws.experts, y)
                linear(y, w.ffn_out, h, x)
        else:
            from .kernels.elementwise import pair_silu_mul

            u = ws.mixed(n, 2 * cfg.ffn_hidden)
            linear(f_in, w.ffn_in, None, u)
            g = ws.mix_out(n, cfg.ffn_hidden)
            pair_silu_mul(u, g)
            linear(g, w.ffn_out, h, x)

    def _gdn(self, l: int, w: LayerWeights, ws: Workspace, n: int, meta: "PassMeta") -> torch.Tensor:
        from .kernels import gdn
        from .kernels.linear import linear

        cfg = self.cfg
        i = self.gdn_index[l]
        mixed = ws.mixed(n, cfg.gdn_in_dim)
        linear(ws.a_in[:n], w.mixer_in, None, mixed)
        out = ws.mix_out(n, cfg.gdn_value_dim)
        state, ring = self.gdn_state[i], self.gdn_ring[i]
        if meta.decode:
            gdn.gdn_step(mixed, meta.pos, meta.slots, w.conv, ring, w.A_log, w.dt_bias, state, w.out_weight, out)
            return out
        from .kernels.delta_rule import delta_rule_prefill_dsl_sm90

        q, k, v, o = ws.gq[:n], ws.gk[:n], ws.gv[:n], ws.go[:n]
        alpha, beta = ws.alpha[:n], ws.beta[:n]
        gdn.gdn_prefill_prep(mixed, meta.slots, meta.pos, meta.row_start, w.conv, ring, w.A_log, w.dt_bias,
                             q, k, v, alpha, beta)
        delta_rule_prefill_dsl_sm90(o, state, q, k, v, state, alpha, beta, meta.cu_seqlens,
                                    cfg.gdn_head_dim ** -0.5, state_indices=meta.seq_slots)
        gdn.gdn_ring_update(mixed, meta.slots, meta.pos, meta.row_end, ring)
        gdn.gdn_norm_gate(o, mixed, w.out_weight, out)
        return out

    def _attention(self, l: int, w: LayerWeights, ws: Workspace, n: int, meta: "PassMeta") -> torch.Tensor:
        from .kernels import attention
        from .kernels.linear import linear

        cfg = self.cfg
        i = self.attn_index[l]
        raw = ws.mixed(n, cfg.attn_in_dim)
        linear(ws.a_in[:n], w.mixer_in, None, raw)
        q, gate, o = ws.q[:n], ws.gate[:n], ws.attn_o[:n]
        attention.attn_prep(raw, w.temp_abs, self.rope, meta.pos, meta.slots, self.page_table,
                            self.pool_k[i], self.pool_v[i], q, gate, 1e-6)
        if meta.decode:
            attention.attention(q.view(n, 1, cfg.n_heads, cfg.head_dim), self.pool_k[i], self.pool_v[i],
                                meta.page_rows, meta.seqused_k, out=o.view(n, 1, cfg.n_heads, cfg.head_dim))
        else:
            attention.attention(q, self.pool_k[i], self.pool_v[i], meta.page_rows, meta.seqused_k,
                                cu_seqlens_q=meta.cu_q, max_seqlen_q=meta.max_q, out=o)
        out = ws.mix_out(n, cfg.n_heads * cfg.head_dim)
        attention.head_gate(o, gate, out)
        return out

    def run(self, ws: Workspace, n: int, meta: "PassMeta") -> None:
        for l in range(self.first, self.last):
            self.layer(l, ws, n, meta)


@dataclass
class PassMeta:
    """Device metadata of one pass (decode: per row == per sequence)."""

    decode: bool
    pos: torch.Tensor            # i32 [n] absolute position of each row
    slots: torch.Tensor          # i32 [n] slot of each row
    page_rows: torch.Tensor      # i32 [seqs, max_pages] page-table rows of the pass's sequences
    seqused_k: torch.Tensor      # i32 [seqs] keys after the pass
    row_start: torch.Tensor | None = None   # prefill: i32 [n] first position of the row's sequence in this pass
    row_end: torch.Tensor | None = None     # prefill: i32 [n] one past its last position
    cu_seqlens: torch.Tensor | None = None  # prefill: i64 [seqs+1]
    cu_q: torch.Tensor | None = None        # prefill: i32 [seqs+1]
    seq_slots: torch.Tensor | None = None   # prefill: i32 [seqs]
    max_q: int = 1


# ----------------------------------------------------------------------------------------------------- LM
@dataclass
class PrefillItem:
    slot: int
    tokens: torch.Tensor                  # i64 [T, 11] (CPU)
    override: torch.Tensor | None = None  # bf16 [G, D] reference rows for this item's ctx rows (first device)
    override_rows: torch.Tensor | None = None  # i64 [G] row index (within tokens) of each override row
    want: bool = False                    # compute the final hidden of the last row for sampling


@dataclass
class Snapshot:
    length: int
    gdn_state: list[torch.Tensor] = field(default_factory=list)
    gdn_ring: list[torch.Tensor] = field(default_factory=list)
    keys: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for ts in (self.gdn_state, self.gdn_ring, self.keys, self.values)
                   for t in ts)


class LM:
    def __init__(self, cfg: ModelConfig, segments: list[Segment], max_streams: int, kv_pages: int,
                 max_prefill_rows: int):
        self.cfg = cfg
        self.segments = segments
        self.max_streams = max_streams
        self.slots = max_streams
        self.kv_pages = kv_pages
        self.max_prefill_rows = max_prefill_rows
        self.max_pages = cfg.max_seqlen // PAGE
        self.length = [0] * self.slots
        self.pages: list[list[int]] = [[] for _ in range(self.slots)]
        self.free_pages = list(range(kv_pages - 1, -1, -1))
        self.page_table_host = torch.zeros(self.slots, self.max_pages, dtype=torch.int32)
        self.graphs: dict = {}
        self.pool = None
        self.heads = None  # Heads, set in load()

    @property
    def first(self) -> Segment:
        return self.segments[0]

    @property
    def last(self) -> Segment:
        return self.segments[-1]

    # ------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, artifact: str | Path, devices: Sequence[int | str | torch.device] = (0,), precision: str = "q8",
             max_streams: int = 16, kv_pages: int = 1024, max_prefill_rows: int = 1024,
             config: ModelConfig | None = None) -> "LM":
        artifact = Path(artifact)
        meta = json.loads((artifact / "config.json").read_text())
        cfg = config or ModelConfig.from_params(meta["model"])
        devs = [torch.device(d) if not isinstance(d, int) else torch.device("cuda", d) for d in devices]
        if precision not in ("q8", "bf16", "nvfp4"):
            raise ValueError(f"precision must be 'q8', 'bf16' or 'nvfp4', got {precision!r}")
        experts_file = f"lm_experts_{precision}.safetensors"
        # one segment per device (the same device may be named twice): contiguous layer ranges of equal size
        cuts = [cfg.n_layers * i // len(devs) for i in range(len(devs) + 1)]
        bounds = [(d, cuts[i], cuts[i + 1]) for i, d in enumerate(devs)]
        segments = [Segment(cfg, d, a, b, max_streams, kv_pages) for d, a, b in bounds]
        lm = cls(cfg, segments, max_streams, kv_pages, max_prefill_rows)
        with safetensors.open(artifact / "lm_dense.safetensors") as dense, \
                safetensors.open(artifact / experts_file) as experts:
            lm._load_weights(dense, experts, precision)
        lm._init_runtime()
        return lm

    def _load_weights(self, dense: safetensors.File, experts: safetensors.File, precision: str) -> None:
        cfg = self.cfg
        first, last = self.first.device, self.last.device
        self.emb_a0 = _load(dense, "emb.audio0", first)
        self.emb_a1 = _load(dense, "emb.audio1", first)
        self.emb_t = _load(dense, "emb.text", first)
        self.out_norm = _load(dense, "out_norm", last)
        self.head = {AUDIO: _load(dense, "head.audio", last), TEXT: _load(dense, "head.text", last)}
        for seg in self.segments:
            seg.queries = _load(dense, "queries", seg.device)
            for l in range(seg.first, seg.last):
                g = lambda name: _load(dense, f"l{l}.{name}", seg.device)  # noqa: E731
                w = LayerWeights(attn_norm=g("attn_norm"), ffn_norm=g("ffn_norm"),
                                 mixer_in=g("gdn_in" if cfg.is_gdn(l) else "attn_in"), wo=g("wo"),
                                 ffn_in=g("ffn_in"),
                                 ffn_out=g("latent_up" if cfg.is_moe(l) else "ffn_out"))
                if cfg.is_gdn(l):
                    w.conv, w.A_log, w.dt_bias, w.out_weight = g("conv"), g("A_log"), g("dt_bias"), g("out_weight")
                else:
                    w.temp_abs = g("temp_abs")
                if cfg.is_moe(l):
                    w.router_bias = g("router_bias")
                    if precision == "nvfp4":
                        from .kernels.nvfp4_moe import prepare_nvfp4_moe_weights

                        w.nvfp4 = prepare_nvfp4_moe_weights(
                            experts.read(f"l{l}.w13.packed"),
                            experts.read(f"l{l}.w13.block_scale"),
                            experts.read(f"l{l}.w13.global_scale"),
                            experts.read(f"l{l}.w2.packed"),
                            experts.read(f"l{l}.w2.block_scale"),
                            experts.read(f"l{l}.w2.global_scale"),
                            device=seg.device,
                            interleaved_up_gate=True,
                        )
                    elif precision == "q8":
                        e = lambda name: _load(experts, f"l{l}.{name}", seg.device)  # noqa: E731
                        w.w13, w.s13, w.w2, w.s2 = e("w13.q"), e("w13.s"), e("w2.q"), e("w2.s")
                    else:
                        e = lambda name: _load(experts, f"l{l}.{name}", seg.device)  # noqa: E731
                        w.w13, w.w2 = e("w13"), e("w2")
                seg.layers[l] = w
            if precision == "nvfp4":
                from .kernels.nvfp4_moe import set_next_weight_prefetch
                from .kernels.nvfp4_moe_prefill import nvfp4_moe_prefill_workspace

                nvfp4_moe_prefill_workspace(seg.device)
                for l in range(seg.first, seg.last - 1):
                    if cfg.is_moe(l):
                        set_next_weight_prefetch(seg.layers[l].nvfp4, seg.layers[l + 1].mixer_in)

    def _init_runtime(self) -> None:
        cfg = self.cfg
        devices = [s.device for s in self.segments]
        self.step_inputs = StepInputs(self.max_streams, self.max_pages, devices)
        self.decode_ws = [Workspace(cfg, self.max_streams, s.device, prefill=False) for s in self.segments]
        self.prefill_ws = [Workspace(cfg, self.max_prefill_rows, s.device, prefill=True) for s in self.segments]
        last = self.last.device
        # final hidden rows: decode writes rows [0, B), prefill rows [0, n_want)
        self.hidden = torch.zeros(max(self.max_streams, self.max_prefill_rows), cfg.dim, dtype=torch.bfloat16,
                                  device=last)
        self.heads = Heads(self, last)

    # ------------------------------------------------------------------------------------------- slots
    def reserve(self, slot: int, rows: int) -> None:
        """Make room for ``rows`` more rows of ``slot`` (pages for positions up to length + rows)."""
        need = -(-(self.length[slot] + rows) // PAGE)
        if need > self.max_pages:
            raise OutOfPages(f"slot {slot}: {self.length[slot] + rows} rows exceed max_seqlen {self.cfg.max_seqlen}")
        have = len(self.pages[slot])
        if need - have > len(self.free_pages):
            raise OutOfPages(f"slot {slot}: needs {need - have} pages, {len(self.free_pages)} free")
        if need > have:
            for i in range(have, need):
                p = self.free_pages.pop()
                self.pages[slot].append(p)
                self.page_table_host[slot, i] = p
            row = self.page_table_host[slot]
            for seg in self.segments:
                seg.page_table[slot].copy_(row, non_blocking=True)

    def pages_free(self) -> int:
        return len(self.free_pages)

    def release(self, slot: int) -> None:
        self.free_pages.extend(reversed(self.pages[slot]))
        self.pages[slot] = []
        self.page_table_host[slot].zero_()
        self.length[slot] = 0
        for seg in self.segments:
            seg.page_table[slot].zero_()
            seg.gdn_state[:, slot].zero_()
            seg.gdn_ring[:, slot].zero_()
        self.heads.reset_slot(slot)

    # ------------------------------------------------------------------------------------------- embedding
    def _embed(self, ws: Workspace, tokens: torch.Tensor, n: int, override: torch.Tensor | None,
               override_index: torch.Tensor) -> None:
        from .kernels.embed import embed_norm

        if override is None:
            override = self._dummy_override
        embed_norm(tokens, self.emb_a0, self.emb_a1, self.emb_t, override, override_index, ws.x[:n],
                   self.cfg.norm_eps)

    @property
    def _dummy_override(self) -> torch.Tensor:
        t = getattr(self, "_dummy", None)
        if t is None:
            t = self._dummy = torch.zeros(1, self.cfg.dim, dtype=torch.bfloat16, device=self.first.device)
        return t

    def _hop(self, src: Workspace, dst: Workspace, n: int) -> None:
        """Carry x and the AttnRes bank from one segment to the next."""
        dst.x[:n].copy_(src.x[:n], non_blocking=True)
        dst.bank[:n].copy_(src.bank[:n], non_blocking=True)
        dst.bank_logits[:n].copy_(src.bank_logits[:n], non_blocking=True)

    def _final(self, ws: Workspace, rows: torch.Tensor | None, n_out: int) -> None:
        """Final AttnRes mix + out_norm into ``self.hidden[:n_out]``: of rows [0, n_out) of ``ws``, or of the
        rows ``rows`` (i32 [n_out]) gathered first."""
        from .kernels import attnres
        from .kernels.elementwise import gather_rows

        cfg = self.cfg
        if rows is None:
            x, bank, logits = ws.x[:n_out], ws.bank[:n_out], ws.bank_logits[:n_out]
        else:
            x, bank, logits = ws.h[:n_out], self._final_bank[:n_out], self._final_logits[:n_out]
            gather_rows(ws.x, rows, x)
            gather_rows(ws.bank.view(ws.rows, -1), rows, bank.view(n_out, -1))
            gather_rows(ws.bank_logits.view(ws.rows, -1), rows, logits.view(n_out, -1))
        attnres.mix_norm(x, bank, logits, self.last.queries, cfg.n_queries - 1, cfg.n_blocks, self.out_norm,
                         self.hidden[:n_out], None, cfg.norm_eps)

    # ------------------------------------------------------------------------------------------- decode
    def step_prepare(self, slots: Sequence[int], tokens: torch.Tensor) -> None:
        """Write the inputs of a decode step for ``len(slots)`` rows (``tokens`` i64 [B, 11] CPU)."""
        b = len(slots)
        t, pos, sl, used, pages = self.step_inputs.host_views()
        t[:b].copy_(tokens)
        for i, s in enumerate(slots):
            self.reserve(s, 1)
            pos[i] = self.length[s]
            sl[i] = s
            used[i] = self.length[s] + 1
            pages[i] = self.page_table_host[s]
        self.step_inputs.upload()
        for s in slots:
            self.length[s] += 1

    def _decode_meta(self, device, b: int) -> PassMeta:
        _, pos, sl, used, pages = self.step_inputs.device_views(device)
        return PassMeta(decode=True, pos=pos[:b], slots=sl[:b], page_rows=pages[:b], seqused_k=used[:b])

    def _decode_segment(self, si: int, b: int, hop: bool = True) -> None:
        """Decode pass of segment ``si`` on rows [0, b); ``hop`` first carries x and the bank from the previous
        segment (done eagerly between graph replays, never captured)."""
        seg = self.segments[si]
        ws = self.decode_ws[si]
        if si == 0:
            tokens = self.step_inputs.device_views(seg.device)[0][:b]
            self._embed(ws, tokens, b, None, self._no_override(b))
        elif hop:
            self._hop(self.decode_ws[si - 1], ws, b)
        seg.run(ws, b, self._decode_meta(seg.device, b))
        if si == len(self.segments) - 1:
            self._final(ws, None, b)

    def _no_override(self, n: int) -> torch.Tensor:
        t = getattr(self, "_minus_one", None)
        if t is None:
            rows = max(self.max_streams, self.max_prefill_rows)
            t = self._minus_one = torch.full((rows,), -1, dtype=torch.int32, device=self.first.device)
        return t[:n]

    def step(self, b: int) -> None:
        """Run the decode trunk for the ``b`` rows prepared by ``step_prepare``; hidden rows in ``self.hidden[:b]``."""
        graphs = self.graphs.get(("step", b))
        prev = None
        for si, seg in enumerate(self.segments):
            with torch.cuda.device(seg.device):
                if prev is not None:
                    torch.cuda.current_stream(seg.device).wait_stream(torch.cuda.current_stream(prev))
                if graphs is None:
                    self._decode_segment(si, b)
                else:
                    if si:
                        self._hop(self.decode_ws[si - 1], self.decode_ws[si], b)
                    graphs[si].replay()
            prev = seg.device

    def capture(self, sizes: Sequence[int] | None = None) -> None:
        """Capture one decode-trunk graph per batch size and segment (largest first, one pool per device)."""
        sizes = sorted(sizes or range(1, self.max_streams + 1), reverse=True)
        pools = {seg.device: torch.cuda.graph_pool_handle() for seg in self.segments}
        capture_streams = {seg.device: torch.cuda.Stream(seg.device) for seg in self.segments}
        for b in sizes:
            self._dry_inputs(b)
            for _ in range(2):
                self.graphs.pop(("step", b), None)
                self.step(b)
            graphs = []
            for si, seg in enumerate(self.segments):
                with torch.cuda.device(seg.device):
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    # explicit stream: torch.cuda.graph's default capture stream lives on the first device it saw
                    with torch.cuda.graph(graph, pool=pools[seg.device], stream=capture_streams[seg.device]):
                        self._decode_segment(si, b, hop=False)
                    graphs.append(graph)
            for seg in self.segments:
                torch.cuda.synchronize(seg.device)
            self.graphs[("step", b)] = graphs
        if len(self.segments) == 1:
            self._capture_prefill(pools[self.first.device], capture_streams[self.first.device])
        self._reset_dry()

    PREFILL_GRAPH_BUCKETS = (8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128)

    def _capture_prefill(self, pool, capture_stream) -> None:
        """Capture bucketed single-sequence prefill graphs (no override) for low-latency TTFA."""
        dev = self.first.device
        ws = self.prefill_ws[0]
        self._ensure_final_buffers()
        self._prefill_bufs: dict[int, dict[str, torch.Tensor]] = {}
        self._prefill_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        for m in reversed(self.PREFILL_GRAPH_BUCKETS):
            if m > self.max_prefill_rows:
                continue
            buf = {
                "tokens_h": torch.zeros((m, self.cfg.n_codebooks + 1), dtype=torch.int64, pin_memory=True),
                "tokens_d": torch.zeros((m, self.cfg.n_codebooks + 1), dtype=torch.int64, device=dev),
                "pos_h": torch.arange(m, dtype=torch.int32, pin_memory=True),
                "pos_d": torch.arange(m, dtype=torch.int32, device=dev),
                "slots_h": torch.zeros((m,), dtype=torch.int32, pin_memory=True),
                "slots_d": torch.zeros((m,), dtype=torch.int32, device=dev),
                "start_h": torch.zeros((m,), dtype=torch.int32, pin_memory=True),
                "start_d": torch.zeros((m,), dtype=torch.int32, device=dev),
                "end_h": torch.full((m,), m, dtype=torch.int32, pin_memory=True),
                "end_d": torch.full((m,), m, dtype=torch.int32, device=dev),
                "ov_d": torch.full((m,), -1, dtype=torch.int32, device=dev),
                "cu_h": torch.tensor([0, m], dtype=torch.int64, pin_memory=True),
                "cu_d": torch.tensor([0, m], dtype=torch.int64, device=dev),
                "cu_q_h": torch.tensor([0, m], dtype=torch.int32, pin_memory=True),
                "cu_q_d": torch.tensor([0, m], dtype=torch.int32, device=dev),
                "seq_slots_h": torch.zeros((1,), dtype=torch.int32, pin_memory=True),
                "seq_slots_d": torch.zeros((1,), dtype=torch.int32, device=dev),
                "used_h": torch.tensor([m], dtype=torch.int32, pin_memory=True),
                "used_d": torch.tensor([m], dtype=torch.int32, device=dev),
                "want_h": torch.tensor([m - 1], dtype=torch.int32, pin_memory=True),
                "want_d": torch.tensor([m - 1], dtype=torch.int32, device=dev),
                "pages_h": torch.zeros((1, self.max_pages), dtype=torch.int32, pin_memory=True),
                "pages_d": torch.zeros((1, self.max_pages), dtype=torch.int32, device=dev),
            }
            buf["tokens_h"][:, :10] = self.cfg.audio_pad_id
            buf["tokens_h"][:, 10] = self.cfg.text_pad
            buf["tokens_d"].copy_(buf["tokens_h"])
            meta = PassMeta(
                decode=False, pos=buf["pos_d"], slots=buf["slots_d"], page_rows=buf["pages_d"],
                seqused_k=buf["used_d"], row_start=buf["start_d"], row_end=buf["end_d"],
                cu_seqlens=buf["cu_d"], cu_q=buf["cu_q_d"], seq_slots=buf["seq_slots_d"], max_q=m,
            )
            self.reserve(0, m)
            buf["pages_d"].copy_(self.page_table_host[0:1])

            def run():
                self._embed(ws, buf["tokens_d"], m, None, buf["ov_d"])
                self.segments[0].run(ws, m, meta)
                self._final(ws, buf["want_d"], 1)

            with torch.cuda.device(dev):
                torch.cuda.synchronize(dev)
                for _ in range(2):
                    run()
                torch.cuda.synchronize(dev)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=capture_stream):
                    run()
                torch.cuda.synchronize(dev)
            self.release(0)
            self._prefill_bufs[m] = buf
            self._prefill_graphs[m] = graph

    def _dry_inputs(self, b: int) -> None:
        """Inputs that keep a warm-up/capture pass in bounds (position 0 of slots 0..b-1, page 0)."""
        t, pos, sl, used, pages = self.step_inputs.host_views()
        t[:b, :10] = self.cfg.audio_pad_id
        t[:b, 10] = self.cfg.text_pad
        pos[:b] = 0
        sl[:b] = torch.arange(b, dtype=torch.int32) % self.slots
        used[:b] = 1
        pages[:b] = 0
        self.step_inputs.upload()
        for seg in self.segments:
            torch.cuda.synchronize(seg.device)

    def _reset_dry(self) -> None:
        for seg in self.segments:
            seg.gdn_state.zero_()
            seg.gdn_ring.zero_()
            torch.cuda.synchronize(seg.device)
    # ------------------------------------------------------------------------------------------- prefill
    def prefill(self, items: Sequence[PrefillItem]) -> list[int]:
        """Run ``items`` (<= max_prefill_rows rows in total) through the trunk.

        Returns, for every item with ``want``, the row of ``self.hidden`` holding its last row's final hidden.
        """
        cfg = self.cfg
        n = sum(int(it.tokens.shape[0]) for it in items)
        if n == 0 or n > self.max_prefill_rows:
            raise ValueError(f"prefill of {n} rows (max {self.max_prefill_rows})")
        # Fast path: single-sequence prefill without audio overrides via bucketed CUDA graph.
        if (len(items) == 1 and len(self.segments) == 1 and items[0].override is None
                and items[0].want and getattr(self, "_prefill_graphs", None)):
            m = next((b for b in self.PREFILL_GRAPH_BUCKETS if b >= n and b in self._prefill_graphs), None)
            if m is not None:
                it = items[0]
                l0 = self.length[it.slot]
                self.reserve(it.slot, m)
                buf = self._prefill_bufs[m]
                buf["tokens_h"][:n].copy_(it.tokens)
                if n < m:
                    buf["tokens_h"][n:, :10] = cfg.audio_pad_id
                    buf["tokens_h"][n:, 10] = cfg.text_pad
                buf["pos_h"][:n].copy_(torch.arange(l0, l0 + n, dtype=torch.int32))
                if n < m:
                    buf["pos_h"][n:] = l0 + n
                buf["slots_h"].fill_(it.slot)
                buf["start_h"].fill_(l0)
                buf["end_h"][:n] = l0 + n
                if n < m:
                    buf["end_h"][n:] = l0 + m + 100  # skip gdn_ring_update on padded rows
                buf["cu_h"][1] = n
                buf["cu_q_h"][1] = n
                buf["seq_slots_h"][0] = it.slot
                buf["used_h"][0] = l0 + n
                buf["want_h"][0] = n - 1
                buf["pages_h"][0].copy_(self.page_table_host[it.slot])
                with torch.cuda.device(self.first.device):
                    for k in ("tokens", "pos", "slots", "start", "end", "cu", "cu_q", "seq_slots", "used", "want", "pages"):
                        buf[f"{k}_d"].copy_(buf[f"{k}_h"], non_blocking=True)
                    self._prefill_graphs[m].replay()
                self.length[it.slot] += n
                return [0]
        for it in items:
            self.reserve(it.slot, int(it.tokens.shape[0]))
        tokens = torch.cat([it.tokens for it in items]).to(torch.int64)
        pos, slots, start, end, ov_index = [], [], [], [], []
        cu, cu_q, seq_slots, used, want_rows = [0], [0], [], [], []
        overrides = []
        g = 0
        r = 0
        for it in items:
            t = int(it.tokens.shape[0])
            l0 = self.length[it.slot]
            pos.extend(range(l0, l0 + t))
            slots.extend([it.slot] * t)
            start.extend([l0] * t)
            end.extend([l0 + t] * t)
            idx = [-1] * t
            if it.override is not None and it.override.shape[0]:
                for j, row in enumerate(it.override_rows.tolist()):
                    idx[row] = g + j
                overrides.append(it.override)
                g += int(it.override.shape[0])
            ov_index.extend(idx)
            cu.append(cu[-1] + t)
            cu_q.append(cu_q[-1] + t)
            seq_slots.append(it.slot)
            used.append(l0 + t)
            r += t
            if it.want:
                want_rows.append(r - 1)
        i32 = dict(dtype=torch.int32)
        host = {
            "pos": torch.tensor(pos, **i32), "slots": torch.tensor(slots, **i32),
            "start": torch.tensor(start, **i32), "end": torch.tensor(end, **i32),
            "ov": torch.tensor(ov_index, **i32), "cu": torch.tensor(cu, dtype=torch.int64),
            "cu_q": torch.tensor(cu_q, **i32), "seq_slots": torch.tensor(seq_slots, **i32),
            "used": torch.tensor(used, **i32), "want": torch.tensor(want_rows, **i32),
            "pages": self.page_table_host[torch.tensor(seq_slots, dtype=torch.long)].contiguous(),
        }
        override = torch.cat(overrides) if overrides else None
        prev = None
        for si, seg in enumerate(self.segments):
            dev = seg.device
            ws = self.prefill_ws[si]
            d = {k: v.to(dev, non_blocking=True) for k, v in host.items()}
            meta = PassMeta(decode=False, pos=d["pos"], slots=d["slots"], page_rows=d["pages"],
                            seqused_k=d["used"], row_start=d["start"], row_end=d["end"], cu_seqlens=d["cu"],
                            cu_q=d["cu_q"], seq_slots=d["seq_slots"],
                            max_q=max(int(it.tokens.shape[0]) for it in items))
            with torch.cuda.device(dev):
                if prev is None:
                    self._embed(ws, tokens.to(dev, non_blocking=True), n, override, d["ov"])
                else:
                    self._hop(prev, ws, n)
                seg.run(ws, n, meta)
            prev = ws
        for it in items:
            self.length[it.slot] += int(it.tokens.shape[0])
        if want_rows:
            with torch.cuda.device(self.last.device):
                self._ensure_final_buffers()
                self._final(prev, host["want"].to(self.last.device, non_blocking=True), len(want_rows))
        return list(range(len(want_rows)))

    def _ensure_final_buffers(self) -> None:
        if getattr(self, "_final_bank", None) is None:
            cfg, rows = self.cfg, self.max_prefill_rows
            dev = self.last.device
            self._final_bank = torch.zeros(rows, cfg.n_blocks, cfg.dim, dtype=torch.float32, device=dev)
            self._final_logits = torch.zeros(rows, cfg.n_blocks, cfg.n_queries, dtype=torch.float32, device=dev)

    # ------------------------------------------------------------------------------------------- snapshots
    def snapshot(self, slot: int) -> Snapshot:
        """The slot's state in pinned host memory (``restore`` uploads it asynchronously)."""
        def pinned(t: torch.Tensor) -> torch.Tensor:
            out = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            out.copy_(t)
            return out

        snap = Snapshot(length=self.length[slot])
        pages = torch.tensor(self.pages[slot], dtype=torch.long)
        n_pages = -(-snap.length // PAGE)
        for seg in self.segments:
            snap.gdn_state.append(pinned(seg.gdn_state[:, slot]))
            snap.gdn_ring.append(pinned(seg.gdn_ring[:, slot]))
            idx = pages[:n_pages].to(seg.device)
            snap.keys.append(pinned(seg.pool_k[:, idx]))
            snap.values.append(pinned(seg.pool_v[:, idx]))
        return snap

    def restore(self, slot: int, snap: Snapshot) -> None:
        if self.length[slot] or self.pages[slot]:
            raise RuntimeError(f"restore into busy slot {slot}")
        self.reserve(slot, snap.length)
        n_pages = -(-snap.length // PAGE)
        pages = torch.tensor(self.pages[slot][:n_pages], dtype=torch.long)
        for i, seg in enumerate(self.segments):
            seg.gdn_state[:, slot].copy_(snap.gdn_state[i], non_blocking=True)
            seg.gdn_ring[:, slot].copy_(snap.gdn_ring[i], non_blocking=True)
            idx = pages.to(seg.device)
            seg.pool_k[:, idx] = snap.keys[i].to(seg.device, non_blocking=True)
            seg.pool_v[:, idx] = snap.values[i].to(seg.device, non_blocking=True)
        self.length[slot] = snap.length


# ----------------------------------------------------------------------------------------------------- heads
@dataclass
class HeadRow:
    """Sampling inputs of one row: ``draws`` = the stream's 11 uniforms of this step; audio rows carry the program's
    ``force``/``allow_eoa`` (10 each), text rows ``mask`` (a ``program.MASK_NAMES`` entry or None) and ``force``."""

    slot: int
    sampling: object
    draws: Sequence[float]
    force: Sequence[int] | int = -1
    allow_eoa: Sequence[bool] = ()
    mask: str | None = None


class Heads:
    """Head projection + sampling of selected final-hidden rows; one CUDA graph per (kind, rows)."""

    def __init__(self, lm: "LM", device: torch.device):
        from .program import MASK_NAMES, text_mask
        from .sampling import SamplerInputs, pack_mask_bits

        cfg = lm.cfg
        self.lm, self.device = lm, device
        rows = lm.max_streams
        self.rows = rows
        self.inputs = {AUDIO: SamplerInputs("audio", rows, device), TEXT: SamplerInputs("text", rows, device)}
        self.idx = torch.zeros(rows, dtype=torch.int32, device=device)
        self.idx_host = torch.zeros(rows, dtype=torch.int32, pin_memory=True)
        self.hsel = torch.zeros(rows, cfg.dim, dtype=torch.bfloat16, device=device)
        self.logits = {AUDIO: torch.zeros(rows, cfg.n_codebooks * cfg.audio_vocab, dtype=torch.bfloat16,
                                          device=device),
                       TEXT: torch.zeros(rows, cfg.text_vocab, dtype=torch.bfloat16, device=device)}
        self.out = {AUDIO: torch.zeros(rows, cfg.n_codebooks, dtype=torch.int64, device=device),
                    TEXT: torch.zeros(rows, 1, dtype=torch.int64, device=device)}
        self.out_host = {k: torch.zeros(v.shape, dtype=torch.int64, pin_memory=True) for k, v in self.out.items()}
        self.recent = torch.full((lm.slots, 96, 6), -1, dtype=torch.int32, device=device)
        self.mask_ids = {name: i for i, name in enumerate(MASK_NAMES)}
        self.mask_bits = pack_mask_bits([text_mask(n) for n in MASK_NAMES]).to(device)
        self.masks = torch.stack([text_mask(n) for n in MASK_NAMES]).to(device)      # bool [masks, V]
        self.graphs: dict[tuple[str, int], torch.cuda.CUDAGraph] = {}
        self._done = torch.cuda.Event()

    def reset_slot(self, slot: int) -> None:
        self.recent[slot].fill_(-1)

    def _body(self, kind: str, m: int) -> None:
        from .kernels.elementwise import gather_rows
        from .kernels.linear import linear
        from .kernels.sample import recent_push

        cfg = self.lm.cfg
        hsel = self.hsel[:m]
        gather_rows(self.lm.hidden, self.idx[:m], hsel)
        logits = self.logits[kind][:m]
        linear(hsel, self.lm.head[kind], None, logits)
        inp = self.inputs[kind]
        shaped = logits.view(m, cfg.n_codebooks, cfg.audio_vocab) if kind == AUDIO else logits.view(m, 1, -1)
        out = self.out[kind][:m]
        inp.sample(shaped, self.recent, self.mask_bits, out)
        if kind == AUDIO:
            recent_push(self.recent, inp.slots[:m], out)

    def capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(self.device)
            for kind in (AUDIO, TEXT):
                inp = self.inputs[kind]
                for m in range(self.rows, 0, -1):
                    for i in range(m):
                        if kind == AUDIO:
                            inp.set_audio(i, _DRY, [0.5] * 10, [-1] * 10, [False] * 10, i % self.lm.slots)
                        else:
                            inp.set_text(i, _DRY, 0.5)
                    inp.upload()
                    self.idx[:m].zero_()
                    for _ in range(2):
                        self._body(kind, m)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):  # a stream on this device (see LM.capture)
                        self._body(kind, m)
                    self.graphs[(kind, m)] = g
            # Pre-compile the guided (apply_softcap=False) audio sampler kernel so the first guided step has no JIT stall.
            inp_a = self.inputs[AUDIO]
            inp_a.set_audio(0, _DRY, [0.5] * 10, [-1] * 10, [False] * 10, 0)
            inp_a.upload()
            dummy_guided = torch.zeros(1, self.lm.cfg.n_codebooks, self.lm.cfg.audio_vocab,
                                       dtype=torch.float32, device=self.device)
            inp_a.sample(dummy_guided, self.recent, self.mask_bits, self.out[AUDIO][:1], apply_softcap=False)
            self.recent.fill_(-1)
            torch.cuda.synchronize()

    def sample(self, kind: str, hidden_rows: Sequence[int], rows: Sequence[HeadRow]) -> torch.Tensor:
        """Sample one row per entry from ``lm.hidden[hidden_rows]``; returns CPU i64 [M, 10] (audio) or [M, 1]."""
        from .sampling import Uniforms

        m = len(rows)
        inp = self.inputs[kind]
        for i, r in enumerate(rows):
            if kind == AUDIO:
                inp.set_audio(i, r.sampling, Uniforms.audio(r.draws), r.force, r.allow_eoa, r.slot)
            else:
                mask = -1 if r.mask is None else self.mask_ids[r.mask]
                inp.set_text(i, r.sampling, Uniforms.text(r.draws), mask, int(r.force))
        with torch.cuda.device(self.device):   # the last segment's device: kernels launch on its current stream
            self.idx_host[:m] = torch.tensor(list(hidden_rows), dtype=torch.int32)
            self.idx[:m].copy_(self.idx_host[:m], non_blocking=True)
            inp.upload()
            g = self.graphs.get((kind, m))
            if g is None:
                self._body(kind, m)
            else:
                g.replay()
            host = self.out_host[kind][:m]
            host.copy_(self.out[kind][:m], non_blocking=True)
            self._done.record()
            self._done.synchronize()
        return host.clone()

    def _head_logits(self, kind: str, hidden_rows: Sequence[int]) -> torch.Tensor:
        """Head logits (the head's bf16 buffer, ``[M, C·V]``) of ``lm.hidden[hidden_rows]``, run eagerly."""
        from .kernels.elementwise import gather_rows
        from .kernels.linear import linear

        m = len(hidden_rows)
        self.idx_host[:m] = torch.tensor(list(hidden_rows), dtype=torch.int32)
        self.idx[:m].copy_(self.idx_host[:m], non_blocking=True)
        gather_rows(self.lm.hidden, self.idx[:m], self.hsel[:m])
        logits = self.logits[kind][:m]
        linear(self.hsel[:m], self.lm.head[kind], None, logits)
        return logits

    def sample_guided_batch(self, items: Sequence[tuple[Sequence[int], Sequence[float], HeadRow]]) -> torch.Tensor:
        """Batched guided audio sampling (CPU i64 [B, 10]) for ``B`` guided requests in one GPU pass.

        Each item is ``(hidden_rows, scales, head_row)`` where ``hidden_rows[0]`` is the request's hidden row and
        ``hidden_rows[1:]`` are its twins' hidden rows with guidance ``scales``. Runs one batched head GEMM,
        vectorized soft-capped CFG combination, the fused CuTe ``sample(..., apply_softcap=False)`` kernel,
        one batched ``recent_push``, and a single pinned host sync."""
        from .kernels.sample import recent_push
        from .sampling import Uniforms, softcap

        if not items:
            return torch.empty((0, self.lm.cfg.n_codebooks), dtype=torch.int64)
        cfg = self.lm.cfg
        all_hidden: list[int] = []
        lead_idx: list[int] = []
        twin_idx: list[int] = []
        twin_owner: list[int] = []
        twin_w: list[float] = []
        inp = self.inputs[AUDIO]
        for i, (hrows, scales, r) in enumerate(items):
            base = len(all_hidden)
            all_hidden.extend(hrows)
            lead_idx.append(base)
            for j, s in enumerate(scales, 1):
                twin_idx.append(base + j)
                twin_owner.append(i)
                twin_w.append(float(s) - 1.0)
            inp.set_audio(i, r.sampling, Uniforms.audio(r.draws), r.force, r.allow_eoa, r.slot)
        b = len(items)
        with torch.cuda.device(self.device):
            inp.upload()
            logits = self._head_logits(AUDIO, all_hidden).view(len(all_hidden), cfg.n_codebooks, cfg.audio_vocab)
            capped = softcap(logits)
            full = capped[torch.tensor(lead_idx, dtype=torch.long, device=self.device)]
            if twin_idx:
                owner = torch.tensor(twin_owner, dtype=torch.long, device=self.device)
                t_idx = torch.tensor(twin_idx, dtype=torch.long, device=self.device)
                w = torch.tensor(twin_w, dtype=torch.float32, device=self.device)[:, None, None]
                guided = full.index_add(0, owner, w * (full[owner] - capped[t_idx])).contiguous()
            else:
                guided = full.contiguous()
            out = self.out[AUDIO][:b]
            inp.sample(guided, self.recent, self.mask_bits, out, apply_softcap=False)
            recent_push(self.recent, inp.slots[:b], out)
            host = self.out_host[AUDIO][:b]
            host.copy_(out, non_blocking=True)
            self._done.record()
            self._done.synchronize()
        return host.clone()

    def sample_guided(self, hidden_rows: Sequence[int], scales: Sequence[float], slot: int, sampling,
                      draws: Sequence[float], force: Sequence[int], allow_eoa: Sequence[bool]) -> torch.Tensor:
        """One audio row (CPU i64 [10]) of a guided request: ``hidden_rows[0]`` is the request's hidden row, the others
        its twins' with guidance ``scales``. Draws from ``sampling.guided_logits`` with the request's repetition
        window (slot ``slot``), which the row is then pushed to."""
        return self.sample_guided_batch([(hidden_rows, scales, HeadRow(slot, sampling, draws, force, allow_eoa))])[0]

    def text_logprobs(self, rows: Sequence[int], masks: Sequence[str | None], chosen: Sequence[int], count: int):
        """Log-probabilities of rows of the last ``sample(TEXT, ...)`` call (``sampling.text_logprobs``): ``rows``
        index that call's rows, ``masks`` name each row's vocabulary mask."""
        from .sampling import text_logprobs

        with torch.cuda.device(self.device):
            index = torch.tensor(list(rows), dtype=torch.long, device=self.device)
            mask_rows = torch.tensor([self.mask_ids[m] for m in masks if m is not None], dtype=torch.long,
                                     device=self.device)
            allowed = self.masks[mask_rows] if len(mask_rows) == len(index) else None
            return text_logprobs(self.logits[TEXT][index], allowed, chosen, count)


class _DrySampling:
    temperature, top_k, top_p, repetition_penalty = 1.0, 0, 1.0, 1.0


_DRY = _DrySampling()


__all__ = ["LM", "Heads", "HeadRow", "PrefillItem", "Snapshot", "OutOfPages", "rope_table", "AUDIO", "TEXT"]
