"""Slow, stateless full-sequence forward of Zonos3 over artifact tensor names, plus per-layer torch oracles.

A direct transcription of the training forward (``apps/zonos/transformer.py``, ``gdn_mixer.py``, ``cpu_reference.py``,
``block_attnres_triton.block_attnres_reference``) that consumes the converter's fused names, so it also validates the
fusions. Weights may be a mapping or a lazy getter ``name -> Tensor``; one layer's tensors are resident at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from torch.nn import functional as F

from .config import ModelConfig
from .refcomp import Weights, _getter, _has, apply_rope, refcomp_rows, rope_table

__all__ = ["forward", "attnres_mix", "gdn_layer", "attention_layer", "dense_ffn", "moe_layer", "route",
           "refcomp_rows", "rope_table", "expert_weights"]


def _rms(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps=eps)


# ------------------------------------------------------------------------------------------- AttnRes
def attnres_mix(completed: torch.Tensor | None, partial: torch.Tensor, query: torch.Tensor,
                eps: float = 1e-5) -> torch.Tensor:
    """Block AttnRes mix (paper equation, ``block_attnres_reference``): completed [n, N, D] | None, partial [N, D]."""
    src = partial.unsqueeze(0) if completed is None or completed.shape[0] == 0 else \
        torch.cat((completed, partial.unsqueeze(0)), dim=0)
    logits = torch.sum(_rms(src, eps) * query, dim=-1, dtype=torch.float32)
    w = torch.softmax(logits, dim=0).to(src.dtype)
    return torch.sum(src * w.unsqueeze(-1), dim=0)


# ------------------------------------------------------------------------------------------- GDN
def gdn_layer(x: torch.Tensor, w: Mapping[str, torch.Tensor], cfg: ModelConfig,
              state: torch.Tensor | None = None, tail: torch.Tensor | None = None):
    """One GDN mixer on one sequence continuing from ``state`` / ``tail``.

    x [T, D] (the attention_norm output); w: ``gdn_in`` [conv+V+2HV, D], ``conv`` [conv, 4], ``A_log``, ``dt_bias``
    [HV], ``out_weight`` [hd], ``wo`` [D, V]; state fp32 [HV, hd(V), hd(K)] (V-major) or None = zeros;
    tail [3, conv] = the last 3 pre-conv inputs (oldest first) or None = zeros.
    Returns (out [T, D], state fp32 [HV, V, K], tail [3, conv]).
    """
    T = x.shape[0]
    hd, HV, Hk = cfg.gdn_head_dim, cfg.gdn_v_heads, cfg.gdn_qk_heads
    qk, cd, vd = cfg.gdn_inner_dim, cfg.gdn_conv_dim, cfg.gdn_value_dim
    mixed = F.linear(x, w["gdn_in"])
    xc, z, ab = mixed[:, :cd], mixed[:, cd:cd + vd], mixed[:, cd + vd:].float()
    conv_w = w["conv"]
    K = conv_w.shape[-1]
    if tail is None:
        tail = xc.new_zeros(K - 1, cd)
    full = torch.cat((tail.to(xc.dtype), xc), dim=0)                                    # [T+3, cd]
    conv = F.silu(F.conv1d(full.t().unsqueeze(0), conv_w.to(xc.dtype).unsqueeze(1), groups=cd)[0].t()).float()
    q = conv[:, :qk].reshape(T, Hk, hd)
    k = conv[:, qk:2 * qk].reshape(T, Hk, hd)
    v = conv[:, 2 * qk:].reshape(T, HV, hd)
    l2 = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)  # noqa: E731
    group = HV // Hk
    q, k = l2(q).repeat_interleave(group, 1), l2(k).repeat_interleave(group, 1)
    beta = torch.sigmoid(ab[:, HV:])
    g = -w["A_log"].float().exp() * F.softplus(ab[:, :HV] + w["dt_bias"].float())
    S = x.new_zeros(HV, hd, hd, dtype=torch.float32) if state is None else state.float().transpose(1, 2).clone()
    rows = []
    for t in range(T):                                                                   # S [h, k, v]
        S = S * g[t].exp()[:, None, None]
        vn = (v[t] - torch.einsum("hkv,hk->hv", S, k[t])) * beta[t][:, None]
        S = S + torch.einsum("hk,hv->hkv", k[t], vn)
        rows.append(torch.einsum("hkv,hk->hv", S, q[t]) * hd ** -0.5)
    o = torch.stack(rows) if rows else x.new_zeros(0, HV, hd, dtype=torch.float32)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * w["out_weight"].float()
    o = (o * F.silu(z.float().reshape(-1, HV, hd))).reshape(T, vd).to(x.dtype)
    return F.linear(o, w["wo"]), S.transpose(1, 2).contiguous(), full[-(K - 1):].clone()


# ------------------------------------------------------------------------------------------- attention
def attention_layer(x: torch.Tensor, w: Mapping[str, torch.Tensor], cfg: ModelConfig, positions: torch.Tensor,
                    rope: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
    """Global attention. x [N, D]; w: ``attn_in`` [q|k|v|gate, D], ``temp_abs`` [H], ``wo``; positions [N];
    rope fp32 [L, hd/2, 2]; causal inside each document of ``cu_seqlens`` (None = one document)."""
    N = x.shape[0]
    H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    raw = F.linear(x, w["attn_in"])
    q = raw[:, :H * hd].reshape(N, H, hd)
    k = raw[:, H * hd:(H + Hkv) * hd].reshape(N, Hkv, hd)
    v = raw[:, (H + Hkv) * hd:(H + 2 * Hkv) * hd].reshape(N, Hkv, hd)
    gate = torch.sigmoid(raw[:, (H + 2 * Hkv) * hd:])
    q = F.rms_norm(q, (hd,), eps=1e-6) * w["temp_abs"].to(q.dtype).view(1, H, 1)
    k = F.rms_norm(k, (hd,), eps=1e-6)
    cs = rope[positions.long()].unsqueeze(1)
    q, k = apply_rope(q, cs[..., 0], cs[..., 1]), apply_rope(k, cs[..., 0], cs[..., 1])
    bounds = [0, N] if cu_seqlens is None else cu_seqlens.tolist()
    o = torch.empty_like(q)
    rep = H // Hkv
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        qs = q[lo:hi].transpose(0, 1).unsqueeze(0)
        ks = k[lo:hi].repeat_interleave(rep, 1).transpose(0, 1).unsqueeze(0)
        vs = v[lo:hi].repeat_interleave(rep, 1).transpose(0, 1).unsqueeze(0)
        o[lo:hi] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)[0].transpose(0, 1)
    o = (o * gate.unsqueeze(-1)).flatten(-2)
    return F.linear(o, w["wo"])


# ------------------------------------------------------------------------------------------- FFN / MoE
def dense_ffn(x: torch.Tensor, w_in: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
    """Layer-0 SwiGLU with interleaved rows (row 2i = u_i, 2i+1 = g_i)."""
    h = F.linear(x, w_in)
    return F.linear(h[:, 0::2] * F.silu(h[:, 1::2]), w_out)


def route(raw: torch.Tensor, x: torch.Tensor, bias: torch.Tensor, cfg: ModelConfig):
    """Router over the fused projection output raw [N, R+E] and the router input x [N, D] -> (w fp32, ids)."""
    rstd = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + cfg.norm_eps)
    logits = raw[:, cfg.routed_dim:].float() * rstd
    ids = torch.topk(logits - bias.float(), cfg.moe_router_topk, dim=-1).indices
    return torch.softmax(logits.gather(1, ids), dim=-1), ids


def expert_weights(w: Mapping[str, torch.Tensor], name: str, dtype) -> torch.Tensor:
    """``w13`` / ``w2`` in ``dtype``; q8 (``.q``/``.s``) and nvfp4 (``.packed``/``.block_scale``/``.global_scale``)
    tensors are dequantized."""
    if name in w:
        return w[name].to(dtype)
    if name + ".packed" in w:
        from .nvfp4 import dequantize_nvfp4

        return dequantize_nvfp4(w[name + ".packed"], w[name + ".block_scale"], w[name + ".global_scale"], dtype)
    return (w[name + ".q"].float() * w[name + ".s"].float().unsqueeze(-1)).to(dtype)


def moe_layer(x: torch.Tensor, w: Mapping[str, torch.Tensor], cfg: ModelConfig) -> torch.Tensor:
    """Latent MoE. x [N, D] (ffn_norm output); w: ``ffn_in`` [R+E, D], ``router_bias`` [E], ``latent_up`` [D, R],
    ``w13`` [E, 2H, R] (or ``w13.q``/``w13.s``), ``w2`` [E, R, H] (or q8)."""
    raw = F.linear(x, w["ffn_in"])
    scores, ids = route(raw, x, w["router_bias"], cfg)
    xr = raw[:, :cfg.routed_dim]
    w13, w2 = expert_weights(w, "w13", x.dtype), expert_weights(w, "w2", x.dtype)
    N, k = ids.shape
    flat_e = ids.reshape(-1)
    flat_tok = torch.arange(N, device=x.device).repeat_interleave(k)
    flat_s = scores.reshape(-1)
    out = x.new_zeros(N, cfg.routed_dim, dtype=torch.float32)
    for e in flat_e.unique().tolist():
        sel = flat_e == e
        tok = flat_tok[sel]
        h = xr.index_select(0, tok) @ w13[e].t()
        y = (h[:, 0::2] * F.silu(h[:, 1::2])) @ w2[e].t()
        out = out.index_add(0, tok, y.float() * flat_s[sel, None])
    return F.linear(out.to(x.dtype), w["latent_up"])


# ------------------------------------------------------------------------------------------- full forward
_LAYER_KEYS = {
    "gdn": ("attn_norm", "ffn_norm", "gdn_in", "conv", "out_weight", "A_log", "dt_bias", "wo"),
    "attn": ("attn_norm", "ffn_norm", "attn_in", "temp_abs", "wo"),
}


def _layer_weights(get, weights, cfg: ModelConfig, l: int, device, dtype) -> dict[str, torch.Tensor]:
    keys = list(_LAYER_KEYS["gdn" if cfg.is_gdn(l) else "attn"])
    if cfg.is_moe(l):
        keys += ["ffn_in", "router_bias", "latent_up"]
        for m in ("w13", "w2"):
            if _has(weights, f"l{l}.{m}"):
                keys += [m]
            elif _has(weights, f"l{l}.{m}.packed"):
                keys += [f"{m}.packed", f"{m}.block_scale", f"{m}.global_scale"]
            else:
                keys += [f"{m}.q", f"{m}.s"]
    else:
        keys += ["ffn_in", "ffn_out"]
    out = {}
    for k in keys:
        t = get(f"l{l}.{k}").to(device)
        keep_dtype = (
            (t.dtype in (torch.int8, torch.float32) and (k.endswith(".q") or k.endswith(".s")))
            or k.endswith((".packed", ".block_scale", ".global_scale"))
            or k in ("conv", "A_log", "dt_bias", "out_weight", "temp_abs", "router_bias")
        )
        out[k] = t if keep_dtype else t.to(dtype)
    return out


@torch.no_grad()
def forward(weights: Weights, cfg: ModelConfig, rows, device, dtype: torch.dtype = torch.float32,
            ref_rows: torch.Tensor | None = None, cu_seqlens: torch.Tensor | None = None):
    """Full-sequence forward -> (audio_logits [N, C, V], text_logits [N, text_vocab]), both softcapped, fp32.

    ``rows``: object with ``tokens`` int [N, C+1] and ``ctx`` (segments with ``codes`` [F, C], ``row``, ``rows``,
    ``x``), e.g. ``prompt.Rows``. ``ref_rows`` [G, D] overrides the reference rows (default: ``refcomp_rows`` over the
    segments, whose weights ``proj.*``/``enc.*``/``deq.*`` must then be in ``weights``). ``cu_seqlens`` packs several
    documents (positions restart, attention / GDN stay inside a document); None = one document.
    """
    get = _getter(weights)
    W = lambda n: get(n).to(device=device, dtype=dtype)  # noqa: E731
    tokens = rows.tokens.to(device=device, dtype=torch.long)
    N, C = tokens.shape[0], cfg.n_codebooks
    eps = cfg.norm_eps
    cu = torch.tensor([0, N]) if cu_seqlens is None else cu_seqlens.cpu().long()
    positions = torch.cat([torch.arange(int(b) - int(a)) for a, b in zip(cu[:-1], cu[1:])]).to(device)
    rope = rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta, device=device)

    # embeddings + reference rows + non-affine norm
    h = W("emb.audio0")[tokens[:, 0]] + W("emb.audio1")[tokens[:, 1]] + W("emb.text")[tokens[:, C]]
    ctx = list(getattr(rows, "ctx", ()) or ())
    if ctx:
        if ref_rows is None:
            ref_rows = refcomp_rows(weights, [(s.codes, s.x) for s in ctx], cfg, device, dtype=dtype, rope=rope)
        idx = torch.cat([torch.arange(s.row, s.row + s.rows) for s in ctx]).to(device)
        h = h.index_copy(0, idx, ref_rows.to(device=device, dtype=h.dtype))
    x = _rms(h, eps)

    queries = W("queries")
    bank = x.new_zeros(0, N, x.shape[1])
    docs = list(zip(cu[:-1].tolist(), cu[1:].tolist()))
    for l in range(cfg.n_layers):
        w = _layer_weights(get, weights, cfg, l, device, dtype)
        a_src = attnres_mix(bank, x, queries[2 * l], eps)
        a_in = _rms(a_src, eps, w["attn_norm"])
        if cfg.is_gdn(l):
            a = torch.cat([gdn_layer(a_in[lo:hi], w, cfg)[0] for lo, hi in docs])
        else:
            a = attention_layer(a_in, w, cfg, positions, rope, cu if cu_seqlens is not None else None)
        if cfg.starts_block(l):
            bank = torch.cat((bank, x.unsqueeze(0)))
            hh = a
        else:
            hh = x + a
        f_in = _rms(attnres_mix(bank, hh, queries[2 * l + 1], eps), eps, w["ffn_norm"])
        f = moe_layer(f_in, w, cfg) if cfg.is_moe(l) else dense_ffn(f_in, w["ffn_in"], w["ffn_out"])
        x = hh + f
        del w
    out = _rms(attnres_mix(bank, x, queries[2 * cfg.n_layers], eps), eps, W("out_norm"))
    cap = cfg.loss_softcap
    audio = F.linear(out, W("head.audio")).float().unflatten(-1, (C, -1))
    text = F.linear(out, W("head.text")).float()
    return cap * torch.tanh(audio / cap), cap * torch.tanh(text / cap)
