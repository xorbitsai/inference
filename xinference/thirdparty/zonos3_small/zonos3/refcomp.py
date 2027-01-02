"""Reference rows: frozen codec dequantizer + reference encoder (plain torch, cold path).

Inference-only subset of the training code ``apps/zonos/refcomp.py`` (dequantizer, ``frame_index_mixed``,
``compressed_rows``) and ``apps/zonos/refcomp_encoder.py`` (``segment_positions``, ``group_frames``, the encoder
stack and projector) with a dense per-segment SDPA attention. Weight names are those of the artifact's
``refcomp.safetensors``: ``proj.weight/bias``, ``enc.<refcomp_transformer suffix>``, ``deq.<dequantizer key>``.

Precision mirrors training: the dequantizer runs in fp32; its latents are rounded to bf16 (``prepare_batch_frames``)
before the projection and the encoder, which run in the model dtype.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel

Weights = Mapping[str, torch.Tensor] | Callable[[str], torch.Tensor]


def _getter(weights: Weights) -> Callable[[str], torch.Tensor]:
    return weights if callable(weights) and not isinstance(weights, Mapping) else weights.__getitem__


def _has(weights: Weights, name: str) -> bool:
    if isinstance(weights, Mapping):
        return name in weights
    try:
        weights(name)
    except KeyError:
        return False
    return True


def compressed_rows(frames: int, x: int) -> int:
    """Model rows that ``frames`` codec frames occupy at compression x (the last group is zero-padded)."""
    frames, x = int(frames), int(x)
    if frames < 0 or x < 1:
        raise ValueError(f"frames must be >= 0 and x >= 1, got {frames}, {x}")
    return -(-frames // x)


def frame_index_mixed(lengths, xs, width: int) -> torch.Tensor:
    """[G, width] int64: segment i groups xs[i] frames per row; slots beyond x_i (or past the segment) are -1."""
    width = int(width)
    rows, offset = [], 0
    for n, x in zip(lengths, xs):
        n, x = int(n), int(x)
        if not 1 <= x <= width:
            raise ValueError(f"segment x must be in [1, {width}], got {x}")
        g = compressed_rows(n, x)
        local = torch.arange(g, dtype=torch.long)[:, None] * x + torch.arange(width, dtype=torch.long)[None, :]
        valid = (torch.arange(width, dtype=torch.long)[None, :] < x) & (local < n)
        rows.append(torch.where(valid, local + offset, torch.full_like(local, -1)))
        offset += n
    return torch.cat(rows) if rows else torch.zeros((0, width), dtype=torch.long)


def segment_positions(cu_frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    """[F] position of every frame inside its own segment."""
    cu = cu_frames.to(torch.long)
    positions = torch.arange(n_frames, device=cu.device)
    seq_idx = torch.bucketize(positions, cu, right=True) - 1
    return positions - cu[seq_idx]


def group_frames(frames: torch.Tensor, frame_index: torch.Tensor, x: int) -> torch.Tensor:
    """[F, D] + [G, x] frame index -> [G, x * D] (zero where the index is -1)."""
    n_frames = frames.shape[0]
    padded = torch.cat((frames, frames.new_zeros((1, frames.shape[1]))), dim=0)
    index = torch.where(frame_index < 0, torch.full_like(frame_index, n_frames), frame_index)
    return padded[index.long()].reshape(index.shape[0], int(x) * frames.shape[1])


def rope_table(head_dim: int, max_seqlen: int, theta: float = 10000.0, device=None) -> torch.Tensor:
    """fp32 [max_seqlen, head_dim/2, 2] (cos, sin), built as training's ``precompute_freqs_cis``."""
    inv = (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)) ** -1
    t = torch.arange(max_seqlen, device=device, dtype=torch.float32)
    phases = torch.outer(t, inv)
    return torch.view_as_real(torch.polar(torch.ones_like(phases), phases))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., H, D] with interleaved pairs; cos/sin broadcastable to [..., H, D/2] fp32."""
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


# ------------------------------------------------------------------------------------------- dequantizer
class _CausalConvNeXt(nn.Module):
    def __init__(self, width: int, hidden: int, kernel: int):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, kernel, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden)
        self.pwconv2 = nn.Linear(hidden, width)
        self.kernel = kernel

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        x = x * keep
        h = F.conv1d(F.pad(x.t().unsqueeze(0), (self.kernel - 1, 0)), self.dwconv.weight, self.dwconv.bias,
                     groups=self.dwconv.groups)[0].t()
        return x + self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))


def _segment_ids(cu: torch.Tensor, n_frames: int) -> torch.Tensor:
    return torch.searchsorted(cu[1:].contiguous(), torch.arange(n_frames, device=cu.device, dtype=cu.dtype), right=True)


class RefcompDequantizer(nn.Module):
    """Frozen codes [F, 10] -> z [F, latent_dim] fp32, each segment dequantized as if alone."""

    def __init__(self, n_residual: int = 9, codebook_size: int = 4096, codebook_dim: int = 8, width: int = 768,
                 hidden: int = 2048, depth: int = 4, latent_dim: int = 1024, kernel: int = 7):
        super().__init__()
        self.sem_codebook = nn.Embedding(codebook_size, codebook_dim)
        self.sem_out = nn.Linear(codebook_dim, width)
        self.head = nn.ModuleList([_CausalConvNeXt(width, hidden, kernel) for _ in range(depth)])
        self.head_out = nn.Linear(width, latent_dim)
        self.res_codebooks = nn.ModuleList([nn.Embedding(codebook_size, codebook_dim) for _ in range(n_residual)])
        self.res_out = nn.ModuleList([nn.Linear(codebook_dim, latent_dim) for _ in range(n_residual)])
        self.n_codebooks = 1 + n_residual
        self.width, self.latent_dim, self.gap = width, latent_dim, kernel - 1
        self.requires_grad_(False)

    @classmethod
    def from_weights(cls, weights: Weights, device, prefix: str = "deq.") -> "RefcompDequantizer":
        """Shape inferred from the tensors; parameters fp32."""
        get = _getter(weights)
        depth = 0
        while _has(weights, f"{prefix}head.{depth}.dwconv.weight"):
            depth += 1
        n_res = 0
        while _has(weights, f"{prefix}res_codebooks.{n_res}.weight"):
            n_res += 1
        size, cdim = get(f"{prefix}sem_codebook.weight").shape
        width = get(f"{prefix}sem_out.weight").shape[0]
        hidden = get(f"{prefix}head.0.pwconv1.weight").shape[0]
        kernel = get(f"{prefix}head.0.dwconv.weight").shape[-1]
        latent = get(f"{prefix}head_out.weight").shape[0]
        with torch.device("meta"):
            model = cls(n_res, size, cdim, width, hidden, depth, latent, kernel)
        state = {k: get(prefix + k).to(device=device, dtype=torch.float32) for k in model.state_dict()}
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    @torch.no_grad()
    def latents(self, codes: torch.Tensor, cu_frames: torch.Tensor) -> torch.Tensor:
        device = self.sem_out.weight.device
        codes = codes.to(device=device, dtype=torch.long)
        cu = cu_frames.to(device=device, dtype=torch.long)
        n_frames, n_segments = int(codes.shape[0]), int(cu.numel()) - 1
        if n_frames == 0:
            return torch.zeros((0, self.latent_dim), device=device, dtype=torch.float32)
        segment = _segment_ids(cu, n_frames)
        gidx = torch.arange(n_frames, device=device) + self.gap * (segment + 1)
        n_flat = n_frames + self.gap * n_segments
        q = torch.zeros((n_flat, self.width), device=device, dtype=torch.float32)
        keep = torch.zeros((n_flat, 1), device=device, dtype=torch.float32)
        q[gidx] = self.sem_out(self.sem_codebook(codes[:, 0]))
        keep.index_fill_(0, gidx, 1.0)
        for block in self.head:
            q = block(q, keep)
        z = self.head_out(q[gidx])
        for i, (codebook, out) in enumerate(zip(self.res_codebooks, self.res_out)):
            z = z + out(codebook(codes[:, i + 1]))
        return z


# ------------------------------------------------------------------------------------------- encoder
def dense_varlen_attention(q, k, v, cu_frames) -> torch.Tensor:
    """Bidirectional attention inside every segment; q, k, v [F, H, D]. Memory-efficient/math SDPA only: the default
    cuDNN backend builds a plan per new length (~0.4 s on the first reference of every length)."""
    from .codec.codec_transformer import CODEC_ATTENTION_BACKEND_LOCK, CODEC_ATTENTION_BACKENDS

    out = torch.empty_like(q)
    cu = cu_frames.tolist()
    with CODEC_ATTENTION_BACKEND_LOCK, sdpa_kernel(CODEC_ATTENTION_BACKENDS):
        for lo, hi in zip(cu[:-1], cu[1:]):
            if hi > lo:
                qs, ks, vs = (t[lo:hi].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                out[lo:hi] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)[0].transpose(0, 1)
    return out


class RefcompEncoder:
    """Reference encoder forward over artifact tensors ``enc.*`` in ``dtype``."""

    def __init__(self, weights: Weights, head_dim: int, x: int, norm_eps: float, device, dtype, prefix: str = "enc."):
        get = _getter(weights)
        self.w = lambda n: get(prefix + n).to(device=device, dtype=dtype)
        n = 0
        while _has(weights, f"{prefix}layers.{n}.wqkv.weight"):
            n += 1
        self.n_layers, self.head_dim, self.x, self.eps = n, int(head_dim), int(x), float(norm_eps)

    def _norm(self, x, name):
        return F.rms_norm(x, (x.shape[-1],), self.w(name), eps=self.eps)

    def __call__(self, z, cu_frames, frame_index, rope) -> torch.Tensor:
        """z [F, latent] (dtype), cu_frames [S+1], frame_index [G, x], rope fp32 [L, hd/2, 2] -> [G, out_dim]."""
        cs = rope[segment_positions(cu_frames, z.shape[0])]
        cos, sin = cs[..., 0].unsqueeze(1), cs[..., 1].unsqueeze(1)
        h = F.linear(self._norm(z, "in_norm.weight"), self.w("w_in.weight"))
        hd = self.head_dim
        for i in range(self.n_layers):
            p = f"layers.{i}."
            a = self._norm(h, p + "attention_norm.weight")
            qkv = F.linear(a, self.w(p + "wqkv.weight")).unflatten(-1, (-1, hd))
            q, k, v = qkv.split(qkv.shape[1] // 3, dim=-2)
            q = F.rms_norm(q, (hd,), eps=1e-6) * self.w(p + "temp").abs().view(1, -1, 1)
            k = F.rms_norm(k, (hd,), eps=1e-6)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            o = dense_varlen_attention(q, k, v, cu_frames)
            h = h + F.linear(o.flatten(-2), self.w(p + "wo.weight"))
            ag, g = F.linear(self._norm(h, p + "ffn_norm.weight"), self.w(p + "w13.weight")).chunk(2, dim=-1)
            h = h + F.linear(ag * F.silu(g), self.w(p + "w2.weight"))
        h = self._norm(h, "out_norm.weight")
        rows = group_frames(h, frame_index, self.x)
        return F.linear(F.gelu(F.linear(rows, self.w("proj1.weight"))), self.w("proj2.weight"))


@torch.no_grad()
def refcomp_rows(weights: Weights, segments: Sequence[tuple[torch.Tensor, int]], cfg, device,
                 dtype: torch.dtype = torch.bfloat16, rope: torch.Tensor | None = None) -> torch.Tensor:
    """Reference rows [G, dim] for context segments ``[(codes_or_latents, x), ...]`` in order:
    ``refcomp_projection(group_frames(z, fi, X)) + refcomp_transformer(z, cu, fi)`` with z the bf16-rounded latents.

    Integer segments ``[F, 10]`` are ZAC-1 codec codes passed through the frozen dequantizer; floating-point segments
    ``[F, latent_dim]`` are wave-encoder latents and bypass the dequantizer."""
    get = _getter(weights)
    X = int(cfg.refcomp_x)
    dim = get("proj.weight").shape[0]
    if not segments:
        return torch.zeros((0, dim), device=device, dtype=dtype)
    lengths = [int(c.shape[0]) for c, _ in segments]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long, device=device)
    fi = frame_index_mixed(lengths, [x for _, x in segments], X).to(device)
    if all(c.is_floating_point() for c, _ in segments):
        z = torch.cat([c.to(device=device, dtype=torch.bfloat16) for c, _ in segments]).to(dtype)
    elif not any(c.is_floating_point() for c, _ in segments):
        deq = RefcompDequantizer.from_weights(weights, device)
        codes = torch.cat([c.to(device=device, dtype=torch.long) for c, _ in segments])
        z = deq.latents(codes, cu).to(torch.bfloat16).to(dtype)
    else:
        deq = RefcompDequantizer.from_weights(weights, device)
        parts = []
        for c, _ in segments:
            if c.is_floating_point():
                parts.append(c.to(device=device, dtype=torch.bfloat16).to(dtype))
            else:
                seg_cu = torch.tensor([0, int(c.shape[0])], dtype=torch.long, device=device)
                parts.append(deq.latents(c.to(device=device, dtype=torch.long), seg_cu).to(torch.bfloat16).to(dtype))
        z = torch.cat(parts)
    if rope is None:
        rope = rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta, device=device)
    proj = F.linear(group_frames(z, fi, X), get("proj.weight").to(device=device, dtype=dtype),
                    get("proj.bias").to(device=device, dtype=dtype))
    enc = RefcompEncoder(weights, cfg.refcomp_enc_head_dim, X, cfg.norm_eps, device, dtype)
    return proj + enc(z, cu, fi, rope.to(device))
