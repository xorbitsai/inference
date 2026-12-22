"""Inference components of the DiT flow model.

The release takes one music token per audio frame, two text embeddings and the
learned null vocal reference. The solver calls the same conditional forward
for a complete song or for the valid portion of a streaming window.
"""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [N] or [N, T] — values in [0, 1] for GRN signal ratio.
        Returns:
            [..., hidden_dim] embedding.
        """
        # Flatten leading dims so we can run the sinusoid uniformly
        original_shape = t.shape
        t_flat = t.reshape(-1)
        t_freq = self.timestep_embedding(t_flat, self.frequency_embedding_size)
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        # Restore leading dims
        return t_emb.reshape(*original_shape, -1)


def pack_per_sample_flat_audio_optional_t(
    prompt_h: torch.Tensor,
    lyric_h: torch.Tensor,
    vocal_ref_h: Optional[torch.Tensor],
    t_h: Optional[torch.Tensor],
    audio_h_flat: torch.Tensor,
    prompt_lens: torch.Tensor,
    lyric_lens: torch.Tensor,
    audio_lens_patched: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack `[prompt, lyric, optional vocal-ref, optional t-token, audio]` per sample.

    Args:
        prompt_h: ``[1, sum(prompt_lens), H]`` packed prompt hidden states.
        lyric_h: ``[1, sum(lyric_lens), H]`` packed lyric hidden states.
        vocal_ref_h: ``[N, V, H]`` per-sample vocal-reference tokens, or None.
        t_h: ``[N, T, H]`` per-sample timestep tokens, or None (block_adaln).
        audio_h_flat: ``[sum(audio_lens_patched), H]`` packed audio patches.
        prompt_lens, lyric_lens, audio_lens_patched: ``[N]`` per-sample lengths.

    Returns:
        ``(packed [1, total_len, H], position_ids [1, total_len])``; position ids
        restart at 0 for each sample, which is how packed attention finds the
        sample boundaries.
    """
    device = audio_h_flat.device
    prompt_lens = prompt_lens.to(device=device, dtype=torch.long)
    lyric_lens = lyric_lens.to(device=device, dtype=torch.long)
    audio_lens_patched = audio_lens_patched.to(device=device, dtype=torch.long)
    num_vocal_tokens = 0 if vocal_ref_h is None else vocal_ref_h.shape[1]
    num_t_tokens = 0 if t_h is None else t_h.shape[1]

    # Step 1: per-output-position sample id and position relative to that sample's start.
    sample_lens = prompt_lens + lyric_lens + audio_lens_patched + num_vocal_tokens + num_t_tokens
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    prompt_starts = torch.cumsum(prompt_lens, dim=0) - prompt_lens
    lyric_starts = torch.cumsum(lyric_lens, dim=0) - lyric_lens
    audio_starts = torch.cumsum(audio_lens_patched, dim=0) - audio_lens_patched

    total_len = int(sample_lens.sum().item())
    positions = torch.arange(total_len, device=device)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]

    # Step 2: classify every output position into its segment.
    p_len = prompt_lens[sample_ids]
    l_len = lyric_lens[sample_ids]
    text_end = p_len + l_len
    vocal_end = text_end + num_vocal_tokens
    t_end = vocal_end + num_t_tokens

    is_prompt = rel_pos < p_len
    is_lyric = (rel_pos >= p_len) & (rel_pos < text_end)
    is_vocal = (rel_pos >= text_end) & (rel_pos < vocal_end)
    is_t = (rel_pos >= vocal_end) & (rel_pos < t_end)
    is_audio = rel_pos >= t_end

    # Step 3: concatenate all sources into one table and compute a gather index into it,
    # so the whole packing is a single vectorized gather (no per-sample Python loop).
    vocal_flat = (
        audio_h_flat.new_empty((0, audio_h_flat.shape[-1]))
        if vocal_ref_h is None
        else vocal_ref_h.reshape(-1, vocal_ref_h.shape[-1])
    )
    t_flat = audio_h_flat.new_empty((0, audio_h_flat.shape[-1])) if t_h is None else t_h.reshape(-1, t_h.shape[-1])
    source = torch.cat([prompt_h[0], lyric_h[0], vocal_flat, t_flat, audio_h_flat], dim=0)
    prompt_offset = 0
    lyric_offset = prompt_h.shape[1]
    vocal_offset = lyric_offset + lyric_h.shape[1]
    t_offset = vocal_offset + vocal_flat.shape[0]
    audio_offset = t_offset + t_flat.shape[0]

    source_idx = torch.empty(total_len, device=device, dtype=torch.long)
    source_idx[is_prompt] = prompt_offset + prompt_starts[sample_ids[is_prompt]] + rel_pos[is_prompt]
    source_idx[is_lyric] = lyric_offset + lyric_starts[sample_ids[is_lyric]] + rel_pos[is_lyric] - p_len[is_lyric]
    if vocal_ref_h is not None:
        source_idx[is_vocal] = (
            vocal_offset + sample_ids[is_vocal] * num_vocal_tokens + rel_pos[is_vocal] - text_end[is_vocal]
        )
    if t_h is not None:
        source_idx[is_t] = t_offset + sample_ids[is_t] * num_t_tokens + rel_pos[is_t] - vocal_end[is_t]
    source_idx[is_audio] = audio_offset + audio_starts[sample_ids[is_audio]] + rel_pos[is_audio] - t_end[is_audio]

    packed = source[source_idx].unsqueeze(0)
    position_ids = rel_pos.unsqueeze(0)
    return packed, position_ids


def extract_audio_segments_flat(
    packed_out: torch.Tensor,
    prompt_lens: torch.Tensor,
    lyric_lens: torch.Tensor,
    audio_lens_patched: torch.Tensor,
    num_pt_tokens: int = 1,
    num_vocal_tokens: int = 0,
) -> torch.Tensor:
    """Inverse of pack_per_sample_flat_audio; returns [Total_audio_patches, hidden].

    Vectorized: assigns each packed position to its sample via `bucketize` on sample start offsets,
    then keeps the positions after that sample's prompt, lyric, vocal and pt tokens.
    `num_vocal_tokens` must match the number of vocal-reference tokens packed before pt (default 0).
    """
    device = packed_out.device
    prompt_lens = prompt_lens.to(device=device, dtype=torch.long)
    lyric_lens = lyric_lens.to(device=device, dtype=torch.long)
    audio_lens_patched = audio_lens_patched.to(device=device, dtype=torch.long)
    sample_lens = prompt_lens + lyric_lens + audio_lens_patched + num_vocal_tokens + num_pt_tokens
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    total_len = int(sample_lens.sum().item())
    if total_len == 0:
        return packed_out.new_empty((0, packed_out.shape[-1]))
    positions = torch.arange(total_len, device=device)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]
    audio_start = prompt_lens[sample_ids] + lyric_lens[sample_ids] + num_vocal_tokens + num_pt_tokens
    is_audio = rel_pos >= audio_start
    return packed_out[0, positions[is_audio]]


class FlowText2Music(nn.Module):
    """The in-context timestep, final-norm, patch-one path used by Flash."""

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))

    def forward(self, value, source, chunk_mask, music_tokens, time, prompt, lyric):
        """Run the forward at one ODE time on one song, including its padded tail."""
        dtype = self.proj_in.weight.dtype
        length = len(value)
        device = value.device
        pos = torch.arange(length, device=device)
        # Each call starts at the training silence prefix. Time IDs mark every fifth frame.
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        target_emb = self.target_proj(value.to(dtype))
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        audio_4d_flat = torch.cat([target_emb, src_emb, mask_emb, time_emb], dim=-1)
        # These are the patch_size == 1 branches of the native patchifier and depatchifier.
        audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        audio_h = audio_h + music_h

        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = self.vocal_ref_encoder.null_token.to(prompt_h.dtype)
        time_h = self.t_embed(time).unsqueeze(1)
        prompt_lens = torch.tensor([prompt_h.shape[1]], device=device)
        lyric_lens = torch.tensor([lyric_h.shape[1]], device=device)
        audio_lens = torch.tensor([length], device=device)
        packed, pos_ids = pack_per_sample_flat_audio_optional_t(
            prompt_h, lyric_h, vocal, time_h, audio_h, prompt_lens, lyric_lens, audio_lens
        )
        positions = self.transformer.positions(packed.shape[1], packed.dtype)
        hidden = self.transformer(packed, positions, reverse=pos_ids[0].flip(0), audio_start=packed.shape[1] - length)
        audio_out = extract_audio_segments_flat(
            hidden, prompt_lens, lyric_lens, audio_lens, num_pt_tokens=1, num_vocal_tokens=1
        )
        depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(depatched)
