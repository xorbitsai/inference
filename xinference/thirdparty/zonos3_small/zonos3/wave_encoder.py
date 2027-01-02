"""Trained wave encoder of a Zonos3 checkpoint: 44.1 kHz audio -> 1024-wide latents at 15 Hz.

A checkpoint trained with a wave encoder (``wave_encoder.safetensors`` in the artifact directory, named by
``wave_encoder`` in ``config.json["model"]``) reads every context clip (voice references, transcription, translation,
and audio chat inputs) through this encoder in place of ZAC-1 codec codes passed through the frozen dequantizer.

The waveform is resampled from 44.1 kHz to 44.16 kHz (one silent frame before and two after, as in training), split
into 92-sample patches (480 Hz), and passed through six transformer stages with banded local attention and temporal
token merges down to 15 Hz. Each clip is encoded whole and alone without peak normalization.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import safetensors as st
from .audio import apply_sinc_kernel, sinc_kernel

log = logging.getLogger("zonos3.wave_encoder")

WAVE_ENCODER = "wave_encoder.safetensors"
QUERY_BLOCK_TOKENS = 256
BLOCKS_PER_PASS = 64
LAYER_NORM_EPSILON = 1e-5
ROTATION_PERIOD = 10000.0


class WaveLayer(nn.Module):
    """One transformer layer over a clip's tokens ``[tokens, width]``."""

    def __init__(self, width: int, heads: int, feedforward: int, context: int, lookahead: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.context = context
        self.lookahead = lookahead
        self.norm1 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.norm2 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        # Index 2 is the training layer's dropout (identity at inference).
        self.ffn = nn.Sequential(
            nn.Linear(width, feedforward, bias=False),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(feedforward, width, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(width))
        self.ffn_scale = nn.Parameter(torch.empty(width))
        self.rotations: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def rotation(self, positions: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Float32 cosines and sines ``[positions, 1, head_width / 2]`` from float64 phases."""
        key = (positions, device)
        if key not in self.rotations:
            frequencies = torch.exp(
                torch.arange(self.head_width // 2, device=device, dtype=torch.float64)
                * (-math.log(ROTATION_PERIOD) * 2 / self.head_width)
            )
            phases = torch.arange(positions, device=device, dtype=torch.float64)[:, None] * frequencies[None]
            self.rotations[key] = (phases.cos()[:, None].float(), phases.sin()[:, None].float())
        return self.rotations[key]

    def rotate(self, values: torch.Tensor, cosines: torch.Tensor, sines: torch.Tensor) -> torch.Tensor:
        """Apply rotary positions on ``[blocks, positions, heads, head_width]`` in float32."""
        blocks, positions = values.shape[:2]
        real, imaginary = values.float().view(blocks, positions, self.heads, self.head_width // 2, 2).unbind(-1)
        return torch.stack((real * cosines - imaginary * sines, real * sines + imaginary * cosines), -1).flatten(-2).to(
            values.dtype
        )

    def attend(self, tokens: torch.Tensor, first: int, last: int) -> torch.Tensor:
        """Banded attention output ``[last - first, width]`` for queries ``first:last``."""
        token_count, width = tokens.shape
        reach_back = self.context - 1
        window = QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        block_count = -(-(last - first) // QUERY_BLOCK_TOKENS)
        padded = block_count * QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        wide_first = max(0, first - reach_back)
        wide_last = min(token_count, first + padded - reach_back)
        query, key, value = (
            self.qkv(self.norm1(tokens[wide_first:wide_last]))
            .view(wide_last - wide_first, 3, self.heads, self.head_width)
            .unbind(1)
        )
        before = wide_first - (first - reach_back)
        after = padded - before - (wide_last - wide_first)
        key_blocks = F.pad(key, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
        value_blocks = (
            F.pad(value, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
        )
        query_first = first - wide_first
        query_blocks = F.pad(
            query[query_first : query_first + last - first],
            (0, 0, 0, 0, 0, block_count * QUERY_BLOCK_TOKENS - (last - first)),
        ).view(block_count, QUERY_BLOCK_TOKENS, self.heads, self.head_width)
        cosines, sines = self.rotation(window, tokens.device)
        query_blocks = self.rotate(
            query_blocks,
            cosines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
            sines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
        )
        key_blocks = self.rotate(key_blocks, cosines, sines)
        in_clip = torch.zeros(padded, dtype=torch.bool, device=tokens.device)
        in_clip[before : before + wide_last - wide_first] = True
        distance = (
            torch.arange(QUERY_BLOCK_TOKENS, device=tokens.device)[:, None]
            + reach_back
            - torch.arange(window, device=tokens.device)[None]
        )
        in_band = (distance >= -self.lookahead) & (distance < self.context)
        mask = (in_band[None] & in_clip.unfold(0, window, QUERY_BLOCK_TOKENS)[:, None]) | (distance == 0)[None]
        attended = F.scaled_dot_product_attention(
            query_blocks.transpose(1, 2),
            key_blocks.transpose(1, 2),
            value_blocks.transpose(1, 2),
            attn_mask=mask[:, None],
        )
        return self.attention_out(attended.transpose(1, 2).reshape(-1, width)[: last - first])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pass_tokens = BLOCKS_PER_PASS * QUERY_BLOCK_TOKENS
        parts: list[torch.Tensor] = []
        for first in range(0, tokens.shape[0], pass_tokens):
            last = min(tokens.shape[0], first + pass_tokens)
            part = tokens[first:last] + self.attention_scale * self.attend(tokens, first, last)
            parts.append(part + self.ffn_scale * self.ffn(self.norm2(part)))
        return torch.cat(parts)


class WaveStage(nn.Module):
    """Layers at one token rate between input/output projections, followed by a temporal token merge."""

    def __init__(
        self,
        input_width: int | None,
        width: int,
        output_width: int,
        layers: int,
        heads: int,
        feedforward: int,
        context: int,
        lookahead: int,
        merge_after: int,
    ) -> None:
        super().__init__()
        self.input_proj: nn.Module = nn.Identity() if input_width is None else nn.Linear(input_width, width, bias=False)
        self.layers = nn.ModuleList(WaveLayer(width, heads, feedforward, context, lookahead) for _ in range(layers))
        self.output_proj = nn.Linear(width, output_width, bias=False)
        self.merge_after = merge_after

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.input_proj(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.output_proj(tokens)
        return (
            tokens.view(-1, self.merge_after, tokens.shape[1])
            .transpose(1, 2)
            .reshape(-1, self.merge_after * tokens.shape[1])
        )


class WaveEncoder(nn.Module):
    """Mono float32 audio ``[samples]`` at 44.1 kHz -> float32 latents ``[frames, latent_dim]`` at 15 Hz."""

    def __init__(self, layout: dict, shapes: dict[str, tuple[int, ...]]) -> None:
        super().__init__()
        self.sample_rate = int(layout["sample_rate"])
        self.internal_sample_rate = int(layout["internal_sample_rate"])
        self.frame_samples = int(layout["frame_samples"])
        self.internal_frame_samples = int(layout["internal_frame_samples"])
        self.patch_samples = int(layout["patch_samples"])
        self._resample_gcd = math.gcd(self.sample_rate, self.internal_sample_rate)
        kernel, width = sinc_kernel(
            self.sample_rate,
            self.internal_sample_rate,
            self._resample_gcd,
            lowpass_filter_width=int(layout["resample"]["lowpass_filter_width"]),
            rolloff=float(layout["resample"]["rolloff"]),
        )
        self._resample_width = width
        self.register_buffer("resample_kernel", kernel, persistent=False)
        self.encoder = nn.ModuleDict()
        self.stage_names: list[str] = []
        for stage in layout["stages"]:
            prefix = str(stage["prefix"])
            layer_count = len(
                {name[len(prefix) :].split(".")[2] for name in shapes if name.startswith(f"{prefix}.layers.")}
            )
            feedforward, stage_width = shapes[f"{prefix}.layers.0.ffn.0.weight"]
            input_shape = shapes.get(f"{prefix}.input_proj.weight")
            name = prefix.replace(".", "/")
            self.stage_names.append(name)
            self.encoder[name] = WaveStage(
                input_width=None if input_shape is None else input_shape[1],
                width=stage_width,
                output_width=shapes[f"{prefix}.output_proj.weight"][0],
                layers=layer_count,
                heads=int(stage["heads"]),
                feedforward=feedforward,
                context=int(stage["context"]),
                lookahead=int(layout["lookahead"]),
                merge_after=int(stage["merge_after"]),
            )
        last_stage = self.encoder[self.stage_names[-1]]
        self.latent_dim = last_stage.output_proj.out_features * last_stage.merge_after
        self.lock = threading.Lock()

    def checkpoint_state(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Map checkpoint tensor names to this module's parameter names."""
        prefixes = {name.replace("/", "."): name for name in self.stage_names}
        state: dict[str, torch.Tensor] = {}
        for checkpoint_name, tensor in weights.items():
            prefix = max((c for c in prefixes if checkpoint_name.startswith(f"{c}.")), key=len)
            state[f"encoder.{prefixes[prefix]}{checkpoint_name[len(prefix):]}"] = tensor
        return state

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode ``waveform`` (44.1 kHz mono) to float32 latents ``[frames, latent_dim]`` on CPU."""
        samples = waveform.reshape(-1)
        frame_count = -(-samples.shape[0] // self.frame_samples)
        if frame_count == 0:
            return torch.zeros((0, self.latent_dim), dtype=torch.float32)
        device = self.encoder[self.stage_names[0]].output_proj.weight.device
        with self.lock:
            padded = torch.zeros((frame_count + 3) * self.frame_samples, dtype=torch.float32, device=device)
            padded[self.frame_samples : self.frame_samples + samples.shape[0]] = samples.to(
                device=device, dtype=torch.float32
            )
            with torch.autocast(device.type, enabled=False):
                internal = apply_sinc_kernel(
                    padded[None],
                    self.sample_rate,
                    self.internal_sample_rate,
                    self._resample_gcd,
                    self.resample_kernel,
                    self._resample_width,
                )[0]
            tokens = internal[self.internal_frame_samples : (frame_count + 1) * self.internal_frame_samples].view(
                -1, self.patch_samples
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for name in self.stage_names:
                    tokens = self.encoder[name](tokens)
            return tokens.float().cpu()


def load_wave_encoder(path: str | os.PathLike, device: torch.device | str) -> WaveEncoder:
    """Load ``wave_encoder.safetensors`` (float32 weights, layout JSON in metadata) onto ``device``."""
    with st.open(path) as f:
        metadata = f.metadata
        weights = {name: f.read(name).float() for name in f.keys()}
    encoder = WaveEncoder(
        json.loads(metadata["layout"]),
        {name: tuple(tensor.shape) for name, tensor in weights.items()},
    )
    state = encoder.checkpoint_state(weights)
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if unexpected or missing:
        raise ValueError(f"wave encoder weights do not match: missing {missing}, unexpected {unexpected}")
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)
    log.info(
        "loaded wave encoder (step %s, %s params) from %s on %s",
        metadata.get("step"),
        metadata.get("parameters"),
        path,
        device,
    )
    return encoder


def layout_from_distill_config(config_path: str | os.PathLike) -> dict:
    """Build the ``wave_encoder.safetensors`` layout dict from the wave encoder's distillation ``config.json``."""
    cfg = json.loads(Path(config_path).read_text())
    model = cfg["model"]
    student = cfg["student"]
    br = model["boundary_resampler"]
    fe = student["frontend"]
    enc_stages = model["encoder_stages"]
    stage_indices = sorted(int(k) for k in student["stage_layers"])
    rates = [int(fe["patch_rate"]), *(int(enc_stages[i]["frame_rate"]) for i in stage_indices)]
    stages = [
        {
            "prefix": "encoder.0.stage",
            "heads": int(fe["num_heads"]),
            "context": int(fe["context_frames"]),
            "rate": rates[0],
            "merge_after": rates[0] // rates[1],
        }
    ]
    for pos, idx in enumerate(stage_indices):
        s = enc_stages[idx]
        rate = rates[pos + 1]
        merge = rate // rates[pos + 2] if pos + 2 < len(rates) else 1
        stages.append(
            {
                "prefix": f"encoder.{idx}",
                "heads": int(s["num_heads"]),
                "context": int(s["context_frames"]),
                "rate": rate,
                "merge_after": merge,
            }
        )
    internal_sr = int(model["internal_sample_rate"])
    return {
        "sample_rate": int(model["sample_rate"]),
        "internal_sample_rate": internal_sr,
        "frame_samples": int(model["external_samples_per_frame"]),
        "internal_frame_samples": int(model["internal_hop_length"]),
        "patch_samples": internal_sr // int(fe["patch_rate"]),
        "lookahead": int(student["lookahead_frames"]),
        "resample": {"lowpass_filter_width": int(br["lowpass_filter_width"]), "rolloff": float(br["rolloff"])},
        "stages": stages,
        "source": str(config_path),
    }


def export_wave_encoder(
    pt_path: str | os.PathLike,
    config_path: str | os.PathLike | None,
    out_path: str | os.PathLike,
    *,
    step: int | None = None,
) -> Path:
    """Convert a training ``wave_encoder.pt`` + distillation ``config.json`` into ``wave_encoder.safetensors``."""
    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    if config_path is None:
        config_path = blob.get("source", {}).get("config") if isinstance(blob, dict) else None
    if not config_path:
        raise ValueError(f"{pt_path}: wave encoder distillation config.json path not provided")
    layout = layout_from_distill_config(config_path)
    tensors = [(name, state[name].detach().to("cpu", torch.float32).contiguous()) for name in sorted(state)]
    n_params = sum(t.numel() for _, t in tensors)
    meta = {
        "layout": json.dumps(layout),
        "parameters": str(n_params),
        "step": str(step if step is not None else blob.get("step", "")),
    }
    st.write(out_path, tensors, meta)
    return Path(out_path)
