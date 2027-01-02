# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""3D M-RoPE helpers used by DreamLite2 v2.7.3."""

from __future__ import annotations

import torch
from torch import nn


def get_3d_mrope_freqs(
    t_pos: torch.Tensor,
    h_pos: torch.Tensor,
    w_pos: torch.Tensor,
    head_dim: int,
    axes_dim: tuple[int, int, int] | None = None,
    theta: float = 10000.0,
    device=None,
    dtype=torch.float32,
):
    """Build Qwen-style axial time/height/width rotary tables."""

    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    if axes_dim is None:
        time_dim = half // 3
        remainder = half - time_dim
        height_dim = remainder // 2
        width_dim = remainder - height_dim
        axes_dim = (time_dim, height_dim, width_dim)
    if sum(axes_dim) != half:
        raise ValueError(f"axes_dim {axes_dim} must sum to head_dim//2 = {half}")

    def axis_freqs(position: torch.Tensor, dimension: int) -> torch.Tensor:
        if dimension == 0:
            return position.new_zeros((position.shape[0], 0), dtype=torch.float32)
        inverse = 1.0 / (
            theta
            ** (
                torch.arange(
                    0,
                    dimension,
                    device=device,
                    dtype=torch.float32,
                )
                / dimension
            )
        )
        return torch.outer(position.to(torch.float32), inverse)

    angles = torch.cat(
        [
            axis_freqs(t_pos, axes_dim[0]),
            axis_freqs(h_pos, axes_dim[1]),
            axis_freqs(w_pos, axes_dim[2]),
        ],
        dim=-1,
    )
    embedding = torch.cat([angles, angles], dim=-1)
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


def build_grid_positions(height: int, width: int, t_index: int = 0, device=None):
    """Return row-major time/height/width position vectors for one grid."""

    rows = torch.arange(height, device=device)
    columns = torch.arange(width, device=device)
    grid_h = rows[:, None].expand(height, width).reshape(-1)
    grid_w = columns[None, :].expand(height, width).reshape(-1)
    grid_t = torch.full(
        (height * width,),
        int(t_index),
        device=device,
        dtype=torch.long,
    )
    return grid_t, grid_h, grid_w


def _rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


def apply_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
):
    """Apply rotary embeddings to ``[B, heads, tokens, head_dim]`` tensors."""

    if cosine.ndim == 2 and sine.ndim == 2:
        cosine = cosine[None, None].to(query.dtype)
        sine = sine[None, None].to(query.dtype)
    elif cosine.ndim == 3 and sine.ndim == 3:
        if cosine.shape != sine.shape:
            raise ValueError(
                "Batched RoPE cosine/sine shapes must match, got "
                f"{tuple(cosine.shape)} and {tuple(sine.shape)}"
            )
        if cosine.shape[0] != query.shape[0] or cosine.shape[1] != query.shape[2]:
            raise ValueError(
                "Batched RoPE table must match query batch and sequence, got "
                f"table={tuple(cosine.shape)}, query={tuple(query.shape)}"
            )
        cosine = cosine[:, None].to(query.dtype)
        sine = sine[:, None].to(query.dtype)
    else:
        raise ValueError(
            "RoPE cosine/sine must both be [N,D] or [B,N,D], got "
            f"{tuple(cosine.shape)} and {tuple(sine.shape)}"
        )
    return (
        query * cosine + _rotate_half(query) * sine,
        key * cosine + _rotate_half(key) * sine,
    )


class PlainFFN(nn.Module):
    """Token-wise Linear-GELU-Linear feed-forward network."""

    def __init__(self, dim: int, mlp_ratio: float = 2.5):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(tensor)))
