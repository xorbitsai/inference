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

from collections.abc import Mapping
from typing import Any
import os
import socket

import torch
import torch.nn.functional as F
from torch import nn

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.utils import logging
from diffusers.models.attention import AttentionMixin
from diffusers.models.attention_processor import Attention, SanaLinearAttnProcessor2_0
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
)
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormSingle

from .compat import (
    DeviceAwareRMSNorm as RMSNorm,
    apply_lora_scale,
    make_rms_norms_device_aware,
)
from .rope import PlainFFN, apply_rope, build_grid_positions, get_3d_mrope_freqs


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class GLUMBConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: float = 4,
        norm_type: str | None = None,
        residual_connection: bool = True,
    ) -> None:
        super().__init__()

        hidden_channels = int(expand_ratio * in_channels)
        self.norm_type = norm_type
        self.residual_connection = residual_connection

        self.nonlinearity = nn.SiLU()
        self.conv_inverted = nn.Conv2d(in_channels, hidden_channels * 2, 1, 1, 0)
        self.conv_depth = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, 3, 1, 1, groups=hidden_channels * 2)
        self.conv_point = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)

        self.norm = None
        if norm_type == "rms_norm":
            self.norm = RMSNorm(out_channels, eps=1e-5, elementwise_affine=True, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.residual_connection:
            residual = hidden_states

        hidden_states = self.conv_inverted(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)

        hidden_states = self.conv_depth(hidden_states)
        hidden_states, gate = torch.chunk(hidden_states, 2, dim=1)
        hidden_states = hidden_states * self.nonlinearity(gate)

        hidden_states = self.conv_point(hidden_states)

        if self.norm_type == "rms_norm":
            # move channel to the last dimension so we apply RMSnorm across channel dimension
            hidden_states = self.norm(hidden_states.movedim(1, -1)).movedim(-1, 1)

        if self.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states


class DreamLite2ConvNeXtBlock(nn.Module):
    """
    ConvNeXt block with FiLM-style time conditioning, used in DreamLite2 Down/Up stages.

    Structure:
        x -> dwconv(7x7) -> LN -> 1x1 conv (C->ratio*C) -> GELU
          -> FiLM(scale, shift = MLP(t_emb))
          -> 1x1 conv (ratio*C -> C, zero-init)
          -> residual (+ x)

    Notes:
        - Uses channels-last LN/Linear for efficiency (NHWC during MLP block).
        - Last pointwise conv is zero-initialized so the block starts as identity.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        ffn_ratio: int = 3,
        time_emb_dim: int | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        padding = kernel_size // 2

        # Spatial mixing (cheap, depthwise)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)

        # Channel mixing (NHWC for efficiency)
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.pw1 = nn.Linear(dim, ffn_ratio * dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(ffn_ratio * dim, dim)

        # Zero-init last pointwise so block is identity at start
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

        # FiLM conditioning (optional)
        if time_emb_dim is not None:
            self.film = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, 2 * dim))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        else:
            self.film = None

    def forward(self, hidden_states: torch.Tensor, time_emb: torch.Tensor | None = None) -> torch.Tensor:
        residual = hidden_states

        # Spatial
        x = self.dwconv(hidden_states)

        # Channel mixing in NHWC
        x = x.permute(0, 2, 3, 1)               # [B, H, W, C]
        x = self.norm(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        x = x.permute(0, 3, 1, 2)               # [B, C, H, W]

        # FiLM
        if self.film is not None and time_emb is not None:
            scale_shift = self.film(time_emb)           # [B, 2*C]
            scale, shift = scale_shift.chunk(2, dim=-1)
            x = x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]

        return residual + x


class DreamLite2ModulatedNorm(nn.Module):
    def __init__(self, dim: int, elementwise_affine: bool = False, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor, scale_shift_table: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        shift, scale = (scale_shift_table[None] + temb[:, None].to(scale_shift_table.device)).chunk(2, dim=1)
        hidden_states = hidden_states * (1 + scale) + shift
        return hidden_states


class DreamLite2CombinedTimestepGuidanceEmbeddings(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

        self.guidance_condition_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.guidance_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)

    def forward(self, timestep: torch.Tensor, guidance: torch.Tensor = None, hidden_dtype: torch.dtype = None):
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=hidden_dtype))  # (N, D)

        guidance_proj = self.guidance_condition_proj(guidance)
        guidance_emb = self.guidance_embedder(guidance_proj.to(dtype=hidden_dtype))
        conditioning = timesteps_emb + guidance_emb

        return self.linear(self.silu(conditioning)), conditioning


class DreamLite2AttnProcessor2_0:
    r"""
    Processor for implementing scaled dot-product attention (enabled by default if you're using PyTorch 2.0).
    """

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("DreamLite2AttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        sequence_length = (
            hidden_states.shape[1]
            if encoder_hidden_states is None
            else encoder_hidden_states.shape[1]
        )

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query_head_dim = query.shape[-1] // attn.heads
        key_heads = getattr(attn, "kv_heads", attn.heads)
        key_head_dim = key.shape[-1] // key_heads
        query = query.view(batch_size, -1, attn.heads, query_head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, key_heads, key_head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, key_heads, key_head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if key_heads != attn.heads:
            if attn.heads % key_heads != 0:
                raise ValueError(
                    f"Cannot expand {key_heads} KV heads to {attn.heads} query heads."
                )
            repeat_factor = attn.heads // key_heads
            key = key.repeat_interleave(repeat_factor, dim=1)
            value = value.repeat_interleave(repeat_factor, dim=1)

        if attention_mask is not None:
            # Build the SDPA mask only after projection: the encoder output
            # length can differ from the tokenizer mask length in validation
            # (e.g. text embeddings [B, 6, C] with a mask of length 18).
            raw_mask = attention_mask
            if raw_mask.ndim not in (2, 3, 4):
                raise ValueError(
                    f"Expected a 2D, 3D, or 4D attention mask, got shape {raw_mask.shape}."
                )
            if raw_mask.shape[0] != batch_size:
                if raw_mask.shape[0] < batch_size and batch_size % raw_mask.shape[0] == 0:
                    raw_mask = raw_mask.repeat_interleave(
                        batch_size // raw_mask.shape[0], dim=0
                    )
                else:
                    raise ValueError(
                        f"Attention mask batch dimension {raw_mask.shape[0]} is "
                        f"incompatible with query batch size {batch_size}."
                    )
            if raw_mask.ndim == 2:
                attention_mask = raw_mask[:, None, None, :]
            elif raw_mask.ndim == 3:
                if raw_mask.shape[0] == batch_size:
                    attention_mask = raw_mask[:, None, :, :]
                elif raw_mask.shape[0] % batch_size == 0:
                    mask_heads = raw_mask.shape[0] // batch_size
                    attention_mask = raw_mask.view(
                        batch_size, mask_heads, raw_mask.shape[1], raw_mask.shape[2]
                    )
                else:
                    raise ValueError(
                        f"3D attention mask shape {raw_mask.shape} is incompatible "
                        f"with batch size {batch_size}."
                    )
            else:
                attention_mask = raw_mask
            if attention_mask.shape[1] == 1:
                attention_mask = attention_mask.expand(
                    batch_size, attn.heads, attention_mask.shape[2], attention_mask.shape[3]
                )
            elif attention_mask.shape[1] != attn.heads:
                if attn.heads % attention_mask.shape[1] != 0:
                    raise ValueError(
                        f"Cannot expand attention mask with {attention_mask.shape[1]} heads "
                        f"to {attn.heads} attention heads."
                    )
                attention_mask = attention_mask.repeat_interleave(
                    attn.heads // attention_mask.shape[1], dim=1
                )
            query_length = query.shape[2]
            key_length = key.shape[2]
            attention_mask = attention_mask[:, :, :query_length, :key_length]
            if attention_mask.shape[2] == 1 and query_length != 1:
                attention_mask = attention_mask.expand(
                    batch_size, attn.heads, query_length, key_length
                )
            elif attention_mask.shape[2] != query_length:
                attention_mask = F.pad(
                    attention_mask,
                    (0, max(0, key_length - attention_mask.shape[3]),
                     0, max(0, query_length - attention_mask.shape[2])),
                )[:, :, :query_length, :key_length]
            if attention_mask.shape[3] < key_length:
                attention_mask = F.pad(
                    attention_mask, (0, key_length - attention_mask.shape[3])
                )

        # the output of sdp = (batch, num_heads, seq_len, head_dim)
        # TODO: add support for attn.scale when we move to Torch 2.1
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * query_head_dim
        )
        hidden_states = hidden_states.to(query.dtype)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states


class DreamLite2RoPELinearAttnProcessor:
    r"""SANA *linear* attention with 3D M-RoPE on the NUMERATOR ONLY (v2.7.2).

    Follows SANA-Video (arXiv:2509.24695): RoPE is applied to the feature maps
    in the numerator but NOT the denominator normalizer:

        out = [ RoPE(phi(Q)) . sum_j RoPE(phi(K_j))^T V_j ]
              / [ phi(Q) . sum_j phi(K_j)^T ]

    phi = ELU(x) + 1. Keeps O(N) linear attention and the v2.7.1 weight
    layout; only the compute path adds rotary position to the numerator.
    """

    def __init__(self, debug_name: str = "linear_attn"):
        self.debug_name = debug_name
        self._debug_print_count = 0

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        original_dtype = hidden_states.dtype

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        # qk_norm is defined over one attention head. Reshape before applying
        # it; NPU RMSNorm rejects the flattened heads * head_dim shape.
        query = query.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # ELU(x) + 1 keeps the feature map strictly positive, preventing the
        # raw denominator from becoming exactly zero for sparse ReLU features.
        query = F.elu(query.float()) + 1.0
        key = F.elu(key.float()) + 1.0
        value = value.float()

        # RoPE'd copies for the numerator; raw phi(Q)/phi(K) for the denominator.
        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            query_r, key_r = apply_rope(query, key, cos, sin)
        else:
            query_r, key_r = query, key

        q_r = query_r.transpose(-1, -2)          # [B,H,D,N]
        v = value.transpose(-1, -2)               # [B,H,D,N]
        kv = torch.matmul(v, key_r)               # [B,H,D,D]
        num = torch.matmul(kv, q_r)               # [B,H,D,N]

        q_raw = query.transpose(-1, -2)           # [B,H,D,N]
        k_sum = key.sum(dim=2, keepdim=True).transpose(-1, -2)  # [B,H,D,1]
        den = (q_raw * k_sum).sum(dim=2, keepdim=True)          # [B,H,1,N]

        # The numerator/denominator are accumulated in fp32, but the result
        # is fed back to a bf16 model. A 1e-15 floor is too small when the
        # ReLU feature sums are close to zero and can create huge activations
        # before the cast back to the model dtype.
        den_safe = den.clamp_min(1e-6)
        hidden_states = num / den_safe

        if os.environ.get("DREAMLITE_DEBUG_ATTN", "0") == "1":
            threshold = float(os.environ.get("DREAMLITE_DEBUG_ATTN_THRESHOLD", "100.0"))
            max_prints = int(os.environ.get("DREAMLITE_DEBUG_ATTN_MAX_PRINTS", "20"))
            output_abs = hidden_states.detach().float().abs()
            den_flat = den.detach().float().reshape(-1)
            if (
                self._debug_print_count < max_prints
                and (
                    not torch.isfinite(hidden_states).all()
                    or output_abs.max().item() > threshold
                    or den_flat.min().item() < 1e-6
                )
            ):
                self._debug_print_count += 1
                num_flat = num.detach().float().abs().reshape(-1)
                output_flat = output_abs.reshape(-1)
                ratio_index = int(output_flat.argmax().item())
                ratio_shape = output_abs.shape
                ratio_index_tuple = []
                remaining_index = ratio_index
                for dimension in reversed(ratio_shape):
                    ratio_index_tuple.append(remaining_index % dimension)
                    remaining_index //= dimension
                ratio_index_tuple.reverse()
                ratio_batch, ratio_head, ratio_channel, ratio_token = ratio_index_tuple
                ratio_num = num.detach().float()[
                    ratio_batch, ratio_head, ratio_channel, ratio_token
                ]
                ratio_den = den.detach().float()[
                    ratio_batch, ratio_head, 0, ratio_token
                ]
                raw_q_abs = query.detach().float().abs()
                raw_k_abs = key.detach().float().abs()
                rotary_q_abs = query_r.detach().float().abs()
                rotary_k_abs = key_r.detach().float().abs()

                def quantile(values, fraction):
                    return torch.quantile(values, fraction).item()

                print(
                    "[DreamLite2][rope-attn-debug] "
                    f"host={socket.gethostname()} "
                    f"rank={os.environ.get('RANK', '-1')} "
                    f"block={self.debug_name} "
                    f"den_min={den_flat.min().item():.6e} "
                    f"den_p01={quantile(den_flat, 0.01):.6e} "
                    f"den_p50={quantile(den_flat, 0.50):.6e} "
                    f"num_abs_p99={quantile(num_flat, 0.99):.6e} "
                    f"ratio_abs_p99={quantile(output_flat, 0.99):.6e} "
                    f"ratio_abs_max={output_flat.max().item():.6e} "
                    f"ratio_argmax=(b{ratio_batch},h{ratio_head},"
                    f"c{ratio_channel},n{ratio_token}) "
                    f"num_at_max={ratio_num.item():.6e} "
                    f"den_at_max={ratio_den.item():.6e} "
                    f"raw_q_absmax={raw_q_abs.max().item():.6e} "
                    f"raw_k_absmax={raw_k_abs.max().item():.6e} "
                    f"rot_q_absmax={rotary_q_abs.max().item():.6e} "
                    f"rot_k_absmax={rotary_k_abs.max().item():.6e} "
                    f"finite={bool(torch.isfinite(hidden_states).all())}",
                    flush=True,
                )
        hidden_states = hidden_states.flatten(1, 2).transpose(1, 2)
        hidden_states = hidden_states.to(original_dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if original_dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        elif original_dtype == torch.bfloat16:
            hidden_states = hidden_states.clip(-3.389e38, 3.389e38)

        return hidden_states


class DreamLite2RoPEFullAttnProcessor:
    """Standard full attention with ordinary Q/K 3D RoPE.

    Unlike ``DreamLite2RoPELinearAttnProcessor``, this path has no
    numerator/denominator split: rotated Q and K are passed directly to
    scaled dot-product attention.
    """

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = (
            hidden_states.shape
            if encoder_hidden_states is None
            else encoder_hidden_states.shape
        )
        if attention_mask is not None:
            if attention_mask.ndim in (2, 3):
                mask_batch = attention_mask.shape[0]
                if mask_batch != batch_size:
                    if mask_batch < batch_size and batch_size % mask_batch == 0:
                        attention_mask = attention_mask.repeat_interleave(
                            batch_size // mask_batch, dim=0
                        )
                    elif mask_batch % batch_size != 0:
                        raise ValueError(
                            f"Attention mask batch dimension {mask_batch} is "
                            f"incompatible with query batch size {batch_size}."
                        )
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            if attention_mask.ndim == 3:
                mask_batch_or_heads, mask_query_length, mask_key_length = attention_mask.shape
                if mask_batch_or_heads == batch_size:
                    attention_mask = attention_mask.unsqueeze(1).expand(
                        batch_size,
                        attn.heads,
                        mask_query_length,
                        mask_key_length,
                    )
                else:
                    attention_mask = attention_mask.view(
                        batch_size, attn.heads, -1, mask_key_length
                    )
            elif attention_mask.ndim == 2:
                attention_mask = attention_mask.view(
                    batch_size, attn.heads, 1, attention_mask.shape[-1]
                )
            elif attention_mask.ndim != 4:
                raise ValueError(
                    f"Expected a 2D, 3D, or 4D attention mask, got shape "
                    f"{attention_mask.shape}."
                )

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        # qk_norm is per-head; reshape before invoking the norm modules.
        query = query.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            # Standard full-attention RoPE: rotate both Q and K before the
            # attention logits are formed. There is no unrotated denominator.
            query, key = apply_rope(query, key, cos, sin)

        hidden_states = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * query.shape[-1]
        )
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states / attn.rescale_output_factor


class DreamLite2TransformerBlock(nn.Module):
    r"""
    Transformer block introduced in [Sana](https://huggingface.co/papers/2410.10629).
    """

    def __init__(
        self,
        dim: int = 2240,
        num_attention_heads: int = 70,
        attention_head_dim: int = 32,
        dropout: float = 0.0,
        num_cross_attention_heads: int | None = 20,
        cross_attention_head_dim: int | None = 112,
        cross_attention_dim: int | None = 2240,
        attention_bias: bool = True,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        attention_out_bias: bool = True,
        mlp_ratio: float = 2.5,
        qk_norm: str | None = None,
        use_rope: bool = False,
        full_attention: bool = False,
        debug_name: str = "block",
    ) -> None:
        super().__init__()

        self.use_rope = use_rope
        self.full_attention = full_attention

        # 1. Self Attention. Always SANA *linear* attention; v2.7.2 (use_rope=True)
        #    uses the linear-attention variant that additionally applies 3D M-RoPE
        #    to the ReLU'd q/k features. Same weights either way.
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=norm_eps)
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            kv_heads=num_attention_heads if qk_norm is not None else None,
            qk_norm=qk_norm,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=None,
            processor=(
                DreamLite2RoPEFullAttnProcessor()
                if full_attention
                else (
                    DreamLite2RoPELinearAttnProcessor(
                        debug_name=debug_name
                    )
                    if use_rope
                    else SanaLinearAttnProcessor2_0()
                )
            ),
        )

        # 2. Cross Attention
        if cross_attention_dim is not None:
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)
            self.attn2 = Attention(
                query_dim=dim,
                qk_norm=qk_norm,
                kv_heads=num_cross_attention_heads if qk_norm is not None else None,
                cross_attention_dim=cross_attention_dim,
                heads=num_cross_attention_heads,
                dim_head=cross_attention_head_dim,
                dropout=dropout,
                bias=True,
                out_bias=attention_out_bias,
                processor=DreamLite2AttnProcessor2_0(),
            )

        # 3. Feed-forward. v2.7.2 (use_rope) uses a plain token-wise FFN (no HxW
        #    reshape) so it is multi-image / variable-length friendly and matches
        #    the v2.8 DiT; v2.7/2.7.1 keep GLUMBConv (MixFFN) for checkpoint compat.
        if use_rope:
            self.ff = PlainFFN(dim, mlp_ratio=mlp_ratio)
        else:
            self.ff = GLUMBConv(dim, dim, mlp_ratio, norm_type=None, residual_connection=False)
        self._ff_is_plain = use_rope

        self.scale_shift_table = nn.Parameter(torch.randn(6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        timestep: torch.LongTensor | None = None,
        height: int = None,
        width: int = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        # 1. Modulation
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
        ).chunk(6, dim=1)

        # 2. Self Attention
        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa
        norm_hidden_states = norm_hidden_states.to(hidden_states.dtype)

        if self.use_rope or self.full_attention:
            attn_output = self.attn1(norm_hidden_states, image_rotary_emb=image_rotary_emb)
        else:
            attn_output = self.attn1(norm_hidden_states)
        hidden_states = hidden_states + gate_msa * attn_output

        # 3. Cross Attention
        if self.attn2 is not None:
            attn_output = self.attn2(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
            )
            hidden_states = attn_output + hidden_states

        # 4. Feed-forward
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

        if self._ff_is_plain:
            # PlainFFN is token-wise ([B, N, C]); no HxW reshape needed.
            ff_output = self.ff(norm_hidden_states)
        else:
            # GLUMBConv (MixFFN) needs a regular 2D grid.
            norm_hidden_states = norm_hidden_states.unflatten(1, (height, width)).permute(0, 3, 1, 2)
            ff_output = self.ff(norm_hidden_states)
            ff_output = ff_output.flatten(2, 3).permute(0, 2, 1)
        hidden_states = hidden_states + gate_mlp * ff_output

        return hidden_states


class DreamLite2Transformer2DModel(ModelMixin, AttentionMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin):
    r"""
    A 2D Transformer model introduced in [Sana](https://huggingface.co/papers/2410.10629) family of models.

    Args:
        in_channels (`int`, defaults to `32`):
            The number of channels in the input.
        out_channels (`int`, *optional*, defaults to `32`):
            The number of channels in the output.
        num_attention_heads (`int`, defaults to `70`):
            The number of heads to use for multi-head attention.
        attention_head_dim (`int`, defaults to `32`):
            The number of channels in each head.
        num_layers (`int`, defaults to `20`):
            The number of layers of Transformer blocks to use.
        num_cross_attention_heads (`int`, *optional*, defaults to `20`):
            The number of heads to use for cross-attention.
        cross_attention_head_dim (`int`, *optional*, defaults to `112`):
            The number of channels in each head for cross-attention.
        cross_attention_dim (`int`, *optional*, defaults to `2240`):
            The number of channels in the cross-attention output.
        caption_channels (`int`, defaults to `2304`):
            The number of channels in the caption embeddings.
        mlp_ratio (`float`, defaults to `2.5`):
            The expansion ratio to use in the GLUMBConv layer.
        dropout (`float`, defaults to `0.0`):
            The dropout probability.
        attention_bias (`bool`, defaults to `False`):
            Whether to use bias in the attention layer.
        sample_size (`int`, defaults to `32`):
            The base size of the input latent.
        patch_size (`int`, defaults to `1`):
            The size of the patches to use in the patch embedding layer.
        norm_elementwise_affine (`bool`, defaults to `False`):
            Whether to use elementwise affinity in the normalization layer.
        norm_eps (`float`, defaults to `1e-6`):
            The epsilon value for the normalization layer.
        qk_norm (`str`, *optional*, defaults to `None`):
            The normalization to use for the query and key.
        timestep_scale (`float`, defaults to `1.0`):
            The scale to use for the timesteps.
    """

    _supports_gradient_checkpointing = True
    _no_split_modules = ["DreamLite2TransformerBlock", "DreamLite2ConvNeXtBlock", "DreamLite2ModulatedNorm"]
    _skip_layerwise_casting_patterns = ["dl2_patch_embed", "dl2_unpatch", "norm"]

    @register_to_config
    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int | None = 32,
        num_attention_heads: int = 36,
        attention_head_dim: int = 32,
        num_layers: int = 20,
        num_cross_attention_heads: int | None = 16,
        cross_attention_head_dim: int | None = 72,
        cross_attention_dim: int | None = 1152,
        caption_channels: int = 1024,
        mlp_ratio: float = 2.5,
        dropout: float = 0.0,
        attention_bias: bool = False,
        sample_size: int = 128,
        patch_size: int = 1,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        interpolation_scale: int | None = None,
        guidance_embeds: bool = False,
        guidance_embeds_scale: float = 0.1,
        qk_norm: str | None = None,
        timestep_scale: float = 1.0,
        down_blocks: int = 4,
        up_blocks: int = 4,
        down_width: int = 576,
        down_kernel_size: int = 7,
        down_ffn_ratio: int = 3,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        rope_axes_dim: tuple[int, int, int] | None = None,
        full_attention_layers_before: int = 0,
        full_attention_layers_after: int = 0,
        full_attention_layer_indices: list[int] | None = None,
        ref_t_scale: int = 10,
    ) -> None:
        super().__init__()

        out_channels = out_channels or in_channels
        inner_dim = num_attention_heads * attention_head_dim
        self.inner_dim = inner_dim  # exposed for DreamLite2 forward (Down→Middle bridge)

        # 3D M-RoPE config (only used by the middle self-attn when use_rope=True).
        self.use_rope = bool(use_rope)
        self.rope_theta = float(rope_theta)
        self.rope_axes_dim = tuple(rope_axes_dim) if rope_axes_dim is not None else None
        if isinstance(ref_t_scale, bool) or not isinstance(ref_t_scale, int):
            raise ValueError(
                "ref_t_scale must be a positive integer without coercion, "
                f"got {ref_t_scale!r}"
            )
        self.ref_t_scale = ref_t_scale
        if self.ref_t_scale <= 0:
            raise ValueError(
                f"ref_t_scale must be a positive integer, got {ref_t_scale}"
            )
        self.full_attention_layers_before = int(full_attention_layers_before)
        self.full_attention_layers_after = int(full_attention_layers_after)
        self.full_attention_layer_indices = sorted(
            {int(index) for index in (full_attention_layer_indices or [])}
        )
        if any(
            index < 0 or index >= num_layers
            for index in self.full_attention_layer_indices
        ):
            raise ValueError(
                "full_attention_layer_indices must contain indices in "
                f"[0, {num_layers}), got {self.full_attention_layer_indices}"
            )
        if self.full_attention_layer_indices and (
            self.full_attention_layers_before or self.full_attention_layers_after
        ):
            raise ValueError(
                "Use either full_attention_layer_indices or the legacy "
                "full_attention_layers_before/after fields, not both."
            )
        self._rope_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

        # 1. Additional condition embeddings
        if guidance_embeds:
            self.time_embed = DreamLite2CombinedTimestepGuidanceEmbeddings(inner_dim)
        else:
            self.time_embed = AdaLayerNormSingle(inner_dim)

        self.caption_projection = PixArtAlphaTextProjection(in_features=caption_channels, hidden_size=inner_dim)
        self.caption_norm = RMSNorm(inner_dim, eps=1e-5, elementwise_affine=True)

        # 2. Transformer blocks (Middle stage)
        self.transformer_blocks = nn.ModuleList(
            [
                DreamLite2TransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=num_cross_attention_heads,
                    cross_attention_head_dim=cross_attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                    qk_norm=qk_norm,
                    use_rope=self.use_rope,
                    debug_name=f"middle.{layer_index}",
                )
                for layer_index in range(num_layers)
            ]
        )
        self.full_attention_blocks_before = nn.ModuleList(
            [
                DreamLite2TransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=num_cross_attention_heads,
                    cross_attention_head_dim=cross_attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                    qk_norm=qk_norm,
                    use_rope=use_rope,
                    full_attention=True,
                )
                for layer_index in range(self.full_attention_layers_before)
            ]
        )
        self.full_attention_blocks_after = nn.ModuleList(
            [
                DreamLite2TransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=num_cross_attention_heads,
                    cross_attention_head_dim=cross_attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                    qk_norm=qk_norm,
                    use_rope=use_rope,
                    full_attention=True,
                )
                for layer_index in range(self.full_attention_layers_after)
            ]
        )
        self.full_attention_blocks_interleaved = nn.ModuleList(
            [
                DreamLite2TransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=num_cross_attention_heads,
                    cross_attention_head_dim=cross_attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                    qk_norm=qk_norm,
                    use_rope=self.use_rope,
                    full_attention=True,
                    debug_name=f"full.{layer_index}",
                )
                for layer_index in self.full_attention_layer_indices
            ]
        )

        # ─── DreamLite2 Down/Up U-Net wing (TWO-LEVEL) ──────────────────────
        # Topology:
        #   Stem (L0) -> down_blocks_L0 (ConvNeXt @ H,W)
        #             -> downsample0 (576->576, /2)
        #             -> down_blocks_L1 (ConvNeXt @ H/2,W/2)
        #             -> downsample1 (576->1152, /2)
        #             -> Middle (transformer @ H/4,W/4, N=(H/4)*(W/4) tokens)
        #             -> upsample1 (1152->576, x2)
        #             -> up_blocks_L1 (ConvNeXt @ H/2,W/2) + skip_fuse_L1
        #             -> upsample0 (576->576, x2)
        #             -> up_blocks_L0 (ConvNeXt @ H,W) + skip_fuse_L0
        #             -> unpatch (zero-init)
        # `down_blocks` / `up_blocks` configures ConvNeXt count PER LEVEL.
        # Requires latent H, W divisible by 4.
        # ────────────────────────────────────────────────────────────────────
        self.dl2_patch_embed = nn.Conv2d(in_channels, down_width, kernel_size=1)

        # Level 0 (full resolution) Down
        self.dl2_down_blocks_L0 = nn.ModuleList([
            DreamLite2ConvNeXtBlock(
                dim=down_width, kernel_size=down_kernel_size,
                ffn_ratio=down_ffn_ratio, time_emb_dim=inner_dim,
            ) for _ in range(down_blocks)
        ])
        self.dl2_downsample0 = nn.Sequential(
            nn.GroupNorm(num_groups=32, num_channels=down_width),
            nn.Conv2d(down_width, down_width, kernel_size=2, stride=2),
        )

        # Level 1 (half resolution) Down
        self.dl2_down_blocks_L1 = nn.ModuleList([
            DreamLite2ConvNeXtBlock(
                dim=down_width, kernel_size=down_kernel_size,
                ffn_ratio=down_ffn_ratio, time_emb_dim=inner_dim,
            ) for _ in range(down_blocks)
        ])
        self.dl2_downsample1 = nn.Sequential(
            nn.GroupNorm(num_groups=32, num_channels=down_width),
            nn.Conv2d(down_width, inner_dim, kernel_size=2, stride=2),
        )

        # Level 1 Up (PixelShuffle from inner_dim back to down_width)
        self.dl2_upsample1 = nn.Sequential(
            nn.Conv2d(inner_dim, down_width * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.dl2_up_blocks_L1 = nn.ModuleList([
            DreamLite2ConvNeXtBlock(
                dim=down_width, kernel_size=down_kernel_size,
                ffn_ratio=down_ffn_ratio, time_emb_dim=inner_dim,
            ) for _ in range(up_blocks)
        ])
        self.dl2_skip_fuse_L1 = nn.ModuleList([
            nn.Conv2d(down_width * 2, down_width, kernel_size=1)
            for _ in range(up_blocks)
        ])

        # Level 0 Up (PixelShuffle within down_width)
        self.dl2_upsample0 = nn.Sequential(
            nn.Conv2d(down_width, down_width * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.dl2_up_blocks_L0 = nn.ModuleList([
            DreamLite2ConvNeXtBlock(
                dim=down_width, kernel_size=down_kernel_size,
                ffn_ratio=down_ffn_ratio, time_emb_dim=inner_dim,
            ) for _ in range(up_blocks)
        ])
        self.dl2_skip_fuse_L0 = nn.ModuleList([
            nn.Conv2d(down_width * 2, down_width, kernel_size=1)
            for _ in range(up_blocks)
        ])

        # Zero-init skip side of every skip_fuse so each up block starts as "main path only"
        for fuse_list in (self.dl2_skip_fuse_L0, self.dl2_skip_fuse_L1):
            for m in fuse_list:
                with torch.no_grad():
                    m.weight[:, down_width:, :, :].zero_()

        self.dl2_unpatch = nn.Conv2d(down_width, out_channels, kernel_size=1)
        # Use PyTorch Conv2d default kaiming_uniform_ init (NOT zero-init):
        # zero-init creates a "dead gradient chain" — all upstream params receive zero grad
        # because dloss/dW_upstream is multiplied by W_unpatch.T (=0). Small-normal (std=1e-3)
        # was also too conservative: gradients shrink by ~1e-3 each layer back -> vanishing.
        # PyTorch default kaiming_uniform_ matches SANA's own proj_out init; initial output
        # is small (~1e-2) due to fan_in=576 normalization, but gradients flow at standard scale.
        # (No explicit init call needed — nn.Conv2d defaults to kaiming_uniform_ for weight + uniform for bias.)

        # Dedicated time MLP for ConvNeXt FiLM (separate from AdaLN-single time path,
        # which packs into 6*inner_dim; FiLM wants a clean [B, inner_dim] vector).
        # Use a small 256-dim sin-cos basis (matching SANA's `Timesteps`/`TimestepEmbedding`
        # convention) and project to inner_dim, instead of computing sin-cos directly at
        # inner_dim — high-dim sin-cos has many redundant high-frequency channels and
        # hurts gradient quality at init.
        self.dl2_time_mlp = nn.Sequential(
            Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0),
            nn.Linear(256, inner_dim),
            nn.SiLU(),
            nn.Linear(inner_dim, inner_dim),
        )
        # Diffusers constructs Q/K RMSNorm modules inside Attention. Its NPU
        # package check is process-wide, so installed torch_npu would otherwise
        # send even CPU tensors to an NPU-only fused operator.
        make_rms_norms_device_aware(self)
        # ────────────────────────────────────────────────────────────────────

        self.gradient_checkpointing = False

    def _get_rope(self, height: int, width: int, device, dtype):
        """3D M-RoPE tables for the middle token grid (single image, t=0).

        Cached per (height, width, device, dtype). Only built when use_rope.
        """
        key = (height, width, str(device), str(dtype))
        if key not in self._rope_cache:
            t_pos, h_pos, w_pos = build_grid_positions(height, width, t_index=0, device=device)
            self._rope_cache[key] = get_3d_mrope_freqs(
                t_pos, h_pos, w_pos, self.config.attention_head_dim,
                axes_dim=self.rope_axes_dim, theta=self.rope_theta, device=device, dtype=dtype,
            )
        return self._rope_cache[key]

    def _get_image_rope(self, height: int, width: int, t_index: int, device, dtype):
        """RoPE table for one image grid at an explicit image identity.

        Edit packs target and reference images along the token sequence.  The
        target keeps ``T=0`` while reference slot ``s`` uses
        ``T=ref_t_scale*(s+1)``.  A separate cache namespace avoids changing
        the legacy T2I cache key or T2I construction path.
        """
        key = (
            "edit_image",
            int(t_index),
            int(height),
            int(width),
            str(device),
            str(dtype),
        )
        if key not in self._rope_cache:
            t_pos, h_pos, w_pos = build_grid_positions(
                height,
                width,
                t_index=t_index,
                device=device,
            )
            self._rope_cache[key] = get_3d_mrope_freqs(
                t_pos,
                h_pos,
                w_pos,
                self.config.attention_head_dim,
                axes_dim=self.rope_axes_dim,
                theta=self.rope_theta,
                device=device,
                dtype=dtype,
            )
        return self._rope_cache[key]

    def _get_packed_edit_rope(
        self,
        batch_size: int,
        target_height: int,
        target_width: int,
        reference_grids: list[list[tuple[int, int]]],
        device,
        dtype,
    ):
        """Build per-sample RoPE for ``[target, ref_0, ref_1, ...]``.

        References can have different native aspect ratios in each sample, so
        their H/W tables cannot be shared across the batch.  Every grid has the
        same token count by contract, hence the concatenated sequences remain
        dense and stack to ``[B, (1+N)*M, head_dim]``.
        """
        target_cos, target_sin = self._get_rope(
            target_height,
            target_width,
            device,
            dtype,
        )
        batch_cos = []
        batch_sin = []
        for batch_index in range(batch_size):
            cos_parts = [target_cos]
            sin_parts = [target_sin]
            for slot_index, (ref_height, ref_width) in enumerate(
                reference_grids[batch_index]
            ):
                ref_cos, ref_sin = self._get_image_rope(
                    ref_height,
                    ref_width,
                    self.ref_t_scale * (slot_index + 1),
                    device,
                    dtype,
                )
                cos_parts.append(ref_cos)
                sin_parts.append(ref_sin)
            batch_cos.append(torch.cat(cos_parts, dim=0))
            batch_sin.append(torch.cat(sin_parts, dim=0))
        return torch.stack(batch_cos, dim=0), torch.stack(batch_sin, dim=0)

    def _validate_reference_pack(
        self,
        ref_latents: Mapping[str, Any],
        hidden_states: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[tuple[int, int]], int]:
        """Validate and normalize the Trainer's ragged reference contract."""
        if not isinstance(ref_latents, Mapping):
            raise TypeError(
                "ref_latents must be a mapping produced by the ragged Edit "
                f"VAE path, got {type(ref_latents).__name__}"
            )
        required = {"latents", "batch_idx", "slot_idx", "batch_size", "num_ref"}
        missing = sorted(required.difference(ref_latents))
        if missing:
            raise ValueError(f"ref_latents is missing required fields: {missing}")

        batch_size = int(hidden_states.shape[0])
        reported_batch_size = int(ref_latents["batch_size"])
        if reported_batch_size != batch_size:
            raise ValueError(
                "ref_latents batch_size does not match target batch: "
                f"{reported_batch_size} != {batch_size}"
            )
        num_ref = int(ref_latents["num_ref"])
        if num_ref <= 0:
            raise ValueError(f"ref_latents num_ref must be positive, got {num_ref}")

        latent_list = ref_latents["latents"]
        if not isinstance(latent_list, (list, tuple)):
            raise TypeError(
                "ref_latents['latents'] must be a flat list/tuple of CHW "
                f"tensors, got {type(latent_list).__name__}"
            )
        ref_count = batch_size * num_ref
        if len(latent_list) != ref_count:
            raise ValueError(
                "ref_latents count must equal batch_size*num_ref, got "
                f"{len(latent_list)} != {batch_size}*{num_ref}"
            )

        batch_idx = ref_latents["batch_idx"]
        slot_idx = ref_latents["slot_idx"]
        integer_dtypes = {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }
        for name, value in (("batch_idx", batch_idx), ("slot_idx", slot_idx)):
            if (
                not isinstance(value, torch.Tensor)
                or value.ndim != 1
                or int(value.numel()) != ref_count
                or value.dtype not in integer_dtypes
            ):
                raise ValueError(
                    f"ref_latents['{name}'] must be an integer tensor with "
                    f"shape [{ref_count}]"
                )

        batch_values = batch_idx.detach().cpu().tolist()
        slot_values = slot_idx.detach().cpu().tolist()
        placements = [
            (int(batch_index), int(slot_index))
            for batch_index, slot_index in zip(batch_values, slot_values)
        ]
        expected = {
            (batch_index, slot_index)
            for batch_index in range(batch_size)
            for slot_index in range(num_ref)
        }
        if len(set(placements)) != len(placements):
            raise ValueError(
                "ref_latents contains duplicate (batch_idx, slot_idx) entries"
            )
        if set(placements) != expected:
            missing_placements = sorted(expected.difference(placements))
            unexpected_placements = sorted(set(placements).difference(expected))
            raise ValueError(
                "ref_latents placements must cover every reference slot; "
                f"missing={missing_placements}, unexpected={unexpected_placements}"
            )

        target_channels = int(hidden_states.shape[1])
        for flat_index, latent in enumerate(latent_list):
            if (
                not isinstance(latent, torch.Tensor)
                or latent.ndim != 3
                or int(latent.shape[0]) != target_channels
                or int(latent.shape[1]) <= 0
                or int(latent.shape[2]) <= 0
            ):
                raise ValueError(
                    "Each reference latent must be a non-empty CHW tensor "
                    f"with C={target_channels}; flat index {flat_index} is "
                    f"{getattr(latent, 'shape', None)}"
                )
            if latent.device != hidden_states.device:
                raise ValueError(
                    "Reference and target latents must be on the same device; "
                    f"flat index {flat_index} is on {latent.device}, target is "
                    f"on {hidden_states.device}"
                )
            if latent.dtype != hidden_states.dtype:
                raise ValueError(
                    "Reference and target latents must have the same dtype; "
                    f"flat index {flat_index} is {latent.dtype}, target is "
                    f"{hidden_states.dtype}"
                )
            if int(latent.shape[1]) % 4 or int(latent.shape[2]) % 4:
                raise ValueError(
                    "Reference latent H/W must be divisible by DreamLite2's "
                    f"Down factor 4; flat index {flat_index} is "
                    f"{int(latent.shape[1])}x{int(latent.shape[2])}"
                )
        return list(latent_list), placements, num_ref

    def _run_reference_down_wing(
        self,
        hidden_states: torch.Tensor,
        film_t: torch.Tensor,
        use_gc: bool,
    ) -> torch.Tensor:
        """Run the shared Down wing for a native-size reference group.

        Reference skips are intentionally discarded: only target tokens are
        decoded by the Up wing and contribute to the diffusion prediction.
        """
        h = self.dl2_patch_embed(hidden_states)
        for block in self.dl2_down_blocks_L0:
            if use_gc:
                h = self._gradient_checkpointing_func(block, h, film_t)
            else:
                h = block(h, film_t)
        h = self.dl2_downsample0(h)
        for block in self.dl2_down_blocks_L1:
            if use_gc:
                h = self._gradient_checkpointing_func(block, h, film_t)
            else:
                h = block(h, film_t)
        return self.dl2_downsample1(h)

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        guidance: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        controlnet_block_samples: tuple[torch.Tensor] | None = None,
        align_hook_layer: int | None = None,
        return_repa_hidden: bool = False,
        return_dict: bool = True,
        ref_latents: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, ...] | Transformer2DModelOutput:
        """
        The [`DreamLite2Transformer2DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, in_channels, height, width)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_len, embed_dims)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            timestep (`torch.LongTensor`):
                Used to indicate denoising step.
            guidance (`torch.Tensor`, *optional*):
                Guidance scale embedding.
            ref_latents (`Mapping[str, Any]`, *optional*):
                Ragged clean-reference latent pack produced by the DreamLite
                Edit VAE path. It contains a flat ``latents`` list plus
                ``batch_idx``/``slot_idx`` placement vectors, ``batch_size``
                and ``num_ref``. When omitted, the original pure-T2I path is
                used without packing reference tokens.
            encoder_attention_mask (`torch.Tensor`, *optional*):
                Cross-attention mask applied to `encoder_hidden_states`.
            attention_mask (`torch.Tensor`, *optional*):
                Self-attention mask applied to `hidden_states`.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            controlnet_block_samples (`tuple` of `torch.Tensor`, *optional*):
                A list of tensors that if specified are added to the residuals of transformer blocks.
            align_hook_layer (`int`, *optional*):
                If `return_repa_hidden=True`, return the hidden states after this middle transformer block.
                This is used by REPA training to align the DreamLite2 middle representation to a
                frozen vision encoder. The index is zero-based over `self.transformer_blocks`.
            return_repa_hidden (`bool`, *optional*, defaults to `False`):
                Whether to return `(sample, repa_hidden)` when `return_dict=False`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """
        # ensure attention_mask is a bias, and give it a singleton query_tokens dimension.
        #   we may have done this conversion already, e.g. if we came here via UNet2DConditionModel#forward.
        #   we can tell by counting dims; if ndim == 2: it's a mask rather than a bias.
        # expects mask of shape:
        #   [batch, key_tokens]
        # adds singleton query_tokens dimension:
        #   [batch,                    1, key_tokens]
        # this helps to broadcast it as a bias over attention scores, which will be in one of the following shapes:
        #   [batch,  heads, query_tokens, key_tokens] (e.g. torch sdp attn)
        #   [batch * heads, query_tokens, key_tokens] (e.g. xformers or classic attn)
        if attention_mask is not None and attention_mask.ndim == 2:
            # assume that mask is expressed as:
            #   (1 = keep,      0 = discard)
            # convert mask into a bias that can be added to attention scores:
            #       (keep = +0,     discard = -10000.0)
            attention_mask = (1 - attention_mask.to(hidden_states.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        # convert encoder_attention_mask to a bias the same way we do for attention_mask
        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        # ─── DreamLite2 U-DiT forward (TWO-LEVEL Down/Up) ───────────────
        # Data flow:
        #   [B,Cin,H,W] -> Stem(576)
        #     -> L0 Down (ConvNeXt+FiLM, save skips_L0)        @ H,W
        #     -> Downsample0 (576->576, /2)
        #     -> L1 Down (ConvNeXt+FiLM, save skips_L1)        @ H/2,W/2
        #     -> Downsample1 (576->1152, /2)                   @ H/4,W/4  -> Middle
        #     -> 20x Middle (SANA transformer_blocks, AdaLN-single)
        #     -> Upsample1 (1152->576, x2)                     @ H/2,W/2
        #     -> L1 Up (skip_fuse_L1 + ConvNeXt+FiLM, consume reversed skips_L1)
        #     -> Upsample0 (576->576, x2)                      @ H,W
        #     -> L0 Up (skip_fuse_L0 + ConvNeXt+FiLM, consume reversed skips_L0)
        #     -> Unpatch (kaiming_uniform default-init Conv1x1)
        # Requires latent H, W divisible by 4.
        # ────────────────────────────────────────────────────────────────────

        # 1. Input
        batch_size, _, height, width = hidden_states.shape
        assert height % 4 == 0 and width % 4 == 0, (
            f"DreamLite2 requires latent H, W divisible by 4, got {height}x{width}"
        )

        has_references = ref_latents is not None
        if has_references:
            if not self.use_rope:
                raise ValueError(
                    "DreamLite Edit reference tokens require use_rope=True; "
                    "the legacy non-RoPE GLUMBConv block assumes one HxW grid"
                )
            if attention_mask is not None:
                raise ValueError(
                    "DreamLite Edit uses a dense packed target/reference "
                    "sequence and does not support attention_mask"
                )
            if controlnet_block_samples is not None:
                raise ValueError(
                    "DreamLite Edit does not yet support ControlNet residuals: "
                    "target-only residuals cannot be added to the packed "
                    "target/reference sequence"
                )
            reference_latents, reference_placements, num_ref = (
                self._validate_reference_pack(ref_latents, hidden_states)
            )
        else:
            reference_latents = []
            reference_placements = []
            num_ref = 0

        use_gc = torch.is_grad_enabled() and self.gradient_checkpointing
        repa_hidden_states = None
        if return_repa_hidden:
            if align_hook_layer is None:
                align_hook_layer = max(len(self.transformer_blocks) // 3 - 1, 0)
            if align_hook_layer < 0 or align_hook_layer >= len(self.transformer_blocks):
                raise ValueError(
                    f"align_hook_layer must be in [0, {len(self.transformer_blocks) - 1}], "
                    f"got {align_hook_layer}"
                )

        # 1.1 Stem
        h = self.dl2_patch_embed(hidden_states)                       # [B, 576, H, W]

        # 1.2 Time embedding (AdaLN for Middle, FiLM for ConvNeXt)
        if guidance is not None:
            timestep_proj, embedded_timestep = self.time_embed(
                timestep, guidance=guidance, hidden_dtype=h.dtype
            )
        else:
            timestep_proj, embedded_timestep = self.time_embed(
                timestep, batch_size=batch_size, hidden_dtype=h.dtype
            )
        # ``Timesteps`` deliberately computes its sinusoidal basis in FP32.
        # Cast that basis before the first learned Linear so CPU FP16 inference
        # does not mix a Float input with Half weights.
        film_t = self.dl2_time_mlp[0](timestep)
        film_t = self.dl2_time_mlp[1:](film_t.to(dtype=h.dtype))       # [B, inner_dim=1152]

        # 1.3 Caption projection (with pre-LN to neutralize text-encoder distribution mismatch)
        encoder_hidden_states = F.layer_norm(
            encoder_hidden_states,
            encoder_hidden_states.shape[-1:],
            eps=1e-6,
        )
        encoder_hidden_states = self.caption_projection(encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states.view(batch_size, -1, self.inner_dim)
        encoder_hidden_states = self.caption_norm(encoder_hidden_states)

        # 2. Level-0 Down @ (H, W)
        skips_L0 = []
        for blk in self.dl2_down_blocks_L0:
            if use_gc:
                h = self._gradient_checkpointing_func(blk, h, film_t)
            else:
                h = blk(h, film_t)                                    # [B, 576, H, W]
            skips_L0.append(h)

        # 3. Downsample0: (H, W) -> (H/2, W/2), channels 576 -> 576
        h = self.dl2_downsample0(h)                                   # [B, 576, H/2, W/2]

        # 4. Level-1 Down @ (H/2, W/2)
        skips_L1 = []
        for blk in self.dl2_down_blocks_L1:
            if use_gc:
                h = self._gradient_checkpointing_func(blk, h, film_t)
            else:
                h = blk(h, film_t)                                    # [B, 576, H/2, W/2]
            skips_L1.append(h)

        # 5. Downsample1: (H/2, W/2) -> (H/4, W/4), channels 576 -> 1152
        h = self.dl2_downsample1(h)                                   # [B, 1152, H/4, W/4]
        mid_h, mid_w = h.shape[-2], h.shape[-1]

        # 6. 2D -> Token for Middle transformer
        hidden_states = h.flatten(2).transpose(1, 2)                  # [B, (H/4)(W/4), 1152]
        target_token_count = mid_h * mid_w

        if has_references:
            # Keep references at their native aspect ratios. Equal shapes are
            # grouped for efficient shared-Down execution, then scattered back
            # by explicit (batch, slot) metadata. Only target skips continue to
            # the Up wing below.
            reference_grids = [[None] * num_ref for _ in range(batch_size)]
            reference_tokens = [[None] * num_ref for _ in range(batch_size)]
            shape_groups: dict[tuple[int, int], list[int]] = {}
            for flat_index, latent in enumerate(reference_latents):
                shape = (int(latent.shape[1]), int(latent.shape[2]))
                shape_groups.setdefault(shape, []).append(flat_index)

            for flat_indices in shape_groups.values():
                reference_batch = torch.stack(
                    [reference_latents[index] for index in flat_indices],
                    dim=0,
                )
                owner_indices = torch.tensor(
                    [
                        reference_placements[index][0]
                        for index in flat_indices
                    ],
                    device=film_t.device,
                    dtype=torch.long,
                )
                reference_film_t = film_t.index_select(0, owner_indices)
                reference_middle = self._run_reference_down_wing(
                    reference_batch,
                    reference_film_t,
                    use_gc,
                )
                ref_mid_h = int(reference_middle.shape[-2])
                ref_mid_w = int(reference_middle.shape[-1])
                ref_token_count = ref_mid_h * ref_mid_w
                if ref_token_count != target_token_count:
                    raise ValueError(
                        "Reference and target must produce the same number of "
                        "DreamLite Middle tokens; reference grid "
                        f"{ref_mid_h}x{ref_mid_w} gives M={ref_token_count}, "
                        f"target grid {mid_h}x{mid_w} gives "
                        f"M={target_token_count}"
                    )
                group_tokens = reference_middle.flatten(2).transpose(1, 2)
                for group_index, flat_index in enumerate(flat_indices):
                    owner_batch, owner_slot = reference_placements[flat_index]
                    reference_grids[owner_batch][owner_slot] = (ref_mid_h, ref_mid_w)
                    reference_tokens[owner_batch][owner_slot] = (
                        group_tokens[group_index]
                    )

            packed_sequences = []
            for batch_index in range(batch_size):
                image_tokens = [hidden_states[batch_index]]
                image_tokens.extend(reference_tokens[batch_index])
                packed_sequences.append(torch.cat(image_tokens, dim=0))
            hidden_states = torch.stack(packed_sequences, dim=0)

        # 6.1 3D M-RoPE tables for the middle token grid (v2.7.2 only).
        if has_references:
            image_rotary_emb = self._get_packed_edit_rope(
                batch_size,
                mid_h,
                mid_w,
                reference_grids,
                hidden_states.device,
                torch.float32,
            )
        else:
            # Keep the original 2-D table/cache path for pure T2I.
            image_rotary_emb = (
                self._get_rope(
                    mid_h,
                    mid_w,
                    hidden_states.device,
                    torch.float32,
                )
                if self.use_rope else None
            )

        def _run_transformer_block(block, states):
            if use_gc:
                return self._gradient_checkpointing_func(
                    block,
                    states,
                    attention_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    timestep_proj,
                    mid_h,
                    mid_w,
                    image_rotary_emb,
                )
            return block(
                states,
                attention_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                timestep_proj,
                mid_h,
                mid_w,
                image_rotary_emb,
            )

        # 7. Full-attention placement:
        #    - legacy mode: full prefix -> linear middle -> full suffix;
        #    - interleaved mode: insert full attention before the configured
        #      linear-block indices. For [0, 4, 8, 12], this is:
        #      Full -> Linear x4, repeated four times.
        if self.full_attention_layer_indices:
            interleaved_by_index = {
                index: block
                for index, block in zip(
                    self.full_attention_layer_indices,
                    self.full_attention_blocks_interleaved,
                )
            }
            block_iterator = enumerate(self.transformer_blocks)
            for index_block, block in block_iterator:
                if index_block in interleaved_by_index:
                    hidden_states = _run_transformer_block(
                        interleaved_by_index[index_block], hidden_states
                    )
                hidden_states = _run_transformer_block(block, hidden_states)
                if controlnet_block_samples is not None and 0 < index_block <= len(controlnet_block_samples):
                    hidden_states = hidden_states + controlnet_block_samples[index_block - 1]
                if return_repa_hidden and index_block == align_hook_layer:
                    repa_hidden_states = (
                        hidden_states[:, :target_token_count]
                        if has_references else hidden_states
                    )
        else:
            for block in self.full_attention_blocks_before:
                hidden_states = _run_transformer_block(block, hidden_states)

            for index_block, block in enumerate(self.transformer_blocks):
                hidden_states = _run_transformer_block(block, hidden_states)
                if controlnet_block_samples is not None and 0 < index_block <= len(controlnet_block_samples):
                    hidden_states = hidden_states + controlnet_block_samples[index_block - 1]
                if return_repa_hidden and index_block == align_hook_layer:
                    repa_hidden_states = (
                        hidden_states[:, :target_token_count]
                        if has_references else hidden_states
                    )

            for block in self.full_attention_blocks_after:
                hidden_states = _run_transformer_block(block, hidden_states)

        # 8. Token -> 2D
        if has_references:
            # References provide Middle context only. Decode and supervise the
            # target prefix, preserving the target latent/output geometry.
            hidden_states = hidden_states[:, :target_token_count]
        h = hidden_states.transpose(1, 2).reshape(batch_size, self.inner_dim, mid_h, mid_w)

        # 9. Upsample1: (H/4, W/4) -> (H/2, W/2), channels 1152 -> 576
        h = self.dl2_upsample1(h)                                     # [B, 576, H/2, W/2]

        # 10. Level-1 Up @ (H/2, W/2), consume reversed skips_L1
        for blk, fuse, skip in zip(self.dl2_up_blocks_L1, self.dl2_skip_fuse_L1, reversed(skips_L1)):
            h = fuse(torch.cat([h, skip], dim=1))                     # [B, 576, H/2, W/2]
            if use_gc:
                h = self._gradient_checkpointing_func(blk, h, film_t)
            else:
                h = blk(h, film_t)

        # 11. Upsample0: (H/2, W/2) -> (H, W), channels 576 -> 576
        h = self.dl2_upsample0(h)                                     # [B, 576, H, W]

        # 12. Level-0 Up @ (H, W), consume reversed skips_L0
        for blk, fuse, skip in zip(self.dl2_up_blocks_L0, self.dl2_skip_fuse_L0, reversed(skips_L0)):
            h = fuse(torch.cat([h, skip], dim=1))                     # [B, 576, H, W]
            if use_gc:
                h = self._gradient_checkpointing_func(blk, h, film_t)
            else:
                h = blk(h, film_t)

        # 13. Head (kaiming_uniform default)
        output = self.dl2_unpatch(h)                                  # [B, Cout, H, W]

        if not return_dict:
            if return_repa_hidden:
                return output, repa_hidden_states
            return (output,)
        return Transformer2DModelOutput(sample=output)
