"""Model configuration, token table and codec constants of Zonos3-Small."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, fields

# ------------------------------------------------------------------------------------------- text token table
# apps/zonos/chat_format.py:44-56 (chat format v1)
BOS = 2
EOS = 3
BPE_OFFSET = 4
TOKENS: dict[str, int] = {
    "system": 40964, "user": 40965, "assistant": 40966, "end": 40967, "audio": 40968,
    "tts": 40969, "asr": 40970, "generate": 40971, "caption": 40972, "chat": 40973,
    **{f"speaker:{k}": 40974 + k for k in range(1, 17)},
    "stream": 40991, "more": 40992, "eot": 40993, "ahead": 40994, "skip": 40995,
    **{f"backchannel:{k}": 40995 + k for k in range(1, 17)},
    **{f"pause:{k}": 41011 + k for k in range(1, 11)},
    "pauses": 41022,
}
ID_NAMES = {v: k for k, v in TOKENS.items()}
SYSTEM, USER, ASSISTANT, END, AUDIO = (TOKENS[k] for k in ("system", "user", "assistant", "end", "audio"))
STREAM, MORE, EOT, AHEAD = TOKENS["stream"], TOKENS["more"], TOKENS["eot"], TOKENS["ahead"]
PAUSE_EDGES = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)


def pause_bucket(seconds: float) -> int | None:
    """Pause bucket 1..10 of a silence, None under the smallest edge."""
    k = bisect.bisect_right(PAUSE_EDGES, float(seconds) + 1e-9)
    return k or None


def pause_surface(k: int) -> str:
    """The typed form of ⟨pause:k⟩: its bucket's lower edge in seconds."""
    return f"[pause:{PAUSE_EDGES[k - 1]:g}]"


# ------------------------------------------------------------------------------------------- codec constants
SAMPLE_RATE = 44100
FRAME_RATE = 15
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE  # 2940
SOFTCAP = 15.0


@dataclass(frozen=True)
class ModelConfig:
    """LM dimensions; every field is read from ``params.json["model"]`` (training ``LMTransformerArgs``)."""

    n_layers: int = 48
    dim: int = 2560
    head_dim: int = 128
    n_heads: int = 32
    n_kv_heads: int = 4
    ffn_dim_multiplier: float = 2.0
    multiple_of: int = 64
    moe_ffn_dim_multiplier: float = 1.0
    moe_multiple_of: int = 64
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_seqlen: int = 16384
    n_codebooks: int = 10
    codebook_size: int = 4096
    eoa_id: int = 4096
    audio_pad_id: int = 4097
    context_codebooks: int = 2
    text_vocab: int = 41088
    block_attnres_block_size: int = 8
    moe_router_topk: int = 8
    moe_n_experts: int = 256
    moe_alpha: float = 0.25
    moe_start_from_layer: int = 1
    loss_softcap: float = 15.0
    gdn_inner_dim: int = 1536
    gdn_head_dim: int = 128
    gdn_v_heads: int = 24
    refcomp_x: int = 8
    refcomp_x_tts: int = 2
    refcomp_x_asr: int | None = None
    refcomp_latent_dim: int = 1024
    refcomp_enc_dim: int = 1024
    refcomp_enc_layers: int = 16
    refcomp_enc_head_dim: int = 128
    refcomp_enc_ffn: int = 0
    wave_encoder: str | None = None

    @classmethod
    def from_params(cls, model: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in model.items() if k in names and v is not None})
        if model.get("attention_pattern", "gdn3_global1") != "gdn3_global1":
            raise ValueError(f"unsupported attention_pattern {model.get('attention_pattern')!r}")
        if model.get("residual_type", "block_attnres") != "block_attnres":
            raise ValueError(f"unsupported residual_type {model.get('residual_type')!r}")
        if model.get("refcomp_encoder", "transformer") != "transformer":
            raise ValueError(f"unsupported refcomp_encoder {model.get('refcomp_encoder')!r}")
        if not model.get("gdn_split_ab", True) or not model.get("embedding_norm", True):
            raise ValueError("this engine implements gdn_split_ab=True and embedding_norm=True only")
        if model.get("speaker_enabled", False):
            raise ValueError("speaker-embedding conditioning is not supported")
        return cfg

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    # ---- layer kinds
    def is_gdn(self, layer: int) -> bool:
        return (layer + 1) % 4 != 0

    def is_moe(self, layer: int) -> bool:
        return layer >= self.moe_start_from_layer and self.moe_n_experts > 1

    @property
    def gdn_layers(self) -> list[int]:
        return [l for l in range(self.n_layers) if self.is_gdn(l)]

    @property
    def attn_layers(self) -> list[int]:
        return [l for l in range(self.n_layers) if not self.is_gdn(l)]

    # ---- widths
    @property
    def layers_per_block(self) -> int:
        """Transformer layers per AttnRes block (attention and FFN are two sublayers each)."""
        return self.block_attnres_block_size // 2

    @property
    def routed_dim(self) -> int:
        return max(1, int(round(self.dim * self.moe_alpha)))

    @property
    def expert_hidden(self) -> int:
        h = self.dim * self.moe_ffn_dim_multiplier
        return int(self.moe_multiple_of * ((h + self.moe_multiple_of - 1) // self.moe_multiple_of))

    @property
    def ffn_hidden(self) -> int:
        h = int(self.ffn_dim_multiplier * self.dim)
        return int(self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of))

    @property
    def gdn_qk_heads(self) -> int:
        return self.gdn_inner_dim // self.gdn_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.gdn_v_heads * self.gdn_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        """Channels through the causal conv: q, k and v."""
        return 2 * self.gdn_inner_dim + self.gdn_value_dim

    @property
    def gdn_in_dim(self) -> int:
        """Rows of the fused GDN input projection: q | k | v | z | a | b."""
        return self.gdn_conv_dim + self.gdn_value_dim + 2 * self.gdn_v_heads

    @property
    def attn_in_dim(self) -> int:
        """Rows of the fused attention input projection: q | k | v | gate."""
        return (self.n_heads + 2 * self.n_kv_heads) * self.head_dim + self.n_heads

    @property
    def moe_in_dim(self) -> int:
        """Rows of the fused MoE input projection: latent_down | router."""
        return self.routed_dim + self.moe_n_experts

    @property
    def audio_vocab(self) -> int:
        return self.codebook_size + 2

    @property
    def text_pad(self) -> int:
        return self.text_vocab

    @property
    def n_queries(self) -> int:
        return 2 * self.n_layers + 1

    @property
    def n_blocks(self) -> int:
        """Completed AttnRes block entries seen by the final mix."""
        return -(-self.n_layers // self.layers_per_block)

    @property
    def refcomp_enc_hidden(self) -> int:
        if self.refcomp_enc_ffn:
            return self.refcomp_enc_ffn
        return 64 * ((int(2.75 * self.refcomp_enc_dim) + 63) // 64)

    @property
    def x_user(self) -> int:
        """Frames per prompt row of user/input audio (transcription, translation, chat)."""
        return self.refcomp_x_asr or self.refcomp_x

    # ---- AttnRes bookkeeping
    def bank_before_attn(self, layer: int) -> int:
        """Completed block entries mixed at the attention site of ``layer``."""
        b = self.layers_per_block
        return layer // b if layer % b == 0 else layer // b + 1

    def bank_before_ffn(self, layer: int) -> int:
        return layer // self.layers_per_block + 1

    def starts_block(self, layer: int) -> bool:
        return layer % self.layers_per_block == 0
