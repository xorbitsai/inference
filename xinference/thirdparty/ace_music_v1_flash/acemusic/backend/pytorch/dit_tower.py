"""Run the Flash text and diffusion towers with Transformers' Qwen3.5 layers."""

from importlib.util import find_spec
import inspect

import torch
from torch.nn import functional as F
from torch import nn
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from ...dit_refiner import MISSING_REFINER
from ...host.accelerator import is_gpu_type


def _implementation(function):
    """The function a Transformers hub-kernel wrapper actually calls."""
    try:
        nonlocals = inspect.getclosurevars(function).nonlocals
    except TypeError:
        return function
    return nonlocals.get("implementation", function)


def kernel_name(function):
    """Name the kernel that runs, e.g. `fla.ops...chunk_gated_delta_rule`, not the wrapper."""
    implementation = _implementation(function)
    # A Transformers hub kernel resolves to a `Func` object rather than a plain function,
    # and reading `__name__` on it reaches nn.Module.__getattr__, which raises. Naming the
    # kernel is only for the `gdn_backend` and `conv_backend` metrics, so fall back to the
    # type instead of failing the whole DiT load.
    name = getattr(implementation, "__name__", None) or type(implementation).__name__
    module = getattr(implementation, "__module__", None) or "?"
    return f"{module}.{name}"


def load_kernels(device):
    """Use the upstream GDN kernels for the requested execution device.

    MUSA counts as a GPU here: causal-conv1d builds for it and flash-linear-attention's
    Triton kernels compile for it, and ``host/accelerator`` adds ``musa`` to the device
    list Transformers checks before dispatching to them. A device without a fused kernel
    (the CPU, Metal) keeps the reference recurrence.

    On MUSA the GDN is additionally capped to a chunk size fla computes correctly
    (:func:`cap_gdn_chunk_size`).
    """
    if is_gpu_type(device.type):
        cap_gdn_chunk_size(device)
        return qwen.causal_conv1d_fn, getattr(qwen, "chunk_gated_delta_rule", None) or qwen.torch_chunk_gated_delta_rule
    return None, qwen.torch_chunk_gated_delta_rule


#: The chunk size fla's GDN computes correctly on Moore Threads GPUs.
MUSA_GDN_CHUNK_SIZE = 16

#: The chunk size this process has capped the GDN to; ``None`` until it is installed.
_gdn_chunk_size = None


def _fla_delta_rule():
    """fla's chunked delta rule, bypassing Transformers' keyword-filtering wrapper."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except Exception:
        # Without fla the wrapper's own torch fallback runs; it is exact at every size.
        return None
    return chunk_gated_delta_rule


def cap_gdn_chunk_size(device):
    """Keep fla's GDN on the chunk size it computes correctly on this device.

    fla 0.6.1's chunked delta rule on Moore Threads reproduces the delta-rule recurrence to
    0.14% with 16-token chunks, but is off by 12%, 23% and 27% with 32 and 64 as the
    forgetting gate weakens (``g`` below about -0.01). Only those two sizes take the fused
    hierarchical triangular solve, and a trained model's gate sits in that weak-decay
    regime, so the default of 64 makes every text condition and every DiT window wrong.
    16-token chunks are also no slower here (0.83 s against 0.93 s for one 768-frame
    window on an MTT S5000), so the cap costs nothing.

    Transformers' Qwen3.5 layer calls the module-level ``torch_chunk_gated_delta_rule``,
    and that hub-kernel wrapper drops ``chunk_size`` while it filters keyword arguments
    against fla's ``(*args, **kwargs)`` signature. The replacement therefore calls fla
    directly for tensors on this device and defers to the original wrapper otherwise, so
    host tensors keep its torch fallback. Installed once per process; returns the chunk
    size in force, or None when this device keeps fla's default.
    """
    if device.type != "musa":
        return None
    global _gdn_chunk_size
    if _gdn_chunk_size is not None:
        return _gdn_chunk_size
    rule = _fla_delta_rule()
    if rule is None:
        return None
    original = qwen.torch_chunk_gated_delta_rule

    def capped(*args, **kwargs):
        """Run the GDN with the capped chunk size on this device."""
        tensors = [value for value in (*args, *kwargs.values()) if hasattr(value, "device")]
        if not tensors or tensors[0].device.type != device.type:
            return original(*args, **kwargs)
        kwargs["chunk_size"] = MUSA_GDN_CHUNK_SIZE
        return rule(*args, **kwargs)

    capped.__name__ = f"chunk_gated_delta_rule_chunk{MUSA_GDN_CHUNK_SIZE}"
    capped.__qualname__ = capped.__name__
    qwen.torch_chunk_gated_delta_rule = capped
    _gdn_chunk_size = MUSA_GDN_CHUNK_SIZE
    return _gdn_chunk_size


def _load_refiner_buffers(layers, state, bidirectional):
    """Bind the complete refiner to the existing native layers."""
    fields = {
        "refiner_key": ((16, 2048), torch.bfloat16),
        "refiner_value": ((16, 2048), torch.bfloat16),
        "refiner_scale": ((), torch.float32),
    }
    present = {key for key in state if key.rsplit(".", 1)[-1] in fields}
    if not present:
        if bidirectional:
            raise ValueError(MISSING_REFINER)
        return False
    expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in fields}
    if not bidirectional or len(layers) != 24 or present != expected:
        raise ValueError("Expected refiner buffers only on DiT layers 18 through 23")
    for index in range(18, 24):
        for name, (shape, dtype) in fields.items():
            tensor = state[f"layers.{index}.{name}"]
            if tensor.shape != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid refiner buffer layers.{index}.{name}")
            layers[index].register_buffer(name, tensor)
    return True


def _gdn_with_query(mixer, hidden):
    """Return native full-sequence GDN output and recover its post-convolution query."""
    output = mixer(hidden)
    # The upstream GDN exposes only its output. Recover the query channels alone,
    # leaving the recurrence, gates, output projection and kernel dispatch to Transformers.
    width = mixer.key_dim
    projected = F.linear(hidden, mixer.in_proj_qkv.weight[:width]).transpose(1, 2)
    conv = mixer.conv1d
    bias = None if conv.bias is None else conv.bias[:width]
    kernel = getattr(mixer, "causal_conv1d_fn", qwen.causal_conv1d_fn)
    if kernel is None:
        q = F.conv1d(projected, conv.weight[:width], bias, padding=conv.padding, groups=width)
        q = F.silu(q[..., :hidden.shape[1]])
    else:
        q = kernel(projected, conv.weight[:width, 0], bias, activation=mixer.activation)
    return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_with_query(mixer, hidden, positions, mask):
    """Keep the native attention dispatch and recover the rotated query for the audio read."""
    output, _ = mixer(hidden, position_embeddings=positions, attention_mask=mask)
    projected = mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., :mixer.head_dim]).transpose(1, 2)
    query, _ = qwen.apply_rotary_pos_emb(query, query, *positions)
    return output, query.transpose(1, 2)


_FLASH_ATTENTION = None
_FLASH_ATTENTION_KNOWN = False


def _flash_attention():
    """``flash_attn.flash_attn_func`` when the package is installed, else None.

    Resolved once and cached: this is read for every refiner layer of every sampling step.
    ``importlib`` keeps the import out of the module's static imports, since the package is
    absent on the devices that run SDPA (Metal, Moore Threads without it, the CPU).
    """
    global _FLASH_ATTENTION, _FLASH_ATTENTION_KNOWN
    if not _FLASH_ATTENTION_KNOWN:
        _FLASH_ATTENTION_KNOWN = True
        if find_spec("flash_attn") is not None:
            import importlib

            _FLASH_ATTENTION = getattr(importlib.import_module("flash_attn"), "flash_attn_func", None)
    return _FLASH_ATTENTION


def _refiner_attention(query, keys, values, attention):
    """Attend the audio rows to the learned refiner rows, on the backbone's own kernel.

    The main layers let Transformers pick the implementation once, when the tower is built:
    FlashAttention 2 when it is installed, SDPA otherwise. This read uses the same one, so a
    card that runs the backbone on a fused kernel runs the refiner on it too.

    The query here is a slice of a transposed projection, so it and the broadcast rows are
    made contiguous first: fused kernels validate strides and reject a sliced view (muDNN's
    flash SDPA fails with "Validate q stride"). The refiner rows are expanded to the batch
    for the same reason, rather than left to broadcast.

    ``query`` is ``[batch, heads, rows, dim]``; the returned tensor has that shape.
    """
    batch = query.shape[0]
    flash = _flash_attention() if attention == "flash_attention_2" else None
    if flash is not None:
        # flash_attn_func reads [batch, length, heads, dim] with one batch per input.
        key_rows = keys.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        value_rows = values.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        attended = flash(query.transpose(1, 2).contiguous(), key_rows, value_rows)
        return attended.transpose(1, 2)
    return F.scaled_dot_product_attention(
        query.contiguous(),
        keys.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
        values.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
    )


def _refiner_layer(layer, hidden, positions, mask, reverse, audio_start, attention):
    """Read the refiner on audio rows after the mixer, before the first residual."""
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention_with_query(layer.self_attn, normalized, positions, mask)
    else:
        scan = normalized if reverse is None else normalized[:, reverse]
        mixed, query = _gdn_with_query(layer.linear_attn, scan)
        if reverse is not None:
            mixed, query = mixed[:, reverse], query[:, reverse]

    heads, width = query.shape[-2:]
    keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
    values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
    audio_q = query[:, audio_start:].transpose(1, 2)
    update = _refiner_attention(audio_q, keys, values, attention)
    update = update.transpose(1, 2).flatten(2)
    audio = mixed[:, audio_start:] + (layer.refiner_scale * update).to(mixed.dtype)
    residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


class Tower(nn.Module):
    """Load the checkpoint into Qwen3.5 decoder layers and apply the trained audio directions."""

    def __init__(self, spec, state, norm, device, *, bidirectional, kernels):
        super().__init__()
        # FlashAttention 2 is used when installed; PyTorch SDPA serves devices without it.
        attention = "flash_attention_2" if is_gpu_type(device.type) and find_spec("flash_attn") else "sdpa"
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        # The refiner read below attends on this same implementation.
        self.attention = getattr(config, "_attn_implementation", attention)
        self.bidirectional = bidirectional
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(config, index) for index in range(config.num_hidden_layers)
            )
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    # Older Transformers versions expose kernels on each layer.
                    # Newer releases dispatch inside the upstream forward.
                    if hasattr(gdn, "chunk_gated_delta_rule"):
                        gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule = kernels
                    # The trained layer applies the unfused Qwen gate norm after the recurrence.
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)

        self.has_refiner = _load_refiner_buffers(self.layers, state, bidirectional)
        self.load_state_dict({**state, "norm.weight": norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        self.requires_grad_(False)
        self.eval()

    def positions(self, length, dtype):
        """Use the same position on all three Qwen rotary axes for a single song."""
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None, :]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(self, hidden, positions, mask=None, reverse=None, audio_start=None):
        """Alternate GDN scan direction on the backbone and leave the text encoders causal."""
        if self.has_refiner and audio_start is None:
            raise ValueError("Refiner DiT layers require the native audio start position")
        for index, layer in enumerate(self.layers):
            if self.has_refiner and index >= 18:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = _refiner_layer(layer, hidden, positions, mask, direction, audio_start, self.attention)
            elif hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=mask)
            elif self.bidirectional and index % 2:
                # Only GDN mixes positions here. The residual, norms and MLP are
                # position-wise, so running the entire layer in scan order is equivalent.
                # The involution reverses valid rows and leaves padding in its original place.
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return self.norm(hidden)
