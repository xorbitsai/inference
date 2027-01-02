# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Capability detection for diffusers image continuous batching.

The coalescing runtime works for standard-loop text-to-image pipelines: a
single denoiser module (``unet``/``transformer``) invoked once per denoise step
with per-request tensors.  Pipelines with custom loops, stateful caches,
offloading hooks or compiled modules are rejected and use the existing serial
path, so enabling the feature can never make an unsupported model fail.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Diffusers pipeline classes that follow the standard single-denoiser
# text-to-image loop and are covered by the generic batching backend.  The
# backend does not re-implement the diffusion loop: it wraps the denoiser
# forward, so any pipeline class that performs one denoiser call per step can
# use it.  Custom/native wrappers, refiner/two-stage pipelines and other
# non-standard loops are not in this list and transparently fall back to the
# serial path.
SUPPORTED_PIPELINE_CLASSES = frozenset(
    {
        "StableDiffusionPipeline",
        "StableDiffusionXLPipeline",
        "StableDiffusion3Pipeline",
        "StableDiffusion3Img2ImgPipeline",
        "FluxPipeline",
        "Flux2Pipeline",
        "QwenImagePipeline",
        "ZImagePipeline",
        "PixArtAlphaPipeline",
        "PixArtSigmaPipeline",
        "KolorsPipeline",
        "HunyuanDiTPipeline",
        "CogView4Pipeline",
        "SanaPipeline",
        "Lumina2Pipeline",
        "ChromaPipeline",
    }
)

_DENOISER_ATTRS = ("unet", "transformer", "dit")

# Pipelines that mutate the VAE dtype in-place during ``__call__`` (they
# upcast the VAE to float32 and cast it back afterwards).  Concurrent pipeline
# calls would race on the shared module, so the backend gives every pipeline
# copy its own VAE for these families.
VAE_UPCAST_PIPELINES = frozenset(
    {
        "StableDiffusionXLPipeline",
        "KolorsPipeline",
    }
)

# ChatGLM, the Kolors text encoder, returns ``[sequence, batch, hidden]``.
# Merged encoder calls are split by their first dimension, so the calls of
# these pipelines stay separate.
SEQUENCE_FIRST_TEXT_ENCODER_PIPELINES = frozenset({"KolorsPipeline"})

# Pipelines whose default ``use_resolution_binning=True`` remaps the requested
# size before creating latents.  Admission charges the requested size, so the
# effective denoising resolution can be several times larger than the budget;
# route the default (binning-enabled) request through the serial path.  An
# explicit ``use_resolution_binning=False`` keeps the requested size and may
# use batching.
RESOLUTION_BINNING_PIPELINES = frozenset(
    {
        "PixArtAlphaPipeline",
        "PixArtSigmaPipeline",
        "SanaPipeline",
        "HunyuanDiTPipeline",
    }
)

# Launch options / instance state that make transparent forward coalescing
# unsafe.  These all fall back to the serial path.
_UNSUPPORTED_LAUNCH_FLAGS = ("cpu_offload", "sequential_cpu_offload", "device_map")


def _denoiser_attr(pipeline: Any) -> Optional[str]:
    import torch

    for name in _DENOISER_ATTRS:
        module = getattr(pipeline, name, None)
        if isinstance(module, torch.nn.Module):
            return name
        if (
            isinstance(module, (list, tuple))
            and module
            and isinstance(module[0], torch.nn.Module)
        ):
            return name
    return None


def detect_pipeline_capability(model: Any) -> Optional[str]:
    """Return ``None`` when the loaded pipeline supports coalesced batching.

    Otherwise returns a human-readable reason used for logging.
    """

    config = getattr(model, "_batching_config", None)
    if config is None or not config.enabled:
        return "image batching disabled"
    pipeline = getattr(model, "_model", None)
    if pipeline is None:
        return "image pipeline is not loaded"
    if getattr(model, "_lightning_scheduler", None) is not None:
        return "lightning adapters use shared mutable state"
    if getattr(model, "_lora_model", None):
        return "launch-time LoRA adapters are not supported"
    if getattr(model, "_deepcache_helper", None) is not None:
        return "DeepCache is not supported"
    if getattr(model, "_has_bnb_quantization", False):
        return "bitsandbytes-quantized models are not supported"
    if getattr(model, "_gguf_model_path", None):
        return "GGUF-quantized models are not supported"
    kwargs = getattr(model, "_kwargs", {}) or {}
    if kwargs.get("deepcache", False):
        return "DeepCache is not supported"
    if kwargs.get("controlnet"):
        return "launch-time ControlNet is not supported"
    for flag in _UNSUPPORTED_LAUNCH_FLAGS:
        if kwargs.get(flag):
            return f"{flag} cannot be combined with image batching"
    if getattr(model, "_controlnet_models", None):
        return "launch-time ControlNet is not supported"

    class_name = type(pipeline).__name__
    if class_name not in SUPPORTED_PIPELINE_CLASSES:
        return f"pipeline {class_name} is not supported by image batching"
    if _denoiser_attr(pipeline) is None:
        return f"pipeline {class_name} has no batchable denoiser module"
    return None


def request_ineligibility_reason(
    model: Any,
    generate_kwargs: Dict[str, Any],
    n: int,
    prompt: Any = None,
) -> Optional[str]:
    """Return a reason when this request must use the serial path."""

    config = getattr(model, "_batching_config", None)
    if config is None or not config.enabled:
        return "image batching disabled"
    if isinstance(prompt, (list, tuple)):
        # Diffusers generates ``len(prompt) * n`` images for a prompt list,
        # while admission currently budgets the request as ``n`` images.
        return "multi-prompt requests are not supported by image batching"
    if n < 1:
        return "n must be greater than 0"
    pipeline = getattr(model, "_model", None)
    if (
        pipeline is not None
        and type(pipeline).__name__ in RESOLUTION_BINNING_PIPELINES
        and generate_kwargs.get("use_resolution_binning", True) is not False
    ):
        return (
            "resolution binning changes the effective denoising size; "
            "falling back to the serial path"
        )
    if n > config.max_num_images:
        return (
            f"n={n} exceeds batching_max_images={config.max_num_images}; "
            "falling back to the serial path"
        )
    if generate_kwargs.get("loras") is not None:
        return "per-request LoRA adapters are not supported by image batching"
    if generate_kwargs.get("controlnet") is not None:
        return "per-request ControlNet is not supported by image batching"
    if generate_kwargs.get("model") is not None:
        # A per-request ControlNet/LoRA selects a resolved pipeline early; the
        # original controlnet option has already been popped by this point.
        return "per-request pipeline overrides are not supported by image batching"
    if generate_kwargs.get("use_lightning"):
        return "lightning requests are not supported by image batching"
    if generate_kwargs.get("callback_on_step_end") is not None:
        return "custom step callbacks are not supported by image batching"
    if generate_kwargs.get("callback") is not None:
        return "custom step callbacks are not supported by image batching"
    output_type = generate_kwargs.get("output_type")
    if output_type not in (None, "pil"):
        return f"output_type={output_type!r} is not supported by image batching"
    if generate_kwargs.get("_return_images") is not None:
        return "internal return-images requests are not supported by image batching"
    return None
