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

"""Shared DreamLite2 loading, conditioning, scheduling, and CLI helpers."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image
from safetensors.torch import load_file

from ...models import DreamLite2Transformer2DModel


QWEN_T2I_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
QWEN_DROP_INDEX = 34
QWEN_EDIT_TEXT_ONLY_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, "
    "texture, objects, background), then explain how the user's text "
    "instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
QWEN_EDIT_DROP_INDEX = 64
TEXT_MAX_LENGTH = 300

VAE_SCALE_FACTOR = 8
TOKEN_DOWNSAMPLE_FACTOR = VAE_SCALE_FACTOR * 4

# (height, width) inference sizes for Edit and Compose.
DEFAULT_IMAGE_BUCKETS = (
    (1024, 1024), (928, 1088), (832, 1184), (768, 1280),
    (704, 1408), (640, 1536), (608, 1696), (544, 1824),
    (512, 2048), (1088, 928), (1184, 832), (1280, 768),
    (1408, 704), (1536, 640), (1696, 608), (1824, 544),
    (2048, 512),
)

TIME_SHIFT_BASE_IMAGE_SEQ_LEN = 256
TIME_SHIFT_MAX_IMAGE_SEQ_LEN = 4096
TIME_SHIFT_BASE = 0.5
TIME_SHIFT_MAX = 1.15


def calculate_time_shift_mu(
    image_seq_len: int,
    base_image_seq_len: int = TIME_SHIFT_BASE_IMAGE_SEQ_LEN,
    max_image_seq_len: int = TIME_SHIFT_MAX_IMAGE_SEQ_LEN,
    base_shift: float = TIME_SHIFT_BASE,
    max_shift: float = TIME_SHIFT_MAX,
) -> float:
    slope = (max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)
    intercept = base_shift - slope * base_image_seq_len
    return float(image_seq_len * slope + intercept)


def build_scheduler(
    scheduler_path: str | Path | None = None,
    *,
    local_files_only: bool = True,
) -> FlowMatchEulerDiscreteScheduler:
    """Construct the shared DreamLite2 scheduler."""

    if scheduler_path is not None:
        config_dir = Path(scheduler_path)
        if (config_dir / "scheduler_config.json").is_file():
            return FlowMatchEulerDiscreteScheduler.from_pretrained(
                str(config_dir),
                local_files_only=local_files_only,
            )

    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=3.0,
        use_dynamic_shifting=True,
        base_image_seq_len=TIME_SHIFT_BASE_IMAGE_SEQ_LEN,
        max_image_seq_len=TIME_SHIFT_MAX_IMAGE_SEQ_LEN,
        base_shift=TIME_SHIFT_BASE,
        max_shift=TIME_SHIFT_MAX,
        time_shift_type="exponential",
    )


def _pad_condition(
    embedding: torch.Tensor, mask: torch.Tensor, target_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    pad = target_length - embedding.shape[1]
    if pad == 0:
        return embedding, mask

    padding_shape = (embedding.shape[0], pad, embedding.shape[2])
    embedding = torch.cat([embedding, embedding.new_zeros(padding_shape)], dim=1)
    mask = torch.cat([mask, mask.new_zeros((mask.shape[0], pad))], dim=1)
    return embedding, mask


def _configure_sampling_timesteps(
    scheduler: FlowMatchEulerDiscreteScheduler,
    *,
    num_steps: int,
    height: int,
    width: int,
    vae_scale_factor: int,
    device: str,
) -> None:
    patchified_factor = int(vae_scale_factor) * 2
    if patchified_factor <= 0 or height % patchified_factor or width % patchified_factor:
        raise ValueError(
            "Sampling height and width must be divisible by "
            f"{patchified_factor}: {height}x{width}"
        )
    image_seq_len = (height // patchified_factor) * (width // patchified_factor)
    mu = calculate_time_shift_mu(
        image_seq_len,
        int(scheduler.config.get("base_image_seq_len", 256)),
        int(scheduler.config.get("max_image_seq_len", 4096)),
        float(scheduler.config.get("base_shift", 0.5)),
        float(scheduler.config.get("max_shift", 1.15)),
    )
    if bool(scheduler.config.get("use_flow_sigmas", False)):
        scheduler.set_timesteps(num_steps, device=device, mu=mu)
    else:
        sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
        scheduler.set_timesteps(sigmas=sigmas.tolist(), device=device, mu=mu)
    scheduler.set_begin_index(0)


def _decode_latents(
    vae: Any, latents: torch.Tensor, dtype: torch.dtype
) -> list[Image.Image]:
    shift = float(vae.config.get("shift_factor", 0.0) or 0.0)
    scale = float(vae.config.get("scaling_factor", 1.0) or 1.0)
    decoded = vae.decode(
        (latents / scale + shift).to(dtype=vae.dtype), return_dict=False
    )[0]
    decoded = decoded.float()
    if dtype == torch.float16:
        decoded = decoded.cpu()
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    arrays = (decoded * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(np.asarray(array)) for array in arrays]


@torch.no_grad()
def encode_reference_images(
    images: list[Image.Image],
    vae: Any,
    *,
    height: int,
    width: int,
    device: str,
    dtype: torch.dtype,
    buckets: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
) -> list[torch.Tensor]:
    """Resize and VAE-encode ordered Edit/Compose reference images."""

    references: list[torch.Tensor] = []
    shift = float(vae.config.get("shift_factor", 0.0) or 0.0)
    scale = float(vae.config.get("scaling_factor", 1.0) or 1.0)
    if buckets is None:
        buckets = [(height, width)] * len(images)
    if len(buckets) != len(images):
        raise ValueError("Reference image and bucket counts must match")
    for image, (reference_height, reference_width) in zip(images, buckets):
        resized = image.resize(
            (reference_width, reference_height),
            Image.Resampling.LANCZOS,
        )
        try:
            array = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
            pixels = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)
        finally:
            resized.close()
        pixels = pixels.to(device=device, dtype=vae.dtype)
        latent = vae.encode(pixels).latent
        references.append(((latent - shift) * scale)[0].to(device=device, dtype=dtype))
    return references


def _build_reference_pack(
    references: list[torch.Tensor], branches: int
) -> dict[str, Any]:
    """Pack references in branch order and zero the unconditional CFG branch."""

    num_ref = len(references)
    flat_latents = list(references) * branches
    if branches > 1:
        unconditional = [torch.zeros_like(reference) for reference in references]
        flat_latents[:num_ref] = unconditional
    batch_idx = torch.arange(branches, dtype=torch.long).repeat_interleave(num_ref)
    slot_idx = torch.arange(num_ref, dtype=torch.long).repeat(branches)
    return {
        "latents": flat_latents,
        "batch_idx": batch_idx,
        "slot_idx": slot_idx,
        "batch_size": branches,
        "num_ref": num_ref,
    }


@torch.no_grad()
def sample(
    transformer: Any,
    vae: Any,
    scheduler: FlowMatchEulerDiscreteScheduler,
    prompt_embeds: torch.Tensor,
    prompt_mask: torch.Tensor,
    negative_embeds: torch.Tensor | None,
    negative_mask: torch.Tensor | None,
    *,
    height: int,
    width: int,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    device: str,
    dtype: torch.dtype,
    vae_scale_factor: int = 8,
    step_callback: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> list[Image.Image]:
    """Generate one batch with classifier-free guidance batched in one pass."""

    if height % vae_scale_factor or width % vae_scale_factor:
        raise ValueError(
            f"height/width must be divisible by {vae_scale_factor}: "
            f"{height}x{width}"
        )
    latent_height = height // vae_scale_factor
    latent_width = width // vae_scale_factor
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(
        (
            prompt_embeds.shape[0],
            int(transformer.config.in_channels),
            latent_height,
            latent_width,
        ),
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    ).to(device)

    _configure_sampling_timesteps(
        scheduler,
        num_steps=num_steps,
        height=height,
        width=width,
        vae_scale_factor=vae_scale_factor,
        device=device,
    )
    do_cfg = guidance_scale > 1.0
    if do_cfg:
        if negative_embeds is None or negative_mask is None:
            raise ValueError("CFG sampling requires a negative text condition")
        target_length = max(negative_embeds.shape[1], prompt_embeds.shape[1])
        negative_embeds, negative_mask = _pad_condition(
            negative_embeds, negative_mask, target_length
        )
        prompt_embeds, prompt_mask = _pad_condition(
            prompt_embeds, prompt_mask, target_length
        )
        condition = torch.cat([negative_embeds, prompt_embeds], dim=0)
        condition_mask = torch.cat([negative_mask, prompt_mask], dim=0)
    else:
        condition = prompt_embeds
        condition_mask = prompt_mask

    timestep_scale = float(transformer.config.get("timestep_scale", 1.0) or 1.0)
    total_steps = len(scheduler.timesteps)
    for step_index, timestep in enumerate(scheduler.timesteps):
        if cancel_check is not None:
            cancel_check()
        latent_input = torch.cat([latents, latents], dim=0) if do_cfg else latents
        prediction = transformer(
            hidden_states=latent_input.to(dtype=dtype),
            encoder_hidden_states=condition.to(dtype=dtype),
            encoder_attention_mask=condition_mask,
            timestep=(timestep.expand(latent_input.shape[0]) * timestep_scale).to(device=device, dtype=dtype,),
            return_dict=False,)[0].float()
        if do_cfg:
            unconditional, conditional = prediction.chunk(2)
            prediction = unconditional + guidance_scale * (conditional - unconditional)
        latents = scheduler.step(prediction, timestep, latents, return_dict=False)[0]
        if cancel_check is not None:
            cancel_check()
        if step_callback is not None:
            step_callback(step_index + 1, total_steps)

    return _decode_latents(vae, latents, dtype)


_ASCEND_CONFIGURED: bool = False


def configure_backend(requested: str = "cuda") -> str:
    """Initialize the requested backend before moving model components."""

    global _ASCEND_CONFIGURED
    backend = requested.lower()
    if backend not in {"cuda", "ascend", "mps", "cpu"}:
        raise ValueError(
            f"Unsupported device backend {backend!r}. Use cuda/ascend/mps/cpu"
        )
    if _ASCEND_CONFIGURED and backend != "ascend":
        raise RuntimeError(
            f"Backend already configured as ascend, cannot switch to {backend}"
        )

    if backend == "ascend":
        if not _ASCEND_CONFIGURED:
            # Route CUDA-style device calls to Ascend.
            try:
                from torch_npu.contrib import transfer_to_npu  # noqa: F401
            except ImportError as error:
                raise RuntimeError(
                    "Ascend requires torch_npu with transfer_to_npu support. "
                    "Install the build matching PyTorch and CANN."
                ) from error
            _ASCEND_CONFIGURED = True
    elif backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA backend requested, but CUDA is unavailable")
    elif backend == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS backend requested, but MPS is unavailable")

    return backend


def load_qwen(
    model_path: str,
    device: str,
    dtype: torch.dtype,
    local_files_only: bool = True,
    *,
    tokenizer_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Load the tokenizer and exact Qwen3.5 conditional-generation model."""

    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path if tokenizer_path is None else tokenizer_path,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )
    model_class = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
    if model_class is None:
        model_class = getattr(transformers, "AutoModelForImageTextToText", None)
    if model_class is None:
        raise RuntimeError(
            "This Transformers installation does not provide "
            "Qwen3_5ForConditionalGeneration. Install transformers>=5.16.1 "
            "or another release that explicitly includes Qwen3.5 support."
        )
    try:
        text_encoder = model_class.from_pretrained(
            model_path,
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
    except TypeError:
        text_encoder = model_class.from_pretrained(
            model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
    text_encoder = text_encoder.to(device).requires_grad_(False).eval()
    return tokenizer, text_encoder


@torch.no_grad()
def _encode_text_prompts(
    prompts: list[str],
    tokenizer: Any,
    text_encoder: Any,
    device: str,
    dtype: torch.dtype,
    *,
    template: str,
    drop_index: int,
    allow_empty: bool,
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one training template, fixed prefix drop, and right padding."""

    rendered = [template.format(prompt) for prompt in prompts]
    tokenizer.padding_side = "right"
    encoded = tokenizer(
        text=rendered,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    backbone = getattr(text_encoder, "model", None)
    if backbone is not None:
        hidden_states = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=None,
            image_grid_thw=None,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )[0]
    else:
        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=None,
            image_grid_thw=None,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = output.hidden_states[-1]

    valid_lengths = attention_mask.bool().sum(dim=1)
    selected = hidden_states[attention_mask.bool()]
    splits = torch.split(selected, valid_lengths.tolist(), dim=0)
    splits = [embedding[drop_index:] for embedding in splits]
    if any(embedding.shape[0] == 0 for embedding in splits) and not allow_empty:
        raise RuntimeError("A prompt became empty after dropping the Qwen prefix")

    normalized_splits: list[tuple[torch.Tensor, bool]] = []
    for embedding in splits:
        is_empty = embedding.shape[0] == 0
        if is_empty:
            embedding = hidden_states.new_zeros((1, hidden_states.shape[-1]))
        normalized_splits.append((embedding, is_empty))

    normalized_length = max(embedding.shape[0] for embedding, _ in normalized_splits)
    embeddings = hidden_states.new_zeros(
        (len(normalized_splits), normalized_length, hidden_states.shape[-1])
    )
    masks = torch.zeros(
        (len(normalized_splits), normalized_length),
        dtype=torch.long,
        device=device,
    )
    for index, (embedding, is_empty) in enumerate(normalized_splits):
        length = embedding.shape[0]
        embeddings[index, :length] = embedding
        if not is_empty:
            masks[index, :length] = 1
    return embeddings.to(dtype=dtype), masks


def encode_prompts(
    prompts: list[str],
    tokenizer: Any,
    text_encoder: Any,
    device: str,
    dtype: torch.dtype,
    max_length: int | None = TEXT_MAX_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _encode_text_prompts(
        prompts,
        tokenizer,
        text_encoder,
        device,
        dtype,
        template=QWEN_T2I_TEMPLATE,
        drop_index=QWEN_DROP_INDEX,
        allow_empty=False,
        max_length=TEXT_MAX_LENGTH if max_length is None else max_length,
    )


def encode_edit_prompts(
    prompts: list[str],
    tokenizer: Any,
    text_encoder: Any,
    device: str,
    dtype: torch.dtype,
    max_length: int | None = TEXT_MAX_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _encode_text_prompts(
        prompts,
        tokenizer,
        text_encoder,
        device,
        dtype,
        template=QWEN_EDIT_TEXT_ONLY_TEMPLATE,
        drop_index=QWEN_EDIT_DROP_INDEX,
        allow_empty=True,
        max_length=TEXT_MAX_LENGTH if max_length is None else max_length,
    )


def load_model_config(path: str | Path) -> tuple[dict[str, Any], list[str]]:
    """Load only fields accepted by the bundled transformer constructor."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config does not exist: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Model config must be a JSON object: {config_path}")
    accepted = set(
        inspect.signature(DreamLite2Transformer2DModel.__init__).parameters
    ) - {"self"}
    config = {key: value for key, value in payload.items() if key in accepted}
    ignored = sorted(set(payload) - set(config))
    if not config:
        raise RuntimeError(f"No model constructor fields found in {config_path}")
    return config, ignored


def load_transformer(
    ema_file: str | Path,
    config: dict[str, Any],
    device: str,
    dtype: torch.dtype,
) -> DreamLite2Transformer2DModel:
    """Strictly load the DreamLite2 EMA transformer."""

    transformer = DreamLite2Transformer2DModel(**config)
    state_dict = load_file(str(ema_file), device="cpu")
    transformer.load_state_dict(state_dict, strict=True)
    del state_dict
    return transformer.to(device=device, dtype=dtype).requires_grad_(False).eval()


def _nearest_bucket(
    image_size: tuple[int, int],
    buckets: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    width, height = image_size
    image_log_ratio = math.log(width / height)
    return min(
        buckets,
        key=lambda bucket: abs(math.log(bucket[1] / bucket[0]) - image_log_ratio),
    )


def select_image_buckets(
    task: str,
    reference_sizes: Sequence[tuple[int, int]],
    *,
    height: int | None = None,
    width: int | None = None,
) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]]:
    """Select inference sizes for the target and ordered input images."""

    task = str(task).strip().lower()
    if task not in {"t2i", "edit", "compose"}:
        raise ValueError(f"Unsupported image task {task!r}")
    if task == "t2i" and reference_sizes:
        raise ValueError("T2I inference does not accept reference images")
    if task == "edit" and len(reference_sizes) != 1:
        raise ValueError("Edit inference requires exactly one reference image")
    if task == "compose" and len(reference_sizes) < 2:
        raise ValueError("Compose inference requires at least two reference images")
    if (height is None) != (width is None):
        raise ValueError("height and width must be provided together")
    if height is not None and width is not None:
        target = (int(height), int(width))
        if target[0] <= 0 or target[1] <= 0:
            raise ValueError("height and width must be positive")
        if task != "t2i":
            target = _nearest_bucket((target[1], target[0]), DEFAULT_IMAGE_BUCKETS)
    elif task == "t2i":
        target = DEFAULT_IMAGE_BUCKETS[0]
    else:
        target = _nearest_bucket(reference_sizes[0], DEFAULT_IMAGE_BUCKETS)

    factor = TOKEN_DOWNSAMPLE_FACTOR
    if target[0] % factor or target[1] % factor:
        raise ValueError(f"Target bucket {target} must be divisible by {factor}")
    target_tokens = (target[0] // factor) * (target[1] // factor)
    if not reference_sizes:
        return target, ()
    compatible = tuple(
        bucket
        for bucket in DEFAULT_IMAGE_BUCKETS
        if bucket[0] % factor == 0
        and bucket[1] % factor == 0
        and (bucket[0] // factor) * (bucket[1] // factor) == target_tokens
    )
    return target, (
        target,
        *(_nearest_bucket(size, compatible) for size in reference_sizes[1:]),
    )


@torch.no_grad()
def sample_edit(
    transformer: Any,
    vae: Any,
    scheduler: FlowMatchEulerDiscreteScheduler,
    prompt_embeds: torch.Tensor,
    prompt_mask: torch.Tensor,
    references: list[torch.Tensor],
    *,
    height: int,
    width: int,
    num_steps: int,
    text_guidance_scale: float,
    image_guidance_scale: float,
    seed: int,
    device: str,
    dtype: torch.dtype,
    vae_scale_factor: int = 8,
    cfg_free: bool = False,
    step_callback: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> list[Image.Image]:
    """Denoise one target using an ordered source/reference image list.

    Base uses three CFG branches. Mobile uses one conditional branch.
    """

    expected_branches = 1 if cfg_free else 3
    if (
        prompt_embeds.shape[0] != expected_branches
        or prompt_mask.shape[0] != expected_branches
    ):
        raise ValueError(f"Edit sampling requires {expected_branches} text branch(es)")
    if not references:
        raise ValueError("Edit sampling requires at least one reference image")
    if height % vae_scale_factor or width % vae_scale_factor:
        raise ValueError(
            f"height/width must be divisible by {vae_scale_factor}: "
            f"{height}x{width}"
        )

    latent_height = height // vae_scale_factor
    latent_width = width // vae_scale_factor
    channels = int(transformer.config.in_channels)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(
        (1, channels, latent_height, latent_width),
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    ).to(device)
    reference_pack = _build_reference_pack(references, expected_branches)
    _configure_sampling_timesteps(
        scheduler,
        num_steps=num_steps,
        height=height,
        width=width,
        vae_scale_factor=vae_scale_factor,
        device=device,
    )

    timestep_scale = float(transformer.config.get("timestep_scale", 1.0) or 1.0)
    total_steps = len(scheduler.timesteps)
    for step_index, timestep in enumerate(scheduler.timesteps):
        if cancel_check is not None:
            cancel_check()
        prediction = transformer(
            hidden_states=latents.repeat(expected_branches, 1, 1, 1).to(dtype=dtype),
            encoder_hidden_states=prompt_embeds.to(dtype=dtype),
            encoder_attention_mask=prompt_mask,
            timestep=(timestep.expand(expected_branches) * timestep_scale).to(
                device=device,
                dtype=dtype,
            ),
            ref_latents=reference_pack,
            return_dict=False,
        )[0].float()
        if not cfg_free:
            unconditional, image_only, text_and_image = prediction.chunk(3)
            prediction = (
                unconditional
                + text_guidance_scale * (text_and_image - image_only)
                + image_guidance_scale * (image_only - unconditional)
            )
        latents = scheduler.step(prediction, timestep, latents, return_dict=False)[0]
        if cancel_check is not None:
            cancel_check()
        if step_callback is not None:
            step_callback(step_index + 1, total_steps)

    return _decode_latents(vae, latents, dtype)
