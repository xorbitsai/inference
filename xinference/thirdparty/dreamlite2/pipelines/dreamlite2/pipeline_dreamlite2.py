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

"""DreamLite2 T2I / Edit / Compose pipeline."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import torch

from ...models import load_taef2
from .pipeline_common import (
    VAE_SCALE_FACTOR,
    build_scheduler,
    configure_backend,
    encode_edit_prompts,
    encode_prompts,
    encode_reference_images,
    load_model_config,
    load_qwen,
    load_transformer,
    sample,
    sample_edit,
    select_image_buckets,
)


class DreamLite2Pipeline:
    """Load DreamLite2 EMA checkpoint and generate images on one device."""

    default_num_inference_steps = 20
    default_guidance_scale = 7.5
    cfg_free: bool = False

    @torch.no_grad()
    def __init__(
        self,
        *,
        checkpoint: str | Path,
        qwen_path: str | Path | None = None,
        taef2_path: str | Path | None = None,
        model_config: str | Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device_backend: str = "cuda",
        vae_scaling_factor: float = 1.137,
        vae_shift_factor: float = 0.0,
        local_files_only: bool = True,
    ) -> None:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        filename = "diffusion_pytorch_model.safetensors"
        tokenizer_path = None
        model_dir: Path | None = None
        if (checkpoint_path / "transformer").is_dir():
            model_dir = checkpoint_path
            checkpoint_path = model_dir / "transformer" / filename
            if qwen_path is None:
                qwen_path = model_dir / "text_encoder"
                tokenizer_path = model_dir / "tokenizer"
            if taef2_path is None:
                taef2_path = model_dir / "vae" / filename
        elif checkpoint_path.is_dir():
            checkpoint_path /= filename
        elif checkpoint_path.is_file() and checkpoint_path.name != filename:
            raise ValueError(f"Checkpoint file must be named {filename}")
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty weight file: {checkpoint_path}")
        if qwen_path is None or taef2_path is None:
            raise ValueError("Provide qwen_path and taef2_path for a standalone transformer checkpoint")

        if model_config is None:
            model_config = checkpoint_path.with_name("config.json")
        config, _ = load_model_config(model_config)

        vae_latent_channels = 32
        vae_config_path = Path(taef2_path).with_name("config.json")
        if vae_config_path.is_file():
            vae_config = json.loads(vae_config_path.read_text(encoding="utf-8"))
            if isinstance(vae_config, dict):
                vae_scaling_factor = float(
                    vae_config.get("scaling_factor", vae_scaling_factor)
                )
                vae_shift_factor = float(
                    vae_config.get("shift_factor", vae_shift_factor)
                )
                vae_latent_channels = int(
                    vae_config.get("latent_channels", vae_latent_channels)
                )

        self.tokenizer, self.text_encoder = load_qwen(
            str(qwen_path),
            "cpu",
            dtype,
            local_files_only=local_files_only,
            tokenizer_path=tokenizer_path,
        )
        caption_channels = int(config.get("caption_channels", -1))
        qwen_hidden_size = int(self.text_encoder.config.get_text_config().hidden_size)
        if qwen_hidden_size != caption_channels:
            raise RuntimeError(
                "Qwen hidden size and DreamLite caption_channels differ: "
                f"{qwen_hidden_size} != {caption_channels}"
            )

        self.transformer = load_transformer(checkpoint_path, config, "cpu", dtype,)
        self.vae = load_taef2(
            str(taef2_path),
            scaling_factor=vae_scaling_factor,
            shift_factor=vae_shift_factor,
            latent_channels=vae_latent_channels,
        ).to(device="cpu", dtype=dtype)
        self.vae.requires_grad_(False).eval()

        scheduler_dir = (model_dir / "scheduler") if model_dir is not None else None
        self.scheduler = build_scheduler(
            scheduler_dir, local_files_only=local_files_only
        )
        self.dtype = dtype
        self.device_backend = device_backend
        self.device = "cpu"
        self.negative_embeds: torch.Tensor | None = None
        self.negative_mask: torch.Tensor | None = None
        self._ready = False

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        qwen_path: str | Path | None = None,
        taef2_path: str | Path | None = None,
        model_config: str | Path | None = None,
        **kwargs: Any,
    ) -> "DreamLite2Pipeline":
        """Load a model bundle or standalone EMA, Qwen3.5 and TAEF2 weights on CPU."""

        return cls(
            checkpoint=checkpoint,
            model_config=model_config,
            qwen_path=qwen_path,
            taef2_path=taef2_path,
            **kwargs,
        )

    def to(self, device: str) -> "DreamLite2Pipeline":
        """Move all inference components to the requested inference device."""

        configure_backend(self.device_backend)
        self.text_encoder = self.text_encoder.to(device).requires_grad_(False).eval()
        self.transformer = self.transformer.to(device).requires_grad_(False).eval()
        self.vae = self.vae.to(device).requires_grad_(False).eval()
        self.device = device
        if not self.cfg_free:
            self.negative_embeds, self.negative_mask = encode_prompts(
                [""],
                self.tokenizer,
                self.text_encoder,
                self.device,
                self.dtype,
            )
        self._ready = True
        return self

    def resolve_num_inference_steps(self, num_inference_steps: int | None) -> int:
        """Use the requested step count or the default for this pipeline."""

        if num_inference_steps is None:
            return self.default_num_inference_steps
        return num_inference_steps

    @torch.no_grad()
    def __call__(
        self,
        *,
        prompt: str,
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        output: str = "images",
        image: Any | None = None,
        reference_images: list[Any] | tuple[Any, ...] | None = None,
        negative_prompt: str = "",
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
        step_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> list[Any]:
        """Generate T2I, or Edit when ``image`` supplies the source image."""

        num_inference_steps = self.resolve_num_inference_steps(num_inference_steps)
        if self.cfg_free:
            guidance_scale = 1.0
        elif guidance_scale is None:
            guidance_scale = self.default_guidance_scale
        if image is not None:
            references = [image]
            references.extend(list(reference_images or ()))
            return self.edit(
                prompt=prompt,
                images=references,
                generator=generator,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                text_guidance_scale=text_guidance_scale,
                image_guidance_scale=image_guidance_scale,
                negative_prompt=negative_prompt,
                output=output,
                step_callback=step_callback,
                cancel_check=cancel_check,
            )
        if reference_images:
            raise ValueError("reference_images requires a base image")
        height = 1024 if height is None else height
        width = 1024 if width is None else width
        if output != "images":
            raise ValueError("Only output='images' is supported")
        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")

        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        seed = 0 if generator is None else int(generator.initial_seed())
        prompt_embeds, prompt_mask = encode_prompts(
            [prompt],
            self.tokenizer,
            self.text_encoder,
            self.device,
            self.dtype,
        )
        negative_embeds = self.negative_embeds
        negative_mask = self.negative_mask
        cleaned_negative = negative_prompt.strip()
        if not self.cfg_free and guidance_scale > 1.0 and cleaned_negative:
            negative_embeds, negative_mask = encode_prompts(
                [cleaned_negative],
                self.tokenizer,
                self.text_encoder,
                self.device,
                self.dtype,
            )
        return sample(
            self.transformer,
            self.vae,
            self.scheduler,
            prompt_embeds,
            prompt_mask,
            negative_embeds,
            negative_mask,
            height=height,
            width=width,
            num_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            device=self.device,
            dtype=self.dtype,
            vae_scale_factor=VAE_SCALE_FACTOR,
            step_callback=step_callback,
            cancel_check=cancel_check,
        )

    @torch.no_grad()
    def edit(
        self,
        *,
        prompt: str,
        images: list[Any] | tuple[Any, ...],
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
        negative_prompt: str = "",
        output: str = "images",
        step_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> list[Any]:
        """Edit at the nearest built-in bucket with compatible reference buckets."""

        from PIL import Image

        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if output != "images":
            raise ValueError("Only output='images' is supported")
        num_inference_steps = self.resolve_num_inference_steps(num_inference_steps)
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if text_guidance_scale is None:
            text_guidance_scale = 4.0
        if text_guidance_scale < 0 or image_guidance_scale < 0:
            raise ValueError("Edit guidance scales must be non-negative")

        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Edit prompt must not be empty")
        ordered_images = list(images)
        if not ordered_images:
            raise ValueError("Edit requires a base image")
        if any(not isinstance(item, Image.Image) for item in ordered_images):
            raise TypeError("Edit images must be PIL.Image.Image instances")

        task = "edit" if len(ordered_images) == 1 else "compose"
        target_bucket, reference_buckets = select_image_buckets(
            task,
            [item.size for item in ordered_images],
            height=height,
            width=width,
        )
        height, width = target_bucket
        prompt_embeds, prompt_mask = encode_edit_prompts(
            [prompt] if self.cfg_free else [negative_prompt, negative_prompt, prompt],
            self.tokenizer,
            self.text_encoder,
            self.device,
            self.dtype,
        )
        references = encode_reference_images(
            ordered_images,
            self.vae,
            height=height,
            width=width,
            device=self.device,
            dtype=self.dtype,
            buckets=reference_buckets,
        )
        seed = 0 if generator is None else int(generator.initial_seed())
        return sample_edit(
            self.transformer,
            self.vae,
            self.scheduler,
            prompt_embeds,
            prompt_mask,
            references,
            height=height,
            width=width,
            num_steps=num_inference_steps,
            text_guidance_scale=text_guidance_scale,
            image_guidance_scale=image_guidance_scale,
            seed=seed,
            device=self.device,
            dtype=self.dtype,
            vae_scale_factor=VAE_SCALE_FACTOR,
            cfg_free=self.cfg_free,
            step_callback=step_callback,
            cancel_check=cancel_check,
        )
