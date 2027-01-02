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

"""DreamLite2 Base and Mobile image generation and editing adapter."""

from __future__ import annotations

import json
import logging
import math
import re
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from PIL import Image

from ...core.exceptions import InvalidModelRequestError
from .sdapi import SDAPIDiffusionModelMixin
from .utils import MAX_IMAGE_SEED, handle_image_result, resolve_image_seed_list

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2

logger = logging.getLogger(__name__)

_DIMENSION_MULTIPLE = 32
_VARIANT_BASE = "base"
_VARIANT_MOBILE = "mobile"


def _parse_dimensions(size: Any) -> Tuple[int, int]:
    if not isinstance(size, str):
        raise InvalidModelRequestError(f"Invalid image size: {size!r}")
    match = re.fullmatch(r"\s*(\d+)\s*[*xX×]\s*(\d+)\s*", size)
    if match is None:
        raise InvalidModelRequestError(f"Invalid image size: {size!r}")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise InvalidModelRequestError(f"Invalid image size: {size!r}")
    return width, height


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidModelRequestError(f"{name} must be a positive integer")
    return value


def _validate_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidModelRequestError(f"{name} must be a non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise InvalidModelRequestError(f"{name} must be a non-negative number")
    return result


def _normalize_prompt(prompt: Any, *, field_name: str, allow_empty: bool) -> str:
    if isinstance(prompt, list):
        if len(prompt) > 1:
            raise InvalidModelRequestError(
                f"DreamLite2 accepts at most one {field_name}"
            )
        prompt = prompt[0] if prompt else ""
    if prompt is None:
        if allow_empty:
            return ""
        raise InvalidModelRequestError(f"DreamLite2 requires a non-empty {field_name}")
    if not isinstance(prompt, str):
        raise InvalidModelRequestError(f"DreamLite2 {field_name} must be a string")
    cleaned = prompt.strip()
    if not cleaned and not allow_empty:
        raise InvalidModelRequestError(f"DreamLite2 requires a non-empty {field_name}")
    return cleaned


def _ensure_rgb_image(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    has_alpha = (
        "A" in image.getbands()
        or "transparency" in image.info
        or getattr(image, "has_transparency_data", False)
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return image.convert("RGB")


def _resolve_device_backend(device: str) -> str:
    normalized = str(device).strip().lower()
    if normalized.startswith("cuda"):
        return "cuda"
    if normalized.startswith("npu"):
        return "ascend"
    if normalized.startswith("mps"):
        return "mps"
    if normalized == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported DreamLite2 device: {device!r}")


def _resolve_torch_dtype(dtype_value: Any):
    import torch

    if dtype_value is None:
        return torch.bfloat16
    if isinstance(dtype_value, torch.dtype):
        return dtype_value
    if not isinstance(dtype_value, str):
        raise ValueError(f"Unsupported DreamLite2 torch_dtype: {dtype_value!r}")
    aliases = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    normalized = dtype_value.strip().lower().removeprefix("torch.")
    if normalized not in aliases:
        raise ValueError(f"Unsupported DreamLite2 torch_dtype: {dtype_value!r}")
    return aliases[normalized]


class DreamLite2Model(SDAPIDiffusionModelMixin):
    """Shared loader and inference adapter for DreamLite2-base and DreamLite2-mobile."""

    _sdapi_uses_model_default_cfg = True

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "ImageModelFamilyV2",
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.model_family = self._model_spec = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device: Optional[str] = device
        self._kwargs: Dict[str, Any] = (model_spec.default_model_config or {}).copy()
        self._kwargs.update(kwargs)
        self._pipeline: Optional[Any] = None
        self._variant: str = self._infer_initial_variant()

        if any(
            self._kwargs.get(option)
            for option in ("lora_model", "gguf_model_path", "lightning_model_path")
        ):
            raise ValueError("DreamLite2 does not support LoRA, GGUF or Lightning")

    @property
    def model_spec(self) -> "ImageModelFamilyV2":
        return self._model_spec

    @property
    def model_ability(self) -> List[str]:
        return self._model_spec.model_ability or []

    def _infer_initial_variant(self) -> str:
        variant = self._kwargs.get("pipeline_variant")
        if variant is not None:
            normalized = str(variant).strip().lower()
            if normalized not in (_VARIANT_BASE, _VARIANT_MOBILE):
                raise ValueError(
                    f"Unsupported DreamLite2 pipeline_variant: {variant!r}"
                )
            return normalized
        if self._model_spec.model_name.lower().endswith("-mobile"):
            return _VARIANT_MOBILE
        return _VARIANT_BASE

    def _resolve_checkpoint_dir(self) -> Path:
        root = Path(self._model_path).expanduser()
        subfolder = self._kwargs.get("checkpoint_subfolder")
        if subfolder and not (root / "transformer").is_dir():
            candidate = root / str(subfolder)
            if candidate.is_dir():
                root = candidate
            else:
                raise FileNotFoundError(
                    f"DreamLite2 checkpoint subfolder '{subfolder}' not found under {self._model_path}"
                )
        if not (root / "transformer").is_dir():
            raise FileNotFoundError(
                f"DreamLite2 transformer directory not found under {root}"
            )
        return root

    def _resolve_variant(self, checkpoint_dir: Path) -> str:
        explicit = self._kwargs.get("pipeline_variant")
        if explicit is not None:
            return self._infer_initial_variant()
        model_index = checkpoint_dir / "model_index.json"
        if model_index.is_file():
            try:
                payload = json.loads(model_index.read_text(encoding="utf-8"))
                class_name = payload.get("_class_name")
                if class_name == "DreamLite2MobilePipeline":
                    return _VARIANT_MOBILE
                if class_name == "DreamLite2Pipeline":
                    return _VARIANT_BASE
            except (OSError, json.JSONDecodeError):
                logger.warning(
                    "Failed to parse %s; falling back to model name variant detection.",
                    model_index,
                )
        return self._infer_initial_variant()

    @property
    def _is_cfg_free(self) -> bool:
        if self._pipeline is not None and hasattr(self._pipeline, "cfg_free"):
            return bool(self._pipeline.cfg_free)
        return self._variant == _VARIANT_MOBILE

    def load(self) -> None:
        from ...device_utils import get_available_device
        from ...thirdparty.dreamlite2 import (
            DreamLite2MobilePipeline,
            DreamLite2Pipeline,
        )

        checkpoint_dir = self._resolve_checkpoint_dir()
        variant = self._resolve_variant(checkpoint_dir)
        device = self._device or get_available_device()
        device_backend = _resolve_device_backend(device)
        dtype = _resolve_torch_dtype(self._kwargs.get("torch_dtype", "bfloat16"))

        pipeline_cls = (
            DreamLite2MobilePipeline
            if variant == _VARIANT_MOBILE
            else DreamLite2Pipeline
        )
        pipeline = pipeline_cls.from_pretrained(
            checkpoint_dir,
            dtype=dtype,
            device_backend=device_backend,
            local_files_only=True,
        ).to(device)

        self._device = device
        self._variant = variant
        self._pipeline = pipeline
        logger.info(
            "Loaded %s (%s, %s, %s) from %s",
            self._model_uid,
            pipeline_cls.__name__,
            device,
            dtype,
            checkpoint_dir,
        )

    def _resolve_seeds(self, seed: Any, n: int) -> List[int]:
        try:
            seeds = resolve_image_seed_list(seed, n)
            if seeds is None:
                if seed is None or seed == -1:
                    seeds = resolve_image_seed_list([], n)
                else:
                    first = resolve_image_seed_list([seed], 1)
                    assert first is not None
                    seeds = [(first[0] + i) % (MAX_IMAGE_SEED + 1) for i in range(n)]
        except ValueError as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        assert seeds is not None
        return seeds

    def _make_step_hooks(
        self,
        *,
        image_index: int,
        total_images: int,
        progressor: Any,
        cancel_event: Any,
    ):
        def cancel_check() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Image generation cancelled")

        def step_callback(completed_steps: int, total_steps: int) -> None:
            if progressor is not None and total_steps > 0:
                progress = (image_index + completed_steps / total_steps) / total_images
                progressor.set_progress(progress)

        return (
            step_callback if progressor is not None else None,
            cancel_check if cancel_event is not None else None,
        )

    def _generate(
        self,
        *,
        prompt: Union[str, List[str]],
        references: List[Image.Image],
        n: int,
        size: Optional[str],
        response_format: str,
        kwargs: Dict[str, Any],
    ):
        import torch

        if self._pipeline is None:
            raise RuntimeError("DreamLite2 model is not loaded")

        prompt_text = _normalize_prompt(prompt, field_name="prompt", allow_empty=False)
        n = _validate_positive_int(n, "n")

        explicit_kwargs = {
            key: value for key, value in kwargs.items() if value is not None
        }
        config = (self._model_spec.default_generate_config or {}).copy()
        config.update(explicit_kwargs)

        negative_prompt = _normalize_prompt(
            config.get("negative_prompt", ""),
            field_name="negative_prompt",
            allow_empty=True,
        )

        default_steps = 4 if self._is_cfg_free else 20
        num_steps = _validate_positive_int(
            config.get("num_inference_steps", default_steps),
            "num_inference_steps",
        )

        is_edit = bool(references)
        guidance_scale: Optional[float] = None
        text_guidance_scale: Optional[float] = None
        image_guidance_scale: float = 1.5

        if self._is_cfg_free:
            if negative_prompt:
                raise InvalidModelRequestError(
                    "DreamLite2-mobile does not support classifier-free guidance or negative prompts"
                )
            if "guidance_scale" in explicit_kwargs:
                explicit_guidance = _validate_non_negative_float(
                    explicit_kwargs["guidance_scale"], "guidance_scale"
                )
                if explicit_guidance != 1.0:
                    raise InvalidModelRequestError(
                        "DreamLite2-mobile does not support classifier-free guidance"
                    )
            if (
                "text_guidance_scale" in explicit_kwargs
                or "image_guidance_scale" in explicit_kwargs
            ):
                raise InvalidModelRequestError(
                    "DreamLite2-mobile does not support classifier-free guidance"
                )
            guidance_scale = 1.0
        elif is_edit:
            if "text_guidance_scale" in explicit_kwargs:
                raw_text_cfg = explicit_kwargs["text_guidance_scale"]
            elif "guidance_scale" in explicit_kwargs:
                raw_text_cfg = explicit_kwargs["guidance_scale"]
            else:
                raw_text_cfg = config.get("text_guidance_scale", 4.0)
            text_guidance_scale = _validate_non_negative_float(
                raw_text_cfg, "text_guidance_scale"
            )
            image_guidance_scale = _validate_non_negative_float(
                config.get("image_guidance_scale", 1.5), "image_guidance_scale"
            )
        else:
            guidance_scale = _validate_non_negative_float(
                config.get("guidance_scale", 7.5), "guidance_scale"
            )

        target_width: Optional[int] = None
        target_height: Optional[int] = None
        if not is_edit:
            width, height = _parse_dimensions("1024*1024" if size is None else size)
            if "width" in explicit_kwargs:
                width = _validate_positive_int(explicit_kwargs["width"], "width")
            if "height" in explicit_kwargs:
                height = _validate_positive_int(explicit_kwargs["height"], "height")
            if width % _DIMENSION_MULTIPLE or height % _DIMENSION_MULTIPLE:
                raise InvalidModelRequestError(
                    f"DreamLite2 width and height must be positive multiples of {_DIMENSION_MULTIPLE}"
                )
            target_width, target_height = width, height
        else:
            source_width, source_height = references[0].size
            if size is not None and size != "" and size != "original":
                parsed_w, parsed_h = _parse_dimensions(size)
                target_width, target_height = parsed_w, parsed_h
            if "width" in explicit_kwargs or "height" in explicit_kwargs:
                w = (
                    _validate_positive_int(explicit_kwargs["width"], "width")
                    if "width" in explicit_kwargs
                    else (target_width if target_width is not None else source_width)
                )
                h = (
                    _validate_positive_int(explicit_kwargs["height"], "height")
                    if "height" in explicit_kwargs
                    else (target_height if target_height is not None else source_height)
                )
                target_width, target_height = w, h

        seeds = self._resolve_seeds(config.get("seed"), n)
        progressor = config.get("progressor")
        cancel_event = config.get("_cancel_event")

        rgb_references = [_ensure_rgb_image(ref) for ref in references]
        expected_edit_size = (
            (target_width, target_height)
            if (target_width is not None and target_height is not None)
            else (rgb_references[0].size if is_edit else None)
        )

        images: List[Image.Image] = []
        for index, image_seed in enumerate(seeds):
            step_callback, cancel_check = self._make_step_hooks(
                image_index=index,
                total_images=n,
                progressor=progressor,
                cancel_event=cancel_event,
            )
            if cancel_check is not None:
                cancel_check()
            generator = torch.Generator(device="cpu").manual_seed(image_seed)
            try:
                if is_edit:
                    call_kwargs: Dict[str, Any] = {
                        "prompt": prompt_text,
                        "image": rgb_references[0],
                        "reference_images": rgb_references[1:],
                        "generator": generator,
                        "height": target_height,
                        "width": target_width,
                        "num_inference_steps": num_steps,
                        "negative_prompt": negative_prompt,
                        "text_guidance_scale": text_guidance_scale,
                        "image_guidance_scale": image_guidance_scale,
                    }
                else:
                    call_kwargs = {
                        "prompt": prompt_text,
                        "generator": generator,
                        "height": target_height,
                        "width": target_width,
                        "num_inference_steps": num_steps,
                        "guidance_scale": guidance_scale,
                        "negative_prompt": negative_prompt,
                    }
                if step_callback is not None:
                    call_kwargs["step_callback"] = step_callback
                if cancel_check is not None:
                    call_kwargs["cancel_check"] = cancel_check
                output = self._pipeline(**call_kwargs)
            except ValueError as exc:
                raise InvalidModelRequestError(str(exc)) from exc

            generated = output[0]
            if (
                is_edit
                and expected_edit_size is not None
                and generated.size != expected_edit_size
            ):
                generated = generated.resize(
                    expected_edit_size, Image.Resampling.LANCZOS
                )
            images.append(generated)
            if progressor is not None and step_callback is None:
                progressor.set_progress((index + 1) / n)

        return handle_image_result(response_format, images)

    def text_to_image(
        self,
        prompt: Union[str, List[str]],
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        **kwargs: Any,
    ):
        return self._generate(
            prompt=prompt,
            references=[],
            n=n,
            size=size,
            response_format=response_format,
            kwargs=kwargs,
        )

    def image_to_image(
        self,
        image: Union[Image.Image, List[Image.Image]],
        prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs: Any,
    ):
        references = list(image) if isinstance(image, (list, tuple)) else [image]
        extra = kwargs.pop("reference_images", None)
        if extra is not None:
            references.extend(extra if isinstance(extra, (list, tuple)) else [extra])
        if not references or not all(
            isinstance(ref, Image.Image) for ref in references
        ):
            raise InvalidModelRequestError("DreamLite2 requires PIL reference images")
        return self._generate(
            prompt=prompt or "",
            references=references,
            n=n,
            size=size,
            response_format=response_format,
            kwargs=kwargs,
        )

    def inpainting(self, *args: Any, **kwargs: Any):
        raise InvalidModelRequestError("DreamLite2 does not support masked editing")

    async def img2img(self, **kwargs: Any):
        if kwargs.get("mask"):
            raise InvalidModelRequestError("DreamLite2 does not support masked editing")
        return await super().img2img(**kwargs)
