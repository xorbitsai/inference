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

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from PIL import Image

from ...core.exceptions import InvalidModelRequestError
from .utils import MAX_IMAGE_SEED, handle_image_result, resolve_image_seed_list

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2

logger = logging.getLogger(__name__)


class Ideogram46ImageModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "ImageModelFamilyV2",
        device: Optional[str] = None,
        cpu_offload: bool = False,
        **kwargs: Any,
    ) -> None:
        self._model_uid = model_uid
        self._model_path = model_path
        self.model_family = self.model_spec = model_spec
        self._precision = model_spec.quantization
        self._device = device
        self._cpu_offload = cpu_offload
        self._pipeline: Any = None
        if any(
            kwargs.get(option)
            for option in ("lora_model", "gguf_model_path", "lightning_model_path")
        ):
            raise ValueError(
                "Ideogram-4.6-dev does not support LoRA, GGUF or Lightning"
            )

    @property
    def model_ability(self) -> List[str]:
        return self.model_spec.model_ability or []

    def _load_bf16_pipeline(self):
        import torch
        from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
        from transformers import Qwen2Tokenizer, Qwen3VLModel

        from ...thirdparty.ideogram46_diffusers import (
            Ideogram46Pipeline,
            Ideogram46Transformer2DModel,
        )

        path = Path(self._model_path)
        config = Ideogram46Pipeline.load_config(path, local_files_only=True)
        pipeline_options = {
            key: config[key]
            for key in ("min_image_side", "mu", "std", "alpha", "max_sequence_length")
            if key in config
        }

        # The checkpoint's model_index.json names a DiT class added after
        # Diffusers 0.43. Load it directly alongside the standard components.
        return Ideogram46Pipeline(
            transformer=Ideogram46Transformer2DModel.from_pretrained(
                path / "transformer", torch_dtype=torch.bfloat16, local_files_only=True
            ),
            vae=AutoencoderKLFlux2.from_pretrained(
                path / "vae", torch_dtype=torch.bfloat16, local_files_only=True
            ),
            text_encoder=Qwen3VLModel.from_pretrained(
                path / "text_encoder", dtype=torch.bfloat16, local_files_only=True
            ),
            tokenizer=Qwen2Tokenizer.from_pretrained(
                path / "tokenizer", local_files_only=True
            ),
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
                path / "scheduler", local_files_only=True
            ),
            **pipeline_options,
        )

    def load(self) -> None:
        import torch

        from ...device_utils import get_available_device

        device = self._device or get_available_device()
        if self._precision == "BF16":
            pipeline = self._load_bf16_pipeline()
            transformer_dtype = pipeline.transformer.dtype
            text_encoder_dtype = pipeline.text_encoder.dtype
            if (transformer_dtype, text_encoder_dtype) != (
                torch.bfloat16,
                torch.bfloat16,
            ):
                raise RuntimeError("Ideogram-4.6-dev did not load BF16 weights")
            if self._cpu_offload:
                pipeline.enable_model_cpu_offload(device=device)
            else:
                pipeline.to(device)
            backend = "bundled Diffusers Ideogram46Pipeline"
            weight_details = (
                f"transformer={transformer_dtype}, text_encoder={text_encoder_dtype}"
            )
        elif self._precision in ("FP8", "NF4"):
            if self._cpu_offload:
                raise ValueError(
                    "cpu_offload is only supported with Ideogram-4.6-dev BF16"
                )
            if self._precision == "NF4" and torch.device(device).type != "cuda":
                raise ValueError("Ideogram-4.6-dev NF4 requires a CUDA or ROCm GPU")
            from ...thirdparty.ideogram46 import (
                Ideogram4_6Pipeline,
                Ideogram4_6PipelineConfig,
            )

            pipeline = Ideogram4_6Pipeline.from_pretrained(
                config=Ideogram4_6PipelineConfig(weights_repo=self._model_path),
                device=device,
                dtype=torch.bfloat16,
            )
            components = (pipeline.conditional_transformer, pipeline.text_encoder)
            if self._precision == "FP8":
                from ...thirdparty.ideogram46.quantized_loading import Fp8Linear

                transformer_layers, text_layers = (
                    sum(
                        isinstance(module, Fp8Linear)
                        and module.weight.dtype == torch.float8_e4m3fn
                        for module in component.modules()
                    )
                    for component in components
                )
                quantized_dtype = "float8_e4m3fn"
            else:
                from bitsandbytes.nn import Linear4bit

                transformer_layers, text_layers = (
                    sum(
                        isinstance(module, Linear4bit)
                        and getattr(module.weight.quant_state, "quant_type", None)
                        == "nf4"
                        for module in component.modules()
                    )
                    for component in components
                )
                quantized_dtype = "bitsandbytes NF4"
            if not transformer_layers or not text_layers:
                raise RuntimeError(
                    f"Ideogram-4.6-dev checkpoint did not load {self._precision} weights"
                )
            weight_details = (
                f"{quantized_dtype} layers: transformer={transformer_layers}, "
                f"text_encoder={text_layers}"
            )
            backend = "bundled official Ideogram4_6Pipeline"
        else:
            raise ValueError(
                f"Unsupported Ideogram-4.6-dev precision: {self._precision}"
            )

        self._device = device
        self._pipeline = pipeline
        logger.info(
            "Loaded %s with %s (%s, %s) from %s",
            self._model_uid,
            backend,
            self._precision,
            weight_details,
            self._model_path,
        )

    def _generate(
        self,
        prompt: Optional[Union[str, List[str]]],
        references: List[Image.Image],
        n: int,
        size: Optional[str],
        response_format: str,
        kwargs: Dict[str, Any],
    ):
        import torch

        if self._pipeline is None:
            raise RuntimeError("Ideogram-4.6-dev is not loaded")
        # The multipart variations form can pass a single prompt as a list.
        if isinstance(prompt, list):
            if len(prompt) > 1:
                raise InvalidModelRequestError(
                    "Ideogram-4.6-dev accepts exactly one prompt"
                )
            prompt = prompt[0] if prompt else None
        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidModelRequestError("Ideogram-4.6-dev requires a prompt")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidModelRequestError("n must be a positive integer")

        dimensions = {}
        if size and size != "original":
            match = re.fullmatch(r"([0-9]{1,4})[xX*]([0-9]{1,4})", size)
            if match is None:
                raise InvalidModelRequestError(f"Invalid image size: {size!r}")
            dimensions = {"width": int(match[1]), "height": int(match[2])}
        elif not references:
            dimensions = {"width": 1024, "height": 1024}
        options = (self.model_spec.default_generate_config or {}).copy()
        options.update(
            {key: value for key, value in kwargs.items() if value is not None}
        )
        steps = options.get("num_inference_steps", 12)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise InvalidModelRequestError(
                "num_inference_steps must be a positive integer"
            )
        if (
            options.get("guidance_scale", 1) != 1
            or str(options.get("negative_prompt", "")).strip()
        ):
            raise InvalidModelRequestError(
                "Ideogram-4.6-dev does not support classifier-free guidance or negative prompts"
            )
        seed = options.get("seed", -1)
        try:
            seeds = resolve_image_seed_list(seed, n)
            if seeds is None:
                if seed == -1:
                    seeds = resolve_image_seed_list([], n)
                else:
                    first_seed = resolve_image_seed_list([seed], 1)
                    assert first_seed is not None
                    seeds = [
                        (first_seed[0] + index) % (MAX_IMAGE_SEED + 1)
                        for index in range(n)
                    ]
        except ValueError as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        assert seeds is not None

        pipeline_kwargs = {
            **dimensions,
            "reference_images": [references] if references else None,
            "snapback": options.get("snapback", True),
        }
        progressor = options.get("progressor")
        images = []
        for index, image_seed in enumerate(seeds):
            try:
                if self._precision == "BF16":
                    generator = torch.Generator(
                        device=(
                            "cpu"
                            if str(self._device).startswith("mps")
                            else self._device
                        )
                    ).manual_seed(image_seed)
                    result = self._pipeline(
                        prompt,
                        num_inference_steps=steps,
                        generator=generator,
                        **pipeline_kwargs,
                    ).images
                else:
                    result = self._pipeline(
                        prompt, num_steps=steps, seed=image_seed, **pipeline_kwargs
                    )
            except ValueError as exc:
                raise InvalidModelRequestError(str(exc)) from exc
            images.extend(result)
            if progressor is not None:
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
        return self._generate(prompt, [], n, size, response_format, kwargs)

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
            raise InvalidModelRequestError(
                "Ideogram-4.6-dev requires PIL reference images"
            )
        return self._generate(prompt, references, n, size, response_format, kwargs)
