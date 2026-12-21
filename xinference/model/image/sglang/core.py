# Copyright 2022-2026 XProbe Inc.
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

import asyncio
import logging
import os
import random
import sys
import tempfile
import uuid
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ....types import LoRA
from ....utils import dependency_import_guard
from ...lightning import resolve_request_lightning
from ..minimax_h3 import MINIMAX_H3_IMAGE_NAME
from ..utils import (
    MAX_IMAGE_SEED,
    handle_image_result,
    parse_image_size,
    resolve_image_seed_list,
)

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2

logger = logging.getLogger(__name__)

# Image models verified against the sglang-diffusion compatibility matrix:
# https://docs.sglang.io/docs/sglang-diffusion/compatibility_matrix
SGLANG_SUPPORTED_IMAGE_MODELS = (
    "GLM-Image",
    "Krea-2-Raw",
    "Krea-2-Turbo",
    MINIMAX_H3_IMAGE_NAME,
    "Qwen-Image",
    "Qwen-Image-2512",
    "Qwen-Image-2.1",
    "Qwen-Image-2.1-Turbo",
    "Z-Image",
    "Z-Image-Turbo",
    "FLUX.1-dev",
)

# Most models use the text-to-image adapter. MiniMax also supports image editing.
SGLANG_SUPPORTED_ABILITIES = ("text2image",)

# Worker paths and output controls are managed by the adapter.
_MINIMAX_H3_SAMPLING_OPTIONS = frozenset(
    {
        "generator_device",
        "guidance_scale",
        "min_generation_area",
        "num_inference_steps",
        "quality",
        "request_id",
        "true_cfg_scale",
    }
)


def _filter_kwargs_by_dataclass_fields(
    kwargs: Dict[str, Any], dataclass_type: Any, purpose: str
) -> Dict[str, Any]:
    import dataclasses

    valid_keys = {f.name for f in dataclasses.fields(dataclass_type)}
    dropped = sorted(set(kwargs) - valid_keys)
    if dropped:
        logger.info("Dropping args unsupported by SGLang %s: %s", purpose, dropped)
    return {k: v for k, v in kwargs.items() if k in valid_keys}


class SGLangDiffusionModel:
    # SGLang 0.5.20 uses a separate scheduler socket for every request.
    # Concurrent calls reach its native dynamic batching queue.
    allow_batch = True
    supported_abilities: Tuple[str, ...] = SGLANG_SUPPORTED_ABILITIES

    def __init__(
        self,
        model_uid: str,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        lora_model: Optional[List[LoRA]] = None,
        lora_load_kwargs: Optional[Dict] = None,
        lora_fuse_kwargs: Optional[Dict] = None,
        model_spec: Optional["ImageModelFamilyV2"] = None,
        gguf_model_path: Optional[str] = None,
        lightning_model_path: Optional[str] = None,
        **kwargs,
    ):
        if gguf_model_path:
            raise ValueError(
                "GGUF quantization is not supported by the SGLang diffusion engine, "
                "please use the diffusers engine instead"
            )
        if lightning_model_path:
            raise ValueError(
                "Lightning LoRA acceleration is not supported by the SGLang diffusion "
                "engine, please use the diffusers engine instead"
            )
        if lora_model:
            raise ValueError(
                "LoRA is not supported by the SGLang diffusion engine yet, "
                "please use the diffusers engine instead"
            )
        if kwargs.get("controlnet"):
            raise ValueError(
                "Controlnet is not supported by the SGLang diffusion engine, "
                "please use the diffusers engine instead"
            )
        # only advertise the abilities this engine implements, so the model
        # description does not report endpoints that would fail; copy the
        # family first to keep the caller's (possibly shared builtin) spec
        # untouched
        if model_spec is not None:
            if model_spec.model_name == MINIMAX_H3_IMAGE_NAME:
                self.supported_abilities = (*SGLANG_SUPPORTED_ABILITIES, "image2image")
            restricted_spec = model_spec.copy()
            restricted_spec.model_ability = [
                ability
                for ability in (restricted_spec.model_ability or [])
                if ability in self.supported_abilities
            ]
            model_spec = restricted_spec
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        self._model = None
        self._model_spec = model_spec
        self._abilities = model_spec.model_ability or []  # type: ignore
        self._kwargs = kwargs

    @property
    def model_ability(self):
        return self._abilities

    @property
    def _is_minimax_h3(self) -> bool:
        return (
            self._model_spec is not None
            and self._model_spec.model_name == MINIMAX_H3_IMAGE_NAME
        )

    def _require_scheduler_completion(self, feature: str) -> None:
        if self._kwargs.get("scheduler_rpc_timeout") is not None:
            raise ValueError(
                f"SGLang {feature} requires scheduler_rpc_timeout=None. "
                "The scheduler can keep generating after the client times out."
            )

    def validate_detached_generation(self) -> None:
        self._require_scheduler_completion("background generation")

    def validate_serialized_replica_admission(self) -> None:
        self._require_scheduler_completion("replica autoscaling")
        # DiffGenerator waits for the generation to finish. With the default
        # singleton scheduler, sending additional requests would hide them in
        # the transport queue. Keep them at the actor where they can move.
        if (
            int(self._kwargs.get("batching_max_size") or 1) > 1
            or self._kwargs.get("disagg_mode")
            or str(self._kwargs.get("disagg_role") or "monolithic") != "monolithic"
            or int(self._kwargs.get("dp_size") or 1) > 1
        ):
            raise ValueError(
                "SGLang replica autoscaling requires a monolithic singleton scheduler. "
                "This configuration uses native concurrency without observable load."
            )

    def load(self):
        from importlib.metadata import version

        from packaging.version import Version

        with dependency_import_guard(
            "sglang", install_hint="Install with `pip install 'sglang[diffusion]'`."
        ):
            current_version = Version(version("sglang"))
        if self._is_minimax_h3 and current_version < Version("1.0.0"):
            raise ImportError("MiniMax-H3-Image requires sglang[diffusion]>=1.0.0")
        if current_version < Version("0.5.20"):
            raise ImportError("Concurrent diffusion requires sglang[diffusion]>=0.5.20")
        if self._model_spec.model_name in (
            "Qwen-Image-2.1",
            "Qwen-Image-2.1-Turbo",
        ) and current_version < Version("0.5.21"):
            raise ImportError("Qwen-Image-2.1 requires sglang[diffusion]>=0.5.21")
        # sglang JIT-compiles kernels at runtime via the ninja binary, which
        # the ninja wheel installs into the interpreter's bin directory; that
        # directory is not on PATH when the model subprocess is spawned with
        # a virtualenv interpreter
        bin_dir = os.path.dirname(sys.executable)
        if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        with dependency_import_guard(
            "sglang", install_hint="Install with `pip install 'sglang[diffusion]'`."
        ):
            from sglang.multimodal_gen import DiffGenerator
            from sglang.multimodal_gen.runtime.server_args import ServerArgs

        engine_kwargs = _filter_kwargs_by_dataclass_fields(
            self._kwargs, ServerArgs, "server args"
        )
        logger.debug(
            "Loading SGLang diffusion model from %s, kwargs: %s",
            self._model_path,
            engine_kwargs,
        )
        self._model = DiffGenerator.from_pretrained(
            model_path=self._model_path,
            **engine_kwargs,
        )

    def stop(self):
        if self._model is not None:
            try:
                self._model.shutdown()
            except Exception:
                logger.warning(
                    "Failed to shutdown SGLang diffusion model", exc_info=True
                )
            self._model = None

    def _build_sampling_params(
        self,
        prompt: str,
        n: int,
        width: int,
        height: int,
        generate_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        resolve_request_lightning(generate_config.pop("use_lightning", None), False)
        seed = generate_config.pop("seed", None)
        if seed is None or seed == -1:
            # SamplingParams uses a fixed default seed; keep the default
            # xinference behavior of generating a new image every call
            seed = random.randint(0, 2**31 - 1)

        if self._is_minimax_h3:
            from sglang.multimodal_gen.configs.sample.minimax_h3_image import (
                MiniMaxH3ImageSamplingParams as SamplingParams,
            )

            params = {
                key: value
                for key, value in generate_config.items()
                if key in _MINIMAX_H3_SAMPLING_OPTIONS
            }
        else:
            from sglang.multimodal_gen.configs.sample.sampling_params import (
                SamplingParams,
            )

            params = dict(generate_config)

        if (
            self._model_spec
            and self._model_spec.model_name in ("Krea-2-Raw", "Krea-2-Turbo")
            and params.get("guidance_scale") is not None
        ):
            # Krea's reference CFG is cond + cfg * (cond - uncond), while
            # SGLang uses uncond + scale * (cond - uncond).
            params["guidance_scale"] += 1.0
        params.update(
            prompt=prompt,
            width=width,
            height=height,
            num_outputs_per_prompt=n,
            seed=seed,
            save_output=False,
            return_frames=True,
        )
        params = _filter_kwargs_by_dataclass_fields(
            params, SamplingParams, "sampling params"
        )
        # xinference injects request_id as uuid.UUID, which SamplingParams
        # accepts but sglang cannot JSON-serialize when shipping the request
        # to its runtime
        return {k: str(v) if isinstance(v, uuid.UUID) else v for k, v in params.items()}

    @staticmethod
    def _extract_images(result: Any) -> List[Any]:
        import numpy as np

        if result is None:
            raise RuntimeError(
                "SGLang image generation failed, see server logs for details"
            )
        results = result if isinstance(result, list) else [result]
        images = []
        for res in results:
            frames = getattr(res, "frames", None)
            if frames is None:
                continue
            if not isinstance(frames, (list, tuple)):
                frames = [frames]
            for frame in frames:
                if isinstance(frame, Image.Image):
                    images.append(frame)
                elif isinstance(frame, np.ndarray):
                    if frame.ndim == 3 and frame.shape[-1] == 1:
                        frame = frame[..., 0]
                    images.append(Image.fromarray(frame))
                else:
                    raise RuntimeError(
                        f"Unexpected frame type from SGLang: {type(frame)}"
                    )
        if not images:
            raise RuntimeError(
                "SGLang image generation returned no images, "
                "see server logs for details"
            )
        return images

    async def text_to_image(
        self,
        prompt: str,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        **kwargs,
    ):
        width, height = parse_image_size(size)
        if self._is_minimax_h3 and kwargs.get("image_path") is not None:
            raise InvalidModelRequestError(
                "Send reference images to the image edit API"
            )
        return await self._generate_images(
            prompt, n, width, height, response_format, kwargs
        )

    async def image_to_image(
        self,
        image: Union[Image.Image, List[Image.Image]],
        prompt: Union[str, List[str]] = "",
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs,
    ):
        if "image2image" not in self.model_ability:
            raise InvalidModelRequestError(
                "This SGLang model does not support image editing"
            )
        if isinstance(prompt, list) and len(prompt) == 1:
            prompt = prompt[0]
        if not isinstance(prompt, str):
            raise InvalidModelRequestError("MiniMax-H3-Image requires a string prompt")
        # The REST edit endpoint sends whitespace when no negative prompt is supplied.
        negative_prompt = kwargs.get("negative_prompt")
        if isinstance(negative_prompt, str) and not negative_prompt.strip():
            kwargs.pop("negative_prompt")
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        references = kwargs.pop("reference_images", None)
        if references is not None:
            images.extend(
                references if isinstance(references, (list, tuple)) else [references]
            )
        if not 1 <= len(images) <= 16 or not all(
            isinstance(reference, Image.Image) for reference in images
        ):
            raise InvalidModelRequestError(
                "MiniMax-H3-Image requires 1 to 16 reference images"
            )
        width, height = parse_image_size(size) if size else images[0].size
        return await self._generate_images(
            prompt, n, width, height, response_format, kwargs, images
        )

    def _generate_with_references(
        self, sampling_params_kwargs: Dict[str, Any], references: List[Image.Image]
    ) -> Any:
        # The generation thread keeps the reference files alive if the caller cancels.
        assert self._model is not None
        with tempfile.TemporaryDirectory() as temp_dir:
            image_paths = []
            for index, reference in enumerate(references):
                path = Path(temp_dir) / f"{index}.png"
                reference.convert("RGB").save(path)
                image_paths.append(str(path))
            return self._model.generate(
                sampling_params_kwargs={
                    **sampling_params_kwargs,
                    "image_path": image_paths,
                }
            )

    async def _generate_images(
        self,
        prompt: str,
        n: int,
        width: int,
        height: int,
        response_format: str,
        kwargs: Dict[str, Any],
        references: Optional[List[Image.Image]] = None,
    ):
        assert self._model is not None
        generate_config: Dict[str, Any] = (
            self._model_spec.default_generate_config or {}  # type: ignore
        ).copy()
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidModelRequestError("n must be a positive integer")
        generate_config.update({k: v for k, v in kwargs.items() if v is not None})
        seed = generate_config.get("seed")
        if self._is_minimax_h3:
            if response_format not in ("url", "b64_json"):
                raise InvalidModelRequestError(
                    "response_format must be 'url' or 'b64_json'"
                )
            if not isinstance(prompt, str) or not prompt.strip():
                raise InvalidModelRequestError("MiniMax-H3-Image requires a prompt")
            if width <= 0 or height <= 0:
                raise InvalidModelRequestError("Image dimensions must be positive")
            if generate_config.get("negative_prompt") is not None:
                raise InvalidModelRequestError(
                    "MiniMax-H3-Image does not support negative_prompt"
                )
            steps = generate_config.get("num_inference_steps", 6)
            if not isinstance(steps, int) or steps != 6:
                raise InvalidModelRequestError(
                    "MiniMax-H3-Image requires num_inference_steps=6"
                )
            for key in ("guidance_scale", "true_cfg_scale"):
                scale = generate_config.get(key, 1)
                if isinstance(scale, bool) or scale != 1:
                    raise InvalidModelRequestError(f"MiniMax-H3-Image requires {key}=1")
            # The native sampler generates one image per request.
            if seed is None or (isinstance(seed, int) and seed == -1):
                seed = []
            elif not isinstance(seed, (list, tuple)):
                if (
                    isinstance(seed, bool)
                    or not isinstance(seed, int)
                    or not (0 <= seed <= MAX_IMAGE_SEED)
                ):
                    raise InvalidModelRequestError(
                        f"Image seeds must be -1 or between 0 and {MAX_IMAGE_SEED}"
                    )
                seed = [(seed + index) % (MAX_IMAGE_SEED + 1) for index in range(n)]
        try:
            seeds = resolve_image_seed_list(seed, n)
        except ValueError as exc:
            if self._is_minimax_h3:
                raise InvalidModelRequestError(str(exc)) from exc
            raise

        configs = (
            [{**generate_config, "seed": seed} for seed in seeds]
            if seeds is not None
            else [generate_config]
        )
        outputs_per_config = 1 if seeds is not None else n
        images = []
        generate = (
            partial(self._generate_with_references, references=references)
            if references
            else self._model.generate
        )
        for config in configs:
            sampling_params_kwargs = self._build_sampling_params(
                prompt, outputs_per_config, width, height, config
            )
            result = await asyncio.to_thread(
                generate, sampling_params_kwargs=sampling_params_kwargs
            )
            images.extend(self._extract_images(result))
        return handle_image_result(response_format, images)
