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

"""Shared adapter for built-in Diffusers modular image pipelines."""

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

from PIL import Image

from ...core.exceptions import InvalidModelRequestError
from ...utils import dependency_import_message
from .sdapi import SDAPIDiffusionModelMixin
from .utils import MAX_IMAGE_SEED, handle_image_result, resolve_image_seed_list

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2

logger = logging.getLogger(__name__)


class ModularDiffusionModel(SDAPIDiffusionModelMixin):
    _display_name: str
    _component_label: str
    _pipeline_class_name: str
    _diffusers_requirement: str
    _max_reference_images: int
    _component_repositories: Tuple[str, ...] = ()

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
        self._device = device
        self._kwargs = (model_spec.default_model_config or {}).copy()
        self._kwargs.update(kwargs)
        self._model: Any = None

    @property
    def model_ability(self) -> List[str]:
        return self._model_spec.model_ability or []

    @classmethod
    def _get_runtime(
        cls, device: Optional[str], cpu_offload: bool
    ) -> Tuple[Any, Any, str]:
        from ...device_utils import get_available_device

        try:
            import diffusers
            from diffusers import ComponentsManager

            pipeline_class = getattr(diffusers, cls._pipeline_class_name, None)
            if pipeline_class is None:
                raise ImportError(f"Missing {cls._pipeline_class_name}")
        except ImportError as exc:
            detail = dependency_import_message(
                "diffusers",
                exc,
                install_hint=f'Install with `pip install "{cls._diffusers_requirement}"`.',
            )
            raise ImportError(
                f"{cls._display_name} requires {cls._diffusers_requirement}. {detail}"
            ) from exc

        device = device or get_available_device()
        if cpu_offload:
            from diffusers.utils.torch_utils import TorchDeviceBackend

            # Auto offload needs a free-memory query for the selected device.
            # Check before downloading or allocating any component weights.
            try:
                TorchDeviceBackend(device).mem_get_info()
            except (AttributeError, NotImplementedError, RuntimeError) as exc:
                raise ValueError(
                    f"{cls._display_name} CPU offload is unavailable on device "
                    f"{device!r}: {exc} Select a device with a supported "
                    "free-memory query, or set cpu_offload=False if the model "
                    "fits in the selected device's memory."
                ) from exc
        return ComponentsManager, pipeline_class, device

    def load(self) -> None:
        import torch

        from ..cache_manager import CacheManager
        from ..core import CacheableModelSpec

        for option in ("lora_model", "gguf_model_path", "lightning_model_path"):
            if self._kwargs.get(option):
                raise ValueError(f"{self._display_name} does not support {option}")

        cpu_offload = self._kwargs.get("cpu_offload", False)
        manager_class, pipeline_class, self._device = self._get_runtime(
            self._device, cpu_offload
        )
        dtype = self._kwargs.get("torch_dtype", "bfloat16")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        manager = manager_class()
        pipeline = pipeline_class.from_pretrained(
            self._model_path, components_manager=manager
        )

        # Modular indexes can reference other repositories, notably the prompt
        # upsampler. Cache every external component through the selected hub.
        paths = {}
        repo_paths = {
            repo: self._model_path
            for repo in (self._model_spec.model_id, *self._component_repositories)
        }
        for name in pipeline.pretrained_component_names:
            spec = pipeline.get_component_spec(name)
            repo = spec.pretrained_model_name_or_path
            if not repo:
                raise ValueError(
                    f"Missing repository for {self._component_label} component: {name}"
                )
            if Path(repo).is_dir():
                paths[name] = repo
            else:
                hub = self._model_spec.model_hub
                if repo not in repo_paths:
                    repo_paths[repo] = CacheManager(
                        CacheableModelSpec(
                            model_name=repo.rsplit("/", 1)[-1],
                            model_id=repo,
                            model_hub=hub,
                            model_revision=(
                                "master"
                                if hub == "modelscope"
                                else spec.revision or "main"
                            ),
                        )
                    ).cache()
                paths[name] = repo_paths[repo]
        component_kwargs = {}
        if self._kwargs.get("quantization_config") is not None:
            # Modular Diffusers accepts a config per component. Forward the
            # serialized configs so both Transformers and Diffusers can load
            # quantized weights without changing the VAE's precision.
            component_kwargs["quantization_config"] = self._kwargs[
                "quantization_config"
            ]
        load_groups: List[Optional[List[str]]] = [None]
        if component_kwargs:
            # Transformers needs temporary full-precision tensors while
            # quantizing. Load text encoders before a resident DiT consumes
            # the memory needed by that conversion, notably on unified memory.
            encoders = [name for name in paths if name.startswith("text_encoder")]
            load_groups = [[name] for name in encoders]
            remaining = [name for name in paths if name not in encoders]
            if remaining:
                load_groups.append(remaining)
        for names in load_groups:
            pipeline.load_components(
                names=names,
                dtype={"vae": torch.float32, "default": dtype},
                pretrained_model_name_or_path=paths,
                revision=None,
                local_files_only=True,
                **component_kwargs,
            )
        # Diffusers logs component load failures rather than raising them.
        missing = [
            name
            for name in pipeline.pretrained_component_names
            if getattr(pipeline, name, None) is None
        ]
        if missing:
            raise RuntimeError(
                f"Failed to load {self._component_label} components: {', '.join(missing)}"
            )
        if cpu_offload:
            manager.enable_auto_cpu_offload(device=self._device)
        else:
            pipeline.to(self._device)
        self._model = pipeline

    def _generate(
        self,
        prompt: str,
        n: int,
        size: Optional[str],
        response_format: str,
        **kwargs: Any,
    ):
        import torch

        if self._model is None:
            raise RuntimeError(f"{self._display_name} is not loaded")
        if not isinstance(prompt, str):
            raise InvalidModelRequestError(
                f"{self._display_name} requires a string prompt"
            )
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidModelRequestError("n must be a positive integer")
        config = (self._model_spec.default_generate_config or {}).copy()
        config.update(
            {key: value for key, value in kwargs.items() if value is not None}
        )
        if size is not None:
            dimensions = re.fullmatch(r"(\d+)[*xX](\d+)", size)
            if dimensions is None or any(
                int(value) <= 0 for value in dimensions.groups()
            ):
                raise InvalidModelRequestError(f"Invalid image size: {size!r}")
            config["width"], config["height"] = map(int, dimensions.groups())

        seed = config.pop("seed", None)
        seeds = resolve_image_seed_list(seed, n)
        if seeds is not None:
            config["generator"] = [
                torch.Generator().manual_seed(value) for value in seeds
            ]
        elif seed is not None and seed != -1:
            if (
                isinstance(seed, bool)
                or not isinstance(seed, int)
                or not 0 <= seed <= MAX_IMAGE_SEED
            ):
                raise ValueError(
                    f"Image seeds must be -1 or between 0 and {MAX_IMAGE_SEED}"
                )
            config["generator"] = torch.Generator().manual_seed(seed)
        progressor = config.pop("progressor", None)
        return_images = config.pop("_return_images", False)
        allowed = set(self._model.blocks.input_names)
        for key in list(config):
            if key not in allowed:
                logger.warning(
                    "%s cannot accept `%s`, will ignore it", self._display_name, key
                )
                config.pop(key)
        if progressor is not None:
            progressor.set_progress(0.0)
        config["prompt"] = prompt
        batched = "num_images_per_prompt" in allowed
        if batched:
            config["num_images_per_prompt"] = n
        # Some modular pipelines, including MiniMax-H3-Image, accept only one
        # output and one generator per call. Preserve per-image seeds there.
        call_count = 1 if batched else n
        images = []
        for index in range(call_count):
            call_config = config.copy()
            if not batched and isinstance(config.get("generator"), list):
                call_config["generator"] = config["generator"][index]
            images.extend(self._model(output="images", **call_config))
            if progressor is not None:
                progressor.set_progress((index + 1) / call_count)
        return images if return_images else handle_image_result(response_format, images)

    def text_to_image(
        self,
        prompt: str,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        **kwargs: Any,
    ):
        return self._generate(prompt, n, size, response_format, **kwargs)

    def image_to_image(
        self,
        image: Union[Image.Image, List[Image.Image]],
        prompt: Union[str, List[str]] = "",
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs: Any,
    ):
        if isinstance(prompt, list) and len(prompt) == 1:
            prompt = prompt[0]
        if not isinstance(prompt, str):
            raise InvalidModelRequestError(
                f"{self._display_name} requires a string prompt"
            )
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        references = kwargs.pop("reference_images", None)
        if references is not None:
            images.extend(
                references if isinstance(references, (list, tuple)) else [references]
            )
        if not 1 <= len(images) <= self._max_reference_images:
            raise InvalidModelRequestError(
                f"{self._display_name} requires 1 to "
                f"{self._max_reference_images} reference images"
            )
        if not all(isinstance(item, Image.Image) for item in images):
            raise InvalidModelRequestError(
                f"{self._component_label} reference images must be PIL images"
            )
        return self._generate(
            prompt,
            n,
            None if size == "" else size,
            response_format,
            image=images,
            **kwargs,
        )
