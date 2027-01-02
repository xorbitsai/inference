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

import asyncio
import contextlib
import copy
import dataclasses
import gc
import importlib
import inspect
import itertools
import json
import logging
import math
import os
import re
import sys
import threading
import types
import warnings
from glob import glob
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import PIL.Image
import torch
from PIL import ImageOps

from ....core.exceptions import InvalidModelRequestError
from ....device_utils import (
    get_available_device,
    gpu_count,
    move_model_to_available_device,
)
from ....types import LoRA
from ....utils import dependency_import_guard
from ...lightning import resolve_request_lightning
from .._compat import LANCZOS
from ..batching.config import ImageBatchingConfig
from ..batching.features import detect_pipeline_capability, request_ineligibility_reason
from ..batching.scheduler import BatchingUnavailableError
from ..constants import DOWNSAMPLE_FACTOR, LATENT_CHANNELS
from ..rng import ImageRNG
from ..sdapi import SDAPIDiffusionModelMixin
from ..utils import handle_image_result, parse_image_size, resolve_image_seed_list

if TYPE_CHECKING:
    from ....core.progress_tracker import Progressor
    from ..core import ImageModelFamilyV2

logger = logging.getLogger(__name__)

SAMPLING_METHODS = [
    "default",
    "DPM++ 2M",
    "DPM++ 2M Karras",
    "DPM++ 2M SDE",
    "DPM++ 2M SDE Karras",
    "DPM++ SDE",
    "DPM++ SDE Karras",
    "DPM2",
    "DPM2 Karras",
    "DPM2 a",
    "DPM2 a Karras",
    "Euler",
    "Euler a",
    "Heun",
    "LMS",
    "LMS Karras",
]


def model_accept_param(params: Union[str, List[str]], model: Any) -> bool:
    params = [params] if isinstance(params, str) else params
    # model is diffusers Pipeline
    parameters = inspect.signature(model.__call__).parameters  # type: ignore
    allow_params = False
    for param in parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            # the __call__ can accept **kwargs,
            # we treat it as it can accept any parameters
            allow_params = True
            break
    if not allow_params:
        if all(param in parameters for param in params):
            allow_params = True
    return allow_params


def prepare_latents_with_noise(raw_prepare_latents: Callable, noise: torch.Tensor):
    # patched function for pipeline.prepare_latents
    def inner(self, *args, **kwargs):
        logger.debug("Using patched prepare_latents")
        pipeline = self

        sig = inspect.signature(raw_prepare_latents)
        bound_args = sig.bind(*args, **kwargs)
        bound_args.apply_defaults()
        # extract parameters
        parameters = bound_args.arguments

        img = parameters.get("image")
        dtype = parameters.get("dtype")
        timestep = parameters.get("timestep")
        device = parameters.get("device")
        return_noise = parameters.get("return_noise")
        return_image_latents = parameters.get("return_image_latents")

        img = img.to(device=device, dtype=dtype)
        fixed_noise = noise.to(device=device, dtype=dtype)
        if img.shape[1] == 4:
            init_latents = img
        else:
            # we have to use internal functions to generate latents
            generator = parameters.get("generator")
            if isinstance(generator, list):
                init_latents = torch.cat(
                    [
                        pipeline.vae.encode(img[index : index + 1]).latent_dist.sample(
                            generator=generator[index]
                        )
                        for index in range(len(img))
                    ]
                )
            else:
                init_latents = pipeline.vae.encode(img).latent_dist.sample(
                    generator=generator
                )
            init_latents = init_latents * pipeline.vae.config.scaling_factor

        if hasattr(pipeline.scheduler, "add_noise"):
            latents = pipeline.scheduler.add_noise(init_latents, fixed_noise, timestep)
        else:
            # Fix for SD3 img2img and inpainting
            latents = pipeline.scheduler.scale_noise(
                init_latents, timestep, fixed_noise
            )
        logger.debug("Prepared latents: %s", latents)

        if not return_noise and not return_image_latents:
            return latents

        outputs = (latents,)
        if return_noise:
            outputs += (fixed_noise,)
        if return_image_latents:
            outputs += (init_latents,)
        return outputs

    return inner


class DiffusionModel(SDAPIDiffusionModelMixin):
    _LIGHTNING_ADAPTER_NAME = "xinference_lightning"

    @staticmethod
    def _check_n(n: int) -> None:
        """Reject a non-positive or non-integer ``n`` as a client error."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidModelRequestError("n must be a positive integer")

    @staticmethod
    def _check_scalar_seed(seed: Any) -> None:
        # torch.Generator.manual_seed accepts signed and unsigned 64-bit seeds.
        if seed is None or isinstance(seed, (list, tuple)):
            return
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not -(2**63) <= seed < 2**64
        ):
            raise InvalidModelRequestError(
                "seed must be an integer between -9223372036854775808 and 18446744073709551615"
            )

    @staticmethod
    def preflight_batching(kwargs: Dict[str, Any]) -> None:
        ImageBatchingConfig.from_launch_kwargs(kwargs.copy())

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
        lightning_version: Optional[str] = None,
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        # model info when loading
        self._model: Any = None
        self._lora_model = lora_model
        self._lora_load_kwargs = lora_load_kwargs or {}
        self._lora_fuse_kwargs = lora_fuse_kwargs or {}
        # deepcache
        self._deepcache_helper = None
        # when a model has text2image ability,
        # it will be loaded as AutoPipelineForText2Image
        # for image2image and inpainting,
        # we convert to the corresponding model
        self._torch_dtype = None
        self._ability_to_models: Dict[Tuple[str, Any], Any] = {}
        self._controlnet_models: Dict[str, Any] = {}
        # info
        self._model_spec = model_spec
        self._abilities = model_spec.model_ability or []  # type: ignore
        self._kwargs = kwargs
        self._has_bnb_quantization = False
        # Image continuous batching (enabled by default; opt out with
        # enable_image_batching=0).  The batching keys are popped
        # from ``self._kwargs`` so they never reach ``from_pretrained``.
        self._batching_config = ImageBatchingConfig.from_launch_kwargs(self._kwargs)
        self._batching_scheduler: Optional[Any] = None
        self._batching_disabled_reason: Optional[str] = None
        # Counts serial (fallback) callers waiting for / holding the engine
        # gate so the batching scheduler can pause admission and let them run.
        self._serial_waiters = 0
        # ModelActor skips its per-replica serializing lock when allow_batch is
        # True.  The engine-level execution gate then keeps the shared pipeline
        # safe between batched steps and serial fallback calls.  The gate is
        # created lazily because the model instance is pickled to the worker
        # subprocess before ``load()`` and RLocks cannot be pickled.
        self.allow_batch = self._batching_config.enabled
        # gguf
        self._gguf_model_path = gguf_model_path
        # lightning
        self._lightning_model_path = lightning_model_path
        self._lightning_steps: Optional[int] = None
        self._lightning_scheduler = None
        self._lightning_layers: List[Any] = []
        self._lightning_lock: Optional[ContextManager[Any]] = None
        if (
            lightning_model_path
            and model_spec is not None
            and "qwen" in model_spec.model_name.lower()
        ):
            for source in (
                os.path.basename(lightning_model_path),
                lightning_version or "",
            ):
                match = re.search(r"([48])steps", source, re.IGNORECASE)
                if match:
                    self._lightning_steps = int(match[1])
                    break
            self.model_family = self._model_spec = model_spec.copy(
                update={
                    "lightning_model_loaded": True,
                    "lightning_inference_steps": self._lightning_steps,
                }
            )

    @property
    def model_ability(self):
        return self._abilities

    @property
    def _execution_gate(self) -> threading.RLock:
        gate = self.__dict__.get("_execution_gate_lock")
        if gate is None:
            gate = threading.RLock()
            self.__dict__["_execution_gate_lock"] = gate
        return gate

    def _offloads_to_cpu(self) -> bool:
        return any(
            self._kwargs.get(flag) for flag in ("cpu_offload", "sequential_cpu_offload")
        )

    def _is_flux2_model(self) -> bool:
        return bool(
            self._model_spec
            and "flux.2" in self._model_spec.model_name.lower()  # type: ignore
        )

    def _is_ideogram4_model(self) -> bool:
        return bool(
            self._model_spec
            and self._model_spec.model_name.lower() == "ideogram4"  # type: ignore
        )

    def _is_glm_image_model(self) -> bool:
        if self._model_spec is None:
            return False
        model_name = self._model_spec.model_name.lower().replace("_", "-")
        return model_name.startswith("glm-image")

    def _is_qwen_image21_model(self) -> bool:
        return bool(
            self._model_spec
            and self._model_spec.model_name.lower()
            in {"qwen-image-2.1", "qwen-image-2.1-turbo"}
        )

    def _is_joyai_image_model(self) -> bool:
        if self._model_spec is None:
            return False
        model_name = self._model_spec.model_name.lower().replace("_", "-")
        return model_name.startswith("joyai-image-edit")

    def _is_joyai_image_edit_plus_model(self) -> bool:
        if self._model_spec is None:
            return False
        model_name = self._model_spec.model_name.lower().replace("_", "-")
        return model_name == "joyai-image-edit-plus"

    @staticmethod
    def _get_pipeline_type(ability: str) -> type:
        if ability == "text2image":
            from diffusers import AutoPipelineForText2Image as AutoPipelineModel
        elif ability == "image2image":
            from diffusers import AutoPipelineForImage2Image as AutoPipelineModel
        elif ability == "inpainting":
            from diffusers import AutoPipelineForInpainting as AutoPipelineModel
        else:
            raise ValueError(f"Unknown ability: {ability}")
        return AutoPipelineModel

    def _get_controlnet_model(self, name: str, path: str):
        from diffusers import ControlNetModel

        try:
            return self._controlnet_models[name]
        except KeyError:
            logger.debug("Loading controlnet %s, from %s", name, path)
            model = ControlNetModel.from_pretrained(path, torch_dtype=self._torch_dtype)
            self._controlnet_models[name] = model
            return model

    @contextlib.contextmanager
    def _engine_execution_guard(self):
        """Serialize engine calls only while a batching runtime is active.

        When batching is unavailable (disabled, unsupported pipeline or a
        failed start) the actor-level lock already serializes requests, so the
        engine gate is unnecessary.  While a serial fallback waits for the
        gate, it advertises itself through ``_serial_waiters`` so the batching
        scheduler stops admitting new work, drains the active batch and hands
        the gate over instead of starving the fallback.
        """
        scheduler = self._batching_scheduler
        if scheduler is None:
            yield
            return
        self._serial_waiters += 1
        try:
            with self._execution_gate:
                yield
        finally:
            self._serial_waiters -= 1

    def _get_model(
        self,
        ability: str,
        controlnet_name: Optional[Union[str, Tuple[str, ...]]] = None,
        controlnet_path: Optional[Union[str, Tuple[str, ...]]] = None,
        loras: Optional[List[LoRA]] = None,
    ):
        with self._engine_execution_guard():
            with self._lightning_lock or contextlib.nullcontext():
                return self._get_or_create_pipeline(
                    ability, controlnet_name, controlnet_path
                )

    def _get_or_create_pipeline(self, ability, controlnet_name, controlnet_path):
        try:
            model = self._ability_to_models[ability, controlnet_name]
        except KeyError:
            model_type = self._get_pipeline_type(ability)

            assert self._model is not None

            if (
                ability == "image2image"
                and controlnet_name is None
                and (self._is_glm_image_model() or self._is_qwen_image21_model())
            ):
                model = self._model
            elif controlnet_name:
                assert controlnet_path
                has_reference = False
                if isinstance(controlnet_name, (list, tuple)):
                    controlnet = []
                    # multiple controlnet
                    for name, path in itertools.zip_longest(
                        controlnet_name, controlnet_path
                    ):
                        if name == "reference":
                            has_reference = True
                        else:
                            controlnet.append(self._get_controlnet_model(name, path))
                    if not controlnet:
                        # if has reference only, set to None
                        controlnet = None
                else:
                    controlnet = None
                    if controlnet_name == "reference":
                        has_reference = True
                    else:
                        controlnet = self._get_controlnet_model(
                            controlnet_name, controlnet_path
                        )
                if has_reference:
                    assert (
                        ability == "text2image"
                    ), "reference controlnet only supports txt2img for now"

                    if self._model_spec.model_base == "SD 1.5":
                        if not controlnet:
                            from ....thirdparty.diffusers_community.stable_diffusion_reference import (
                                StableDiffusionReferencePipeline,
                            )

                            model = StableDiffusionReferencePipeline.from_pipe(
                                self._model,
                                torch_dtype=None,
                                scheduler=copy.deepcopy(self._model.scheduler),
                            )
                        else:
                            raise NotImplementedError
                    else:
                        raise NotImplementedError
                else:
                    model = model_type.from_pipe(self._model, controlnet=controlnet)
            else:
                try:
                    from diffusers import (
                        QwenImageImg2ImgPipeline,
                        QwenImageInpaintPipeline,
                        QwenImagePipeline,
                    )
                except ImportError:
                    QwenImagePipeline = None
                    QwenImageImg2ImgPipeline = None
                    QwenImageInpaintPipeline = None

                if QwenImagePipeline is not None and isinstance(
                    self._model, QwenImagePipeline
                ):
                    # special process for Qwen-image
                    if ability == "image2image":
                        model = QwenImageImg2ImgPipeline.from_pipe(
                            self._model, torch_dtype=None
                        )
                    else:
                        assert ability == "inpainting"
                        model = QwenImageInpaintPipeline.from_pipe(
                            self._model, torch_dtype=None
                        )
                else:
                    model = model_type.from_pipe(self._model)
            self._load_to_device(model)

            self._ability_to_models[ability, controlnet_name] = model

        return model

    def _apply_lora(self):
        if self._lora_model is not None:
            logger.info(
                f"Loading the LoRA with load kwargs: {self._lora_load_kwargs}, fuse kwargs: {self._lora_fuse_kwargs}."
            )
            assert self._model is not None
            for lora_model in self._lora_model:
                self._model.load_lora_weights(
                    lora_model.local_path, **self._lora_load_kwargs
                )
            if len(self._lora_model) > 1:
                # Each load deactivates the adapters loaded before it, and
                # fuse_lora() skips inactive adapters.
                loaded = self._model.get_list_adapters().values()
                names = self._lora_fuse_kwargs.get("adapter_names") or sorted(
                    {name for adapters in loaded for name in adapters}
                )
                if names:
                    self._model.set_adapters(names)
            self._model.fuse_lora(**self._lora_fuse_kwargs)
            logger.info(f"Successfully loaded the LoRA for model {self._model_uid}.")

    def _get_layer_cls(self, layer: str):
        with open(os.path.join(self._model_path, "model_index.json")) as f:  # type: ignore
            model_index = json.load(f)
            layer_info = model_index[layer]
            module_name, class_name = layer_info
            module = importlib.import_module(module_name)
            return getattr(module, class_name)

    def load(self):
        if self._is_joyai_image_model():
            # JoyAI pipelines are image-edit-only and are not registered in
            # Diffusers' AutoPipelineForText2Image mapping.
            from diffusers import DiffusionPipeline as AutoPipelineModel
        elif self._is_glm_image_model():
            from diffusers import GlmImagePipeline as AutoPipelineModel
        elif self._is_qwen_image21_model():
            from diffusers import QwenImage21Pipeline as AutoPipelineModel
        elif "text2image" in self._abilities or "image2image" in self._abilities:
            from diffusers import AutoPipelineForText2Image as AutoPipelineModel
        elif "inpainting" in self._abilities:
            from diffusers import AutoPipelineForInpainting as AutoPipelineModel
        else:
            raise ValueError(f"Unknown ability: {self._abilities}")

        self._torch_dtype = torch_dtype = self._kwargs.get("torch_dtype")
        if sys.platform != "darwin" and torch_dtype is None:
            # The following params crashes on Mac M2
            self._torch_dtype = self._kwargs["torch_dtype"] = torch.float16
            self._kwargs["use_safetensors"] = any(
                glob(os.path.join(self._model_path, "*/*.safetensors"))
            )
        if isinstance(torch_dtype, str):
            self._torch_dtype = torch_dtype = self._kwargs["torch_dtype"] = getattr(
                torch, torch_dtype
            )

        controlnet = self._kwargs.get("controlnet")
        if controlnet is not None:
            if isinstance(controlnet, tuple):
                self._kwargs["controlnet"] = self._get_controlnet_model(*controlnet)
            else:
                self._kwargs["controlnet"] = [
                    self._get_controlnet_model(*cn) for cn in controlnet
                ]

        # quantizations
        # text_encoder
        quantize_text_encoder = self._kwargs.pop("quantize_text_encoder", None)
        self._quantize_text_encoder(quantize_text_encoder)
        # transformer
        if self._gguf_model_path:
            self._quantize_transformer_gguf()
        else:
            self._quantize_transformer()

        # Diffusers refuses CPU offloading for a pipeline with a device map, its
        # offload hooks place the components themselves.
        offloads_to_cpu = self._offloads_to_cpu()
        if (
            self._has_bnb_quantization
            and not self._kwargs.get("device_map")
            and not offloads_to_cpu
        ):
            # Ensure bnb-loaded modules are placed explicitly on one device to avoid CPU/GPU mixing
            self._kwargs["device_map"] = get_available_device()

        if (
            (device_count := gpu_count()) > 1
            and "device_map" not in self._kwargs
            and not offloads_to_cpu
            and not self._is_flux2_model()
        ):
            logger.debug(
                "Device count (%d) > 1, force to set device_map=balanced", device_count
            )
            self._kwargs["device_map"] = "balanced"

        logger.debug(
            "Loading model from %s, kwargs: %s", self._model_path, self._kwargs
        )
        try:
            self._model = AutoPipelineModel.from_pretrained(
                self._model_path,
                **self._kwargs,
            )
        except ValueError:
            model_name_lower = self._model_spec.model_name.lower()
            if "klein" in model_name_lower:
                from diffusers import Flux2KleinPipeline

                self._model = Flux2KleinPipeline.from_pretrained(
                    self._model_path, **self._kwargs
                )
            elif "flux.2" in model_name_lower:
                from diffusers import Flux2Pipeline

                self._model = Flux2Pipeline.from_pretrained(
                    self._model_path, **self._kwargs
                )
            elif "flux" in model_name_lower:
                from diffusers import FluxPipeline

                self._model = FluxPipeline.from_pretrained(
                    self._model_path, **self._kwargs
                )
            elif "kontext" in model_name_lower:
                # TODO: remove this branch when auto pipeline supports
                # flux.1-kontext-dev
                from diffusers import FluxKontextPipeline

                self._model = FluxKontextPipeline.from_pretrained(
                    self._model_path, **self._kwargs
                )
            elif "qwen" in model_name_lower or "firered" in model_name_lower:
                # TODO: remove this branch when auto pipeline supports
                # Qwen-Image and models based on its editing pipeline
                from diffusers import DiffusionPipeline

                self._model = DiffusionPipeline.from_pretrained(
                    self._model_path, **self._kwargs
                )
            elif "z-image" in model_name_lower or "zimage" in model_name_lower:
                # TODO: remove this branch when auto pipeline supports Z-Image
                from diffusers import DiffusionPipeline

                self._model = DiffusionPipeline.from_pretrained(
                    self._model_path, **self._kwargs
                )
            else:
                raise
        self._load_to_device(self._model)
        self._apply_lora()
        self._load_lightning()

        if self._kwargs.get("deepcache", False):
            with dependency_import_guard("DeepCache"):
                from DeepCache import DeepCacheSDHelper
            self._deepcache_helper = helper = DeepCacheSDHelper()
            helper.set_params(
                cache_interval=self._kwargs.get("deepcache_cache_interval", 3),
                cache_branch_id=self._kwargs.get("deepcache_cache_branch_id", 0),
            )
        self._init_image_batching()

    def _get_quantize_config(self, method: str, quantization: str, module: str):
        if method == "bnb":
            if (
                quantization in ("4-bit", "nf4")
                and self._kwargs.get("sequential_cpu_offload")
                and not self._kwargs.get("cpu_offload")
            ):
                # Bitsandbytes loses the quantization state of a 4-bit weight that
                # the hooks move away, so every request would fail.
                raise ValueError(
                    "sequential_cpu_offload does not work with 4-bit weights, "
                    "use cpu_offload or turn the 4-bit quantization off"
                )
            self._has_bnb_quantization = True
            with dependency_import_guard("bitsandbytes"):
                import bitsandbytes  # noqa: F401

            if module.startswith("diffusers."):
                from diffusers import BitsAndBytesConfig
            else:
                assert module.startswith("transformers.")
                from transformers import BitsAndBytesConfig

            if quantization == "4-bit":
                return BitsAndBytesConfig(load_in_4bit=True)
            elif quantization == "8-bit":
                return BitsAndBytesConfig(load_in_8bit=True)
            elif quantization == "nf4":
                return BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=self._torch_dtype,
                )
        elif method == "torchao":
            with dependency_import_guard("torchao"):
                import torchao  # noqa: F401

            if module.startswith("diffusers."):
                from diffusers import TorchAoConfig
            else:
                assert module.startswith("transformers.")
                from transformers import TorchAoConfig

            return TorchAoConfig(quantization)
        else:
            raise ValueError(f"Unknown quantization method for image model: {method}")

    def _quantize_text_encoder(self, quantize_text_encoder: Optional[str]):
        if self._gguf_model_path:
            # skip quantization when gguf applied to transformer
            return

        if not quantize_text_encoder:
            logger.debug("No text encoder quantization")
            return

        quantization_method = self._kwargs.pop("text_encoder_quantize_method", "bnb")
        quantization = self._kwargs.pop("text_encoder_quantization", "8-bit")

        logger.debug(
            "Quantize text encoder %s with method %s, quantization %s",
            quantize_text_encoder,
            quantization_method,
            quantization,
        )

        torch_dtype = self._torch_dtype
        for text_encoder_name in quantize_text_encoder.split(","):
            quantization_kwargs: Dict[str, Any] = {}
            if torch_dtype:
                quantization_kwargs["torch_dtype"] = torch_dtype
            text_encoder_cls = self._get_layer_cls(text_encoder_name)
            quantization_config = self._get_quantize_config(
                quantization_method, quantization, text_encoder_cls.__module__
            )
            text_encoder = text_encoder_cls.from_pretrained(
                self._model_path,
                subfolder=text_encoder_name,
                quantization_config=quantization_config,
                **quantization_kwargs,
            )
            self._kwargs[text_encoder_name] = text_encoder
        else:
            if (
                not self._kwargs.get("device_map")
                and not self._is_flux2_model()
                and not self._offloads_to_cpu()
            ):
                self._kwargs["device_map"] = "balanced"

    def _quantize_transformer(self):
        quantization = None
        nf4 = self._kwargs.pop("transformer_nf4", None)
        if nf4:
            warnings.warn(
                "`transformer_nf4` is deprecated, please use `transformer_quantization=nf4`",
                category=DeprecationWarning,
                stacklevel=2,
            )
            quantization = "nf4"
        method = self._kwargs.pop("transformer_quantize_method", "bnb")
        if not quantization:
            quantization = self._kwargs.pop("transformer_quantization", None)

        if not quantization:
            # skip if no quantization specified
            logger.debug("No transformer quantization")
            return

        logger.debug(
            "Quantize transformer with %s, quantization %s", method, quantization
        )

        torch_dtype = self._torch_dtype
        transformer_cls = self._get_layer_cls("transformer")
        quantization_config = self._get_quantize_config(
            method, quantization, transformer_cls.__module__
        )
        transformer_model = transformer_cls.from_pretrained(
            self._model_path,
            subfolder="transformer",
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
        )
        self._kwargs["transformer"] = transformer_model

    def _quantize_transformer_gguf(self):
        from diffusers import GGUFQuantizationConfig

        # GGUF transformer
        torch_dtype = self._torch_dtype
        logger.debug("Quantize transformer with gguf file %s", self._gguf_model_path)
        self._kwargs["transformer"] = self._get_layer_cls(
            "transformer"
        ).from_single_file(
            self._gguf_model_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch_dtype),
            torch_dtype=torch_dtype,
            config=os.path.join(self._model_path, "transformer"),
        )

    def _load_lightning(self) -> None:
        if (
            not self._lightning_model_path
            or self._model_spec is None
            or not self._model_spec.lightning_model_loaded
        ):
            return

        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler_config = {
            "base_image_seq_len": 256,
            "base_shift": math.log(3),  # The adapter was distilled with shift=3.
            "invert_sigmas": False,
            "max_image_seq_len": 8192,
            "max_shift": math.log(3),
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,
            "stochastic_sampling": False,
            "time_shift_type": "exponential",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }
        self._lightning_scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            scheduler_config
        )
        model = self._model
        if self._lora_model:
            layers = [
                layer
                for layer in model.transformer.modules()
                if hasattr(layer, "lora_A")
            ]
            if layers and all(
                set(layer.lora_A) <= set(layer.merged_adapters) for layer in layers
            ):
                # Keep fused launch weights while clearing the PEFT wrappers.
                # A merged wrapper would skip the unfused Lightning adapter.
                model.unload_lora_weights()
        logger.debug("Loading Lightning LoRA: %s", self._lightning_model_path)
        model.load_lora_weights(
            self._lightning_model_path, adapter_name=self._LIGHTNING_ADAPTER_NAME
        )
        self._lightning_layers = [
            layer
            for layer in model.transformer.modules()
            if self._LIGHTNING_ADAPTER_NAME in getattr(layer, "lora_A", {})
        ]
        if not self._lightning_layers:
            raise ValueError(
                "The Lightning adapter did not match the image transformer"
            )
        for layer in self._lightning_layers:
            if self._LIGHTNING_ADAPTER_NAME not in layer.active_adapters:
                layer.set_adapter(
                    [*layer.active_adapters, self._LIGHTNING_ADAPTER_NAME]
                )
        # Derived pipelines share PEFT layers, and a cancelled asyncio task
        # can leave its inference thread running. Guard the shared state there.
        self._lightning_lock = threading.RLock()

    @contextlib.contextmanager
    def _request_lightning(self, model, enabled: bool):
        if self._lightning_scheduler is None:
            yield
            return

        base_scheduler = model.scheduler
        changed_layers = []
        try:
            if enabled:
                model.scheduler = self._lightning_scheduler
            else:
                # Remove only the unfused Lightning adapter. Disabling all
                # PEFT adapters can unmerge a user-supplied launch-time LoRA.
                name = self._LIGHTNING_ADAPTER_NAME
                for layer in self._lightning_layers:
                    active = list(layer.active_adapters)
                    if name in active:
                        changed_layers.append((layer, active))
                        layer.set_adapter(
                            [adapter for adapter in active if adapter != name]
                        )
            yield
        finally:
            for layer, active in changed_layers:
                layer.set_adapter(active)
            model.scheduler = base_scheduler

    def _load_to_device(self, model):
        if self._has_bnb_quantization and not self._offloads_to_cpu():
            # Bitsandbytes modules do not support manual .to(); they are already on target device
            logger.debug("Skip manual device move for bitsandbytes-quantized model")
            return
        if self._kwargs.get("cpu_offload", False):
            logger.debug("CPU offloading model")
            model.enable_model_cpu_offload()
        elif self._kwargs.get("sequential_cpu_offload", False):
            logger.debug("CPU sequential offloading model")
            model.enable_sequential_cpu_offload()
        elif not self._kwargs.get("device_map"):
            logger.debug("Loading model to available device")
            model = (
                model.to(self._device)
                if self._device
                else move_model_to_available_device(model)
            )
        if self._kwargs.get("attention_slicing", False):
            model.enable_attention_slicing()
        if self._kwargs.get("vae_tiling", False):
            try:
                model.enable_vae_tiling()
            except AttributeError:
                model.vae.enable_tiling()
        if self._kwargs.get("vae_slicing", False):
            try:
                model.enable_vae_slicing()
            except AttributeError:
                model.vae.enable_slicing()

    @staticmethod
    def _normalize_scheduler_name(scheduler: Optional[str]) -> str:
        """Normalize a request scheduler name exactly like the serial path."""
        return (scheduler or "automatic").lower()

    @staticmethod
    def _get_scheduler(model: Any, sampler_name: str, scheduler="automatic"):
        if not sampler_name or sampler_name == "default":
            return

        assert model is not None

        import diffusers

        kwargs: Dict[str, Union[str, bool]] = {}
        if (
            sampler_name.startswith("DPM++")
            and "final_sigmas_type" not in model.scheduler.config
        ):
            # `final_sigmas_type` will be set as `zero` by default which will cause error
            kwargs["final_sigmas_type"] = "sigma_min"

        # refer to https://huggingface.co/docs/diffusers/main/api/schedulers/overview#noise-schedules-and-schedule-types
        if scheduler == "karras":
            kwargs["use_karras_sigmas"] = True
        elif scheduler in ["sgm_uniform", "simple"]:
            kwargs["timestep_spacing"] = "trailing"
        elif scheduler == "exponential":
            kwargs["timestep_spacing"] = "linspace"
            kwargs["use_exponential_sigmas"] = True
        elif scheduler == "beta":
            kwargs["timestep_spacing"] = "linspace"
            kwargs["use_beta_sigmas"] = True
        elif scheduler != "automatic":
            raise NotImplementedError(f"Unknown scheduler: {scheduler}")

        # see https://github.com/huggingface/diffusers/issues/4167
        # to get A1111 <> Diffusers Scheduler mapping
        if sampler_name == "DPM++ 2M":
            return diffusers.DPMSolverMultistepScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM++ 2M Karras":
            kwargs["use_karras_sigmas"] = True
            return diffusers.DPMSolverMultistepScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM++ 2M SDE":
            kwargs["algorithm_type"] = "sde-dpmsolver++"
            return diffusers.DPMSolverMultistepScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM++ 2M SDE Karras":
            kwargs["algorithm_type"] = "sde-dpmsolver++"
            kwargs["use_karras_sigmas"] = True
            return diffusers.DPMSolverMultistepScheduler.from_config(
                model.scheduler.config,
                **kwargs,
            )
        elif sampler_name == "DPM++ SDE":
            return diffusers.DPMSolverSinglestepScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM++ SDE Karras":
            kwargs["use_karras_sigmas"] = True
            return diffusers.DPMSolverSinglestepScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM2":
            return diffusers.KDPM2DiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM2 Karras":
            kwargs["use_karras_sigmas"] = True
            return diffusers.KDPM2DiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM2 a":
            return diffusers.KDPM2AncestralDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "DPM2 a Karras":
            kwargs["use_karras_sigmas"] = True
            return diffusers.KDPM2AncestralDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "Euler":
            return diffusers.EulerDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "Euler a":
            return diffusers.EulerAncestralDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "Heun":
            return diffusers.HeunDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "LMS":
            return diffusers.LMSDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        elif sampler_name == "LMS Karras":
            kwargs["use_karras_sigmas"] = True
            return diffusers.LMSDiscreteScheduler.from_config(
                model.scheduler.config, **kwargs
            )
        else:
            raise ValueError(f"Unknown sampler: {sampler_name}")

    def _need_set_scheduler(self, scheduler: Any) -> bool:
        """Determine whether it is necessary to set up a scheduler"""
        if self._model_spec is None:
            return False
        if scheduler is None:
            return False
        if "FLUX" in self._model_spec.model_name:
            logger.warning("FLUX model, skipping scheduler setup")
            return False
        return True

    @contextlib.contextmanager
    def _reset_when_done(
        self, model: Any, sampler_name: str, scheduler: str = "automatic"
    ):
        scheduler = DiffusionModel._get_scheduler(model, sampler_name, scheduler)
        if self._need_set_scheduler(scheduler):
            logger.debug("Use scheduler %s", scheduler)
            default_scheduler = model.scheduler
            model.scheduler = scheduler
            try:
                yield
            finally:
                model.scheduler = default_scheduler
        else:
            yield

    @staticmethod
    @contextlib.contextmanager
    def _release_after():
        from ....device_utils import empty_cache

        try:
            yield
        finally:
            gc.collect()
            empty_cache()

    @contextlib.contextmanager
    def _wrap_deepcache(self, model: Any):
        if self._deepcache_helper:
            self._deepcache_helper.pipe = model
            self._deepcache_helper.enable()
        try:
            yield
        finally:
            if self._deepcache_helper:
                self._deepcache_helper.disable()
                self._deepcache_helper.pipe = None

    @staticmethod
    def _process_progressor(
        kwargs: dict,
        *,
        progressor: Optional["Progressor"] = None,
        pipeline_call_index: int = 0,
        pipeline_call_count: int = 1,
        model=None,
    ):
        import diffusers

        cancel_event = kwargs.pop("_cancel_event", None)
        if progressor is None:
            progressor = kwargs.pop("progressor", None)

        def report_status_callback(
            pipe: diffusers.DiffusionPipeline,
            step: int,
            timestep: int,
            callback_kwargs: dict,
        ):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Image generation cancelled")
            num_steps = getattr(
                pipe, "num_timesteps", kwargs.get("num_inference_steps", 20)
            )
            local_progress = (step + 1) / num_steps
            if progressor is not None:
                progressor.set_progress(
                    (pipeline_call_index + local_progress) / pipeline_call_count
                )

            return callback_kwargs

        if cancel_event is not None or (progressor and progressor.request_id):
            if (
                model is not None
                and not model_accept_param("callback_on_step_end", model)
                and model_accept_param("callback", model)
            ):
                kwargs["callback"] = (
                    lambda step, timestep, latents: report_status_callback(
                        model, step, timestep, {}
                    )
                )
                kwargs["callback_steps"] = 1
            else:
                kwargs["callback_on_step_end"] = report_status_callback

    def _call_model(
        self,
        response_format: str,
        model=None,
        _num_pipeline_calls: int = 1,
        **kwargs,
    ):
        # Serial (or fallback) execution must not overlap an active batched
        # session that mutates the same pipeline components.
        with self._engine_execution_guard():
            return self._call_model_locked(
                response_format,
                model=model,
                _num_pipeline_calls=_num_pipeline_calls,
                **kwargs,
            )

    def _call_model_locked(
        self,
        response_format: str,
        model=None,
        _num_pipeline_calls: int = 1,
        **kwargs,
    ):
        model = model if model is not None else self._model
        use_lightning = resolve_request_lightning(
            kwargs.pop("use_lightning", None), self._lightning_scheduler is not None
        )
        if use_lightning and not kwargs.get("num_inference_steps"):
            if self._lightning_steps is None:
                raise InvalidModelRequestError(
                    "Specify num_inference_steps for this Lightning checkpoint"
                )
            kwargs["num_inference_steps"] = self._lightning_steps
        is_padded = kwargs.pop("is_padded", None)
        origin_size = kwargs.pop("origin_size", None)
        seed = kwargs.pop("seed", None)
        return_images = kwargs.pop("_return_images", None)
        seed_count = (
            _num_pipeline_calls
            if _num_pipeline_calls > 1
            else int(kwargs.get("num_images_per_prompt", 1))
        )
        seeds = resolve_image_seed_list(seed, seed_count)
        if seeds is not None:
            kwargs["generator"] = [
                torch.Generator(  # type: ignore
                    device=get_available_device()
                ).manual_seed(value)
                for value in seeds
            ]
        elif seed is not None and seed != -1:
            kwargs["generator"] = generator = torch.Generator(device=get_available_device())  # type: ignore
            kwargs["generator"] = generator.manual_seed(seed)
        gen_prompt_embeds = kwargs.pop("gen_prompt_embeds", None)
        scheduler = self._normalize_scheduler_name(kwargs.pop("scheduler", None))
        sampler_name = kwargs.pop("sampler_name", None)
        progressor = kwargs.pop("progressor", None)
        if self._is_ideogram4_model() and kwargs.get("guidance_scale") is not None:
            # Ideogram4 defaults to a per-step guidance schedule. Its pipeline
            # rejects passing that default together with a constant scale.
            kwargs.setdefault("guidance_schedule", None)
        assert callable(model)
        with (
            self._lightning_lock or contextlib.nullcontext(),
            self._request_lightning(model, use_lightning),
            self._reset_when_done(model, sampler_name, scheduler),
            self._release_after(),
            self._wrap_deepcache(model),
            self._request_loras(
                model,
                kwargs.pop("loras", None),
                self._LIGHTNING_ADAPTER_NAME if use_lightning else None,
            ),
            self._restore_reference_hooks(model),
        ):
            if gen_prompt_embeds is not None:
                assert self._model_spec is not None
                gen_prompt_embeds(kwargs, self._model_spec.model_base, model)
            logger.debug("stable diffusion args: %s, model: %s", kwargs, model)
            # Some pipelines (e.g., Z-Image img2img) can't handle guidance_scale=None.
            if kwargs.get("guidance_scale", "unset") is None:
                kwargs.pop("guidance_scale", None)
            if _num_pipeline_calls == 1:
                self._process_progressor(kwargs, progressor=progressor, model=model)
                self._filter_kwargs(model, kwargs)
                images = model(**kwargs).images
            else:
                self._filter_kwargs(model, kwargs)
                images = []
                generators = kwargs.get("generator")
                for call_index in range(_num_pipeline_calls):
                    per_call_kwargs = kwargs.copy()
                    if isinstance(generators, list):
                        per_call_kwargs["generator"] = generators[call_index]
                    self._process_progressor(
                        per_call_kwargs,
                        progressor=progressor,
                        pipeline_call_index=call_index,
                        pipeline_call_count=_num_pipeline_calls,
                        model=model,
                    )
                    self._filter_kwargs(model, per_call_kwargs)
                    images.extend(model(**per_call_kwargs).images)

        if len(images) and isinstance(images[0], (list, tuple)):
            images = list(itertools.chain.from_iterable(images))

        # revert padding if padded
        if is_padded and origin_size:
            new_images = []
            x, y = origin_size
            for img in images:
                new_images.append(img.crop((0, 0, x, y)))
            images = new_images

        if return_images:
            return images

        return handle_image_result(response_format, images)

    @classmethod
    def _filter_kwargs(cls, model, kwargs: dict):
        for arg in ["negative_prompt", "num_inference_steps"]:
            if not kwargs.get(arg):
                kwargs.pop(arg, None)

        for key in list(kwargs):
            allow_key = model_accept_param(key, model)
            if not allow_key:
                logger.warning(f"{type(model)} cannot accept `{key}`, will ignore it")
                kwargs.pop(key)

    async def text_to_image(
        self,
        prompt: str,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        **kwargs,
    ):
        self._check_n(n)
        self._check_scalar_seed(kwargs.get("seed"))
        width, height = parse_image_size(size)
        generate_kwargs = self._model_spec.default_generate_config.copy()  # type: ignore
        generate_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
        generate_kwargs["width"], generate_kwargs["height"] = width, height

        controlnet = generate_kwargs.pop("controlnet", None)
        loras = generate_kwargs.pop("loras", None)
        generate_kwargs["loras"] = loras
        if controlnet or loras is not None:
            generate_kwargs["model"] = await asyncio.to_thread(
                self._get_model,
                "text2image",
                *self._get_controlnet_param(controlnet),
                loras=loras,
            )
        if (latents := self._get_latents(generate_kwargs)) is not None:
            generate_kwargs["latents"] = latents
        if self._batching_scheduler is not None:
            reason = request_ineligibility_reason(
                self, generate_kwargs, n, prompt=prompt
            )
            if reason is None:
                try:
                    return await self._batch_text_to_image(
                        prompt,
                        n,
                        size,
                        response_format,
                        generate_kwargs,
                        kwargs.get("progressor"),
                    )
                except BatchingUnavailableError:
                    logger.debug(
                        "Image batching scheduler unavailable, falling back to serial"
                    )
            else:
                logger.debug(
                    "Image request uses the serial path (%s): %s", reason, prompt
                )
        return await asyncio.to_thread(
            self._call_model,
            prompt=prompt,  # type: ignore
            num_images_per_prompt=n,  # type: ignore
            response_format=response_format,
            **generate_kwargs,
        )

    async def _batch_text_to_image(
        self,
        prompt: str,
        n: int,
        size: str,
        response_format: str,
        generate_kwargs: Dict[str, Any],
        progressor: Any = None,
    ) -> Any:
        scheduler = self._batching_scheduler
        if scheduler is None or not scheduler.started:
            raise BatchingUnavailableError("image batching scheduler is not running")
        return await scheduler.submit(
            prompt=prompt,
            n=n,
            size=size,
            response_format=response_format,
            generate_kwargs=generate_kwargs,
            progressor=progressor,
        )

    async def abort_request(self, request_id: str) -> str:
        """Abort a running request."""
        from ....model.scheduler.core import AbortRequestMessage

        if self._batching_scheduler is not None:
            result = self._batching_scheduler.cancel(request_id)
            if result == AbortRequestMessage.DONE.name:
                return result

        # Check if we have a cancel callback for this request
        if hasattr(self, "_cancel_callbacks") and request_id in self._cancel_callbacks:
            cancel_callback = self._cancel_callbacks.pop(request_id)
            cancel_callback()
            return AbortRequestMessage.DONE.name

        return AbortRequestMessage.NO_OP.name

    def _init_image_batching(self) -> None:
        """Start the continuous batching runtime after the pipeline is loaded."""
        if not self._batching_config.enabled:
            return
        self._shutdown_image_batching()
        reason = detect_pipeline_capability(self)
        if reason is not None:
            self._batching_disabled_reason = reason
            self.allow_batch = False
            logger.warning(
                "Image continuous batching disabled for model %s: %s",
                self._model_uid,
                reason,
            )
            return
        from ..batching.backend import DiffusersBatchBackend
        from ..batching.scheduler import DiffusionBatchScheduler

        backend = None
        scheduler = None
        try:
            backend = DiffusersBatchBackend(self, self._batching_config)
            scheduler = DiffusionBatchScheduler(
                self._batching_config,
                backend,
                execution_gate=self._execution_gate,
                serial_waiting_provider=lambda: self._serial_waiters,
            )
            scheduler.start()
        except Exception:  # noqa: BLE001 - batching must never break loading
            logger.exception(
                "Failed to start image continuous batching for model %s",
                self._model_uid,
            )
            self._batching_disabled_reason = "failed to start batching runtime"
            self.allow_batch = False
            if scheduler is not None:
                # A partially started scheduler can own coordinator threads and
                # the backend; shut it down through the normal path.
                try:
                    scheduler.shutdown()
                except Exception:  # noqa: BLE001
                    logger.debug(
                        "Failed to clean up image batching scheduler",
                        exc_info=True,
                    )
            elif backend is not None:
                try:
                    backend.close()
                except Exception:  # noqa: BLE001
                    logger.debug(
                        "Failed to clean up image batching backend", exc_info=True
                    )
            return
        self._batching_scheduler = scheduler
        self._batching_disabled_reason = None
        logger.info(
            "%s (model %s)",
            self._batching_config.describe(),
            self._model_uid,
        )

    def _shutdown_image_batching(self) -> None:
        scheduler = self._batching_scheduler
        self._batching_scheduler = None
        if scheduler is not None:
            try:
                scheduler.shutdown()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.exception("Failed to stop image batching scheduler")
            else:
                logger.info(
                    "Image continuous batching stats for model %s: %s",
                    self._model_uid,
                    scheduler.describe_stats(),
                )

    def validate_serialized_replica_admission(self) -> None:
        if self._batching_config.enabled:
            # Replica autoscaling admits one request per replica at a time, so
            # batching can never fill a batch.  Keep the launch working and
            # transparently fall back to the serial path instead of rejecting.
            self._batching_config = dataclasses.replace(
                self._batching_config, enabled=False
            )
            self.allow_batch = False
            logger.warning(
                "Image continuous batching disabled for model %s: replica "
                "autoscaling serializes request admission",
                self._model_uid,
            )

    def stop(self) -> None:
        self._shutdown_image_batching()

    @staticmethod
    def pad_to_multiple(image, multiple=8):
        x, y = image.size
        padding_x = (multiple - x % multiple) % multiple
        padding_y = (multiple - y % multiple) % multiple
        padding = (0, 0, padding_x, padding_y)
        return ImageOps.expand(image, padding)

    @staticmethod
    def _resize(image: Any, size: Tuple[int, int]):
        if isinstance(image, list):
            return [DiffusionModel._resize(img, size) for img in image]
        if isinstance(image, PIL.Image.Image):
            return image.resize(size, LANCZOS)
        # Hires Fix passes the latents of its first pass, already upscaled.
        return image

    @staticmethod
    def _model_expects_four_channel_input(model: Any) -> bool:
        vae = getattr(model, "vae", None)
        input_channels = getattr(getattr(vae, "config", None), "input_channels", None)
        return input_channels == 4

    @staticmethod
    def _ensure_four_channel_image(image: Any, model: Any):
        image_processor = getattr(model, "image_processor", None)
        if (
            image_processor is not None
            and getattr(image_processor, "config", None) is not None
        ):
            image_processor.config.do_convert_rgb = False

        if isinstance(image, list):
            if not image:
                return image
            if isinstance(image[0], PIL.Image.Image):
                return [
                    img.convert("RGBA") if img.mode != "RGBA" else img for img in image
                ]
            return image
        if isinstance(image, PIL.Image.Image):
            return image.convert("RGBA") if image.mode != "RGBA" else image
        return image

    @staticmethod
    def _ensure_three_channel_image(image: Any):
        if isinstance(image, list):
            if not image:
                return image
            if isinstance(image[0], PIL.Image.Image):
                return [
                    img.convert("RGB") if img.mode != "RGB" else img for img in image
                ]
            return image
        if isinstance(image, PIL.Image.Image):
            return image.convert("RGB") if image.mode != "RGB" else image
        return image

    def image_to_image(
        self,
        image: Union[PIL.Image.Image, List[PIL.Image.Image]],
        prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs,
    ):
        self._check_n(n)
        self._check_scalar_seed(kwargs.get("seed"))
        generate_kwargs = (
            self._model_spec.default_generate_config or {}  # type: ignore
        ).copy()
        generate_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
        kwargs = generate_kwargs

        if self._kwargs.get("controlnet") or self._model_spec.model_ability == [  # type: ignore
            "image2image"
        ]:
            model = self._model
        else:
            ability = "image2image"
            if ability not in self._abilities:
                raise RuntimeError(f"{self._model_uid} does not support image2image")
            model = self._get_model(
                ability,
                *self._get_controlnet_param(kwargs.pop("controlnet", None)),
                loras=kwargs.get("loras"),
            )

        # Multi-reference pipelines consume all uploaded images through one
        # pipeline argument. The OpenAI-compatible endpoint exposes the first
        # upload as ``image`` and the rest as ``reference_images``.
        is_joyai_image_edit_plus = self._is_joyai_image_edit_plus_model()
        if kwargs.get("reference_images") and (
            type(model).__name__ == "QwenImageEditPlusPipeline"
            or self._is_qwen_image21_model()
            or self._is_glm_image_model()
            or is_joyai_image_edit_plus
        ):
            reference_images = kwargs.pop("reference_images")
            primary_images = image if isinstance(image, list) else [image]
            reference_images = (
                reference_images
                if isinstance(reference_images, list)
                else [reference_images]
            )
            image = primary_images + reference_images

        # JoyImageEditPlusPipeline always expects a list, including one image.
        if is_joyai_image_edit_plus and not isinstance(image, list):
            image = [image]

        # GlmImagePipeline expects a list even for one conditioning image.
        if self._is_glm_image_model() and not isinstance(image, list):
            image = [image]

        if padding_image_to_multiple := kwargs.pop("padding_image_to_multiple", None):
            # Model like SD3 image to image requires image's height and width is times of 16
            # padding the image if specified
            if isinstance(image, list):
                origin_x, origin_y = image[0].size
            else:
                origin_x, origin_y = image.size
            kwargs["origin_size"] = (origin_x, origin_y)
            kwargs["is_padded"] = True
            multiple = int(padding_image_to_multiple)
            if isinstance(image, list):
                image = [self.pad_to_multiple(img, multiple=multiple) for img in image]
            else:
                image = self.pad_to_multiple(image, multiple=multiple)

        if size:
            width, height = parse_image_size(size)
            if padding_image_to_multiple:
                if isinstance(image, list):
                    width, height = image[0].size
                else:
                    width, height = image.size
            kwargs["width"] = width
            kwargs["height"] = height
        else:
            # SD3 image2image cannot accept width and height
            allow_width_height = model_accept_param(["width", "height"], model)
            if (
                allow_width_height
                and not is_joyai_image_edit_plus
                and not self._is_qwen_image21_model()
            ):
                if isinstance(image, list):
                    kwargs["width"], kwargs["height"] = image[0].size
                else:
                    kwargs["width"], kwargs["height"] = image.size

        # Qwen-Image-2.1 handles RGB/RGBA references itself; retain their alpha.
        if not self._is_qwen_image21_model():
            if self._model_expects_four_channel_input(model):
                image = self._ensure_four_channel_image(image, model)
            else:
                image = self._ensure_three_channel_image(image)

        if size and "strength" in inspect.signature(model.__call__).parameters:
            # This pipeline starts from the image. Those of SD 1.5, SDXL and
            # Kolors ignore the width and height and return the image's size,
            # and that of Z-Image fails if the sizes differ.
            image = self._resize(image, (kwargs["width"], kwargs["height"]))

        if is_joyai_image_edit_plus:
            kwargs["images"] = image
            image = None

        # JoyAI Image Edit Plus produces one image per pipeline invocation.
        with (
            self._lightning_lock or contextlib.nullcontext(),
            self._patch_prepare_latents(model, kwargs),
        ):
            return self._call_model(
                image=image,
                prompt=prompt,
                num_images_per_prompt=1 if is_joyai_image_edit_plus else n,
                response_format=response_format,
                model=model,
                _num_pipeline_calls=n if is_joyai_image_edit_plus else 1,
                **kwargs,
            )

    def inpainting(
        self,
        image: PIL.Image,
        mask_image: PIL.Image,
        prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        **kwargs,
    ):
        ability = "inpainting"
        if ability not in self._abilities:
            raise RuntimeError(f"{self._model_uid} does not support inpainting")
        self._check_n(n)
        self._check_scalar_seed(kwargs.get("seed"))

        generate_kwargs = (
            self._model_spec.default_generate_config or {}  # type: ignore
        ).copy()
        generate_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
        kwargs = generate_kwargs

        if (
            "text2image" in self._abilities or "image2image" in self._abilities
        ) and self._model is not None:
            model = self._get_model(
                ability,
                *self._get_controlnet_param(kwargs.pop("controlnet", None)),
                loras=kwargs.get("loras"),
            )
        else:
            model = self._model

        if mask_blur := kwargs.pop("mask_blur", None):
            logger.debug("Process mask image with mask_blur: %s", mask_blur)
            mask_image = model.mask_processor.blur(mask_image, blur_factor=mask_blur)  # type: ignore

        if "width" not in kwargs:
            if size:
                kwargs["width"], kwargs["height"] = parse_image_size(size)
            else:
                # /v1/images/edits sends an empty size to keep the input's size.
                kwargs["width"], kwargs["height"] = image.size
            if (kwargs["width"], kwargs["height"]) == image.size:
                # An upload can have any size, but pipelines with a UNet need
                # multiples of 8, and the others multiples of 16.
                multiple = 8 if getattr(model, "unet", None) is not None else 16
                if any(side % multiple for side in image.size):
                    kwargs.setdefault("padding_image_to_multiple", multiple)

        # Match the VAE's input channels, e.g. an RGBA or grayscale PNG
        # upload must become RGB for a 3-channel VAE.
        if self._model_expects_four_channel_input(model):
            image = self._ensure_four_channel_image(image, model)
        else:
            image = self._ensure_three_channel_image(image)

        if padding_image_to_multiple := kwargs.pop("padding_image_to_multiple", None):
            # Model like SD3 inpainting requires image's height and width is times of 16
            # padding the image if specified
            origin_x, origin_y = image.size
            kwargs["origin_size"] = (origin_x, origin_y)
            kwargs["is_padded"] = True
            image = self.pad_to_multiple(image, multiple=int(padding_image_to_multiple))
            if mask_image.size != (origin_x, origin_y):
                mask_image = mask_image.resize((origin_x, origin_y))
            mask_image = self.pad_to_multiple(
                mask_image, multiple=int(padding_image_to_multiple)
            )
            # calculate actual image size after padding
            kwargs["width"], kwargs["height"] = image.size

        with (
            self._lightning_lock or contextlib.nullcontext(),
            self._patch_prepare_latents(model, kwargs),
        ):
            return self._call_model(
                image=image,
                mask_image=mask_image,
                prompt=prompt,
                num_images_per_prompt=n,
                response_format=response_format,
                model=model,
                **kwargs,
            )

    def _get_latents(self, kwargs: dict) -> Optional[torch.Tensor]:
        if "seed" not in kwargs or "subseed" not in kwargs:
            return None

        seed = kwargs.pop("seed")
        subseed = kwargs.pop("subseed")
        assert isinstance(seed, list) and isinstance(subseed, list)
        subseed_strength = kwargs.pop("subseed_strength", 0.0)
        seed_resize_from_h = kwargs.pop("seed_resize_from_h", 0)
        seed_resize_from_w = kwargs.pop("seed_resize_from_w", 0)
        latent_channels = (self._model_spec.default_model_config or {}).get(  # type: ignore
            "latent_channels", LATENT_CHANNELS
        )
        shape = (
            latent_channels,
            kwargs["height"]
            // getattr(self._model, "vae_scale_factor", DOWNSAMPLE_FACTOR),
            kwargs["width"]
            // getattr(self._model, "vae_scale_factor", DOWNSAMPLE_FACTOR),
        )
        rng = ImageRNG(
            shape,
            seed,
            subseeds=subseed,
            subseed_strength=subseed_strength,
            seed_resize_from_h=seed_resize_from_h,
            seed_resize_from_w=seed_resize_from_w,
            override_settings=kwargs.get("override_settings", {}),
            dtype=self._torch_dtype,
            device=self._device,
        )
        return rng.next()

    @staticmethod
    def _get_controlnet_param(
        controlnet: Optional[Union[List[Tuple[str, str]], Tuple[str, str]]],
    ) -> Tuple[
        Optional[Union[Tuple[str, ...], str]], Optional[Union[Tuple[str, ...], str]]
    ]:
        # controlnet is a tuple or a list of tuple, tuple is (name, path)
        if isinstance(controlnet, list):
            controlnet_names, controlnet_paths = [], []
            for cn in controlnet:
                controlnet_names.append(cn[0])
                controlnet_paths.append(cn[1])
            controlnet_name, controlnet_path = tuple(controlnet_names), tuple(
                controlnet_paths
            )
        elif controlnet is not None:
            controlnet_name, controlnet_path = controlnet  # type: ignore
        else:
            controlnet_name, controlnet_path = None, None
        return controlnet_name, controlnet_path

    @contextlib.contextmanager
    def _patch_prepare_latents(self, model, kwargs):
        if "seed" not in kwargs or "subseed" not in kwargs:
            yield
        else:
            assert kwargs.get("width")
            raw_prepare_latents = model.prepare_latents
            try:
                noise = self._get_latents(kwargs)
                new_prepare_latents = prepare_latents_with_noise(
                    raw_prepare_latents, noise
                )
                model.prepare_latents = types.MethodType(new_prepare_latents, model)
                yield
            finally:
                model.prepare_latents = raw_prepare_latents

    @staticmethod
    @contextlib.contextmanager
    def _request_loras(model, loras, lightning_adapter: Optional[str] = None):
        if not loras:
            yield
            return
        active = model.get_active_adapters()
        names = []
        try:
            for index, lora in enumerate(loras):
                name = f"xinference_sdapi_{index}"
                model.load_lora_weights(lora.local_path, adapter_name=name)
                names.append(name)
            model.enable_lora()
            weights = [lora.lora_scale for lora in loras]
            if lightning_adapter is None:
                model.set_adapters(names, weights)
            else:
                model.set_adapters([lightning_adapter, *names], [1.0, *weights])
            yield
        finally:
            if names:
                model.delete_adapters(names)
            if active:
                model.set_adapters(active)

    @staticmethod
    @contextlib.contextmanager
    def _restore_reference_hooks(model):
        if type(model).__name__ != "StableDiffusionReferencePipeline":
            yield
            return
        missing = object()
        keys = (
            "forward",
            "bank",
            "mean_bank",
            "var_bank",
            "attn_weight",
            "gn_weight",
            "_original_inner_forward",
            "original_forward",
        )
        snapshots = [
            (module, {key: module.__dict__.get(key, missing) for key in keys})
            for module in model.unet.modules()
        ]
        try:
            yield
        finally:
            for module, attributes in snapshots:
                for key, value in attributes.items():
                    if value is missing:
                        module.__dict__.pop(key, None)
                    else:
                        setattr(module, key, value)
