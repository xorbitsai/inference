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

import base64
import gc
import importlib
import inspect
import json
import logging
import math
import operator
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial, reduce
from types import MethodType
from typing import TYPE_CHECKING, Any, ContextManager, List, Optional, Union

import numpy as np
import PIL.Image

from ...constants import XINFERENCE_VIDEO_DIR
from ...core.exceptions import InvalidModelRequestError
from ...device_utils import (
    get_available_device,
    gpu_count,
    move_model_to_available_device,
)
from ...types import Video, VideoList
from ..lightning import resolve_request_lightning
from ..peft_utils import skip_peft_gptqmodel_probes
from ..utils import resolve_media_seed

if TYPE_CHECKING:
    from ...core.progress_tracker import Progressor
    from .core import VideoModelFamilyV2


logger = logging.getLogger(__name__)


def _resolve_minimax_h3_lightning_config(
    model_spec: "VideoModelFamilyV2",
    lightning_version: Optional[str],
    lightning_model_path: Optional[str],
) -> Optional[dict]:
    if lightning_model_path is None:
        if lightning_version is not None:
            raise ValueError(
                f"Lightning version {lightning_version!r} was specified, "
                "but no lightning model path was provided."
            )
        return None

    version_configs = model_spec.lightning_version_configs or {}
    version = lightning_version
    if version is None:
        filename = os.path.basename(lightning_model_path)
        template = model_spec.lightning_model_file_name_template
        if template:
            matches = [
                candidate
                for candidate in version_configs
                if template.format(lightning_version=candidate) == filename
            ]
            if len(matches) == 1:
                version = matches[0]

    if version not in version_configs:
        raise ValueError(
            "Cannot determine the MiniMax-H3 lightning configuration for "
            f"{lightning_model_path!r}. Specify lightning_version from "
            f"{list(version_configs)}."
        )

    config = version_configs[version].copy()
    config["version"] = version
    required = ("num_inference_steps", "video_shift", "audio_shift", "lora_alpha")
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(
            f"MiniMax-H3 lightning version {version!r} is missing config: {missing}"
        )
    if config["num_inference_steps"] < 1:
        raise ValueError("MiniMax-H3 lightning num_inference_steps must be positive")
    if config["video_shift"] <= 0 or config["audio_shift"] <= 0:
        raise ValueError("MiniMax-H3 lightning scheduler shifts must be positive")
    if config["lora_alpha"] < 1:
        raise ValueError("MiniMax-H3 lightning lora_alpha must be positive")
    return config


def _minimax_h3_memory_efficient_lora_forward(self, x, *args, **kwargs):
    """Evaluate a TorchAO LoRA branch directly into the base-layer result."""
    import torch

    self._check_forward_args(x, *args, **kwargs)
    if kwargs or self.disable_adapters or self.merged:
        return type(self).forward(self, x, *args, **kwargs)

    active_adapters = [
        adapter for adapter in self.active_adapters if adapter in self.lora_A
    ]
    if any(
        adapter in self.lora_variant or self.lora_B[adapter].bias is not None
        for adapter in active_adapters
    ):
        return type(self).forward(self, x, *args, **kwargs)

    result = self.base_layer(x, *args)
    if not result.is_contiguous():
        raise RuntimeError(
            "MiniMax-H3 requires contiguous TorchAO linear outputs for its "
            "memory-efficient lightning adapter"
        )

    for active_adapter in active_adapters:
        lora_a = self.lora_A[active_adapter]
        lora_b = self.lora_B[active_adapter]
        dropout = self.lora_dropout[active_adapter]
        lora_input = self._cast_input_dtype(x, lora_a.weight.dtype)
        low_rank_states = lora_a(dropout(lora_input))
        if low_rank_states.dtype != result.dtype:
            low_rank_states = low_rank_states.to(result.dtype)
        lora_b_weight = lora_b.weight
        if lora_b_weight.dtype != result.dtype:
            lora_b_weight = lora_b_weight.to(result.dtype)
        torch.addmm(
            result.view(-1, result.shape[-1]),
            low_rank_states.view(-1, low_rank_states.shape[-1]),
            lora_b_weight.T,
            beta=1.0,
            alpha=self.scaling[active_adapter],
            out=result.view(-1, result.shape[-1]),
        )

    return result


def export_to_video_imageio(
    video_frames: Union[List[np.ndarray], List["PIL.Image.Image"]],
    output_video_path: str,
    fps: int = 8,
) -> str:
    """
    Export the video frames to a video file using imageio lib to Avoid "green screen" issue (for example CogVideoX)
    """
    import imageio

    if isinstance(video_frames[0], PIL.Image.Image):
        video_frames = [np.array(frame) for frame in video_frames]
    with imageio.get_writer(output_video_path, fps=fps) as writer:
        for frame in video_frames:
            writer.append_data(frame)
    return output_video_path


class DiffusersVideoModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "VideoModelFamilyV2",
        gguf_model_path: Optional[str] = None,
        lightning_version: Optional[str] = None,
        lightning_model_path: Optional[str] = None,
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        self._abilities = model_spec.model_ability or []  # type: ignore
        self._model = None
        self._image_to_video_pipeline = None
        self._cpu_offload = False
        self._kwargs = kwargs
        self._gguf_model_path = gguf_model_path
        self._lightning_version = lightning_version
        self._lightning_model_path = lightning_model_path
        self._minimax_h3_lightning_steps: Optional[int] = None
        self._minimax_h3_base_shifts: Optional[tuple[float, float]] = None
        self._minimax_h3_lightning_lock: Optional[ContextManager[Any]] = None
        if lightning_model_path and self._is_minimax_h3(model_spec):
            # The worker describes this instance using its pre-load copy.
            # Keep checkpoint validation in the model actor's load path.
            with suppress(ValueError):
                config = self._resolve_minimax_h3_lightning_config()
                if config is not None:
                    self.model_family = self._model_spec = model_spec.copy(
                        update={
                            "lightning_inference_steps": config["num_inference_steps"]
                        }
                    )

    @property
    def model_spec(self):
        return self._model_spec

    @property
    def model_ability(self):
        return self._abilities

    def _get_layer_cls(self, layer: str):
        with open(os.path.join(self._model_path, "model_index.json")) as f:
            model_index = json.load(f)
            layer_info = model_index[layer]
            module_name, class_name = layer_info
            module = importlib.import_module(module_name)
            return getattr(module, class_name)

    def _load_transformer_gguf(self, torch_dtype):
        from diffusers import GGUFQuantizationConfig

        logger.debug("Loading gguf transformer from %s", self._gguf_model_path)
        return self._get_layer_cls("transformer").from_single_file(
            self._gguf_model_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch_dtype),
            torch_dtype=torch_dtype,
            config=os.path.join(self._model_path, "transformer"),
        )

    @staticmethod
    def _register_transformer(pipeline, transformer):
        if transformer is None:
            return
        if hasattr(pipeline, "register_modules"):
            pipeline.register_modules(transformer=transformer)
        else:
            pipeline.transformer = transformer

    @staticmethod
    def _enable_minimax_h3_group_offload(pipeline, kwargs: dict):
        import torch
        from diffusers.hooks import apply_group_offloading

        onload_device = torch.device(kwargs.pop("onload_device", "cuda"))
        offload_device = torch.device(kwargs.pop("offload_device", "cpu"))
        offload_kwargs = {
            "onload_device": onload_device,
            "offload_device": offload_device,
            "use_stream": kwargs.pop("use_stream", True),
            "low_cpu_mem_usage": kwargs.pop("low_cpu_mem_usage", False),
        }
        num_blocks_per_group = kwargs.pop("num_blocks_per_group", 1)

        pipeline.transformer.requires_grad_(False)
        pipeline.text_encoder.requires_grad_(False)
        pipeline.transformer.enable_group_offload(
            offload_type="block_level",
            num_blocks_per_group=num_blocks_per_group,
            **offload_kwargs,
        )
        text_encoder = getattr(pipeline.text_encoder, "model", pipeline.text_encoder)
        apply_group_offloading(
            text_encoder,
            offload_type="leaf_level",
            **offload_kwargs,
        )
        pipeline.vae.to(onload_device)
        pipeline.audio_vae.to(onload_device)

    def _resolve_minimax_h3_lightning_config(self) -> Optional[dict]:
        return _resolve_minimax_h3_lightning_config(
            self._model_spec, self._lightning_version, self._lightning_model_path
        )

    @staticmethod
    def _load_minimax_h3_lightning_adapter(transformer, path: str, alpha: int):
        from peft import LoraConfig
        from peft.tuners.lora.layer import Linear as PeftLoraLinear
        from safetensors.torch import load_file

        target_modules = (
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        )
        lora_a_suffix = ".lora_A.default.weight"
        lora_b_suffix = ".lora_B.default.weight"
        state_dict = load_file(path, device="cpu")
        lora_a = {
            key[: -len(lora_a_suffix)]: tensor
            for key, tensor in state_dict.items()
            if key.endswith(lora_a_suffix)
        }
        lora_b = {
            key[: -len(lora_b_suffix)]: tensor
            for key, tensor in state_dict.items()
            if key.endswith(lora_b_suffix)
        }
        unsupported = [
            key
            for key in state_dict
            if not key.endswith((lora_a_suffix, lora_b_suffix))
        ]
        if unsupported:
            raise ValueError(
                f"MiniMax-H3 lightning checkpoint has unsupported keys: {unsupported[:3]}"
            )
        if not lora_a or lora_a.keys() != lora_b.keys():
            raise ValueError(
                "MiniMax-H3 lightning checkpoint has unpaired LoRA tensors"
            )

        ranks = set()
        for module_name, a_tensor in lora_a.items():
            b_tensor = lora_b[module_name]
            if a_tensor.ndim != 2 or b_tensor.ndim != 2:
                raise ValueError(
                    f"MiniMax-H3 LoRA tensors for {module_name} must be matrices"
                )
            if a_tensor.shape[0] != b_tensor.shape[1]:
                raise ValueError(
                    f"MiniMax-H3 LoRA rank mismatch for {module_name}: "
                    f"A{tuple(a_tensor.shape)} and B{tuple(b_tensor.shape)}"
                )
            if not any(
                module_name == target or module_name.endswith(f".{target}")
                for target in target_modules
            ):
                raise ValueError(
                    f"Unsupported MiniMax-H3 LoRA target module {module_name!r}"
                )
            ranks.add(a_tensor.shape[0])
        if len(ranks) != 1:
            raise ValueError(f"Mixed MiniMax-H3 LoRA ranks are unsupported: {ranks}")
        rank = ranks.pop()

        with skip_peft_gptqmodel_probes():
            transformer.add_adapter(
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    init_lora_weights=False,
                    target_modules=list(target_modules),
                    use_rslora=False,
                )
            )
        adapter_parameters = {
            name: parameter
            for name, parameter in transformer.named_parameters()
            if ".lora_A." in name or ".lora_B." in name
        }
        missing = sorted(adapter_parameters.keys() - state_dict.keys())
        unexpected = sorted(state_dict.keys() - adapter_parameters.keys())
        shape_mismatches = [
            (name, tuple(state_dict[name].shape), tuple(parameter.shape))
            for name, parameter in adapter_parameters.items()
            if name in state_dict and state_dict[name].shape != parameter.shape
        ]
        if missing or unexpected or shape_mismatches:
            raise ValueError(
                "MiniMax-H3 lightning checkpoint is incompatible with the transformer: "
                f"missing={missing[:3]}, unexpected={unexpected[:3]}, "
                f"shape_mismatches={shape_mismatches[:3]}"
            )

        incompatible = transformer.load_state_dict(state_dict, strict=False)
        missing_lora = [
            key
            for key in incompatible.missing_keys
            if ".lora_A." in key or ".lora_B." in key
        ]
        if incompatible.unexpected_keys or missing_lora:
            raise RuntimeError(
                "MiniMax-H3 lightning loading did not consume the adapter tensors: "
                f"missing={missing_lora[:3]}, "
                f"unexpected={incompatible.unexpected_keys[:3]}"
            )
        transformer.set_adapters("default", weights=1.0)
        # TorchAO INT4 weights cannot currently be dequantized, so PEFT cannot
        # fuse this adapter. Its regular forward also materializes and then
        # scales a full-size LoRA output, adding multiple GiB to H3's peak.
        # Accumulate B(A(x)) directly into the base output instead.
        patched_layers = 0
        for module in transformer.modules():
            if isinstance(module, PeftLoraLinear):
                module.forward = MethodType(
                    _minimax_h3_memory_efficient_lora_forward, module
                )
                patched_layers += 1
        if not patched_layers:
            raise RuntimeError(
                "MiniMax-H3 lightning did not find any PEFT LoRA linear layers"
            )
        logger.info(
            "Enabled memory-efficient MiniMax-H3 lightning forward for %s LoRA layers",
            patched_layers,
        )
        transformer.requires_grad_(False)
        transformer.eval()
        del state_dict
        gc.collect()

    def _apply_minimax_h3_lightning(self, pipeline) -> None:
        config = self._resolve_minimax_h3_lightning_config()
        if config is None:
            return

        assert self._lightning_model_path is not None
        self._load_minimax_h3_lightning_adapter(
            pipeline.transformer,
            self._lightning_model_path,
            config["lora_alpha"],
        )
        self._minimax_h3_base_shifts = (
            pipeline.scheduler.shift,
            pipeline.audio_scheduler.shift,
        )
        pipeline.scheduler.set_shift(config["video_shift"])
        pipeline.audio_scheduler.set_shift(config["audio_shift"])
        self._minimax_h3_lightning_steps = config["num_inference_steps"]
        # The actor can release its async lock before a cancelled inference
        # thread exits. Keep shared scheduler and adapter changes thread-owned.
        self._minimax_h3_lightning_lock = threading.Lock()
        logger.info(
            "Loaded MiniMax-H3 lightning version %s from %s with %s NFE, "
            "video shift %s, and audio shift %s",
            config["version"],
            self._lightning_model_path,
            config["num_inference_steps"],
            config["video_shift"],
            config["audio_shift"],
        )

    def _load_minimax_h3_quantized(self, kwargs: dict, torch_dtype, quantization: str):
        import torch
        from diffusers import (
            MiniMaxH3Transformer3DModel,
            ModularPipeline,
            TorchAoConfig,
        )
        from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig
        from transformers import Qwen3VLForConditionalGeneration
        from transformers import TorchAoConfig as TransformersTorchAoConfig

        @contextmanager
        def skip_accelerate_dispatch(module, attribute):
            # The mixed CUDA/CPU map is needed only while each weight is quantized.
            # Installing runtime dispatch hooks afterwards briefly moves CPU weights
            # back to CUDA and exceeds 24GB before we can hand off to group offload.
            original = getattr(module, attribute)
            setattr(module, attribute, lambda model, *args, **kwargs: model)
            try:
                yield
            finally:
                setattr(module, attribute, original)

        def make_quant_type():
            if quantization == "fp8":
                from torchao.quantization import (
                    Float8DynamicActivationFloat8WeightConfig,
                )

                return Float8DynamicActivationFloat8WeightConfig(version=2)
            if quantization == "int4":
                # The plain INT4 layout requires mslk, which is not published on
                # PyPI. Use PyTorch's native CUDA packing instead.
                return Int4WeightOnlyConfig(
                    group_size=128,
                    int4_packing_format="tile_packed_to_4d",
                    version=2,
                )
            return Int8WeightOnlyConfig(version=2)

        transformer_quantization_config = TorchAoConfig(
            make_quant_type(),
            modules_to_not_convert=[
                "proj_in",
                "audio_proj_in",
                "context_embedder",
                "time_embedder",
                "time_proj",
                "token_refiner",
                "norm_out",
                "proj_out",
                "audio_proj_out",
            ],
        )
        text_encoder_quantization_config = TransformersTorchAoConfig(
            make_quant_type(),
            modules_to_not_convert=[
                "model.visual",
                "model.language_model.embed_tokens",
                "model.language_model.norm",
                "lm_head",
            ],
        )

        pipeline = ModularPipeline.from_pretrained(self._model_path)
        onload_device = torch.device(kwargs.get("onload_device", "cuda"))
        offload_device = torch.device(kwargs.get("offload_device", "cpu"))
        transformer_load_kwargs = {}
        text_encoder_load_kwargs = {}
        if quantization == "int4":
            # Native INT4 packing runs on CUDA. Keep modules that stay in BF16 on
            # CPU, along with a few transformer blocks, so quantized weights never
            # accumulate beyond the capacity of a 24GB card while loading.
            transformer_device_map = {
                "": onload_device,
                "proj_in": "cpu",
                "audio_proj_in": "cpu",
                "context_embedder": "cpu",
                "time_embedder": "cpu",
                "time_proj": "cpu",
                "token_refiner": "cpu",
                "norm_out": "cpu",
                "proj_out": "cpu",
                "audio_proj_out": "cpu",
            }
            for block_index in range(46, 50):
                transformer_device_map[f"transformer_blocks.{block_index}"] = "cpu"

            transformer_load_kwargs["device_map"] = transformer_device_map
            text_encoder_load_kwargs["device_map"] = {
                "": onload_device,
                "model.visual": "cpu",
                "model.language_model.embed_tokens": "cpu",
                "model.language_model.norm": "cpu",
                "lm_head": "cpu",
            }

        if quantization == "int4":
            from diffusers.models import modeling_utils as diffusers_modeling_utils

            with skip_accelerate_dispatch(diffusers_modeling_utils, "dispatch_model"):
                transformer = MiniMaxH3Transformer3DModel.from_pretrained(
                    self._model_path,
                    subfolder="transformer",
                    dtype=torch_dtype,
                    quantization_config=transformer_quantization_config,
                    low_cpu_mem_usage=True,
                    **transformer_load_kwargs,
                )
        else:
            transformer = MiniMaxH3Transformer3DModel.from_pretrained(
                self._model_path,
                subfolder="transformer",
                dtype=torch_dtype,
                quantization_config=transformer_quantization_config,
                low_cpu_mem_usage=True,
            )
        if quantization == "int4":
            transformer.to(offload_device)

        if quantization == "int4":
            from transformers import modeling_utils as transformers_modeling_utils

            with skip_accelerate_dispatch(
                transformers_modeling_utils, "accelerate_dispatch"
            ):
                text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                    self._model_path,
                    subfolder="text_encoder",
                    dtype=torch_dtype,
                    quantization_config=text_encoder_quantization_config,
                    low_cpu_mem_usage=True,
                    **text_encoder_load_kwargs,
                )
        else:
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                self._model_path,
                subfolder="text_encoder",
                dtype=torch_dtype,
                quantization_config=text_encoder_quantization_config,
                low_cpu_mem_usage=True,
            )
        if quantization == "int4":
            text_encoder.to(offload_device)

        pipeline.update_components(transformer=transformer, text_encoder=text_encoder)
        pipeline.load_components(
            workflow="t2va",
            dtype=torch_dtype,
            pretrained_model_name_or_path=self._model_path,
        )

        self._apply_minimax_h3_lightning(pipeline)

        if kwargs.pop("group_offload", False):
            if quantization == "int4":
                kwargs.setdefault("use_stream", False)
            self._enable_minimax_h3_group_offload(pipeline, kwargs)
        else:
            device = torch.device(kwargs.pop("onload_device", "cuda"))
            for component_name in ("transformer", "text_encoder", "vae", "audio_vae"):
                getattr(pipeline, component_name).to(device)
        self._model = pipeline

    def _load_minimax_h3(self, kwargs: dict, torch_dtype):
        # The Video API reserves quantization for checkpoint selection. Use the
        # same runtime override as vLLM to select online FP8 quantization.
        quantization = kwargs.pop(
            "quantization_config", kwargs.pop("quantization", None)
        )
        if quantization in ("int4", "int8", "fp8", "torchao"):
            self._load_minimax_h3_quantized(
                kwargs,
                torch_dtype,
                "int8" if quantization == "torchao" else quantization,
            )
            return

        if quantization not in (None, "none", "bf16"):
            raise ValueError(
                f"Unsupported MiniMax-H3 quantization: {quantization}. "
                "Supported values are int4, int8, fp8, none, and bf16."
            )

        from diffusers import ComponentsManager, ModularPipeline

        group_offload = kwargs.pop("group_offload", False)
        if group_offload:
            pipeline = ModularPipeline.from_pretrained(self._model_path)
        else:
            manager = ComponentsManager()
            manager.enable_auto_cpu_offload(
                device=kwargs.pop("onload_device", "cuda"),
                memory_reserve_margin=kwargs.pop("memory_reserve_margin", "12GB"),
            )
            pipeline = ModularPipeline.from_pretrained(
                self._model_path, components_manager=manager
            )
        pipeline.load_components(
            workflow="t2va",
            dtype=torch_dtype,
            pretrained_model_name_or_path=self._model_path,
        )
        self._apply_minimax_h3_lightning(pipeline)
        if group_offload:
            if kwargs.get("use_stream", True):
                # Pin groups on demand instead of pinning the entire BF16
                # checkpoint, which can exceed a shared-memory host's RAM.
                kwargs.setdefault("low_cpu_mem_usage", True)
            self._enable_minimax_h3_group_offload(pipeline, kwargs)
        self._model = pipeline

    @staticmethod
    def _is_minimax_h3(model_spec) -> bool:
        return model_spec.model_family == "MiniMax-H3"

    def load(self):
        import torch

        kwargs = self._model_spec.default_model_config.copy()
        kwargs.update(self._kwargs)

        scheduler_cls_name = kwargs.pop("scheduler", None)

        torch_dtype = kwargs.get("torch_dtype")
        if isinstance(torch_dtype, str):
            kwargs["torch_dtype"] = getattr(torch, torch_dtype)
            torch_dtype = kwargs["torch_dtype"]
        logger.debug("Loading video model with kwargs: %s", kwargs)

        if self._is_minimax_h3(self._model_spec):
            self._load_minimax_h3(kwargs, torch_dtype)
            return

        transformer = None
        if self._gguf_model_path and self._model_spec.model_family != "HunyuanVideo":
            transformer = self._load_transformer_gguf(torch_dtype)

        if self._model_spec.model_family == "CogVideoX":
            import diffusers
            from diffusers import CogVideoXPipeline

            pipeline = self._model = CogVideoXPipeline.from_pretrained(
                self._model_path, **kwargs
            )
            self._register_transformer(pipeline, transformer)
        elif self._model_spec.model_family == "HunyuanVideo":
            from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel

            transformer_torch_dtype = kwargs.pop("transformer_torch_dtype", None)
            if isinstance(transformer_torch_dtype, str):
                transformer_torch_dtype = getattr(torch, transformer_torch_dtype)
            if transformer_torch_dtype is None:
                transformer_torch_dtype = torch_dtype
            if self._gguf_model_path:
                transformer = self._load_transformer_gguf(transformer_torch_dtype)
            else:
                transformer = HunyuanVideoTransformer3DModel.from_pretrained(
                    self._model_path,
                    subfolder="transformer",
                    torch_dtype=transformer_torch_dtype,
                )
            pipeline = self._model = HunyuanVideoPipeline.from_pretrained(
                self._model_path, transformer=transformer, **kwargs
            )
        elif self.model_spec.model_family == "WanAnimate2":
            from diffusers import WanAnimate2Pipeline

            pipeline = self._model = WanAnimate2Pipeline.from_pretrained(
                self._model_path, **kwargs
            )
        elif self.model_spec.model_family == "Wan":
            from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
            from transformers import CLIPVisionModel

            if "text2video" in self.model_spec.model_ability:
                pipeline = self._model = WanPipeline.from_pretrained(
                    self._model_path, **kwargs
                )
                self._register_transformer(pipeline, transformer)
            else:
                assert (
                    "image2video" in self.model_spec.model_ability
                    or "firstlastframe2video" in self.model_spec.model_ability
                )

                # Wan2.2 image-to-video checkpoints ship without a CLIP image encoder
                if os.path.isdir(os.path.join(self._model_path, "image_encoder")):
                    kwargs["image_encoder"] = CLIPVisionModel.from_pretrained(
                        self._model_path,
                        subfolder="image_encoder",
                        torch_dtype=torch.float32,
                    )
                vae = AutoencoderKLWan.from_pretrained(
                    self._model_path, subfolder="vae", torch_dtype=torch.float32
                )
                pipeline = self._model = WanImageToVideoPipeline.from_pretrained(
                    self._model_path, vae=vae, **kwargs
                )
                self._register_transformer(pipeline, transformer)
        else:
            raise Exception(
                f"Unsupported model family: {self._model_spec.model_family}"
            )

        if scheduler_cls_name:
            logger.debug("Using scheduler: %s", scheduler_cls_name)
            pipeline.scheduler = getattr(diffusers, scheduler_cls_name).from_config(
                pipeline.scheduler.config, timestep_spacing="trailing"
            )
        if kwargs.get("compile_graph", False):
            pipeline.transformer = torch.compile(
                pipeline.transformer, mode="max-autotune", fullgraph=True
            )
        denoisers = [pipeline.transformer]
        # Wan2.2 A14B runs a second transformer of the same size for the last steps.
        if getattr(pipeline, "transformer_2", None) is not None:
            denoisers.append(pipeline.transformer_2)
        if kwargs.get("layerwise_cast", False):
            for denoiser in denoisers:
                denoiser.enable_layerwise_casting(
                    storage_dtype=torch.float8_e4m3fn, compute_dtype=denoiser.dtype
                )
        if kwargs.get("cpu_offload", False):
            logger.debug("CPU offloading model")
            self._cpu_offload = True
            pipeline.enable_model_cpu_offload()
            if kwargs.get("sequential_cpu_offload", True):
                pipeline.enable_sequential_cpu_offload()
            try:
                pipeline.vae.enable_slicing()
            except AttributeError:
                # model does not support slicing
                pass
            try:
                pipeline.vae.enable_tiling()
            except AttributeError:
                # model does support tiling
                pass
        elif kwargs.get("group_offload", False):
            from diffusers.hooks.group_offloading import apply_group_offloading

            onload_device = torch.device("cuda")
            offload_device = torch.device("cpu")

            apply_group_offloading(
                pipeline.text_encoder,
                onload_device=onload_device,
                offload_device=offload_device,
                offload_type="block_level",
                num_blocks_per_group=4,
            )
            group_offload_kwargs = {}
            if kwargs.get("use_stream", False):
                group_offload_kwargs["offload_type"] = "leaf_level"
                group_offload_kwargs["use_stream"] = True
            else:
                group_offload_kwargs["offload_type"] = "block_level"
                group_offload_kwargs["num_blocks_per_group"] = 4
            for denoiser in denoisers:
                denoiser.enable_group_offload(
                    onload_device=onload_device,
                    offload_device=offload_device,
                    **group_offload_kwargs,
                )
            # Since we've offloaded the larger models already, we can move the rest of the model components to GPU
            pipeline = move_model_to_available_device(pipeline)
        elif not kwargs.get("device_map"):
            logger.debug("Loading model to available device")
            if (device_count := gpu_count()) > 1:
                logger.warning("Only one of the %d visible GPUs is used", device_count)
            pipeline = move_model_to_available_device(self._model)
        # Recommended if your computer has < 64 GB of RAM
        pipeline.enable_attention_slicing()

        if (
            self.model_spec.model_family == "Wan"
            and "text2video" in self._abilities
            and "image2video" in self._abilities
            and getattr(pipeline.config, "expand_timesteps", False)
        ):
            # Wan2.2 TI2V checkpoints expose text2video and image2video through
            # one WanPipeline, but only WanImageToVideoPipeline accepts `image`.
            # Reuse the loaded components instead of loading the weights twice.
            # `torch_dtype=None` keeps from_pipe from casting them to float32.
            self._image_to_video_pipeline = WanImageToVideoPipeline.from_pipe(
                pipeline, torch_dtype=None
            )

    @staticmethod
    def _process_progressor(kwargs: dict):
        import diffusers

        progressor: Progressor = kwargs.pop("progressor", None)

        def report_status_callback(
            pipe: diffusers.DiffusionPipeline,
            step: int,
            timestep: int,
            callback_kwargs: dict,
        ):
            num_steps = pipe.num_timesteps
            progressor.set_progress((step + 1) / num_steps)

            return callback_kwargs

        if progressor and progressor.request_id:
            kwargs["callback_on_step_end"] = report_status_callback

    def _process_seed(self, kwargs: dict, from_request: bool = False):
        try:
            seed = resolve_media_seed(kwargs.pop("seed", None))
        except ValueError as e:
            # A seed the client sent is a request error; an invalid default
            # seed in the model spec stays a server error.
            if from_request:
                raise InvalidModelRequestError(str(e)) from e
            raise
        if seed is None:
            return

        assert self._model is not None
        try:
            parameters = inspect.signature(self._model.__call__).parameters
        except (TypeError, ValueError):
            logger.warning("Cannot inspect %s; ignoring `seed`", type(self._model))
            return
        accepts_generator = "generator" in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if not accepts_generator:
            logger.warning(
                "%s does not accept `generator`; ignoring `seed`", type(self._model)
            )
            return

        import torch

        kwargs["generator"] = torch.Generator(
            device=get_available_device()
        ).manual_seed(seed)

    def _base_generate_kwargs(self, kwargs: dict) -> dict:
        generate_kwargs = (self._model_spec.default_generate_config or {}).copy()
        generate_kwargs.update(kwargs)
        resolve_request_lightning(generate_kwargs.pop("use_lightning", None), False)
        self._process_seed(generate_kwargs, from_request="seed" in kwargs)
        return generate_kwargs

    def text_to_video(
        self,
        prompt: str,
        n: int = 1,
        num_inference_steps: Optional[int] = None,
        response_format: str = "b64_json",
        **kwargs,
    ) -> VideoList:
        assert self._model is not None
        assert callable(self._model)
        self._check_response_format(response_format)
        self._check_n(n)
        if self._is_minimax_h3(self._model_spec):
            return self._minimax_h3_generate(
                prompt=prompt,
                n=n,
                num_inference_steps=num_inference_steps,
                response_format=response_format,
                **kwargs,
            )
        generate_kwargs = self._base_generate_kwargs(kwargs)
        generate_kwargs["num_videos_per_prompt"] = n
        fps = generate_kwargs.pop("fps", 10)
        self._check_fps(fps, from_request="fps" in kwargs)
        if num_inference_steps is None:
            num_inference_steps = 50
        logger.debug(
            "diffusers text_to_video args: %s",
            generate_kwargs,
        )
        self._process_progressor(generate_kwargs)
        output = self._model(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            **generate_kwargs,
        )
        return self._output_to_video(output, fps, response_format)

    def image_to_video(
        self,
        image: PIL.Image.Image,
        prompt: str,
        n: int = 1,
        num_inference_steps: Optional[int] = None,
        response_format: str = "b64_json",
        **kwargs,
    ):
        assert self._model is not None
        assert callable(self._model)
        self._check_response_format(response_format)
        self._check_n(n)
        if self._is_minimax_h3(self._model_spec):
            return self._minimax_h3_generate(
                prompt=prompt,
                image=image,
                n=n,
                num_inference_steps=num_inference_steps,
                response_format=response_format,
                **kwargs,
            )
        generate_kwargs = self._base_generate_kwargs(kwargs)
        if num_inference_steps:
            generate_kwargs["num_inference_steps"] = num_inference_steps

        if self.model_spec.model_family == "WanAnimate2":
            if n != 1:
                raise InvalidModelRequestError(
                    "Wan-Animate-2 only supports generating one video per request"
                )

            video = generate_kwargs.pop("video", None)
            if video is None:
                raise InvalidModelRequestError("`video` is required for Wan-Animate-2")

            fps = generate_kwargs.get("fps", 24)
            self._check_fps(fps, from_request="fps" in kwargs)
            temp_video_path = None
            output: Any
            try:
                if isinstance(video, bytes):
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                        temp_video_path = f.name
                        f.write(video)
                    video = temp_video_path
                elif isinstance(video, str):
                    if not os.path.isfile(video):
                        raise FileNotFoundError(
                            f"Video path does not exist or is not a file: {video}"
                        )
                else:
                    raise TypeError("`video` must be video bytes or a local path")

                self._process_progressor(generate_kwargs)
                output = self._model(
                    image=image,
                    driving_video=video,
                    prompt=prompt,
                    **generate_kwargs,
                )
            finally:
                if temp_video_path and os.path.exists(temp_video_path):
                    os.remove(temp_video_path)

            return self._output_to_video(output, fps, response_format)

        generate_kwargs["num_videos_per_prompt"] = n
        fps = generate_kwargs.pop("fps", 10)
        self._check_fps(fps, from_request="fps" in kwargs)

        # process image
        max_area = self._pop_max_area(generate_kwargs)
        image = self._process_image(image, max_area)

        height, width = image.height, image.width
        self._process_progressor(generate_kwargs)
        pipeline = self._image_to_video_pipeline or self._model
        try:
            output = pipeline(
                image=image,
                prompt=prompt,
                height=height,
                width=width,
                **generate_kwargs,
            )
        finally:
            if pipeline is not self._model and self._cpu_offload:
                # from_pipe shares the components but not the bookkeeping that
                # enable_model_cpu_offload() installs, so the i2v pipeline cannot
                # release the last-used component itself. Let the source pipeline
                # run the cleanup it would otherwise do at the end of __call__,
                # even when the request fails (for example, on OOM).
                self._model.maybe_free_model_hooks()
        return self._output_to_video(output, fps, response_format)

    def firstlastframe_to_video(
        self,
        first_frame: PIL.Image.Image,
        last_frame: PIL.Image.Image,
        prompt: str,
        n: int = 1,
        num_inference_steps: Optional[int] = None,
        response_format: str = "b64_json",
        **kwargs,
    ):
        assert self._model is not None
        assert callable(self._model)
        self._check_response_format(response_format)
        self._check_n(n)
        if self._is_minimax_h3(self._model_spec):
            return self._minimax_h3_generate(
                prompt=prompt,
                image=first_frame,
                last_image=last_frame,
                n=n,
                num_inference_steps=num_inference_steps,
                response_format=response_format,
                **kwargs,
            )
        generate_kwargs = self._base_generate_kwargs(kwargs)
        generate_kwargs["num_videos_per_prompt"] = n
        if num_inference_steps:
            generate_kwargs["num_inference_steps"] = num_inference_steps
        fps = generate_kwargs.pop("fps", 10)
        self._check_fps(fps, from_request="fps" in kwargs)

        # process first and last frame
        max_area = self._pop_max_area(generate_kwargs)
        first_frame = self._process_image(first_frame, max_area)
        width, height = first_frame.size
        if last_frame.size != first_frame.size:
            last_frame = self._center_crop_resize(last_frame, height, width)

        self._process_progressor(generate_kwargs)
        output = self._model(
            image=first_frame,
            last_image=last_frame,
            prompt=prompt,
            height=height,
            width=width,
            **generate_kwargs,
        )
        return self._output_to_video(output, fps, response_format)

    def _minimax_h3_generate(
        self,
        prompt: str,
        n: int,
        num_inference_steps: Optional[int],
        response_format: str,
        image: Optional[PIL.Image.Image] = None,
        last_image: Optional[PIL.Image.Image] = None,
        **kwargs,
    ) -> VideoList:
        self._check_n(n)

        use_lightning = resolve_request_lightning(
            kwargs.pop("use_lightning", None),
            self._minimax_h3_lightning_steps is not None,
        )
        progressor = kwargs.pop("progressor", None)
        kwargs.pop("request_id", None)
        # H3 is guidance-distilled and uses a fixed 24 fps output format.
        kwargs.pop("negative_prompt", None)
        kwargs.pop("guidance_scale", None)
        kwargs.pop("num_videos_per_prompt", None)
        kwargs.pop("fps", None)

        steps_from_request = num_inference_steps is not None
        generate_kwargs = (self._model_spec.default_generate_config or {}).copy()
        generate_kwargs.update(kwargs)
        self._process_seed(generate_kwargs, from_request="seed" in kwargs)
        if num_inference_steps is None:
            default_steps = self._minimax_h3_lightning_steps if use_lightning else 50
            num_inference_steps = generate_kwargs.pop(
                "num_inference_steps", default_steps
            )
        else:
            generate_kwargs.pop("num_inference_steps", None)
        if num_inference_steps < 1:
            error_type = InvalidModelRequestError if steps_from_request else ValueError
            raise error_type("num_inference_steps must be at least 1")
        # MiniMaxH3Scheduler includes terminal sigma zero in the requested grid,
        # so N transformer evaluations require N + 1 grid points.
        generate_kwargs["num_inference_steps"] = num_inference_steps + 1

        pipeline = self._model
        assert callable(pipeline)
        videos = []
        try:
            for video_index in range(n):
                call_kwargs = generate_kwargs.copy()
                if image is not None:
                    call_kwargs["image"] = image
                if last_image is not None:
                    call_kwargs["last_image"] = last_image
                with (
                    self._minimax_h3_request_adapter(pipeline, use_lightning),
                    self._track_minimax_h3_progress(
                        pipeline, progressor, video_index, n
                    ),
                ):
                    output = pipeline(
                        prompt=prompt,
                        output=["videos", "audio", "sampling_rate"],
                        **call_kwargs,
                    )
                videos.extend(self._encode_minimax_h3_output(output))

            if progressor and progressor.request_id:
                progressor.set_progress(1.0)
            return self._video_urls_to_response(videos, response_format)
        except BaseException:
            for video_path in videos:
                with suppress(OSError):
                    os.remove(video_path)
            raise

    @contextmanager
    def _minimax_h3_request_adapter(self, pipeline, use_lightning: bool):
        lock = self._minimax_h3_lightning_lock
        if lock is None:
            yield
            return
        with lock:
            if use_lightning:
                yield
                return
            assert self._minimax_h3_base_shifts is not None
            video_shift, audio_shift = self._minimax_h3_base_shifts
            scheduler, audio_scheduler = pipeline.scheduler, pipeline.audio_scheduler
            saved_shifts = scheduler.shift, audio_scheduler.shift
            transformer = pipeline.transformer
            # The PEFT checkpoint is unfused. Disable it across prompt
            # refinement and denoising, and restore both modality schedules.
            transformer.disable_adapters()
            try:
                scheduler.set_shift(video_shift)
                audio_scheduler.set_shift(audio_shift)
                yield
            finally:
                scheduler.set_shift(saved_shifts[0])
                audio_scheduler.set_shift(saved_shifts[1])
                transformer.enable_adapters()

    @staticmethod
    @contextmanager
    def _track_minimax_h3_progress(pipeline, progressor, video_index: int, n: int):
        if not progressor or not progressor.request_id:
            yield
            return

        class ProgressBarWrapper:
            def __init__(self, progress_bar):
                self._progress_bar = progress_bar

            def __enter__(self):
                self._progress_bar.__enter__()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return self._progress_bar.__exit__(exc_type, exc_val, exc_tb)

            def __getattr__(self, name):
                return getattr(self._progress_bar, name)

            def update(self, count=1):
                result = self._progress_bar.update(count)
                if self._progress_bar.total:
                    step_progress = min(
                        self._progress_bar.n / self._progress_bar.total, 1.0
                    )
                    progressor.set_progress((video_index + step_progress) / n)
                return result

        def iter_blocks(block):
            yield block
            sub_blocks = getattr(block, "sub_blocks", None)
            if sub_blocks:
                for sub_block in sub_blocks.values():
                    yield from iter_blocks(sub_block)

        missing = object()
        patched_blocks = []
        blocks = getattr(pipeline, "_blocks", None)
        if blocks is None:
            yield
            return

        for block in iter_blocks(blocks):
            if getattr(block, "model_name", None) != "minimax-h3" or not hasattr(
                block, "loop_step"
            ):
                continue
            previous = block.__dict__.get("progress_bar", missing)
            original = block.progress_bar

            def tracked_progress_bar(*args, _original=original, **kwargs):
                return ProgressBarWrapper(_original(*args, **kwargs))

            block.progress_bar = tracked_progress_bar
            patched_blocks.append((block, previous))

        try:
            yield
        finally:
            for block, previous in patched_blocks:
                if previous is missing:
                    del block.progress_bar
                else:
                    block.progress_bar = previous

    @staticmethod
    def _encode_minimax_h3_output(output: dict) -> List[str]:
        from diffusers.utils import encode_video

        os.makedirs(XINFERENCE_VIDEO_DIR, exist_ok=True)
        video_outputs = output["videos"]
        if hasattr(video_outputs, "ndim"):
            video_outputs = (
                list(video_outputs) if video_outputs.ndim == 5 else [video_outputs]
            )
        elif video_outputs and (
            isinstance(video_outputs[0], (PIL.Image.Image, np.ndarray))
            or getattr(video_outputs[0], "ndim", 0) == 3
        ):
            video_outputs = [video_outputs]

        audio_outputs = output.get("audio")
        if audio_outputs is None:
            audio_outputs = [None] * len(video_outputs)
        elif hasattr(audio_outputs, "ndim"):
            audio_outputs = (
                list(audio_outputs) if audio_outputs.ndim == 3 else [audio_outputs]
            )
        elif not isinstance(audio_outputs, list):
            audio_outputs = [audio_outputs]

        sampling_rate = output.get("sampling_rate")
        urls = []
        try:
            for index, video in enumerate(video_outputs):
                path = os.path.join(XINFERENCE_VIDEO_DIR, uuid.uuid4().hex + ".mp4")
                urls.append(path)
                audio = audio_outputs[index] if index < len(audio_outputs) else None
                encode_video(
                    video,
                    fps=24,
                    output_path=path,
                    audio=audio,
                    audio_sample_rate=sampling_rate,
                )
            return urls
        except BaseException:
            for video_path in urls:
                with suppress(OSError):
                    os.remove(video_path)
            raise

    def _pop_max_area(self, generate_kwargs: dict) -> int:
        """
        Pop `max_area`, `width` and `height` from the generate kwargs and return
        the pixel budget for the input image. `max_area` may be an int, a
        sequence such as [480, 832] or a string such as "480*832". Without it,
        the requested width and height are used, and without those the
        pipeline's default output size.
        """
        max_area = generate_kwargs.pop("max_area", None)
        width = generate_kwargs.pop("width", None)
        height = generate_kwargs.pop("height", None)
        if max_area is None:
            if width is None or height is None:
                assert self._model is not None
                parameters = inspect.signature(self._model.__call__).parameters
                if width is None:
                    width = parameters["width"].default
                if height is None:
                    height = parameters["height"].default
            return int(width) * int(height)
        if isinstance(max_area, str):
            max_area = [int(v) for v in max_area.split("*")]
        if isinstance(max_area, (int, float)):
            return int(max_area)
        return reduce(operator.mul, (int(v) for v in max_area), 1)

    def _process_image(self, image: PIL.Image.Image, max_area: int) -> PIL.Image.Image:
        assert self._model is not None
        aspect_ratio = image.height / image.width
        mod_value = (
            self._model.vae_scale_factor_spatial
            * self._model.transformer.config.patch_size[1]
        )
        height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
        width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
        return image.resize((width, height))

    @classmethod
    def _center_crop_resize(
        cls, image: PIL.Image.Image, height: int, width: int
    ) -> PIL.Image.Image:
        from PIL import ImageOps

        return ImageOps.fit(image, (width, height), method=PIL.Image.LANCZOS)

    def _output_to_video(self, output: Any, fps: int, response_format: str):
        import gc

        # cv2 bug will cause the video cannot be normally displayed
        # thus we use the imageio one
        from diffusers.utils import export_to_video

        from ...device_utils import empty_cache

        # clean cache
        gc.collect()
        empty_cache()

        os.makedirs(XINFERENCE_VIDEO_DIR, exist_ok=True)
        urls = []
        for f in output.frames:
            path = os.path.join(XINFERENCE_VIDEO_DIR, uuid.uuid4().hex + ".mp4")
            export = (
                export_to_video
                if self.model_spec.model_family != "CogVideoX"
                else export_to_video_imageio
            )
            p = export(f, path, fps=fps)
            urls.append(p)
        return self._video_urls_to_response(urls, response_format)

    @staticmethod
    def _check_n(n: int) -> None:
        """Reject a non-positive or non-integer ``n`` as a client error."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidModelRequestError("n must be at least 1")

    @staticmethod
    def _check_fps(fps: Any, from_request: bool) -> None:
        """Reject an fps the video writer cannot use before generation.

        It is only read after generation, where 0 is silently replaced and a
        negative, non-finite or non-numeric value fails the export with a 500.
        An fps the client sent is a request error; an invalid default fps in
        the model spec stays a server error.
        """
        valid = not isinstance(fps, bool) and isinstance(fps, (int, float))
        if valid:
            try:
                valid = math.isfinite(fps) and fps > 0
            except OverflowError:
                # An int too large for a float cannot be written either.
                valid = False
        if not valid:
            error_type = InvalidModelRequestError if from_request else ValueError
            raise error_type(f"fps must be a positive number, got {fps!r}")

    @staticmethod
    def _check_response_format(response_format: str) -> None:
        """Reject an unsupported format as a client error before generating."""
        if response_format not in ("url", "b64_json"):
            raise InvalidModelRequestError(
                f"Unsupported response format: {response_format}"
            )

    @staticmethod
    def _video_urls_to_response(urls: List[str], response_format: str):
        if response_format == "url":
            return VideoList(
                created=int(time.time()),
                data=[Video(url=url, b64_json=None) for url in urls],
            )
        elif response_format == "b64_json":

            def _gen_base64_video(_video_url):
                try:
                    with open(_video_url, "rb") as f:
                        return base64.b64encode(f.read()).decode()
                finally:
                    os.remove(_video_url)

            with ThreadPoolExecutor() as executor:
                results = list(map(partial(executor.submit, _gen_base64_video), urls))  # type: ignore
                video_list = [Video(url=None, b64_json=s.result()) for s in results]
            return VideoList(created=int(time.time()), data=video_list)
        else:
            raise ValueError(f"Unsupported response format: {response_format}")
