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

import platform
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

from ..utils import has_cuda_device
from .docanalyze.mineru25 import Mineru2_5Model
from .dreamlite2 import DreamLite2Model
from .engine_family import SUPPORTED_ENGINES, ImageEngineModel
from .fibo2 import Fibo2ImageModel
from .flux3 import Flux3Model
from .hidream_o1 import HIDREAM_O1_MODEL_NAMES, HiDreamO1Model
from .ideogram46 import Ideogram46ImageModel
from .iris import IrisModel
from .ming_image import MingImageModel
from .minimax_h3 import MiniMaxH3ImageModel
from .moss_image import MOSSImageModel
from .sensenova_u1 import SenseNovaU1Model
from .sglang.core import SGLANG_SUPPORTED_IMAGE_MODELS, SGLangDiffusionModel
from .stable_diffusion.core import DiffusionModel
from .vllm.core import VLLM_SUPPORTED_IMAGE_MODELS, VLLMDiffusionModel

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2


class DiffusersImageModel(DiffusionModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("diffusers",)

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family not in (
            "ocr",
            "sensenova_u1",
            "docanalyze",
            "ming_image",
            "iris",
            "moss_image",
            "fibo2",
            "flux3",
            "ideogram46",
            "minimax_h3_image",
            "dreamlite2",
        )


class DreamLite2DiffusersImageModel(DreamLite2Model, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("torch", "diffusers", "transformers", "safetensors")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "dreamlite2"


class Fibo2DiffusersImageModel(Fibo2ImageModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("torch", "diffusers", "transformers")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "fibo2"


class MOSSDiffusersImageModel(MOSSImageModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("torch", "diffusers", "transformers")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "moss_image"


class Flux3ImageModel(Flux3Model, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("torch", "transformers", "diffusers")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "flux3"


class Ideogram46DiffusersImageModel(Ideogram46ImageModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    required_libs = ("torch", "transformers")
    _bf16_discovery_lock = Lock()

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "ideogram46"

    @classmethod
    def get_discovery_runtime_failure(
        cls, quantization: Optional[str]
    ) -> Optional[Tuple[str, str]]:
        if quantization not in (None, "BF16"):
            return None

        from subprocess import SubprocessError

        try:
            # lru_cache can compute the same cold entry on concurrent calls.
            with cls._bf16_discovery_lock:
                return cls._bf16_discovery_failure()
        except (OSError, SubprocessError) as exc:
            # A later discovery call can retry when starting the probe fails.
            return "BF16", f"Could not check the Ideogram-4.6-dev BF16 runtime: {exc}"

    @classmethod
    @lru_cache(maxsize=1)
    def _bf16_discovery_failure(cls) -> Optional[Tuple[str, str]]:
        # Repeated discovery does not need to reimport model dependencies.
        # Launch preflight still checks the selected model environment.
        try:
            cls.preflight(quantization="BF16")
        except ValueError as exc:
            return "BF16", str(exc)
        return None

    @classmethod
    def preflight(
        cls,
        *,
        quantization: Optional[str] = None,
        python_executable: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        if quantization not in (None, "BF16"):
            return

        import os
        import subprocess
        import sys

        process = subprocess.run(
            [
                python_executable or sys.executable,
                "-c",
                "from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler; "
                "from transformers import Qwen2Tokenizer, Qwen3VLModel; "
                "from xinference.thirdparty.ideogram46_diffusers import Ideogram46Pipeline",
            ],
            env={**os.environ, **(env or {})},
            capture_output=True,
            text=True,
            timeout=60,
        )
        if process.returncode:
            errors = process.stderr.strip().splitlines()
            detail = (
                errors[-1] if errors else f"Python exited with {process.returncode}"
            )
            raise ValueError(
                f"Ideogram-4.6-dev BF16 runtime preflight failed: {detail}. "
                "Install diffusers==0.43.0 and transformers>=5.18.0 in the model environment."
            )


class MiniMaxH3DiffusersImageModel(MiniMaxH3ImageModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("torch", "transformers", "diffusers")

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        from importlib.metadata import PackageNotFoundError, version

        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion

        result = super().check_lib()
        if result is not True:
            return result
        try:
            installed = version("diffusers")
            compatible = installed in Requirement(cls._diffusers_requirement).specifier
        except (PackageNotFoundError, InvalidVersion) as exc:
            return False, f"Cannot determine the installed Diffusers version: {exc}"
        if not compatible:
            return (
                False,
                f"{cls._display_name} requires {cls._diffusers_requirement}; "
                f"found diffusers=={installed}.",
            )
        return True

    @classmethod
    def preflight(
        cls,
        *,
        python_executable: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        if python_executable is not None:
            import json
            import os
            import subprocess

            # Match the model subprocess's interpreter and allocated devices;
            # importing the worker's Diffusers/Torch can give a different result.
            process = subprocess.run(
                [
                    python_executable,
                    "-c",
                    "import json, sys; "
                    "from xinference.model.image.engine import MiniMaxH3DiffusersImageModel; "
                    "MiniMaxH3DiffusersImageModel.preflight(**json.load(sys.stdin))",
                ],
                input=json.dumps(
                    {
                        "device": kwargs.get("device"),
                        "cpu_offload": kwargs.get("cpu_offload", True),
                    }
                ),
                env={**os.environ, **(env or {})},
                capture_output=True,
                text=True,
                timeout=60,
            )
            if process.returncode:
                raise ValueError(
                    f"{cls._display_name} runtime preflight failed: {process.stderr.strip()}"
                )
            return
        result = cls.check_lib()
        if result is not True:
            reason = (
                result[1]
                if isinstance(result, tuple)
                else "Missing runtime dependencies"
            )
            raise ImportError(
                f"{cls._display_name} requires {cls._diffusers_requirement}. {reason}"
            )
        cls._get_runtime(kwargs.get("device"), kwargs.get("cpu_offload", True))

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "minimax_h3_image"


class TransformersSenseNovaU1ImageModel(SenseNovaU1Model, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "pytorch"
    engine_quantization = "none"
    required_libs = ("torch", "transformers")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "sensenova_u1"


class HiDreamO1ImageModel(HiDreamO1Model, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "pytorch"
    engine_quantization = "none"
    required_libs = ("transformers", "diffusers", "einops")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_family == "hidream_o1"
            and model_family.model_name in HIDREAM_O1_MODEL_NAMES
        )


class TransformersIrisImageModel(IrisModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "pytorch"
    engine_quantization = "none"
    required_libs = ("torch", "torchvision", "transformers", "omegaconf", "safetensors")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "iris"


class MingImageEngineModel(MingImageModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "pytorch"
    engine_quantization = "none"
    required_libs = ("torch", "transformers", "diffusers")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_family == "ming_image"


class VLLMImageModel(VLLMDiffusionModel, ImageEngineModel):
    replica_autoscaling = "native"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("vllm_omni",)

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        if platform.system() != "Linux":
            return False
        if not has_cuda_device():
            return False
        return model_family.model_name in VLLM_SUPPORTED_IMAGE_MODELS


class SGLangImageModel(SGLangDiffusionModel, ImageEngineModel):
    replica_autoscaling = "serialized"
    engine_model_format = "diffusers"
    engine_quantization = "none"
    required_libs = ("sglang",)

    @staticmethod
    def validate_minimax_h3_launch(python_executable: Optional[str]) -> None:
        from packaging.version import Version

        from ...utils import get_model_python_version
        from .minimax_h3 import MINIMAX_H3_IMAGE_NAME

        if platform.system() != "Linux" or not has_cuda_device():
            raise ValueError(
                "MiniMax-H3-Image with SGLang requires Linux and a CUDA GPU"
            )
        libc, libc_version = platform.libc_ver()
        # SGLang 1.0.0 publishes manylinux_2_34 wheels for these two architectures.
        if (
            platform.machine().lower() not in ("x86_64", "aarch64")
            or libc != "glibc"
            or Version(libc_version) < Version("2.34")
        ):
            raise ValueError(
                "MiniMax-H3-Image with SGLang requires Linux x86-64 or ARM64 "
                "with glibc 2.34 or newer"
            )
        version = get_model_python_version(
            python_executable, model_name=MINIMAX_H3_IMAGE_NAME
        )
        if not (3, 11) <= version <= (3, 13):
            raise ValueError(
                "MiniMax-H3-Image with SGLang requires Python 3.11 through 3.13 "
                f"(found {version[0]}.{version[1]})"
            )

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        if platform.system() != "Linux":
            return False
        if not has_cuda_device():
            return False
        return model_family.model_name in SGLANG_SUPPORTED_IMAGE_MODELS


class TransformersMinerUImageModel(Mineru2_5Model, ImageEngineModel):
    required_libs = ("torch", "transformers")

    @classmethod
    def match(cls, model_family):
        return model_family.model_name == "MinerU2.5"


class VLLMMinerUImageModel(Mineru2_5Model, ImageEngineModel):
    required_libs = ("vllm",)

    @classmethod
    def match(cls, model_family):
        return (
            platform.system() == "Linux"
            and has_cuda_device()
            and model_family.model_name == "MinerU2.5"
        )


def register_builtin_image_engines() -> None:
    SUPPORTED_ENGINES["diffusers"] = [
        MiniMaxH3DiffusersImageModel,
        Flux3ImageModel,
        Ideogram46DiffusersImageModel,
        DreamLite2DiffusersImageModel,
        HiDreamO1ImageModel,
        MingImageEngineModel,
        MOSSDiffusersImageModel,
        Fibo2DiffusersImageModel,
        DiffusersImageModel,
    ]
    SUPPORTED_ENGINES["transformers"] = [
        TransformersSenseNovaU1ImageModel,
        TransformersMinerUImageModel,
        TransformersIrisImageModel,
    ]
    SUPPORTED_ENGINES["vLLM"] = [
        VLLMImageModel,
        VLLMMinerUImageModel,
    ]
    SUPPORTED_ENGINES["SGLang"] = [SGLangImageModel]
