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

import importlib.util
import json
import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Tuple, Union

from packaging.version import Version

from ...utils import get_model_python_version
from ..utils import has_cuda_device, virtual_env_allows_missing_engine
from .ace_music import AceMusicModel
from .ace_music_cache import FAMILY as ACE_MUSIC_FAMILY
from .ace_step import AceStepModel, is_ace_step_python_supported
from .audio8_tts import Audio8TTSModel
from .audio8_tts_sglang import SGLangOmniAudio8TTSModel
from .breeze_tts import BreezeTTS2Model
from .cohere_transcribe import FAMILY as COHERE_TRANSCRIBE_FAMILY
from .cohere_transcribe import TransformersCohereTranscribeModel
from .cohere_transcribe_vllm import VLLMCohereTranscribeModel
from .confucius4_r2t2 import LlamaR2T2AudioModel, VLLMR2T2AudioModel
from .dots_tts import DotsTTSEditModel, is_dots_tts_python_supported
from .engine_family import SUPPORTED_ENGINES, AudioEngineModel
from .f5tts import F5TTSModel
from .f5tts_mlx import F5TTSMLXModel
from .fireredasr2 import FireRedASR2Model
from .fish_speech import FishSpeechModel
from .funasr import FunASRModel
from .groovamusic import GroovaMusicModel
from .irodori_tts import IrodoriTTSModel
from .kokoro import KokoroModel
from .kokoro_mlx import KokoroMLXModel
from .melotts import MeloTTSModel
from .ming_tts import MingTTSModel
from .minimax_music3 import MiniMaxMusic3Model
from .minimax_music3_mlx import MLXMiniMaxMusic3Model
from .mlx_audio import MLXAudioSTTModel, MLXAudioTTSModel
from .moss_transcribe_diarize import MossTranscribeDiarizeModel
from .moss_transcribe_diarize_sglang import (
    SGLANG_OMNI_CUDA_REQUIREMENT,
    SGLangOmniMossTranscribeDiarizeModel,
    supports_sglang_omni_cuda_version,
)
from .moss_transcribe_diarize_vllm import VLLMMossTranscribeDiarizeModel
from .qwen3_asr import Qwen3ASRModel
from .qwen3_tts import Qwen3TTSModel
from .vibevoice_asr_streaming import VibeVoiceASRStreamingModel
from .vllm import VLLMQwen3ASRAudioModel
from .vllm_omni import VLLMQwen3TTSAudioModel
from .voxcpm import VoxCPMModel
from .whisper import WhisperModel
from .whisper_mlx import WhisperMLXModel
from .yue2 import YuE2Model, _ensure_vendored_source_path
from .zonos3_mini_ggml import GGMLZonos3MiniModel
from .zonos3_mini_mlx import MLXZonos3MiniModel
from .zonos3_mini_sglang import SGLangOmniZonos3MiniModel
from .zonos3_mini_transformers import TransformersZonos3MiniModel
from .zonos3_small_cache import FAMILY as ZONOS3_SMALL_FAMILY
from .zonos3_small_ggml import GGMLZonos3SmallModel
from .zonos3_small_native import NativeZonos3SmallModel
from .zonos3_small_sglang import SGLangOmniZonos3SmallModel
from .zonos3_small_transformers import TransformersZonos3SmallModel

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2


WHISPER_MLX_MODEL_NAMES = {
    "whisper-tiny",
    "whisper-tiny.en",
    "whisper-base",
    "whisper-base.en",
    "whisper-small",
    "whisper-small.en",
    "whisper-medium",
    "whisper-medium.en",
    "whisper-large-v3",
    "whisper-large-v3-turbo",
}

MLX_AUDIO_STT_MODEL_NAMES = {
    "SenseVoiceSmall",
    "Fun-ASR-Nano-2512",
    "Qwen3-ASR-0.6B",
    "Qwen3-ASR-1.7B",
}

MLX_AUDIO_TTS_MODEL_NAMES = {
    "Breeze-TTS-2",
    "FishAudio-S2-Pro",
    "Irodori-TTS-v4.1-Small",
    "MeloTTS-English",
    "MeloTTS-English-v3",
    "Qwen3-TTS-12Hz-0.6B-Base",
    "Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "VoxCPM2",
}


def _is_engine(model_family: "AudioModelFamilyV2", engine: str) -> bool:
    return (getattr(model_family, "engine", "") or "").lower() == engine.lower()


def _is_engine_or_unspecified(model_family: "AudioModelFamilyV2", engine: str) -> bool:
    configured_engine = getattr(model_family, "engine", "") or ""
    return not configured_engine or configured_engine.lower() == engine.lower()


class TransformersQwen3ASRAudioModel(Qwen3ASRModel, AudioEngineModel):
    required_libs = ("qwen_asr",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "qwen3_asr" and _is_engine_or_unspecified(
            model_family, "transformers"
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.match(model_family)


class TransformersCohereTranscribeAudioModel(
    TransformersCohereTranscribeModel, AudioEngineModel
):
    required_libs = ("torch", "transformers", "torchaudio")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == COHERE_TRANSCRIBE_FAMILY and _is_engine(
            model_family, "transformers"
        )


def _check_moss_transcribe_diarize_python(
    model_engine: str, python_executable: Optional[str]
) -> None:
    if model_engine == "vLLM":
        upper, supported = (3, 15), "3.11 through 3.14"
    elif model_engine == "SGLang-Omni":
        upper, supported = (3, 13), "3.11 or 3.12"
    else:
        return
    version = get_model_python_version(
        python_executable, model_name="MOSS-Transcribe-Diarize"
    )
    if not (3, 11) <= version < upper:
        raise ValueError(
            f"MOSS-Transcribe-Diarize {model_engine} requires Python {supported}."
        )


class _VersionedAudioEngine(AudioEngineModel):
    runtime_name: str
    engine_name: str
    versioned_distribution: str
    requires_ffmpeg = False
    requires_cuda_13 = False
    _missing_ffmpeg: str
    _check_virtualenv_python: Optional[Callable[[str, Optional[str]], None]] = None
    required_module_file: Optional[str] = None

    @classmethod
    def check_lib(
        cls, *, ffmpeg_path: Optional[str] = None
    ) -> Union[bool, Tuple[bool, str]]:
        available = super().check_lib()
        if available is not True:
            return available
        if not cls._has_ffmpeg(ffmpeg_path):
            return False, cls._missing_ffmpeg
        origin = None
        if cls.required_module_file:
            origin = getattr(
                importlib.util.find_spec(cls.versioned_distribution), "origin", None
            )
        return cls._check_runtime(None, origin)

    @classmethod
    def _check_runtime(
        cls, installed: Optional[str], origin: Optional[str]
    ) -> Union[bool, Tuple[bool, str]]:
        runtime = cls._check_runtime_version(installed)
        # Looking up a dotted spec with importlib imports its parent packages.
        # Inspect the actual module path without importing torch or transformers.
        if runtime is True and cls.required_module_file:
            if (
                not origin
                or not (Path(origin).parent / cls.required_module_file).is_file()
            ):
                return (
                    False,
                    f"{cls.runtime_name} requires {cls.versioned_distribution}/"
                    f"{cls.required_module_file}. Enable the model virtual environment.",
                )
        return runtime

    @classmethod
    def _has_ffmpeg(cls, path: Optional[str]) -> bool:
        return not cls.requires_ffmpeg or shutil.which("ffmpeg", path=path) is not None

    @staticmethod
    def _check_runtime_version(
        installed_version: Optional[str] = None,
    ) -> Union[bool, Tuple[bool, str]]:
        raise NotImplementedError

    @classmethod
    def _check_selected_runtime(
        cls, python_executable: str, env: Mapping[str, str]
    ) -> Union[bool, Tuple[bool, str]]:
        # The selected interpreter must load its normal site configuration.
        # Avoid importing engines. Only SGLang-Omni needs PyTorch's CUDA build.
        probe = """
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

distribution, probe_cuda, *modules = sys.argv[1:]
missing = next((name for name in modules if find_spec(name) is None), None)
installed = None
if missing is None:
    try:
        installed = version(distribution)
    except PackageNotFoundError:
        missing = distribution
cuda_version = None
if missing is None and probe_cuda == "1":
    import torch

    cuda_version = torch.version.cuda
origin = find_spec(distribution).origin if not missing and distribution in modules else None
print(json.dumps([missing, installed, cuda_version, origin]))
"""
        try:
            result = subprocess.run(
                [
                    python_executable,
                    "-c",
                    probe,
                    cls.versioned_distribution,
                    "1" if cls.requires_cuda_13 else "0",
                    *cls.required_libs,
                ],
                env=env,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            missing, installed, cuda_version, origin = json.loads(
                result.stdout.splitlines()[-1]
            )
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            raise ValueError(
                f"Cannot inspect {cls.runtime_name} {cls.engine_name} dependencies "
                f"in {python_executable!r}."
            ) from exc
        if missing is not None:
            return (
                False,
                f"Library '{missing}' is not installed in {python_executable!r}.",
            )
        runtime = cls._check_runtime(installed, origin)
        if (
            runtime is True
            and cls.requires_cuda_13
            and not supports_sglang_omni_cuda_version(cuda_version)
        ):
            return False, SGLANG_OMNI_CUDA_REQUIREMENT
        return runtime

    @classmethod
    def check_launch(
        cls,
        enable_virtual_env: bool,
        python_executable: Optional[str],
        model_env: Optional[Mapping[str, str]],
    ) -> None:
        if model_env is None and python_executable is not None:
            from ...core.utils import build_subpool_envs_for_python

            model_env = build_subpool_envs_for_python({}, python_executable)
        env = {**os.environ, **(model_env or {})}
        ffmpeg_path = env.get("PATH")
        if not enable_virtual_env and python_executable is None:
            runtime = cls.check_lib(ffmpeg_path=ffmpeg_path)
        else:
            if not cls._has_ffmpeg(ffmpeg_path):
                raise ValueError(cls._missing_ffmpeg)
            if enable_virtual_env:
                if cls._check_virtualenv_python is not None:
                    cls._check_virtualenv_python(cls.engine_name, python_executable)
                return
            assert python_executable is not None
            runtime = cls._check_selected_runtime(python_executable, env)
        if runtime is not True:
            raise ValueError(
                runtime[1]
                if isinstance(runtime, tuple)
                else f"Engine {cls.engine_name} library could not be loaded."
            )


class VLLMCohereTranscribeAudioModel(VLLMCohereTranscribeModel, _VersionedAudioEngine):
    runtime_name = "Cohere Transcribe 2"
    engine_name = "vLLM"
    versioned_distribution = "vllm"
    required_libs = ("vllm", "transformers")
    requires_ffmpeg = True
    _missing_ffmpeg = "Cohere Transcribe 2 requires the ffmpeg executable."
    _check_runtime_version = staticmethod(VLLMCohereTranscribeModel.check_vllm_version)

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return False, "Cohere Transcribe 2 vLLM requires Linux with NVIDIA CUDA."
        return True

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(model_family) and cls.check_host() is True

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == COHERE_TRANSCRIBE_FAMILY and _is_engine(
            model_family, "vLLM"
        )


class MossTranscribeDiarizeAudioEngine(_VersionedAudioEngine):
    runtime_name = "MOSS-Transcribe-Diarize"
    _missing_ffmpeg = "MOSS-Transcribe-Diarize requires the ffmpeg executable."
    _check_virtualenv_python = staticmethod(_check_moss_transcribe_diarize_python)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_family == "moss_transcribe_diarize"
            and model_family.model_format == "pytorch"
        )


class TransformersMossTranscribeDiarizeAudioModel(
    MossTranscribeDiarizeModel, MossTranscribeDiarizeAudioEngine
):
    engine_name = "transformers"
    required_libs = ("torch", "transformers")
    versioned_distribution = "transformers"
    requires_ffmpeg = True
    _check_runtime_version = staticmethod(
        MossTranscribeDiarizeModel.check_transformers_version
    )


class _CUDAMossTranscribeDiarizeAudioEngine(MossTranscribeDiarizeAudioEngine):
    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return (
                False,
                f"MOSS-Transcribe-Diarize {cls.engine_name} requires Linux with NVIDIA CUDA.",
            )
        return True


class VLLMMossTranscribeDiarizeAudioModel(
    VLLMMossTranscribeDiarizeModel, _CUDAMossTranscribeDiarizeAudioEngine
):
    engine_name = "vLLM"
    required_libs = ("vllm", "transformers")
    versioned_distribution = "vllm"
    requires_ffmpeg = True
    _check_runtime_version = staticmethod(
        VLLMMossTranscribeDiarizeModel.check_vllm_version
    )


class SGLangOmniMossTranscribeDiarizeAudioModel(
    SGLangOmniMossTranscribeDiarizeModel, _CUDAMossTranscribeDiarizeAudioEngine
):
    engine_name = "SGLang-Omni"
    required_libs = ("torch", "sglang", "sglang_omni", "transformers")
    versioned_distribution = "sglang-omni"
    requires_cuda_13 = True

    @staticmethod
    def _check_runtime_version(
        installed_version: Optional[str] = None,
    ) -> Union[bool, Tuple[bool, str]]:
        if installed_version is None:
            try:
                installed_version = metadata.version("sglang-omni")
            except metadata.PackageNotFoundError:
                return False, "Library 'sglang-omni' is not installed."
        if Version(installed_version) < Version("0.2.0"):
            return False, "MOSS-Transcribe-Diarize requires sglang-omni>=0.2.0."
        return True

    @classmethod
    def check_lib(
        cls, *, ffmpeg_path: Optional[str] = None
    ) -> Union[bool, Tuple[bool, str]]:
        available = super().check_lib(ffmpeg_path=ffmpeg_path)
        if available is not True:
            return available
        from xoscar.virtualenv.platform import get_cuda_version

        if not supports_sglang_omni_cuda_version(get_cuda_version()):
            return False, SGLANG_OMNI_CUDA_REQUIREMENT
        return True


class TransformersWhisperAudioModel(WhisperModel, AudioEngineModel):
    required_libs = ("transformers",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "whisper" and _is_engine(
            model_family, "transformers"
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "whisper"


class PyTorchF5TTSAudioModel(F5TTSModel, AudioEngineModel):
    required_libs = ("torch", "torchdiffeq", "x_transformers", "vocos")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "F5-TTS" and _is_engine(
            model_family, "PyTorch"
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name == "F5-TTS"


class PyTorchKokoroAudioModel(KokoroModel, AudioEngineModel):
    required_libs = ("torch", "kokoro")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "Kokoro" and _is_engine(
            model_family, "PyTorch"
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name == "Kokoro-82M"


class PyTorchFishAudioModel(FishSpeechModel, AudioEngineModel):
    required_libs = ("torch",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name == "FishAudio-S2-Pro"
            and model_family.model_family == "FishAudio"
            and _is_engine_or_unspecified(model_family, "PyTorch")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name == "FishAudio-S2-Pro"
            and model_family.model_family == "FishAudio"
        )


class PyTorchBreezeAudioModel(BreezeTTS2Model, AudioEngineModel):
    required_libs = ("torch",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(
            model_family
        ) and _is_engine_or_unspecified(model_family, "PyTorch")

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name == "Breeze-TTS-2"
            and model_family.model_family == "Breeze-TTS-2"
        )


class PyTorchDotsTTSEditAudioModel(DotsTTSEditModel, AudioEngineModel):
    required_libs = (
        "torch",
        "transformers",
        "torchaudio",
        "soundfile",
        "numpy",
        "huggingface_hub",
        "loguru",
        "langcodes",
        "einops",
        "librosa",
        "pydantic",
        "safetensors",
        "torchdiffeq",
        "lingua",
        "tn",
    )

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if not is_dots_tts_python_supported():
            return False, cls.PYTHON_VERSION_ERROR
        return True

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(
            model_family
        ) and _is_engine_or_unspecified(model_family, "PyTorch")

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "dots_tts_edit"


class TransformersAudio8TTSAudioModel(Audio8TTSModel, AudioEngineModel):
    required_libs = ("torch", "transformers", "torchaudio", "soundfile")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(
            model_family
        ) and _is_engine_or_unspecified(model_family, "transformers")

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "audio8_tts"


class SGLangOmniAudio8TTSAudioModel(SGLangOmniAudio8TTSModel, AudioEngineModel):
    required_libs = ("torch", "transformers", "sglang", "sglang_omni")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Linux"
            and has_cuda_device()
            and cls.is_model_family_supported(model_family)
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "audio8_tts"


class PyTorchMingTTSAudioModel(MingTTSModel, AudioEngineModel):
    required_libs = ("torch",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(
            model_family
        ) and _is_engine_or_unspecified(model_family, "PyTorch")

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "Ming-3.0-tts"


class PyTorchIrodoriAudioModel(IrodoriTTSModel, AudioEngineModel):
    required_libs = ("torch",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(
            model_family
        ) and _is_engine_or_unspecified(model_family, "PyTorch")

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name == "Irodori-TTS-v4.1-Small"
            and model_family.model_family == "Irodori-TTS"
        )


class PyTorchFunASRAudioModel(FunASRModel, AudioEngineModel):
    required_libs = ("funasr",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name in MLX_AUDIO_STT_MODEL_NAMES
            and model_family.model_family == "funasr"
            and _is_engine_or_unspecified(model_family, "PyTorch")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name in MLX_AUDIO_STT_MODEL_NAMES
            and model_family.model_family == "funasr"
        )


class PyTorchVibeVoiceASRStreamingAudioModel(
    VibeVoiceASRStreamingModel, _VersionedAudioEngine
):
    runtime_name = "VibeVoice-ASR-Streaming"
    engine_name = "PyTorch"
    versioned_distribution = "transformers"
    required_libs = ("torch", "transformers", "accelerate", "soxr")
    required_module_file = "models/qwen2/tokenization_qwen2_fast.py"

    @staticmethod
    def _check_runtime_version(
        installed_version: Optional[str] = None,
    ) -> Union[bool, Tuple[bool, str]]:
        # The adapter uses from_pretrained(dtype=...) and the Qwen2 fast
        # tokenizer module, which was removed in Transformers 5.
        if installed_version is None:
            try:
                installed_version = metadata.version("transformers")
            except metadata.PackageNotFoundError:
                return False, "Library 'transformers' is not installed."
        if not Version("4.57") <= Version(installed_version) < Version("5"):
            return (
                False,
                "VibeVoice-ASR-Streaming requires transformers>=4.57,<5 "
                f"(found {installed_version}). Enable the model virtual environment "
                "or install transformers==4.57.6.",
            )
        return True

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_family == "vibevoice_asr_streaming"
            and _is_engine_or_unspecified(model_family, "PyTorch")
        )


class PyTorchFireRedASR2AudioModel(FireRedASR2Model, AudioEngineModel):
    required_libs = (
        "kaldiio",
        "kaldi_native_fbank",
        "sentencepiece",
        "torchaudio",
        "imageio_ffmpeg",
    )

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "fireredasr2" and _is_engine_or_unspecified(
            model_family, "PyTorch"
        )


class PyTorchQwen3TTSAudioModel(Qwen3TTSModel, AudioEngineModel):
    required_libs = ("qwen_tts",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name in MLX_AUDIO_TTS_MODEL_NAMES
            and model_family.model_family == "qwen3_tts"
            and _is_engine_or_unspecified(model_family, "PyTorch")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name in MLX_AUDIO_TTS_MODEL_NAMES
            and model_family.model_family == "qwen3_tts"
        )


class PyTorchMeloTTSAudioModel(MeloTTSModel, AudioEngineModel):
    required_libs = ("torch", "melo")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name in MLX_AUDIO_TTS_MODEL_NAMES
            and model_family.model_family == "MeloTTS"
            and _is_engine_or_unspecified(model_family, "PyTorch")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            model_family.model_name in MLX_AUDIO_TTS_MODEL_NAMES
            and model_family.model_family == "MeloTTS"
        )


class PyTorchVoxCPMAudioModel(VoxCPMModel, AudioEngineModel):
    required_libs = ("voxcpm",)

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name == "VoxCPM2" and _is_engine_or_unspecified(
            model_family, "PyTorch"
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name == "VoxCPM2"


class _AceMusicAudioEngine(AceMusicModel, AudioEngineModel):
    engine_name: str
    required_libs: Tuple[str, ...] = (
        "py3langid",
        "loguru",
        "yaml",
        "scipy",
        "torch",
        "transformers",
        "av",
        "soundfile",
    )

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return False, "ACE-Music-V1-Flash requires Linux with NVIDIA CUDA."
        return True

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == ACE_MUSIC_FAMILY and _is_engine(
            model_family, cls.engine_name
        )


class PyTorchAceMusicAudioModel(_AceMusicAudioEngine):
    engine_name = "PyTorch"
    lm_backend = "transformers"


class VLLMAceMusicAudioModel(_AceMusicAudioEngine):
    engine_name = "vLLM"
    lm_backend = "vllm"
    required_libs = _AceMusicAudioEngine.required_libs + ("vllm",)


class PyTorchAceStepAudioModel(AceStepModel, AudioEngineModel):
    required_libs = ("acestep",)

    @classmethod
    def check_lib(cls):
        if not is_ace_step_python_supported():
            return False, "ACE-Step 1.5 requires Python 3.11 or 3.12"
        if virtual_env_allows_missing_engine():
            return True
        return super().check_lib()

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "ace_step_1_5"


class _GroovaMusicAudioEngine(GroovaMusicModel, AudioEngineModel):
    engine_name: str
    required_libs: Tuple[str, ...] = (
        "torch",
        "transformers",
        "tokenizers",
        "safetensors",
        "einops",
        "av",
    )

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return False, "GroovaMusic requires Linux with NVIDIA CUDA."
        return True

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "groovamusic" and _is_engine(
            model_family, cls.engine_name
        )


class PyTorchGroovaMusicAudioModel(_GroovaMusicAudioEngine):
    engine_name = "PyTorch"
    backend = "native"


class SGLangGroovaMusicAudioModel(_GroovaMusicAudioEngine):
    engine_name = "SGLang"
    backend = "sglang"
    required_libs = _GroovaMusicAudioEngine.required_libs + ("sglang", "flash_attn")


class PyTorchYuE2AudioModel(YuE2Model, AudioEngineModel):
    required_libs = ("yue2",)

    @classmethod
    def check_lib(cls):
        if virtual_env_allows_missing_engine():
            return True
        _ensure_vendored_source_path()
        return super().check_lib()

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return has_cuda_device() and model_family.model_family == "yue2"


class MLXWhisperAudioModel(WhisperMLXModel, AudioEngineModel):
    required_libs = ("mlx",)

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        if importlib.util.find_spec("mlx") is None:
            return False, "Library 'mlx' is not installed"
        if (
            importlib.util.find_spec("lightning_whisper_mlx") is None
            and importlib.util.find_spec("mlx_whisper") is None
        ):
            return (
                False,
                "Neither 'lightning_whisper_mlx' nor 'mlx_whisper' is installed",
            )
        return True

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Darwin"
            and platform.processor() == "arm"
            and model_family.model_name in WHISPER_MLX_MODEL_NAMES
            and _is_engine(model_family, "MLX")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name in WHISPER_MLX_MODEL_NAMES


class MLXF5TTSAudioModel(F5TTSMLXModel, AudioEngineModel):
    required_libs = ("mlx", "f5_tts_mlx", "vocos_mlx")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Darwin"
            and platform.processor() == "arm"
            and model_family.model_family == "F5-TTS-MLX"
            and _is_engine(model_family, "MLX")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name == "F5-TTS"


class MLXKokoroAudioModel(KokoroMLXModel, AudioEngineModel):
    required_libs = ("mlx", "mlx_audio")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Darwin"
            and platform.processor() == "arm"
            and model_family.model_family == "Kokoro-MLX"
            and _is_engine(model_family, "MLX")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name == "Kokoro-82M"


class MLXAudioSTTEngineModel(MLXAudioSTTModel, AudioEngineModel):
    required_libs = ("mlx", "mlx_audio")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Darwin"
            and platform.processor() == "arm"
            and model_family.model_name in MLX_AUDIO_STT_MODEL_NAMES
            and _is_engine(model_family, "MLX")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name in MLX_AUDIO_STT_MODEL_NAMES


class MLXAudioTTSEngineModel(MLXAudioTTSModel, AudioEngineModel):
    required_libs = ("mlx", "mlx_audio")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Darwin"
            and platform.processor() == "arm"
            and model_family.model_name in MLX_AUDIO_TTS_MODEL_NAMES
            and _is_engine(model_family, "MLX")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_name in MLX_AUDIO_TTS_MODEL_NAMES


class MLXMiniMaxMusic3AudioModel(MLXMiniMaxMusic3Model, AudioEngineModel):
    required_libs = ("mlx", "mlx_audio")

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            platform.system() == "Darwin"
            and platform.processor() == "arm"
            and cls.is_model_family_supported(model_family)
            and _is_engine(model_family, "MLX")
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "minimax_music3"


class DiffusersMiniMaxMusic3AudioModel(MiniMaxMusic3Model, AudioEngineModel):
    required_libs = ("diffusers",)

    @classmethod
    def check_lib(cls):
        if virtual_env_allows_missing_engine():
            return True
        return super().check_lib()

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return (
            has_cuda_device()
            and model_family.model_family == "minimax_music3"
            and _is_engine_or_unspecified(model_family, "diffusers")
        )


class _Zonos3MiniAudioEngine(AudioEngineModel):
    engine_name: str

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(model_family) and _is_engine(
            model_family, cls.engine_name
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == "zonos3_mini"


class TransformersZonos3MiniAudioModel(
    TransformersZonos3MiniModel, _Zonos3MiniAudioEngine
):
    engine_name = "transformers"
    required_libs = ("torch", "transformers", "soundfile", "numpy")


class SGLangOmniZonos3MiniAudioModel(SGLangOmniZonos3MiniModel, _Zonos3MiniAudioEngine):
    engine_name = "SGLang-Omni"
    required_libs = ("torch", "sglang", "sglang_omni", "soundfile", "numpy")

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return False, "ZONOS3-Mini SGLang-Omni requires Linux with NVIDIA CUDA."
        return True


class MLXZonos3MiniAudioModel(MLXZonos3MiniModel, _Zonos3MiniAudioEngine):
    engine_name = "MLX"

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.check_host() is True and super().match(model_family)

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return False, "ZONOS3-Mini MLX requires Apple Silicon."
        return True


class GGMLZonos3MiniAudioModel(GGMLZonos3MiniModel, _Zonos3MiniAudioEngine):
    engine_name = "GGML"


class _Zonos3SmallAudioEngine(AudioEngineModel):
    engine_name: str

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        return cls.is_model_family_supported(model_family) and _is_engine(
            model_family, cls.engine_name
        )

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        return model_family.model_family == ZONOS3_SMALL_FAMILY


class TransformersZonos3SmallAudioModel(
    TransformersZonos3SmallModel, _Zonos3SmallAudioEngine
):
    engine_name = "transformers"
    required_libs = ("torch", "transformers", "soundfile", "numpy")


class PyTorchZonos3SmallAudioModel(NativeZonos3SmallModel, _Zonos3SmallAudioEngine):
    engine_name = "PyTorch"

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return (
                False,
                "ZONOS3-Small PyTorch (zonos3-serve) requires Linux with NVIDIA CUDA.",
            )
        return True


class SGLangOmniZonos3SmallAudioModel(
    SGLangOmniZonos3SmallModel, _Zonos3SmallAudioEngine
):
    engine_name = "SGLang-Omni"
    required_libs = ("torch", "sglang", "sglang_omni", "soundfile", "numpy")

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return False, "ZONOS3-Small SGLang-Omni requires Linux with NVIDIA CUDA."
        return True


class GGMLZonos3SmallAudioModel(GGMLZonos3SmallModel, _Zonos3SmallAudioEngine):
    engine_name = "GGML"
    required_libs = ("soundfile", "numpy", "httpx")

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if cls._find_server() is None:
            return False, cls._missing_executable()
        return True


def register_builtin_audio_engines() -> None:
    # the first registered engine is the default one for a model
    SUPPORTED_ENGINES["transformers"] = [
        TransformersQwen3ASRAudioModel,
        TransformersCohereTranscribeAudioModel,
        TransformersWhisperAudioModel,
        TransformersMossTranscribeDiarizeAudioModel,
        TransformersAudio8TTSAudioModel,
        TransformersZonos3MiniAudioModel,
        TransformersZonos3SmallAudioModel,
    ]
    SUPPORTED_ENGINES["SGLang-Omni"] = [
        SGLangOmniAudio8TTSAudioModel,
        SGLangOmniMossTranscribeDiarizeAudioModel,
        SGLangOmniZonos3MiniAudioModel,
        SGLangOmniZonos3SmallAudioModel,
    ]
    SUPPORTED_ENGINES["PyTorch"] = [
        PyTorchAceMusicAudioModel,
        PyTorchAceStepAudioModel,
        PyTorchGroovaMusicAudioModel,
        PyTorchYuE2AudioModel,
        PyTorchF5TTSAudioModel,
        PyTorchKokoroAudioModel,
        PyTorchFishAudioModel,
        PyTorchBreezeAudioModel,
        PyTorchDotsTTSEditAudioModel,
        PyTorchMingTTSAudioModel,
        PyTorchIrodoriAudioModel,
        PyTorchFunASRAudioModel,
        PyTorchVibeVoiceASRStreamingAudioModel,
        PyTorchFireRedASR2AudioModel,
        PyTorchQwen3TTSAudioModel,
        PyTorchMeloTTSAudioModel,
        PyTorchVoxCPMAudioModel,
        PyTorchZonos3SmallAudioModel,
    ]
    SUPPORTED_ENGINES["SGLang"] = [SGLangGroovaMusicAudioModel]
    SUPPORTED_ENGINES["llama.cpp"] = [LlamaR2T2AudioModel]
    SUPPORTED_ENGINES["vLLM"] = [
        VLLMAceMusicAudioModel,
        VLLMR2T2AudioModel,
        VLLMQwen3ASRAudioModel,
        VLLMCohereTranscribeAudioModel,
        VLLMQwen3TTSAudioModel,
        VLLMMossTranscribeDiarizeAudioModel,
    ]
    SUPPORTED_ENGINES["MLX"] = [
        MLXWhisperAudioModel,
        MLXF5TTSAudioModel,
        MLXKokoroAudioModel,
        MLXAudioSTTEngineModel,
        MLXAudioTTSEngineModel,
        MLXMiniMaxMusic3AudioModel,
        MLXZonos3MiniAudioModel,
    ]
    SUPPORTED_ENGINES["GGML"] = [
        GGMLZonos3MiniAudioModel,
        GGMLZonos3SmallAudioModel,
    ]
    SUPPORTED_ENGINES["diffusers"] = [DiffusersMiniMaxMusic3AudioModel]
