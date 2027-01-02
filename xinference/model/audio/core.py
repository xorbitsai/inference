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
from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Type, Union

from ...utils import get_model_python_version
from ..core import CacheableModelSpec, VirtualEnvSettings
from ..utils import ModelInstanceInfoMixin
from .ace_music_cache import FAMILY as ACE_MUSIC_FAMILY
from .ace_music_cache import AceMusicCacheManager
from .zonos3_small_cache import FAMILY as ZONOS3_SMALL_FAMILY
from .zonos3_small_cache import Zonos3SmallCacheManager, default_quantization_for_engine

if TYPE_CHECKING:
    from ..cache_manager import CacheManager
    from .ace_step import AceStepModel
    from .audio8_tts import Audio8TTSModel
    from .auk import AukModel
    from .breeze_tts import BreezeTTS2Model
    from .chattts import ChatTTSModel
    from .confucius4_tts import Confucius4TTSModel
    from .cosyvoice import CosyVoiceModel
    from .dots_tts import DotsTTSEditModel
    from .engine_family import AudioEngineModel
    from .f5tts import F5TTSModel
    from .f5tts_mlx import F5TTSMLXModel
    from .fireredtts3 import FireRedTTS3Model
    from .fish_speech import FishSpeechModel
    from .funasr import FunASRModel
    from .indextts2 import Indextts2
    from .irodori_tts import IrodoriTTSModel
    from .kokoro import KokoroModel
    from .kokoro_mlx import KokoroMLXModel
    from .kokoro_zh import KokoroZHModel
    from .megatts import MegaTTSModel
    from .melotts import MeloTTSModel
    from .ming_tts import MingTTSModel
    from .minimax_music3 import MiniMaxMusic3Model
    from .mlx_audio import MLXAudioSTTModel, MLXAudioTTSModel
    from .qwen3_asr import Qwen3ASRModel
    from .qwen3_tts import Qwen3TTSModel
    from .speaker_embedding import ModelScopeSpeakerEmbeddingModel
    from .voxcpm import VoxCPMModel
    from .whisper import WhisperModel
    from .whisper_mlx import WhisperMLXModel
    from .yue2 import YuE2Model

logger = logging.getLogger(__name__)

LEGACY_AUDIO_MODEL_ALIASES = {
    "whisper-tiny-mlx": ("whisper-tiny", "MLX"),
    "whisper-tiny.en-mlx": ("whisper-tiny.en", "MLX"),
    "whisper-base-mlx": ("whisper-base", "MLX"),
    "whisper-base.en-mlx": ("whisper-base.en", "MLX"),
    "whisper-small-mlx": ("whisper-small", "MLX"),
    "whisper-small.en-mlx": ("whisper-small.en", "MLX"),
    "whisper-medium-mlx": ("whisper-medium", "MLX"),
    "whisper-medium.en-mlx": ("whisper-medium.en", "MLX"),
    "whisper-large-v3-mlx": ("whisper-large-v3", "MLX"),
    "whisper-large-v3-turbo-mlx": ("whisper-large-v3-turbo", "MLX"),
    "F5-TTS-MLX": ("F5-TTS", "MLX"),
    "Kokoro-82M-MLX": ("Kokoro-82M", "MLX"),
}

# Init when registering all the builtin models.
AUDIO_MODEL_DESCRIPTIONS: Dict[str, List[Dict]] = defaultdict(list)


def get_audio_model_descriptions():
    import copy

    return copy.deepcopy(AUDIO_MODEL_DESCRIPTIONS)


class AudioModelFamilyV2(CacheableModelSpec, ModelInstanceInfoMixin):
    version: Literal[2]
    model_family: str
    model_name: str
    model_id: str
    model_revision: Optional[str]
    multilingual: bool
    language: Optional[str]
    model_lang: Optional[List[str]]
    model_ability: Optional[List[str]]
    default_model_config: Optional[Dict[str, Any]]
    default_transcription_config: Optional[Dict[str, Any]]
    engine: Optional[str]
    model_format: Optional[str]
    quantization: Optional[str]
    cache_name: Optional[str]
    virtualenv: Optional[VirtualEnvSettings]

    class Config:
        extra = "allow"

    def to_description(self):
        return {
            "model_type": "audio",
            "address": getattr(self, "address", None),
            "accelerators": getattr(self, "accelerators", None),
            "model_name": self.model_name,
            "model_lang": self.model_lang or [],
            "model_family": self.model_family,
            "model_revision": self.model_revision,
            "model_ability": self.model_ability,
            "model_engine": getattr(self, "model_engine", None),
            "quantization": self.quantization or "none",
        }

    def to_version_info(self):
        cache_manager = get_audio_cache_manager(self)

        return {
            "model_version": self.cache_name or self.model_name,
            "model_file_location": cache_manager.get_cache_dir(),
            "cache_status": cache_manager.get_cache_status(),
        }


def get_audio_cache_manager(model_family: AudioModelFamilyV2) -> CacheManager:
    from ..cache_manager import CacheManager
    from .confucius4_r2t2_cache import GGUF_MODEL, R2T2GGUFCacheManager

    if getattr(model_family, "model_family", None) == ACE_MUSIC_FAMILY:
        return AceMusicCacheManager(model_family)
    if getattr(model_family, "model_family", None) == ZONOS3_SMALL_FAMILY:
        return Zonos3SmallCacheManager(model_family)
    if model_family.model_name == GGUF_MODEL:
        return R2T2GGUFCacheManager(model_family)
    return CacheManager(model_family)


def resolve_audio_model_name_and_engine(
    model_name: str,
    model_engine: Optional[str] = None,
    use_default_engine: bool = False,
) -> tuple[str, Optional[str]]:
    """Resolve retired MLX model names to the canonical model plus engine."""

    alias = LEGACY_AUDIO_MODEL_ALIASES.get(model_name)
    if alias is not None:
        canonical_name, alias_engine = alias
        if model_engine is not None and model_engine.lower() != alias_engine.lower():
            raise ValueError(
                f"Legacy audio model name {model_name} selects engine {alias_engine}; "
                f"it cannot be launched with engine {model_engine}."
            )
        model_name, model_engine = canonical_name, alias_engine

    if use_default_engine or model_engine is not None:
        from .engine_family import AUDIO_ENGINES

        available_engines = AUDIO_ENGINES.get(model_name)
        if available_engines and model_engine is None:
            model_engine = next(iter(available_engines))
        elif available_engines and model_engine is not None:
            model_engine = next(
                (
                    engine
                    for engine in available_engines
                    if engine.lower() == model_engine.lower()
                ),
                model_engine,
            )
    return model_name, model_engine


def generate_audio_description(
    audio_model: AudioModelFamilyV2,
) -> Dict[str, List[Dict]]:
    res = defaultdict(list)
    res[audio_model.model_name].append(audio_model.to_version_info())
    return res


def match_audio(
    model_name: str,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ] = None,
    model_engine: Optional[str] = None,
    quantization: Optional[str] = None,
) -> AudioModelFamilyV2:
    from ..utils import download_from_modelscope
    from . import BUILTIN_AUDIO_MODELS
    from .custom import get_user_defined_audios

    model_name, model_engine = resolve_audio_model_name_and_engine(
        model_name, model_engine
    )

    for model_spec in get_user_defined_audios():
        if model_spec.model_name == model_name:
            return model_spec

    if model_name in BUILTIN_AUDIO_MODELS:
        model_families = BUILTIN_AUDIO_MODELS[model_name]
        if model_engine is not None:
            engine_families = [
                family
                for family in model_families
                if (family.engine or "").lower() == model_engine.lower()
            ]
            if engine_families:
                model_families = engine_families
            elif getattr(model_families[0], "model_family", None) in {
                ACE_MUSIC_FAMILY,
                "groovamusic",
                ZONOS3_SMALL_FAMILY,
            }:
                raise ValueError(
                    f"{model_name} cannot be run on engine {model_engine}."
                )
        if (
            getattr(model_families[0], "model_family", None) == ACE_MUSIC_FAMILY
            and (quantization or "none").lower() == "none"
        ):
            quantization = "bf16"
        elif (
            getattr(model_families[0], "model_family", None) == ZONOS3_SMALL_FAMILY
            and (quantization or "none").lower() == "none"
        ):
            default_quant = default_quantization_for_engine(
                model_engine or model_families[0].engine
            )
            if default_quant is not None:
                quantization = default_quant
        # GGUF defaults to the first quantization listed by the selected hub.
        if quantization is not None or any(
            family.quantization is not None and family.model_format != "ggufv2"
            for family in model_families
        ):
            selected_quantization = (quantization or "none").lower()
            if quantization is None:
                available_quantizations = {
                    (family.quantization or "none").lower() for family in model_families
                }
                if len(available_quantizations) == 1:
                    selected_quantization = next(iter(available_quantizations))
            quantized_families = [
                family
                for family in model_families
                if (family.quantization or "none").lower() == selected_quantization
            ]
            if not quantized_families:
                raise ValueError(
                    f"Audio model {model_name} does not support quantization "
                    f"{quantization or 'none'}."
                )
            model_families = quantized_families
        if download_hub is not None:
            if download_hub == "modelscope":
                return (
                    [x for x in model_families if x.model_hub == "modelscope"]
                    + [x for x in model_families if x.model_hub == "huggingface"]
                )[0]
            elif download_hub == "huggingface":
                # Default and auto launches resolve to a concrete hub before
                # matching. Use ModelScope for models available only there,
                # mirroring the fallback in the opposite direction.
                return (
                    [x for x in model_families if x.model_hub == "huggingface"]
                    + [x for x in model_families if x.model_hub == "modelscope"]
                )[0]
            else:
                return [x for x in model_families if x.model_hub == download_hub][0]
        else:
            if download_from_modelscope():
                return (
                    [x for x in model_families if x.model_hub == "modelscope"]
                    + [x for x in model_families if x.model_hub == "huggingface"]
                )[0]
            else:
                return (
                    [x for x in model_families if x.model_hub == "huggingface"]
                    + [x for x in model_families if x.model_hub == "modelscope"]
                )[0]

    else:
        raise ValueError(
            f"Audio model {model_name} not found, available"
            f"model list: {BUILTIN_AUDIO_MODELS.keys()}"
        )


def create_audio_model_instance(
    model_uid: str,
    model_name: str,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ] = None,
    model_path: Optional[str] = None,
    model_engine: Optional[str] = None,
    quantization: Optional[str] = None,
    **kwargs,
) -> Union[
    AceStepModel,
    Audio8TTSModel,
    AukModel,
    BreezeTTS2Model,
    WhisperModel,
    WhisperMLXModel,
    FunASRModel,
    ChatTTSModel,
    CosyVoiceModel,
    Confucius4TTSModel,
    DotsTTSEditModel,
    FishSpeechModel,
    F5TTSModel,
    F5TTSMLXModel,
    FireRedTTS3Model,
    MeloTTSModel,
    MiniMaxMusic3Model,
    MingTTSModel,
    YuE2Model,
    KokoroModel,
    KokoroMLXModel,
    KokoroZHModel,
    MegaTTSModel,
    Indextts2,
    IrodoriTTSModel,
    Qwen3ASRModel,
    Qwen3TTSModel,
    VoxCPMModel,
    ModelScopeSpeakerEmbeddingModel,
    MLXAudioSTTModel,
    MLXAudioTTSModel,
    AudioEngineModel,
]:
    from .ace_step import is_ace_step_python_supported
    from .audio8_tts import Audio8TTSModel
    from .auk import AukModel
    from .breeze_tts import BreezeTTS2Model
    from .chattts import ChatTTSModel
    from .cohere_transcribe import FAMILY as COHERE_TRANSCRIBE_FAMILY
    from .confucius4_r2t2_cache import GGUF_MODEL, R2T2GGUFCacheManager
    from .confucius4_tts import Confucius4TTSModel
    from .cosyvoice import CosyVoiceModel
    from .dots_tts import DotsTTSEditModel, is_dots_tts_python_supported
    from .engine_family import AUDIO_ENGINES
    from .f5tts import F5TTSModel
    from .f5tts_mlx import F5TTSMLXModel
    from .fireredtts3 import FireRedTTS3Model
    from .fish_speech import FishSpeechModel
    from .funasr import FunASRModel
    from .indextts2 import Indextts2
    from .irodori_tts import IrodoriTTSModel
    from .kokoro import KokoroModel
    from .kokoro_mlx import KokoroMLXModel
    from .kokoro_zh import KokoroZHModel
    from .megatts import MegaTTSModel
    from .melotts import MeloTTSModel
    from .ming_tts import MingTTSModel
    from .mlx_audio import MLXAudioSTTModel, MLXAudioTTSModel
    from .qwen3_asr import Qwen3ASRModel
    from .qwen3_tts import Qwen3TTSModel
    from .speaker_embedding import ModelScopeSpeakerEmbeddingModel
    from .voxcpm import VoxCPMModel
    from .whisper import WhisperModel
    from .whisper_mlx import WhisperMLXModel

    enable_virtual_env = kwargs.pop("enable_virtual_env", None)
    if enable_virtual_env is None:
        from ...constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV
    cache_only = kwargs.pop("_xinference_cache_only", False)
    model_python_executable = kwargs.pop("_xinference_model_python_executable", None)
    model_env = kwargs.pop("_xinference_model_env", None)
    model_name, model_engine = resolve_audio_model_name_and_engine(
        model_name, model_engine, use_default_engine=True
    )
    model_spec = match_audio(
        model_name,
        download_hub,
        model_engine=model_engine,
        quantization=quantization,
    )
    audio_cls: Optional[Type[AudioEngineModel]] = None

    if model_spec.model_family == "dots_tts_edit" and not cache_only:
        if not is_dots_tts_python_supported(model_python_executable):
            raise ValueError(DotsTTSEditModel.PYTHON_VERSION_ERROR)

    if model_spec.model_family == COHERE_TRANSCRIBE_FAMILY and not cache_only:
        version = get_model_python_version(
            model_python_executable, model_name=model_spec.model_name
        )
        if version < (3, 11):
            raise ValueError(
                "Cohere Transcribe 2 requires Python 3.11 or newer "
                f"(found {version[0]}.{version[1]})."
            )

        if (model_spec.engine or "").lower() == "vllm" and version >= (3, 15):
            raise ValueError(
                "Cohere Transcribe 2 vLLM requires Python 3.11 through 3.14."
            )

    if (
        model_spec.model_family == "fireredasr2"
        and model_spec.model_name == "FireRedASR2-LLM"
        and not cache_only
    ):
        version = get_model_python_version(
            model_python_executable, model_name=model_spec.model_name
        )
        if version < (3, 11):
            raise ValueError(
                "FireRedASR2-LLM requires Python 3.11 or newer "
                f"(found {version[0]}.{version[1]})."
            )

    if model_spec.model_family == "ace_step_1_5":
        if not is_ace_step_python_supported():
            raise ValueError("ACE-Step 1.5 requires Python 3.11 or 3.12.")

    if (
        model_spec.model_family == "minimax_music3"
        and model_spec.model_name not in AUDIO_ENGINES
    ):
        raise ValueError(
            "MiniMax-Music3 requires an NVIDIA CUDA device or Apple Silicon MLX."
        )

    if model_spec.model_family == "yue2" and model_spec.model_name not in AUDIO_ENGINES:
        raise ValueError("YuE2 requires an NVIDIA CUDA device.")

    if model_spec.model_family == "confucius4_r2t2":
        from .confucius4_r2t2 import LlamaR2T2AudioModel, VLLMR2T2AudioModel

        engine = model_spec.engine or ""
        if model_engine is not None and model_engine.lower() != engine.lower():
            raise ValueError(f"{model_name} requires the {engine} engine.")
        model_engine = engine
        candidate = LlamaR2T2AudioModel if engine == "llama.cpp" else VLLMR2T2AudioModel
        if cache_only:
            audio_cls = candidate
        else:
            if candidate is VLLMR2T2AudioModel:
                host = candidate.check_host()
                if isinstance(host, tuple):
                    raise ValueError(host[1])
            candidate.check_launch(
                enable_virtual_env, model_python_executable, model_env
            )

    if cache_only and (model_engine or model_spec.engine or "").lower() == "vllm":
        from .engine import VLLMCohereTranscribeAudioModel
        from .vllm import VLLMQwen3ASRAudioModel

        # The download worker uses the model's metadata without loading vLLM.
        for asr_cls in (VLLMQwen3ASRAudioModel, VLLMCohereTranscribeAudioModel):
            if asr_cls.is_model_family_supported(model_spec):
                audio_cls = asr_cls
                model_engine = "vLLM"
                break

    if audio_cls is None and (model_spec.engine or "").lower() == "vllm":
        available_engines = AUDIO_ENGINES.get(model_spec.model_name, {})
        has_vllm_engine = any(engine.lower() == "vllm" for engine in available_engines)
        if not has_vllm_engine:
            if model_engine is not None and model_engine.lower() != "vllm":
                raise ValueError(
                    f"Audio model {model_spec.model_name} cannot be run on engine "
                    f"{model_engine}; it requires the vLLM engine on Linux with an "
                    "NVIDIA CUDA device and does not support falling back to a "
                    "non-vLLM loader."
                )
            raise ValueError(
                f"Audio model {model_spec.model_name} requires the vLLM engine on "
                "Linux with an NVIDIA CUDA device; falling back to a non-vLLM "
                "loader is not supported."
            )

    # Engine-aware dispatch for model families with multiple engines
    # (e.g. qwen3_asr on transformers or vLLM). Families without registered
    # engines keep the legacy dispatch below.
    if audio_cls is None and (
        model_spec.model_name in AUDIO_ENGINES or model_engine is not None
    ):
        from .engine_family import (
            check_engine_by_model_name_and_engine,
            check_engine_by_model_name_and_engine_with_virtual_env,
        )

        if model_engine is None:
            # the first registered engine is the default one
            model_engine = next(iter(AUDIO_ENGINES[model_spec.model_name]))

        if model_spec.model_name not in AUDIO_ENGINES:
            logger.warning(
                "Audio model %s does not support engine selection, "
                "`model_engine=%s` is ignored.",
                model_spec.model_name,
                model_engine,
            )
        else:
            if enable_virtual_env:
                audio_cls = check_engine_by_model_name_and_engine_with_virtual_env(
                    model_engine,
                    model_spec.model_name,
                    model_family=model_spec,
                )
            else:
                audio_cls = check_engine_by_model_name_and_engine(
                    model_engine,
                    model_spec.model_name,
                )

    if model_spec.model_family in {"CosyVoice", "audio8_tts"}:
        if model_path is not None:
            # A built-in name does not establish the provenance of an explicit
            # caller-supplied path. Keep the registered family unchanged.
            model_spec = model_spec.copy(deep=True)
            model_spec.is_builtin = False
        if model_spec.model_family == "CosyVoice":
            CosyVoiceModel._check_model_trust(model_spec)
        else:
            Audio8TTSModel._check_model_trust(model_spec)

    if model_spec.model_family == "fireredasr2" and (
        model_path is not None or getattr(model_spec, "model_uri", None) is not None
    ):
        model_spec = model_spec.copy(deep=True)
        model_spec.is_builtin = False

    if model_spec.model_family == "moss_transcribe_diarize":
        from .moss_transcribe_diarize import MossTranscribeDiarizeModel

        if not cache_only:
            check_host = getattr(audio_cls, "check_host", None)
            if check_host is not None:
                host_result = check_host()
                if isinstance(host_result, tuple):
                    raise ValueError(host_result[1])
        if model_path is not None or getattr(model_spec, "model_uri", None):
            model_spec = model_spec.copy()
            model_spec.is_builtin = False
        MossTranscribeDiarizeModel.check_model_trust(model_spec)

    if not cache_only and audio_cls is not None:
        from .engine import _VersionedAudioEngine

        if issubclass(audio_cls, _VersionedAudioEngine):
            audio_cls.check_launch(
                bool(enable_virtual_env), model_python_executable, model_env
            )

    if model_spec.model_family == "groovamusic" and not cache_only:
        if audio_cls is None:
            raise ValueError(f"Unsupported GroovaMusic engine: {model_engine}")
        host = audio_cls.check_host()
        if isinstance(host, tuple):
            raise ValueError(host[1])

    if model_spec.model_family == "zonos3_mini":
        if audio_cls is None:
            raise ValueError(f"Unsupported ZONOS3-Mini engine: {model_engine}.")
        if not cache_only:
            check_host = getattr(audio_cls, "check_host", None)
            if check_host is not None:
                host_result = check_host()
                if host_result is not True:
                    raise ValueError(host_result[1])
        if model_engine == "transformers":
            from .zonos3_mini_transformers import TransformersZonos3MiniModel

            if model_path is not None or getattr(model_spec, "model_uri", None):
                model_spec = model_spec.copy(deep=True)
                model_spec.is_builtin = False
            TransformersZonos3MiniModel.check_model_trust(model_spec)

    if model_spec.model_family == ZONOS3_SMALL_FAMILY:
        if audio_cls is None:
            raise ValueError(f"Unsupported ZONOS3-Small engine: {model_engine}.")
        if not cache_only:
            check_host = getattr(audio_cls, "check_host", None)
            if check_host is not None:
                host_result = check_host()
                if host_result is not True:
                    raise ValueError(host_result[1])

    if model_spec.model_family == ACE_MUSIC_FAMILY:
        from .ace_music import _flag

        if audio_cls is None:
            raise ValueError(f"Unsupported ACE-Music engine: {model_engine}")
        if not cache_only:
            host = audio_cls.check_host()
            if isinstance(host, tuple):
                raise ValueError(host[1])
            version = get_model_python_version(
                model_python_executable, model_name=model_spec.model_name
            )
            if version < (3, 12):
                raise ValueError(
                    "ACE-Music-V1-Flash requires Python 3.12 or newer "
                    f"(found {version[0]}.{version[1]})."
                )
        kwargs["use_drafter"] = _flag("use_drafter", kwargs.get("use_drafter", False))
        model_path = AceMusicCacheManager(model_spec).cache(
            model_path, use_drafter=kwargs["use_drafter"]
        )
    elif model_spec.model_name == GGUF_MODEL:
        model_path = R2T2GGUFCacheManager(model_spec).cache(model_path, kwargs)
    elif model_path is None:
        model_path = get_audio_cache_manager(model_spec).cache()

    if audio_cls is not None:
        model_spec = model_spec.copy()
        model_spec.model_engine = model_engine
        return audio_cls(model_uid, model_path, model_spec, **kwargs)  # type: ignore

    model: Union[
        AceStepModel,
        Audio8TTSModel,
        AukModel,
        BreezeTTS2Model,
        WhisperModel,
        WhisperMLXModel,
        FunASRModel,
        ChatTTSModel,
        CosyVoiceModel,
        Confucius4TTSModel,
        DotsTTSEditModel,
        FishSpeechModel,
        F5TTSModel,
        F5TTSMLXModel,
        FireRedTTS3Model,
        MeloTTSModel,
        MingTTSModel,
        KokoroModel,
        KokoroMLXModel,
        KokoroZHModel,
        MegaTTSModel,
        Indextts2,
        IrodoriTTSModel,
        Qwen3ASRModel,
        Qwen3TTSModel,
        VoxCPMModel,
        ModelScopeSpeakerEmbeddingModel,
        MLXAudioSTTModel,
        MLXAudioTTSModel,
    ]
    if model_spec.model_family == "audio8_tts":
        model = Audio8TTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "AuK":
        model = AukModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Breeze-TTS-2":
        model = BreezeTTS2Model(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "whisper":
        if (model_spec.engine or "").lower() == "mlx":
            model = WhisperMLXModel(model_uid, model_path, model_spec, **kwargs)
        else:
            model = WhisperModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "funasr":
        if (model_spec.engine or "").lower() == "mlx":
            model = MLXAudioSTTModel(model_uid, model_path, model_spec, **kwargs)
        else:
            model = FunASRModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "ChatTTS":
        model = ChatTTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "CosyVoice":
        model = CosyVoiceModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Confucius4-TTS":
        model = Confucius4TTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "dots_tts_edit":
        assert model_path is not None
        model = DotsTTSEditModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Ming-3.0-tts":
        model = MingTTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "FishAudio":
        model = FishSpeechModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "F5-TTS":
        model = F5TTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "F5-TTS-MLX":
        model = F5TTSMLXModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "FireRedTTS3":
        model = FireRedTTS3Model(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "MeloTTS":
        if (model_spec.engine or "").lower() == "mlx":
            model = MLXAudioTTSModel(model_uid, model_path, model_spec, **kwargs)
        else:
            model = MeloTTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Kokoro":
        model = KokoroModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Kokoro-zh":
        model = KokoroZHModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Kokoro-MLX":
        model = KokoroMLXModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "MegaTTS":
        model = MegaTTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "IndexTTS2":
        model = Indextts2(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "Irodori-TTS":
        model = IrodoriTTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "qwen3_asr":
        if (model_spec.engine or "").lower() == "mlx":
            model = MLXAudioSTTModel(model_uid, model_path, model_spec, **kwargs)
        elif (model_spec.engine or "").lower() == "vllm":
            raise ValueError(
                f"Audio model {model_spec.model_name} requires the vLLM engine on "
                "Linux with an NVIDIA CUDA device; falling back to a non-vLLM "
                "loader is not supported."
            )
        else:
            model = Qwen3ASRModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "qwen3_tts":
        if (model_spec.engine or "").lower() == "mlx":
            model = MLXAudioTTSModel(model_uid, model_path, model_spec, **kwargs)
        else:
            model = Qwen3TTSModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "VoxCPM":
        if (model_spec.engine or "").lower() == "mlx":
            model = MLXAudioTTSModel(model_uid, model_path, model_spec, **kwargs)
        else:
            model = VoxCPMModel(model_uid, model_path, model_spec, **kwargs)
    elif model_spec.model_family == "campplus":
        model = ModelScopeSpeakerEmbeddingModel(
            model_uid, model_path, model_spec, **kwargs
        )
    else:
        raise Exception(f"Unsupported audio model family: {model_spec.model_family}")
    return model
