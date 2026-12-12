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

# CI: linux

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from xinference._model_catalog import load_model_catalog

from ...cache_manager import CacheManager
from ...utils import (
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
)
from .. import (
    BUILTIN_AUDIO_MODELS,
    _audio_model_variant_identity,
    _install,
    _normalize_legacy_audio_model,
)
from .. import engine_family as audio_engine_family
from .. import load_model_family_from_json
from .. import platform as audio_platform
from .. import sys as audio_sys
from .. import vllm as asr_vllm
from .. import vllm_omni as tts_vllm
from ..core import create_audio_model_instance, resolve_audio_model_name_and_engine
from ..engine import (
    MLXAudioSTTEngineModel,
    MLXAudioTTSEngineModel,
    MLXF5TTSAudioModel,
    MLXKokoroAudioModel,
    MLXMiniMaxMusic3AudioModel,
    MLXWhisperAudioModel,
    PyTorchBreezeAudioModel,
    PyTorchF5TTSAudioModel,
    PyTorchFishAudioModel,
    PyTorchFunASRAudioModel,
    PyTorchIrodoriAudioModel,
    PyTorchKokoroAudioModel,
    PyTorchMeloTTSAudioModel,
    PyTorchQwen3TTSAudioModel,
    PyTorchVibeVoiceASRStreamingAudioModel,
    PyTorchVoxCPMAudioModel,
    PyTorchYuE2AudioModel,
    TransformersQwen3ASRAudioModel,
    TransformersWhisperAudioModel,
    VLLMQwen3ASRAudioModel,
    VLLMQwen3TTSAudioModel,
)
from ..engine import platform as engine_platform
from ..engine import register_builtin_audio_engines
from ..engine_family import (
    AUDIO_ENGINES,
    check_engine_by_model_name_and_engine,
    generate_engine_config_by_model_name,
    get_supported_engines_for_model,
)
from ..funasr import FunASRModel
from ..whisper import WhisperModel
from ..yue2 import _YUE2_VENDOR_ROOT


@pytest.fixture(scope="module", autouse=True)
def setup_builtin_models():
    _install()


def _get_spec(model_name: str):
    return BUILTIN_AUDIO_MODELS[model_name][0]


def test_tts_language_options_are_exposed_in_model_description():
    qwen_languages = [
        "auto",
        "chinese",
        "english",
        "french",
        "german",
        "italian",
        "japanese",
        "korean",
        "portuguese",
        "russian",
        "spanish",
    ]

    qwen_spec = _get_spec("Qwen3-TTS-12Hz-0.6B-Base")
    assert qwen_spec.to_description()["model_lang"] == qwen_languages

    custom_voice_spec = _get_spec("Qwen3-TTS-12Hz-0.6B-CustomVoice")
    assert custom_voice_spec.to_description()["model_lang"] == qwen_languages

    assert _get_spec("IndexTTS-2.5").to_description()["model_lang"] == [
        "ZH",
        "EN",
        "JA",
        "ES",
        "AR",
    ]

    firered_languages = _get_spec("FireRedTTS3-Base").to_description()["model_lang"]
    assert "Chinese" in firered_languages
    assert "ZH_Sichuan" in firered_languages
    assert "zh" not in firered_languages

    assert _get_spec("CosyVoice2-0.5B").to_description()["model_lang"] == []


class _FakeQwen3TTSBackend:
    def get_supported_languages(self):
        return [
            "auto",
            "chinese",
            "english",
            "french",
            "german",
            "italian",
            "japanese",
            "korean",
            "portuguese",
            "russian",
            "spanish",
        ]

    def get_supported_speakers(self):
        return []

    def generate_custom_voice(self, **kwargs):
        raise RuntimeError("generation reached")


@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "Qwen3-TTS-12Hz-1.7B-CustomVoice",
    ],
)
def test_qwen3_pytorch_custom_voice_languages_pass_backend_validation(
    model_name, monkeypatch
):
    model_spec = next(
        spec
        for spec in BUILTIN_AUDIO_MODELS[model_name]
        if spec.model_format == "pytorch"
    )
    model = PyTorchQwen3TTSAudioModel("uid", "/unused", model_spec)
    model._model = _FakeQwen3TTSBackend()
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace())

    for language in model_spec.model_lang:
        with pytest.raises(RuntimeError, match="generation reached"):
            model.speech("test", voice="", language=language)


def _register_all_engines():
    register_builtin_audio_engines()
    for model_specs in BUILTIN_AUDIO_MODELS.values():
        for model_spec in model_specs:
            generate_engine_config_by_model_name(model_spec)


@pytest.fixture
def linux_cuda_engines():
    old_engines = {k: dict(v) for k, v in AUDIO_ENGINES.items()}
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(asr_vllm, "has_cuda_device", return_value=True),
        patch.object(tts_vllm, "has_cuda_device", return_value=True),
    ):
        AUDIO_ENGINES.clear()
        _register_all_engines()
        yield
    AUDIO_ENGINES.clear()
    AUDIO_ENGINES.update(old_engines)


@pytest.fixture
def apple_mlx_engines():
    model_names = (
        "whisper-tiny",
        "F5-TTS",
        "FishAudio-S2-Pro",
        "Breeze-TTS-2",
        "MiniMax-Music3",
        "Irodori-TTS-v4.1-Small",
        "Kokoro-82M",
        "SenseVoiceSmall",
        "Fun-ASR-Nano-2512",
        "Qwen3-ASR-0.6B",
        "Qwen3-ASR-1.7B",
        "Qwen3-TTS-12Hz-0.6B-Base",
        "Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "MeloTTS-English",
        "MeloTTS-English-v3",
        "VoxCPM2",
    )
    old_models = {name: BUILTIN_AUDIO_MODELS.get(name) for name in model_names}
    old_engines = {k: dict(v) for k, v in AUDIO_ENGINES.items()}
    with (
        patch.object(audio_sys, "platform", "darwin"),
        patch.object(audio_platform, "processor", return_value="arm"),
        patch.object(engine_platform, "system", return_value="Darwin"),
    ):
        models = {}
        load_model_family_from_json("models", models)
        for name in model_names:
            BUILTIN_AUDIO_MODELS[name] = models[name]
        AUDIO_ENGINES.clear()
        _register_all_engines()
        yield models
    for name, specs in old_models.items():
        if specs is None:
            BUILTIN_AUDIO_MODELS.pop(name, None)
        else:
            BUILTIN_AUDIO_MODELS[name] = specs
    AUDIO_ENGINES.clear()
    AUDIO_ENGINES.update(old_engines)


def test_qwen3_asr_registers_transformers_engine():
    assert "Qwen3-ASR-0.6B" in AUDIO_ENGINES
    assert "transformers" in AUDIO_ENGINES["Qwen3-ASR-0.6B"]
    # default engine is the first registered one
    assert next(iter(AUDIO_ENGINES["Qwen3-ASR-0.6B"])) == "transformers"


def test_audio_engine_families_registered():
    assert "transformers" in AUDIO_ENGINES["whisper-large-v3"]
    assert "PyTorch" in AUDIO_ENGINES["F5-TTS"]
    assert "PyTorch" in AUDIO_ENGINES["Kokoro-82M"]
    assert "PyTorch" in AUDIO_ENGINES["SenseVoiceSmall"]


def test_qwen3_asr_vllm_engine_on_linux_cuda(linux_cuda_engines):
    for model_name in ("Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B"):
        assert sorted(AUDIO_ENGINES[model_name]) == [
            "transformers",
            "vLLM",
        ]
        cls = check_engine_by_model_name_and_engine("vLLM", model_name)
        assert cls is VLLMQwen3ASRAudioModel
        # engine name is case-insensitive
        cls = check_engine_by_model_name_and_engine("vllm", model_name)
        assert cls is VLLMQwen3ASRAudioModel


def test_native_audio_engine_scope(linux_cuda_engines):
    for name in ("Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B"):
        assert (
            check_engine_by_model_name_and_engine("vLLM", name)
            is VLLMQwen3ASRAudioModel
        )
    for size in ("0.6B", "1.7B"):
        name = f"Qwen3-TTS-12Hz-{size}-CustomVoice"
        assert (
            check_engine_by_model_name_and_engine("vLLM", name)
            is VLLMQwen3TTSAudioModel
        )
        assert "vLLM" not in AUDIO_ENGINES[f"Qwen3-TTS-12Hz-{size}-Base"]
    assert "vLLM" not in AUDIO_ENGINES["Qwen3-TTS-12Hz-1.7B-VoiceDesign"]


@pytest.mark.parametrize("size", ["0.6B", "1.7B"])
def test_customvoice_preserves_pytorch_default(linux_cuda_engines, size):
    name = f"Qwen3-TTS-12Hz-{size}-CustomVoice"
    assert next(iter(AUDIO_ENGINES[name])) == "PyTorch"
    assert resolve_audio_model_name_and_engine(name, "vLLM") == (name, "vLLM")
    model = create_audio_model_instance(
        "uid", name, model_path="/fake/path", enable_virtual_env=False
    )
    assert type(model).__name__ == "PyTorchQwen3TTSAudioModel"


def test_vllm_engine_not_matched_without_cuda():
    engine_mod = __import__(
        VLLMQwen3ASRAudioModel.__module__, fromlist=["has_cuda_device"]
    )
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(engine_mod, "has_cuda_device", return_value=False),
    ):
        assert VLLMQwen3ASRAudioModel.match(_get_spec("Qwen3-ASR-0.6B")) is False
    with (
        patch.object(engine_platform, "system", return_value="Darwin"),
        patch.object(engine_mod, "has_cuda_device", return_value=True),
    ):
        assert VLLMQwen3ASRAudioModel.match(_get_spec("Qwen3-ASR-0.6B")) is False


def test_create_audio_model_instance_default_engine():
    model = create_audio_model_instance(
        "uid",
        "Qwen3-ASR-0.6B",
        model_path="/fake/path",
        enable_virtual_env=False,
    )
    assert isinstance(model, TransformersQwen3ASRAudioModel)


def test_invalid_audio_engine_is_rejected_before_download():
    with patch.object(CacheManager, "cache") as cache:
        with pytest.raises(ValueError, match="cannot be run on engine"):
            create_audio_model_instance(
                "uid",
                "whisper-tiny",
                model_engine="not-an-engine",
                enable_virtual_env=False,
            )
    cache.assert_not_called()


def test_minimax_music3_without_cuda_is_rejected_before_download():
    engine_mod = __import__(
        register_builtin_audio_engines.__module__, fromlist=["has_cuda_device"]
    )
    with (
        patch.object(engine_mod, "has_cuda_device", return_value=False),
        patch.object(engine_mod.platform, "system", return_value="Linux"),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
        patch.object(CacheManager, "cache") as cache,
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS["MiniMax-Music3"]:
            generate_engine_config_by_model_name(model_spec)
        with pytest.raises(ValueError, match="requires an NVIDIA CUDA device"):
            create_audio_model_instance(
                "uid",
                "MiniMax-Music3",
                enable_virtual_env=False,
            )
    cache.assert_not_called()


def test_yue2_registration_includes_matching_model_and_vae_sources():
    specs = {spec.model_hub: spec for spec in BUILTIN_AUDIO_MODELS["YuE2-3B"]}

    assert set(specs) == {"huggingface", "modelscope"}
    assert specs["huggingface"].model_id == "m-a-p/YuE2-3B"
    assert specs["huggingface"].model_revision == "main"
    assert specs["huggingface"].vae_model_id == "m-a-p/YuE2-Vae"
    assert specs["huggingface"].vae_model_revision == "main"
    assert specs["modelscope"].model_id == "m-a-p/YuE2-3B"
    assert specs["modelscope"].model_revision == "master"
    assert specs["modelscope"].vae_model_id == "m-a-p/YuE2-Vae"
    assert specs["modelscope"].vae_model_revision == "master"


def test_yue2_without_cuda_is_rejected_before_download():
    engine_mod = __import__(
        register_builtin_audio_engines.__module__, fromlist=["has_cuda_device"]
    )
    with (
        patch.object(engine_mod, "has_cuda_device", return_value=False),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
        patch.object(CacheManager, "cache") as cache,
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS["YuE2-3B"]:
            generate_engine_config_by_model_name(model_spec)
        with pytest.raises(ValueError, match="YuE2 requires an NVIDIA CUDA device"):
            create_audio_model_instance(
                "uid",
                "YuE2-3B",
                enable_virtual_env=False,
            )
    cache.assert_not_called()


def test_yue2_pytorch_engine_matches_cuda_model_spec():
    engine_mod = __import__(
        PyTorchYuE2AudioModel.__module__, fromlist=["has_cuda_device"]
    )
    with patch.object(engine_mod, "has_cuda_device", return_value=True):
        assert PyTorchYuE2AudioModel.match(_get_spec("YuE2-3B")) is True


def test_yue2_engine_discovery_uses_vendored_runtime(monkeypatch):
    engine_mod = __import__(
        PyTorchYuE2AudioModel.__module__, fromlist=["has_cuda_device"]
    )
    find_spec = audio_engine_family.importlib.util.find_spec

    def find_spec_without_external_yue2(name, *args, **kwargs):
        if name == "yue2" and _YUE2_VENDOR_ROOT not in sys.path:
            return None
        return find_spec(name, *args, **kwargs)

    monkeypatch.setattr(
        sys, "path", [path for path in sys.path if path != _YUE2_VENDOR_ROOT]
    )
    monkeypatch.setattr(
        audio_engine_family.importlib.util,
        "find_spec",
        find_spec_without_external_yue2,
    )

    for module_name in tuple(sys.modules):
        if module_name == "yue2" or module_name.startswith("yue2."):
            monkeypatch.delitem(sys.modules, module_name)

    with (
        patch.object(engine_mod, "has_cuda_device", return_value=True),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS["YuE2-3B"]:
            generate_engine_config_by_model_name(model_spec)

        assert get_engine_params_by_name(
            "audio", "YuE2-3B", enable_virtual_env=False
        ) == {
            "PyTorch": [
                {
                    "model_name": "YuE2-3B",
                    "model_format": None,
                    "default_model_config": BUILTIN_AUDIO_MODELS["YuE2-3B"][
                        0
                    ].default_model_config,
                }
            ]
        }

    assert "yue2" not in sys.modules


def test_consolidated_mlx_specs_and_legacy_aliases(apple_mlx_engines):
    models = apple_mlx_engines
    assert "whisper-tiny-mlx" not in models
    assert "F5-TTS-MLX" not in models
    assert "Kokoro-82M-MLX" not in models

    expected_engines = {
        "whisper-tiny": ["transformers", "MLX"],
        "F5-TTS": ["PyTorch", "MLX"],
        "FishAudio-S2-Pro": ["PyTorch", "MLX"],
        "Irodori-TTS-v4.1-Small": ["PyTorch", "MLX"],
        "Breeze-TTS-2": ["PyTorch", "MLX"],
        "Kokoro-82M": ["PyTorch", "MLX"],
        "SenseVoiceSmall": ["PyTorch", "MLX"],
        "Fun-ASR-Nano-2512": ["PyTorch", "MLX"],
        "Qwen3-ASR-0.6B": ["transformers", "MLX"],
        "Qwen3-TTS-12Hz-0.6B-Base": ["PyTorch", "MLX"],
        "MeloTTS-English": ["PyTorch", "MLX"],
        "VoxCPM2": ["PyTorch", "MLX"],
    }
    for model_name, engines in expected_engines.items():
        assert list(AUDIO_ENGINES[model_name]) == engines

    assert resolve_audio_model_name_and_engine("whisper-tiny-mlx") == (
        "whisper-tiny",
        "MLX",
    )
    assert resolve_audio_model_name_and_engine("F5-TTS-MLX") == (
        "F5-TTS",
        "MLX",
    )
    with pytest.raises(ValueError, match="cannot be launched"):
        resolve_audio_model_name_and_engine("Kokoro-82M-MLX", "PyTorch")


def test_whisper_mlx_virtualenv_overrides_incompatible_numba(apple_mlx_engines):
    whisper_mlx_specs = [
        spec
        for specs in apple_mlx_engines.values()
        for spec in specs
        if spec.model_family == "whisper" and spec.engine == "MLX"
    ]

    assert whisper_mlx_specs
    for spec in whisper_mlx_specs:
        assert spec.virtualenv is not None
        assert 'numba>=0.64.0 ; #engine# == "MLX"' in spec.virtualenv.packages
        assert '#system_numpy# ; #engine# == "MLX"' in spec.virtualenv.packages


def test_create_consolidated_audio_engines(apple_mlx_engines):
    cases = [
        ("whisper-tiny", None, TransformersWhisperAudioModel, "openai/whisper-tiny"),
        ("whisper-tiny", "mlx", MLXWhisperAudioModel, "mlx-community/whisper-tiny"),
        ("whisper-tiny-mlx", None, MLXWhisperAudioModel, "mlx-community/whisper-tiny"),
        ("F5-TTS", None, PyTorchF5TTSAudioModel, "SWivid/F5-TTS"),
        ("F5-TTS-MLX", None, MLXF5TTSAudioModel, "lucasnewman/f5-tts-mlx"),
        (
            "FishAudio-S2-Pro",
            None,
            PyTorchFishAudioModel,
            "fishaudio/s2-pro",
        ),
        (
            "FishAudio-S2-Pro",
            "MLX",
            MLXAudioTTSEngineModel,
            "mlx-community/fish-audio-s2-pro-8bit",
        ),
        ("Kokoro-82M", None, PyTorchKokoroAudioModel, "hexgrad/Kokoro-82M"),
        ("Kokoro-82M-MLX", None, MLXKokoroAudioModel, "prince-canuma/Kokoro-82M"),
        (
            "SenseVoiceSmall",
            "PyTorch",
            PyTorchFunASRAudioModel,
            "FunAudioLLM/SenseVoiceSmall",
        ),
        (
            "SenseVoiceSmall",
            "mlx",
            MLXAudioSTTEngineModel,
            "mlx-community/SenseVoiceSmall",
        ),
        (
            "Qwen3-TTS-12Hz-0.6B-Base",
            None,
            PyTorchQwen3TTSAudioModel,
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        ),
        (
            "Qwen3-TTS-12Hz-0.6B-Base",
            "MLX",
            MLXAudioTTSEngineModel,
            "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
        ),
        (
            "MeloTTS-English",
            None,
            PyTorchMeloTTSAudioModel,
            "myshell-ai/MeloTTS-English",
        ),
        (
            "VoxCPM2",
            None,
            PyTorchVoxCPMAudioModel,
            "openbmb/VoxCPM2",
        ),
    ]
    for model_name, engine, expected_class, expected_model_id in cases:
        model = create_audio_model_instance(
            "uid",
            model_name,
            model_path="/fake/path",
            model_engine=engine,
            enable_virtual_env=False,
        )
        assert isinstance(model, expected_class)
        assert model.model_family.model_id == expected_model_id


@pytest.mark.parametrize("size", ["1.5B", "7B"])
@pytest.mark.parametrize(
    "hub,revision", [("huggingface", "main"), ("modelscope", "master")]
)
def test_vibevoice_asr_streaming_engine_sources(size, hub, revision):
    from ....core.utils import filter_virtualenv_packages_by_markers

    name = f"VibeVoice-ASR-Streaming-{size}"
    assert list(AUDIO_ENGINES[name]) == ["PyTorch"]
    model = create_audio_model_instance(
        "uid", name, model_path="/fake/path", download_hub=hub, enable_virtual_env=True
    )
    assert isinstance(model, PyTorchVibeVoiceASRStreamingAudioModel)
    assert model.model_ability == ["audio2text", "audio2text_streaming_only"]
    spec = model.model_family
    assert spec.to_description()["model_ability"] == model.model_ability
    assert spec.model_hub == hub
    assert spec.model_id == f"microsoft/{name}"
    assert spec.model_revision == revision
    assert not spec.virtualenv.online_only_engines
    packages = filter_virtualenv_packages_by_markers(
        spec.virtualenv.packages, model_engine="PyTorch", cuda_version=None
    )
    assert set(packages) == {
        "transformers==4.57.6",
        "accelerate>=0.28.0",
        "soxr>=0.5.0",
        "#system_torch#",
        "#system_numpy#",
    }
    assert set(model.required_libs) == {"torch", "transformers", "accelerate", "soxr"}


@pytest.mark.parametrize("size", ["1.5B", "7B"])
@pytest.mark.parametrize(
    "version,has_tokenizer,reason",
    [
        ("4.57.6", True, None),
        ("4.57.6", False, "tokenization_qwen2_fast"),
        ("5.5.0", False, "requires transformers"),
        ("4.50.0", True, "requires transformers"),
    ],
)
def test_vibevoice_asr_streaming_shared_runtime(
    tmp_path, size, version, has_tokenizer, reason
):
    name = f"VibeVoice-ASR-Streaming-{size}"
    if has_tokenizer:
        tokenizer = tmp_path / "models/qwen2/tokenization_qwen2_fast.py"
        tokenizer.parent.mkdir(parents=True)
        tokenizer.touch()
    spec = SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    with (
        patch("importlib.util.find_spec", return_value=spec),
        patch("importlib.metadata.version", return_value=version),
        patch.object(CacheManager, "cache", return_value="/fake/path") as cache,
    ):
        params = get_engine_params_by_name("audio", name, enable_virtual_env=False)
        if reason is not None:
            assert reason in params["PyTorch"]
            with pytest.raises(ValueError, match=reason):
                create_audio_model_instance("uid", name, enable_virtual_env=False)
            cache.assert_not_called()

            managed = get_engine_params_by_name_with_virtual_env(
                "audio", name, enable_virtual_env=True
            )
            assert managed["PyTorch"][0]["virtualenv_required"] is True
            assert reason in managed["PyTorch"][0]["virtualenv_reason"]
            return

        assert params["PyTorch"][0]["model_name"] == name
        model = create_audio_model_instance("uid", name, enable_virtual_env=False)
        assert isinstance(model, PyTorchVibeVoiceASRStreamingAudioModel)
        cache.assert_called_once_with()


@pytest.mark.parametrize("managed,cache_only", [(True, False), (False, True)])
def test_vibevoice_asr_streaming_skips_worker_libs(managed, cache_only):
    with (
        patch.object(PyTorchVibeVoiceASRStreamingAudioModel, "check_lib") as check,
        patch.object(CacheManager, "cache", return_value="/fake/path") as cache,
    ):
        create_audio_model_instance(
            "uid",
            "VibeVoice-ASR-Streaming-1.5B",
            enable_virtual_env=managed,
            _xinference_cache_only=cache_only,
        )
    check.assert_not_called()
    cache.assert_called_once_with()


@pytest.mark.parametrize("version,compatible", [("5.5.0", False), ("4.57.6", True)])
def test_vibevoice_asr_streaming_checks_selected_python(tmp_path, version, compatible):
    # The selected interpreter can have a different runtime from the worker.
    root = tmp_path / "transformers"
    (root / "models/qwen2").mkdir(parents=True)
    (root / "__init__.py").write_text("raise AssertionError('unexpected import')")
    (root / "models/qwen2/tokenization_qwen2_fast.py").touch()
    dist = tmp_path / f"transformers-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Name: transformers\nVersion: {version}\n")
    for module in ("torch", "soxr", "accelerate"):
        (tmp_path / f"{module}.py").touch()
    with (
        patch.object(PyTorchVibeVoiceASRStreamingAudioModel, "check_lib") as check,
        patch.object(CacheManager, "cache", return_value="/fake/path") as cache,
        (
            nullcontext()
            if compatible
            else pytest.raises(ValueError, match="requires transformers")
        ),
    ):
        create_audio_model_instance(
            "uid",
            "VibeVoice-ASR-Streaming-7B",
            enable_virtual_env=False,
            _xinference_model_python_executable=sys.executable,
            _xinference_model_env={"PYTHONPATH": str(tmp_path)},
        )
    check.assert_not_called()
    assert cache.call_count == int(compatible)


def test_vibevoice_asr_streaming_virtualenv_discovery():
    with patch.object(
        PyTorchVibeVoiceASRStreamingAudioModel,
        "check_lib",
        return_value=(False, "Library 'soxr' is not installed"),
    ):
        params = get_engine_params_by_name_with_virtual_env(
            "audio", "VibeVoice-ASR-Streaming-1.5B", enable_virtual_env=True
        )
    assert params["PyTorch"][0]["virtualenv_required"] is True


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_irodori_engine_sources_and_quantized_pytorch(apple_mlx_engines, hub):
    name = "Irodori-TTS-v4.1-Small"
    for engine, quantization, cls, model_id in (
        (None, None, PyTorchIrodoriAudioModel, "Aratako/Irodori-TTS-v4.1-Small"),
        (
            "PyTorch",
            "INT8-Weight-Only",
            PyTorchIrodoriAudioModel,
            "Aratako/Irodori-TTS-v4.1-Small-Quantized",
        ),
        (
            "MLX",
            None,
            MLXAudioTTSEngineModel,
            "mlx-community/Irodori-TTS-v4.1-Small-8bit",
        ),
    ):
        model = create_audio_model_instance(
            "uid",
            name,
            model_path="/fake/path",
            download_hub=hub,
            model_engine=engine,
            quantization=quantization,
            enable_virtual_env=False,
        )
        assert isinstance(model, cls)
        assert model.model_family.model_id == model_id
        assert model.model_family.model_hub == hub
        if engine == "MLX":
            spec = model.model_family
            assert spec.cache_name == name + "-MLX"
            assert (
                'mlx-audio[tts]==0.5.0 ; #engine# == "MLX"' in spec.virtualenv.packages
            )
            assert spec.cache_config is None


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_breeze_engine_sources(apple_mlx_engines, hub):
    for engine, cls, model_id in (
        (None, PyTorchBreezeAudioModel, "BreezeBlue/Breeze-TTS-2"),
        ("PyTorch", PyTorchBreezeAudioModel, "BreezeBlue/Breeze-TTS-2"),
        ("MLX", MLXAudioTTSEngineModel, "mlx-community/Breeze-TTS-2-mlx-8bit"),
    ):
        model = create_audio_model_instance(
            "uid",
            "Breeze-TTS-2",
            model_path="/fake/path",
            download_hub=hub,
            model_engine=engine,
            enable_virtual_env=False,
        )
        assert isinstance(model, cls)
        assert model.model_family.model_id == model_id
        assert model.model_family.model_hub == hub
        if engine == "MLX":
            assert model.model_family.cache_name == "Breeze-TTS-2-MLX"
            assert model.model_family.cache_config is None
            assert (
                'mlx-audio[tts]==0.5.1 ; #engine# == "MLX"'
                in model.model_family.virtualenv.packages
            )


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_default_engine_selects_matching_weights(apple_mlx_engines, monkeypatch, hub):
    name = "Breeze-TTS-2"
    # Keep the PyTorch spec first, but make MLX the only available engine.
    monkeypatch.setitem(AUDIO_ENGINES, name, {"MLX": AUDIO_ENGINES[name]["MLX"]})
    model = create_audio_model_instance(
        "uid",
        name,
        model_path="/fake/path",
        download_hub=hub,
        enable_virtual_env=False,
    )
    assert isinstance(model, MLXAudioTTSEngineModel)
    assert model.model_family.model_engine == "MLX"
    assert model.model_family.model_id == "mlx-community/Breeze-TTS-2-mlx-8bit"
    assert model.model_family.model_hub == hub
    assert model.model_family.cache_name == "Breeze-TTS-2-MLX"


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize("engine", [None, "MLX"])
@pytest.mark.parametrize("quantization", [None, "8-bit"])
def test_minimax_mlx_default_uses_mlx_weights(
    apple_mlx_engines, hub, engine, quantization
):
    model = create_audio_model_instance(
        "uid",
        "MiniMax-Music3",
        model_path="/fake",
        download_hub=hub,
        model_engine=engine,
        quantization=quantization,
        enable_virtual_env=False,
    )
    assert isinstance(model, MLXMiniMaxMusic3AudioModel)
    spec = model.model_family
    assert spec.engine == "MLX"
    assert spec.quantization == "8-bit"
    assert spec.model_id == "mlx-community/MiniMax-Music3-8bit"
    assert spec.model_hub == hub
    assert spec.cache_config is None
    assert spec.default_model_config is None
    assert CacheManager(spec).get_cache_dir().endswith("/MiniMax-Music3-MLX")
    assert 'mlx-audio==0.5.0 ; #engine# == "MLX"' in spec.virtualenv.packages


@pytest.mark.parametrize("quantization", ["none", "4-bit"])
def test_minimax_mlx_rejects_unavailable_quantization(apple_mlx_engines, quantization):
    with pytest.raises(ValueError, match="does not support quantization"):
        create_audio_model_instance(
            "uid",
            "MiniMax-Music3",
            model_path="/fake",
            model_engine="MLX",
            quantization=quantization,
            enable_virtual_env=False,
        )


def test_minimax_cuda_registration_does_not_match_mlx_spec(apple_mlx_engines):
    from ..engine import DiffusersMiniMaxMusic3AudioModel

    engine_mod = __import__(
        register_builtin_audio_engines.__module__, fromlist=["has_cuda_device"]
    )
    with patch.object(engine_mod, "has_cuda_device", return_value=True):
        for spec in apple_mlx_engines["MiniMax-Music3"]:
            assert DiffusersMiniMaxMusic3AudioModel.match(spec) == (
                spec.engine == "diffusers"
            )


@pytest.mark.parametrize(
    "hub, repo",
    [
        ("huggingface", "MiniMaxAI/MiniMax-Music3"),
        ("modelscope", "MiniMax/MiniMax-Music3"),
    ],
)
def test_minimax_cuda_default_keeps_original_weights(apple_mlx_engines, hub, repo):
    from ..engine import DiffusersMiniMaxMusic3AudioModel

    engine_mod = __import__(
        register_builtin_audio_engines.__module__, fromlist=["has_cuda_device"]
    )
    with (
        patch.object(engine_mod, "has_cuda_device", return_value=True),
        patch.object(engine_mod.platform, "system", return_value="Linux"),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
    ):
        for spec in apple_mlx_engines["MiniMax-Music3"]:
            generate_engine_config_by_model_name(spec)
        model = create_audio_model_instance(
            "uid",
            "MiniMax-Music3",
            model_path="/fake",
            download_hub=hub,
            enable_virtual_env=False,
        )
        assert isinstance(model, DiffusersMiniMaxMusic3AudioModel)
        assert model.model_family.model_id == repo
        assert model.model_family.engine == "diffusers"
        assert (
            CacheManager(model.model_family).get_cache_dir().endswith("/MiniMax-Music3")
        )


def test_audio_engine_variants_keep_separate_cache_paths(apple_mlx_engines):
    specs = apple_mlx_engines["whisper-tiny"]
    transformers_spec = next(spec for spec in specs if spec.engine == "transformers")
    mlx_spec = next(spec for spec in specs if spec.engine == "MLX")

    assert CacheManager(transformers_spec).get_cache_dir().endswith("/whisper-tiny")
    assert CacheManager(mlx_spec).get_cache_dir().endswith("/whisper-tiny-mlx")
    assert transformers_spec.to_version_info()["model_version"] == "whisper-tiny"
    assert mlx_spec.to_version_info()["model_version"] == "whisper-tiny-mlx"


def test_audio_engine_discovery_filters_unrelated_engines(apple_mlx_engines):
    models = apple_mlx_engines
    assert set(get_supported_engines_for_model(models["F5-TTS"])) == {
        "PyTorch",
        "MLX",
    }
    assert set(get_supported_engines_for_model(models["whisper-tiny"])) == {
        "transformers",
        "MLX",
    }


def test_downloaded_audio_registry_updates_variants_independently(tmp_path):
    from ...utils import install_models_with_merge

    model_spec_path = Path(__file__).parents[1] / "models" / "whisper-tiny.json"
    built_in_data = load_model_catalog(model_spec_path)
    downloaded_transformers = dict(
        next(record for record in built_in_data if record["engine"] == "transformers")
    )
    downloaded_transformers["updated_at"] += 1

    downloaded_dir = tmp_path / "v2" / "builtin" / "audio"
    downloaded_dir.mkdir(parents=True)
    (downloaded_dir / "audio_models.json").write_text(
        json.dumps([downloaded_transformers])
    )

    models = {}
    with (
        patch.object(audio_sys, "platform", "darwin"),
        patch.object(audio_platform, "processor", return_value="arm"),
        patch("xinference.constants.XINFERENCE_MODEL_DIR", str(tmp_path)),
    ):
        install_models_with_merge(
            models,
            "models",
            "audio",
            "audio_models.json",
            lambda: True,
            load_model_family_from_json,
            model_identity_func=_audio_model_variant_identity,
            model_normalize_func=_normalize_legacy_audio_model,
        )

    whisper_specs = models["whisper-tiny"]
    assert {spec.engine for spec in whisper_specs} == {"transformers", "MLX"}
    assert {
        spec.updated_at for spec in whisper_specs if spec.engine == "transformers"
    } == {downloaded_transformers["updated_at"]}
    assert {spec.cache_name for spec in whisper_specs if spec.engine == "MLX"} == {
        "whisper-tiny-mlx"
    }


@pytest.mark.parametrize("timestamp_delta", [-1, 0, 1])
def test_downloaded_legacy_audio_registry_migrates_default_variant(
    tmp_path, timestamp_delta
):
    from ...utils import install_models_with_merge

    model_spec_path = Path(__file__).parents[1] / "models" / "whisper-tiny.json"
    built_in_data = load_model_catalog(model_spec_path)
    built_in_transformers = next(
        record for record in built_in_data if record["engine"] == "transformers"
    )
    downloaded_legacy = dict(built_in_transformers)
    downloaded_legacy.pop("engine")
    downloaded_legacy.pop("model_format")
    downloaded_legacy.pop("cache_name", None)
    downloaded_legacy["updated_at"] += timestamp_delta

    downloaded_dir = tmp_path / "v2" / "builtin" / "audio"
    downloaded_dir.mkdir(parents=True)
    (downloaded_dir / "audio_models.json").write_text(json.dumps([downloaded_legacy]))

    models = {}
    with (
        patch.object(audio_sys, "platform", "darwin"),
        patch.object(audio_platform, "processor", return_value="arm"),
        patch("xinference.constants.XINFERENCE_MODEL_DIR", str(tmp_path)),
    ):
        install_models_with_merge(
            models,
            "models",
            "audio",
            "audio_models.json",
            lambda: True,
            load_model_family_from_json,
            model_identity_func=_audio_model_variant_identity,
            model_normalize_func=_normalize_legacy_audio_model,
        )

    whisper_specs = models["whisper-tiny"]
    transformers_specs = [
        spec for spec in whisper_specs if spec.engine == "transformers"
    ]
    assert len(transformers_specs) == 1
    assert all(spec.engine is not None for spec in whisper_specs)
    assert transformers_specs[0].model_format == "pytorch"
    assert transformers_specs[0].updated_at == max(
        built_in_transformers["updated_at"], downloaded_legacy["updated_at"]
    )
    assert bool(getattr(transformers_specs[0], "is_builtin", False)) is (
        timestamp_delta <= 0
    )


def test_audio_engine_api_returns_variant_formats(apple_mlx_engines):
    with (
        patch.object(PyTorchF5TTSAudioModel, "check_lib", return_value=True),
        patch.object(MLXF5TTSAudioModel, "check_lib", return_value=True),
    ):
        params = get_engine_params_by_name("audio", "F5-TTS", enable_virtual_env=False)

    assert params == {
        "PyTorch": [{"model_name": "F5-TTS", "model_format": "pytorch"}],
        "MLX": [{"model_name": "F5-TTS", "model_format": "mlx"}],
    }


def test_mlx_audio_engine_uses_virtualenv_when_dependency_is_missing(
    apple_mlx_engines,
):
    with (
        patch.object(PyTorchQwen3TTSAudioModel, "check_lib", return_value=True),
        patch.object(
            MLXAudioTTSEngineModel,
            "check_lib",
            return_value=(False, "mlx-audio is not installed"),
        ),
    ):
        params = get_engine_params_by_name_with_virtual_env(
            "audio", "Qwen3-TTS-12Hz-0.6B-Base", enable_virtual_env=True
        )

    assert params["PyTorch"] == [
        {
            "model_name": "Qwen3-TTS-12Hz-0.6B-Base",
            "model_format": "pytorch",
        }
    ]
    assert params["MLX"][0]["model_format"] == "mlx"
    assert params["MLX"][0]["virtualenv_required"] is True


@pytest.mark.parametrize(
    ("model_name", "default_engine_class", "mlx_engine_class"),
    [
        ("whisper-tiny", TransformersWhisperAudioModel, MLXWhisperAudioModel),
        ("F5-TTS", PyTorchF5TTSAudioModel, MLXF5TTSAudioModel),
        ("Kokoro-82M", PyTorchKokoroAudioModel, MLXKokoroAudioModel),
    ],
)
def test_legacy_mlx_audio_engines_use_virtualenv_when_dependency_is_missing(
    apple_mlx_engines, model_name, default_engine_class, mlx_engine_class
):
    with (
        patch.object(default_engine_class, "check_lib", return_value=True),
        patch.object(
            mlx_engine_class,
            "check_lib",
            return_value=(False, "MLX dependency is not installed"),
        ),
    ):
        params = get_engine_params_by_name_with_virtual_env(
            "audio", model_name, enable_virtual_env=True
        )

    assert params["MLX"][0]["virtualenv_required"] is True


def test_mlx_audio_specs_pin_isolated_runtime(apple_mlx_engines):
    models = apple_mlx_engines
    for model_name in (
        "SenseVoiceSmall",
        "Fun-ASR-Nano-2512",
        "FishAudio-S2-Pro",
        "Qwen3-ASR-0.6B",
        "Qwen3-TTS-12Hz-0.6B-Base",
        "MeloTTS-English",
        "VoxCPM2",
    ):
        mlx_spec = next(spec for spec in models[model_name] if spec.engine == "MLX")
        packages = mlx_spec.virtualenv.packages
        assert any("mlx-audio" in package for package in packages)
        assert any('#engine# == "MLX"' in package for package in packages)
        assert all("#system_" not in package for package in packages)


def test_f5_tts_mlx_pins_compatible_mlx_runtime(apple_mlx_engines):
    """f5-tts-mlx 0.2.6 passes MLX scalars as shape dimensions.

    MLX 0.32.2 rejects that call.
    """
    mlx_spec = next(
        spec for spec in apple_mlx_engines["F5-TTS"] if spec.engine == "MLX"
    )

    assert 'mlx==0.32.1 ; #engine# == "MLX"' in mlx_spec.virtualenv.packages


@pytest.mark.asyncio
async def test_audio_catalog_groups_engine_variants(apple_mlx_engines):
    from ....core.worker import WorkerActor

    worker = WorkerActor.__new__(WorkerActor)
    registrations = await worker.list_model_registrations("audio", detailed=True)
    whisper_entries = [
        item for item in registrations if item["model_name"] == "whisper-tiny"
    ]

    assert len(whisper_entries) == 1
    specs = whisper_entries[0]["model_specs"]
    assert {(spec["model_engine"], spec["model_format"]) for spec in specs} == {
        ("transformers", "pytorch"),
        ("MLX", "mlx"),
    }


def test_create_audio_model_instance_vllm_engine(linux_cuda_engines):
    model = create_audio_model_instance(
        "uid",
        "Qwen3-ASR-0.6B",
        model_path="/fake/path",
        model_engine="vLLM",
        enable_virtual_env=False,
    )
    assert isinstance(model, VLLMQwen3ASRAudioModel)


def test_create_audio_model_instance_legacy_dispatch():
    model = create_audio_model_instance(
        "uid",
        "whisper-large-v3",
        model_path="/fake/path",
        enable_virtual_env=False,
    )
    assert isinstance(model, WhisperModel)

    # The fallback remains correct if the derived engine registry has not been
    # initialized yet; a non-empty ``transformers`` metadata value is not MLX.
    with patch.dict(AUDIO_ENGINES, {}, clear=True):
        model = create_audio_model_instance(
            "uid",
            "whisper-large-v3",
            model_path="/fake/path",
            enable_virtual_env=False,
        )
    assert isinstance(model, WhisperModel)

    # Families that still do not have an engine registry retain legacy dispatch.
    model = create_audio_model_instance(
        "uid", "paraformer-zh", model_path="/fake/path", enable_virtual_env=False
    )
    assert isinstance(model, FunASRModel)


def test_builtin_specs_have_vllm_virtualenv_marker():
    for model_name in ("Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B"):
        spec = next(
            spec
            for spec in BUILTIN_AUDIO_MODELS[model_name]
            if spec.engine == "transformers"
        )
        packages = spec.virtualenv.packages if spec.virtualenv else []
        assert any(
            "vllm[audio]" in pkg and '#engine# == "vLLM"' in pkg for pkg in packages
        ), f"{model_name} misses native vLLM virtualenv marker"


@pytest.mark.parametrize("hub_version", ["0.36.0", "1.5.0"])
def test_f5_tts_mlx_keeps_host_hub_version(apple_mlx_engines, monkeypatch, hub_version):
    from importlib import metadata

    from packaging.requirements import Requirement
    from xoscar.virtualenv import VirtualEnvManager

    from ....core.utils import filter_virtualenv_packages_by_markers

    mlx_spec = next(
        spec for spec in apple_mlx_engines["F5-TTS"] if spec.engine == "MLX"
    )
    original_version = metadata.version
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: (
            hub_version
            if name.replace("-", "_") == "huggingface_hub"
            else original_version(name)
        ),
    )
    packages = filter_virtualenv_packages_by_markers(
        mlx_spec.virtualenv.packages, model_engine="MLX", cuda_version=None
    )
    resolved = VirtualEnvManager.process_packages(packages)
    hub = [Requirement(package) for package in resolved if "huggingface" in package]
    assert len(hub) == 1
    assert str(hub[0].specifier) == f"=={hub_version}"
    assert "2.0.0" not in hub[0].specifier


def test_native_audio_dependencies_do_not_pin_system_torch():
    from ....core.utils import filter_virtualenv_packages_by_markers

    for size in ("0.6B", "1.7B"):
        for name, engine, old_engine, sdk in (
            (f"Qwen3-ASR-{size}", "vLLM", "transformers", "qwen-asr"),
            (f"Qwen3-TTS-12Hz-{size}-CustomVoice", "vLLM", "PyTorch", "qwen-tts"),
        ):
            packages = _get_spec(name).virtualenv.packages
            native = filter_virtualenv_packages_by_markers(packages, engine, "12.8")
            assert "vllm[audio]==0.32.0" in native
            assert "#system_torch#" not in native
            assert not any(package.startswith(sdk) for package in native)
            old = filter_virtualenv_packages_by_markers(packages, old_engine, "12.8")
            assert sdk in old and "#system_torch#" in old
            assert not any(package.startswith("vllm") for package in old)


@pytest.mark.parametrize(
    ("system_name", "has_cuda"),
    [
        ("Linux", False),
        ("Darwin", True),
    ],
)
@pytest.mark.parametrize("model_engine", [None, "vLLM", "vllm"])
@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize("model_path", [None, "/fake/path"])
def test_oruk_fourier_without_linux_cuda_is_rejected_before_download(
    system_name, has_cuda, model_engine, enable_virtual_env, model_path
):
    with (
        patch.object(engine_platform, "system", return_value=system_name),
        patch.object(asr_vllm, "has_cuda_device", return_value=has_cuda),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
        patch.object(CacheManager, "cache") as cache,
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS["Oruk-Fourier-2B"]:
            generate_engine_config_by_model_name(model_spec)

        assert "Oruk-Fourier-2B" not in AUDIO_ENGINES
        with pytest.raises(
            ValueError,
            match=r"requires the vLLM engine on Linux with an NVIDIA CUDA device.*non-vLLM",
        ):
            create_audio_model_instance(
                "uid",
                "Oruk-Fourier-2B",
                model_path=model_path,
                model_engine=model_engine,
                enable_virtual_env=enable_virtual_env,
            )
    cache.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize(
    ("model_name", "model_engine", "model_id", "revision"),
    [
        (
            "Oruk-Fourier-2B",
            None,
            "oruk/oruk-fourier-2b",
            "8c2a8871f1304aa2f634da4fb95e24438c4945b9",
        ),
        (
            "Oruk-Fourier-2B",
            "vllm",
            "oruk/oruk-fourier-2b",
            "8c2a8871f1304aa2f634da4fb95e24438c4945b9",
        ),
        ("Qwen3-ASR-0.6B", "vLLM", "Qwen/Qwen3-ASR-0.6B", "main"),
    ],
)
async def test_vllm_asr_cache_only_download_on_cpu(
    tmp_path, enable_virtual_env, model_name, model_engine, model_id, revision
):
    from ....core.worker import DownloadInfo, WorkerActor

    worker = SimpleNamespace(
        _upload_download_progress=Mock(), update_cache_status=AsyncMock()
    )
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(asr_vllm, "has_cuda_device", return_value=False),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
        patch.object(CacheManager, "get_cache_dir", return_value=str(tmp_path)),
        patch.object(
            CacheManager, "cache", autospec=True, return_value=str(tmp_path)
        ) as cache,
        patch.object(VLLMQwen3ASRAudioModel, "load") as load,
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS[model_name]:
            generate_engine_config_by_model_name(model_spec)

        model, downloader = await WorkerActor._download_model_files(
            worker,
            operation_uid="cache-asr",
            request_id="caching-cache-asr",
            download_info=DownloadInfo(),
            progressor=nullcontext(),
            model_type="audio",
            model_name=model_name,
            model_engine=model_engine,
            model_format="pytorch",
            model_size_in_billions=None,
            quantization=None,
            peft_model_config=None,
            download_hub="huggingface",
            model_path=None,
            model_kwargs={"enable_virtual_env": enable_virtual_env},
            completion_stage="completed",
        )

    cache.assert_called_once()
    cached_spec = cache.call_args.args[0]._model_family
    assert (cached_spec.model_id, cached_spec.model_revision) == (model_id, revision)
    assert downloader.done
    assert isinstance(model, VLLMQwen3ASRAudioModel)
    assert model.model_family.model_engine == "vLLM"
    load.assert_not_called()
    worker.update_cache_status.assert_awaited_once_with(
        model_name,
        {
            "model_version": model_name,
            "model_file_location": str(tmp_path),
            "cache_status": True,
        },
        model_type="audio",
    )


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize("cache_only", [False, True])
def test_oruk_fourier_rejects_non_vllm_engine_without_cuda_before_download(
    enable_virtual_env, cache_only
):
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(asr_vllm, "has_cuda_device", return_value=False),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
        patch.object(CacheManager, "cache") as cache,
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS["Oruk-Fourier-2B"]:
            generate_engine_config_by_model_name(model_spec)

        with pytest.raises(
            ValueError,
            match=r"cannot be run on engine transformers.*vLLM.*Linux.*NVIDIA CUDA",
        ):
            create_audio_model_instance(
                "uid",
                "Oruk-Fourier-2B",
                model_engine="transformers",
                enable_virtual_env=enable_virtual_env,
                _xinference_cache_only=cache_only,
            )
    cache.assert_not_called()


@pytest.mark.parametrize("model_engine", [None, "vLLM", "vllm"])
@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_oruk_fourier_launches_with_vllm_on_linux_cuda(
    linux_cuda_engines, model_engine, enable_virtual_env
):
    specs = BUILTIN_AUDIO_MODELS["Oruk-Fourier-2B"]
    assert len(specs) == 1
    assert specs[0].model_hub == "huggingface"
    assert specs[0].model_id == "oruk/oruk-fourier-2b"
    assert specs[0].model_revision == "8c2a8871f1304aa2f634da4fb95e24438c4945b9"
    assert list(AUDIO_ENGINES["Oruk-Fourier-2B"]) == ["vLLM"]
    assert set(get_supported_engines_for_model(specs)) == {"vLLM"}

    with patch.object(
        CacheManager, "cache", return_value="/fake/oruk-fourier-2b"
    ) as cache:
        model = create_audio_model_instance(
            "uid",
            "Oruk-Fourier-2B",
            model_engine=model_engine,
            enable_virtual_env=enable_virtual_env,
        )

    cache.assert_called_once_with()
    assert isinstance(model, VLLMQwen3ASRAudioModel)
    assert model.model_family.model_engine == "vLLM"
    assert model.model_family.model_hub == "huggingface"
    assert model.model_family.model_id == "oruk/oruk-fourier-2b"
    assert (
        model.model_family.model_revision == "8c2a8871f1304aa2f634da4fb95e24438c4945b9"
    )


@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_oruk_fourier_rejects_transformers_on_linux_cuda_before_download(
    linux_cuda_engines, enable_virtual_env
):
    with patch.object(CacheManager, "cache") as cache:
        with pytest.raises(ValueError, match="cannot be run on engine transformers"):
            create_audio_model_instance(
                "uid",
                "Oruk-Fourier-2B",
                model_engine="transformers",
                enable_virtual_env=enable_virtual_env,
            )
    cache.assert_not_called()


def test_oruk_fourier_engine_discovery_exposes_only_vllm(linux_cuda_engines):
    with patch.object(
        VLLMQwen3ASRAudioModel,
        "check_lib",
        return_value=(False, "Library 'vllm' is not installed"),
    ):
        params = get_engine_params_by_name_with_virtual_env(
            "audio", "Oruk-Fourier-2B", enable_virtual_env=True
        )

    assert set(params) == {"vLLM"}
    assert params["vLLM"][0]["model_format"] == "pytorch"
    assert params["vLLM"][0]["virtualenv_required"] is True


def test_qwen3_asr_vllm_virtualenv_rejects_non_cuda_host_before_download():
    with (
        patch.object(engine_platform, "system", return_value="Linux"),
        patch.object(asr_vllm, "has_cuda_device", return_value=False),
        patch.dict(AUDIO_ENGINES, {}, clear=True),
        patch.object(CacheManager, "cache") as cache,
    ):
        register_builtin_audio_engines()
        for model_spec in BUILTIN_AUDIO_MODELS["Qwen3-ASR-0.6B"]:
            generate_engine_config_by_model_name(model_spec)

        with pytest.raises(ValueError, match="Linux with an NVIDIA CUDA device"):
            create_audio_model_instance(
                "uid",
                "Qwen3-ASR-0.6B",
                model_engine="vLLM",
                enable_virtual_env=True,
            )
    cache.assert_not_called()
