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

# CI: linux

import base64
import io
import json
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ....core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ...utils import ModelArtifactSource
from .. import engine, load_model_family_from_json
from ..core import create_audio_model_instance, get_audio_cache_manager, match_audio
from ..engine_family import AUDIO_ENGINES
from ..zonos3_small import Zonos3SmallModel
from ..zonos3_small_cache import (
    GGML_BACKBONE_FILES,
    GGML_SHARED_FILES,
    NATIVE_EXPERT_FILES,
    NATIVE_SHARED_FILES,
    TRANSFORMERS_BASE_FILES,
    ZAC_FILES,
    ZAC_MODEL_ID,
    ZAC_SUBDIR,
    Zonos3SmallCacheManager,
)

MODEL = "ZONOS3-Small"


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps(
        {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")


def _make_wav_bytes(frames: int = 441, channels: int = 1, rate: int = 44100) -> bytes:
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    data = (
        np.zeros((frames, channels), dtype=np.float32)
        if channels > 1
        else np.zeros(frames, dtype=np.float32)
    )
    sf.write(buf, data, rate, format="WAV")
    return buf.getvalue()


@pytest.mark.parametrize(
    "hub, revision", [("huggingface", "main"), ("modelscope", "master")]
)
@pytest.mark.parametrize(
    "backend, quantization, expected_quant, model_class",
    [
        ("transformers", None, None, engine.TransformersZonos3SmallAudioModel),
        ("PyTorch", None, "q8", engine.PyTorchZonos3SmallAudioModel),
        ("PyTorch", "nvfp4", "nvfp4", engine.PyTorchZonos3SmallAudioModel),
        ("PyTorch", "bf16", "bf16", engine.PyTorchZonos3SmallAudioModel),
        ("SGLang-Omni", None, None, engine.SGLangOmniZonos3SmallAudioModel),
        ("GGML", None, "q4_0", engine.GGMLZonos3SmallAudioModel),
        ("GGML", "q8_0", "q8_0", engine.GGMLZonos3SmallAudioModel),
    ],
)
def test_catalog_and_dispatch(
    monkeypatch,
    tmp_path,
    hub,
    revision,
    backend,
    quantization,
    expected_quant,
    model_class,
):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: True)
    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        engine.GGMLZonos3SmallAudioModel,
        "_find_server",
        classmethod(lambda _cls: "/usr/local/bin/audiocpp_server"),
    )
    spec = match_audio(MODEL, hub, model_engine=backend, quantization=quantization)
    assert (spec.model_hub, spec.model_revision, spec.model_id) == (
        hub,
        revision,
        "Zyphra/ZONOS3-Small",
    )
    assert spec.quantization == expected_quant
    assert len(spec.model_lang) == 43
    assert set(spec.model_ability) == {
        "text2audio",
        "text2audio_zero_shot",
        "text2audio_voice_cloning",
        "text2audio_voice_design",
        "audio2text",
    }

    cache_manager = get_audio_cache_manager(spec)
    assert isinstance(cache_manager, Zonos3SmallCacheManager)
    assert cache_manager.get_cache_dir().endswith("-modelscope") == (
        hub == "modelscope"
    )

    monkeypatch.setattr(Zonos3SmallCacheManager, "cache", lambda _self: str(tmp_path))
    model = create_audio_model_instance(
        "zonos3-small",
        MODEL,
        download_hub=hub,
        model_engine=backend.lower(),
        quantization=quantization,
    )
    assert isinstance(model, model_class)
    assert model.model_family.model_engine == backend
    assert model.model_family.quantization == expected_quant


def test_default_engine_and_quantizations():
    assert next(iter(AUDIO_ENGINES[MODEL])) == "transformers"
    assert set(AUDIO_ENGINES[MODEL]) == {
        "transformers",
        "PyTorch",
        "SGLang-Omni",
        "GGML",
    }
    assert AUDIO_ENGINES[MODEL]["PyTorch"][0]["quantizations"] == [
        "q8",
        "nvfp4",
        "bf16",
    ]
    assert AUDIO_ENGINES[MODEL]["GGML"][0]["quantizations"] == ["q4_0", "q8_0"]


def test_engine_discovery_marks_virtualenv_required_without_host_libs(monkeypatch):
    import importlib.util

    from ...utils import get_engine_params_by_name_with_virtual_env

    monkeypatch.setattr(engine, "has_cuda_device", lambda: True)
    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        engine.GGMLZonos3SmallAudioModel,
        "_find_server",
        classmethod(lambda _cls: "/usr/local/bin/audiocpp_server"),
    )
    monkeypatch.setattr(
        engine.PyTorchZonos3SmallAudioModel,
        "_find_server",
        classmethod(lambda _cls: None),
    )
    real_find_spec = importlib.util.find_spec

    def missing_optional(name, *args, **kwargs):
        if name in {"soundfile", "sglang", "sglang_omni", "cutlass", "zonos3"}:
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", missing_optional)
    params = get_engine_params_by_name_with_virtual_env(
        "audio", MODEL, enable_virtual_env=True
    )
    for backend in ("transformers", "PyTorch", "SGLang-Omni", "GGML"):
        assert isinstance(
            params[backend], list
        ), f"{backend} unexpectedly: {params[backend]}"
        assert params[backend][0]["virtualenv_required"] is True
    assert params["PyTorch"][0]["quantizations"] == ["q8", "nvfp4", "bf16"]
    assert params["GGML"][0]["quantizations"] == ["q4_0", "q8_0"]


def test_cache_config_allow_patterns_are_engine_scoped(monkeypatch):
    from xoscar.virtualenv.core import filter_requirements

    monkeypatch.setattr("xinference.model.audio._need_filter", lambda _: False)
    families = {}
    load_model_family_from_json("models", families)
    specs = families[MODEL]
    assert len(specs) == 14  # 7 engine/quant configs x 2 hubs

    for spec in specs:
        packages = filter_requirements(
            spec.virtualenv.packages, engine=spec.engine.lower()
        )
        assert "soundfile>=0.13.1" in packages
        assert "numpy>=1.26" in packages
        assert "httpx>=0.27" in packages
        assert any(pkg.startswith("transformers @ ") for pkg in packages) == (
            spec.engine == "transformers"
        )
        assert ("nvidia-cutlass-dsl==4.8.0" in packages) == (spec.engine == "PyTorch")
        assert ("quack-kernels==0.6.5" in packages) == (spec.engine == "PyTorch")
        assert not any("github.com/Zyphra/ZONOS3-Small" in pkg for pkg in packages)
        assert any(pkg.startswith("sglang-omni @ ") for pkg in packages) == (
            spec.engine == "SGLang-Omni"
        )
        assert ("torchaudio===2.11.0" in packages) == (spec.engine == "SGLang-Omni")

    ggml_q4 = next(
        s
        for s in specs
        if s.engine == "GGML"
        and s.quantization == "q4_0"
        and s.model_hub == "modelscope"
    )
    assert set(ggml_q4.cache_config["allow_patterns"]) == {
        "gguf/backbone-q4_0.gguf",
        "gguf/refcomp.gguf",
        "gguf/wave-encoder.gguf",
        "gguf/zac.gguf",
    }

    pytorch_nvfp4 = next(
        s
        for s in specs
        if s.engine == "PyTorch"
        and s.quantization == "nvfp4"
        and s.model_hub == "huggingface"
    )
    patterns = set(pytorch_nvfp4.cache_config["allow_patterns"])
    assert "zonos3/lm_experts_nvfp4.safetensors" in patterns
    assert "zonos3/lm_experts_q8.safetensors" not in patterns
    assert "zonos3/lm_experts_bf16.safetensors" not in patterns
    assert not any(p.startswith("gguf/") or p.startswith("lm/") for p in patterns)


@pytest.mark.parametrize("backend", ["PyTorch", "SGLang-Omni"])
def test_cuda_only_engines_fail_before_download_without_cuda(monkeypatch, backend):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: False)
    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    cache = Mock()
    monkeypatch.setattr(Zonos3SmallCacheManager, "cache", cache)
    with pytest.raises(ValueError, match="requires Linux with NVIDIA CUDA"):
        create_audio_model_instance("zonos3-small", MODEL, model_engine=backend)
    cache.assert_not_called()


def test_ggml_fails_before_download_without_audiocpp_server(monkeypatch):
    monkeypatch.setattr(
        engine.GGMLZonos3SmallAudioModel,
        "_find_server",
        classmethod(lambda _cls: None),
    )
    cache = Mock()
    monkeypatch.setattr(Zonos3SmallCacheManager, "cache", cache)
    with pytest.raises(ValueError, match="audiocpp_server"):
        create_audio_model_instance("zonos3-small", MODEL, model_engine="GGML")
    cache.assert_not_called()


@pytest.mark.parametrize(
    "hub, expected_rev", [("modelscope", "master"), ("huggingface", "main")]
)
def test_cache_manager_transformers_fetches_zac_from_same_hub(
    monkeypatch, tmp_path, hub, expected_rev
):
    from .... import constants

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def fake_snapshot_download(self, repo_id, *, revision=None, allow_patterns=None):
        calls.append((self.hub, repo_id, revision, list(allow_patterns or [])))
        snap = tmp_path / "snaps" / repo_id.replace("/", "_")
        snap.mkdir(parents=True, exist_ok=True)
        if repo_id == "Zyphra/ZONOS3-Small":
            for name in TRANSFORMERS_BASE_FILES:
                target = snap / name
                if name == "model.safetensors.index.json":
                    target.write_text(
                        json.dumps(
                            {"weight_map": {"w": "model-00001-of-00001.safetensors"}}
                        ),
                        encoding="utf-8",
                    )
                elif name.endswith(".safetensors"):
                    _write_minimal_safetensors(target)
                else:
                    target.write_text("{}", encoding="utf-8")
            _write_minimal_safetensors(snap / "model-00001-of-00001.safetensors")
        elif repo_id == ZAC_MODEL_ID:
            for name in ZAC_FILES:
                target = snap / name
                if name.endswith(".safetensors"):
                    _write_minimal_safetensors(target)
                else:
                    target.write_text("{}", encoding="utf-8")
        return str(snap)

    monkeypatch.setattr(
        ModelArtifactSource, "snapshot_download", fake_snapshot_download
    )

    spec = match_audio(MODEL, hub, model_engine="transformers")
    manager = Zonos3SmallCacheManager(spec)
    assert manager.get_cache_status() is False

    cached_dir = Path(manager.cache())
    assert manager.get_cache_status() is True
    assert (cached_dir / "model-00001-of-00001.safetensors").is_file()
    assert all((cached_dir / ZAC_SUBDIR / name).is_file() for name in ZAC_FILES)

    assert len(calls) == 2
    assert calls[0][:3] == (hub, "Zyphra/ZONOS3-Small", expected_rev)
    assert calls[1][:3] == (hub, ZAC_MODEL_ID, expected_rev)
    assert set(calls[1][3]) == set(ZAC_FILES)

    # Re-calling cache() when already complete performs no new downloads.
    manager.cache()
    assert len(calls) == 2

    # Removing ZAC-1 marks cache incomplete and re-fetches only ZAC-1 from the same hub.
    (cached_dir / ZAC_SUBDIR / "model.safetensors").unlink()
    assert manager.get_cache_status() is False
    manager.cache()
    assert len(calls) == 3
    assert calls[2] == (hub, ZAC_MODEL_ID, expected_rev, ["model.safetensors"])


def test_cache_manager_ggml_and_native_download_only_required_files(
    monkeypatch, tmp_path
):
    from .... import constants

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def fake_snapshot_download(self, repo_id, *, revision=None, allow_patterns=None):
        calls.append((self.hub, repo_id, revision, list(allow_patterns or [])))
        snap = tmp_path / "snaps" / f"{len(calls)}"
        for rel in allow_patterns or []:
            target = snap / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith(".safetensors"):
                _write_minimal_safetensors(target)
            else:
                target.write_bytes(b"GGUF-DATA")
        return str(snap)

    monkeypatch.setattr(
        ModelArtifactSource, "snapshot_download", fake_snapshot_download
    )

    ggml_spec = match_audio(
        MODEL, "modelscope", model_engine="GGML", quantization="q4_0"
    )
    ggml_mgr = Zonos3SmallCacheManager(ggml_spec)
    ggml_dir = Path(ggml_mgr.cache())
    assert ggml_mgr.get_cache_status() is True
    assert not (ggml_dir / ZAC_SUBDIR).exists()
    assert calls[0][:3] == ("modelscope", "Zyphra/ZONOS3-Small", "master")
    assert set(calls[0][3]) == set(GGML_SHARED_FILES + (GGML_BACKBONE_FILES["q4_0"],))

    native_spec = match_audio(
        MODEL, "modelscope", model_engine="PyTorch", quantization="nvfp4"
    )
    native_mgr = Zonos3SmallCacheManager(native_spec)
    native_mgr.cache()
    assert native_mgr.get_cache_status() is True
    assert set(calls[1][3]) == set(
        NATIVE_SHARED_FILES + (NATIVE_EXPERT_FILES["nvfp4"],)
    )


def test_transformers_loads_zac_locally_without_hub_fallback(monkeypatch, tmp_path):
    zac_dir = tmp_path / ZAC_SUBDIR
    zac_dir.mkdir()
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "audio_eos_token_id": 4096,
                "audio_pad_token_id": 4097,
                "audio_tokenizer": {
                    "audio_tokenizer_class": "ZacModel",
                    "audio_tokenizer_name_or_path": ZAC_MODEL_ID,
                },
                "num_codebooks": 10,
                "audio_latents_stride": 4,
                "tts_audio_latents_stride": 2,
                "processor_class": "Zonos3SmallProcessor",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    seen = {}

    class FakeZacModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen["zac_from_pretrained"] = (path, kwargs)
            return cls()

        def eval(self):
            return self

        def to(self, device):
            seen["zac_device"] = device
            return self

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen["tokenizer"] = (path, kwargs)
            return "TOK"

    class FakeAutoFeatureExtractor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen["fe_calls"] = seen.get("fe_calls", []) + [(path, kwargs)]
            if path == str(tmp_path):
                raise OSError("no preprocessor_config.json in model root")
            return "FE"

    class FakeProcessor:
        def __init__(
            self,
            tokenizer,
            feature_extractor,
            audio_tokenizer=None,
            chat_template=None,
            num_codebooks=10,
            audio_stream_eos_id=4096,
            audio_stream_bos_id=4097,
            audio_latents_stride=8,
            tts_audio_latents_stride=2,
        ):
            seen["processor_init"] = {
                "tokenizer": tokenizer,
                "feature_extractor": feature_extractor,
                "audio_tokenizer": audio_tokenizer,
                "chat_template": chat_template,
                "num_codebooks": num_codebooks,
                "audio_stream_eos_id": audio_stream_eos_id,
                "audio_stream_bos_id": audio_stream_bos_id,
                "audio_latents_stride": audio_latents_stride,
                "tts_audio_latents_stride": tts_audio_latents_stride,
            }

    fake_transformers = ModuleType("transformers")
    fake_transformers.ZacModel = FakeZacModel
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoFeatureExtractor = FakeAutoFeatureExtractor
    fake_transformers.Zonos3SmallProcessor = FakeProcessor
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    spec = match_audio(MODEL, "modelscope", model_engine="transformers")
    model = engine.TransformersZonos3SmallAudioModel("uid", str(tmp_path), spec)
    processor, zac = model._load_local_processor(str(zac_dir), "cpu", "float32")
    assert isinstance(processor, FakeProcessor)
    assert isinstance(zac, FakeZacModel)
    assert seen["zac_from_pretrained"] == (
        str(zac_dir),
        {"local_files_only": True, "dtype": "float32"},
    )
    assert seen["tokenizer"] == (str(tmp_path), {"local_files_only": True})
    assert seen["fe_calls"] == [
        (str(tmp_path), {"local_files_only": True}),
        (str(zac_dir), {"local_files_only": True}),
    ]
    assert seen["processor_init"]["audio_tokenizer"] is zac
    assert seen["processor_init"]["audio_latents_stride"] == 4
    assert seen["processor_init"]["audio_stream_eos_id"] == 4096
    assert seen["processor_init"]["audio_stream_bos_id"] == 4097
    assert seen["processor_init"]["chat_template"] == "{{ messages }}"


def test_transformers_speech_asr_translate_and_chat(tmp_path):
    sf = pytest.importorskip("soundfile")
    import torch

    spec = match_audio(MODEL, "modelscope", model_engine="transformers")
    model = engine.TransformersZonos3SmallAudioModel("uid", str(tmp_path), spec)

    class FakeInputs(dict):
        def to(self, _device):
            return self

    recorded = {}

    class FakeProcessor:
        def apply_chat_template(self, conversation, **kwargs):
            recorded["chat_template"] = (conversation, kwargs)
            return FakeInputs(input_ids=torch.zeros((1, 4), dtype=torch.long))

        def apply_transcription_request(self, audio, prompt=None, pauses=False):
            recorded["asr_request"] = (audio, prompt, pauses)
            return FakeInputs(input_ids=torch.zeros((1, 3), dtype=torch.long))

        def decode(self, audio_sequences, sequences):
            recorded["decoded_audio"] = (audio_sequences, sequences)
            return torch.ones(441, dtype=torch.float32) * 0.25

        def decode_text(self, tokens):
            recorded["decoded_text_shape"] = tuple(tokens.shape)
            return ["hello world"]

    class FakeModel:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            recorded["generate_kwargs"] = kwargs
            if kwargs.get("return_dict_in_generate"):
                return SimpleNamespace(
                    audio_sequences=torch.zeros((1, 5, 10), dtype=torch.long),
                    sequences=torch.zeros((1, 5), dtype=torch.long),
                )
            return torch.zeros((1, 7), dtype=torch.long)

    model._processor = FakeProcessor()
    model._audio_tokenizer = SimpleNamespace(
        config=SimpleNamespace(sampling_rate=44100)
    )
    model._model = FakeModel()

    # 1. TTS + voice cloning + prompt_text + instruct
    ref_wav = _make_wav_bytes(441)
    out_wav = model.speech(
        "Hello there",
        "default",
        "wav",
        prompt_speech=ref_wav,
        prompt_text="Reference transcript",
        instruct="Warm narration",
        seed=42,
        top_k=40,
        max_new_tokens=120,
    )
    info = sf.info(io.BytesIO(out_wav))
    assert (info.frames, info.channels, info.samplerate) == (441, 1, 44100)
    conv, tmpl_kwargs = recorded["chat_template"]
    assert tmpl_kwargs["task"] == "tts"
    assert conv[0]["role"] == "system"
    assert any(p.get("text") == "Reference transcript" for p in conv[0]["content"])
    assert any(p.get("text") == "Warm narration" for p in conv[0]["content"])
    assert conv[1]["content"][0]["text"] == "Hello there"

    # 2. ASR transcription
    asr = model.transcriptions(
        ref_wav,
        prompt="Prior sentence.",
        instructions="Keep punctuation.",
        speaker_labels=True,
    )
    assert asr == {"text": "hello world"}
    assert "Keep punctuation." in recorded["asr_request"][1]
    assert "[speaker:k]" in recorded["asr_request"][1]
    assert "Prior sentence." in recorded["asr_request"][1]

    # 3. Speech translation
    tr = model.translations(ref_wav, language="fr")
    assert tr == {"text": "hello world"}
    assert recorded["asr_request"][1] == "Translate the speech into French."

    # 4. Omni chat with inline base64 input_audio
    b64 = base64.b64encode(ref_wav).decode("ascii")
    resp = model.chat(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": b64, "format": "wav"},
                    },
                    {"type": "text", "text": "Describe the audio."},
                ],
            }
        ],
        {"task": "caption", "max_tokens": 128},
    )
    assert resp["choices"][0]["message"]["content"] == "hello world"
    assert recorded["chat_template"][1]["task"] == "caption"


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"voice": "Savannah"}, InvalidModelRequestError),
        ({"speed": 1.2}, InvalidModelRequestError),
        ({"stream": True, "response_format": "pcm"}, InvalidModelRequestError),
        ({"prompt_text": "orphan"}, InvalidModelRequestError),
        ({"instruct": "a", "instructions": "b"}, InvalidModelRequestError),
        ({"top_p": float("nan")}, InvalidModelRequestError),
        ({"temperature": 10**400}, InvalidModelRequestError),
        ({"prompt_speech": b"not-audio"}, InvalidAudioInputError),
    ],
)
def test_validate_speech_before_generation(monkeypatch, tmp_path, kwargs, error):
    pytest.importorskip("soundfile")
    spec = match_audio(MODEL, "huggingface", model_engine="transformers")
    model = Zonos3SmallModel("uid", str(tmp_path), spec)
    generate = Mock()
    monkeypatch.setattr(model, "_generate_speech", generate)
    with pytest.raises(error):
        model.speech("Hello", **kwargs)
    generate.assert_not_called()


def test_validate_asr_and_chat_errors(tmp_path):
    wav = _make_wav_bytes(441)
    spec = match_audio(MODEL, "huggingface", model_engine="transformers")
    model = Zonos3SmallModel("uid", str(tmp_path), spec)

    with pytest.raises(InvalidModelRequestError, match="cannot both be enabled"):
        model.transcriptions(wav, speaker_labels=True, pauses=True)
    with pytest.raises(InvalidModelRequestError, match="timestamp_granularities"):
        model.transcriptions(wav, timestamp_granularities=["word"])
    with pytest.raises(
        InvalidModelRequestError, match="translations cannot be combined"
    ):
        model.translations(wav, language="en", speaker_labels=True)
    with pytest.raises(InvalidAudioInputError, match="data: URLs"):
        model.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio_url",
                            "audio_url": {"url": "https://example.com/a.wav"},
                        }
                    ],
                }
            ]
        )
