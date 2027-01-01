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

# /v1/audio/speech returns 400 only for InvalidModelRequestError and
# InvalidAudioInputError; anything else becomes a 500.

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ....core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ..cosyvoice import CosyVoiceModel
from ..f5tts_mlx import F5TTSMLXModel
from ..kokoro import KokoroModel
from ..kokoro_mlx import KokoroMLXModel
from ..kokoro_zh import KokoroZHModel
from ..megatts import MegaTTSModel
from ..melotts import MeloTTSModel
from ..mlx_audio import MLXAudioTTSModel
from ..qwen3_tts import Qwen3TTSModel


def _model(cls, model_name="tts", **attributes):
    model = cls.__new__(cls)
    spec = SimpleNamespace(model_name=model_name, model_family="tts")
    model._model_spec = model.model_family = spec
    model._model = MagicMock()
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


@pytest.mark.parametrize(
    "cls", [KokoroModel, KokoroZHModel, MegaTTSModel, MeloTTSModel, Qwen3TTSModel]
)
def test_stream_is_invalid_request(cls):
    with pytest.raises(InvalidModelRequestError, match="stream"):
        _model(cls).speech("hello", voice="", stream=True)


def test_kokoro_mlx_stream_is_invalid_request():
    with pytest.raises(InvalidModelRequestError, match="stream"):
        _model(KokoroMLXModel)._speech("hello", voice="", stream=True)


def test_f5tts_mlx_request_errors(monkeypatch):
    # The F5-TTS runtime is imported before the request is checked.
    for name in ("mlx", "mlx.core", "f5_tts_mlx", "f5_tts_mlx.generate"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "soundfile", ModuleType("soundfile"))
    model = _model(F5TTSMLXModel)

    with pytest.raises(InvalidModelRequestError, match="stream"):
        model._speech("hello", voice="", stream=True)
    with pytest.raises(InvalidAudioInputError, match="prompt_text"):
        model._speech("hello", voice="", prompt_speech=b"RIFF")


def test_megatts_voice_is_invalid_request():
    with pytest.raises(InvalidModelRequestError, match="does not support voice"):
        _model(MegaTTSModel).speech("hello", voice="echo")


@pytest.mark.parametrize(
    "model_name, voice, kwargs, message",
    [
        ("CosyVoice-300M", "", {}, "expect a prompt_speech"),
        (
            "CosyVoice-300M",
            "",
            {"prompt_speech": b"RIFF", "instruct_text": "happy"},
            "does not support instruct_text",
        ),
        (
            "CosyVoice-300M-SFT",
            "",
            {"prompt_speech": b"RIFF"},
            "does not support prompt_speech",
        ),
        (
            "CosyVoice-300M-SFT",
            "",
            {"prompt_text": "hi"},
            "does not support prompt_text",
        ),
        (
            "CosyVoice-300M-SFT",
            "",
            {"instruct_text": "happy"},
            "does not support instruct_text",
        ),
        (
            "CosyVoice-300M-Instruct",
            "",
            {"prompt_speech": b"RIFF"},
            "does not support prompt_speech",
        ),
        (
            "CosyVoice-300M-Instruct",
            "",
            {"prompt_text": "hi"},
            "does not support prompt_text",
        ),
        ("CosyVoice-300M-SFT", "echo", {}, "Invalid voice echo"),
    ],
)
def test_cosyvoice_request_errors(monkeypatch, model_name, voice, kwargs, message):
    monkeypatch.setattr(
        "xinference.model.audio.cosyvoice.set_all_random_seed", lambda seed: None
    )
    model = _model(CosyVoiceModel, model_name, _is_cosyvoice2=False)
    model._model.list_available_spks.return_value = ["alloy"]
    with pytest.raises(InvalidModelRequestError, match=message):
        model.speech("hello", voice, **kwargs)


@pytest.mark.parametrize(
    "model_name, voice, kwargs, message",
    [
        ("Qwen3-TTS-Base", "", {"language": "klingon"}, "is not supported"),
        ("Qwen3-TTS-Base", "", {"prompt_speech": b"RIFF"}, "prompt_text is required"),
        ("Qwen3-TTS-Base", "", {}, "add prompt speech"),
        ("Qwen3-TTS-CustomVoice", "echo", {}, "voice 'echo' is not supported"),
    ],
)
def test_qwen3_tts_request_errors(model_name, voice, kwargs, message):
    model = _model(Qwen3TTSModel, model_name)
    model._model.get_supported_languages.return_value = ["chinese"]
    model._model.get_supported_speakers.return_value = ["vivian"]
    with pytest.raises(InvalidModelRequestError, match=message):
        model.speech("hello", voice, **kwargs)


@pytest.mark.parametrize(
    "model_name, voice, message",
    [
        ("Qwen3-TTS-CustomVoice", "", "requires 'voice'"),
        ("Qwen3-TTS-CustomVoice", "echo", "Speaker 'echo' not supported"),
        ("Qwen3-TTS-VoiceDesign", "", "requires 'instruct'"),
    ],
)
def test_mlx_audio_qwen_request_errors(model_name, voice, message):
    model = _model(MLXAudioTTSModel, model_name)
    model._model.get_supported_speakers.return_value = ["vivian"]
    with pytest.raises(InvalidModelRequestError, match=message):
        model._validate_qwen_batch_request(voice, {})
