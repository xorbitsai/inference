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

import sys
from types import ModuleType, SimpleNamespace

import pytest

from ....core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ..fireredtts3 import FireRedTTS3Model


def _model(model_name):
    spec = SimpleNamespace(model_name=model_name, model_ability=["text2audio"])
    model = FireRedTTS3Model("fireredtts3", "/unused", spec)  # type: ignore[arg-type]
    model._model = object()
    return model


@pytest.mark.parametrize(
    "model_name, options, error, message",
    [
        (
            "FireRedTTS3-Base",
            {"stream": True},
            InvalidModelRequestError,
            "does not support streaming",
        ),
        (
            "FireRedTTS3-Base",
            {"prompt_text": "hello"},
            InvalidAudioInputError,
            "requires reference audio in `prompt_speech`",
        ),
        (
            "FireRedTTS3-Base",
            {"prompt_speech": b"ref"},
            InvalidModelRequestError,
            "requires the reference audio transcript",
        ),
        (
            "FireRedTTS3-Instruct",
            {"prompt_speech": b"ref", "prompt_text": " "},
            InvalidModelRequestError,
            "requires the reference audio transcript",
        ),
        (
            "FireRedTTS3-Instruct",
            {},
            InvalidModelRequestError,
            "requires a voice design instruction",
        ),
    ],
)
def test_speech_rejects_invalid_requests(model_name, options, error, message):
    with pytest.raises(error, match=message):
        _model(model_name).speech("hello", voice="", **options)


@pytest.mark.parametrize(
    "cross_fade_ms",
    [-1, "bad", None, float("nan"), float("inf"), pytest.param(10**400, id="huge")],
)
def test_speech_rejects_invalid_cross_fade(monkeypatch, cross_fade_ms):
    model = _model("FireRedTTS3-Instruct")
    monkeypatch.setattr(
        model, "_prepare_sentences", lambda *args, **kwargs: ("en", ["hello"])
    )
    with pytest.raises(InvalidModelRequestError, match="cross_fade_ms"):
        model.speech("hello", voice="", instruct="calm", cross_fade_ms=cross_fade_ms)


def _fake_text_normalize(monkeypatch, normalizer):
    module = ModuleType("fireredtts3.utils.text_normalize")
    module.clean_text = lambda text: text  # type: ignore[attr-defined]
    module.clean_tn_spaces = lambda text: text  # type: ignore[attr-defined]
    module.detect_language = lambda text: "English"  # type: ignore[attr-defined]
    module.split_paragraph = lambda text, **kwargs: [text]  # type: ignore[attr-defined]
    for name in ("fireredtts3", "fireredtts3.utils"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "fireredtts3.utils.text_normalize", module)
    model = _model("FireRedTTS3-Instruct")
    model._normalizer = normalizer
    return model


def test_prepare_sentences_rejects_blank_input(monkeypatch):
    model = _fake_text_normalize(monkeypatch, None)
    with pytest.raises(InvalidModelRequestError, match="non-empty string"):
        model._prepare_sentences("   ", "English", {"do_split": False})


def test_prepare_sentences_rejects_input_emptied_by_normalization(monkeypatch):
    model = _fake_text_normalize(monkeypatch, lambda text: " ")
    with pytest.raises(
        InvalidModelRequestError, match="empty after text normalization"
    ):
        model._prepare_sentences("hello", "English", {"do_split": False})
