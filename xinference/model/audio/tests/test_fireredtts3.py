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

from types import SimpleNamespace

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


def test_speech_rejects_negative_cross_fade(monkeypatch):
    model = _model("FireRedTTS3-Instruct")
    monkeypatch.setattr(
        model, "_prepare_sentences", lambda *args, **kwargs: ("en", ["hello"])
    )
    with pytest.raises(InvalidModelRequestError, match="cross_fade_ms"):
        model.speech("hello", voice="", instruct="calm", cross_fade_ms=-1)
