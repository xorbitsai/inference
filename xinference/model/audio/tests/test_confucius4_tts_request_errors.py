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

from ....core.exceptions import InvalidModelRequestError
from ..confucius4_tts import Confucius4TTSModel


@pytest.fixture
def model(tmp_path):
    spec = SimpleNamespace(
        model_name="Confucius4-TTS",
        model_family="Confucius4-TTS",
        model_ability=["text2audio", "text2audio_voice_cloning"],
    )
    model = Confucius4TTSModel("confucius", str(tmp_path), spec)
    model._model = object()
    return model


@pytest.mark.parametrize(
    "text, options, message",
    [
        ("Hello", {"stream": True}, "does not support streaming"),
        ("  ", {}, "input must be a non-empty string"),
        ("Hello", {"language": "xx"}, "Unsupported Confucius4-TTS language: xx"),
    ],
)
def test_speech_rejects_invalid_request_options(model, text, options, message):
    with pytest.raises(InvalidModelRequestError, match=message):
        model.speech(text, prompt_speech=b"reference", **options)
