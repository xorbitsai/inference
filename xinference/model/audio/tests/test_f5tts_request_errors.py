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
from types import ModuleType

import pytest

from ....core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ..f5tts import F5TTSModel


@pytest.fixture
def model(monkeypatch):
    # speech() imports the F5-TTS runtime before validating the request; the
    # checks below must not need it.
    for name in ("f5_tts", "soundfile", "tomli"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    return F5TTSModel.__new__(F5TTSModel)


def test_stream_is_invalid_request(model):
    # /v1/audio/speech returns 400 only for InvalidModelRequestError and
    # InvalidAudioInputError; anything else becomes a 500.
    with pytest.raises(InvalidModelRequestError, match="stream"):
        model.speech("hello", voice="default", stream=True)


def test_prompt_speech_without_text_is_invalid_audio_input(model):
    with pytest.raises(InvalidAudioInputError, match="prompt_text"):
        model.speech("hello", voice="default", prompt_speech=b"RIFF")
