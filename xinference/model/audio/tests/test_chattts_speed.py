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
import types

import numpy as np
import pytest

from ....core.exceptions import InvalidModelRequestError
from .. import chattts as chattts_module
from .. import utils as audio_utils
from ..chattts import ChatTTSModel


class _InferCodeParams:
    def __init__(self, prompt, spk_emb):
        self.prompt = prompt
        self.spk_emb = spk_emb


class _FakeChat:
    InferCodeParams = _InferCodeParams

    def __init__(self):
        self.prompts = []

    def sample_random_speaker(self):
        return "speaker"

    def infer(self, texts, params_infer_code, stream):
        self.prompts.append(params_infer_code.prompt)
        return [np.zeros(240, dtype=np.float32)]


@pytest.fixture
def chattts(monkeypatch):
    module = types.ModuleType("ChatTTS")
    module.Chat = _FakeChat
    monkeypatch.setitem(sys.modules, "ChatTTS", module)
    monkeypatch.setattr(chattts_module, "_voice_seed", lambda voice: 0)
    monkeypatch.setattr(audio_utils, "audio_to_bytes", lambda **kwargs: b"audio")
    model = ChatTTSModel("chattts", "/nonexistent", None)  # type: ignore[arg-type]
    model._model = _FakeChat()
    return model


@pytest.mark.parametrize("speed", [0, -1.0, float("nan"), float("inf"), True])
def test_chattts_rejects_invalid_speed_before_synthesis(chattts, speed):
    with pytest.raises(InvalidModelRequestError, match="speed must be a positive"):
        chattts.speech("hello", voice="1", response_format="wav", speed=speed)
    assert chattts._model.prompts == []


@pytest.mark.parametrize(
    "speed, prompt",
    [
        (1.0, "[speed_5]"),
        (0.5, "[speed_2]"),
        (1.8, "[speed_9]"),
        (2.0, "[speed_9]"),
        (4.0, "[speed_9]"),
        (1e308, "[speed_9]"),
    ],
)
def test_chattts_speed_maps_to_an_existing_pace_token(chattts, speed, prompt):
    assert chattts.speech("hello", voice="1", response_format="wav", speed=speed)
    assert chattts._model.prompts == [prompt]
