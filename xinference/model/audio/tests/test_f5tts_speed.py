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

from ....core.exceptions import InvalidModelRequestError
from ..f5tts import F5TTSModel


def _model(monkeypatch, calls):
    # speech() imports f5_tts and tomli; stand in for them so no model or
    # optional dependency is needed.
    for name in ("f5_tts", "tomli"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    model = F5TTSModel("f5", "/nonexistent", None)  # type: ignore[arg-type]
    model._model = object()

    def fake_infer(**kwargs):
        calls.append(kwargs)
        return 24000, [0.0] * 16

    monkeypatch.setattr(model, "_infer", fake_infer)
    return model


@pytest.mark.parametrize("speed", [0, -1.0, float("nan"), float("inf"), True])
def test_f5tts_rejects_invalid_speed_before_synthesis(monkeypatch, speed):
    calls: list = []
    model = _model(monkeypatch, calls)

    with pytest.raises(InvalidModelRequestError, match="speed must be a positive"):
        model.speech(
            "hello",
            voice="",
            response_format="wav",
            speed=speed,
            prompt_speech=b"ref",
            prompt_text="reference",
        )
    assert calls == []


def test_f5tts_passes_a_valid_speed_through(monkeypatch):
    calls: list = []
    model = _model(monkeypatch, calls)

    assert model.speech(
        "hello",
        voice="",
        response_format="wav",
        speed=1.5,
        prompt_speech=b"ref",
        prompt_text="reference",
    )
    assert calls[0]["speed"] == 1.5
