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
from ..cosyvoice import CosyVoiceModel


def _model(monkeypatch, calls):
    spec = SimpleNamespace(model_name="CosyVoice-300M-SFT")
    model = CosyVoiceModel("cosyvoice", "/nonexistent", spec)  # type: ignore[arg-type]
    model._model = object()
    monkeypatch.setattr(
        model, "_speech_handle", lambda *args: calls.append(args) or b"audio"
    )
    return model


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("speed", [0, -1.0, float("nan"), float("inf"), True])
def test_cosyvoice_rejects_invalid_speed_before_synthesis(monkeypatch, speed, stream):
    calls: list = []
    model = _model(monkeypatch, calls)

    with pytest.raises(InvalidModelRequestError, match="speed must be a positive"):
        model.speech("hello", voice="中文女", speed=speed, stream=stream)
    assert calls == []


def test_cosyvoice_passes_a_valid_speed_through(monkeypatch):
    calls: list = []
    model = _model(monkeypatch, calls)

    assert model.speech("hello", voice="中文女", speed=1.5) == b"audio"
    assert calls[0][-1] == 1.5
