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

import pytest

from ....core.exceptions import InvalidModelRequestError
from ..melotts import MeloTTSModel


class _FakeMeloTTS:
    def __init__(self):
        self.calls = []

        class _Data:
            spk2id = {"EN-US": 0}
            sampling_rate = 44100

        class _Hps:
            data = _Data()

        self.hps = _Hps()

    def tts_to_file(self, **kwargs):
        self.calls.append(kwargs)
        return [0.0] * 16


@pytest.mark.parametrize("speed", [0, -1.0, float("nan"), float("inf"), True])
def test_melotts_rejects_invalid_speed_before_synthesis(speed):
    model = MeloTTSModel("melo", "/nonexistent", None)  # type: ignore[arg-type]
    fake = _FakeMeloTTS()
    model._model = fake

    with pytest.raises(InvalidModelRequestError, match="speed must be a positive"):
        model.speech("hello", voice="EN-US", response_format="wav", speed=speed)
    assert fake.calls == []


def test_melotts_passes_a_valid_speed_through():
    model = MeloTTSModel("melo", "/nonexistent", None)  # type: ignore[arg-type]
    fake = _FakeMeloTTS()
    model._model = fake

    assert model.speech("hello", voice="EN-US", response_format="wav", speed=1.5)
    assert fake.calls[0]["speed"] == 1.5
