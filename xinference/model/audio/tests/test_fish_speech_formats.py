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

import numpy as np
import pytest

from .. import utils as audio_utils
from ..fish_speech import FISH_AUDIO_S2_PRO, FishSpeechModel


@pytest.mark.parametrize("version", ["s1", "s2"])
@pytest.mark.parametrize("response_format", ["wav", "flac", "aac"])
def test_speech_accepts_formats_unknown_to_upstream(
    monkeypatch, version, response_format
):
    """The upstream request only allows a few formats, but we encode the audio."""
    # S1 needs tiktoken, which is optional.
    schema = pytest.importorskip(
        f"xinference.thirdparty.fish_speech_{version}.fish_speech.utils.schema"
    )

    class FakeEngine:
        def inference(self, request):
            audio = np.zeros(4, dtype=np.float32)
            yield SimpleNamespace(code="final", audio=(44100, audio), error=None)

    monkeypatch.setattr(
        audio_utils,
        "audio_to_bytes",
        lambda response_format, sample_rate, tensor: response_format.encode(),
    )
    spec = SimpleNamespace(model_name=FISH_AUDIO_S2_PRO)
    model = FishSpeechModel("fish", "/models/fish", spec, device="cpu")
    model._serve_reference_audio = schema.ServeReferenceAudio
    model._serve_tts_request = schema.ServeTTSRequest
    model._engine = FakeEngine()

    result = model.speech("Hello", "", response_format=response_format)

    assert result == response_format.encode()
