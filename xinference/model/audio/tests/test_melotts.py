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

import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("installed", [True, False])
def test_melotts_only_downloads_missing_tagger(monkeypatch, installed):
    from ..melotts import MeloTTSModel

    find = Mock(side_effect=None if installed else LookupError)
    download = Mock()
    nltk = SimpleNamespace(data=SimpleNamespace(find=find), download=download)
    monkeypatch.setitem(sys.modules, "nltk", nltk)
    monkeypatch.setitem(sys.modules, "melo.api", SimpleNamespace(TTS=Mock()))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    model = MeloTTSModel("melo", "unused", SimpleNamespace(language="EN"))
    model.load()
    find.assert_called_once_with("taggers/averaged_perceptron_tagger_eng/")
    if installed:
        download.assert_not_called()
    else:
        download.assert_called_once_with("averaged_perceptron_tagger_eng")


def test_melotts(setup):
    endpoint, _ = setup
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_name="MeloTTS-English-v3",
        model_type="audio",
        compile=False,
        download_hub="huggingface",
    )
    model = client.get_model(model_uid)
    input_string = (
        "chat T T S is a text to speech model designed for dialogue applications."
    )
    response = model.speech(input_string)
    assert type(response) is bytes
    assert len(response) > 0

    response = model.speech(input_string, voice="EN-Newest")
    assert type(response) is bytes
    assert len(response) > 0

    # Test openai API
    import openai

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    with client.audio.speech.with_streaming_response.create(
        model=model_uid, input=input_string, voice="EN-Newest"
    ) as response:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as f:
            response.stream_to_file(f.name)
            assert os.stat(f.name).st_size > 0


def test_melotts_pcm_response_format_returns_raw_s16le():
    import numpy as np

    from ..melotts import MeloTTSModel

    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5], dtype=np.float32)
    model = MeloTTSModel.__new__(MeloTTSModel)
    model._model = SimpleNamespace(
        hps=SimpleNamespace(
            data=SimpleNamespace(spk2id={"EN": 0}, sampling_rate=44100)
        ),
        tts_to_file=lambda **kwargs: samples,
    )

    output = model.speech("hello", voice="EN", response_format="pcm")

    assert np.frombuffer(output, dtype="<i2").tolist() == [
        0,
        16384,
        -16384,
        32767,
        -32768,
        32767,
        -32768,
    ]
