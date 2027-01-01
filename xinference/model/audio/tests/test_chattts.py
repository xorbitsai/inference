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

import base64
import inspect
import io
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_voice_seed_hashes_utf8_bytes(monkeypatch):
    from ..chattts import _voice_seed

    inputs = []
    fake_xxhash = SimpleNamespace(
        xxh32_intdigest=lambda value: inputs.append(value) or 42
    )
    monkeypatch.setitem(sys.modules, "xxhash", fake_xxhash)

    assert _voice_seed("") == 42
    assert _voice_seed("测试音色") == 42
    assert inputs == [b"", "测试音色".encode("utf-8")]


def _speaker_embedding() -> str:
    import torch

    # ChatTTS uses a 768-dimensional GPT embedding. Keep its RNG local.
    buffer = io.BytesIO()
    torch.save(torch.randn(768, generator=torch.Generator().manual_seed(42)), buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize("encoder", ["current", "legacy", "wrong-size"])
def test_chattts_uses_supplied_speaker(monkeypatch, encoder):
    from .. import chattts, utils
    from ..chattts import ChatTTSModel

    chat_class = Mock()
    monkeypatch.setitem(sys.modules, "ChatTTS", SimpleNamespace(Chat=chat_class))
    monkeypatch.setattr(utils, "audio_to_bytes", lambda **kwargs: b"audio")
    encode = Mock(return_value="encoded")
    chat = SimpleNamespace(infer=Mock(return_value=[np.zeros(240, dtype=np.float32)]))
    if encoder == "legacy":
        chat._encode_spk_emb = encode
    else:
        dim = 512 if encoder == "wrong-size" else 768
        chat.speaker = SimpleNamespace(_encode=encode, dim=dim)
    if encoder == "wrong-size":
        import torch

        monkeypatch.setattr(torch.backends, "cudnn", SimpleNamespace())
        monkeypatch.setattr(chattts, "_voice_seed", lambda voice: 0)
        monkeypatch.setattr(chattts, "set_all_random_seed", Mock())
        chat.sample_random_speaker = Mock(return_value="fallback")
    model = ChatTTSModel("chattts", "unused", SimpleNamespace())
    model._model = chat
    assert model.speech("test", voice=_speaker_embedding()) == b"audio"
    speaker = chat_class.InferCodeParams.call_args.kwargs["spk_emb"]
    if encoder == "wrong-size":
        encode.assert_not_called()
        assert speaker == "fallback"
    else:
        encode.assert_called_once()
        assert encode.call_args.args[0].shape == (768,)
        assert speaker == "encoded"


def test_chattts(setup_real_actor_pool):
    endpoint, _ = setup_real_actor_pool
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_name="ChatTTS",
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

    speaker = _speaker_embedding()
    response = model.speech(input_string, voice=speaker)
    assert type(response) is bytes
    assert len(response) > 0

    response = model.speech(input_string, stream=True)
    assert inspect.isgenerator(response)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as f:
        i = 0
        for chunk in response:
            f.write(chunk)
            i += 1
            assert type(chunk) is bytes
            assert len(chunk) > 0
        assert i > 5

    # Test openai API
    import openai

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    with client.audio.speech.with_streaming_response.create(
        model=model_uid, input=input_string, voice="echo", response_format="pcm"
    ) as response:
        with tempfile.NamedTemporaryFile(suffix=".pcm", delete=True) as f:
            response.stream_to_file(f.name)
            assert os.stat(f.name).st_size > 0
