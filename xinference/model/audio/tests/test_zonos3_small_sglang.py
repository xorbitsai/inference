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
import io
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ....core.exceptions import InvalidModelRequestError
from ..zonos3_small_cache import SGLANG_MODEL_FILES
from ..zonos3_small_sglang import SGLangOmniZonos3SmallModel

SAMPLE = np.array([0.5, -0.5], dtype=np.float32)
WAVEFORM = {"audio_waveform": SAMPLE.tobytes(), "sample_rate": 44100}


@pytest.mark.parametrize("platform,version", [("linux", (3, 13)), ("darwin", (3, 12))])
def test_sglang_rejects_unsupported_runtime(monkeypatch, tmp_path, platform, version):
    monkeypatch.setattr(
        "xinference.model.audio.zonos3_small_sglang.sys",
        SimpleNamespace(platform=platform, version_info=version),
    )
    model = SGLangOmniZonos3SmallModel("uid", str(tmp_path), SimpleNamespace())
    with pytest.raises(ValueError, match="requires Linux and Python 3.11 or 3.12"):
        model.load()


@pytest.fixture
def sglang_model(monkeypatch, tmp_path):
    events = []

    class Config:
        def __init__(self, model_path):
            self.model_path = model_path
            self.stages = [SimpleNamespace(gpu=0) for _ in range(3)]

    class StreamMessage(SimpleNamespace):
        pass

    class Runner:
        def __init__(self, config):
            self.config = config
            self.coordinator = self

        async def start(self, timeout):
            events.append(("start", self.config))

        async def submit(self, request_id, request):
            events.append(("submit", request))
            if getattr(request, "metadata", None) == {"task": "asr"} or isinstance(
                request.inputs, list
            ):
                return {"text": "recognized text"}
            return WAVEFORM

        async def stream(self, request_id, request):
            events.append(("stream", request))
            try:
                yield StreamMessage(modality="audio", chunk=WAVEFORM)
                yield SimpleNamespace(result=WAVEFORM)
            finally:
                events.append(("close", request_id))

        async def stop(self):
            events.append(("stop", self.config))

    for name, members in {
        "sglang_omni.models.zonos3.config": {"Zonos3PipelineConfig": Config},
        "sglang_omni.pipeline.mp_runner": {"MultiProcessPipelineRunner": Runner},
        "sglang_omni.proto": {
            "OmniRequest": SimpleNamespace,
            "StreamMessage": StreamMessage,
        },
        "torch": {
            "device": lambda value: SimpleNamespace(type="cuda", index=1),
            "cuda": SimpleNamespace(is_available=lambda: True, device_count=lambda: 1),
            "version": SimpleNamespace(cuda="13.0"),
        },
    }.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(
        "xinference.model.audio.zonos3_small_sglang.sys",
        SimpleNamespace(platform="linux", version_info=(3, 12)),
    )

    for rel in SGLANG_MODEL_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    model = SGLangOmniZonos3SmallModel("uid", str(tmp_path), SimpleNamespace())
    try:
        yield model, events
    finally:
        model.stop()


@pytest.mark.parametrize("stream", [False, True])
def test_sglang_speech_and_stream(sglang_model, tmp_path, stream):
    model, events = sglang_model
    model.load()
    config = events[0][1]
    assert config.model_path == str(tmp_path)
    assert [stage.gpu for stage in config.stages] == [1, 1, 1]

    output = model.speech(
        "hello",
        response_format="pcm",
        instruct="Warm voice",
        seed=42,
        reference_cfg=1.2,
        stream=stream,
    )
    assert (list(output) if stream else [output]) == [b"\xff?\x01\xc0"]
    event, request = events[1]
    assert event == ("stream" if stream else "submit")
    assert request.inputs == {"text": "hello"}
    assert request.params["seed"] == 42
    assert request.params["stream"] is stream
    assert request.params["stage_params"]["preprocessing"] == {
        "instructions": ["Warm voice"],
        "reference_cfg": 1.2,
    }
    model.stop()
    assert events[-1][0] == "stop"
    assert model._loop is None


def test_sglang_clone_asr_translate_and_chat(sglang_model):
    soundfile = pytest.importorskip("soundfile")
    model, events = sglang_model
    model.load()

    buf = io.BytesIO()
    soundfile.write(buf, np.zeros(441, dtype=np.float32), 44100, format="WAV")
    wav = buf.getvalue()

    stream = model.speech(
        "clone me",
        response_format="pcm",
        stream=True,
        prompt_speech=wav,
        prompt_text="spoken ref",
    )
    assert next(stream) == b"\xff?\x01\xc0"
    clone_req = events[-1][1]
    ref_path = Path(clone_req.inputs["references"][0]["audio_path"])
    assert ref_path.is_file()
    assert clone_req.inputs["references"][0]["text"] == "spoken ref"
    stream.close()
    assert not ref_path.exists()

    assert model.transcriptions(wav, prompt="prev", speaker_labels=True) == {
        "text": "recognized text"
    }
    asr_req = events[-1][1]
    assert asr_req.metadata == {"task": "asr"}
    assert asr_req.params["prompt"] == "prev"
    assert asr_req.params["stage_params"]["preprocessing"]["speaker_labels"] is True

    assert model.translations(wav, language="ja") == {"text": "recognized text"}
    tr_req = events[-1][1]
    assert tr_req.params["task"] == "translate"
    assert (
        tr_req.params["stage_params"]["preprocessing"]["target_language"] == "Japanese"
    )

    b64 = base64.b64encode(wav).decode("ascii")
    chat = model.chat(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": b64, "format": "wav"},
                    },
                    {"type": "text", "text": "Summarize"},
                ],
            }
        ],
        {"task": "caption"},
    )
    assert chat["choices"][0]["message"]["content"] == "recognized text"
    chat_req = events[-1][1]
    assert chat_req.inputs[0]["role"] == "user"
    assert chat_req.params["stage_params"]["preprocessing"]["task"] == "caption"


def test_sglang_rejects_incomplete_checkpoint_and_invalid_options(
    sglang_model, tmp_path
):
    model, events = sglang_model
    (tmp_path / "autoencoder/teacher/config.json").unlink()
    with pytest.raises(ValueError, match="autoencoder/teacher/config.json"):
        model.load()
    assert not events

    with pytest.raises(InvalidModelRequestError, match="explicit language"):
        model.speech("hello", response_format="pcm", stream=True, language="en")
    with pytest.raises(InvalidModelRequestError, match="top_p must be positive"):
        model.speech("hello", response_format="pcm", stream=True, top_p=0)
