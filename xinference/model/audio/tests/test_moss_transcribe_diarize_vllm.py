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

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from .. import moss_transcribe_diarize_vllm
from ..moss_transcribe_diarize_vllm import VLLMMossTranscribeDiarizeModel


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.speech_to_text",
        SimpleNamespace(SpeechToTextParams=SimpleNamespace),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")),
    )
    result = VLLMMossTranscribeDiarizeModel("moss", ".", SimpleNamespace())
    result._engine = SimpleNamespace(model_config=object(), abort=AsyncMock())
    result._asr_class = SimpleNamespace(
        get_generation_prompt=Mock(return_value="prompt")
    )
    result._stt_config = SimpleNamespace(sample_rate=16000)
    result.samples = np.zeros(640000, dtype=np.float32)
    monkeypatch.setattr(
        moss_transcribe_diarize_vllm, "_decode_audio", Mock(return_value=result.samples)
    )
    return result


@pytest.mark.parametrize("response_format", ["json", "diarized_json"])
async def test_vllm_submits_whole_audio_and_converts_transcript(model, response_format):
    calls = []

    async def generate(*, prompt, request_id, sampling_params):
        calls.append((prompt, request_id, sampling_params))
        yield SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text="[1][S01]Hello.[2][35][S02]Hi.[36]", finish_reason="stop"
                )
            ]
        )

    model._engine.generate = generate
    result = await model.async_transcriptions(
        b"audio", language="en", response_format=response_format, max_new_tokens=400
    )

    assert len(calls) == 1
    prompt, _, sampling_params = calls[0]
    assert prompt == "prompt"
    assert (
        sampling_params.temperature,
        sampling_params.max_tokens,
        sampling_params.output_kind,
    ) == (0, 400, "final")
    stt_params = model._asr_class.get_generation_prompt.call_args.args[0]
    assert stt_params.audio is model.samples
    assert stt_params.stt_config is model._stt_config
    assert stt_params.model_config is model._engine.model_config
    assert result["text"] == "Hello. Hi."
    if response_format == "diarized_json":
        assert result["duration"] == 40.0
        assert result["segments"] == [
            {
                "id": "seg_001",
                "type": "transcript.text.segment",
                "start": 1.0,
                "end": 2.0,
                "speaker": "S01",
                "text": "Hello.",
            },
            {
                "id": "seg_002",
                "type": "transcript.text.segment",
                "start": 35.0,
                "end": 36.0,
                "speaker": "S02",
                "text": "Hi.",
            },
        ]
    else:
        assert result == {"text": "Hello. Hi."}


async def test_vllm_cancellation_aborts_native_request(model):
    started = asyncio.Queue()
    release = asyncio.Event()

    async def generate(*, request_id, **kwargs):
        started.put_nowait(request_id)
        yield SimpleNamespace(outputs=[])
        await release.wait()

    model._engine.generate = generate
    request = asyncio.create_task(model.async_transcriptions(b"audio"))
    request_id = await asyncio.wait_for(started.get(), 2)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    model._engine.abort.assert_awaited_once_with(request_id)
    assert not model._requests


@pytest.mark.parametrize(
    "finish_reason, message",
    [("length", "generation limit"), ("abort", "generation was aborted")],
)
async def test_vllm_incomplete_generation_rejects_partial_transcript(
    model, finish_reason, message
):
    async def generate(**kwargs):
        yield SimpleNamespace(
            outputs=[
                SimpleNamespace(text="[1][S01]Hello.[2]", finish_reason=finish_reason)
            ]
        )

    model._engine.generate = generate
    with pytest.raises(RuntimeError, match=message):
        await model.async_transcriptions(b"audio")


async def test_vllm_refuses_loading_an_override_config(monkeypatch):
    model = VLLMMossTranscribeDiarizeModel(
        "moss",
        ".",
        SimpleNamespace(is_builtin=True, default_model_config=None),
        hf_overrides={},
    )
    monkeypatch.setattr(model, "check_vllm_version", lambda: True)
    monkeypatch.setattr(
        moss_transcribe_diarize_vllm.shutil, "which", lambda _: "/ffmpeg"
    )

    with pytest.raises(ValueError, match="Unsupported.*hf_overrides"):
        await model._load()
