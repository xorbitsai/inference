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

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ....core.exceptions import InvalidAudioInputError
from ..moss_transcribe_diarize_sglang import (
    SGLangOmniMossTranscribeDiarizeModel,
    _MossPipeline,
)


@pytest.fixture
def model_and_runner(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "sglang_omni.proto", SimpleNamespace(OmniRequest=SimpleNamespace)
    )
    model = SGLangOmniMossTranscribeDiarizeModel(
        "moss", "/checkpoint", SimpleNamespace(model_ability=["audio2text"])
    )
    runner = SimpleNamespace(
        started=True,
        fatal_error=None,
        coordinator=SimpleNamespace(submit=AsyncMock(), abort=AsyncMock()),
        stop=AsyncMock(),
    )
    model._engine = _MossPipeline(runner)
    return model, runner


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["json", "diarized_json"])
async def test_omni_transcription_formats(model_and_runner, response_format):
    model, runner = model_and_runner
    runner.coordinator.submit.return_value = {
        "text": "[0.0][S01]Morning.[1.25][1.5][S02]Hello.[3.0]",
        "duration_s": 3.25,
        "finish_reason": "stop",
    }
    result = await model.async_transcriptions(
        b"audio",
        language="en",
        prompt="Keep names",
        response_format=response_format,
        temperature=0.2,
        max_new_tokens=512,
    )

    _, request = runner.coordinator.submit.await_args.args
    assert request.inputs["audio_bytes"] == b"audio"
    instruction = request.inputs["messages"][0]["content"][1]["text"]
    assert "en" in instruction
    assert instruction.endswith("Keep names")
    assert request.params == {"temperature": 0.2, "max_new_tokens": 512}
    assert result["text"] == "Morning. Hello."
    if response_format == "diarized_json":
        assert result["duration"] == 3.25
        assert result["segments"] == [
            {
                "id": "seg_001",
                "type": "transcript.text.segment",
                "start": 0.0,
                "end": 1.25,
                "speaker": "S01",
                "text": "Morning.",
            },
            {
                "id": "seg_002",
                "type": "transcript.text.segment",
                "start": 1.5,
                "end": 3.0,
                "speaker": "S02",
                "text": "Hello.",
            },
        ]
    else:
        assert result == {"text": "Morning. Hello."}
    runner.coordinator.abort.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finish_reason, message",
    [("length", "generation limit"), ("abort", "generation was aborted")],
)
async def test_omni_incomplete_generation_rejects_partial_transcript(
    model_and_runner, finish_reason, message
):
    model, runner = model_and_runner
    runner.coordinator.submit.return_value = {
        "text": "[0.0][S01]Morning.[1.25]",
        "duration_s": 3.25,
        "finish_reason": finish_reason,
    }

    with pytest.raises(RuntimeError, match=message):
        await model.async_transcriptions(b"audio")


@pytest.mark.asyncio
async def test_omni_cancel_aborts_owned_request(model_and_runner):
    model, runner = model_and_runner
    started = asyncio.Event()
    abort_started = asyncio.Event()
    abort_finished = asyncio.Event()

    async def submit(request_id, request):
        started.set()
        await asyncio.Future()

    async def abort(request_id):
        abort_started.set()
        await abort_finished.wait()

    runner.coordinator.submit.side_effect = submit
    runner.coordinator.abort.side_effect = abort
    task = asyncio.create_task(model.async_transcriptions(b"audio"))
    await started.wait()
    request_id, _ = runner.coordinator.submit.await_args.args
    task.cancel()
    try:
        await abort_started.wait()
        task.cancel()
        assert request_id in model._requests
    finally:
        abort_finished.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    runner.coordinator.abort.assert_awaited_once_with(request_id)
    assert not model._requests


@pytest.mark.asyncio
async def test_omni_failure_rejects_new_requests_and_can_stop(model_and_runner):
    model, runner = model_and_runner
    runner.fatal_error = RuntimeError("stage exited")
    runner.started = False

    with pytest.raises(RuntimeError, match="pipeline failed") as caught:
        await model.async_transcriptions(b"audio")
    assert caught.value.__cause__ is runner.fatal_error
    runner.coordinator.submit.assert_not_awaited()
    runner.coordinator.abort.assert_not_awaited()

    await model._stop()
    runner.stop.assert_awaited_once()
    assert model._engine is None


@pytest.mark.asyncio
async def test_omni_rejects_invalid_audio(model_and_runner):
    model, runner = model_and_runner
    runner.coordinator.submit.side_effect = RuntimeError(
        "Could not decode MOSS-Transcribe-Diarize audio input"
    )

    with pytest.raises(InvalidAudioInputError, match="cannot decode audio"):
        await model.async_transcriptions(b"invalid audio")
