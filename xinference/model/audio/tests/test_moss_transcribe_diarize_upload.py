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

import io
import json
import shutil
import subprocess
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from ....api import restful_api
from ....api.restful_api import RESTfulAPI
from ..moss_transcribe_diarize import MossTranscribeDiarizeModel

_ROUTE = "/v1/audio/transcriptions"
_SAMPLE_RATE = 16000
_DURATION = 8


@pytest.fixture(scope="module")
def audio_uploads(tmp_path_factory):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required for audio upload tests")
    wav = io.BytesIO()
    with wave.open(wav, "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(24000)
        samples = np.random.default_rng(42).integers(
            -12000, 12000, size=(_DURATION * 24000, 2), dtype=np.int16
        )
        output.writeframes(samples.astype("<i2", copy=False).tobytes())
    wav_bytes = wav.getvalue()
    m4a_path = tmp_path_factory.mktemp("moss-audio") / "audio.m4a"
    subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(m4a_path),
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    m4a_bytes = m4a_path.read_bytes()
    # A tail moov fails on a bare pipe once the packet data leaves its read buffer.
    assert 0 <= m4a_bytes.find(b"mdat") < m4a_bytes.rfind(b"moov")
    assert len(m4a_bytes) > 65536
    return {"wav": (wav_bytes, "audio/wav"), "m4a": (m4a_bytes, "audio/mp4")}


@pytest.fixture
def audio_client(monkeypatch):
    model = MossTranscribeDiarizeModel("moss", "unused", Mock())
    model._processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(sampling_rate=_SAMPLE_RATE)
    )
    generate = Mock(return_value="[0.00][S01]hello[1.50]")
    monkeypatch.setattr(model, "_generate", generate)

    async def transcribe(**kwargs):
        return json.dumps(model.transcriptions(**kwargs))

    model_ref = SimpleNamespace(uid=b"moss-rep0", transcriptions=transcribe)
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model_ref))
    api = object.__new__(RESTfulAPI)
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._get_supervisor_ref = AsyncMock()
    api._report_error_event = AsyncMock()
    app = FastAPI()
    app.add_api_route(_ROUTE, api.create_transcriptions, methods=["POST"])
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return client, generate


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", ["wav", "m4a"])
async def test_moss_transcription_decodes_uploaded_audio(
    audio_client, audio_uploads, extension
):
    client, generate = audio_client
    data, media_type = audio_uploads[extension]
    async with client:
        response = await client.post(
            _ROUTE,
            data={"model": "moss"},
            files={"file": (f"audio.{extension}", data, media_type)},
        )

    assert response.status_code == 200, response.text
    assert response.json() == {"text": "hello"}
    generate.assert_called_once()
    samples = generate.call_args.args[0]
    assert samples.ndim == 1
    assert samples.dtype == np.float32
    assert len(samples) == pytest.approx(_DURATION * _SAMPLE_RATE, abs=1600)
    assert np.any(samples)


@pytest.mark.asyncio
async def test_moss_transcription_rejects_malformed_upload(audio_client):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is required for audio upload tests")
    client, generate = audio_client
    async with client:
        response = await client.post(
            _ROUTE,
            data={"model": "moss"},
            files={"file": ("bad.m4a", b"malformed audio", "audio/mp4")},
        )

    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "Invalid audio file: cannot decode audio."}
    generate.assert_not_called()
