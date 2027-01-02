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
import json
import sys
from types import ModuleType, SimpleNamespace

import httpx
import numpy as np
import pytest

from ....core.exceptions import InvalidModelRequestError
from ..zonos3_small_cache import (
    GGML_BACKBONE_FILES,
    GGML_SHARED_FILES,
    NATIVE_EXPERT_FILES,
    NATIVE_SHARED_FILES,
)
from ..zonos3_small_ggml import GGMLZonos3SmallModel
from ..zonos3_small_native import _ZONOS3_SMALL_VENDOR_ROOT, NativeZonos3SmallModel


def _make_wav_bytes(frames: int = 441, rate: int = 44100) -> bytes:
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    sf.write(buf, np.zeros(frames, dtype=np.float32), rate, format="WAV")
    return buf.getvalue()


class SplitPCM16(httpx.SyncByteStream):
    def __init__(self):
        self.closed = False
        self.raw = np.array([8192, -16384], dtype="<i2").tobytes()

    def __iter__(self):
        yield self.raw[:1]
        yield self.raw[1:3]
        yield self.raw[3:]

    def close(self):
        self.closed = True


@pytest.fixture
def native_snapshot(tmp_path):
    for rel in (*NATIVE_SHARED_FILES, NATIVE_EXPERT_FILES["q8"]):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    return tmp_path


@pytest.fixture
def gguf_snapshot(tmp_path):
    for rel in (*GGML_SHARED_FILES, GGML_BACKBONE_FILES["q4_0"]):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    return tmp_path


def test_native_command_and_hopper_check(tmp_path, monkeypatch):
    monkeypatch.setenv(NativeZonos3SmallModel.server_path_env, sys.executable)
    spec = SimpleNamespace(quantization="q8")
    model = NativeZonos3SmallModel(
        "uid", str(tmp_path), spec, device="cuda:1", max_streams=4
    )
    assert model._command(12345, "/tmp/voices") == [
        sys.executable,
        "--artifact",
        str(tmp_path),
        "--precision",
        "q8",
        "--devices",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        "12345",
        "--voices-dir",
        "/tmp/voices",
        "--max-streams",
        "4",
    ]

    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda _idx: (12, 1),
        device_count=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(ValueError, match="sm_90a"):
        model._check_cuda_architecture()

    fake_torch.cuda.get_device_capability = lambda _idx: (9, 0)
    bf16_model = NativeZonos3SmallModel(
        "uid", str(tmp_path), SimpleNamespace(quantization="bf16")
    )
    with pytest.raises(ValueError, match="2 NVIDIA Hopper GPUs"):
        bf16_model._check_cuda_architecture()


def test_native_uses_vendored_thirdparty_runtime_by_default(
    native_snapshot, monkeypatch
):
    import os
    import subprocess

    monkeypatch.delenv(NativeZonos3SmallModel.server_path_env, raising=False)
    monkeypatch.setattr(
        NativeZonos3SmallModel, "_find_server", classmethod(lambda _cls: None)
    )
    assert NativeZonos3SmallModel._has_vendored_runtime() is True

    model = NativeZonos3SmallModel(
        "uid", str(native_snapshot), SimpleNamespace(quantization="q8")
    )
    assert model._server_path is None
    cmd = model._command(12345, "/tmp/voices")
    assert cmd[:3] == [sys.executable, "-m", "zonos3.serve"]

    # Verify the vendored CLI entry point imports cleanly with PYTHONPATH injected.
    env = {**os.environ, "PYTHONPATH": _ZONOS3_SMALL_VENDOR_ROOT}
    proc = subprocess.run(
        [sys.executable, "-m", "zonos3.serve", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--artifact" in proc.stdout
    assert "--precision" in proc.stdout

    # Verify load() injects _ZONOS3_SMALL_VENDOR_ROOT into the subprocess PYTHONPATH.
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda _idx: (9, 0),
        device_count=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    server_code = """
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
expected = sys.argv[2]
assert expected in os.environ.get('PYTHONPATH', '').split(os.pathsep)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *args):
        pass
HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""
    monkeypatch.setattr(
        model,
        "_command",
        lambda port, _voices_dir: [
            sys.executable,
            "-c",
            server_code,
            str(port),
            _ZONOS3_SMALL_VENDOR_ROOT,
        ],
    )
    model.load()
    model.stop()


def test_native_lifecycle_and_http_endpoints(native_snapshot, monkeypatch):
    monkeypatch.setenv(NativeZonos3SmallModel.server_path_env, sys.executable)
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda _idx: (9, 0),
        device_count=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    model = NativeZonos3SmallModel(
        "uid", str(native_snapshot), SimpleNamespace(quantization="q8")
    )
    server_code = """
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/health'
        assert self.headers['Authorization'] == 'Bearer ' + os.environ['ZONOS3_API_KEYS']
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *args):
        pass
HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""
    monkeypatch.setattr(
        model,
        "_command",
        lambda port, _voices_dir: [sys.executable, "-c", server_code, str(port)],
    )
    model.load()
    proc = model._process
    try:
        assert proc is not None and proc.poll() is None
    finally:
        model.stop()
    assert proc.poll() is not None
    assert model._process is None

    monkeypatch.setattr(
        model,
        "_command",
        lambda _port, _voices_dir: [sys.executable, "-c", "raise SystemExit(5)"],
    )
    with pytest.raises(RuntimeError, match=r"exited during startup \(code 5\)"):
        model.load()
    assert model._process is None and model._client is None

    # Mock HTTP interactions for speech (streaming + cloning), ASR, translation, chat
    seen = []
    stream = SplitPCM16()

    def handle(request):
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content)
            seen.append(("speech", body))
            return httpx.Response(200, stream=stream)
        if request.url.path == "/v1/audio/transcriptions":
            seen.append(("asr", request.content))
            return httpx.Response(200, json={"text": "transcribed"})
        if request.url.path == "/v1/audio/translations":
            seen.append(("translate", request.content))
            return httpx.Response(200, json={"text": "traduit"})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            seen.append(("chat", body))
            if body.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":"Hi "}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(200, content=sse)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "answer"}}]}
            )
        raise AssertionError(f"Unexpected path {request.url.path}")

    wav = _make_wav_bytes(441)
    with httpx.Client(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)
    ) as model._client:
        gen = model.speech(
            "Hello",
            response_format="pcm",
            stream=True,
            prompt_speech=wav,
            prompt_text="ref words",
            instruct="Calm tone",
            language="en",
            seed=9,
            reference_cfg=1.5,
        )
        first = next(gen)
        assert len(first) == 2
        gen.close()
        assert stream.closed

        assert model.transcriptions(wav, prompt="ctx", speaker_labels=True) == {
            "text": "transcribed"
        }
        assert model.translations(wav, language="fr") == {"text": "traduit"}

        b64 = base64.b64encode(wav).decode("ascii")
        chat_res = model.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": b64, "format": "wav"},
                        },
                        {"type": "text", "text": "What is this?"},
                    ],
                }
            ]
        )
        assert chat_res["choices"][0]["message"]["content"] == "answer"

        stream_chunks = list(
            model.chat(
                [{"role": "user", "content": "Say hi"}],
                {"stream": True, "max_tokens": 32},
            )
        )
        combined = "".join(
            c["choices"][0]["delta"].get("content", "") for c in stream_chunks
        )
        assert combined == "Hi there"

    speech_body = seen[0][1]
    assert speech_body["input"] == "Hello"
    assert speech_body["ref_text"] == "ref words"
    assert speech_body["instructions"] == "Calm tone"
    assert speech_body["language"] == "en_us"
    assert speech_body["reference_cfg"] == 1.5
    assert "ref_audio" in speech_body


def test_ggml_server_config_and_backend_resolution(gguf_snapshot, monkeypatch):
    monkeypatch.setenv(GGMLZonos3SmallModel.server_path_env, sys.executable)
    monkeypatch.setattr(
        "xinference.model.audio.zonos3_small_ggml.has_cuda_device", lambda: True
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    model = GGMLZonos3SmallModel(
        "uid",
        str(gguf_snapshot),
        SimpleNamespace(quantization="q4_0"),
        preload=True,
        moe_cpu_expert_layers=4,
        voice_cache_slots=2,
        exec_plan={"wave_encoder": "cuda"},
    )
    cfg = model._build_server_config(18080)
    assert cfg["backend"] == "cuda"
    assert cfg["max_loaded_models"] == 1
    assert cfg["lazy_load"] is True
    assert [(m["id"], m["task"], m["mode"], m["lazy"]) for m in cfg["models"]] == [
        ("tts", "tts", "streaming", False),
        ("asr", "asr", "offline", True),
    ]
    assert cfg["models"][0]["session_options"] == {
        "zonos3_small.exec_plan": '{"wave_encoder": "cuda"}',
        "zonos3_small.voice_cache_slots": 2,
        "moe_cpu_expert_layers": 4,
    }

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert model._resolve_backend() == "cpu"

    cpu_model = GGMLZonos3SmallModel(
        "uid",
        str(gguf_snapshot),
        SimpleNamespace(quantization="q4_0"),
        device="cpu",
        preload=False,
    )
    assert cpu_model._resolve_backend() == "cpu"
    assert cpu_model._build_server_config(18080)["models"][0]["lazy"] is True


def test_ggml_lifecycle_and_http_endpoints(gguf_snapshot, monkeypatch):
    monkeypatch.setenv(GGMLZonos3SmallModel.server_path_env, sys.executable)
    model = GGMLZonos3SmallModel(
        "uid",
        str(gguf_snapshot),
        SimpleNamespace(quantization="q4_0"),
        device="cpu",
        preload=False,
    )
    server_code = """
import json, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

cfg = json.loads(Path(sys.argv[1]).read_text())
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/health'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *args):
        pass
HTTPServer((cfg['host'], cfg['port']), Handler).serve_forever()
"""
    monkeypatch.setattr(
        model,
        "_command",
        lambda config_path: [sys.executable, "-c", server_code, str(config_path)],
    )
    model.load()
    proc = model._process
    try:
        assert proc is not None and proc.poll() is None
    finally:
        model.stop()
    assert proc.poll() is not None
    assert model._process is None

    seen = []
    stream = SplitPCM16()

    def handle(request):
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/v1/audio/speech":
            if body.get("stream"):
                return httpx.Response(200, stream=stream)
            return httpx.Response(
                200, content=np.array([4096, -4096], dtype="<i2").tobytes()
            )
        if request.url.path == "/v1/audio/transcriptions":
            opts = body.get("options", {})
            if "target_language" in opts:
                return httpx.Response(200, json={"text": "Bonjour le monde"})
            return httpx.Response(200, json={"text": "Hello world"})
        raise AssertionError(f"Unexpected path {request.url.path}")

    wav = _make_wav_bytes(441)
    with httpx.Client(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)
    ) as model._client:
        # 1. Streaming TTS with voice cloning + prompt_text + instructions
        gen = model.speech(
            "Hello world",
            response_format="pcm",
            stream=True,
            prompt_speech=wav,
            prompt_text="ref clip",
            instructions="Energetic",
            language="zh",
            seed=11,
            max_new_tokens=300,
        )
        assert len(next(gen)) == 2
        gen.close()
        assert stream.closed

        # 2. Non-streaming TTS
        out = model.speech("Plain TTS", response_format="wav")
        assert out[:4] == b"RIFF"

        # 3. ASR
        assert model.transcriptions(
            wav, prompt="prior", instructions="Keep case", pauses=True
        ) == {"text": "Hello world"}

        # 4. Translation
        assert model.translations(wav, language="fr") == {"text": "Bonjour le monde"}

        # 5. Chat rejected cleanly
        with pytest.raises(
            InvalidModelRequestError, match="does not support audio chat"
        ):
            model.chat([{"role": "user", "content": "hi"}])

        # 6. GGML-specific validation
        with pytest.raises(InvalidModelRequestError, match="between 1 and 9000"):
            model.speech("hi", max_new_tokens=9001)
        with pytest.raises(InvalidModelRequestError, match="repetition_penalty"):
            model.speech("hi", repetition_penalty=0.5)
        with pytest.raises(InvalidModelRequestError, match="task='generate'"):
            model.speech("hi", task="generate")

    assert seen[0][0] == "/v1/audio/speech"
    assert seen[0][1]["model"] == "tts"
    assert seen[0][1]["stream"] is True
    assert seen[0][1]["stream_format"] == "audio"
    assert seen[0][1]["voice_ref"]["type"] == "path"
    assert seen[0][1]["reference_text"] == "ref clip"
    assert seen[0][1]["instructions"] == "Energetic"
    assert seen[0][1]["options"] == {
        "seed": 11,
        "max_tokens": 300,
        "language": "cmn",
    }

    assert seen[1][0] == "/v1/audio/speech"
    assert seen[1][1]["model"] == "tts"
    assert seen[1][1]["stream"] is False
    assert "stream_format" not in seen[1][1]

    assert seen[2][0] == "/v1/audio/transcriptions"
    assert seen[2][1]["model"] == "asr"
    assert seen[2][1]["text"] == "prior"
    assert seen[2][1]["options"]["instruction"] == "Keep case"
    assert seen[2][1]["options"]["pauses"] is True

    assert seen[3][0] == "/v1/audio/transcriptions"
    assert seen[3][1]["model"] == "asr"
    assert seen[3][1]["options"]["target_language"] == "French"
