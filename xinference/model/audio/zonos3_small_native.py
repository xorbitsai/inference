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

from __future__ import annotations

import base64
import importlib.util
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
    Union,
)

import httpx

from ...core.exceptions import InvalidModelRequestError
from .zonos3_mini import SAMPLE_RATE
from .zonos3_mini_native import DEVICE_VISIBILITY_KEYS, HOST, _log_tail
from .zonos3_small import Zonos3SmallModel
from .zonos3_small_cache import (
    NATIVE_EXPERT_FILES,
    NATIVE_SHARED_FILES,
    native_precision,
)

if TYPE_CHECKING:
    import numpy as np

    from .core import AudioModelFamilyV2

STARTUP_TIMEOUT = 600
_ZONOS3_SMALL_VENDOR_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../thirdparty/zonos3_small")
)
NATIVE_REQUIRED_LIBS: Tuple[str, ...] = (
    "torch",
    "cutlass",
    "cuda",
    "tvm_ffi",
    "quack",
    "flash_attn",
    "huggingface_hub",
    "zyphra_textnorm",
    "fastapi",
    "uvicorn",
    "websockets",
    "av",
    "soundfile",
    "numpy",
    "httpx",
)


class NativeZonos3SmallModel(Zonos3SmallModel):
    """Run Zyphra's official native ``zonos3-serve`` (CuTe DSL sm_90a) server."""

    supports_streaming = True
    supports_chat = True
    server_executable = "zonos3-serve"
    server_path_env = "XINFERENCE_ZONOS3_SERVE_PATH"
    server_install_hint = (
        "Enable the model virtual environment to install PyPI runtime dependencies "
        "for the vendored zonos3 server, or install zonos3[server] and set "
        "XINFERENCE_ZONOS3_SERVE_PATH."
    )

    _process: Optional[subprocess.Popen] = None
    _client: Optional[httpx.Client] = None
    _server_log: Optional[BinaryIO] = None
    _voices_dir: Optional[TemporaryDirectory] = None

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_uid, model_path, model_spec, device=device, **kwargs)
        executable = self._find_server()
        self._server_path = os.path.abspath(executable) if executable else None
        self._server_env = dict(os.environ)

    @classmethod
    def _find_server(cls) -> Optional[str]:
        return shutil.which(
            os.environ.get(cls.server_path_env) or cls.server_executable
        )

    @classmethod
    def _has_vendored_runtime(cls) -> bool:
        return os.path.isfile(
            os.path.join(_ZONOS3_SMALL_VENDOR_ROOT, "zonos3", "serve.py")
        )

    @classmethod
    def _has_python_module(cls) -> bool:
        return (
            importlib.util.find_spec("zonos3") is not None
            and importlib.util.find_spec("zonos3.serve") is not None
        )

    @classmethod
    def _missing_executable(cls) -> str:
        return (
            f"ZONOS3-Small native PyTorch engine requires the vendored zonos3 runtime "
            f"or {cls.server_executable}. {cls.server_install_hint}"
        )

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        if cls._find_server() is not None:
            for lib in ("soundfile", "numpy", "httpx"):
                if importlib.util.find_spec(lib) is None:
                    return False, f"Library '{lib}' is not installed"
            return True
        if not cls._has_vendored_runtime() and not cls._has_python_module():
            return False, cls._missing_executable()
        for lib in NATIVE_REQUIRED_LIBS:
            if importlib.util.find_spec(lib) is None:
                return False, f"Library '{lib}' is not installed"
        if (
            importlib.util.find_spec("python_multipart") is None
            and importlib.util.find_spec("multipart") is None
        ):
            return False, "Library 'python-multipart' is not installed"
        return True

    @property
    def _precision(self) -> str:
        raw = self._kwargs.get("precision") or getattr(
            self._model_spec, "quantization", None
        )
        return native_precision(raw)

    @property
    def _artifact_dir(self) -> Path:
        root = Path(self._model_path).absolute()
        nested = root / "zonos3"
        return nested if nested.is_dir() else root

    def _devices_arg(self) -> str:
        explicit = self._kwargs.get("devices")
        if explicit is not None:
            if isinstance(explicit, (list, tuple)):
                return ",".join(str(x) for x in explicit)
            return str(explicit)
        if self._precision == "bf16":
            return "0,1"
        if isinstance(self._device, str) and self._device.startswith("cuda:"):
            return self._device.split(":", 1)[1]
        return "0"

    def _command(self, port: int, voices_dir: str) -> List[str]:
        if self._server_path is not None:
            prefix = [self._server_path]
        elif self._has_vendored_runtime() or self._has_python_module():
            prefix = [sys.executable, "-m", "zonos3.serve"]
        else:
            raise ImportError(self._missing_executable())

        cmd = [
            *prefix,
            "--artifact",
            str(self._artifact_dir),
            "--precision",
            self._precision,
            "--devices",
            self._devices_arg(),
            "--host",
            HOST,
            "--port",
            str(port),
            "--voices-dir",
            voices_dir,
        ]
        for flag, key in (
            ("--max-streams", "max_streams"),
            ("--max-queue", "max_queue"),
            ("--kv-pages", "kv_pages"),
            ("--codec-device", "codec_device"),
        ):
            if key in self._kwargs and self._kwargs[key] is not None:
                cmd.extend([flag, str(self._kwargs[key])])
        return cmd

    def _check_cuda_architecture(self) -> None:
        try:
            import torch
        except ImportError:
            return
        if not torch.cuda.is_available():
            raise ValueError("ZONOS3-Small native zonos3-serve requires NVIDIA CUDA.")
        major, minor = torch.cuda.get_device_capability(0)
        if (major, minor) != (9, 0):
            raise ValueError(
                "ZONOS3-Small native zonos3-serve uses NVIDIA Hopper (sm_90a) CuTe DSL "
                f"kernels, which are unsupported on compute capability {major}.{minor}. "
                "Use the GGML or transformers engine on this GPU."
            )
        if self._precision == "bf16" and torch.cuda.device_count() < 2:
            raise ValueError(
                "ZONOS3-Small native zonos3-serve bf16 precision requires 2 NVIDIA Hopper GPUs."
            )

    def load(self) -> None:
        if self._process is not None:
            return
        self._check_cuda_architecture()
        artifact = self._artifact_dir
        required = [
            Path(name).name
            for name in (*NATIVE_SHARED_FILES, NATIVE_EXPERT_FILES[self._precision])
        ]
        missing = [name for name in required if not (artifact / name).is_file()]
        if missing:
            raise ValueError(
                f"Incomplete ZONOS3-Small native artifact at {artifact}: {', '.join(missing)}"
            )

        with socket.socket() as port_socket:
            port_socket.bind((HOST, 0))
            port = port_socket.getsockname()[1]

        voices_dir = TemporaryDirectory(prefix="zonos3-small-voices-")
        command = self._command(port, voices_dir.name)
        token = secrets.token_urlsafe(32)
        env = {
            **self._server_env,
            **{
                key: os.environ[key]
                for key in DEVICE_VISIBILITY_KEYS
                if key in os.environ
            },
            "XINFERENCE_MODEL_UID": self._model_uid,
            "ZONOS3_API_KEYS": token,
        }
        if self._server_path is None and self._has_vendored_runtime():
            existing_pythonpath = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                f"{_ZONOS3_SMALL_VENDOR_ROOT}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath
                else _ZONOS3_SMALL_VENDOR_ROOT
            )
        timeout = float(
            os.environ.get("XINFERENCE_ZONOS3_STARTUP_TIMEOUT", str(STARTUP_TIMEOUT))
        )
        try:
            self._voices_dir = voices_dir
            self._server_log = TemporaryFile()
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._server_log,
                stderr=subprocess.STDOUT,
                env=env,
            )
            self._client = httpx.Client(
                base_url=f"http://{HOST}:{port}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=httpx.Timeout(600, connect=5),
                trust_env=False,
            )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"{self.server_executable} exited during startup "
                        f"(code {self._process.returncode}). {_log_tail(self._server_log)}"
                    )
                try:
                    response = self._client.get("/health", timeout=2)
                    if response.is_success and response.json().get("status") == "ok":
                        return
                except (httpx.TransportError, ValueError):
                    pass
                time.sleep(0.2)
            raise RuntimeError(
                f"{self.server_executable} did not become ready within "
                f"{int(timeout)} seconds. {_log_tail(self._server_log)}"
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        process, self._process = self._process, None
        client, self._client = self._client, None
        log, self._server_log = self._server_log, None
        voices_dir, self._voices_dir = self._voices_dir, None
        try:
            if client is not None:
                client.close()
        finally:
            try:
                if process is not None:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            finally:
                if log is not None:
                    log.close()
                if voices_dir is not None:
                    voices_dir.cleanup()

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError("ZONOS3-Small native server is not loaded.")
        return self._client

    def _speech_chunks(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
        stream: bool,
    ) -> Generator["np.ndarray", None, None]:
        import numpy as np

        client = self._require_client()
        task = options.get("task", "tts")
        if task == "generate":
            endpoint = "/v1/audio/generations"
            body: Dict[str, Any] = {
                "prompt": f"{instructions}\n{text}" if instructions else text,
                "response_format": "pcm",
                "sample_rate": SAMPLE_RATE,
                "stream": stream,
                "stream_format": "audio",
            }
        else:
            endpoint = "/v1/audio/speech"
            body = {
                "input": text,
                "voice": "default",
                "response_format": "pcm",
                "sample_rate": SAMPLE_RATE,
                "stream": stream,
                "stream_format": "audio",
            }
            if instructions is not None:
                body["instructions"] = instructions
            if language is not None:
                body["language"] = language
            if reference_path is not None:
                body["ref_audio"] = base64.b64encode(
                    reference_path.read_bytes()
                ).decode("ascii")
                if prompt_text is not None:
                    body["ref_text"] = prompt_text
            for key in ("pauses", "reference_cfg", "instruction_cfg", "tag_cfg"):
                if key in options:
                    body[key] = options[key]

        for key in (
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "seed",
            "max_new_tokens",
        ):
            if key in options:
                body[key] = options[key]

        with client.stream("POST", endpoint, json=body) as response:
            if response.status_code in {400, 413, 422}:
                response.read()
                raise InvalidModelRequestError(
                    f"{self.server_executable} rejected the speech request: {response.text}"
                )
            response.raise_for_status()
            pending = b""
            for chunk in response.iter_bytes():
                chunk = pending + chunk
                size = len(chunk) // 2 * 2
                if size:
                    yield np.frombuffer(chunk[:size], dtype="<i2").astype(
                        np.float32
                    ) / 32768.0
                pending = chunk[size:]
            if pending:
                raise RuntimeError(
                    f"{self.server_executable} returned an incomplete PCM sample."
                )

    def _generate_speech(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> "np.ndarray":
        import numpy as np

        chunks = list(
            self._speech_chunks(
                text,
                reference_path,
                prompt_text,
                language,
                instructions,
                options,
                False,
            )
        )
        if not chunks:
            raise RuntimeError(f"{self.server_executable} returned empty audio.")
        return np.concatenate(chunks)

    def _generate_speech_stream(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> Generator["np.ndarray", None, None]:
        return self._speech_chunks(
            text, reference_path, prompt_text, language, instructions, options, True
        )

    def _transcribe(
        self,
        audio_path: Path,
        prompt: Optional[str],
        instructions: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        client = self._require_client()
        data: Dict[str, Any] = {
            "response_format": "json",
            "temperature": str(temperature),
        }
        if prompt is not None:
            data["prompt"] = prompt
        if instructions is not None:
            data["instructions"] = instructions
        for key in ("speaker_labels", "pauses"):
            if key in options:
                data[key] = "true" if options[key] else "false"
        for key in ("seed", "max_new_tokens", "top_k", "top_p"):
            if key in options:
                data[key] = str(options[key])

        with audio_path.open("rb") as fh:
            response = client.post(
                "/v1/audio/transcriptions",
                data=data,
                files={"file": ("audio.wav", fh, "audio/wav")},
            )
        if response.status_code in {400, 413, 422}:
            raise InvalidModelRequestError(
                f"{self.server_executable} rejected transcription: {response.text}"
            )
        response.raise_for_status()
        return str(response.json().get("text", ""))

    def _translate(
        self,
        audio_path: Path,
        target_language: str,
        prompt: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        client = self._require_client()
        data: Dict[str, Any] = {
            "language": target_language,
            "response_format": "json",
        }
        with audio_path.open("rb") as fh:
            response = client.post(
                "/v1/audio/translations",
                data=data,
                files={"file": ("audio.wav", fh, "audio/wav")},
            )
        if response.status_code in {400, 413, 422}:
            raise InvalidModelRequestError(
                f"{self.server_executable} rejected translation: {response.text}"
            )
        response.raise_for_status()
        return str(response.json().get("text", ""))

    def _chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        task: str,
        options: Dict[str, Any],
        stream: bool,
    ) -> Any:
        client = self._require_client()
        wire_messages: List[Dict[str, Any]] = []
        for message in messages:
            parts: List[Dict[str, Any]] = []
            for part in message["parts"]:
                if part["type"] == "audio":
                    wav_bytes = Path(part["audio_path"]).read_bytes()
                    parts.append(
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(wav_bytes).decode("ascii"),
                                "format": "wav",
                            },
                        }
                    )
                else:
                    parts.append({"type": "text", "text": part["text"]})
            wire_messages.append({"role": message["role"], "content": parts})

        body: Dict[str, Any] = {
            "messages": wire_messages,
            "task": task,
            "stream": stream,
        }
        if "max_new_tokens" in options:
            body["max_tokens"] = options["max_new_tokens"]
        for key in ("temperature", "top_p", "top_k", "seed"):
            if key in options:
                body[key] = options[key]

        if not stream:
            response = client.post("/v1/chat/completions", json=body)
            if response.status_code in {400, 413, 422}:
                raise InvalidModelRequestError(
                    f"{self.server_executable} rejected chat request: {response.text}"
                )
            response.raise_for_status()
            payload = response.json()
            return str(payload["choices"][0]["message"].get("content", ""))

        def _iter_sse() -> Generator[str, None, None]:
            with client.stream("POST", "/v1/chat/completions", json=body) as response:
                if response.status_code in {400, 413, 422}:
                    response.read()
                    raise InvalidModelRequestError(
                        f"{self.server_executable} rejected chat request: {response.text}"
                    )
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield str(content)

        return _iter_sse()
