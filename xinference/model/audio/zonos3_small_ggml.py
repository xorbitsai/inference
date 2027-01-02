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

import json
import os
import platform
import shutil
import socket
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING, Any, BinaryIO, Dict, Generator, List, Optional

import httpx

from ...core.exceptions import InvalidModelRequestError
from ..utils import has_cuda_device
from .zonos3_mini_native import DEVICE_VISIBILITY_KEYS, HOST, _log_tail
from .zonos3_small import Zonos3SmallModel
from .zonos3_small_cache import (
    GGML_BACKBONE_FILES,
    GGML_SHARED_FILES,
    ggml_quantization,
)

if TYPE_CHECKING:
    import numpy as np

    from .core import AudioModelFamilyV2

STARTUP_TIMEOUT = 600


class GGMLZonos3SmallModel(Zonos3SmallModel):
    """Run Zyphra/ZONOS3-Small GGUF weights via ``audiocpp_server`` (audio.cpp / ggml)."""

    supports_streaming = True
    supports_chat = False
    server_executable = "audiocpp_server"
    server_path_env = "XINFERENCE_ZONOS3_SMALL_GGML_SERVER_PATH"
    fallback_path_env = "XINFERENCE_AUDIOCPP_SERVER_PATH"
    server_install_hint = (
        "Build audiocpp_server from https://github.com/0xShug0/audio.cpp "
        "(-DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=zonos3_small)."
    )

    _process: Optional[subprocess.Popen] = None
    _client: Optional[httpx.Client] = None
    _server_log: Optional[BinaryIO] = None
    _config_dir: Optional[TemporaryDirectory] = None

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
        configured = os.environ.get(cls.server_path_env) or os.environ.get(
            cls.fallback_path_env
        )
        return shutil.which(configured or cls.server_executable)

    @classmethod
    def _missing_executable(cls) -> str:
        return (
            f"ZONOS3-Small GGML requires {cls.server_executable}. "
            f"{cls.server_install_hint} Add it to the worker PATH or set "
            f"{cls.server_path_env}."
        )

    @property
    def _quant(self) -> str:
        return ggml_quantization(getattr(self._model_spec, "quantization", None))

    @property
    def _gguf_dir(self) -> Path:
        root = Path(self._model_path).absolute()
        nested = root / "gguf"
        return nested if nested.is_dir() else root

    @property
    def _backbone_path(self) -> Path:
        return self._gguf_dir / Path(GGML_BACKBONE_FILES[self._quant]).name

    def _resolve_backend(self) -> str:
        explicit = self._kwargs.get("backend")
        if explicit is not None:
            backend = str(explicit).strip().lower()
            if backend not in {"cpu", "cuda", "metal", "vulkan", "hip"}:
                raise ValueError(f"Unsupported ZONOS3-Small GGML backend: {explicit!r}")
            return backend
        device = self._device
        if device is None:
            visible_gpu = os.environ.get(
                "CUDA_VISIBLE_DEVICES", os.environ.get("HIP_VISIBLE_DEVICES")
            )
            if visible_gpu in {"", "-1"}:
                return "cpu"
            if has_cuda_device():
                return "cuda"
            if platform.system() == "Darwin" and platform.machine() == "arm64":
                return "metal"
            return "cpu"
        prefix = device.split(":", 1)[0].lower()
        if prefix == "cpu":
            return "cpu"
        if prefix in {"cuda", "gpu"}:
            return "cuda"
        if prefix in {"metal", "mps"}:
            return "metal"
        if prefix in {"vulkan", "hip"}:
            return prefix
        raise ValueError(f"Unsupported ZONOS3-Small GGML device: {device!r}.")

    def _session_options(self) -> Dict[str, Any]:
        opts: Dict[str, Any] = {}
        if "exec_plan" in self._kwargs and self._kwargs["exec_plan"] is not None:
            value = self._kwargs["exec_plan"]
            opts["zonos3_small.exec_plan"] = (
                value if isinstance(value, str) else json.dumps(value)
            )
        for key in ("voice_cache_slots", "reuse_prefill", "stream_chunk_frames"):
            if key in self._kwargs and self._kwargs[key] is not None:
                opts[f"zonos3_small.{key}"] = self._kwargs[key]
        for key in (
            "moe_policy",
            "moe_cpu_share",
            "moe_disk_experts",
            "moe_pin_experts",
            "moe_expert_cache_size",
            "moe_host_expert_cache_size",
            "moe_disk_expert_read_threads",
            "moe_cpu_expert_layers",
            "moe_cpu_expert_mmap",
            "moe_overlap_prefill",
        ):
            if key in self._kwargs and self._kwargs[key] is not None:
                opts[key] = self._kwargs[key]
        return opts

    def _build_server_config(self, port: int) -> Dict[str, Any]:
        backbone = str(self._backbone_path)
        session_options = self._session_options()
        preload = bool(self._kwargs.get("preload", True))
        models = []
        # ZONOS3-Small's audio.cpp tts session handles TTS, voice design, streaming,
        # and lazily loads wave_encoder on first voice-cloning request, so tts and
        # cloning share one resident backbone without eviction.
        for entry_id, task, mode, lazy in (
            ("tts", "tts", "streaming", not preload),
            ("asr", "asr", "offline", True),
        ):
            item: Dict[str, Any] = {
                "id": entry_id,
                "family": "zonos3_small",
                "path": backbone,
                "task": task,
                "mode": mode,
                "lazy": lazy,
            }
            if session_options:
                item["session_options"] = dict(session_options)
            models.append(item)

        config: Dict[str, Any] = {
            "host": HOST,
            "port": port,
            "backend": self._resolve_backend(),
            "lazy_load": True,
            "max_loaded_models": int(self._kwargs.get("max_loaded_models", 1)),
            "models": models,
        }
        if "threads" in self._kwargs and self._kwargs["threads"] is not None:
            config["threads"] = int(self._kwargs["threads"])
        return config

    def _command(self, config_path: Path) -> List[str]:
        if self._server_path is None:
            raise ImportError(self._missing_executable())
        return [
            self._server_path,
            "--config",
            str(config_path),
            "--no-ui",
        ]

    def load(self) -> None:
        if self._process is not None:
            return
        gguf_dir = self._gguf_dir
        required = [
            Path(name).name
            for name in (*GGML_SHARED_FILES, GGML_BACKBONE_FILES[self._quant])
        ]
        missing = [name for name in required if not (gguf_dir / name).is_file()]
        if missing:
            raise ValueError(
                f"Missing ZONOS3-Small GGML model file(s) in {gguf_dir}: {', '.join(missing)}"
            )

        with socket.socket() as port_socket:
            port_socket.bind((HOST, 0))
            port = port_socket.getsockname()[1]

        config_dir = TemporaryDirectory(prefix="zonos3-small-ggml-")
        config_path = Path(config_dir.name) / "server.json"
        config_path.write_text(
            json.dumps(self._build_server_config(port), indent=2), encoding="utf-8"
        )
        command = self._command(config_path)
        env = {
            **self._server_env,
            **{
                key: os.environ[key]
                for key in DEVICE_VISIBILITY_KEYS
                if key in os.environ
            },
            "XINFERENCE_MODEL_UID": self._model_uid,
        }
        timeout = float(
            os.environ.get("XINFERENCE_ZONOS3_STARTUP_TIMEOUT", str(STARTUP_TIMEOUT))
        )
        try:
            self._config_dir = config_dir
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
                time.sleep(0.1)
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
        config_dir, self._config_dir = self._config_dir, None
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
                if config_dir is not None:
                    config_dir.cleanup()

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError("ZONOS3-Small GGML server is not loaded.")
        return self._client

    def _validate_engine_speech_request(
        self,
        language: Optional[str],
        instructions: Optional[str],
        prompt_text: Optional[str],
        options: Dict[str, Any],
    ) -> None:
        if options.get("task") == "generate":
            raise InvalidModelRequestError(
                "ZONOS3-Small GGML (audio.cpp) does not support task='generate'."
            )
        for cfg in ("reference_cfg", "instruction_cfg", "tag_cfg"):
            if cfg in options and options[cfg] != 1.0:
                raise InvalidModelRequestError(
                    f"ZONOS3-Small GGML (audio.cpp) does not support {cfg} > 1.0."
                )
        if options.get("max_new_tokens", 0) > 9000:
            raise InvalidModelRequestError(
                "ZONOS3-Small GGML max_new_tokens must be between 1 and 9000."
            )
        if "repetition_penalty" in options and options["repetition_penalty"] < 1.0:
            raise InvalidModelRequestError(
                "ZONOS3-Small GGML repetition_penalty must be >= 1.0."
            )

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
        req_options: Dict[str, Any] = {}
        option_names = {"max_new_tokens": "max_tokens"}
        for key in (
            "seed",
            "max_new_tokens",
            "top_k",
            "top_p",
            "temperature",
            "repetition_penalty",
            "pauses",
        ):
            if key in options:
                req_options[option_names.get(key, key)] = options[key]
        if language is not None:
            req_options["language"] = language

        body: Dict[str, Any] = {
            "model": "tts",
            "input": text,
            "response_format": "pcm",
            "stream": stream,
        }
        if stream:
            body["stream_format"] = "audio"
        if instructions is not None:
            body["instructions"] = instructions
        if reference_path is not None:
            body["voice_ref"] = {"type": "path", "path": str(reference_path)}
            if prompt_text is not None:
                body["reference_text"] = prompt_text
        if req_options:
            body["options"] = req_options

        with client.stream("POST", "/v1/audio/speech", json=body) as response:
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
        req_options: Dict[str, Any] = {"temperature": temperature}
        if instructions is not None:
            req_options["instruction"] = instructions
        for key in ("speaker_labels", "pauses", "seed", "top_k", "top_p"):
            if key in options:
                req_options[key] = options[key]
        if "max_new_tokens" in options:
            req_options["max_tokens"] = options["max_new_tokens"]

        body: Dict[str, Any] = {
            "model": "asr",
            "audio": str(audio_path),
            "options": req_options,
        }
        if prompt is not None:
            body["text"] = prompt

        response = client.post("/v1/audio/transcriptions", json=body)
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
        req_options: Dict[str, Any] = {
            "target_language": target_language,
            "temperature": temperature,
        }
        for key in ("seed", "top_k", "top_p"):
            if key in options:
                req_options[key] = options[key]
        if "max_new_tokens" in options:
            req_options["max_tokens"] = options["max_new_tokens"]

        body: Dict[str, Any] = {
            "model": "asr",
            "audio": str(audio_path),
            "options": req_options,
        }
        if prompt is not None:
            body["text"] = prompt

        response = client.post("/v1/audio/transcriptions", json=body)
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
        raise InvalidModelRequestError(
            "ZONOS3-Small GGML (audio.cpp) does not support audio chat; "
            "use the transformers, PyTorch (zonos3-serve), or SGLang-Omni engine."
        )
