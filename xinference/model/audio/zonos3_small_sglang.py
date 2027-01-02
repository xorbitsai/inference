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

import asyncio
import base64
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional

from ...core.exceptions import InvalidModelRequestError
from .zonos3_mini import SAMPLE_RATE
from .zonos3_mini_sglang import SGLangOmniZonos3MiniModel
from .zonos3_small import Zonos3SmallModel
from .zonos3_small_cache import SGLANG_MODEL_FILES

if TYPE_CHECKING:
    import numpy as np
    from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
    from sglang_omni.proto import OmniRequest


class SGLangOmniZonos3SmallModel(Zonos3SmallModel):
    """Run Zyphra/ZONOS3-Small through SGLang-Omni's multi-stage pipeline."""

    supports_streaming = True
    supports_chat = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._runner: Optional[MultiProcessPipelineRunner] = None

    def load(self) -> None:
        if sys.platform != "linux" or sys.version_info >= (3, 13):
            raise ValueError(
                "ZONOS3-Small SGLang-Omni requires Linux and Python 3.11 or 3.12."
            )

        import torch

        device = torch.device(self._device or "cuda:0")
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.version.cuda is None
        ):
            raise ValueError("ZONOS3-Small SGLang-Omni requires an NVIDIA CUDA device.")

        allowed_kwargs = {"gpu_memory_fraction", "max_running_requests"}
        unknown = sorted(set(self._kwargs) - allowed_kwargs)
        if unknown:
            raise ValueError(
                f"Unsupported ZONOS3-Small SGLang-Omni launch arguments: {unknown}"
            )

        model_path = Path(self._model_path).absolute()
        missing = [
            name for name in SGLANG_MODEL_FILES if not (model_path / name).is_file()
        ]
        if missing:
            raise ValueError(
                f"Incomplete local ZONOS3-Small SGLang-Omni checkpoint at {model_path}: "
                f"{', '.join(missing)}"
            )

        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=SGLangOmniZonos3MiniModel._run_loop, args=(loop,), daemon=True
        )
        thread.start()
        self._loop, self._thread = loop, thread
        try:
            asyncio.run_coroutine_threadsafe(
                self._start(str(model_path), device.index or 0), loop
            ).result()
        except BaseException:
            self.stop()
            raise

    async def _start(self, model_path: str, gpu_index: int) -> None:
        import torch

        try:
            from sglang_omni.models.zonos3.config import Zonos3PipelineConfig
            from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
        except ImportError as exc:
            raise ImportError(
                "Install SGLang-Omni with ZONOS3-Small support or enable the model "
                "virtual environment."
            ) from exc

        config = Zonos3PipelineConfig(model_path=model_path)
        if torch.cuda.device_count() == 1:
            for stage in config.stages:
                stage.gpu = gpu_index
        if "gpu_memory_fraction" in self._kwargs:
            for stage in config.stages:
                if hasattr(stage, "gpu_memory_fraction"):
                    stage.gpu_memory_fraction = self._kwargs["gpu_memory_fraction"]
        if "max_running_requests" in self._kwargs:
            for stage in config.stages:
                factory = getattr(stage, "factory", None)
                if factory is not None and hasattr(factory, "max_running_requests"):
                    factory.max_running_requests = self._kwargs["max_running_requests"]

        runner = MultiProcessPipelineRunner(config)
        timeout = float(os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", "900"))
        await runner.start(timeout=timeout)
        self._runner = runner

    def stop(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        try:
            if self._runner is not None:
                asyncio.run_coroutine_threadsafe(self._runner.stop(), loop).result()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            self._runner = self._loop = self._thread = None

    def _validate_engine_speech_request(
        self,
        language: Optional[str],
        instructions: Optional[str],
        prompt_text: Optional[str],
        options: Dict[str, Any],
    ) -> None:
        if language is not None:
            raise InvalidModelRequestError(
                "ZONOS3-Small SGLang-Omni does not accept an explicit language."
            )
        for name in ("top_k", "top_p"):
            if options.get(name) == 0:
                raise InvalidModelRequestError(
                    f"{name} must be positive for SGLang-Omni."
                )

    def _runtime(self) -> tuple[MultiProcessPipelineRunner, asyncio.AbstractEventLoop]:
        if self._runner is None or self._loop is None:
            raise RuntimeError("ZONOS3-Small SGLang-Omni model is not loaded.")
        return self._runner, self._loop

    @staticmethod
    def _waveform(payload: dict) -> np.ndarray:
        import numpy as np

        if payload["sample_rate"] != SAMPLE_RATE:
            raise RuntimeError("Unexpected ZONOS3-Small SGLang-Omni sample rate.")
        return np.frombuffer(payload["audio_waveform"], dtype=np.float32)

    @staticmethod
    def _extract_text(payload: Any) -> str:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, dict):
            for key in ("text", "output_text", "content"):
                if isinstance(payload.get(key), str):
                    return payload[key]
        return str(payload or "")

    def _make_speech_request(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
        *,
        stream: bool,
    ) -> OmniRequest:
        from sglang_omni.proto import OmniRequest

        preprocessing: Dict[str, Any] = {}
        task = options.get("task", "tts")
        if task != "tts":
            preprocessing["task"] = task
        if instructions:
            preprocessing["instructions"] = [instructions]
        for key in ("pauses", "reference_cfg", "instruction_cfg", "tag_cfg"):
            if key in options:
                preprocessing[key] = options[key]

        references: List[Dict[str, Any]] = []
        if reference_path is not None:
            ref: Dict[str, Any] = {"audio_path": str(reference_path)}
            if prompt_text:
                ref["text"] = prompt_text
            references.append(ref)

        params: Dict[str, Any] = {
            key: options[key]
            for key in (
                "seed",
                "max_new_tokens",
                "top_k",
                "top_p",
                "temperature",
                "repetition_penalty",
            )
            if key in options
        }
        params["stream"] = stream
        if preprocessing:
            params["stage_params"] = {"preprocessing": preprocessing}

        inputs: Dict[str, Any] = {"text": text}
        if references:
            inputs["references"] = references
        return OmniRequest(inputs=inputs, params=params)

    def _generate_speech(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> np.ndarray:
        runner, loop = self._runtime()
        request = self._make_speech_request(
            text, reference_path, prompt_text, instructions, options, stream=False
        )
        result = asyncio.run_coroutine_threadsafe(
            runner.coordinator.submit(uuid.uuid4().hex, request), loop
        )
        try:
            return self._waveform(result.result())
        except RuntimeError as exc:
            if "Zonos3 request:" in str(exc):
                raise InvalidModelRequestError(str(exc)) from exc
            raise

    def _generate_speech_stream(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> Generator[np.ndarray, None, None]:
        from sglang_omni.proto import StreamMessage

        runner, loop = self._runtime()
        request = self._make_speech_request(
            text, reference_path, prompt_text, instructions, options, stream=True
        )
        stream = runner.coordinator.stream(uuid.uuid4().hex, request)
        try:
            while (
                message := asyncio.run_coroutine_threadsafe(
                    anext(stream, None), loop
                ).result()
            ) is not None:
                if isinstance(message, StreamMessage) and message.modality == "audio":
                    yield self._waveform(message.chunk)
        except RuntimeError as exc:
            if "Zonos3 request:" in str(exc):
                raise InvalidModelRequestError(str(exc)) from exc
            raise
        finally:
            asyncio.run_coroutine_threadsafe(stream.aclose(), loop).result()

    def _transcribe(
        self,
        audio_path: Path,
        prompt: Optional[str],
        instructions: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        from sglang_omni.proto import OmniRequest

        runner, loop = self._runtime()
        preprocessing: Dict[str, Any] = {}
        if instructions:
            preprocessing["instructions"] = [instructions]
        for key in ("speaker_labels", "pauses"):
            if key in options:
                preprocessing[key] = options[key]
        if "top_k" in options:
            preprocessing["text_top_k"] = options["top_k"]
        if "top_p" in options:
            preprocessing["text_top_p"] = options["top_p"]

        params: Dict[str, Any] = {"temperature": temperature}
        if prompt:
            params["prompt"] = prompt
        for key in ("seed", "max_new_tokens"):
            if key in options:
                params[key] = options[key]
        if preprocessing:
            params["stage_params"] = {"preprocessing": preprocessing}

        request = OmniRequest(
            inputs={"audio_bytes": audio_path.read_bytes()},
            params=params,
            metadata={"task": "asr"},
        )
        result = asyncio.run_coroutine_threadsafe(
            runner.coordinator.submit(uuid.uuid4().hex, request), loop
        )
        try:
            return self._extract_text(result.result()).strip()
        except RuntimeError as exc:
            if "Zonos3 request:" in str(exc):
                raise InvalidModelRequestError(str(exc)) from exc
            raise

    def _translate(
        self,
        audio_path: Path,
        target_language: str,
        prompt: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        from sglang_omni.proto import OmniRequest

        runner, loop = self._runtime()
        preprocessing: Dict[str, Any] = {"target_language": target_language}
        if "top_k" in options:
            preprocessing["text_top_k"] = options["top_k"]
        if "top_p" in options:
            preprocessing["text_top_p"] = options["top_p"]

        params: Dict[str, Any] = {
            "task": "translate",
            "temperature": temperature,
            "stage_params": {"preprocessing": preprocessing},
        }
        if prompt:
            params["prompt"] = prompt
        for key in ("seed", "max_new_tokens"):
            if key in options:
                params[key] = options[key]

        request = OmniRequest(
            inputs={"audio_bytes": audio_path.read_bytes()},
            params=params,
            metadata={"task": "asr"},
        )
        result = asyncio.run_coroutine_threadsafe(
            runner.coordinator.submit(uuid.uuid4().hex, request), loop
        )
        try:
            return self._extract_text(result.result()).strip()
        except RuntimeError as exc:
            if "Zonos3 request:" in str(exc):
                raise InvalidModelRequestError(str(exc)) from exc
            raise

    def _chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        task: str,
        options: Dict[str, Any],
        stream: bool,
    ) -> str:
        from sglang_omni.proto import OmniRequest

        runner, loop = self._runtime()
        wire_messages: List[Dict[str, Any]] = []
        for message in messages:
            if message["role"] in {"system", "developer"}:
                continue
            content: List[Dict[str, Any]] = []
            for part in message["parts"]:
                if part["type"] == "audio":
                    wav_bytes = Path(part["audio_path"]).read_bytes()
                    content.append(
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(wav_bytes).decode("ascii"),
                                "format": "wav",
                            },
                        }
                    )
                else:
                    content.append({"type": "text", "text": part["text"]})
            wire_messages.append({"role": message["role"], "content": content})

        preprocessing: Dict[str, Any] = {"task": task}
        if "top_k" in options:
            preprocessing["text_top_k"] = options["top_k"]
        if "top_p" in options:
            preprocessing["text_top_p"] = options["top_p"]

        params: Dict[str, Any] = {
            "stage_params": {"preprocessing": preprocessing},
            "stream": False,
        }
        for key in ("temperature", "seed", "max_new_tokens"):
            if key in options:
                params[key] = options[key]

        request = OmniRequest(inputs=wire_messages, params=params)
        result = asyncio.run_coroutine_threadsafe(
            runner.coordinator.submit(uuid.uuid4().hex, request), loop
        )
        try:
            return self._extract_text(result.result()).strip()
        except RuntimeError as exc:
            if "Zonos3 request:" in str(exc):
                raise InvalidModelRequestError(str(exc)) from exc
            raise
