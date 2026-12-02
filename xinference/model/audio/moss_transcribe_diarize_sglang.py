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

import os
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ...core.exceptions import InvalidAudioInputError
from .moss_transcribe_diarize import (
    MossTranscribeDiarizeModel,
    _format_transcription,
    _require_complete_transcription,
    _transcription_instruction,
    _validate_transcription_request,
)
from .native_async import NativeAsyncAudioModel

if TYPE_CHECKING:
    from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
    from sglang_omni.proto import OmniRequest

    from .core import AudioModelFamilyV2


SGLANG_OMNI_CUDA_REQUIREMENT = (
    "MOSS-Transcribe-Diarize SGLang-Omni requires an NVIDIA CUDA 13 device."
)


def supports_sglang_omni_cuda_version(cuda_version: Optional[str]) -> bool:
    return (cuda_version or "").startswith("13.")


class _MossPipeline:
    def __init__(self, runner: MultiProcessPipelineRunner) -> None:
        self._runner = runner

    async def generate(self, prompt: OmniRequest, request_id: str):
        if self._runner.fatal_error is not None:
            raise RuntimeError(
                "MOSS-Transcribe-Diarize SGLang-Omni pipeline failed."
            ) from self._runner.fatal_error
        if not self._runner.started:
            raise RuntimeError("MOSS-Transcribe-Diarize SGLang-Omni is not ready.")
        try:
            yield await self._runner.coordinator.submit(request_id, prompt)
        except RuntimeError as exc:
            if "Could not decode MOSS-Transcribe-Diarize audio input" in str(exc):
                raise InvalidAudioInputError(
                    "Invalid audio file: cannot decode audio."
                ) from exc
            raise

    async def abort(self, request_id: str) -> None:
        if self._runner.started:
            await self._runner.coordinator.abort(request_id)

    async def shutdown(self) -> None:
        await self._runner.stop()


class SGLangOmniMossTranscribeDiarizeModel(NativeAsyncAudioModel):
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: AudioModelFamilyV2,
        device: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(model_uid, model_path, model_spec, **kwargs)
        self._device = device

    async def _load(self) -> None:
        MossTranscribeDiarizeModel.check_model_trust(self.model_family)

        import torch

        device = torch.device(self._device or "cuda:0")
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or not supports_sglang_omni_cuda_version(torch.version.cuda)
        ):
            raise ValueError(SGLANG_OMNI_CUDA_REQUIREMENT)
        path = Path(self._model_path).resolve()
        if not (path / "config.json").is_file():
            raise ValueError("MOSS-Transcribe-Diarize requires a local checkpoint.")

        from sglang_omni.config import EngineArgs
        from sglang_omni.models.moss_transcribe_diarize.config import (
            MossTranscribeDiarizePipelineConfig,
        )
        from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner

        config = MossTranscribeDiarizePipelineConfig(model_path=str(path))
        stage = next(
            stage for stage in config.stages if stage.name == config.entry_stage
        )
        stage.gpu = device.index or 0
        options = {**(self.model_family.default_model_config or {}), **self._kwargs}
        supported = {
            "attention_backend",
            "context_length",
            "disable_cuda_graph",
            "enable_torch_compile",
            "max_running_requests",
            "max_total_tokens",
            "mem_fraction_static",
        }
        if unsupported := options.keys() - supported:
            raise ValueError(
                "Unsupported MOSS-Transcribe-Diarize SGLang-Omni launch arguments: "
                f"{sorted(unsupported)}"
            )
        stage.engine = EngineArgs(
            **{**stage.engine.model_dump(exclude_unset=True), **options}
        )
        runner = MultiProcessPipelineRunner(config)
        await runner.start(
            timeout=float(os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", "600"))
        )
        self._engine = _MossPipeline(runner)

    def transcriptions(self, *args, **kwargs):
        raise RuntimeError("Use the asynchronous transcription entrypoint")

    async def async_transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[list[str]] = None,
        *,
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> dict[str, Any]:
        _validate_transcription_request(
            audio,
            response_format,
            temperature,
            timestamp_granularities,
            max_new_tokens,
            kwargs,
        )

        from sglang_omni.proto import OmniRequest

        params: dict[str, Any] = {"temperature": temperature}
        if max_new_tokens is not None:
            params["max_new_tokens"] = max_new_tokens
        # Supply a message instead of an already-rendered prompt so caller hints
        # cannot bypass the model's audio template.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": ""},
                    {
                        "type": "text",
                        "text": _transcription_instruction(language, prompt),
                    },
                ],
            }
        ]
        request = OmniRequest(
            inputs={"audio_bytes": audio, "messages": messages}, params=params
        )
        result = None
        async with aclosing(self._generate(request)) as outputs:
            async for output in outputs:
                result = output
        if result is None:
            raise RuntimeError(
                "MOSS-Transcribe-Diarize SGLang-Omni returned no result."
            )
        _require_complete_transcription(result.get("finish_reason"))
        return _format_transcription(
            result["text"], response_format, result["duration_s"]
        )
