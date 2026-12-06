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
import shutil
from contextlib import aclosing
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, NoReturn, Optional, Tuple, Union

from packaging.version import Version

from ...core.exceptions import InvalidModelRequestError
from .moss_transcribe_diarize import (
    MossTranscribeDiarizeModel,
    _decode_audio,
    _format_transcription,
    _require_complete_transcription,
    _transcription_instruction,
    _validate_transcription_request,
)
from .native_async import NativeAsyncAudioModel

_MIN_VLLM_VERSION = Version("0.25.0")
_ENGINE_OPTIONS = {
    "disable_log_stats",
    "dtype",
    "enable_prefix_caching",
    "enforce_eager",
    "gpu_memory_utilization",
    "kv_cache_memory_bytes",
    "limit_mm_per_prompt",
    "max_model_len",
    "max_num_batched_tokens",
    "max_num_seqs",
    "mm_processor_cache_gb",
    "skip_mm_profiling",
    "tensor_parallel_size",
}


class VLLMMossTranscribeDiarizeModel(NativeAsyncAudioModel):
    @staticmethod
    def check_vllm_version(
        installed_version: Optional[str] = None,
    ) -> Union[Literal[True], Tuple[Literal[False], str]]:
        if installed_version is None:
            try:
                installed_version = version("vllm")
            except PackageNotFoundError:
                return False, "Library 'vllm' is not installed."
        if Version(installed_version) < _MIN_VLLM_VERSION:
            return False, f"MOSS-Transcribe-Diarize requires vllm>={_MIN_VLLM_VERSION}."
        return True

    async def _load(self) -> None:
        MossTranscribeDiarizeModel.check_model_trust(self.model_family)
        runtime = self.check_vllm_version()
        if runtime is not True:
            raise ImportError(runtime[1])
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "MOSS-Transcribe-Diarize requires the ffmpeg executable."
            )

        options = dict(self.model_family.default_model_config or {})
        options.update(self._kwargs)
        unsupported_options = options.keys() - _ENGINE_OPTIONS
        if unsupported_options:
            raise ValueError(
                "Unsupported MOSS-Transcribe-Diarize vLLM launch options: "
                + ", ".join(sorted(unsupported_options))
            )

        from vllm import AsyncEngineArgs
        from vllm.model_executor.models.moss_transcribe_diarize import (
            MossTranscribeDiarizeForConditionalGeneration,
        )
        from vllm.v1.engine.async_llm import AsyncLLM

        options.setdefault("limit_mm_per_prompt", {"audio": 1})
        self._engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=self._model_path,
                model_impl="vllm",
                trust_remote_code=True,
                **options,
            )
        )
        self._asr_class = MossTranscribeDiarizeForConditionalGeneration
        try:
            self._stt_config = self._asr_class.get_speech_to_text_config(
                self._engine.model_config, "transcribe"
            )
        except Exception:
            await self._stop()
            raise

    def transcriptions(self, *args, **kwargs) -> NoReturn:
        raise RuntimeError("Use the asynchronous transcription entrypoint.")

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

        from vllm import SamplingParams
        from vllm.config.speech_to_text import SpeechToTextParams
        from vllm.sampling_params import RequestOutputKind

        sampling_rate = int(self._stt_config.sample_rate)
        samples = await asyncio.to_thread(_decode_audio, audio, sampling_rate)
        duration = len(samples) / sampling_rate
        engine_prompt = await asyncio.to_thread(
            self._asr_class.get_generation_prompt,
            SpeechToTextParams(
                audio=samples,
                model_config=self._engine.model_config,
                stt_config=self._stt_config,
                request_prompt=_transcription_instruction(language, prompt),
            ),
        )

        output = None
        async with aclosing(
            self._generate(
                engine_prompt,
                sampling_params=SamplingParams(
                    temperature=temperature,
                    max_tokens=max_new_tokens if max_new_tokens is not None else 5120,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                ),
            )
        ) as outputs:
            async for request_output in outputs:
                if request_output.outputs:
                    output = request_output.outputs[0]
        if output is None:
            raise RuntimeError("MOSS-Transcribe-Diarize vLLM returned no result.")
        _require_complete_transcription(output.finish_reason)
        return _format_transcription(output.text, response_format, duration)

    def translations(self, *args, **kwargs) -> NoReturn:
        raise InvalidModelRequestError(
            "MOSS-Transcribe-Diarize does not support translations API."
        )
