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
from contextlib import aclosing, suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, NoReturn, Optional, Tuple, Union

from packaging.version import Version

from ...core.exceptions import InvalidModelRequestError
from ..cache_manager import CacheManager
from ..utils import ModelArtifactSource
from .cohere_transcribe import format_transcription, validate_transcription_request
from .native_async import NativeAsyncAudioModel, settle_request
from .utils import decode_audio


def _alignment_metadata(model_path: str, family) -> str:
    # The vLLM export has the same tensors but omits the CTC tokenizer.
    # Model actors do not carry the worker's built-in catalog.
    base = family.copy(update={"cache_name": None})
    for path in (model_path, CacheManager.get_cache_dir_for_family(base)):
        if (Path(path) / "alignment_tokenizer" / "tokenizer.json").is_file():
            return path
    return ModelArtifactSource(base.model_hub).snapshot_download(
        base.model_id.removesuffix("-vllm"),
        revision=base.model_revision,
        allow_patterns=[
            "config.json",
            "processor_config.json",
            "tokenizer*.json",
            "special_tokens_map.json",
            "alignment_tokenizer/*.json",
        ],
    )


class _WordAligner:
    """Align vLLM text on CPU. vLLM 0.36 skips the checkpoint's aux_ctc heads."""

    def __init__(self, model_path: str, family):
        import torch

        try:
            from transformers import (
                CohereAsrV2Config,
                CohereAsrV2ForConditionalGeneration,
                CohereAsrV2Processor,
            )
        except ImportError as exc:
            raise ImportError(
                "Cohere Transcribe 2 word timestamps require transformers>=5.27.0."
            ) from exc

        metadata = _alignment_metadata(model_path, family)
        self.processor = CohereAsrV2Processor.from_pretrained(metadata)
        config = CohereAsrV2Config.from_pretrained(metadata)
        model = CohereAsrV2ForConditionalGeneration.from_pretrained(
            model_path, config=config, dtype=torch.bfloat16, use_kernels=False
        ).eval()
        # Keep only the modules needed for alignment, never run a second decoder.
        self.encoder = model.model.encoder
        self.head = model.alignment_head

    def __call__(self, chunk, text: str, language: Optional[str]):
        import torch

        with torch.inference_mode():
            inputs = self.processor(
                audio=chunk,
                sampling_rate=self.processor.feature_extractor.sampling_rate,
                return_tensors="pt",
            )
            features = inputs["input_features"].to(dtype=self.encoder.dtype)
            mask = inputs["attention_mask"]
            config = self.head.config
            outputs = self.encoder(
                features,
                attention_mask=mask,
                output_hidden_states=[
                    config.word_timestamp_layer + 1,
                    config.word_boundary_layer + 1,
                ],
            )
            logits = self.head(outputs.hidden_states, features, mask)
            aligned = self.processor.align_word_timestamps(
                [text], logits, mask, language=language
            )
        return aligned[0]["chunks"]


class VLLMCohereTranscribeModel(NativeAsyncAudioModel):
    realtime_native_async = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aligner: Optional[_WordAligner] = None
        self._alignment_lock = asyncio.Lock()

    @staticmethod
    def check_vllm_version(
        installed_version: Optional[str] = None,
    ) -> Union[Literal[True], Tuple[Literal[False], str]]:
        if installed_version is None:
            try:
                installed_version = version("vllm")
            except PackageNotFoundError:
                return False, "Library 'vllm' is not installed."
        if Version(installed_version) < Version("0.36.0"):
            return False, "Cohere Transcribe 2 requires vllm>=0.36.0."
        return True

    async def _load(self) -> None:
        runtime = self.check_vllm_version()
        if runtime is not True:
            raise ImportError(runtime[1])
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Cohere Transcribe 2 requires the ffmpeg executable.")

        from vllm import AsyncEngineArgs
        from vllm.model_executor.models.cohere_asr import (
            CohereAsrForConditionalGeneration,
        )
        from vllm.platforms import current_platform
        from vllm.v1.engine.async_llm import AsyncLLM

        options = {**(self.model_family.default_model_config or {}), **self._kwargs}
        options.setdefault("max_num_seqs", 16)
        # The 0.36 wheel's FlashAttention PTX cannot run on GB10 with CUDA 13.0.
        if current_platform.is_device_capability((12, 1)):
            options.setdefault("mm_encoder_attn_backend", "TORCH_SDPA")
            if "attention_config" not in options:
                options.setdefault("attention_backend", "TRITON_ATTN")
        self._asr_class = CohereAsrForConditionalGeneration
        self._engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(model=self._model_path, **options)
        )
        try:
            self._stt_config = self._asr_class.get_speech_to_text_config(
                self._engine.model_config, "transcribe"
            )
        except Exception:
            await self._stop()
            raise

    def _align_words(self, chunk, text: str, language: Optional[str]):
        if self._aligner is None:
            self._aligner = _WordAligner(self._model_path, self.model_family)
        return self._aligner(chunk, text, language)

    async def _align_chunk(self, chunk, text: str, language: Optional[str]):
        async with self._alignment_lock:
            worker = asyncio.create_task(
                asyncio.to_thread(self._align_words, chunk, text, language)
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Cancelling the caller cannot stop the thread. Keep exclusive
                # access until it exits, even if the caller is cancelled again.
                with suppress(Exception):
                    await settle_request(worker)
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
        **kwargs,
    ) -> dict[str, Any]:
        from vllm import SamplingParams
        from vllm.config.speech_to_text import SpeechToTextParams
        from vllm.multimodal.audio import split_audio
        from vllm.sampling_params import RequestOutputKind

        language, timestamps = validate_transcription_request(
            language, response_format, temperature, timestamp_granularities, kwargs
        )
        config = self._stt_config
        sample_rate = int(config.sample_rate)
        samples = await asyncio.to_thread(decode_audio, audio, sample_rate)
        duration = len(samples) / sample_rate
        chunks = [samples]
        if config.max_audio_clip_s is not None and duration > config.max_audio_clip_s:
            if not config.allow_audio_chunking:
                raise InvalidModelRequestError(
                    "Audio exceeds the model's maximum clip duration."
                )
            chunks = await asyncio.to_thread(
                split_audio,
                audio_data=samples,
                sample_rate=sample_rate,
                max_clip_duration_s=config.max_audio_clip_s,
                overlap_duration_s=config.overlap_chunk_second,
                min_energy_window_size=config.min_energy_split_window_size,
            )

        model_config = self._engine.model_config
        texts = []
        word_spans: Optional[list[tuple[str, float, float]]] = (
            [] if timestamps else None
        )
        chunk_offset = 0.0
        for chunk in chunks:
            engine_prompt = await asyncio.to_thread(
                self._asr_class.get_generation_prompt,
                SpeechToTextParams(
                    audio=chunk,
                    stt_config=config,
                    model_config=model_config,
                    language=self._asr_class.validate_language(language),
                    request_prompt=prompt or "",
                ),
            )
            params = SamplingParams(
                max_tokens=model_config.max_model_len
                - len(engine_prompt["prompt_token_ids"]),
                temperature=temperature,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            result = None
            async with aclosing(
                self._generate(engine_prompt, sampling_params=params)
            ) as outputs:
                async for output in outputs:
                    if output.outputs:
                        result = output.outputs[0]
            if result is None or result.finish_reason != "stop":
                raise RuntimeError(
                    "Cohere Transcribe 2 did not complete transcription."
                )
            text = self._asr_class.post_process_output(result.text, model_config)
            if text:
                texts.append(text)
                if word_spans is not None:
                    aligned = await self._align_chunk(chunk, text, language)
                    for word in aligned:
                        start, end = word["timestamp"]
                        word_spans.append(
                            (word["text"], chunk_offset + start, chunk_offset + end)
                        )
            chunk_offset += len(chunk) / sample_rate

        separator = "" if language in self._asr_class.no_space_languages else " "
        return format_transcription(
            separator.join(texts), response_format, language, duration, word_spans
        )
