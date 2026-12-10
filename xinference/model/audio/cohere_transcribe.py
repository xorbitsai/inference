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

import math
import shutil
from typing import Any, Iterable, Optional

from ...core.exceptions import InvalidModelRequestError
from ...device_utils import (
    get_available_device,
    get_device_preferred_dtype,
    is_device_available,
)
from .utils import decode_audio

FAMILY = "cohere_asr_v2"
LANGUAGES = {
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
}


def validate_transcription_request(
    language: Optional[str],
    response_format: str,
    temperature: float,
    timestamp_granularities: Optional[list[str]],
    kwargs: dict[str, Any],
) -> tuple[Optional[str], bool]:
    language = (language or "").strip().lower()
    if language == "auto":
        language = ""
    if language and language not in LANGUAGES:
        raise InvalidModelRequestError(
            f"Unsupported Cohere Transcribe 2 language: {language}."
        )
    if response_format not in {"json", "verbose_json"}:
        raise InvalidModelRequestError(
            "Supported transcription formats are json and verbose_json."
        )
    if timestamp_granularities and (
        response_format != "verbose_json" or timestamp_granularities != ["word"]
    ):
        raise InvalidModelRequestError(
            "Word timestamps require response_format=verbose_json."
        )
    if not 0 <= temperature <= 1:
        raise InvalidModelRequestError("Temperature must be between 0 and 1.")
    if kwargs:
        raise InvalidModelRequestError(
            f"Unsupported transcription option: {next(iter(kwargs))}."
        )
    return language or None, bool(timestamp_granularities)


def format_transcription(
    text: str,
    response_format: str,
    language: Optional[str],
    duration: float,
    word_spans: Optional[Iterable[tuple[str, float, float]]] = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"text": text}
    if response_format == "verbose_json":
        result.update(
            task="transcribe", language=language or "unknown", duration=duration
        )
    if word_spans is not None:
        words = []
        previous_end = 0.0
        for word, start, end in word_spans:
            if not (math.isfinite(start) and math.isfinite(end) and start <= end):
                continue
            start = min(duration, max(previous_end, start))
            end = min(duration, max(start, end))
            words.append({"word": word, "start": start, "end": end})
            previous_end = end
        result["words"] = words
    return result


class TransformersCohereTranscribeModel:
    def __init__(self, model_uid, model_path, model_spec, device=None, **kwargs):
        self._model_path = model_path
        self.model_family = model_spec
        self._device = device
        self._model_kwargs = kwargs

    @property
    def model_ability(self):
        return self.model_family.model_ability

    def load(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Cohere Transcribe 2 requires the ffmpeg executable.")
        try:
            from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Cohere Transcribe 2 requires transformers>=5.27.0."
            ) from exc

        device = self._device or get_available_device()
        if not is_device_available(device):
            raise ValueError(f"Device {device} is unavailable.")
        self._model_kwargs.setdefault("dtype", get_device_preferred_dtype(device))
        self._processor = AutoProcessor.from_pretrained(self._model_path)
        self._model = CohereAsrV2ForConditionalGeneration.from_pretrained(
            self._model_path, **self._model_kwargs
        ).to(device)
        self._model.eval()

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[list[str]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        import torch

        language, timestamps = validate_transcription_request(
            language, response_format, temperature, timestamp_granularities, kwargs
        )
        sampling_rate = self._processor.feature_extractor.sampling_rate
        samples = decode_audio(audio, sampling_rate)
        inputs = self._processor.apply_transcription_request(samples, language=language)
        chunks = inputs["audio_chunk_index"]
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        generation_options = (
            {"do_sample": True, "temperature": temperature} if temperature else {}
        )
        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs, return_alignment_logits=timestamps, **generation_options
            )
        sequences = outputs.sequences if timestamps else outputs
        text = self._processor.decode(
            sequences, skip_special_tokens=True, audio_chunk_index=chunks
        )[0]
        word_spans = None
        if timestamps:
            transcripts = self._processor.decode(sequences, skip_special_tokens=True)
            aligned = self._processor.align_word_timestamps(
                transcripts,
                outputs.alignment_logits,
                inputs["attention_mask"],
                language=language,
                audio_chunk_index=chunks,
            )
            word_spans = (
                (word["text"], *word["timestamp"]) for word in aligned[0]["chunks"]
            )
        return format_transcription(
            text, response_format, language, len(samples) / sampling_rate, word_spans
        )
