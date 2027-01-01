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
import logging
import os
import typing
from glob import glob
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from typing_extensions import TypedDict

from ...core.exceptions import InvalidModelRequestError
from ...device_utils import (
    get_available_device,
    get_device_preferred_dtype,
    is_device_available,
)
from ...utils import make_hashable
from .batch import AudioRequestBatcher
from .utils import resolve_whisper_timestamps

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)


def _check_whisper_language(language: str, generation_config) -> None:
    # Mirror the lookup transformers does in generate(), where an unknown
    # language raises a plain ValueError that the API reports as a server error.
    from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

    lang_to_id = getattr(generation_config, "lang_to_id", None)
    if not isinstance(lang_to_id, dict):
        lang_to_id = None
    normalized = language.lower()
    if lang_to_id is not None:
        if normalized in lang_to_id:
            return
    elif normalized.startswith("<|") and normalized.endswith("|>"):
        # No checkpoint map to consult: accept any well-formed language token.
        if normalized[2:-2] in TO_LANGUAGE_CODE.values():
            return
    if normalized in TO_LANGUAGE_CODE:
        language_token = f"<|{TO_LANGUAGE_CODE[normalized]}|>"
    elif normalized in TO_LANGUAGE_CODE.values():
        language_token = f"<|{normalized}|>"
    else:
        raise InvalidModelRequestError(f"Unsupported Whisper language: {language}")
    if lang_to_id is not None and language_token not in lang_to_id:
        raise InvalidModelRequestError(
            f"Unsupported Whisper language for this model: {language}"
        )


class WhisperModelConfig(TypedDict, total=False):
    chunk_length_s: Optional[float]
    stride_length_s: Optional[float]
    return_timestamps: Optional[bool]
    batch_size: Optional[int]


class WhisperModel:
    allow_batch = True

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        self._device = device
        self._model = None
        self._max_new_tokens = max_new_tokens
        self._batcher = AudioRequestBatcher(
            self._run_transcription_batch,
            lambda request: make_hashable(request["pipeline_kwargs"]),
            request_batch_size=int(kwargs.pop("request_batch_size", 4)),
            batch_interval=float(kwargs.pop("batch_interval", 0.01)),
        )
        self._model_config: WhisperModelConfig = self._sanitize_model_config(
            typing.cast(WhisperModelConfig, kwargs)
        )

    def _sanitize_model_config(
        self, model_config: Optional[WhisperModelConfig]
    ) -> WhisperModelConfig:
        if model_config is None:
            model_config = WhisperModelConfig()
        model_config.setdefault("chunk_length_s", 30)
        model_config.setdefault("stride_length_s", None)
        model_config.setdefault("return_timestamps", False)
        model_config.setdefault("batch_size", 16)
        return model_config

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    def load(self):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        if self._device is None:
            self._device = get_available_device()
        else:
            if not is_device_available(self._device):
                raise ValueError(f"Device {self._device} is not available!")

        torch_dtype = get_device_preferred_dtype(self._device)
        use_safetensors = any(glob(os.path.join(self._model_path, "*.safetensors")))

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self._model_path,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=use_safetensors,
        )
        model.to(self._device)

        processor = AutoProcessor.from_pretrained(self._model_path)

        self._model = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=self._model_config.get("chunk_length_s"),
            stride_length_s=self._model_config.get("stride_length_s"),
            return_timestamps=self._model_config.get("return_timestamps"),
            batch_size=self._model_config.get("batch_size"),
            torch_dtype=torch_dtype,
            device=self._device,
        )

    def _generation_kwargs(self, task: str, language: Optional[str]) -> Dict:
        generate_kwargs: Dict = {}
        # The ASR pipeline applies checkpoint task-specific generation settings.
        generation_config = getattr(self._model, "generation_config", None)
        multilingual = getattr(generation_config, "is_multilingual", None)
        if not isinstance(multilingual, bool):
            backend = getattr(self._model, "model", None)
            generation_config = getattr(backend, "generation_config", None)
            multilingual = getattr(generation_config, "is_multilingual", None)
        if task == "transcribe":
            # Let Whisper's generation config account for the decoder prefix by default.
            if self._max_new_tokens is not None:
                generate_kwargs["max_new_tokens"] = self._max_new_tokens
            if multilingual is False:
                # Transformers rejects both task and language for these checkpoints.
                if language and language.lower() not in ("en", "english", "<|en|>"):
                    raise InvalidModelRequestError(
                        f"Model {self._model_spec.model_name} only supports English transcription."
                    )
                return generate_kwargs
        generate_kwargs["task"] = task
        # A blank form field means no language, as for English-only checkpoints.
        if language is not None and language.strip():
            _check_whisper_language(language, generation_config)
            generate_kwargs["language"] = language
        return generate_kwargs

    @staticmethod
    def _pipeline_kwargs(
        generate_kwargs: Dict,
        response_format: str,
        temperature: float,
        timestamp_granularities: Optional[List[str]],
    ) -> dict:
        generate_kwargs = dict(generate_kwargs)
        if temperature != 0:
            generate_kwargs.update(temperature=temperature, do_sample=True)
        pipeline_kwargs: dict = {"generate_kwargs": generate_kwargs}
        granularity = resolve_whisper_timestamps(
            response_format, timestamp_granularities
        )
        if granularity is not None:
            pipeline_kwargs["return_timestamps"] = (
                "word" if granularity == "word" else True
            )
        return pipeline_kwargs

    def _call_model(
        self,
        audio: bytes,
        generate_kwargs: Dict,
        response_format: str,
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
    ):
        pipeline_kwargs = self._pipeline_kwargs(
            generate_kwargs, response_format, temperature, timestamp_granularities
        )
        assert callable(self._model)
        # verbose_json reports the length of the audio, and maybe its language.
        if isinstance(audio, bytes) and "return_timestamps" in pipeline_kwargs:
            audio = self._decode_audio(audio)
        result = self._model(audio, **pipeline_kwargs)
        return self._format_result(
            result, response_format, temperature, pipeline_kwargs, audio
        )

    @staticmethod
    def _reports_detected_language(pipeline_kwargs: dict) -> bool:
        # Only verbose_json sets return_timestamps. Translations are English, and
        # so is the audio of English-only checkpoints, which take no task.
        generate_kwargs = pipeline_kwargs["generate_kwargs"]
        return (
            "return_timestamps" in pipeline_kwargs
            and generate_kwargs.get("task") == "transcribe"
            and "language" not in generate_kwargs
        )

    def _detect_language(self, audio) -> str:
        # The pipeline's return_language option shifts word timestamps by one
        # token, so ask the model. The extractor keeps the first 30 seconds.
        try:
            from transformers.models.whisper.tokenization_whisper import LANGUAGES

            assert self._model is not None
            model = self._model.model
            # A checkpoint can preset the language, then generate() detects nothing.
            preset = getattr(model.generation_config, "language", None)
            if preset is not None:
                preset = preset.strip("<|>")
                return LANGUAGES.get(preset, preset)
            extractor = self._model.feature_extractor
            features = extractor(
                audio, sampling_rate=extractor.sampling_rate, return_tensors="pt"
            ).input_features.to(model.device, model.dtype)
            token_id = model.detect_language(features).item()
            lang_to_id = model.generation_config.lang_to_id
            code = next(k for k, v in lang_to_id.items() if v == token_id)[2:-2]
            return LANGUAGES.get(code, code)
        except Exception:
            # The transcription itself succeeded, as did those of its batch peers.
            logger.warning(
                "Whisper language detection failed, reporting english", exc_info=True
            )
            return "english"

    def _format_result(
        self, results, response_format, temperature, pipeline_kwargs, audio
    ):
        if response_format == "json":
            return {"text": results["text"]}
        generate_kwargs = pipeline_kwargs["generate_kwargs"]
        return_timestamps = pipeline_kwargs["return_timestamps"]
        if self._reports_detected_language(pipeline_kwargs):
            language = self._detect_language(audio)
        else:
            language = generate_kwargs.get("language", "english")
        task = generate_kwargs.get("task", "transcribe")
        assert self._model is not None
        duration = len(audio) / self._model.feature_extractor.sampling_rate

        if return_timestamps is True:
            segments: List[dict] = []

            def _get_chunk_segment_json(idx, text, start, end):
                find_start = 0
                if segments:
                    find_start = segments[-1]["seek"] + len(segments[-1]["text"])
                return {
                    "id": idx,
                    "seek": results["text"].find(text, find_start),
                    "start": start,
                    "end": end,
                    "text": text,
                    "tokens": [],
                    "temperature": temperature,
                    # We can't provide these values.
                    "avg_logprob": 0.0,
                    "compression_ratio": 0.0,
                    "no_speech_prob": 0.0,
                }

            for idx, c in enumerate(results.get("chunks", [])):
                text = c["text"]
                start, end = c["timestamp"]
                # Whisper predicts no end when the audio stops in mid-speech.
                end = duration if end is None else end
                segments.append(_get_chunk_segment_json(idx, text, start, end))

            return {
                "task": task,
                "language": language,
                "duration": duration,
                "text": results["text"],
                "segments": segments,
            }
        else:
            assert return_timestamps == "word"

            words = []
            for idx, c in enumerate(results.get("chunks", [])):
                text = c["text"]
                start, end = c["timestamp"]
                # Whisper predicts no end when the audio stops in mid-speech.
                end = duration if end is None else end
                words.append({"word": text, "start": start, "end": end})

            return {
                "task": task,
                "language": language,
                "duration": duration,
                "text": results["text"],
                "words": words,
            }

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
    ):
        if prompt is not None:
            logger.warning(
                "Prompt for whisper transcriptions will be ignored: %s", prompt
            )
        return self._call_model(
            audio=audio,
            generate_kwargs=self._generation_kwargs("transcribe", language),
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
        )

    def translations(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
    ):
        if not self._model_spec.multilingual:
            raise InvalidModelRequestError(
                f"Model {self._model_spec.model_name} is not suitable for translations."
            )
        if prompt is not None:
            logger.warning(
                "Prompt for whisper transcriptions will be ignored: %s", prompt
            )
        return self._call_model(
            audio=audio,
            generate_kwargs=self._generation_kwargs("translate", language),
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
        )

    def _decode_audio(self, audio: bytes):
        from transformers.pipelines.audio_utils import ffmpeg_read

        assert self._model is not None
        # Use the same decoder and target rate as the native pipeline, before
        # its list preprocessing can let one malformed upload abort its peers.
        return ffmpeg_read(audio, self._model.feature_extractor.sampling_rate)

    def _run_transcription_batch(
        self, requests: List[dict]
    ) -> List[Union[dict, Exception]]:
        assert callable(self._model)
        first = requests[0]
        decode = len(requests) > 1 or "return_timestamps" in first["pipeline_kwargs"]
        outputs: List[Union[dict, Exception]] = [{} for _ in requests]
        audios = []
        indices = []
        for index, request in enumerate(requests):
            try:
                audio = request["audio"]
                if decode and isinstance(audio, bytes):
                    audio = self._decode_audio(audio)
                audios.append(audio)
                indices.append(index)
            except Exception as error:
                outputs[index] = error
        if not audios:
            return outputs
        results = self._model(
            audios if len(audios) > 1 else audios[0], **first["pipeline_kwargs"]
        )
        if len(audios) == 1:
            results = [results]
        if not isinstance(results, list) or len(results) != len(indices):
            raise RuntimeError("Whisper returned an unexpected batch result count")
        for index, audio, result in zip(indices, audios, results):
            request = requests[index]
            outputs[index] = self._format_result(
                result,
                request["response_format"],
                request["temperature"],
                request["pipeline_kwargs"],
                audio,
            )
        return outputs

    async def _async_transcription(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        *,
        task: str = "transcribe",
    ):
        if task == "translate" and not self._model_spec.multilingual:
            raise InvalidModelRequestError(
                f"Model {self._model_spec.model_name} is not suitable for translations."
            )
        if prompt is not None:
            logger.warning(
                "Prompt for whisper transcriptions will be ignored: %s", prompt
            )
        pipeline_kwargs = self._pipeline_kwargs(
            self._generation_kwargs(task, language),
            response_format,
            temperature,
            timestamp_granularities,
        )
        return await self._batcher.submit(
            dict(
                audio=audio,
                response_format=response_format,
                temperature=temperature,
                pipeline_kwargs=pipeline_kwargs,
            )
        )

    async def async_transcriptions(self, *args, **kwargs):
        return await self._async_transcription(*args, **kwargs)

    async def async_translations(self, *args, **kwargs):
        return await self._async_transcription(*args, task="translate", **kwargs)
