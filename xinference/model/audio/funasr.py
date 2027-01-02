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
import tempfile
from typing import TYPE_CHECKING, List, Optional

from ...core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ...device_utils import get_available_device, is_device_available
from ...utils import dependency_import_guard
from .utils import decode_audio

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)


class FunASRModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._model_spec = model_spec
        self._device = device
        self._model = None
        self._realtime_enabled = kwargs.pop("realtime", False)
        if not isinstance(self._realtime_enabled, bool):
            raise ValueError("realtime must be a boolean")
        realtime_options = kwargs.pop("realtime_options", None)
        self._realtime_options = None
        if realtime_options is not None:
            from .funasr_realtime import NanoRealtimeOptions

            if not self._realtime_enabled:
                raise ValueError("realtime_options requires realtime=True")
            self._realtime_options = NanoRealtimeOptions.from_dict(realtime_options)
        self._realtime_ready = False
        self._kwargs = kwargs

    @property
    def model_ability(self):
        return self._model_spec.model_ability

    @staticmethod
    def _with_audio_duration(response: dict, audio: bytes) -> dict:
        try:
            response["duration"] = len(decode_audio(audio, 16000)) / 16000
        except InvalidAudioInputError:
            # FunASR can also read audio without FFmpeg. Keep the length of the
            # speech, which is all that the timestamps tell.
            logger.debug("Cannot decode the audio to report its duration")
        return response

    @staticmethod
    def _empty_transcription_response(response_format: str):
        if response_format == "json":
            return {"text": ""}
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "text": "",
                "duration": 0,
                "words": [],
                "segments": [],
            }
        raise ValueError(f"Unsupported response format: {response_format}")

    def convert_to_openai_format(self, input_data):
        text = input_data.get("text", "")
        timestamps = input_data.get("timestamp")
        try:
            has_timestamps = timestamps is not None and len(timestamps) > 0
        except TypeError:
            has_timestamps = False

        # VAD can provide sentence boundaries even without word timestamps.
        if not has_timestamps:
            timestamps = []

        try:
            normalized_timestamps = [
                (float(timestamp[0]), float(timestamp[1]))
                for timestamp in timestamps
                if timestamp is not None and len(timestamp) >= 2
            ]
        except (TypeError, ValueError):
            normalized_timestamps = []

        if has_timestamps and not normalized_timestamps:
            logger.warning(
                "FunASR returned invalid or empty timestamps for model_uid=%s",
                self._model_uid,
            )

        duration = 0.0
        if normalized_timestamps:
            start_time = normalized_timestamps[0][0] / 1000
            end_time = normalized_timestamps[-1][1] / 1000
            duration = end_time - start_time
        word_timestamps: List[dict] = [
            {"start": start / 1000, "end": end / 1000}
            for start, end in normalized_timestamps
        ]
        # SenseVoice returns the words. The raw text of Paraformer has a space
        # between them, which the punctuation model removes from ``text``.
        words = input_data.get("words") or (input_data.get("raw_text") or "").split()
        if len(words) == len(word_timestamps):
            word_timestamps = [
                {"word": word, **timestamp}
                for word, timestamp in zip(words, word_timestamps)
            ]
        output = {
            "task": "transcribe",
            "duration": duration,
            "text": text,
            "words": word_timestamps,
            "segments": [],
        }
        for sentence in input_data.get("sentence_info") or []:
            segment = {
                "id": len(output["segments"]),
                "start": sentence["start"] / 1000,
                "end": sentence["end"] / 1000,
                # ``spk_mode="vad_segment"`` names the text "sentence".
                "text": sentence.get("text", sentence.get("sentence", "")),
            }
            # Only a speaker model assigns speakers. ``sentence_timestamp``
            # also returns sentences for a model without one.
            if "spk" in sentence:
                segment["speaker"] = sentence["spk"]
            output["segments"].append(segment)

        return output

    def load(self):
        with dependency_import_guard("funasr"):
            from funasr import AutoModel

        if self._device is None:
            self._device = get_available_device()
        else:
            if not is_device_available(self._device):
                raise ValueError(f"Device {self._device} is not available!")

        kwargs = (
            self._model_spec.default_model_config.copy()
            if getattr(self._model_spec, "default_model_config", None)
            else {}
        )
        kwargs.update(self._kwargs)
        if self._realtime_enabled:
            if self._model_spec.model_name not in (
                "Fun-ASR-Nano-2512",
                "Fun-ASR-MLT-Nano-2512",
            ):
                raise ValueError(
                    "Realtime FunASR requires Fun-ASR-Nano or Fun-ASR-MLT-Nano"
                )
            try:
                from funasr.models.fsmn_vad_streaming.dynamic_vad import (  # noqa: F401
                    DynamicStreamingVAD,
                )
            except ImportError as exc:
                raise ImportError(
                    "Nano realtime requires FunASR with DynamicStreamingVAD support. "
                    f"Import failed: {type(exc).__name__}: {exc}"
                ) from exc
            kwargs.setdefault("vad_model", "fsmn-vad")
        logger.debug("Loading FunASR model with kwargs: %s", kwargs)
        self._model = AutoModel(model=self._model_path, device=self._device, **kwargs)
        if self._realtime_enabled:
            if (
                not callable(getattr(self._model, "inference", None))
                or getattr(self._model, "vad_model", None) is None
            ):
                raise RuntimeError("Nano realtime requires loaded ASR and FSMN VAD")
            self._realtime_ready = True

    def get_realtime_capabilities(self):
        if not self._realtime_ready:
            return {}
        from copy import deepcopy

        from .funasr_realtime import CAPABILITIES

        return deepcopy(CAPABILITIES)

    def create_realtime_session(self, config, runtime):
        if not self._realtime_ready:
            raise ValueError("Realtime input is not enabled for this model instance")
        from .funasr_realtime import NanoRealtimeSession

        return NanoRealtimeSession(self, config, runtime)

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        **kwargs,
    ):
        if not audio:
            raise InvalidAudioInputError("Invalid audio file: audio is empty.")
        if response_format not in ("json", "verbose_json"):
            raise InvalidModelRequestError(
                f"Unsupported response format: {response_format}"
            )
        if temperature != 0:
            raise InvalidModelRequestError("`temperature` is not supported for FunASR")
        if timestamp_granularities is not None:
            raise InvalidModelRequestError(
                "`timestamp_granularities` is not supported for FunASR"
            )

        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        if prompt is not None:
            logger.warning(
                "Prompt for funasr transcriptions will be ignored: %s", prompt
            )

        language = "auto" if language is None else language

        with tempfile.NamedTemporaryFile(buffering=0) as f:
            f.write(audio)

            kw = (
                self._model_spec.default_transcription_config.copy()  # type: ignore
                if getattr(self._model_spec, "default_transcription_config", None)
                else {}
            )
            kw.update(kwargs)
            if response_format == "verbose_json":
                kw.setdefault("return_raw_text", True)
            logger.debug("Calling FunASR model with kwargs: %s", kw)
            result = self._model.generate(  # type: ignore
                input=f.name, cache={}, language=language, **kw
            )
            if not isinstance(result, list):
                raise RuntimeError(f"FunASR returned invalid result: {result}")
            if not result:
                logger.info(
                    "FunASR detected no speech for model_uid=%s", self._model_uid
                )
                response = self._empty_transcription_response(response_format)
                if response_format == "json":
                    return response
                return self._with_audio_duration(response, audio)
            if not isinstance(result[0], dict):
                raise RuntimeError(f"Invalid result[0] from FunASR: {result[0]}")
            if "text" not in result[0]:
                raise RuntimeError(f"Missing 'text' field in result[0]: {result[0]}")
            text = rich_transcription_postprocess(result[0]["text"])

            if response_format == "json":
                return {"text": text}
            elif response_format == "verbose_json":
                verbose = result[0]
                verbose["text"] = text
                return self._with_audio_duration(
                    self.convert_to_openai_format(verbose), audio
                )
            raise AssertionError(
                f"Unexpected validated response format: {response_format}"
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
        raise InvalidModelRequestError("FunASR does not support translations API")
