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
import re
import shutil
import subprocess
from contextlib import nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypedDict,
    Union,
)

from ...core.exceptions import InvalidAudioInputError, InvalidModelRequestError
from ...device_utils import get_available_device, is_device_available
from ..utils import allow_trust_remote_code
from .vllm import join_transcripts

if TYPE_CHECKING:
    import numpy as np

    from .core import AudioModelFamilyV2


_DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)
_TIMESTAMP = r"\[([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\]"
_SEGMENT_START = re.compile(_TIMESTAMP + r"\s*\[(S[0-9]{1,15})\]")
_SEGMENT_END = re.compile(_TIMESTAMP + r"\s*\Z")


class _Segment(TypedDict):
    id: str
    type: Literal["transcript.text.segment"]
    start: float
    end: float
    speaker: str
    text: str


def _format_transcription(
    raw_text: str,
    response_format: str,
    duration: float,
) -> Dict[str, Any]:
    # Compact transcript grammar from OpenMOSS (Apache-2.0):
    # https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/blob/79c675f0670cc2f824bcbcdd98263704f40f1f7e/moss_transcribe_diarize/transcript_parser.py
    # The complete transcript is available here, so use segment boundaries to
    # preserve bracketed content inside a segment, including acoustic events.
    starts = list(_SEGMENT_START.finditer(raw_text))
    segments: List[_Segment] = []
    for index, match in enumerate(starts):
        next_start = starts[index + 1].start() if index + 1 < len(starts) else None
        body = raw_text[match.end() : next_start]
        end_match = _SEGMENT_END.search(body)
        if end_match is None:
            continue
        start = float(match[1])
        end = float(end_match[1])
        text = body[: end_match.start()].strip()
        if text and start <= end and math.isfinite(end):
            segments.append(
                {
                    "id": f"seg_{len(segments) + 1:03d}",
                    "type": "transcript.text.segment",
                    "start": start,
                    "end": end,
                    "speaker": match[2],
                    "text": text,
                }
            )

    text = join_transcripts(segment["text"] for segment in segments)
    if not starts:
        text = raw_text.strip()
    result: Dict[str, Any] = {"text": text}
    if response_format == "diarized_json":
        result.update(task="transcribe", duration=duration, segments=segments)
    return result


def _validate_transcription_request(
    audio: bytes,
    response_format: str,
    temperature: float,
    timestamp_granularities: Optional[List[str]],
    max_new_tokens: Optional[int],
    kwargs: Dict[str, Any],
) -> None:
    if response_format not in ("json", "diarized_json"):
        raise InvalidModelRequestError(
            "Supported MOSS-Transcribe-Diarize response formats are json and diarized_json."
        )
    if timestamp_granularities not in (None, ["segment"]):
        raise InvalidModelRequestError("Only segment timestamps are supported.")
    if not 0 <= temperature < float("inf"):
        raise InvalidModelRequestError("Temperature must be finite and non-negative.")
    if max_new_tokens is not None and (
        type(max_new_tokens) is not int or max_new_tokens <= 0
    ):
        raise InvalidModelRequestError("max_new_tokens must be a positive integer.")
    if kwargs:
        raise InvalidModelRequestError(
            f"Unsupported transcription option: {next(iter(kwargs))}"
        )
    if not audio:
        raise InvalidAudioInputError("Invalid audio file: audio is empty.")


def _decode_audio(audio: bytes, sampling_rate: int) -> "np.ndarray":
    import numpy as np

    # Containers with trailing metadata need to seek back to their audio packets.
    # FFmpeg manages the temporary cache and only reads from the upload pipe.
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "cache,pipe",
        "-read_ahead_limit",
        "-1",
        "-i",
        "cache:pipe:0",
        "-ac",
        "1",
        "-ar",
        str(sampling_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        pcm = subprocess.run(
            command, input=audio, capture_output=True, check=True
        ).stdout
        if not pcm:
            raise ValueError("FFmpeg returned no audio samples.")
        samples = np.frombuffer(pcm, dtype="<f4")
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise InvalidAudioInputError(
            "Invalid audio file: cannot decode audio."
        ) from exc
    if not np.isfinite(samples).all():
        raise InvalidAudioInputError("Invalid audio file: non-finite samples.")
    return samples


def _transcription_instruction(language: Optional[str], prompt: Optional[str]) -> str:
    instruction = _DEFAULT_PROMPT
    if language and language.lower() != "auto":
        instruction += f" 转写语言提示：{language}。"
    if prompt:
        instruction += f" {prompt.strip()}"
    return instruction


def _require_complete_transcription(finish_reason: Optional[str]) -> None:
    if finish_reason == "length":
        raise RuntimeError(
            "Transcription did not complete because the generation limit was "
            "reached. Increase max_new_tokens or the model context limit."
        )
    if finish_reason == "abort":
        raise RuntimeError(
            "Transcription did not complete because generation was aborted."
        )


class MossTranscribeDiarizeModel:
    def __init__(
        self,
        model_uid: str,
        model_path: str,
        model_spec: "AudioModelFamilyV2",
        device: Optional[str] = None,
        **kwargs,
    ):
        self._model_uid = model_uid
        self._model_path = model_path
        self.model_family = model_spec
        self._device = device

    @property
    def model_ability(self):
        return self.model_family.model_ability

    @staticmethod
    def check_model_trust(model_spec: "AudioModelFamilyV2") -> None:
        if not allow_trust_remote_code(model_spec):
            raise ValueError(
                "An explicit MOSS-Transcribe-Diarize model_path or a custom "
                "checkpoint requires XINFERENCE_TRUST_REMOTE_CODE=1 on the worker."
            )

    @staticmethod
    def check_transformers_version(
        installed_version: Optional[str] = None,
    ) -> Union[Literal[True], Tuple[Literal[False], str]]:
        from importlib.metadata import PackageNotFoundError, version

        from packaging.version import Version

        if installed_version is None:
            try:
                installed_version = version("transformers")
            except PackageNotFoundError:
                return False, "Library 'transformers' is not installed."
        if not Version("5.6.0") <= Version(installed_version) < Version("6.0.0"):
            return False, "MOSS-Transcribe-Diarize requires transformers>=5.6.0,<6.0.0."
        return True

    def load(self) -> None:
        self.check_model_trust(self.model_family)

        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, __version__

        runtime = self.check_transformers_version(__version__)
        if isinstance(runtime, tuple):
            raise ImportError(runtime[1])
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "MOSS-Transcribe-Diarize requires the ffmpeg executable."
            )
        device = torch.device(self._device or get_available_device())
        if not is_device_available(device.type):
            raise ValueError(f"Device {device} is not available.")

        self._model = (
            AutoModelForCausalLM.from_pretrained(
                self._model_path,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                attn_implementation="sdpa",
                local_files_only=True,
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )
        self._processor = AutoProcessor.from_pretrained(
            self._model_path, local_files_only=True, trust_remote_code=True
        )

    def _generate(
        self,
        audio: "np.ndarray",
        instruction: str,
        temperature: float,
        max_new_tokens: Optional[int],
    ) -> str:
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        device = self._model.device
        dtype = self._model.dtype
        audio_kwargs = {"device": str(device)} if device.type == "cuda" else {}
        autocast = (
            torch.autocast("cuda", dtype=dtype)
            if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        generation_options: Dict[str, Any] = {"do_sample": temperature > 0}
        if temperature > 0:
            generation_options["temperature"] = temperature
        if max_new_tokens is not None:
            generation_options["max_new_tokens"] = max_new_tokens

        with torch.inference_mode(), autocast:
            inputs = self._processor(
                text=text, audio=[audio], audio_kwargs=audio_kwargs, return_tensors="pt"
            ).to(device)
            output = self._model.generate(**inputs, **generation_options)
        prompt_length = inputs["input_ids"].shape[1]
        generated = output[0, prompt_length:]
        config = self._model.generation_config
        output_limit = generation_options.get("max_new_tokens", config.max_new_tokens)
        if output_limit is None:
            if config.max_length is not None:
                output_limit = config.max_length - prompt_length
            else:
                # With neither limit configured, Transformers interprets its
                # global max_length as a new-token budget, bounded by context.
                output_limit = config._get_default_generation_params()["max_length"]
                context_limit = getattr(
                    self._model.config, "max_position_embeddings", None
                )
                if context_limit is not None:
                    output_limit = min(output_limit, context_limit - prompt_length)
        if generated.numel() and generated.numel() >= output_limit:
            eos_ids = config.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]
            # EOS may land on the last permitted token and still complete the transcript.
            if generated[-1].item() not in (eos_ids or []):
                _require_complete_transcription("length")
        return self._processor.tokenizer.decode(generated, skip_special_tokens=True)

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: float = 0,
        timestamp_granularities: Optional[List[str]] = None,
        *,
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        _validate_transcription_request(
            audio,
            response_format,
            temperature,
            timestamp_granularities,
            max_new_tokens,
            kwargs,
        )
        instruction = _transcription_instruction(language, prompt)
        sampling_rate = self._processor.feature_extractor.sampling_rate
        samples = _decode_audio(audio, sampling_rate)
        raw_text = self._generate(samples, instruction, temperature, max_new_tokens)
        duration = len(samples) / sampling_rate
        return _format_transcription(raw_text, response_format, duration)
