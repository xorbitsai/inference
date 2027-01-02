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

"""Plain text and subtitle output for the transcription and translation APIs."""

import json
import math
from typing import Any, List, Optional, Union

from fastapi import Response

from ..core.exceptions import InvalidModelRequestError

# Models only return JSON. The other OpenAI formats are built from it.
_MODEL_FORMATS = {"text": "json", "srt": "verbose_json", "vtt": "verbose_json"}


def model_response_format(
    response_format: Optional[str], timestamp_granularities: Optional[List[str]]
) -> Optional[str]:
    """Return the format to request from the model for ``response_format``."""
    if response_format in ("srt", "vtt") and timestamp_granularities not in (
        None,
        ["segment"],
    ):
        raise InvalidModelRequestError(
            f"{response_format} only supports segment timestamps"
        )
    return _MODEL_FORMATS.get(response_format or "", response_format)


def transcription_response(
    content: Union[str, bytes], response_format: Optional[str]
) -> Response:
    """Convert the JSON of the model to ``response_format``."""
    if response_format not in _MODEL_FORMATS:
        return Response(content=content, media_type="application/json")
    result = json.loads(content)
    if response_format == "text":
        text = result["text"].strip()
    else:
        text = _format_subtitles(result, response_format)
    return Response(content=text, media_type="text/plain")


def _format_subtitles(result: dict, response_format: str) -> str:
    segments = result.get("segments") or []
    if result["text"].strip() and not (
        segments and all(_has_timestamps(segment) for segment in segments)
    ):
        raise InvalidModelRequestError(
            f"The model returned no segment timestamps, which {response_format} needs"
        )
    separator = "," if response_format == "srt" else "."
    cues: List[str] = []
    for segment in segments:
        # A blank line would end the cue, and an arrow marks its times.
        text = " ".join(segment["text"].split()).replace("-->", "->")
        if not text:
            continue
        start = _format_timestamp(segment["start"], separator)
        end = _format_timestamp(segment["end"], separator)
        cue = f"{start} --> {end}\n{text}\n"
        cues.append(f"{len(cues) + 1}\n{cue}" if response_format == "srt" else cue)
    if response_format == "vtt":
        cues.insert(0, "WEBVTT\n")
    return "\n".join(cues)


def _has_timestamps(segment: Any) -> bool:
    return all(
        isinstance(segment.get(key), (int, float)) and math.isfinite(segment[key])
        for key in ("start", "end")
    )


def _format_timestamp(seconds: float, separator: str) -> str:
    milliseconds = max(0, round(seconds * 1000))
    seconds, milliseconds = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"
