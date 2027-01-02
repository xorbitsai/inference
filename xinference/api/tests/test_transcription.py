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

# CI: linux

import json

import pytest

from ...core.exceptions import InvalidModelRequestError
from ..transcription import transcription_response


def _convert(result, response_format):
    content = json.dumps(result).encode()
    return transcription_response(content, response_format).body.decode()


def test_subtitles_of_a_long_recording():
    result = {
        "text": "你好。 A --> B second line",
        "segments": [
            {"start": 0, "end": 59.9996, "text": "你好。"},
            {"start": 59.9996, "end": 61, "text": "  "},
            {"start": 3661.25, "end": 3662.5, "text": " A --> B\n\nsecond line"},
        ],
    }

    assert _convert(result, "srt") == (
        "1\n00:00:00,000 --> 00:01:00,000\n你好。\n\n"
        "2\n01:01:01,250 --> 01:01:02,500\nA -> B second line\n"
    )
    assert _convert(result, "vtt") == (
        "WEBVTT\n\n00:00:00.000 --> 00:01:00.000\n你好。\n\n"
        "01:01:01.250 --> 01:01:02.500\nA -> B second line\n"
    )


def test_silent_audio_gives_empty_output():
    result = {"text": "", "segments": []}

    assert _convert(result, "text") == ""
    assert _convert(result, "srt") == ""
    assert _convert(result, "vtt") == "WEBVTT\n"


@pytest.mark.parametrize(
    "segments",
    [
        # Qwen3-ASR returns no segments, FunASR an empty list without sentences.
        {},
        {"segments": None},
        {"segments": []},
        {"segments": [{"text": "hello"}]},
        {"segments": [{"start": 0.0, "end": None, "text": "hello"}]},
    ],
)
@pytest.mark.parametrize("response_format", ["srt", "vtt"])
def test_subtitles_without_timestamps_are_rejected(segments, response_format):
    with pytest.raises(InvalidModelRequestError, match="no segment timestamps"):
        _convert({"text": "hello", **segments}, response_format)


@pytest.mark.parametrize("response_format", ["json", "verbose_json", None])
def test_json_is_returned_unchanged(response_format):
    response = transcription_response(b'{"text": "hello"}', response_format)

    assert response.body == b'{"text": "hello"}'
    assert response.media_type == "application/json"
