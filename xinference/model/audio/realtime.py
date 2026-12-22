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


"""Shared input contract for realtime speech transcription."""

from typing import Any, Dict

from ...core.realtime.protocol import RealtimeError

PCM_FORMAT = {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if config["task"] != "audio.transcription":
        raise RealtimeError("unsupported_task", "Expected audio.transcription")
    audio_format = config["input"].get("audio")
    if (
        config["input"] != {"audio": PCM_FORMAT}
        or type(audio_format.get("sample_rate")) is not int
        or type(audio_format.get("channels")) is not int
    ):
        raise RealtimeError("unsupported_format", "Expected 16 kHz mono pcm_s16le")
    parameters = config.get("parameters", {})
    if set(parameters) - {"language", "hotwords"}:
        raise RealtimeError("invalid_config", "Unknown transcription parameter")
    language = parameters.get("language", "auto")
    hotwords = parameters.get("hotwords", [])
    if not isinstance(language, str) or not 1 <= len(language) <= 32:
        raise RealtimeError("invalid_config", "Invalid language")
    if (
        not isinstance(hotwords, list)
        or len(hotwords) > 100
        or any(
            not isinstance(word, str) or not 1 <= len(word) <= 128 for word in hotwords
        )
    ):
        raise RealtimeError("invalid_config", "Invalid hotwords")
    return {"language": language, "hotwords": list(hotwords)}
