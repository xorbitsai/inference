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

import pytest

from .... import constants
from ...cache_manager import CacheManager
from .. import _install
from ..core import create_audio_model_instance, match_audio
from ..engine import TransformersMossTranscribeDiarizeAudioModel
from ..moss_transcribe_diarize import _format_transcription

MODEL = "MOSS-Transcribe-Diarize"


@pytest.fixture(scope="module")
def registered_audio_models():
    _install()


@pytest.mark.parametrize(
    "hub, model_id, revision",
    [
        ("huggingface", "OpenMOSS-Team/MOSS-Transcribe-Diarize", "main"),
        ("modelscope", "openmoss/MOSS-Transcribe-Diarize", "master"),
    ],
)
def test_catalog_and_dispatch(
    registered_audio_models, monkeypatch, tmp_path, hub, model_id, revision
):
    def cache(manager):
        spec = manager._model_family
        assert (spec.model_hub, spec.model_id, spec.model_revision) == (
            hub,
            model_id,
            revision,
        )
        assert manager.get_cache_dir().endswith("-modelscope") == (hub == "modelscope")
        return str(tmp_path)

    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance(
        "moss", MODEL, download_hub=hub, enable_virtual_env=False
    )

    assert isinstance(model, TransformersMossTranscribeDiarizeAudioModel)
    assert model.model_family.model_engine == "transformers"
    assert "audio2text" in model.model_family.model_ability


def test_explicit_model_path_requires_operator_trust(
    registered_audio_models, monkeypatch, tmp_path
):
    monkeypatch.setattr(constants, "XINFERENCE_TRUST_REMOTE_CODE", False)

    with pytest.raises(ValueError, match="XINFERENCE_TRUST_REMOTE_CODE=1"):
        create_audio_model_instance(
            "moss",
            MODEL,
            download_hub="huggingface",
            model_path=str(tmp_path),
            enable_virtual_env=False,
        )

    assert match_audio(MODEL, "huggingface", model_engine="transformers").is_builtin


def test_json_returns_plain_transcription():
    raw = "[0.00][S01] Good morning. [1.50][1.75][S02]Hello.[2.80]"

    assert _format_transcription(raw, "json", duration=3.0) == {
        "text": "Good morning. Hello."
    }


def test_verbose_json_preserves_segment_order_timestamps_and_speakers():
    raw = "[0.00][S01]你好！[1.50][1.75][S02]早上好！[2.80][3.0][S01]请坐。[3.6]"

    assert _format_transcription(raw, "verbose_json", duration=4.0, language="zh") == {
        "text": "你好！早上好！请坐。",
        "task": "transcribe",
        "language": "zh",
        "duration": 4.0,
        "segments": [
            {"start": 0.0, "end": 1.5, "text": "你好！", "speaker": "S01"},
            {"start": 1.75, "end": 2.8, "text": "早上好！", "speaker": "S02"},
            {"start": 3.0, "end": 3.6, "text": "请坐。", "speaker": "S01"},
        ],
    }


def test_verbose_json_skips_invalid_segments():
    raw = (
        "[0.25][S01] [0.50]"
        "[1.75][S02]Reversed timestamps[1.50]"
        "[2.0][S02]Keep [laughter] here.[3.0]"
        "[3.25][S01]Missing end timestamp"
    )

    result = _format_transcription(raw, "verbose_json", duration=4.0)

    assert result["text"] == "Keep [laughter] here."
    assert result["segments"] == [
        {"start": 2.0, "end": 3.0, "text": "Keep [laughter] here.", "speaker": "S02"}
    ]
