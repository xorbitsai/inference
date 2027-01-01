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

from unittest.mock import Mock

import pytest

from .. import utils as model_utils
from ..audio import core as audio_core
from ..audio.speaker_embedding import ModelScopeSpeakerEmbeddingModel
from ..core import create_model_instance


@pytest.mark.parametrize(
    "model_name",
    [
        "speech_campplus_sv_zh-cn_16k-common",
        "speech_campplus_sv_zh_en_16k-common_advanced",
    ],
)
@pytest.mark.parametrize("download_hub", [None, "auto", "huggingface", "modelscope"])
def test_modelscope_only_audio_model_launch(monkeypatch, model_name, download_hub):
    monkeypatch.delenv("XINFERENCE_MODEL_SRC", raising=False)
    monkeypatch.setattr(model_utils, "auto_detect_download_hub", lambda: "huggingface")
    hubs = []

    def cache_manager(spec):
        hubs.append(spec.model_hub)
        return Mock(cache=Mock(return_value="/fake/audio-model"))

    monkeypatch.setattr(audio_core, "get_audio_cache_manager", cache_manager)

    model = create_model_instance(
        "uid",
        "audio",
        model_name,
        None,
        download_hub=download_hub,
        enable_virtual_env=False,
    )

    assert isinstance(model, ModelScopeSpeakerEmbeddingModel)
    assert hubs == ["modelscope"]


@pytest.mark.parametrize(
    "model_name,download_hub,expected_hub",
    [
        ("Confucius4-TTS", "huggingface", "huggingface"),
        ("Confucius4-TTS", "modelscope", "modelscope"),
        ("Audio8-TTS-Realistic-0.6b", "huggingface", "huggingface"),
        ("Audio8-TTS-Realistic-0.6b", "modelscope", "huggingface"),
    ],
)
def test_audio_download_hub_preserves_preferences(
    model_name, download_hub, expected_hub
):
    assert (
        audio_core.match_audio(model_name, download_hub=download_hub).model_hub
        == expected_hub
    )
