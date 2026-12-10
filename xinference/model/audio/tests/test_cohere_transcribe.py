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

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from .... import utils as xinference_utils
from ...cache_manager import CacheManager
from .. import _install, cohere_transcribe, core
from ..cohere_transcribe import TransformersCohereTranscribeModel
from ..core import (
    create_audio_model_instance,
    get_audio_model_descriptions,
    match_audio,
)
from ..engine_family import AUDIO_ENGINES

COHERE_MODELS = ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano")


@pytest.fixture(scope="module", autouse=True)
def install_audio_models():
    _install(restore_custom=False)


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_registration_and_weight_variants(model_name):
    assert list(AUDIO_ENGINES[model_name]) == ["transformers"]
    cache_paths = set()
    for hub, revision in (("huggingface", "main"), ("modelscope", "master")):
        spec = match_audio(model_name, hub, model_engine="transformers")
        assert spec.model_name == model_name
        assert spec.model_ability == ["audio2text"]
        assert spec.engine == "transformers"
        assert spec.model_hub == hub
        assert spec.model_id == f"CohereLabs/{model_name}"
        assert spec.model_revision == revision
        cache_path = CacheManager.get_cache_dir_for_family(spec)
        assert Path(cache_path).name == model_name.replace(".", "_")
        assert spec.virtualenv is not None
        assert spec.virtualenv.packages == [
            'transformers>=5.27.0,<6 ; #engine# == "transformers"',
            '#system_torch# ; #engine# == "transformers"',
            '#system_torchaudio# ; #engine# == "transformers"',
            '#system_numpy# ; #engine# == "transformers"',
        ]
        cache_paths.add(cache_path)
    assert len(cache_paths) == 1
    (version,) = get_audio_model_descriptions()[model_name]
    assert version["model_file_location"] in cache_paths


def test_default_launch_uses_transformers_weights(monkeypatch):
    monkeypatch.setattr(
        xinference_utils, "sys", SimpleNamespace(version_info=(3, 11, 0))
    )
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)
    model = create_audio_model_instance(
        "uid", "cohere-transcribe-2.0", download_hub="modelscope"
    )
    assert isinstance(model, TransformersCohereTranscribeModel)
    assert model.model_family.model_id == "CohereLabs/cohere-transcribe-2.0"
    cache.assert_called_once()


@pytest.mark.parametrize("model_name", COHERE_MODELS)
@pytest.mark.parametrize("python_executable", [None, "/model-env/bin/python"])
def test_requires_python_311_before_caching(monkeypatch, model_name, python_executable):
    worker_version = (3, 10, 20) if python_executable is None else (3, 12, 0)
    monkeypatch.setattr(
        xinference_utils, "sys", SimpleNamespace(version_info=worker_version)
    )
    probe = Mock(return_value=SimpleNamespace(stdout="3 10"))
    monkeypatch.setattr(xinference_utils.subprocess, "run", probe)
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)

    with pytest.raises(ValueError, match=r"Cohere Transcribe 2 requires Python 3\.11"):
        create_audio_model_instance(
            "uid",
            model_name,
            enable_virtual_env=python_executable is None,
            _xinference_model_python_executable=python_executable,
        )

    cache.assert_not_called()
    if python_executable is None:
        probe.assert_not_called()
    else:
        assert probe.call_args.args[0][0] == python_executable


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_accepts_selected_python_311_on_older_worker(monkeypatch, model_name):
    target = "/model-env/bin/python"
    monkeypatch.setattr(
        xinference_utils, "sys", SimpleNamespace(version_info=(3, 10, 20))
    )
    probe = Mock(return_value=SimpleNamespace(stdout="3 11"))
    monkeypatch.setattr(xinference_utils.subprocess, "run", probe)
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance(
        "uid",
        model_name,
        enable_virtual_env=False,
        _xinference_model_python_executable=target,
    )

    assert isinstance(model, TransformersCohereTranscribeModel)
    assert probe.call_args.args[0][0] == target
    cache.assert_called_once()


@pytest.mark.parametrize("model_name", COHERE_MODELS)
def test_cache_only_skips_python_preflight(monkeypatch, model_name):
    probe = Mock(return_value=(3, 10))
    monkeypatch.setattr(core, "get_model_python_version", probe)
    cache = Mock(return_value="/path/to/weights")
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance("uid", model_name, _xinference_cache_only=True)

    assert isinstance(model, TransformersCohereTranscribeModel)
    probe.assert_not_called()
    cache.assert_called_once()


@pytest.mark.parametrize("word_timestamps", [False, True])
def test_transformers_uses_chunk_index_and_optional_alignment(
    monkeypatch, word_timestamps
):
    model = TransformersCohereTranscribeModel("uid", "/weights", Mock())
    samples = [0.0] * 400
    monkeypatch.setattr(cohere_transcribe, "decode_audio", Mock(return_value=samples))

    chunks = [(0, 0), (0, 1)]
    inputs = MagicMock()
    inputs.__getitem__.side_effect = {
        "audio_chunk_index": chunks,
        "attention_mask": "mask",
    }.__getitem__
    inputs.to.return_value = inputs
    model._processor = Mock()
    model._processor.feature_extractor.sampling_rate = 10
    model._processor.apply_transcription_request.return_value = inputs
    model._processor.decode.side_effect = [["First second"]] + (
        [["First", "second"]] if word_timestamps else []
    )
    model._processor.align_word_timestamps.return_value = [
        {
            "chunks": [
                {"text": "First", "timestamp": (0.1, 0.6)},
                {"text": "second", "timestamp": (37.9, 40.02)},
            ]
        }
    ]
    model._model = Mock()
    sequences = object()
    model._model.generate.return_value = (
        SimpleNamespace(sequences=sequences, alignment_logits="logits")
        if word_timestamps
        else sequences
    )

    result = model.transcriptions(
        b"audio",
        response_format="verbose_json" if word_timestamps else "json",
        timestamp_granularities=["word"] if word_timestamps else None,
    )

    model._processor.apply_transcription_request.assert_called_once_with(
        samples, language=None
    )
    assert (
        model._model.generate.call_args.kwargs["return_alignment_logits"]
        is word_timestamps
    )
    model._processor.decode.assert_any_call(
        sequences, skip_special_tokens=True, audio_chunk_index=chunks
    )
    assert result["text"] == "First second"
    if word_timestamps:
        model._processor.align_word_timestamps.assert_called_once_with(
            ["First", "second"],
            "logits",
            "mask",
            language=None,
            audio_chunk_index=chunks,
        )
        assert result["duration"] == 40
        assert result["words"] == [
            {"word": "First", "start": 0.1, "end": 0.6},
            {"word": "second", "start": 37.9, "end": 40.0},
        ]
    else:
        assert result == {"text": "First second"}
        model._processor.align_word_timestamps.assert_not_called()
