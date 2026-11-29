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

from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .... import constants
from ...._model_catalog import load_model_catalog
from ....core import worker
from ...cache_manager import CacheManager
from .. import BUILTIN_AUDIO_MODELS, _install, engine
from ..core import create_audio_model_instance, match_audio
from ..moss_transcribe_diarize import _format_transcription

MODEL = "MOSS-Transcribe-Diarize"


@pytest.fixture(scope="module")
def registered_audio_models():
    _install()


@pytest.mark.parametrize(
    "model_engine, engine_class",
    [
        (None, engine.TransformersMossTranscribeDiarizeAudioModel),
        ("vllm", engine.VLLMMossTranscribeDiarizeAudioModel),
        ("sglang-omni", engine.SGLangOmniMossTranscribeDiarizeAudioModel),
    ],
)
@pytest.mark.parametrize(
    "hub, model_id, revision",
    [
        ("huggingface", "OpenMOSS-Team/MOSS-Transcribe-Diarize", "main"),
        ("modelscope", "openmoss/MOSS-Transcribe-Diarize", "master"),
    ],
)
def test_catalog_and_dispatch(
    registered_audio_models,
    monkeypatch,
    tmp_path,
    model_engine,
    engine_class,
    hub,
    model_id,
    revision,
):
    shared_spec = match_audio(MODEL, hub)
    assert match_audio(MODEL, hub, model_engine=model_engine) is shared_spec

    def cache(manager):
        spec = manager._model_family
        assert (spec.model_hub, spec.model_id, spec.model_revision) == (
            hub,
            model_id,
            revision,
        )
        assert spec is shared_spec
        cache_name = MODEL + ("-modelscope" if hub == "modelscope" else "")
        assert Path(manager.get_cache_dir()).name == cache_name
        return str(tmp_path)

    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine, "has_cuda_device", lambda: True)
    monkeypatch.setattr(engine_class, "check_lib", lambda **_: True)
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance(
        "moss",
        MODEL,
        download_hub=hub,
        model_engine=model_engine,
        enable_virtual_env=False,
    )

    assert isinstance(model, engine_class)
    assert model.model_family.model_engine == engine_class.engine_name
    assert model.model_family.engine == "transformers"
    assert "audio2text" in model.model_family.model_ability
    assert getattr(shared_spec, "model_engine", None) is None


def test_single_shared_spec(registered_audio_models):
    records = load_model_catalog(Path(__file__).parents[1] / "models" / f"{MODEL}.json")
    assert len(records) == 1

    specs = BUILTIN_AUDIO_MODELS[MODEL]
    assert len(specs) == 2
    assert {spec.model_hub for spec in specs} == {"huggingface", "modelscope"}
    assert all(spec.engine == "transformers" for spec in specs)
    assert all(spec.model_format == "pytorch" for spec in specs)


@pytest.mark.parametrize(
    "backend, requirements, cuda_index",
    [
        (
            "transformers",
            {"transformers>=5.6.0,<6.0.0", "#system_torch#", "#system_numpy#"},
            None,
        ),
        ("vLLM", {"transformers==5.19.0", "vllm==0.34.0"}, "cu130"),
        ("SGLang-Omni", {"sglang-omni==0.2.0"}, "cu128"),
    ],
)
def test_shared_spec_virtualenv_dependency_isolation(
    registered_audio_models, monkeypatch, tmp_path, backend, requirements, cuda_index
):
    spec = match_audio(MODEL, "huggingface")
    assert spec.virtualenv is not None
    monkeypatch.setattr(worker, "get_pip_config_args", lambda: {})
    monkeypatch.setattr(worker, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False)
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")
    real_version = metadata.version
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: "2.11.0" if name == "torch" else real_version(name),
    )
    manager = SimpleNamespace(env_path=tmp_path, install_packages=Mock())
    worker.WorkerActor._prepare_virtual_env(
        manager,
        spec.virtualenv,
        None,
        model_engine=backend,
        model_name=MODEL,
        model_format=spec.model_format,
    )

    manager.install_packages.assert_called_once()
    args, settings = manager.install_packages.call_args
    assert {
        package
        for package in args[0]
        if package.startswith(("torch", "#system_", "transformers", "vllm", "sglang"))
    } == requirements
    expected_index = (
        [f"https://download.pytorch.org/whl/{cuda_index}"] if cuda_index else None
    )
    assert settings["extra_index_url"] == expected_index
    assert spec.virtualenv.extra_index_url == ["https://download.pytorch.org/whl/cu130"]


@pytest.mark.parametrize("model_engine", ["vLLM", "SGLang-Omni"])
def test_cuda_engines_allow_cache_only_on_cpu(
    registered_audio_models, monkeypatch, tmp_path, model_engine
):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: False)

    def no_download(manager):
        pytest.fail("Non-CUDA launch reached the model download")

    monkeypatch.setattr(CacheManager, "cache", no_download)
    with pytest.raises(ValueError, match="requires Linux with NVIDIA CUDA"):
        create_audio_model_instance("moss", MODEL, model_engine=model_engine)

    monkeypatch.setattr(CacheManager, "cache", lambda manager: str(tmp_path))
    model = create_audio_model_instance(
        "moss", MODEL, model_engine=model_engine, _xinference_cache_only=True
    )
    assert model.model_family.model_engine == model_engine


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


def test_diarized_json_preserves_segment_order_timestamps_and_speakers():
    raw = "[0.00][S01]你好！[1.50][1.75][S02]早上好！[2.80][3.0][S01]请坐。[3.6]"

    assert _format_transcription(raw, "diarized_json", duration=4.0) == {
        "text": "你好！早上好！请坐。",
        "task": "transcribe",
        "duration": 4.0,
        "segments": [
            {
                "id": "seg_001",
                "type": "transcript.text.segment",
                "start": 0.0,
                "end": 1.5,
                "text": "你好！",
                "speaker": "S01",
            },
            {
                "id": "seg_002",
                "type": "transcript.text.segment",
                "start": 1.75,
                "end": 2.8,
                "text": "早上好！",
                "speaker": "S02",
            },
            {
                "id": "seg_003",
                "type": "transcript.text.segment",
                "start": 3.0,
                "end": 3.6,
                "text": "请坐。",
                "speaker": "S01",
            },
        ],
    }


def test_diarized_json_skips_invalid_segments():
    raw = (
        "[0.25][S01] [0.50]"
        "[1.75][S02]Reversed timestamps[1.50]"
        "[2.0][S02]Keep [laughter] here.[3.0]"
        "[3.25][S01]Missing end timestamp"
    )

    result = _format_transcription(raw, "diarized_json", duration=4.0)

    assert result["text"] == "Keep [laughter] here."
    assert result["segments"] == [
        {
            "id": "seg_001",
            "type": "transcript.text.segment",
            "start": 2.0,
            "end": 3.0,
            "text": "Keep [laughter] here.",
            "speaker": "S02",
        }
    ]
