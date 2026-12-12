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

import base64
import copy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from ....core.exceptions import InvalidModelRequestError
from ....core.utils import merge_virtual_env_packages
from ....core.virtual_env_manager import get_engine_virtualenv_packages
from ...llm.media import media_workspace
from ...utils import (
    generate_model_file_names_with_quantization_parts,
    virtualenv_discovery_var,
)
from .. import generate_engine_config_by_model_name
from ..cache_manager import EmbeddingCacheManager
from ..core import create_embedding_model_instance
from ..embed_family import BUILTIN_EMBEDDING_MODELS, EMBEDDING_ENGINES, match_embedding
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..wemm_gguf import WeMMOmniGGUFEmbeddingModel
from ..wemm_omni import normalize_wemm_omni_inputs


@pytest.fixture
def supported_gguf_host(monkeypatch):
    monkeypatch.setattr("xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    monkeypatch.setattr(
        WeMMOmniGGUFEmbeddingModel, "check_host", classmethod(lambda cls: True)
    )


@pytest.mark.parametrize(
    "size,dimensions",
    [
        (size, dim)
        for size, dim in (
            ("0.9B", 1024),
            ("3B", 2048),
            ("5B", 2560),
            ("9B", 4096),
            ("35B-A3B", 2048),
        )
    ],
)
def test_official_checkpoint_registration(size, dimensions, supported_gguf_host):
    name = f"WeMM-Embedding-Omni-{size}"
    family = BUILTIN_EMBEDDING_MODELS[name][0]
    assert family.dimensions == dimensions
    assert family.max_tokens == 32768
    assert family.model_ability == ["embed_vision", "embed_video", "embed_audio"]
    for engine in ("sentence_transformers", "wemm_gguf"):
        packages = merge_virtual_env_packages(
            get_engine_virtualenv_packages(engine) + family.virtualenv.packages,
            None,
        )
        assert [package for package in packages if package.startswith("av==")] == [
            "av==16.0.1"
        ]
    engines = {}
    generate_engine_config_by_model_name(family, engines)
    assert {
        key: {(spec["model_format"], spec["quantization"]) for spec in specs}
        for key, specs in engines[name].items()
    } == {
        "sentence_transformers": {("pytorch", "none"), ("fp8", "fp8")},
        "wemm_gguf": {("ggufv2", "Q6_K"), ("ggufv2", "Q4_K_M"), ("ggufv2", "Q8_0")},
    }
    for model_format, quantization, suffix in (
        ("pytorch", "none", ""),
        ("fp8", "fp8", "-FP8"),
        ("ggufv2", "Q6_K", "-GGUF"),
    ):
        matched = match_embedding(name, model_format, quantization, "modelscope")
        spec = matched.model_specs[0]
        assert (spec.model_id, spec.model_hub, spec.model_revision) == (
            f"tencent/{name}{suffix}",
            "huggingface",
            "main",
        )


def test_gguf_cache_needs_selected_weights_and_all_companions(tmp_path, monkeypatch):
    name = "WeMM-Embedding-Omni-5B"
    family = match_embedding(name, "ggufv2", "q8_0")
    spec = family.model_specs[0]
    files, language, split = generate_model_file_names_with_quantization_parts(spec)
    assert not split
    assert language == "language-Q8_0.gguf"
    assert {"frontend.safetensors", "config.json", "h5_modeling_whisper.py"} <= set(
        files
    )
    assert "language-Q6_K.gguf" not in files

    monkeypatch.setattr(
        EmbeddingCacheManager,
        "get_cache_dir_for_spec",
        staticmethod(lambda *_: str(tmp_path)),
    )
    manager = EmbeddingCacheManager(family)
    for name in files[:-1]:
        (tmp_path / name).touch()
    assert not manager.get_cache_status()
    (tmp_path / files[-1]).touch()
    assert manager.get_cache_status()


def test_default_gguf_engine_and_quantization(supported_gguf_host, monkeypatch):
    name = "WeMM-Embedding-Omni-5B"
    engines = {}
    generate_engine_config_by_model_name(BUILTIN_EMBEDDING_MODELS[name][0], engines)
    monkeypatch.setitem(EMBEDDING_ENGINES, name, engines[name])

    model = create_embedding_model_instance(
        "wemm", name, None, "ggufv2", model_path="/tmp/wemm", enable_virtual_env=True
    )
    assert isinstance(model, WeMMOmniGGUFEmbeddingModel)
    assert model.model_family.model_specs[0].quantization == "Q6_K"


def test_virtualenv_rejects_wrong_engine_for_format():
    with pytest.raises(ValueError, match="cannot be run on engine"):
        create_embedding_model_instance(
            "wemm",
            "WeMM-Embedding-Omni-5B",
            "sentence_transformers",
            "ggufv2",
            model_path="/tmp/wemm",
            enable_virtual_env=True,
        )


@pytest.mark.parametrize(
    "model_format,quantization", [("pytorch", "none"), ("fp8", "fp8")]
)
@pytest.mark.parametrize("enable_virtual_env", [True, False])
@pytest.mark.parametrize("enclosing_context", [False, True], ids=["global", "scoped"])
def test_launch_virtualenv_override_controls_wemm_version_check(
    tmp_path,
    monkeypatch,
    model_format,
    quantization,
    enable_virtual_env,
    enclosing_context,
):
    name = "WeMM-Embedding-Omni-5B"
    global_virtualenv = not enable_virtual_env
    monkeypatch.setattr(
        "xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", global_virtualenv
    )
    monkeypatch.setattr(
        "xinference.model.embedding.sentence_transformers.adapters.wemm_omni.version",
        lambda package: {"transformers": "5.5.0", "sentence-transformers": "5.7.0"}[
            package
        ],
    )
    engines = {}
    generate_engine_config_by_model_name(BUILTIN_EMBEDDING_MODELS[name][0], engines)
    # With venv disabled at registration, launch must use the engine marker
    # even though this worker cannot run the model with its host Transformers.
    assert ("sentence_transformers" in engines[name]) is global_virtualenv
    monkeypatch.setitem(EMBEDDING_ENGINES, name, engines[name])
    cache = Mock(side_effect=AssertionError("incompatible host must not cache weights"))
    monkeypatch.setattr(EmbeddingCacheManager, "cache", cache)

    launch_args = dict(
        model_uid="wemm",
        model_name=name,
        model_engine=None,
        model_format=model_format,
        quantization=quantization,
        download_hub="huggingface",
        enable_virtual_env=enable_virtual_env,
    )
    outer_flag = global_virtualenv if enclosing_context else None
    token = virtualenv_discovery_var.set(outer_flag)
    try:
        if enable_virtual_env:
            model = create_embedding_model_instance(
                **launch_args, model_path=str(tmp_path)
            )
            assert isinstance(model, SentenceTransformerEmbeddingModel)
            assert model.model_family.model_specs[0].model_format == model_format
        else:
            with pytest.raises(
                ValueError, match=r"requires transformers==5\.11\.0, current: 5\.5\.0"
            ):
                create_embedding_model_instance(**launch_args)
        assert virtualenv_discovery_var.get() is outer_flag
        cache.assert_not_called()
    finally:
        virtualenv_discovery_var.reset(token)


@pytest.mark.parametrize("model_format", ["pytorch", "fp8"])
@pytest.mark.parametrize("target_version", ["5.11.0", "5.9.0"])
def test_recovery_checks_dependencies_in_selected_python(
    tmp_path, monkeypatch, model_format, target_version
):
    name = "WeMM-Embedding-Omni-5B"
    monkeypatch.setattr("xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", False)
    monkeypatch.setattr(
        "xinference.model.embedding.sentence_transformers.adapters.wemm_omni.version",
        lambda package: {"transformers": "5.5.0", "sentence-transformers": "5.7.0"}[
            package
        ],
    )
    engines = {}
    generate_engine_config_by_model_name(BUILTIN_EMBEDDING_MODELS[name][0], engines)
    assert "sentence_transformers" not in engines[name]
    monkeypatch.setitem(EMBEDDING_ENGINES, name, engines[name])

    target_site = tmp_path / "target_packages"
    for package, version in (
        ("transformers", target_version),
        ("sentence-transformers", "5.7.0"),
    ):
        distribution = target_site / f"{package.replace('-', '_')}-{version}.dist-info"
        distribution.mkdir(parents=True)
        (distribution / "METADATA").write_text(
            f"Name: {package}\nVersion: {version}\n", encoding="utf-8"
        )
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(EmbeddingCacheManager, "cache", cache)
    launch_args = dict(
        model_uid="wemm",
        model_name=name,
        model_engine=None,
        model_format=model_format,
        download_hub="huggingface",
        enable_virtual_env=False,
        _xinference_model_python_executable=sys.executable,
        _xinference_model_env={"PYTHONPATH": str(target_site)},
    )

    if target_version == "5.11.0":
        model = create_embedding_model_instance(**launch_args)
        assert isinstance(model, SentenceTransformerEmbeddingModel)
        assert model.model_family.model_specs[0].model_format == model_format
        assert "_xinference_model_python_executable" not in model._kwargs
        assert "_xinference_model_env" not in model._kwargs
        cache.assert_called_once_with()
    else:
        with pytest.raises(ValueError) as error:
            create_embedding_model_instance(**launch_args)
        assert "transformers==5.11.0" in str(error.value)
        assert target_version in str(error.value)
        cache.assert_not_called()


def _data(mime, value):
    return f"data:{mime};base64,{base64.b64encode(value).decode()}"


def test_ordered_multimodal_inputs_and_request_scoped_paths():
    image = _data("image/jpeg", b"image")
    audio = _data("audio/wav", b"audio")
    video = _data("video/mp4", b"video")
    samples = [
        "plain text",
        {"image": image},
        {
            "content": [
                {"type": "text", "text": "caption"},
                {"image_url": {"url": image}},
            ]
        },
        {"audio_url": {"url": audio}},
        {"video": [image, image]},
        {"video": video, "use_audio_in_video": True},
    ]
    original = copy.deepcopy(samples)
    with media_workspace() as workspace:
        parsed = normalize_wemm_omni_inputs(samples, workspace)
        assert [item["conversations"][0]["value"] for item in parsed] == [
            "plain text",
            "<image>",
            "caption<image>",
            "<audio>",
            "<video>",
            "<video_audio>",
        ]
        assert Path(parsed[2]["media"][0]["path"]).read_bytes() == b"image"
        assert Path(parsed[3]["media"][0]["path"]).read_bytes() == b"audio"
        assert [Path(x).read_bytes() for x in parsed[4]["media"][0]["frames"]] == [
            b"image",
            b"image",
        ]
        video_path = Path(parsed[5]["media"][0]["path"])
        assert video_path.read_bytes() == b"video"
        assert video_path.parent == Path(workspace)
    assert not video_path.exists()
    assert samples == original


def test_audio_in_video_rejects_frame_lists():
    with (
        media_workspace() as workspace,
        pytest.raises(
            InvalidModelRequestError, match="requires the original video file"
        ),
    ):
        normalize_wemm_omni_inputs(
            {"video": [_data("image/jpeg", b"image")], "use_audio_in_video": True},
            workspace,
        )


def test_multimodal_inputs_obey_local_media_policy(tmp_path, monkeypatch):
    sample = {"audio": str(tmp_path / "sound.wav")}
    monkeypatch.delenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", raising=False)
    with (
        media_workspace() as workspace,
        pytest.raises(
            InvalidModelRequestError, match="Local file media urls are rejected"
        ),
    ):
        normalize_wemm_omni_inputs(sample, workspace)
