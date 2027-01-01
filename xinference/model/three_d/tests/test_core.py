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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xinference.core.supervisor import SupervisorActor
from xinference.core.utils import parse_model_version
from xinference.model import three_d
from xinference.model.cache_manager import CacheManager
from xinference.model.three_d import core, engine

MODEL_NAME = "example-3d"


class ExampleEngine:
    @classmethod
    def match(cls, family):
        return family.model_family == MODEL_NAME

    @classmethod
    def check_host(cls):
        return True

    @classmethod
    def model_class(cls):
        def model(model_uid, model_path, family):
            return SimpleNamespace(uid=model_uid, path=model_path, family=family)

        return model


@pytest.fixture
def registry(tmp_path, monkeypatch):
    families = {}
    engines = {}
    monkeypatch.setattr(three_d, "BUILTIN_THREE_D_MODELS", families)
    monkeypatch.setattr(core, "BUILTIN_THREE_D_MODELS", families)
    monkeypatch.setattr(three_d, "THREE_D_ENGINES", engines)
    monkeypatch.setattr(engine, "THREE_D_ENGINES", engines)
    monkeypatch.setattr(engine, "SUPPORTED_ENGINES", {"example": [ExampleEngine]})
    monkeypatch.setattr("xinference.constants.XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    bundled = tmp_path / "package" / "models"
    monkeypatch.setattr(three_d, "_BUNDLED_MODELS", bundled)
    return families, bundled


def _record():
    return {
        "version": 1,
        "model_name": MODEL_NAME,
        "model_family": MODEL_NAME,
        "model_engine": "example",
        "model_format": "safetensors",
        "model_ability": ["image_to_mesh"],
        "model_src": {
            "huggingface": {"model_id": "example/Example3D", "model_revision": "main"},
            "modelscope": {"model_id": "Example/Example3D", "model_revision": "master"},
        },
    }


@pytest.mark.parametrize("directory_exists", [True, False])
def test_empty_bundled_catalog_leaves_no_registrations(registry, directory_exists):
    families, bundled = registry
    if directory_exists:
        bundled.mkdir(parents=True)
    three_d.register_builtin_model()
    assert families == three_d.get_three_d_model_descriptions() == {}
    with pytest.raises(ValueError, match="has no available engine"):
        core.resolve_three_d_model_engine(MODEL_NAME)
    with pytest.raises(ValueError, match="Cannot read model catalog"):
        three_d.load_model_family_from_json(str(bundled.parent / "missing.json"), {})


@pytest.mark.parametrize("source", ["bundled", "downloaded"])
def test_registered_engine_routes_to_factory(registry, tmp_path, source):
    families, bundled = registry
    path = (
        bundled / f"{MODEL_NAME}.json"
        if source == "bundled"
        else tmp_path / "v2" / "builtin" / "3d" / "3d_models.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([_record()]), encoding="utf-8")
    three_d.register_builtin_model()
    assert set(families) == {MODEL_NAME}
    family = core.match_three_d_model(MODEL_NAME, "modelscope")
    assert family.to_description()["model_type"] == "3d"
    assert "supports_mesh_texture" not in family.to_description()
    assert getattr(family, "is_builtin", False) is (source == "bundled")

    cache = engine.create_three_d_cache_manager(family)
    assert type(cache) is CacheManager
    cache_path = Path(cache.get_cache_dir())
    cache_path.mkdir(parents=True)
    assert family.to_version_info()["cache_status"] is True
    model = core.create_three_d_model_instance(
        "example-uid",
        MODEL_NAME,
        download_hub="modelscope",
        model_engine="EXAMPLE",
        model_format="safetensors",
    )
    assert (model.uid, model.path, model.family.model_hub) == (
        "example-uid",
        str(cache_path),
        "modelscope",
    )
    assert core.prepare_three_d_model_launch(
        MODEL_NAME,
        "EXAMPLE",
        "modelscope",
        n_worker=2,
        n_gpu=None,
        gpu_idx=None,
        device="cpu",
        request_limits=3,
    ) == ("example", 3)


@pytest.mark.asyncio
async def test_launch_by_version_uses_hub():
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock())
    version = f"{MODEL_NAME}--modelscope"
    assert parse_model_version(version, "3d") == (MODEL_NAME, "modelscope")
    await SupervisorActor.launch_model_by_version(
        supervisor, "example-uid", "3d", "example", version
    )
    assert (
        supervisor.launch_builtin_model.call_args.kwargs["download_hub"] == "modelscope"
    )


@pytest.mark.parametrize(
    "requested_format", ["SAFETENSORS", "SafeTensors", "safetensors"]
)
def test_create_three_d_model_instance_matches_format_case_insensitively(
    registry, tmp_path, requested_format
):
    _, bundled = registry
    path = bundled / f"{MODEL_NAME}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([_record()]), encoding="utf-8")
    three_d.register_builtin_model()

    model = core.create_three_d_model_instance(
        "example-uid",
        MODEL_NAME,
        download_hub="modelscope",
        model_path=str(tmp_path),
        model_engine="example",
        model_format=requested_format,
    )
    assert model.uid == "example-uid"
    assert model.path == str(tmp_path)
    assert model.family.model_format == "safetensors"


def test_create_three_d_model_instance_rejects_unsupported_format(registry, tmp_path):
    _, bundled = registry
    path = bundled / f"{MODEL_NAME}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([_record()]), encoding="utf-8")
    three_d.register_builtin_model()

    with pytest.raises(ValueError, match="requested format gguf is unsupported"):
        core.create_three_d_model_instance(
            "example-uid",
            MODEL_NAME,
            download_hub="modelscope",
            model_path=str(tmp_path),
            model_engine="example",
            model_format="gguf",
        )
