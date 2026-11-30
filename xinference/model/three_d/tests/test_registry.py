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
from unittest.mock import AsyncMock

import pytest

from xinference.core.cache_metadata import get_cached_model_engines
from xinference.core.supervisor import SupervisorActor
from xinference.core.utils import parse_model_version
from xinference.core.worker import WorkerActor
from xinference.model.cache_manager import CacheManager
from xinference.model.three_d import engine
from xinference.model.three_d.core import (
    create_three_d_model_instance,
    match_three_d_model,
    prepare_three_d_model_launch,
    resolve_three_d_model_engine,
)
from xinference.model.three_d.engine import create_three_d_cache_manager
from xinference.model.three_d.hunyuan3d_engine import Hunyuan3DNativeEngine
from xinference.model.three_d.hunyuan3d_runtime import (
    PAINT_RUNTIME_ROOT_ENV,
    SHAPE_RUNTIME_ROOT_ENV,
)
from xinference.model.utils import get_engine_params_by_name_with_virtual_env

MODEL_NAME = "hunyuan3d-2.1"
REQUIRED_FILES = {
    "hunyuan3d-dit-v2-1/config.yaml": 2078,
    "hunyuan3d-dit-v2-1/model.fp16.ckpt": 7_366_389_768,
}


def _write_sparse_weights(root):
    for name, size in REQUIRED_FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            stream.truncate(size)


def test_shape_sources_and_cache_are_independent(tmp_path, monkeypatch):
    monkeypatch.delenv(SHAPE_RUNTIME_ROOT_ENV, raising=False)
    monkeypatch.delenv(PAINT_RUNTIME_ROOT_ENV, raising=False)
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    hf = match_three_d_model(MODEL_NAME, "huggingface")
    ms = match_three_d_model(MODEL_NAME, "modelscope")
    assert (hf.model_id, hf.model_revision) == ("tencent/Hunyuan3D-2.1", "main")
    assert (ms.model_id, ms.model_revision) == (
        "Tencent-Hunyuan/Hunyuan3D-2.1",
        "master",
    )
    assert (
        hf.to_description()["model_type"] == ms.to_description()["model_type"] == "3d"
    )
    assert hf.to_description()["supports_mesh_texture"] is True
    assert ms.to_description()["supports_mesh_texture"] is True
    assert ms.cache_name == f"{MODEL_NAME}--modelscope"
    assert ms.cache_name != hf.cache_name
    assert ms.cache_config == {"allow_patterns": list(REQUIRED_FILES)}
    manager = create_three_d_cache_manager(ms)
    root = Path(manager.get_cache_dir())
    assert root == tmp_path / "v2" / "hunyuan3d-2_1--modelscope"
    _write_sparse_weights(root)
    checkpoint_name = "hunyuan3d-dit-v2-1/model.fp16.ckpt"
    checkpoint = root / checkpoint_name
    with checkpoint.open("r+b") as stream:
        stream.truncate(checkpoint.stat().st_size - 1)
    assert not manager.get_cache_status()
    with checkpoint.open("r+b") as stream:
        stream.truncate(REQUIRED_FILES[checkpoint_name])

    def unexpected_download(*args, **kwargs):
        pytest.fail("A valid Shape cache must not download weights again")

    monkeypatch.setattr(
        "xinference.model.utils.retry_snapshot_download", unexpected_download
    )
    assert manager.cache() == str(root)
    assert ms.to_version_info()["cache_status"] is True
    assert not create_three_d_cache_manager(hf).get_cache_status()
    model = create_three_d_model_instance(
        "shape", MODEL_NAME, download_hub="modelscope", model_format="pytorch"
    )
    assert model._model_path == str(root)
    assert "supports_mesh_texture" not in model.model_family.to_description()


def test_shape_engine_requires_pytorch_format():
    family = match_three_d_model(MODEL_NAME, "modelscope")
    other_format = family.copy(update={"model_format": "safetensors"})
    assert not Hunyuan3DNativeEngine.match(other_format)
    assert type(create_three_d_cache_manager(other_format)) is CacheManager
    with pytest.raises(ValueError, match="uses format pytorch.*safetensors"):
        create_three_d_model_instance(
            "shape", MODEL_NAME, download_hub="modelscope", model_format="safetensors"
        )


def test_three_d_uses_default_cache_manager_for_another_matching_engine(monkeypatch):
    family = match_three_d_model(MODEL_NAME, "modelscope").copy(
        update={"model_family": "Other3D", "model_engine": "other"}
    )
    matching_engine = SimpleNamespace(match=lambda spec: spec is family)
    monkeypatch.setitem(engine.SUPPORTED_ENGINES, "other", [matching_engine])
    assert type(create_three_d_cache_manager(family)) is CacheManager


def test_native_engine_discovery_and_host_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    monkeypatch.setattr(Hunyuan3DNativeEngine, "check_lib", lambda: True)
    monkeypatch.setenv(SHAPE_RUNTIME_ROOT_ENV, str(tmp_path))
    monkeypatch.delenv(PAINT_RUNTIME_ROOT_ENV, raising=False)
    package = tmp_path / "hy3dshape"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "pipelines.py").touch()
    assert resolve_three_d_model_engine(MODEL_NAME, "NATIVE") == "native"
    with pytest.raises(ValueError, match="cannot run on engine"):
        resolve_three_d_model_engine(MODEL_NAME, "diffusers")
    engines = get_engine_params_by_name_with_virtual_env("3d", MODEL_NAME)
    version = f"{MODEL_NAME}--modelscope"
    assert get_cached_model_engines(MODEL_NAME, "3d", version, engines) == ["native"]
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: False)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        prepare_three_d_model_launch(
            MODEL_NAME,
            "native",
            "modelscope",
            n_worker=1,
            n_gpu="auto",
            gpu_idx=None,
            device=None,
            request_limits=None,
        )


def test_native_host_checks_runtime_paths(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    monkeypatch.delenv(SHAPE_RUNTIME_ROOT_ENV, raising=False)
    monkeypatch.delenv(PAINT_RUNTIME_ROOT_ENV, raising=False)
    assert SHAPE_RUNTIME_ROOT_ENV in Hunyuan3DNativeEngine.check_host()[1]
    engines = get_engine_params_by_name_with_virtual_env("3d", MODEL_NAME)
    assert SHAPE_RUNTIME_ROOT_ENV in engines["native"]
    version = f"{MODEL_NAME}--modelscope"
    assert get_cached_model_engines(MODEL_NAME, "3d", version, engines) == []
    monkeypatch.setenv(SHAPE_RUNTIME_ROOT_ENV, "relative")
    assert "absolute path" in Hunyuan3DNativeEngine.check_host()[1]
    monkeypatch.setenv(SHAPE_RUNTIME_ROOT_ENV, str(tmp_path))
    assert "pipelines.py" in Hunyuan3DNativeEngine.check_host()[1]

    package = tmp_path / "hy3dshape"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "pipelines.py").touch()
    assert Hunyuan3DNativeEngine.check_host() is True
    monkeypatch.setenv(PAINT_RUNTIME_ROOT_ENV, str(tmp_path))
    assert "textureGenPipeline.py" in Hunyuan3DNativeEngine.check_host()[1]


@pytest.mark.asyncio
async def test_worker_rejects_request_environment_as_runtime_source(monkeypatch):
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    monkeypatch.delenv(SHAPE_RUNTIME_ROOT_ENV, raising=False)
    with pytest.raises(ValueError, match=SHAPE_RUNTIME_ROOT_ENV):
        await WorkerActor.launch_builtin_model(
            SimpleNamespace(),
            model_uid="mesh-uid",
            model_name=MODEL_NAME,
            model_size_in_billions=None,
            model_format="pytorch",
            quantization=None,
            model_engine="native",
            model_type="3d",
            download_hub="modelscope",
            envs={SHAPE_RUNTIME_ROOT_ENV: "/request-supplied-runtime"},
        )


@pytest.mark.asyncio
async def test_launch_by_three_d_version_uses_selected_hub():
    supervisor = SimpleNamespace(launch_builtin_model=AsyncMock())
    version = f"{MODEL_NAME}--modelscope"
    assert parse_model_version(version, "3d") == (MODEL_NAME, "modelscope")
    await SupervisorActor.launch_model_by_version(
        supervisor, "mesh-uid", "3d", "native", version
    )
    assert (
        supervisor.launch_builtin_model.call_args.kwargs["download_hub"] == "modelscope"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options", [{"device": "cpu"}, {"n_gpu": 2}, {"request_limits": 2}]
)
async def test_three_d_worker_rejects_unsupported_execution_before_download(options):
    with pytest.raises(ValueError, match="3D models"):
        await WorkerActor.launch_builtin_model(
            SimpleNamespace(),
            model_uid="mesh-uid",
            model_name=MODEL_NAME,
            model_size_in_billions=None,
            model_format="pytorch",
            quantization=None,
            model_engine="native",
            model_type="3d",
            **options,
        )
