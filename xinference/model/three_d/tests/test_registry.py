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

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xinference.core.cache_metadata import get_cached_model_engines
from xinference.core.supervisor import SupervisorActor
from xinference.core.utils import parse_model_version
from xinference.core.worker import WorkerActor
from xinference.model.cache_manager import CacheManager
from xinference.model.three_d import engine, hunyuan3d, hunyuan3d_engine
from xinference.model.three_d.core import (
    create_three_d_model_instance,
    match_three_d_model,
    prepare_three_d_model_launch,
    resolve_three_d_model_engine,
)
from xinference.model.three_d.engine import create_three_d_cache_manager
from xinference.model.three_d.hunyuan3d_engine import Hunyuan3DNativeEngine
from xinference.model.three_d.hunyuan3d_runtime import SHAPE_RUNTIME_ROOT_ENV
from xinference.model.utils import get_engine_params_by_name_with_virtual_env

MODEL_NAME = "hunyuan3d-2.1"
REQUIRED_FILES = {
    "hunyuan3d-dit-v2-1/config.yaml": 2078,
    "hunyuan3d-dit-v2-1/model.fp16.ckpt": 7_366_389_768,
}


@pytest.fixture
def linux_native_host(monkeypatch):
    monkeypatch.setattr(hunyuan3d_engine, "sys", SimpleNamespace(platform="linux"))


def test_shape_sources_and_cache_are_independent(tmp_path, monkeypatch):
    monkeypatch.delenv(SHAPE_RUNTIME_ROOT_ENV, raising=False)
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    hf = match_three_d_model(MODEL_NAME, "huggingface")
    ms = match_three_d_model(MODEL_NAME, "modelscope")
    assert (hf.model_id, hf.model_revision) == ("tencent/Hunyuan3D-2.1", "main")
    assert (ms.model_id, ms.model_revision) == (
        "Tencent-Hunyuan/Hunyuan3D-2.1",
        "master",
    )
    for family in (hf, ms):
        assert family.virtualenv is not None
        assert {"numpy==1.26.4", "pandas<3"}.issubset(family.virtualenv.packages)
        description = family.to_description()
        assert description["model_type"] == "3d"
        assert family.supports_mesh_texture is False
        assert "supports_mesh_texture" not in description
    assert ms.cache_name == f"{MODEL_NAME}--modelscope"
    assert ms.cache_name != hf.cache_name
    assert ms.cache_config == {"allow_patterns": list(REQUIRED_FILES)}
    assert hunyuan3d._MODEL_FILE_SIZES == REQUIRED_FILES
    fixture_sizes = dict.fromkeys(REQUIRED_FILES, 16)
    monkeypatch.setattr(hunyuan3d, "_MODEL_FILE_SIZES", fixture_sizes)
    manager = create_three_d_cache_manager(ms)
    root = Path(manager.get_cache_dir())
    assert root == tmp_path / "v2" / "hunyuan3d-2_1--modelscope"
    for name, size in fixture_sizes.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * size)
    checkpoint_name = "hunyuan3d-dit-v2-1/model.fp16.ckpt"
    checkpoint = root / checkpoint_name
    with checkpoint.open("r+b") as stream:
        stream.truncate(checkpoint.stat().st_size - 1)
    assert not manager.get_cache_status()
    with checkpoint.open("r+b") as stream:
        stream.truncate(fixture_sizes[checkpoint_name])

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


@pytest.mark.parametrize(
    ("hub", "revision"), [("huggingface", "main"), ("modelscope", "master")]
)
def test_pixal3d_native_registration(hub, revision, tmp_path):
    from xinference.model.three_d.pixal3d import Pixal3DModel

    family = match_three_d_model("Pixal3D", hub)
    assert (family.model_id, family.model_revision) == ("TencentARC/Pixal3D", revision)
    assert family.cache_name == f"Pixal3D--{hub}"
    assert family.virtualenv is not None
    packages = family.virtualenv.packages
    assert {"#system_torch#", "#system_torchvision#", "safetensors"}.issubset(packages)
    assert any(package.startswith("accelerate>=") for package in packages)
    assert all("#engine#" not in package for package in packages)
    description = family.to_description()
    assert description["model_type"] == "3d"
    assert description["model_ability"] == ["image_to_mesh"]
    assert description["supports_mesh_texture"] is True
    assert resolve_three_d_model_engine("Pixal3D", "NATIVE") == "native"

    model = create_three_d_model_instance(
        "pixal-test", "Pixal3D", download_hub=hub, model_path=str(tmp_path)
    )
    assert isinstance(model, Pixal3DModel)
    assert model.model_family.to_description() == description


def test_three_d_uses_default_cache_manager_for_another_matching_engine(monkeypatch):
    family = match_three_d_model(MODEL_NAME, "modelscope").copy(
        update={"model_family": "Other3D", "model_engine": "other"}
    )
    matching_engine = SimpleNamespace(match=lambda spec: spec is family)
    monkeypatch.setitem(engine.SUPPORTED_ENGINES, "other", [matching_engine])
    assert type(create_three_d_cache_manager(family)) is CacheManager


@pytest.mark.usefixtures("linux_native_host")
def test_native_engine_discovery_and_host_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    monkeypatch.setattr(Hunyuan3DNativeEngine, "check_lib", lambda: True)
    monkeypatch.setenv(SHAPE_RUNTIME_ROOT_ENV, str(tmp_path))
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


@pytest.mark.usefixtures("linux_native_host")
def test_native_host_checks_runtime_paths(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    monkeypatch.delenv(SHAPE_RUNTIME_ROOT_ENV, raising=False)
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
    monkeypatch.setenv("XINFERENCE_HUNYUAN3D_PAINT_RUNTIME_ROOT", "unused")
    assert Hunyuan3DNativeEngine.check_host() is True


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_native_host_rejects_non_linux(monkeypatch, platform):
    monkeypatch.setattr(hunyuan3d_engine, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    assert Hunyuan3DNativeEngine.check_host() == (
        False,
        "The native 3D engine requires Linux and an NVIDIA CUDA GPU",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("linux_native_host")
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
