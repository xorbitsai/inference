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

import asyncio
import hashlib
import inspect
import pickle
import struct
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from PIL import Image

from xinference.core.exceptions import InvalidModelRequestError, RequestIdConflictError
from xinference.model.three_d import hunyuan3d
from xinference.model.three_d.core import ThreeDModelFamilyV1
from xinference.model.three_d.hunyuan3d import Hunyuan3DShapeModel
from xinference.model.three_d.hunyuan3d_runtime import (
    PAINT_RUNTIME_ROOT_ENV,
    SHAPE_RUNTIME_ROOT_ENV,
)

_SUBFOLDER = "hunyuan3d-dit-v2-1"


class FakeGenerator:
    def __init__(self, device):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def _reference(image_format="PNG", color=(32, 96, 160, 255), size=(8, 8)):
    output = BytesIO()
    mode = "RGB" if len(color) == 3 else "RGBA"
    Image.new(mode, size, color).save(output, format=image_format)
    return output.getvalue()


@pytest.fixture
def shape_runtime(tmp_path, monkeypatch, request):
    weight_path = tmp_path / "weights"
    runtime_root = tmp_path / "runtime"
    package = runtime_root / "hy3dshape"
    if getattr(request, "param", "flat") == "nested":
        package /= "hy3dshape"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    entrypoint = package / "pipelines.py"
    entrypoint.touch()
    monkeypatch.setenv(SHAPE_RUNTIME_ROOT_ENV, str(runtime_root))
    paint_package = runtime_root / "hy3dpaint"
    paint_package.mkdir()
    (paint_package / "__init__.py").touch()
    (paint_package / "textureGenPipeline.py").touch()
    monkeypatch.setenv(PAINT_RUNTIME_ROOT_ENV, str(runtime_root))
    monkeypatch.delitem(sys.modules, "hy3dshape", raising=False)
    monkeypatch.delitem(sys.modules, "hy3dshape.pipelines", raising=False)
    files = {
        "_CONFIG_SHA256": ("config.yaml", b"trusted config"),
        "_CHECKPOINT_SHA256": ("model.fp16.ckpt", b"trusted checkpoint"),
    }
    (weight_path / _SUBFOLDER).mkdir(parents=True)
    for name, (file_name, data) in files.items():
        (weight_path / _SUBFOLDER / file_name).write_bytes(data)
        monkeypatch.setattr(hunyuan3d, name, hashlib.sha256(data).hexdigest())
    spec = ThreeDModelFamilyV1(
        version=1,
        model_name="hunyuan3d-2.1",
        model_family="Hunyuan3D-2.1",
        model_id="tencent/Hunyuan3D-2.1",
        model_ability=["image_to_mesh"],
        supports_mesh_texture=True,
        default_generate_config={"num_inference_steps": 50},
    )
    model = Hunyuan3DShapeModel("shape", str(weight_path), spec)

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        synchronize=Mock(),
        empty_cache=Mock(),
    )
    torch = SimpleNamespace(
        __version__="2.11.0+cu130",
        Generator=FakeGenerator,
        cuda=cuda,
        device=lambda value: value,
        float16="fp16",
        version=SimpleNamespace(cuda="13.0"),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    payload = b"mesh" * 150_001
    glb = struct.pack("<4sII", b"glTF", 2, 12 + len(payload)) + payload
    mesh = SimpleNamespace(
        vertices=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        faces=np.asarray([[0, 1, 2]]),
        export=Mock(return_value=glb),
    )
    pipeline = Mock(return_value=[mesh])
    pipeline_class = SimpleNamespace(from_single_file=Mock(return_value=pipeline))
    module = SimpleNamespace(
        __file__=str(entrypoint),
        Hunyuan3DDiTFlowMatchingPipeline=pipeline_class,
    )

    def import_shape(name):
        assert name == "hy3dshape.pipelines"
        assert sys.path[0] == str(package.parent)
        return module

    monkeypatch.setattr(hunyuan3d, "import_module", Mock(side_effect=import_shape))
    return SimpleNamespace(
        model=model,
        spec=spec,
        pipeline=pipeline,
        pipeline_class=pipeline_class,
        mesh=mesh,
        glb=glb,
        torch=torch,
        weight_path=weight_path,
        entrypoint=entrypoint,
        module=module,
    )


@pytest.mark.parametrize("shape_runtime", ["flat", "nested"], indirect=True)
def test_load_model_is_picklable_before_actor_start_and_loads_local_files(
    shape_runtime,
    monkeypatch,
):
    runtime = shape_runtime
    previous_path = list(sys.path)
    monkeypatch.setenv(SHAPE_RUNTIME_ROOT_ENV, "/untrusted-shape")
    monkeypatch.setenv(PAINT_RUNTIME_ROOT_ENV, "/untrusted-paint")
    model = pickle.loads(pickle.dumps(runtime.model))
    assert model.model_spec == runtime.spec
    assert runtime.model.model_ability == ["image_to_mesh"]
    assert runtime.model.model_family is runtime.spec
    loading = Mock()
    loading.attach_mock(runtime.pipeline_class.from_single_file, "from_single_file")
    loading.attach_mock(runtime.pipeline.to, "to")
    model.load()

    weights = runtime.weight_path / _SUBFOLDER
    assert loading.mock_calls == [
        call.from_single_file(
            str(weights / "model.fp16.ckpt"),
            str(weights / "config.yaml"),
            device="cpu",
            dtype="fp16",
            use_safetensors=False,
        ),
        call.to("cuda:0"),
    ]
    hunyuan3d.import_module.assert_called_once_with("hy3dshape.pipelines")
    assert sys.path == previous_path


@pytest.mark.parametrize("file_name", ["config.yaml", "model.fp16.ckpt"])
def test_load_rejects_modified_files_before_import(shape_runtime, file_name):
    runtime = shape_runtime
    (runtime.weight_path / _SUBFOLDER / file_name).write_bytes(b"modified")
    with pytest.raises(ValueError, match=f"SHA-256 mismatch.*{file_name}"):
        runtime.model.load()
    hunyuan3d.import_module.assert_not_called()
    runtime.pipeline_class.from_single_file.assert_not_called()


def test_load_rejects_unpatched_torch(shape_runtime):
    runtime = shape_runtime
    runtime.torch.__version__ = "2.5.1+cu124"
    with pytest.raises(RuntimeError, match=r"requires PyTorch >= 2\.10\.0"):
        runtime.model.load()
    hunyuan3d.import_module.assert_not_called()


def test_load_rejects_missing_runtime_source(shape_runtime):
    shape_runtime.entrypoint.unlink()
    with pytest.raises(RuntimeError, match="Hunyuan3D runtime files are missing"):
        shape_runtime.model.load()
    hunyuan3d.import_module.assert_not_called()


def test_load_rejects_foreign_hy3dshape_package(shape_runtime, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "hy3dshape",
        SimpleNamespace(__file__="/foreign/hy3dshape/__init__.py"),
    )
    with pytest.raises(RuntimeError, match="outside the configured Hunyuan3D runtime"):
        shape_runtime.model.load()
    hunyuan3d.import_module.assert_not_called()


def test_load_rejects_foreign_hy3dshape_pipeline_and_restores_import_path(
    shape_runtime,
):
    shape_runtime.module.__file__ = "/foreign/hy3dshape/pipelines.py"
    previous_path = list(sys.path)
    with pytest.raises(RuntimeError, match="outside the configured Hunyuan3D runtime"):
        shape_runtime.model.load()
    shape_runtime.pipeline_class.from_single_file.assert_not_called()
    assert sys.path == previous_path


def test_without_paint_runtime_active_model_only_supports_geometry(
    shape_runtime, monkeypatch
):
    monkeypatch.delenv(PAINT_RUNTIME_ROOT_ENV)
    model = Hunyuan3DShapeModel(
        "shape-only", str(shape_runtime.weight_path), shape_runtime.spec
    )
    monkeypatch.setenv(PAINT_RUNTIME_ROOT_ENV, "/untrusted-paint")
    assert "supports_mesh_texture" not in model.model_family.to_description()
    assert shape_runtime.spec.to_description()["supports_mesh_texture"] is True
    model.load()
    assert b"".join(model.image_to_mesh(_reference())) == shape_runtime.glb
    with pytest.raises(
        InvalidModelRequestError, match="does not support mesh texturing"
    ):
        model.image_to_mesh(_reference(), textured=True)


def test_image_to_mesh_exports_before_returning_chunk_generator(shape_runtime):
    runtime = shape_runtime
    runtime.model.load()
    progressor = Mock()
    image = _reference("JPEG", color=(32, 96, 160))
    iterator = runtime.model.image_to_mesh(
        image, seed=42, num_inference_steps=20, progressor=progressor
    )
    assert inspect.isgenerator(iterator)
    runtime.pipeline.assert_called_once()
    runtime.mesh.export.assert_called_once_with(file_type="glb")
    settings = runtime.pipeline.call_args.kwargs
    assert settings["image"].mode == "RGBA"
    assert np.allclose(settings["image"].getpixel((3, 3)), (32, 96, 160, 255), atol=3)
    assert settings["generator"].seed == 42
    assert settings["generator"].device == "cuda:0"
    assert settings["num_inference_steps"] == 20
    assert settings["octree_resolution"] == 256
    progressor.set_progress.assert_called_once_with(1.0)
    chunks = list(iterator)
    assert len(chunks) == 3
    assert max(len(chunk) for chunk in chunks) == 256 * 1024
    assert b"".join(chunks) == runtime.glb


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        (b"not an image", "Invalid PNG or JPEG"),
        (_reference(size=(2, 4097)), "4096 pixels per side"),
        (_reference(size=(1, 8)), "4096 pixels per side"),
        (_reference(size=(2, 64)), "visible pixels"),
        (_reference(color=(32, 96, 160, 0)), "visible pixels"),
    ],
)
def test_invalid_reference_is_rejected_before_inference(
    shape_runtime, reference, message
):
    shape_runtime.model.load()
    with pytest.raises(InvalidModelRequestError, match=message):
        shape_runtime.model.image_to_mesh(reference)
    shape_runtime.pipeline.assert_not_called()


def test_step_and_upload_limits(shape_runtime, monkeypatch):
    shape_runtime.model.load()
    image = _reference()
    for steps in (0, 51, 2.5, True):
        with pytest.raises(InvalidModelRequestError, match="integer between 1 and 50"):
            shape_runtime.model.image_to_mesh(image, num_inference_steps=steps)
    with pytest.raises(InvalidModelRequestError, match="Seed must be an integer"):
        shape_runtime.model.image_to_mesh(image, seed=True)
    monkeypatch.setattr(hunyuan3d, "MAX_MESH_IMAGE_BYTES", 8)
    with pytest.raises(InvalidModelRequestError, match="at most 16 MiB"):
        shape_runtime.model.image_to_mesh(image)
    shape_runtime.pipeline.assert_not_called()


def test_invalid_or_oversized_mesh_never_returns_a_generator(
    shape_runtime, monkeypatch
):
    runtime = shape_runtime
    runtime.model.load()
    image = _reference()
    runtime.pipeline.return_value = [None]
    with pytest.raises(RuntimeError, match="invalid triangle mesh"):
        runtime.model.image_to_mesh(image)
    runtime.pipeline.return_value = [runtime.mesh]
    runtime.mesh.export.return_value = b"incorrect GLB header"
    with pytest.raises(RuntimeError, match="invalid GLB header"):
        runtime.model.image_to_mesh(image)
    runtime.mesh.export.return_value = runtime.glb
    monkeypatch.setattr(hunyuan3d, "_MAX_GLB_BYTES", 12)
    with pytest.raises(RuntimeError, match="GLB exceeds 64 MiB"):
        runtime.model.image_to_mesh(image)


def test_abort_cancels_sampler_and_request_id_is_reusable(shape_runtime):
    runtime = shape_runtime
    model = runtime.model
    model.load()
    model.register_request("mesh-test")
    with pytest.raises(RequestIdConflictError, match="Duplicate request id"):
        model.register_request("mesh-test")

    def abort_at_step(**kwargs):
        assert asyncio.run(model.abort_request("mesh-test")) == "DONE"
        kwargs["callback"](0, None, None)
        pytest.fail("cancelled callback must stop the sampler")

    runtime.pipeline.side_effect = abort_at_step
    with pytest.raises(
        RuntimeError, match="Mesh generation request mesh-test was cancelled"
    ):
        model.image_to_mesh(_reference(), request_id="mesh-test")
    runtime.torch.cuda.synchronize.assert_called_once_with("cuda:0")
    runtime.mesh.export.assert_not_called()
    model.unregister_request("mesh-test")
    assert asyncio.run(model.abort_request("mesh-test")) == "NO_OP"

    model.register_request("mesh-test")
    runtime.pipeline.side_effect = None
    assert (
        b"".join(model.image_to_mesh(_reference(), request_id="mesh-test"))
        == runtime.glb
    )
    model.unregister_request("mesh-test")


def test_texturing_is_opt_in_and_preserves_shape_after_paint_failure(
    shape_runtime, monkeypatch
):
    runtime = shape_runtime
    model = runtime.model
    model.load()
    painter = Mock(side_effect=RuntimeError("Paint stage failed"))
    monkeypatch.setattr(model, "_paint_mesh", painter)
    assert b"".join(model.image_to_mesh(_reference(), textured=False)) == runtime.glb
    painter.assert_not_called()
    with pytest.raises(RuntimeError, match="Paint stage failed"):
        model.image_to_mesh(_reference(), textured=True, seed=42)
    assert painter.call_args.args[:1] == (runtime.glb,)
    assert painter.call_args.args[1].mode == "RGBA"
    assert painter.call_args.args[2] == 42
    assert runtime.pipeline.to.call_args_list == [call("cuda:0"), call("cpu")]
    assert b"".join(model.image_to_mesh(_reference())) == runtime.glb
    assert runtime.pipeline.to.call_args_list == [
        call("cuda:0"),
        call("cpu"),
        call("cuda:0"),
    ]


def test_textured_result_and_progress_are_forwarded(shape_runtime, monkeypatch):
    runtime = shape_runtime
    runtime.model.load()
    painted = b"test painted GLB"
    mesh_painter = Mock(return_value=painted)
    monkeypatch.setattr(runtime.model, "_paint_mesh", mesh_painter)
    progressor = Mock()
    assert (
        b"".join(
            runtime.model.image_to_mesh(
                _reference(), textured=True, progressor=progressor
            )
        )
        == painted
    )
    assert mesh_painter.call_args.args[4] is progressor
    assert progressor.set_progress.call_args_list[-2:] == [call(0.62), call(1.0)]


def test_abort_during_paint_syncs_before_releasing_request(shape_runtime, monkeypatch):
    runtime = shape_runtime
    model = runtime.model
    model.load()
    model.register_request("paint-request")

    def abort_during_paint(_mesh, _image, _seed, check_cancelled, _progressor):
        assert asyncio.run(model.abort_request("paint-request")) == "DONE"
        check_cancelled()
        pytest.fail("Paint should stop at the next cancellation checkpoint")

    monkeypatch.setattr(model, "_paint_mesh", abort_during_paint)
    try:
        with pytest.raises(RuntimeError, match="paint-request was cancelled"):
            model.image_to_mesh(_reference(), textured=True, request_id="paint-request")
    finally:
        model.unregister_request("paint-request")
    runtime.torch.cuda.synchronize.assert_called_once_with("cuda:0")
    assert runtime.torch.cuda.empty_cache.call_count == 2
    assert b"".join(model.image_to_mesh(_reference())) == runtime.glb
