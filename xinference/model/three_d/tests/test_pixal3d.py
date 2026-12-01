# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# CI: linux

import json
import math
import struct
import sys
import threading
from io import BytesIO
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image
from safetensors.torch import save_file

from xinference.model.three_d import pixal3d
from xinference.model.three_d.core import match_three_d_model
from xinference.model.three_d.pixal3d_runtime import _load_checkpoint


def _read_glb(glb):
    assert struct.unpack_from("<4sII", glb) == (b"glTF", 2, len(glb))
    json_len, json_type = struct.unpack_from("<I4s", glb, 12)
    assert json_type == b"JSON"
    binary_start = 20 + json_len
    document = json.loads(glb[20:binary_start])
    binary_len, binary_type = struct.unpack_from("<I4s", glb, binary_start)
    assert binary_type == b"BIN\x00"
    binary = glb[binary_start + 8 :]
    assert len(binary) == binary_len
    return document, binary


def _texture_pixel(document, binary, material, key):
    texture = document["textures"][material[key]["index"]]
    image = document["images"][texture["source"]]
    assert image["mimeType"] == "image/png"
    view = document["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    with Image.open(BytesIO(binary[start : start + view["byteLength"]])) as png:
        assert png.size == (4, 4)
        return png.getpixel((0, 0))


@pytest.mark.parametrize("textured", [False, True])
def test_export_pixal3d_glb(monkeypatch, textured):
    vertices = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = torch.tensor([[0, 1, 2]])
    mesh = SimpleNamespace(
        vertices=vertices,
        faces=faces,
        attrs=object(),
        coords=object(),
        layout=object(),
        voxel_size=1 / 1024,
    )
    color = (224, 128, 48, 255)
    metallic_roughness = (0, 144, 64)
    baked_mesh = trimesh.Trimesh(
        # o-voxel converts (x, y, z) to (x, z, -y) when baking.
        vertices=[[0, 0, 0], [1, 0, 0], [0, 0, -1]],
        faces=faces.numpy(),
        process=False,
        visual=trimesh.visual.TextureVisuals(
            uv=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new("RGBA", (4, 4), color),
                metallicRoughnessTexture=Image.new("RGB", (4, 4), metallic_roughness),
                metallicFactor=1.0,
                roughnessFactor=1.0,
            ),
        ),
    )
    o_voxel = ModuleType("o_voxel")
    postprocess = ModuleType("o_voxel.postprocess")
    postprocess.to_glb = Mock(return_value=baked_mesh)
    o_voxel.postprocess = postprocess
    monkeypatch.setitem(sys.modules, "o_voxel", o_voxel)
    monkeypatch.setitem(sys.modules, "o_voxel.postprocess", postprocess)

    glb = pixal3d._export_glb(mesh, textured=textured)

    loaded = trimesh.load(BytesIO(glb), file_type="glb", force="scene", process=False)
    assert len(loaded.geometry) == 1
    geometry = next(iter(loaded.geometry.values()))
    assert len(geometry.faces) == 1
    np.testing.assert_array_equal(geometry.vertices, [[0, 0, 0], [-1, 0, 0], [0, 1, 0]])
    document, binary = _read_glb(glb)
    primitive = document["meshes"][0]["primitives"][0]
    material = document["materials"][primitive["material"]]["pbrMetallicRoughness"]
    if textured:
        export_args = postprocess.to_glb.call_args.kwargs
        assert export_args["vertices"] is vertices
        assert export_args["faces"] is faces
        assert export_args["attr_volume"] is mesh.attrs
        assert export_args["coords"] is mesh.coords
        assert export_args["attr_layout"] is mesh.layout
        assert export_args["texture_size"] == 2048
        assert "TEXCOORD_0" in primitive["attributes"]
        assert _texture_pixel(document, binary, material, "baseColorTexture") == color
        assert (
            _texture_pixel(document, binary, material, "metallicRoughnessTexture")
            == metallic_roughness
        )
    else:
        postprocess.to_glb.assert_not_called()
        assert material["baseColorFactor"] == [1.0] * 4
        assert "TEXCOORD_0" not in primitive["attributes"]
        assert "textures" not in document
        assert "images" not in document


@pytest.mark.parametrize("textured", [None, True])
def test_pixal3d_prepares_image_and_camera_before_pipeline(
    monkeypatch, tmp_path, textured
):
    monkeypatch.delenv(pixal3d.PIXAL3D_RUNTIME_ROOT_ENV, raising=False)
    model = pixal3d.Pixal3DModel(
        "test", str(tmp_path), match_three_d_model("Pixal3D", "modelscope")
    )
    model._request_lock = threading.Lock()
    model._device = torch.device("cpu")
    model._pipeline = Mock()
    model._moge = Mock()
    prepared = Image.new("RGB", (4, 5), (0, 64, 255))
    model._pipeline.preprocess_image.return_value = prepared
    intrinsics = torch.eye(3)
    intrinsics[0, 0] = 1.25
    model._moge.infer.return_value = {"intrinsics": intrinsics}
    mesh = object()
    model._pipeline.run.return_value = [mesh]
    progress = Mock()
    export = Mock(return_value=b"glb-bytes")
    monkeypatch.setattr(pixal3d, "_export_glb", export)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())

    stages = Mock()
    stages.attach_mock(model._pipeline.preprocess_image, "preprocess")
    stages.attach_mock(model._moge.to, "camera_to_device")
    stages.attach_mock(model._moge.infer, "estimate_camera")
    stages.attach_mock(model._moge.cpu, "offload_camera")
    stages.attach_mock(model._pipeline.run, "run")
    stages.attach_mock(export, "export")

    original = Image.new("RGB", (8, 8), (12, 30, 60))
    encoded = BytesIO()
    original.save(encoded, format="PNG")
    options = (
        {} if textured is None else {"textured": textured, "num_inference_steps": 8}
    )
    chunks = model.image_to_mesh(
        encoded.getvalue(), seed=42, progressor=progress, **options
    )

    assert b"".join(chunks) == b"glb-bytes"
    assert [stage[0] for stage in stages.mock_calls] == [
        "preprocess",
        "camera_to_device",
        "estimate_camera",
        "offload_camera",
        "run",
        "export",
    ]
    reference = model._pipeline.preprocess_image.call_args.args[0]
    assert reference.mode == "RGBA"
    assert reference.getpixel((0, 0)) == (12, 30, 60, 255)
    camera_input = model._moge.infer.call_args.args[0]
    assert camera_input.shape == (3, 5, 4)
    torch.testing.assert_close(camera_input[:, 0, 0], torch.tensor([0, 64 / 255, 1]))
    steps = 12 if textured is None else 8
    model._pipeline.run.assert_called_once_with(
        prepared,
        camera_params={
            "camera_angle_x": 2 * math.atan(0.5 / 1.25),
            "distance": 1.25,
            "mesh_scale": 1.0,
        },
        seed=42,
        sparse_structure_sampler_params={"steps": steps},
        shape_slat_sampler_params={"steps": steps},
        tex_slat_sampler_params={"steps": steps},
        preprocess_image=False,
    )
    export.assert_called_once_with(mesh, bool(textured))
    progress.set_progress.assert_called_with(1.0)


def test_load_checkpoint_preserves_layer_dtypes_and_cpu_tensors(tmp_path):
    class MixedDtypeModel(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.float32_layer = torch.nn.Linear(
                width, 1, bias=False, dtype=torch.float32
            )
            self.bfloat16_layer = torch.nn.Linear(
                width, 1, bias=False, dtype=torch.bfloat16
            )
            self.initial_parameter_devices = (
                self.float32_layer.weight.device.type,
                self.bfloat16_layer.weight.device.type,
            )
            self.register_buffer("scale", torch.zeros(width))
            self.register_buffer("positions", torch.arange(width), persistent=False)
            self.offset = torch.ones(width)

    models = SimpleNamespace(
        __all__=["MixedDtypeModel"], MixedDtypeModel=MixedDtypeModel
    )
    stem = tmp_path / "model"
    stem.with_suffix(".json").write_text(
        json.dumps({"name": "MixedDtypeModel", "args": {"width": 2}}), encoding="utf-8"
    )
    weights = {
        "float32_layer.weight": torch.tensor([[0.3, 0.7]]),
        "bfloat16_layer.weight": torch.tensor([[1.3, -1.7]]),
        "scale": torch.tensor([3.0, 4.0], dtype=torch.float64),
    }
    save_file(weights, stem.with_suffix(".safetensors"))

    model = _load_checkpoint(models, str(stem))

    assert model.initial_parameter_devices == ("meta", "meta")
    torch.testing.assert_close(
        model.float32_layer.weight, weights["float32_layer.weight"]
    )
    torch.testing.assert_close(
        model.bfloat16_layer.weight, weights["bfloat16_layer.weight"].bfloat16()
    )
    torch.testing.assert_close(model.scale, weights["scale"].float())
    torch.testing.assert_close(model.positions, torch.arange(2))
    torch.testing.assert_close(model.offset, torch.ones(2))
