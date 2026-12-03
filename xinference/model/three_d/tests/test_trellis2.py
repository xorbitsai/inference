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
import json
import pickle
import struct
import sys
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from xinference.core.exceptions import InvalidModelRequestError
from xinference.model.three_d import trellis2
from xinference.model.three_d.core import ThreeDModelFamilyV1


@pytest.fixture
def model(monkeypatch, tmp_path):
    monkeypatch.delenv(trellis2.TRELLIS2_RUNTIME_ROOT_ENV, raising=False)
    spec = ThreeDModelFamilyV1(
        version=1,
        model_name="TRELLIS.2-4B",
        model_family="TRELLIS.2-4B",
        model_id="microsoft/TRELLIS.2-4B",
        model_ability=["image_to_mesh"],
        supports_mesh_texture=True,
    )
    model = trellis2.Trellis2Model("test", str(tmp_path), spec)
    model._request_lock = threading.Lock()
    model._pipeline = Mock()
    return model


def _reference():
    with BytesIO() as output:
        Image.new("RGB", (8, 8), (16, 64, 128)).save(output, format="PNG")
        return output.getvalue()


def _read_glb(glb):
    assert struct.unpack_from("<4sII", glb) == (b"glTF", 2, len(glb))
    json_length, chunk = struct.unpack_from("<I4s", glb, 12)
    assert chunk == b"JSON"
    doc = json.loads(glb[20 : 20 + json_length])
    binary_length, chunk = struct.unpack_from("<I4s", glb, 20 + json_length)
    assert chunk == b"BIN\x00"
    binary = glb[28 + json_length :]
    assert len(binary) == binary_length
    return doc, binary


@pytest.mark.parametrize("textured", [False, True])
def test_image_to_mesh_returns_valid_glb(model, textured, monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    def as_tensor(array):
        tensor = Mock(__len__=Mock(return_value=len(array)))
        tensor.detach.return_value.cpu.return_value.numpy.return_value = array
        return tensor

    upstream_mesh = SimpleNamespace(
        vertices=as_tensor(vertices),
        faces=as_tensor(faces),
        attrs=object(),
        coords=object(),
        layout=object(),
        voxel_size=1 / 1024,
    )
    color = (224, 128, 48, 255)
    metallic_roughness = (0, 144, 64)
    baked_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(
            uv=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new("RGBA", (4, 4), color),
                metallicRoughnessTexture=Image.new("RGB", (4, 4), metallic_roughness),
                metallicFactor=1.0,
                roughnessFactor=1.0,
            ),
        ),
    )
    to_glb = Mock(return_value=baked_mesh)
    monkeypatch.setitem(
        sys.modules, "o_voxel.postprocess", SimpleNamespace(to_glb=to_glb)
    )
    model._pipeline.run.return_value = [upstream_mesh]
    progress = Mock()

    chunks = model.image_to_mesh(
        _reference(),
        seed=23,
        num_inference_steps=8,
        textured=textured,
        progressor=progress,
    )
    glb = b"".join(chunks)
    doc, binary = _read_glb(glb)
    primitive = doc["meshes"][0]["primitives"][0]
    assert doc["accessors"][primitive["attributes"]["POSITION"]]["count"] == 3
    assert doc["accessors"][primitive["indices"]]["count"] == 3
    opened = trimesh.load_scene(BytesIO(glb), file_type="glb", process=False)
    assert len(opened.geometry) == 1
    recovered = next(iter(opened.geometry.values()))
    assert len(recovered.faces) == 1
    run = model._pipeline.run.call_args.kwargs
    assert run["image"].mode == "RGBA"
    assert run["seed"] == 23
    assert run["sparse_structure_sampler_params"] == {"steps": 8}
    assert run["shape_slat_sampler_params"] == {"steps": 8}
    if textured:
        assert run["tex_slat_sampler_params"] == {"steps": 8}
        assert to_glb.call_args.kwargs["attr_volume"] is upstream_mesh.attrs
        assert to_glb.call_args.kwargs["attr_layout"] is upstream_mesh.layout
        assert "TEXCOORD_0" in primitive["attributes"]
        material = doc["materials"][primitive["material"]]["pbrMetallicRoughness"]
        for field, expected in (
            ("baseColorTexture", color),
            ("metallicRoughnessTexture", metallic_roughness),
        ):
            texture = doc["textures"][material[field]["index"]]
            embedded = doc["images"][texture["source"]]
            assert embedded["mimeType"] == "image/png"
            view = doc["bufferViews"][embedded["bufferView"]]
            offset = view.get("byteOffset", 0)
            with Image.open(
                BytesIO(binary[offset : offset + view["byteLength"]])
            ) as png:
                assert png.size == (4, 4)
                assert png.getpixel((0, 0)) == expected
    else:
        assert run["tex_slat_sampler_params"] is None
        assert "images" not in doc
        assert "textures" not in doc
        material = doc["materials"][primitive["material"]]
        assert material["doubleSided"] is True
        assert material["pbrMetallicRoughness"]["baseColorFactor"] == [1.0] * 4
        assert (recovered.vertices == [[0, 0, 0], [1, 0, 0], [0, 0, -1]]).all()
        to_glb.assert_not_called()
    progress.set_progress.assert_called_with(1.0)


def test_image_to_mesh_rejects_bad_input_and_empty_mesh(model):
    pytest.importorskip("trimesh")
    with pytest.raises(InvalidModelRequestError, match="Invalid PNG or JPEG"):
        model.image_to_mesh(b"bad image")
    with pytest.raises(InvalidModelRequestError, match="num_inference_steps"):
        model.image_to_mesh(_reference(), num_inference_steps=0)
    model._pipeline.run.assert_not_called()
    model._pipeline.run.return_value = [None]
    with pytest.raises(RuntimeError, match="empty triangle mesh"):
        model.image_to_mesh(_reference())


def _load_test_pipeline(monkeypatch, pipeline_class):
    class Dino:
        pass

    class Sampler:
        pass

    upstream = SimpleNamespace(
        Trellis2ImageTo3DPipeline=pipeline_class,
        image_feature_extractor=SimpleNamespace(DinoV3FeatureExtractor=Dino),
        samplers=SimpleNamespace(FlowEulerGuidanceIntervalSampler=Sampler),
        rembg=SimpleNamespace(BiRefNet=object()),
    )
    monkeypatch.setattr(trellis2, "import_module", Mock())
    monkeypatch.setattr(trellis2, "_load_rmbg", Mock())
    monkeypatch.setitem(
        sys.modules, "safetensors.torch", SimpleNamespace(load_file=Mock())
    )
    sampler = {"name": "FlowEulerGuidanceIntervalSampler", "args": {}, "params": {}}
    args = {
        "sparse_structure_sampler": sampler,
        "shape_slat_sampler": sampler,
        "tex_slat_sampler": sampler,
        "shape_slat_normalization": {},
        "tex_slat_normalization": {},
        "image_cond_model": {"args": {}},
        "rembg_model": {"args": {"model_name": "/local-rmbg"}},
    }
    return trellis2._load_pipeline(upstream, args)


def test_pipeline_skips_texture_sampling_and_decoding_in_white_mode(monkeypatch):
    class OfficialPipeline:
        model_names_to_load = ()

        def __init__(self, **kwargs):
            self.decode_shape_slat = Mock(return_value=(["geometry"], None))

        sample_tex_slat = Mock(return_value="texture")
        decode_latent = Mock(return_value=["textured geometry"])

    pipeline = _load_test_pipeline(monkeypatch, OfficialPipeline)

    assert pipeline.sample_tex_slat("cond", "flow", "shape", None) is None
    assert pipeline.decode_latent("shape", None, 1024) == ["geometry"]
    OfficialPipeline.sample_tex_slat.assert_not_called()
    OfficialPipeline.decode_latent.assert_not_called()
    pipeline.decode_shape_slat.assert_called_once_with("shape", 1024)

    assert pipeline.sample_tex_slat("cond", "flow", "shape", {"steps": 12}) == "texture"
    assert pipeline.decode_latent("shape", "texture", 1024) == ["textured geometry"]
    OfficialPipeline.sample_tex_slat.assert_called_once()
    OfficialPipeline.decode_latent.assert_called_once()


@pytest.mark.parametrize(
    "downsample", [True, False], ids=["downsampled", "faint-alpha"]
)
def test_empty_foreground_crop_stops_before_conditioning(
    model, monkeypatch, downsample
):
    class OfficialPipeline:
        model_names_to_load = ()

        def __init__(self, **kwargs):
            self.models = {}
            self.image_cond_model = Mock()
            self.rembg_model = Mock()
            self.get_cond = Mock(side_effect=AssertionError("conditioning ran"))

        # The pinned upstream returns an empty RGB crop for both inputs.
        preprocess_image = Mock(return_value=Image.new("RGB", (0, 0)))

        def run(self, image, **kwargs):
            return self.get_cond([self.preprocess_image(image)], 512)

    if downsample:
        image = Image.new("RGBA", (2048, 2048))
        image.paste((255, 255, 255, 255), (1022, 1022, 1026, 1026))
    else:
        image = Image.new("RGBA", (512, 512))
        image.paste((255, 255, 255, 200), (128, 128, 384, 384))
        image.putpixel((256, 256), (255, 255, 255, 255))
    output = BytesIO()
    image.save(output, format="PNG")
    model._pipeline = _load_test_pipeline(monkeypatch, OfficialPipeline)

    with pytest.raises(InvalidModelRequestError, match="visible foreground"):
        model.image_to_mesh(output.getvalue())
    assert (
        OfficialPipeline.preprocess_image.call_args.args[0].tobytes() == image.tobytes()
    )
    model._pipeline.get_cond.assert_not_called()


def test_abort_stops_sampling_and_offloads_model(model):
    components = [Mock(), Mock()]
    model._pipeline.models = dict(enumerate(components))
    model.register_request("sample")

    def abort_from_sampler(**_kwargs):
        assert asyncio.run(model.abort_request("sample")) == "DONE"
        check_cancelled = trellis2._CHECK_CANCELLED.get()
        assert check_cancelled is not None
        check_cancelled()

    model._pipeline.run.side_effect = abort_from_sampler
    with pytest.raises(RuntimeError, match="request sample was cancelled"):
        model.image_to_mesh(_reference(), request_id="sample")
    assert trellis2._CHECK_CANCELLED.get() is None
    for component in components:
        component.cpu.assert_called_once()
    model.unregister_request("sample")
    assert asyncio.run(model.abort_request("sample")) == "NO_OP"


def test_worker_selects_runtime_before_subpool(model, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "trellis-runtime"
    runtime_dir.mkdir()
    monkeypatch.setenv(trellis2.TRELLIS2_RUNTIME_ROOT_ENV, str(runtime_dir))
    with pytest.raises(ValueError, match="must point to a TRELLIS.2 checkout"):
        trellis2.resolve_trellis2_runtime(required=True)
    for filename in trellis2._PACKAGE_FILES.values():
        file = runtime_dir / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    runtime_model = trellis2.Trellis2Model("trellis", str(tmp_path), model.model_spec)
    monkeypatch.setenv(trellis2.TRELLIS2_RUNTIME_ROOT_ENV, "/foreign")
    restored = pickle.loads(pickle.dumps(runtime_model))
    assert restored._runtime_root == runtime_dir
    monkeypatch.setitem(sys.modules, "trellis2", SimpleNamespace(__file__="/foreign"))
    with pytest.raises(RuntimeError, match="outside the configured TRELLIS.2 runtime"):
        with trellis2._import_runtime(restored._runtime_root):
            pytest.fail("an unrelated package must not be used")


def test_rmbg_loads_only_verified_local_code_and_safetensors(monkeypatch, tmp_path):
    pinned = {}
    for name in trellis2._RMBG_SHA256:
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        pinned[name] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(trellis2, "_RMBG_SHA256", pinned)
    (tmp_path / "model.safetensors").touch()
    (tmp_path / "pytorch_model.bin").touch()

    def load_local_only(*, model_name):
        local = Path(model_name)
        assert local != tmp_path
        assert {file.name for file in local.iterdir()} == {
            *pinned,
            "model.safetensors",
        }
        assert (local / "model.safetensors").resolve() == tmp_path / "model.safetensors"
        return local

    rembg_class = Mock(side_effect=load_local_only)
    staging = trellis2._load_rmbg(str(tmp_path), rembg_class)
    assert not staging.exists()
    (tmp_path / "birefnet.py").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*birefnet.py"):
        trellis2._load_rmbg(str(tmp_path), rembg_class)
    rembg_class.assert_called_once()
