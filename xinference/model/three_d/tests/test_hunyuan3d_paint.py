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

import hashlib
import json
import struct
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from xinference.model.three_d import hunyuan3d_paint_assets as assets
from xinference.model.three_d.hunyuan3d import (
    Hunyuan3DShapeModel,
    _validate_painted_glb,
)
from xinference.model.three_d.hunyuan3d_runtime import PAINT_RUNTIME_ROOT_ENV


@pytest.fixture
def paint_sources(tmp_path, monkeypatch):
    main, dino, esrgan = (
        ({"hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin": b"paint"}),
        ({"model.safetensors": b"dino"}),
        ({"RealESRGAN_x4plus.safetensors": b"esrgan"}),
    )
    cached = tmp_path / "model"
    cached.mkdir()
    hub = tmp_path / "hub"
    fake = {}
    for files, group, subdirectory, repo in (
        (main, "PAINT_FILES", "", "example/Hunyuan3D"),
        (dino, "DINO_FILES", "dinov2-giant", "facebook/dinov2-giant"),
        (esrgan, "ESRGAN_FILES", "", "Comfy-Org/Real-ESRGAN_repackaged"),
    ):
        monkeypatch.setattr(
            assets,
            group,
            {
                name: (len(data), hashlib.sha256(data).hexdigest())
                for name, data in files.items()
            },
        )
        fake[repo] = hub / group
        for name, data in files.items():
            for root in (cached / subdirectory, fake[repo]):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
    fake_source = Mock(side_effect=lambda repo, **kwargs: fake[repo])
    source = Mock(return_value=SimpleNamespace(snapshot_download=fake_source))
    monkeypatch.setattr(assets, "ModelArtifactSource", source)
    family = SimpleNamespace(
        model_hub="huggingface",
        model_id="example/Hunyuan3D",
        model_revision="main",
        supports_mesh_texture=True,
    )
    return cached, fake, family, source, fake_source


@pytest.fixture
def external_paint_runtime(tmp_path, monkeypatch):
    package = tmp_path / "prepared" / "hy3dpaint"
    package.mkdir(parents=True)
    package_file = package / "__init__.py"
    entrypoint = package / "textureGenPipeline.py"
    package_file.touch()
    entrypoint.touch()
    monkeypatch.setenv(PAINT_RUNTIME_ROOT_ENV, str(package.parent))
    monkeypatch.setitem(
        sys.modules, "hy3dpaint", SimpleNamespace(__file__=package_file)
    )
    module = SimpleNamespace(__file__=entrypoint, Hunyuan3DPaintConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "hy3dpaint.textureGenPipeline", module)
    return module


def test_complete_local_weights_are_reused_and_py_is_not_exposed(
    paint_sources, tmp_path
):
    cached, _fake, family, downloader, _snapshot = paint_sources
    (cached / "hunyuan3d-paintpbr-v2-1/unet/model.py").touch()
    stage = tmp_path / "stage"
    check_cancelled = Mock()
    assets.stage_paint_assets(family, cached, None, stage, check_cancelled)
    downloader.assert_not_called()
    assert (stage / "dinov2-giant/model.safetensors").read_bytes() == b"dino"
    assert (stage / "RealESRGAN_x4plus.safetensors").is_symlink()
    assert not (stage / "hunyuan3d-paintpbr-v2-1/unet/model.py").exists()
    assert check_cancelled.call_count >= 3


def test_explicit_override_is_verified_without_downloading(paint_sources, tmp_path):
    cached, _fake, family, downloader, _snapshot = paint_sources
    (cached / "hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin").write_bytes(
        b"wrong"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch for Hunyuan3D Paint"):
        assets.stage_paint_assets(
            family, "unused", cached, tmp_path / "stage", lambda: None
        )
    downloader.assert_not_called()


def test_download_routes_to_main_hub_and_modelscope_auxiliaries(
    paint_sources, tmp_path
):
    _cached, _fake, family, downloader, snapshot = paint_sources
    stage = tmp_path / "stage"
    assets.stage_paint_assets(family, tmp_path / "empty", None, stage, lambda: None)
    assert [call.args[0] for call in downloader.call_args_list] == [
        "huggingface",
        "modelscope",
        "modelscope",
    ]
    assert [call.kwargs for call in snapshot.call_args_list] == [
        {"revision": "main", "allow_patterns": list(assets.PAINT_FILES)},
        {"revision": "master", "allow_patterns": list(assets.DINO_FILES)},
        {"revision": "master", "allow_patterns": list(assets.ESRGAN_FILES)},
    ]
    assert (
        stage / "hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin"
    ).read_bytes() == b"paint"


def _pbr_glb(*, external=False, mime="image/png"):
    output = BytesIO()
    Image.new("RGB", (2, 2), "red").save(output, "PNG")
    png = output.getvalue()
    document = {
        "buffers": [{"byteLength": len(png)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(png)}],
        "images": [{"bufferView": 0, "mimeType": mime}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 0},
                }
            }
        ],
        "meshes": [{"primitives": [{"material": 0, "attributes": {"TEXCOORD_0": 0}}]}],
    }
    if external:
        document["images"][0]["uri"] = "https://example.org/texture.png"
    contents = json.dumps(document).encode()
    contents += b" " * (-len(contents) % 4)
    png += b"\x00" * (-len(png) % 4)
    chunks = (
        struct.pack("<I4s", len(contents), b"JSON")
        + contents
        + struct.pack("<I4s", len(png), b"BIN\x00")
        + png
    )
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def test_textured_glb_requires_embedded_png_pbr():
    _validate_painted_glb(_pbr_glb())
    for payload in (_pbr_glb(external=True), _pbr_glb(mime="image/jpeg")):
        with pytest.raises(RuntimeError, match="without embedded PNG PBR textures"):
            _validate_painted_glb(payload)


def test_pipeline_uses_verified_local_files_and_cleans_work_directory(
    paint_sources, external_paint_runtime, monkeypatch
):
    cached, _fake, family, downloader, _snapshot = paint_sources
    model = Hunyuan3DShapeModel(
        "paint", "shape-path", family, paint_model_path=str(cached)
    )
    painted = _pbr_glb()
    working_paths = []
    previous_path = list(sys.path)
    monkeypatch.setenv(PAINT_RUNTIME_ROOT_ENV, "/untrusted-paint")

    class PaintPipeline:
        def __init__(self, config):
            root = Path(config.multiview_pretrained_path).parents[1]
            working_paths.append(root)
            assert config.max_num_view == 6
            assert config.resolution == 512
            assert (
                Path(config.dino_ckpt_path) / "model.safetensors"
            ).read_bytes() == b"dino"
            assert Path(config.realesrgan_ckpt_path).read_bytes() == b"esrgan"

        def __call__(
            self,
            *,
            mesh_path,
            image_path,
            output_mesh_path,
            use_remesh,
            save_glb,
            seed,
            progress_callback,
        ):
            assert Path(mesh_path).read_bytes() == b"shape"
            assert isinstance(image_path, Image.Image)
            assert not use_remesh and save_glb
            assert seed == 42
            progress_callback(1.0)
            Path(output_mesh_path).write_bytes(painted)

    external_paint_runtime.Hunyuan3DPaintPipeline = PaintPipeline
    progressor = Mock()
    check_cancelled = Mock()
    assert (
        model._paint_mesh(
            b"shape", Image.new("RGBA", (4, 4)), 42, check_cancelled, progressor
        )
        == painted
    )
    assert working_paths and not working_paths[0].exists()
    assert sys.path == previous_path
    downloader.assert_not_called()
    assert [call.args[0] for call in progressor.set_progress.call_args_list] == [
        0.73,
        0.99,
    ]


@pytest.mark.parametrize("foreign_origin", [False, True])
def test_paint_runtime_rejects_stock_interface_or_wrong_origin_before_assets(
    paint_sources, external_paint_runtime, monkeypatch, foreign_origin
):
    cached, _fake, family, downloader, _snapshot = paint_sources
    model = Hunyuan3DShapeModel("paint", str(cached), family)

    class StockPipeline:
        def __call__(self, mesh_path=None, image_path=None):
            pytest.fail("An incompatible Paint runtime must not be called")

    external_paint_runtime.Hunyuan3DPaintPipeline = StockPipeline
    if foreign_origin:
        external_paint_runtime.__file__ = "/foreign/hy3dpaint/textureGenPipeline.py"
    expected = (
        "outside the configured Hunyuan3D runtime"
        if foreign_origin
        else PAINT_RUNTIME_ROOT_ENV
    )
    stage = Mock()
    monkeypatch.setattr(assets, "stage_paint_assets", stage)
    previous_path = list(sys.path)
    with pytest.raises(RuntimeError, match=expected):
        model._paint_mesh(b"shape", Image.new("RGBA", (4, 4)), 42, Mock(), None)
    stage.assert_not_called()
    downloader.assert_not_called()
    assert sys.path == previous_path
