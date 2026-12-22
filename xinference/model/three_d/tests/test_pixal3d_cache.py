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

import hashlib
import json
from io import BytesIO
from pathlib import Path

import pytest
from requests import Response
from requests.exceptions import HTTPError

from xinference.model.three_d import pixal3d_cache
from xinference.model.three_d.core import match_three_d_model


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("xinference.constants.XINFERENCE_MODEL_DIR", str(tmp_path))

    models = {name: f"ckpts/{name}" for name in sorted(pixal3d_cache._MODEL_NAMES)}
    main = tmp_path / "hub" / "Pixal3D"
    (main / "ckpts").mkdir(parents=True)
    config = {
        "name": "Trellis2ImageTo3DPipeline",
        "args": {
            "models": {**models, "multiview_model": "ckpts/model_mv"},
            "image_cond_model": {"args": {"model_name": "remote"}},
            "rembg_model": {"args": {"model_name": "remote"}},
        },
    }
    (main / "pipeline.json").write_text(json.dumps(config), encoding="utf-8")
    files = [
        f"{path}{ext}" for path in models.values() for ext in (".json", ".safetensors")
    ]
    for filename in [*files, "ckpts/model_mv.safetensors"]:
        (main / filename).write_bytes(b"weights")

    checksum = hashlib.sha256(b"approved dependency").hexdigest()
    monkeypatch.setattr(pixal3d_cache, "_NAF_SHA256", checksum)
    for filename in pixal3d_cache.RMBG_SHA256:
        monkeypatch.setitem(pixal3d_cache.RMBG_SHA256, filename, checksum)
    monkeypatch.setattr(
        pixal3d_cache,
        "urlopen",
        lambda url, timeout: BytesIO(b"approved dependency"),
    )
    snapshots = {("modelscope", "TencentARC/Pixal3D"): main}
    for name, (ms_id, hf_id, _, filenames) in pixal3d_cache._DEPENDENCIES.items():
        root = tmp_path / "hub" / name
        root.mkdir()
        for filename in filenames:
            (root / filename).write_bytes(b"approved dependency")
        key = ("huggingface", hf_id) if name == "moge" else ("modelscope", ms_id)
        snapshots[key] = root
    return config, files, snapshots


def _download_error(status):
    response = Response()
    response.status_code = status
    try:
        raise HTTPError(response=response)
    except HTTPError as error:
        raise RuntimeError("Failed to download model after multiple retries") from error


def test_cache_downloads_single_image_artifacts_and_records_fallback(
    artifacts, monkeypatch
):
    _, main_files, snapshots = artifacts
    calls = []

    def download(self, model_id, *, revision, allow_patterns):
        calls.append((self.hub, model_id, revision, allow_patterns))
        snapshot = snapshots.get((self.hub, model_id))
        if snapshot is None:
            _download_error(404)
        return str(snapshot)

    monkeypatch.setattr(
        pixal3d_cache.ModelArtifactSource, "snapshot_download", download
    )
    manager = pixal3d_cache.Pixal3DCacheManager(
        match_three_d_model("Pixal3D", "modelscope")
    )
    assert not manager.get_cache_status()
    root = Path(manager.cache())
    assert manager.get_cache_status()
    assert calls[:2] == [
        ("modelscope", "TencentARC/Pixal3D", "master", ["pipeline.json"]),
        ("modelscope", "TencentARC/Pixal3D", "master", ["pipeline.json", *main_files]),
    ]
    assert not (root / "ckpts/model_mv.safetensors").exists()
    sources = json.loads((root / "pixal3d-sources.json").read_text(encoding="utf-8"))
    assert {name: entry["hub"] for name, entry in sources.items()} == {
        "main": "modelscope",
        "dinov3": "modelscope",
        "rmbg": "modelscope",
        "moge": "huggingface",
        "naf": "github",
    }

    calls.clear()
    assert manager.cache() == str(root)
    config = pixal3d_cache.resolve_pipeline_config(root)
    assert not calls
    assert config["args"]["image_cond_model"]["args"]["model_name"] == str(
        root / "dependencies/dinov3"
    )
    assert config["args"]["rembg_model"]["args"]["model_name"] == str(
        root / "dependencies/rmbg"
    )
    assert config["dependencies"] == {
        "moge": str(root / "dependencies/moge/model.pt"),
        "naf": str(root / "dependencies/naf_release.pth"),
    }
    models = config["args"]["models"]
    assert all(Path(path).is_absolute() for path in models.values())

    (root / "dependencies/rmbg/birefnet.py").unlink()
    (root / "dependencies/rmbg/birefnet.py").write_bytes(b"bad")
    assert not manager.get_cache_status()
    with pytest.raises(ValueError, match="SHA-256 mismatch.*birefnet.py"):
        pixal3d_cache.resolve_pipeline_config(root)


def test_pixal_uri_cache_reports_the_directory_it_loads(
    artifacts, tmp_path, monkeypatch
):
    from xinference.core.tests.test_cache_removal import make_cache_link
    from xinference.model import utils

    def require_source(path):
        if not (Path(path) / "weights").is_file():
            raise ValueError("Missing weights")

    source = tmp_path / "source"
    source.mkdir()
    (source / "weights").write_bytes(b"pixal")
    family = match_three_d_model("Pixal3D", "modelscope").copy(
        update={"model_uri": str(source)}
    )
    manager = pixal3d_cache.Pixal3DCacheManager(family)
    cache_dir = manager.get_cache_dir()
    monkeypatch.setattr(pixal3d_cache, "resolve_pipeline_config", require_source)

    def link(src, dest):
        make_cache_link(Path(dest), Path(src))
        return dest

    monkeypatch.setattr(utils, "link_model_uri", link)
    assert not manager.get_cache_status()
    entry = manager.cache()
    assert entry == cache_dir
    assert Path(entry).samefile(source)
    assert manager.get_cache_status()
    assert family.to_version_info()["model_file_location"] == entry


def test_modelscope_service_error_does_not_switch_hubs(monkeypatch):
    def download(self, model_id, *, revision, allow_patterns):
        assert self.hub == "modelscope"
        _download_error(503)

    monkeypatch.setattr(
        pixal3d_cache.ModelArtifactSource, "snapshot_download", download
    )
    with pytest.raises(RuntimeError, match="Failed to download model"):
        pixal3d_cache._download_dependency("ms/model", "hf/model", "main", ("file",))


def test_pipeline_checkpoint_cannot_escape_model_directory(artifacts):
    config, _, snapshots = artifacts
    config["args"]["models"]["tex_slat_decoder"] = "ckpts/../../outside"
    root = snapshots["modelscope", "TencentARC/Pixal3D"]
    (root / "pipeline.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid Pixal3D checkpoint path"):
        pixal3d_cache.resolve_pipeline_config(root)
