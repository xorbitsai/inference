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

import pytest

from xinference.model.three_d import trellis2_engine
from xinference.model.three_d.core import (
    match_three_d_model,
    prepare_three_d_model_launch,
    resolve_three_d_model_engine,
)
from xinference.model.three_d.engine import create_three_d_cache_manager
from xinference.model.three_d.trellis2_cache import (
    Trellis2CacheManager,
    resolve_pipeline_config,
)

MODEL_NAME = "TRELLIS.2-4B"
MAIN_REPO = "microsoft/TRELLIS.2-4B"
DECODER_REPO = "microsoft/TRELLIS-image-large"
DINO_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
RMBG_REPO = "briaai/RMBG-2.0"
DECODER_STEM = "ckpts/ss_dec_conv3d_16l8_fp16"
MAIN_STEMS = {
    "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16",
    "shape_slat_decoder": "ckpts/shape_dec_next_dc_f16c32_fp16",
    "shape_slat_flow_model_512": "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
    "shape_slat_flow_model_1024": "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16",
    "tex_slat_decoder": "ckpts/tex_dec_next_dc_f16c32_fp16",
    "tex_slat_flow_model_512": "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16",
    "tex_slat_flow_model_1024": "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
}
TRANSFORMERS_FILES = {"config.json", "model.safetensors", "preprocessor_config.json"}
DOWNLOAD_FILES = {
    MAIN_REPO: {"pipeline.json"}
    | {
        f"{stem}.{ext}"
        for stem in MAIN_STEMS.values()
        for ext in ("json", "safetensors")
    },
    DECODER_REPO: {f"{DECODER_STEM}.json", f"{DECODER_STEM}.safetensors"},
    DINO_REPO: TRANSFORMERS_FILES,
    RMBG_REPO: TRANSFORMERS_FILES | {"BiRefNet_config.py", "birefnet.py"},
}


def _pipeline_config():
    return {
        "name": "Trellis2ImageTo3DPipeline",
        "args": {
            "models": {
                "sparse_structure_decoder": f"{DECODER_REPO}/{DECODER_STEM}",
                **MAIN_STEMS,
            },
            "image_cond_model": {
                "name": "DinoV3FeatureExtractor",
                "args": {"model_name": DINO_REPO},
            },
            "rembg_model": {
                "name": "BiRefNet",
                "args": {"model_name": RMBG_REPO},
            },
            "default_pipeline_type": "1024_cascade",
        },
    }


def _write_snapshot(root, files):
    for filename in files:
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename == "pipeline.json":
            path.write_text(json.dumps(_pipeline_config()), encoding="utf-8")
        else:
            path.write_bytes(b"fixture")


def test_trellis2_native_registration(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    hf = match_three_d_model(MODEL_NAME, "huggingface")
    ms = match_three_d_model(MODEL_NAME, "modelscope")
    assert resolve_three_d_model_engine(MODEL_NAME, "NATIVE") == "native"
    assert hf.model_id == ms.model_id == MAIN_REPO
    assert (hf.model_revision, ms.model_revision) == ("main", "master")
    for family in (hf, ms):
        assert family.to_description()["supports_mesh_texture"] is True
        assert family.to_description()["model_ability"] == ["image_to_mesh"]
        assert isinstance(create_three_d_cache_manager(family), Trellis2CacheManager)
    assert hf.to_version_info()["model_file_location"] == str(
        tmp_path / "v2" / "TRELLIS_2-4B--huggingface"
    )
    assert ms.to_version_info()["model_file_location"] == str(
        tmp_path / "v2" / "TRELLIS_2-4B--modelscope"
    )


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_trellis2_native_requires_linux(platform, monkeypatch):
    monkeypatch.setattr(trellis2_engine, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr("xinference.model.utils.has_cuda_device", lambda: True)
    with pytest.raises(ValueError, match="requires Linux and an NVIDIA CUDA GPU"):
        prepare_three_d_model_launch(
            MODEL_NAME,
            "native",
            "modelscope",
            n_worker=1,
            n_gpu=1,
            gpu_idx=None,
            device="cuda",
            request_limits=None,
        )


@pytest.mark.parametrize(
    ("hub", "revision", "pattern_key"),
    [
        ("huggingface", "main", "allow_patterns"),
        ("modelscope", "master", "allow_file_pattern"),
    ],
)
def test_trellis2_downloads_and_recovers_selected_hub(
    hub, revision, pattern_key, tmp_path, monkeypatch
):
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    calls = []
    interruption = True

    def fake_download(download_func, model_name, model_info, repo_id, **kwargs):
        nonlocal interruption
        assert download_func.__module__.startswith(
            "modelscope" if hub == "modelscope" else "huggingface_hub"
        )
        assert kwargs["revision"] == revision
        files = set(kwargs[pattern_key])
        calls.append((repo_id, files))
        if repo_id == DINO_REPO and interruption:
            interruption = False
            raise RuntimeError("Interrupted auxiliary download")
        snapshot = tmp_path / "snapshots" / repo_id
        _write_snapshot(snapshot, files)
        return snapshot

    monkeypatch.setattr("xinference.model.utils.retry_snapshot_download", fake_download)
    manager = create_three_d_cache_manager(match_three_d_model(MODEL_NAME, hub))
    root = Path(manager.get_cache_dir())
    with pytest.raises(RuntimeError, match="Interrupted auxiliary download"):
        manager.cache()
    assert not manager.get_cache_status()
    assert calls == [
        (MAIN_REPO, {"pipeline.json"}),
        (MAIN_REPO, DOWNLOAD_FILES[MAIN_REPO]),
        (DECODER_REPO, DOWNLOAD_FILES[DECODER_REPO]),
        (DINO_REPO, DOWNLOAD_FILES[DINO_REPO]),
    ]

    calls.clear()
    assert manager.cache() == str(root)
    assert calls == [
        (DINO_REPO, DOWNLOAD_FILES[DINO_REPO]),
        (RMBG_REPO, DOWNLOAD_FILES[RMBG_REPO]),
    ]
    args = resolve_pipeline_config(root)["args"]
    for name, stem in MAIN_STEMS.items():
        assert args["models"][name] == str(root / stem)
    assert args["models"]["sparse_structure_decoder"] == str(
        root / "dependencies" / DECODER_REPO / DECODER_STEM
    )
    assert args["image_cond_model"]["args"]["model_name"] == str(
        root / "dependencies" / DINO_REPO
    )
    assert args["rembg_model"]["args"]["model_name"] == str(
        root / "dependencies" / RMBG_REPO
    )
    assert args["default_pipeline_type"] == "1024_cascade"
    assert (root / "dependencies" / RMBG_REPO).is_symlink()
    assert manager.get_cache_status()

    calls.clear()
    assert manager.cache() == str(root)
    assert not calls
    other_hub = "huggingface" if hub == "modelscope" else "modelscope"
    assert not match_three_d_model(MODEL_NAME, other_hub).to_version_info()[
        "cache_status"
    ]

    first_stem = next(iter(MAIN_STEMS.values()))
    (root / f"{first_stem}.safetensors").unlink()
    assert not manager.get_cache_status()
    assert manager.cache() == str(root)
    assert calls == [(MAIN_REPO, DOWNLOAD_FILES[MAIN_REPO])]

    calls.clear()
    (tmp_path / "snapshots" / RMBG_REPO / "birefnet.py").unlink()
    assert not manager.get_cache_status()
    assert manager.cache() == str(root)
    assert calls == [(RMBG_REPO, DOWNLOAD_FILES[RMBG_REPO])]


@pytest.mark.parametrize(
    "reference",
    ["../ckpt", "ckpts/../ckpt", "/tmp/ckpt", "other/repo/ckpts/ckpt"],
)
def test_trellis2_rejects_unsupported_checkpoint_paths(reference, tmp_path):
    config = _pipeline_config()
    config["args"]["models"]["sparse_structure_decoder"] = reference
    (tmp_path / "pipeline.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid TRELLIS.2 checkpoint reference"):
        resolve_pipeline_config(tmp_path)
