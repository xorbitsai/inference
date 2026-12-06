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

from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ... import constants
from ...model.image import BUILTIN_IMAGE_MODELS
from ...model.image.cache_manager import ImageCacheManager
from ...model.image.core import match_diffusion
from ...model.image.ocr.ocr_family import OCR_ENGINES
from ...model.image.sensenova_u1 import get_sensenova_checkpoint_files
from .. import worker as worker_module
from ..cache_tracker import CacheTrackerActor
from ..supervisor import SupervisorActor
from ..worker import WorkerActor


@pytest.mark.asyncio
async def test_ocria_cache_versions_remain_independent_after_worker_restart(
    tmp_path, monkeypatch
):
    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    for name in (
        "get_engine_params_by_name",
        "get_engine_params_by_name_with_virtual_env",
    ):
        monkeypatch.setattr(
            worker_module, name, lambda _kind, model, **_kwargs: OCR_ENGINES[model]
        )

    async def setup_worker(address):
        tracker = CacheTrackerActor()
        tracker_ref = SimpleNamespace(
            **{
                method: AsyncMock(side_effect=getattr(tracker, method))
                for method in (
                    "record_model_version",
                    "update_cache_status",
                    "list_cached_models",
                    "list_deletable_models",
                    "confirm_and_remove_model",
                )
            }
        )
        worker = SimpleNamespace(address=address, _cache_tracker_ref=tracker_ref)
        worker.list_deletable_models = partial(
            WorkerActor.list_deletable_models, worker
        )
        await WorkerActor._record_model_versions_best_effort(worker, tracker_ref)
        return worker, tracker

    names = ("OCRia-1", "OCRia-nano-1")
    worker, tracker = await setup_worker("worker:9978")
    specs = [spec for name in names for spec in BUILTIN_IMAGE_MODELS[name]]
    assert [len(tracker.get_model_versions(name)) for name in names] == [6, 2]
    for name in names:
        assert not await WorkerActor.list_cached_models(worker, name)

    expected = {}
    engines = {"pytorch": "transformers", "ggufv2": "llama.cpp", "onnx": "onnxruntime"}
    for spec in specs:
        quantization = getattr(spec, "quantization", None)
        version = f"{spec.model_name}--{spec.model_hub}--{spec.model_format}"
        if quantization:
            version += f"--{quantization}"
        manager = ImageCacheManager(spec)
        path = Path(manager.get_cache_dir())
        await WorkerActor.update_cache_status(
            worker, spec.model_name, spec.to_version_info()
        )
        assert not tracker.list_deletable_models(version, worker.address)
        path.mkdir(parents=True)
        if spec.model_format == "ggufv2":
            # Both quantizations from the same hub reference the same projector and prompt.
            hub_dir = tmp_path / spec.model_hub
            hub_dir.mkdir(exist_ok=True)
            (
                path / spec.model_file_name_template.format(quantization=quantization)
            ).touch()
            for name in (spec.multimodal_projector, spec.ocr_prompt_file):
                target = hub_dir / name
                target.touch()
                (path / name).symlink_to(target)
        assert manager.get_cache_status()
        await WorkerActor.update_cache_status(
            worker, spec.model_name, spec.to_version_info()
        )
        expected[version] = (spec, manager, path, quantization)

    async def assert_listing(worker, remaining):
        rows = []
        for name in names:
            rows.extend(await WorkerActor.list_cached_models(worker, name))
        assert len(rows) == len(remaining)
        assert {row["model_version"] for row in rows} == set(remaining)
        for row in rows:
            spec, _, path, quantization = expected[row["model_version"]]
            assert row["path"] == str(path)
            assert row["model_hub"] == spec.model_hub
            assert row["model_format"] == spec.model_format
            assert row["quantization"] == quantization
            assert row["model_engine"] == [engines[spec.model_format]]

    assert len(expected) == len({entry[2] for entry in expected.values()}) == 8
    await assert_listing(worker, expected)
    # A fresh tracker must discover all cached files even in the same process.
    restarted, _ = await setup_worker("worker:9980")
    await assert_listing(restarted, expected)

    remaining = set(expected)
    for version, (_, manager, path, _) in expected.items():
        assert str(path) in await restarted.list_deletable_models(version)
        assert await WorkerActor.confirm_and_remove_model(restarted, version)
        assert not manager.get_cache_status()
        assert not await restarted.list_deletable_models(version)
        remaining.remove(version)
        assert all(expected[other][1].get_cache_status() for other in remaining)
        await assert_listing(restarted, remaining)


@pytest.mark.asyncio
async def test_remove_cache_reaches_every_worker_after_a_failure():
    failing = SimpleNamespace(confirm_and_remove_model=AsyncMock(return_value=False))
    healthy = SimpleNamespace(confirm_and_remove_model=AsyncMock(return_value=True))
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._worker_address_to_worker = {"w1:1": failing, "w2:2": healthy}

    assert not await SupervisorActor.confirm_and_remove_model(supervisor, "demo")

    for worker in (failing, healthy):
        worker.confirm_and_remove_model.assert_awaited_once_with(model_version="demo")


@pytest.mark.asyncio
@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize("order", [("Q4_0", "Q8_0"), ("Q8_0", "Q4_0")])
@pytest.mark.parametrize("quantization_to_remove", ["Q4_0", "Q8_0"])
async def test_remove_sensenova_gguf_cache_reclaims_only_selected_weights(
    tmp_path, monkeypatch, hub, order, quantization_to_remove
):
    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr("xinference.model.utils.IS_NEW_HUGGINGFACE_HUB", True)

    if hub == "huggingface":
        hub_root = tmp_path / "huggingface"
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub_root))
        repo = hub_root / "models--sensenova--SenseNova-U1.6-8B-MoT-GGUF"
        snapshot = repo / "snapshots" / "revision"
        blobs = repo / "blobs"
        download_module = "huggingface_hub"
        pattern_key = "allow_patterns"
    else:
        hub_root = tmp_path / "modelscope"
        monkeypatch.setenv("MODELSCOPE_CACHE", str(hub_root))
        snapshot = hub_root / "models" / "SenseNova" / "SenseNova-U1.6-8B-MoT-GGUF"
        blobs = snapshot
        download_module = "modelscope.hub.snapshot_download"
        pattern_key = "allow_file_pattern"

    def download(_model_id, **kwargs):
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        for name in kwargs[pattern_key]:
            file = snapshot / name
            blob = blobs / name
            if not blob.exists():
                blob.write_text(name, encoding="utf-8")
                if file != blob:
                    file.symlink_to(blob)
        return str(snapshot)

    monkeypatch.setattr(import_module(download_module), "snapshot_download", download)

    model_name = "SenseNova-U1.6-8B-MoT-GGUF"
    filenames = {}
    managers = {}
    for quantization in order:
        spec = match_diffusion(model_name, hub, quantization=quantization)
        filenames[quantization] = get_sensenova_checkpoint_files(spec)
        manager = ImageCacheManager(spec)
        manager.cache()
        assert manager.get_cache_status()
        managers[quantization] = manager

    removed = managers[quantization_to_remove]
    removed_weight = blobs / filenames[quantization_to_remove][0]
    tracker = SimpleNamespace(
        list_deletable_models=AsyncMock(return_value=removed.get_cache_dir()),
        confirm_and_remove_model=AsyncMock(),
    )
    worker = SimpleNamespace(_cache_tracker_ref=tracker, address="127.0.0.1:0")
    worker.list_deletable_models = partial(WorkerActor.list_deletable_models, worker)

    for quantization, manager in managers.items():
        assert {p.name for p in Path(manager.get_cache_dir()).iterdir()} == set(
            filenames[quantization]
        )
    assert removed_weight.is_file()
    assert await WorkerActor.confirm_and_remove_model(
        worker, f"{model_name}--{quantization_to_remove}"
    )
    assert not removed.get_cache_status()
    assert not removed_weight.exists()

    remaining = next(q for q in order if q != quantization_to_remove)
    remaining_manager = managers[remaining]
    assert remaining_manager.get_cache_status()
    for name in filenames[remaining]:
        assert (Path(remaining_manager.get_cache_dir()) / name).read_text(
            encoding="utf-8"
        ) == name


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize(
    "order", [("LTX-2.5", "LTX-2.5-Dev"), ("LTX-2.5-Dev", "LTX-2.5")]
)
@pytest.mark.parametrize("variant_to_remove", ["LTX-2.5", "LTX-2.5-Dev"])
async def test_remove_ltx25_cache_reclaims_only_variant_exclusive_weights(
    tmp_path, monkeypatch, hub, order, variant_to_remove
):
    """Two LTX-2.5 variants share the same Hub repo but select different
    weights via ignore_patterns.  Each cache must only contain the files its
    variant selected so that removing one variant reclaims its exclusive
    weights instead of leaving them referenced by the other cache."""
    import os
    import shutil
    from fnmatch import fnmatchcase

    from ...model.video.cache_manager import VideoCacheManager
    from ...model.video.core import match_diffusion

    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr("xinference.model.utils.IS_NEW_HUGGINGFACE_HUB", True)

    if hub == "huggingface":
        hub_root = tmp_path / "huggingface"
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub_root))
        repo_dir = hub_root / "models--Lightricks--LTX-2.5-Diffusers"
        snapshot = repo_dir / "snapshots" / "revision"
        blobs = repo_dir / "blobs"
        download_module = "huggingface_hub"
    else:
        hub_root = tmp_path / "modelscope"
        monkeypatch.setenv("MODELSCOPE_CACHE", str(hub_root))
        snapshot = hub_root / "models" / "Lightricks" / "LTX-2.5-Diffusers"
        blobs = snapshot
        download_module = "modelscope.hub.snapshot_download"

    shared_files = [
        "model_index.json",
        "scheduler/scheduling_flow_tex0.json",
        "tokenizer/tokenizer_config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors",
    ]
    distilled_only = [
        "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00003-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00004-of-00004.safetensors",
    ]
    dev_only = [
        "transformer_full/diffusion_pytorch_model-00001-of-00004.safetensors",
        "transformer_full/diffusion_pytorch_model-00002-of-00004.safetensors",
        "transformer_full/diffusion_pytorch_model-00003-of-00004.safetensors",
        "transformer_full/diffusion_pytorch_model-00004-of-00004.safetensors",
    ]
    all_files = shared_files + distilled_only + dev_only

    def _ensure_file(name):
        """Create the file in the shared snapshot and its blob."""
        file = snapshot / name
        blob = blobs / name
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            blob.write_text(name, encoding="utf-8")
        # When blobs and snapshot share the same directory (ModelScope), the
        # blob write already created the file and no link is needed.
        if file == blob:
            return
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists() or file.is_symlink():
            file.unlink()
        try:
            file.symlink_to(blob)
        except OSError:
            shutil.copy2(str(blob), str(file))

    def download(_repo_id, **kwargs):
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        # Create ALL files in the shared snapshot, simulating what happens
        # when both variants download from the same Hub repo.
        for name in all_files:
            _ensure_file(name)
        return str(snapshot)

    monkeypatch.setattr(import_module(download_module), "snapshot_download", download)

    managers = {}
    expected_files = {}
    for model_name in order:
        spec = match_diffusion(model_name, hub)
        manager = VideoCacheManager(spec)
        manager.cache()
        assert manager.get_cache_status()
        managers[model_name] = manager
        ignore = (spec.cache_config or {}).get("ignore_patterns", [])
        expected_files[model_name] = {
            f
            for f in all_files
            if not any(fnmatchcase(Path(f).as_posix(), pat) for pat in ignore)
        }

    # Each cache should only contain its variant's selected files (plus the
    # internal cache source manifest, which is not a model file).
    for model_name, manager in managers.items():
        cache_dir = Path(manager.get_cache_dir())
        cache_files = set()
        for p in cache_dir.rglob("*"):
            if p.is_file() or p.is_symlink():
                rel = p.relative_to(cache_dir).as_posix()
                if rel == "__cache_source_paths.json":
                    continue
                cache_files.add(rel)
        assert cache_files == expected_files[model_name], (
            f"{model_name} cache mismatch: "
            f"got {sorted(cache_files)}, "
            f"expected {sorted(expected_files[model_name])}"
        )

    # Remove one variant and verify its exclusive weights are reclaimed.
    removed = managers[variant_to_remove]
    removed_exclusive = distilled_only if variant_to_remove == "LTX-2.5" else dev_only
    removed_blobs = [blobs / name for name in removed_exclusive]

    tracker = SimpleNamespace(
        list_deletable_models=AsyncMock(return_value=removed.get_cache_dir()),
        confirm_and_remove_model=AsyncMock(),
    )
    worker = SimpleNamespace(_cache_tracker_ref=tracker, address="127.0.0.1:0")
    worker.list_deletable_models = partial(WorkerActor.list_deletable_models, worker)

    for blob in removed_blobs:
        assert blob.is_file()

    assert await WorkerActor.confirm_and_remove_model(worker, variant_to_remove)
    assert not removed.get_cache_status()

    # The removed variant's exclusive weights should be reclaimed because no
    # other cache references them. On Windows, symlinks fall back to copies and
    # the manifest paths may not resolve to managed Hub roots, so skip the blob
    # check there. On Linux CI, symlinks resolve correctly and the blobs are
    # deleted.
    if os.name != "nt":
        for blob in removed_blobs:
            assert not blob.exists(), f"{blob} should have been reclaimed"
    else:
        # On Windows, at least verify the cache directory was removed.
        assert not Path(removed.get_cache_dir()).exists()

    # The remaining variant's cache should still work.
    remaining_name = next(n for n in order if n != variant_to_remove)
    remaining_manager = managers[remaining_name]
    assert remaining_manager.get_cache_status()
    for name in expected_files[remaining_name]:
        path = Path(remaining_manager.get_cache_dir()) / name
        assert path.exists(), f"{name} missing from remaining cache"
