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
import inspect
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, List, Literal, Optional, Type, Union
from unittest.mock import Mock, patch

import pytest

from xinference._model_catalog import load_model_catalog

from ...utils import (
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
)
from ..batching.config import ImageBatchingConfig
from ..cache_manager import ImageCacheManager
from ..core import (
    BUILTIN_IMAGE_MODELS,
    IMAGE_MODEL_DESCRIPTIONS,
    ImageModelFamilyV2,
    create_image_model_instance,
    create_ocr_model_instance,
    get_image_model_descriptions,
    match_diffusion,
)
from ..engine import DiffusersImageModel, Ideogram46DiffusersImageModel
from ..engine_family import IMAGE_ENGINES
from ..ocr.ocr_family import OCR_ENGINES
from ..utils import IDEOGRAM46_MODEL_NAME
from .test_minimax_h3 import launch_worker as launch_worker


@pytest.mark.parametrize(
    "hub,revision", [("huggingface", "main"), ("modelscope", "master")]
)
@pytest.mark.parametrize(
    "quantization,suffix", [("BF16", ""), ("FP8", "-fp8"), ("NF4", "-nf4")]
)
def test_ideogram46_selects_checkpoint_and_engine(
    hub, revision, quantization, suffix, monkeypatch
):
    monkeypatch.setattr(
        subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0))
    )
    spec = match_diffusion(IDEOGRAM46_MODEL_NAME, hub, quantization=quantization)
    assert spec.model_id == f"ideogram-ai/Ideogram-4.6-dev{suffix}"
    assert spec.model_revision == revision
    assert spec.model_hub == hub
    assert spec.model_ability == ["text2image", "image2image"]
    assert spec.virtualenv is not None
    assert 'diffusers==0.43.0 ; #engine# == "diffusers"' in spec.virtualenv.packages
    assert all("git+" not in package for package in spec.virtualenv.packages)
    engine_specs = IMAGE_ENGINES[IDEOGRAM46_MODEL_NAME]
    assert set(engine_specs) == {"diffusers"}
    assert {entry["quantization"] for entry in engine_specs["diffusers"]} == {
        "BF16",
        "FP8",
        "NF4",
    }
    assert len(engine_specs["diffusers"]) == 3

    model = create_image_model_instance(
        model_uid="ideogram46-test",
        model_name=IDEOGRAM46_MODEL_NAME,
        model_path="/local/ideogram46",
        download_hub=hub,
        quantization=quantization,
        enable_virtual_env=False,
    )
    assert isinstance(model, Ideogram46DiffusersImageModel)
    assert model.model_family.quantization == quantization
    assert model.model_family.model_id == spec.model_id


@pytest.mark.parametrize(
    ("model_format", "quantization"),
    [("DIFFUSERS", "fp8"), ("Diffusers", "FP8"), ("diffusers", "FP8"), (None, "fp8")],
)
def test_create_image_model_matches_format_and_quantization_case_insensitively(
    monkeypatch, model_format, quantization
):
    monkeypatch.setattr(
        subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0))
    )
    model = create_image_model_instance(
        model_uid="ideogram46-case-test",
        model_name=IDEOGRAM46_MODEL_NAME,
        model_engine="diffusers",
        model_path="/local/ideogram46",
        download_hub="huggingface",
        model_format=model_format,
        quantization=quantization,
        enable_virtual_env=False,
    )
    assert isinstance(model, Ideogram46DiffusersImageModel)
    assert model.model_family.quantization == "FP8"
    assert model.model_family.model_id == "ideogram-ai/Ideogram-4.6-dev-fp8"


@pytest.mark.parametrize(
    ("model_format", "quantization", "message"),
    [
        ("PYTORCH", "FP8", "cannot be run on engine"),
        ("DIFFUSERS", "int8", "does not support quantization"),
    ],
)
def test_image_model_still_rejects_unsupported_format_or_quantization(
    monkeypatch, model_format, quantization, message
):
    monkeypatch.setattr(
        subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0))
    )
    with patch.object(ImageCacheManager, "cache") as cache:
        with pytest.raises(ValueError, match=message):
            create_image_model_instance(
                model_uid="ideogram46-case-test",
                model_name=IDEOGRAM46_MODEL_NAME,
                model_engine="diffusers",
                download_hub="huggingface",
                model_format=model_format,
                quantization=quantization,
                enable_virtual_env=False,
            )
    cache.assert_not_called()


@pytest.mark.parametrize("quantization", [None, "BF16"])
def test_ideogram46_bf16_missing_diffusers_fails_before_cache(
    monkeypatch, quantization
):
    cache = Mock()
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(
            return_value=SimpleNamespace(
                returncode=1, stderr="ModuleNotFoundError: No module named 'diffusers'"
            )
        ),
    )
    with pytest.raises(ValueError, match="BF16.*No module named 'diffusers'"):
        create_image_model_instance(
            "ideogram46-test",
            IDEOGRAM46_MODEL_NAME,
            quantization=quantization,
            enable_virtual_env=False,
        )
    cache.assert_not_called()


@pytest.mark.parametrize("quantization", [None, "BF16", "FP8", "NF4"])
@pytest.mark.asyncio
async def test_ideogram46_worker_preflights_only_bf16_in_the_model_environment(
    monkeypatch, launch_worker, quantization
):
    from ....core.worker import WorkerActor

    probe = Mock(
        return_value=SimpleNamespace(
            returncode=1, stderr="ImportError: cannot import name 'AutoencoderKLFlux2'"
        )
    )
    monkeypatch.setattr(subprocess, "run", probe)
    worker = launch_worker
    worker._download_model_files.side_effect = RuntimeError("download started")
    is_bf16 = quantization in (None, "BF16")
    with pytest.raises(
        ValueError if is_bf16 else RuntimeError,
        match="BF16.*AutoencoderKLFlux2" if is_bf16 else "download started",
    ):
        await inspect.unwrap(WorkerActor.launch_builtin_model)(
            worker,
            model_uid="ideogram46-test",
            model_name=IDEOGRAM46_MODEL_NAME,
            model_size_in_billions=None,
            model_format="diffusers",
            quantization=quantization,
            model_engine="diffusers",
            model_type="image",
            n_gpu=None,
            download_hub="modelscope",
            enable_virtual_env=True,
        )
    if is_bf16:
        probe.assert_called_once()
        assert probe.call_args.args[0][0] == "/model-env/bin/python"
        assert probe.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3"
        worker._prepare_virtual_env.assert_called_once()
        worker._download_model_files.assert_not_called()
    else:
        probe.assert_not_called()
        worker._download_model_files.assert_awaited_once()


@pytest.fixture
def ideogram46_discovery_cache(request):
    clear_runtime_cache = (
        Ideogram46DiffusersImageModel._bf16_discovery_failure.cache_clear
    )
    clear_runtime_cache()
    request.addfinalizer(clear_runtime_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("actor_type", ["worker", "supervisor"])
async def test_ideogram46_engine_discovery_keeps_actor_loop_responsive(
    monkeypatch, ideogram46_discovery_cache, actor_type
):
    from ....core.supervisor import SupervisorActor
    from ....core.worker import WorkerActor

    monkeypatch.setattr(
        Ideogram46DiffusersImageModel, "check_lib", Mock(return_value=True)
    )
    loop = asyncio.get_running_loop()
    release_probe = Event()

    def wait_for_loop(command, **kwargs):
        # A cold probe can finish only after the actor loop runs this callback.
        loop.call_soon_threadsafe(release_probe.set)
        assert release_probe.wait(timeout=5), "BF16 probe blocked the actor event loop"
        return subprocess.CompletedProcess(command, 0)

    probe = Mock(side_effect=wait_for_loop)
    monkeypatch.setattr(subprocess, "run", probe)
    if actor_type == "worker":
        actor = WorkerActor.__new__(WorkerActor)
    else:
        actor = SupervisorActor.__new__(SupervisorActor)
        actor._worker_address_to_worker = {}

    result = await actor.query_engines_by_model_name(
        IDEOGRAM46_MODEL_NAME, model_type="image", enable_virtual_env=False
    )

    probe.assert_called_once()
    assert {entry["quantization"] for entry in result["diffusers"]} == {
        "BF16",
        "FP8",
        "NF4",
    }


@pytest.mark.asyncio
async def test_ideogram46_concurrent_engine_discovery_probes_once(
    monkeypatch, ideogram46_discovery_cache
):
    monkeypatch.setattr(
        Ideogram46DiffusersImageModel, "check_lib", Mock(return_value=True)
    )
    lock = Ideogram46DiffusersImageModel._bf16_discovery_lock
    waiting_for_probe = Event()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                waiting_for_probe.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def wait_for_second_lookup(command, **kwargs):
        # Keep the cache cold until another lookup tries to use the same entry.
        assert waiting_for_probe.wait(timeout=5), "Concurrent BF16 lookup did not wait"
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        Ideogram46DiffusersImageModel, "_bf16_discovery_lock", ObservedLock()
    )
    probe = Mock(side_effect=wait_for_second_lookup)
    monkeypatch.setattr(subprocess, "run", probe)
    discover = partial(
        get_engine_params_by_name,
        "image",
        IDEOGRAM46_MODEL_NAME,
        enable_virtual_env=False,
    )

    first, second = await asyncio.gather(
        asyncio.to_thread(discover), asyncio.to_thread(discover)
    )

    assert first == second
    probe.assert_called_once()


@pytest.mark.parametrize(
    "discover", [get_engine_params_by_name, get_engine_params_by_name_with_virtual_env]
)
@pytest.mark.parametrize("returncode", [0, 1], ids=["compatible", "incompatible"])
def test_ideogram46_engine_discovery_checks_only_bf16_runtime(
    monkeypatch, ideogram46_discovery_cache, discover, returncode
):
    monkeypatch.setattr(
        Ideogram46DiffusersImageModel, "check_lib", Mock(return_value=True)
    )
    probe = Mock(
        return_value=SimpleNamespace(
            returncode=returncode,
            stderr="ImportError: cannot import name 'AutoencoderKLFlux2'",
        )
    )
    monkeypatch.setattr(subprocess, "run", probe)
    expected = {"BF16", "FP8", "NF4"}

    virtualenv = get_engine_params_by_name_with_virtual_env(
        "image", IDEOGRAM46_MODEL_NAME, enable_virtual_env=True
    )
    assert {entry["quantization"] for entry in virtualenv["diffusers"]} == expected
    probe.assert_not_called()

    discovered = discover("image", IDEOGRAM46_MODEL_NAME, enable_virtual_env=False)
    entries = discovered["diffusers"]
    available = {entry["quantization"] for entry in entries}
    if returncode:
        assert available == {"FP8", "NF4"}
        for entry in entries:
            reason = entry["unavailable_quantizations"]["BF16"]
            assert "BF16" in reason
            assert "AutoencoderKLFlux2" in reason
    else:
        assert available == expected
        assert all("unavailable_quantizations" not in entry for entry in entries)

    assert (
        discover("image", IDEOGRAM46_MODEL_NAME, enable_virtual_env=False) == discovered
    )
    assert probe.call_count == 1
    assert {
        entry["quantization"]
        for entry in IMAGE_ENGINES[IDEOGRAM46_MODEL_NAME]["diffusers"]
    } == expected


@pytest.mark.parametrize(
    "error", [OSError("interpreter busy"), subprocess.TimeoutExpired("python", 60)]
)
def test_ideogram46_engine_discovery_retries_transient_probe_error(
    monkeypatch, ideogram46_discovery_cache, error
):
    monkeypatch.setattr(
        Ideogram46DiffusersImageModel, "check_lib", Mock(return_value=True)
    )
    probe = Mock(side_effect=[error, SimpleNamespace(returncode=0)])
    monkeypatch.setattr(subprocess, "run", probe)
    discover = partial(
        get_engine_params_by_name,
        "image",
        IDEOGRAM46_MODEL_NAME,
        enable_virtual_env=False,
    )

    unavailable = discover()["diffusers"]
    assert {entry["quantization"] for entry in unavailable} == {"FP8", "NF4"}
    assert str(error) in unavailable[0]["unavailable_quantizations"]["BF16"]
    assert {entry["quantization"] for entry in discover()["diffusers"]} == {
        "BF16",
        "FP8",
        "NF4",
    }
    assert probe.call_count == 2


def test_ideogram46_default_precision_and_cache_identity(tmp_path, monkeypatch):
    from .... import constants

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    for hub in ("huggingface", "modelscope"):
        assert match_diffusion(IDEOGRAM46_MODEL_NAME, hub).quantization == "BF16"
    with pytest.raises(ValueError, match="does not support quantization"):
        match_diffusion(IDEOGRAM46_MODEL_NAME, quantization="INT8")

    installed = match_diffusion(IDEOGRAM46_MODEL_NAME, "modelscope", quantization="FP8")
    present = ImageCacheManager(installed).get_cache_dir()
    Path(present).mkdir(parents=True)
    versions = get_image_model_descriptions()[IDEOGRAM46_MODEL_NAME]
    assert len({info["model_version"] for info in versions}) == 6
    assert len({info["model_file_location"] for info in versions}) == 6
    assert {
        info["model_file_location"] for info in versions if info["cache_status"]
    } == {present}


@pytest.mark.parametrize("controlnet", [None, []], ids=["absent", "empty"])
def test_plain_image_version_omits_controlnet(
    controlnet: Optional[List[ImageModelFamilyV2]],
) -> None:
    spec = match_diffusion("cogview4", "huggingface").copy(
        update={"controlnet": controlnet}
    )
    [version] = spec.to_version_info()
    assert "controlnet" not in version


@pytest.mark.parametrize(
    "model_name,controlnets",
    [
        ("stable-diffusion-xl-base-1.0", ["canny", "depth", "zoe-depth"]),
        (
            "stable-diffusion-v1.5",
            ["canny", "hed", "mlsd", "normal", "openpose", "scribble", "seg"],
        ),
    ],
)
def test_image_versions_keep_registered_controlnets(
    model_name: str, controlnets: List[str]
) -> None:
    spec = match_diffusion(model_name, "huggingface")
    assert sorted(
        (version["model_version"], version["controlnet"])
        for version in spec.to_version_info()
    ) == [(f"{model_name}--{name}", name) for name in sorted(controlnets)]


@pytest.mark.parametrize(
    "downloaded_metadata",
    [{}, {"updated_at": None}, {"updated_at": 1_800_000_000}],
    ids=["missing", "null", "timestamped"],
)
def test_register_builtin_model_keeps_image_without_timestamp(
    tmp_path, monkeypatch, downloaded_metadata
):
    import xinference.model.image as image_module

    from .... import constants

    monkeypatch.setattr(image_module, "XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path))

    model_name = "MiniCPM-OCR-1.0"
    spec_path = os.path.join(os.path.dirname(__file__), "..", "models")
    bundled_entry = next(
        entry
        for entry in load_model_catalog(spec_path)
        if entry["model_name"] == model_name
    )
    assert "updated_at" not in bundled_entry
    downloaded_entry = {
        **bundled_entry,
        **downloaded_metadata,
        "model_specs": bundled_entry["model_specs"][:1],
    }
    catalog_dir = tmp_path / "v2" / "builtin" / "image"
    catalog_dir.mkdir(parents=True)
    (catalog_dir / "image_models.json").write_text(
        json.dumps([downloaded_entry]), encoding="utf-8"
    )

    image_module.register_builtin_model()

    active = BUILTIN_IMAGE_MODELS[model_name]
    assert all(spec.is_builtin for spec in active)
    assert {spec.model_format for spec in active} == {"pytorch", "ggufv2"}


def test_register_builtin_model_prunes_stale_derived_entries_on_catalog_removal(
    tmp_path, monkeypatch
):
    # Downloaded-only models still in IMAGE_ENGINES/OCR_ENGINES or
    # IMAGE_MODEL_DESCRIPTIONS after they drop out of a later catalog refresh
    # keep advertising a launch config or description, even though
    # BUILTIN_IMAGE_MODELS (the table they derive from) no longer has them.
    import xinference.model.image as image_module

    from .... import constants
    from .. import register_builtin_model

    # has_downloaded_models()/load_downloaded_models() read the module-level
    # XINFERENCE_MODEL_DIR bound at import time, not a fresh lookup, so both
    # bindings need patching (same shape as the rerank regression test).
    monkeypatch.setattr(image_module, "XINFERENCE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path))

    spec_path = os.path.join(os.path.dirname(__file__), "..", "models")
    raw_entry = load_model_catalog(spec_path)[0]
    downloaded_only = dict(raw_entry)
    downloaded_only["model_name"] = "downloaded-only-catalog-removal-test"

    raw_ocr_entry = next(
        entry
        for entry in load_model_catalog(spec_path)
        if entry["model_name"] == "PaddleOCR-VL"
    )
    downloaded_only_ocr = dict(raw_ocr_entry)
    downloaded_only_ocr["model_name"] = "PaddleOCR-VL-catalog-removal-test"

    builtin_dir = os.path.join(str(tmp_path), "v2", "builtin", "image")
    os.makedirs(builtin_dir, exist_ok=True)
    catalog_path = os.path.join(builtin_dir, "image_models.json")
    with open(catalog_path, "w") as f:
        json.dump([downloaded_only, downloaded_only_ocr], f)

    register_builtin_model()
    assert "downloaded-only-catalog-removal-test" in BUILTIN_IMAGE_MODELS
    assert "downloaded-only-catalog-removal-test" in IMAGE_ENGINES
    assert "downloaded-only-catalog-removal-test" in IMAGE_MODEL_DESCRIPTIONS
    assert "PaddleOCR-VL-catalog-removal-test" in BUILTIN_IMAGE_MODELS
    assert "PaddleOCR-VL-catalog-removal-test" in OCR_ENGINES
    assert "PaddleOCR-VL-catalog-removal-test" in IMAGE_MODEL_DESCRIPTIONS

    baseline_image_entries = sum(
        len(entries)
        for entries in IMAGE_ENGINES["downloaded-only-catalog-removal-test"].values()
    )
    baseline_ocr_entries = sum(
        len(entries)
        for entries in OCR_ENGINES["PaddleOCR-VL-catalog-removal-test"].values()
    )
    register_builtin_model()
    assert (
        sum(
            len(entries)
            for entries in IMAGE_ENGINES[
                "downloaded-only-catalog-removal-test"
            ].values()
        )
        == baseline_image_entries
    )
    assert (
        sum(
            len(entries)
            for entries in OCR_ENGINES["PaddleOCR-VL-catalog-removal-test"].values()
        )
        == baseline_ocr_entries
    )

    # A later refresh's catalog no longer lists the model (removed upstream).
    with open(catalog_path, "w") as f:
        json.dump([], f)

    register_builtin_model()
    assert "downloaded-only-catalog-removal-test" not in BUILTIN_IMAGE_MODELS
    assert "downloaded-only-catalog-removal-test" not in IMAGE_ENGINES
    assert "downloaded-only-catalog-removal-test" not in IMAGE_MODEL_DESCRIPTIONS
    assert "PaddleOCR-VL-catalog-removal-test" not in BUILTIN_IMAGE_MODELS
    assert "PaddleOCR-VL-catalog-removal-test" not in OCR_ENGINES
    assert "PaddleOCR-VL-catalog-removal-test" not in IMAGE_MODEL_DESCRIPTIONS


@pytest.mark.parametrize(
    "controlnet,expected_names",
    [
        pytest.param("canny", ["canny"], id="scalar"),
        pytest.param(["canny"], ["canny"], id="singleton-list"),
        pytest.param(["canny", "mlsd"], ["canny", "mlsd"], id="multiple-list"),
    ],
)
def test_create_image_model_instance_accepts_controlnet(
    monkeypatch: pytest.MonkeyPatch,
    controlnet: Union[str, List[str]],
    expected_names: List[str],
) -> None:
    from ..cache_manager import ImageCacheManager
    from ..core import create_image_model_instance

    model_name = "stable-diffusion-v1.5"
    cached_names: List[str] = []

    class CacheReached(Exception):
        pass

    def fake_cache(cache_manager: ImageCacheManager) -> str:
        name = cache_manager._model_family.model_name
        cached_names.append(name)
        if name == model_name:
            raise CacheReached
        return f"/cache/{name}"

    monkeypatch.setattr(ImageCacheManager, "cache", fake_cache)
    with pytest.raises(CacheReached):
        create_image_model_instance(
            "test", model_name, controlnet=controlnet, enable_virtual_env=False
        )
    assert cached_names == expected_names + [model_name]


def test_empty_local_controlnet_map_omits_pipeline_argument(tmp_path: Path) -> None:
    model = create_image_model_instance(
        "empty-controlnet",
        "stable-diffusion-v1.5",
        model_path=str(tmp_path),
        controlnet={},
        enable_virtual_env=False,
    )
    assert isinstance(model, DiffusersImageModel)
    assert "controlnet" not in model._kwargs


@pytest.mark.parametrize(
    "controlnet,message",
    [
        pytest.param(
            ["canny", "canny"],
            "controlnet should be a list of unique str.",
            id="duplicates",
        ),
        pytest.param(
            ["unknown"],
            "controlnet `unknown` is not supported for model `stable-diffusion-v1.5`.",
            id="unknown-list",
        ),
        pytest.param(
            "unknown",
            "controlnet `unknown` is not supported for model `stable-diffusion-v1.5`.",
            id="unknown-scalar",
        ),
    ],
)
def test_create_image_model_instance_rejects_invalid_controlnet(
    monkeypatch: pytest.MonkeyPatch,
    controlnet: Union[str, List[str]],
    message: str,
) -> None:
    from ..cache_manager import ImageCacheManager
    from ..core import create_image_model_instance

    cache = Mock(side_effect=AssertionError("Invalid controlnet reached caching"))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    with pytest.raises(ValueError) as exc_info:
        create_image_model_instance(
            "test",
            "stable-diffusion-v1.5",
            controlnet=controlnet,
            enable_virtual_env=False,
        )
    assert str(exc_info.value) == message
    cache.assert_not_called()


_CANNY_REPOS = {
    "stable-diffusion-v1.5": "lllyasviel/sd-controlnet-canny",
    "stable-diffusion-xl-base-1.0": "diffusers/controlnet-canny-sdxl-1.0",
}


@pytest.fixture
def controlnet_cache_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from .... import constants
    from ...cache_manager import CacheManager

    cache_root = tmp_path / "cache"
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(CacheManager, "is_initialized", False)
    return cache_root


@pytest.fixture(params=[False, True], ids=["local-dir", "shared-snapshot"])
def fake_controlnet_cache(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    controlnet_cache_root: Path,
) -> Path:
    import huggingface_hub

    from ... import utils as model_utils

    monkeypatch.setattr(model_utils, "IS_NEW_HUGGINGFACE_HUB", request.param)

    def snapshot_download(
        repo_id: str, *, revision: str, local_dir: Optional[str] = None, **kwargs
    ) -> str:
        path = Path(local_dir) if local_dir else tmp_path / "hub" / repo_id / revision
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            json.dumps({"snapshot_of": repo_id, "revision": revision}), encoding="utf-8"
        )
        return str(path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return controlnet_cache_root


def _launch_canny(
    model_name: str,
    model_path: Path,
    *,
    download_hub: Literal["huggingface", "modelscope"] = "huggingface",
) -> Path:
    model = create_image_model_instance(
        model_name,
        model_name,
        model_path=str(model_path),
        download_hub=download_hub,
        controlnet="canny",
        enable_virtual_env=False,
    )
    assert isinstance(model, DiffusersImageModel)
    assert model._model_spec is not None
    assert model._model_spec.model_hub == download_hub
    public_name, controlnet_path = model._kwargs["controlnet"]
    assert public_name == "canny"
    return Path(controlnet_path)


@pytest.mark.parametrize(
    "order",
    [
        pytest.param(tuple(_CANNY_REPOS), id="sd15-then-sdxl"),
        pytest.param(tuple(reversed(_CANNY_REPOS)), id="sdxl-then-sd15"),
    ],
)
def test_create_image_model_instance_caches_the_selected_canny(
    fake_controlnet_cache: Path, tmp_path: Path, order: tuple[str, str]
) -> None:
    paths = {name: _launch_canny(name, tmp_path) for name in order}
    for model_name, path in paths.items():
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        assert config["snapshot_of"] == _CANNY_REPOS[model_name]
        assert _launch_canny(model_name, tmp_path, download_hub="modelscope") == path


@pytest.mark.parametrize("model_name", _CANNY_REPOS, ids=["sd15", "sdxl"])
def test_create_image_model_instance_ignores_the_legacy_canny_cache(
    fake_controlnet_cache: Path, tmp_path: Path, model_name: str
) -> None:
    repo_id = _CANNY_REPOS[model_name]
    other_repo = next(repo for repo in _CANNY_REPOS.values() if repo != repo_id)
    legacy_config = fake_controlnet_cache / "v2" / "canny" / "config.json"
    legacy_config.parent.mkdir(parents=True)
    legacy_contents = json.dumps({"snapshot_of": other_repo})
    legacy_config.write_text(legacy_contents, encoding="utf-8")

    path = _launch_canny(model_name, tmp_path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert config["snapshot_of"] == repo_id
    assert legacy_config.read_text(encoding="utf-8") == legacy_contents


@pytest.fixture
def offline_legacy_canny(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, controlnet_cache_root: Path
) -> Path:
    from huggingface_hub import constants as hub_constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "empty-hub"))
    legacy_dir = controlnet_cache_root / "v2" / "canny"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"stub")
    return legacy_dir


def test_create_image_model_instance_loads_local_canny_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    offline_legacy_canny: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import huggingface_hub

    (offline_legacy_canny / "config.json").write_text(
        '{"cross_attention_dim": 768}', encoding="utf-8"
    )
    base = tmp_path / "base"
    base.mkdir()
    (base / "model_index.json").write_text("{}", encoding="utf-8")

    snapshot_download = Mock(side_effect=AssertionError("Unexpected Hub download"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    load_controlnet = Mock()
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            ControlNetModel=SimpleNamespace(from_pretrained=load_controlnet),
            AutoPipelineForText2Image=SimpleNamespace(from_pretrained=Mock()),
        ),
    )
    model = create_image_model_instance(
        "offline-canny",
        "stable-diffusion-v1.5",
        model_path=str(base),
        download_hub="huggingface",
        device="cpu",
        enable_virtual_env=False,
        controlnet={"canny": str(offline_legacy_canny)},
    )
    assert isinstance(model, DiffusersImageModel)
    model.load()

    load_controlnet.assert_called_once_with(
        str(offline_legacy_canny), torch_dtype=model._torch_dtype
    )
    snapshot_download.assert_not_called()
    assert "Ignoring legacy ControlNet cache" not in caplog.text


def test_create_image_model_instance_skips_legacy_canny_offline(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    offline_legacy_canny: Path,
) -> None:
    import huggingface_hub
    from huggingface_hub.utils import LocalEntryNotFoundError

    config = offline_legacy_canny / "config.json"
    contents = '{"cross_attention_dim": 2048}'
    config.write_text(contents, encoding="utf-8")
    snapshot_download = Mock(
        wraps=partial(
            huggingface_hub.snapshot_download,
            local_files_only=True,
            cache_dir=str(tmp_path / "empty-hub"),
        )
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    with pytest.raises(RuntimeError, match="Failed to download model 'canny'") as exc:
        _launch_canny("stable-diffusion-v1.5", tmp_path)

    assert isinstance(exc.value.__cause__, LocalEntryNotFoundError)
    assert snapshot_download.call_args.args == (_CANNY_REPOS["stable-diffusion-v1.5"],)
    family = match_diffusion("stable-diffusion-v1.5", "huggingface")
    canny = next(cn for cn in family.controlnet or [] if cn.model_name == "canny")
    assert snapshot_download.call_args.kwargs["revision"] == canny.model_revision
    assert config.read_text(encoding="utf-8") == contents
    warning = f"Ignoring legacy ControlNet cache {offline_legacy_canny}"
    assert sum(warning in message for message in caplog.messages) == 1


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize("model_path", [None, "/mine/model"])
@pytest.mark.parametrize(
    "model_name,error,message",
    [
        pytest.param(
            "stable-diffusion-v1.5",
            NotImplementedError,
            "stable-diffusion-v1.5 does not support GGUF quantization",
            id="model-without-gguf",
        ),
        pytest.param(
            "Qwen-Image",
            ValueError,
            "Cannot support quantization not-a-quantization, available quantizations: "
            "['BF16', 'Q3_K_M', 'Q3_K_S', 'Q4_0', 'Q4_1', 'Q4_K_M', 'Q4_K_S', "
            "'Q5_0', 'Q5_1', 'Q5_K_M', 'Q5_K_S', 'Q6_K', 'Q8_0']",
            id="unknown-quantization",
        ),
    ],
)
def test_create_image_model_instance_rejects_invalid_gguf_before_cache(
    monkeypatch: pytest.MonkeyPatch,
    enable_virtual_env: bool,
    model_path: Optional[str],
    model_name: str,
    error: Type[Exception],
    message: str,
) -> None:
    cache = Mock(side_effect=AssertionError("Invalid GGUF selection reached caching"))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    monkeypatch.setattr(ImageCacheManager, "cache_gguf", cache)
    with pytest.raises(error) as exc_info:
        create_image_model_instance(
            "test",
            model_name,
            model_path=model_path,
            gguf_quantization="not-a-quantization",
            enable_virtual_env=enable_virtual_env,
        )
    assert str(exc_info.value) == message
    cache.assert_not_called()


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize("model_path", [None, "/mine/model"])
@pytest.mark.parametrize("gguf_model_path", [None, "/mine/model.gguf"])
def test_create_image_model_instance_still_caches_the_model_then_gguf(
    monkeypatch: pytest.MonkeyPatch,
    enable_virtual_env: bool,
    model_path: Optional[str],
    gguf_model_path: Optional[str],
) -> None:
    calls: List[str] = []

    def fake_cache(manager: ImageCacheManager) -> str:
        calls.append("model")
        return "/cache/model"

    def fake_cache_gguf(manager: ImageCacheManager, quantization: str) -> str:
        calls.append("gguf " + quantization)
        return "/cache/model.gguf"

    monkeypatch.setattr(ImageCacheManager, "cache", fake_cache)
    monkeypatch.setattr(ImageCacheManager, "cache_gguf", fake_cache_gguf)
    model = create_image_model_instance(
        "test",
        "stable-diffusion-v1.5" if gguf_model_path else "Qwen-Image",
        model_path=model_path,
        gguf_quantization="not-a-quantization" if gguf_model_path else "Q4_0",
        gguf_model_path=gguf_model_path,
        enable_virtual_env=enable_virtual_env,
    )
    assert isinstance(model, DiffusersImageModel)
    assert model._model_path == (model_path or "/cache/model")
    expected_calls = [] if model_path else ["model"]
    if not gguf_model_path:
        expected_calls.append("gguf Q4_0")
    assert calls == expected_calls
    assert model._gguf_model_path == (gguf_model_path or "/cache/model.gguf")


@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_create_ocr_model_instance_rejects_invalid_engine_before_cache(
    monkeypatch: pytest.MonkeyPatch, enable_virtual_env: bool
) -> None:
    cache = Mock(side_effect=AssertionError("An invalid OCR engine reached caching"))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    monkeypatch.setattr(ImageCacheManager, "cache_ocr_gguf", cache)
    with pytest.raises(ValueError) as exc_info:
        create_ocr_model_instance(
            "test",
            match_diffusion("GOT-OCR2_0", "huggingface"),
            model_engine="not-an-engine",
            enable_virtual_env=enable_virtual_env,
        )
    assert str(exc_info.value) == (
        "Model GOT-OCR2_0 cannot be run on engine not-an-engine."
    )
    cache.assert_not_called()


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize("model_engine", [None, "transformers"])
@pytest.mark.parametrize("model_path", [None, "/mine/ocr"])
def test_create_ocr_model_instance_caches_only_without_model_path(
    monkeypatch: pytest.MonkeyPatch,
    enable_virtual_env: bool,
    model_engine: Optional[str],
    model_path: Optional[str],
) -> None:
    from ..ocr.got_ocr2 import GotOCR2Model

    cache = Mock(return_value="/cache/ocr")
    gguf_cache = Mock(side_effect=AssertionError("Unexpected GGUF caching"))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    monkeypatch.setattr(ImageCacheManager, "cache_ocr_gguf", gguf_cache)
    model = create_ocr_model_instance(
        "test",
        match_diffusion("GOT-OCR2_0", "huggingface"),
        model_engine=model_engine,
        model_path=model_path,
        enable_virtual_env=enable_virtual_env,
    )
    assert isinstance(model, GotOCR2Model)
    assert model._model_path == (model_path or "/cache/ocr")
    assert model.model_family is not None
    assert model.model_family.model_engine == "transformers"
    if model_path:
        cache.assert_not_called()
    else:
        cache.assert_called_once_with()
    gguf_cache.assert_not_called()


@pytest.mark.parametrize(
    "model_name,key,value,message",
    [
        ("sd-turbo", "batching_max_size", 0, "must be >= 1, got 0"),
        ("Fibo-2.0-dev", "batching_delay_ms", -1, "must be >= 0.0, got -1.0"),
        (
            "MOSS-Image-SFT",
            "enable_image_batching",
            "maybe",
            "must be a boolean, got 'maybe'",
        ),
    ],
)
def test_create_image_model_instance_rejects_invalid_batching_before_cache(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    key: str,
    value: Any,
    message: str,
) -> None:
    cache = Mock(return_value="/cache/model")
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    with pytest.raises(ValueError) as exc_info:
        create_image_model_instance(
            "test",
            model_name,
            model_engine="diffusers",
            download_hub="huggingface",
            enable_virtual_env=False,
            **{key: value},
        )
    assert str(exc_info.value) == f"{key} {message}"
    cache.assert_not_called()


def test_create_image_model_instance_validates_merged_batching_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = {"batching_max_size": 0, "batching_delay_ms": "2.5"}
    spec = match_diffusion("sd-turbo", "huggingface").copy(
        update={"default_model_config": defaults}
    )
    monkeypatch.setitem(BUILTIN_IMAGE_MODELS, "sd-turbo", [spec])
    cache = Mock(return_value="/cache/model")
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    launch = partial(
        create_image_model_instance,
        "test",
        "sd-turbo",
        model_engine="diffusers",
        download_hub="huggingface",
        enable_virtual_env=False,
    )
    with patch.object(
        DiffusersImageModel,
        "__init__",
        autospec=True,
        side_effect=DiffusersImageModel.__init__,
    ) as constructor:
        model = launch(batching_max_size="3")

    cache.assert_called_once_with()
    assert isinstance(model, DiffusersImageModel)
    assert constructor.call_args.kwargs["batching_max_size"] == "3"
    assert constructor.call_args.kwargs["batching_delay_ms"] == "2.5"
    assert model._batching_config == ImageBatchingConfig(max_num_seqs=3, delay_ms=2.5)

    cache.reset_mock()
    error = "^batching_max_size must be >= 1, got 0$"
    with pytest.raises(ValueError, match=error):
        launch(_xinference_skip_runtime_preflight=True)
    cache.assert_called_once_with()

    cache.reset_mock()
    with pytest.raises(ValueError, match=error):
        launch()
    cache.assert_not_called()


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.asyncio
async def test_diffusers_worker_rejects_invalid_batching_before_cache(
    monkeypatch: pytest.MonkeyPatch,
    launch_worker: SimpleNamespace,
    enable_virtual_env: bool,
) -> None:
    from ....core.worker import WorkerActor
    from ...core import create_model_instance

    if not enable_virtual_env:
        launch_worker._create_virtual_env_manager.return_value = None
        monkeypatch.setattr(
            "xinference.core.worker.resolve_virtualenv_python_path", lambda env: None
        )
    cache = Mock(return_value="/cache/model")
    monkeypatch.setattr(ImageCacheManager, "cache", cache)

    async def download(**kwargs: Any):
        model = create_model_instance(
            kwargs["operation_uid"],
            kwargs["model_type"],
            kwargs["model_name"],
            model_engine=kwargs["model_engine"],
            model_format=kwargs["model_format"],
            quantization=kwargs["quantization"],
            download_hub=kwargs["download_hub"],
            model_path=kwargs["model_path"],
            **kwargs["model_kwargs"],
        )
        return model, SimpleNamespace(cancelled=False)

    launch_worker._download_model_files.side_effect = download
    with pytest.raises(ValueError, match="^batching_max_size must be >= 1, got 0$"):
        await inspect.unwrap(WorkerActor.launch_builtin_model)(
            launch_worker,
            model_uid="test",
            model_name="sd-turbo",
            model_size_in_billions=None,
            model_format="diffusers",
            quantization="none",
            model_engine="diffusers",
            model_type="image",
            n_gpu=None,
            download_hub="huggingface",
            enable_virtual_env=enable_virtual_env,
            batching_max_size=0,
        )
    cache.assert_not_called()


@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_create_image_model_instance_rejects_invalid_engine_before_cache(
    monkeypatch: pytest.MonkeyPatch, enable_virtual_env: bool
) -> None:
    cache = Mock(side_effect=AssertionError("An invalid engine reached caching"))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    with pytest.raises(ValueError) as exc_info:
        create_image_model_instance(
            "test",
            "stable-diffusion-v1.5",
            model_engine="not-an-engine",
            enable_virtual_env=enable_virtual_env,
        )
    assert str(exc_info.value) == (
        "Image model stable-diffusion-v1.5 cannot be run on engine not-an-engine."
    )
    cache.assert_not_called()


@pytest.mark.parametrize(
    "model_name,controlnet,error,message",
    [
        pytest.param(
            "stable-diffusion-v1.5",
            None,
            NotImplementedError,
            "stable-diffusion-v1.5 does not support lightning",
            id="model-without-lightning",
        ),
        pytest.param(
            "stable-diffusion-v1.5",
            "canny",
            NotImplementedError,
            "stable-diffusion-v1.5 does not support lightning",
            id="with-controlnet",
        ),
        pytest.param(
            "Qwen-Image",
            None,
            ValueError,
            "Cannot support lightning version not-a-version, available lightning "
            "version: ['4steps-V1.0-bf16', '4steps-V1.0'",
            id="unknown-version",
        ),
    ],
)
def test_create_image_model_instance_rejects_invalid_lightning_before_cache(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    controlnet: Optional[str],
    error: Type[Exception],
    message: str,
) -> None:
    cache = Mock(side_effect=AssertionError("Invalid lightning reached caching"))
    monkeypatch.setattr(ImageCacheManager, "cache", cache)
    monkeypatch.setattr(ImageCacheManager, "cache_lightning", cache)
    with pytest.raises(error) as exc_info:
        create_image_model_instance(
            "test",
            model_name,
            lightning_version="not-a-version",
            controlnet=controlnet,
            enable_virtual_env=False,
        )
    assert str(exc_info.value).startswith(message)
    cache.assert_not_called()


@pytest.mark.parametrize("lightning_model_path", [None, "/mine/lightning.safetensors"])
def test_create_image_model_instance_still_caches_the_model_then_lightning(
    monkeypatch: pytest.MonkeyPatch, lightning_model_path: Optional[str]
) -> None:
    calls: List[str] = []

    def fake_cache(manager: ImageCacheManager) -> str:
        calls.append("model")
        return "/cache/model"

    def fake_cache_lightning(manager: ImageCacheManager, version: str) -> str:
        calls.append("lightning " + version)
        return "/cache/lightning.safetensors"

    monkeypatch.setattr(ImageCacheManager, "cache", fake_cache)
    monkeypatch.setattr(ImageCacheManager, "cache_lightning", fake_cache_lightning)
    model = create_image_model_instance(
        "test",
        "Qwen-Image",
        lightning_version="not-a-version" if lightning_model_path else "4steps-V1.0",
        lightning_model_path=lightning_model_path,
        enable_virtual_env=False,
    )
    assert isinstance(model, DiffusersImageModel)
    assert model._model_path == "/cache/model"
    if lightning_model_path:
        # An explicit path is used as given: the version is not consulted.
        assert calls == ["model"]
        assert model._lightning_model_path == lightning_model_path
    else:
        assert calls == ["model", "lightning 4steps-V1.0"]
        assert model._lightning_model_path == "/cache/lightning.safetensors"


def test_image_cache_lightning_downloads_the_validated_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import xinference.model.utils as model_utils

    downloads: List[tuple] = []

    def fake_retry_download(download, _name, _size, model_id, **kwargs):
        downloads.append((model_id, kwargs["filename"]))
        return "/downloaded/" + kwargs["filename"]

    monkeypatch.setattr(model_utils, "retry_download", fake_retry_download)
    monkeypatch.setattr(model_utils, "symlink_local_file", lambda *args: None)
    cache_manager = ImageCacheManager(match_diffusion("Qwen-Image", "huggingface"))
    cache_manager._cache_dir = str(tmp_path)

    path = cache_manager.cache_lightning("4steps-V1.0")

    filename = "Qwen-Image-Lightning-4steps-V1.0.safetensors"
    assert path == str(tmp_path / filename)
    assert downloads == [("lightx2v/Qwen-Image-Lightning", filename)]
