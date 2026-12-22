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
import os
from copy import deepcopy
from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ..._model_catalog import model_package_name
from .. import worker as worker_module
from ..worker import WorkerActor
from .test_cache_removal import cache_cluster as cache_cluster
from .test_cache_removal import cache_locations, cache_row, make_cache_link


async def cached_models(monkeypatch, entries, engines):
    worker = SimpleNamespace(
        address="worker:9978",
        _cache_tracker_ref=SimpleNamespace(
            list_cached_models=AsyncMock(return_value=deepcopy(entries))
        ),
        discover_engines=(
            MagicMock(side_effect=engines)
            if callable(engines)
            else MagicMock(return_value=engines)
        ),
    )
    monkeypatch.setattr(
        worker_module, "get_engine_params_by_name", worker.discover_engines
    )
    monkeypatch.setattr(
        worker_module,
        "get_engine_params_by_name_with_virtual_env",
        worker.discover_engines,
    )
    monkeypatch.setattr(worker_module, "get_real_path", lambda path: None)
    monkeypatch.setattr(worker_module, "get_path_size", lambda *args, **kwargs: 42)
    result = await WorkerActor.list_cached_models(worker)
    return result, worker


def entry(model_type="LLM", version="demo--7B--pytorch--none"):
    return {
        "model_name": "demo",
        "model_type": model_type,
        "model_version": version,
        "model_file_location": "/models/demo",
    }


@pytest.mark.asyncio
async def test_llm_engines_match_cached_spec_on_each_worker(monkeypatch):
    entries = [entry(), entry(version="demo--7B--ggufv2--Q4_K_M")]
    params = {
        "model_name": "demo",
        "model_format": "pytorch",
        "model_size_in_billions": 7,
        "quantizations": ["none"],
    }
    first, first_worker = await cached_models(
        monkeypatch,
        entries,
        {"Transformers": [params, params], "vLLM": "Not installed"},
    )
    second, second_worker = await cached_models(
        monkeypatch,
        entries,
        {
            "vLLM": [params],
            "llama.cpp": [
                {**params, "model_format": "ggufv2", "quantizations": ["Q4_K_M"]}
            ],
        },
    )
    assert [item["model_engine"] for item in first] == [["Transformers"], []]
    assert [item["model_engine"] for item in second] == [["vLLM"], ["llama.cpp"]]
    for worker in (first_worker, second_worker):
        worker.discover_engines.assert_called_once_with(
            "LLM",
            "demo",
            enable_virtual_env=worker_module.XINFERENCE_ENABLE_VIRTUAL_ENV,
        )
    assert first[0]["model_type"] == "LLM"
    assert first[0]["path"] == "/models/demo"
    assert first[0]["actor_ip_address"] == "worker:9978"
    assert first[0]["size_bytes"] == 42
    for worker in (first_worker, second_worker):
        returned = worker._cache_tracker_ref.list_cached_models.return_value
        assert all("model_engine" not in item for item in returned)


@pytest.mark.asyncio
async def test_embedding_engines_match_format_and_quantization(monkeypatch):
    entries = [
        entry("embedding", "demo--512--768--pytorch--none"),
        entry("embedding", "demo--512--768--ggufv2--Q8_0"),
    ]
    result, _ = await cached_models(
        monkeypatch,
        entries,
        {
            "sentence_transformers": [
                {
                    "model_name": "demo",
                    "model_format": "pytorch",
                    "quantization": "none",
                }
            ],
            "llama.cpp": [
                {"model_name": "demo", "model_format": "ggufv2", "quantization": "Q8_0"}
            ],
        },
    )
    assert [item["model_engine"] for item in result] == [
        ["sentence_transformers"],
        ["llama.cpp"],
    ]


@pytest.fixture
def clef_flash(monkeypatch):
    from ...model.decision import load_model_family_from_json
    from ...model.decision.core import BUILTIN_DECISION_MODELS

    models = {}
    load_model_family_from_json("models/clef-flash.json", models)
    monkeypatch.setitem(BUILTIN_DECISION_MODELS, "clef-flash", models["clef-flash"])
    return models["clef-flash"][0]


@pytest.fixture
def decision_cache_api(monkeypatch, tmp_path, clef_flash):
    import json
    from contextlib import AsyncExitStack, asynccontextmanager
    from functools import partial
    from pathlib import Path

    import httpx
    import xoscar as xo
    from fastapi import FastAPI

    from ... import constants
    from ...api.restful_api import RESTfulAPI
    from ...api.routers import admin, models
    from ...model.cache_manager import CacheManager
    from ...model.decision.custom import registry
    from .. import supervisor as supervisor_module

    def snapshot(hub, model_id, *, local_dir=None, **kwargs):
        path = Path(local_dir) if local_dir else tmp_path / "snapshots" / hub / model_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps({"hub": hub}), encoding="utf-8")
        return str(path)

    monkeypatch.setattr(
        "huggingface_hub.snapshot_download", partial(snapshot, "huggingface")
    )
    monkeypatch.setattr(
        import_module("modelscope.hub.snapshot_download"),
        "snapshot_download",
        partial(snapshot, "modelscope"),
    )
    monkeypatch.setattr(registry, "families", {})
    monkeypatch.setattr(CacheManager, "is_initialized", False)
    monkeypatch.setattr(constants, "XINFERENCE_HOME", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    cache_dir = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_dir)
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_dir)
    monkeypatch.setattr(worker_module, "XINFERENCE_HOME", str(tmp_path))
    monkeypatch.setattr(worker_module, "XINFERENCE_DISABLE_HEALTH_CHECK", True)
    monkeypatch.setattr(WorkerActor, "_cleanup_gpu_orphans_on_startup", AsyncMock())
    monkeypatch.setattr(supervisor_module, "XINFERENCE_DISABLE_HEALTH_CHECK", True)
    monkeypatch.setattr(
        supervisor_module.SupervisorActor, "_schedule_autostart", lambda self: None
    )
    for setting in (
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH",
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH",
        "XINFERENCE_TOKEN_ROUTER_DB_PATH",
    ):
        monkeypatch.setattr(supervisor_module, setting, str(tmp_path / f"{setting}.db"))

    @asynccontextmanager
    async def client():
        pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
        async with pool, AsyncExitStack() as cleanup:
            address = pool.external_address
            supervisor_cls = supervisor_module.SupervisorActor
            supervisor = await xo.create_actor(
                supervisor_cls, address=address, uid=supervisor_cls.default_uid()
            )
            cleanup.push_async_callback(xo.destroy_actor, supervisor)
            worker = await xo.create_actor(
                WorkerActor,
                address=address,
                uid=WorkerActor.default_uid(),
                supervisor_address=address,
                supervisor_endpoint=None,
                main_pool=pool,
                gpu_devices=[],
            )
            cleanup.push_async_callback(xo.destroy_actor, worker)

            app = FastAPI()
            api = object.__new__(RESTfulAPI)
            api._auth_service = api._advanced_auth_service = None
            api._router = app.router
            api._supervisor_ref = supervisor
            app.state.api = api
            admin.register_routes(api)
            models.register_routes(api)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as http_client:
                yield http_client

    return client


async def cache_decision_model(client, name, hub):
    import json
    from pathlib import Path

    response = await client.post(
        "/v1/cache/models",
        json={
            "model_name": name,
            "model_type": "decision",
            "model_engine": "Transformers",
            "model_format": "pytorch",
            "quantization": "none",
            "download_hub": hub,
        },
    )
    info = response.raise_for_status().json()["version_info"]
    assert info["cache_status"]
    path = Path(info["model_file_location"]) / "config.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"hub": hub}
    return info["model_version"]


async def list_decision_cache_engines(client, name):
    response = await client.get("/v1/cache/models", params={"model_name": name})
    rows = response.raise_for_status().json()["list"]
    assert all(row["model_type"] == "decision" for row in rows)
    return {row["model_version"]: row["model_engine"] for row in rows}


@pytest.mark.asyncio
async def test_builtin_decision_cache_engines_for_both_hubs(
    monkeypatch, decision_cache_api
):
    from ...model.decision import core

    monkeypatch.setattr(
        core,
        "decision_engine_error",
        lambda engine, spec, **kwargs: (
            None if engine == "Transformers" else "Unavailable on this worker"
        ),
    )
    name = "clef-flash"
    async with decision_cache_api() as client:
        assert await list_decision_cache_engines(client, name) == {}
        hf = await cache_decision_model(client, name, "huggingface")
        ms = await cache_decision_model(client, name, "modelscope")
        response = await client.get(f"/v1/engines/decision/{name}")
        discovery = response.raise_for_status().json()
        assert discovery["vLLM"] == "Unavailable on this worker"
        assert len(discovery["Transformers"]) == 1
        rows = await list_decision_cache_engines(client, name)

    assert (hf, ms) == (f"{name}--pytorch--none", f"{name}--pytorch--none--modelscope")
    assert rows[hf] == ["Transformers"]
    assert rows[ms] == ["Transformers"]


@pytest.mark.asyncio
async def test_custom_decision_cache_engines_match_registered_source(
    monkeypatch, decision_cache_api
):
    import json
    import re

    from ...model.decision import core

    monkeypatch.setattr(core, "system", lambda: "Darwin")
    monkeypatch.setattr(core, "machine", lambda: "arm64")
    monkeypatch.setattr(core, "version_info", (3, 12))
    packages = {"mlx-vlm": "0.8.1", "mlx-decision": "1.3.0"}
    monkeypatch.setattr(core, "version", packages.__getitem__)
    monkeypatch.setattr(worker_module, "XINFERENCE_ENABLE_VIRTUAL_ENV", False)
    check_backend = core.decision_engine_error

    def engine_error(engine, spec, **kwargs):
        if engine == "MLX":
            return check_backend(engine, spec, **kwargs)
        if engine == "vLLM" and spec.quantization != "fp8":
            return "Only FP8 is available on this worker"
        return None

    monkeypatch.setattr(core, "decision_engine_error", engine_error)
    name = "decision-cache-test"
    family = {
        "version": 1,
        "model_name": name,
        "model_description": "Decision cache regression fixture",
        "model_size_in_billions": 1,
        "model_ability": ["decision"],
        "model_specs": [
            {
                "model_format": "pytorch",
                "quantization": "none",
                "engines": ["Transformers", "SGLang", "vLLM", "MLX"],
                "model_src": {"huggingface": {"model_id": "test/cache-hf"}},
            },
            {
                "model_format": "pytorch",
                "quantization": "none",
                "engines": ["Transformers", "MLX"],
                "mlx_backend": "mlx-decision",
                "model_src": {"modelscope": {"model_id": "test/cache-ms"}},
            },
            {
                "model_format": "pytorch",
                "quantization": "fp8",
                "engines": ["vLLM"],
                "model_src": {"huggingface": {"model_id": "test/cache-fp8"}},
            },
        ],
    }
    async with decision_cache_api() as client:
        response = await client.post(
            "/v1/model_registrations/decision",
            json={"model": json.dumps(family), "persist": False},
        )
        response.raise_for_status()
        hf = await cache_decision_model(client, name, "huggingface")
        ms = await cache_decision_model(client, name, "modelscope")
        response = await client.get(f"/v1/engines/decision/{name}")
        discovery = response.raise_for_status().json()
        assert [row["quantization"] for row in discovery["vLLM"]] == ["fp8"]
        assert len(discovery["MLX"]) == 1
        rows = await list_decision_cache_engines(client, name)
        monkeypatch.setattr(worker_module, "XINFERENCE_ENABLE_VIRTUAL_ENV", True)
        virtualenv_rows = await list_decision_cache_engines(client, name)

    assert hf != ms
    assert all(
        re.fullmatch(rf"{name}--pytorch--none--[0-9a-f]{{24}}", version)
        for version in (hf, ms)
    )
    assert rows == {hf: ["SGLang", "MLX", "Transformers"], ms: ["Transformers"]}
    assert virtualenv_rows == {hf: rows[hf], ms: ["MLX", "Transformers"]}


@pytest.mark.asyncio
async def test_decision_cache_engine_matching_preserves_discovery_results(
    monkeypatch, clef_flash
):
    name = clef_flash.model_name
    hf = f"{name}--pytorch--none"
    versions = [hf, hf + "--modelscope", hf + "--" + "0" * 24]
    entries = [
        {**entry("decision", version), "model_name": name} for version in versions
    ]
    spec = {"model_name": name, "model_format": "pytorch", "quantization": "none"}
    for engines, expected in (
        (None, None),
        ({}, []),
        ({"Transformers": [{**spec, "model_format": "gguf"}]}, []),
    ):
        result, _ = await cached_models(monkeypatch, entries, engines)
        assert [row["model_engine"] for row in result] == [expected] * len(entries)

    result, _ = await cached_models(monkeypatch, entries, {"Transformers": [spec]})
    assert [row["model_engine"] for row in result] == [
        ["Transformers"],
        ["Transformers"],
        [],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type,version",
    [("rerank", "demo"), ("image", "demo--controlnet"), ("world", "demo")],
)
async def test_non_llm_engines(monkeypatch, model_type, version):
    result, _ = await cached_models(
        monkeypatch,
        [entry(model_type, version)],
        {"available": [{"model_name": "demo"}], "unavailable": "Missing dependencies"},
    )
    assert result[0]["model_engine"] == ["available"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["audio", "video"])
async def test_engine_specific_cache_names(monkeypatch, model_type):
    module = __import__(f"xinference.model.{model_type}", fromlist=[model_type])
    families = [
        SimpleNamespace(
            model_name="demo",
            cache_name=cache_name,
            engine=engine,
            quantization=None,
            model_hub="huggingface",
        )
        for engine, cache_name in [("PyTorch", None), ("MLX", "demo-mlx")]
    ]
    monkeypatch.setattr(
        module, f"BUILTIN_{model_type.upper()}_MODELS", {"demo": families}
    )
    result, _ = await cached_models(
        monkeypatch,
        [entry(model_type, "demo"), entry(model_type, "demo-mlx")],
        {"PyTorch": [{"model_name": "demo"}], "MLX": [{"model_name": "demo"}]},
    )
    assert [item["model_engine"] for item in result] == [["PyTorch"], ["MLX"]]


@pytest.mark.asyncio
async def test_unknown_metadata_and_discovery_failure_keep_cache_visible(monkeypatch):
    entries = [entry(), entry(None, "old"), entry("flexible", "custom")]
    result, worker = await cached_models(monkeypatch, entries, None)
    assert [item["model_engine"] for item in result] == [None, None, None]
    assert [item["model_type"] for item in result] == ["LLM", None, "flexible"]
    worker.discover_engines.side_effect = RuntimeError("Cannot discover")
    result = await WorkerActor.list_cached_models(worker)
    assert len(result) == 3
    assert result[0]["model_engine"] is None


@pytest.mark.asyncio
async def test_tracker_engine_metadata_does_not_override_worker_discovery(monkeypatch):
    entries = [{**entry(), "model_engine": ["known"]}]
    result, worker = await cached_models(monkeypatch, entries, {})
    assert result[0]["model_engine"] == []
    worker.discover_engines.assert_called_once()


@pytest.mark.asyncio
async def test_cache_api_adds_unknown_fields_for_older_workers():
    import json

    from ...api.routers import admin

    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(
            return_value=SimpleNamespace(
                list_cached_models=AsyncMock(return_value=[{"model_name": "legacy"}])
            )
        )
    )
    response = await admin.list_cached_models(api=api, model_name=None, worker_ip=None)
    assert json.loads(response.body) == {
        "list": [{"model_name": "legacy", "model_type": None, "model_engine": None}]
    }


@pytest.fixture
def model_version_catalog(monkeypatch):
    categories = {
        "llm": "get_llm_version_infos",
        "embedding": "get_embedding_model_descriptions",
        "rerank": "get_rerank_model_descriptions",
        "decision": "get_decision_model_descriptions",
        "image": "get_image_model_descriptions",
        "audio": "get_audio_model_descriptions",
        "video": "get_video_model_descriptions",
        "world": "get_world_model_descriptions",
        "3d": "get_three_d_model_descriptions",
        "flexible": "get_flexible_model_descriptions",
    }
    for category, getter in categories.items():
        module = import_module(f"xinference.model.{model_package_name(category)}")
        monkeypatch.setattr(
            module,
            getter,
            lambda category=category: {
                "rerank" if category == "image" else category: [
                    {
                        "model_version": category,
                        "cache_status": False,
                        "model_file_location": None,
                    }
                ]
            },
        )
    return {
        category: "LLM" if category == "llm" else category for category in categories
    }


@pytest.mark.asyncio
async def test_worker_discovery_records_types_for_every_model_category(
    model_version_catalog,
):
    tracker = SimpleNamespace(record_model_version=AsyncMock())
    await WorkerActor._record_model_versions_best_effort(
        SimpleNamespace(address="worker"), tracker
    )
    versions, address = tracker.record_model_version.call_args.args
    assert address == "worker"
    assert {
        row["model_version"]: row["model_type"]
        for rows in versions.values()
        for row in rows
    } == model_version_catalog


@pytest.mark.asyncio
@pytest.mark.parametrize("service_address", [None, "public-supervisor"])
async def test_supervisor_initial_discovery_records_every_category(
    model_version_catalog, service_address
):
    from ..supervisor import SupervisorActor

    tracker = SimpleNamespace(record_model_version=AsyncMock())

    class Supervisor(SimpleNamespace):
        control_address = SupervisorActor.control_address

    supervisor = Supervisor(
        address="supervisor",
        _service_address=service_address,
        _cache_tracker_ref=tracker,
        _supervisor_activation_prepared=False,
    )
    await SupervisorActor.prepare_supervisor_activation(supervisor)
    versions, address = tracker.record_model_version.call_args.args
    assert address == (service_address or "supervisor")
    assert {
        row["model_version"]: row["model_type"]
        for rows in versions.values()
        for row in rows
    } == model_version_catalog


@pytest.mark.asyncio
@pytest.mark.parametrize("publication_fails", [False, True])
async def test_real_image_registration_sharing_rerank_cache(
    tmp_path, monkeypatch, cache_cluster, publication_fails
):
    from ... import constants
    from ...model import cache_manager
    from ...model.image import (
        CustomImageModelFamilyV2,
        generate_image_description,
        get_user_defined_images,
        register_image,
        unregister_image,
    )

    supervisor, tracker, make_worker = cache_cluster
    selected = make_worker(str(tmp_path))
    name = "shared-rerank-image-cache"
    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    image = CustomImageModelFamilyV2(
        model_name=name,
        model_family="stable_diffusion",
        cache_name=name,
    )
    entry = Path(cache_manager.CacheManager(image).get_cache_dir())
    entry.parent.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "source"
    source.mkdir()
    (source / "weights").write_text("reranker", encoding="utf-8")
    make_cache_link(entry, source)
    address = selected.address
    inventory = {name: [cache_row(entry, version=name)]}
    tracker.record_model_version(inventory, address)
    selected._custom_register_type_to_cls = {
        "image": (
            CustomImageModelFamilyV2,
            register_image,
            unregister_image,
            generate_image_description,
        )
    }
    ref = selected._cache_tracker_ref
    if publication_fails:
        ref.record_model_version.side_effect = RuntimeError("tracker unavailable")
    try:
        await WorkerActor.register_model(selected, "image", image.json(), True)
        assert any(f.model_name == name for f in get_user_defined_images())
        if publication_fails:
            ref.record_model_version.assert_awaited_once()
            monkeypatch.setattr(
                worker_module, "get_model_version_infos", lambda: inventory
            )
            ref.record_model_version.side_effect = tracker.record_model_version
            selected._pending_cache_inventory_ref = ref
            await WorkerActor._record_model_versions_best_effort(selected, ref)
            assert selected._pending_cache_inventory_ref is None
            with pytest.raises(ValueError, match="ownership.*uncertain"):
                await supervisor.confirm_and_remove_model(name)
        else:
            supervisor._custom_register_type_to_cls = (
                selected._custom_register_type_to_cls
            )
            supervisor._shared_worker_address = None
            supervisor._service_address = address
            supervisor._shares_model_registry = (
                lambda worker_address: worker_address == address
            )
            await supervisor.unregister_model("image", name)
            assert not any(f.model_name == name for f in get_user_defined_images())
            assert not (tmp_path / "models" / "v2" / "image" / f"{name}.json").exists()
        assert (entry / "weights").read_text(encoding="utf-8") == "reranker"
        assert cache_locations(tracker, address) == {(name, "rerank", name, str(entry))}
    finally:
        if any(f.model_name == name for f in get_user_defined_images()):
            unregister_image(name)


@pytest.fixture
def custom_image_cluster(cache_cluster, tmp_path, monkeypatch):
    from ... import constants
    from ...model.image import (
        CustomImageModelFamilyV2,
        generate_image_description,
        register_image,
        unregister_image,
    )

    supervisor, tracker, make_worker = cache_cluster
    selected = make_worker("image-worker")
    name = "custom-cache-registration"
    handlers = (
        CustomImageModelFamilyV2,
        register_image,
        unregister_image,
        generate_image_description,
    )
    selected._custom_register_type_to_cls = {"image": handlers}
    selected.register_model = partial(WorkerActor.register_model, selected)
    selected.unregister_model = partial(WorkerActor.unregister_model, selected)
    supervisor._custom_register_type_to_cls = {"image": handlers}
    supervisor._shared_worker_address = None
    supervisor._service_address = "supervisor"
    supervisor._shares_model_registry = lambda address: False

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    spec = CustomImageModelFamilyV2(model_name=name, model_family="stable_diffusion")
    try:
        yield supervisor, tracker, selected, spec
    finally:
        unregister_image(name, raise_error=False)


@pytest.mark.asyncio
async def test_flexible_unregister_preserves_source_link(
    tmp_path, custom_image_cluster
):
    from ...model.flexible.core import (
        FlexibleModelSpec,
        generate_flexible_model_description,
    )
    from ...model.flexible.custom import (
        register_flexible_model,
        unregister_flexible_model,
    )

    _, tracker, worker, _ = custom_image_cluster
    source = tmp_path / "source"
    source.mkdir()
    link = tmp_path / "user-link"
    make_cache_link(link, source)
    spec = FlexibleModelSpec(
        model_name="custom-flex", model_uri=str(link), launcher="test"
    )
    worker._custom_register_type_to_cls["flexible"] = (
        FlexibleModelSpec,
        register_flexible_model,
        unregister_flexible_model,
        generate_flexible_model_description,
    )
    try:
        await worker.register_model("flexible", spec.json(), False)
        await worker.unregister_model("flexible", spec.model_name)
        assert link.samefile(source)
        assert tracker.get_model_versions(spec.model_name) == []
    finally:
        unregister_flexible_model(spec.model_name, raise_error=False)


@pytest.mark.asyncio
async def test_unregistration_cannot_erase_registration_before_remote_reply(
    tmp_path, custom_image_cluster
):
    supervisor, tracker, worker, spec = custom_image_cluster
    name = spec.model_name
    checkpoint = tmp_path / "v2" / name
    checkpoint.parent.mkdir(exist_ok=True)
    checkpoint.write_text("shared checkpoint", encoding="utf-8")
    tracker.record_model_version(
        {name: [cache_row(checkpoint, version=name)]}, worker.address
    )
    await worker.register_model("image", spec.json(), False)

    async def unregister_then_reregister(model_type, model_name):
        await WorkerActor.unregister_model(worker, model_type, model_name)
        await worker.register_model("image", spec.json(), False)

    worker.unregister_model = unregister_then_reregister
    # The coordinator has a different registry from the remote worker.
    schema, register, _, generate = supervisor._custom_register_type_to_cls["image"]
    supervisor._custom_register_type_to_cls["image"] = (
        schema,
        register,
        lambda *_: None,
        generate,
    )
    await supervisor.unregister_model("image", name)

    before = cache_locations(tracker, worker.address)
    preview = tracker.list_deletable_models(name, worker.address)
    try:
        result = await supervisor.confirm_and_remove_model(name)
    except ValueError as exc:
        assert "multiple owners" in str(exc)
    else:
        pytest.fail(
            f"DELETE returned {result}, tracker target={preview!r}, "
            f"owners before DELETE={before}, checkpoint exists={checkpoint.exists()}"
        )
    assert before == {
        (name, "image", name, str(checkpoint)),
        (name, "rerank", name, str(checkpoint)),
    }
    worker.confirm_and_remove_model.assert_not_awaited()
    assert checkpoint.read_text(encoding="utf-8") == "shared checkpoint"


@pytest.mark.asyncio
async def test_cancelled_unregister_finishes_tracker_cleanup_under_guard(
    monkeypatch, custom_image_cluster
):
    from ..cache_metadata import cache_operation_lock

    _, tracker, worker, spec = custom_image_cluster
    await worker.register_model("image", spec.json(), True)
    entered, release = asyncio.Event(), asyncio.Event()
    guard = cache_operation_lock(worker.address)

    async def retire(address, name, kind):
        entered.set()
        await release.wait()
        assert guard.locked()
        tracker.unregister_worker_model_version(address, name, kind)

    monkeypatch.setattr(
        worker._cache_tracker_ref,
        "unregister_worker_model_version",
        retire,
        raising=False,
    )
    task = asyncio.create_task(worker.unregister_model("image", spec.model_name))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        assert guard.locked()
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not tracker.get_model_versions(spec.model_name, "image")
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_registration_rollback_clears_only_the_installed_declaration(
    custom_image_cluster,
):
    supervisor, tracker, _, spec = custom_image_cluster
    supervisor.get_model_registration = AsyncMock(side_effect=ValueError("not found"))
    name = spec.model_name
    other = cache_row("/other/checkpoint", "image", name + "-other")
    tracker.record_model_version({name: [other]}, "other")
    supervisor._sync_register_model = AsyncMock(side_effect=RuntimeError("sync failed"))
    with pytest.raises(RuntimeError, match="sync failed"):
        await supervisor.register_model("image", spec.json(), False)
    rows = tracker.get_model_versions(name)
    assert [(row["model_version"], row["model_file_location"]) for row in rows] == [
        (name + "-other", {"other": "/other/checkpoint"})
    ]


@pytest.mark.asyncio
async def test_worker_rollback_preserves_a_reinstalled_registration(
    custom_image_cluster,
):
    supervisor, tracker, first, spec = custom_image_cluster
    name = spec.model_name

    async def fail_after_reinstall(*args, **kwargs):
        await first.unregister_model("image", name)
        await first.register_model("image", spec.json(), False)
        raise RuntimeError("sync failed")

    second = SimpleNamespace(
        register_model=fail_after_reinstall, unregister_model=AsyncMock()
    )
    supervisor._worker_address_to_worker["failing-worker"] = second
    with pytest.raises(RuntimeError, match="sync failed"):
        await supervisor._sync_register_model("image", spec.json(), False, name)
    from ...model.image import get_user_defined_images

    assert any(model.model_name == name for model in get_user_defined_images())
    second.unregister_model.assert_awaited_once()
    assert tracker.get_model_version_count(name) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sharing",
    ["exclusive", "shared", "dependent-uri", "controlnet-entry", "controlnet-uri"],
)
async def test_reregister_model_uri_uses_canonical_cache_entry(
    tmp_path, monkeypatch, custom_image_cluster, sharing
):
    from ...model.image import register_image, unregister_image
    from ...model.image.cache_manager import ImageCacheManager

    supervisor, tracker, worker, spec = custom_image_cluster
    shared = sharing != "exclusive"
    first, second = tmp_path / "first-source", tmp_path / "second-source"
    for source in (first, second):
        source.mkdir()
        (source / "weights").write_bytes(source.name.encode())
    spec.model_uri = str(first)
    if sharing.startswith("controlnet-"):
        spec.model_format = "diffusers"
    cache_entry = Path(ImageCacheManager(spec).get_cache_dir())
    cache_entry.parent.mkdir(exist_ok=True)

    def link_source(source, path):
        make_cache_link(Path(path), Path(source))
        return path

    # Exercise link semantics on Windows even when symlink privilege is unavailable.
    monkeypatch.setattr("xinference.model.utils.link_model_uri", link_source)
    assert ImageCacheManager(spec).cache() == str(cache_entry)
    if shared:
        # A second live registration has a claim even before it publishes.
        other = spec.copy(update={"model_name": "another-image"})
        if sharing.startswith("controlnet-"):
            control = spec.copy(update={"model_name": "another-control"})
            if sharing == "controlnet-entry":
                control.cache_name = spec.model_name
            else:
                control.model_uri = str(cache_entry)
            other.controlnet = [control]
        elif sharing == "dependent-uri":
            other.model_uri = str(cache_entry)
        else:
            # Use a distinct cache directory that depends on the existing link.
            other_entry = Path(ImageCacheManager(other).get_cache_dir())
            make_cache_link(other_entry, cache_entry)
        register_image(other, False)

    try:
        name = spec.model_name
        await worker.register_model("image", spec.json(), False)
        await worker.unregister_model("image", name)
        assert os.path.lexists(cache_entry) is shared
        assert not cache_locations(tracker, worker.address)
        spec.model_uri = str(second)
        await worker.register_model("image", spec.json(), False)
        manager = ImageCacheManager(spec)
        assert manager.get_cache_dir() == manager.cache() == str(cache_entry)
        assert cache_entry.samefile(first if shared else second)
        await WorkerActor.update_cache_status(
            worker, name, spec.to_version_info(), model_type="image"
        )
        target = (name, "image", name, str(cache_entry))
        assert cache_locations(tracker, worker.address) == {target}
        if shared:
            with pytest.raises(ValueError, match="another owner"):
                await supervisor.list_deletable_models(name)
            with pytest.raises(ValueError, match="another owner"):
                await supervisor.confirm_and_remove_model(name)
            worker.confirm_and_remove_model.assert_not_awaited()
            assert not await WorkerActor.confirm_and_remove_model(
                worker, name, expected_target=target
            )
            assert cache_entry.samefile(first)
            assert cache_locations(tracker, worker.address) == {target}
        else:
            assert await supervisor.list_deletable_models(name) == [str(cache_entry)]
            assert await supervisor.confirm_and_remove_model(name)
            assert not os.path.lexists(cache_entry)
            assert not cache_locations(tracker, worker.address)
        assert (first / "weights").read_bytes() == b"first-source"
        assert (second / "weights").read_bytes() == b"second-source"
    finally:
        if shared:
            unregister_image("another-image")


@pytest.mark.asyncio
async def test_audio_quantized_cached_variants_use_registered_cache_names(monkeypatch):
    model_name = "Irodori-TTS-v4.1-Anime"
    versions = [model_name, model_name + "-INT4-Weight-Only"]
    entries = [
        {**entry("audio", version), "model_name": model_name} for version in versions
    ]
    result, _ = await cached_models(
        monkeypatch, entries, {"PyTorch": [{"model_name": model_name}]}
    )
    assert [item["model_engine"] for item in result] == [["PyTorch"], ["PyTorch"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse_engines", [False, True])
async def test_audio_engine_quantization_mismatch_keeps_other_matches(
    monkeypatch, reverse_engines
):
    from ...model import audio

    # Include MLX variants even when the host catalog filters them out.
    models = {}
    with monkeypatch.context() as catalog_patch:
        catalog_patch.setattr(audio, "_need_filter", lambda spec: False)
        audio.load_model_family_from_json("models", models)

    name = "Irodori-TTS-v4.1-Small"
    monkeypatch.setitem(audio.BUILTIN_AUDIO_MODELS, name, models[name])
    versions = [name + "-INT8-Weight-Only", name + "-MLX", name]
    entries = [{**entry("audio", version), "model_name": name} for version in versions]
    engines = {
        engine: [{"model_name": name}]
        for engine in (["MLX", "PyTorch"] if reverse_engines else ["PyTorch", "MLX"])
    }
    result, worker = await cached_models(monkeypatch, entries, engines)
    assert [item["model_engine"] for item in result] == [
        ["PyTorch"],
        ["MLX"],
        ["PyTorch"],
    ]
    worker.discover_engines.assert_called_once_with(
        "audio", name, enable_virtual_env=worker_module.XINFERENCE_ENABLE_VIRTUAL_ENV
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["rerank", "world", "image"])
async def test_unknown_cached_version_does_not_get_an_engine(monkeypatch, model_type):
    result, _ = await cached_models(
        monkeypatch,
        [entry(model_type, "different-model")],
        {"available": [{"model_name": "demo"}]},
    )
    assert result[0]["model_engine"] == []


@pytest.mark.asyncio
async def test_matching_failure_does_not_poison_later_cached_variants(monkeypatch):
    original = worker_module.get_cached_model_engines

    def match(name, model_type, version, params):
        if version == "bad":
            raise RuntimeError("Invalid cached version metadata")
        return original(name, model_type, version, params)

    monkeypatch.setattr(worker_module, "get_cached_model_engines", match)
    result, worker = await cached_models(
        monkeypatch,
        [entry(version="bad"), entry()],
        {
            "Transformers": [
                {
                    "model_name": "demo",
                    "model_format": "pytorch",
                    "model_size_in_billions": 7,
                    "quantizations": ["none"],
                }
            ]
        },
    )
    assert [item["model_engine"] for item in result] == [None, ["Transformers"]]
    worker.discover_engines.assert_called_once()


@pytest.mark.asyncio
async def test_cache_engine_discovery_runs_off_the_actor_loop(monkeypatch):
    import threading

    loop_thread = threading.get_ident()
    threads = []

    def discover(*args, **kwargs):
        threads.append(threading.get_ident())
        return {}

    await cached_models(monkeypatch, [entry()], discover)
    assert len(threads) == 1
    assert threads[0] != loop_thread


def seed_hub_link(link, tmp_path):
    snapshot = tmp_path / "hub-snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    link.parent.mkdir(parents=True, exist_ok=True)
    make_cache_link(link, snapshot)
    return snapshot


def image_registration(name):
    from ...model.image import CustomImageModelFamilyV2

    return CustomImageModelFamilyV2(
        model_name=name,
        model_family="stable_diffusion",
        model_ability=["text2image"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_ip", [None, "127.0.0.1"])
async def test_refused_controlnet_registration(decision_cache_api, tmp_path, worker_ip):
    from ...model.image import get_user_defined_images, unregister_image
    from ...model.image.cache_manager import ImageCacheManager

    spec = image_registration("depth")
    link = Path(ImageCacheManager.get_cache_dir_for_family(spec))
    snapshot = seed_hub_link(link, tmp_path)
    try:
        async with decision_cache_api() as client:
            response = await client.post(
                "/v1/model_registrations/image",
                json={"model": spec.json(), "persist": True, "worker_ip": worker_ip},
            )
            assert response.status_code == 400, response.text
            assert "same cache directory" in response.json()["detail"]
        assert "depth" not in [m.model_name for m in get_user_defined_images()]
        assert not (tmp_path / "models" / "v2" / "image" / "depth.json").exists()
    finally:
        unregister_image("depth", raise_error=False)
    assert os.path.lexists(link)
    assert link.samefile(snapshot)


@pytest.fixture
def custom_controlnet_api(custom_image_cluster):
    import httpx
    from fastapi import FastAPI

    from ...api.restful_api import RESTfulAPI
    from ...api.routers import models

    supervisor, _, worker, spec = custom_image_cluster
    worker.address = "127.0.0.1:9978"
    worker.get_model_registration = partial(WorkerActor.get_model_registration, worker)

    async def register_on_worker(*args, **kwargs):
        await WorkerActor.register_model(worker, *args, **kwargs)

    worker.register_model = AsyncMock(wraps=register_on_worker)
    supervisor._worker_address_to_worker = {worker.address: worker}
    supervisor._service_address = worker.address
    supervisor._shares_model_registry = lambda address: address == worker.address

    app = FastAPI()
    api = object.__new__(RESTfulAPI)
    api._auth_service = api._advanced_auth_service = None
    api._router = app.router
    api._supervisor_ref = supervisor
    app.state.api = api
    models.register_routes(api)

    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return client, worker, spec


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_ip", [None, "127.0.0.1"], ids=["default", "worker-targeted"]
)
async def test_nested_controlnet_registration_preserves_sdxl_cache(
    custom_controlnet_api, monkeypatch, tmp_path, worker_ip
):
    import huggingface_hub

    from ...model.cache_manager import CacheManager
    from ...model.image import CustomImageModelFamilyV2, get_user_defined_images
    from ...model.image.cache_manager import ImageCacheManager
    from ...model.image.core import create_image_model_instance, match_diffusion
    from ...model.image.engine import DiffusersImageModel

    client, worker, spec = custom_controlnet_api
    sdxl = match_diffusion("stable-diffusion-xl-base-1.0", "huggingface")
    depth = next(
        checkpoint for checkpoint in sdxl.controlnet if checkpoint.model_name == "depth"
    )
    cache_dir = Path(ImageCacheManager.get_cache_dir_for_family(depth))
    checkpoint = CustomImageModelFamilyV2.parse_obj(depth.dict())
    alias = checkpoint.copy(
        update={"model_name": "shared-depth", "cache_name": "depth"}
    )
    custom_depth = checkpoint.copy(update={"model_id": "test/custom-depth"})
    spec.model_ability = ["text2image"]
    spec.controlnet = [alias, custom_depth]
    definition = tmp_path / "models" / "v2" / "image" / f"{spec.model_name}.json"
    assert not os.path.lexists(cache_dir)

    def snapshot_download(repo_id: str, *, local_dir=None, **kwargs) -> str:
        snapshot = Path(local_dir) if local_dir else tmp_path / "snapshots" / repo_id
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "repo-id").write_text(repo_id, encoding="utf-8")
        return str(snapshot)

    def selected_depth(model_name: str) -> str:
        model = create_image_model_instance(
            model_name,
            model_name,
            model_engine="diffusers",
            model_path=str(tmp_path),
            download_hub="huggingface",
            controlnet="depth",
            enable_virtual_env=False,
        )
        assert isinstance(model, DiffusersImageModel)
        name, checkpoint = model._kwargs["controlnet"]
        assert (name, Path(checkpoint)) == ("depth", cache_dir)
        return (Path(checkpoint) / "repo-id").read_text(encoding="utf-8")

    monkeypatch.setattr(CacheManager, "is_initialized", False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    payload = {"model": spec.json(), "persist": True}
    if worker_ip is not None:
        payload["worker_ip"] = worker_ip

    async with client:
        response = await client.post("/v1/model_registrations/image", json=payload)
        assert worker.register_model.await_count == int(worker_ip is not None)
        assert not os.path.lexists(cache_dir)
        registered = {model.model_name for model in get_user_defined_images()}
        persisted = definition.exists()
        if response.status_code == 200:
            assert selected_depth(spec.model_name) == custom_depth.model_id
        before_delete = selected_depth(sdxl.model_name)
        deleted = await client.delete(
            f"/v1/model_registrations/image/{spec.model_name}"
        )
        assert deleted.status_code == 200, deleted.text
        assert (cache_dir / "repo-id").is_file()
        after_delete = selected_depth(sdxl.model_name)

    assert (before_delete, after_delete) == (
        depth.model_id,
        depth.model_id,
    ), f"POST {response.status_code}, DELETE {deleted.status_code}"
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == (
        f"Model name conflicts with existing model {sdxl.model_name}: "
        f"{spec.model_name} would use the same cache directory, depth."
    )
    assert spec.model_name not in registered
    assert not persisted


@pytest.mark.asyncio
async def test_register_sdxl_copy_preserves_shared_controlnet_cache(
    custom_controlnet_api, tmp_path
):
    import json

    from ...model.image import get_user_defined_images
    from ...model.image.cache_manager import ImageCacheManager
    from ...model.image.core import match_diffusion

    def depth_cache(name: str) -> Path:
        family = match_diffusion(name, "huggingface")
        assert family.controlnet
        depth = next(cn for cn in family.controlnet if cn.model_name == "depth")
        return Path(ImageCacheManager.get_cache_dir_for_family(depth))

    client, _, spec = custom_controlnet_api
    name = spec.model_name
    source = "stable-diffusion-xl-base-1.0"
    cache_dir = depth_cache(source)
    snapshot = seed_hub_link(cache_dir, tmp_path)
    async with client:
        exported = await client.get(f"/v1/model_registrations/image/{source}")
        definition = exported.raise_for_status().json()
        definition["model_name"] = name
        registered = await client.post(
            "/v1/model_registrations/image",
            json={"model": json.dumps(definition), "persist": True},
        )
        assert registered.status_code == 200, registered.text
        assert depth_cache(name) == cache_dir

        deleted = await client.delete(f"/v1/model_registrations/image/{name}")
        assert deleted.status_code == 200, deleted.text
        assert name not in {f.model_name for f in get_user_defined_images()}
    assert cache_dir.samefile(snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["depth", "own-cache-image"])
async def test_unregister_restored_image_with_current_catalog(
    decision_cache_api, monkeypatch, tmp_path, name
):
    from ...model import image
    from ...model.image.cache_manager import ImageCacheManager

    spec = image_registration(name)
    link = Path(ImageCacheManager.get_cache_dir_for_family(spec))
    snapshot = seed_hub_link(link, tmp_path)
    definition = tmp_path / "models" / "v2" / "image" / f"{name}.json"
    definition.parent.mkdir(parents=True, exist_ok=True)
    definition.write_text(spec.json(), encoding="utf-8")
    try:
        # Restore from disk before the catalog contains SDXL's depth checkpoint.
        with monkeypatch.context() as earlier:
            earlier.delitem(image.BUILTIN_IMAGE_MODELS, "stable-diffusion-xl-base-1.0")
            image.register_custom_model()
        assert name in [m.model_name for m in image.get_user_defined_images()]
        async with decision_cache_api() as client:
            response = await client.delete(f"/v1/model_registrations/image/{name}")
            assert response.status_code == 200, response.text
        assert not definition.exists()
        if name == "depth":
            assert os.path.lexists(link)
            assert link.samefile(snapshot)
        else:
            assert not os.path.lexists(link)
        assert (snapshot / "config.json").is_file()
    finally:
        image.unregister_image(name, raise_error=False)
        image.IMAGE_MODEL_DESCRIPTIONS.pop(name, None)


@pytest.fixture
def legacy_depth_cache(custom_controlnet_api, monkeypatch, tmp_path):
    import huggingface_hub
    from huggingface_hub import constants as hub_constants
    from huggingface_hub.file_download import repo_folder_name

    from ...model.cache_manager import CacheManager
    from ...model.image import unregister_image
    from ...model.image.cache_manager import ImageCacheManager
    from ...model.image.core import match_diffusion

    client, _, spec = custom_controlnet_api
    sdxl = match_diffusion("stable-diffusion-xl-base-1.0", "huggingface")
    depth = next(cn for cn in sdxl.controlnet if cn.model_name == "depth")
    cache = ImageCacheManager(depth)
    hub_dir = tmp_path / "hub"
    repo_dir = repo_folder_name(repo_id=depth.model_id, repo_type="model")
    snapshot = hub_dir / repo_dir / "snapshots" / depth.model_revision
    snapshot.mkdir(parents=True)
    (snapshot / "checkpoint").write_text("built-in", encoding="utf-8")
    monkeypatch.setattr(CacheManager, "is_initialized", False)
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(hub_dir))
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        partial(huggingface_hub.snapshot_download, local_files_only=True),
    )
    try:
        yield client, spec, sdxl.model_name, cache, snapshot
    finally:
        unregister_image("depth", raise_error=False)


async def register_legacy_depth(client, spec, sdxl_name, monkeypatch):
    from ...model.image import BUILTIN_IMAGE_MODELS

    with monkeypatch.context() as earlier:
        earlier.delitem(BUILTIN_IMAGE_MODELS, sdxl_name)
        response = await client.post(
            "/v1/model_registrations/image",
            json={"model": spec.json(), "persist": True},
        )
        assert response.status_code == 200, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["image", "nested-controlnet"])
async def test_unregister_legacy_depth_removes_custom_cache_link(
    legacy_depth_cache, monkeypatch, tmp_path, nested
):
    client, parent, sdxl_name, depth_cache, _ = legacy_depth_cache
    cache_dir = Path(depth_cache.get_cache_dir())
    source = tmp_path / "local-depth"
    if nested:
        source = (
            tmp_path / "hub" / "models--example--custom-depth" / "snapshots" / "old"
        )
    source.mkdir(parents=True)
    weights = source / "checkpoint"
    weights.write_text("custom", encoding="utf-8")
    spec = image_registration("depth").copy(update={"model_uri": source.as_uri()})
    if nested:
        parent.controlnet = [spec.copy(update={"model_family": "controlnet"})]
        spec = parent

    async with client:
        await register_legacy_depth(client, spec, sdxl_name, monkeypatch)
        definition = tmp_path / "models" / "v2" / "image" / f"{spec.model_name}.json"
        assert definition.is_file()
        make_cache_link(cache_dir, source)
        assert Path(depth_cache.cache_for_controlnet_launch()).samefile(source)

        deleted = await client.delete(
            f"/v1/model_registrations/image/{spec.model_name}"
        )
        assert deleted.status_code == 200, deleted.text
        assert not definition.exists()
        link_remains = os.path.lexists(cache_dir)
        selected = Path(depth_cache.cache_for_controlnet_launch()) / "checkpoint"

    assert weights.read_text(encoding="utf-8") == "custom"
    assert (link_remains, selected.read_text(encoding="utf-8")) == (False, "built-in")


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["directory", "hub-link", "relocated-snapshot"])
async def test_unregister_legacy_depth_preserves_builtin_checkpoint(
    legacy_depth_cache, monkeypatch, tmp_path, layout
):
    client, _, sdxl_name, depth_cache, snapshot = legacy_depth_cache
    cache_dir = Path(depth_cache.get_cache_dir())
    # The registration's local URI can itself point to the built-in snapshot.
    target = snapshot
    if layout == "relocated-snapshot":
        target = tmp_path / "snapshot-storage"
        snapshot.rename(target)
        make_cache_link(snapshot, target)
    spec = image_registration("depth").copy(update={"model_uri": target.as_uri()})

    async with client:
        await register_legacy_depth(client, spec, sdxl_name, monkeypatch)
        if layout == "directory":
            assert Path(depth_cache.cache_for_controlnet_launch()) == cache_dir
        else:
            make_cache_link(cache_dir, target)
        checkpoint = cache_dir / "checkpoint"
        deleted = await client.delete("/v1/model_registrations/image/depth")
        assert deleted.status_code == 200, deleted.text

    assert checkpoint.read_text(encoding="utf-8") == "built-in"
    if layout != "directory":
        assert cache_dir.samefile(snapshot)
