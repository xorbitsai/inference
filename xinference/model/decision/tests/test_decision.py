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

import asyncio
import base64
import hashlib
import importlib.metadata
import io
import json
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from httpx import Client, HTTPStatusError, MockTransport, Response

from xinference.api.schemas.decisions import SystemOneRequest
from xinference.core.exceptions import InvalidModelRequestError, RequestQueueFullError
from xinference.core.model import ModelActor
from xinference.core.replica_config import ReplicaConfig
from xinference.core.replica_load import EngineLoad, ReplicaLoad
from xinference.core.utils import (
    filter_virtualenv_packages_by_markers,
    parse_model_version,
)
from xinference.model.core import create_model_instance
from xinference.model.decision import core, runtime
from xinference.model.decision.runtime import (
    GGUFDecisionModel,
    HTTPDecisionModel,
    MLXDecisionLibraryModel,
    MLXDecisionModel,
    TransformersDecisionModel,
)

REQUEST = {
    "model": "decision-service",
    "state": {"ticket": "My card was charged twice."},
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "Which team should handle it?",
            "criteria": ["billing", "shipping"],
        }
    },
}


@pytest.mark.parametrize(
    "engine, kind, format, quantization",
    [
        ("vllm", HTTPDecisionModel, "pytorch", "none"),
        ("sglang", HTTPDecisionModel, "pytorch", "none"),
        ("llama.cpp", GGUFDecisionModel, "gguf", "Q4_K_M"),
        ("transformers", TransformersDecisionModel, "pytorch", "none"),
        ("mlx", MLXDecisionModel, "mlx", "8bit"),
    ],
)
def test_model_creation_for_all_native_engines(
    tmp_path, engine, kind, format, quantization
):
    model = create_model_instance(
        "replica",
        "decision",
        "clef-flash",
        engine,
        model_format=format,
        quantization=quantization,
        model_path=str(tmp_path),
    )
    assert isinstance(model, kind)
    assert model.model_family.model_format == format
    assert model.model_family.quantization == quantization
    assert parse_model_version(model.model_family.cache_name, "decision") == (
        "clef-flash",
        format,
        quantization,
    )


@pytest.mark.parametrize(
    "engine, invalid, valid, error",
    [
        (
            "transformers",
            {"max_model_len": 100000},
            {"max_model_len": 2048, "mem_fraction_static": 1.5},
            "Decision max_model_len must be an integer from 1 to 16384.",
        ),
        (
            "sglang",
            {"mem_fraction_static": 1.5},
            {"mem_fraction_static": 0.91},
            "SGLang mem_fraction_static must be between 0 and 1.",
        ),
        (
            "transformers",
            {"batch_size": 0},
            {"batch_size": 2, "batch_interval": 0.01},
            "Decision batch_size must be a positive integer.",
        ),
        (
            "transformers",
            {"batch_size": 2.5},
            {"batch_size": 2, "batch_interval": 0.01},
            "Decision batch_size must be a positive integer.",
        ),
        (
            "transformers",
            {"batch_interval": -1},
            {"batch_size": 2, "batch_interval": 0.01},
            "Decision batch_interval must be finite and nonnegative.",
        ),
    ],
    ids=[
        "max-model-len",
        "sglang-memory-fraction",
        "batch-size-zero",
        "batch-size-float",
        "batch-interval-negative",
    ],
)
def test_decision_launch_validates_options_before_caching(
    tmp_path, monkeypatch, engine, invalid, valid, error
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from xinference.api.oauth2.advanced import audit
    from xinference.api.restful_api import RESTfulAPI

    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(core.CacheManager, "cache", cache)
    monkeypatch.setattr(audit, "update_model_cache", Mock())

    async def launch_builtin_model(**kwargs):
        return create_model_instance(**kwargs).model_uid

    api = object.__new__(RESTfulAPI)
    api._uid_to_model_name = {}
    api._get_supervisor_ref = AsyncMock(
        return_value=Mock(launch_builtin_model=launch_builtin_model)
    )
    app = FastAPI()
    app.post("/v1/models")(api.launch_model)
    payload = {
        "model_name": "clef-flash",
        "model_type": "decision",
        "model_engine": engine,
        "download_hub": "huggingface",
    }
    with TestClient(app) as client:
        response = client.post(
            "/v1/models", json={**payload, "model_uid": "ok", **valid}
        )
        assert response.status_code == 200, response.text
        cache.assert_called_once()
        cache.reset_mock()

        response = client.post(
            "/v1/models", json={**payload, "model_uid": "bad", **invalid}
        )
        assert response.status_code == 400, response.text
        assert response.json() == {"detail": error}
        cache.assert_not_called()


@pytest.mark.parametrize(
    "options, error",
    [
        pytest.param({"batch_size": 0}, "batch_size", id="size-zero"),
        pytest.param(
            {"batch_interval": float("nan")}, "batch_interval", id="interval-nan"
        ),
    ],
)
def test_d3_launch_validates_batch_options_before_caching(
    tmp_path, monkeypatch, options, error
):
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(core.CacheManager, "cache", cache)

    with pytest.raises(ValueError, match=error):
        create_model_instance(
            "replica", "decision", "d3-edge", "Transformers", **options
        )

    cache.assert_not_called()


@pytest.mark.parametrize("name", ["clef-flash", "d3-edge"])
@pytest.mark.parametrize(
    "options, expected",
    [
        pytest.param({}, (1, 0.25), id="omitted"),
        pytest.param(
            {"batch_size": None, "batch_interval": 0}, (1, 0.0), id="zero-interval"
        ),
        pytest.param(
            {"batch_size": "2", "batch_interval": "0.01"}, (2, 0.01), id="strings"
        ),
    ],
)
def test_cached_decision_batch_options(tmp_path, monkeypatch, name, options, expected):
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(core.CacheManager, "cache", cache)
    monkeypatch.setattr(runtime.BatchMixin, "batch_size", 8)
    monkeypatch.setattr(runtime.BatchMixin, "batch_interval", 0.125)

    model = create_model_instance(
        "replica", "decision", name, "Transformers", **options
    )

    cache.assert_called_once()
    # Simulate a model subprocess with different XINFERENCE_BATCH_* settings.
    monkeypatch.setattr(runtime.BatchMixin, "batch_size", 1)
    monkeypatch.setattr(runtime.BatchMixin, "batch_interval", 0.25)
    assert (model.batch_size, model.batch_interval) == expected


@pytest.mark.parametrize(
    "name, engine, kind",
    [
        ("clef-omni", "Transformers", TransformersDecisionModel),
        ("clef-flash", "vLLM", HTTPDecisionModel),
        ("clef-flash", "llama.cpp", GGUFDecisionModel),
    ],
)
def test_non_batched_decision_launch_ignores_batch_options(
    tmp_path, monkeypatch, name, engine, kind
):
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(core.CacheManager, "cache", cache)

    model = create_model_instance(
        "replica", "decision", name, engine, batch_size=0, batch_interval=-1
    )

    cache.assert_called_once()
    assert type(model) is kind


@pytest.fixture
def decision_runtime(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from xinference.api.restful_api import RESTfulAPI
    from xinference.api.routers import admin, models
    from xinference.core import supervisor as supervisor_module
    from xinference.core import worker as worker_module
    from xinference.core.cache_metadata import tag_model_type
    from xinference.core.cache_tracker import CacheTrackerActor
    from xinference.model.decision import get_decision_model_descriptions
    from xinference.model.decision.custom import generate_decision_description, registry

    builtin = core.BUILTIN_DECISION_MODELS["clef-flash"][0]
    specs = {s.model_hub: s for s in builtin.model_specs if s.model_format == "pytorch"}
    custom = builtin.copy(update={"model_name": "custom--decision", "model_specs": []})
    for rev in ("first", "second"):
        spec = specs["huggingface"].copy()
        spec.model_name = custom.model_name
        spec.model_id = f"owner/{rev}"
        spec.model_revision = rev
        custom.model_specs.append(spec)
    monkeypatch.setattr(registry, "families", {})
    registry.register(custom, persist=False)
    specs.update(zip(("custom-first", "custom-second"), custom.model_specs))

    tracker = CacheTrackerActor()
    tracker.record_model_version(
        tag_model_type(get_decision_model_descriptions(), "decision"), "worker:1"
    )
    tracker.record_model_version(
        tag_model_type(generate_decision_description(custom), "decision"), "worker:1"
    )
    for db in ("DOWNLOAD_TASK", "LAUNCH_HISTORY", "TOKEN_ROUTER"):
        monkeypatch.setattr(
            supervisor_module, f"XINFERENCE_{db}_DB_PATH", str(tmp_path / db)
        )
    supervisor = supervisor_module.SupervisorActor(
        local_deployment=True, shared_worker_address="worker:1"
    )
    supervisor.address = "supervisor:1"
    supervisor._cache_tracker_ref = SimpleNamespace(
        get_model_versions=AsyncMock(side_effect=tracker.get_model_versions)
    )
    supervisor._status_guard_ref = AsyncMock()

    worker = worker_module.WorkerActor.__new__(worker_module.WorkerActor)
    worker.address = "worker:1"
    worker.__init__(supervisor.address, None, MagicMock(), [])
    supervisor._worker_address_to_worker = {worker.address: worker}
    worker._status_guard_ref = supervisor._status_guard_ref
    worker.get_supervisor_ref = AsyncMock(return_value=supervisor)
    worker.get_model_count = AsyncMock(side_effect=worker.get_model_count)
    worker._get_progressor = AsyncMock(return_value=MagicMock())
    worker._create_virtual_env_manager = Mock(return_value=None)
    worker._allocate_subpool_devices = AsyncMock(return_value=({}, []))
    worker._spawn_subpool = AsyncMock(return_value="worker:2")
    worker._persist_launch_args = Mock()
    monkeypatch.setattr(worker_module, "XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    monkeypatch.setattr(core.CacheManager, "cache", lambda self: str(tmp_path))
    preflight = Mock(wraps=core.decision_engine_error)
    monkeypatch.setattr(core, "decision_engine_error", preflight)
    loaded = []

    async def create_actor(actor_cls, *, model, **kwargs):
        assert actor_cls is ModelActor
        return SimpleNamespace(
            need_create_pools=AsyncMock(return_value=False),
            load=AsyncMock(side_effect=lambda: loaded.append(model.model_family)),
            wait_for_load=AsyncMock(return_value=False),
        )

    monkeypatch.setattr(worker_module.xo, "create_actor", create_actor)
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._auth_service = api._advanced_auth_service = None
    api._uid_to_model_name = {}
    api._supervisor_ref = supervisor
    app = FastAPI()
    app.state.api = api
    app.post("/v1/cache/models")(admin.cache_model)
    api._router = app.router
    models.register_routes(api)
    with TestClient(app) as client:
        yield client, specs, loaded, preflight, supervisor


def _post_decision_version(client, uid, **options):
    body = {"model_type": "decision", "model_engine": "Transformers", "n_gpu": None}
    return client.post(
        "/v1/models/instance", json={**body, "model_uid": uid, **options}
    )


@pytest.mark.parametrize(
    "source",
    ["huggingface", "modelscope", "custom-first", "custom-second", "worker-only"],
)
def test_launch_advertised_decision_version(decision_runtime, monkeypatch, source):
    from xinference.core import supervisor as supervisor_module
    from xinference.model.decision.custom import registry

    client, specs, loaded, preflight, supervisor = decision_runtime
    expected = specs["custom-second" if source == "worker-only" else source]
    monkeypatch.setenv("XINFERENCE_MODEL_SRC", "huggingface")
    control = specs["huggingface"].cache_name
    response = _post_decision_version(client, "control", model_version=control)
    assert response.status_code == 200, response.text
    assert [spec.cache_name for spec in loaded] == [control]
    loaded.clear()

    if source == "worker-only":
        supervisor._shared_worker_address = None
        other = AsyncMock(address="other:1")
        other.resolve_decision_model_version.side_effect = ValueError
        other.get_model_count.return_value = 0
        other.get_gpu_allocation_status.return_value = {"total": []}
        supervisor._worker_address_to_worker[other.address] = other

        def parse_local(version, kind):
            with monkeypatch.context() as local:
                local.setattr(registry, "families", {})
                return parse_model_version(version, kind)

        monkeypatch.setattr(supervisor_module, "parse_model_version", parse_local)

    monkeypatch.setenv(
        "XINFERENCE_MODEL_SRC",
        "modelscope" if source != "modelscope" else "huggingface",
    )
    listing = client.get(f"/v1/models/decision/{expected.model_name}/versions")
    listing.raise_for_status()
    version = next(
        row["model_version"]
        for row in listing.json()
        if row["model_version"] == expected.cache_name
    )
    response = _post_decision_version(client, "by-version", model_version=version)
    assert response.status_code == 200, response.text
    assert preflight.call_args.args[1].cache_name == expected.cache_name
    (actual,) = loaded
    fields = {"model_hub", "model_id", "model_revision"}
    assert actual.dict(include=fields) == expected.dict(include=fields)


@pytest.mark.parametrize("case", ["unknown-digest", "empty", "missing"])
def test_invalid_decision_version_rejected_before_launch(decision_runtime, case):
    client, specs, loaded, _, _ = decision_runtime
    unknown = specs["custom-first"].cache_name.rsplit("--", 1)[0] + "--" + "0" * 24
    body = {
        "unknown-digest": {"model_version": unknown},
        "empty": {"model_version": ""},
    }
    response = _post_decision_version(client, "invalid", **body.get(case, {}))
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    if case == "unknown-digest":
        assert unknown in detail and "not registered" in detail
    else:
        assert "specify a Decision model version" in detail
    assert not loaded


def test_launch_decision_version_registered_only_on_worker(decision_runtime):
    client, specs, loaded, _, supervisor = decision_runtime
    other = AsyncMock(address="other:1")
    other.resolve_decision_model_version.side_effect = ValueError
    supervisor._worker_address_to_worker[other.address] = other
    placement = [{"devices": [{"worker_ip": other.address, "n_gpu": 0}]}]
    response = _post_decision_version(
        client,
        "pinned",
        model_version=specs["custom-second"].cache_name,
        n_gpu="auto",
        replica_config=placement,
    )
    assert response.status_code == 400, response.text
    assert "Each selected worker" in response.json()["detail"]
    assert not loaded
    other.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "placement", ["pinned", "automatic", "unresolved", "match-left", "cancelled"]
)
async def test_launch_decision_version_with_stalled_worker(
    decision_runtime, monkeypatch, placement
):
    from xinference.core import supervisor as supervisor_module

    _, specs, loaded, _, supervisor = decision_runtime
    worker = supervisor._worker_address_to_worker["worker:1"]
    supervisor._shared_worker_address = None
    stalled = AsyncMock(address="stalled:1")

    started = asyncio.Event()
    finished = asyncio.Event()

    async def stall(*args):
        if placement == "match-left":
            del supervisor._worker_address_to_worker[worker.address]
        started.set()
        try:
            await asyncio.Future()
        finally:
            finished.set()

    stalled.get_model_registration.side_effect = stall
    supervisor._worker_address_to_worker[stalled.address] = stalled
    monkeypatch.setattr(supervisor_module, "_WORKER_METADATA_RPC_TIMEOUT", 0.01)

    pinned = placement == "pinned"
    config = (
        [ReplicaConfig.from_dict({"devices": [{"worker_ip": worker.address}]})]
        if pinned
        else None
    )
    version = specs["huggingface"].cache_name
    launch = supervisor.launch_model_by_version(
        "demo",
        "decision",
        "Transformers",
        version,
        n_gpu="auto" if pinned else None,
        replica_config=config,
    )
    if placement == "cancelled":
        task = asyncio.create_task(launch)
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(finished.wait(), timeout=1)
        assert not loaded
    elif placement in {"unresolved", "match-left"}:
        if placement == "unresolved":
            worker.get_model_registration = AsyncMock(return_value=None)
        else:
            supervisor._local_worker_address = stalled.address
        with pytest.raises(RuntimeError, match=r"Could not resolve .*stalled:1"):
            await asyncio.wait_for(launch, timeout=1)
        assert not loaded
    else:
        assert await asyncio.wait_for(launch, timeout=1) == "demo"
        assert [spec.cache_name for spec in loaded] == [version]
    if pinned:
        stalled.get_model_registration.assert_not_awaited()
    else:
        stalled.get_model_registration.assert_awaited_once_with(
            "decision", specs["huggingface"].model_name
        )
    stalled.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_version_on_only_pinned_worker(decision_runtime):
    _, _, _, _, supervisor = decision_runtime
    supervisor._local_deployment = False
    supervisor._shared_worker_address = None
    pin = ReplicaConfig.from_dict({"devices": [{"worker_ip": "worker:1"}]})
    with pytest.raises(ValueError, match="is not registered"):
        await supervisor.launch_model_by_version(
            "demo", "decision", "Transformers", "absent", replica_config=[pin]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", ["automatic", "pinned"])
async def test_scale_up_uses_registered_decision_version(decision_runtime, placement):
    _, specs, loaded, _, supervisor = decision_runtime
    worker = supervisor._worker_address_to_worker["worker:1"]
    worker.get_launch_args = AsyncMock(side_effect=worker.get_launch_args)
    supervisor._status_guard_ref.get_replica_statuses.return_value = []
    other = AsyncMock(address="other:1")
    revision_a = specs["custom-first"].cache_name
    revision_b = specs["custom-second"].cache_name

    async def resolve(version):
        if version == revision_a:
            return parse_model_version(version, "decision")
        raise ValueError(f"Decision model version {version!r} is not registered.")

    async def launch_other(**kwargs):
        await resolve(kwargs["_xinference_decision_version"])

    other.resolve_decision_model_version.side_effect = resolve
    other.launch_builtin_model.side_effect = launch_other
    other.get_model_count.return_value = 0
    other.get_gpu_allocation_status.return_value = {"total": []}
    supervisor._worker_address_to_worker[other.address] = other

    model_uid = await supervisor.launch_model_by_version(
        "demo", "decision", "Transformers", revision_b, n_gpu=None
    )
    assert [spec.cache_name for spec in loaded] == [revision_b]

    if placement == "pinned":
        config = ReplicaConfig.from_dict(
            {"devices": [{"worker_ip": other.address, "n_gpu": 0}]}
        )
        with pytest.raises(ValueError, match="Each selected worker"):
            await supervisor.add_model_replica(model_uid, config)
        assert [spec.cache_name for spec in loaded] == [revision_b]
    else:
        result = await supervisor.add_model_replica(model_uid)
        assert result["worker_address"] == worker.address
        assert [spec.cache_name for spec in loaded] == [revision_b, revision_b]
        other.get_model_count.assert_not_awaited()
    other.launch_builtin_model.assert_not_awaited()


def test_cpu_launch_skips_gpu_engines(decision_runtime, monkeypatch):
    client, _, loaded, _, _ = decision_runtime
    monkeypatch.setattr(core, "system", lambda: "Linux")
    monkeypatch.setattr(core, "gpu_count", lambda: 1)
    response = client.post(
        "/v1/models",
        json={"model_type": "decision", "model_name": "d3-edge", "n_gpu": None},
    )
    assert response.status_code == 200, response.text
    assert [spec.model_engine for spec in loaded] == ["Transformers"]


@pytest.mark.parametrize("placement", [{"device": "cpu"}, {"n_gpu": None}])
def test_cpu_cache_matches_launch_on_gpu_worker(
    decision_runtime, monkeypatch, placement
):
    client, _, loaded, _, supervisor = decision_runtime
    monkeypatch.setattr(core, "system", lambda: "Linux")
    monkeypatch.setattr(core, "gpu_count", lambda: 1)
    worker = supervisor._worker_address_to_worker["worker:1"]
    payload = {
        "model_type": "decision",
        "model_name": "clef-flash",
        "download_hub": "huggingface",
    }
    resolve = worker._resolve_model_download_repositories
    assert resolve(payload)[0]["model_id"] == "Cloudflare/clef-flash"
    worker.cache_builtin_model = AsyncMock(wraps=worker.cache_builtin_model)
    payload.update(placement)
    cached = client.post("/v1/cache/models", json=payload)
    assert cached.status_code == 200, cached.text
    cached_payload = worker.cache_builtin_model.await_args.kwargs
    assert cached_payload["device"] == "cpu"
    assert cached_payload["_download_repositories"] == [
        {"model_hub": "huggingface", "model_id": "ggml-org/Clef-Flash-GGUF"}
    ]
    launched = client.post("/v1/models", json=payload)
    assert launched.status_code == 200, launched.text
    (spec,) = loaded
    assert spec.model_engine == cached.json()["model_engine"] == "llama.cpp"
    assert spec.cache_name == cached.json()["version_info"]["model_version"]


def test_engine_discovery_and_launch_selection(monkeypatch):
    monkeypatch.setattr(core, "system", lambda: "Linux")
    monkeypatch.setattr(core, "gpu_count", lambda: 1)

    def unavailable(package):
        raise importlib.metadata.PackageNotFoundError(package)

    monkeypatch.setattr(core, "version", unavailable)
    engines = core.get_decision_engines("clef-flash", False)
    assert "vllm>=0.34.0" in engines["vLLM"]
    engines = core.get_decision_engines("clef-flash", True)
    assert len(engines["vLLM"]) == 1
    assert len(engines["SGLang"]) == 1
    for engine in ("vLLM", "SGLang", "llama.cpp", "Transformers"):
        assert engines[engine][0]["replica_autoscaling"] is True
    assert "Apple Silicon" in engines["MLX"]
    assert core.match_decision_spec("clef-flash").model_engine == "vLLM"
    with pytest.raises(ValueError, match="no matching engine"):
        core.match_decision_spec("clef-flash", "sglang", "gguf")
    with pytest.raises(ValueError, match="no matching engine"):
        core.match_decision_spec("clef-flash", "tensorrt-llm")


@pytest.mark.parametrize(
    "name, quantization",
    [
        ("d3", "fp8"),
        ("d3-flash", "fp8-online"),
        ("d3-mini", "fp8-online"),
        ("d3-nano", "fp8-online"),
        ("d3-lite", "fp8-online"),
        ("d3-edge", "fp8-online"),
    ],
)
def test_d3_quantization_discovery_and_runtime(
    monkeypatch, tmp_path, name, quantization
):
    monkeypatch.setattr(core, "system", lambda: "Linux")
    monkeypatch.setattr(core, "gpu_count", lambda: 1)
    engines = core.get_decision_engines(name, True)
    assert "Apple Silicon" in engines["MLX"]
    assert [entry["quantization"] for entry in engines["vLLM"]] == [
        "none",
        quantization,
    ]
    assert core.match_decision_spec(name, "vLLM").quantization == "none"
    for hub in ("huggingface", "modelscope"):
        base_spec = core.match_decision_spec(name, "vLLM", "pytorch", "none", hub)
        selected = core.match_decision_spec(
            name, "vLLM", "pytorch", quantization.upper(), hub
        )
        assert selected.model_hub == hub
        assert selected.cache_name != base_spec.cache_name
        command = HTTPDecisionModel("replica", str(tmp_path), selected)._command(
            1234, "key"
        )
        if quantization == "fp8":
            assert selected.model_id == "vllm-sr/d3-FP8"
            assert "--quantization" not in command
            assert "--quantization-config" not in command
        else:
            assert (selected.model_id, selected.model_revision) == (
                base_spec.model_id,
                base_spec.model_revision,
            )
            assert command[command.index("--quantization") + 1] == "fp8_per_tensor"
            assert json.loads(command[command.index("--quantization-config") + 1]) == {
                "ignore": ["score", "re:visual.*"]
            }
    with pytest.raises(ValueError, match="no matching engine"):
        core.match_decision_spec(name, "SGLang", "pytorch", quantization)

    monkeypatch.setattr(core, "system", lambda: "Darwin")
    monkeypatch.setattr(core, "machine", lambda: "arm64")
    monkeypatch.setattr(core, "version_info", (3, 12))
    engines = core.get_decision_engines(name, True)
    assert [entry["quantization"] for entry in engines["MLX"]] == ["none"]
    assert engines["MLX"][0]["replica_autoscaling"] is True
    default_spec = core.match_decision_spec(name, download_hub="huggingface")
    assert default_spec.model_engine == "MLX"
    assert default_spec.mlx_backend == "mlx-decision"
    assert default_spec.cache_name == core.match_decision_spec(name, "vLLM").cache_name
    with pytest.raises(ValueError, match="no matching engine"):
        core.match_decision_spec(name, "MLX", "pytorch", quantization)


@pytest.mark.parametrize(
    "name",
    [
        "d3",
        "d3-flash",
        "d3-mini",
        "d3-nano",
        "d3-lite",
        "d3-edge",
        "clef-omni",
        "clef-flash",
    ],
)
def test_cpu_decision_engines(monkeypatch, name):
    monkeypatch.setattr(core, "system", lambda: "Linux")
    monkeypatch.setattr(core, "gpu_count", lambda: 0)
    engines = core.get_decision_engines(name, True)
    assert "visible GPU" in engines["vLLM"]
    assert [entry["quantizations"] for entry in engines["Transformers"]] == [["none"]]
    spec = core.match_decision_spec(name, model_format="pytorch")
    assert spec.model_engine == "Transformers"
    assert spec.transformers_backend == {
        "clef-omni": "clef",
        "clef-flash": "clef-flash",
    }.get(name, "d3")
    expected = (
        {"d3_format.py", "d3_runtime.py"}
        if name.startswith("d3")
        else {"joint_schema_model.py"}
    )
    assert set(spec.reference_sha256) == expected
    assert spec.reference_sha256.items() <= runtime._bundled_reference_hashes()
    packages = filter_virtualenv_packages_by_markers(
        spec.virtualenv.packages, spec.model_engine, None, target_sys_platform="linux"
    )
    assert any(pkg.startswith("transformers==") for pkg in packages)
    assert not any(pkg.startswith(("vllm", "mlx", "sglang")) for pkg in packages)


@pytest.mark.parametrize("name", ["d3-edge", "clef-flash", "clef-omni"])
def test_decision_transformers_requirements(monkeypatch, name):
    monkeypatch.setattr(
        core, "version", lambda pkg: "5.16.0" if pkg == "transformers" else "99"
    )
    assert (
        "transformers>=5.17.0" in core.get_decision_engines(name, False)["Transformers"]
    )
    assert isinstance(core.get_decision_engines(name, True)["Transformers"], list)
    monkeypatch.setattr(
        core, "version", lambda pkg: "5.17.0" if pkg == "transformers" else "99"
    )
    assert isinstance(core.get_decision_engines(name, False)["Transformers"], list)


def test_d3_mlx_requirements_are_independent_of_clef(monkeypatch):
    monkeypatch.setattr(core, "system", lambda: "Darwin")
    monkeypatch.setattr(core, "machine", lambda: "arm64")
    monkeypatch.setattr(core, "version_info", (3, 11))
    packages = {"mlx-vlm": "0.8.1", "mlx-decision": "1.3.0"}

    def installed_version(package):
        if package not in packages:
            raise importlib.metadata.PackageNotFoundError(package)
        return packages[package]

    monkeypatch.setattr(core, "version", installed_version)

    assert "Python 3.12" in core.get_decision_engines("d3-edge", True)["MLX"]
    assert (
        core.get_decision_engines("clef-flash", False)["MLX"][0]["quantization"]
        == "8bit"
    )

    monkeypatch.setattr(core, "version_info", (3, 12))
    assert "mlx-decision>=1.4.0" in core.get_decision_engines("d3-edge", False)["MLX"]
    packages["mlx-decision"] = "1.4.0"
    assert (
        core.get_decision_engines("d3-edge", False)["MLX"][0]["quantization"] == "none"
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_mlx_discovery_keeps_available_variant(monkeypatch, reverse):
    monkeypatch.setattr(core, "system", lambda: "Darwin")
    monkeypatch.setattr(core, "machine", lambda: "arm64")
    monkeypatch.setattr(core, "version_info", (3, 11))
    model = core.get_decision_family("d3-edge")
    specs = [
        core.match_decision_spec("d3-edge", "MLX"),
        core.match_decision_spec("clef-flash", "MLX"),
    ]
    if reverse:
        specs.reverse()
    monkeypatch.setattr(
        core, "get_decision_family", lambda _: model.copy(update={"model_specs": specs})
    )
    available = core.get_decision_engines("d3-edge", True)["MLX"]
    assert [entry["quantization"] for entry in available] == ["8bit"]


def test_schema_preserves_order_and_null_choice_descriptions():
    raw = {
        **REQUEST,
        "questions": {
            **REQUEST["questions"],
            "score": {
                "type": "score",
                "instructions": "How urgent?",
                "criteria": ["lo", "hi"],
            },
            "expedite": {"type": "noul", "instructions": "Is it urgent?"},
        },
    }
    body = SystemOneRequest.parse_obj(raw).dict(exclude_none=True)
    assert list(body["questions"]) == ["route", "score", "expedite"]
    assert body["questions"]["route"]["criteria"] == {"billing": None, "shipping": None}
    assert body["questions"]["score"]["criteria"] == ["lo", "hi"]


@pytest.mark.parametrize(
    "image", ["https://example.com/a.jpg", "data:image/png;base64,invalid"]
)
def test_schema_rejects_unsupported_images(image):
    with pytest.raises(ValueError, match="base64"):
        SystemOneRequest.parse_obj({**REQUEST, "images": [image]})


@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
def test_http_engines_use_native_systemone_and_return_public_model_id(tmp_path, engine):
    spec = core.match_decision_spec("clef-flash", engine)
    model = HTTPDecisionModel("decision-service-0", str(tmp_path), spec)
    command = model._command(1234, "key")
    assert command[2].startswith("vllm." if engine == "vLLM" else "sglang.")
    assert command[-2:] == ["--served-model-name", "decision-service-0"]
    if engine == "SGLang":
        assert command[command.index("--mem-fraction-static") + 1] == "0.88"
    else:
        assert "--mem-fraction-static" not in command

    def handle(request):
        assert request.url.path == "/v1/systemone"
        payload = json.loads(request.content)
        assert payload == {**REQUEST, "model": "decision-service-0"}
        return Response(200, json={"model": payload["model"], "answers": {}})

    model._client = Client(base_url="http://127.0.0.1", transport=MockTransport(handle))
    assert model.decide(REQUEST)["model"] == REQUEST["model"]
    model.stop()


@pytest.mark.asyncio
async def test_vllm_decision_replica_reports_engine_load(tmp_path):
    pytest.importorskip("prometheus_client")
    spec = core.match_decision_spec("clef-flash", "vLLM")
    model = HTTPDecisionModel("replica", str(tmp_path), spec)
    model._process = Mock()
    model._process.poll.return_value = None
    waiting = "vllm:num_requests_waiting"
    running = "vllm:num_requests_running"
    metrics = (
        f'# TYPE {waiting} gauge\n{waiting}{{model_name="replica"}} 2.0\n'
        f'# TYPE {running} gauge\n{running}{{model_name="replica"}} 1.0\n'
    )

    def requests(request):
        assert request.url.path == "/metrics"
        return Response(200, text=metrics)

    with Client(
        base_url="http://127.0.0.1", transport=MockTransport(requests)
    ) as client:
        model._client = client
        assert await model.get_engine_load() == EngineLoad(waiting=2, running=1)
        metrics = f"{waiting} 0\n"
        assert await model.get_engine_load() is None
        metrics += f"{running} -1\n"
        assert await model.get_engine_load() is None
        model._process.poll.return_value = 1
        assert await model.get_engine_load() is None


@pytest.mark.parametrize("autoscaling", [False, True])
def test_sglang_decision_waits_for_first_scheduler_snapshot(
    tmp_path, monkeypatch, autoscaling
):
    spec = core.match_decision_spec("clef-flash", "SGLang")
    model = HTTPDecisionModel("replica", str(tmp_path), spec)
    monkeypatch.setattr(model, "check_runtime", lambda: None)
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(runtime.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(model, "stop", Mock())
    monkeypatch.setattr(runtime.time, "sleep", Mock())
    if autoscaling:
        model.enable_engine_load_reporting()

    paths = []

    loads = [{"num_waiting_reqs": 0, "num_running_reqs": 0}]

    def handle(request):
        paths.append(request.url.path)
        if request.url.path == "/v1/models":
            return Response(200, json={"data": [{"id": "replica"}]})
        assert request.url.path == "/v1/loads"
        assert request.url.params["include"] == "core"
        if autoscaling and paths.count("/v1/loads") == 1:
            return Response(200, json={"loads": []})
        return Response(200, json={"loads": loads})

    monkeypatch.setattr(
        runtime.httpx,
        "Client",
        lambda **kwargs: Client(transport=MockTransport(handle), **kwargs),
    )
    try:
        model.load()
        assert paths == (
            ["/v1/models", "/v1/loads", "/v1/loads"] if autoscaling else ["/v1/models"]
        )
        loads = [
            {"num_waiting_reqs": 1, "num_running_reqs": 2},
            {"num_waiting_reqs": 3, "num_running_reqs": 1},
        ]
        assert model._read_engine_load() == EngineLoad(waiting=4, running=3)
        loads = [{"num_waiting_reqs": 1, "num_running_reqs": True}]
        assert model._read_engine_load() is None
    finally:
        if model._client is not None:
            model._client.close()


def test_sglang_decision_load_timeout_preserves_probe_error(tmp_path, monkeypatch):
    spec = core.match_decision_spec("clef-flash", "SGLang")
    model = HTTPDecisionModel("replica", str(tmp_path), spec)
    model.enable_engine_load_reporting()
    monkeypatch.setattr(model, "check_runtime", Mock())
    monkeypatch.setattr(
        runtime.subprocess, "Popen", Mock(return_value=Mock(poll=lambda: None))
    )
    monkeypatch.setattr(runtime, "time", Mock(monotonic=Mock(side_effect=range(60))))

    def handle(request):
        if request.url.path == "/v1/models":
            return Response(200, json={"data": [{"id": "replica"}]})
        assert request.url.path == "/v1/loads"
        return Response(404)

    with Client(base_url="http://127.0.0.1", transport=MockTransport(handle)) as client:
        monkeypatch.setattr(runtime.httpx, "Client", lambda **kwargs: client)
        monkeypatch.setattr(model, "stop", client.close)
        with pytest.raises(
            TimeoutError, match="did not publish replica load metrics"
        ) as raised:
            model.load()

    cause = raised.value.__cause__
    assert isinstance(cause, HTTPStatusError)
    assert cause.response.status_code == 404
    assert cause.request.url.path == "/v1/loads"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, engine",
    [
        ("clef-flash", "vLLM"),
        ("clef-flash", "SGLang"),
        ("clef-flash", "llama.cpp"),
        ("clef-flash", "Transformers"),
        ("clef-flash", "MLX"),
        ("d3-edge", "MLX"),
        ("d3-edge", "Transformers"),
    ],
)
async def test_decision_admission_queues_moves_and_drains_all_engines(
    tmp_path, monkeypatch, name, engine
):
    async def local_actor_call(target, method, *args, **kwargs):
        kwargs.pop("_rpc_parent_metadata")
        return await getattr(target, method)(*args, **kwargs)

    monkeypatch.setattr("xinference.core.model.actor_call", local_actor_call)
    native = engine in {"vLLM", "SGLang"}
    admission = {
        "concurrency_per_replica": 2,
        "queue_capacity": 1,
        "queue_timeout_ms": 2000,
    }
    started = asyncio.Event()
    finish = Event()
    loop = asyncio.get_running_loop()
    calls = []

    async def replica(index):
        model = core.create_decision_model_instance(
            f"decision-{index}", name, engine, None, None, str(tmp_path), None
        )
        if isinstance(model, HTTPDecisionModel):
            monkeypatch.setattr(
                model, "get_engine_load", AsyncMock(return_value=EngineLoad())
            )

        def decide(payload):
            calls.append((index, payload["state"]))
            if index == 0:
                loop.call_soon_threadsafe(started.set)
                assert finish.wait(5)
            return {"state": payload["state"]}

        monkeypatch.setattr(model, "decide", decide)
        actor = ModelActor(
            "supervisor",
            "worker",
            model,
            f"decision-{index}",
            replica_admission=admission,
        )
        actor.record_metrics = AsyncMock()
        await actor.wait_for_load()
        return actor

    donor, receiver = [await replica(index) for index in range(2)]
    running = asyncio.create_task(donor.decide({"state": "running"}, request_id="r1"))
    second = waiting = None
    try:
        await asyncio.wait_for(started.wait(), 2)
        expected = [(0, "running")]
        if native:
            assert await donor.get_replica_load() == ReplicaLoad(
                0, 0, 1, engine_running=1
            )
            started.clear()
            second = asyncio.create_task(
                donor.decide({"state": "second"}, request_id="r3")
            )
            await asyncio.wait_for(started.wait(), 2)
            expected.append((0, "second"))

        async def wait_for_queue():
            while (await donor.get_replica_load()).queued != 1:
                await asyncio.sleep(0)

        waiting = asyncio.create_task(
            donor.decide({"state": "aborted"}, request_id="aborted")
        )
        await asyncio.wait_for(wait_for_queue(), 1)
        assert await donor.abort_request("aborted", block_duration=0) == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 1)
        assert (await donor.get_replica_load()).queued == 0

        waiting = asyncio.create_task(
            donor.decide({"state": "waiting"}, request_id="r2")
        )
        await asyncio.wait_for(wait_for_queue(), 1)
        with pytest.raises(RequestQueueFullError, match="queue is full"):
            await donor.decide({"state": "excess"})
        await asyncio.sleep(0.02)
        assert donor.redistribute_replica_requests(receiver, 1) == 1
        assert json.loads(await asyncio.wait_for(waiting, 1)) == {"state": "waiting"}
        assert calls == [*expected, (1, "waiting")]
        assert await donor.abort_request("r1", block_duration=0) == "DONE"
        await asyncio.sleep(0)
        assert not await donor.begin_replica_drain(0)
        if engine == "Transformers":
            assert await donor.get_replica_load() == ReplicaLoad(0, 0, 1)
        else:
            assert await donor.get_replica_load() == ReplicaLoad(
                0, 0, 0, engine_running=len(expected)
            )
    finally:
        finish.set()
        await asyncio.gather(
            *(task for task in (running, second, waiting) if task is not None),
            return_exceptions=True,
        )
        await asyncio.gather(
            donor._close_engine_load_reporting(),
            receiver._close_engine_load_reporting(),
        )
    assert running.cancelled()
    if second is not None:
        assert json.loads(second.result()) == {"state": "second"}
    assert await donor.begin_replica_drain(0)


def test_sglang_static_memory_fraction_can_be_overridden(tmp_path):
    spec = core.match_decision_spec("clef-flash", "SGLang")
    model = HTTPDecisionModel("replica", str(tmp_path), spec, mem_fraction_static=0.91)
    command = model._command(1234, "key")
    assert command[command.index("--mem-fraction-static") + 1] == "0.91"
    with pytest.raises(ValueError, match="mem_fraction_static"):
        HTTPDecisionModel("replica", str(tmp_path), spec, mem_fraction_static=1)


def test_http_engine_invalid_input_is_client_error(tmp_path):
    spec = core.match_decision_spec("clef-flash", "vLLM")
    model = HTTPDecisionModel("replica", str(tmp_path), spec)
    model._client = Client(
        base_url="http://127.0.0.1",
        transport=MockTransport(
            lambda _: Response(400, json={"error": {"message": "max context"}})
        ),
    )
    with pytest.raises(InvalidModelRequestError, match="max context"):
        model.decide(REQUEST)
    model.stop()


def test_mlx_adapter_preserves_native_probabilities(tmp_path, monkeypatch):
    import threading

    model = MLXDecisionModel(
        "replica", str(tmp_path), core.match_decision_spec("clef-flash", "MLX")
    )
    model._model = "model"
    model._processor = "processor"
    model._lock = threading.Lock()

    def predict(*args, **kwargs):
        assert kwargs["images"][0].size == (2, 2)
        return {
            "answers": {
                "route": {
                    "type": "choice",
                    "value": "billing",
                    "probabilities": {"billing": 0.8, "shipping": 0.2},
                    "metadata": {"confidence": 0.8},
                }
            },
            "usage": {"input_tokens": 42, "output_tokens": 0},
        }

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    model._predict = predict
    payload = {**REQUEST, "images": [url]}
    assert model.decide(payload) == {
        "model": REQUEST["model"],
        "answers": {
            "route": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {"billing": 0.8, "shipping": 0.2},
                "confidence": 0.8,
            }
        },
        "usage": {"input_tokens": 42, "output_tokens": 0},
    }


def test_d3_cpu_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "system", lambda: "Linux")
    monkeypatch.setattr(core, "gpu_count", lambda: 1)
    monkeypatch.setattr(core, "version", lambda package: "99")
    assert core.match_decision_spec("d3-edge").model_engine == "vLLM"
    model = create_model_instance(
        "replica",
        "decision",
        "d3-edge",
        None,
        model_path=str(tmp_path),
        device="cpu",
        max_model_len=2048,
    )
    assert isinstance(model, runtime.D3TransformersDecisionModel)
    d3 = Mock()
    monkeypatch.setattr(
        runtime, "_load_d3_reference", lambda path, spec: SimpleNamespace(D3=d3)
    )
    model.load()
    d3.from_pretrained.assert_called_once_with(
        tmp_path, device="cpu", max_length=2048, local_files_only=True
    )
    predict = d3.from_pretrained.return_value.system_one
    predict.return_value = {
        "model": "checkpoint",
        "answers": {"route": {"type": "choice", "choice": "billing"}},
        "usage": {"input_tokens": 42, "output_tokens": 0},
    }
    assert model.decide(REQUEST) == {**predict.return_value, "model": REQUEST["model"]}
    predict.assert_called_once_with(
        state=REQUEST["state"], questions=REQUEST["questions"], images=[]
    )
    predict.side_effect = ValueError("invalid question")
    with pytest.raises(InvalidModelRequestError, match="invalid question"):
        model.decide(REQUEST)


@pytest.mark.parametrize("filename", ["d3_format.py", "d3_runtime.py"])
def test_d3_reference_only_loads_pinned_sources(tmp_path, monkeypatch, filename):
    fmt = b"VALUE = 42"
    source = (
        b"from .d3_format import VALUE\nfrom . import d3_fast\nd3_fast.install(None)"
    )
    (tmp_path / "d3_format.py").write_bytes(fmt)
    (tmp_path / "d3_runtime.py").write_bytes(source)
    (tmp_path / "d3_fast.py").write_text("raise AssertionError('unverified extension')")
    spec = core.match_decision_spec("d3-edge", "Transformers")
    spec.reference_sha256 = {
        "d3_format.py": hashlib.sha256(fmt).hexdigest(),
        "d3_runtime.py": hashlib.sha256(source).hexdigest(),
    }
    trusted = frozenset(spec.reference_sha256.items())
    monkeypatch.setattr(runtime, "_bundled_reference_hashes", lambda: trusted)
    module = runtime._load_d3_reference(tmp_path, spec)
    assert module.VALUE == 42
    assert not any(key.startswith(module.__package__) for key in sys.modules)
    (tmp_path / filename).write_text("raise AssertionError('modified source')")
    with pytest.raises(ValueError, match="pinned Decision"):
        runtime._load_d3_reference(tmp_path, spec)


def test_reference_hashes_are_scoped_to_the_selected_model(tmp_path, monkeypatch):
    path = tmp_path / "joint_schema_model.py"
    source = b"VALUE = 42"
    path.write_bytes(source)
    digest = hashlib.sha256(source).hexdigest()
    monkeypatch.setattr(
        runtime, "_bundled_reference_hashes", lambda: {(path.name, digest)}
    )
    spec = core.match_decision_spec("clef-flash", "Transformers")
    # A file listed for another model still has to match this model's pin.
    with pytest.raises(ValueError, match="pinned Decision"):
        runtime._load_reference(path, spec, "_test_clef")
    spec.reference_sha256 = {}
    with pytest.raises(ValueError, match="pinned Decision"):
        runtime._load_reference(path, spec, "_test_clef")
    spec.reference_sha256 = None
    assert runtime._load_reference(path, spec, "_test_clef").VALUE == 42


def test_registration_cannot_authorize_its_own_reference_code(tmp_path):
    path = tmp_path / "joint_schema_model.py"
    path.write_text("raise AssertionError('untrusted registration')")
    spec = core.match_decision_spec("clef-flash", "Transformers")
    spec.reference_sha256 = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="pinned Decision"):
        runtime._load_reference(path, spec, "_test_clef")


def test_mlx_decision_library_adapter(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    class DecisionError(ValueError):
        pass

    response = {
        "model": "checkpoint",
        "answers": {
            "route": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {"billing": 0.8},
            }
        },
        "usage": {"input_tokens": 42, "output_tokens": 0},
        "truncated": False,
    }
    decide_request = Mock(return_value=SimpleNamespace(to_wire=lambda: response))
    load = Mock(return_value=SimpleNamespace(decide_request=decide_request))
    monkeypatch.setitem(
        sys.modules,
        "mlx_decision",
        SimpleNamespace(DecisionError=DecisionError, load=load),
    )
    model = create_model_instance(
        "replica",
        "decision",
        "d3-edge",
        "MLX",
        model_format="pytorch",
        quantization="none",
        model_path=str(tmp_path),
        max_model_len=2048,
    )
    assert isinstance(model, MLXDecisionLibraryModel)
    monkeypatch.setattr(model, "check_runtime", lambda: None)
    model.load()
    load.assert_called_once_with(tmp_path, max_input_tokens=2048)

    payload = {**REQUEST, "images": ["data:image/png;base64,AAAA"]}
    assert model.decide(payload) == {**response, "model": REQUEST["model"]}
    decide_request.assert_called_once_with(payload)
    decide_request.side_effect = DecisionError("unsupported question")
    with pytest.raises(InvalidModelRequestError, match="unsupported question"):
        model.decide(REQUEST)


@pytest.mark.asyncio
async def test_systemone_route_validates_and_dispatches(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from xinference.api import restful_api

    api = object.__new__(restful_api.RESTfulAPI)
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api.describe_model = AsyncMock(
        return_value=restful_api.JSONResponse({"model_type": "decision"})
    )
    model = Mock()
    model.decide = AsyncMock(return_value=b'{"answers": {}}')
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    app = FastAPI()
    app.post("/v1/systemone")(api.create_systemone)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        reply = await client.post("/v1/systemone", json=REQUEST)
        assert reply.status_code == 200
        assert reply.json() == {"answers": {}}
        api._check_model_access.assert_called_once()
        assert api._check_model_access.call_args.args[1:] == (
            REQUEST["model"],
            "decision",
        )
        assert model.decide.call_args.args[0]["questions"]["route"]["criteria"] == {
            "billing": None,
            "shipping": None,
        }
        assert model.decide.call_args.kwargs["request_id"].startswith("decision-")
        model.decide.side_effect = InvalidModelRequestError("invalid criterion")
        reply = await client.post("/v1/systemone", json=REQUEST)
        assert reply.status_code == 400
        assert reply.json()["detail"] == "invalid criterion"
        reply = await client.post("/v1/systemone", json={**REQUEST, "questions": {}})
        assert reply.status_code == 400
        assert model.decide.call_count == 2


@pytest.mark.asyncio
async def test_systemone_disconnect_aborts_and_keeps_fixed_replica_busy(
    tmp_path, monkeypatch
):
    from starlette.requests import Request

    from xinference.api import restful_api

    started = asyncio.Event()
    aborted = asyncio.Event()
    finish = Event()
    loop = asyncio.get_running_loop()

    def decide(payload):
        if payload["state"] == REQUEST["state"]:
            loop.call_soon_threadsafe(started.set)
            assert finish.wait(5)
        return {"answers": {}}

    spec = core.match_decision_spec("clef-flash", "llama.cpp")
    model = GGUFDecisionModel(REQUEST["model"], str(tmp_path), spec)
    monkeypatch.setattr(model, "decide", decide)
    actor = ModelActor("supervisor", "worker", model, "fixed-replica", request_limits=1)
    actor.record_metrics = AsyncMock()
    await actor.wait_for_load()
    actor.decide = AsyncMock(wraps=actor.decide)
    abort = actor.abort_request

    async def abort_by_id(request_id):
        assert await abort(request_id, block_duration=0) == "DONE"
        aborted.set()

    actor.abort_request = AsyncMock(side_effect=abort_by_id)
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=actor))
    api = object.__new__(restful_api.RESTfulAPI)
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api.describe_model = AsyncMock(
        return_value=restful_api.JSONResponse({"model_type": "decision"})
    )

    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {
                "type": "http.request",
                "body": json.dumps(REQUEST).encode(),
                "more_body": False,
            }
        await started.wait()
        return {"type": "http.disconnect"}

    request = Request(
        {"type": "http", "method": "POST", "path": "/v1/systemone"}, receive
    )
    inference = asyncio.create_task(api.create_systemone(request))
    next_request = {**REQUEST, "state": "next"}
    try:
        await asyncio.wait_for(aborted.wait(), 2)
        admitted_id = actor.decide.call_args.kwargs["request_id"]
        actor.abort_request.assert_awaited_once_with(admitted_id)
        assert actor._lock.locked()
        with pytest.raises(RuntimeError, match="Rate limit reached"):
            await actor.decide(next_request)
    finally:
        finish.set()
        response = await asyncio.wait_for(inference, 2)

    assert response.status_code == 499
    assert json.loads(await actor.decide(next_request)) == {"answers": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["decision", "LLM"])
async def test_systemone_routes_around_loading_replica_and_returns_503_when_draining(
    model_type,
):
    import itertools
    from types import SimpleNamespace

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from xinference.api import restful_api
    from xinference.core.exceptions import ModelNotReadyError
    from xinference.core.supervisor import ReplicaInfo, SupervisorActor
    from xinference.core.utils import build_replica_model_uid

    replica_1_uid = build_replica_model_uid(REQUEST["model"], 1)
    ready_model = SimpleNamespace(
        uid=replica_1_uid.encode(),
        decide=AsyncMock(return_value=b'{"answers": {"route": {"choice": "billing"}}}'),
        decision=AsyncMock(
            return_value=b'{"answers": {"route": {"choice": "billing"}}}'
        ),
        abort_request=AsyncMock(return_value="NO_OP"),
    )
    worker_1 = SimpleNamespace(
        get_model=AsyncMock(return_value=ready_model),
        describe_model=AsyncMock(
            return_value={"model_type": model_type, "model_name": REQUEST["model"]}
        ),
    )
    supervisor = SupervisorActor()
    info = ReplicaInfo(replica=2, scheduler=itertools.cycle([0, 1]))
    info.active_replica_ids = [0, 1]
    supervisor._model_uid_to_replica_info = {REQUEST["model"]: info}
    supervisor._replica_model_uid_to_worker = {replica_1_uid: worker_1}
    supervisor._replica_instances = {(REQUEST["model"], 0): 1, (REQUEST["model"], 1): 2}

    assert (await supervisor.describe_model(REQUEST["model"]))[
        "model_type"
    ] == model_type

    api = object.__new__(restful_api.RESTfulAPI)
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._apply_cache_salt = Mock()
    api._report_error_event = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)

    app = FastAPI()
    app.post("/v1/systemone")(api.create_systemone)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        reply = await client.post("/v1/systemone", json=REQUEST)
        assert reply.status_code == 200
        assert reply.json() == {"answers": {"route": {"choice": "billing"}}}
        worker_1.get_model.assert_awaited()
        worker_1.describe_model.assert_awaited_with(model_uid=replica_1_uid)

        method = ready_model.decision if model_type == "LLM" else ready_model.decide
        method.side_effect = ModelNotReadyError("Model replica is draining")
        draining_reply = await client.post("/v1/systemone", json=REQUEST)
        assert draining_reply.status_code == 503
        assert draining_reply.headers["Retry-After"] == "30"
