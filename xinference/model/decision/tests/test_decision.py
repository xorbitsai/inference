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
import importlib.metadata
import io
import json
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
from httpx import Client, HTTPStatusError, MockTransport, Response

from xinference.api.schemas.decisions import SystemOneRequest
from xinference.core.exceptions import InvalidModelRequestError, RequestQueueFullError
from xinference.core.model import ModelActor
from xinference.core.replica_load import EngineLoad, ReplicaLoad
from xinference.core.utils import parse_model_version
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
    ],
    ids=["max-model-len", "sglang-memory-fraction"],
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
    ],
)
async def test_decision_admission_queues_moves_and_drains_all_engines(
    tmp_path, monkeypatch, name, engine
):
    async def local_actor_call(target, method, *args, **kwargs):
        kwargs.pop("_rpc_parent_metadata")
        return await getattr(target, method)(*args, **kwargs)

    monkeypatch.setattr("xinference.core.model.actor_call", local_actor_call)
    admission = {
        "concurrency_per_replica": 8,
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
    waiting = None
    try:
        await asyncio.wait_for(started.wait(), 2)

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
        assert calls == [(0, "running"), (1, "waiting")]
        assert await donor.abort_request("r1", block_duration=0) == "DONE"
        await asyncio.sleep(0)
        assert not await donor.begin_replica_drain(0)
        assert await donor.get_replica_load() == ReplicaLoad(0, 0, 0, engine_running=1)
    finally:
        finish.set()
        await asyncio.gather(
            *(task for task in (running, waiting) if task is not None),
            return_exceptions=True,
        )
    assert running.cancelled()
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
