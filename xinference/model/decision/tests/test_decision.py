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

import base64
import importlib.metadata
import io
import json

import pytest
from httpx import Client, MockTransport, Response

from xinference.api.schemas.decisions import SystemOneRequest
from xinference.core.exceptions import InvalidModelRequestError
from xinference.core.utils import parse_model_version
from xinference.model.core import create_model_instance
from xinference.model.decision import core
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
        model.decide.side_effect = InvalidModelRequestError("invalid criterion")
        reply = await client.post("/v1/systemone", json=REQUEST)
        assert reply.status_code == 400
        assert reply.json()["detail"] == "invalid criterion"
        reply = await client.post("/v1/systemone", json={**REQUEST, "questions": {}})
        assert reply.status_code == 400
        assert model.decide.call_count == 2
