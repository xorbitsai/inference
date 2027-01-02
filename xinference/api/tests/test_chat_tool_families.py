# CI: linux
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

import copy
import json
import pickle
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException
from xoscar.utils import wrap_exception

from ...core.exceptions import ModelNotReadyError
from ...core.supervisor import ReplicaInfo, SupervisorActor
from ...core.worker import WorkerActor
from ...model import llm
from ...model.llm.llm_family import BUILTIN_LLM_FAMILIES
from ...model.llm.sglang.core import SGLANGChatModel
from ...model.llm.tool_parsers import TOOL_PARSERS
from ...model.llm.transformers.core import PytorchChatModel
from ...model.llm.utils import MINICPM5_TOOL_CALL_FAMILY, QWEN_TOOL_CALL_FAMILY
from ...model.llm.vllm.core import VLLMChatModel
from .. import restful_api
from ..handlers import chat as chat_handler
from .test_llm_request_abort import _new_api, _Request
from .test_model_request_logging import _app

TOOL_PARSER_FAMILIES = sorted(
    family.model_name
    for family in BUILTIN_LLM_FAMILIES
    if "tools" in family.model_ability and family.tool_parser in TOOL_PARSERS
)
TOOLS = [{"type": "function", "function": {"name": "get_weather"}}]
# The two requests the route refuses for a family outside the tool-call families.
TOOL_REQUESTS = {
    "tools": {
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": TOOLS,
    },
    "tool_result": {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "Sunny"},
        ]
    },
}


def _chat_api(monkeypatch, model_family):
    model = SimpleNamespace(
        uid=b"model",
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=b"{}"),
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_family": model_family})
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    return api, model


def _tool_request(request_kind):
    return _Request({"model": "model", **copy.deepcopy(TOOL_REQUESTS[request_kind])})


@pytest.mark.asyncio
@pytest.mark.parametrize("model_family", TOOL_PARSER_FAMILIES)
async def test_chat_completion_accepts_tools_for_tool_parser_families(
    monkeypatch, model_family
):
    api, model = _chat_api(monkeypatch, model_family)

    await api.create_chat_completion(_tool_request("tools"))

    assert list(model.chat.await_args.args[1]["tools"]) == TOOLS


def test_minicpm5_families_use_minicpm5_tool_parser():
    for name in ("minicpm5-1b", "minicpm5-2b"):
        family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == name)
        assert "tools" in family.model_ability
        assert family.tool_parser == "minicpm5"
        assert name in MINICPM5_TOOL_CALL_FAMILY


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
@pytest.mark.parametrize("model_family", ["Baichuan-M2", "QwQ-32B"])
async def test_chat_completion_accepts_tool_requests_for_families_listing_tools(
    monkeypatch, model_family, request_kind
):
    # Baichuan-M2 lists `tools` and, without a tool parser, was refused. QwQ-32B
    # is a Qwen2 reasoning family that already had the qwen parser.
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_family)
    assert "tools" in family.model_ability
    api, model = _chat_api(monkeypatch, model_family)

    await api.create_chat_completion(_tool_request(request_kind))

    model.chat.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
async def test_chat_completion_refuses_tool_requests_without_the_tools_ability(
    monkeypatch, request_kind
):
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "llama-2-chat")
    assert "tools" not in family.model_ability
    api, model = _chat_api(monkeypatch, family.model_name)

    with pytest.raises(HTTPException) as error:
        await api.create_chat_completion(_tool_request(request_kind))

    assert error.value.status_code == 400
    model.chat.assert_not_awaited()


@pytest.fixture(scope="module")
async def refreshed_tool_families(tmp_path_factory):
    name = "qwen3-refresh-test"
    alias_name = "qwen3-refresh-alias"
    catalog_dir = tmp_path_factory.mktemp("worker-catalog")
    source = Path(llm.__file__).with_name("models") / "qwen3.json"
    qwen = json.loads(source.read_text(encoding="utf-8"))[0]
    qwen["model_specs"] = qwen["model_specs"][:1]
    try:
        with pytest.MonkeyPatch.context() as worker:
            worker.setattr(
                "xinference.constants.XINFERENCE_MODEL_DIR", str(catalog_dir)
            )
            await WorkerActor.update_model_type(
                SimpleNamespace(),
                "llm",
                "a" * 40,
                catalog=[
                    dict(qwen, model_name=name),
                    dict(
                        qwen, model_name=alias_name, model_family=name, tool_parser=None
                    ),
                    dict(qwen, tool_parser=None),
                ],
            )
            selected = {}
            for case, key in (
                ("new_family", name),
                ("alias", alias_name),
                ("parser_removed", "qwen3"),
            ):
                family = llm.match_llm(key, download_hub="huggingface")
                assert family is not None
                selected[case] = family
            assert name in QWEN_TOOL_CALL_FAMILY
            assert "qwen3" not in QWEN_TOOL_CALL_FAMILY
            await WorkerActor.update_model_type(
                SimpleNamespace(), "llm", "b" * 40, catalog=[qwen]
            )
            assert name not in QWEN_TOOL_CALL_FAMILY
    finally:
        # The API process still has the catalog it loaded before the refresh.
        llm.register_builtin_model()

    assert name not in QWEN_TOOL_CALL_FAMILY
    assert "qwen3" in QWEN_TOOL_CALL_FAMILY
    # The launch sends the matched family to a process with the newer catalog.
    return pickle.loads(pickle.dumps(selected))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
@pytest.mark.parametrize("case", ["new_family", "alias", "parser_removed"])
async def test_chat_completion_uses_refreshed_worker_tool_capability(
    monkeypatch, refreshed_tool_families, case, request_kind, stream
):
    api, model = _chat_api(monkeypatch, "qwen3")
    describe = api._get_supervisor_ref.return_value.describe_model
    model.uid = b"model-rep1"
    if stream:

        async def chunks():
            yield {"data": '{"choices": []}'}

        model.chat.side_effect = lambda *args, **kwargs: chunks()
        model.decrease_serve_count = AsyncMock()

    path = "/v1/chat/completions"
    body = {"model": "model", "stream": stream, **TOOL_REQUESTS[request_kind]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(path, api.create_chat_completion)),
        base_url="http://test",
    ) as client:
        # An older worker description takes the API's existing Qwen path.
        control = await client.post(path, json=body)
        assert control.status_code == 200, control.text

        desc = refreshed_tool_families[case].to_description()
        assert "tools" in desc["model_ability"]
        describe.return_value = desc
        if case == "parser_removed":
            plain = dict(body, messages=TOOL_REQUESTS["tools"]["messages"])
            plain.pop("tools", None)
            for extra in ({}, {"tools": None}, {"tools": []}):
                control = await client.post(path, json={**plain, **extra})
                assert control.status_code == 200, control.text

        model.chat.reset_mock()
        response = await client.post(path, json=body)

    describe.assert_awaited_with("model", selected_replica_uid="model-rep1")
    if case == "parser_removed":
        assert response.status_code == 400, response.text
        message_type = "calls" if request_kind == "tools" else "messages"
        assert response.json()["detail"].endswith(
            f"does not support tool {message_type}"
        )
        model.chat.assert_not_awaited()
    else:
        assert response.status_code == 200, response.text[:300]
        model.chat.assert_awaited_once()
        messages, options = model.chat.await_args.args
        if request_kind == "tools":
            assert options["tools"] == TOOLS
        else:
            assert messages[-1] == TOOL_REQUESTS["tool_result"]["messages"][-1]
        if stream:
            assert "data: [DONE]" in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine",
    [PytorchChatModel, VLLMChatModel, SGLANGChatModel],
    ids=["transformers", "vllm", "sglang"],
)
async def test_matched_replica_renders_tool_schema_after_refresh(
    refreshed_tool_families, tmp_path, engine
):
    family = refreshed_tool_families["new_family"]
    assert family.to_description()["supports_chat_tools"] is True
    backend = engine("model-rep1", family, str(tmp_path), {})
    backend.prepare_parse_tool_calls()
    messages = TOOL_REQUESTS["tools"]["messages"]
    tools = copy.deepcopy(TOOLS)
    tools[0]["function"]["parameters"] = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
    }
    if engine is PytorchChatModel:
        backend._tokenizer = None
        prompt = backend._get_full_prompt(messages, tools, {})
    else:
        if engine is VLLMChatModel:
            backend._get_tokenizer = AsyncMock(return_value=None)
        prompt, *_ = await backend._prepare_chat_inputs(messages, {"tools": tools})

    assert json.dumps(tools[0]) in prompt


@pytest.mark.asyncio
async def test_admitted_alias_returns_structured_tool_calls(
    monkeypatch, refreshed_tool_families, tmp_path
):
    family = refreshed_tool_families["alias"]
    backend = PytorchChatModel("model-rep1", family, str(tmp_path))
    backend.prepare_parse_tool_calls()
    api, model = _chat_api(monkeypatch, family.model_name)
    model.uid = b"model-rep1"
    api._get_supervisor_ref.return_value.describe_model.return_value = (
        family.to_description()
    )

    def complete(messages, config, **kwargs):
        completion = {
            "id": "cmpl-test",
            "model": "model",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "text": '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>',
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
        result = backend._post_process_completion(
            family, backend.model_uid, completion, config["tools"]
        )
        return json.dumps(result).encode()

    model.chat.side_effect = complete
    path = "/v1/chat/completions"
    transport = httpx.ASGITransport(app=_app(path, api.create_chat_completion))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            path, json={"model": "model", **TOOL_REQUESTS["tools"]}
        )

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    message = choice["message"]
    assert message.get("tool_calls"), message
    (call,) = message["tool_calls"]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert choice["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
async def test_routed_tools_require_the_selected_description(monkeypatch, request_kind):
    api, model = _chat_api(monkeypatch, "qwen3")
    model.uid = b"model-rep1"
    monkeypatch.setattr(
        chat_handler,
        "require_chat_model",
        AsyncMock(return_value=(model, False, False)),
    )
    describe = api._get_supervisor_ref.return_value.describe_model
    describe.side_effect = [ModelNotReadyError(), {"supports_chat_tools": True}]
    body = {"model": "model", "routing_key": "key", **TOOL_REQUESTS[request_kind]}

    path = "/v1/chat/completions"
    transport = httpx.ASGITransport(app=_app(path, api.create_chat_completion))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(path, json=body)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    describe.assert_awaited_once_with("model", selected_replica_uid="model-rep1")
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
async def test_routed_tools_retry_when_selected_worker_description_disappears(
    monkeypatch, request_kind
):
    api, model = _chat_api(monkeypatch, "qwen3")
    model.uid = b"model-rep1"
    supervisor = api._get_supervisor_ref.return_value
    supervisor.get_chat_model = AsyncMock(return_value=(model, False))
    replicas = ReplicaInfo(replica=2, scheduler=iter([0, 1]), active_replica_ids=[0, 1])
    supervisor._model_uid_to_replica_info = {"model": replicas}
    supervisor._pd_model_mapping = {}
    supervisor.describe_model = partial(SupervisorActor.describe_model, supervisor)
    worker = SimpleNamespace(
        _model_uid_to_model_spec={
            "model-rep0": {"supports_chat_tools": True},
            "model-rep1": {"supports_chat_tools": True},
        },
        _model_uid_to_launch_args={},
    )
    supervisor._replica_model_uid_to_worker = {
        "model-rep0": worker,
        "model-rep1": worker,
    }

    async def describe_replica(model_uid):
        assert replicas.active_replica_ids == [0, 1]
        assert model_uid == "model-rep1"
        del worker._model_uid_to_model_spec[model_uid]
        try:
            return WorkerActor.describe_model(worker, model_uid)
        except ValueError as exc:
            # Xoscar prefixes the diagnostic but preserves the original args.
            raise wrap_exception(exc, message=f"[address=worker, pid=1] {exc}")

    worker.describe_model = AsyncMock(side_effect=describe_replica)
    body = {"model": "model", "routing_key": "key", **TOOL_REQUESTS[request_kind]}
    path = "/v1/chat/completions"
    transport = httpx.ASGITransport(app=_app(path, api.create_chat_completion))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(path, json=body)
        assert response.status_code == 503, response.text
        assert response.headers["Retry-After"] == "30"
        worker.describe_model.assert_awaited_once_with(model_uid="model-rep1")
        supervisor.get_chat_model.assert_awaited_once()
        assert supervisor.get_chat_model.await_args.args[1]
        assert "model-rep0" in worker._model_uid_to_model_spec

        worker.describe_model.side_effect = ValueError("Invalid model description")
        response = await client.post(path, json=body)
        assert response.status_code == 400, response.text
        assert response.json()["detail"] == "Invalid model description"

    model.chat.assert_not_awaited()
    with pytest.raises(ValueError, match="uid: unknown"):
        await supervisor.describe_model("unknown", selected_replica_uid="unknown-rep1")
