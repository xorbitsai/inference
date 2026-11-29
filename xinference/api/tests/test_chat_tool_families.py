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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

from ...core.exceptions import ModelNotReadyError
from ...core.worker import WorkerActor
from ...model import llm
from ...model.llm.llm_family import BUILTIN_LLM_FAMILIES
from ...model.llm.tool_parsers import TOOL_PARSERS
from ...model.llm.utils import MINICPM5_TOOL_CALL_FAMILY, QWEN_TOOL_CALL_FAMILY
from .. import restful_api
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
async def refreshed_tool_descriptions(tmp_path_factory):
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
    finally:
        # The API process still has the catalog it loaded before the refresh.
        llm.register_builtin_model()

    assert name not in QWEN_TOOL_CALL_FAMILY
    assert "qwen3" in QWEN_TOOL_CALL_FAMILY
    # A running launch can describe its matched family after another refresh.
    return {case: family.to_description() for case, family in selected.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
@pytest.mark.parametrize("case", ["new_family", "alias", "parser_removed"])
async def test_chat_completion_uses_refreshed_worker_tool_capability(
    monkeypatch, refreshed_tool_descriptions, case, request_kind, stream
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

        desc = refreshed_tool_descriptions[case]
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
@pytest.mark.parametrize("request_kind", TOOL_REQUESTS)
async def test_routed_tools_require_the_selected_description(monkeypatch, request_kind):
    api, model = _chat_api(monkeypatch, "qwen3")
    model.uid = b"model-rep1"
    monkeypatch.setattr(
        restful_api, "require_chat_model", AsyncMock(return_value=(model, False))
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
