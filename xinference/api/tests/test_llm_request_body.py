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

import json
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import xoscar as xo
from fastapi import FastAPI, Request
from requests.exceptions import ReadTimeout

from ...core.pd_model import PDModelActor
from ...core.supervisor import SupervisorActor
from .. import restful_api
from .test_llm_null_params import _api
from .test_llm_request_abort import _new_api
from .test_model_request_logging import _app

ROUTES = {
    "/v1/completions": ("create_completion", '{"model": "m", "prompt": "hi"'),
    "/v1/chat/completions": (
        "create_chat_completion",
        '{"model": "m", "messages": [{"role": "user", "content": "hi"}]',
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity,owned,legacy,probe_error",
    [
        (4096, True, False, None),
        (None, True, False, None),
        (8192, False, False, None),
        (8192, True, True, None),
        (8192, True, False, RuntimeError("The model is stopping")),
        (8192, True, False, ReadTimeout("Backend runtime metadata timed out")),
    ],
)
async def test_assistant_chat_rejects_incompatible_admitted_model(
    monkeypatch, capacity, owned, legacy, probe_error
):
    from ...core.tests.test_request_tracking import _streaming_actor

    actor, _, _ = _streaming_actor("chat", native=True)
    expected_setup_id = "a" * 32
    actor._assistant_setup_id = expected_setup_id if owned else None
    actor._model.async_chat = AsyncMock()

    async def read_context():
        # A probe before chat admission would let a reload replace the engine.
        assert actor._serve_count == 1
        return capacity

    actor.get_runtime_context_length = AsyncMock(side_effect=read_context)
    model = SimpleNamespace(
        uid=b"m-rep0",
        chat=AsyncMock() if legacy else actor.chat,
        is_vllm_backend=AsyncMock(return_value=False),
    )
    if not legacy:
        model.get_assistant_runtime_context_length = AsyncMock(
            return_value=capacity, side_effect=probe_error
        )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(
            describe_model=AsyncMock(
                return_value={"model_name": "m", "model_engine": "llama.cpp"}
            )
        )
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)

    async def resolve_model(_alias):
        return "m"

    async def handler(request: Request):
        async with AsyncExitStack() as reservations:
            return await api._create_chat_completion(
                request,
                reservations,
                resolve_model=resolve_model,
                minimum_context_window=None if probe_error is not None else 8192,
                expected_assistant_setup_id=expected_setup_id,
            )

    path = "/v1/assistant/inference/v1/chat/completions"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(path, handler)), base_url="http://test"
    ) as client:
        response = await client.post(
            path,
            json={
                "model": "assistant",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert response.status_code == 503
    if legacy:
        assert "Relaunch" in response.json()["detail"]
        model.chat.assert_not_awaited()
        actor.get_runtime_context_length.assert_not_awaited()
    elif probe_error is not None:
        assert response.json() == {
            "detail": "The selected assistant model is not ready."
        }
        actor.get_runtime_context_length.assert_not_awaited()
    elif not owned:
        assert "does not belong" in response.json()["detail"]
        actor.get_runtime_context_length.assert_not_awaited()
    elif capacity is None:
        assert "unavailable" in response.json()["detail"]
        actor.get_runtime_context_length.assert_awaited_once()
    else:
        assert response.json()["detail"]["context_window"] == capacity
        actor.get_runtime_context_length.assert_awaited_once()
    actor._model.async_chat.assert_not_awaited()
    assert actor._serve_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize(
    "body,detail",
    [
        ("truncated", "Request body must be valid JSON"),
        ("truncated-stream", "Request body must be valid JSON"),
        ("decoder-recursion", "Request body must be valid JSON"),
        ("[]", "Request body must be a JSON object"),
        ("null", "Request body must be a JSON object"),
    ],
)
async def test_llm_routes_reject_a_body_that_is_not_a_json_object(
    monkeypatch, path, body, detail
):
    handler, prefix = ROUTES[path]
    if body == "truncated":
        body = prefix
    elif body == "truncated-stream":
        body = prefix + ', "stream": true'
    elif body == "decoder-recursion":
        # Some Python 3.14 builds can decode even 100,000 nested arrays.
        # Exercise the decoder error independently of the interpreter's limit.
        monkeypatch.setattr(Request, "json", AsyncMock(side_effect=RecursionError))
        body = prefix + "}"
    require_model = AsyncMock()
    monkeypatch.setattr(restful_api, "require_model", require_model)
    api = _new_api()
    api._get_supervisor_ref = AsyncMock()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=_app(path, getattr(api, handler)), raise_app_exceptions=False
        ),
        base_url="http://test",
    ) as client:
        response = await client.post(
            path, content=body, headers={"content-type": "application/json"}
        )

    assert response.status_code == 400
    assert response.json() == {"detail": detail}
    require_model.assert_not_awaited()
    api._get_supervisor_ref.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt,expected",
    [("hi", "hi"), (["hi"], "hi"), ([], None), (["a", "b"], None), ([1], None)],
)
async def test_completion_accepts_a_list_with_a_single_prompt(
    monkeypatch, prompt, expected
):
    api, model = _api(monkeypatch, generate=AsyncMock(return_value=b"{}"))
    path = "/v1/completions"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(path, api.create_completion)),
        base_url="http://test",
    ) as client:
        response = await client.post(path, json={"model": "m", "prompt": prompt})

    if expected is None:
        assert response.status_code == 422
        assert "exactly one string" in response.text
        model.generate.assert_not_awaited()
    else:
        assert response.status_code == 200
        assert model.generate.await_args.args[0] == expected


class _PDStage(xo.Actor):
    def __init__(self, prefill=False):
        super().__init__()
        self.prefill = prefill
        self.error = None
        self.context_guard = None

    async def set_error(self, error):
        self.error = error

    async def prepare_anthropic_request(self, messages, config):
        return dict(messages=messages, generate_config=config, input_tokens=1)

    async def abort_request(self, *args, **kwargs):
        return "DONE"

    async def decrease_serve_count(self, **kwargs):
        pass

    def get_context_guard(self):
        return self.context_guard

    @xo.generator
    async def chat(self, messages, config, **kwargs):
        self.context_guard = kwargs.get("_minimum_context_window")
        if self.prefill:
            return {"_pd_kv_transfer_params": {"do_remote_prefill": True}}
        if self.error is not None:
            raise self.error
        if config.get("stream"):

            async def reply():
                yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'

            return reply()
        return json.dumps(
            dict(
                id="completion-1",
                model="pd",
                created=1,
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        message=dict(role="assistant", content="ok"),
                        finish_reason="stop",
                    )
                ],
                usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        ).encode()

    generate = chat


class _AssistantPDStage(_PDStage):
    def get_assistant_runtime_context_length(self):
        return 40960


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("unavailable", [None, "prefill", "decode", "missing-decode"])
async def test_assistant_chat_checks_the_serving_actors_of_a_pd_router(
    monkeypatch, stream, unavailable
):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        stages = {}
        for role in ("prefill", "decode"):
            stages[role] = await xo.create_actor(
                _PDStage if role == unavailable else _AssistantPDStage,
                role == "prefill",
                uid=f"pd-{role}",
                address=pool.external_address,
            )
        router = await xo.create_actor(
            PDModelActor,
            "pd",
            model_engine="vllm",
            transport_backend="nixl",
            uid=f"pd-{PDModelActor.default_uid()}",
            address=pool.external_address,
        )
        await router.add_prefill_actor("pd-rep0", stages["prefill"])
        if unavailable != "missing-decode":
            await router.add_decode_actor("pd-rep1", stages["decode"])
        supervisor = SimpleNamespace(
            _pd_model_mapping={"pd": router},
            _pd_roles={"pd": {0: "prefill", 1: "decode"}},
            describe_model=AsyncMock(
                return_value={"model_name": "qwen3", "model_engine": "vLLM"}
            ),
        )
        for name in ("_select_model", "get_model", "get_chat_model"):
            setattr(
                supervisor, name, getattr(SupervisorActor, name).__get__(supervisor)
            )
        api = _new_api()
        api._get_supervisor_ref = AsyncMock(return_value=supervisor)
        api._uid_to_model_name = {}
        monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)

        async def resolve_model(_alias):
            return "pd"

        async def handler(request: Request):
            async with AsyncExitStack() as reservations:
                return await api._create_chat_completion(
                    request,
                    reservations,
                    resolve_model=resolve_model,
                    minimum_context_window=8192,
                )

        path = "/v1/assistant/inference/v1/chat/completions"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app(path, handler)),
            base_url="http://test",
        ) as client:
            payload = _pd_body("chat/completions", stream=stream)
            if stream:
                payload["routing_key"] = "assistant"
            response = await client.post(path, json=payload)

        if unavailable:
            assert response.status_code == 503
            detail = "not ready" if unavailable == "missing-decode" else "Relaunch"
            assert detail in response.json()["detail"]
        else:
            assert response.status_code == 200, response.text
            if stream:
                assert '"content":"ok"' in response.text
                assert "[DONE]" in response.text
            else:
                assert response.json()["choices"][0]["message"]["content"] == "ok"
        expected_guard = None if unavailable else 8192
        for stage in stages.values():
            assert await stage.get_context_guard() == expected_guard


@pytest.fixture
async def pd_api(monkeypatch):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        prefill = await xo.create_actor(
            _PDStage, True, address=pool.external_address, uid=b"prefill"
        )
        decode = await xo.create_actor(
            _PDStage, address=pool.external_address, uid=b"decode"
        )
        model = await xo.create_actor(
            PDModelActor,
            "pd",
            model_engine="heterogeneous",
            address=pool.external_address,
            uid=b"pd",
        )
        await model.add_prefill_actor("p", prefill)
        await model.add_decode_actor("d", decode)
        api = object.__new__(restful_api.RESTfulAPI)
        api._advanced_auth_service = None
        api._uid_to_model_name = {}
        api._check_model_access = lambda *args: None
        api._set_trace_model = api._set_trace_model_type = lambda *args: None
        api._report_error_event = AsyncMock()
        api._get_supervisor_ref = AsyncMock(
            return_value=SimpleNamespace(
                describe_model=AsyncMock(
                    return_value={"model_name": "pd", "model_engine": "vLLM"}
                ),
                resolve_token_router_runtime=AsyncMock(return_value=None),
            )
        )
        monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
        monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
        app = FastAPI()
        for endpoint, handler in (
            ("completions", api.create_completion),
            ("chat/completions", api.create_chat_completion),
            ("responses", api.create_response),
            ("messages", api.create_message),
        ):
            app.add_api_route("/v1/" + endpoint, handler, methods=["POST"])
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"anthropic-version": "2023-06-01"},
            ) as client:
                yield client, decode, model.address
        finally:
            await xo.destroy_actor(model)
            await xo.destroy_actor(prefill)
            await xo.destroy_actor(decode)


def _pd_body(endpoint, **kwargs):
    body = dict(model="pd", max_tokens=8, **kwargs)
    body.update(
        {"prompt": "hi"}
        if endpoint == "completions"
        else (
            {"input": "hi"}
            if endpoint == "responses"
            else {"messages": [{"role": "user", "content": "hi"}]}
        )
    )
    return body


_PD_N_ERROR = "PD KV handoff currently requires n=1"
_PD_SAMPLING_ERROR = (
    "Cross-engine PD does not yet transfer structured sampling or logprobs"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint,options,detail",
    [
        ("chat/completions", {"n": 2}, _PD_N_ERROR),
        ("completions", {"n": 2}, _PD_N_ERROR),
        (
            "responses",
            {"text": {"format": {"type": "json_object"}}},
            _PD_SAMPLING_ERROR,
        ),
        (
            "messages",
            {
                "output_config": {
                    "format": {"type": "json_schema", "schema": {"type": "object"}}
                }
            },
            _PD_SAMPLING_ERROR,
        ),
    ],
)
async def test_pd_request_limits_are_client_errors(pd_api, endpoint, options, detail):
    client, _, address = pd_api
    response = await client.post("/v1/" + endpoint, json=_pd_body(endpoint, **options))
    assert response.status_code == 400
    data = response.json()
    if endpoint in ("responses", "messages"):
        assert data["error"]["type"] == "invalid_request_error"
        assert data["error"]["message"] == detail
    else:
        assert data["detail"] == detail
    assert address not in response.text and "[address=" not in response.text


@pytest.mark.asyncio
async def test_pd_valid_request(pd_api):
    client, _, _ = pd_api
    response = await client.post(
        "/v1/chat/completions", json=_pd_body("chat/completions", n=1)
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "ok"


@pytest.mark.asyncio
async def test_pd_unrelated_actor_value_error_stays_500(pd_api):
    client, decode, _ = pd_api
    # An engine's ValueError with the same message is not a router validation.
    await decode.set_error(ValueError(_PD_N_ERROR))
    response = await client.post(
        "/v1/chat/completions", json=_pd_body("chat/completions")
    )
    assert response.status_code == 500


@pytest.mark.asyncio
async def test_pd_streaming_rejection_before_headers(pd_api):
    client, _, address = pd_api
    response = await client.post(
        "/v1/responses",
        json=_pd_body(
            "responses", stream=True, text={"format": {"type": "json_object"}}
        ),
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"] == _PD_SAMPLING_ERROR
    assert address not in response.text and "[address=" not in response.text


@pytest.mark.asyncio
async def test_pd_streaming_rejection_after_headers_keeps_status(pd_api):
    client, _, address = pd_api
    response = await client.post(
        "/v1/chat/completions",
        json=_pd_body("chat/completions", stream=True, guided_json={"type": "object"}),
    )
    assert response.status_code == 200
    events = [
        json.loads(line[5:])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert events == [{"error": _PD_SAMPLING_ERROR}]
    assert address not in response.text and "[address=" not in response.text
