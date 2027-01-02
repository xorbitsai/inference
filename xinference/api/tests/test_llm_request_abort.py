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

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from .. import restful_api, streaming
from ..handlers import anthropic as messages_handler
from ..handlers import chat as chat_handler
from ..handlers import responses as responses_handler


class _Request:
    client = "test-client"

    def __init__(self, body, headers=None):
        self._body = body
        self.headers = headers or {}
        self.state = SimpleNamespace()

    async def json(self):
        return self._body

    async def is_disconnected(self):
        return False


def _new_api():
    api = object.__new__(restful_api.RESTfulAPI)
    api._set_trace_model = MagicMock()
    api._set_trace_model_type = MagicMock()
    api._check_model_access = MagicMock()
    api._report_error_event = AsyncMock()
    api.handle_request_limit_error = MagicMock()
    return api


@pytest.fixture
async def admission_api(monkeypatch):
    import httpx
    from fastapi import FastAPI
    from xoscar.serialization import deserialize, serialize
    from xoscar.utils import wrap_exception

    from ...core.tests.test_request_priority import _close
    from ...core.tests.test_request_tracking import _streaming_actor

    actor, _, _ = _streaming_actor("chat", native=True)
    actor._model.async_generate = actor._model.async_chat
    streams, tasks, errors = [], [], []
    request_id = "admission-request"

    async def rpc(method, *args, target=None, **kwargs):
        error = None
        try:
            result = await asyncio.create_task(
                getattr(target or actor, method)(*args, **kwargs)
            )
        except Exception as exc:
            # Exercise xoscar's reducer and diagnostic wrapper, not just pickle.
            header, buffers = serialize(
                wrap_exception(exc, message=f"[address=worker:123, pid=42] {exc}")
            )
            error = deserialize(header, buffers)
            errors.append(error)
        if error is not None:
            # Do not attach the local exception as the remote error's context.
            raise error
        if hasattr(result, "__aiter__"):
            result._actor_ref, result._gc_destroy = actor, False
            streams.append(result)
        return result

    model = SimpleNamespace(
        uid=b"test-model-0",
        chat=AsyncMock(),
        generate=AsyncMock(),
        abort_request=AsyncMock(),
        decrease_serve_count=AsyncMock(),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        get_limit_mm_per_prompt=AsyncMock(return_value=None),
    )

    async def chat(*args, **kwargs):
        return await rpc("chat", *args, **kwargs)

    async def generate(*args, **kwargs):
        return await rpc("generate", *args, **kwargs)

    model.chat.side_effect, model.generate.side_effect = chat, generate
    api = _new_api()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(
            describe_model=AsyncMock(return_value={"model_family": "test-family"}),
            resolve_token_router_runtime=AsyncMock(return_value=None),
        )
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    app = FastAPI()
    for path, handler in (
        ("/v1/chat/completions", api.create_chat_completion),
        ("/v1/completions", api.create_completion),
        ("/v1/responses", api.create_response),
        ("/v1/messages", api.create_message),
        ("/anthropic/v1/messages", api.create_message),
    ):
        app.add_api_route(path, handler, methods=["POST"])

    async def reject(kind):
        if kind == "aborted":
            actor._cancel_running_task(request_id, block_duration=30)
            tasks.append(actor._running_tasks[request_id])
        elif kind == "stream":
            stream = await rpc("chat", [], {"stream": True}, request_id=request_id)
            assert stream is not None
        else:
            entered = asyncio.Event()

            async def running():
                actor._add_running_task(request_id)
                entered.set()
                await asyncio.Event().wait()

            tasks.append(asyncio.create_task(running()))
            await asyncio.wait_for(entered.wait(), 3)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        try:
            yield SimpleNamespace(
                client=client,
                actor=actor,
                model=model,
                api=api,
                reject=reject,
                request_id=request_id,
                errors=errors,
                rpc=rpc,
                tasks=tasks,
            )
        finally:
            for stream in streams:
                await _close(stream)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,stream,is_vllm,rejection",
    [
        ("/v1/chat/completions", False, False, "duplicate"),
        ("/v1/chat/completions", True, False, "duplicate"),
        ("/v1/chat/completions", False, True, "aborted"),
        ("/v1/chat/completions", True, True, "aborted"),
        ("/v1/completions", False, True, "duplicate"),
        ("/v1/completions", True, True, "duplicate"),
        ("/v1/completions", False, False, "aborted"),
        ("/v1/completions", True, False, "aborted"),
        ("/v1/chat/completions", False, False, "stream"),
    ],
)
async def test_request_id_admission_conflict(
    admission_api, path, stream, is_vllm, rejection
):
    c = admission_api
    c.model.is_vllm_backend.return_value = is_vllm
    await c.reject(rejection)
    owner = c.actor._running_tasks.get(c.request_id)
    body = {"model": "test-model", "stream": stream, "request_id": c.request_id}
    body.update(
        {"prompt": "hello"}
        if path == "/v1/completions"
        else {"messages": [{"role": "user", "content": "hello"}]}
    )
    response = await c.client.post(path, json=body)
    assert response.status_code == (200 if stream else 409)
    message = (
        "The request has been aborted"
        if rejection == "aborted"
        else "Duplicate request id"
    ) + f": {c.request_id}"
    if stream:
        events = [
            json.loads(line[len("data:") :])
            for line in response.text.splitlines()
            if line.startswith("data:")
        ]
        assert events == [{"error": message}]
    else:
        assert response.json() == {"detail": message}
    from ...core.exceptions import RequestIdConflictError

    assert isinstance(c.errors[-1], RequestIdConflictError)
    assert c.errors[-1].client_message == message
    assert c.errors[-1].__context__ is None
    assert "worker:123" in str(c.errors[-1])
    c.api._get_model_last_error.assert_not_awaited()
    c.api._report_error_event.assert_not_awaited()
    c.model.abort_request.assert_not_awaited()
    c.model.decrease_serve_count.assert_not_awaited()
    assert c.actor._running_tasks.get(c.request_id) is owner
    if rejection == "stream":
        assert c.request_id in c.actor._request_streams
    elif owner is not None:
        assert not owner.done()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["/v1/responses", "/v1/messages", "/anthropic/v1/messages"]
)
@pytest.mark.parametrize("stream", [False, True])
async def test_protocol_request_id_admission_conflict(
    admission_api, monkeypatch, path, stream
):
    from ...core import model as model_module

    c = admission_api
    c.model.is_vllm_backend.return_value = True
    fixed_uuid = SimpleNamespace(
        uuid4=lambda: SimpleNamespace(hex=c.request_id), uuid1=lambda: c.request_id
    )
    monkeypatch.setattr(responses_handler, "uuid", fixed_uuid)
    monkeypatch.setattr(messages_handler, "uuid", fixed_uuid)
    monkeypatch.setattr(model_module, "uuid", fixed_uuid)
    await c.reject("aborted")
    body = {"model": "test-model", "stream": stream}
    body.update(
        {"input": "hello"}
        if path == "/v1/responses"
        else {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
    )
    response = await c.client.post(
        path, json=body, headers={"anthropic-version": "2023-06-01"}
    )
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"] == f"The request has been aborted: {c.request_id}"
    c.api._get_model_last_error.assert_not_awaited()
    c.model.abort_request.assert_not_awaited()
    c.model.decrease_serve_count.assert_not_awaited()


@pytest.mark.asyncio
async def test_pd_request_id_admission_conflict(admission_api):
    from ...core.pd_model import PDModelActor

    c = admission_api
    router = PDModelActor("test-model")
    router._prefill_policy = router._decode_policy = MagicMock()
    router._request_set.add(c.request_id)

    async def chat(*args, **kwargs):
        return await c.rpc("chat", *args, target=router, **kwargs)

    c.model.chat.side_effect = chat
    c.model.is_vllm_backend.return_value = True
    response = await c.client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "request_id": c.request_id,
        },
    )
    assert response.status_code == 409
    assert response.json() == {"detail": f"Request {c.request_id} is already running"}
    from ...core.exceptions import RequestIdConflictError

    assert isinstance(c.errors[-1], RequestIdConflictError)
    assert c.errors[-1].client_message == f"Request {c.request_id} is already running"
    assert c.errors[-1].__context__ is None
    assert router._request_set == {c.request_id}
    router._prefill_policy.schedule.assert_not_called()
    c.model.abort_request.assert_not_awaited()
    c.api._get_model_last_error.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_unrelated_actor_value_error_keeps_status(admission_api, stream):
    c = admission_api
    message = "Duplicate request id: worker secret"

    async def fail(*args, **kwargs):
        raise ValueError(message)

    c.actor._model.async_chat = fail
    response = await c.client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
            "request_id": c.request_id,
        },
    )
    assert response.status_code == (200 if stream else 500)
    assert message not in response.text
    assert "worker:123" not in response.text
    assert restful_api.RESTfulAPI._chat_completion_error_detail() in response.text
    c.model.abort_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_routing_key_is_scoped_to_the_credential(monkeypatch):
    monkeypatch.setattr(restful_api.inference_diagnostics, "ENABLED", False)
    model = SimpleNamespace(
        uid=b"affinity-model-rep1",
        chat=AsyncMock(return_value=b'{"choices": []}'),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, True)),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    model.release_chat_reservation = AsyncMock()
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    body = {
        "model": "affinity-model",
        "messages": [{"role": "user", "content": "hello"}],
    }

    for key, credential in (("task-1", "a"), ("task-1", "a"), ("task-1", "b")):
        response = await api.create_chat_completion(
            _Request(
                dict(body, routing_key=key), {"authorization": f"Bearer {credential}"}
            )
        )
        assert response.body == b'{"choices": []}'
        call = model.chat.await_args
        assert "routing_key" not in call.args[1]
        assert "routing_key" not in call.kwargs["raw_params"]
        reservation_id = supervisor.get_chat_model.await_args.args[2]
        assert call.kwargs["_chat_reservation_id"] == reservation_id
        model.release_chat_reservation.assert_not_awaited()
        supervisor.describe_model.assert_awaited_with(
            "affinity-model", selected_replica_uid="affinity-model-rep1"
        )
    keys = [call.args[1] for call in supervisor.get_chat_model.await_args_list]
    assert keys[0] == keys[1] != keys[2]
    assert "task-1" not in keys
    assert (
        "prefix_hint"
        not in supervisor.get_chat_model.await_args.kwargs["routing_request"]
    )

    long_request = dict(body, messages=[{"role": "user", "content": "x" * 9000}])
    hints = []
    notified = asyncio.Event()
    release = AsyncMock(side_effect=lambda *_: notified.set())
    supervisor.finish_chat_prefill = SimpleNamespace(tell=release)
    supervisor.get_chat_model.return_value = (model, True, True)
    for options in ({"routing_key": "new"}, {}):
        await api.create_chat_completion(_Request(dict(long_request, **options)))
        call = supervisor.get_chat_model.await_args
        assert (call.args[1] is not None) == bool(options)
        hints.append(call.kwargs["routing_request"]["prefix_hint"])
        assert call.kwargs["routing_request"]["return_prefill_status"]
        assert "prefill_id" not in call.kwargs["routing_request"]
        await asyncio.wait_for(notified.wait(), 1)
        release.assert_awaited_once_with("affinity-model", hints[-1], call.args[2])
        release.reset_mock()
        notified.clear()
        assert "prefix_hint" not in model.chat.await_args.args[1]
        assert "prefix_hint" not in model.chat.await_args.kwargs["raw_params"]
    assert hints[0] == hints[1]

    # Neither a non-owner nor a legacy supervisor needs a notification.
    for result in ((model, True, False), (model, True)):
        supervisor.get_chat_model.return_value = result
        await api.create_chat_completion(
            _Request(dict(long_request, routing_key="new"))
        )
    if chat_handler._PREFILL_CLEANUPS:
        await asyncio.gather(*chat_handler._PREFILL_CLEANUPS)
    release.assert_not_awaited()

    supervisor.get_chat_model.reset_mock()
    await api.create_chat_completion(_Request(body))
    supervisor.get_model.assert_awaited_with("affinity-model")
    supervisor.get_chat_model.assert_not_awaited()
    supervisor.get_chat_model.return_value = (model, False)
    for priority in (0, 1):
        await api.create_chat_completion(
            _Request(dict(long_request, priority=priority))
        )
        feature = "priority" if priority else "zero_priority"
        supervisor.get_chat_model.assert_awaited_with(
            "affinity-model",
            None,
            "",
            routing_request={"required_features": (feature,)},
        )
        assert "_chat_reservation_id" not in model.chat.await_args.kwargs
    assert supervisor.get_chat_model.await_count == 2

    await api.create_chat_completion(_Request(dict(long_request, priority_hint=-1)))
    call = supervisor.get_chat_model.await_args
    assert call.args[1] is None
    assert call.kwargs["routing_request"] == {"interactive": True}

    supervisor.get_chat_model.reset_mock()
    await api.create_chat_completion(_Request(dict(body, priority_hint=-1, priority=0)))
    supervisor.get_chat_model.assert_awaited_once_with(
        "affinity-model",
        None,
        "",
        routing_request={"required_features": ("zero_priority",)},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "kind,routing_key", [("chat", None), ("completion", None), ("chat", "task")]
)
async def test_llm_describes_selected_replica(monkeypatch, kind, routing_key, stream):
    from ...core.exceptions import ModelNotReadyError
    from ...core.supervisor import SupervisorActor
    from ...core.utils import build_replica_model_uid

    chunk = {"data": '{"choices": []}'}

    async def chunks():
        yield chunk

    operation = AsyncMock(return_value=chunks() if stream else b'{"choices": []}')
    model = SimpleNamespace(
        uid=b"metadata-model-rep1",
        get_chat_routing_load=AsyncMock(return_value=0),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        reserve_chat_request=AsyncMock(return_value=True),
        release_chat_reservation=AsyncMock(),
        decrease_serve_count=AsyncMock(),
        **{"chat" if kind == "chat" else "generate": operation},
    )
    recovering = SimpleNamespace(
        get_model=AsyncMock(side_effect=ModelNotReadyError("replica 0 is recovering")),
        describe_model=AsyncMock(
            side_effect=ModelNotReadyError("replica 0 is recovering")
        ),
    )
    healthy = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    info = supervisor._build_replica_info(2)
    supervisor._model_uid_to_replica_info = {"metadata-model": info}
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid("metadata-model", 0): recovering,
        build_replica_model_uid("metadata-model", 1): healthy,
    }
    # Keep replica 0 active while round robin selects healthy replica 1.
    assert next(info.scheduler) == 0
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    body = {"model": "metadata-model", "stream": stream}
    if kind == "chat":
        body["messages"] = [{"role": "user", "content": "hello"}]
        if routing_key is not None:
            body["routing_key"] = routing_key
        response = await api.create_chat_completion(_Request(body))
    else:
        body["prompt"] = "hello"
        response = await api.create_completion(_Request(body))
    assert response.status_code == 200
    if stream:
        expected = [chunk, "[DONE]"]
        assert [item async for item in response.body_iterator] == expected
        if response.background is not None:
            await response.background()
    else:
        assert response.body == b'{"choices": []}'
    operation.assert_awaited_once()
    healthy.get_model.assert_awaited_once_with(model_uid="metadata-model-rep1")
    healthy.describe_model.assert_awaited_once_with(model_uid="metadata-model-rep1")
    if routing_key is None:
        recovering.get_model.assert_not_awaited()
    else:
        recovering.get_model.assert_awaited_once_with(model_uid="metadata-model-rep0")
    recovering.describe_model.assert_not_awaited()
    api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_ready", [True, False])
@pytest.mark.parametrize(
    "routing",
    [{"routing_key": "task"}, {"priority_hint": -1}],
    ids=["keyed", "interactive"],
)
async def test_chat_describes_live_peer_when_selected_replica_was_removed(
    monkeypatch, peer_ready, routing
):
    from ...core.supervisor import SupervisorActor
    from ...core.utils import build_replica_model_uid

    model = SimpleNamespace(
        uid=b"affinity-race-rep1",
        chat=AsyncMock(return_value=b'{"choices": []}'),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    info = supervisor._build_replica_info(2)
    supervisor._model_uid_to_replica_info = {"affinity-race": info}
    worker = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_family": "test-family"})
    )
    supervisor._replica_model_uid_to_worker = (
        {build_replica_model_uid("affinity-race", 0): worker} if peer_ready else {}
    )

    async def get_model(*args, **kwargs):
        info.active_replica_ids.remove(1)
        return model, True

    supervisor.get_chat_model = AsyncMock(side_effect=get_model)
    model.release_chat_reservation = AsyncMock()
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    request = _Request(
        {
            "model": "affinity-race",
            "messages": [{"role": "user", "content": "hello"}],
            **routing,
        }
    )
    if peer_ready:
        response = await api.create_chat_completion(request)
        assert response.body == b'{"choices": []}'
        worker.describe_model.assert_awaited_once_with(model_uid="affinity-race-rep0")
        model.chat.assert_awaited_once()
        model.release_chat_reservation.assert_not_awaited()
    else:
        with pytest.raises(HTTPException) as caught:
            await api.create_chat_completion(request)
        assert caught.value.status_code == 503
        assert caught.value.headers["Retry-After"] == "30"
        model.chat.assert_not_awaited()
        model.release_chat_reservation.assert_awaited_once_with(
            supervisor.get_chat_model.await_args.args[2]
        )
    api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [False, 42, "", " ", "a" * 129])
async def test_chat_rejects_invalid_routing_keys_before_dispatch(key):
    api = _new_api()
    api._get_supervisor_ref = AsyncMock()
    with pytest.raises(HTTPException, match="routing_key") as error:
        await api.create_chat_completion(
            _Request(
                {
                    "model": "affinity-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "routing_key": key,
                }
            )
        )
    assert error.value.status_code == 400
    api._get_supervisor_ref.assert_not_awaited()


async def _create_streaming_response(
    monkeypatch,
    kind,
    source,
    extra_body=None,
    is_vllm=True,
    limit_getter=None,
    configure_model=None,
    finish_prefill=None,
    omit_request_id=False,
):
    method = "generate" if kind == "completion" else "chat"
    decrease_completed = asyncio.Event()

    async def decrease_serve_count():
        await asyncio.sleep(0)
        decrease_completed.set()

    model = SimpleNamespace(
        uid=f"{kind}-model".encode(),
        abort_request=AsyncMock(return_value="DONE"),
        release_chat_reservation=AsyncMock(),
        decrease_serve_count=AsyncMock(side_effect=decrease_serve_count),
        is_vllm_backend=AsyncMock(return_value=is_vllm),
        get_limit_mm_per_prompt=limit_getter or AsyncMock(return_value=None),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        **{method: AsyncMock(return_value=source)},
    )

    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    monkeypatch.setattr(
        chat_handler,
        "require_chat_model",
        AsyncMock(return_value=(model, True, finish_prefill is not None)),
    )
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
        resolve_token_router_runtime=AsyncMock(return_value=None),
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    if finish_prefill is not None:
        supervisor.finish_chat_prefill = SimpleNamespace(tell=finish_prefill)
    if kind == "completion":
        body = {
            "model": "completion-model",
            "prompt": "hello",
            "stream": True,
            "request_id": "completion-request",
        }
    else:
        body = {
            "model": "chat-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "request_id": f"{kind}-request",
        }
    body.update(extra_body or {})
    if omit_request_id:
        body.pop("request_id")
    if configure_model is not None:
        configure_model(model)
    if kind == "responses":
        request_id = body.pop("request_id", "responses-request")
        monkeypatch.setattr(
            responses_handler,
            "uuid",
            SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=request_id)),
        )
        body.pop("messages", None)
        body["input"] = "hello"
        body["model"] = "responses-model"
        return await api.create_response(_Request(body)), model, decrease_completed
    create = (
        api.create_completion if kind == "completion" else api.create_chat_completion
    )
    response = await create(_Request(body))
    return response, model, decrease_completed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [{"routing_key": "task"}, {"messages": [{"role": "user", "content": "x" * 9000}]}],
    ids=["keyed", "keyless-prefix"],
)
async def test_chat_releases_reservation_if_stream_never_starts(monkeypatch, options):
    response, model, _ = await _create_streaming_response(
        monkeypatch, "chat", None, extra_body=options
    )
    reservation_id = chat_handler.require_chat_model.await_args.kwargs["reservation_id"]
    await response.background()
    model.chat.assert_not_awaited()
    model.release_chat_reservation.assert_awaited_once_with(reservation_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("read_first", [True, False])
async def test_prefill_finishes_once_on_first_output_or_abandoned_stream(
    monkeypatch, read_first
):
    source, _, _ = _tracked_stream(wait_after_first=True)
    started, unblock, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_release(*args):
        started.set()
        try:
            await unblock.wait()
        finally:
            finished.set()

    release = AsyncMock(side_effect=slow_release)
    response, _, _ = await _create_streaming_response(
        monkeypatch,
        "chat",
        source,
        extra_body={"messages": [{"role": "user", "content": "a" * 10000}]},
        finish_prefill=release,
    )
    call = chat_handler.require_chat_model.await_args.kwargs
    release.assert_not_awaited()
    if read_first:
        assert await anext(response.body_iterator) == b'{"choices": []}'
        await asyncio.wait_for(started.wait(), 1)
        assert not finished.is_set()
        unblock.set()
        await response.body_iterator.aclose()
    else:
        unblock.set()
    await response.background()
    await asyncio.wait_for(finished.wait(), 1)
    release.assert_awaited_once_with(
        "chat-model", call["routing_request"]["prefix_hint"], call["reservation_id"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("long_prompt", [False, True])
async def test_failed_chat_releases_reservation(monkeypatch, long_prompt):
    error = RuntimeError("chat failed")
    model = SimpleNamespace(
        uid=b"model-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        chat=AsyncMock(side_effect=error),
        release_chat_reservation=AsyncMock(),
    )
    notified = asyncio.Event()
    release = AsyncMock(side_effect=lambda *_: notified.set())
    supervisor = SimpleNamespace(
        get_chat_model=AsyncMock(return_value=(model, True, long_prompt)),
        finish_chat_prefill=SimpleNamespace(tell=release),
        describe_model=AsyncMock(return_value={}),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._get_model_last_error = AsyncMock(return_value=error)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    request = _Request(
        {
            "model": "model",
            "messages": [
                {"role": "user", "content": "x" * 9000 if long_prompt else "hello"}
            ],
            "routing_key": "task",
        }
    )
    with pytest.raises(HTTPException) as caught:
        await api.create_chat_completion(request)
    assert caught.value.status_code == 500
    reservation = model.chat.await_args.kwargs["_chat_reservation_id"]
    model.release_chat_reservation.assert_awaited_once_with(reservation)
    if long_prompt:
        await asyncio.wait_for(notified.wait(), 1)
        hint = supervisor.get_chat_model.await_args.kwargs["routing_request"][
            "prefix_hint"
        ]
        release.assert_awaited_once_with("model", hint, reservation)
    else:
        release.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_chat_does_not_wait_for_stalled_reservation_release(monkeypatch):
    import xoscar as xo
    from xoscar.backends.context import IndigenActorContext
    from xoscar.backends.message import CancelMessage, ResultMessage

    cancellation_started = asyncio.Event()
    unblock_replica = asyncio.Event()
    release_task = None

    class StalledContext(IndigenActorContext):
        async def _call(self, address, message, **kwargs):
            if isinstance(message, CancelMessage):
                cancellation_started.set()
                await unblock_replica.wait()
                return ResultMessage(message.message_id, result=True)

            async def reply():
                await unblock_replica.wait()
                return ResultMessage(message.message_id, result=None)

            return asyncio.create_task(reply())

    context = StalledContext()

    async def release_chat_reservation(reservation_id: str) -> None:
        nonlocal release_task
        release_task = asyncio.current_task()
        await context.send(
            xo.ActorRef("stalled:1234", "model-rep0"),
            ("release_chat_reservation", 0, (reservation_id,), {}),
        )

    error = RuntimeError("chat failed")
    model = SimpleNamespace(
        uid=b"model-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        chat=AsyncMock(side_effect=error),
        release_chat_reservation=AsyncMock(side_effect=release_chat_reservation),
    )
    supervisor = SimpleNamespace(
        get_chat_model=AsyncMock(return_value=(model, True)),
        describe_model=AsyncMock(return_value={}),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._get_model_last_error = AsyncMock(return_value=error)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    request = _Request(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "routing_key": "task",
        }
    )
    task = asyncio.create_task(api.create_chat_completion(request))
    try:
        await asyncio.wait_for(cancellation_started.wait(), timeout=5)
        done, _ = await asyncio.wait({task}, timeout=2)
        assert task in done, "Chat cleanup waited for cancellation acknowledgment"
        with pytest.raises(HTTPException) as caught:
            task.result()
        assert caught.value.status_code == 500
        model.release_chat_reservation.assert_awaited_once_with(
            model.chat.await_args.kwargs["_chat_reservation_id"]
        )
    finally:
        unblock_replica.set()
        await asyncio.gather(task, return_exceptions=True)
        if release_task is not None:
            await asyncio.gather(release_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_vllm_non_streaming_disconnect_releases_pending_reservation(monkeypatch):
    dispatched = asyncio.Event()
    cancelled = asyncio.Event()

    async def chat(*args, **kwargs):
        dispatched.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def receive():
        await dispatched.wait()
        return {"type": "http.disconnect"}

    model = SimpleNamespace(
        uid=b"model-rep0",
        is_vllm_backend=AsyncMock(return_value=True),
        get_limit_mm_per_prompt=AsyncMock(return_value=None),
        chat=AsyncMock(side_effect=chat),
        abort_request=AsyncMock(return_value="DONE"),
        release_chat_reservation=AsyncMock(),
    )
    supervisor = SimpleNamespace(
        get_chat_model=AsyncMock(return_value=(model, True)),
        describe_model=AsyncMock(return_value={}),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    request = _Request(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "routing_key": "task",
            "request_id": "chat-request",
        }
    )
    request.receive = receive

    response = await asyncio.wait_for(api.create_chat_completion(request), 5)
    assert response.status_code == 499
    assert cancelled.is_set()
    model.abort_request.assert_awaited_once_with("chat-request")
    model.release_chat_reservation.assert_awaited_once_with(
        model.chat.await_args.kwargs["_chat_reservation_id"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
@pytest.mark.parametrize("is_vllm", [False, True])
@pytest.mark.parametrize("ignore_eos", [None, False, True])
async def test_generation_routes_preserve_explicit_ignore_eos(
    monkeypatch, kind, is_vllm, ignore_eos
):
    source, _, _ = _tracked_stream(wait_after_first=False)
    extra_body = {} if ignore_eos is None else {"ignore_eos": ignore_eos}
    response, model, _ = await _create_streaming_response(
        monkeypatch, kind, source, extra_body=extra_body, is_vllm=is_vllm
    )
    async for _ in response.body_iterator:
        pass
    call = (model.generate if kind == "completion" else model.chat).await_args
    config = call.args[1]
    if ignore_eos is None:
        assert "ignore_eos" not in config
    else:
        assert config["ignore_eos"] is ignore_eos


async def _run_asgi_disconnect(
    response, phase, next_item_started, before_disconnect=None
):
    first_body_started = asyncio.Event()

    async def receive():
        await first_body_started.wait()
        if phase == "next_item":
            await next_item_started.wait()
        if before_disconnect is not None:
            await before_disconnect()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start" and phase == "before_body":
            first_body_started.set()
            await asyncio.Event().wait()
        if message["type"] == "http.response.body" and message.get("body"):
            first_body_started.set()
            if phase == "send":
                await asyncio.Event().wait()

    await asyncio.wait_for(
        response(
            {"type": "http", "method": "POST", "asgi": {"version": "3.0"}},
            receive,
            send,
        ),
        timeout=5,
    )


def _tracked_stream(*, wait_after_first):
    closed = asyncio.Event()
    next_item_started = asyncio.Event()

    async def generate():
        try:
            yield b'{"choices": []}'
            if wait_after_first:
                next_item_started.set()
                await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    return generate(), closed, next_item_started


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", [True, -1.0, "-1", 0, -2])
async def test_chat_does_not_forward_invalid_priority_hint(monkeypatch, hint):
    stream, _, _ = _tracked_stream(wait_after_first=False)
    response, model, _ = await _create_streaming_response(
        monkeypatch, "chat", stream, extra_body={"priority_hint": hint}
    )
    assert [item async for item in response.body_iterator]
    model.chat.assert_awaited_once()
    assert "priority_hint" not in model.chat.await_args.kwargs["raw_params"]


@pytest.mark.asyncio
async def test_completion_disconnect_aborts_propagated_request_id(monkeypatch):
    async def disconnected_stream():
        yield b'{"choices": []}'
        raise asyncio.CancelledError

    model = SimpleNamespace(
        uid=b"completion-model",
        generate=AsyncMock(return_value=disconnected_stream()),
        abort_request=AsyncMock(return_value="DONE"),
        decrease_serve_count=AsyncMock(),
        is_vllm_backend=AsyncMock(return_value=True),
    )

    async def require_model(*_args, **_kwargs):
        return model

    monkeypatch.setattr(restful_api, "require_model", require_model)
    api = _new_api()
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_ability": ["generate"]})
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    response = await api.create_completion(
        _Request(
            {
                "model": "completion-model",
                "prompt": "hello",
                "stream": True,
                "request_id": "completion-request",
            }
        )
    )

    assert await anext(response.body_iterator) == b'{"choices": []}'
    with pytest.raises(StopAsyncIteration):
        await anext(response.body_iterator)

    model.generate.assert_awaited_once()
    call = model.generate.await_args
    assert call.kwargs["request_id"] == "completion-request"
    assert "request_id" not in call.args[1]
    assert "request_id" not in call.kwargs["raw_params"]
    model.abort_request.assert_awaited_once_with("completion-request")
    model.decrease_serve_count.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,method", [("chat", "chat"), ("completion", "generate")])
@pytest.mark.parametrize("first_switch", [True, False])
async def test_sse_disconnect_after_kv_switch_reaches_original_stream(
    kind, method, first_switch
):
    from ...core.tests.test_request_priority import _close
    from ...core.tests.test_request_tracking import _start, _streaming_actor

    previous, closed, _ = _streaming_actor(method, native=True)
    previous._model._kv_handoff = True
    stream = await _start(previous, method)
    previous.abort_request = AsyncMock(wraps=previous.abort_request)
    current = SimpleNamespace(abort_request=AsyncMock())
    anchor = previous if first_switch else SimpleNamespace(abort_request=AsyncMock())
    anchor._serving_generation = current
    try:
        await anext(stream)
        controller = streaming._SSERequestAbortController(
            anchor, "r", _Request({}), kind
        )
        controller.bind_model_iterator(stream)
        await controller.abort()
        assert closed.is_set()
        previous.abort_request.assert_awaited_once_with("r", stream_uid=stream._uid)
        previous._model.abort_request.assert_awaited_once_with("r")
        current.abort_request.assert_not_awaited()
        if not first_switch:
            anchor.abort_request.assert_not_awaited()
    finally:
        await _close(stream)
        await previous.decrease_serve_count()


@pytest.mark.asyncio
async def test_kv_transport_failure_without_matching_abort_is_not_eof():
    from xoscar.api import IteratorWrapper

    stream = IteratorWrapper("live", "unused", "old")
    stream._gc_destroy = False
    stream._actor_ref = SimpleNamespace(
        __xoscar_next__=AsyncMock(side_effect=ConnectionRefusedError)
    )
    anchor = SimpleNamespace(kv_stream_aborted=AsyncMock(return_value=False))
    stream._xinference_kv_anchor = anchor
    with pytest.raises(ConnectionRefusedError):
        await anext(streaming._model_stream_source(stream))
    anchor.kv_stream_aborted.assert_awaited_once_with("live")


@pytest.mark.asyncio
@pytest.mark.parametrize("forwarded", [False, True])
async def test_aborted_kv_stream_destroys_live_iterator_after_read_fault(
    monkeypatch, forwarded
):
    import xoscar as xo

    from ...core.tests.test_model_generation import TrackedKVGeneration

    class Owner(TrackedKVGeneration):
        def has_iterator(self, uid):
            return uid in self._generators

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, owner = [
            await xo.create_actor(Owner, name, uid=name, address=pool.external_address)
            for name in ("anchor", "owner")
        ]
        if forwarded:
            await anchor.commit_model_generation(owner, "first", True, "cache")
        else:
            owner = anchor
        stream = await anchor.chat(stream=True, request_id="chat-request")
        response, _, _ = await _create_streaming_response(monkeypatch, "chat", stream)
        assert await anext(response.body_iterator) == (
            "owner:0" if forwarded else "anchor:0"
        )
        assert await anchor.abort_request("chat-request", block_duration=0) == "DONE"
        assert await owner.has_iterator(stream._uid)
        # Only the resumed read fails before dispatch. The owner still serves.
        stream._actor_ref = SimpleNamespace(
            __xoscar_next__=AsyncMock(side_effect=OSError("lost channel")),
            __xoscar_destroy_generator__=owner.__xoscar_destroy_generator__,
        )
        assert [item async for item in response.body_iterator] == ["[DONE]"]
        assert not await owner.has_iterator(stream._uid)
        assert not await anchor.kv_stream_aborted(stream._uid)


@pytest.mark.asyncio
async def test_paused_sse_after_aborted_kv_generation_retires(monkeypatch):
    import xoscar as xo

    from ...core.tests.test_model_generation import (
        TrackedKVGeneration,
        _wait_for_retirement,
    )

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        private = await pool.append_sub_pool()
        anchor, old, new = [
            await xo.create_actor(
                TrackedKVGeneration, name, limit=2, uid=name, address=address
            )
            for name, address in (
                ("anchor", pool.external_address),
                ("old", private),
                ("new", pool.external_address),
            )
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await _wait_for_retirement(anchor)
        paused = []
        for kind in ("chat", "completion"):
            request_id = f"{kind}-request"
            stream = await anchor.chat(stream=True, request_id=request_id)
            response, _, _ = await _create_streaming_response(monkeypatch, kind, stream)
            assert await anext(response.body_iterator) == "old:0"
            paused.append((request_id, stream, response))

        await anchor.commit_model_generation(new, "second", True, "cache")
        for request_id, _, _ in paused:
            assert await anchor.abort_request(request_id, block_duration=0) == "DONE"
        await _wait_for_retirement(anchor)
        await pool.remove_sub_pool(private, force=True)
        assert (await new.get_reload_status())["reclaims"] == 1

        for request_id, stream, response in paused:
            # The ID can already belong to a different, live iterator.
            replacement = await anchor.chat(stream=True, request_id=request_id)
            assert await anext(replacement) == "new:0"
            assert [chunk async for chunk in response.body_iterator] == ["[DONE]"]
            assert not await anchor.kv_stream_aborted(stream._uid)
            assert [chunk async for chunk in replacement] == ["new:1", "new:2"]
            await streaming._close_async_iterator(replacement)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,method", [("chat", "chat"), ("completion", "generate")])
async def test_generated_sse_id_settles_disconnect_before_iterator_delivery(
    monkeypatch, kind, method
):
    import xoscar as xo

    from ...core.tests.test_model_generation import (
        DelayedStreamReply,
        TrackedKVGeneration,
    )

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, target = [
            await xo.create_actor(
                cls, name, limit=1, uid=name, address=pool.external_address
            )
            for cls, name in (
                (TrackedKVGeneration, "anchor"),
                (DelayedStreamReply, "new"),
            )
        ]
        await anchor.commit_model_generation(target, "first", True, "cache")
        await target.hold_reply()

        async def dispatch(*args, request_id, raw_params, **kwargs):
            return await anchor.chat(
                stream=True, request_id=request_id, raw_params=raw_params
            )

        aborted = asyncio.Event()

        async def abort(*args, **kwargs):
            result = await anchor.abort_request(*args, **kwargs)
            aborted.set()
            return result

        response, model, _ = await _create_streaming_response(
            monkeypatch, kind, None, omit_request_id=True
        )
        getattr(model, method).side_effect = dispatch
        model.abort_request.side_effect = abort
        pending = asyncio.create_task(anext(response.body_iterator))
        try:
            await asyncio.wait_for(target.wait_for_reply(), 2)
            listen = next(
                getattr(response, name)
                for name in ("listen_for_disconnect", "_listen_for_disconnect")
                if hasattr(response, name)
            )
            disconnect = asyncio.create_task(
                listen(AsyncMock(return_value={"type": "http.disconnect"}))
            )
            await asyncio.wait_for(aborted.wait(), 2)
        finally:
            await target.release_reply()
        await asyncio.wait_for(disconnect, 2)
        await asyncio.gather(pending, return_exceptions=True)
        assert await target.generation_serve_count() == 0
        assert await anchor.chat(request_id="next") == "new"
        params = getattr(model, method).await_args.kwargs
        model.abort_request.assert_awaited_once_with(
            params["request_id"],
            pending_stream_id=params["raw_params"]["_pending_stream_id"],
        )


@pytest.mark.asyncio
async def test_pending_sse_disconnect_supports_older_actors():
    aborted = []

    async def abort_request(request_id):
        aborted.append(request_id)

    controller = streaming._SSERequestAbortController(
        SimpleNamespace(abort_request=abort_request), "r", _Request({}), "chat"
    )
    controller.bind_pending_stream({})
    await controller.abort()
    assert aborted == ["r"]


@pytest.mark.asyncio
async def test_sse_disconnect_precedes_deferred_close_handler():
    # sse-starlette 4 cancels the stream as soon as its listener returns.
    abort = AsyncMock()
    existing = AsyncMock()
    disconnect = {"type": "http.disconnect"}

    async def listen(receive):
        assert await receive() == {"type": "http.request"}
        abort.assert_not_awaited()
        assert await receive() == disconnect

    response = SimpleNamespace(
        _listen_for_disconnect=listen,
        _run_close_handler=AsyncMock(),
        client_close_handler_callable=existing,
    )
    streaming._observe_sse_disconnect(response, abort)
    await response._listen_for_disconnect(
        AsyncMock(side_effect=[{"type": "http.request"}, disconnect])
    )
    abort.assert_awaited_once_with(disconnect)
    assert response.client_close_handler_callable is existing
    existing.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
@pytest.mark.parametrize("phase", ["send", "next_item"])
async def test_real_sse_disconnect_aborts_and_cleans_stream(monkeypatch, kind, phase):
    source, closed, next_item_started = _tracked_stream(wait_after_first=True)
    response, model, decrease_completed = await _create_streaming_response(
        monkeypatch,
        kind,
        source,
        extra_body={"routing_key": "task"} if kind == "chat" else None,
    )

    await _run_asgi_disconnect(response, phase, next_item_started)

    model.abort_request.assert_awaited_once_with(f"{kind}-request")
    model.decrease_serve_count.assert_awaited_once()
    assert closed.is_set()
    assert decrease_completed.is_set()
    if kind == "chat":
        assert (
            model.chat.await_args.kwargs["_chat_reservation_id"]
            == chat_handler.require_chat_model.await_args.kwargs["reservation_id"]
        )
        model.release_chat_reservation.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,phase",
    [
        ("completion", "send"),
        ("chat", "send"),
        ("responses", "before_body"),
        ("responses", "send"),
    ],
)
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
async def test_pd_sse_disconnect_destroys_router_stream(
    monkeypatch, kind, phase, engine
):
    import xoscar as xo

    from ...core.pd_model import PDModelActor
    from ...core.tests.test_pd_model import FakeStage

    released = asyncio.Event()
    original_release = PDModelActor.decrease_serve_count
    original_abort = PDModelActor.abort_request
    aborts = []

    async def abort_router(self, request_id, **kwargs):
        aborts.append((request_id, kwargs.get("stream_uid")))
        return await original_abort(self, request_id, **kwargs)

    async def release_router(self):
        await original_release(self)
        assert (
            not self._request_set
            and not self._direct_transfers
            and not self._trt_prefill_requests
        )
        assert not released.is_set()
        released.set()

    monkeypatch.setattr(PDModelActor, "decrease_serve_count", release_router)
    monkeypatch.setattr(PDModelActor, "abort_request", abort_router)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        prefill = await xo.create_actor(
            FakeStage, address=pool.external_address, uid="p"
        )
        decode = await xo.create_actor(
            FakeStage, wait_after_first=True, address=pool.external_address, uid="d"
        )
        router = await xo.create_actor(
            PDModelActor,
            "pd",
            model_engine=engine,
            transport_backend="nixl",
            address=pool.external_address,
        )
        await router.add_prefill_actor("p", prefill)
        await router.add_decode_actor("d", decode)
        method = "generate" if kind == "completion" else "chat"
        streams = []

        async def infer(*args, **kwargs):
            stream = await getattr(router, method)(*args, **kwargs)
            stream.destroy = AsyncMock(wraps=stream.destroy)
            streams.append(stream)
            return stream

        def configure(model):
            getattr(model, method).side_effect = infer

        response, model, decreased = await _create_streaming_response(
            monkeypatch,
            kind,
            None,
            limit_getter=router.get_limit_mm_per_prompt,
            configure_model=configure,
        )
        await _run_asgi_disconnect(response, phase, None)
        assert await decode.get_stream_counts() == (0, 1)
        assert aborts == [(f"{kind}-request", streams[0]._uid)]
        model.abort_request.assert_not_awaited()
        assert released.is_set()
        assert not decreased.is_set()
        model.decrease_serve_count.assert_not_called()
        assert len(streams) == 1
        streams[0].destroy.assert_awaited_once()
        # API cleanup owns destroy, so GC must not start a blocking retry.
        assert streams[0]._gc_destroy is False
        with patch.object(streams[0], "destroy", new_callable=AsyncMock) as destroy:
            streams[0].__del__()
        destroy.assert_not_called()


@pytest.mark.asyncio
async def test_responses_disconnect_releases_decode_while_prefill_abort_is_blocked(
    monkeypatch,
):
    import xoscar as xo

    from ...core.pd_model import PDModelActor
    from ...core.rpc_context import rpc_context
    from ...core.tests.test_pd_model import FakeStage

    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cancelled = asyncio.Event()
    abort_calls = {b"p": 0, b"d": 0}

    @rpc_context
    async def abort_stage(self, request_id, block_duration=30):
        abort_calls[self.uid] += 1
        if self.uid == b"p":
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                # Xoscar waits for remote cancellation cleanup to unwind.
                cancelled.set()
                await release.wait()
            finally:
                finished.set()
        return "DONE"

    monkeypatch.setattr(FakeStage, "abort_request", abort_stage)
    controllers = []
    controller_type = streaming._SSERequestAbortController

    def short_abort_timeout(*args, **kwargs):
        assert kwargs["abort_timeout"] == 5
        kwargs["abort_timeout"] = 0.05
        controller = controller_type(*args, **kwargs)
        controllers.append(controller)
        return controller

    monkeypatch.setattr(streaming, "_SSERequestAbortController", short_abort_timeout)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        prefill = await xo.create_actor(
            FakeStage, address=pool.external_address, uid="p"
        )
        decode = await xo.create_actor(
            FakeStage, address=pool.external_address, uid="d"
        )
        router = await xo.create_actor(
            PDModelActor,
            "pd",
            model_engine="vllm",
            transport_backend="nixl",
            address=pool.external_address,
        )
        await router.add_prefill_actor("p", prefill)
        await router.add_decode_actor("d", decode)
        streams = []

        async def infer(*args, **kwargs):
            stream = await router.chat(*args, **kwargs)
            stream.destroy = AsyncMock(wraps=stream.destroy)
            streams.append(stream)
            return stream

        def configure(model):
            model.chat.side_effect = infer

        response, model, _ = await _create_streaming_response(
            monkeypatch, "responses", None, configure_model=configure
        )
        assert await decode.get_stream_counts() == (1, 0)
        response_task = asyncio.create_task(
            _run_asgi_disconnect(response, "before_body", None)
        )
        try:
            await asyncio.wait_for(entered.wait(), 3)
            # Do not cancel the response on failure; teardown opens the gate.
            await asyncio.wait([response_task], timeout=0.35)
            assert await decode.get_stream_counts() == (0, 1)
            assert response_task.done()
            await response_task
            abort_task = controllers[0]._abort_task
            assert abort_task is not None and not abort_task.done()
            assert not release.is_set() and not finished.is_set()
            assert not cancelled.is_set()
            await response.background()
            await response.background()
            streams[0].destroy.assert_awaited_once()
            assert controllers[0]._model_iterator is streams[0]
            model.abort_request.assert_not_awaited()
            model.decrease_serve_count.assert_not_called()

            release.set()
            await asyncio.wait_for(asyncio.shield(abort_task), 3)
            assert finished.is_set()
            assert controllers[0]._abort_task is abort_task
            assert abort_task.result() is None
            await response.background()
            assert await decode.get_stream_counts() == (0, 1)
            assert abort_calls == {b"p": 1, b"d": 1}
            streams[0].destroy.assert_awaited_once()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.shield(response_task), 5)
            if controllers[0]._abort_task is not None:
                await asyncio.wait_for(
                    asyncio.gather(controllers[0]._abort_task, return_exceptions=True),
                    5,
                )


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_timeout", [0.01, None])
async def test_sse_abort_observes_late_exception(caplog, abort_timeout):
    entered, release = asyncio.Event(), asyncio.Event()

    async def abort_model(request_id):
        entered.set()
        await release.wait()
        raise RuntimeError("late abort failure")

    model = SimpleNamespace(abort_request=AsyncMock(side_effect=abort_model))
    controller = streaming._SSERequestAbortController(
        model, "late-abort", _Request({}), "responses", abort_timeout=abort_timeout
    )
    loop = asyncio.get_running_loop()
    unhandled = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    waiter = asyncio.create_task(controller.abort())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if abort_timeout is None:
            await asyncio.wait([waiter], timeout=0.05)
            assert not waiter.done()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        else:
            await asyncio.wait_for(waiter, 1)
            await controller.abort()
            timeout_records = [
                record
                for record in caplog.records
                if record.exc_info
                and isinstance(record.exc_info[1], asyncio.TimeoutError)
            ]
            assert len(timeout_records) == 1
        abort_task = controller._abort_task
        assert abort_task is not None and not abort_task.done()
        caplog.clear()
        release.set()
        await asyncio.wait([abort_task], timeout=1)
        assert abort_task.done()
        records = [
            record
            for record in caplog.records
            if record.getMessage()
            == "Failed to abort disconnected responses request late-abort"
        ]
        assert len(records) == 1
        assert isinstance(records[0].exc_info[1], RuntimeError)
        assert str(records[0].exc_info[1]) == "late abort failure"
        model.abort_request.assert_awaited_once_with("late-abort")
        await asyncio.sleep(0)
        assert not unhandled
    finally:
        release.set()
        await asyncio.gather(waiter, return_exceptions=True)
        if controller._abort_task is not None:
            await asyncio.gather(controller._abort_task, return_exceptions=True)
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_responses_cleanup_waits_after_repeated_cancellation(monkeypatch):
    source, _, _ = _tracked_stream(wait_after_first=True)
    response, model, _ = await _create_streaming_response(
        monkeypatch, "responses", source
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def decrease():
        entered.set()
        await release.wait()

    model.decrease_serve_count.side_effect = decrease
    cleanup = asyncio.create_task(response.background())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        for _ in range(2):
            cleanup.cancel()
            await asyncio.sleep(0)
            assert not cleanup.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cleanup, 3)
        await response.background()
        model.abort_request.assert_awaited_once_with("responses-request")
        model.decrease_serve_count.assert_awaited_once()
        assert source.ag_frame is None
    finally:
        release.set()
        await asyncio.gather(cleanup, return_exceptions=True)
        await source.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("native,sync", [(False, False), (False, True), (True, False)])
async def test_responses_disconnect_releases_actor_ownership(monkeypatch, native, sync):
    from ...core.tests.test_request_priority import _close, _wait_for
    from ...core.tests.test_request_tracking import _streaming_actor

    actor, closed, _ = _streaming_actor("chat", native, sync)
    actor._model.capacity = 1
    streams = []

    async def infer(*args, **kwargs):
        stream = await asyncio.create_task(actor.chat(*args, **kwargs))
        stream._actor_ref = actor
        stream.destroy = AsyncMock(wraps=stream.destroy)
        streams.append(stream)
        return stream

    def configure(model):
        model.chat.side_effect = infer

    response, _, _ = await _create_streaming_response(
        monkeypatch, "responses", None, configure_model=configure
    )
    waiter = None

    async def enqueue():
        nonlocal waiter
        waiter = asyncio.create_task(infer([], {"stream": True}, request_id="waiter"))
        if not native:
            await _wait_for(lambda: bool(actor._request_priority_scheduler._waiting))
            assert not waiter.done()

    try:
        with patch.object(
            actor, "decrease_serve_count", wraps=actor.decrease_serve_count
        ) as release:
            await _run_asgi_disconnect(response, "send", None, enqueue)
            await response.background()
            release.assert_awaited_once()
        replacement = await asyncio.wait_for(waiter, 3)
        assert await anext(replacement)
        assert closed.is_set()
        assert "responses-request" not in actor._request_streams
        streams[0].destroy.assert_awaited_once()
        assert streams[0]._gc_destroy is False
    finally:
        if waiter is not None:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        for stream in streams:
            await _close(stream)
        blocks = [
            task
            for task in actor._running_tasks.values()
            if task.get_name() == actor._CANCEL_TASK_NAME
        ]
        for task in blocks:
            task.cancel()
        await asyncio.gather(*blocks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat", "responses"])
async def test_explicit_stream_close_aborts_and_cleans_stream(monkeypatch, kind):
    source, closed, _ = _tracked_stream(wait_after_first=True)
    response, model, decrease_completed = await _create_streaming_response(
        monkeypatch, kind, source
    )

    first = await anext(response.body_iterator)
    assert (
        first["event"] == "response.created"
        if kind == "responses"
        else first == b'{"choices": []}'
    )
    await response.body_iterator.aclose()

    model.abort_request.assert_awaited_once_with(f"{kind}-request")
    model.decrease_serve_count.assert_awaited_once()
    assert closed.is_set()
    assert decrease_completed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
async def test_normal_stream_completion_does_not_abort(monkeypatch, kind):
    source, closed, _ = _tracked_stream(wait_after_first=False)
    response, model, decrease_completed = await _create_streaming_response(
        monkeypatch, kind, source
    )

    chunks = [chunk async for chunk in response.body_iterator]

    assert chunks[0] == b'{"choices": []}'
    if kind == "chat":
        assert chunks[-1] == "[DONE]"
    model.abort_request.assert_not_awaited()
    model.decrease_serve_count.assert_awaited_once()
    assert closed.is_set()
    assert decrease_completed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
@pytest.mark.parametrize("is_vllm", [False, True])
async def test_disconnect_after_stream_completion_does_not_abort(
    monkeypatch, kind, is_vllm
):
    source, closed, _ = _tracked_stream(wait_after_first=False)
    response, model, decrease_completed = await _create_streaming_response(
        monkeypatch, kind, source, is_vllm=is_vllm
    )
    completed = asyncio.Event()

    async def receive():
        await completed.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] != "http.response.body":
            return
        if b"[DONE]" in message.get("body", b"") or not message.get("more_body", False):
            completed.set()
            # Let the ASGI disconnect listener run after generation finished.
            await asyncio.Event().wait()

    await asyncio.wait_for(
        response(
            {"type": "http", "method": "POST", "asgi": {"version": "3.0"}},
            receive,
            send,
        ),
        timeout=5,
    )
    model.abort_request.assert_not_awaited()
    model.decrease_serve_count.assert_awaited_once()
    assert closed.is_set() and decrease_completed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
async def test_disconnect_during_completed_stream_cleanup_keeps_release(
    monkeypatch, caplog, kind
):
    source, closed, _ = _tracked_stream(wait_after_first=False)
    response, model, _ = await _create_streaming_response(monkeypatch, kind, source)
    entered, release, released = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def decrease():
        entered.set()
        await release.wait()
        released.set()

    model.decrease_serve_count.side_effect = decrease

    async def receive():
        # The client disconnects while the completed stream's release RPC is
        # still in flight. The disconnect handler cancels the stream task.
        await entered.wait()
        asyncio.get_running_loop().call_later(0.05, release.set)
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    with caplog.at_level(logging.ERROR, logger=restful_api.logger.name):
        await asyncio.wait_for(
            response(
                {"type": "http", "method": "POST", "asgi": {"version": "3.0"}},
                receive,
                send,
            ),
            timeout=5,
        )

    model.abort_request.assert_not_awaited()
    model.decrease_serve_count.assert_awaited_once()
    assert closed.is_set() and released.is_set()
    assert "Failed to release serve count" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, disconnect_during_send",
    [
        ("completion", False),
        ("chat", False),
        ("chat", True),
        ("responses", False),
    ],
    ids=["completion", "chat", "chat-during-done-send", "responses"],
)
async def test_disconnect_allows_pending_stream_release_to_finish_in_background(
    monkeypatch, kind, disconnect_during_send
):
    monkeypatch.setattr(streaming, "_STREAM_CLEANUP_WAIT_TIMEOUT", 0.05)
    source, closed, _ = _tracked_stream(wait_after_first=False)
    response, model, _ = await _create_streaming_response(monkeypatch, kind, source)
    sending_done = asyncio.Event()
    entered, release, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release_task = None

    async def decrease():
        nonlocal release_task
        release_task = asyncio.current_task()
        entered.set()
        await release.wait()
        released.set()

    model.decrease_serve_count.side_effect = decrease

    async def receive():
        await (sending_done if disconnect_during_send else entered).wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if disconnect_during_send and b"[DONE]" in message.get("body", b""):
            sending_done.set()
            await asyncio.Event().wait()

    response_task = asyncio.create_task(
        response(
            {"type": "http", "method": "POST", "asgi": {"version": "3.0"}},
            receive,
            send,
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        done, _ = await asyncio.wait([response_task], timeout=1)
        assert response_task in done, "Disconnected response still waits for release"
        response_task.result()
        assert release_task is not None and not release_task.done()
        assert release_task in streaming._pending_stream_cleanups
        assert closed.is_set()
        assert not released.is_set()
        model.abort_request.assert_not_awaited()
        model.decrease_serve_count.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(response_task, return_exceptions=True)
        if release_task is not None:
            await release_task

    assert released.is_set()
    assert release_task not in streaming._pending_stream_cleanups
    model.decrease_serve_count.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat", "responses"])
async def test_iterator_close_failure_still_releases_serve_count(monkeypatch, kind):
    close_attempted = asyncio.Event()

    async def failing_close_stream():
        try:
            yield b'{"choices": []}'
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            close_attempted.set()
            raise RuntimeError("close failed")

    response, model, decrease_completed = await _create_streaming_response(
        monkeypatch, kind, failing_close_stream()
    )

    first = await anext(response.body_iterator)
    assert (
        first["event"] == "response.created"
        if kind == "responses"
        else first == b'{"choices": []}'
    )
    await response.body_iterator.aclose()

    model.abort_request.assert_awaited_once_with(f"{kind}-request")
    model.decrease_serve_count.assert_awaited_once()
    assert close_attempted.is_set()
    assert decrease_completed.is_set()


@pytest.mark.asyncio
async def test_chat_passes_request_id_outside_generation_config(monkeypatch):
    model = SimpleNamespace(
        uid=b"chat-model",
        chat=AsyncMock(return_value=b'{"choices": []}'),
        is_vllm_backend=AsyncMock(return_value=True),
        get_limit_mm_per_prompt=AsyncMock(return_value=None),
    )
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_family": "test-family"})
    )

    async def require_model(*_args, **_kwargs):
        return model

    monkeypatch.setattr(restful_api, "require_model", require_model)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    response = await api.create_chat_completion(
        _Request(
            {
                "model": "chat-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
                "request_id": "chat-request",
            }
        )
    )

    assert response.body == b'{"choices": []}'
    model.chat.assert_awaited_once()
    call = model.chat.await_args
    assert call.kwargs["request_id"] == "chat-request"
    assert "request_id" not in call.args[1]
    assert "request_id" not in call.kwargs["raw_params"]


@pytest.mark.asyncio
async def test_non_vllm_chat_keeps_request_id_in_generation_config(monkeypatch):
    model = SimpleNamespace(
        uid=b"chat-model",
        chat=AsyncMock(return_value=b'{"choices": []}'),
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
    )
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_family": "test-family"})
    )

    async def require_model(*_args, **_kwargs):
        return model

    monkeypatch.setattr(restful_api, "require_model", require_model)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    response = await api.create_chat_completion(
        _Request(
            {
                "model": "chat-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
                "request_id": "chat-request",
            }
        )
    )

    assert response.body == b'{"choices": []}'
    call = model.chat.await_args
    assert call.args[1]["request_id"] == "chat-request"
    assert call.kwargs["request_id"] == "chat-request"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_vllm_terminal_error_reaches_http_or_sse_error(monkeypatch, stream):
    import json

    from fastapi import HTTPException

    from xinference.model.llm.vllm.core import VLLMModel

    engine_model = object.__new__(VLLMModel)
    engine_model._engine = SimpleNamespace(abort=AsyncMock())
    engine_model._active_request_ids = set()

    async def failed_outputs():
        yield SimpleNamespace(outputs=[SimpleNamespace(finish_reason="error")])

    async def chat(messages, config, **kwargs):
        outputs = engine_model._track_engine_request(
            kwargs["request_id"], failed_outputs()
        )
        if config.get("stream"):
            return outputs
        async for _ in outputs:
            pytest.fail("terminal error was returned as a successful result")

    model = SimpleNamespace(
        uid=b"chat-model",
        chat=chat,
        is_vllm_backend=AsyncMock(return_value=True),
        get_limit_mm_per_prompt=AsyncMock(return_value=None),
        abort_request=AsyncMock(),
        decrease_serve_count=AsyncMock(),
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(
            describe_model=AsyncMock(return_value={"model_family": "test-family"})
        )
    )
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    req = _Request(
        {
            "model": "chat-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
            "request_id": "failed",
        }
    )
    if stream:
        response = await api.create_chat_completion(req)
        chunks = [chunk async for chunk in response.body_iterator]
        assert len(chunks) == 1
        assert (
            json.loads(chunks[0]["data"])["error"]
            == api._chat_completion_error_detail()
        )
    else:
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(req)
        assert exc.value.status_code == 500
        assert exc.value.detail == api._chat_completion_error_detail()
    assert any(
        "finish_reason=error" in str(call.args[-1])
        for call in api._report_error_event.await_args_list
    )
    assert not engine_model._active_request_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_reports_the_model_error_when_generation_cannot_start(
    monkeypatch, stream
):
    import json

    import httpx
    from fastapi import FastAPI

    from ...core.model import ModelActor

    backend = SimpleNamespace(
        generate=MagicMock(), model_family=SimpleNamespace(to_description=dict)
    )
    model = ModelActor("supervisor", "worker", backend, "completion-model-0")
    model.uid = b"completion-model-rep0"
    # A failed reload leaves the actor here; _require_ready raises RuntimeError.
    model._model_state = "error"
    model.record_metrics = AsyncMock()
    model.is_vllm_backend = AsyncMock(return_value=False)
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    api = _new_api()
    api.handle_request_limit_error = restful_api.RESTfulAPI.handle_request_limit_error
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_ability": ["generate"]})
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, error: error)
    app = FastAPI()
    app.add_api_route("/v1/completions", api.create_completion, methods=["POST"])

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/completions",
            json={"model": "completion-model", "prompt": "hello", "stream": stream},
        )

    if stream:
        assert response.status_code == 200
        events = [
            json.loads(line[len("data:") :])
            for line in response.text.splitlines()
            if line.startswith("data:")
        ]
        assert events == [{"error": "Model is in error state"}]
    else:
        assert response.status_code == 500
        assert response.json() == {"detail": "Model is in error state"}
    backend.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "completion", "responses"])
@pytest.mark.parametrize("failure", ["duplicate", "limit"])
async def test_rejected_stream_setup_does_not_abort_request_owner(
    monkeypatch, kind, failure
):
    from ...core.utils import CancelMixin

    owner = CancelMixin()
    request_id = "rejected-request"
    running_id = request_id if failure == "duplicate" else "other-request"
    entered, release = asyncio.Event(), asyncio.Event()
    disconnect_handlers = []

    async def running_request():
        owner._add_running_task(running_id)
        entered.set()
        await release.wait()

    async def last_error(self, model_uid, error):
        return error

    async def reject(*args, **kwargs):
        if failure == "duplicate":
            owner._add_running_task(request_id)
            pytest.fail("The duplicate request must be rejected")
        raise RuntimeError("Rate limit reached for the model")

    async def abort(rejected_id):
        owner._cancel_running_task(rejected_id, block_duration=30)
        return "DONE"

    monkeypatch.setattr(restful_api.RESTfulAPI, "_get_model_last_error", last_error)
    monkeypatch.setattr(
        streaming,
        "_observe_sse_disconnect",
        lambda response, handler: disconnect_handlers.append(handler),
    )

    first = asyncio.create_task(running_request())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        method = "generate" if kind == "completion" else "chat"

        def configure(model):
            getattr(model, method).side_effect = reject
            model.abort_request.side_effect = abort

        response, model, _ = await _create_streaming_response(
            monkeypatch,
            kind,
            None,
            extra_body={"request_id": request_id},
            configure_model=configure,
        )
        if kind == "responses":
            assert response.status_code == (409 if failure == "duplicate" else 429)
            assert model.chat.await_args.kwargs["request_id"] == request_id
            assert not disconnect_handlers
            model.abort_request.assert_not_awaited()
            model.decrease_serve_count.assert_not_awaited()
            assert not first.done() and owner._running_tasks[running_id] is first
            return

        event = await anext(response.body_iterator)
        assert "error" in json.loads(event["data"])
        model.abort_request.assert_not_awaited()

        # Disconnect while the error is yielded, before the generator's finally.
        assert len(disconnect_handlers) == 1
        await disconnect_handlers[0]({"type": "http.disconnect"})
        model.abort_request.assert_not_awaited()
        model.decrease_serve_count.assert_not_awaited()
        with pytest.raises(StopAsyncIteration):
            await anext(response.body_iterator)
        assert not first.done()
        assert owner._running_tasks[running_id] is first

        if failure == "limit":
            # Rejected setup must not install an abort block for this fresh ID.
            owner._add_running_task(request_id)
            assert owner._running_tasks[request_id] is asyncio.current_task()
    finally:
        release.set()
        tasks = {first, *list(owner._running_tasks.values())}
        tasks.discard(asyncio.current_task())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat", "responses"])
async def test_explicit_zero_block_abort_ends_sse_without_reblocking(monkeypatch, kind):
    import httpx
    from fastapi import FastAPI

    from ...core.tests.test_request_priority import _close
    from ...core.tests.test_request_tracking import _streaming_actor
    from ...core.utils import CancelMixin

    method = "generate" if kind == "completion" else "chat"
    actor, _, entered = _streaming_actor(method, native=True)

    async def infer(*args, **kwargs):
        stream = await asyncio.create_task(getattr(actor, method)(*args, **kwargs))
        stream._actor_ref, stream._gc_destroy = actor, False
        return stream

    def configure(model):
        getattr(model, method).side_effect = infer
        model.abort_request.side_effect = actor.abort_request
        model.decrease_serve_count.side_effect = actor.decrease_serve_count

    response, model, _ = await _create_streaming_response(
        monkeypatch,
        kind,
        None,
        extra_body={"request_id": "r"},
        configure_model=configure,
    )

    async def abort(model_uid, request_id, block_duration, **kwargs):
        return {"msg": await actor.abort_request(request_id, block_duration)}

    api = _new_api()
    CancelMixin.__init__(api)
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(abort_request=abort)
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models/{model_uid}/requests/{request_id}/abort",
        api.abort_request,
        methods=["POST"],
    )
    pending = replacement = None
    try:
        if kind == "responses":
            assert model.chat.await_args.kwargs.get("request_id") == "r"
        await anext(response.body_iterator)
        if kind == "responses":
            await anext(response.body_iterator)  # response.in_progress precedes reads.
        pending = asyncio.create_task(anext(response.body_iterator))
        await asyncio.wait_for(entered.wait(), 3)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.post(
                f"/v1/models/{kind}-model/requests/r/abort", json={"block_duration": 0}
            )
        assert result.status_code == 200 and result.json() == {"msg": "DONE"}
        # Chat emits [DONE]; completions finish their pending read with EOF.
        await asyncio.gather(pending, return_exceptions=True)
        async for _ in response.body_iterator:
            pass
        replacement = await infer("hello", {"stream": True}, request_id="r")
        model.abort_request.assert_not_awaited()
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await response.body_iterator.aclose()
        if replacement is not None:
            await _close(replacement)
        blocks = [
            task
            for owner in (actor, api)
            for task in owner._running_tasks.values()
            if task.get_name() == owner._CANCEL_TASK_NAME
        ]
        for task in blocks:
            task.cancel()
        await asyncio.gather(*blocks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat", "responses"])
@pytest.mark.parametrize("native", [False, True])
async def test_late_sse_disconnect_does_not_abort_replacement(
    monkeypatch, kind, native
):
    import httpx
    from fastapi import FastAPI

    from ...core.tests.test_request_priority import _close
    from ...core.tests.test_request_tracking import _streaming_actor
    from ...core.utils import CancelMixin

    method = "generate" if kind == "completion" else "chat"
    actor, _, _ = _streaming_actor(method, native=native)

    async def chunks():
        yield {"choices": []}
        yield {"choices": []}
        await asyncio.Event().wait()

    async def generate(*args, **kwargs):
        return chunks()

    setattr(actor._model, f"async_{method}", generate)

    async def infer(*args, **kwargs):
        stream = await asyncio.create_task(getattr(actor, method)(*args, **kwargs))
        stream._actor_ref, stream._gc_destroy = actor, False
        return stream

    def configure(model):
        getattr(model, method).side_effect = infer
        model.abort_request.side_effect = actor.abort_request
        model.decrease_serve_count.side_effect = actor.decrease_serve_count

    response, model, _ = await _create_streaming_response(
        monkeypatch,
        kind,
        None,
        extra_body={"request_id": "r"},
        configure_model=configure,
    )

    async def abort(model_uid, request_id, block_duration, **kwargs):
        return {"msg": await actor.abort_request(request_id, block_duration)}

    api = _new_api()
    CancelMixin.__init__(api)
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(abort_request=abort)
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models/{model_uid}/requests/{request_id}/abort",
        api.abort_request,
        methods=["POST"],
    )
    sending, disconnected = asyncio.Event(), asyncio.Event()

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            sending.set()
            await asyncio.Event().wait()

    async def receive():
        await disconnected.wait()
        return {"type": "http.disconnect"}

    task = asyncio.create_task(
        response({"type": "http", "method": "POST"}, receive, send)
    )
    replacement = None
    try:
        if kind == "responses":
            assert model.chat.await_args.kwargs.get("request_id") == "r"
        await asyncio.wait_for(sending.wait(), 3)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.post(
                f"/v1/models/{kind}-model/requests/r/abort", json={"block_duration": 0}
            )
        assert result.status_code == 200 and result.json() == {"msg": "DONE"}
        assert not task.done()  # The old response has not consumed EOF.
        replacement = await infer("hello", {"stream": True}, request_id="r")
        assert await anext(replacement)
        disconnected.set()
        await asyncio.wait_for(task, 3)
        assert await anext(replacement)
        if native:
            actor._model.abort_request.assert_awaited_once_with("r")
    finally:
        disconnected.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await response.body_iterator.aclose()
        if replacement is not None:
            await _close(replacement)
            await actor.decrease_serve_count()
        blocks = [
            t
            for owner in (actor, api)
            for t in owner._running_tasks.values()
            if t.get_name() == owner._CANCEL_TASK_NAME
        ]
        for t in blocks:
            t.cancel()
        await asyncio.gather(*blocks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, status, block_duration",
    [
        (b"", 200, 30),
        (b" \n", 200, 30),
        (b'{"block_duration": 0}', 200, 0),
        (b"{", 400, None),
        (b"[]", 400, None),
        (b"null", 400, None),
        (b'{"block_duration": 1.5}', 200, 1.5),
        (b'{"block_duration": "30"}', 400, None),
        (b'{"block_duration": null}', 400, None),
        (b'{"block_duration": [30]}', 400, None),
        (b'{"block_duration": true}', 400, None),
        (b'{"block_duration": false}', 400, None),
    ],
)
async def test_abort_route_body_is_optional(body, status, block_duration):
    import httpx
    from fastapi import FastAPI

    from ...core.utils import CancelMixin

    abort = AsyncMock(return_value={"msg": "NO_OP"})
    api = _new_api()
    CancelMixin.__init__(api)
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(abort_request=abort)
    )
    app = FastAPI()
    app.add_api_route(
        "/v1/models/{model_uid}/requests/{request_id}/abort",
        api.abort_request,
        methods=["POST"],
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.post("/v1/models/m/requests/r/abort", content=body)
        assert result.status_code == status, result.text
        if status == 200:
            assert result.json() == {"msg": "NO_OP"}
            assert abort.await_args.args == ("m", "r", block_duration)
            assert ("r" in api._running_tasks) == (block_duration > 0)
        else:
            abort.assert_not_awaited()
    finally:
        blocks = list(api._running_tasks.values())
        for task in blocks:
            task.cancel()
        await asyncio.gather(*blocks, return_exceptions=True)


@pytest.mark.asyncio
async def test_abort_route_rejects_json_decoder_recursion():
    api = _new_api()
    api._get_supervisor_ref = AsyncMock()
    request = AsyncMock(spec=restful_api.Request)
    request.json.side_effect = RecursionError
    request.body.return_value = b"[[]]"

    with pytest.raises(HTTPException) as caught:
        await api.abort_request(request, "m", "r")
    assert caught.value.status_code == 400
    assert caught.value.detail == "Request body must be valid JSON"
    api._get_supervisor_ref.assert_not_awaited()


def test_short_chat_skips_credential_lookup_for_prefix_hint():
    from fastapi import Request

    request = Request({"type": "http", "headers": []})
    with patch.object(chat_handler, "_request_credential") as credential:
        for config in ({}, {"tools": [{"description": "small"}]}):
            assert (
                chat_handler._chat_prefix_hint(
                    request, [{"role": "user", "content": "hi"}], config
                )
                is None
            )
    credential.assert_not_called()


def test_prefix_hint_is_scoped_and_only_uses_leading_context():
    from fastapi import Request

    hint = chat_handler._chat_prefix_hint
    alice = Request({"type": "http", "headers": [(b"authorization", b"Bearer alice")]})
    bob = Request({"type": "http", "headers": [(b"authorization", b"Bearer bob")]})
    prefix = "long instructions " * 512
    messages: list[dict] = [
        {"role": "system", "content": prefix},
        {"role": "user", "content": "one"},
    ]
    key = hint(alice, messages, {})
    assert key and len(key) == 64
    messages[1]["content"] = "two"
    assert hint(alice, messages, {}) == key
    messages[0]["content"] = [{"type": "text", "text": prefix}]
    assert hint(alice, messages, {}) == key
    assert hint(bob, messages, {}) != key
    assert hint(alice, messages, {"cache_salt": "other"}) != key
    assert hint(alice, messages, {"lora_name": "adapter"}) is None
    messages[0]["content"] = "different " + prefix
    assert hint(alice, messages, {}) != key
    assert hint(alice, messages[1:], {}) is None
    assert hint(alice, messages[1:], {"tools": [{"description": prefix}]})
    assert (
        hint(alice, [{"role": "user", "content": [{"type": "image_url"}]}], {}) is None
    )


def test_chat_prefix_levels_preserve_shorter_shared_tools_and_credential_scope():
    from fastapi import Request

    def hint(doc, size, salt="one", credential=b"Bearer alice"):
        request = Request({"type": "http", "headers": [(b"authorization", credential)]})
        return chat_handler._chat_prefix_hint(
            request,
            [{"role": "user", "content": doc * size}],
            {"tools": [{"description": "t" * 9000}], "cache_salt": salt},
        )

    first = hint("A", 9000)
    assert len(first) == 128
    assert first[:64] == hint("B", 9000)[:64] == hint("A", 1)
    assert first[64:] != hint("B", 9000)[64:]
    assert hint("A", 9000, "other")[64:] != first[64:]
    assert hint("A", 9000, credential=b"Bearer bob")[64:] != first[64:]
    longest = hint("文", 50000)
    assert len(longest) == 192
    assert longest == hint("文", 30000)
