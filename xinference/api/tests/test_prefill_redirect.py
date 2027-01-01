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
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import xoscar as xo
from fastapi import HTTPException

from ...core.exceptions import PrefillRedirect
from .. import restful_api, streaming
from .test_llm_request_abort import _new_api, _Request


def _request(**kwargs):
    request = _Request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x" * 9000}],
            "request_id": "client-id",
            **kwargs,
        }
    )
    request.receive = asyncio.Event().wait
    return request


def _actor(index):
    return SimpleNamespace(
        uid=f"m-rep{index}".encode(),
        is_vllm_backend=AsyncMock(return_value=True),
        release_chat_reservation=AsyncMock(),
        preflight_multimodal_request=AsyncMock(return_value={}),
        chat=AsyncMock(return_value=b"ok"),
        abort_request=AsyncMock(),
        decrease_serve_count=AsyncMock(),
    )


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.delenv("XINFERENCE_XL_PREFILL_ROUTING", raising=False)
    monkeypatch.delenv("XINFERENCE_XL_PREFILL_RESELECT", raising=False)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, err: err)
    source, target = _actor(0), _actor(1)
    supervisor = SimpleNamespace(
        get_chat_model=AsyncMock(return_value=(source, True, False)),
        get_model=AsyncMock(return_value=source),
        describe_model=AsyncMock(return_value={"supports_chat_tools": True}),
        update_cache_session=AsyncMock(),
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    return api, supervisor, source, target


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"routing_key": "session"},
        {"cache_session": {"id": "session", "revision": 0}},
        {"priority_hint": -1},
        {"priority": 0},
        {"n": 2},
        {"tools": [{"type": "function", "function": {"name": "tool"}}]},
        {
            "messages": [
                {"role": "system", "content": "x" * 9000},
                {"role": "user", "content": "hello"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AA=="},
                        }
                    ],
                },
            ]
        },
        {"messages": [{"role": "user", "content": "short"}]},
    ],
)
async def test_no_authorization_for_ineligible_chat(chat, options):
    api, supervisor, source, _ = chat
    await api.create_chat_completion(
        _request(
            allow_prefill_reselect=True,
            _chat_reservation_id="pr-fake",
            _prefill_route={"reservation": "pr-fake"},
            **options,
        )
    )
    for call in supervisor.get_chat_model.await_args_list:
        assert "allow_prefill_reselect" not in call.kwargs.get("routing_request", {})
    call = source.chat.await_args
    assert call.kwargs.get("_chat_reservation_id") != "pr-fake"
    for config in [call.args[1], call.kwargs["raw_params"]]:
        assert "allow_prefill_reselect" not in config
        assert "_chat_reservation_id" not in config
        assert "_prefill_route" not in config


@pytest.mark.asyncio
@pytest.mark.parametrize("feature", ["ROUTING", "RESELECT"])
async def test_both_switches_required(chat, monkeypatch, feature):
    api, supervisor, source, target = chat
    monkeypatch.setenv("XINFERENCE_XL_PREFILL_" + feature, "0")
    source.chat.side_effect = PrefillRedirect(target, "pr-target")
    with pytest.raises(HTTPException):
        await api.create_chat_completion(_request(allow_prefill_reselect=True))
    routing = supervisor.get_chat_model.await_args.kwargs["routing_request"]
    assert "allow_prefill_reselect" not in routing
    target.chat.assert_not_awaited()


class _Replica(xo.StatelessActor):
    def __init__(self, peer=None):
        super().__init__()
        self.peer = peer
        self.calls = []
        self.released = 0

    async def is_vllm_backend(self):
        return True

    @xo.generator
    async def chat(
        self, messages, config, request_id, _chat_reservation_id, raw_params
    ):
        self.calls.append(
            (request_id, _chat_reservation_id, raw_params.get("_pending_stream_id"))
        )
        if not config.get("stream"):
            if self.peer is not None:
                raise PrefillRedirect(self.peer, "pr-target")
            return b"ok"

        async def chunks():
            if self.peer is not None:
                raise PrefillRedirect(self.peer, "pr-target")
            yield b"ok"

        return chunks()

    async def decrease_serve_count(self):
        self.released += 1

    async def stats(self):
        return self.calls, self.released


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_redirect_xoscar_before_submit(chat, stream):
    from xoscar.serialization import deserialize, serialize
    from xoscar.utils import wrap_exception

    api, supervisor, _, _ = chat
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        target = await xo.create_actor(
            _Replica, uid="m-rep1", address=pool.external_address
        )
        source = await xo.create_actor(
            _Replica, target, uid="m-rep0", address=pool.external_address
        )
        wrapped = wrap_exception(
            PrefillRedirect(target, "pr-target"), message="prefill"
        )
        remote = deserialize(*serialize(wrapped))
        assert isinstance(remote, PrefillRedirect)
        assert remote.model.uid == target.uid and remote.reservation_id == "pr-target"
        supervisor.get_chat_model.return_value = (source, True, False)
        response = await api.create_chat_completion(_request(stream=stream))
        lookup = supervisor.get_chat_model.await_args
        assert lookup.kwargs["routing_request"]["allow_prefill_reselect"] is True
        if stream:
            assert [v async for v in response.body_iterator] == [b"ok", "[DONE]"]
            await response.background()
        else:
            assert response.body == b"ok"
        (a,), released_a = await source.stats()
        (b,), released_b = await target.stats()
        assert released_a == released_b == int(stream)
        assert a[:2] == ("client-id", lookup.args[2])
        assert b[:2] == ("client-id", "pr-target")
        if stream:
            assert a[2] and b[2] and a[2] != b[2]
        api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream, failure",
    [
        (False, "error"),
        (True, "error"),
        (False, "second"),
        (True, "second"),
        (True, "late"),
    ],
)
async def test_never_repeat_submission(chat, stream, failure):
    api, _, source, target = chat

    async def partial():
        yield b"first"
        raise PrefillRedirect(target, "pr-target")

    if failure == "late":
        source.chat.return_value = partial()
    elif failure == "second":
        source.chat.side_effect = PrefillRedirect(target, "pr-target")
        target.chat.side_effect = PrefillRedirect(source, "pr-third")
    else:
        source.chat.side_effect = RuntimeError("unknown completion state")
    if stream:
        response = await api.create_chat_completion(_request(stream=True))
        chunks = [v async for v in response.body_iterator]
        if failure == "late":
            assert chunks.pop(0) == b"first"
            source.decrease_serve_count.assert_awaited_once()
        assert len(chunks) == 1 and "error" in chunks[0]["data"]
    else:
        with pytest.raises(HTTPException):
            await api.create_chat_completion(_request())
    source.chat.assert_awaited_once()
    assert target.chat.await_count == int(failure == "second")
    if failure != "error":
        target.release_chat_reservation.assert_awaited_once_with("pr-target")
    if failure == "second":
        source.release_chat_reservation.assert_awaited_once_with("pr-third")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_disconnect_cancels_new_owner_only(chat, stream):
    api, _, source, target = chat
    source.chat.side_effect = PrefillRedirect(target, "pr-target")
    entered = asyncio.Event()

    async def pending(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    target.chat.side_effect = pending
    request = _request(stream=stream)

    async def disconnect():
        await entered.wait()
        return {"type": "http.disconnect"}

    request.receive = disconnect
    response = await asyncio.wait_for(api.create_chat_completion(request), 2)
    if stream:
        read = asyncio.create_task(anext(response.body_iterator))
        await asyncio.wait_for(entered.wait(), 2)
        read.cancel()
        with pytest.raises(StopAsyncIteration):
            await read
    else:
        assert response.status_code == 499
    source.abort_request.assert_not_awaited()
    target.abort_request.assert_awaited_once()
    assert target.abort_request.await_args.args == ("client-id",)
    target.release_chat_reservation.assert_awaited_once_with("pr-target")


@pytest.mark.asyncio
async def test_abort_during_source_cleanup_prevents_handoff(chat, monkeypatch):
    api, _, source, target = chat
    releasing, resume = asyncio.Event(), asyncio.Event()

    async def chunks():
        raise PrefillRedirect(target, "pr-reserved")
        yield

    async def release():
        releasing.set()
        await resume.wait()

    source.chat.return_value = chunks()
    source.decrease_serve_count.side_effect = release
    controllers = []
    controller = streaming._SSERequestAbortController

    def capture(*args, **kwargs):
        controllers.append(controller(*args, **kwargs))
        return controllers[-1]

    monkeypatch.setattr(streaming, "_SSERequestAbortController", capture)
    response = await api.create_chat_completion(_request(stream=True))
    read = asyncio.create_task(anext(response.body_iterator))
    try:
        await asyncio.wait_for(releasing.wait(), 2)
        await controllers[0].abort()
    finally:
        resume.set()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(read, 2)
    source.decrease_serve_count.assert_awaited_once()
    target.chat.assert_not_awaited()
    target.release_chat_reservation.assert_awaited_once_with("pr-reserved")
