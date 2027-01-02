# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""A non-object ``extra_body`` is a bad request, not a server error."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from .. import restful_api
from .test_llm_request_abort import _new_api, _Request


def _api(monkeypatch):
    model = SimpleNamespace(
        uid=b"m-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=b'{"choices": []}'),
        generate=AsyncMock(return_value=b'{"choices": []}'),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        get_chat_model=AsyncMock(return_value=(model, False)),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    return api, model


BAD = ["x", 1, 1.5, [], True]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body", BAD)
async def test_chat_rejects_non_object_extra_body(monkeypatch, extra_body):
    api, model = _api(monkeypatch)
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}],
        "extra_body": extra_body,
    }

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_Request(body))

    assert exc.value.status_code == 400
    assert exc.value.detail == "extra_body must be an object"
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body", BAD)
async def test_completion_rejects_non_object_extra_body(monkeypatch, extra_body):
    api, model = _api(monkeypatch)
    body = {"model": "m", "prompt": "hello", "extra_body": extra_body}

    with pytest.raises(HTTPException) as exc:
        await api.create_completion(_Request(body))

    assert exc.value.status_code == 400
    assert exc.value.detail == "extra_body must be an object"
    model.generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body", [None, {}, {"guided_regex": "a|b"}])
async def test_chat_accepts_object_or_null_extra_body(monkeypatch, extra_body):
    api, model = _api(monkeypatch)
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}],
        "extra_body": extra_body,
    }

    response = await api.create_chat_completion(_Request(body))

    assert response.body == b'{"choices": []}'
    if extra_body:
        assert model.chat.await_args.args[1]["guided_regex"] == "a|b"
