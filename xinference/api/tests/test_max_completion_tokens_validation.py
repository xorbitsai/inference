# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""``max_completion_tokens`` is copied to ``max_tokens`` after schema validation."""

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
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    return api, model


def _body(**extra):
    return {"model": "m", "messages": [{"role": "user", "content": "hello"}], **extra}


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1])
async def test_chat_rejects_max_completion_tokens_below_one(monkeypatch, value):
    api, model = _api(monkeypatch)

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_Request(_body(max_completion_tokens=value)))

    assert exc.value.status_code == 422
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_still_uses_max_completion_tokens(monkeypatch):
    api, model = _api(monkeypatch)

    response = await api.create_chat_completion(
        _Request(_body(max_completion_tokens=5))
    )

    assert response.body == b'{"choices": []}'
    assert model.chat.await_args.args[1]["max_tokens"] == 5


@pytest.mark.asyncio
async def test_chat_accepts_null_max_completion_tokens(monkeypatch):
    api, model = _api(monkeypatch)

    response = await api.create_chat_completion(
        _Request(_body(max_completion_tokens=None, max_tokens=3))
    )

    assert response.body == b'{"choices": []}'
    assert model.chat.await_args.args[1]["max_tokens"] == 3
