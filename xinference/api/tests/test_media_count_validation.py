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

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException

from xinference.api import restful_api


class _Request:
    def __init__(self, body: dict[str, Any]):
        self.json = AsyncMock(return_value=body)


def _api():
    return SimpleNamespace(
        _set_trace_model=Mock(),
        _set_trace_model_type=Mock(),
        _check_model_access=Mock(),
        _add_running_task=Mock(),
        _report_error_event=AsyncMock(),
        _get_supervisor_ref=AsyncMock(),
        _get_model_last_error=AsyncMock(side_effect=lambda _uid, error: error),
        handle_request_limit_error=Mock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "model_method"),
    [
        (restful_api.RESTfulAPI.create_images, "text_to_image"),
        (restful_api.RESTfulAPI.create_videos, "text_to_video"),
    ],
)
@pytest.mark.parametrize("count", [1.5, True, "2", None, 0, -1])
async def test_generation_rejects_invalid_output_counts(handler, model_method, count):
    api = _api()
    model = SimpleNamespace(
        uid=b"model-replica",
        **{model_method: AsyncMock(return_value=b"{}")},
    )
    request = _Request({"model": "model", "prompt": "a test", "n": count})

    with patch.object(
        restful_api, "require_model", AsyncMock(return_value=model)
    ) as lookup:
        with pytest.raises(HTTPException) as exc_info:
            await handler(api, request)

    assert exc_info.value.status_code == 400
    assert "n" in str(exc_info.value.detail).lower()
    lookup.assert_not_awaited()
    getattr(model, model_method).assert_not_awaited()
    api._check_model_access.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "model_method", "model_type"),
    [
        (restful_api.RESTfulAPI.create_images, "text_to_image", "image"),
        (restful_api.RESTfulAPI.create_videos, "text_to_video", "video"),
    ],
)
async def test_generation_accepts_positive_integer_output_counts(
    handler, model_method, model_type
):
    api = _api()
    model_call = AsyncMock(return_value=b"{}")
    model = SimpleNamespace(uid=b"model-replica", **{model_method: model_call})
    request = _Request({"model": "model", "prompt": "a test", "n": 2})

    with patch.object(restful_api, "require_model", AsyncMock(return_value=model)):
        response = await handler(api, request)

    assert response.status_code == 200
    assert response.body == b"{}"
    assert model_call.await_args.kwargs["n"] == 2
    api._set_trace_model_type.assert_called_once_with(model_type)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "model_method"),
    [
        (restful_api.RESTfulAPI.create_images, "text_to_image"),
        (restful_api.RESTfulAPI.create_videos, "text_to_video"),
    ],
)
async def test_generation_defaults_to_one_output(handler, model_method):
    api = _api()
    model_call = AsyncMock(return_value=b"{}")
    model = SimpleNamespace(uid=b"model-replica", **{model_method: model_call})
    request = _Request({"model": "model", "prompt": "a test"})

    with patch.object(restful_api, "require_model", AsyncMock(return_value=model)):
        response = await handler(api, request)

    assert response.status_code == 200
    assert model_call.await_args.kwargs["n"] == 1
