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

# CI: linux

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image

from ...core.model import ModelActor
from ...model.image.core import match_diffusion
from ...model.image.ideogram46 import Ideogram46ImageModel
from ..restful_api import RESTfulAPI
from ..routers.images import register_routes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompts,expected_error",
    [
        (["make it blue"], None),
        ([], "Ideogram-4.6-dev requires a prompt"),
        (
            ["make it blue", "make it red"],
            "Ideogram-4.6-dev accepts exactly one prompt",
        ),
    ],
    ids=["single-prompt", "missing-prompt", "multiple-prompts"],
)
async def test_ideogram46_variations_multipart_prompt(
    monkeypatch, prompts, expected_error
):
    spec = match_diffusion("Ideogram-4.6-dev", download_hub="huggingface")
    model = Ideogram46ImageModel("test", "unused", spec, device="cpu")
    image = Image.new("RGB", (256, 256))
    pipeline = model._pipeline = Mock(return_value=SimpleNamespace(images=[image]))
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._get_progress_tracker_ref = AsyncMock()
    monkeypatch.setattr(
        "xinference.api.restful_api.require_model", AsyncMock(return_value=actor)
    )

    app = FastAPI()
    api = object.__new__(RESTfulAPI)
    api._router = app.router
    api._auth_service = api._advanced_auth_service = None
    api._get_supervisor_ref = AsyncMock()
    api._report_error_event = AsyncMock()
    api._add_running_task = Mock()
    register_routes(api)

    upload = io.BytesIO()
    image.save(upload, format="PNG")
    fields = [("image", ("reference.png", upload.getvalue(), "image/png"))]
    fields += [("prompt", (None, prompt)) for prompt in prompts]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/images/variations",
            data={"model": "test", "response_format": "b64_json"},
            files=fields,
        )

    if expected_error:
        assert response.status_code == 400, response.text
        assert response.json() == {"detail": expected_error}
        pipeline.assert_not_called()
    else:
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["b64_json"]
        assert pipeline.call_args.args == ("make it blue",)
        [[reference]] = pipeline.call_args.kwargs["reference_images"]
        assert reference.size == image.size
    api._report_error_event.assert_not_awaited()
