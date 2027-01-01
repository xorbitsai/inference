"""Test SDAPI routing, validated payloads and actor dispatch without a GPU."""

# CI: linux

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import xoscar as xo
from fastapi import APIRouter, HTTPException
from starlette.requests import Request
from xoscar.utils import get_next_port

from ...core.rpc_context import RPC_METADATA_KEY
from ...core.supervisor_upgrade import SupervisorGateway
from ..restful_api import RESTfulAPI
from ..routers.images import register_routes
from ..schemas import SDAPIControlNetDetect, SDAPIImg2imgRequst, SDAPITxt2imgRequst
from .deep_json import too_deeply_nested


def request(payload=None, query=b""):
    async def receive():
        return {
            "type": "http.request",
            "body": json.dumps(payload or {}).encode(),
            "more_body": False,
        }

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [],
            "query_string": query,
        },
        receive,
    )


@pytest.fixture
def api():
    api = object.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock()
    api._check_model_access = lambda *a: None
    api._set_trace_model = lambda *a: None
    api._set_trace_model_type = lambda *a: None
    api._report_error_event = AsyncMock()
    return api


def test_routes_keep_auth_dependencies():
    handlers = SimpleNamespace(
        _router=APIRouter(), _auth_service=lambda: None, is_authenticated=lambda: True
    )
    handlers.__dict__.update(
        {
            name: (lambda: None)
            for name in [
                "create_images",
                "create_variations",
                "create_inpainting",
                "create_ocr",
                "create_doc_analyze",
                "create_image_edits",
                "sdapi_options",
                "sdapi_sd_models",
                "sdapi_samplers",
                "sdapi_loras",
                "sdapi_upscalers",
                "sdapi_progress",
                "sdapi_interrupt",
                "sdapi_txt2img",
                "sdapi_img2img",
                "sdapi_controlnet_model_list",
                "sdapi_controlnet_module_list",
                "sdapi_controlnet_control_types",
                "sdapi_controlnet_detect",
            ]
        }
    )
    register_routes(handlers)
    routes = {route.path: route for route in handlers._router.routes}
    docanalyze_route = routes["/v1/images/docanalyze"]
    assert docanalyze_route.endpoint is handlers.create_doc_analyze
    assert docanalyze_route.methods == {"POST"}
    assert docanalyze_route.dependencies[0].scopes == ["models:read"]
    assert (
        len([path for path in routes if path.startswith(("/sdapi", "/controlnet"))])
        == 13
    )
    assert all(route.dependencies for route in routes.values())


def test_schema_preserves_extensions_and_rejects_invalid_sizes():
    body = SDAPITxt2imgRequst.parse_obj(
        {
            "alwayson_scripts": {"ControlNet": {"args": []}},
            "subseed": 42,
            "enable_hr": True,
        }
    )
    assert body.subseed == 42 and body.hr_scale == 2
    with pytest.raises(ValueError):
        SDAPITxt2imgRequst(width=0)
    with pytest.raises(ValueError):
        SDAPIImg2imgRequst(init_images=[])
    assert SDAPIControlNetDetect().controlnet_module == "none"


@pytest.mark.asyncio
async def test_txt2img_passes_extension_parameters(api):
    actor = SimpleNamespace(
        uid="image", txt2img=AsyncMock(return_value='{"images": []}')
    )
    api._get_supervisor_ref.return_value.get_model = AsyncMock(return_value=actor)
    result = await api.sdapi_txt2img(
        request(
            {
                "model": "image",
                "request_id": "req",
                "seed": 9,
                "subseed": 10,
                "batch_size": 2,
                "alwayson_scripts": {"ControlNet": {"args": []}},
            }
        )
    )
    assert result.status_code == 200
    kwargs = actor.txt2img.call_args.kwargs
    assert kwargs["request_id"] == "req" and kwargs["batch_size"] == 2
    assert "ControlNet" in kwargs["alwayson_scripts"]


@pytest.mark.asyncio
async def test_progress_and_interrupt(api):
    supervisor = api._get_supervisor_ref.return_value
    supervisor.get_progress = AsyncMock(return_value=0.5)
    result = await api.sdapi_progress(request(query=b"request_id=r"))
    assert json.loads(result.body)["progress"] == 0.5
    progress_args, progress_kwargs = supervisor.get_progress.await_args
    assert progress_args == ("r",)
    progress_metadata = progress_kwargs[RPC_METADATA_KEY]
    assert (
        str(uuid.UUID(progress_metadata["correlation_id"]))
        == progress_metadata["correlation_id"]
    )
    assert progress_metadata["operation_request_id"] == "r"
    assert progress_metadata["actor_call_id"]

    actor = SimpleNamespace(abort_request=AsyncMock(return_value="DONE"))
    supervisor.get_model = AsyncMock(return_value=actor)
    result = await api.sdapi_interrupt(request({"model": "sd", "request_id": "r"}))
    assert json.loads(result.body)["status"] == "DONE"
    abort_args, abort_kwargs = actor.abort_request.await_args
    assert abort_args == ("r",)
    abort_metadata = abort_kwargs[RPC_METADATA_KEY]
    assert (
        str(uuid.UUID(abort_metadata["correlation_id"]))
        == abort_metadata["correlation_id"]
    )
    assert abort_metadata["operation_request_id"] == "r"
    assert abort_metadata["actor_call_id"]


@pytest.mark.asyncio
async def test_progress_returns_404_for_unknown_request(api):
    supervisor = api._get_supervisor_ref.return_value
    supervisor.get_progress = AsyncMock(side_effect=KeyError("missing"))
    with pytest.raises(HTTPException) as exc_info:
        await api.sdapi_progress(request(query=b"request_id=missing"))
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Request operation missing not found"


@pytest.mark.asyncio
async def test_controlnet_detect_alias(api):
    supervisor = api._get_supervisor_ref.return_value
    supervisor.list_models = AsyncMock(
        return_value={"sd": {"model_type": "image", "controlnet": [{}]}}
    )
    actor = SimpleNamespace(
        controlnet_detect=AsyncMock(return_value='{"images": ["ok"]}')
    )
    supervisor.get_model = AsyncMock(return_value=actor)
    await api.sdapi_controlnet_detect(request({"controlnet_images": ["encoded"]}))
    assert actor.controlnet_detect.call_args.kwargs["controlnet_input_images"] == [
        "encoded"
    ]
    assert "controlnet_images" not in actor.controlnet_detect.call_args.kwargs


class RetainedControlNetModel(xo.StatelessActor):
    def controlnet_detect(self, **kwargs):
        return json.dumps({"images": kwargs["controlnet_input_images"]})


class ControlNetSupervisor(xo.StatelessActor):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def list_models(self):
        return {"sd": {"model_type": "image", "controlnet": True}}

    def get_model(self, model_uid, **kwargs):
        assert model_uid == "sd"
        return self.model


@pytest.mark.asyncio
async def test_controlnet_detect_reaches_retained_model_through_closed_gateway(api):
    pool = await xo.create_actor_pool(
        address=f"127.0.0.1:{get_next_port()}", n_process=0
    )
    try:
        model = await xo.create_actor(
            RetainedControlNetModel, address=pool.external_address
        )
        supervisor = await xo.create_actor(
            ControlNetSupervisor, model, address=pool.external_address
        )
        gateway = await xo.create_actor(
            SupervisorGateway, address=pool.external_address
        )
        await gateway.select_supervisor(supervisor)
        await gateway.release_supervisor()
        api._get_supervisor_ref.return_value = gateway
        for final in (False, True):
            await gateway.prepare_supervisor_switch(final=final)
            response = await asyncio.wait_for(
                api.sdapi_controlnet_detect(
                    request({"controlnet_images": ["encoded"]})
                ),
                1,
            )
            assert json.loads(response.body) == {"images": ["encoded"]}
    finally:
        await pool.stop()


@pytest.mark.asyncio
async def test_sdapi_validation_returns_client_error(api):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        await api.sdapi_txt2img(request({"width": 0}))
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_detect_forwards_masks(api):
    supervisor = api._get_supervisor_ref.return_value
    supervisor.list_models = AsyncMock(
        return_value={"sd": {"model_type": "image", "controlnet": [{}]}}
    )
    actor = SimpleNamespace(controlnet_detect=AsyncMock(return_value='{"images": []}'))
    supervisor.get_model = AsyncMock(return_value=actor)
    await api.sdapi_controlnet_detect(
        request(
            {
                "controlnet_module": "inpaint",
                "controlnet_input_images": ["image"],
                "controlnet_masks": ["mask"],
            }
        )
    )
    assert actor.controlnet_detect.call_args.kwargs["controlnet_masks"] == ["mask"]


@pytest.mark.asyncio
async def test_lora_list_uses_live_worker_registry(api):
    api._get_supervisor_ref.return_value.list_model_registrations = AsyncMock(
        return_value=[{"model_family": "lora", "model_name": "registered-style"}]
    )
    result = await api.sdapi_loras(request())
    assert json.loads(result.body)[0]["name"] == "registered-style"


@pytest.mark.asyncio
async def test_txt2img_cancellation_returns_conflict(api):
    import asyncio

    from fastapi import HTTPException

    actor = SimpleNamespace(
        uid="sd", txt2img=AsyncMock(side_effect=asyncio.CancelledError)
    )
    api._get_supervisor_ref.return_value.get_model = AsyncMock(return_value=actor)
    with pytest.raises(HTTPException) as exc:
        await api.sdapi_txt2img(request({"model": "sd", "request_id": "cancel"}))
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_preprocessors_do_not_require_controlnet_weights(api):
    supervisor = api._get_supervisor_ref.return_value
    supervisor.list_models = AsyncMock(
        return_value={
            "sd": {"model_type": "image", "model_base": "SD 1.5", "controlnet": None}
        }
    )
    supervisor.get_model = AsyncMock(
        return_value=SimpleNamespace(
            controlnet_module_list=AsyncMock(
                return_value='{"module_list": ["none", "canny"]}'
            )
        )
    )
    result = await api.sdapi_controlnet_module_list(request())
    assert "canny" in json.loads(result.body)["module_list"]


@pytest.mark.asyncio
async def test_actor_abort_reports_cancelled_task_when_model_returns_noop():
    import asyncio

    from ...core.model import ModelActor

    task = asyncio.create_task(asyncio.sleep(60))
    actor = SimpleNamespace(
        _running_tasks={"r": task},
        _CANCEL_TASK_NAME="blocked",
        _cancel_running_task=lambda *args: task.cancel(),
        _model=SimpleNamespace(abort_request=AsyncMock(return_value="NO_OP")),
    )
    try:
        assert await ModelActor.abort_request(actor, "r") == "DONE"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["sdapi_txt2img", "sdapi_img2img"])
@pytest.mark.parametrize("extra", ["[1]", "1", "not json", "too deep"])
async def test_sdapi_rejects_bad_kwargs_before_the_model(api, route, extra):
    actor = SimpleNamespace(uid="sd", txt2img=AsyncMock(), img2img=AsyncMock())
    api._get_supervisor_ref.return_value.get_model = AsyncMock(return_value=actor)
    if extra == "too deep":
        extra = too_deeply_nested().decode()
    payload = {"model": "sd", "kwargs": extra}
    if route == "sdapi_img2img":
        payload["init_images"] = ["image"]
    with pytest.raises(HTTPException) as exc:
        await getattr(api, route)(request(payload))
    assert exc.value.status_code == 400
    actor.txt2img.assert_not_called()
    actor.img2img.assert_not_called()
    api._report_error_event.assert_not_called()


@pytest.mark.asyncio
async def test_sdapi_merges_object_kwargs(api):
    actor = SimpleNamespace(uid="sd", txt2img=AsyncMock(return_value='{"images": []}'))
    api._get_supervisor_ref.return_value.get_model = AsyncMock(return_value=actor)
    result = await api.sdapi_txt2img(
        request({"model": "sd", "kwargs": json.dumps({"guidance_rescale": 0.5})})
    )
    assert result.status_code == 200
    assert actor.txt2img.call_args.kwargs["guidance_rescale"] == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["sdapi_txt2img", "sdapi_img2img"])
async def test_sdapi_internal_fields_are_not_expanded_to_model(api, route):
    actor = SimpleNamespace(
        uid="sd",
        txt2img=AsyncMock(return_value='{"images": []}'),
        img2img=AsyncMock(return_value='{"images": []}'),
    )
    api._get_supervisor_ref.return_value.get_model = AsyncMock(return_value=actor)
    internal = {
        "inference_execution_handle": "exec-handle",
        "_priority_request_id": "priority-request",
        "_request_priority": 9,
        "_chat_reservation_id": "reservation",
    }
    payload = {
        "model": "sd",
        "kwargs": json.dumps({"guidance_rescale": 0.5, **internal}),
    }
    if route == "sdapi_img2img":
        payload["init_images"] = ["image"]
    result = await getattr(api, route)(request(payload))
    assert result.status_code == 200
    method = actor.txt2img if route == "sdapi_txt2img" else actor.img2img
    forwarded = method.call_args.kwargs
    assert "kwargs" not in forwarded
    assert forwarded["guidance_rescale"] == 0.5
    assert not set(internal).intersection(forwarded)
