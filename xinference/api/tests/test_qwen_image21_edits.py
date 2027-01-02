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

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import UploadFile

from ...core.exceptions import InvalidModelRequestError, ModelNotReadyError
from ...core.supervisor import SupervisorActor
from ..handlers.images import _has_transparency
from ..restful_api import RESTfulAPI


def _upload_image():
    buffer = io.BytesIO()
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(buffer, format="PNG")
    buffer.seek(0)
    return UploadFile(buffer, filename="reference.png")


@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen-Image-2.1",
        "Qwen-Image-2.1-Turbo",
        "Qwen-Image-Edit-2511",
        "Ming-Image-0.1-Design",
        "Ming-Image-0.1-Design-Layer",
    ],
)
def test_image_edits_alpha_depends_on_model_name(model_name):
    model_ref = SimpleNamespace(
        uid=b"custom-model-uid-rep1",
        image_to_image=AsyncMock(return_value=b'{"data": []}'),
    )
    recovering = SimpleNamespace(
        describe_model=AsyncMock(
            side_effect=ModelNotReadyError("replica 0 is recovering")
        )
    )
    healthy = SimpleNamespace(
        get_model=AsyncMock(return_value=model_ref),
        describe_model=AsyncMock(return_value={"model_name": model_name}),
    )
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    info = supervisor._build_replica_info(2)
    supervisor._model_uid_to_replica_info = {"custom-model-uid": info}
    supervisor._replica_model_uid_to_worker = {
        "custom-model-uid-rep0": recovering,
        "custom-model-uid-rep1": healthy,
    }
    assert next(info.scheduler) == 0
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _report_error_event=AsyncMock(),
        _get_model_last_error=AsyncMock(side_effect=lambda uid, error: error),
        handle_request_limit_error=Mock(),
        _set_trace_model=Mock(),
        _set_trace_model_type=Mock(),
        _check_model_access=Mock(),
        _add_running_task=Mock(),
    )
    response = asyncio.run(
        RESTfulAPI.create_image_edits(
            api,
            request=Mock(),
            prompt="Edit",
            images=[_upload_image(), _upload_image()],
            mask=None,
            model="custom-model-uid",
            n=1,
            size="original",
            response_format="b64_json",
            stream=False,
            use_lightning=False if model_name == "Qwen-Image-Edit-2511" else None,
            kwargs=None,
        )
    )
    assert response.status_code == 200
    healthy.get_model.assert_awaited_once_with(model_uid="custom-model-uid-rep1")
    healthy.describe_model.assert_awaited_once_with(model_uid="custom-model-uid-rep1")
    recovering.describe_model.assert_not_awaited()
    kwargs = model_ref.image_to_image.call_args.kwargs
    if model_name == "Qwen-Image-Edit-2511":
        assert kwargs["use_lightning"] is False
    else:
        assert "use_lightning" not in kwargs
    for image in [kwargs["image"], *kwargs["reference_images"]]:
        if model_name in {
            "Qwen-Image-2.1",
            "Qwen-Image-2.1-Turbo",
            "Ming-Image-0.1-Design",
            "Ming-Image-0.1-Design-Layer",
        }:
            assert image.mode == "RGBA"
            assert image.getpixel((0, 0)) == (0, 0, 0, 0)
        else:
            assert image.mode == "RGB"
            assert image.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "method"),
    [
        ("create_images", "text_to_image"),
        ("create_variations", "image_to_image"),
        ("create_inpainting", "inpainting"),
        ("create_image_edits", "image_to_image"),
        ("sdapi_txt2img", "txt2img"),
    ],
)
async def test_invalid_lightning_request_returns_http_400(
    monkeypatch, endpoint, method
):
    message = (
        "Launch the model with a Lightning adapter before using use_lightning=true"
    )
    generate = AsyncMock(side_effect=InvalidModelRequestError(message))
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_name": "Qwen-Image"})
    )
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _report_error_event=AsyncMock(),
        _set_trace_model=Mock(),
        _set_trace_model_type=Mock(),
        _check_model_access=Mock(),
        _add_running_task=Mock(),
        _parse_sdapi_request=RESTfulAPI._parse_sdapi_request,
    )
    monkeypatch.setattr(
        "xinference.api.restful_api.require_model",
        AsyncMock(
            return_value=SimpleNamespace(uid=b"image-model-rep0", **{method: generate})
        ),
    )
    model, prompt = "image-model", "test"
    kwargs = '{"use_lightning": true}'
    body = {"model": model, "prompt": prompt, "kwargs": kwargs}
    options = {}
    if endpoint == "sdapi_txt2img":
        body = {"model": model, "prompt": prompt, "use_lightning": True}
    elif endpoint == "create_image_edits":
        options = dict(
            model=model,
            prompt=prompt,
            images=[_upload_image()],
            mask=None,
            n=1,
            size="original",
            response_format="url",
            stream=False,
            use_lightning=True,
            kwargs=None,
        )
    elif endpoint in ("create_variations", "create_inpainting"):
        options = dict(
            model=model,
            prompt=prompt,
            negative_prompt=None,
            n=1,
            size="8*8",
            response_format="url",
            kwargs=kwargs,
        )
        if endpoint == "create_variations":
            options["image"] = [_upload_image()]
        else:
            options.update(image=_upload_image(), mask_image=_upload_image())

    request = SimpleNamespace(json=AsyncMock(return_value=body))
    with pytest.raises(HTTPException) as error:
        await getattr(RESTfulAPI, endpoint)(api, request, **options)
    assert error.value.status_code == 400
    assert error.value.detail == message
    assert generate.await_args.kwargs["use_lightning"] is True


def _run_image_edits_with_extra_options(
    monkeypatch, with_mask, extra_options, upload=None
):
    model_ref = SimpleNamespace(
        uid=b"custom-model-uid-rep0",
        image_to_image=AsyncMock(return_value=b'{"data": []}'),
        inpainting=AsyncMock(return_value=b'{"data": []}'),
    )
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_name": "Qwen-Image-Edit-2511"})
    )
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _report_error_event=AsyncMock(),
        _set_trace_model=Mock(),
        _set_trace_model_type=Mock(),
        _check_model_access=Mock(),
        _add_running_task=Mock(),
    )
    monkeypatch.setattr(
        "xinference.api.restful_api.require_model",
        AsyncMock(return_value=model_ref),
    )
    response = asyncio.run(
        RESTfulAPI.create_image_edits(
            api,
            request=Mock(),
            prompt="Edit",
            images=[upload or _upload_image()],
            mask=_upload_image() if with_mask else None,
            model="custom-model-uid",
            n=1,
            size="original",
            response_format="b64_json",
            stream=False,
            use_lightning=None,
            kwargs=extra_options,
        )
    )

    assert response.status_code == 200
    called = model_ref.inpainting if with_mask else model_ref.image_to_image
    return called.call_args.kwargs


@pytest.fixture(params=[False, True], ids=["pillow", "pillow-before-10.1"])
def pillow_version(monkeypatch, request):
    if request.param:
        monkeypatch.delattr(Image.Image, "has_transparency_data", raising=False)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_image_edits_detect_palette_alpha_without_metadata(pillow_version, mode):
    image = Image.new("P", (1, 1))
    image.putpalette([0] * len(mode), rawmode=mode)
    assert "transparency" not in image.info
    assert _has_transparency(image) == (mode == "RGBA")


@pytest.mark.parametrize(
    "mode, fmt", [("RGBA", "PNG"), ("P", "PNG"), ("RGBA", "GIF"), ("LA", "PNG")]
)
def test_image_edits_put_transparent_images_on_white(
    monkeypatch, pillow_version, mode, fmt
):
    logo = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    logo.paste((90, 90, 90, 255), (4, 0, 8, 8))
    logo = logo.quantize() if mode == "P" else logo.convert(mode)
    buffer = io.BytesIO()
    logo.save(buffer, format=fmt)
    buffer.seek(0)
    upload = UploadFile(buffer, filename="logo")

    image = _run_image_edits_with_extra_options(monkeypatch, False, None, upload)[
        "image"
    ]

    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert image.getpixel((7, 0)) == (90, 90, 90)


def test_image_edits_accept_opaque_jpeg(monkeypatch, pillow_version):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (90, 90, 90)).save(buffer, format="JPEG")
    buffer.seek(0)
    upload = UploadFile(buffer, filename="photo.jpg")

    image = _run_image_edits_with_extra_options(monkeypatch, False, None, upload)[
        "image"
    ]

    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (90, 90, 90)


@pytest.mark.parametrize(
    "with_mask, extra_options",
    [
        (False, '{"image": null}'),
        (True, '{"mask_image": null}'),
    ],
)
def test_image_edits_uploaded_files_take_precedence_over_extra_options(
    monkeypatch, with_mask, extra_options
):
    call_kwargs = _run_image_edits_with_extra_options(
        monkeypatch, with_mask, extra_options
    )

    assert call_kwargs["image"].size == (8, 8)
    if with_mask:
        assert call_kwargs["mask_image"].size == (8, 8)


@pytest.mark.parametrize("with_mask", [False, True])
def test_image_edits_form_n_sets_the_image_count(monkeypatch, with_mask):
    # The Diffusers adapters pass n as num_images_per_prompt, so the same key
    # in the extra options would be a duplicate keyword argument.
    call_kwargs = _run_image_edits_with_extra_options(
        monkeypatch, with_mask, '{"num_images_per_prompt": 1}'
    )

    assert call_kwargs["n"] == 1
    assert "num_images_per_prompt" not in call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("with_mask", "expected_model", "expected_method"),
    [
        (True, "inpaint-capable", "inpainting"),
        (False, "edit-capable", "image_to_image"),
    ],
)
async def test_image_edits_auto_selects_model_for_required_ability(
    monkeypatch, with_mask, expected_model, expected_method
):
    models = {
        "edit-capable": {"model_type": "image", "model_ability": ["image2image"]},
        "inpaint-capable": {
            "model_type": "image",
            "model_ability": ["inpainting"],
        },
        "unspecified": {"model_type": "image", "model_ability": None},
    }
    supervisor = SimpleNamespace(
        list_models=AsyncMock(return_value=models),
        describe_model=AsyncMock(return_value={"model_name": "test-image-model"}),
    )
    model_ref = SimpleNamespace(
        uid=b"test-image-rep0",
        image_to_image=AsyncMock(return_value=b'{"data": []}'),
        inpainting=AsyncMock(return_value=b'{"data": []}'),
    )
    require_model = AsyncMock(return_value=model_ref)
    monkeypatch.setattr("xinference.api.restful_api.require_model", require_model)
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _report_error_event=AsyncMock(),
        _set_trace_model=Mock(),
        _set_trace_model_type=Mock(),
        _check_model_access=Mock(),
        _add_running_task=Mock(),
    )

    response = await RESTfulAPI.create_image_edits(
        api,
        request=Mock(),
        prompt="Edit",
        images=[_upload_image()],
        mask=_upload_image() if with_mask else None,
        model=None,
        n=1,
        size="original",
        response_format="b64_json",
        stream=False,
        use_lightning=None,
        kwargs=None,
    )

    assert response.status_code == 200
    assert require_model.await_args.args[1] == expected_model
    getattr(model_ref, expected_method).assert_awaited_once()
    other_method = "image_to_image" if with_mask else "inpainting"
    getattr(model_ref, other_method).assert_not_awaited()


@pytest.mark.asyncio
async def test_image_edits_without_compatible_auto_selected_model_returns_400(
    monkeypatch,
):
    supervisor = SimpleNamespace(
        list_models=AsyncMock(
            return_value={
                "edit-only": {
                    "model_type": "image",
                    "model_ability": ["image2image"],
                }
            }
        ),
        describe_model=AsyncMock(return_value={"model_name": "edit-only"}),
    )
    model_ref = SimpleNamespace(
        uid=b"edit-only-rep0",
        image_to_image=AsyncMock(return_value=b'{"data": []}'),
        inpainting=AsyncMock(return_value=b'{"data": []}'),
    )
    require_model = AsyncMock(return_value=model_ref)
    monkeypatch.setattr("xinference.api.restful_api.require_model", require_model)
    api = SimpleNamespace(
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _report_error_event=AsyncMock(),
        _get_model_last_error=AsyncMock(side_effect=lambda uid, error: error),
        handle_request_limit_error=Mock(),
        _set_trace_model=Mock(),
        _set_trace_model_type=Mock(),
        _check_model_access=Mock(),
        _add_running_task=Mock(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await RESTfulAPI.create_image_edits(
            api,
            request=Mock(),
            prompt="Edit",
            images=[_upload_image()],
            mask=_upload_image(),
            model=None,
            n=1,
            size="original",
            response_format="b64_json",
            stream=False,
            use_lightning=None,
            kwargs=None,
        )

    assert exc_info.value.status_code == 400
    require_model.assert_not_awaited()
