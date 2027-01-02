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

"""Regression tests for the /v1/images/ocr response contract.

ModelActor.ocr always serializes the model's return value to JSON bytes
(_call_wrapper_json), and both REST clients unconditionally parse the body
with response.json(). The endpoint must therefore declare application/json:
with text/plain, aiohttp's content-type check makes the async client raise
ContentTypeError on perfectly normal OCR text.

The HTTP tests use a stub that runs the real OCR adapter and serializes
its output exactly like ModelActor does. The adapters use mocked
DeepDoc detection or a tiny Transformers causal LM with a mocked processor.
The requests go through the actual HTTP endpoint on a uvicorn server.
"""

import asyncio
import io
import json
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import uvicorn
from fastapi import APIRouter, FastAPI, Request, UploadFile

from ...core.utils import json_dumps
from ..restful_api import RESTfulAPI

MODEL_UID = "deepdoc_contract_test"


def _make_deepdoc_model():
    from ...model.image.ocr.deepdoc import DeepDocModel

    model = DeepDocModel(
        model_uid=MODEL_UID,
        model_path="/tmp/unused",
        model_spec=MagicMock(model_ability=["ocr"]),
    )
    # one detected line as (box, (text, score)) — bypasses the real onnx models
    model._ocr = MagicMock(
        return_value=[([[0, 0], [1, 0], [1, 1], [0, 1]], ("hello world", 0.99))]
    )
    layout = MagicMock()
    layout.forward.return_value = [[{"type": "text"}]]
    model._layout_recognizer = layout
    return model


def _make_lightonocr3_model():
    import torch

    transformers = pytest.importorskip("transformers")

    from ...model.image.ocr.lighton_ocr3 import LightOnOCR3Model

    model = LightOnOCR3Model(model_uid=MODEL_UID)
    model._model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=8,
            n_positions=8,
            n_embd=8,
            n_layer=1,
            n_head=1,
            bos_token_id=1,
            pad_token_id=0,
            eos_token_id=None,
        )
    ).eval()
    model._processor = MagicMock()
    model._processor.apply_chat_template.return_value = transformers.BatchFeature(
        {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}
    )
    model._processor.decode.side_effect = lambda tokens, **_: f"{tokens.numel()} tokens"
    return model


def _make_nondeterministic_sglang_ocr_model():
    from ...model.image.ocr.sglang import SGLangLightOnOCR3Model

    model = SGLangLightOnOCR3Model(MODEL_UID)
    model._processor = SimpleNamespace(apply_chat_template=lambda *a, **kw: "prompt")
    model._model = SimpleNamespace(
        server_args=SimpleNamespace(enable_deterministic_inference=False),
        tokenizer_manager=SimpleNamespace(
            preferred_sampling_params={},
            sampling_params_class=lambda **kw: SimpleNamespace(
                top_k=2, max_new_tokens=kw["max_new_tokens"]
            ),
        ),
        generate=lambda **kw: {"text": "OCR"},
    )
    return model


class _FakeModelRef:
    """Mimics ModelActor.ocr: runs the real adapter, then serializes the
    result to JSON bytes exactly like _call_wrapper_json does."""

    uid = MODEL_UID

    def __init__(self, model):
        self._model = model

    async def ocr(self, image, *, _ocr_call_id=None, **kwargs):
        return json_dumps(self._model.ocr(image, **kwargs))


def _ocr_api(model_ref):
    # Skip RESTfulAPI.__init__: no supervisor, auth or on-disk stores are
    # needed to exercise create_ocr (same pattern as test_auth_advanced_toggle).
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._advanced_auth_service = None
    api._auth_service = None
    api._uid_to_model_name = {}
    api._running_tasks = weakref.WeakValueDictionary()
    api._request_handles = {}
    api._execution_handles = {}

    supervisor = MagicMock()
    supervisor.get_model = AsyncMock(return_value=model_ref)

    async def _get_supervisor_ref():
        return supervisor

    api._get_supervisor_ref = _get_supervisor_ref
    api._report_error_event = AsyncMock()
    return api


@pytest.fixture
def endpoint(request):
    model_factory = getattr(request, "param", _make_deepdoc_model)
    api = _ocr_api(_FakeModelRef(model_factory()))
    app = FastAPI()
    router = APIRouter()
    router.add_api_route("/v1/images/ocr", api.create_ocr, methods=["POST"])
    app.include_router(router)

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        assert time.time() < deadline, "test server failed to start"
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def _png_bytes() -> bytes:
    from PIL import Image

    bio = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(bio, format="PNG")
    return bio.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_pdf", [False, True], ids=["image", "multipage"])
async def test_ocria_disconnect_holds_slot_until_native_stop(is_pdf):
    from ...core.model import ModelActor
    from ...model.image.ocr.ocria import LlamaCppOCRiaModel

    if is_pdf:
        pytest.importorskip("pypdfium2")
        from .test_ocr_pdf import make_pdf

        data = make_pdf(page_count=2)
    else:
        data = _png_bytes()

    loop = asyncio.get_running_loop()
    started, draining = asyncio.Event(), asyncio.Event()
    idle = threading.Event()
    scheduler = []
    calls = []

    def generate(request, callback=None):
        calls.append(request)
        if len(calls) == 1:
            loop.call_soon_threadsafe(started.set)
            while not idle.wait(0.01):
                if callback and callback({"choices": []}):
                    return
        if callback is None:
            return {"choices": [{"message": {"content": "ok"}}]}
        callback({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})

    def metrics():
        busy = int(not idle.is_set())
        scheduler.append(busy)
        loop.call_soon_threadsafe(draining.set)
        return f"llamacpp:requests_deferred 0\nllamacpp:requests_processing {busy}\n"

    spec = SimpleNamespace(to_description=lambda: {"model_type": "image"})
    model = LlamaCppOCRiaModel("ocria", model_spec=spec)
    model._model = SimpleNamespace(
        handle_chat_completions=generate, handle_metrics=metrics
    )
    actor = ModelActor("supervisor", "worker", model, "ocria-rep0", request_limits=1)
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor.abort_request = AsyncMock(wraps=actor.abort_request)
    api = _ocr_api(actor)

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    async def submit(content, listener):
        request = Request(
            {"type": "http", "headers": [], "client": ("test", 1)}, listener
        )
        with io.BytesIO(content) as file:
            kwargs = None if is_pdf else json.dumps({"request_id": "doc"})
            return await api.create_ocr(request, "ocria", UploadFile(file=file), kwargs)

    task = asyncio.create_task(submit(data, receive))
    try:
        await asyncio.wait_for(draining.wait(), 5)
        assert actor._serve_count == 1
        assert actor._lock.locked()
        assert not task.done()
    finally:
        idle.set()
        response = await asyncio.wait_for(task, 5)
    assert response.status_code == 499
    actor.abort_request.assert_awaited_once()
    assert actor.abort_request.await_args.args[0].startswith("ocr-")
    assert scheduler[0] == 1 and scheduler[-1] == 0
    assert actor._serve_count == 0
    assert len(calls) == 1  # A disconnect on page one must not submit page two.

    response = await asyncio.wait_for(submit(_png_bytes(), asyncio.Queue().get), 5)
    assert response.status_code == 200
    assert json.loads(response.body) == "ok"
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disconnect_at, expected_pages", [("page_completion", [1]), ("next_render", [1, 2])]
)
async def test_ocr_pdf_disconnect_between_pages(
    monkeypatch, disconnect_at, expected_pages
):
    from PIL import Image

    from ..handlers import ocr as ocr_handler

    loop = asyncio.get_running_loop()
    messages = asyncio.Queue()
    disconnect = {"type": "http.disconnect"}
    rendered = []

    def rasterize_pdf(*args, **kwargs):
        for page in (1, 2):
            rendered.append(page)
            if page == 2 and disconnect_at == "next_render":
                loop.call_soon_threadsafe(messages.put_nowait, disconnect)
            yield page, Image.new("RGB", (16, 16))

    async def ocr(**kwargs):
        if disconnect_at == "page_completion" and rendered == [1]:
            # Wake the listener and finish page one in the same loop turn.
            messages.put_nowait(disconnect)
        return json_dumps("ok")

    monkeypatch.setattr(ocr_handler, "rasterize_pdf", rasterize_pdf)
    model = SimpleNamespace(ocr=AsyncMock(side_effect=ocr), abort_request=AsyncMock())
    receive = AsyncMock(side_effect=messages.get)
    request = Request({"type": "http", "headers": [], "client": ("test", 1)}, receive)
    with io.BytesIO(b"%PDF") as file:
        response = await _ocr_api(model).create_ocr(
            request, MODEL_UID, UploadFile(file=file), None
        )

    model.ocr.assert_awaited_once()
    assert rendered == expected_pages
    receive.assert_awaited_once()
    assert response.status_code == 499
    model.abort_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_ocr_abort_only_cancels_the_owned_call():
    from PIL import Image

    from ...core.exceptions import RequestIdConflictError
    from ...core.model import ModelActor

    started = asyncio.Event()
    stopped = threading.Event()
    loop = asyncio.get_running_loop()

    def recognize(image, **kwargs):
        assert kwargs == {"request_id": "doc"}
        loop.call_soon_threadsafe(started.set)
        assert stopped.wait(5)
        return "done"

    adapter = SimpleNamespace(
        ocr=recognize,
        model_family=SimpleNamespace(to_description=lambda: {"model_type": "image"}),
    )
    actor = ModelActor("supervisor", "worker", adapter, "ocr-rep0")
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()

    with Image.new("RGB", (10, 10)) as image:
        first = asyncio.create_task(
            actor.ocr(image, request_id="doc", _ocr_call_id="first")
        )
        try:
            await asyncio.wait_for(started.wait(), 5)
            # A client can disconnect before its image arrives at the actor.
            await actor.abort_request("second")
            with pytest.raises(RequestIdConflictError, match="aborted"):
                await actor.ocr(image, request_id="doc", _ocr_call_id="second")
            assert not first.done()
            await actor.abort_request("first")
            await asyncio.sleep(0)
            assert actor._serve_count == 1
        finally:
            stopped.set()
            await asyncio.gather(first, return_exceptions=True)
        assert first.cancelled()
        assert actor._serve_count == 0


def test_response_body_is_json(endpoint):
    import requests

    files = [
        ("model", (None, MODEL_UID)),
        ("kwargs", (None, "{}")),
        ("image", ("image", _png_bytes(), "application/octet-stream")),
    ]
    response = requests.post(f"{endpoint}/v1/images/ocr", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    # plain OCR text arrives as a JSON-encoded string, not raw text
    assert response.json() == "hello world"


@pytest.mark.parametrize("endpoint", [_make_lightonocr3_model], indirect=True)
@pytest.mark.parametrize("is_pdf", [False, True], ids=["image", "pdf"])
@pytest.mark.parametrize("do_sample", [False, True], ids=["greedy", "sampling"])
def test_lightonocr3_seeded_ocr(endpoint, is_pdf, do_sample):
    import requests

    if is_pdf:
        pytest.importorskip("pypdfium2")
        from .test_ocr_pdf import make_pdf

        upload = ("pages.pdf", make_pdf(page_count=2), "application/pdf")
    else:
        upload = ("page.png", _png_bytes(), "image/png")
    options = {
        "seed": 123,
        "do_sample": do_sample,
        "temperature": 0.7,
        "max_tokens": 2,
    }
    response = requests.post(
        f"{endpoint}/v1/images/ocr",
        data={"model": MODEL_UID, "kwargs": json.dumps(options)},
        files={"image": upload},
        timeout=30,
    )
    if do_sample:
        assert response.status_code == 400, response.text
        assert response.json() == {
            "detail": "Seeded sampling is not supported by the Transformers engine for LightOnOCR-3."
        }
    else:
        assert response.status_code == 200, response.text
        assert response.json() == ("2 tokens\n\n2 tokens" if is_pdf else "2 tokens")


@pytest.mark.parametrize(
    "endpoint", [_make_nondeterministic_sglang_ocr_model], indirect=True
)
def test_lightonocr3_sglang_rejects_seeded_sampling_without_determinism(endpoint):
    import requests

    response = requests.post(
        f"{endpoint}/v1/images/ocr",
        data={
            "model": MODEL_UID,
            "kwargs": json.dumps(
                {"do_sample": True, "temperature": 0.7, "seed": 123, "max_tokens": 2}
            ),
        },
        files={"image": ("page.png", _png_bytes(), "image/png")},
        timeout=30,
    )
    assert response.status_code == 400, response.text
    assert "enable_deterministic_inference=True" in response.json()["detail"]


def test_sync_client_plain_text(endpoint):
    from ...client.restful.restful_client import RESTfulImageModelHandle

    handle = RESTfulImageModelHandle(MODEL_UID, endpoint, auth_headers={})
    try:
        assert handle.ocr(image=_png_bytes()) == "hello world"
    finally:
        handle.close()


def test_sync_client_structured_results(endpoint):
    from ...client.restful.restful_client import RESTfulImageModelHandle

    handle = RESTfulImageModelHandle(MODEL_UID, endpoint, auth_headers={})
    try:
        payload = handle.ocr(image=_png_bytes(), return_dict=True)
        assert payload["task"] == "ocr"
        assert payload["lines"][0]["text"] == "hello world"
        assert payload["lines"][0]["score"] == pytest.approx(0.99)

        payload = handle.ocr(image=_png_bytes(), task="layout")
        assert payload == {"task": "layout", "layouts": [{"type": "text"}]}
    finally:
        handle.close()


def test_async_client_plain_text(endpoint):
    """aiohttp's response.json() rejects non-JSON content types, so this
    fails with ContentTypeError if the endpoint declares text/plain."""
    from ...client.restful.async_restful_client import AsyncRESTfulImageModelHandle

    async def run():
        handle = AsyncRESTfulImageModelHandle(MODEL_UID, endpoint, auth_headers={})
        try:
            return await handle.ocr(image=_png_bytes())
        finally:
            await handle.close()

    assert asyncio.run(run()) == "hello world"


def test_async_client_structured_results(endpoint):
    from ...client.restful.async_restful_client import AsyncRESTfulImageModelHandle

    async def run():
        handle = AsyncRESTfulImageModelHandle(MODEL_UID, endpoint, auth_headers={})
        try:
            return await handle.ocr(image=_png_bytes(), task="layout")
        finally:
            await handle.close()

    assert asyncio.run(run()) == {"task": "layout", "layouts": [{"type": "text"}]}


def _pdf_bytes() -> bytes:
    from PIL import Image

    bio = io.BytesIO()
    Image.new("RGB", (200, 280), "white").save(bio, format="PDF")
    return bio.getvalue()


def _make_deepdoc_model_with_failing_parser():
    model = _make_deepdoc_model()

    class _Parser:
        def parse_into_bboxes(self, fnm, zoomin=3):
            # what deepdoc-lib 0.2.2 raised for a document whose only
            # content sat inside tables
            raise ValueError("attempt to get argmin of an empty sequence")

    model._pdf_parser = _Parser()
    return model


@pytest.mark.parametrize(
    "endpoint", [_make_deepdoc_model_with_failing_parser], indirect=True
)
def test_parse_failure_inside_deepdoc_is_a_server_error(endpoint):
    import requests

    def post(kwargs):
        files = [
            ("model", (None, MODEL_UID)),
            ("kwargs", (None, json.dumps(kwargs))),
            ("image", ("doc.pdf", _pdf_bytes(), "application/pdf")),
        ]
        return requests.post(f"{endpoint}/v1/images/ocr", files=files)

    response = post({"task": "parse"})
    assert response.status_code == 500, response.text
    assert "DeepDoc failed to parse" in response.json()["detail"]

    # A bad argument is still the caller's mistake.
    response = post({"task": "parse", "image_scope": "bogus"})
    assert response.status_code == 400, response.text
    assert "image_scope" in response.json()["detail"]
