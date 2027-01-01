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

"""Exercise non-LLM request validation without loading model weights."""

# CI: linux

import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
import xoscar as xo
from fastapi import FastAPI, Request
from PIL import Image, features

from ...core.exceptions import InvalidModelRequestError, RequestQueueFullError
from ...core.model import ModelActor
from ...model.audio.ace_step import AceStepModel
from ...model.audio.core import AudioModelFamilyV2
from ...model.audio.fireredasr2 import FireRedASR2Model
from ...model.audio.funasr import FunASRModel
from ...model.audio.melotts import MeloTTSModel
from ...model.audio.mlx_audio import MLXAudioSTTModel
from ...model.audio.moss_transcribe_diarize import MossTranscribeDiarizeModel
from ...model.audio.moss_transcribe_diarize_vllm import VLLMMossTranscribeDiarizeModel
from ...model.audio.qwen3_asr import Qwen3ASRModel
from ...model.audio.vllm import VLLMQwen3ASRAudioModel, VLLMQwen3ASRModel
from ...model.audio.vllm_omni import VLLMOmniTTSModel
from ...model.audio.whisper import WhisperModel
from ...model.batch import BatchMixin
from ...model.embedding.core import _EMBEDDING_TRUNCATE_CHAR_PER_TOKEN, EmbeddingModel
from ...model.embedding.sentence_transformers.tests.test_wemm_omni import (
    fake_pyav as fake_pyav,
)
from ...model.image import load_model_family_from_json
from ...model.image.engine import Flux3ImageModel, MiniMaxH3DiffusersImageModel
from ...model.image.sglang.core import SGLangDiffusionModel
from ...model.image.tests.test_sglang_engine import (
    fake_sglang_sampling_params as fake_sglang_sampling_params,
)
from ...model.image.tests.test_vllm_image_engine import (
    fake_vllm_omni_sampling_params as fake_vllm_omni_sampling_params,
)
from ...model.image.vllm.core import VLLMDiffusionModel
from ...model.video.diffusers import DiffusersVideoModel
from ...model.video.tests.test_ltx2 import (
    DISTILLED_SIGMAS,
    _install_ltx_request_test_modules,
    _model,
)
from ...types import Embedding, EmbeddingData, EmbeddingUsage, Video, VideoList
from ..restful_api import RESTfulAPI
from ..routers.audio import register_routes as register_audio_routes
from .deep_json import too_deeply_nested
from .test_model_request_logging import _app as _logging_app

JSON_ENDPOINTS = [
    (
        "/v1/embeddings",
        "create_embedding",
        {"model": "test", "input": "hello"},
        "input",
    ),
    (
        "/v1/convert_ids_to_tokens",
        "convert_ids_to_tokens",
        {"model": "test", "input": [1]},
        "input",
    ),
    (
        "/v1/rerank",
        "rerank",
        {"model": "test", "query": "hello", "documents": ["hello"]},
        "documents",
    ),
    (
        "/v1/images/generations",
        "create_images",
        {"model": "test", "prompt": "hello"},
        "prompt",
    ),
    (
        "/v1/video/generations",
        "create_videos",
        {"model": "test", "prompt": "hello"},
        "prompt",
    ),
    ("/v1/audio/speech", "create_speech", {"model": "test", "input": "hello"}, "input"),
]
# Embeddings accept extra options as top-level fields, without a serialized
# kwargs parameter. Keep that existing forwarding contract separate.
JSON_KWARGS_ENDPOINTS = JSON_ENDPOINTS[2:]
FORM_ENDPOINTS = [
    ("/v1/audio/transcriptions", "create_transcriptions", ("file",)),
    ("/v1/audio/translations", "create_translations", ("file",)),
    ("/v1/audio/speech", "create_speech", ("prompt_speech",)),
    ("/v1/images/variations", "create_variations", ("image",)),
    ("/v1/images/inpainting", "create_inpainting", ("image", "mask_image")),
    ("/v1/images/ocr", "create_ocr", ("image",)),
    ("/v1/images/docanalyze", "create_doc_analyze", ("file",)),
    ("/v1/video/generations/image", "create_videos_from_images", ("image",)),
    (
        "/v1/video/generations/flf",
        "create_videos_from_first_last_frame",
        ("first_frame", "last_frame"),
    ),
]
INVALID_KWARGS = ["{", "", "[]", "null", "1", '"text"', "true"]
MODEL_METHODS = [
    "create_embedding",
    "convert_ids_to_tokens",
    "rerank",
    "text_to_image",
    "text_to_video",
    "speech",
    "transcriptions",
    "translations",
    "image_to_image",
    "inpainting",
    "ocr",
    "docanalyze",
    "image_to_video",
    "flf_to_video",
]


@pytest.fixture
def api_client(monkeypatch):
    model = SimpleNamespace(uid=b"test-rep0")
    for method in MODEL_METHODS:
        setattr(model, method, AsyncMock(return_value=b'{"data": []}'))
    require_model = AsyncMock(return_value=model)
    monkeypatch.setattr("xinference.api.restful_api.require_model", require_model)
    api = object.__new__(RESTfulAPI)
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._get_supervisor_ref = AsyncMock()
    api._get_supervisor_ref.return_value.describe_model.return_value = {}
    api._report_error_event = AsyncMock()
    api._add_running_task = Mock()
    app = FastAPI()
    api._router = app.router
    api._auth_service = api._advanced_auth_service = None
    register_audio_routes(api)
    for path, handler in {
        (path, handler) for path, handler, *_ in JSON_ENDPOINTS + FORM_ENDPOINTS
    }:
        if not path.startswith("/v1/audio/"):
            app.add_api_route(path, getattr(api, handler), methods=["POST"])
    app.add_api_route("/v1/images/edits", api.create_image_edits, methods=["POST"])
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    )
    return SimpleNamespace(
        client=client, model=model, api=api, require_model=require_model
    )


def _assert_client_error(response, api_client):
    assert response.status_code == 400, response.text
    assert isinstance(response.json()["detail"], str)
    api_client.api._report_error_event.assert_not_awaited()
    for method in MODEL_METHODS:
        getattr(api_client.model, method).assert_not_awaited()


def _uploads(names):
    image = io.BytesIO()
    Image.new("RGB", (1, 1)).save(image, format="PNG")
    return [(name, ("test.png", image.getvalue(), "image/png")) for name in names]


@pytest.mark.asyncio
async def test_unreadable_pdf_on_ocr_returns_400(api_client):
    pytest.importorskip("pypdfium2")
    # a truncated or corrupt upload keeps the PDF magic bytes, so it takes
    # the per-page path and reaches PDFium before any model call
    async with api_client.client:
        response = await api_client.client.post(
            "/v1/images/ocr",
            data={"model": "test"},
            files={"image": ("scan.pdf", b"%PDF-1.4 truncated", "application/pdf")},
        )
    _assert_client_error(response, api_client)
    assert response.json()["detail"].startswith("Could not read the uploaded PDF")


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [MemoryError, RuntimeError])
async def test_unexpected_pdf_open_failure_on_ocr_remains_500(
    api_client, monkeypatch, error_type
):
    pytest.importorskip("pypdfium2")
    from .test_ocr_pdf import make_pdf

    def fail(*args, **kwargs):
        raise error_type("internal failure")

    monkeypatch.setattr("pypdfium2.PdfDocument", fail)
    async with api_client.client:
        response = await api_client.client.post(
            "/v1/images/ocr",
            data={"model": "test"},
            files={"image": ("scan.pdf", make_pdf(), "application/pdf")},
        )
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": "internal failure"}
    api_client.api._report_error_event.assert_awaited_once_with(
        "test", "internal failure"
    )
    api_client.model.ocr.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, detail",
    [
        ({"task": "nope"}, "Unsupported task for DeepDoc: nope"),
        ({"task": "table", "threshold": "high"}, "Invalid threshold: 'high'"),
    ],
)
async def test_deepdoc_image_request_validation(api_client, options, detail):
    from ...model.image.ocr.deepdoc import DeepDocModel

    model = DeepDocModel.__new__(DeepDocModel)
    model._ocr = object()
    model._layout_recognizer = None
    model._table_recognizer = Mock()
    model._pdf_parser = None
    api_client.model.ocr.side_effect = model.ocr

    async with api_client.client:
        response = await api_client.client.post(
            "/v1/images/ocr",
            data={"model": "test", "kwargs": json.dumps(options)},
            files=_uploads(("image",)),
        )

    assert response.status_code == 400, response.text
    assert detail in response.json()["detail"]
    model._table_recognizer.assert_not_called()


@pytest.mark.asyncio
async def test_lightonocr3_multipart_prompt_validation(api_client):
    import torch
    from transformers import BatchFeature

    from ...model.image import load_model_family_from_json
    from ...model.image.ocr.lighton_ocr3 import LightOnOCR3Model

    name = "LightOnOCR-3-0.8B"
    families = {}
    load_model_family_from_json(f"models/{name}.json", families)
    model = LightOnOCR3Model("test", "unused", model_spec=families[name][0])
    processor = model._processor = Mock()
    backend = model._model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    processor.apply_chat_template.return_value = BatchFeature(
        {"input_ids": torch.tensor([[1]])}
    )
    processor.decode.return_value = "OCR text"
    backend.generate.return_value = torch.tensor([[1, 2]])
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.ocr.side_effect = actor.ocr
    report_error = api_client.api._report_error_event

    async def post(options):
        return await api_client.client.post(
            "/v1/images/ocr",
            data={"model": "test", "kwargs": json.dumps(options)},
            files=_uploads(("image",)),
        )

    async with api_client.client:
        for options, expected in (
            ({}, []),
            ({"prompt": None}, []),
            ({"prompt": ""}, []),
            ({"prompt": "  "}, []),
            ({"prompt": " Read the total. "}, ["Read the total."]),
            ({"prompt": " <image> <|grounding|> "}, ["grounding"]),
        ):
            valid = await post(options)
            assert valid.status_code == 200, valid.text
            assert valid.json() == "OCR text"
            [message] = processor.apply_chat_template.call_args.args[0]
            image, *text = message["content"]
            assert image["type"] == "image"
            assert text == [{"type": "text", "text": value} for value in expected]

        backend.generate.reset_mock()
        backend.generate.side_effect = ValueError("OCR backend failed")
        backend_error = await post({"prompt": "Read the total."})
        assert backend_error.status_code == 500, backend_error.text
        assert backend_error.json() == {"detail": "OCR backend failed"}
        backend.generate.assert_called_once()
        report_error.assert_awaited_once_with("test", "OCR backend failed")
        report_error.reset_mock()

        processor.apply_chat_template.reset_mock()
        backend.generate.reset_mock(side_effect=True)
        for prompt in (False, 5, 0, [], {}, 1.5):
            invalid = await post({"prompt": prompt})
            assert invalid.status_code == 400, invalid.text
            assert invalid.json() == {"detail": "`prompt` must be a string or null"}
            report_error.assert_not_awaited()
        processor.apply_chat_template.assert_not_called()
        backend.generate.assert_not_called()


@pytest.fixture
def nemotron_rerank_predict(api_client):
    import torch

    from ...model.rerank import _install
    from ...model.rerank.nemotron import NEMOTRON_RERANK_MODEL_NAME
    from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS
    from ...model.rerank.sentence_transformers.core import (
        SentenceTransformerRerankModel,
    )

    _install()
    family = BUILTIN_RERANK_MODELS[NEMOTRON_RERANK_MODEL_NAME][0]
    model = SentenceTransformerRerankModel(
        "test", "unused", family, "none", device="cpu"
    )
    model.batch_size = 4
    model.batch_interval = 0
    model._model = Mock()
    model._model.predict.return_value = torch.tensor([-1.0, -2.0])
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank
    return model._model.predict


NEMOTRON_RERANK_IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4"
    "AAAADklEQVR4nGNsYGBiYAAAApIAhPd8o1gAAAAASUVORK5CYII="
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,document,detail",
    [
        pytest.param(
            "q",
            {"video": "video.mp4"},
            "Nemotron reranker supports only text and image documents",
            id="video-document",
        ),
        pytest.param(
            {"image": NEMOTRON_RERANK_IMAGE},
            "document",
            "Nemotron reranker requires text queries",
            id="image-query",
        ),
        pytest.param(
            "q",
            {"content": []},
            "Nemotron reranker content must be a non-empty list",
            id="empty-content",
        ),
        pytest.param(
            "q",
            {"content": "text"},
            "Nemotron reranker content must be a non-empty list",
            id="non-list-content",
        ),
        pytest.param(
            "q",
            {"content": [0]},
            "Nemotron reranker content items must be dictionaries",
            id="non-dict-content-item",
        ),
        pytest.param(
            "q",
            {"text": 1},
            "Nemotron reranker text must be a string",
            id="non-string-text",
        ),
        pytest.param(
            "q",
            {"content": [{"type": "image", "image": NEMOTRON_RERANK_IMAGE}] * 2},
            "Nemotron reranker supports at most one image per document",
            id="multiple-image-blocks",
        ),
        pytest.param(
            "q",
            {"image": NEMOTRON_RERANK_IMAGE, "image_url": NEMOTRON_RERANK_IMAGE},
            "Nemotron reranker supports at most one image per document",
            id="both-image-aliases",
        ),
        pytest.param(
            "q",
            {"image": "local.png"},
            "Nemotron reranker image must be an image URL or data URL",
            id="local-image",
        ),
        pytest.param(
            "q",
            {"image_url": {}},
            "Nemotron reranker image must be an image URL or data URL",
            id="missing-image-url",
        ),
        pytest.param(
            "q",
            {"image": "data:image/png;base64,!"},
            "Cannot load Nemotron reranker image: Invalid base64 data URI",
            id="invalid-base64",
        ),
        pytest.param(
            "q",
            {"image": "data:image/png;base64,YQ=="},
            "Cannot load Nemotron reranker image: cannot identify image file",
            id="invalid-image-bytes",
        ),
        pytest.param(
            "q",
            {"image": "http://127.0.0.1/image.png"},
            "Cannot load Nemotron reranker image: URL must resolve only to public addresses",
            id="private-image-url",
        ),
    ],
)
async def test_nemotron_rerank_rejects_invalid_input(
    api_client, nemotron_rerank_predict, monkeypatch, query, document, detail
):
    monkeypatch.setenv("XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS", "true")
    async with api_client.client as client:
        invalid = await client.post(
            "/v1/rerank",
            json={"model": "test", "query": query, "documents": [document]},
        )
    nemotron_rerank_predict.assert_not_called()
    assert invalid.status_code == 400, invalid.text
    assert invalid.json()["detail"].startswith(detail)
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_nemotron_rerank_rejects_input_over_the_token_limit(api_client):
    import torch

    from ...model.rerank import _install
    from ...model.rerank.nemotron import NEMOTRON_RERANK_MODEL_NAME
    from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS
    from ...model.rerank.transformers.core import NemotronTransformersRerankModel

    _install()
    family = BUILTIN_RERANK_MODELS[NEMOTRON_RERANK_MODEL_NAME][0]
    model = NemotronTransformersRerankModel(
        "test", "unused", family, "none", device="cpu"
    )
    model._processor = SimpleNamespace(
        apply_chat_template=Mock(
            return_value={"input_ids": torch.ones((1, 32769), dtype=torch.int64)}
        )
    )
    model._model = Mock()
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank
    async with api_client.client as client:
        response = await client.post(
            "/v1/rerank",
            json={"model": "test", "query": "q", "documents": ["long document"]},
        )
    assert response.status_code == 400, response.text
    assert "exceeds 32768" in response.json()["detail"]
    model._model.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_nemotron_vllm_rerank_rejects_renderer_length_error(
    api_client, monkeypatch
):
    from ...model.rerank import _install
    from ...model.rerank.nemotron import NEMOTRON_RERANK_MODEL_NAME
    from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS
    from ...model.rerank.tests.test_nemotron_rerank import (
        install_fake_vllm,
        renderer_rejecting_long_text,
    )
    from ...model.rerank.vllm.core import VLLMRerankModel

    install_fake_vllm(monkeypatch)
    _install()
    family = BUILTIN_RERANK_MODELS[NEMOTRON_RERANK_MODEL_NAME][0]
    model = VLLMRerankModel("test", "unused", family, "none", device="cpu")
    model._model = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=3),
        renderer=SimpleNamespace(
            render_cmpl=Mock(side_effect=renderer_rejecting_long_text(3, "input_text"))
        ),
        encode=Mock(
            return_value=[
                SimpleNamespace(
                    outputs=SimpleNamespace(score=-1.0), prompt_token_ids=[1, 1, 1]
                )
            ]
        ),
    )
    model._tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: messages[1]["content"][0]["text"]
    )
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank
    async with api_client.client as client:
        rejected = await client.post(
            "/v1/rerank",
            json={"model": "test", "query": "q", "documents": ["one two three four"]},
        )
        at_limit = await client.post(
            "/v1/rerank",
            json={"model": "test", "query": "q", "documents": ["one two three"]},
        )
    assert rejected.status_code == 400, rejected.text
    assert "maximum context length is 3" in rejected.json()["detail"]
    assert at_limit.status_code == 200, at_limit.text
    model._model.encode.assert_called_once()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_instinct_vllm_rerank_rejects_only_the_over_limit_request(
    api_client, monkeypatch
):
    from ...model.rerank.instinct import instinct_prompts
    from ...model.rerank.tests.test_instinct import _Tokenizer, make_stub_vllm_instinct

    query = "q"
    document = "Yes, a relevant document"
    tokenizer = _Tokenizer()
    (prompt,) = instinct_prompts(tokenizer, [query], [document], None)
    max_model_len = len(tokenizer.encode(prompt, add_special_tokens=False)) + 1
    model = make_stub_vllm_instinct(monkeypatch, max_model_len)
    model.batch_interval = 0.2
    batch = Mock(wraps=model._func.batch)
    monkeypatch.setattr(
        model, "_func", SimpleNamespace(delay=model._func.delay, batch=batch)
    )
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank

    async with api_client.client as client:
        body = {"model": "test", "query": query, "return_documents": True}
        at_limit, above_limit = await asyncio.gather(
            client.post("/v1/rerank", json={**body, "documents": [document]}),
            client.post("/v1/rerank", json={**body, "documents": [document + "!"]}),
        )

    batch.assert_called_once()
    assert len(batch.call_args.args) == 2
    assert at_limit.status_code == 200, at_limit.text
    (row,) = at_limit.json()["results"]
    assert row["index"] == 0 and row["document"]["text"] == document
    assert row["relevance_score"] == pytest.approx(8 / 12)
    assert above_limit.status_code == 400, above_limit.text
    assert f"max_model_len={max_model_len}" in above_limit.json()["detail"]
    model._model.generate.assert_called_once()
    requests, _ = model._model.generate.call_args.args
    (request,) = requests
    assert len(request["prompt_token_ids"]) + 1 == max_model_len
    api_client.api._report_error_event.assert_not_awaited()


def _qwen3_vl_vllm_rerank(api_client, model_name):
    """Route /v1/rerank through a real ModelActor and VLLMRerankModel batch."""
    from ...model.rerank import _install
    from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS
    from ...model.rerank.vllm.core import VLLMRerankModel

    _install()
    family = BUILTIN_RERANK_MODELS[model_name][0]
    model = VLLMRerankModel("test", "unused", family, "none", batch_size=4)
    model.batch_interval = 0.2
    model._qwen3_vl_reranker_template = "template"
    score = model._model = Mock()
    score.score.return_value = [
        SimpleNamespace(outputs=SimpleNamespace(score=0.5), prompt_token_ids=[1])
    ]
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank
    return score.score


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["Qwen3-VL-Reranker-2B", "Qwen3-VL-Reranker-8B"])
async def test_qwen3_vl_vllm_rerank_rejects_only_the_unsupported_request(
    api_client, model_name
):
    score = _qwen3_vl_vllm_rerank(api_client, model_name)
    image = "https://example.com/page.png"

    async def rerank(client, documents, query="q", **options):
        body = {"model": "test", "query": query, "documents": documents}
        return await client.post("/v1/rerank", json={**body, **options})

    async with api_client.client as client:
        invalid, valid = await asyncio.gather(
            rerank(client, [{"text": "page", "image": image}]),
            rerank(client, [{"image": image}]),
        )
        both_media = await rerank(client, [{"image": image}], query={"image": image})
        null_values = [
            (
                await rerank(client, [document]),
                f"Qwen3-VL reranker {content_type} input must be a string",
            )
            for document, content_type in (
                ({"text": None}, "text"),
                ({"image": None}, "image_url"),
                ({"content": [{"type": "video_url", "video_url": {}}]}, "video_url"),
            )
        ]
        assert score.call_count == 1
        # A content type that is not a string fails only its own request, also
        # next to a valid request with other rerank options.
        *bad_types, valid_options = await asyncio.gather(
            rerank(client, [{"content": [{"type": ["image_url"], "image": image}]}]),
            rerank(client, [{"content": [{"type": {"image_url": 1}}]}]),
            rerank(client, ["text"], top_n=1),
        )

    assert invalid.status_code == 400, invalid.text
    assert invalid.json() == {
        "detail": "Qwen3-VL reranker with vLLM supports one content item per input"
    }
    assert valid.status_code == 200, valid.text
    assert valid.json()["results"] == [
        {"index": 0, "relevance_score": 0.5, "document": None}
    ]
    assert both_media.status_code == 400, both_media.text
    assert "media in both query and document" in both_media.json()["detail"]
    for document, detail in null_values:
        assert document.status_code == 400, document.text
        assert document.json() == {"detail": detail}
    for bad_type in bad_types:
        assert bad_type.status_code == 400, bad_type.text
        assert bad_type.json() == {
            "detail": "Qwen3-VL reranker content type is not supported by vLLM"
        }
    assert valid_options.status_code == 200, valid_options.text
    assert score.call_count == 2
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "media,media_type", [("image", "image_url"), ("video", "video_url")]
)
async def test_qwen3_vl_vllm_rerank_forwards_media_as_url_objects(
    api_client, media, media_type
):
    score = _qwen3_vl_vllm_rerank(api_client, "Qwen3-VL-Reranker-2B")
    url = f"https://example.com/{media}"
    documents = [
        {"type": media_type, media_type: url},
        {"type": media_type, media_type: {"url": url}},
        {media: url},
    ]

    async with api_client.client as client:
        response = await client.post(
            "/v1/rerank",
            json={
                "model": "test",
                "query": "q",
                "documents": [{"content": [document]} for document in documents[:2]]
                + documents[2:],
                "return_documents": True,
            },
        )

    assert response.status_code == 200, response.text
    forwarded = {"content": [{"type": media_type, media_type: {"url": url}}]}
    assert [call.args[1] for call in score.call_args_list] == [forwarded] * 3
    # Returned documents keep the caller's input, not the normalized copy.
    results = sorted(response.json()["results"], key=lambda result: result["index"])
    returned = [result["document"]["text"] for result in results]
    assert returned == [
        {"content": [documents[0]]},
        {"content": [documents[1]]},
        documents[2],
    ]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["bge-reranker-base", "nemotron"])
async def test_sentence_transformers_rerank_rejects_max_chunks_per_doc(
    api_client, model_name
):
    import torch

    from ...model.rerank import _install
    from ...model.rerank.nemotron import NEMOTRON_RERANK_MODEL_NAME
    from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS
    from ...model.rerank.sentence_transformers.core import (
        SentenceTransformerRerankModel,
    )

    _install()
    if model_name == "nemotron":
        model_name = NEMOTRON_RERANK_MODEL_NAME
    family = BUILTIN_RERANK_MODELS[model_name][0]
    model = SentenceTransformerRerankModel(
        "test", "unused", family, "none", device="cpu"
    )
    model.batch_size = 4
    model.batch_interval = 0
    model._model = Mock()
    model._model.predict.return_value = torch.tensor([-1.0])
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank

    async with api_client.client as client:
        response = await client.post(
            "/v1/rerank",
            json={
                "model": "test",
                "query": "q",
                "documents": ["text"],
                "max_chunks_per_doc": 1,
            },
        )
    assert response.status_code == 400, response.text
    assert response.json() == {
        "detail": "rerank hasn't support `max_chunks_per_doc` parameter."
    }
    model._model.predict.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid", "detail"),
    [
        (
            {"max_chunks_per_doc": 1},
            "rerank hasn't support `max_chunks_per_doc` parameter.",
        ),
        *[
            (
                {"kwargs": json.dumps({"batch_size": size})},
                "batch_size must be a positive integer",
            )
            for size in (0, -1, 1.0, True, "2", None)
        ],
    ],
)
async def test_sentence_transformers_rerank_invalid_option_fails_only_its_caller(
    api_client, invalid, detail
):
    import torch

    from ...model.rerank import _install
    from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS
    from ...model.rerank.sentence_transformers.core import (
        SentenceTransformerRerankModel,
    )

    _install()
    family = BUILTIN_RERANK_MODELS["bge-reranker-base"][0]
    model = SentenceTransformerRerankModel(
        "test", "unused", family, "none", device="cpu"
    )
    model.batch_size = 4
    # Long enough for both requests to land in the same batch round.
    model.batch_interval = 0.3
    model._model = Mock()
    model._model.predict.return_value = torch.tensor([-1.0])
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.rerank.side_effect = actor.rerank

    request = {"model": "test", "query": "q", "documents": ["text"]}
    # An explicit 1 would otherwise group with True or 1.0 before validation.
    valid = {**request, "kwargs": json.dumps({"batch_size": 1})}
    async with api_client.client as client:
        bad, good = await asyncio.gather(
            client.post("/v1/rerank", json={**request, **invalid}),
            client.post("/v1/rerank", json=valid),
        )
    assert bad.status_code == 400, bad.text
    assert bad.json() == {"detail": detail}
    assert good.status_code == 200, good.text
    assert [item["index"] for item in good.json()["results"]] == [0]
    model._model.predict.assert_called_once()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_nemotron_rerank_reports_only_backend_failure(
    api_client, nemotron_rerank_predict
):
    body = {"model": "test", "query": "q", "documents": ["text"]}
    report_error = api_client.api._report_error_event
    async with api_client.client as client:
        empty = await client.post("/v1/rerank", json={**body, "documents": []})
        assert empty.status_code == 200, empty.text
        assert empty.json()["results"] == []
        nemotron_rerank_predict.assert_not_called()

        invalid_query = await client.post(
            "/v1/rerank",
            json={**body, "documents": [], "query": {"image": NEMOTRON_RERANK_IMAGE}},
        )
        assert invalid_query.status_code == 400, invalid_query.text
        assert invalid_query.json() == {
            "detail": "Nemotron reranker requires text queries and text/image documents"
        }

        image_doc = {"text": "page", "image_url": {"url": NEMOTRON_RERANK_IMAGE}}
        image_body = {
            **body,
            "documents": ["text", image_doc],
            "return_documents": True,
        }
        valid = await client.post("/v1/rerank", json=image_body)
        assert valid.status_code == 200, valid.text
        assert valid.json()["results"] == [
            {"index": 0, "relevance_score": -1.0, "document": {"text": "text"}},
            {"index": 1, "relevance_score": -2.0, "document": {"text": image_doc}},
        ]
        nemotron_rerank_predict.assert_called_once()
        nemotron_rerank_predict.reset_mock()

        with patch(
            "PIL.ImageOps.exif_transpose", side_effect=SyntaxError("bad metadata")
        ):
            invalid_image = await client.post("/v1/rerank", json=image_body)
        assert invalid_image.status_code == 400, invalid_image.text
        assert invalid_image.json() == {
            "detail": "Cannot load Nemotron reranker image: bad metadata"
        }
        nemotron_rerank_predict.assert_not_called()
        report_error.assert_not_awaited()

        nemotron_rerank_predict.side_effect = ValueError("encoder failed")
        failed = await client.post("/v1/rerank", json=body)
        assert failed.status_code == 500, failed.text
        assert failed.json() == {"detail": "encoder failed"}
        nemotron_rerank_predict.assert_called_once()
        report_error.assert_awaited_once_with("test", "encoder failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("top_n", [-1, -2, -100, -0.5, 1.5, True, "2"])
async def test_rerank_rejects_negative_top_n_before_model_dispatch(api_client, top_n):
    async with api_client.client as client:
        response = await client.post(
            "/v1/rerank",
            json={
                "model": "test",
                "query": "q",
                "documents": ["a", "b", "c"],
                "top_n": top_n,
            },
        )
    _assert_client_error(response, api_client)
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("top_n", [None, 0, 1])
async def test_rerank_accepts_non_negative_top_n(api_client, top_n):
    async with api_client.client as client:
        response = await client.post(
            "/v1/rerank",
            json={
                "model": "test",
                "query": "q",
                "documents": ["a", "b", "c"],
                "top_n": top_n,
            },
        )
    assert response.status_code == 200, response.text
    api_client.model.rerank.assert_awaited_once_with(
        ["a", "b", "c"],
        "q",
        top_n=top_n,
        max_chunks_per_doc=None,
        return_documents=False,
        return_len=False,
    )


@pytest.mark.asyncio
async def test_rerank_accepts_omitted_top_n(api_client):
    async with api_client.client as client:
        response = await client.post(
            "/v1/rerank",
            json={
                "model": "test",
                "query": "q",
                "documents": ["a", "b", "c"],
            },
        )
    assert response.status_code == 200, response.text
    api_client.model.rerank.assert_awaited_once_with(
        ["a", "b", "c"],
        "q",
        top_n=None,
        max_chunks_per_doc=None,
        return_documents=False,
        return_len=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["source_audio_path", "prompt_audio_path"])
@pytest.mark.parametrize("encoding", ["json", "multipart"])
@pytest.mark.parametrize("location", ["top-level", "kwargs"])
async def test_speech_rejects_worker_local_audio_paths_before_dispatch(
    api_client, tmp_path, field, encoding, location
):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"worker-local audio")
    body = {"model": "test", "input": "hello"}
    option = {field: str(reference)}
    body.update({"kwargs": json.dumps(option)} if location == "kwargs" else option)

    async with api_client.client as client:
        if encoding == "json":
            response = await client.post("/v1/audio/speech", json=body)
        else:
            response = await client.post(
                "/v1/audio/speech",
                data=body,
                files={"prompt_speech": ("reference.wav", b"uploaded audio")},
            )

    _assert_client_error(response, api_client)
    assert field in response.json()["detail"]
    assert "prompt_speech" in response.json()["detail"]
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task,media_type",
    [
        ("tts", "multipart/form-data"),
        ("edit", "multipart/form-data"),
        ("tts", "Multipart/Form-Data"),
    ],
)
async def test_speech_forwards_uploaded_reference_audio(api_client, task, media_type):
    reference = b"uploaded reference audio"
    async with api_client.client as client:
        request = client.build_request(
            "POST",
            "/v1/audio/speech",
            data={
                "model": "test",
                "input": "hello",
                "response_format": "wav",
                "kwargs": json.dumps(
                    {
                        "task": task,
                        "request_id": "speech-upload",
                        "_speech_call_id": "untrusted",
                    }
                ),
            },
            files={"prompt_speech": ("reference.wav", reference, "audio/wav")},
            headers={"content-type": "multipart/form-data; boundary=SpeechBoundary"},
        )
        request.headers["content-type"] = f"{media_type}; boundary=SpeechBoundary"
        response = await client.send(request)

    assert response.status_code == 200, response.text
    call_id = api_client.model.speech.await_args.kwargs["_speech_call_id"]
    assert call_id and call_id not in ("speech-upload", "untrusted")
    api_client.model.speech.assert_awaited_once_with(
        input="hello",
        voice=None,
        response_format="wav",
        speed=1.0,
        stream=False,
        request_id="speech-upload",
        _speech_call_id=call_id,
        prompt_speech=reference,
        task=task,
    )
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        pytest.param(
            {
                "data": {"model": "test", "input": "hello"},
                "files": {"audio": ("reference.wav", b"uploaded audio")},
            },
            id="unrecognized-upload",
        ),
        pytest.param(
            {"files": {"model": (None, "test"), "input": (None, "hello")}},
            id="fields-only",
        ),
        pytest.param(
            {
                "content": b"--speech-boundary--\r\n",
                "headers": {
                    "content-type": "multipart/form-data; boundary=speech-boundary"
                },
            },
            id="empty",
        ),
    ],
)
async def test_speech_rejects_multipart_without_reference_upload(api_client, options):
    async with api_client.client as client:
        response = await client.post("/v1/audio/speech", **options)

    _assert_client_error(response, api_client)
    detail = response.json()["detail"]
    assert "prompt_speech" in detail and "prompt_latent" in detail
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type",
    [
        "application/x-www-form-urlencoded",
        "Application/X-Www-Form-Urlencoded; charset=UTF-8",
    ],
    ids=["standard", "mixed-case-with-charset"],
)
async def test_speech_rejects_urlencoded_body(api_client, content_type):
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech",
            data={"model": "test", "input": "hello"},
            headers={"content-type": content_type},
        )

    assert response.status_code == 415, response.text
    assert response.json() == {
        "detail": "Expected application/json or multipart/form-data"
    }
    api_client.require_model.assert_not_awaited()
    api_client.model.speech.assert_not_awaited()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, method",
    [
        ("/v1/images/generations", "text_to_image"),
        ("/v1/video/generations", "text_to_video"),
    ],
)
async def test_media_queue_timeout_returns_retryable_error(api_client, path, method):
    getattr(api_client.model, method).side_effect = RequestQueueFullError(
        "Timed out waiting for a generation"
    )
    async with api_client.client as client:
        response = await client.post(path, json={"model": "test", "prompt": "hello"})
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,payload,required", JSON_ENDPOINTS)
@pytest.mark.parametrize(
    "invalid",
    ["missing", "invalid", "json", "decoder-recursion", "nested", "non-object"],
)
async def test_invalid_outer_request(
    api_client, monkeypatch, path, handler, payload, required, invalid
):
    body = dict(payload)
    if invalid == "missing":
        body.pop(required)
    elif invalid == "invalid":
        body[required] = None
    elif invalid == "decoder-recursion":
        # Some Python 3.14 builds decode even 100,000 nested arrays.
        # Exercise the error path independently of the decoder's depth limit.
        monkeypatch.setattr(Request, "json", AsyncMock(side_effect=RecursionError))
    content = {"json": b"{", "non-object": b"null"}.get(invalid)
    if invalid == "nested":
        content = too_deeply_nested(b'{"model": "test", "x": ', b"}")
    async with api_client.client as client:
        if content is None:
            response = await client.post(path, json=body)
        else:
            response = await client.post(
                path, content=content, headers={"content-type": "application/json"}
            )
    _assert_client_error(response, api_client)
    if invalid in ("decoder-recursion", "nested"):
        assert response.json() == {"detail": "Request body must be valid JSON"}
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,payload,required", JSON_KWARGS_ENDPOINTS)
@pytest.mark.parametrize("kwargs", [value for value in INVALID_KWARGS if value])
async def test_invalid_json_kwargs(
    api_client, path, handler, payload, required, kwargs
):
    async with api_client.client as client:
        response = await client.post(path, json={**payload, "kwargs": kwargs})
    _assert_client_error(response, api_client)
    message = (
        "kwargs must be a valid JSON object"
        if kwargs == "{"
        else "kwargs must be a JSON object"
    )
    assert response.json() == {"detail": message}


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,payload,required", JSON_KWARGS_ENDPOINTS)
async def test_empty_json_kwargs_preserve_route_behavior(
    api_client, path, handler, payload, required
):
    async with api_client.client as client:
        response = await client.post(path, json={**payload, "kwargs": ""})
    if handler in ("create_images", "create_videos"):
        assert response.status_code == 200, response.text
        method = "text_to_image" if handler == "create_images" else "text_to_video"
        getattr(api_client.model, method).assert_awaited_once()
        assert "kwargs" not in getattr(api_client.model, method).call_args.kwargs
    else:
        _assert_client_error(response, api_client)
        assert response.json() == {"detail": "kwargs must be a valid JSON object"}


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,files", FORM_ENDPOINTS)
@pytest.mark.parametrize("kwargs", [value for value in INVALID_KWARGS if value])
async def test_invalid_form_kwargs(api_client, path, handler, files, kwargs):
    async with api_client.client as client:
        response = await client.post(
            path,
            data={"model": "test", "input": "hello", "kwargs": kwargs},
            files=_uploads(files),
        )
    _assert_client_error(response, api_client)
    assert response.json() == {
        "detail": (
            "kwargs must be a valid JSON object"
            if kwargs == "{"
            else "kwargs must be a JSON object"
        )
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,payload,required", JSON_ENDPOINTS)
@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
async def test_backend_errors_remain_500(
    api_client, path, handler, payload, required, error_type
):
    for method in MODEL_METHODS:
        getattr(api_client.model, method).side_effect = error_type("backend failure")
    async with api_client.client as client:
        response = await client.post(path, json=payload)
    assert response.status_code == 500
    assert response.json() == {"detail": "backend failure"}
    api_client.api._report_error_event.assert_awaited_once_with(
        "test", "backend failure"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,files", FORM_ENDPOINTS)
async def test_form_backend_value_errors_remain_500(api_client, path, handler, files):
    for method in MODEL_METHODS:
        getattr(api_client.model, method).side_effect = ValueError("backend failure")
    async with api_client.client as client:
        response = await client.post(
            path, data={"model": "test", "input": "hello"}, files=_uploads(files)
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "backend failure"}


@pytest.fixture(
    params=[
        ("MiniMax-H3-Image", MiniMaxH3DiffusersImageModel),
        ("flux-3-image-klein", Flux3ImageModel),
    ],
    ids=["minimax-h3", "flux-3"],
)
def modular_image_pipeline(api_client, request):
    model_name, model_cls = request.param
    families = {}
    load_model_family_from_json(f"models/{model_name}.json", families)
    model = model_cls("test", "unused", families[model_name][0], device="cpu")
    pipeline = model._model = Mock(
        blocks=SimpleNamespace(
            input_names={"prompt", "image", "width", "height", "num_inference_steps"}
        ),
        return_value=[Image.new("RGB", (1, 1))],
    )
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._get_progress_tracker_ref = AsyncMock()
    api_client.model.text_to_image.side_effect = actor.text_to_image
    api_client.model.image_to_image.side_effect = actor.image_to_image
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {"model_name": model_name}
    return pipeline


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,upload",
    [("generations", None), ("variations", "image"), ("edits", "images")],
)
async def test_modular_image_request_validation(
    api_client, modular_image_pipeline, operation, upload
):
    pipeline = modular_image_pipeline
    path = f"/v1/images/{operation}"

    async def post(client, **options):
        body = {"model": "test", "prompt": "a fox", "response_format": "b64_json"}
        body.update(options)
        if upload is None:
            return await client.post(path, json=body)
        return await client.post(path, data=body, files=_uploads([upload]))

    report_error = api_client.api._report_error_event
    async with api_client.client as client:
        success = await post(client)
        assert success.status_code == 200, success.text
        [image] = success.json()["data"]
        assert image["b64_json"]
        pipeline.assert_called_once()

        pipeline.reset_mock()
        pipeline.side_effect = ValueError("modular pipeline failed")
        failed = await post(client, size="768X512", n=2)
        assert failed.status_code == 500, failed.text
        assert failed.json() == {"detail": "modular pipeline failed"}
        pipeline.assert_called_once()
        report_error.assert_awaited_once_with("test", "modular pipeline failed")

        pipeline.reset_mock(side_effect=True)
        report_error.reset_mock()
        zero_size = "0*0" if operation == "edits" else "0x0"
        count = -1 if operation == "edits" else 0
        for options, detail in (
            ({"size": "abc"}, "Invalid image size: 'abc'"),
            ({"size": "0x0"}, f"Invalid image size: {zero_size!r}"),
            ({"n": count}, "n must be a positive integer"),
        ):
            response = await post(client, **options)
            assert response.status_code == 400, response.text
            assert response.json() == {"detail": detail}

    pipeline.assert_not_called()
    report_error.assert_not_awaited()


def _minimax_generator(api_client, engine, model_cls, output):
    model_name = "MiniMax-H3-Image"
    families = {}
    load_model_family_from_json(f"models/{model_name}.json", families)
    model = model_cls("test", "unused", model_spec=families[model_name][0])
    generate = Mock(return_value=output)
    model._model = SimpleNamespace(generate=generate)
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._get_progress_tracker_ref = AsyncMock()
    for method in ("text_to_image", "image_to_image", "inpainting"):
        getattr(api_client.model, method).side_effect = getattr(actor, method)
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {
        "model_name": model_name,
        "model_engine": engine,
    }
    return generate


@pytest.fixture
def minimax_sglang_generator(api_client, fake_sglang_sampling_params):
    output = SimpleNamespace(frames=[Image.new("RGB", (1, 1))])
    return _minimax_generator(api_client, "SGLang", SGLangDiffusionModel, output)


@pytest.fixture
def minimax_vllm_generator(api_client, fake_vllm_omni_sampling_params):
    output = [SimpleNamespace(images=[Image.new("RGB", (32, 32))])]
    return _minimax_generator(api_client, "vLLM", VLLMDiffusionModel, output)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("edits", "variations"))
async def test_minimax_vllm_edit_passes_uploads_in_order(
    api_client, minimax_vllm_generator, operation
):
    files = []
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate landscape pixels to portrait.
    for color in ("red", "blue"):
        image = io.BytesIO()
        Image.new("RGB", (64, 32), color).save(image, format="PNG", exif=exif)
        files.append(("image", (f"{color}.png", image.getvalue(), "image/png")))
    async with api_client.client as client:
        response = await client.post(
            f"/v1/images/{operation}",
            data={
                "model": "test",
                "prompt": "combine the colors",
                "size": "512x768",
                "response_format": "b64_json",
            },
            files=files,
        )
    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["b64_json"]
    if operation == "variations":
        supervisor = api_client.api._get_supervisor_ref.return_value
        supervisor.describe_model.assert_not_awaited()
    minimax_vllm_generator.assert_called_once()
    [payload] = minimax_vllm_generator.call_args.args
    assert payload["prompt"] == "combine the colors"
    assert "negative_prompt" not in payload
    images = payload["multi_modal_data"]["image"]
    assert [im.size for im in images] == [(32, 64), (32, 64)]
    assert [im.getpixel((0, 0)) for im in images] == [(255, 0, 0), (0, 0, 255)]
    [params] = minimax_vllm_generator.call_args.kwargs["sampling_params_list"]
    assert (params.width, params.height) == (512, 768)


@pytest.mark.asyncio
@pytest.mark.parametrize("image_format", ["GIF", "PNG", "WEBP"])
@pytest.mark.parametrize(
    "operation,animated_index",
    [("edits", 0), ("variations", 0), ("variations", 1)],
)
async def test_minimax_vllm_rejects_animated_upload_before_model_rpc(
    api_client, operation, animated_index, image_format
):
    if image_format == "WEBP" and not features.check("webp"):
        pytest.skip("Pillow was built without WebP support")
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {
        "model_name": "MiniMax-H3-Image",
        "model_engine": "vLLM",
    }
    image = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(
        image,
        format=image_format,
        save_all=True,
        append_images=[Image.new("RGB", (32, 32))],
    )
    files = []
    if animated_index:
        still = io.BytesIO()
        Image.new("RGB", (32, 32), "blue").save(still, format="PNG")
        files.append(("image", ("still.png", still.getvalue(), "image/png")))
    ext = image_format.lower()
    files.append(("image", (f"animated.{ext}", image.getvalue(), f"image/{ext}")))
    async with api_client.client as client:
        response = await client.post(
            f"/v1/images/{operation}",
            data={"model": "test", "prompt": "a fox"},
            files=files,
        )
    _assert_client_error(response, api_client)
    assert "animated" in response.json()["detail"]
    supervisor.describe_model.assert_awaited_once_with(
        "test", selected_replica_uid="test-rep0"
    )


@pytest.mark.asyncio
async def test_minimax_vllm_rejects_small_references(
    api_client, minimax_vllm_generator
):
    async with api_client.client as client:
        response = await client.post(
            "/v1/images/edits",
            data={"model": "test", "prompt": "a fox"},
            files=_uploads(("image",)),
        )
    assert response.status_code == 400, response.text
    assert "32 pixels" in response.json()["detail"]
    minimax_vllm_generator.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("generations", "edits"))
async def test_minimax_sglang_limits_client_sampling_options(
    api_client, minimax_sglang_generator, operation
):
    options = {
        "seed": 7,
        "min_generation_area": 512 * 512,
        "quality": "exact",
        "generator_device": "cpu",
        "prompt_path": "unused",
        "output_path": "unused",
        "output_file_name": "unused",
        "return_file_paths_only": True,
        "save_output": True,
        "return_frames": False,
    }
    if operation == "edits":
        options["image_path"] = ["unused"]
    body = {
        "model": "test",
        "prompt": "a fox",
        "size": "512x512",
        "response_format": "b64_json",
        "kwargs": json.dumps(options),
    }
    async with api_client.client as client:
        if operation == "generations":
            response = await client.post("/v1/images/generations", json=body)
        else:
            response = await client.post(
                "/v1/images/edits", data=body, files=_uploads(("images",))
            )
    assert response.status_code == 200, response.text
    minimax_sglang_generator.assert_called_once()
    params = minimax_sglang_generator.call_args.kwargs["sampling_params_kwargs"]
    assert params["prompt"] == "a fox"
    assert params["seed"] == 7
    assert params["min_generation_area"] == 512 * 512
    assert params["quality"] == "exact"
    assert params["generator_device"] == "cpu"
    assert params["save_output"] is False
    assert params["return_frames"] is True
    assert {
        "prompt_path",
        "output_path",
        "output_file_name",
        "return_file_paths_only",
    }.isdisjoint(params)
    if operation == "generations":
        assert "image_path" not in params
    else:
        [reference_path] = params["image_path"]
        assert reference_path.endswith("0.png")


@pytest.mark.asyncio
async def test_minimax_sglang_rejects_output_format_before_generation(
    api_client, minimax_sglang_generator
):
    async with api_client.client as client:
        response = await client.post(
            "/v1/images/generations",
            json={"model": "test", "prompt": "a fox", "response_format": "png"},
        )
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "response_format must be 'url' or 'b64_json'"}
    minimax_sglang_generator.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files,response_format",
    [
        ("/v1/images/generations", (), "png"),
        ("/v1/images/generations", (), None),
        ("/v1/images/variations", ("image",), "png"),
        ("/v1/images/inpainting", ("image", "mask_image"), "png"),
    ],
)
async def test_unsupported_image_response_format_is_rejected_before_generation(
    api_client, path, files, response_format
):
    # Every image backend formats its result with handle_image_result, which
    # accepts only url and b64_json; checked there, a full generation ran
    # first and the request then failed with 500.
    body = {"model": "test", "prompt": "a fox", "response_format": response_format}
    async with api_client.client as client:
        if files:
            response = await client.post(path, data=body, files=_uploads(files))
        else:
            response = await client.post(path, json=body)
    _assert_client_error(response, api_client)
    assert response.json() == {"detail": "response_format must be 'url' or 'b64_json'"}
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", ("false", "true"))
@pytest.mark.parametrize("engine", ("SGLang", "vLLM"))
async def test_minimax_rejects_masked_edits_before_generation(
    api_client, stream, engine
):
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {
        "model_name": "MiniMax-H3-Image",
        "model_engine": engine,
    }
    async with api_client.client as client:
        response = await client.post(
            "/v1/images/edits",
            data={"model": "test", "prompt": "a fox", "stream": stream},
            files=_uploads(("images", "mask")),
        )
    _assert_client_error(response, api_client)
    assert response.json() == {
        "detail": f"MiniMax-H3-Image does not support masked editing with {engine}"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", ("false", "true"))
@pytest.mark.parametrize("model_name", ("Ideogram-4.6-dev", "renamed-ideogram"))
async def test_ideogram46_rejects_masked_edits_before_generation(
    api_client, stream, model_name
):
    from ...model.image.core import match_diffusion
    from ...model.image.custom import CustomImageModelFamilyV2

    spec = match_diffusion("Ideogram-4.6-dev")
    if model_name != spec.model_name:
        spec = CustomImageModelFamilyV2.parse_obj(
            {**spec.dict(), "model_name": model_name, "is_builtin": False}
        )
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = spec.to_description()
    api_client.model.inpainting.side_effect = AttributeError("Missing inpainting")
    body = {"model": "test", "prompt": "a fox", "stream": stream}
    async with api_client.client as client:
        response = await client.post(
            "/v1/images/edits",
            data=body,
            files=_uploads(("images", "mask")),
        )
        _assert_client_error(response, api_client)
        assert response.json() == {
            "detail": "Ideogram-4.6-dev does not support masked editing"
        }
        response = await client.post(
            "/v1/images/edits", data=body, files=_uploads(("images",))
        )
    assert response.status_code == 200, response.text
    if stream == "true":
        assert "event: complete" in response.text
    else:
        assert response.json() == {"data": []}
    api_client.model.image_to_image.assert_awaited_once()
    api_client.model.inpainting.assert_not_awaited()


def _stub_diffusers_model(api_client, defaults=None):
    """Route image calls through a real ModelActor and DiffusionModel."""
    import contextlib

    from ...model.image.stable_diffusion.core import DiffusionModel

    families: dict = {}
    load_model_family_from_json("models/FLUX.1-schnell.json", families)
    model = DiffusionModel("test", model_spec=families["FLUX.1-schnell"][0])
    if defaults is not None:
        model._model_spec.default_generate_config = defaults
    model._model = Mock()
    model._get_model = Mock(return_value=model._model)
    model._get_latents = Mock(return_value=None)
    model._patch_prepare_latents = Mock(return_value=contextlib.nullcontext())
    call_model = model._call_model = Mock(
        return_value={"created": 0, "data": [{"b64_json": "x"}]}
    )
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._get_progress_tracker_ref = AsyncMock()
    for method in ("text_to_image", "image_to_image", "inpainting"):
        getattr(api_client.model, method).side_effect = getattr(actor, method)
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {"model_name": "FLUX.1-schnell"}
    return call_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,uploads",
    [
        ("generations", None),
        ("variations", ("image",)),
        ("inpainting", ("image", "mask_image")),
        ("edits", ("image",)),
    ],
)
async def test_diffusers_image_size_validation(api_client, operation, uploads):
    call_model = _stub_diffusers_model(api_client)
    path = f"/v1/images/{operation}"

    async def post(client, size):
        body = {"model": "test", "prompt": "a fox", "size": size}
        if uploads is None:
            return await client.post(path, json=body)
        return await client.post(path, data=body, files=_uploads(uploads))

    async with api_client.client as client:
        success = await post(client, "512x768")
        assert success.status_code == 200, success.text
        kwargs = call_model.call_args.kwargs
        assert (kwargs["width"], kwargs["height"]) == (512, 768)

        call_model.reset_mock()
        for size in ("abc", "1024", "512x512x2", "-512x512"):
            response = await post(client, size)
            assert response.status_code == 400, response.text
            expected = size.replace("x", "*") if operation == "edits" else size
            assert response.json() == {"detail": f"Invalid image size: {expected!r}"}

    call_model.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_diffusers_null_image_size(api_client):
    call_model = _stub_diffusers_model(api_client)
    body = {"model": "test", "prompt": "a fox"}

    async with api_client.client as client:
        response = await client.post("/v1/images/generations", json=body)
        assert response.status_code == 200, response.text
        kwargs = call_model.call_args.kwargs
        assert (kwargs["width"], kwargs["height"]) == (1024, 1024)

        call_model.reset_mock()
        response = await client.post(
            "/v1/images/generations", json={**body, "size": None}
        )
        assert response.status_code == 400, response.text
        assert response.json() == {"detail": "Invalid image size: None"}

    call_model.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size,model_error,origin,message",
    [
        ("abc", None, "CLIENT", "Invalid image size: 'abc'"),
        ("512x768", RuntimeError("pipeline failed"), "MODEL_GENERATOR", None),
    ],
)
async def test_diffusers_streamed_image_edit_failure_origin(
    api_client, monkeypatch, size, model_error, origin, message
):
    from .. import restful_api as restful_api_module
    from ..streaming_outcome import FailureOrigin

    call_model = _stub_diffusers_model(api_client)
    call_model.side_effect = model_error
    report = Mock(wraps=restful_api_module.report_stream_failure)
    monkeypatch.setattr(restful_api_module, "report_stream_failure", report)
    body = {"model": "test", "prompt": "a fox", "size": size, "stream": "true"}

    async with api_client.client as client:
        response = await client.post(
            "/v1/images/edits", data=body, files=_uploads(("image",))
        )

    assert response.status_code == 200, response.text
    error_events = [
        json.loads(line[len("data: ") :])
        for event in response.text.split("\r\n\r\n")
        if event.startswith("event: error")
        for line in event.split("\r\n")
        if line.startswith("data: ")
    ]
    assert len(error_events) == 1
    assert error_events[0]["type"] == "image_edit_error"
    report.assert_called_once()
    assert report.call_args.args[2] is getattr(FailureOrigin, origin)
    if message is None:
        call_model.assert_called_once()
        assert error_events[0]["error"] == str(model_error)
    else:
        call_model.assert_not_called()
        assert error_events[0]["error"] == message


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,payload,required", JSON_KWARGS_ENDPOINTS)
@pytest.mark.parametrize("kwargs", [None, "{}", '{"seed": 7}'])
async def test_valid_json_kwargs(api_client, path, handler, payload, required, kwargs):
    body = {**payload, "kwargs": kwargs}
    async with api_client.client as client:
        response = await client.post(path, json=body)
    assert response.status_code == 200, response.text
    method = {
        "rerank": "rerank",
        "create_images": "text_to_image",
        "create_videos": "text_to_video",
        "create_speech": "speech",
    }[handler]
    forwarded = getattr(api_client.model, method).call_args.kwargs
    assert "kwargs" not in forwarded
    if kwargs and kwargs != "{}":
        assert forwarded["seed"] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("path,handler,payload,required", JSON_ENDPOINTS)
async def test_internal_request_fields_are_dropped_before_model(
    api_client, path, handler, payload, required
):
    internal = {
        "inference_execution_handle": "exec-handle",
        "_priority_request_id": "priority-request",
        "_request_priority": 9,
        "_chat_reservation_id": "reservation",
    }
    request_id = "public-request"
    opts = {"request_id": request_id, **internal}
    kwargs_json = json.dumps({**opts, "seed": 7})
    if handler in ("create_embedding", "convert_ids_to_tokens"):
        body = {**payload, **opts}
        if handler == "create_embedding":
            body["dimensions"] = 128
    else:
        body = {**payload, "kwargs": kwargs_json}
    async with api_client.client as client:
        response = await client.post(path, json=body)
    assert response.status_code == 200, response.text
    method = {
        "create_embedding": "create_embedding",
        "convert_ids_to_tokens": "convert_ids_to_tokens",
        "rerank": "rerank",
        "create_images": "text_to_image",
        "create_videos": "text_to_video",
        "create_speech": "speech",
    }[handler]
    forwarded = getattr(api_client.model, method).call_args.kwargs
    assert not set(internal).intersection(forwarded)
    assert forwarded["request_id"] == request_id
    if handler == "create_embedding":
        assert forwarded["dimensions"] == 128
    elif handler not in ("convert_ids_to_tokens",):
        assert forwarded["seed"] == 7


@pytest.mark.asyncio
async def test_embedding_top_level_options_are_preserved(api_client):
    async with api_client.client as client:
        response = await client.post(
            "/v1/embeddings",
            json={"model": "test", "input": "hello", "dimensions": 128},
        )
    assert response.status_code == 200
    api_client.model.create_embedding.assert_awaited_once_with(
        "hello", dimensions=128, model_uid="test"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value,expected",
    [
        ([9906, 1917], [[9906, 1917]]),  # one flat token array is wrapped
        (["1", "2"], ["1", "2"]),  # numeric strings stay texts
        ([["101", "102"]], [[101, 102]]),
        ([[9906], [1917]], [[9906], [1917]]),
    ],
)
async def test_embedding_token_array_input(api_client, value, expected):
    async with api_client.client as client:
        response = await client.post(
            "/v1/embeddings", json={"model": "test", "input": value}
        )
    assert response.status_code == 200
    api_client.model.create_embedding.assert_awaited_once_with(
        expected, model_uid="test"
    )


@pytest.mark.asyncio
async def test_embedding_mixed_batch_preserves_empty_text(api_client):
    inputs = ["", {"image": "one.png", "text": ""}, ""]
    async with api_client.client as client:
        response = await client.post(
            "/v1/embeddings", json={"model": "test", "input": inputs}
        )

    assert response.status_code == 200, response.text
    api_client.model.create_embedding.assert_awaited_once_with(inputs, model_uid="test")


class _TiktokenDecodingEngine(EmbeddingModel, BatchMixin):
    """Batching engine that decodes token arrays like the real engines do."""

    _decodes_token_arrays = True

    def __init__(self):
        EmbeddingModel.__init__(
            self,
            "test",
            "unused",
            SimpleNamespace(
                model_specs=[None],
                model_name="stub-embedding",
                to_description=lambda: {},
            ),
        )
        BatchMixin.__init__(self, self.create_embedding, batch_interval=0.2)
        self.batches = []

    @classmethod
    def check_lib(cls):
        return True

    @classmethod
    def match_json(cls, model_family, model_spec, quantization):
        return True

    def load(self):
        pass

    def _create_embedding(self, sentences, **kwargs):
        sentences = self._fix_langchain_openai_inputs(sentences)
        if isinstance(sentences, str):
            sentences = [sentences]
        self.batches.append(list(sentences))
        data = [
            EmbeddingData(index=i, object="embedding", embedding=[float(len(s))])
            for i, s in enumerate(sentences)
        ]
        return Embedding(
            object="list",
            model="test",
            model_replica="test-rep0",
            data=data,
            usage=EmbeddingUsage(prompt_tokens=0, total_tokens=0),
        )


class _TextOnlyEngine(_TiktokenDecodingEngine):
    """Batching engine like flag: its tokenizer only accepts text."""

    _decodes_token_arrays = False
    _rejects_token_arrays = True

    def _create_embedding(self, sentences, **kwargs):
        if isinstance(sentences, str):
            sentences = [sentences]
        if not all(isinstance(s, str) for s in sentences):
            raise TypeError("TextInputSequence must be str")
        return super()._create_embedding(sentences, **kwargs)


class _ListRejectingEngine(_TiktokenDecodingEngine):
    """Batching engine like sentence-transformers: its tokenizer rejects a list
    as an individual input."""

    def _create_embedding(self, sentences, **kwargs):
        sentences = self._fix_langchain_openai_inputs(sentences)
        items = [sentences] if isinstance(sentences, str) else sentences
        for item in items:
            if not isinstance(item, str):
                raise TypeError(f"Unsupported input type: {type(item).__name__}")
        return super()._create_embedding(sentences, **kwargs)


async def _post_embedding_requests(api_client, engine, requests):
    """Use the actual embeddings route, ModelActor, and engine batcher."""
    actor = ModelActor("test:123", "test:345", engine, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.create_embedding.side_effect = actor.create_embedding

    async def post(client, payload):
        return await client.post("/v1/embeddings", json={"model": "test", **payload})

    try:
        async with api_client.client as client:
            return await asyncio.gather(
                *(post(client, payload) for payload in requests)
            )
    finally:
        task = engine._process_batch_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _post_concurrently(api_client, engine, inputs, **options):
    requests = [{"input": value, **options} for value in inputs]
    return await _post_embedding_requests(api_client, engine, requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options", [{}, {"truncate_prompt_tokens": 0}], ids=["default", "zero-budget"]
)
@pytest.mark.parametrize(
    "media_url_key,video",
    [
        pytest.param(None, [], id="legacy"),
        pytest.param("image_url", [], id="image-url"),
        pytest.param("video_url", [], id="video-url"),
        pytest.param("image_url", None, id="null-video"),
    ],
)
async def test_qwen3_vl_empty_video_only_fails_its_own_request(
    api_client, monkeypatch, options, media_url_key, video
):
    import numpy as np

    from ...model.embedding.embed_family import match_embedding
    from ...model.embedding.sentence_transformers.adapters.qwen3_vl import (
        _qwen3_vl_version_error,
    )
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    if error := _qwen3_vl_version_error():
        pytest.skip(error)

    name = "Qwen3-VL-Embedding-2B"
    family = match_embedding(name, "pytorch", "none")
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0", "unused", family, batch_size=4, batch_interval=1
    )
    engine._model = MagicMock()
    processor = engine._model[0].processor.video_processor
    processor.temporal_patch_size = 2
    processor.frame_size.return_value = (64, 64)
    engine._model.encode.side_effect = lambda inputs, **_: np.ones((len(inputs), 1))

    frame = io.BytesIO()
    Image.new("RGB", (64, 64)).save(frame, format="PNG")
    monkeypatch.setenv("XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS", "false")
    monkeypatch.setattr(
        "xinference.model.llm.media.fetch_media", Mock(return_value=frame.getvalue())
    )

    good_input: dict[str, object] = {"video": ["https://example.com/frame.png"]}
    flat_input: dict[str, object] = {"video": []}
    if media_url_key is not None:
        media_urls = {
            "image_url": "data:image/png;base64,"
            + base64.b64encode(frame.getvalue()).decode(),
            "video_url": "data:video/mp4;base64,YQ==",
        }
        mixed_input = {
            "text": "caption",
            media_url_key: media_urls[media_url_key],
            "video": video,
        }
        if video is None:
            good_input = mixed_input
        else:
            flat_input = mixed_input

    # Materialize the valid frame before the empty list triggers a batch retry.
    inputs = [
        good_input,
        flat_input,
        {"type": "video", "video": [], "text": "caption"},
        {"content": [{"type": "video", "video": []}]},
    ]
    with patch.object(
        engine,
        "_create_embedding_with_truncation",
        wraps=engine._create_embedding_with_truncation,
    ) as create:
        good, flat, tagged, typed = await _post_concurrently(
            api_client, engine, inputs, **options
        )

    for bad in (flat, tagged, typed):
        assert bad.status_code == 400, bad.text
        assert bad.json()["detail"] == (
            f"{name} could not process the input: "
            "Qwen3-VL video frame lists must contain at least one frame."
        )
    assert good.status_code == 200, good.text
    assert good.json()["data"][0]["embedding"] == [1.0]
    assert create.call_args_list[0].args[0] == inputs
    engine._model.encode.assert_called_once()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_sentence_transformers_unknown_prompt_name_does_not_fail_concurrent_requests(
    api_client,
):
    import torch
    from sentence_transformers import SentenceTransformer, models
    from sentence_transformers.models.tokenizer import WhitespaceTokenizer

    from ...model.embedding.embed_family import match_embedding
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    family = match_embedding("bge-small-en-v1.5", "pytorch", "none")
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0", "unused", family, batch_size=4, batch_interval=1
    )
    tokenizer = WhitespaceTokenizer(["hello", "query"])
    words = models.WordEmbeddings(tokenizer, torch.eye(2, 32))
    engine._model = SentenceTransformer(
        modules=[words, models.Pooling(32)],
        prompts={"query": "query ", "document": "document "},
        device="cpu",
    )
    with patch.object(engine._func, "batch", wraps=engine._func.batch) as batch:
        responses = await _post_embedding_requests(
            api_client,
            engine,
            [
                {"input": "hello", "prompt_name": "query"},
                {"input": "query hello", "prompt_name": "nope", "prompt": ""},
                {"input": "hello", "prompt_name": "nope"},
                {"input": "hello", "dimensions": 16},
            ],
        )

    batch.assert_called_once()
    assert [response.status_code for response in responses] == [200, 200, 400, 200], [
        response.text for response in responses
    ]
    named, explicit, bad, reduced = responses
    assert bad.json()["detail"] == (
        "Prompt name 'nope' not found in the configured prompts dictionary "
        "with keys ['query', 'document']."
    )
    vector = named.json()["data"][0]["embedding"]
    assert len(vector) == 32
    assert vector == pytest.approx(explicit.json()["data"][0]["embedding"])
    assert reduced.json()["data"][0]["embedding"] == [1.0] + [0.0] * 15
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("invalid_batch_size", "bad_request_count"), [(0, 1), (-1, 2)])
async def test_sentence_transformers_invalid_batch_size_does_not_fail_concurrent_requests(
    api_client, invalid_batch_size: int, bad_request_count: int
) -> None:
    import torch
    from sentence_transformers import SentenceTransformer, models
    from sentence_transformers.models.tokenizer import WhitespaceTokenizer

    from ...model.embedding.embed_family import match_embedding
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    family = match_embedding("bge-small-en-v1.5", "pytorch", "none")
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0",
        "unused",
        family,
        batch_size=bad_request_count + 4,
        batch_interval=1,
    )
    tokenizer = WhitespaceTokenizer(["hello", "document"])
    words = models.WordEmbeddings(tokenizer, torch.eye(2, 32))
    model = SentenceTransformer(modules=[words, models.Pooling(32)], device="cpu")
    engine._model = model
    bad_requests = [
        {"input": "hello", "batch_size": invalid_batch_size}
    ] * bad_request_count
    with (
        patch.object(engine._func, "batch", wraps=engine._func.batch) as batch,
        patch.object(model, "tokenize", wraps=model.tokenize) as tokenize,
    ):
        responses = await _post_embedding_requests(
            api_client,
            engine,
            [
                *bad_requests,
                {"input": "hello"},
                {"input": "document"},
                {"input": ["hello", "document"], "batch_size": 1},
            ],
        )

    batch.assert_called_once()
    statuses = [response.status_code for response in responses]
    assert statuses == [400] * bad_request_count + [200, 200, 200], [
        response.text for response in responses
    ]
    for response in responses[:bad_request_count]:
        assert response.json()["detail"] == "batch_size must be greater than 0"
    hello, document, split = responses[bad_request_count:]
    hello_vector = [1.0] + [0.0] * 31
    document_vector = [0.0, 1.0] + [0.0] * 30
    assert hello.json()["data"][0]["embedding"] == hello_vector
    assert document.json()["data"][0]["embedding"] == document_vector
    assert [item["embedding"] for item in split.json()["data"]] == [
        hello_vector,
        document_vector,
    ]
    assert sorted(len(call.args[0]) for call in tokenize.call_args_list) == [1, 1, 2]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["bge-small-en-v1.5", "Qwen3-VL-Embedding-2B"])
async def test_sentence_transformers_unsupported_sparse_output_isolated(
    api_client, model_name: str
) -> None:
    import torch

    from ...model.embedding.embed_family import match_embedding
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    family = match_embedding(model_name, "pytorch", "none")
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0", "unused", family, batch_size=4, batch_interval=1
    )
    vocabulary = ["hello", "query"]
    vectors = torch.eye(2, 32)
    if model_name == "Qwen3-VL-Embedding-2B":
        # Use the native adapter and substitute the checkpoint's encode call.
        def encode(
            inputs: list[list[dict]], *, truncate_dim: int | None, **_kwargs
        ) -> torch.Tensor:
            indices = [
                vocabulary.index(messages[0]["content"][0]["text"])
                for messages in inputs
            ]
            return vectors[indices, :truncate_dim]

        engine._model = SimpleNamespace(encode=encode)
    else:
        from sentence_transformers import SentenceTransformer, models
        from sentence_transformers.models.tokenizer import WhitespaceTokenizer

        words = models.WordEmbeddings(WhitespaceTokenizer(vocabulary), vectors)
        engine._model = SentenceTransformer(
            modules=[words, models.Pooling(32)], device="cpu"
        )

    with patch.object(engine._func, "batch", wraps=engine._func.batch) as batch:
        responses = await _post_embedding_requests(
            api_client,
            engine,
            [
                {"input": "hello", "return_sparse": True},
                {"input": "hello", "return_sparse": False},
                {"input": "query"},
                {"input": "hello", "dimensions": 16},
            ],
        )

    batch.assert_called_once()
    assert [response.status_code for response in responses] == [400, 200, 200, 200], [
        response.text for response in responses
    ]
    bad, hello, query, reduced = responses
    assert bad.json()["detail"] == (
        "`return_sparse` is not supported for `sentence_transformers` backend, "
        "please use `flag` instead"
    )
    hello_vector, query_vector = vectors.tolist()
    assert hello.json()["data"][0]["embedding"] == hello_vector
    assert query.json()["data"][0]["embedding"] == query_vector
    assert reduced.json()["data"][0]["embedding"] == hello_vector[:16]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "valid_task"),
    [
        ("jina-embeddings-v3", "query"),
        ("jina-embeddings-v4", "text-matching"),
        ("jina-embeddings-v5-text-nano", "classification"),
    ],
)
async def test_sentence_transformers_invalid_jina_task_isolated(
    api_client, model_name: str, valid_task: str
) -> None:
    import torch
    from sentence_transformers import SentenceTransformer, models
    from sentence_transformers.models.tokenizer import WhitespaceTokenizer

    from ...model.embedding.embed_family import match_embedding
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    family = match_embedding(model_name, "pytorch", "none")
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0", "unused", family, batch_size=4, batch_interval=1
    )
    vocabulary = ["hello", "query"]
    vectors = torch.eye(2, 32)
    words = models.WordEmbeddings(WhitespaceTokenizer(vocabulary), vectors)
    engine._model = SentenceTransformer(
        modules=[words, models.Pooling(32)],
        prompts={"retrieval.query": "lookup "},
        device="cpu",
    )

    with patch.object(engine._func, "batch", wraps=engine._func.batch) as batch:
        responses = await _post_embedding_requests(
            api_client,
            engine,
            [
                {"input": "hello", "task": "bogus"},
                {"input": "hello", "task": valid_task},
                {"input": "query"},
                {"input": "hello", "task": valid_task, "dimensions": 16},
            ],
        )

    batch.assert_called_once()
    assert [response.status_code for response in responses] == [400, 200, 200, 200], [
        response.text for response in responses
    ]
    bad, hello, query, reduced = responses
    assert bad.json()["detail"].startswith("Invalid task: bogus. Must be one of ")
    hello_vector, query_vector = vectors.tolist()
    assert hello.json()["data"][0]["embedding"] == hello_vector
    assert query.json()["data"][0]["embedding"] == query_vector
    assert reduced.json()["data"][0]["embedding"] == hello_vector[:16]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine_name", "invalid"),
    [("sentence_transformers", 100), ("transformers", 256.0)],
)
async def test_embeddinggemma2_invalid_dimensions_only_fail_their_own_request(
    api_client, engine_name, invalid
):
    import torch

    from ...model.embedding.embeddinggemma2 import TransformersEmbeddingGemma2Model
    from ...model.embedding.tests.test_embeddinggemma2 import _make_model

    if engine_name == "sentence_transformers":
        engine = _make_model(batch_size=2, batch_interval=0.1)
        engine._model.encode.side_effect = lambda inputs, **_: torch.ones(
            (len(inputs), 768)
        )
    else:
        engine = _make_model(
            TransformersEmbeddingGemma2Model, batch_size=2, batch_interval=0.1
        )

        def encode(messages, **kwargs):
            return [torch.ones(768) for _ in messages], len(messages)

        engine._encode = encode

    with patch.object(engine._func, "batch", wraps=engine._func.batch) as batch:
        good, bad = await _post_embedding_requests(
            api_client,
            engine,
            [
                {"input": "hello", "dimensions": 256},
                {"input": "hello", "dimensions": invalid},
            ],
        )

    assert bad.status_code == 400, bad.text
    assert bad.json()["detail"] == (
        f"EmbeddingGemma 2 dimensions must be one of (128, 256, 512, 768), got {invalid}."
    )
    assert good.status_code == 200, good.text
    assert len(good.json()["data"][0]["embedding"]) == 256
    batch.assert_called_once()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.fixture
def ovis_vl_sentence_transformers(monkeypatch):
    import numpy as np
    from jinja2.exceptions import TemplateError

    from ...model.embedding.embed_family import match_embedding
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    st = ModuleType("sentence_transformers")
    st.SentenceTransformer = object
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)
    family = match_embedding("Ovis-VL-Embedding-2B", "pytorch", "none")
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0", "unused", family, batch_interval=0.02
    )

    def encode(conversations, **kwargs):
        for messages in conversations:
            for message in messages:
                if message["role"] not in ("system", "user"):
                    raise TemplateError(f"Unsupported role: {message['role']}")
        return np.tile([1.0, 0.0], (len(conversations), 1))

    engine._model = SimpleNamespace(encode=Mock(side_effect=encode))
    return engine


@pytest.mark.asyncio
async def test_ovis_vl_invalid_role_only_fails_its_own_request(
    api_client, ovis_vl_sentence_transformers
):
    engine = ovis_vl_sentence_transformers
    bad, good = await _post_concurrently(
        api_client, engine, [{"role": "assistant", "content": "bad"}, "valid text"]
    )

    assert (bad.status_code, good.status_code) == (400, 200), (bad.text, good.text)
    assert "Unsupported role: assistant" in bad.json()["detail"]
    assert good.json()["data"][0]["embedding"] == [1.0, 0.0]
    attempts = engine._model.encode.call_args_list
    assert [
        [messages[0]["role"] for messages in call.args[0]] for call in attempts
    ] == [["assistant", "user"], ["assistant"], ["user"]]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_ovis_vl_usage_remains_unknown_after_batch_split(
    api_client, ovis_vl_sentence_transformers
):
    engine = ovis_vl_sentence_transformers
    short, longer = await _post_concurrently(
        api_client,
        engine,
        ["short", ["a much longer sentence with more tokens", "another text"]],
    )

    engine._model.encode.assert_called_once()
    assert len(engine._model.encode.call_args.args[0]) == 3
    for response, size in ((short, 1), (longer, 2)):
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["usage"] == {"prompt_tokens": -1, "total_tokens": -1}
        assert [item["index"] for item in result["data"]] == list(range(size))


def _openembed_test_image(size):
    image = io.BytesIO()
    Image.new("RGB", size, "red").save(image, format="PNG")
    return "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()


def _openembed_batch_stub(monkeypatch, engine_name):
    import torch
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )
    from ...model.embedding.vllm.core import VLLMEmbeddingModel

    family = SimpleNamespace(
        model_name="OpenEmbed-0.8B",
        dimensions=1024,
        max_tokens=262144,
        model_specs=[None],
        to_description=lambda: {},
    )
    seen = []

    def tokenize(text, *, add_special_tokens, truncation, max_length):
        # The published tokenizer appends a special token. An ordinary text
        # budget should count text tokens only.
        tokens = text.split()
        if truncation:
            tokens = tokens[: max(0, max_length - int(add_special_tokens))]
        if add_special_tokens:
            tokens.append("<embedding>")
        return SimpleNamespace(input_ids=tokens)

    tokenizer = Mock(side_effect=tokenize)
    tokenizer.decode.side_effect = lambda tokens, **_: " ".join(
        token for token in tokens if token != "<embedding>"
    )

    def check_image(image):
        smart_resize(image.height, image.width)

    if engine_name == "sentence_transformers":
        sentence_transformers = ModuleType("sentence_transformers")
        sentence_transformers.SentenceTransformer = object
        monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
        engine = SentenceTransformerEmbeddingModel(
            "test-rep0", "unused", family, batch_interval=0.02
        )

        def encode(conversations, *, batch_size, convert_to_tensor):
            outputs = []
            for start in range(0, len(conversations), batch_size):
                for (message,) in conversations[start : start + batch_size]:
                    content = message["content"]
                    for item in content:
                        if item["type"] == "image":
                            check_image(item["image"])
                    seen.append(content)
                    outputs.append([1.0, 0.0])
            return torch.tensor(outputs)

        engine._model = SimpleNamespace(encode=Mock(side_effect=encode))
    else:
        vllm = ModuleType("vllm")
        vllm.__version__ = "0.34.0"
        vllm.PoolingParams = SimpleNamespace
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        limits = SimpleNamespace(get_limit_per_prompt=lambda modality: 1)
        engine = VLLMEmbeddingModel("test-rep0", "unused", family, batch_interval=0.02)
        engine._adapter._chat_template = "test chat template"

        def render(messages, **kwargs):
            (message,) = messages
            content = message["content"]
            seen.append(content)
            return (
                "".join(item["text"] for item in content if item["type"] == "text")
                + "<embedding>"
            )

        def embed(prompts, **kwargs):
            outputs = []
            for prompt in prompts:
                assert prompt["prompt"].endswith("<embedding>")
                assert kwargs["tokenization_kwargs"] == {"add_special_tokens": False}
                image = prompt.get("multi_modal_data", {}).get("image")
                if isinstance(image, list):
                    raise ValueError(
                        "At most 1 image(s) may be provided in one request."
                    )
                if image is not None:
                    check_image(image)
                outputs.append(
                    SimpleNamespace(outputs=SimpleNamespace(embedding=[1.0, 0.0]))
                )
            return outputs

        tokenizer.apply_chat_template.side_effect = render
        engine._model = SimpleNamespace(
            embed=Mock(side_effect=embed),
            model_config=SimpleNamespace(get_multimodal_config=lambda: limits),
            llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False),
        )
    engine._tokenizer = tokenizer
    return engine, seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine_name,case,detail",
    [
        (engine, case, detail)
        for engine in ("sentence_transformers", "vllm")
        for case, detail in (
            ("content_type", "content type"),
            ("content_type_with_truncation", "content type"),
            ("prompt", "prompt"),
            ("image_geometry", "aspect ratio"),
        )
    ]
    + [
        ("sentence_transformers", "zero_batch_size", "batch_size"),
        ("sentence_transformers", "negative_batch_size", "batch_size"),
        ("vllm", "image_limit", "image"),
    ],
)
async def test_openembed_bad_input_does_not_fail_concurrent_request(
    api_client, monkeypatch, engine_name, case, detail
):
    engine, encoded = _openembed_batch_stub(monkeypatch, engine_name)
    image = _openembed_test_image((14, 14))
    requests = {
        "content_type": {"input": {"content": [{"type": [], "text": "bad"}]}},
        "prompt": {"input": "bad", "prompt": 7},
        "image_geometry": {"input": {"image": _openembed_test_image((201, 1))}},
        "zero_batch_size": {"input": "bad", "batch_size": 0},
        "negative_batch_size": {"input": "bad", "batch_size": -1},
        "image_limit": {"input": {"image": [image, image]}},
    }
    options = {}
    if case == "content_type_with_truncation":
        case = "content_type"
        options["truncate_prompt_tokens"] = 2
    bad, good = await _post_embedding_requests(
        api_client,
        engine,
        [{**requests[case], **options}, {"input": "valid text continues", **options}],
    )

    assert (bad.status_code, good.status_code) == (400, 200), (bad.text, good.text)
    assert detail in bad.json()["detail"]
    assert good.json()["data"][0]["embedding"] == [1.0, 0.0]
    if options:
        assert encoded == [[{"type": "text", "text": "valid text"}]]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_input,detail",
    [
        ({"video": None}, "video input cannot be empty"),
        ({"foo": 1}, "input must contain"),
        ({"content": [{"type": [], "text": "x"}]}, "unhashable"),
    ],
    ids=["empty_video", "no_modality", "list_content_type"],
)
async def test_wemm_bad_input_does_not_fail_concurrent_request(
    api_client, monkeypatch, bad_input, detail
):
    from ...model.embedding.vllm.core import VLLMEmbeddingModel

    vllm = ModuleType("vllm")
    vllm.__version__ = "0.34.0"
    vllm.PoolingParams = SimpleNamespace
    multimodal_utils = ModuleType("vllm.multimodal.utils")
    multimodal_utils.fetch_image = Mock()
    multimodal_utils.fetch_video = Mock()
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.multimodal", ModuleType("vllm.multimodal"))
    monkeypatch.setitem(sys.modules, "vllm.multimodal.utils", multimodal_utils)
    family = SimpleNamespace(
        model_name="WeMM-Embedding-2B",
        dimensions=2,
        max_tokens=8192,
        model_specs=[None],
        to_description=lambda: {},
    )
    engine = VLLMEmbeddingModel("test-rep0", "unused", family, batch_interval=0.02)
    engine._adapter._chat_template = "test chat template"
    engine._tokenizer = Mock()
    engine._tokenizer.apply_chat_template.return_value = "prompt"
    engine._model = SimpleNamespace(
        embed=Mock(
            side_effect=lambda prompts, **kwargs: [
                SimpleNamespace(outputs=SimpleNamespace(embedding=[1.0, 0.0]))
                for _ in prompts
            ]
        ),
        llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False),
    )

    bad, good = await _post_embedding_requests(
        api_client, engine, [{"input": bad_input}, {"input": "valid text continues"}]
    )

    assert (bad.status_code, good.status_code) == (400, 200), (bad.text, good.text)
    assert detail in bad.json()["detail"]
    assert good.json()["data"][0]["embedding"] == [1.0, 0.0]
    api_client.api._report_error_event.assert_not_awaited()


def _wemm_omni_engine(batch_size):
    from ...model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    family = SimpleNamespace(
        model_name="WeMM-Embedding-Omni-0.9B",
        dimensions=1024,
        max_tokens=8192,
        model_specs=[None],
        to_description=lambda: {},
    )
    engine = SentenceTransformerEmbeddingModel(
        "test-rep0", "unused", family, batch_size=batch_size, batch_interval=1
    )
    engine._model = MagicMock()
    engine._model[0].config.matryoshka_dimensions = [64]
    return engine


def _wemm_omni_video(data):
    return {"video": "data:video/mp4;base64," + base64.b64encode(data).decode()}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "names",
    [
        ("cat", "bad", "dog"),
        ("clip", "bad", "cat"),
    ],
    ids=["beside-text", "beside-valid-video"],
)
async def test_wemm_omni_undecodable_video_does_not_fail_concurrent_request(
    api_client, fake_pyav, names
):
    import numpy as np

    inputs = {
        "bad": _wemm_omni_video(b"x" * 400),
        "clip": _wemm_omni_video(b"clip"),
        "cat": "a cat on a sofa",
        "dog": "a dog on a rug",
    }
    slots = {"cat": 0, "dog": 1, "clip": 2}
    names_by_text = {
        "a cat on a sofa": "cat",
        "a dog on a rug": "dog",
        "<video>": "clip",
    }
    engine = _wemm_omni_engine(batch_size=len(names))
    batches = []

    def encode(samples, *, dimension, **kwargs):
        batches.append(len(samples))
        rows = np.zeros((len(samples), dimension))
        for row, sample in zip(rows, samples):
            for item in sample["media"]:
                if not Path(item["path"]).read_bytes().startswith(b"clip"):
                    # The checkpoint's decoder chain ends here when PyAV rejects
                    # the file and the optional TorchCodec is not installed.
                    raise ModuleNotFoundError(
                        "No module named 'torchcodec'", name="torchcodec"
                    )
            text = sample["conversations"][0]["value"]
            row[slots[names_by_text[text]]] = 1
        return rows

    engine._model.encode.side_effect = encode
    responses = await _post_embedding_requests(
        api_client,
        engine,
        [{"input": inputs[name], "dimensions": 64} for name in names],
    )

    assert [response.status_code for response in responses] == [
        400 if name == "bad" else 200 for name in names
    ], [response.text for response in responses]
    for name, response in zip(names, responses):
        if name == "bad":
            detail = response.json()["detail"]
            assert detail.startswith(
                "WeMM-Embedding-Omni could not process the input: video could not "
                "be decoded: "
            )
            assert "torchcodec" not in detail
        else:
            vector = response.json()["data"][0]["embedding"]
            assert len(vector) == 64 and vector.index(1.0) == slots[name]
    # One merged attempt, then each caller alone to find the failing one.
    assert batches == [len(names)] + [1] * len(names)
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_wemm_omni_missing_decoder_for_a_decodable_video_stays_a_server_error(
    api_client, fake_pyav
):
    engine = _wemm_omni_engine(batch_size=2)
    engine._model.encode.side_effect = ModuleNotFoundError(
        "No module named 'torchcodec'", name="torchcodec"
    )
    responses = await _post_embedding_requests(
        api_client,
        engine,
        [
            {"input": _wemm_omni_video(b"clip"), "dimensions": 64},
            {"input": "a cat on a sofa", "dimensions": 64},
        ],
    )

    assert [response.status_code for response in responses] == [500, 500]
    assert {response.json()["detail"] for response in responses} == {
        "No module named 'torchcodec'"
    }
    assert api_client.api._report_error_event.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_name", ["sentence_transformers", "vllm"])
@pytest.mark.parametrize("limit", [0, 2])
async def test_openembed_truncates_assembled_text_before_rendering(
    api_client, monkeypatch, engine_name, limit
):
    engine, encoded = _openembed_batch_stub(monkeypatch, engine_name)
    text = "one two three"
    image = _openembed_test_image((14, 14))
    inputs = [
        {"text": text},
        {"content": text},
        {"messages": [{"content": [{"type": "text", "text": text}]}]},
        {
            "content": [
                {"type": "text", "text": "four"},
                {"type": "image", "image": image},
                {"type": "text", "text": "five six"},
            ]
        },
        "seven eight nine",
    ]
    (response,) = await _post_concurrently(
        api_client, engine, [inputs], truncate_prompt_tokens=limit
    )

    assert response.status_code == 200, response.text
    assert [item["index"] for item in response.json()["data"]] == list(
        range(len(inputs))
    )
    assert [
        next(item["text"] for item in content if item["type"] == "text")
        for content in encoded
    ] == (
        ["one two", "one two", "one two", "four five", "seven eight"]
        if limit
        else [""] * len(inputs)
    )
    (image_item, _) = encoded[3]
    assert image_item["type"] == "image"
    if engine_name == "sentence_transformers":
        processed_image = image_item["image"]
    else:
        assert image_item["image"] == image
        prompts = engine._model.embed.call_args.args[0]
        processed_image = prompts[3]["multi_modal_data"]["image"]
    assert processed_image.size == (14, 14)
    assert processed_image.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.asyncio
async def test_undecodable_token_ids_only_fail_their_own_request(api_client):
    engine = _TiktokenDecodingEngine()
    # 151000 is a Qwen id that cl100k_base cannot decode.
    bad, good = await _post_concurrently(
        api_client, engine, [[9906, 151000], "hello world"]
    )
    assert bad.status_code == 400, bad.text
    assert "151000" in bad.json()["detail"]
    assert good.status_code == 200, good.text
    assert json.loads(good.content)["data"][0]["embedding"] == [11.0]
    assert engine.batches == [["hello world"]]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_name", ["transformers", "sentence_transformers"])
async def test_nemotron_undecodable_token_ids_only_fail_their_own_request(
    api_client, engine_name
):
    import torch

    from ...model.embedding.core import create_embedding_model_instance

    engine = create_embedding_model_instance(
        "test",
        "Nemotron-3.5-Embed-1B-BF16",
        engine_name,
        model_format="pytorch",
        quantization="none",
        model_path="unused",
        enable_virtual_env=True,
        batch_interval=0.2,
    )
    encoder = engine._adapter if engine_name == "sentence_transformers" else engine
    encoder._encode_samples = Mock(return_value=([torch.tensor([3.0, 4.0])], [2]))
    # 151000 is a Qwen id that cl100k_base cannot decode.
    bad, good = await _post_concurrently(
        api_client, engine, [[9906, 151000], [[9906, 1917]]]
    )
    assert bad.status_code == 400, bad.text
    assert "151000" in bad.json()["detail"]
    assert good.status_code == 200, good.text
    assert json.loads(good.content)["data"][0]["embedding"] == pytest.approx([0.6, 0.8])
    # Only the valid request reaches the shared batch.
    encoder._encode_samples.assert_called_once()
    assert encoder._encode_samples.call_args.args[0] == [{"text": "Hello world"}]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tokens,truncate,status",
    [
        ([9468, 19044], 1, 200),  # cuts the emoji in the middle of its bytes
        ([9468, 19044], 2, 200),  # whole emoji
        ([9468, 19044], 0, 200),  # nothing is decoded
        ([9906, 1917, 151000], 2, 200),  # the undecodable id is cut off
        ([9906, 151000], 2, 400),
        ([9906, 9468, 1917], 3, 400),  # half an emoji between two words
        ([9906, 169, 253], 3, 200),  # ends with ED 9F, the start of a character
        ([9906, 169, 254], 3, 400),  # ends with ED A0, which no character starts with
    ],
)
async def test_token_ids_are_validated_after_truncation(
    api_client, tokens, truncate, status
):
    engine = _TiktokenDecodingEngine()
    arr, text = await _post_concurrently(
        api_client, engine, [tokens, "hello world"], truncate_prompt_tokens=truncate
    )
    assert arr.status_code == status, arr.text
    assert text.status_code == 200, text.text
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("truncate", ["2", 2.0])
@pytest.mark.parametrize(
    "value,length",
    [
        ([9906, 1917, 1917], len("Hello world")),
        ("x" * 100, 2 * _EMBEDDING_TRUNCATE_CHAR_PER_TOKEN),
    ],
    ids=["token_array", "text"],
)
async def test_truncation_uses_the_validated_integer(
    api_client, truncate, value, length
):
    # The schema accepts "2" and 2.0 as 2. Forwarding the raw JSON value
    # failed this request and every request batched with it.
    engine = _TiktokenDecodingEngine()
    truncated, other = await _post_embedding_requests(
        api_client,
        engine,
        [{"input": value, "truncate_prompt_tokens": truncate}, {"input": "other"}],
    )
    assert truncated.status_code == 200, truncated.text
    assert other.status_code == 200, other.text
    assert truncated.json()["data"][0]["embedding"] == [float(length)]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [[9906, 1917], [[9906, 1917]]])
async def test_zero_truncation_sends_empty_text_for_token_arrays(api_client, tokens):
    # truncate_prompt_tokens=0 slices a token array to []; the backend must get
    # the empty string for it, not the list.
    engine = _ListRejectingEngine()
    arr, text = await _post_concurrently(
        api_client, engine, [tokens, "hello world"], truncate_prompt_tokens=0
    )
    assert arr.status_code == 200, arr.text
    assert text.status_code == 200, text.text
    assert len(json.loads(arr.content)["data"]) == 1
    assert len(json.loads(text.content)["data"]) == 1
    # One empty string per input: the token array and the (also truncated) text.
    assert engine.batches == [["", ""]]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("text_input", ["hello world", ["hello", "world"]])
async def test_text_input_does_not_need_tiktoken(api_client, monkeypatch, text_input):
    # xinference[embedding] does not declare tiktoken; only token arrays need it.
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    (response,) = await _post_concurrently(
        api_client, _TiktokenDecodingEngine(), [text_input]
    )
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
async def test_token_array_for_text_only_engine_does_not_fail_text_request(
    api_client,
):
    engine = _TextOnlyEngine()
    flat, nested, text = await _post_concurrently(
        api_client, engine, [[9906, 1917], [[9906, 1917]], "hello world"]
    )
    assert flat.status_code == 400, flat.text
    assert nested.status_code == 400, nested.text
    assert "Token arrays are not supported" in flat.json()["detail"]
    assert text.status_code == 200, text.text
    assert engine.batches == [["hello world"]]
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,message",
    [
        ({"voice": "bad"}, "only accepts `voice`"),
        ({"speed": 1.5}, "only supports `speed=1.0`"),
        ({"response_format": "nonsense"}, "supports these response formats"),
        ({"stream": True}, "only supports non-streaming generation"),
        ({"input": ""}, "requires non-empty lyrics"),
        ({"kwargs": {"instruct": ""}}, "requires a non-empty music description"),
        ({"kwargs": {"seed": True}}, "`seed` must be"),
        ({"kwargs": {"duration": 9}}, "`duration` must be"),
        ({"kwargs": {"thinking": "yes"}}, "`thinking` must be a boolean"),
        ({"kwargs": {"thinking": True}}, "LM generation options require"),
        ({"kwargs": {"unsupported": True}}, "does not support speech parameter"),
    ],
)
async def test_ace_step_validation_returns_400(api_client, options, message):
    model = AceStepModel("test", "unused", SimpleNamespace(), device="cpu")
    model._model = object()
    model._generation_params_cls = Mock()
    model._generation_config_cls = Mock()
    model._generate_music = Mock()
    api_client.model.speech.side_effect = model.speech
    body = {"model": "test", "input": "lyrics", "voice": "default", **options}
    body["kwargs"] = json.dumps({"instruct": "piano", **body.get("kwargs", {})})
    async with api_client.client as client:
        response = await client.post("/v1/audio/speech", json=body)
    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    model._generate_music.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.fixture
def ace_step_actor(api_client):
    model = AceStepModel(
        "test", "unused", SimpleNamespace(to_description=lambda: {}), device="cpu"
    )
    model._model = object()
    model._generation_params_cls = Mock()
    model._generation_config_cls = Mock()
    model._generate_music = Mock()
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.speech.side_effect = actor.speech
    return SimpleNamespace(actor=actor, model=model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seed,message",
    [
        (True, "Seed must be an integer"),
        (False, "Seed must be an integer"),
        (1.5, "Seed must be an integer"),
        ("1", "Seed must be an integer"),
        (-2, "Seed must be -1 or between 0 and 2147483647"),
        (2**31, "Seed must be -1 or between 0 and 2147483647"),
    ],
)
async def test_ace_step_actor_invalid_seed_returns_400(
    api_client, ace_step_actor, seed, message
):
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech",
            json={
                "model": "test",
                "input": "lyrics",
                "voice": "default",
                "kwargs": json.dumps({"instruct": "piano", "seed": seed}),
            },
        )
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": message}
    ace_step_actor.model._generation_params_cls.assert_not_called()
    ace_step_actor.model._generate_music.assert_not_called()
    assert ace_step_actor.actor._serve_count == 0
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_ace_step_actor_backend_value_error_remains_500(
    api_client, ace_step_actor
):
    ace_step_actor.model._generate_music.side_effect = ValueError("backend failure")
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech",
            json={
                "model": "test",
                "input": "lyrics",
                "voice": "default",
                "kwargs": json.dumps({"instruct": "piano", "seed": 7}),
            },
        )
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": "backend failure"}
    ace_step_actor.model._generate_music.assert_called_once()
    assert ace_step_actor.actor._serve_count == 0
    api_client.api._report_error_event.assert_awaited_once_with(
        "test", "backend failure"
    )


@pytest.fixture
def vllm_audio_actor(api_client, request):
    spec = SimpleNamespace(to_description=lambda: {"model_type": "audio"})
    model_cls = VLLMOmniTTSModel if request.param == "tts" else VLLMQwen3ASRModel
    model = model_cls("test", "unused", spec)
    model._engine = SimpleNamespace(generate=Mock(), abort=AsyncMock())
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.speech.side_effect = actor.speech
    api_client.model.transcriptions.side_effect = actor.transcriptions
    return SimpleNamespace(actor=actor, model=model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vllm_audio_actor,path,options,message",
    [
        (
            "tts",
            "/v1/audio/speech",
            {"speed": 2},
            "Native Qwen3-TTS currently requires speed=1",
        ),
        (
            "asr",
            "/v1/audio/transcriptions",
            {"response_format": "invalid_format"},
            "Supported transcription formats are json and verbose_json",
        ),
        (
            "asr",
            "/v1/audio/transcriptions",
            {"kwargs": '{"unsupported": true}'},
            "Realtime vLLM ASR does not support timestamp or extra options",
        ),
    ],
    indirect=["vllm_audio_actor"],
    ids=["tts-speed", "asr-format", "asr-extra-option"],
)
async def test_vllm_audio_actor_invalid_request_returns_400(
    api_client, vllm_audio_actor, path, options, message
):
    async with api_client.client as client:
        if path.endswith("speech"):
            response = await client.post(
                path, json={"model": "test", "input": "hello", **options}
            )
        else:
            response = await client.post(
                path,
                data={"model": "test", **options},
                files={"file": ("test.wav", b"invalid audio", "audio/wav")},
            )
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": message}
    vllm_audio_actor.model._engine.generate.assert_not_called()
    assert vllm_audio_actor.actor._serve_count == 0
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("vllm_audio_actor", ["tts"], indirect=True)
async def test_vllm_tts_token_budget_exhaustion_remains_500(
    api_client, vllm_audio_actor, monkeypatch
):
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(RequestOutputKind=SimpleNamespace(DELTA="delta")),
    )
    model = vllm_audio_actor.model
    model._samples_per_token = 1
    model._config = SimpleNamespace(
        spk_id={"ryan": 0}, codec_language_id={"english": 1}, spk_is_dialect={}
    )
    model._estimate_prompt = Mock(return_value=1)
    model._engine.default_sampling_params_list = [SimpleNamespace()]

    async def generate(**kwargs):
        yield SimpleNamespace(multimodal_output={"audio": [0.1]})

    model._engine.generate.side_effect = generate
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech",
            json={
                "model": "test",
                "input": "hello",
                "response_format": "pcm",
                "kwargs": '{"max_new_tokens": 1}',
            },
        )
    message = "Speech token budget exhausted; output is incomplete"
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": message}
    model._engine.generate.assert_called_once()
    model._engine.abort.assert_awaited_once()
    assert not model._requests and vllm_audio_actor.actor._serve_count == 0
    api_client.api._report_error_event.assert_awaited_once_with("test", message)


@pytest.mark.asyncio
async def test_melo_invalid_voice_returns_400(api_client, monkeypatch):
    # Encoding is not reached for an invalid voice; no audio extras are needed.
    monkeypatch.setitem(sys.modules, "soundfile", ModuleType("soundfile"))
    model = MeloTTSModel("test", "unused", SimpleNamespace(), device="cpu")
    model._model = SimpleNamespace(
        hps=SimpleNamespace(data=SimpleNamespace(spk2id={"EN": 0})), tts_to_file=Mock()
    )
    api_client.model.speech.side_effect = model.speech
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech", json={"model": "test", "input": "hello", "voice": "bad"}
        )
    assert response.status_code == 400, response.text
    assert response.json() == {
        "detail": "Invalid voice: bad, available speakers: {'EN': 0}"
    }
    model._model.tts_to_file.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files,method",
    [
        ("/v1/video/generations", (), "text_to_video"),
        ("/v1/video/generations/image", ("image",), "image_to_video"),
        (
            "/v1/video/generations/flf",
            ("first_frame", "last_frame"),
            "firstlastframe_to_video",
        ),
    ],
)
@pytest.mark.parametrize(
    "options,message",
    [
        ({"n": 0}, "n must be at least 1"),
        ({"n": -1}, "n must be at least 1"),
        (
            {"kwargs": '{"num_inference_steps": 0}'},
            "num_inference_steps must be at least 1",
        ),
        (
            {"kwargs": '{"num_inference_steps": -1}'},
            "num_inference_steps must be at least 1",
        ),
    ],
)
@pytest.mark.parametrize("defaults", [{}, {"num_inference_steps": 0}])
async def test_minimax_h3_validation_returns_400(
    api_client, path, files, method, options, message, defaults
):
    model = DiffusersVideoModel(
        "test",
        "unused",
        SimpleNamespace(
            model_family="MiniMax-H3",
            model_ability=[],
            default_generate_config=defaults,
        ),
    )
    model._model = Mock()
    actor_method = "flf_to_video" if method == "firstlastframe_to_video" else method
    getattr(api_client.model, actor_method).side_effect = getattr(model, method)
    async with api_client.client as client:
        body = {"model": "test", "prompt": "hello", **options}
        if files:
            response = await client.post(path, data=body, files=_uploads(files))
        else:
            response = await client.post(path, json=body)
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": message}
    model._model.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files,method",
    [
        ("/v1/video/generations", (), "text_to_video"),
        ("/v1/video/generations/image", ("image",), "image_to_video"),
        (
            "/v1/video/generations/flf",
            ("first_frame", "last_frame"),
            "firstlastframe_to_video",
        ),
    ],
)
@pytest.mark.parametrize("steps", [0, -1])
async def test_minimax_h3_invalid_default_remains_500(
    api_client, path, files, method, steps
):
    model = DiffusersVideoModel(
        "test",
        "unused",
        SimpleNamespace(
            model_family="MiniMax-H3",
            model_ability=[],
            default_generate_config={"num_inference_steps": steps},
        ),
    )
    model._model = Mock()
    actor_method = "flf_to_video" if method == "firstlastframe_to_video" else method
    getattr(api_client.model, actor_method).side_effect = getattr(model, method)
    async with api_client.client as client:
        body = {"model": "test", "prompt": "hello"}
        if files:
            response = await client.post(path, data=body, files=_uploads(files))
        else:
            response = await client.post(path, json=body)
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": "num_inference_steps must be at least 1"}
    model._model.assert_not_called()
    api_client.api._report_error_event.assert_awaited_once_with(
        "test", "num_inference_steps must be at least 1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files,method",
    [
        ("/v1/video/generations", (), "text_to_video"),
        ("/v1/video/generations/image", ("image",), "image_to_video"),
        (
            "/v1/video/generations/flf",
            ("first_frame", "last_frame"),
            "firstlastframe_to_video",
        ),
    ],
)
async def test_unsupported_video_response_format_is_rejected_before_generation(
    api_client, path, files, method
):
    model = DiffusersVideoModel(
        "test",
        "unused",
        SimpleNamespace(
            model_family="CogVideoX", model_ability=[], default_generate_config={}
        ),
    )
    model._model = Mock()
    actor_method = "flf_to_video" if method == "firstlastframe_to_video" else method
    getattr(api_client.model, actor_method).side_effect = getattr(model, method)
    async with api_client.client as client:
        body = {
            "model": "test",
            "prompt": "hello",
            "kwargs": '{"response_format": "mp4"}',
        }
        if files:
            response = await client.post(path, data=body, files=_uploads(files))
        else:
            response = await client.post(path, json=body)
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "Unsupported response format: mp4"}
    model._model.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_and_mlx_video_reject_unsupported_response_format():
    from ...model.video.mlx_video import MLXVideoModel
    from ...model.video.native import _NativeVideoModel

    with pytest.raises(InvalidModelRequestError, match="Unsupported response format"):
        await _NativeVideoModel.text_to_video(
            object.__new__(_NativeVideoModel), "hello", response_format="mp4"
        )
    with pytest.raises(InvalidModelRequestError, match="Unsupported response format"):
        MLXVideoModel._generate(
            object.__new__(MLXVideoModel), "hello", 1, None, "mp4", None, None, {}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", [[], {}, "gif"])
@pytest.mark.parametrize(
    "path,files,method",
    [
        ("/v1/video/generations", (), "text_to_video"),
        ("/v1/video/generations/image", ("image",), "image_to_video"),
    ],
)
async def test_phai_m1_unsupported_response_format_returns_400(
    api_client, monkeypatch, path, files, method, response_format
):
    from pathlib import Path

    from ...model.utils import flatten_model_src
    from ...model.video.core import VideoModelFamilyV2
    from ...model.video.ltx2 import LTX2VideoModel

    _install_ltx_request_test_modules(monkeypatch)
    with open(
        Path(__file__).parents[2] / "model" / "video" / "models" / "Phai-M1-dev.json",
        encoding="utf-8",
    ) as spec_file:
        raw_spec = json.load(spec_file)[0]
    spec = VideoModelFamilyV2(**flatten_model_src(raw_spec)[0])
    model = LTX2VideoModel("phai-test", "/tmp/phai-m1", spec)
    pipeline = model._model = Mock(_execution_device="cpu")
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._get_progress_tracker_ref = AsyncMock()
    getattr(api_client.model, method).side_effect = getattr(actor, method)

    body = {
        "model": "test",
        "prompt": "hello",
        "kwargs": json.dumps({"response_format": response_format}),
    }
    async with api_client.client as client:
        if files:
            response = await client.post(path, data=body, files=_uploads(files))
        else:
            response = await client.post(path, json=body)
    assert response.status_code == 400, response.text
    assert response.json() == {
        "detail": f"Unsupported response format: {response_format}"
    }
    pipeline.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


_SEED_RANGE = "Seed must be -1 or between 0 and 2147483647"


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["CogVideoX", "MiniMax-H3"])
@pytest.mark.parametrize(
    "seed,message",
    [
        (2**31, _SEED_RANGE),
        (-2, _SEED_RANGE),
        ("42", "Seed must be an integer"),
        (True, "Seed must be an integer"),
        (1.5, "Seed must be an integer"),
    ],
)
async def test_invalid_request_video_seed_returns_400(
    api_client, family, seed, message
):
    model = DiffusersVideoModel(
        "test",
        "unused",
        SimpleNamespace(
            model_family=family, model_ability=[], default_generate_config={}
        ),
    )
    model._model = Mock()
    api_client.model.text_to_video.side_effect = model.text_to_video
    async with api_client.client as client:
        response = await client.post(
            "/v1/video/generations",
            json={
                "model": "test",
                "prompt": "hello",
                "kwargs": json.dumps({"seed": seed}),
            },
        )
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": message}
    model._model.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["CogVideoX", "MiniMax-H3"])
async def test_invalid_default_video_seed_remains_500(api_client, family):
    model = DiffusersVideoModel(
        "test",
        "unused",
        SimpleNamespace(
            model_family=family,
            model_ability=[],
            default_generate_config={"seed": 2**31},
        ),
    )
    model._model = Mock()
    api_client.model.text_to_video.side_effect = model.text_to_video
    async with api_client.client as client:
        response = await client.post(
            "/v1/video/generations", json={"model": "test", "prompt": "hello"}
        )
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": _SEED_RANGE}
    model._model.assert_not_called()
    api_client.api._report_error_event.assert_awaited_once_with("test", _SEED_RANGE)


@pytest.fixture
def ltx_video(api_client, monkeypatch, model_name):
    _install_ltx_request_test_modules(monkeypatch)
    model = _model(model_name)
    pipeline = model._model = Mock(_execution_device="cpu")
    result = VideoList(created=0, data=[Video(url="test.mp4", b64_json=None)])
    encode = Mock(return_value=result)
    monkeypatch.setattr(model, "_output_to_audio_video", encode)

    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._get_progress_tracker_ref = AsyncMock()
    for method in ("text_to_video", "image_to_video", "flf_to_video"):
        getattr(api_client.model, method).side_effect = getattr(actor, method)
    return model, pipeline, encode


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["LTX-2.5", "LTX-2.5-Dev"])
@pytest.mark.parametrize(
    "prompt,options,message",
    [
        ("hello", {"width": 1000}, "width must be divisible by 32"),
        ("hello", {"num_frames": 100}, "num_frames must satisfy num_frames % 8 == 1"),
        ("hello", {"fps": 24.5}, "fps/frame_rate must be an integer"),
        ("hello", {"response_format": "gif"}, "Unsupported response format: gif"),
        ("hello", {"response_format": []}, "Unsupported response format: []"),
        (
            "hello",
            {"negative_prompt": ["a", "b"]},
            "negative_prompt list must have the same length as prompt",
        ),
        (
            "hello",
            {"negative_prompt": {}},
            "negative_prompt must be a string or a list of strings",
        ),
        (
            "hello",
            {"negative_prompt": [1]},
            "negative_prompt list must contain strings",
        ),
        ([], {}, "prompt list must contain strings"),
        (
            ["one", "two"],
            {"num_frames": None},
            "automatic duration only supports one prompt at a time",
        ),
    ],
)
async def test_ltx_json_validation_returns_400(
    api_client, ltx_video, prompt, options, message
):
    _, pipeline, encode = ltx_video
    path = "/v1/video/generations"
    async with api_client.client as client:
        control = await client.post(
            path,
            json={
                "model": "test",
                "prompt": ["one", "two"],
                "kwargs": '{"num_frames": 9, "negative_prompt": null}',
            },
        )
        assert control.status_code == 200, control.text
        assert control.json()["data"][0]["url"] == "test.mp4"
        assert pipeline.call_args.kwargs["prompt"] == ["one", "two"]
        assert pipeline.call_args.kwargs["num_frames"] == 9
        assert isinstance(pipeline.call_args.kwargs["negative_prompt"], str)
        pipeline.reset_mock()
        encode.reset_mock()
        response = await client.post(
            path,
            json={"model": "test", "prompt": prompt, "kwargs": json.dumps(options)},
        )
    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    pipeline.assert_not_called()
    encode.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["LTX-2.5", "LTX-2.5-Dev"])
@pytest.mark.parametrize(
    "mode,files,option,value,message",
    [
        ("image", ("image",), "condition_strength", 2, "between 0 and 1"),
        ("image", ("image",), "condition_strength", "bad", "between 0 and 1"),
        ("image", ("image",), "condition_strength", None, "between 0 and 1"),
        ("image", ("image",), "image_crf", 100, "integer between 0 and 51"),
        (
            "flf",
            ("first_frame", "last_frame"),
            "first_frame_strength",
            -1,
            "between 0 and 1",
        ),
        (
            "flf",
            ("first_frame", "last_frame"),
            "last_frame_strength",
            [],
            "between 0 and 1",
        ),
        (
            "flf",
            ("first_frame", "last_frame"),
            "image_crf",
            True,
            "integer between 0 and 51",
        ),
    ],
)
async def test_ltx_multipart_validation_returns_400(
    api_client, ltx_video, mode, files, option, value, message
):
    _, pipeline, encode = ltx_video
    path = f"/v1/video/generations/{mode}"
    valid_options = {"image_crf": 0}
    if mode == "image":
        valid_options["condition_strength"] = 0
    else:
        valid_options.update(first_frame_strength=0, last_frame_strength=0)
    async with api_client.client as client:
        control = await client.post(
            path,
            data={"model": "test", "kwargs": json.dumps(valid_options)},
            files=_uploads(files),
        )
        assert control.status_code == 200, control.text
        assert control.json()["data"][0]["url"] == "test.mp4"
        assert pipeline.call_args.kwargs["prompt"] == ""
        conditions = pipeline.call_args.kwargs["conditions"]
        assert len(conditions) == len(files)
        assert all(condition.strength == condition.crf == 0 for condition in conditions)
        pipeline.reset_mock()
        encode.reset_mock()
        response = await client.post(
            path,
            data={"model": "test", "kwargs": json.dumps({option: value})},
            files=_uploads(files),
        )
    assert response.status_code == 400, response.text
    assert f"{option} must be" in response.json()["detail"]
    assert message in response.json()["detail"]
    pipeline.assert_not_called()
    encode.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name,option,invalid,valid,message",
    [
        ("LTX-2.5", "width", 1000, 992, "width must be divisible by 32"),
        ("LTX-2.5", "frame_rate", 24.5, 25, "fps/frame_rate must be an integer"),
        ("LTX-2.5", "frame_rate", -(10**400), 25, "too large to convert to float"),
        ("LTX-2.5-Dev", "min_seconds", 10**400, 1, "too large to convert to float"),
        ("LTX-2.5-Dev", "guidance_scale", 10**400, 1, "too large to convert to float"),
        ("LTX-2.5", "sigmas", [1, 0], DISTILLED_SIGMAS, "official fixed schedule"),
        (
            "LTX-2.5-Dev",
            "num_inference_steps",
            0,
            10,
            "num_inference_steps must be a positive integer",
        ),
        (
            "LTX-2.5-Dev",
            "negative_prompt",
            ["a", "b"],
            "a",
            "negative_prompt list must have the same length as prompt",
        ),
    ],
)
async def test_ltx_request_and_default_errors_are_distinct(
    api_client, ltx_video, option, invalid, valid, message
):
    model, pipeline, _ = ltx_video
    model._model_spec.default_generate_config[option] = invalid
    path = "/v1/video/generations"
    # An FPS alias has lower precedence than a configured frame_rate.
    body = {"model": "test", "prompt": "hello", "kwargs": '{"fps": 24}'}

    async with api_client.client as client:
        response = await client.post(path, json=body)
        assert response.status_code == 500, response.text
        assert message in response.json()["detail"]
        pipeline.assert_not_called()
        api_client.api._report_error_event.assert_awaited_once()
        api_client.api._report_error_event.reset_mock()

        body["kwargs"] = json.dumps({"fps": 24, option: valid})
        control = await client.post(path, json=body)
        assert control.status_code == 200, control.text
        assert pipeline.call_args.kwargs[option] == valid
        pipeline.reset_mock()

        body["kwargs"] = json.dumps({"fps": 24, option: invalid})
        response = await client.post(path, json=body)
    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    pipeline.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["LTX-2.5", "LTX-2.5-Dev"])
@pytest.mark.parametrize(
    "invalid_seed,valid_seed",
    [(-(2**63) - 1, -(2**63)), (2**64, 2**64 - 1)],
    ids=["below-minimum", "above-maximum"],
)
async def test_ltx_seed_range(
    api_client, ltx_video, invalid_seed: int, valid_seed: int
) -> None:
    model, pipeline, encode = ltx_video
    model._model_spec.default_generate_config["seed"] = invalid_seed
    path = "/v1/video/generations"
    body = {"model": "test", "prompt": "hello"}
    async with api_client.client as client:
        response = await client.post(path, json=body)
        assert response.status_code == 500, response.text
        pipeline.assert_not_called()
        encode.assert_not_called()
        api_client.api._report_error_event.assert_awaited_once()
        api_client.api._report_error_event.reset_mock()

        control = await client.post(
            path, json={**body, "kwargs": json.dumps({"seed": valid_seed})}
        )
        assert control.status_code == 200, control.text
        pipeline.assert_called_once()
        generator = pipeline.call_args.kwargs["generator"]
        assert generator.initial_seed() == valid_seed % (2**64)
        pipeline.reset_mock()
        encode.reset_mock()

        response = await client.post(
            path, json={**body, "kwargs": json.dumps({"seed": invalid_seed})}
        )
    assert response.status_code == 400, response.text
    assert "seed must be between" in response.json()["detail"]
    pipeline.assert_not_called()
    encode.assert_not_called()
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["LTX-2.5", "LTX-2.5-Dev"])
async def test_ltx_request_validation_preserves_backend_errors(api_client, ltx_video):
    model, pipeline, encode = ltx_video
    path = "/v1/video/generations"
    body = {"model": "test", "prompt": "hello"}
    async with api_client.client as client:
        model._model = None
        response = await client.post(path, json=body)
        assert response.status_code == 500, response.text
        assert response.json() == {"detail": "LTX-2.5 model is not loaded"}
        model._model = pipeline

        for backend, message in (
            (pipeline, "Diffusers pipeline failed"),
            (encode, "Video encoder failed"),
        ):
            backend.side_effect = ValueError(message)
            response = await client.post(path, json=body)
            assert response.status_code == 500, response.text
            assert response.json() == {"detail": message}
            backend.side_effect = None
        assert api_client.api._report_error_event.await_count == 3
        api_client.api._report_error_event.reset_mock()

        response = await client.post(path, json={**body, "kwargs": '{"width": 0}'})
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "LTX-2.5 width must be a positive integer"}
    api_client.api._report_error_event.assert_not_awaited()


class _ValidatingSpeechActor(xo.StatelessActor):
    async def speech(self, **kwargs):
        AceStepModel._validate_request(
            input=kwargs["input"],
            instruct="piano",
            voice=kwargs["voice"],
            response_format=kwargs["response_format"],
            speed=kwargs["speed"],
            stream=kwargs["stream"],
            seed=-1,
            duration=60,
        )


@pytest.mark.asyncio
async def test_model_validation_message_survives_actor_boundary(api_client):
    pool = await asyncio.wait_for(
        xo.create_actor_pool(f"127.0.0.1:{xo.utils.get_next_port()}", n_process=1),
        timeout=60,
    )
    async with pool:
        actor = await asyncio.wait_for(
            xo.create_actor(
                _ValidatingSpeechActor,
                address=pool.external_address,
                allocate_strategy=xo.allocate_strategy.ProcessIndex(1),
                uid="validating-speech-model",
            ),
            timeout=60,
        )
        api_client.require_model.return_value = actor
        async with api_client.client as client:
            response = await client.post(
                "/v1/audio/speech",
                json={"model": "test", "input": "lyrics", "voice": "bad"},
            )
        assert response.status_code == 400, response.text
        assert response.json() == {
            "detail": (
                "ACE-Step 1.5 only accepts `voice` as null, an empty string, or 'default'."
            )
        }
        api_client.api._report_error_event.assert_not_awaited()


REQUEST_ID_KWARGS = json.dumps({"request_id": "r"})
# (path, handler, model method, request body, where the conflict is raised)
BOTH = ("api_abort_block", "model_duplicate")
REQUEST_ID_ROUTES = [
    (
        "/v1/images/generations",
        "create_images",
        "text_to_image",
        {"json": {"model": "test", "prompt": "p", "kwargs": REQUEST_ID_KWARGS}},
        BOTH,
    ),
    (
        "/v1/images/variations",
        "create_variations",
        "image_to_image",
        {
            "files": _uploads(["image"]),
            "data": {"model": "test", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        "/v1/images/inpainting",
        "create_inpainting",
        "inpainting",
        {
            "files": _uploads(["image", "mask_image"]),
            "data": {"model": "test", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        "/v1/images/ocr",
        "create_ocr",
        "ocr",
        {
            "files": _uploads(["image"]),
            "data": {"model": "test", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        "/v1/images/docanalyze",
        "create_doc_analyze",
        "docanalyze",
        {
            "files": _uploads(["file"]),
            "data": {"model": "test", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        "/v1/images/edits",
        "create_image_edits",
        "image_to_image",
        {
            "files": _uploads(["image"]),
            "data": {"model": "test", "prompt": "p", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        # This API instance's own admission runs before the event stream
        # starts; a replica-side conflict is covered by the test below.
        "/v1/images/edits",
        "create_image_edits",
        "image_to_image",
        {
            "files": _uploads(["image"]),
            "data": {
                "model": "test",
                "prompt": "p",
                "stream": "true",
                "kwargs": REQUEST_ID_KWARGS,
            },
        },
        ("api_abort_block",),
    ),
    (
        "/v1/video/generations",
        "create_videos",
        "text_to_video",
        {"json": {"model": "test", "prompt": "p", "kwargs": REQUEST_ID_KWARGS}},
        BOTH,
    ),
    (
        "/v1/video/generations/image",
        "create_videos_from_images",
        "image_to_video",
        {
            "files": _uploads(["image"]),
            "data": {"model": "test", "prompt": "p", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        "/v1/video/generations/flf",
        "create_videos_from_first_last_frame",
        "flf_to_video",
        {
            "files": _uploads(["first_frame", "last_frame"]),
            "data": {"model": "test", "prompt": "p", "kwargs": REQUEST_ID_KWARGS},
        },
        BOTH,
    ),
    (
        "/v1/worlds/generations",
        "create_world",
        "world_generate",
        {"json": {"model": "test", "prompt": "p", "extra_body": {"request_id": "r"}}},
        BOTH,
    ),
    (
        "/sdapi/v1/txt2img",
        "sdapi_txt2img",
        "txt2img",
        {"json": {"model": "test", "kwargs": REQUEST_ID_KWARGS}},
        ("model_duplicate",),
    ),
    (
        "/sdapi/v1/img2img",
        "sdapi_img2img",
        "img2img",
        {"json": {"model": "test", "init_images": ["x"], "kwargs": REQUEST_ID_KWARGS}},
        ("model_duplicate",),
    ),
]


def _actor_conflict(message):
    from xoscar.serialization import deserialize, serialize
    from xoscar.utils import wrap_exception

    from ...core.exceptions import RequestIdConflictError

    # Exercise xoscar's reducer and diagnostic wrapper, as a remote replica does.
    error = RequestIdConflictError(message)
    return deserialize(
        *serialize(wrap_exception(error, message=f"[address=w:1, pid=2] {message}"))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,handler,method,body,admission",
    [
        pytest.param(
            *route[:4],
            admission,
            id=f"{route[1]}{'-stream' if 'stream' in str(route[3]) else ''}-{admission}",
        )
        for route in REQUEST_ID_ROUTES
        for admission in route[4]
    ],
)
async def test_media_request_id_conflict_returns_409(
    caplog, path, handler, method, body, admission
):
    import logging

    from ...core.utils import CancelMixin
    from .. import model_request_logging

    model = SimpleNamespace(uid=b"test-rep0")
    detail = "Duplicate request id: r"
    setattr(model, method, AsyncMock(side_effect=_actor_conflict(detail)))
    api = object.__new__(RESTfulAPI)
    CancelMixin.__init__(api)
    api._advanced_auth_service = None
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._report_error_event = AsyncMock()
    api._get_supervisor_ref = AsyncMock()
    supervisor = api._get_supervisor_ref.return_value
    supervisor.describe_model = AsyncMock(return_value={"model_name": "test"})
    if admission == "api_abort_block":
        api._cancel_running_task("r", 30)
        detail = "The request has been aborted: r"
    # Served through the logging route class, as the real routers are.
    app = _logging_app(path, getattr(api, handler))
    caplog.set_level(logging.WARNING, logger=model_request_logging.logger.name)
    try:
        with patch(
            "xinference.api.restful_api.require_model",
            AsyncMock(return_value=model),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
            ) as client:
                response = await client.post(path, **body)
        assert response.status_code == 409, response.text
        assert response.json() == {"detail": detail}
        # The rejection log names the check, as on the chat and completion routes.
        rejections = [
            record.getMessage()
            for record in caplog.records
            if record.name == model_request_logging.logger.name
            and record.getMessage().startswith("Inference request rejected:")
        ]
        assert len(rejections) == 1, rejections
        assert " status=409 " in f"{rejections[0]} "
        assert " reason=request_id_conflict " in f"{rejections[0]} "
        api._report_error_event.assert_not_awaited()
        assert getattr(model, method).await_count == (admission != "api_abort_block")
    finally:
        blocks = [
            task
            for task in api._running_tasks.values()
            if task.get_name() == api._CANCEL_TASK_NAME
        ]
        for task in blocks:
            task.cancel()
        await asyncio.gather(*blocks, return_exceptions=True)


@pytest.mark.asyncio
async def test_streamed_image_edit_reports_replica_request_id_conflict(monkeypatch):
    """A shared replica can reject the request_id after the SSE headers are sent."""
    from ...core.utils import CancelMixin
    from .. import restful_api as restful_api_module
    from ..streaming_outcome import FailureOrigin

    model = SimpleNamespace(uid=b"test-rep0")
    # This API instance has no active request "r"; the replica raises, as it
    # does when another API instance is running the same request_id.
    model.image_to_image = AsyncMock(
        side_effect=_actor_conflict("Duplicate request id: r")
    )
    api = object.__new__(RESTfulAPI)
    CancelMixin.__init__(api)
    api._advanced_auth_service = None
    api._set_trace_model = Mock()
    api._set_trace_model_type = Mock()
    api._check_model_access = Mock()
    api._report_error_event = AsyncMock()
    api._get_supervisor_ref = AsyncMock()
    supervisor = api._get_supervisor_ref.return_value
    supervisor.describe_model = AsyncMock(return_value={"model_name": "test"})
    report = Mock(wraps=restful_api_module.report_stream_failure)
    monkeypatch.setattr(restful_api_module, "report_stream_failure", report)
    app = _logging_app("/v1/images/edits", api.create_image_edits)
    with patch(
        "xinference.api.restful_api.require_model",
        AsyncMock(return_value=model),
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/images/edits",
                files=_uploads(["image"]),
                data={
                    "model": "test",
                    "prompt": "p",
                    "stream": "true",
                    "kwargs": REQUEST_ID_KWARGS,
                },
            )

    assert response.status_code == 200, response.text
    model.image_to_image.assert_awaited_once()
    error_events = [
        json.loads(line[len("data: ") :])
        for event in response.text.split("\r\n\r\n")
        if event.startswith("event: error")
        for line in event.split("\r\n")
        if line.startswith("data: ")
    ]
    assert len(error_events) == 1, response.text
    assert error_events[0]["type"] == "request_id_conflict"
    # The client message, without xoscar's "[address=..., pid=...]" prefix.
    assert error_events[0]["error"] == "Duplicate request id: r"
    report.assert_called_once()
    assert report.call_args.args[2] is FailureOrigin.CLIENT
    api._report_error_event.assert_not_awaited()


def _audio_spec(model_family: str) -> AudioModelFamilyV2:
    return AudioModelFamilyV2(
        version=2,
        model_family=model_family,
        model_name="test",
        model_id="test/test",
        multilingual=True,
    )


def _whisper_without_translation():
    model = object.__new__(WhisperModel)
    model._model_spec = SimpleNamespace(
        model_name="whisper-tiny.en", multilingual=False
    )
    return model, "Model whisper-tiny.en is not suitable for translations."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_model",
    [
        lambda: (
            object.__new__(FunASRModel),
            "FunASR does not support translations API",
        ),
        lambda: (
            object.__new__(Qwen3ASRModel),
            "Qwen3-ASR does not support translations API",
        ),
        lambda: (
            object.__new__(FireRedASR2Model),
            "FireRedASR2 does not support translations.",
        ),
        lambda: (
            object.__new__(MLXAudioSTTModel),
            "This mlx-audio model does not support translations API",
        ),
        lambda: (
            object.__new__(VLLMMossTranscribeDiarizeModel),
            "MOSS-Transcribe-Diarize does not support translations API.",
        ),
        _whisper_without_translation,
        # Adapters without a translations method: the actor rejects the request.
        lambda: (
            VLLMQwen3ASRAudioModel("test", "unused", _audio_spec("qwen3_asr")),
            "Model test does not support translations.",
        ),
        lambda: (
            MossTranscribeDiarizeModel(
                "test", "unused", _audio_spec("moss_transcribe_diarize")
            ),
            "Model test does not support translations.",
        ),
    ],
    ids=[
        "funasr",
        "qwen3-asr",
        "fireredasr2",
        "mlx-audio",
        "moss",
        "whisper",
        "vllm-qwen3-asr-adapter",
        "moss-transformers",
    ],
)
async def test_translations_unsupported_by_model_returns_400(api_client, make_model):
    model, message = make_model()
    model.model_family = SimpleNamespace(to_description=lambda: {"model_type": "audio"})
    actor = ModelActor("test:123", "test:345", model, "test-rep0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    api_client.model.translations.side_effect = actor.translations

    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/translations",
            data={"model": "test"},
            files={"file": ("test.wav", b"audio", "audio/wav")},
        )

    assert response.status_code == 400, response.text
    assert response.json() == {"detail": message}
    api_client.api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("speed", [True, False, 0, -1, "nan", "inf", "bad", 10**400])
async def test_invalid_speech_speed_before_lookup(api_client, speed):
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech", json={"model": "test", "input": "hello", "speed": speed}
        )
    _assert_client_error(response, api_client)
    assert "speed" in response.json()["detail"]
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"speed": None}])
async def test_speech_defaults_omitted_or_null_speed(api_client, options):
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech", json={"model": "test", "input": "hello", **options}
        )
    assert response.status_code == 200, response.text
    api_client.model.speech.assert_awaited_once()
    assert api_client.model.speech.await_args.kwargs["speed"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"response_format": None}])
async def test_speech_defaults_omitted_or_null_response_format(api_client, options):
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech", json={"model": "test", "input": "hello", **options}
        )
    assert response.status_code == 200, response.text
    api_client.model.speech.assert_awaited_once()
    assert api_client.model.speech.await_args.kwargs["response_format"] == "mp3"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,fmt",
    [
        ({"instruct": "piano", "cot": True}, "wav"),
        ({"kwargs": '{"instruct":"piano","cot":true}', "response_format": None}, "wav"),
        (
            {"instruct": "piano", "kwargs": '{"cot":true}', "response_format": "mp3"},
            "mp3",
        ),
    ],
)
async def test_groovamusic_speech_options_by_replica(api_client, options, fmt):
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {"model_family": "groovamusic"}
    body = {"model": "test", "input": "[verse]\n明月", **options}
    async with api_client.client as client:
        response = await client.post("/v1/audio/speech", json=body)
    assert response.status_code == 200, response.text
    supervisor.describe_model.assert_awaited_once_with(
        "test", selected_replica_uid="test-rep0"
    )
    call = api_client.model.speech.await_args.kwargs
    assert call["instruct"] == "piano" and call["cot"] is True
    assert call["response_format"] == fmt
    assert (
        response.headers["content-type"]
        == {"wav": "audio/wav", "mp3": "audio/mpeg"}[fmt]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"kwargs": '{"instruct":"jazz"}'},
        {"kwargs": '{"cot":true}', "cot": False},
        {"kwargs": '{"response_format":"wav"}'},
        {"input": 123},
        {"stream": "false"},
    ],
)
async def test_groovamusic_speech_rejects_invalid_fields(api_client, options):
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model.return_value = {"model_family": "groovamusic"}
    body = {"model": "test", "input": "lyrics", "instruct": "folk", **options}
    async with api_client.client as client:
        response = await client.post("/v1/audio/speech", json=body)
    _assert_client_error(response, api_client)


@pytest.mark.asyncio
@pytest.mark.parametrize("speed", ["0", "-1", "nan", "1e999", "true", "1.25"])
async def test_multipart_speech_speed(api_client, speed):
    async with api_client.client as client:
        response = await client.post(
            "/v1/audio/speech",
            data={"model": "test", "input": "hello", "speed": speed},
            files={"prompt_speech": ("reference.wav", b"audio")},
        )
    if speed == "1.25":
        assert response.status_code == 200
        assert api_client.model.speech.await_args.kwargs["speed"] == 1.25
    else:
        _assert_client_error(response, api_client)
        assert "speed" in response.json()["detail"]
        api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files",
    [
        ("/v1/images/variations", ("image",)),
        ("/v1/images/inpainting", ("image", "mask_image")),
        ("/v1/images/edits", ("image",)),
        ("/v1/video/generations/image", ("image",)),
        ("/v1/video/generations/flf", ("first_frame", "last_frame")),
    ],
)
@pytest.mark.parametrize("n", ["0", "-1"])
async def test_invalid_multipart_media_count_before_lookup(api_client, path, files, n):
    async with api_client.client as client:
        response = await client.post(
            path,
            data={"model": "test", "prompt": "hello", "n": n},
            files=_uploads(files),
        )
    _assert_client_error(response, api_client)
    assert "n must" in response.json()["detail"]
    api_client.require_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["generations", "edits"])
async def test_diffusers_request_seeds(api_client, operation):
    call_model = _stub_diffusers_model(api_client)

    async def post(seed):
        body = {
            "model": "test",
            "prompt": "a fox",
            "size": "512x512",
            "kwargs": json.dumps({"seed": seed}),
        }
        path = f"/v1/images/{operation}"
        if operation == "generations":
            return await client.post(path, json=body)
        return await client.post(path, data=body, files=_uploads(("image",)))

    async with api_client.client as client:
        for seed in ("bad", True, 1.5, 2**64, -(2**63) - 1, [-5], [1, 2]):
            response = await post(seed)
            assert response.status_code == 400, response.text
            assert "seed" in response.json()["detail"].lower()
        call_model.assert_not_called()
        for seed in (-2, 2**64 - 1, [7]):
            response = await post(seed)
            assert response.status_code == 200, response.text
            assert call_model.call_args.kwargs["seed"] == seed


@pytest.mark.asyncio
async def test_diffusers_invalid_default_seed_remains_500(api_client):
    from ...model.image.utils import resolve_image_seed_list

    call_model = _stub_diffusers_model(api_client, defaults={"seed": [-5]})
    call_model.side_effect = lambda *args, **kwargs: resolve_image_seed_list(
        kwargs["seed"], 1
    )
    async with api_client.client as client:
        response = await client.post(
            "/v1/images/generations", json={"model": "test", "prompt": "a fox"}
        )
    assert response.status_code == 500
    call_model.assert_called_once()
    api_client.api._report_error_event.assert_awaited_once()


def _undecodable_image(kind):
    if kind == "garbage":
        return b"not an image"
    # Pillow accepts the header of these and fails only when decoding pixels.
    fmt, mode = {"truncated_jpeg": ("JPEG", "RGB"), "truncated_png": ("PNG", "RGBA")}[
        kind
    ]
    pixels = bytes(i * 7 % 256 for i in range(64 * 64 * len(mode)))
    buf = io.BytesIO()
    Image.frombytes(mode, (64, 64), pixels).save(buf, format=fmt)
    data = buf.getvalue()
    return data[: len(data) // 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files,extra",
    [
        ("/v1/images/variations", ("image",), {}),
        ("/v1/images/inpainting", ("image", "mask_image"), {}),
        ("/v1/images/inpainting", ("mask_image", "image"), {}),
        ("/v1/images/edits", ("image",), {}),
        ("/v1/images/edits", ("image",), {"stream": "true"}),
        ("/v1/images/edits", ("mask", "image"), {}),
        ("/v1/images/edits", ("mask", "image"), {"stream": "true"}),
        ("/v1/images/ocr", ("image",), {}),
        ("/v1/video/generations/image", ("image",), {}),
        ("/v1/video/generations/flf", ("first_frame", "last_frame"), {}),
        ("/v1/video/generations/flf", ("last_frame", "first_frame"), {}),
    ],
)
@pytest.mark.parametrize("bad", ["garbage", "truncated_jpeg", "truncated_png"])
async def test_undecodable_image_upload_returns_400(
    api_client, path, files, extra, bad
):
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model = AsyncMock(return_value={"model_name": "test"})
    # The first named upload is bad; the others are valid PNGs.
    uploads = _uploads(files)
    uploads[0] = (files[0], ("bad.png", _undecodable_image(bad), "image/png"))
    async with api_client.client as client:
        response = await client.post(
            path,
            data={"model": "test", "prompt": "p", **extra},
            files=uploads,
        )
    _assert_client_error(response, api_client)
    assert response.json()["detail"] == f"{files[0]} must be a valid image file"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,files,method",
    [
        ("/v1/images/variations", ("image",), "image_to_image"),
        ("/v1/images/inpainting", ("image", "mask_image"), "inpainting"),
        ("/v1/images/edits", ("image",), "image_to_image"),
        ("/v1/images/edits", ("image", "mask"), "inpainting"),
        ("/v1/images/ocr", ("image",), "ocr"),
        ("/v1/video/generations/image", ("image",), "image_to_video"),
        (
            "/v1/video/generations/flf",
            ("first_frame", "last_frame"),
            "flf_to_video",
        ),
    ],
)
async def test_uploaded_photos_reach_the_model_upright(api_client, path, files, method):
    supervisor = api_client.api._get_supervisor_ref.return_value
    supervisor.describe_model = AsyncMock(return_value={"model_name": "test"})
    # A phone stores a portrait photo as landscape pixels plus an EXIF tag.
    exif = Image.Exif()
    exif[0x0112] = 6
    photo = io.BytesIO()
    Image.new("RGB", (4, 2)).save(photo, format="JPEG", exif=exif)
    sizes = []

    async def record(*args, **kwargs):
        sizes.extend(v.size for v in kwargs.values() if isinstance(v, Image.Image))
        return b'{"data": []}'

    getattr(api_client.model, method).side_effect = record
    async with api_client.client as client:
        response = await client.post(
            path,
            data={"model": "test", "prompt": "p"},
            files=[(name, ("a.jpg", photo.getvalue(), "image/jpeg")) for name in files],
        )
    assert response.status_code == 200, response.text
    assert sizes == [(2, 4)] * len(files)
