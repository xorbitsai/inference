# Copyright 2022-2026 Xinference Holdings Pte. Ltd

# CI: linux

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from fastapi import APIRouter, FastAPI
from httpx import ASGITransport, AsyncClient

from .....api.restful_api import RESTfulAPI
from .....api.routers import embeddings
from .....core.exceptions import InvalidModelRequestError
from ...core import EmbeddingModelFamilyV2, TransformersEmbeddingSpecV1
from ..core import SentenceTransformerEmbeddingModel, _get_sentence_batch_ranges


def _vector(text):
    return [float(len(text)), float(sum(map(ord, text)) % 101), 1.0]


class _Encoder:
    device = torch.device("cpu")
    prompts: dict[str, str] = {}
    default_prompt_name = None
    truncate_dim = None

    def __init__(self):
        self.batches = []

    def eval(self):
        pass

    def tokenize(self, sentences):
        self.batches.append(sentences)
        lengths = [len(text) + 2 for text in sentences]
        mask = torch.zeros((len(sentences), max(lengths)), dtype=torch.long)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        return {
            "attention_mask": mask,
            "sentence_embedding": torch.tensor([_vector(s) for s in sentences]),
            "token_embeddings": mask.float().unsqueeze(-1),
        }

    def forward(self, features, **kwargs):
        return features


def _make_model(monkeypatch, abilities=None):
    family = EmbeddingModelFamilyV2(
        version=2,
        model_name="test-length-batching",
        dimensions=3,
        max_tokens=8192,
        language=["en"],
        model_ability=abilities or [],
        model_specs=[
            TransformersEmbeddingSpecV1(
                model_format="pytorch", model_id="test/test", quantization="none"
            )
        ],
    )
    model = SentenceTransformerEmbeddingModel("test", "/unused", family)
    model._model = _Encoder()
    monkeypatch.setattr(model, "_clean_cache_if_needed", lambda _: None)
    return model


@pytest.mark.parametrize("batch_size", [1, 8, 32])
def test_length_batches_reduce_padding_and_preserve_order_and_usage(
    monkeypatch, batch_size
):
    model = _make_model(monkeypatch)
    texts = [f"{i:02d}" + "x" * (510 if i % 8 == 0 else 30) for i in range(32)]
    result = model._create_embedding(
        texts, batch_size=batch_size, show_progress_bar=False
    )
    expected = torch.nn.functional.normalize(torch.tensor([_vector(s) for s in texts]))
    actual = torch.tensor([item["embedding"] for item in result["data"]])
    torch.testing.assert_close(actual, expected)
    assert [item["index"] for item in result["data"]] == list(range(len(texts)))
    assert result["usage"]["prompt_tokens"] == sum(len(s) + 2 for s in texts)
    assert result["usage"]["total_tokens"] == result["usage"]["prompt_tokens"]
    assert max(map(len, model._model.batches)) <= batch_size
    padded_tokens = sum(
        len(batch) * max(len(s) + 2 for s in batch) for batch in model._model.batches
    )
    assert padded_tokens < len(texts) * (512 + 2)


def test_uniform_lengths_keep_full_batches(monkeypatch):
    model = _make_model(monkeypatch)
    model._create_embedding(["x" * 32] * 65, show_progress_bar=False)
    assert [len(batch) for batch in model._model.batches] == [32, 32, 1]


def test_short_mixed_queries_keep_one_forward_pass(monkeypatch):
    model = _make_model(monkeypatch)
    texts = ["x" * (10 + i * 110 // 31) for i in range(32)]
    result = model._create_embedding(texts, show_progress_bar=False)
    assert [len(batch) for batch in model._model.batches] == [32]
    expected = torch.nn.functional.normalize(torch.tensor([_vector(s) for s in texts]))
    torch.testing.assert_close(
        torch.tensor([item["embedding"] for item in result["data"]]), expected
    )
    assert result["usage"]["prompt_tokens"] == sum(len(text) + 2 for text in texts)


@pytest.mark.parametrize("longest,expected", [(256, [(0, 2)]), (257, [(0, 1), (1, 2)])])
def test_length_split_requires_an_absolute_floor(longest, expected):
    assert (
        _get_sentence_batch_ranges(["x" * longest, "y"], 32, split_by_length=True)
        == expected
    )


def test_prompt_and_dimensions_are_preserved_without_normalization(monkeypatch):
    model = _make_model(monkeypatch)
    model._model.truncate_dim = 2
    texts = ["short", "long " * 100]
    result = model._create_embedding(
        texts,
        prompt="query: ",
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    prompted = ["query: " + text for text in texts]
    assert [item["embedding"] for item in result["data"]] == [
        _vector(text)[:2] for text in prompted
    ]
    assert result["usage"]["prompt_tokens"] == sum(len(text) + 2 for text in prompted)


def test_singular_normalize_embedding_is_honoured(monkeypatch):
    model = _make_model(monkeypatch)
    texts = ["short", "long " * 100]
    result = model._create_embedding(
        texts, normalize_embedding=False, show_progress_bar=False
    )
    assert [item["embedding"] for item in result["data"]] == [
        _vector(text) for text in texts
    ]


def test_multimodal_family_retains_fixed_batches_for_text(monkeypatch):
    model = _make_model(monkeypatch, ["embed_vision"])
    model._create_embedding(["x" * 512, "y"] * 16, show_progress_bar=False)
    assert [len(batch) for batch in model._model.batches] == [32]


def test_token_embeddings_retain_fixed_batches_and_unpadded_lengths(monkeypatch):
    model = _make_model(monkeypatch)
    texts = ["x" * 512, "y", "z" * 16]
    result = model._create_embedding(
        texts, output_value="token_embeddings", batch_size=2, show_progress_bar=False
    )
    assert [len(batch) for batch in model._model.batches] == [2, 1]
    assert [len(item["embedding"]) for item in result["data"]] == [514, 3, 18]


def test_batch_ranges_handle_empty_and_structured_inputs():
    assert _get_sentence_batch_ranges([], 32, split_by_length=True) == []
    assert _get_sentence_batch_ranges(["", "", ""], 2, split_by_length=True) == [
        (0, 2),
        (2, 3),
    ]
    assert _get_sentence_batch_ranges(
        [{"text": "x" * 512}, {"text": "y"}], 32, split_by_length=True
    ) == [(0, 2)]


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size_does_not_stall(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        _get_sentence_batch_ranges(["text"], batch_size, split_by_length=True)


@pytest.mark.parametrize("batch_size", ["8", 2.5, True])
def test_non_integer_batch_size_is_a_request_error(monkeypatch, batch_size):
    model = _make_model(monkeypatch)
    with pytest.raises(InvalidModelRequestError, match="batch_size"):
        model._create_embedding(
            ["text"], batch_size=batch_size, show_progress_bar=False
        )
    assert model._model.batches == []


@pytest.mark.parametrize("batch_size", ["8", 2.5])
async def test_non_integer_batch_size_returns_400(monkeypatch, batch_size):
    model = _make_model(monkeypatch)
    model.batch_size = 8
    model.batch_interval = 0.01

    async def create_embedding(sentences, **kwargs):
        return json.dumps(await model.create_embedding(sentences, **kwargs))

    supervisor = AsyncMock()
    supervisor.get_model.return_value = SimpleNamespace(
        uid=b"test-replica", create_embedding=create_embedding
    )
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._router = APIRouter()
    api._advanced_auth_service = None
    api._auth_service = None
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._report_error_event = AsyncMock()
    embeddings.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)

    payload = {"model": "test", "input": "text", "show_progress_bar": False}
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            invalid, valid = await asyncio.gather(
                client.post(
                    "/v1/embeddings", json=dict(payload, batch_size=batch_size)
                ),
                client.post("/v1/embeddings", json=dict(payload, batch_size=8)),
            )
    finally:
        if model._process_batch_task is not None:
            model._process_batch_task.cancel()
            await asyncio.gather(model._process_batch_task, return_exceptions=True)

    assert valid.status_code == 200
    assert invalid.status_code == 400
    assert "batch_size" in invalid.json()["detail"]


async def test_stop_cancels_waiting_embedding_batch_from_worker_thread(monkeypatch):
    model = _make_model(monkeypatch)
    await model.create_embedding(["hello"])
    task = model._process_batch_task
    assert task is not None and not task.done()
    await asyncio.to_thread(model.stop)
    done, _ = await asyncio.wait([task], timeout=5)
    assert task in done and task.cancelled()
    await asyncio.to_thread(model.stop)


async def test_concurrent_requests_are_split_back_after_length_batching(monkeypatch):
    model = _make_model(monkeypatch)
    requests = [["x" * 512, f"short {i}"] for i in range(16)]
    try:
        results = await asyncio.gather(
            *(model.create_embedding(texts) for texts in requests)
        )
    finally:
        model._process_batch_task.cancel()
        await asyncio.gather(model._process_batch_task, return_exceptions=True)
    for texts, result in zip(requests, results):
        expected = torch.nn.functional.normalize(
            torch.tensor([_vector(text) for text in texts])
        )
        torch.testing.assert_close(
            torch.tensor([item["embedding"] for item in result["data"]]), expected
        )
        assert [item["index"] for item in result["data"]] == [0, 1]
    assert sorted(map(len, model._model.batches)) == [16, 16]


def test_request_dimensions_truncate_before_normalization(monkeypatch):
    model = _make_model(monkeypatch)
    texts = ["short", "long " * 100]
    result = model._create_embedding(texts, dimensions=2, show_progress_bar=False)
    expected = torch.nn.functional.normalize(
        torch.tensor([_vector(text)[:2] for text in texts])
    )
    torch.testing.assert_close(
        torch.tensor([item["embedding"] for item in result["data"]]), expected
    )


def test_request_dimensions_override_the_launch_truncate_dim(monkeypatch):
    model = _make_model(monkeypatch)
    model._model.truncate_dim = 2
    result = model._create_embedding(
        ["text"], dimensions=1, normalize_embeddings=False, show_progress_bar=False
    )
    assert result["data"][0]["embedding"] == _vector("text")[:1]


@pytest.mark.parametrize("dimensions", [0, -2, 1.5, 2.0, True, "2", 4])
async def test_invalid_dimensions_do_not_fail_concurrent_requests(
    monkeypatch, dimensions
):
    model = _make_model(monkeypatch)
    model._model.truncate_dim = 2
    model.batch_size = 8
    model.batch_interval = 0.01

    async def create_embedding(sentences, **kwargs):
        return json.dumps(await model.create_embedding(sentences, **kwargs))

    supervisor = AsyncMock()
    supervisor.get_model.return_value = SimpleNamespace(
        uid=b"test-replica", create_embedding=create_embedding
    )
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._router = APIRouter()
    api._advanced_auth_service = None
    api._auth_service = None
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._report_error_event = AsyncMock()
    embeddings.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)

    payload = {"model": "test", "input": "text", "show_progress_bar": False}
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            invalid, valid, default = await asyncio.gather(
                client.post(
                    "/v1/embeddings", json=dict(payload, dimensions=dimensions)
                ),
                client.post("/v1/embeddings", json=dict(payload, dimensions=3)),
                client.post("/v1/embeddings", json=payload),
            )
    finally:
        if model._process_batch_task is not None:
            model._process_batch_task.cancel()
            await asyncio.gather(model._process_batch_task, return_exceptions=True)

    assert valid.status_code == 200
    assert len(valid.json()["data"][0]["embedding"]) == 3
    assert default.status_code == 200
    assert len(default.json()["data"][0]["embedding"]) == 2
    assert invalid.status_code == 400
    assert "dimensions" in invalid.json()["detail"]
    if dimensions == 4:
        assert "at most 3" in invalid.json()["detail"]
