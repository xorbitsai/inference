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
import contextlib
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xinference.model.rerank import _install
from xinference.model.rerank.core import RerankModelFamilyV2, TransformersRerankSpecV1
from xinference.model.rerank.rerank_family import BUILTIN_RERANK_MODELS
from xinference.model.rerank.sentence_transformers.core import (
    SentenceTransformerRerankModel,
)
from xinference.model.rerank.vllm.core import VLLMRerankModel


def _make_st_model(scores=None, *, model_name="bge-reranker-base"):
    _install()
    if model_name in BUILTIN_RERANK_MODELS:
        family = BUILTIN_RERANK_MODELS[model_name][0].copy(deep=True)
    else:
        family = RerankModelFamilyV2(
            version=2,
            model_name=model_name,
            type="normal",
            max_tokens=512,
            language=["en"],
            model_specs=[
                TransformersRerankSpecV1(
                    model_id=f"org/{model_name}",
                    model_format="pytorch",
                )
            ],
        )
    model = SentenceTransformerRerankModel(
        "test", "/unused", family, "none", device="cpu", batch_interval=0.02
    )
    model.batch_size = 16
    if scores is not None:
        model._model = SimpleNamespace(
            predict=Mock(side_effect=lambda pairs, **kw: torch.tensor(scores))
        )
    model._tokenizer = Mock()
    return model


def _make_vllm_model(model_name="bge-reranker-base"):
    _install()
    family = BUILTIN_RERANK_MODELS[model_name][0].copy(deep=True)
    model = VLLMRerankModel(
        "test", "/unused", family, "none", device="cpu", batch_interval=0.02
    )
    model.batch_size = 16
    return model


async def _shutdown(model):
    if model._process_batch_task is not None:
        model._process_batch_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await model._process_batch_task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs,expected_has_doc",
    [
        ({}, True),
        ({"top_n": 2}, True),
        ({"return_documents": True}, True),
        ({"return_documents": False}, False),
        ({"return_documents": None}, False),
        ({"return_len": False}, True),
    ],
)
async def test_sentence_transformers_batch_honors_public_defaults(
    kwargs, expected_has_doc
):
    model = _make_st_model(scores=[0.2, 0.9, 0.5])
    try:
        batched = await model.rerank(["a", "b", "c"], "query", **kwargs)
        direct = model._func(["a", "b", "c"], "query", **kwargs)
    finally:
        await _shutdown(model)

    assert batched["results"] == direct["results"]
    expected_indices = [1, 2] if kwargs.get("top_n") == 2 else [1, 2, 0]
    assert [r["index"] for r in batched["results"]] == expected_indices
    for item in batched["results"]:
        if expected_has_doc:
            assert item["document"] is not None
        else:
            assert item["document"] is None
    assert batched["meta"]["tokens"] is None


@pytest.mark.asyncio
async def test_sentence_transformers_omitted_and_explicit_defaults_share_batch():
    model = _make_st_model()
    predict = Mock(
        side_effect=lambda pairs, **kw: torch.tensor([float(len(p[1])) for p in pairs])
    )
    model._model = SimpleNamespace(predict=predict)
    try:
        omitted, explicit = await asyncio.gather(
            model.rerank(["a", "bbb"], "q1"),
            model.rerank(["cc", "d"], "q2", None, None, True, False),
        )
    finally:
        await _shutdown(model)

    assert predict.call_count == 1
    assert [r["index"] for r in omitted["results"]] == [1, 0]
    assert [r["document"]["text"] for r in omitted["results"]] == ["bbb", "a"]
    assert [r["index"] for r in explicit["results"]] == [0, 1]
    assert [r["document"]["text"] for r in explicit["results"]] == ["cc", "d"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scores,expected_order",
    [
        ([0.5, 0.5, 0.5], [0, 1, 2]),
        ([0.2, 0.8, 0.8, 0.2], [1, 2, 0, 3]),
        ([0.2, float("nan"), 0.8], [2, 0, 1]),
    ],
)
async def test_sentence_transformers_preserves_ties_and_sinks_nan(
    scores, expected_order
):
    docs = [f"d{i}" for i in range(len(scores))]
    model = _make_st_model(scores=scores)
    try:
        batched = await model.rerank(docs, "q")
        direct = model._func(docs, "q")
    finally:
        await _shutdown(model)

    assert [r["index"] for r in batched["results"]] == expected_order
    assert [r["index"] for r in direct["results"]] == expected_order
    if any(math.isnan(s) for s in scores):
        assert math.isnan(batched["results"][-1]["relevance_score"])
        assert math.isnan(direct["results"][-1]["relevance_score"])


@pytest.mark.asyncio
async def test_vllm_preserves_ties_and_sinks_nan():
    model = _make_vllm_model()
    raw_scores = [0.2, float("nan"), 0.8, 0.8]
    model._model = SimpleNamespace(
        score=Mock(
            side_effect=lambda q, d, **kw: [
                SimpleNamespace(outputs=SimpleNamespace(score=s), prompt_token_ids=[1])
                for s in raw_scores
            ]
        )
    )
    try:
        batched = await model.rerank(["d0", "d1", "d2", "d3"], "q")
        direct = model._func(["d0", "d1", "d2", "d3"], "q")
    finally:
        await _shutdown(model)

    assert [r["index"] for r in batched["results"]] == [2, 3, 0, 1]
    assert [r["index"] for r in direct["results"]] == [2, 3, 0, 1]
    assert math.isnan(batched["results"][-1]["relevance_score"])
    assert math.isnan(direct["results"][-1]["relevance_score"])


@pytest.mark.asyncio
@pytest.mark.parametrize("cls_kind", ["sentence_transformers", "vllm"])
async def test_malformed_request_binding_does_not_fail_peer(cls_kind):
    if cls_kind == "sentence_transformers":
        model = _make_st_model()
        model._model = SimpleNamespace(
            predict=Mock(
                side_effect=lambda pairs, **kw: torch.tensor(
                    [float(len(p[1])) for p in pairs]
                )
            )
        )
    else:
        model = _make_vllm_model()
        model._model = SimpleNamespace(
            score=Mock(
                side_effect=lambda q, d, **kw: [
                    SimpleNamespace(
                        outputs=SimpleNamespace(score=float(len(doc))),
                        prompt_token_ids=[1],
                    )
                    for doc in d
                ]
            )
        )
    try:
        missing_query, too_many_args, valid = await asyncio.gather(
            model.rerank(["a"]),
            model.rerank(["a"], "q", None, None, True, False, "extra"),
            model.rerank(["bb", "c"], "q", None, None, True, False),
            return_exceptions=True,
        )
    finally:
        await _shutdown(model)

    assert isinstance(missing_query, KeyError)
    assert isinstance(too_many_args, TypeError)
    assert not isinstance(valid, BaseException), valid
    assert valid["results"] == [
        {"index": 0, "relevance_score": 2.0, "document": {"text": "bb"}},
        {"index": 1, "relevance_score": 1.0, "document": {"text": "c"}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cls_kind", ["sentence_transformers", "vllm"])
async def test_batch_group_keys_distinguish_value_types(cls_kind):
    if cls_kind == "sentence_transformers":
        # Use jina-reranker-m0 so CrossEncoder's batch_size check does not reject
        # float batch_size before grouping runs.
        model = _make_st_model(model_name="jina-reranker-m0")
        seen_batch_sizes = []

        def compute_score(pairs, **kw):
            seen_batch_sizes.append(kw.get("batch_size"))
            if not isinstance(kw.get("batch_size"), int):
                raise TypeError("batch_size must be int")
            return [float(len(p[1])) for p in pairs]

        model._model = SimpleNamespace(compute_score=compute_score)
        try:
            good, bad = await asyncio.gather(
                model.rerank(["aa", "b"], "q", None, None, True, False, batch_size=2),
                model.rerank(["c"], "q", None, None, True, False, batch_size=2.0),
                return_exceptions=True,
            )
        finally:
            await _shutdown(model)

        assert not isinstance(good, BaseException), good
        assert isinstance(bad, TypeError)
        assert [r["index"] for r in good["results"]] == [0, 1]
        assert len(seen_batch_sizes) == 2
    else:
        # In VLLMRerankModel, enable_qwen3_rerank_template uses identity checks
        # (`is False` vs `is True`), so False and 0 must not share a group key.
        model = _make_vllm_model(model_name="Qwen3-Reranker-0.6B")
        seen_queries = []

        def score(queries, documents, **kw):
            seen_queries.append(list(queries))
            return [
                SimpleNamespace(
                    outputs=SimpleNamespace(score=float(len(doc))),
                    prompt_token_ids=[1],
                )
                for doc in documents
            ]

        model._model = SimpleNamespace(score=score)
        try:
            plain, templated = await asyncio.gather(
                model.rerank(
                    ["aa", "b"],
                    "q",
                    None,
                    None,
                    True,
                    False,
                    enable_qwen3_rerank_template=False,
                ),
                model.rerank(
                    ["c"],
                    "q",
                    None,
                    None,
                    True,
                    False,
                    enable_qwen3_rerank_template=0,
                ),
                return_exceptions=True,
            )
        finally:
            await _shutdown(model)

        assert not isinstance(plain, BaseException), plain
        assert not isinstance(templated, BaseException), templated
        assert len(seen_queries) == 2
        assert seen_queries[0] == ["q", "q"]
        assert seen_queries[1][0].startswith("<|im_start|>system\n")
