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

import math
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ...utils import get_engine_params_by_name_with_virtual_env
from ..instinct import instinct_label_ids, instinct_prompts
from ..rerank_family import (
    check_engine_by_model_name_and_engine_with_virtual_env,
    match_rerank,
)
from ..sentence_transformers.core import SentenceTransformerRerankModel
from ..vllm.core import VLLMRerankModel


@pytest.mark.parametrize("size", ["0.8b", "2b", "4b"])
def test_instinct_registry_and_engines(size):
    name = f"zoowork-instinct-reranker-{size}"
    family = match_rerank(name, "pytorch", "none", "huggingface")
    (spec,) = family.model_specs
    assert (spec.model_id, spec.model_revision) == (f"srpone/{name}", "main")
    assert family.model_ability == []

    engines = get_engine_params_by_name_with_virtual_env(
        "rerank", name, enable_virtual_env=True
    )
    assert {engine for engine, value in engines.items() if isinstance(value, list)} == {
        "sentence_transformers",
        "vllm",
    }
    for engine, model_class in (
        ("sentence_transformers", SentenceTransformerRerankModel),
        ("vllm", VLLMRerankModel),
    ):
        assert (
            check_engine_by_model_name_and_engine_with_virtual_env(
                engine, name, "pytorch", "none", family
            )
            is model_class
        )


class _Tokenizer:
    labels = dict(
        zip(("yes", " yes", "Yes", " Yes", "no", " no", "No", " No"), range(8))
    )

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text in self.labels:
            return [self.labels[text]]
        return [ord(char) + 8 for char in text]

    def decode(self, ids):
        return "".join(chr(token - 8) for token in ids)

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert [message["role"] for message in messages] == ["system", "user"]
        return messages[1]["content"] + "\nassistant"


def test_instinct_truncates_each_field_before_rendering_chat():
    tokenizer = _Tokenizer()
    (prompt,) = instinct_prompts(tokenizer, ["q" * 3000], ["d" * 4000], "test")
    assert prompt.splitlines() == [
        "<Instruct>: test",
        "<Query>: " + "q" * 2048,
        "<Document>: " + "d" * 2048,
        "assistant",
    ]


def make_stub_vllm_instinct(monkeypatch, max_model_len=8192):
    tokenizer = _Tokenizer()
    vllm = ModuleType("vllm")
    vllm.__version__ = "0.34.0"
    vllm.SamplingParams = SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    outputs = ModuleType("vllm.outputs")
    outputs.ScoringOutput = lambda score: SimpleNamespace(score=score)
    outputs.ScoringRequestOutput = SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm.outputs", outputs)

    def generate(requests, params, *, use_tqdm):
        assert not use_tqdm
        assert params.logprob_token_ids == list(range(8))
        assert not hasattr(params, "prompt_logprobs")
        results = []
        for entry in requests:
            prompt = tokenizer.decode(entry["prompt_token_ids"])
            if len(entry["prompt_token_ids"]) + params.max_tokens > max_model_len:
                raise ValueError("Generation exceeds the effective vLLM context")
            assert prompt.endswith("\nassistant")
            positive = "<Document>: Y" in prompt
            # Uppercase variants outweigh the other label group collectively.
            weights = [1, 1, 3, 3, 1, 1, 1, 1] if positive else [1] * 4 + [2] * 4
            logprobs = {
                label: SimpleNamespace(logprob=math.log(weight / 30))
                for label, weight in enumerate(weights)
            }
            # vLLM can also return a sampled token outside the label IDs.
            logprobs[99] = SimpleNamespace(logprob=math.log(0.5))
            results.append(
                SimpleNamespace(
                    request_id="scoring",
                    outputs=[SimpleNamespace(logprobs=[logprobs])],
                    num_cached_tokens=0,
                    finished=True,
                )
            )
        return results

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        get_tokenizer=lambda: tokenizer,
        generate=Mock(side_effect=generate),
    )
    vllm.LLM = Mock(return_value=engine)
    family = match_rerank("zoowork-instinct-reranker-2b")
    model = VLLMRerankModel("test", "/unused", family, "none", batch_size=4)
    model.load()
    assert vllm.LLM.call_args.kwargs["logprobs_mode"] == "raw_logprobs"
    return model


async def test_instinct_vllm_scores_one_request_per_document_in_original_order(
    monkeypatch,
):
    model = make_stub_vllm_instinct(monkeypatch)
    long_document = "Y" * 3000
    result = await model.rerank(
        [long_document, "no"], "query", return_documents=True, return_len=True
    )
    requests, _ = model._model.generate.call_args.args
    model._model.generate.assert_called_once()
    # The engine receives the shorter prompt first, despite input order.
    assert len(requests) == 2
    assert [len(item["prompt_token_ids"]) for item in requests] == sorted(
        len(item["prompt_token_ids"]) for item in requests
    )
    assert [item["index"] for item in result["results"]] == [0, 1]
    assert [item["relevance_score"] for item in result["results"]] == pytest.approx(
        [8 / 12, 4 / 12]
    )
    assert result["results"][0]["document"]["text"] == long_document
    assert 2048 < result["meta"]["tokens"]["input_tokens"] < len(long_document)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS is unavailable"
            ),
        ),
    ],
)
async def test_instinct_transformers_aggregates_label_variants_on_device(device):
    from transformers import BatchEncoding

    family = match_rerank("zoowork-instinct-reranker-2b")
    model = SentenceTransformerRerankModel("test", "/unused", family, "none")
    tokenizer = _Tokenizer()

    def tokenize(prompts, **kwargs):
        assert len(prompts[0]) < len(prompts[1])
        assert "short" in prompts[0]
        return BatchEncoding({"attention_mask": torch.ones((2, 1), dtype=torch.long)})

    model._tokenizer = Mock(wraps=tokenizer, side_effect=tokenize)
    model._instinct_yes_ids, model._instinct_no_ids = instinct_label_ids(tokenizer)
    model._instinct_forward_kwargs = {}
    weights = [[[1, 1, 1, 1, 2, 2, 2, 2]], [[1, 1, 3, 3, 1, 1, 1, 1]]]
    logits = torch.tensor(weights, dtype=torch.float32, device=device).log()
    model._model = Mock(device=device, return_value=SimpleNamespace(logits=logits))
    documents = ["a longer relevant document", "short"]
    response = await model.rerank(documents, "query", None, None, True, True)
    assert [row["index"] for row in response["results"]] == [0, 1]
    assert [row["document"]["text"] for row in response["results"]] == documents
    assert [row["relevance_score"] for row in response["results"]] == pytest.approx(
        [8 / 12, 4 / 12]
    )
    assert model._model.call_args.kwargs["attention_mask"].device.type == device
    assert response["meta"]["tokens"]["input_tokens"] == 2
