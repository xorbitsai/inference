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

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest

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


async def test_instinct_vllm_aggregates_appended_labels_and_keeps_original_documents(
    monkeypatch,
):
    outputs = ModuleType("vllm.outputs")
    outputs.ScoringOutput = lambda score: SimpleNamespace(score=score)
    outputs.ScoringRequestOutput = SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm.outputs", outputs)
    family = match_rerank("zoowork-instinct-reranker-2b")
    model = VLLMRerankModel("test", "/unused", family, "none")
    model._tokenizer = _Tokenizer()
    model._instinct_yes_ids, model._instinct_no_ids = instinct_label_ids(
        model._tokenizer
    )
    model._instinct_params = object()
    long_document = "Y" * 3000

    def generate(requests, params, *, use_tqdm):
        assert params is model._instinct_params
        assert not use_tqdm
        assert len(requests) == 16
        assert [entry["prompt_token_ids"][-1] for entry in requests] == list(
            range(8)
        ) * 2
        result = []
        for entry in requests:
            *prompt, label = entry["prompt_token_ids"]
            document_is_positive = "<Document>: Y" in model._tokenizer.decode(prompt)
            # Uppercase variants outweigh the other label group collectively.
            weight = 3 if label in (2, 3) and document_is_positive else 1
            if not document_is_positive and label >= 4:
                weight = 2
            result.append(
                SimpleNamespace(
                    request_id="scoring",
                    prompt_logprobs=[
                        {label: SimpleNamespace(logprob=math.log(weight / 30))}
                    ],
                )
            )
        return result

    model._model = SimpleNamespace(generate=generate)
    result = await model.rerank(
        ["no", long_document], "query", return_documents=True, return_len=True
    )
    assert [item["index"] for item in result["results"]] == [1, 0]
    assert [item["relevance_score"] for item in result["results"]] == pytest.approx(
        [8 / 12, 4 / 12]
    )
    assert result["results"][0]["document"]["text"] == long_document
    assert 2048 < result["meta"]["tokens"]["input_tokens"] < len(long_document)
