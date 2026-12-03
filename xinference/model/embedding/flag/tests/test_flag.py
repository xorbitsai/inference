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

import pytest
import torch

from ...core import create_embedding_model_instance
from ..core import _normalize_transformers_dtype_kwargs, _transformers_dtype_compat


@pytest.mark.parametrize(
    ("version", "kwargs", "expected"),
    [
        (
            "4.57.6",
            {"dtype": torch.float16},
            {"torch_dtype": torch.float16},
        ),
        (
            "5.0.0",
            {"torch_dtype": torch.bfloat16},
            {"dtype": torch.bfloat16},
        ),
        (
            "5.0.0",
            {"dtype": torch.float32},
            {"dtype": torch.float32},
        ),
        (
            "5.0.0",
            {"dtype": torch.float32, "torch_dtype": torch.float16},
            {"dtype": torch.float32},
        ),
    ],
)
def test_normalize_transformers_dtype_kwargs(version, kwargs, expected):
    original = dict(kwargs)
    assert _normalize_transformers_dtype_kwargs(kwargs, version) == expected
    assert kwargs == original


def test_transformers_dtype_compat_restores_automodel(monkeypatch):
    import transformers

    calls = []

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            calls.append((args, kwargs))
            return "model"

    original_descriptor = FakeAutoModel.__dict__["from_pretrained"]
    monkeypatch.setattr(transformers, "AutoModel", FakeAutoModel)
    monkeypatch.setattr(transformers, "__version__", "4.57.6")

    with _transformers_dtype_compat():
        assert FakeAutoModel.from_pretrained("model", dtype=torch.float16) == "model"

    assert calls == [(("model",), {"torch_dtype": torch.float16})]
    assert FakeAutoModel.__dict__["from_pretrained"] is original_descriptor


async def test_embedding_model_with_flag(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    # Exercise real CPU inference with a local BERT checkpoint.
    tokens = ["[PAD]", "[UNK]", "what", "is", "the", "capital", "of", "China"]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=384,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
    )
    BertModel(config).save_pretrained(tmp_path)

    model = create_embedding_model_instance(
        "mock", "bge-small-en-v1.5", "flag", model_path=str(tmp_path), device="cpu"
    )
    model.load()

    question = "what is the capital of China?"
    for inputs, count in [
        (question, 1),
        ([question, "Beijing", "sorting", "Python"], 4),
    ]:
        sparse = await model.create_embedding(inputs, return_sparse=True)
        assert len(sparse["data"]) == count

        dense = await model.create_embedding(inputs)
        assert [len(row["embedding"]) for row in dense["data"]] == [384] * count
