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

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ..moss_transcribe_diarize import MossTranscribeDiarizeModel


class _Inputs(dict):
    def to(self, device):
        return self


@pytest.fixture
def model():
    model = MossTranscribeDiarizeModel("moss", "/checkpoint", SimpleNamespace())
    model._model = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        generation_config=SimpleNamespace(
            max_new_tokens=None,
            max_length=None,
            eos_token_id=7,
            _get_default_generation_params=lambda: {"max_length": 20},
        ),
        config=SimpleNamespace(),
        generate=Mock(),
    )
    model._processor = Mock(return_value=_Inputs(input_ids=torch.tensor([[10, 11]])))
    model._processor.tokenizer.decode.return_value = "[0][S01]Hello.[1]"
    return model


@pytest.mark.parametrize(
    "requested_tokens, configured_tokens, max_length, context_limit, output_length",
    [
        (3, 9, 12, None, 3),
        (None, 3, 12, None, 3),
        (None, None, 5, None, 3),
        (None, None, None, None, 20),
        (None, None, None, 5, 3),
    ],
    ids=["request", "generation-config", "max-length", "default", "context"],
)
def test_transformers_reports_generation_limit_without_eos(
    model, requested_tokens, configured_tokens, max_length, context_limit, output_length
):
    model._model.generation_config.max_new_tokens = configured_tokens
    model._model.generation_config.max_length = max_length
    model._model.config.max_position_embeddings = context_limit
    model._model.generate.return_value = torch.tensor([[10, 11] + [1] * output_length])

    with pytest.raises(RuntimeError, match="generation limit"):
        model._generate(
            np.zeros(160, dtype=np.float32), "transcribe", 0, requested_tokens
        )
    model._processor.tokenizer.decode.assert_not_called()


@pytest.mark.parametrize("eos_token_id", [7, [6, 7]])
def test_transformers_accepts_eos_on_last_allowed_token(model, eos_token_id):
    model._model.generation_config.eos_token_id = eos_token_id
    model._model.generate.return_value = torch.tensor([[10, 11, 1, 2, 7]])

    text = model._generate(np.zeros(160, dtype=np.float32), "transcribe", 0, 3)

    assert text == "[0][S01]Hello.[1]"
    (generated_tokens,) = model._processor.tokenizer.decode.call_args.args
    assert generated_tokens.tolist() == [1, 2, 7]
