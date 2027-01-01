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

import pytest

from ...llm_family import BUILTIN_LLM_FAMILIES
from ..gpt_oss import GPTOSSPytorchChatModel
from ._prefill_utils import _config, _make_model, _WordTokenizer

# The engine decodes without special tokens, so only the channel names are left of
# "<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>".
PIECES = ["analysis", "Greet", " them", ".", "assistant", "final", "Hello", "!"]


class _PiecesTokenizer(_WordTokenizer):
    """Decode the n-th generated token to the n-th piece, whatever its id."""

    def __init__(self, pieces):
        self._pieces = pieces

    def decode(self, tokens, **kwargs):
        return "".join(self._pieces[: len(tokens)])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "launch_value, request_kwargs",
    [(False, None), (True, None), (False, {"reasoning_content": True})],
    ids=["default", "launch", "request"],
)
async def test_reply_is_kept_with_reasoning_content(
    monkeypatch, tmp_path, launch_value, request_kwargs, stream
):
    tokenizer = _PiecesTokenizer(PIECES)
    tokenizer.eos_token_id = 64  # never sampled from the 64 token vocabulary
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(),
        tokenizer=tokenizer,
        model_class=GPTOSSPytorchChatModel,
    )
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "gpt-oss"
    )
    # As load() does, with the reasoning tags of this family.
    model.prepare_parse_reasoning_content(launch_value)

    config = {"max_tokens": len(PIECES), "temperature": 0.0, "stream": stream}
    if request_kwargs:
        config["chat_template_kwargs"] = request_kwargs
    try:
        result = await model.chat([{"role": "user", "content": "Hi"}], config)
        if stream:
            choices = [c async for chunk in result for c in chunk["choices"]]
            messages = [choice["delta"] for choice in choices]
        else:
            messages = [result["choices"][0]["message"]]
    finally:
        await model.stop_scheduler()

    assert "".join(m.get("content") or "" for m in messages) == "Hello!"
    assert "".join(m.get("reasoning_content") or "" for m in messages) == "Greet them."
