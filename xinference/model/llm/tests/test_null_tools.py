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
from unittest.mock import AsyncMock, MagicMock

import pytest

from ..sglang.core import SGLANGChatModel
from ..vllm.core import VLLMChatModel


def _model(cls):
    model = object.__new__(cls)
    model.model_family = SimpleNamespace(
        chat_template="{{ messages }}",
        stop=None,
        stop_token_ids=None,
        model_family="qwen3",
        model_name="qwen3",
        chat_tool_parser_group=None,
        has_architecture=lambda *args: False,
    )
    model.reasoning_parser = None
    model.lora_requests = []
    model.get_full_context = MagicMock(return_value="prompt")
    model._get_tokenizer = AsyncMock(return_value=None)
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [SGLANGChatModel, VLLMChatModel])
async def test_explicit_null_tools_is_treated_as_no_tools(cls):
    # OpenAI-compatible clients may send ``"tools": null``.
    model = _model(cls)
    result = await model._prepare_chat_inputs(
        [{"role": "user", "content": "hi"}], {"tools": None, "stream": False}
    )
    tools = result[2] if cls is SGLANGChatModel else result[1]
    assert not tools
    assert "tools" not in model.get_full_context.call_args.kwargs
