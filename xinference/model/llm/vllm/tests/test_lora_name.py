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

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from .....core.exceptions import InvalidModelRequestError
from .. import core
from .test_cache_salt import salt_model

LORAS = [SimpleNamespace(lora_name=name) for name in ("first", "second")]


class ReachedEngine(Exception):
    pass


async def _generate(monkeypatch, loras, lora_name):
    """Return the LoRA that the engine gets."""
    model = salt_model(monkeypatch, "0.34.0")
    model.lora_requests = loras
    model._sanitize_generate_config = lambda config: dict(
        n=1, max_tokens=2, stream=False, lora_name=config["lora_name"]
    )
    model._engine.generate = Mock(side_effect=ReachedEngine)
    with pytest.raises(ReachedEngine):
        await core.VLLMModel.async_generate.__wrapped__(
            model, "text", {"lora_name": lora_name}
        )
    return model._engine.generate.call_args.kwargs["lora_request"]


async def _chat(monkeypatch, loras, lora_name):
    """Return the LoRA that the tokenizer is chosen for."""
    model = object.__new__(core.VLLMChatModel)
    model.lora_requests = loras
    model.reasoning_parser = None
    model.model_family = SimpleNamespace(
        model_family="test",
        chat_template="",
        chat_tool_parser_group=None,
        has_architecture=lambda *names: False,
    )
    model._sanitize_chat_config = lambda config: config
    model._get_tokenizer = AsyncMock()
    model.get_full_context = Mock()
    messages = [{"role": "user", "content": "hello"}]
    await model._prepare_chat_inputs(messages, {"lora_name": lora_name})
    return model._get_tokenizer.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("call", [_generate, _chat])
async def test_request_uses_the_lora_it_names(monkeypatch, call):
    assert await call(monkeypatch, LORAS, "second") is LORAS[1]
    assert await call(monkeypatch, LORAS, None) is None
    assert await call(monkeypatch, [], "other") is None  # Nothing to choose from.
    with pytest.raises(InvalidModelRequestError, match="LoRA `other` is not loaded"):
        await call(monkeypatch, LORAS, "other")
