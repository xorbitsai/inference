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
import asyncio
import threading
from abc import abstractmethod
from typing import Any, Dict, Iterator, List, Optional, Union

from .....types import ChatCompletion, ChatCompletionChunk, PytorchGenerateConfig
from ....utils import cache_clean
from ...context_length import ContextLengthExceeded
from ..core import PytorchChatModel
from ..direct_chat import PytorchDirectChatMixin

# Content parts that carry media instead of text.
_MEDIA_CONTENT_TYPES = {
    "image_url",
    "video_url",
    "image",
    "video",
    "input_audio",
    "audio",
    "audio_url",
}


def _contains_media(value: Any) -> bool:
    if isinstance(value, dict):
        content_type = value.get("type")
        if (
            isinstance(content_type, str)
            and content_type.lower() in _MEDIA_CONTENT_TYPES
        ):
            return True
        return any(
            _contains_media(item) for key, item in value.items() if key not in ("text",)
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_media(item) for item in value)
    return False


class PytorchMultiModalModel(PytorchDirectChatMixin, PytorchChatModel):
    # The regular batching path is not wired for processor-based models (they
    # use direct chat), so only enable a scheduler when the chunked prefill
    # engine could be probed successfully.  Text-only requests then use
    # continuous batching; media requests keep the direct chat path.
    _require_chunked_batching = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tokenizer = None
        self._device = None
        self._processor = None
        self._model = None
        self._chunked_runner = None

    def _cap_context_max_new_tokens(
        self, input_length: int, max_new_tokens: int
    ) -> int:
        context_length = self._pytorch_model_config.get("context_length")
        if context_length is None:
            return max_new_tokens
        if input_length >= context_length:
            raise ContextLengthExceeded(
                f"Prompt length {input_length} reaches or exceeds context_length "
                f"{context_length}, leaving no output capacity."
            )
        return min(max_new_tokens, context_length - input_length)

    @abstractmethod
    def decide_device(self):
        """
        Update self._device
        """
        pass

    @abstractmethod
    def load_processor(self):
        """
        Load self._processor and self._tokenizer
        """
        pass

    @abstractmethod
    def load_multimodal_model(self):
        """
        Load self._model
        """
        pass

    def load(self):
        # The Worker serializes the adapter before loading it in the model
        # process. A thread lock cannot cross that boundary.
        self._chunked_runner_lock = threading.Lock()
        self.decide_device()
        reasoning_content = self._pytorch_model_config.pop("reasoning_content")
        enable_thinking = self._pytorch_model_config.pop("enable_thinking", False)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        self.prepare_parse_tool_calls()
        self.load_processor()
        self.load_multimodal_model()
        # The regular `PytorchModel.load` sets the context length; do the same
        # for the multimodal path so the chunked prefill engine can size chunks.
        if self._context_length is None:
            from ..utils import get_context_length

            try:
                self._context_length = self._pytorch_model_config.get(
                    "context_length", get_context_length(self._model.config)
                )
            except Exception:  # pragma: no cover - defensive
                self._context_length = self._pytorch_model_config.get("context_length")
        self._init_batch_scheduler()

    # ------------------------------------------------------------------
    # chunked batching bridge
    # ------------------------------------------------------------------
    def _get_chunked_runner(self):
        runner = self._chunked_runner
        if runner is not None:
            return runner
        with self._chunked_runner_lock:
            # Two concurrent first calls must share one loop thread: the
            # scheduler is bound to the loop that starts it.
            if self._chunked_runner is None:
                from ..chunked_runner import ChunkedBatchRunner

                self._chunked_runner = ChunkedBatchRunner(self, self.model_uid)
            return self._chunked_runner

    def batching_enabled_for(self, messages: List[Dict]) -> bool:
        return getattr(
            self, "_batch_scheduler", None
        ) is not None and not _contains_media(messages)

    @cache_clean
    def chat(
        self,
        messages: List[Dict],
        generate_config: Optional[PytorchGenerateConfig] = None,
    ) -> Union[ChatCompletion, Iterator[ChatCompletionChunk]]:
        if self.batching_enabled_for(messages):
            return self._get_chunked_runner().run_chat(messages, generate_config)
        return self.build_direct_chat_result(messages, generate_config)

    async def generate(
        self, prompt: str, generate_config: Optional[dict] = None
    ) -> Union[ChatCompletion, Iterator[ChatCompletionChunk]]:
        if getattr(self, "_batch_scheduler", None) is not None:
            return await self._get_chunked_runner().run_generate(
                prompt, generate_config
            )
        return await super().generate(prompt, generate_config)

    async def abort_request(self, request_id: str) -> Optional[str]:
        """Abort on the runner loop: its asyncio state must not be touched
        from the actor loop (the scheduler shares the runner's event loop)."""
        if getattr(self, "_batch_scheduler", None) is None:
            return None
        runner = getattr(self, "_chunked_runner", None)
        if runner is None or runner.closed:
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, runner.run_abort, request_id)

    async def stop_scheduler(self):
        runner = getattr(self, "_chunked_runner", None)
        if runner is None or runner.closed:
            await super().stop_scheduler()
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, runner.run_stop_scheduler)

    def stop(self):
        runner = getattr(self, "_chunked_runner", None)
        if runner is not None:
            try:
                runner.close()
            except Exception:  # pragma: no cover - defensive
                pass
            self._chunked_runner = None
        self._batch_scheduler = None
        self._chunked_engine = None
        for attribute in ("_model", "_tokenizer", "_processor"):
            if hasattr(self, attribute):
                try:
                    delattr(self, attribute)
                except AttributeError:  # pragma: no cover - defensive
                    pass
