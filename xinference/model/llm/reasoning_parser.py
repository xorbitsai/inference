import logging
import re
from typing import (
    Any,
    AsyncGenerator,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

from ...types import (
    ChatCompletionChunk,
    ChatCompletionChunkDelta,
    CompletionChoice,
    CompletionChunk,
)

logger = logging.getLogger(__name__)


class ReasoningParser:
    """Reasoning parser for reasoning model."""

    def __init__(
        self,
        reasoning_content: bool = False,
        reasoning_start_tag: str = "",
        reasoning_end_tag: str = "",
        enable_thinking: bool = True,
        auto_insert_start_tag: bool = True,
        allow_disable_thinking: bool = True,
    ):
        self.reasoning_content = reasoning_content
        self.reasoning_start_tag = reasoning_start_tag
        self.reasoning_end_tag = reasoning_end_tag
        self.reasoning_regex = re.compile(
            rf"{re.escape(self.reasoning_start_tag) if self.reasoning_start_tag else None}(.*?){re.escape(self.reasoning_end_tag) if self.reasoning_end_tag else None}",
            re.DOTALL,
        )
        # enable_thinking can be set to False only for hybrid model
        # e.g. qwen3, which can support both thinking and non-thinking
        self.enable_thinking = enable_thinking
        self.auto_insert_start_tag = auto_insert_start_tag
        self.allow_disable_thinking = allow_disable_thinking

    def get_config(self) -> Dict[str, Any]:
        """Serialize the parser for an engine process without request state."""
        return {
            "reasoning_content": self.reasoning_content,
            "reasoning_start_tag": self.reasoning_start_tag,
            "reasoning_end_tag": self.reasoning_end_tag,
            "enable_thinking": self.enable_thinking,
            "auto_insert_start_tag": self.auto_insert_start_tag,
            "allow_disable_thinking": self.allow_disable_thinking,
        }

    def bind_tokenizer(self, tokenizer: Any) -> None:
        """Compile the configured markers once for token-based decoding."""
        self._start_token_ids = tuple(
            tokenizer.encode(self.reasoning_start_tag, add_special_tokens=False)
        )
        self._end_token_ids = tuple(
            tokenizer.encode(self.reasoning_end_tag, add_special_tokens=False)
        )
        unknown = getattr(tokenizer, "unk_token_id", None)
        if (
            not self._start_token_ids
            or not self._end_token_ids
            or self._start_token_ids == self._end_token_ids
            or unknown is not None
            and unknown in self._start_token_ids + self._end_token_ids
        ):
            raise ValueError(
                "Reasoning token boundaries require non-empty, distinct known markers"
            )

    @staticmethod
    def _last_token_marker(ids: Sequence[int], marker: Tuple[int, ...]) -> int:
        for index in range(len(ids) - len(marker), -1, -1):
            if all(ids[index + offset] == token for offset, token in enumerate(marker)):
                return index
        return -1

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Inspect the latest marker, including the generation prompt prefix."""
        start = self._last_token_marker(input_ids, self._start_token_ids)
        end = self._last_token_marker(input_ids, self._end_token_ids)
        return end >= 0 and end > start

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        """Recognize a completed end marker, even across decode steps."""
        delta = list(delta_ids)
        if not delta:
            return False
        width = len(delta) + len(self._end_token_ids) - 1
        tail = input_ids[max(0, len(input_ids) - width) :]
        end = self._last_token_marker(tail, self._end_token_ids)
        return end >= 0 and end + len(self._end_token_ids) > len(tail) - len(delta)

    def extract_content_ids(self, input_ids: List[int]) -> List[int]:
        """Return generated content following the reasoning end marker."""
        end = self._last_token_marker(input_ids, self._end_token_ids)
        return input_ids[end + len(self._end_token_ids) :] if end >= 0 else []

    @staticmethod
    def _hold_partial_marker(text: str, markers: Tuple[str, ...]) -> str:
        overlap = 0
        for marker in markers:
            for length in range(min(len(text), len(marker) - 1), 0, -1):
                if text.endswith(marker[:length]):
                    overlap = max(overlap, length)
                    break
        return text[:-overlap] if overlap else text

    def extract_reasoning_content_for_stream(
        self,
        previous_texts: List[str],
        text: str,
        *,
        finished: bool,
        keep_tags: bool = False,
    ) -> ChatCompletionChunkDelta:
        """Split reasoning on complete markers, releasing unfinished text at the end."""
        previous_text = previous_texts[-1]
        current_text = previous_texts[-1] = previous_text + text
        if self.reasoning_end_tag not in previous_text:
            markers = (self.reasoning_start_tag, self.reasoning_end_tag)
            previous_text = self._hold_partial_marker(previous_text, markers)
            if not finished and self.reasoning_end_tag not in current_text:
                current_text = self._hold_partial_marker(current_text, markers)

        text = current_text[len(previous_text) :]
        if finished and not text:
            return ChatCompletionChunkDelta(content="")

        delta = self.extract_reasoning_content_streaming(
            previous_text, current_text, text
        )
        if keep_tags and delta.get("reasoning_content") is not None:
            delta["reasoning_content"] = text[
                : len(text) - len(delta.get("content") or "")
            ]
        return delta

    extract_reasoning_content_for_tool_stream = extract_reasoning_content_for_stream

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> ChatCompletionChunkDelta:
        """Extract reasoning content from DeepSeek-R1 model output in a streaming fashion.

        Args:
            previous_text (str): The previous accumulated text content.
            current_text (Union[str, ChatCompletionChunk]): The current text chunk or completion chunk.

        Yields:
            str: Extracted reasoning content chunks.
        """
        delta = ChatCompletionChunkDelta()

        if self.reasoning_end_tag in previous_text:
            # </think> in previous, reasoning content ended earlier,
            # so a tag in delta is part of the content
            delta["reasoning_content"] = None
            delta["content"] = delta_text
            return self._log_streaming_result(previous_text, delta_text, delta)

        # Check if <think> is present in previous or delta.
        # Keep compatibility with models that don't generate <think> tokens.
        if self.reasoning_start_tag in previous_text:
            if self.reasoning_end_tag in delta_text:
                # <think> in previous, </think> in delta,
                # extract reasoning content
                end_idx = delta_text.find(self.reasoning_end_tag)
                reasoning_content = delta_text[:end_idx]
                content = delta_text[end_idx + len(self.reasoning_end_tag) :]
                delta["reasoning_content"] = reasoning_content
                if content:
                    delta["content"] = content
                else:
                    delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
            else:
                # <think> in previous, no </think> in previous or delta,
                # reasoning content continues
                delta["reasoning_content"] = delta_text
                delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
        elif self.reasoning_start_tag in delta_text:
            start_idx = delta_text.find(self.reasoning_start_tag)
            if self.reasoning_end_tag in delta_text:
                # <think> in delta, </think> in delta, extract reasoning content
                end_idx = delta_text.find(self.reasoning_end_tag)
                reasoning_content = delta_text[
                    start_idx + len(self.reasoning_start_tag) : end_idx
                ]
                content = delta_text[end_idx + len(self.reasoning_end_tag) :]
                delta["reasoning_content"] = reasoning_content
                if content:
                    delta["content"] = content
                else:
                    delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
            else:
                # <think> in delta, no </think> in delta,
                # reasoning content continues
                reasoning_content = delta_text[
                    start_idx + len(self.reasoning_start_tag) :
                ]
                delta["reasoning_content"] = reasoning_content
                delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
        elif self.reasoning_start_tag in previous_text + delta_text:
            # <|channel>thought\n in previous and delta, but not in the same chunk, reasoning content continues
            combined_text = previous_text + delta_text

            if self.reasoning_end_tag in delta_text:
                # <channel|> in delta,
                # extract reasoning content
                start_idx = combined_text.find(self.reasoning_start_tag)
                end_idx = combined_text.find(self.reasoning_end_tag)
                reasoning_content = combined_text[
                    start_idx + len(self.reasoning_start_tag) : end_idx
                ]
                content = combined_text[end_idx + len(self.reasoning_end_tag) :]
                delta["reasoning_content"] = reasoning_content
                if content:
                    delta["content"] = content
                else:
                    delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
            else:
                # no <channel|>  in previous or delta,
                # reasoning content continues
                start_idx = combined_text.find(self.reasoning_start_tag)
                reasoning_content = combined_text[
                    start_idx + len(self.reasoning_start_tag) :
                ]
                delta["reasoning_content"] = reasoning_content
                delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
        else:
            # No <think> in previous or delta, also need to check for </think>.
            # Because the model may have generated </think> without <think>
            # Ref https://huggingface.co/deepseek-ai/DeepSeek-R1/commit/8a58a132790c9935686eb97f042afa8013451c9f
            if not self.auto_insert_start_tag and self.reasoning_start_tag.startswith(
                previous_text + delta_text
            ):
                # <|channel>thought\n is split in previous and delta, reasoning content starts
                delta["reasoning_content"] = ""
                delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
            if self.reasoning_end_tag in delta_text:
                # </think> in delta with more tokens,
                # extract reasoning content and content
                end_idx = delta_text.find(self.reasoning_end_tag)
                reasoning_content = delta_text[:end_idx]
                content = delta_text[end_idx + len(self.reasoning_end_tag) :]
                delta["reasoning_content"] = reasoning_content
                if content:
                    delta["content"] = content
                else:
                    delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)
            else:
                # no </think> in previous or delta, reasoning content continues
                delta["reasoning_content"] = delta_text
                delta["content"] = None
                return self._log_streaming_result(previous_text, delta_text, delta)

    def _log_streaming_result(
        self, previous_text: str, delta_text: str, delta: ChatCompletionChunkDelta
    ) -> ChatCompletionChunkDelta:
        return delta

    def extract_reasoning_content(
        self, model_output: Union[str, CompletionChoice]
    ) -> Tuple[Optional[str], Optional[str]]:
        """Extract reasoning content from DeepSeek-R1 model output.

        Args:
            content (str): The model output content to parse.

        Returns:
            Optional[str]: Extracted reasoning content, or None if no reasoning content found.
        """
        if not isinstance(model_output, str):
            model_output = model_output["text"]
        # DeepSeek R1 doesn't generate <think> now.
        # Thus we assume the reasoning content is always at the start.
        # Ref https://huggingface.co/deepseek-ai/DeepSeek-R1/commit/8a58a132790c9935686eb97f042afa8013451c9f
        if self.reasoning_end_tag not in model_output:
            if self.reasoning_start_tag in model_output:
                model_output = model_output.split(self.reasoning_start_tag, 1)[1]
            logger.debug(
                "[ReasoningParser] non-stream parse: reasoning=%r content=%r",
                model_output,
                "",
            )
            return model_output, ""
        else:
            # Add a start token if it's missing to keep compatibility.
            # A start token after the end token is part of the content.
            before_end = model_output.split(self.reasoning_end_tag, 1)[0]
            if self.reasoning_start_tag not in before_end:
                model_output = f"{self.reasoning_start_tag}{model_output}"
            # Use a regex to find the reasoning content
            reasoning_content = self.reasoning_regex.findall(model_output)[0]

            final_output = model_output.split(self.reasoning_end_tag, 1)[1]

            if len(final_output) == 0:
                logger.debug(
                    "[ReasoningParser] non-stream parse: reasoning=%r content=%r",
                    reasoning_content,
                    "",
                )
                return reasoning_content, ""
            logger.debug(
                "[ReasoningParser] non-stream parse: reasoning=%r content=%r",
                reasoning_content,
                final_output,
            )
            return reasoning_content, final_output

    def for_request(self, tools=None) -> "ReasoningParser":
        """Select the parser for this request without mutating shared state."""
        return self

    def check_content_parser(self) -> bool:
        """Check if the parser should extract reasoning content.

        Returns:
            bool: True if reasoning content should be extracted, False otherwise
        """
        if self.is_enable_thinking():
            from .core import chat_context_var

            return chat_context_var.get({}).get(
                "reasoning_content", self.reasoning_content
            )
        return False

    def should_insert_start_tag(self) -> bool:
        from .core import chat_context_var

        return self.auto_insert_start_tag or (
            self.reasoning_start_tag == "<think>"
            and chat_context_var.get({}).get("reasoning_content", False)
        )

    def _create_chat_completion_chunk(
        self,
        chunk: Union[Dict[str, Any], CompletionChunk],
        content: str,
        index: int = 0,
    ) -> ChatCompletionChunk:
        """Helper method to create a ChatCompletionChunk with specified content.

        Args:
            chunk: The original chunk to copy metadata from
            content: The content to include in the chunk

        Returns:
            ChatCompletionChunk: A new chat completion chunk
        """
        result = ChatCompletionChunk(
            id="chat" + chunk["id"],
            model=chunk["model"],
            created=chunk["created"],
            object="chat.completion.chunk",
            choices=[
                {
                    "index": index,
                    "delta": {
                        "content": content,
                    },
                    "finish_reason": None,
                }
            ],
        )
        from .core import chat_context_var

        usage = chunk.get("usage")
        if usage is not None and chat_context_var.get({}).get("_anthropic_request"):
            result["usage"] = usage
        return result

    def _create_completion_chunk(
        self,
        chunk: Union[Dict[str, Any], CompletionChunk],
        text: str,
        index: int = 0,
    ) -> CompletionChunk:
        """Helper method to create a CompletionChunk with specified text.

        Args:
            chunk: The original chunk to copy metadata from
            text: The text to include in the chunk

        Returns:
            CompletionChunk: A new completion chunk
        """
        result = CompletionChunk(
            id=chunk["id"],
            model=chunk["model"],
            created=chunk["created"],
            object="text_completion",
            choices=[
                {
                    "index": index,
                    "text": text,
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
        )
        from .core import chat_context_var

        usage = chunk.get("usage")
        if usage is not None and chat_context_var.get({}).get("_anthropic_request"):
            result["usage"] = usage
        return result

    def is_enable_thinking(self):
        if not self.allow_disable_thinking:
            return True
        from .core import chat_context_var

        context = chat_context_var.get({})
        return context.get("enable_thinking", self.enable_thinking)

    async def prepare_reasoning_content_streaming(
        self, chunks: AsyncGenerator[CompletionChunk, None]
    ):
        """Process the chunks from model output, check if the first chunk contains reasoning_start_tag,
        if not, add a chunk with the tag at the beginning.

        Args:
            chunks (AsyncGenerator[CompletionChunk, None]): Chunks from model output

        Yields:
            AsyncGenerator[CompletionChunk, None]: Processed chunks
        """

        # If reasoning_start_tag is not set, or disable thinking for hybrid model like qwen3,
        # yield chunks as is
        if (
            not self.reasoning_start_tag
            or not self.is_enable_thinking()
            or not self.should_insert_start_tag()
        ):
            async for chunk in chunks:
                yield chunk
            return

        # If chunks is empty, return
        if not chunks:
            return

        states: Dict[int, Dict[str, Any]] = {}
        async for chunk in chunks:
            for prepared in self._insert_start_tag(chunk, states):
                yield prepared

    def prepare_reasoning_content_sync(self, chunks: Iterator[CompletionChunk]):
        """Process the chunks from model output, check if the first chunk contains reasoning_start_tag,
        if not, add a chunk with the tag at the beginning. This is a synchronous version of
        prepare_reasoning_content_streaming.

        Args:
            chunks (Iterator[CompletionChunk]): Chunks from model output

        Returns:
            Iterator[CompletionChunk]: Processed chunks
        """
        # If reasoning_start_tag is not set, or disable thinking for hybrid model like qwen3,
        # yield chunks as is
        if (
            not self.reasoning_start_tag
            or not self.is_enable_thinking()
            or not self.should_insert_start_tag()
        ):
            for chunk in chunks:
                yield chunk
            return

        states: Dict[int, Dict[str, Any]] = {}
        for chunk in chunks:
            yield from self._insert_start_tag(chunk, states)

    def _insert_start_tag(
        self,
        chunk: Union[Dict[str, Any], CompletionChunk],
        states: Dict[int, Dict[str, Any]],
    ) -> List[Any]:
        """The chunks to send for ``chunk``: a start-tag chunk for every choice
        whose first content has no start tag, then ``chunk`` itself. With
        n > 1 every sample starts its own message, and an engine can merge
        several samples into one chunk, so ``states`` keeps, per choice index,
        whether that choice has started and the whitespace held back before
        its first content."""
        prepared: List[Any] = []
        choices = cast(List[Dict[str, Any]], chunk.get("choices") or [])
        for choice in choices:
            if not choice:
                continue
            index = choice.get("index", 0)
            state = states.setdefault(index, {"started": False, "leading_space": ""})
            if state["started"]:
                continue
            is_delta = (
                chunk.get("object") == "chat.completion.chunk" and "delta" in choice
            )
            # Chat completion chunks carry the text in delta["content"],
            # standard completion chunks in choice["text"].
            target: Dict[str, Any]
            if is_delta:
                delta = choice.get("delta")
                if delta is None:
                    continue
                assert isinstance(delta, dict)
                target, key = delta, "content"
            else:
                target, key = choice, "text"
            text = target.get(key)
            if not text:
                logger.debug(
                    "[ReasoningParser] first chunk of choice %d has no content, waiting for next chunk",
                    index,
                )
                continue
            if text.isspace():
                # Whitespace can come before the start tag, so hold it
                # back until a chunk shows whether the tag follows.
                state["leading_space"] += text
                target[key] = ""
                continue
            # If the first content of this choice doesn't contain the reasoning_start_tag
            if self.reasoning_start_tag not in text:
                logger.debug(
                    "[ReasoningParser] inserting start tag chunk for choice %d, first content: %r",
                    index,
                    text,
                )
                tag = f"{self.reasoning_start_tag}\n{state['leading_space']}"
                if is_delta:
                    prepared.append(
                        self._create_chat_completion_chunk(chunk, tag, index)
                    )
                else:
                    prepared.append(self._create_completion_chunk(chunk, tag, index))
            state["started"] = True
        prepared.append(chunk)
        return prepared

    def prepare_reasoning_content(self, completion):
        """Ensures that the model output string starts with the reasoning_start_tag.

        If the model_output is not a string (e.g., CompletionChoice), it extracts
        the text content. If the reasoning_start_tag is not found in the text,
        it prepends the tag to the text.

        Args:
            completion: The completion object containing model output,
                which can be either a chat completion or a standard completion.
        """
        if (
            not self.reasoning_start_tag
            or not self.is_enable_thinking()
            or not self.should_insert_start_tag()
        ):
            return completion

        # With n > 1 every choice is a separate sample that starts its own
        # reasoning, as in the streaming path.
        is_chat = completion.get("object") == "chat.completion"
        for choice in completion.get("choices") or []:
            target, key = (
                (choice["message"], "content") if is_chat else (choice, "text")
            )
            text = target.get(key)
            if not isinstance(text, str) or not text:
                continue
            # Only the reasoning can hold the start tag; a literal tag in the
            # answer or a tool argument after the end tag does not count.
            reasoning = (
                text.split(self.reasoning_end_tag, 1)[0]
                if self.reasoning_end_tag
                else text
            )
            if self.reasoning_start_tag not in reasoning:
                logger.debug(
                    "[ReasoningParser] prepending start tag to choice %s, text: %r",
                    choice.get("index"),
                    text,
                )
                target[key] = f"{self.reasoning_start_tag}\n{text}"
        return completion

    def prepare_first_reasoning_content_chunk(
        self,
        chunk: CompletionChunk,
    ) -> List[ChatCompletionChunk]:
        """Prepares the first chunk of a completion by adding reasoning_start_tag if needed.

        This function checks if the first chunk contains the reasoning_start_tag. If not,
        it creates two new chunks containing the reasoning_start_tag and a newline character
        that will be inserted before the original chunk.

        Args:
            chunk (CompletionChunk): The first chunk of a completion to check and possibly modify

        Returns:
            List[ChatCompletionChunk]: A list of new chunks to insert before the original chunk,
                or an empty list if no modification is needed
        """
        chunks: List[ChatCompletionChunk] = []
        if (
            not self.reasoning_start_tag
            or not self.is_enable_thinking()
            or not self.should_insert_start_tag()
        ):
            return chunks

        choices = chunk.get("choices")
        if not choices or not choices[0]:
            return chunks
        text = choices[0].get("text")
        if not text:
            return chunks

        if self.reasoning_start_tag not in text:
            logger.debug(
                "[ReasoningParser] inserting start tag chunk via prepare_first_reasoning_content_chunk, first text: %r",
                text,
            )
            # Create chunks with reasoning_start_tag and newline
            chunks.append(
                self._create_chat_completion_chunk(
                    chunk, f"{self.reasoning_start_tag}\n"
                )
            )

        return chunks


class SeedOssReasoningParser(ReasoningParser):
    """Seed-OSS writes its own start tag. With thinking_budget=0 its chat
    template closes reasoning in the prompt, so output with neither tag has no
    reasoning and is all content. Any other output is split as usual: an
    engine can append the start tag to the prompt (MLX thinking budgets,
    structured output with thinking), and then only the end tag is generated.
    """

    def _closed_in_prompt(self, text: str) -> bool:
        from .core import chat_context_var

        return (
            chat_context_var.get({}).get("thinking_budget") == 0
            and self.reasoning_start_tag not in text
            and self.reasoning_end_tag not in text
        )

    def extract_reasoning_content(
        self, model_output: Union[str, CompletionChoice]
    ) -> Tuple[Optional[str], Optional[str]]:
        if not isinstance(model_output, str):
            model_output = model_output["text"]
        if self._closed_in_prompt(model_output):
            return None, model_output
        return super().extract_reasoning_content(model_output)

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> ChatCompletionChunkDelta:
        # The tags are single tokens, so they arrive whole.
        if self._closed_in_prompt(current_text):
            return ChatCompletionChunkDelta(content=delta_text, reasoning_content=None)
        return super().extract_reasoning_content_streaming(
            previous_text, current_text, delta_text
        )


class KimiK3ReasoningParser(ReasoningParser):
    """Split Kimi-K3 XTML think/response channels.

    Kimi-K3 may consume the opening think marker as a generation prefix, so a
    missing opening marker still means that text before the closing marker is
    reasoning.  Response wrappers are removed while tool-channel text is kept
    for ``KimiK3ToolParser``.
    """

    THINK_OPEN = "<|open|>think<|sep|>"
    THINK_CLOSE = "<|close|>think<|sep|>"
    RESPONSE_OPEN = "<|open|>response<|sep|>"
    RESPONSE_CLOSE = "<|close|>response<|sep|>"
    MESSAGE_CLOSE = "<|close|>message<|sep|>"

    def __init__(self, reasoning_content: bool = False, **kwargs):
        super().__init__(
            reasoning_content=reasoning_content,
            reasoning_start_tag=self.THINK_OPEN,
            reasoning_end_tag=self.THINK_CLOSE,
            enable_thinking=True,
            auto_insert_start_tag=False,
        )

    def get_config(self) -> Dict[str, Any]:
        return {"reasoning_content": self.reasoning_content}

    @classmethod
    def _reasoning_text_ready(cls, text: str) -> str:
        if cls.THINK_OPEN in text:
            text = text.split(cls.THINK_OPEN, 1)[1]
        elif cls.THINK_OPEN.startswith(text):
            return ""
        if cls.THINK_CLOSE in text:
            return text.split(cls.THINK_CLOSE, 1)[0]
        return cls._hold_partial_marker(text, (cls.THINK_OPEN, cls.THINK_CLOSE))

    @classmethod
    def _content_after_reasoning(cls, text: str) -> str:
        if cls.THINK_CLOSE not in text:
            return ""
        return text.split(cls.THINK_CLOSE, 1)[1]

    @classmethod
    def _content_text_ready(cls, text: str) -> str:
        if cls.RESPONSE_OPEN in text:
            text = text.split(cls.RESPONSE_OPEN, 1)[1]
        elif cls.RESPONSE_OPEN.startswith(text):
            return ""
        text = text.replace(cls.RESPONSE_CLOSE, "")
        text = text.replace(cls.MESSAGE_CLOSE, "")
        return cls._hold_partial_marker(
            text,
            (cls.RESPONSE_OPEN, cls.RESPONSE_CLOSE, cls.MESSAGE_CLOSE),
        )

    def extract_reasoning_content(
        self, model_output: Union[str, CompletionChoice]
    ) -> Tuple[Optional[str], Optional[str]]:
        if not isinstance(model_output, str):
            model_output = model_output["text"]
        if self.THINK_CLOSE not in model_output:
            if self.THINK_OPEN in model_output:
                model_output = model_output.split(self.THINK_OPEN, 1)[1]
            reasoning = model_output or None if self.reasoning_content else None
            return reasoning, ""
        before, after = model_output.split(self.THINK_CLOSE, 1)
        if self.THINK_OPEN in before:
            before = before.split(self.THINK_OPEN, 1)[1]
        reasoning = before or None if self.reasoning_content else None
        return reasoning, self._content_text_ready(after)

    def check_content_parser(self) -> bool:
        # Kimi-K3 always emits XTML channels. Even when callers do not request
        # reasoning_content, the parser must run to suppress the think channel
        # and unwrap the response channel.
        return True

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> ChatCompletionChunkDelta:
        delta = ChatCompletionChunkDelta()

        previous_reasoning = self._reasoning_text_ready(previous_text)
        current_reasoning = self._reasoning_text_ready(current_text)
        if current_reasoning.startswith(previous_reasoning):
            reasoning_delta = current_reasoning[len(previous_reasoning) :]
        else:
            reasoning_delta = current_reasoning
        if reasoning_delta and self.reasoning_content:
            delta["reasoning_content"] = reasoning_delta

        previous_content = self._content_text_ready(
            self._content_after_reasoning(previous_text)
        )
        current_content = self._content_text_ready(
            self._content_after_reasoning(current_text)
        )
        if current_content.startswith(previous_content):
            content_delta = current_content[len(previous_content) :]
        else:
            content_delta = current_content
        if content_delta:
            delta["content"] = content_delta
        elif reasoning_delta and self.reasoning_content:
            delta["content"] = None

        return delta


class _MuseLogprobs(dict):
    """Carry visible character offsets through tool splitting outside the wire fields."""

    def __init__(self, entries, offsets):
        super().__init__(content=entries)
        self.offsets = offsets


class MuseReasoningParser(ReasoningParser):
    def __init__(
        self, reasoning_content: bool = False, *, preserve_tools: bool = True, **kwargs
    ):
        self._preserve_tools = preserve_tools
        super().__init__(
            reasoning_content=reasoning_content,
            reasoning_start_tag=" to=self<|message|>",
            reasoning_end_tag="<|eom|>",
            enable_thinking=True,
            auto_insert_start_tag=False,
        )

    def for_request(self, tools=None) -> "MuseReasoningParser":
        if bool(tools) == self._preserve_tools:
            return self
        return MuseReasoningParser(self.reasoning_content, preserve_tools=bool(tools))

    def check_content_parser(self) -> bool:
        return True

    def visible_logprobs(self, logprobs, raw: str, visible, history: str = ""):
        """Keep only whole tokens inside visible Muse channel bodies."""
        from .tool_parsers.abstract_tool_parser import ToolParser
        from .tool_parsers.muse_tool_parser import _BOUNDARIES, _BOUNDARY, _EOM, _HEADER

        if not logprobs or not raw or not visible:
            return None
        entries = logprobs.get("content") or []
        sampled = "".join(item["token"] for item in entries)
        if sampled != raw:
            # Engines may trim a native stop from text only. Tool conversion
            # may also append an unsampled EOM. Never align arbitrary suffixes.
            if entries and entries[-1]["token"] in ("<|eot|>", "<|end_of_text|>"):
                sampled = sampled[: -len(entries[-1]["token"])]
                entries = entries[:-1]
            if sampled != raw and not (self._preserve_tools and sampled + _EOM == raw):
                return None
        # Use protocol positions, not a substring search: the same words
        # can occur in private reasoning and in the visible answer.
        text = history or raw
        if not text.endswith(raw):
            return None
        offset = len(text) - len(raw)
        spans = []
        visible_offset = 0
        for header in _HEADER.finditer(text):
            if header[1] in ("user", "commentary"):
                end = _BOUNDARY.search(text, header.end())
                right = end.start() if end else len(text)
                if right < offset:
                    continue
                left = max(offset, header.end())
                if history:
                    # Mirror _channels: a held marker prefix occupies space
                    # only if this delta releases it as ordinary text.
                    if header.end() < offset:
                        left -= ToolParser._partial_marker_length(
                            text[header.end() : offset], _BOUNDARIES
                        )
                    if end is None:
                        right -= ToolParser._partial_marker_length(
                            text[header.end() :], _BOUNDARIES
                        )
                if left < right:
                    spans.append((left, right, visible_offset))
                    # Include visible characters from dropped boundary tokens.
                    visible_offset += right - left
        kept = []
        offsets = []
        i = 0
        for item in entries:
            stop = offset + len(item["token"])
            while i < len(spans) and spans[i][1] <= offset:
                i += 1
            if i < len(spans) and spans[i][0] <= offset < stop <= spans[i][1]:
                kept.append(item)
                offsets.append(spans[i][2] + offset - spans[i][0])
            offset = stop
        # The intermediate tool stream may still contain ATEM headers.
        # Check exact text alignment after splitting it into output deltas.
        if not kept:
            return None
        if history and self._preserve_tools:
            return _MuseLogprobs(kept, offsets)
        if "".join(item["token"] for item in kept) != visible:
            return None
        return {"content": kept}

    @staticmethod
    def distribute_logprobs(chunks, logprobs):
        """Attach only whole tokens aligned to the final visible delta."""
        entries = logprobs["content"]
        offsets = getattr(logprobs, "offsets", None)
        index = offset = 0
        for chunk in chunks:
            choice = chunk["choices"][0]
            choice["logprobs"] = None
            text = choice["delta"].get("content")
            if not text or offsets is None:
                continue
            start = offset
            offset += len(text)
            first = index
            while index < len(entries) and offsets[index] < offset:
                index += 1
            if first == index or offsets[first] != start:
                continue
            selected = entries[first:index]
            if (
                offsets[index - 1] + len(selected[-1]["token"]) == offset
                and "".join(item["token"] for item in selected) == text
            ):
                choice["logprobs"] = {"content": selected}

    def _split(self, text: str, streaming: bool = False):
        from .core import chat_context_var
        from .tool_parsers.muse_tool_parser import _EOM, _START, _channels

        visible = chat_context_var.get({}).get(
            "reasoning_content", self.reasoning_content
        )
        reasoning, content = [], []
        for recipient, body, closed in _channels(text, streaming):
            if recipient == "self":
                if visible:
                    reasoning.append(body)
                continue
            if recipient in {"user", "commentary"}:
                if not self._preserve_tools:
                    content.append(body)
                    continue
                # Only the first plain text channel can omit its header.
                # Joining bodies before tool parsing can synthesize an EOM.
                if not content and not body.startswith("<"):
                    if body:
                        content.append(body)
                    continue
            elif not self._preserve_tools:
                continue
            if content and content[-1] != _EOM:
                content.append(_EOM)
            content.append(f"{_START} to={recipient}<|message|>{body}")
            if closed and recipient not in {"user", "commentary"}:
                content.append(_EOM)
        return "".join(reasoning), "".join(content)

    def extract_reasoning_content(self, model_output):
        if not isinstance(model_output, str):
            model_output = model_output["text"]
        reasoning, content = self._split(model_output)
        return reasoning or None, content

    def _stream_window(self, text: str) -> str:
        """Keep the active channel, undecided suffix and preceding channel kind."""
        # Amortize compaction over ordinary tokens.
        if len(text) <= 128:
            return text
        from .tool_parsers.abstract_tool_parser import ToolParser
        from .tool_parsers.muse_tool_parser import (
            _BOUNDARIES,
            _EOM,
            _START,
            _channels,
            _pending_tool_header,
        )

        # The base parser independently holds a partial reasoning marker.
        # Keep it outside the compacted portion, including its leading space.
        original = text
        if _EOM not in text:
            text = self._hold_partial_marker(
                text, (self.reasoning_start_tag, self.reasoning_end_tag)
            )
        prefix = _EOM if _EOM in text else ""
        for recipient, body, closed in _channels(text, True):
            if not closed:
                # Only a leading '<' changes framing. Never end the compact
                # body with '<' alone: it would become a held boundary.
                if not body:
                    return original
                held = ToolParser._partial_marker_length(text, _BOUNDARIES)
                if recipient == "self":
                    held += _pending_tool_header(text[: len(text) - held])
                tail = original[len(text) - held :]
                lead = "<x" if body.startswith("<") else "x"
                return f"{prefix}{_START} to={recipient}<|message|>{lead}{tail}"
            if recipient in {"user", "commentary"}:
                if body or prefix not in ("", _EOM):
                    prefix = f"{_START} to=user<|message|>x{_EOM}"
            elif recipient != "self":
                prefix = f"{_START} to=tool<|message|>{_EOM}"
        if text.endswith(_EOM):
            return prefix or _EOM
        return original

    def extract_reasoning_content_for_stream(
        self,
        previous_texts: List[str],
        text: str,
        *,
        finished: bool,
        keep_tags: bool = False,
    ) -> ChatCompletionChunkDelta:
        # The converter reads the last entry for logprob alignment. Keep
        # the parsing window beside it in the same per-choice history.
        raw = previous_texts[-1]
        window = [previous_texts[0]]
        delta = super().extract_reasoning_content_for_stream(
            window, text, finished=finished, keep_tags=keep_tags
        )
        previous_texts[:] = [self._stream_window(window[0]), raw + text]
        return delta

    extract_reasoning_content_for_tool_stream = extract_reasoning_content_for_stream

    def extract_reasoning_content_streaming(
        self, previous_text: str, current_text: str, delta_text: str
    ) -> ChatCompletionChunkDelta:
        before, old = self._split(previous_text, True)
        after, new = self._split(current_text, True)
        delta = ChatCompletionChunkDelta()
        if len(after) > len(before):
            delta["reasoning_content"] = after[len(before) :]
        if len(new) > len(old):
            delta["content"] = new[len(old) :]
        return delta

    def flush_streaming_content(
        self, chunk: CompletionChunk, history: List[str]
    ) -> Iterator[CompletionChunk]:
        """Only inject a non-terminal chunk if the final boundary releases text."""
        choices = chunk.get("choices")
        if not choices or len(choices) != 1:
            yield chunk
            return

        choice: Dict[str, Any] = dict(choices[0])
        tail = (
            choice["delta"].get("content") if "delta" in choice else choice.get("text")
        ) or ""
        if choice.get("finish_reason") is None:
            if tail:
                history.append(tail)
            yield chunk
            return

        previous = "".join(history)
        history.clear()
        from .tool_parsers.muse_tool_parser import _channels

        # A synthetic EOT may flush pending visible text, but must never
        # certify that an unfinished tool parameter really ended.
        boundary = tail + "<|eot|>"
        if self._preserve_tools:
            for recipient, _, closed in _channels(previous + tail, False):
                if not closed and recipient not in {"user", "self", "commentary"}:
                    boundary = tail
        # The shared converter only parses non-terminal chunks. Check the
        # actual channel delta so hidden reasoning and bare EOT emit nothing.
        release = self.extract_reasoning_content_streaming(
            previous, previous + boundary, boundary
        )
        pending: Dict[str, Any] = {
            "index": choice.get("index", 0),
            "finish_reason": None,
            "logprobs": None,
        }
        if "delta" in choice:
            delta = dict(choice["delta"])
            delta.pop("content", None)
            choice["delta"] = delta
            pending["delta"] = {"content": boundary}
        else:
            choice["text"] = ""
            pending["text"] = boundary

        if release:
            yield cast(CompletionChunk, {**chunk, "choices": [pending], "usage": None})
        yield cast(CompletionChunk, {**chunk, "choices": [choice]})

    def prepare_reasoning_content_sync(self, chunks: Iterator[CompletionChunk]):
        history: List[str] = []
        for chunk in chunks:
            yield from self.flush_streaming_content(chunk, history)

    async def prepare_reasoning_content_streaming(
        self, chunks: AsyncGenerator[CompletionChunk, None]
    ):
        history: List[str] = []
        async for chunk in chunks:
            for part in self.flush_streaming_content(chunk, history):
                yield part
