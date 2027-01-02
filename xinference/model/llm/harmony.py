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

import re
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    AsyncGenerator,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
    cast,
)

if TYPE_CHECKING:
    from ...types import (
        ChatCompletion,
        ChatCompletionChunk,
        ChatCompletionLogprob,
        ChatCompletionLogprobs,
    )


def _optional_prefix(marker: str) -> str:
    """A pattern for any incomplete start of ``marker``, or nothing."""
    return f"(?:{'|'.join(re.escape(marker[:i]) for i in range(len(marker), 0, -1))})?"


# gpt-oss can name a content type between the final channel and its message, as
# in "<|channel|>final <|constrain|>json<|message|>" or
# "<|channel|>final json<|message|>". Whitespace or "<|constrain|>" must separate the
# two, so "finally" is not a final channel. The length limits keep other text flowing.
_FINAL_HEADER = r"(?:<\|start\|>assistant)?<\|channel\|>final"
_CONTENT_TYPE = r"(?:\s{1,8}|\s{0,8}<\|constrain\|>)[^<\n]{0,64}"
_TYPED_FINAL_RE = re.compile(rf"{_FINAL_HEADER}{_CONTENT_TYPE}<\|message\|>")
_PARTIAL_TYPED_FINAL_RE = re.compile(
    rf"{_FINAL_HEADER}(?:{_CONTENT_TYPE}{_optional_prefix('<|message|>')}"
    rf"|\s{{0,8}}{_optional_prefix('<|constrain|>')})\Z"
)


_Channel = Literal["analysis", "final"]
_HarmonyEvent = Union[
    Tuple[Literal["text"], str, List[int]],
    Tuple[Literal["marker"], _Channel],
]


class HarmonyStreamParser:
    _COMPACT_ANALYSIS = "analysis"
    _COMPACT_FINAL = "assistantfinal"
    _COMPACT_START_HEADERS: Tuple[Tuple[str, _Channel], ...] = (
        (_COMPACT_ANALYSIS, "analysis"),
        (_COMPACT_FINAL, "final"),
    )
    _MARKERS: Tuple[Tuple[str, Optional[_Channel]], ...] = (
        ("<|start|>assistant<|channel|>analysis<|message|>", "analysis"),
        ("<|start|>assistant<|channel|>final<|message|>", "final"),
        ("<|channel|>analysis<|message|>", "analysis"),
        ("<|channel|>final<|message|>", "final"),
        ("<|end|>", None),
        ("<|return|>", None),
        ("<|endoftext|>", None),
    )

    def __init__(self, structured_output: bool = False, track_positions: bool = False):
        # Current channel: either 'analysis', 'final', or None if not started yet
        self.current_channel: Optional[str] = None
        # Legacy compact streams reuse a parser across messages. Raw Harmony
        # framing is unambiguous, so only compact channels enable bare
        # ``analysis`` / ``assistantfinal`` transitions.
        self._final_channel_is_raw = False
        self._analysis_channel_is_raw = False
        self._analysis_emitted_content = False
        self._saw_framing = False
        # Buffer for accumulating text when looking for 'assistantfinal' marker
        self.buffer = ""
        # Raw vLLM control tokens can be split across streaming chunks.
        self._marker_buffer = ""
        # Constrained decoding can suppress the final-channel marker and leave
        # a bare ``analysis`` prefix before the JSON value.
        self.structured_output = structured_output
        self._track_positions = track_positions
        self._input_offset = 0
        self._marker_offset = 0
        self._buffer_positions: List[int] = []
        self.final_spans: List[Tuple[int, int]] = []

    @property
    def consumed_offset(self) -> int:
        """Raw text before this offset can no longer be held by the parser."""
        return min(
            [self._marker_offset] + [p for p in self._buffer_positions if p >= 0]
        )

    def _segment(
        self, channel: str, content: str, positions: List[int]
    ) -> Dict[str, str]:
        if channel == "final":
            for position in positions:
                if position < 0:
                    continue
                if self.final_spans and self.final_spans[-1][1] == position:
                    start, _ = self.final_spans[-1]
                    self.final_spans[-1] = (start, position + 1)
                else:
                    self.final_spans.append((position, position + 1))
        return {"channel": channel, "content": content}

    def _normalize_markers(self, text: str) -> List[_HarmonyEvent]:
        """Convert raw Harmony control tokens into explicit text and marker events."""
        self._marker_buffer += text
        self._input_offset += len(text)
        events: List[_HarmonyEvent] = []
        marker_texts = [marker for marker, _ in self._MARKERS]
        while self._marker_buffer:
            matches: List[Tuple[int, str, Optional[_Channel]]] = [
                (self._marker_buffer.find(marker), marker, channel)
                for marker, channel in self._MARKERS
                if self._marker_buffer.find(marker) >= 0
            ]
            typed = _TYPED_FINAL_RE.search(self._marker_buffer)
            if typed:
                matches.append((typed.start(), typed.group(), "final"))
            if matches:
                position, marker, channel = min(
                    matches, key=lambda item: (item[0], -len(item[1]))
                )
                if position > 0:
                    positions = (
                        list(range(self._marker_offset, self._marker_offset + position))
                        if self._track_positions
                        else []
                    )
                    events.append(("text", self._marker_buffer[:position], positions))
                if channel is not None:
                    events.append(("marker", channel))
                self._marker_offset += position + len(marker)
                self._marker_buffer = self._marker_buffer[position + len(marker) :]
                continue

            safe_length = len(self._marker_buffer)
            for marker in marker_texts:
                for width in range(1, min(len(marker), len(self._marker_buffer)) + 1):
                    if self._marker_buffer.endswith(marker[:width]):
                        safe_length = min(safe_length, len(self._marker_buffer) - width)
            partial = _PARTIAL_TYPED_FINAL_RE.search(self._marker_buffer)
            if partial:
                safe_length = min(safe_length, partial.start())
            if safe_length == 0:
                break
            positions = (
                list(range(self._marker_offset, self._marker_offset + safe_length))
                if self._track_positions
                else []
            )
            events.append(("text", self._marker_buffer[:safe_length], positions))
            self._marker_offset += safe_length
            self._marker_buffer = self._marker_buffer[safe_length:]
        return events

    def _clear_buffer(self) -> None:
        self.buffer = ""
        self._buffer_positions = []

    def _consume_structured_analysis(self) -> List[Dict[str, str]]:
        """Resolve a possible bare analysis prefix in constrained output."""
        stripped = self.buffer.lstrip()
        if not stripped:
            return []
        if not self._analysis_emitted_content and stripped[0] in "[{":
            positions = self._buffer_positions[len(self.buffer) - len(stripped) :]
            self.current_channel = "final"
            self._analysis_emitted_content = False
            self._clear_buffer()
            return [self._segment("final", stripped, positions)]
        content = self.buffer
        self._analysis_emitted_content = True
        self._clear_buffer()
        return [{"channel": "analysis", "content": content}]

    def _handle_marker(self, channel: _Channel) -> List[Dict[str, str]]:
        """Apply an unambiguous raw Harmony channel header."""
        segments: List[Dict[str, str]] = []
        if self.current_channel == "analysis" and self.buffer:
            segments.append({"channel": "analysis", "content": self.buffer})
        elif self.current_channel is None and self.structured_output and self.buffer:
            segments.append(self._segment("final", self.buffer, self._buffer_positions))
        self._clear_buffer()
        self.current_channel = channel
        self._analysis_channel_is_raw = channel == "analysis"
        self._final_channel_is_raw = channel == "final"
        self._analysis_emitted_content = False
        self._saw_framing = True
        return segments

    def _handle_text(self, text: str, positions: List[int]) -> List[Dict[str, str]]:
        """Parse literal text after raw Harmony markers have been separated out."""
        if not text:
            return []
        segments: List[Dict[str, str]] = []

        if self.current_channel == "analysis":
            self.buffer += text
            self._buffer_positions.extend(positions)
            if self._analysis_channel_is_raw:
                segments.append({"channel": "analysis", "content": self.buffer})
                self._clear_buffer()
                return segments
            if self.structured_output and not self._analysis_emitted_content:
                stripped = self.buffer.lstrip()
                if stripped and stripped[0] in "[{":
                    return self._consume_structured_analysis()
            final_pos = self.buffer.find(self._COMPACT_FINAL)
            if final_pos >= 0:
                before = self.buffer[:final_pos]
                after = self.buffer[final_pos + len(self._COMPACT_FINAL) :]
                after_positions = self._buffer_positions[
                    final_pos + len(self._COMPACT_FINAL) :
                ]
                if before:
                    segments.append({"channel": "analysis", "content": before})
                self.current_channel = "final"
                self._final_channel_is_raw = False
                self._analysis_channel_is_raw = False
                self._analysis_emitted_content = False
                self._clear_buffer()
                if after:
                    segments.extend(self._handle_text(after, after_positions))
                return segments
            if any(
                self.buffer.endswith(self._COMPACT_FINAL[:i])
                for i in range(1, len(self._COMPACT_FINAL))
            ):
                return segments
            if self.structured_output:
                return self._consume_structured_analysis()
            if self.buffer:
                if self.buffer.strip():
                    self._analysis_emitted_content = True
                segments.append({"channel": "analysis", "content": self.buffer})
                self._clear_buffer()
            return segments

        if self.current_channel == "final":
            # Raw channel markers are unambiguous. A literal word such as
            # ``analysis`` can be a valid final answer and must stay content.
            if (
                not self.structured_output
                and not self._final_channel_is_raw
                and text.startswith(self._COMPACT_ANALYSIS)
            ):
                self.current_channel = None
                self._clear_buffer()
                return self._handle_text(text, positions)
            return [self._segment("final", text, positions)]

        self.buffer += text
        self._buffer_positions.extend(positions)
        for header, channel in self._COMPACT_START_HEADERS:
            if self.buffer.startswith(header):
                rest = self.buffer[len(header) :]
                rest_positions = self._buffer_positions[len(header) :]
                self.current_channel = channel
                self._analysis_channel_is_raw = False
                self._final_channel_is_raw = False
                self._analysis_emitted_content = False
                self._saw_framing = True
                self._clear_buffer()
                if rest:
                    return self._handle_text(rest, rest_positions)
                return segments
        if any(
            header.startswith(self.buffer) for header, _ in self._COMPACT_START_HEADERS
        ):
            return segments
        if self.structured_output:
            content = self.buffer
            content_positions = self._buffer_positions
            self.current_channel = "final"
            self._final_channel_is_raw = False
            self._clear_buffer()
            segments.append(self._segment("final", content, content_positions))
            return segments
        self._clear_buffer()
        return segments

    def feed(self, text: str) -> List[Dict[str, str]]:
        """Feed one stream chunk and return parsed channel segments."""
        segments: List[Dict[str, str]] = []
        for event in self._normalize_markers(text):
            if event[0] == "marker":
                segments.extend(self._handle_marker(event[1]))
            else:
                segments.extend(self._handle_text(event[1], event[2]))
        return segments

    def flush(self) -> List[Dict[str, str]]:
        """Flush text held while checking for a marker split across chunks."""
        segments: List[Dict[str, str]] = []
        pending_marker = self._marker_buffer
        positions = (
            list(range(self._marker_offset, self._input_offset))
            if self._track_positions
            else []
        )
        self._marker_offset = self._input_offset
        self._marker_buffer = ""
        if pending_marker:
            if self.current_channel is None:
                if self.structured_output and self.buffer:
                    segments.append(
                        self._segment("final", self.buffer, self._buffer_positions)
                    )
                self._clear_buffer()
                self.current_channel = "final"
                segments.append(self._segment("final", pending_marker, positions))
            else:
                segments.extend(self._handle_text(pending_marker, positions))
        if self.buffer:
            if self.current_channel is not None:
                segments.append(
                    self._segment(
                        self.current_channel, self.buffer, self._buffer_positions
                    )
                )
            elif self.structured_output:
                self.current_channel = "final"
                segments.append(
                    self._segment("final", self.buffer, self._buffer_positions)
                )
            self._clear_buffer()
        return segments


class _HarmonyLogprobs:
    """Keep token metadata until its raw text has been classified by the parser."""

    def __init__(self) -> None:
        self._offset = 0
        self._requested = False
        self._pending: List[Tuple[int, int, "ChatCompletionLogprob", int]] = []

    def add(self, text: str, logprobs: Optional["ChatCompletionLogprobs"]) -> None:
        self._requested |= logprobs is not None
        entries = (logprobs.get("content") or []) if logprobs is not None else []
        # Unknown-probability tokens can be omitted by the chat converter.
        # Only use unambiguous matches; never guess which repeated token has
        # a probability or attach hidden reasoning to visible content.
        starts = []
        cursor = 0
        for entry in entries:
            token = entry["token"]
            start = text.find(token, cursor) if token else -1
            starts.append(start)
            if start >= 0:
                cursor = start + len(token)
        cursor = len(text)
        for entry, start in reversed(list(zip(entries, starts))):
            token = entry["token"]
            end_start = text.rfind(token, 0, cursor) if token else -1
            if end_start >= 0:
                cursor = end_start
            if start >= 0 and start == end_start:
                self._pending.append(
                    (self._offset + start, self._offset + start + len(token), entry, 0)
                )
        self._pending.sort(key=lambda item: item[0])
        self._offset += len(text)

    def take(self, parser: HarmonyStreamParser) -> Optional["ChatCompletionLogprobs"]:
        visible = []
        pending = []
        consumed_offset = parser.consumed_offset
        for start, end, entry, covered in self._pending:
            covered += sum(
                max(0, min(end, right) - max(start, left))
                for left, right in parser.final_spans
            )
            if end <= consumed_offset:
                # A token straddling framing/analysis is not a final token.
                # Do not fabricate a probability for a sliced token string.
                if covered == end - start:
                    visible.append(entry)
            else:
                pending.append((start, end, entry, covered))
        self._pending = pending
        parser.final_spans.clear()
        return {"content": visible} if self._requested else None


async def async_stream_harmony_chat_completion(
    chunks: Union[
        "ChatCompletion",
        AsyncGenerator["ChatCompletionChunk", None],
    ],
    expose_reasoning: bool = True,
    structured_output: bool = False,
) -> AsyncGenerator[Union["ChatCompletion", "ChatCompletionChunk"], None]:
    """
    Parse Harmony-formatted content from either a full ChatCompletion (non-streaming)
    or an async stream of ChatCompletionChunk (streaming), using the HarmonyStreamParser defined in this file.

    Yields parsed objects incrementally.
    """

    # --- Non-streaming: ChatCompletion ---
    if isinstance(chunks, dict) and chunks.get("object") == "chat.completion":
        out_data = deepcopy(chunks)

        for message_choice in out_data["choices"]:
            parser = HarmonyStreamParser(
                structured_output=structured_output,
                track_positions=message_choice.get("logprobs") is not None,
            )
            logprobs = _HarmonyLogprobs()
            msg = message_choice["message"]

            # Backup original content & reasoning
            original_content = msg.get("content") or ""
            original_reasoning = msg.get("reasoning_content") or ""
            logprobs.add(original_content, message_choice.get("logprobs"))

            # Reset fields before parsing
            msg["content"] = ""
            msg["reasoning_content"] = ""
            msg.setdefault("tool_calls", [])

            # Feed original content and flush a literal partial marker at EOF.
            segments = parser.feed(original_content)
            segments.extend(parser.flush())
            for seg in segments:
                ch, c = seg["channel"], seg["content"]
                if ch == "final":
                    msg["content"] = (msg.get("content") or "") + c
                elif ch == "analysis":
                    msg["reasoning_content"] += c
                elif ch == "tool":
                    msg["tool_calls"].append(c)

            # Parse pre-populated reasoning separately so it never leaks into final content.
            if original_reasoning:
                reasoning_parser = HarmonyStreamParser(
                    structured_output=False, track_positions=False
                )
                reasoning_segments = reasoning_parser.feed(original_reasoning)
                reasoning_segments.extend(reasoning_parser.flush())
                if reasoning_parser._saw_framing:
                    for seg in reasoning_segments:
                        ch, c = seg["channel"], seg["content"]
                        if ch == "analysis":
                            msg["reasoning_content"] += c
                        elif ch == "tool":
                            msg["tool_calls"].append(c)
                else:
                    msg["reasoning_content"] += original_reasoning

            # Clean up reasoning_content: set to None if no reasoning content was parsed
            if not msg["reasoning_content"] and not original_reasoning:
                msg["reasoning_content"] = None  # type: ignore
            if not expose_reasoning:
                msg.pop("reasoning_content", None)
            if message_choice.get("logprobs") is not None:
                message_choice["logprobs"] = logprobs.take(parser)

        yield out_data

    else:
        parsers_per_choice: Dict[int, HarmonyStreamParser] = {}
        logprobs_per_choice: Dict[int, _HarmonyLogprobs] = {}
        last_chunk = None
        stream_chunks = cast(AsyncGenerator["ChatCompletionChunk", None], chunks)

        async for chunk in stream_chunks:
            last_chunk = chunk
            if not chunk.get("choices"):
                if chunk.get("usage") is not None:
                    flushed_choices: List[Dict[str, object]] = []
                    for i, parser in parsers_per_choice.items():
                        segments = parser.flush()
                        if not segments:
                            continue
                        content = "".join(
                            seg["content"]
                            for seg in segments
                            if seg["channel"] == "final"
                        )
                        reasoning = "".join(
                            seg["content"]
                            for seg in segments
                            if seg["channel"] == "analysis"
                        )
                        metadata_delta: Dict[str, object] = {"content": content}
                        if expose_reasoning and reasoning:
                            metadata_delta["reasoning_content"] = reasoning
                        flushed_choice: Dict[str, object] = {
                            "index": i,
                            "delta": metadata_delta,
                            "finish_reason": None,
                        }
                        filtered_logprobs = logprobs_per_choice[i].take(parser)
                        if filtered_logprobs is not None:
                            flushed_choice["logprobs"] = filtered_logprobs
                        flushed_choices.append(flushed_choice)
                    if flushed_choices:
                        yield cast(
                            "ChatCompletionChunk",
                            {
                                "id": chunk["id"],
                                "model": chunk["model"],
                                "object": chunk["object"],
                                "created": chunk["created"],
                                "choices": flushed_choices,
                            },
                        )
                # Preserve usage-only and terminal metadata chunks.
                yield chunk
                continue

            output_choices: List[Dict[str, object]] = []
            out_chunk: Dict[str, object] = {
                "id": chunk["id"],
                "model": chunk["model"],
                "object": chunk["object"],
                "created": chunk["created"],
                "choices": output_choices,
            }
            if chunk.get("usage") is not None:
                out_chunk["usage"] = chunk["usage"]

            for stream_choice in chunk["choices"]:
                i = stream_choice["index"]
                stream_delta = stream_choice.get("delta", {})
                text = stream_delta.get("content") or ""
                parser = parsers_per_choice.setdefault(
                    i,
                    HarmonyStreamParser(
                        structured_output=structured_output, track_positions=True
                    ),
                )
                logprobs = logprobs_per_choice.setdefault(i, _HarmonyLogprobs())
                logprobs.add(text, stream_choice.get("logprobs"))
                segments = parser.feed(text)
                if stream_choice.get("finish_reason") is not None:
                    segments.extend(parser.flush())

                content_parts: List[str] = []
                reasoning_parts: List[str] = []
                tool_parts: List[str] = []
                for seg in segments:
                    if seg["channel"] == "final":
                        content_parts.append(seg["content"])
                    elif seg["channel"] == "analysis":
                        reasoning_parts.append(seg["content"])
                    elif seg["channel"] == "tool":
                        tool_parts.append(seg["content"])

                content = "".join(content_parts)
                reasoning_content = "".join(reasoning_parts)
                curr_delta: Dict[str, object] = {"content": content}
                if tool_parts:
                    curr_delta["tool_calls"] = tool_parts
                if expose_reasoning:
                    curr_delta["reasoning_content"] = reasoning_content
                role = stream_delta.get("role")
                if role is not None:
                    curr_delta["role"] = role
                    if (
                        stream_delta.get("content") is None
                        and not content
                        and not reasoning_content
                    ):
                        curr_delta["content"] = None

                if reasoning_content:
                    if not content:
                        curr_delta["content"] = None
                elif content and expose_reasoning:
                    curr_delta["reasoning_content"] = None
                elif (
                    stream_choice.get("finish_reason") is not None and expose_reasoning
                ):
                    curr_delta["reasoning_content"] = None

                output_choice: Dict[str, object] = {
                    "index": i,
                    "delta": curr_delta,
                    "finish_reason": stream_choice.get("finish_reason"),
                }
                choice_logprobs = logprobs.take(parser)
                if choice_logprobs is not None:
                    output_choice["logprobs"] = choice_logprobs
                if "stop_sequence" in stream_choice:
                    output_choice["stop_sequence"] = stream_choice["stop_sequence"]
                output_choices.append(output_choice)

            def has_visible_output(choice: Dict[str, object]) -> bool:
                choice_delta = choice.get("delta")
                if not isinstance(choice_delta, dict):
                    return choice.get("finish_reason") is not None
                return bool(
                    choice_delta.get("content")
                    or choice_delta.get("reasoning_content")
                    or choice_delta.get("role")
                    or choice.get("finish_reason") is not None
                )

            has_content = any(has_visible_output(choice) for choice in output_choices)
            if has_content:
                yield cast("ChatCompletionChunk", out_chunk)

        # A generator can end without a terminal choice. Preserve a literal
        # suffix held while checking for a split raw control marker.
        if last_chunk is not None:
            for i, parser in parsers_per_choice.items():
                segments = parser.flush()
                if not segments:
                    continue
                content = "".join(
                    seg["content"] for seg in segments if seg["channel"] == "final"
                )
                reasoning = "".join(
                    seg["content"] for seg in segments if seg["channel"] == "analysis"
                )
                flush_delta: Dict[str, object] = {"content": content}
                if expose_reasoning and reasoning:
                    flush_delta["reasoning_content"] = reasoning
                flush_choice: Dict[str, object] = {
                    "index": i,
                    "delta": flush_delta,
                    "finish_reason": None,
                }
                filtered_logprobs = logprobs_per_choice[i].take(parser)
                if filtered_logprobs is not None:
                    flush_choice["logprobs"] = filtered_logprobs
                yield cast(
                    "ChatCompletionChunk",
                    {
                        "id": last_chunk["id"],
                        "model": last_chunk["model"],
                        "object": last_chunk["object"],
                        "created": last_chunk["created"],
                        "choices": [flush_choice],
                    },
                )


async def async_stream_harmony_chat_completion_chunks(
    chunks: AsyncGenerator["ChatCompletionChunk", None],
    expose_reasoning: bool = True,
    structured_output: bool = False,
) -> AsyncGenerator["ChatCompletionChunk", None]:
    """Typed streaming adapter for ``async_stream_harmony_chat_completion``."""
    parsed = async_stream_harmony_chat_completion(
        chunks,
        expose_reasoning=expose_reasoning,
        structured_output=structured_output,
    )
    try:
        async for chunk in parsed:
            yield cast("ChatCompletionChunk", chunk)
    finally:
        # ``async for`` closes neither the parser nor its source when this
        # adapter is closed early; close both so the engine aborts the request,
        # the source even if closing the parser fails.
        try:
            await parsed.aclose()
        finally:
            await chunks.aclose()


async def parse_harmony_chat_completion(
    completion: "ChatCompletion",
    expose_reasoning: bool = True,
    structured_output: bool = False,
) -> "ChatCompletion":
    """Typed non-streaming adapter for ``async_stream_harmony_chat_completion``."""
    async for parsed in async_stream_harmony_chat_completion(
        completion,
        expose_reasoning=expose_reasoning,
        structured_output=structured_output,
    ):
        return cast("ChatCompletion", parsed)
    raise RuntimeError("Harmony completion parser returned no completion")
