import logging
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolParser,
    find_outside_tagged_values,
    flush_with_finish_reason,
    prompt_opens_reasoning_var,
)
from .argument_stream import ArgumentStart, tagged_string_start

logger = logging.getLogger(__name__)

ToolEvent = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]


@register_tool_parser("minimax")
class MiniMaxToolParser(ToolParser):
    """
    Tool parser implementation for MiniMax models.

    This parser handles MiniMax tool calls wrapped with <minimax:tool_call>
    tags and <invoke>/<parameter> blocks.
    """

    def __init__(self):
        super().__init__()
        self.think_start_token: str = "<think>"
        self.think_end_token: str = "</think>"
        self.tool_call_start_token: str = "<minimax:tool_call>"
        self.tool_call_end_token: str = "</minimax:tool_call>"

        self.think_regex = re.compile(r"<think>(.*?)</think>", re.DOTALL)
        self.tool_call_complete_regex = re.compile(
            r"<minimax:tool_call>(.*?)</minimax:tool_call>", re.DOTALL
        )
        self.tool_call_regex = re.compile(
            r"<minimax:tool_call>.*?</minimax:tool_call>|<minimax:tool_call>.*?$",
            re.DOTALL,
        )
        self.invoke_regex = re.compile(
            r"<invoke\s+name=\"([^\"]+)\">(.*?)</invoke>", re.DOTALL
        )
        self.param_regex = re.compile(
            r"<parameter\s+name=\"([^\"]+)\">(.*?)</parameter>", re.DOTALL
        )

    def _parse_param_value(self, value: str, name: Optional[str], key: str) -> Any:
        # A string value sits inline between the tags, so its whitespace is data.
        if self._is_string_parameter(name, key):
            return value
        value = value.strip()
        if not value:
            return value
        return self._decode_argument(name, key, value)

    def _find_tool_call_end(self, text: str, start: int, final: bool = False) -> int:
        return find_outside_tagged_values(
            text,
            self.tool_call_end_token,
            start,
            self._PARAMETER_START,
            self._PARAMETER_END,
            self.tool_call_start_token,
            final,
            value_start_pattern=self._PARAMETER_TAG,
            recovery_pattern=self._NEXT_BLOCK_PATTERN,
        )

    def _tool_call_blocks(
        self, text: str, position: int = 0, final: bool = False
    ) -> Iterator[Tuple[int, int]]:
        """Yield the ``(start, end)`` span of every complete tool call block."""
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        while (start := text.find(start_token, position)) != -1:
            end = self._find_tool_call_end(text, start + len(start_token), final=final)
            if end == -1:
                return
            position = end + len(end_token)
            yield start, position

    def _invoke_blocks(
        self, text: str, start: int, end: int, final: bool = False
    ) -> Iterator[Tuple[int, int, int, str]]:
        """Yield ``(start, body_start, body_end, name)`` for complete invokes."""
        position = start
        while (invoke_start := text.find(self._INVOKE_START, position, end)) != -1:
            match = self._INVOKE_OPEN.match(text, invoke_start)
            if match is None or match.end() > end:
                position = invoke_start + len(self._INVOKE_START)
                continue
            close = find_outside_tagged_values(
                text[:end] if end < len(text) else text,
                self._INVOKE_END,
                match.end(),
                self._PARAMETER_START,
                self._PARAMETER_END,
                self._INVOKE_START,
                final,
                value_start_pattern=self._PARAMETER_TAG,
                recovery_pattern=self._NEXT_INVOKE_PATTERN,
            )
            if close == -1:
                return
            yield invoke_start, match.end(), close, match[1]
            position = close + len(self._INVOKE_END)

    def _parse_invoke_calls(
        self, tool_block: str, final: bool = False
    ) -> List[Tuple[str, Dict[str, Any]]]:
        results = []
        for _, body_start, body_end, name in self._invoke_blocks(
            tool_block, 0, len(tool_block), final=final
        ):
            args: Dict[str, Any] = {}
            for key, val in self.param_regex.findall(tool_block, body_start, body_end):
                args[key] = self._parse_param_value(val, name, key)
            results.append((name, args))
        return results

    def _get_function_calls_streaming(self, model_output: str) -> List[str]:
        matched_ranges = self.tool_call_regex.findall(model_output)
        return matched_ranges

    def is_contain_think(self, model_output: str) -> bool:
        return self.think_regex.search(model_output) is not None

    def _has_unclosed_tool_call(self, text: str) -> bool:
        if not text:
            return True
        start_count = text.count(self.tool_call_start_token)
        end_count = text.count(self.tool_call_end_token)
        return start_count > end_count

    def _settled_length(self, text: str) -> int:
        """Return the length of the prefix of ``text`` that holds no unclosed
        tool call block and no trailing piece of a start tag."""
        position = 0
        for _, position in self._tool_call_blocks(text):
            pass
        open_index = text.find(self.tool_call_start_token, position)
        if open_index != -1:
            return open_index
        return len(text) - self._partial_marker_length(
            text, [self.tool_call_start_token]
        )

    def _tool_markup(self, text: str, final: bool = False) -> str:
        """Blank reasoning, which may still be open, so tags quoted in it stay text."""
        parts = []
        position = 0
        if prompt_opens_reasoning_var.get():
            close = text.find(self.think_end_token)
            if close == -1:
                return " " * len(text)
            position = close + len(self.think_end_token)
            parts.append(" " * position)
        while True:
            think = text.find(self.think_start_token, position)
            if think == -1:
                break
            block = text.find(self.tool_call_start_token, position, think)
            if block != -1:
                # A tool call argument may quote the reasoning tag.
                close = self._find_tool_call_end(
                    text, block + len(self.tool_call_start_token), final=final
                )
                if close == -1:
                    break
                end = close + len(self.tool_call_end_token)
                parts.append(text[position:end])
                position = end
                continue
            close = text.find(self.think_end_token, think + len(self.think_start_token))
            end = len(text) if close == -1 else close + len(self.think_end_token)
            parts.append(text[position:think])
            parts.append(" " * (end - think))
            position = end
        parts.append(text[position:])
        return "".join(parts)

    def _settled_events(
        self, text: str, markup: str, start: int, end: int, final: bool = False
    ) -> List[ToolEvent]:
        """Return the plain text and every invoke of each closed block in a range."""
        events: List[ToolEvent] = []
        position = start
        for block_start, block_end in self._tool_call_blocks(
            markup, start, final=final
        ):
            if block_start >= end:
                break
            if block_start > position:
                events.append((text[position:block_start], None, None))
            block = text[block_start:block_end]
            invokes = self._parse_invoke_calls(block, final=True)
            if invokes:
                events.extend((None, name, args) for name, args in invokes)
            else:
                events.append((block, None, None))
            position = block_end
        if position < end:
            events.append((text[position:end], None, None))
        return events

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        # Only a closed block is a call, as in streaming. A truncated one stays
        # text, so the response keeps its finish reason.
        markup = self._tool_markup(model_output, final=True)
        return self._settled_events(
            model_output, markup, 0, len(model_output), final=True
        ) or [(model_output, None, None)]

    _INVOKE_START = "<invoke"
    _INVOKE_END = "</invoke>"
    _PARAMETER_START = "<parameter"
    _PARAMETER_END = "</parameter>"
    _PARAMETER_TAG = re.compile(r'<parameter\s+name="[^"]+">')
    _NEXT_INVOKE_PATTERN = re.compile(
        r'\s*<invoke\s+name="[^"]+">\s*<parameter\s+name="[^"]+">'
    )
    _NEXT_BLOCK_PATTERN = re.compile(
        r'\s*<minimax:tool_call>\s*<invoke\s+name="[^"]+">\s*<parameter\s+name="[^"]+">'
    )
    _INVOKE_OPEN = re.compile(r'\s*<invoke\s+name="([^"]+)">')
    _PARAMETER_OPEN = re.compile(r'\s*<parameter\s+name="(?P<key>[^"]+)">')

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        markup = self._tool_markup(text)
        body = self._settled_length(markup)
        if not markup.startswith(self.tool_call_start_token, body):
            return None
        body += len(self.tool_call_start_token)
        invoke_start: int = body
        preceding = 0
        for _, _, close, _ in self._invoke_blocks(text, body, len(text)):
            invoke_start = close + len(self._INVOKE_END)
            preceding += 1
        match = self._INVOKE_OPEN.match(text, invoke_start)
        if match is None:
            return None
        name = match[1]

        def parse_completed(completed: str) -> Dict[str, Any]:
            return {
                key: self._parse_param_value(value, name, key)
                for key, value in self.param_regex.findall(completed)
            }

        return tagged_string_start(
            text,
            match.end(),
            name,
            self._PARAMETER_OPEN,
            self._PARAMETER_END,
            parse_completed,
            preceding_calls=preceding,
        )

    def flush_streaming_content(self, text: str) -> Optional[str]:
        # Streaming holds back an ending that may start the tool call tag.
        # When the stream ends there, it was plain text.
        markup = self._tool_markup(text)
        settled = self._settled_length(markup)
        if markup.startswith(self.tool_call_start_token, settled):
            return None
        return text[settled:] or None

    @flush_with_finish_reason
    def flush_streaming_tool_calls(self, text: str) -> List[ToolEvent]:
        """Return calls held back because an unclosed parameter hid their end."""
        settled = self._settled_length(self._tool_markup(text))
        markup = self._tool_markup(text, final=True)
        if not any(self._tool_call_blocks(markup, settled, final=True)):
            return []
        return self._settled_events(text, markup, settled, len(text), final=True)

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> Optional[Union[ToolEvent, List[ToolEvent]]]:
        try:
            markup = self._tool_markup(current_text)
            previous = current_text[: len(current_text) - len(delta_text)]
            start = self._settled_length(self._tool_markup(previous))
            end = self._settled_length(markup)
            if self.tool_call_start_token not in markup:
                # Hold back a trailing piece that may start the tool call tag,
                # and release it once it turns out to be text.
                if end <= start:
                    return None if delta_text else (delta_text, None, None)
                return (current_text[start:end], None, None)

            # Text after an unclosed start tag belongs to a tool call block
            # that is still streaming. Emit only what became settled in this
            # chunk: plain text, and every invoke of each block that closed.
            if end <= start:
                return None

            events = self._settled_events(current_text, markup, start, end)
            return events[0] if len(events) == 1 else events
        except Exception as e:
            logger.error("Error in MiniMax streaming tool call extraction: %s", e)
            raise
