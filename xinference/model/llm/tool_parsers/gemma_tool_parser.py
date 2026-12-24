import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from . import register_tool_parser
from .abstract_tool_parser import ToolParser
from .argument_stream import ArgumentStart

logger = logging.getLogger(__name__)

ToolEvent = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]


@register_tool_parser("gemma")
class GemmaToolParser(ToolParser):
    """
    Tool parser for Gemma-4 style tool call blocks.

    Gemma emits tool invocations using tokens like:
        <|tool_call>call:get_weather{location:<|"|>Shanghai<|"|>}<tool_call|>
    where strings are wrapped with <|"|> ... <|"|>.
    """

    def __init__(self):
        self.tool_call_start_token = "<|tool_call>"
        self.tool_call_end_token = "<tool_call|>"
        self.string_token = '<|"|>'

        self.tool_call_regex = re.compile(
            r"(<\|tool_call\>.*?<tool_call\|>)", re.DOTALL
        )
        self.call_header_regex = re.compile(r"call\s*:\s*([^{\s]+)", re.IGNORECASE)

    @staticmethod
    def _quote_keys(text: str) -> str:
        # Gemma writes property names as-is, so a key may hold any character
        # except the structural ones, e.g. "城市", "user.name" or "max tokens".
        pattern = re.compile(
            r'(?P<prefix>[{,])\s*(?P<key>[^\s{}\[\],:"][^{}\[\],:"]*?)\s*:'
        )

        def repl(match: re.Match) -> str:
            prefix = match.group("prefix")
            key = match.group("key")
            return f'{prefix}"{key}":'

        while True:
            new_text, count = pattern.subn(repl, text)
            text = new_text
            if count == 0:
                break
        return text

    def _arguments_to_json(self, arg_block: str) -> str:
        """Rewrite Gemma's argument block as JSON.

        Gemma delimits strings with ``<|"|>`` rather than quoting them, so the
        text between two of those tokens is a literal: it may itself contain
        double quotes, backslashes or newlines, and re-emitting it verbatim
        would produce invalid JSON. Splitting on the delimiter therefore yields
        alternating segments — even indices are structural, odd ones are string
        contents — so each string is re-encoded and bare keys are quoted only in
        the structural text. A value containing something like ``a,b:c`` must
        not be mistaken for a key.
        """
        parts = arg_block.split(self.string_token)
        if len(parts) % 2 == 0:
            # an odd number of delimiters leaves a string open
            raise ValueError("Unterminated string in tool call arguments")
        return "".join(
            (
                json.dumps(part, ensure_ascii=False)
                if index % 2
                else self._quote_keys(part)
            )
            for index, part in enumerate(parts)
        )

    def _parse_arguments(self, arg_block: str) -> Dict[str, Any]:
        cleaned = arg_block.strip()
        if not cleaned:
            return {}
        return json.loads(self._arguments_to_json(cleaned))

    def _parse_tool_call_block(
        self, block: str
    ) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        content = block.strip()
        try:
            # Remove wrapper tokens
            if content.startswith(self.tool_call_start_token):
                content = content[len(self.tool_call_start_token) :]
            if content.endswith(self.tool_call_end_token):
                content = content[: -len(self.tool_call_end_token)]
            content = content.strip()

            match = self.call_header_regex.search(content)
            if not match:
                raise ValueError("Missing call header")
            func_name = match.group(1).strip()

            brace_start = content.find("{", match.end())
            brace_end = content.rfind("}")
            if brace_start == -1 or brace_end == -1 or brace_end < brace_start:
                args = {}
            else:
                args_str = content[brace_start : brace_end + 1]
                args = self._parse_arguments(args_str)
            return (None, func_name, args)
        except Exception as exc:
            logger.warning("Failed to parse Gemma tool call: %s, error: %s", block, exc)
            return (block, None, None)

    def _find_call_end(self, text: str, body_start: int) -> int:
        """Return the index of the ``<tool_call|>`` closing the call opened at
        ``body_start``, skipping any ``<|"|>...<|"|>`` string literals, or -1
        while the call (or a string inside it) is still open."""
        position = body_start
        str_token = self.string_token
        end_token = self.tool_call_end_token
        while True:
            end_index = text.find(end_token, position)
            if end_index == -1:
                return -1
            # Gemma string delimiters are unescaped and disjoint from <tool_call|>,
            # so an even count before end_index means it sits outside every string.
            if text.count(str_token, position, end_index) % 2 == 0:
                return end_index
            str_close = text.find(str_token, end_index + len(end_token))
            if str_close == -1:
                return -1
            position = str_close + len(str_token)

    def _open_call_body(self, text: str) -> Optional[int]:
        """Return the body offset of the unclosed call, skipping quoted tags."""
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        position = 0
        while True:
            open_index = text.find(start_token, position)
            if open_index == -1:
                return None
            body = open_index + len(start_token)
            close_index = self._find_call_end(text, body)
            if close_index == -1:
                return body
            position = close_index + len(end_token)

    def _iter_call_events(self, text: str, start: int, end: int) -> List[ToolEvent]:
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        events: List[ToolEvent] = []
        position = start
        while True:
            open_index = text.find(start_token, position, end)
            if open_index == -1:
                break
            body = open_index + len(start_token)
            close_index = self._find_call_end(text, body)
            if close_index == -1 or close_index + len(end_token) > end:
                break
            if open_index > position:
                events.append((text[position:open_index], None, None))
            block_end = close_index + len(end_token)
            events.append(self._parse_tool_call_block(text[open_index:block_end]))
            position = block_end
        if position < end:
            events.append((text[position:end], None, None))
        return events

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        if self.tool_call_start_token not in model_output:
            return [(model_output, None, None)]

        return self._iter_call_events(model_output, 0, len(model_output)) or [
            (model_output, None, None)
        ]

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        body = self._open_call_body(text)
        if body is None:
            return None
        opening_tag = body - len(self.tool_call_start_token)
        while body < len(text) and text[body].isspace():
            body += 1
        header = self.call_header_regex.match(text, body)
        if header is None:
            return None
        brace = text.find("{", header.end())
        if brace == -1:
            return None

        position = brace
        while (opening := text.find(self.string_token, position)) != -1:
            start = opening + len(self.string_token)
            closing = text.find(self.string_token, start)
            if closing != -1:
                position = closing + len(self.string_token)
                continue
            # Reuse the regular decoder for the prefix. A string nested in
            # an unfinished object or array cannot be completed this way.
            try:
                args = self._parse_arguments(
                    text[brace:start] + self.string_token + "}"
                )
            except ValueError:
                return None
            prefix = json.dumps(args, ensure_ascii=False)
            if not prefix.endswith('""}'):
                return None
            return ArgumentStart(
                header[1],
                start,
                prefix[:-2],
                self.string_token,
                call_position=opening_tag,
                close_frame=self._close_call,
            )
        return None

    def _close_call(self, text: str, start: int) -> int:
        # ArgumentStream passes the offset inside an open <|"|> string literal;
        # skip past that string's closing delimiter before scanning for the end tag.
        str_close = text.find(self.string_token, start)
        if str_close == -1:
            return -1
        return self._find_call_end(text, str_close + len(self.string_token))

    def extract_tool_calls_streaming(
        self,
        previous_texts: List[str],
        current_text: str,
        delta_text: str,
    ) -> Optional[Union[ToolEvent, List[ToolEvent]]]:
        prev_text = previous_texts[-1] if previous_texts else ""
        # Text after an unclosed start token belongs to a tool call that is
        # still streaming. Everything before it is settled: plain text and
        # complete tool call blocks. Emit only what became settled in this
        # chunk, in order, so that a second tool call is never sent as content
        # and text sharing a chunk with a tag is not dropped.
        start = self._settled_length(prev_text)
        end = self._settled_length(current_text)
        if end <= start:
            return None

        events = self._iter_call_events(current_text, start, end)
        return events[0] if len(events) == 1 else events

    def flush_streaming_content(self, text: str) -> Optional[str]:
        tail = text[self._settled_length(text) :]
        return tail if self.tool_call_start_token.startswith(tail) else None

    def _settled_length(self, text: str) -> int:
        """Return the length of the prefix of ``text`` that holds no unclosed
        tool call block."""
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        position = 0
        while True:
            open_index = text.find(start_token, position)
            if open_index == -1:
                return len(text) - self._partial_marker_length(text, (start_token,))
            close_index = self._find_call_end(text, open_index + len(start_token))
            if close_index == -1:
                return open_index
            position = close_index + len(end_token)
