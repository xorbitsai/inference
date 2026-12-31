# Copyright 2026 Xinference Holdings Pte. Ltd
import re
from typing import Any, Optional

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolParser,
    find_outside_tagged_values,
    output_truncated_var,
    prompt_opens_reasoning_var,
    request_tool_state_var,
    request_tools_var,
)
from .argument_stream import requested_tool

ToolEvent = tuple[Optional[str], Optional[str], Optional[dict[str, Any]]]


@register_tool_parser("hy4")
class Hy4ToolParser(ToolParser):
    """Parse Hy4 XML outside reasoning. Keep stream progress local to each request."""

    filters_plain_text = True
    _group = "<tool_calls:opensource>"
    _group_end = "</tool_calls:opensource>"
    _call = "<tool_call:opensource>"
    _end = "</tool_call:opensource>"
    _value = "<arg_value:opensource>"
    _value_end = "</arg_value:opensource>"
    _think_end = "</think:opensource>"
    _markers = (_group, _call, _group_end)
    _marker = re.compile("|".join(map(re.escape, _markers)))
    # A new argument header can reveal a missing value terminator even
    # across complete zero-argument calls. A bare value tag is still data.
    _call_header = r"\s*<tool_call:opensource>\s*[^<>\s][^<>]*"
    _sibling_argument = re.compile(
        rf"(?:{_call_header}</tool_call:opensource>)*"
        rf"{_call_header}"
        r"<arg_key:opensource>[^<>]+</arg_key:opensource>\s*"
        r"<arg_value:opensource>"
    )
    _argument = re.compile(
        r"<arg_key:opensource>([^<>]+)</arg_key:opensource>\s*"
        r"<arg_value:opensource>(.*?)</arg_value:opensource>\s*",
        re.DOTALL,
    )

    @staticmethod
    def _is_declared_tool(name: str) -> bool:
        return request_tools_var.get() is None or requested_tool(name)

    def _parse_call(self, block: str) -> ToolEvent:
        body = block[len(self._call) : -len(self._end)].strip()
        name = body.split("<", 1)[0].strip()
        if not name or not self._is_declared_tool(name):
            return block, None, None
        pos = body.find("<")
        if pos == -1:
            return None, name, {}
        arguments = {}
        while pos < len(body):
            match = self._argument.match(body, pos)
            if not match or not (key := match[1].strip()) or key in arguments:
                return block, None, None
            arguments[key] = self._decode_argument(name, key, match[2])
            pos = match.end()
        return None, name, arguments

    def _next_call(self, text: str, pos: int, end: int) -> int:
        """Find a sibling before the closing tag, skipping literal XML in values."""
        sibling = text.find(self._call, pos, end)
        while sibling >= 0:
            opening = text.find(self._value, pos, sibling)
            if opening < 0:
                return sibling
            closing = text.find(self._value_end, opening + len(self._value), end)
            if closing < 0:
                return -1
            pos = closing + len(self._value_end)
            if pos > sibling:
                sibling = text.find(self._call, pos, end)
        return -1

    def _scan(self, text: str, pos: int, final: bool) -> tuple[list[ToolEvent], int]:
        events: list[ToolEvent] = []
        while match := self._marker.search(text, pos):
            start = match.start()
            if start > pos:
                events.append((text[pos:start], None, None))
            pos = match.end()
            if match[0] != self._call:
                continue
            end = find_outside_tagged_values(
                text,
                self._end,
                pos,
                self._value,
                self._value_end,
                self._call,
                final,
                recovery_pattern=self._sibling_argument,
            )
            if end < 0:
                if final:
                    events.append((text[start:], None, None))
                return events, start
            sibling = self._next_call(text, pos, end)
            if sibling >= 0:
                # Only the sibling owns this closing tag.
                events.append((text[start:sibling], None, None))
                pos = sibling
                continue
            pos = end + len(self._end)
            events.append(self._parse_call(text[start:pos]))
        right = len(text)
        if not final:
            right -= self._partial_marker_length(text[pos:], self._markers)
        if right > pos:
            events.append((text[pos:right], None, None))
        return events, right

    def extract_tool_calls(self, model_output: str) -> list[ToolEvent]:
        pos = 0
        if prompt_opens_reasoning_var.get():
            end = model_output.find(self._think_end)
            if end < 0:
                return []
            pos = end + len(self._think_end)
        return self._scan(model_output, pos, True)[0]

    def _stream(self, text: str, previous: int, final: bool) -> list[ToolEvent]:
        state = request_tool_state_var.get()
        progress = state.get("hy4_progress") if state is not None else None
        if progress is not None and progress[0] == previous:
            pos = progress[1]
        else:
            # Standalone callers may provide only the accumulated text.
            pos = -1 if prompt_opens_reasoning_var.get() else 0
            if previous and pos < 0 and state is None:
                end = text.find(self._think_end)
                if end < 0:
                    return []
                pos = end + len(self._think_end)
            if previous > pos >= 0:
                _, pos = self._scan(text[:previous], pos, False)
        if pos < 0:
            end = text.find(
                self._think_end, max(0, previous - len(self._think_end) + 1)
            )
            if end < 0:
                if state is not None:
                    state["hy4_progress"] = (len(text), -1)
                return []
            pos = end + len(self._think_end)
        if (
            not final
            and text.startswith(self._call, pos)
            and text.find(self._end, max(pos, previous - len(self._end) + 1)) < 0
        ):
            events: list[ToolEvent] = []
        else:
            events, pos = self._scan(text, pos, final)
        if state is not None:
            state["hy4_progress"] = (len(text), pos)
        return events

    # A missing value terminator or a duplicate key can invalidate a call
    # after its first argument. Emit each validated call at its closing tag
    # so a rejected frame never claims a wire index or leaks argument deltas.
    handles_tool_call_marker = True

    def extract_tool_calls_streaming(
        self, previous_text: list[str], current_text: str, delta_text: str
    ):
        return (
            self._stream(current_text, len(current_text) - len(delta_text), False)
            or None
        )

    def flush_streaming_tool_calls(
        self, text: str, finish_reason: str
    ) -> list[ToolEvent]:
        # A missing value terminator can hide a complete sibling until EOF.
        # Return both text and calls in their original order.
        token = output_truncated_var.set(finish_reason == "length")
        try:
            return self._stream(text, len(text), True)
        finally:
            output_truncated_var.reset(token)
