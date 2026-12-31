# Copyright 2026 Xinference Holdings Pte. Ltd
import re
from typing import Any, Optional

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolParser,
    find_outside_tagged_values,
    prompt_opens_reasoning_var,
    request_tool_state_var,
    request_tools_var,
)
from .argument_stream import ArgumentStart, tagged_string_start

ToolEvent = tuple[Optional[str], Optional[str], Optional[dict[str, Any]]]


@register_tool_parser("hy4")
class Hy4ToolParser(ToolParser):
    """Parse Hy4 XML outside reasoning. Keep stream progress local to each request."""

    _group = "<tool_calls:opensource>"
    _group_end = "</tool_calls:opensource>"
    _call = "<tool_call:opensource>"
    _end = "</tool_call:opensource>"
    _think_end = "</think:opensource>"
    _markers = (_group, _call, _group_end)
    _marker = re.compile("|".join(map(re.escape, _markers)))
    _argument = re.compile(
        r"<arg_key:opensource>([^<>]+)</arg_key:opensource>\s*"
        r"<arg_value:opensource>(.*?)</arg_value:opensource>\s*",
        re.DOTALL,
    )

    @staticmethod
    def _is_declared_tool(name: str) -> bool:
        tools = request_tools_var.get()
        # Standalone parser callers may not provide a request context.
        if tools is None:
            return True
        for tool in tools:
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if isinstance(function, dict) and function.get("name") == name:
                return True
        return False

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
                "<arg_value:opensource>",
                "</arg_value:opensource>",
                self._call,
                final,
            )
            if end < 0:
                if final:
                    events.append((text[start:], None, None))
                return events, start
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

    _arg_open = re.compile(
        r"\s*<arg_key:opensource>(?P<key>[^<>]+)</arg_key:opensource>\s*<arg_value:opensource>"
    )
    handles_tool_call_marker = True

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        # Only the unconsumed frame may own an argument reader. Looking for
        # the last tag in the full output could select a call in reasoning.
        state = request_tool_state_var.get()
        if not state or "hy4_progress" not in state:
            return None
        _, pos = state["hy4_progress"]
        if pos < 0 or not text.startswith(self._call, pos):
            return None
        body = pos + len(self._call)
        start = text.find("<", body)
        if start < 0:
            return None
        name = text[body:start].strip()
        if not name or not self._is_declared_tool(name):
            return None
        return tagged_string_start(
            text,
            start,
            name,
            self._arg_open,
            "</arg_value:opensource>",
            lambda completed: self._parse_call(
                self._call + name + completed + self._end
            )[2]
            or {},
        )

    def extract_tool_calls_streaming(
        self, previous_text: list[str], current_text: str, delta_text: str
    ):
        return (
            self._stream(current_text, len(current_text) - len(delta_text), False)
            or None
        )

    def flush_streaming_content(self, text: str) -> Optional[str]:
        return (
            "".join(
                content or "" for content, _, _ in self._stream(text, len(text), True)
            )
            or None
        )
