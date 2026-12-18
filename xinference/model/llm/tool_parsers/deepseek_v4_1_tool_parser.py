import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from . import register_tool_parser
from .abstract_tool_parser import ToolParser, request_tool_state_var, request_tools_var
from .argument_stream import ArgumentStart, requested_tool, tagged_string_start

ToolCall = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]
_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r]*\n")


@dataclass
class _ScanState:
    position: int = 0
    code_position: int = 0
    line_start: int = 0
    fence: str = ""
    inline_length: int = 0
    wrapper_body: Optional[int] = None
    invoke_start: Optional[int] = None
    invoke_scan: Optional[int] = None
    parameter_header: Optional[int] = None
    header_quoted: bool = False
    in_parameter: bool = False
    closer_whitespace: Optional[int] = None

    def advance_code(self, text: str, position: int, *, prose: bool = False) -> None:
        newline = text.rfind("\n", self.code_position, position)
        if newline != -1:
            if prose and self.inline_length:
                first_newline = text.find("\n", self.code_position, newline + 1)
                if (
                    self.line_start > 0
                    and not text[self.line_start : first_newline].strip(" \t\r")
                ) or _PARAGRAPH_BREAK.search(text, first_newline, position):
                    self.inline_length = 0
            self.line_start = newline + 1
        self.code_position = position

    def skip_to(self, text: str, position: int) -> None:
        self.advance_code(text, position)
        self.position = position


@register_tool_parser("deepseek-v4.1")
class DeepseekV41ToolParser(ToolParser):
    """Parse V4.1 DSML calls, whose tag names have a leading space."""

    filters_plain_text = True

    _START = "<｜DSML｜ calls>"
    _END = "</｜DSML｜ calls>"
    _INVOKE_START = "<｜DSML｜ invoke "
    _INVOKE_END = "</｜DSML｜ invoke>"
    _PARAMETER_PREFIX = "<｜DSML｜ parameter"
    _PARAMETER_OPEN = (
        r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>'
    )
    _PARAMETER_END = "</｜DSML｜ parameter>"
    _PARAMETER_START = re.compile(
        r'\s*<｜DSML｜ parameter\s+name="(?P<key>[^"]+)"\s+string="(?P<type>true|false)"\s*>'
    )
    _OUTSIDE_TAGS = (_INVOKE_START, _END, _INVOKE_END, _PARAMETER_END)
    _OUTSIDE_TAG = re.compile("|".join(map(re.escape, _OUTSIDE_TAGS)))
    _BOUNDARY_TAGS = (_INVOKE_START, _INVOKE_END, _END, _PARAMETER_PREFIX)
    _INVOKE_BOUNDARY = re.compile("|".join(map(re.escape, _BOUNDARY_TAGS)))
    _PARAMETER_HEADER = re.compile(_PARAMETER_OPEN)
    _HEADER_DELIMITER = re.compile(r'[<>"]')
    _SPACE = re.compile(r"\s*")
    _CODE_DELIMITER = re.compile(r"`+|~{3,}")
    # A tab in the first four columns reaches the Markdown code indentation.
    _CODE_INDENT = re.compile(r" {4}| {0,3}\t")
    _INVOKE_HEADER = re.compile(r'<｜DSML｜ invoke\s+name="([^"]+)"\s*>')
    _INVOKE = re.compile(
        _INVOKE_HEADER.pattern + r"(.*?)" + re.escape(_INVOKE_END),
        re.DOTALL,
    )
    _PARAMETER = re.compile(
        _PARAMETER_OPEN + r"(.*?)" + re.escape(_PARAMETER_END),
        re.DOTALL,
    )

    def __init__(self):
        self.tool_call_start_tokens = [self._START]

    def _parse_parameters(self, body: str, *, strict: bool = False) -> Dict[str, Any]:
        parameters: Dict[str, Any] = {}
        position = 0
        for parameter in self._PARAMETER.finditer(body):
            name, is_string, value = parameter.groups()
            if strict and (
                body[position : parameter.start()].strip() or name in parameters
            ):
                raise ValueError("Malformed or duplicate DSML parameter")
            if is_string == "true":
                parameters[name] = value
            else:
                try:
                    parameters[name] = json.loads(value)
                except json.JSONDecodeError:
                    if strict:
                        raise
                    parameters[name] = value
            position = parameter.end()
        if strict:
            if body[position:].strip():
                raise ValueError("Unparsed DSML parameters")
            json.dumps(parameters, allow_nan=False)
        return parameters

    @staticmethod
    def _append_text(results: List[ToolCall], text: str) -> None:
        if text:
            previous = results[-1][0] if results else None
            if previous is not None:
                results[-1] = (previous + text, None, None)
            else:
                results.append((text, None, None))

    def _partial_tag_length(self, text: str, start: int, end: int) -> int:
        markers = (
            (self._START, *self._OUTSIDE_TAGS)
            if request_tools_var.get()
            else self.tool_call_start_tokens
        )
        tail = text[max(start, end - max(map(len, markers))) : end]
        return self._partial_marker_length(tail, markers)

    def _scan_code(self, text: str, state: _ScanState, end: int) -> bool:
        for match in self._CODE_DELIMITER.finditer(text, state.code_position, end):
            state.advance_code(text, match.start(), prose=True)
            line_start = state.line_start
            if self._CODE_INDENT.match(text, line_start, match.start()):
                continue
            delimiter = match[0]
            length = len(delimiter)
            if length >= 3 and match.start() - line_start <= 3:
                indent = text[line_start : match.start()]
                if not indent.strip(" "):
                    line_end = text.find("\n", match.end())
                    suffix = text[
                        match.end() : line_end if line_end != -1 else len(text)
                    ]
                    if state.fence:
                        if delimiter.startswith(state.fence) and not suffix.strip(
                            " \t\r"
                        ):
                            state.fence = ""
                        continue
                    if delimiter[0] == "~" or "`" not in suffix:
                        state.fence = delimiter
                        state.inline_length = 0
                        continue
            if not state.fence and delimiter[0] == "`":
                if state.inline_length == 0:
                    state.inline_length = length
                elif state.inline_length == length:
                    state.inline_length = 0
        state.advance_code(text, end, prose=True)
        return bool(
            state.fence
            or state.inline_length
            or self._CODE_INDENT.match(text, state.line_start, end)
        )

    def _scan_parameter_header(
        self, text: str, state: _ScanState, position: int, end: int
    ) -> Optional[int]:
        start = state.parameter_header
        assert start is not None
        for marker in self._HEADER_DELIMITER.finditer(text, position, end):
            if marker[0] == '"':
                state.header_quoted = not state.header_quoted
            elif not state.header_quoted:
                state.parameter_header = None
                if marker[0] == "<":
                    return marker.start()
                state.in_parameter = (
                    self._PARAMETER_HEADER.fullmatch(text, start, marker.end())
                    is not None
                )
                return marker.end()
        state.invoke_scan = end
        return None

    def _find_invoke_boundary(
        self, text: str, state: _ScanState, end: int
    ) -> Optional[re.Match[str]]:
        position = state.invoke_scan
        assert position is not None
        while True:
            if state.parameter_header is not None:
                header_end = self._scan_parameter_header(text, state, position, end)
                if header_end is None:
                    return None
                position = header_end
            if state.in_parameter:
                parameter_end = text.find(self._PARAMETER_END, position, end)
                if parameter_end == -1:
                    state.invoke_scan = max(
                        position, end - len(self._PARAMETER_END) + 1
                    )
                    return None
                position = parameter_end + len(self._PARAMETER_END)
                state.in_parameter = False
            boundary = self._INVOKE_BOUNDARY.search(text, position, end)
            if boundary is None:
                state.invoke_scan = max(
                    position, end - max(map(len, self._BOUNDARY_TAGS)) + 1
                )
                return None
            if boundary[0] != self._PARAMETER_PREFIX:
                return boundary
            state.parameter_header = boundary.start()
            position = boundary.end()

    def _recover_invoke(self, text: str, start: int, end: int) -> Optional[ToolCall]:
        invoke = self._INVOKE.fullmatch(text, start, end)
        if invoke is not None and requested_tool(invoke[1]):
            try:
                return None, invoke[1], self._parse_parameters(invoke[2], strict=True)
            except (ValueError, RecursionError):
                pass
        return None

    def _outside_calls(
        self,
        results: List[ToolCall],
        text: str,
        state: _ScanState,
        end: int,
        *,
        final: bool,
    ) -> None:
        """Read the new portion of an interval outside a canonical wrapper."""
        while state.position < end:
            if state.invoke_scan is not None:
                boundary = self._find_invoke_boundary(text, state, end)
                if boundary is None and not final:
                    return
                closed = boundary is not None and boundary[0] == self._INVOKE_END
                stop = (
                    (boundary.end() if closed else boundary.start())
                    if boundary is not None
                    else end
                )
                assert state.invoke_start is not None
                call = (
                    self._recover_invoke(text, state.invoke_start, stop)
                    if closed
                    else None
                )
                if call is None:
                    self._append_text(results, text[state.position : stop])
                else:
                    results.append(call)
                state.skip_to(text, stop)
                state.invoke_start = None
                state.invoke_scan = None
                state.parameter_header = None
                state.header_quoted = False
                state.in_parameter = False
                if call is not None:
                    state.closer_whitespace = stop
                continue

            if state.closer_whitespace is not None:
                space = self._SPACE.match(text, state.closer_whitespace, end)
                assert space is not None
                offset = space.end()
                state.closer_whitespace = offset
                if offset == end:
                    if final:
                        state.skip_to(text, end)
                        state.closer_whitespace = None
                    return
                next_tag = self._OUTSIDE_TAG.match(text, offset, end)
                if next_tag is None and not final:
                    if self._partial_tag_length(text, offset, end) == end - offset:
                        return
                state.closer_whitespace = None
                if next_tag is not None and not self._scan_code(text, state, offset):
                    if next_tag[0] == self._INVOKE_START:
                        # Keep the gap pending until the next invoke is validated.
                        state.invoke_start = offset
                        state.invoke_scan = next_tag.end()
                        continue
                    state.skip_to(text, offset)
                else:
                    self._append_text(results, text[state.position : offset])
                    state.position = offset

            marker = (
                self._OUTSIDE_TAG.search(text, state.position, end)
                if request_tools_var.get()
                else None
            )
            if marker is None:
                stop = (
                    end
                    if final
                    else end - self._partial_tag_length(text, state.position, end)
                )
                self._append_text(results, text[state.position : stop])
                state.position = stop
                return
            self._append_text(results, text[state.position : marker.start()])
            if self._scan_code(text, state, marker.start()):
                self._append_text(results, marker[0])
                state.position = marker.end()
            elif marker[0] == self._INVOKE_START:
                state.position = state.invoke_start = marker.start()
                state.invoke_scan = marker.end()
            else:
                state.skip_to(text, marker.end())
                state.closer_whitespace = state.position
        if final:
            state.closer_whitespace = None

    def _scan_wrapper(self, text: str, body_start: int, end: int) -> Tuple[
        Optional[int],
        List[Tuple[str, int, int, int]],
        Optional[Tuple[str, int]],
    ]:
        completed: List[Tuple[str, int, int, int]] = []
        position = body_start
        while position < end:
            end_pos = text.find(self._END, position, end)
            head = self._INVOKE_HEADER.search(
                text, position, end_pos if end_pos != -1 else end
            )
            if head is None:
                return (end_pos if end_pos != -1 else None), completed, None
            state = _ScanState(invoke_scan=head.end())
            boundary = self._find_invoke_boundary(text, state, end)
            if boundary is None:
                return None, completed, (head[1], head.end())
            if boundary[0] == self._INVOKE_END:
                completed.append(
                    (head[1], head.end(), boundary.start(), boundary.end())
                )
                position = boundary.end()
            elif boundary[0] == self._END:
                return boundary.start(), completed, None
            else:
                position = boundary.start()
        return None, completed, None

    def extract_tool_calls(self, model_output: str) -> List[ToolCall]:
        results: List[ToolCall] = []
        state = _ScanState()
        position = 0
        while (block_start := model_output.find(self._START, position)) != -1:
            body_start = block_start + len(self._START)
            wrapper_end, invokes, _ = self._scan_wrapper(
                model_output, body_start, len(model_output)
            )
            if wrapper_end is None:
                break
            block_end = wrapper_end + len(self._END)
            self._outside_calls(results, model_output, state, block_start, final=True)
            if invokes:
                self._scan_code(model_output, state, block_start)
                results.extend(
                    (
                        None,
                        name,
                        self._parse_parameters(model_output[inv_body:inv_end]),
                    )
                    for name, inv_body, inv_end, _ in invokes
                )
                state.skip_to(model_output, block_end)
            else:
                self._append_text(results, model_output[block_start:block_end])
                state.position = block_end
            position = block_end

        unclosed = model_output.find(self._START, state.position)
        end = len(model_output) if unclosed == -1 else unclosed
        self._outside_calls(results, model_output, state, end, final=True)
        self._append_text(results, model_output[end:])
        return results or [("", None, None)]

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        context = request_tool_state_var.get()
        state = context.get("deepseek_v41_scan") if context is not None else None
        if state is not None:
            body_start = state.wrapper_body
            if body_start is None:
                return None
            wrapper_end, _, open_invoke = self._scan_wrapper(
                text, body_start, len(text)
            )
            if wrapper_end is not None or open_invoke is None:
                return None
        else:
            open_invoke = None
            position = 0
            while (block_start := text.find(self._START, position)) != -1:
                body_start = block_start + len(self._START)
                wrapper_end, _, candidate = self._scan_wrapper(
                    text, body_start, len(text)
                )
                if wrapper_end is None:
                    open_invoke = candidate
                    break
                position = wrapper_end + len(self._END)
            if open_invoke is None:
                return None

        name, invoke_body = open_invoke
        return tagged_string_start(
            text,
            invoke_body,
            name,
            self._PARAMETER_START,
            self._PARAMETER_END,
            self._parse_parameters,
            explicitly_typed=True,
        )

    def flush_streaming_content(self, text: str) -> Optional[str]:
        state = self._stream_state(text, len(text))
        if state.wrapper_body is not None:
            return None
        events: List[ToolCall] = []
        self._outside_calls(events, text, state, len(text), final=True)
        return "".join(content or "" for content, _, _ in events) or None

    def _stream_state(self, text: str, previous_length: int) -> _ScanState:
        context = request_tool_state_var.get()
        if context is not None and "deepseek_v41_scan" in context:
            return context["deepseek_v41_scan"]
        state = _ScanState()
        # Direct parser callers may supply no request state.
        if previous_length:
            self._scan_stream([], text[:previous_length], 0, state)
        if context is not None:
            context["deepseek_v41_scan"] = state
        return state

    def _scan_stream(
        self,
        results: List[ToolCall],
        text: str,
        previous_length: int,
        state: _ScanState,
    ) -> None:
        while True:
            body_start = state.wrapper_body
            if body_start is None:
                marker_start = text.find(
                    self._START,
                    max(state.position, previous_length - len(self._START) + 1),
                )
                if marker_start == -1:
                    self._outside_calls(results, text, state, len(text), final=False)
                    return
                self._outside_calls(results, text, state, marker_start, final=True)
                # Preserve Markdown state across wrapper boundaries and skip
                # the protocol payload when the wrapper closes.
                self._scan_code(text, state, marker_start)
                body_start = state.wrapper_body = marker_start + len(self._START)
            tail_start = max(
                body_start,
                previous_length - max(len(self._INVOKE_END), len(self._END)) + 1,
            )
            # Skip parameter-aware scanning until an invoke or wrapper closer can complete.
            if (
                text.find(self._INVOKE_END, tail_start) == -1
                and text.find(self._END, tail_start) == -1
            ):
                return
            body_end, invokes, _ = self._scan_wrapper(text, body_start, len(text))
            for name, inv_body, inv_end, close_end in invokes:
                if close_end > previous_length:
                    results.append(
                        (None, name, self._parse_parameters(text[inv_body:inv_end]))
                    )
            if body_end is None:
                return
            state.skip_to(text, body_end + len(self._END))
            state.wrapper_body = None

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> Optional[List[ToolCall]]:
        previous_length = len(current_text) - len(delta_text)
        state = self._stream_state(current_text, previous_length)
        results: List[ToolCall] = []
        self._scan_stream(results, current_text, previous_length, state)
        return results or None
