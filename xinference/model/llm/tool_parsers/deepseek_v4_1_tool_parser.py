import json
import re
from typing import Any, Dict, List, Optional, Tuple

from . import register_tool_parser
from .abstract_tool_parser import ToolParser, request_tools_var
from .argument_stream import ArgumentStart, dsml_argument_start, requested_tool

ToolCall = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]


@register_tool_parser("deepseek-v4.1")
class DeepseekV41ToolParser(ToolParser):
    """Parse V4.1 DSML calls, whose tag names have a leading space."""

    filters_plain_text = True

    _START = "<｜DSML｜ calls>"
    _END = "</｜DSML｜ calls>"
    _INVOKE_START = "<｜DSML｜ invoke "
    _INVOKE_END = "</｜DSML｜ invoke>"
    _PARAMETER_OPEN = (
        r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>'
    )
    _PARAMETER_END = "</｜DSML｜ parameter>"
    _BLOCK = re.compile(re.escape(_START) + r"(.*?)" + re.escape(_END), re.DOTALL)
    _OUTSIDE_TAGS = (_INVOKE_START, _END, _INVOKE_END, _PARAMETER_END)
    _OUTSIDE_TAG = re.compile("|".join(map(re.escape, _OUTSIDE_TAGS)))
    _INVOKE_BOUNDARY = re.compile(
        "|".join(map(re.escape, (_INVOKE_START, _INVOKE_END, _END)))
        + rf"|(?P<parameter>{_PARAMETER_OPEN})"
    )
    _CODE_DELIMITER = re.compile(r"`+|~{3,}")
    # A tab in the first four columns reaches the Markdown code indentation.
    _CODE_INDENT = re.compile(r" {4}| {0,3}\t")
    _INVOKE = re.compile(
        r'<｜DSML｜ invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜ invoke>',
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
            if results and results[-1][0] is not None:
                results[-1] = ((results[-1][0] or "") + text, None, None)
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

    def _in_code(self, text: str, start: int, end: int) -> bool:
        line_start = text.rfind("\n", 0, end) + 1
        if self._CODE_INDENT.match(text, line_start, end):
            return True
        fence = ""
        inline_length = 0
        for match in self._CODE_DELIMITER.finditer(text, start, end):
            line_start = text.rfind("\n", 0, match.start()) + 1
            if self._CODE_INDENT.match(text, line_start, match.start()):
                continue
            delimiter = match[0]
            length = len(delimiter)
            if length >= 3:
                indent = text[line_start : match.start()]
                if len(indent) <= 3 and not indent.strip(" "):
                    line_end = text.find("\n", match.end())
                    suffix = text[
                        match.end() : line_end if line_end != -1 else len(text)
                    ]
                    if fence:
                        if delimiter.startswith(fence) and not suffix.strip(" \t\r"):
                            fence = ""
                        continue
                    if delimiter[0] == "~" or "`" not in suffix:
                        fence = delimiter
                        inline_length = 0
                        continue
            if not fence and delimiter[0] == "`":
                if inline_length == 0:
                    inline_length = length
                elif inline_length == length:
                    inline_length = 0
        return bool(fence or inline_length)

    def _find_invoke_boundary(
        self, text: str, start: int, end: int
    ) -> Optional[re.Match[str]]:
        position = start
        while boundary := self._INVOKE_BOUNDARY.search(text, position, end):
            if boundary["parameter"] is None:
                return boundary
            # Invoke-like text in a value is data until its parameter closes.
            parameter_end = text.find(self._PARAMETER_END, boundary.end(), end)
            if parameter_end == -1:
                return None
            position = parameter_end + len(self._PARAMETER_END)
        return None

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
        start: int,
        end: int,
        previous_length: int = 0,
        *,
        streaming: bool = False,
    ) -> None:
        """Read text and complete orphan invokes outside a canonical wrapper."""
        position = max(
            start,
            previous_length - self._partial_tag_length(text, start, previous_length),
        )
        content_end = (
            end - self._partial_tag_length(text, start, end) if streaming else end
        )
        if request_tools_var.get() and text.find("｜DSML｜", start, end) != -1:
            # Search from the interval start to find invokes held across chunks.
            consumed = start
            for marker in self._OUTSIDE_TAG.finditer(text, start, end):
                if marker.start() < consumed or self._in_code(
                    text, consumed, marker.start()
                ):
                    continue
                self._append_text(results, text[position : marker.start()])
                tag = marker.group()
                if tag != self._INVOKE_START:
                    consumed = marker.end()
                    position = max(position, consumed)
                    continue

                boundary = self._find_invoke_boundary(text, marker.end(), end)
                if boundary is None:
                    if not streaming:
                        self._append_text(results, text[marker.start() : end])
                    return

                closed = boundary.group() == self._INVOKE_END
                consumed = boundary.end() if closed else boundary.start()
                if boundary.end() > previous_length:
                    call = (
                        self._recover_invoke(text, marker.start(), consumed)
                        if closed
                        else None
                    )
                    if call is not None:
                        results.append(call)
                    else:
                        self._append_text(results, text[marker.start() : consumed])
                position = max(position, consumed)
        self._append_text(results, text[position:content_end])

    def extract_tool_calls(self, model_output: str) -> List[ToolCall]:
        results: List[ToolCall] = []
        content_start = 0
        for block in self._BLOCK.finditer(model_output):
            self._outside_calls(results, model_output, content_start, block.start())
            invokes = self._INVOKE.findall(block.group(1))
            if invokes:
                for name, body in invokes:
                    results.append((None, name, self._parse_parameters(body)))
            else:
                self._append_text(results, block.group())
            content_start = block.end()

        unclosed = model_output.find(self._START, content_start)
        end = len(model_output) if unclosed == -1 else unclosed
        self._outside_calls(results, model_output, content_start, end)
        self._append_text(results, model_output[end:])
        return results or [("", None, None)]

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        return dsml_argument_start(text, "calls", "｜DSML｜ ", self._parse_parameters)

    def flush_streaming_content(self, text: str) -> Optional[str]:
        start = 0
        for block in self._BLOCK.finditer(text):
            start = block.end()
        if text.find(self._START, start) != -1:
            return None
        events: List[ToolCall] = []
        self._outside_calls(events, text, start, len(text), len(text))
        return "".join(content or "" for content, _, _ in events) or None

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> Optional[List[ToolCall]]:
        # The parser is shared by concurrent requests. Derive progress solely
        # from this request's accumulated text and delta, never instance state.
        previous_length = len(current_text) - len(delta_text)
        marker_start = current_text.find(self._START)

        results: List[ToolCall] = []
        # The wrapper can contain several calls, and one response can contain
        # several wrappers. Skip regex work until an invoke can have closed.
        scan_invokes = (
            current_text.find(
                self._INVOKE_END, max(previous_length - len(self._INVOKE_END) + 1, 0)
            )
            != -1
        )
        position = 0
        while marker_start != -1:
            body_start = marker_start + len(self._START)
            if body_start > previous_length:
                self._outside_calls(
                    results, current_text, position, marker_start, previous_length
                )
            body_end = current_text.find(self._END, body_start)
            end = body_end if body_end != -1 else len(current_text)
            if scan_invokes and end > previous_length:
                for invoke in self._INVOKE.finditer(current_text, body_start, end):
                    if invoke.end() > previous_length:
                        name, invoke_body = invoke.groups()
                        results.append(
                            (None, name, self._parse_parameters(invoke_body))
                        )
            if body_end == -1:
                return results or None
            position = body_end + len(self._END)
            marker_start = current_text.find(self._START, position)
        self._outside_calls(
            results,
            current_text,
            position,
            len(current_text),
            previous_length,
            streaming=True,
        )
        return results or None
