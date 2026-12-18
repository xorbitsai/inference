import html
import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

from ....core.exceptions import InvalidModelRequestError
from . import register_tool_parser
from .abstract_tool_parser import ToolParser, request_tools_var

_TextEvent = Tuple[str, None, None]
_ToolEvent = Tuple[None, str, Dict[str, Any]]
_StreamToolEvent = Tuple[None, str, Dict[str, Any], int]

_START = "<|start|>assistant"
_EOM = "<|eom|>"
_HEADER = re.compile(
    r"(?:^(?:<\|start\|>assistant)?|(?<=<\|eom\|>)\s*<\|start\|>assistant)"
    r"\s*(?:to=([^<\s]+))?<\|message\|>"
)
_BOUNDARIES = (_EOM, "<|eot|>", "<|end_of_text|>")
_BOUNDARY = re.compile("|".join(map(re.escape, _BOUNDARIES)))


def is_muse_family(family: Any) -> bool:
    return (
        getattr(family, "model_family", None) or getattr(family, "model_name", None)
    ) == "Muse-Spark-Open"


def muse_python_error(family: Any) -> Optional[str]:
    if sys.version_info < (3, 11) and family.has_architecture(
        "MuseSparkForConditionalGeneration"
    ):
        return "Muse-Spark-Open requires Python >= 3.11"
    return None


def validate_muse_tools(config: Dict[str, Any]) -> None:
    """Keep one-shot iterables available for prompt rendering after validation."""
    if config.get("tool_choice") == "none" or "tools" not in config:
        return
    tools = list(config["tools"] or [])
    config["tools"] = tools
    for tool in tools:
        function = tool.get("function", tool)
        if isinstance(function, dict) and function.get("name") in (
            "self",
            "user",
            "commentary",
        ):
            raise InvalidModelRequestError(
                f"Muse-Spark-Open reserves tool name '{function['name']}' for a message channel"
            )


# Spark can switch from self directly to an ATEM recipient without EOM.
_DIRECT_TOOL = re.compile(
    r" ?to=([^<\s]+)<\|message\|>\s*(?=<atem:(?:function_calls>|invoke ))"
)


def _pending_tool_header(body: str) -> int:
    """Hold only a suffix that could still become a direct tool header."""
    start = body.rfind("to=")
    if start >= 0:
        suffix = body[start + 3 :]
        if start and body[start - 1] == " ":
            start -= 1
        name, marker, tail = suffix.partition("<")
        if not any(c.isspace() for c in name):
            if not marker:
                return len(body) - start
            rest = marker + tail
            header = "<|message|>"
            if header.startswith(rest) or (
                rest.startswith(header)
                and any(
                    tag.startswith(rest[len(header) :].lstrip())
                    for tag in ("<atem:function_calls>", "<atem:invoke ")
                )
            ):
                return len(body) - start
    return ToolParser._partial_marker_length(body, (" to=", "to="))


def muse_messages(text: str, streaming: bool = False):
    for recipient, body, _ in _channels(text, streaming):
        yield recipient, body


def _channels(text: str, streaming: bool, complete: bool = True):
    """Only release a channel after its complete recipient is known."""
    for match in _HEADER.finditer(text):
        end = _BOUNDARY.search(text, match.end())
        body = text[match.end() : end.start() if end else None]
        if streaming and end is None:
            pending = ToolParser._partial_marker_length(body, _BOUNDARIES)
            if pending:
                body = body[:-pending]
        settled = end is not None or (complete and not streaming)
        recipient = match[1] or "self"
        if recipient == "self":
            direct = _DIRECT_TOOL.search(body)
            if direct and direct[1] not in ("user", "self", "commentary"):
                yield "self", body[: direct.start()], True
                yield direct[1], body[direct.end() :], settled
                continue
            if streaming and end is None:
                held = _pending_tool_header(body)
                if held:
                    body = body[:-held]
        yield recipient, body, settled


_INVOKE_OPEN = re.compile(r'<atem:invoke name="([^"]+)">')
_INVOKE_CLOSE = "</atem:invoke>"
_PARAMETER_CLOSE = "</atem:parameter>"
_CALLS_CLOSE = "</atem:function_calls>"
_SIBLING = re.compile(r'</atem:invoke>\s*(<atem:invoke name="[^"]+">)\s*')
_ARGUMENT_BOUNDARY = re.compile(r'<atem:parameter name="[^"]+">|</atem:invoke>')
_PARAMETER = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _recover_siblings(body: str, offset: int):
    """Accept only a complete sequence of calls ending at the wrapper close."""
    calls = []
    while opening := _INVOKE_OPEN.match(body, offset):
        offset = opening.end()
        while True:
            while offset < len(body) and body[offset].isspace():
                offset += 1
            if body.startswith(_INVOKE_CLOSE, offset):
                break
            param = _PARAMETER.match(body, offset)
            if not param or _SIBLING.search(param[2]):
                return []
            offset = param.end()
        calls.append((html.unescape(opening[1]), body[opening.end() : offset]))
        offset += len(_INVOKE_CLOSE)
        while offset < len(body) and body[offset].isspace():
            offset += 1
    return calls if body[offset:].rstrip() == _CALLS_CLOSE else []


def _invocations(body: str, settled: bool):
    """Only an invoke closer outside a parameter terminates the call."""
    offset = 0
    while opening := _INVOKE_OPEN.search(body, offset):
        offset = opening.end()
        while boundary := _ARGUMENT_BOUNDARY.search(body, offset):
            if boundary[0] == _INVOKE_CLOSE:
                yield html.unescape(opening[1]), body[opening.end() : boundary.start()]
                offset = boundary.end()
                break
            start = boundary.end()
            end = body.find(_PARAMETER_CLOSE, start)
            # A single string may contain complete examples, including a
            # wrapper close. Never recover from a temporary streaming suffix.
            siblings = _SIBLING.finditer(body, start, end if end >= 0 else len(body))
            first = next(siblings, None)
            if first and (
                end < 0
                or _PARAMETER.match(body, first.end())
                or any(_PARAMETER.match(body, m.end()) for m in siblings)
            ):
                if settled:
                    yield from _recover_siblings(body, first.start(1))
                return
            if end < 0:
                return
            offset = end + len(_PARAMETER_CLOSE)
        else:
            return


@register_tool_parser("muse")
class MuseToolParser(ToolParser):
    # A truncated ATEM block is not user-facing text, even without a complete call.
    filters_plain_text = True

    def _parse_parameters(self, name: str, body: str) -> Optional[Dict[str, Any]]:
        # Consume the entire argument list. A partial match must not turn a
        # malformed invocation into an apparently valid no-argument call.
        args: Dict[str, Any] = {}
        offset = 0
        for param in _PARAMETER.finditer(body):
            key, value = html.unescape(param[1]), param[2]
            is_string = self._is_string_parameter(name, key)
            if (
                body[offset : param.start()].strip()
                or not key.strip()
                or key in args
                or (not is_string and re.search(r"<atem:parameter(?:\s|>)", value))
            ):
                return None
            offset = param.end()
            if not is_string:
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            args[key] = value
        if body[offset:].strip():
            return None
        # json.loads accepts NaN and can overflow a finite exponent to infinity.
        try:
            json.dumps(args, allow_nan=False)
        except ValueError:
            return None
        tools = request_tools_var.get()
        for tool in tools or ():
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(function, dict) or function.get("name") != name:
                continue
            schema = function.get("parameters")
            if isinstance(schema, dict):
                required = schema.get("required")
                if isinstance(required, list) and any(
                    not isinstance(key, str) or key not in args for key in required
                ):
                    return None
            return args
        # Standalone parsing has no request schema. An explicit list is authoritative.
        return args if tools is None else None

    def _events(
        self, model_output: str, streaming: bool = False, *, complete: bool = True
    ):
        events: List[Union[_TextEvent, _ToolEvent]] = []
        # Only the first channel can start without an explicit end marker.
        if not model_output.startswith(_START):
            prefix, end, rest = model_output.partition(_EOM)
            if streaming and not end:
                if _START.startswith(prefix):
                    return events
                pending = self._partial_marker_length(prefix, (_EOM,))
                if pending:
                    prefix = prefix[:-pending]
            if prefix:
                events.append((prefix, None, None))
            if not end:
                return events
            model_output = rest
        for name, body, settled in _channels(model_output, streaming, complete):
            if name in {"user", "commentary"} and body:
                events.append((body, None, None))
            if name in {"user", "commentary", "self"}:
                continue
            for function_name, arguments in _invocations(body, settled):
                if name != "tool" and function_name != name:
                    continue
                args = self._parse_parameters(function_name, arguments)
                if args is not None:
                    events.append((None, function_name, args))
        return events

    def extract_tool_calls(self, model_output: str):
        return self.extract_tool_calls_with_finish_reason(model_output, "stop")

    def extract_tool_calls_with_finish_reason(
        self, model_output: str, finish_reason: str
    ):
        # A truncated final parameter may contain literal sibling invocation tags.
        # Keep complete calls and visible text, but defer ambiguous recovery.
        complete = finish_reason in ("stop", "tool_calls")
        return self._events(model_output, complete=complete) or [("", None, None)]

    def flush_streaming_tool_calls(self, text: str, finish_reason: str):
        if finish_reason not in ("stop", "tool_calls") or not _SIBLING.search(text):
            return []
        emitted = sum(bool(name) for _, name, _ in self._events(text, True))
        calls = [(name, args) for _, name, args in self._events(text) if name]
        return [
            (None, name, args, i)
            for i, (name, args) in enumerate(calls)
            if i >= emitted
        ]

    def flush_streaming_content(self, text: str) -> Optional[str]:
        if text and _START.startswith(text) and text != _START:
            return text
        pending = self._partial_marker_length(text, _BOUNDARIES)
        if not pending:
            return None
        last = text.rsplit(_EOM, 1)[-1]
        if _EOM not in text and not last.startswith(_START):
            return text[-pending:] if _EOM.startswith(text[-pending:]) else None
        header = _HEADER.match(last)
        if header and header[1] in {"user", "commentary"}:
            return text[-pending:]
        return None

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ):
        previous = self._events(previous_text[-1], True) if previous_text else []
        events: List[Union[_TextEvent, _StreamToolEvent]] = []
        call_index = 0
        for i, (content, name, args) in enumerate(self._events(current_text, True)):
            if name:
                if i >= len(previous):
                    events.append((None, name, args, call_index))
                call_index += 1
            else:
                offset = len(previous[i][0]) if i < len(previous) else 0
                if content[offset:]:
                    events.append((content[offset:], None, None))
        return events[0] if len(events) == 1 else events or None
