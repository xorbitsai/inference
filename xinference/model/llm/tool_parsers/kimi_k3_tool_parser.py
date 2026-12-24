import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from . import register_tool_parser
from .abstract_tool_parser import ToolParser, request_tool_state_var
from .argument_stream import ArgumentStart, tagged_string_start

logger = logging.getLogger(__name__)

_OPEN = r"<\|open\|>"
_CLOSE = r"<\|close\|>"
_SEP = r"<\|sep\|>"
_TEXT_UNTIL_SEP = r"(?:(?!" + _SEP + r").)*?"


@register_tool_parser("kimi-k3")
class KimiK3ToolParser(ToolParser):
    """Parse Kimi-K3 XTML response and tools channels."""

    def __init__(self):
        super().__init__()
        self.tools_open = "<|open|>tools<|sep|>"
        self.tools_close = "<|close|>tools<|sep|>"
        self.response_open = "<|open|>response<|sep|>"
        self.response_close = "<|close|>response<|sep|>"
        self.message_close = "<|close|>message<|sep|>"

        self._tools_open_re = re.compile(_OPEN + r"\s*tools\s*" + _SEP)
        self._tools_close_re = re.compile(_CLOSE + r"\s*tools\s*" + _SEP)
        self._response_open_re = re.compile(_OPEN + r"\s*response\s*" + _SEP)
        self._response_close_re = re.compile(_CLOSE + r"\s*response\s*" + _SEP)
        self._message_close_re = re.compile(_CLOSE + r"\s*message\s*" + _SEP)
        self._call_re = re.compile(
            _OPEN
            + r"\s*call\s+(?P<attrs>"
            + _TEXT_UNTIL_SEP
            + r")"
            + _SEP
            + r"(?P<body>.*?)"
            + _CLOSE
            + r"\s*call\s*"
            + _SEP,
            re.DOTALL,
        )
        self._arg_re = re.compile(
            _OPEN
            + r"\s*argument\s+(?P<attrs>"
            + _TEXT_UNTIL_SEP
            + r")"
            + _SEP
            + r"(?P<value>.*?)"
            + _CLOSE
            + r"\s*argument\s*"
            + _SEP,
            re.DOTALL,
        )
        self._attr_re = re.compile(r'(?P<key>\w+)="(?P<value>[^"]*)"')

    def _attrs(self, text: str) -> Dict[str, str]:
        return {
            match["key"]: match["value"].replace("&quot;", '"').replace("&amp;", "&")
            for match in self._attr_re.finditer(text)
        }

    def _decode_call(
        self, attrs: str, body: str
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        tool_name = self._attrs(attrs).get("tool")
        if not tool_name:
            return None
        arguments: Dict[str, Any] = {}
        for match in self._arg_re.finditer(body):
            arg_attrs = self._attrs(match["attrs"])
            key = arg_attrs.get("key")
            if not key:
                continue
            value: Any = match["value"]
            if arg_attrs.get("type", "string") != "string":
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            arguments[key] = value
        return tool_name, arguments

    @staticmethod
    def _hold_partial_marker(text: str, marker: str) -> str:
        for length in range(min(len(text), len(marker) - 1), 0, -1):
            if text.endswith(marker[:length]):
                return text[:-length]
        return text

    def _response_content(self, text: str, hold: bool = True) -> str:
        open_match = self._response_open_re.search(text)
        if open_match:
            text = text[open_match.end() :]
        close_match = self._response_close_re.search(text)
        if close_match:
            text = text[: close_match.start()]
        else:
            tools_match = self._tools_open_re.search(text)
            if tools_match:
                text = text[: tools_match.start()]
            elif hold:
                text = self._hold_partial_marker(text, self.tools_open)
        text = self._message_close_re.sub("", text)
        return text

    def flush_streaming_content(self, text: str) -> Optional[str]:
        # Streaming holds back an ending that may start the tools channel.
        # When the stream ends there, it was plain text.
        if self._tools_open_re.search(text):
            return None
        held = self._response_content(text)
        content = self._response_content(text, hold=False)
        return content[len(held) :] or None

    def _parse(
        self, model_output: str, hold: bool = True
    ) -> Tuple[str, List[Tuple[str, Dict[str, Any]]]]:
        tools_match = self._tools_open_re.search(model_output)
        before_tools = (
            model_output[: tools_match.start()] if tools_match else model_output
        )
        content = self._response_content(before_tools, hold and not tools_match)
        if not tools_match:
            return content, []

        start = tools_match.end()
        close_match = self._tools_close_re.search(model_output, start)
        section = (
            model_output[start : close_match.start()]
            if close_match
            else model_output[start:]
        )
        calls = []
        for match in self._call_re.finditer(section):
            call = self._decode_call(match["attrs"], match["body"])
            if call is not None:
                calls.append(call)
        return content, calls

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        try:
            # The output is complete, so nothing is held back.
            content, calls = self._parse(model_output, hold=False)
            result: List[
                Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]
            ] = []
            if content:
                result.append((content, None, None))
            result.extend((None, name, arguments) for name, arguments in calls)
            return result or [("", None, None)]
        except Exception as exc:
            logger.error("Cannot parse Kimi-K3 tool output: %s", exc)
            return [(model_output, None, None)]

    _CALL_OPEN = re.compile(
        r"\s*" + _OPEN + r"\s*call\s+(" + _TEXT_UNTIL_SEP + r")" + _SEP
    )
    _CALL_CLOSE = re.compile(_CLOSE + r"\s*call\s*" + _SEP)
    _ARGUMENT_CLOSE = re.compile(_CLOSE + r"\s*argument\s*" + _SEP)
    _ARGUMENT_OPEN = re.compile(
        r"\s*" + _OPEN + r'\s*argument\s+key="(?P<key>[^"&]+)"'
        r'(?:\s+type="(?P<type>[^"]+)")?\s*' + _SEP
    )

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        state = request_tool_state_var.get()
        if state is not None:
            # A deferred value can start in a chunk without a separator.
            waiting = state.get("kimi_fields", {}).pop("waiting_for_value", False)
            if state.get("kimi_wait_for_separator") and not waiting:
                return None
        if state is not None and "kimi_cursor" in state:
            if state.get("kimi_done"):
                return None
            body = state.get("kimi_body", state["kimi_cursor"])
        else:
            wrapper = self._tools_open_re.search(text)
            if wrapper is None or self._tools_close_re.search(text, wrapper.end()):
                return None
            body = wrapper.end()
            for close in self._CALL_CLOSE.finditer(text, body):
                body = close.end()
        match = self._CALL_OPEN.match(text, body)
        if match is None:
            return None
        attrs = match[1]
        name = self._attrs(attrs).get("tool")
        if not name:
            return None

        if state is not None and "kimi_cursor" in state:
            return self._locate_field(text, state, match.end(), name, attrs)

        def parse_completed(completed: str) -> Dict[str, Any]:
            call = self._decode_call(attrs, completed)
            return call[1] if call else {}

        return tagged_string_start(
            text,
            match.end(),
            name,
            self._ARGUMENT_OPEN,
            "<|close|>",
            parse_completed,
            explicitly_typed=True,
            close_pattern=self._ARGUMENT_CLOSE,
        )

    def _locate_field(
        self, text: str, state: Dict[str, Any], body: int, name: str, attrs: str
    ) -> Optional[ArgumentStart]:
        # Cache only fields not yet sent, plus keys for duplicate detection.
        # The final decoder still checks the complete call against the wire.
        fields = state.setdefault("kimi_fields", {})
        if fields.get("invalid"):
            return None
        position = fields.get("position", body)
        seen = fields.setdefault("keys", set())
        pending = fields.setdefault("pending", [])
        stream = state.get("argument_stream")
        reader = stream.readers.get(stream.index) if stream else None
        while field := self._ARGUMENT_OPEN.match(text, position):
            key = field["key"]
            if key in seen or key != key.strip():
                fields["invalid"] = True
                return None
            end = self._ARGUMENT_CLOSE.search(text, field.end())
            if end is None:
                if field["type"] not in (None, "string", "true"):
                    return None
                # Do not serialize pending fields until the reader can emit
                # a character. A split closing marker may still mean empty.
                marker = "<|close|>"
                head = text[field.end() : field.end() + len(marker)]
                if marker.startswith(head):
                    fields["waiting_for_value"] = len(head) < len(marker)
                    return None
                prefix = "".join(pending) + (", " if seen else "{")
                return ArgumentStart(
                    name,
                    field.end(),
                    prefix + json.dumps(key, ensure_ascii=False) + ': "',
                    marker,
                    call_position=body,
                    continues_after=fields.get("anchor"),
                )

            if reader and reader.start.position == field.end():
                # An empty field emitted no prefix. Keep it in pending.
                fields["anchor"] = field.end()
                if reader.position > field.end():
                    if reader.position != end.start() or field["type"] == "true":
                        fields["invalid"] = True
                        return None
                    pending[:] = ['"']
                    seen.add(key)
                    position = fields["position"] = end.end()
                    continue
            decoded = self._decode_call(attrs, text[position : end.end()])
            if not decoded or key not in decoded[1]:
                fields["invalid"] = True
                return None
            pending.append(
                (", " if seen else "{")
                + json.dumps(decoded[1], ensure_ascii=False)[1:-1]
            )
            seen.add(key)
            position = fields["position"] = end.end()
        return None

    def _scan_boundaries(
        self, text: str, state: Dict[str, Any], *, skip: int = 0
    ) -> List[Any]:
        # No closing tag can span a completed separator. Check only new
        # frames before running the full decoder on an unfinished call.
        scan = state.get("kimi_scan", state["kimi_cursor"])
        sep = "<|sep|>"
        boundary = text.rfind(sep, scan)
        if boundary == -1:
            return []
        state["kimi_scan"] = boundary + len(sep)
        closed = False
        for match in self._CALL_CLOSE.finditer(text, scan):
            state["kimi_body"] = match.end()
            state.pop("kimi_fields", None)
            closed = True
        if not closed and not self._tools_close_re.search(text, scan):
            return []
        return self._advance_calls(text, state, skip=skip)

    def _advance_calls(
        self, text: str, state: Dict[str, Any], *, skip: int = 0
    ) -> List[Any]:
        """Consume only complete XTML calls, retaining an unfinished sibling."""
        start = state["kimi_cursor"]
        close = self._tools_close_re.search(text, start)
        end = close.start() if close else len(text)
        events = []
        for match in self._call_re.finditer(text, start, end):
            state["kimi_cursor"] = match.end()
            call = self._decode_call(match["attrs"], match["body"])
            if call is not None:
                index = state["kimi_index"]
                if index >= skip:
                    events.append((None, *call, index))
                state["kimi_index"] += 1
        if close:
            state["kimi_done"] = True
        return events

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ):
        try:
            previous = previous_text[-1] if previous_text else ""
            state = request_tool_state_var.get()
            if state is not None:
                # Even a split XTML header must end in a separator. The
                # argument reader can consume content without locating it again.
                sep = "<|sep|>"
                boundary = (
                    current_text.find(sep, max(len(previous) - len(sep) + 1, 0)) != -1
                )
                state["kimi_wait_for_separator"] = (
                    not boundary and "kimi_channel" in state
                )
                if "kimi_cursor" in state:
                    if not boundary or state.get("kimi_done"):
                        return None
                    added = self._scan_boundaries(current_text, state)
                    return added[0] if len(added) == 1 else added or None
                if boundary or "kimi_channel" not in state:
                    wrapper = self._tools_open_re.search(current_text)
                    if wrapper:
                        state["kimi_channel"] = "tools"
                        state["kimi_cursor"] = wrapper.end()
                        state["kimi_index"] = 0
                        # Content becomes final when tools open. Account for
                        # callers attaching state partway through a stream.
                        prior, calls = self._parse(previous)
                        content = self._response_content(
                            current_text[: wrapper.start()], hold=False
                        )
                        released = (
                            content[len(prior) :]
                            if content.startswith(prior)
                            else content
                        )
                        added = self._scan_boundaries(
                            current_text, state, skip=len(calls)
                        )
                        if released:
                            added.insert(0, (released, None, None))
                        return added[0] if len(added) == 1 else added or None
                    response = self._response_open_re.search(current_text)
                    closed = self._response_close_re.search(
                        current_text, response.end() if response else 0
                    )
                    state["kimi_channel"] = "closed" if closed else "content"
                elif state["kimi_channel"] == "closed":
                    return None
                else:
                    # Release a previously held prefix if this chunk proves
                    # it was prose. Only the two marker-sized tails matter.
                    markers = (self.tools_open,)
                    start = len(previous) - self._partial_marker_length(
                        previous, markers
                    )
                    end = len(current_text) - self._partial_marker_length(
                        current_text, markers
                    )
                    content = current_text[start:end]
                    return (content, None, None) if content else None
            # Once the tools channel is open, content is settled and every call
            # or channel close ends with a separator. Without a new one in
            # this delta nothing can change, so skip reparsing both texts.
            sep = "<|sep|>"
            if (
                current_text.startswith(previous)
                and current_text.find(sep, max(len(previous) - len(sep) + 1, 0)) == -1
                and self._tools_open_re.search(previous)
            ):
                return None
            previous_content, previous_calls = self._parse(previous)
            current_content, current_calls = self._parse(current_text)
            events: List[Any] = []
            if current_content.startswith(previous_content):
                content_delta = current_content[len(previous_content) :]
            else:
                content_delta = current_content
            if content_delta:
                events.append((content_delta, None, None))
            for index, (name, arguments) in enumerate(
                current_calls[len(previous_calls) :], start=len(previous_calls)
            ):
                events.append((None, name, arguments, index))
            if not events:
                return None
            return events[0] if len(events) == 1 else events
        except Exception as exc:
            logger.error("Cannot stream Kimi-K3 tool output: %s", exc)
            return (delta_text, None, None)
