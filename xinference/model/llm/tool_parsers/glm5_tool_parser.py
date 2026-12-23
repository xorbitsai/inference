import logging
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolParser,
    find_outside_tagged_values,
    flush_with_finish_reason,
)
from .argument_stream import ArgumentStart, tagged_string_start

logger = logging.getLogger(__name__)

ToolEvent = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]


@register_tool_parser("glm5")
class Glm5ToolParser(ToolParser):
    """
    Tool parser implementation for GLM5 model.

    This parser handles the specific format used by GLM5 for tool calls,
    which uses XML-like tags (<tool_call>, <arg_key>, <arg_value>).

    """

    def __init__(self):
        """
        Initialize the GLM5 tool parser.
        """
        super().__init__()
        self.tool_call_start_token = "<tool_call>"
        self.tool_call_end_token = "</tool_call>"
        self.tool_arg_regex = re.compile(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL
        )

    def _tool_call_blocks(
        self, text: str, position: int = 0, final: bool = False
    ) -> Iterator[Tuple[int, int]]:
        """Yield the ``(start, end)`` span of every complete tool call block."""
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        while (start := text.find(start_token, position)) != -1:
            end = find_outside_tagged_values(
                text,
                end_token,
                start + len(start_token),
                "<arg_value>",
                "</arg_value>",
                start_token,
                final,
            )
            if end == -1:
                return
            position = end + len(end_token)
            yield start, position

    def _parse_xml_function_call(
        self, function_call_str: str
    ) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        function_call_str = function_call_str.strip()
        arg_start = function_call_str.find("<arg_key>")
        function_name = (
            function_call_str[:arg_start].strip()
            if arg_start != -1
            else function_call_str
        )
        if not function_name:
            return function_call_str, None, None

        arguments: Dict[str, Any] = {}
        for key, value in self.tool_arg_regex.findall(function_call_str):
            key = key.strip()
            # A string value sits inline between the tags, so its whitespace is data.
            if not self._is_string_parameter(function_name, key):
                value = self._decode_argument(function_name, key, value.strip())
            arguments[key] = value

        return None, function_name, arguments

    def _parse_xml_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        blocks = list(self._tool_call_blocks(model_output, final=True))
        if not blocks:
            return [(model_output, None, None)]
        return self._block_events(model_output, blocks, 0, len(model_output))

    def _block_events(
        self, text: str, blocks: List[Tuple[int, int]], position: int, end: int
    ) -> List[ToolEvent]:
        """Return the calls in ``blocks`` and the text around them, in order."""
        events: List[ToolEvent] = []
        for block_start, block_end in blocks:
            if block_start > position:
                events.append((text[position:block_start], None, None))
            body = text[
                block_start
                + len(self.tool_call_start_token) : block_end
                - len(self.tool_call_end_token)
            ]
            events.append(self._parse_xml_function_call(body))
            position = block_end
        if position < end:
            events.append((text[position:end], None, None))
        return events

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        """
        Extract tool calls from complete model output.

        Parses the model output to find JSON code blocks containing tool calls
        and extracts function names and parameters. Handles JSON parsing errors
        gracefully and deduplicates identical tool calls.

        Args:
            model_output (str): The complete output string from the model.

        Returns:
            List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
            A list of tuples where each tuple contains:
            - content (str or None): Raw content if parsing failed, None if successful
            - function_name (str or None): Name of the function to call
            - parameters (dict or None): Function parameters

        Example:
            >>> parser = Glm5ToolParser()
            >>> output = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Beijing</arg_value></tool_call>"
            >>> result = parser.extract_tool_calls(output)
            >>> print(result)
            [(None, 'get_weather', {'location': 'Beijing'})]
        """
        if (
            isinstance(model_output, str)
            and self.tool_call_start_token not in model_output
        ):
            return [(model_output, None, None)]
        if isinstance(model_output, str):
            return self._parse_xml_tool_calls(model_output)
        return [(str(model_output), None, None)]

    def _extract_delta_without_partial_start(
        self, current_text: str, delta_text: str
    ) -> Optional[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        content = self._plain_text_delta(
            current_text, delta_text, [self.tool_call_start_token]
        )
        return (content, None, None) if content else None

    _ARGUMENT_OPEN = re.compile(r"\s*<arg_key>(?P<key>[^<]+)</arg_key>\s*<arg_value>")
    handles_tool_call_marker = True

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        body = self._settled_length(text)
        if not text.startswith(self.tool_call_start_token, body):
            return None
        body += len(self.tool_call_start_token)
        start = text.find("<arg_key>", body)
        if start == -1:
            return None
        name = text[body:start].strip()
        return tagged_string_start(
            text,
            start,
            name,
            self._ARGUMENT_OPEN,
            "</arg_value>",
            lambda completed: self._parse_xml_function_call(name + completed)[2] or {},
        )

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> Optional[Union[ToolEvent, List[ToolEvent]]]:
        """
        Extract tool calls from streaming output.

        Args:
            previous_text (List[str]): Previous text chunks from the stream.
            current_text (str): Current accumulated text.
            delta_text (str): New text delta in this chunk.
        """
        if isinstance(current_text, str):
            if self.tool_call_start_token not in current_text:
                return self._extract_delta_without_partial_start(
                    current_text, delta_text
                )

            # Text after an unclosed start tag belongs to a tool call that is
            # still streaming. Emit only what became settled in this chunk:
            # plain text and every tool call block that closed, in order.
            previous = current_text[: len(current_text) - len(delta_text)]
            start = self._settled_length(previous)
            end = self._settled_length(current_text)
            if end <= start:
                return None

            blocks = list(self._tool_call_blocks(current_text, start))
            events = self._block_events(current_text, blocks, start, end)
            return events[0] if len(events) == 1 else events
        return (str(current_text), None, None)

    def flush_streaming_content(self, text: str) -> Optional[str]:
        # Streaming holds back an ending that may start the tool call tag.
        # When the stream ends there, it was plain text.
        settled = self._settled_length(text)
        if text.startswith(self.tool_call_start_token, settled):
            return None
        return text[settled:] or None

    @flush_with_finish_reason
    def flush_streaming_tool_calls(self, text: str) -> List[ToolEvent]:
        """
        Return the calls that streaming held back because a value without its
        closing tag hid their end, and the text after them.
        """
        settled = self._settled_length(text)
        blocks = list(self._tool_call_blocks(text, settled, final=True))
        if not blocks:
            return []
        return self._block_events(text, blocks, settled, len(text))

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
