import json
import logging
import re
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, Union

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolArgumentsDelta,
    ToolParser,
    find_outside_json_string,
    find_outside_tagged_values,
    request_tool_state_var,
)
from .argument_stream import ArgumentReader, json_argument_start, requested_tool

logger = logging.getLogger(__name__)


_XML_FUNCTION = re.compile(r"\s*<function\s*=\s*([a-zA-Z0-9_\-.]+)\s*>")
# The chat template writes a parameter name exactly as the tool schema spells it,
# so it can be any text, such as "城市", "max tokens" or "$filter".
_XML_PARAMETER_TAG = r"<parameter\s*=\s*([^<>\s](?:[^<>\n]*[^<>\s])?)\s*>"
_XML_PARAMETER = re.compile(r"\s*" + _XML_PARAMETER_TAG)
_XML_PARAMETER_END = "</parameter>"
_XML_PARAMETER_BLOCK = re.compile(
    _XML_PARAMETER_TAG + "(.*?)" + _XML_PARAMETER_END, re.DOTALL
)
# A call without </tool_call> that has all of its arguments. It may end inside
# </function> or </tool_call>, but not where another <parameter=...> can start.
_XML_CALL_END = re.compile(r"</(?:parameter|function)>\s*(?:</\w*)?\Z")
_JSON_BODY = re.compile(r"\s*\{")
_JSON_CALL = re.compile(r"<tool_call>\s*\{")
_JSON_CALL_NAME = re.compile(
    _JSON_CALL.pattern + r'\s*"name"\s*:\s*"([a-zA-Z0-9_\-.]+)"'
)

_StreamingEvent = Union[
    Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]],
    Tuple[
        Optional[str],
        Optional[str],
        Optional[Union[Dict[str, Any], ToolArgumentsDelta]],
        int,
    ],
]


class _ArgumentPrefix(NamedTuple):
    function: str
    value_end: int
    serialized: str


@register_tool_parser("qwen")
class QwenToolParser(ToolParser):
    """
    Tool parser implementation for Qwen model.

    This parser handles the specific format used by Qwen for tool calls,
    which uses XML-like tags for both thinking blocks and tool calls.

    """

    handles_tool_call_marker = True

    def __init__(self):
        """
        Initialize the Qwen tool parser.

        Sets up the XML-like tokens and regex patterns used for parsing
        Qwen model outputs containing thinking blocks and tool calls.
        """
        super().__init__()

        # Sentinel tokens for streaming mode
        self.think_start_token: str = "<think>"
        self.think_end_token: str = "</think>"
        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"

        # Regex patterns for parsing different content types
        self.think_regex = re.compile("<think>(.*?)</think>", re.DOTALL)
        self.content_start_regex = re.compile("<think>|<tool_call>")
        self.tool_call_complete_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>", re.DOTALL
        )
        self.tool_call_regex = re.compile(
            r"<tool_call>.*?</tool_call>|<tool_call>.*?$", re.DOTALL
        )

    def _parse_json_function_call(
        self,
        function_call_str: str,
    ) -> str:
        """
        Parse JSON function call from string.

        Extracts the JSON content from tool_call XML tags.

        Args:
            function_call_str (str): The function call string to parse.

        Returns:
            str: Extracted JSON string or original string if no match found.
        """
        start_token, end_token = self.tool_call_start_token, self.tool_call_end_token
        if function_call_str.startswith(start_token) and end_token in function_call_str:
            # A block from ``_get_function_calls``. Its arguments may hold the tags.
            return function_call_str[len(start_token) :].removesuffix(end_token)

        # First try to find complete tool calls
        function_calls = self.tool_call_complete_regex.findall(function_call_str)
        if len(function_calls) > 0:
            return function_calls[-1]

        # If no complete tool calls found, try to extract from incomplete tool calls
        # Handle cases like <tool_call><tool_call>_city
        if self.tool_call_start_token in function_call_str:
            # Extract content between the last tool_call start token and end of string
            last_start = function_call_str.rfind(self.tool_call_start_token)
            potential_json = function_call_str[
                last_start + len(self.tool_call_start_token) :
            ]
            # Remove any trailing tool_call end tokens
            if self.tool_call_end_token in potential_json:
                potential_json = potential_json.split(self.tool_call_end_token)[0]
            # Clean up any extra whitespace
            potential_json = potential_json.strip()
            if potential_json:
                return potential_json

        return function_call_str

    def _parse_json_function_call_stream(
        self,
        function_call_str: str,
    ) -> Optional[str]:
        """
        Parse JSON function call from streaming string.

        Extracts the JSON content from tool_call XML tags in streaming context.

        Args:
            function_call_str (str): The function call string to parse.

        Returns:
            Optional[str]: Extracted JSON string or None if no complete match found.
        """
        function_calls = self.tool_call_complete_regex.findall(function_call_str)
        if len(function_calls) == 0:
            return None
        return function_calls[-1]

    @staticmethod
    def _parse_partial_function_name(function_call_str: str) -> Optional[str]:
        """
        Return a function name as soon as an incomplete call exposes it.

        A JSON body is only read at its start, because an argument can hold text
        that looks like a call.
        """
        if _JSON_CALL.match(function_call_str):
            name = _JSON_CALL_NAME.match(function_call_str)
            return name[1] if name else None

        xml_match = re.search(
            r"<function\s*=\s*([a-zA-Z0-9_\-\.]+)\s*>", function_call_str
        )
        if xml_match:
            return xml_match.group(1)

        json_match = re.search(r'"name"\s*:\s*"([a-zA-Z0-9_\-\.]+)"', function_call_str)
        if json_match:
            return json_match.group(1)
        return None

    def is_contain_think_end_token(self, model_output: str) -> bool:
        """
        Check if the model output contains the think end token.

        Args:
            model_output (str): The model output to check.

        Returns:
            bool: True if think end token is present.
        """
        return self.think_end_token in model_output

    def is_contain_think(self, model_output: str) -> bool:
        """
        Check if the model output contains complete thinking blocks.

        Args:
            model_output (str): The model output to check.

        Returns:
            bool: True if complete thinking blocks are present.
        """
        return self.think_regex.search(model_output) is not None

    def is_contain_tool_call(self, model_output: str) -> bool:
        """
        Check if the model output contains complete tool calls.

        Args:
            model_output (str): The model output to check.

        Returns:
            bool: True if complete tool calls are present.
        """
        return self.tool_call_complete_regex.search(model_output) is not None

    def is_contain_tool_call_start_token(self, model_output: str) -> bool:
        """
        Check if the model output contains the tool call start token.

        Args:
            model_output (str): The model output to check.

        Returns:
            bool: True if tool call start token is present.
        """
        return self.tool_call_start_token in model_output

    def is_contain_tool_call_end_token(self, model_output: str) -> bool:
        """
        Check if the model output contains the tool call end token.

        Args:
            model_output (str): The model output to check.

        Returns:
            bool: True if tool call end token is present.
        """
        return self.tool_call_end_token in model_output

    def _get_function_calls(self, model_output: str) -> List[str]:
        """
        Extract all function calls and content blocks from model output.

        Parses the model output to separate thinking blocks, tool calls,
        and regular content into individual components.

        Args:
            model_output (str): The complete model output to parse.

        Returns:
            List[str]: List of content blocks (text, thinking blocks, tool calls).
        """
        functions_calls = []
        last_end = 0
        position = 0
        while m := self.content_start_regex.search(model_output, position):
            position = m.end()
            is_call = m.group() == self.tool_call_start_token
            end_token = self.tool_call_end_token if is_call else self.think_end_token
            if is_call:
                end = self._tool_call_end(model_output, position, final=True)
            else:
                end = model_output.find(end_token, position)
                if end == -1:
                    continue
            # Add any text before the current block
            if m.start() > last_end:
                functions_calls.append(model_output[last_end : m.start()])
                last_end = m.start()
            if end == -1:
                # The output ends inside this call.
                break
            # Add the think or tool_call block
            position = last_end = end + len(end_token)
            functions_calls.append(model_output[m.start() : last_end])
        # Add any remaining text after the last match
        if last_end < len(model_output):
            functions_calls.append(model_output[last_end:])
        return functions_calls

    def _get_function_calls_streaming(self, model_output: str) -> List[str]:
        """
        Extract function calls from streaming model output.

        Finds both complete and incomplete tool calls in streaming context.

        Args:
            model_output (str): The streaming model output to parse.

        Returns:
            List[str]: List of tool call blocks (complete or incomplete).
        """
        matched_ranges = self.tool_call_regex.findall(model_output)
        return matched_ranges

    def _tool_call_end(self, text: str, body: int, final: bool = False) -> int:
        """
        Return the index of the tag that closes the tool call whose body starts
        at ``body``, or -1 while it is open. The same tag inside an argument is
        text. With ``final`` the text is complete.
        """
        start_token, end_token = self.tool_call_start_token, self.tool_call_end_token
        if text.find(end_token, body) == -1:
            return -1
        # A stream scans its whole text for every chunk. Remember where the
        # finished calls end, so that their arguments are read only once.
        state = request_tool_state_var.get()
        ends = {} if state is None else state.setdefault("qwen_call_ends", {})
        if text.startswith(end_token, ends.get(body, len(text))):
            return ends[body]
        if _JSON_BODY.match(text, body):
            end = find_outside_json_string(text, end_token, body, start_token, final)
        else:
            end = find_outside_tagged_values(
                text,
                end_token,
                body,
                "<parameter",
                _XML_PARAMETER_END,
                start_token,
                final,
            )
        if end != -1:
            ends[body] = end
        return end

    def _scan_tool_calls(
        self, text: str, final: bool = False
    ) -> Tuple[List[Tuple[int, int]], int]:
        """
        Locate tool call blocks with ``str.find`` instead of the lazy regexes.

        Streaming calls this on the whole accumulated text for every token,
        so a regex scan here makes long tool calls quadratic with a large
        constant. The result matches ``tool_call_complete_regex`` and
        ``tool_call_regex``, except that a closing tag inside an argument does
        not end a block.

        Returns:
            The ``(start, end)`` span of every complete block, and the start
            of the trailing unclosed block, or -1 when there is none.
        """
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        blocks: List[Tuple[int, int]] = []
        pos = 0
        while True:
            start = text.find(start_token, pos)
            if start == -1:
                return blocks, -1
            end = self._tool_call_end(text, start + len(start_token), final)
            if end == -1:
                return blocks, start
            pos = end + len(end_token)
            blocks.append((start, pos))

    def _last_function_call(
        self, text: str, blocks: List[Tuple[int, int]], partial_start: int
    ) -> str:
        """Return ``_get_function_calls_streaming(text)[-1]``, or "" if empty."""
        if partial_start != -1:
            # ``.*?$`` stops before a final newline.
            stop = len(text) - 1 if text.endswith("\n") else len(text)
            return text[partial_start:stop]
        if blocks:
            start, end = blocks[-1]
            return text[start:end]
        return ""

    def _iter_tool_call_tags(self, text: str):
        """Yield ``(start, end, is_start_token)`` for each tool call tag in order."""
        start_token = self.tool_call_start_token
        end_token = self.tool_call_end_token
        next_start = text.find(start_token)
        next_end = text.find(end_token)
        while next_start != -1 or next_end != -1:
            if next_end == -1 or (next_start != -1 and next_start < next_end):
                tag_end = next_start + len(start_token)
                yield next_start, tag_end, True
                next_start = text.find(start_token, tag_end)
                if next_end != -1 and next_end < tag_end:
                    next_end = text.find(end_token, tag_end)
            else:
                tag_end = next_end + len(end_token)
                yield next_end, tag_end, False
                next_end = text.find(end_token, tag_end)
                if next_start != -1 and next_start < tag_end:
                    next_start = text.find(start_token, tag_end)

    @staticmethod
    def _trailing_whitespace_start(text: str) -> int:
        """Return where the whitespace at the end of ``text`` starts."""
        index = len(text)
        while index and text[index - 1].isspace():
            index -= 1
        return index

    @staticmethod
    def _plain_text_window(text: str, start: int, end: int) -> str:
        """
        Return the plain text that is checked for whitespace before release.

        Only new text and the suffix still held back pass through here, so the
        work per chunk does not grow with the text already streamed.
        """
        return text[start:end]

    def _released_plain_text_end(
        self, text: str, run_start: int, start: int, end: int, trailing: bool
    ) -> int:
        """
        Return where the plain text in ``text[start:end]`` may be streamed up to.

        ``run_start`` is where the run of plain text begins. When ``start`` is
        past it, the run already held streamed content. A run between two tags
        is released whole, unless it is only the whitespace that separates
        tool calls. A run at the end of the text holds its trailing whitespace
        back until later text shows whether it is part of the content.
        """
        window = self._plain_text_window(text, start, end)
        if trailing:
            return start + len(window.rstrip())
        if start > run_start or window.strip():
            return end
        return start

    def flush_streaming_content(self, text: str) -> Optional[str]:
        """Release the trailing whitespace of content that follows a tool call."""
        # Flush scans the full transcript, not the sliding window.
        state = request_tool_state_var.get()
        if state is not None and state.get("qwen_window", (0, 0))[0]:
            state.pop("qwen_call_ends", None)
        blocks, partial_start = self._scan_tool_calls(text)
        if not blocks or partial_start != -1:
            # No tool call yet, so nothing was held back, or the text ends
            # inside an unfinished call.
            return None
        held = self._trailing_whitespace_start(text)
        if held == len(text) or any(
            text.endswith(tag, 0, held)
            for tag in (self.tool_call_start_token, self.tool_call_end_token)
        ):
            # No whitespace held, or only the whitespace after a tag.
            return None
        return text[held:]

    @staticmethod
    def _validate_json_call(parsed: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not isinstance(parsed, dict):
            return None
        name = parsed.get("name")
        arguments = parsed.get("arguments")
        if isinstance(name, str) and name.strip() and isinstance(arguments, dict):
            return name, arguments
        return None

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        """
        Extract tool calls from complete model output.

        Parses the model output to find tool calls and thinking blocks,
        extracting function names and arguments from JSON content within
        tool_call XML tags.

        Args:
            model_output (str): The complete output string from the model.

        Returns:
            List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
            A list of tuples where each tuple contains:
            - content (str or None): Raw content if parsing failed, None if successful
            - function_name (str or None): Name of the function to call
            - arguments (dict or None): Function arguments

        Example:
            >>> parser = QwenToolParser()
            >>> output = '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Beijing"}}\n</tool_call>'
            >>> result = parser.extract_tool_calls(output)
            >>> print(result)
            [(None, 'get_weather', {'location': 'Beijing'})]
        """
        # If no tool call tokens, return original output as content
        if self.tool_call_start_token not in model_output:
            return [(model_output, None, None)]

        try:
            function_calls = self._get_function_calls(model_output)
            if len(function_calls) == 0:
                return [(model_output, None, None)]

            results: List[
                Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]
            ] = []
            for function_call in function_calls:
                # Text outside tool call tags (preamble, reasoning, blank
                # lines between calls) is plain content, as in streaming.
                if self.tool_call_start_token not in function_call:
                    results.append((function_call, None, None))
                    continue
                try:
                    parsed_json = self._parse_json_function_call(function_call)
                    if (
                        not function_call.endswith(self.tool_call_end_token)
                        and not _JSON_BODY.match(parsed_json)
                        and not _XML_CALL_END.search(parsed_json)
                    ):
                        # The output was cut off before all arguments were written.
                        # Without the missing ones, the call would look complete.
                        results.append((function_call, None, None))
                        continue
                    # Check for Qwen3.5 XML-like format before JSON parsing
                    end_index = parsed_json.find(">")
                    if end_index != -1:
                        res = self.parse_qwen35_tool_call(parsed_json)
                        if res:
                            results.append(res)
                            continue
                    res = json.loads(parsed_json, strict=False)
                    call = self._validate_json_call(res)
                    if call is not None:
                        results.append((None, call[0], call[1]))
                    else:
                        logger.warning(
                            "Invalid tool call format, expected object with non-empty string name and dict arguments: %s",
                            res,
                        )
                        results.append((function_call, None, None))
                except Exception as e:
                    logger.error(
                        "Can't parse single qwen tool call output: %s. Error: %s",
                        function_call,
                        e,
                    )
                    results.append((function_call, None, None))
            return results

        except Exception as e:
            logger.error(
                "Can't parse qwen tool call output: %s. Error: %s",
                model_output,
                e,
            )
            return [(model_output, None, None)]

    def extract_tool_calls_streaming(
        self,
        previous_text: List[str],
        current_text: str,
        delta_text: str,
        *,
        final: bool = False,
    ) -> Optional[
        Union[
            Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]],
            Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]], int],
            List[
                Union[
                    Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]],
                    Tuple[
                        Optional[str],
                        Optional[str],
                        Optional[Dict[str, Any]],
                        int,
                    ],
                ]
            ],
        ]
    ]:
        """
        Extract tool calls from streaming output.

        Processes streaming model output to detect and extract tool calls
        as they are being generated. Handles incomplete tool calls and
        determines when a complete tool call is available.

        Args:
            previous_text (List[str]): Previous text chunks from the stream.
            current_text (str): Current accumulated text.
            delta_text (str): New text delta in this chunk.
            final (bool): Whether ``current_text`` is the complete output.

        Returns:
            Optional tuple containing:
            - content (str or None): Text content or None for tool calls
            - function_name (str or None): Name of the function to call
            - arguments (dict or None): Function arguments
            - tool_call_index (int): Absolute index for a parsed tool call
            A list is returned when one model chunk advances multiple calls.
            Returns None if no tool-call delta is ready.

        Note:
            This method is designed to work with Qwen's streaming output format
            and handles partial tool calls during generation.
        """
        try:
            # Check if current output contains tool_call start token
            if self.is_contain_tool_call_start_token(current_text):
                previous_blocks, previous_partial_start = self._scan_tool_calls(
                    previous_text[-1]
                )
                current_blocks, current_partial_start = self._scan_tool_calls(
                    current_text, final
                )
                tool_events: List[
                    Union[
                        Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]],
                        Tuple[
                            Optional[str],
                            Optional[str],
                            Optional[Dict[str, Any]],
                            int,
                        ],
                    ]
                ] = []
                completed_events: Dict[
                    int,
                    Union[
                        Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]],
                        Tuple[
                            Optional[str],
                            Optional[str],
                            Optional[Dict[str, Any]],
                            int,
                        ],
                    ],
                ] = {}

                # Associate each newly completed call with the end position of
                # its closing tag. Content and tool events are emitted below by
                # walking the generated text, rather than grouping events by
                # type and losing their original order.
                start_len = len(self.tool_call_start_token)
                end_len = len(self.tool_call_end_token)
                for tool_call_index, (block_start, block_end) in enumerate(
                    current_blocks
                ):
                    if tool_call_index < len(previous_blocks):
                        continue
                    function_call = current_text[
                        block_start + start_len : block_end - end_len
                    ]
                    if not function_call.strip():
                        continue
                    try:
                        end_index = function_call.find(">")
                        if end_index != -1:
                            parsed = self.parse_qwen35_tool_call(function_call)
                            if parsed:
                                completed_events[block_end] = (
                                    *parsed,
                                    tool_call_index,
                                )
                                continue
                        parsed_json = json.loads(function_call, strict=False)
                        call = self._validate_json_call(parsed_json)
                        if call is None:
                            logger.warning(
                                "Skipping malformed Qwen streaming tool call: %s",
                                function_call,
                            )
                            continue
                        completed_events[block_end] = (
                            None,
                            call[0],
                            call[1],
                            tool_call_index,
                        )
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                        logger.warning(
                            "Skipping malformed Qwen streaming tool call: %s. "
                            "Error: %s",
                            function_call,
                            e,
                        )

                # Text before ``pending_start`` has already been streamed or
                # dropped. After a tool call tag, the whitespace at the end of
                # the previous text is held back until later text shows whether
                # it is content, so it is released together with that text.
                # New text that is only whitespace cannot classify the held
                # run, and releases nothing, so the run is scanned once, when
                # text that classifies it arrives, rather than on every chunk.
                previous = previous_text[-1]
                classifies = bool(current_text[len(previous) :].strip())
                pending_start = len(previous)
                if classifies and previous_blocks and previous_partial_start == -1:
                    pending_start = self._trailing_whitespace_start(previous)
                if previous_partial_start != -1:
                    # Later text can show that this call ended before the end
                    # of the previous text. What follows it is still unsent.
                    classifies = True
                    pending_start = previous_partial_start

                def release(run_start: int, end: int, trailing: bool) -> None:
                    if not classifies:
                        return
                    start = max(run_start, pending_start)
                    if start >= end:
                        return
                    stop = self._released_plain_text_end(
                        current_text, run_start, start, end, trailing
                    )
                    if start < stop:
                        tool_events.append((current_text[start:stop], None, None))

                block_ends = {block_end for _, block_end in current_blocks}
                inside_tool_call = False
                cursor = 0
                for tag_start, tag_end, is_start_tag in self._iter_tool_call_tags(
                    current_text
                ):
                    if inside_tool_call:
                        if not is_start_tag and tag_end not in block_ends:
                            # The tag is part of an argument.
                            continue
                    else:
                        release(cursor, tag_start, False)

                    if is_start_tag:
                        inside_tool_call = True
                    else:
                        inside_tool_call = False
                        completed_event = completed_events.get(tag_end)
                        if completed_event is not None:
                            tool_events.append(completed_event)
                    cursor = tag_end

                if not inside_tool_call:
                    release(cursor, len(current_text), True)

                partial_call = self._last_function_call(
                    current_text, current_blocks, current_partial_start
                )
                if current_partial_start != -1 and not self.is_contain_think(
                    partial_call
                ):
                    # Emit the tool identity once its first argument begins.
                    # The completed event later reuses the same index and call ID.
                    func_name = self._parse_partial_function_name(partial_call)
                    has_argument_start = self._has_partial_argument_start(partial_call)
                    previous_partial = self._last_function_call(
                        previous_text[-1], previous_blocks, previous_partial_start
                    )
                    previous_had_argument_start = self._has_partial_argument_start(
                        previous_partial
                    )
                    if (
                        func_name is not None
                        and has_argument_start
                        and (
                            len(current_blocks) != len(previous_blocks)
                            or not previous_had_argument_start
                        )
                    ):
                        tool_events.append((None, func_name, None, len(current_blocks)))

                if not tool_events:
                    return None
                if len(tool_events) == 1:
                    return tool_events[0]
                return tool_events
            else:
                # Return delta text as regular content
                return (delta_text, None, None)

        except Exception as e:
            logger.error("Error in Qwen streaming tool call extraction: %s", e)
            raise

    def _has_partial_argument_start(self, partial_call: str) -> bool:
        if _JSON_CALL.match(partial_call):
            start = json_argument_start(
                partial_call,
                len(self.tool_call_start_token),
                "arguments",
                allow_control_chars=True,
            )
            return start is not None and bool(start.name.strip())
        return bool(re.search(r"<parameter\s*=", partial_call))

    def _is_valid_block(self, block_text: str) -> bool:
        if not block_text.strip():
            return False
        try:
            end_index = block_text.find(">")
            if end_index != -1 and self.parse_qwen35_tool_call(block_text):
                return True
            return (
                self._validate_json_call(json.loads(block_text, strict=False))
                is not None
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return False

    def extract_tool_calls_with_argument_deltas(
        self,
        previous_text: str,
        current_text: str,
        sent_arguments: Dict[int, Union[_ArgumentPrefix, ArgumentReader]],
        fallback_calls: Set[int],
        *,
        finish_reason: Optional[str],
    ) -> List[_StreamingEvent]:
        # A tag can arrive across multiple engine chunks. Keep its undecided
        # suffix out of the plain-text stream until the next chunk resolves it.
        marker = (self.tool_call_start_token,)
        previous_end = len(previous_text) - self._partial_marker_length(
            previous_text, marker
        )
        current_end = len(current_text)
        if finish_reason is None:
            current_end -= self._partial_marker_length(current_text, marker)
        current = current_text[:current_end]
        events: List[_StreamingEvent] = []
        state = request_tool_state_var.get()
        wire_indices: Dict[int, int] = (
            state.setdefault("qwen_wire_indices", {}) if state is not None else {}
        )
        next_wire_index: int = (
            state.get("qwen_next_wire_index", 0) if state is not None else 0
        )

        def allocate_wire_index() -> int:
            nonlocal next_wire_index
            index = next_wire_index
            next_wire_index += 1
            if state is not None:
                state["qwen_next_wire_index"] = next_wire_index
            return index

        def wire_index_for(source_index: int) -> int:
            if state is not None:
                if source_index not in wire_indices:
                    wire_indices[source_index] = allocate_wire_index()
                return wire_indices[source_index]
            all_blocks, _ = self._scan_tool_calls(current)
            start_len = len(self.tool_call_start_token)
            end_len = len(self.tool_call_end_token)
            valid_before = sum(
                1
                for idx, (b_start, b_end) in enumerate(all_blocks)
                if idx < source_index
                and self._is_valid_block(current[b_start + start_len : b_end - end_len])
            )
            return valid_before + sum(i < source_index for i in fallback_calls)

        # Keep the full history owned by the caller. Only search the new
        # window once we know that no call has started in the prefix.
        if state is not None and (not previous_text or state.get("qwen_plain")):
            start_at = max(0, previous_end - len(self.tool_call_start_token) + 1)
            state["qwen_plain"] = (
                current.find(self.tool_call_start_token, start_at) == -1
            )
            if state["qwen_plain"]:
                if current_end > previous_end:
                    events.append((current[previous_end:], None, None))
                return events
        # Check only newly completed tags, including a split across the
        # previous boundary. A comparison operator in code is ordinary data.
        unchanged = (
            state is not None
            and finish_reason is None
            and not any(
                current.find(tag, max(0, previous_end - len(tag) + 1)) != -1
                for tag in (self.tool_call_start_token, self.tool_call_end_token)
            )
        )
        if state is not None and state.get("qwen_wait_parameter"):
            # A non-string XML value is decoded only when complete. Check
            # the overlap as its closing tag may span multiple deltas.
            if (
                unchanged
                and current.find(
                    _XML_PARAMETER_END,
                    max(0, previous_end - len(_XML_PARAMETER_END) + 1),
                )
                == -1
            ):
                return events
            state.pop("qwen_wait_parameter")
        if unchanged and state is not None and state.get("qwen_after_call"):
            # Match the normal parser's trailing whitespace policy. A new
            # tag or a final flush still goes through the full parser.
            if current[previous_end:].strip():
                pending = previous_end
                while pending and previous_text[pending - 1].isspace():
                    pending -= 1
                released = current[pending:].rstrip()
                if released:
                    events.append((released, None, None))
            return events
        if (
            unchanged
            and state is not None
            and state.get("qwen_active_index") in sent_arguments
        ):
            index = state["qwen_active_index"]
            active = sent_arguments[index]
            wire = wire_index_for(index)
            if isinstance(active, ArgumentReader):
                part = active.read(current)
                if part:
                    events.append(
                        (None, active.start.name, ToolArgumentsDelta(part), wire)
                    )
                return events
            if current.find(_XML_PARAMETER_END, active.value_end) == -1:
                updated = self._xml_argument_prefix(current, 0, active)
                if updated and updated.value_end > active.value_end:
                    sent_arguments[index] = updated
                    part = updated.serialized[len(active.serialized) :]
                    events.append(
                        (None, active.function, ToolArgumentsDelta(part), wire)
                    )
                return events
        # Retain one complete block as context for the legacy whitespace
        # rules. Translate window-relative call indices back to wire order.
        offset, base = state.get("qwen_window", (0, 0)) if state else (0, 0)
        window = current[offset:]
        # The end of the output also settles a call whose last value was not closed.
        complete = finish_reason not in (None, "length")
        if current_end > previous_end or (
            complete and self.tool_call_start_token in window
        ):
            parsed = self.extract_tool_calls_streaming(
                [previous_text[offset:previous_end]],
                window,
                current[previous_end:],
                final=complete,
            )
            if isinstance(parsed, list):
                events.extend(parsed)
            elif parsed:
                events.append(parsed)

        # The legacy parser can expose the name before it has confirmed
        # arguments. Hold it until we have a safe fragment or a complete call.
        completed: List[_StreamingEvent] = []
        for event in events:
            if len(event) == 3:
                completed.append(event)
                continue
            content, name, arguments, call_index = event
            if arguments is None:
                continue
            call_index += base
            sent = sent_arguments.pop(call_index, None)
            if sent is None:
                completed.append((content, name, arguments, wire_index_for(call_index)))
                continue
            if isinstance(sent, ArgumentReader):
                assert name is not None
                fragment = (
                    sent.finish(name, arguments, current)
                    if isinstance(arguments, dict)
                    else None
                )
            else:
                prefix = sent.serialized
                final = json.dumps(arguments, ensure_ascii=False)
                fragment = final[len(prefix) :] if final.startswith(prefix) else None
            if fragment is None:
                logger.debug("Qwen tool call %d could not be reconciled", call_index)
                fallback_calls.add(call_index)
                fallback_wire = (
                    allocate_wire_index()
                    if state is not None
                    else wire_index_for(call_index) + 1
                )
                completed.append((content, name, arguments, fallback_wire))
            else:
                completed.append(
                    (
                        content,
                        name,
                        ToolArgumentsDelta(fragment),
                        wire_index_for(call_index),
                    )
                )
        events = completed

        if finish_reason is not None:
            return events
        blocks, partial = self._scan_tool_calls(window)
        call_index = base + len(blocks)
        # Keep one rejected prefix for the caller's incomplete-stream
        # check. Only the active index above may consume new text.
        if state is not None:
            rejected = state.get("qwen_rejected")
            for index in tuple(sent_arguments):
                if index < call_index:
                    if rejected is None:
                        rejected = state["qwen_rejected"] = index
                    elif index != rejected:
                        del sent_arguments[index]
            state["qwen_after_call"] = bool(blocks) and partial == -1
            state["qwen_active_index"] = call_index if partial != -1 else None
            if blocks:
                # Cached body and end positions are relative to the scan window.
                if blocks[-1][0]:
                    state.pop("qwen_call_ends", None)
                state["qwen_window"] = (offset + blocks[-1][0], call_index - 1)
        if partial == -1:
            return events
        partial += offset
        previous = sent_arguments.get(call_index)
        if isinstance(previous, ArgumentReader):
            raw = previous
        elif (
            previous is None
            and (
                start := json_argument_start(
                    current,
                    partial + len(self.tool_call_start_token),
                    "arguments",
                    allow_control_chars=True,
                )
            )
            and requested_tool(start.name)
        ):
            raw = ArgumentReader(start)
            sent_arguments[call_index] = raw
        else:
            raw = None

        if raw is not None:
            name = raw.start.name
            fragment = raw.read(current)
            if not fragment:
                return events
        else:
            assert previous is None or isinstance(previous, _ArgumentPrefix)
            candidate = self._xml_argument_prefix(current, partial, previous)
            if candidate is None or candidate == previous:
                return events
            prefix = previous.serialized if previous else ""
            if not candidate.serialized.startswith(prefix):
                return events
            sent_arguments[call_index] = candidate
            name = candidate.function
            fragment = candidate.serialized[len(prefix) :]

        events.append(
            (None, name, ToolArgumentsDelta(fragment), wire_index_for(call_index))
        )
        return events

    def _xml_argument_prefix(
        self, text: str, start: int, previous: Optional[_ArgumentPrefix]
    ) -> Optional[_ArgumentPrefix]:
        # Keep a possible closing tag and the template's final newline out of
        # the emitted string. Within the same parameter, escape only new text.
        tail = len(text) - self._partial_marker_length(text, (_XML_PARAMETER_END,))
        if tail and text[tail - 1] == "\n":
            tail -= 1
        if previous and text.find(_XML_PARAMETER_END, previous.value_end) == -1:
            if tail <= previous.value_end:
                return previous
            delta = json.dumps(text[previous.value_end : tail], ensure_ascii=False)[
                1:-1
            ]
            return _ArgumentPrefix(previous.function, tail, previous.serialized + delta)

        function = _XML_FUNCTION.match(text, start + len(self.tool_call_start_token))
        if function is None:
            return None
        name = function[1]
        arguments: Dict[str, Any] = {}
        position = function.end()
        while parameter := _XML_PARAMETER.match(text, position):
            key = parameter[1]
            if key in arguments:
                return None
            start = parameter.end()
            end = text.find(_XML_PARAMETER_END, start)
            if end == -1:
                if text.startswith("\n", start):
                    start += 1
                if not self._is_string_parameter(name, key):
                    state = request_tool_state_var.get()
                    if state is not None:
                        state["qwen_wait_parameter"] = True
                    return None
                if tail <= start:
                    return None
                arguments[key] = text[start:tail]
                # Leave the string and object open until the parsed tool call
                # confirms the exact arguments.
                return _ArgumentPrefix(
                    name, tail, json.dumps(arguments, ensure_ascii=False)[:-2]
                )
            arguments[key] = self._parse_xml_value(name, key, text[start:end])
            position = end + len(_XML_PARAMETER_END)
        return None

    @staticmethod
    def _parse_xml_value(function: str, key: str, value: str) -> Any:
        # Strip only the template's surrounding newlines. Preserve whitespace
        # and do not coerce a schema-declared string such as "404".
        value = value.removeprefix("\n").removesuffix("\n")
        if not ToolParser._is_string_parameter(function, key):
            return ToolParser._decode_argument(function, key, value)
        return value

    @staticmethod
    def parse_qwen35_tool_call(text: str):
        """
        Parse Qwen3.5 tool call.
        """
        if _JSON_BODY.match(text):
            # An argument of a JSON call can hold text that looks like XML.
            return None
        func_match = re.search(r"<function\s*=\s*([a-zA-Z0-9_\-\.]+)\s*>", text)
        if not func_match:
            logger.warning(
                "Function name not found in tool call for xml format: %s", text
            )
            return None

        func_name = func_match.group(1)

        args = {}
        for key, value in _XML_PARAMETER_BLOCK.findall(text):
            args[key] = QwenToolParser._parse_xml_value(func_name, key, value)

        return None, func_name, args
