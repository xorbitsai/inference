import json
import logging
import re
from typing import Iterator, List, Optional, Tuple

from . import register_tool_parser
from .abstract_tool_parser import ToolParser, find_outside_json_string
from .argument_stream import ArgumentStart, stream_delimited_calls

logger = logging.getLogger(__name__)


@register_tool_parser("deepseek-r1")
class DeepseekR1ToolParser(ToolParser):
    """
    Tool parser implementation for DeepSeek R1 model.

    This parser handles the specific format used by DeepSeek R1 for tool calls,
    which includes special Unicode tokens and JSON-formatted function arguments.
    """

    _WRAPPER_START = "<｜tool▁calls▁begin｜>"
    _WRAPPER_END = "<｜tool▁calls▁end｜>"
    _FENCE_END = "\n```"
    _CALL_HEADER = re.compile(
        r"<｜tool▁call▁begin｜>function<｜tool▁sep｜>([^\n]+)\n```json\n"
    )
    _JSON_OPEN = re.compile(r"function<｜tool▁sep｜>([^\n]+)\n```json\n\s*(?=\{)")

    def __init__(self):
        """
        Initialize the DeepSeek R1 tool parser.
        """
        super().__init__()

        # Sentinel tokens for streaming mode
        self.think_start_token: str = "<think>"
        self.think_end_token: str = "</think>"
        self.tool_call_start_token: str = "<｜tool▁call▁begin｜>"
        self.tool_call_end_token: str = "<｜tool▁call▁end｜>"

        # Kept for callers referencing the legacy regex attributes.
        self.tool_calls_regex = (
            r"<\｜tool▁call▁begin｜>function<\｜tool▁sep｜>([^\n]+)\n"
            r"```json\n(.*?)\n```<\｜tool▁call▁end｜>"
        )
        self.content_regex = r"(<\｜tool▁calls▁begin｜>.*?<\｜tool▁calls▁end｜>)"

    def _find_call_end(self, text: str, json_start: int, *, final: bool = False) -> int:
        return find_outside_json_string(
            text,
            self.tool_call_end_token,
            json_start,
            self.tool_call_start_token,
            final=final,
        )

    def _find_wrapper_end(
        self,
        text: str,
        start: int,
        *,
        inside_json: bool = False,
        final: bool = False,
    ) -> int:
        position = start
        end_len = len(self.tool_call_end_token)
        while (next_close := text.find(self._WRAPPER_END, position)) != -1:
            if inside_json:
                json_start = position
                inside_json = False
            else:
                next_call = self._CALL_HEADER.search(text, position, next_close)
                if next_call is None:
                    return next_close
                json_start = next_call.end()
            call_close = self._find_call_end(text, json_start, final=final)
            if call_close == -1 or next_close < call_close:
                wrapper_close = find_outside_json_string(
                    text,
                    self._WRAPPER_END,
                    json_start,
                    self.tool_call_start_token,
                    final=final,
                )
                if call_close == -1:
                    return wrapper_close
                if wrapper_close != -1 and wrapper_close < call_close:
                    return wrapper_close
            position = call_close + end_len
        return -1

    def _iter_calls(
        self,
        text: str,
        start: int = 0,
        end: Optional[int] = None,
        *,
        final: bool = False,
    ) -> Iterator[Tuple[str, str, int, int, bool]]:
        limit = len(text) if end is None else end
        position = start
        end_len = len(self.tool_call_end_token)
        while (header := self._CALL_HEADER.search(text, position, limit)) is not None:
            call_close = self._find_call_end(text, header.end(), final=final)
            if call_close == -1 or call_close + end_len > limit:
                return
            call_end = call_close + end_len
            raw_block = text[header.end() : call_close]
            if raw_block.endswith(self._FENCE_END):
                yield (
                    header[1],
                    raw_block[: -len(self._FENCE_END)],
                    header.start(),
                    call_end,
                    True,
                )
            else:
                yield (
                    header[1],
                    text[header.start() : call_end],
                    header.start(),
                    call_end,
                    False,
                )
            position = call_end

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[dict]]]:
        """
        Extract tool calls from complete model output.

        Parses the model output to find tool call patterns and extracts
        function names and arguments. Handles JSON parsing errors gracefully
        and deduplicates identical tool calls.

        Args:
            model_output (str): The complete output string from the model.

        Returns:
            List[Tuple[Optional[str], Optional[str], Optional[dict]]]:
            A list of tuples where each tuple contains:
            - content (str or None): Raw content if parsing failed, None if successful
            - function_name (str or None): Name of the function to call
            - arguments (dict or None): Parsed function arguments

        Example:
            >>> parser = DeepseekR1ToolParser()
            >>> output = '<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n```json\n{"location": "上海", "unit": "celsius"}\n```<｜tool▁call▁end｜>'
            >>> result = parser.extract_tool_calls(output)
            >>> print(result)
            [(None, 'get_current_weather', {'location': 'Beijing'})]
        """
        # If no tool call tokens, return original output as content
        if self.tool_call_start_token not in model_output:
            return [(model_output, None, None)]

        # Get all content blocks (text, thinking blocks, tool calls)
        function_calls = self._get_function_calls(model_output)

        # Use set for deduplication of identical tool calls
        tool_calls = set()
        results: List[Tuple[Optional[str], Optional[str], Optional[dict]]] = []

        for content_block in function_calls:
            # Check if this block is a tool call
            if (
                self.tool_call_start_token in content_block
                and self.tool_call_end_token in content_block
            ):
                matches = list(self._iter_calls(content_block, final=True))
                if not matches:
                    # Malformed tool call, treat as regular content
                    results.append((content_block, None, None))
                    continue

                # A tool calls block may hold several parallel calls
                for func_name, raw_json, _, _, valid_fence in matches:
                    if not valid_fence:
                        results.append((raw_json, None, None))
                        continue
                    func_and_args = None
                    tool_call_tuple: Tuple[Optional[str], Optional[str], Optional[dict]]
                    try:
                        # Parse JSON arguments
                        parsed = json.loads(raw_json)
                        if not isinstance(parsed, dict):
                            results.append((raw_json, None, None))
                            continue
                        func_and_args = parsed
                        # Hashable form of the arguments (values may be
                        # lists or objects) for deduplication
                        arguments_hashable = json.dumps(func_and_args, sort_keys=True)
                        tool_call_tuple = (
                            None,  # No content error
                            func_name,
                            func_and_args,
                        )
                    except Exception as e:
                        # JSON parsing failed, treat as raw content
                        logger.warning(
                            f"Failed to parse tool call JSON: {raw_json}, error: {e}"
                        )
                        tool_call_tuple = (raw_json, None, None)
                        arguments_hashable = None

                    # Create deduplication key
                    dedup_key = (
                        (func_name, arguments_hashable)
                        if func_and_args is not None
                        else raw_json
                    )

                    # Add to results if not already seen
                    if dedup_key not in tool_calls:
                        tool_calls.add(dedup_key)
                        results.append(tool_call_tuple)
            else:
                # This is regular content (text or thinking block), add as-is
                if content_block.strip():  # Only add non-empty content
                    results.append((content_block, None, None))

        return results

    def _find_wrapper_start(
        self, text: str, position: int, *, final: bool = False
    ) -> int:
        end_len = len(self.tool_call_end_token)
        start = text.find(self._WRAPPER_START, position)
        while start != -1:
            header = self._CALL_HEADER.search(text, position, start)
            if header is None:
                return start
            call_close = self._find_call_end(text, header.end(), final=final)
            if call_close == -1 or start < call_close:
                if call_close == -1:
                    wrapper_start = find_outside_json_string(
                        text,
                        self._WRAPPER_START,
                        header.end(),
                        self.tool_call_start_token,
                        final=final,
                    )
                    return wrapper_start
                fence_len = len(self._FENCE_END)
                limit = (
                    call_close - fence_len
                    if call_close - header.end() >= fence_len
                    and text.startswith(self._FENCE_END, call_close - fence_len)
                    else call_close
                )
                wrapper_start = find_outside_json_string(
                    text[:limit],
                    self._WRAPPER_START,
                    header.end(),
                    self.tool_call_start_token,
                    final=final,
                )
                if wrapper_start != -1:
                    return wrapper_start
            position = call_close + end_len
            if position > start:
                start = text.find(self._WRAPPER_START, position)
        return -1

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
        start_len = len(self._WRAPPER_START)
        end_len = len(self._WRAPPER_END)
        while (
            start := self._find_wrapper_start(model_output, last_end, final=True)
        ) != -1:
            wrapper_end = self._find_wrapper_end(
                model_output, start + start_len, final=True
            )
            if wrapper_end == -1:
                break
            if start > last_end:
                functions_calls.append(model_output[last_end:start])
            block_end = wrapper_end + end_len
            functions_calls.append(model_output[start:block_end])
            last_end = block_end
        if last_end < len(model_output):
            functions_calls.append(model_output[last_end:])
        return functions_calls

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        wrapper: Optional[int] = None
        position = 0
        start_len = len(self._WRAPPER_START)
        end_len = len(self._WRAPPER_END)
        while (start := text.find(self._WRAPPER_START, position)) != -1:
            body = start + start_len
            wrapper_end = self._find_wrapper_end(text, body)
            if wrapper_end == -1:
                wrapper = body
                break
            position = wrapper_end + end_len
        if wrapper is None:
            return None

        preceding = 0
        call_pos = wrapper
        call_end_len = len(self.tool_call_end_token)
        while (header := self._CALL_HEADER.search(text, call_pos)) is not None:
            call_close = self._find_call_end(text, header.end())
            if call_close != -1:
                call_end = call_close + call_end_len
                preceding += sum(
                    name is not None
                    for _, name, _ in self._parse_streaming_block(
                        text[header.start() : call_end]
                    )
                )
                call_pos = call_end
                continue
            json_pos = header.end()
            while json_pos < len(text) and text[json_pos].isspace():
                json_pos += 1
            if json_pos < len(text) and text[json_pos] == "{":
                return ArgumentStart(
                    header[1],
                    json_pos,
                    call_position=json_pos,
                    preceding_calls=preceding,
                    close_frame=self._close_wrapper,
                    json_suffix="```" + self.tool_call_end_token,
                )
            return None
        return None

    def _close_wrapper(self, text: str, start: int) -> int:
        return self._find_wrapper_end(text, start, inside_json=True)

    def flush_streaming_content(self, text: str) -> Optional[str]:
        events = stream_delimited_calls(
            self,
            text,
            "",
            self._WRAPPER_START,
            self._WRAPPER_END,
            finished=True,
            find_close=self._find_wrapper_end,
        )
        return events[0][0] if events else None

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> List[Tuple]:
        return stream_delimited_calls(
            self,
            current_text,
            delta_text,
            self._WRAPPER_START,
            self._WRAPPER_END,
            parse_block=self._parse_streaming_block,
            find_close=self._find_wrapper_end,
        )

    def _parse_streaming_block(self, block: str) -> List[Tuple]:
        events: List[Tuple] = []
        for name, raw, _, _, valid_fence in self._iter_calls(block, final=True):
            if not valid_fence:
                events.append((raw, None, None))
                continue
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                events.append((raw, None, None))
                continue
            if isinstance(arguments, dict):
                events.append((None, name, arguments))
            else:
                events.append((raw, None, None))
        return events or [(block, None, None)]
