import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolParser,
    find_block_start,
    flush_with_finish_reason,
)
from .argument_stream import ArgumentStart, dsml_argument_start
from .invoke_scan import (
    detect_dsml,
    invoke_close_tag,
    invoke_end,
    iter_invokes,
    iter_parameters,
)

logger = logging.getLogger(__name__)

ToolCall = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]


@register_tool_parser("deepseek-v3.2")
class DeepseekV3_2ToolParser(ToolParser):
    """
    Tool parser implementation for DeepSeek V3.2 model.

    Handles two formats used by DeepSeek V3.2 for tool calls:

    DSML format:
    <｜DSML｜function_calls>
    <｜DSML｜invoke name="get_weather">
    <｜DSML｜parameter name="location" string="true">杭州</｜DSML｜parameter>
    <｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>

    Plain format:
    <function_calls>
    <invoke name="get_weather">
    <parameter name="location" string="true">杭州</parameter>
    <parameter name="date" string="true">2024-01-16</parameter>
    </invoke>
    </function_calls>
    """

    # Prefix used in DSML-flavoured tags
    _DSML = "<｜DSML｜"

    def __init__(self):
        super().__init__()

        self.tool_call_start_tokens: List[str] = [
            f"{self._DSML}function_calls>",
            "<function_calls>",
        ]

        # One instance serves every request to the model, so nothing on it
        # may change per request. Compile the patterns of both formats once,
        # keyed by whether the text uses DSML tags.
        self._regexes = {dsml: self._build_regexes(dsml) for dsml in (True, False)}

    def _build_regexes(self, dsml: bool) -> Tuple[re.Pattern, re.Pattern, re.Pattern]:
        """Compile the tool call, invoke and parameter patterns of a format."""
        # For DSML mode, open_tag = "<｜DSML｜", close_body = "｜DSML｜"
        # For plain mode,  open_tag = "<",        close_body = ""
        if dsml:
            open_tag = re.escape(self._DSML)  # <｜DSML｜
            close_body = open_tag[1:]  # ｜DSML｜
        else:
            open_tag = "<"
            close_body = ""

        tool_call_regex = re.compile(
            rf"{open_tag}function_calls>(.*?)</{close_body}function_calls>", re.DOTALL
        )
        invoke_regex = re.compile(
            rf"{open_tag}invoke\s+name=\"([^\"]+)\"\s*>(.*?)</{close_body}invoke>",
            re.DOTALL,
        )
        parameter_regex = re.compile(
            rf'{open_tag}parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>'
            rf"(.*?)</{close_body}parameter>",
            re.DOTALL,
        )
        return tool_call_regex, invoke_regex, parameter_regex

    def _parse_invoke_params(self, invoke_str: str, dsml: bool) -> dict:
        """
        Parse parameter name-value pairs from the body of an invoke. The body
        is complete, so a JSON string still open at its end was cut short.
        """
        param_dict = {}
        for param_name, is_json, param_val in iter_parameters(invoke_str, dsml, True):
            try:
                param_dict[param_name] = json.loads(param_val) if is_json else param_val
            except json.JSONDecodeError:
                param_dict[param_name] = param_val
        return param_dict

    def _detect_format(self, text: str) -> bool:
        """
        Return True when the tool calls block is written with DSML-prefixed
        tags, False for plain ones. The format of the first block decides: the
        other format's tags may be written in the text or in an argument.
        """
        return detect_dsml(text, f"{self._DSML}function_calls>", "<function_calls>")

    def _wrapper_tags(self, dsml: bool) -> Tuple[str, str]:
        """Return the tags that open and close the tool calls block."""
        if dsml:
            return f"{self._DSML}function_calls>", f"</{self._DSML[1:]}function_calls>"
        return "<function_calls>", "</function_calls>"

    def _call_start(self, dsml: bool) -> str:
        return f"{self._DSML}invoke" if dsml else "<invoke"

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        """
        Extract tool calls from complete model output.

        Args:
            model_output: The complete output string from the model.

        Returns:
            A list of tuples where each tuple contains:
            - content: Raw content if parsing failed, None if successful
            - function_name: Name of the function to call
            - parameters: Function parameters as dict
        """
        # Detect which format is present
        has_any = any(tok in model_output for tok in self.tool_call_start_tokens)
        if not has_any:
            return [(model_output, None, None)]

        dsml = self._detect_format(model_output)
        wrapper_start, wrapper_end = self._wrapper_tags(dsml)

        results: List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]] = (
            []
        )

        content_start = 0
        position = 0
        while (
            block := find_block_start(
                model_output, wrapper_start, position, self._call_start(dsml)
            )
        ) != -1:
            body = block + len(wrapper_start)
            close = self.block_end(
                model_output,
                body,
                wrapper_end,
                self._call_start(dsml),
                lambda text, index: invoke_end(text, index, dsml, True),
            )
            if close == -1:
                break
            position = close + len(wrapper_end)
            invokes = list(iter_invokes(model_output, dsml, body, close, True))
            if not invokes:
                continue
            content = model_output[content_start:block]
            if content:
                results.append((content, None, None))
            for invoke_name, invoke_content, _ in invokes:
                param_dict = self._parse_invoke_params(invoke_content, dsml)
                results.append((None, invoke_name, param_dict))
            content_start = position

        if not results:
            return [(model_output, None, None)]

        content = model_output[content_start:]
        if content:
            results.append((content, None, None))
        return results

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        dsml = self._detect_format(text)
        return dsml_argument_start(
            text,
            "function_calls",
            self._DSML[1:] if dsml else "",
            lambda body: self._parse_invoke_params(body, dsml),
        )

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> Optional[Union[ToolCall, List[ToolCall]]]:
        """
        Extract tool calls from streaming output.

        Buffers tokens until a complete invoke block is available, then
        parses and returns it in one shot. The parser is shared by
        concurrent requests, so the instance keeps no state of a request: the
        progress of each stream is saved under its accumulated text and found
        again by the text before the next delta, which must be a prefix of the
        new text, so another stream's progress is never used.

        Args:
            previous_text: Previous text chunks from the stream.
            current_text: Current accumulated text.
            delta_text: New text delta in this chunk.

        Returns:
            None if waiting for more data, a tuple of (content, function_name,
            parameters), or a list of them when one delta completes several
            invokes.
        """
        try:
            if not any(tok in current_text for tok in self.tool_call_start_tokens):
                # Still in plain-text region. Hold back a trailing partial
                # start token and release it once it turns out to be text.
                content = self._plain_text_delta(
                    current_text, delta_text, self.tool_call_start_tokens
                )
                return (content, None, None) if content else None

            # Inside tool-call region: return the invokes whose closing tag
            # arrived in this delta
            dsml = self._detect_format(current_text)
            previous_length = len(current_text) - len(delta_text)
            # The end of an invoke is read once per delta, for the block scan
            # and for the count of complete invokes
            ends: Dict[int, int] = {}

            def end_of(text: str, index: int) -> int:
                if text is not current_text:
                    return invoke_end(text, index, dsml)
                if index not in ends:
                    ends[index] = invoke_end(text, index, dsml)
                return ends[index]

            # Text outside the tool call blocks is content, even when it
            # shares a chunk with a marker.
            wrapper_start, wrapper_end = self._wrapper_tags(dsml)
            content = self._text_outside_blocks(
                current_text,
                delta_text,
                wrapper_start,
                wrapper_end,
                self.tool_call_start_tokens,
                call_start=self._call_start(dsml),
                call_end=end_of,
                call_close=invoke_close_tag(dsml),
                block_follows=self._call_start(dsml),
            )
            results: List[ToolCall] = [(content, None, None)] if content else []
            # New invokes are counted, not located: an invoke that a cut short
            # JSON string left open ends before this delta, but is only known
            # to be complete now.
            for invoke_name, invoke_body, _ in self._new_in_delta(
                ("invokes", dsml),
                current_text,
                previous_length,
                lambda text, start: iter_invokes(text, dsml, start, end_of=end_of),
                invoke_close_tag(dsml),
            ):
                param_dict = self._parse_invoke_params(invoke_body, dsml)
                results.append((None, invoke_name, param_dict))

            if not results:
                # Buffering — no invoke completed in this delta
                return None
            return results[0] if len(results) == 1 else results

        except Exception as e:
            logger.error("Error in DeepSeek V3.2 streaming tool call extraction: %s", e)
            raise

    @flush_with_finish_reason
    def flush_streaming_tool_calls(
        self, current_text: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        """
        Return what the finished stream adds once the text is known to be
        complete: a JSON string still open at the end was cut short, so the
        invokes it hid are complete, and so is the block that holds them.
        """
        if not any(tok in current_text for tok in self.tool_call_start_tokens):
            self._finish_stream(current_text)
            # No block: only a piece held back as a possible marker is left
            held = self._partial_marker_length(
                current_text, self.tool_call_start_tokens
            )
            return [(current_text[-held:], None, None)] if held else []
        dsml = self._detect_format(current_text)
        wrapper_start, wrapper_end = self._wrapper_tags(dsml)
        results: List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]] = (
            []
        )
        emitted = len(list(iter_invokes(current_text, dsml)))
        for invoke_name, invoke_body, _ in list(
            iter_invokes(current_text, dsml, final=True)
        )[emitted:]:
            param_dict = self._parse_invoke_params(invoke_body, dsml)
            results.append((None, invoke_name, param_dict))
        # Text the stream held back or that a block cut short hid: the part
        # outside the blocks that was not released yet
        content = self._text_outside_blocks(
            current_text,
            "",
            wrapper_start,
            wrapper_end,
            self.tool_call_start_tokens,
            call_start=self._call_start(dsml),
            call_end=lambda text, index: invoke_end(text, index, dsml, True),
            call_close=invoke_close_tag(dsml),
            final=True,
            block_follows=self._call_start(dsml),
        )
        if content:
            results.append((content, None, None))
        self._finish_stream(current_text)
        return results
