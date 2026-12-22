import json
import logging
import math
import re
from typing import Any, Dict, Hashable, List, Optional, Tuple, Union

from . import register_tool_parser
from .abstract_tool_parser import (
    ToolParser,
    find_block_start,
    flush_with_finish_reason,
    request_tool_state_var,
    request_tools_var,
)
from .argument_stream import ArgumentStart, dsml_argument_start
from .invoke_scan import (
    BARE_HEAD,
    BARE_WRAPPER_OPEN,
    InvokeHeadProbe,
    _partial_wrapped_invoke,
    detect_dsml,
    invoke_close_tag,
    invoke_end,
    iter_invokes,
    iter_parameters,
    scan_bare_invoke,
    scan_wrapped_invoke_head,
    wrapped_opener_inside_parameter,
)

logger = logging.getLogger(__name__)

ToolCall = Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]


@register_tool_parser("deepseek-v4")
class DeepseekV4ToolParser(ToolParser):
    """
    Tool parser implementation for DeepSeek V4 model.

    Wrapped calls use the exact dialect of their wrapper. Outside wrappers,
    complete bare invokes for declared tools can be recovered at a line
    boundary outside code fences. Bare recovery accepts mixed tags and
    missing string attributes, and requires the declared mandatory fields.

    Handles two formats used by DeepSeek V4 for tool calls:

    DSML format:
    <｜DSML｜tool_calls>
    <｜DSML｜invoke name="get_weather">
    <｜DSML｜parameter name="location" string="true">杭州</｜DSML｜parameter>
    <｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜tool_calls>

    Plain format:
    <tool_calls>
    <invoke name="get_weather">
    <parameter name="location" string="true">杭州</parameter>
    <parameter name="date" string="true">2024-01-16</parameter>
    </invoke>
    </tool_calls>
    """

    # Prefix used in DSML-flavoured tags
    _DSML = "<｜DSML｜"

    def __init__(self):
        super().__init__()

        self.tool_call_start_tokens: List[str] = [
            f"{self._DSML}tool_calls>",
            "<tool_calls>",
        ]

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
        return detect_dsml(text, f"{self._DSML}tool_calls>", "<tool_calls>")

    def _wrapper_tags(self, dsml: bool) -> Tuple[str, str]:
        """Return the tags that open and close the tool calls block."""
        if dsml:
            return f"{self._DSML}tool_calls>", f"</{self._DSML[1:]}tool_calls>"
        return "<tool_calls>", "</tool_calls>"

    def _call_start(self, dsml: bool) -> str:
        return f"{self._DSML}invoke" if dsml else "<invoke"

    _BARE_CONTENT_PROGRESS = "v4-bare-content"
    _WRAPPER_VIEW_PROGRESS = "v4-wrapper-view"
    _bare_markers = ("<invoke", "<｜DSML｜invoke")
    _bare_start = re.compile(r"<(?:｜DSML｜)?(?:invoke(?=\s|$)|tool_calls>)")
    _thematic_pattern = r"(?P<rule> {0,3}(?P<mark>[-*_])(?:[ \t]*(?P=mark))*[ \t]*)"
    _thematic_rule = re.compile(_thematic_pattern)
    _list_marker = re.compile(r"(?:[-+*]|[0-9]{1,9}[.)])(?=[ \t\r]|$)")
    _tail = re.compile(r"(?:\s*</(?:｜DSML｜)?(?:parameter|invoke|tool_calls)>)+")
    _tail_markers = tuple(
        f"</{prefix}{name}>"
        for prefix in ("", "｜DSML｜")
        for name in ("parameter", "invoke", "tool_calls")
    )

    @staticmethod
    def _schema_includes_string(schema):
        if not isinstance(schema, dict):
            return False
        kind = schema.get("type")
        enum = schema.get("enum")
        return (
            (kind is None and isinstance(schema.get("const"), str))
            or (
                kind is None
                and isinstance(enum, list)
                and bool(enum)
                and all(isinstance(value, str) for value in enum)
            )
            or kind == "string"
            or (isinstance(kind, list) and "string" in kind)
            or any(
                DeepseekV4ToolParser._schema_includes_string(option)
                for key in ("anyOf", "oneOf", "allOf")
                for option in (schema.get(key) or ())
            )
        )

    @staticmethod
    def _tool_schema(name):
        for tool in request_tools_var.get() or ():
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if isinstance(function, dict) and function.get("name") == name:
                schema = function.get("parameters")
                return schema if isinstance(schema, dict) else {}
        return None

    def _schema_parameter_is_string(self, schema, parameter_name):
        properties = schema.get("properties")
        return isinstance(properties, dict) and self._schema_includes_string(
            properties.get(parameter_name)
        )

    @staticmethod
    def _finite_number(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Non-finite JSON number")
        return number

    def _bare_arguments(self, schema, parameters):
        if schema is None:
            return None
        arguments = {}
        properties = schema.get("properties")
        for key, kind, value in parameters:
            if key in arguments or (
                schema.get("additionalProperties") is False
                and (not isinstance(properties, dict) or key not in properties)
            ):
                return None
            if kind != "true" and not (
                kind is None and self._schema_parameter_is_string(schema, key)
            ):
                try:
                    value = json.loads(
                        value,
                        parse_constant=self._finite_number,
                        parse_float=self._finite_number,
                    )
                except (ValueError, RecursionError):
                    pass
            arguments[key] = value
        if not self._has_required_arguments(schema, arguments):
            return None
        return arguments

    @staticmethod
    def _has_required_arguments(schema, arguments):
        if not isinstance(schema, dict):
            return True
        required = schema.get("required", ())
        if isinstance(required, list) and any(
            not isinstance(key, str) or key not in arguments for key in required
        ):
            return False
        composed = schema.get("allOf")
        return not isinstance(composed, list) or all(
            DeepseekV4ToolParser._has_required_arguments(branch, arguments)
            for branch in composed
        )

    def _bare_content(self, state, delta, final=False, at_wrapper_boundary=False):
        if not request_tools_var.get():
            return [(delta, None, None)] if delta else []
        text = state.pop("pending", "") + delta
        released = state.pop("bare_released", 0)
        checkpoint = state.pop("bare_checkpoint", None)
        saved_schema = state.pop("bare_schema", None)
        events = []
        pos = 0

        def list_base(indent):
            levels = state.get("list_indents", ())
            while levels and indent < levels[-1]:
                levels = levels[:-1]
            pending_indent = state.pop("pending_list_indent", None)
            if pending_indent is not None and indent >= pending_indent:
                levels += (pending_indent,)
            state["list_indents"] = levels
            fence = state.get("fence")
            if fence is not None and indent < fence[2]:
                state.pop("fence")
            return levels[-1] if levels else 0

        def scan_inline_code(fragment):
            run = state.get("backtick_run", 0)
            delimiter = state.get("inline_code", 0)
            escaped = state.get("inline_escape", False)
            if (
                not run
                and not escaped
                and chr(96) not in fragment
                and chr(92) not in fragment
            ):
                return
            for char in fragment:
                if char == chr(96) and (run or delimiter or not escaped):
                    run += 1
                    escaped = False
                    continue
                if run:
                    if not delimiter:
                        delimiter = run
                    elif run == delimiter:
                        delimiter = 0
                    run = 0
                escaped = not delimiter and char == chr(92) and not escaped
            state.update(backtick_run=run, inline_code=delimiter, inline_escape=escaped)

        def scan_thematic_line(line):
            prefix = state.get("thematic_prefix", "")
            if prefix is None:
                return
            candidate = prefix + line.rstrip("\r")
            rule = self._thematic_rule.fullmatch(candidate)
            if rule:
                if "thematic_lists" not in state:
                    state["thematic_lists"] = state.get("list_indents", ())
                mark = rule["mark"]
                state["thematic_prefix"] = mark * min(3, candidate.count(mark))
            elif len(candidate) <= 3 and not candidate.strip(" "):
                state["thematic_prefix"] = candidate
            else:
                state["thematic_prefix"] = None

        def scan_prose_context(value):
            prefix = state.pop("comment_tail", "")
            text = prefix + value
            inside = state.get("html_comment", False)
            position = 0
            fragments = []
            while True:
                marker = "-->" if inside else "<!--"
                found = text.find(marker, position)
                if found == -1:
                    rest = text[position:]
                    tail = self._partial_marker_length(rest, (marker,))
                    if not inside:
                        scan_inline_code(rest[:-tail] if tail else rest)
                        if tail and state.get("backtick_run"):
                            scan_inline_code("<")
                        if tail and state.get("inline_code"):
                            tail = 0
                    if tail:
                        state["comment_tail"] = rest[-tail:]
                    state["html_comment"] = inside
                    fragments.append(" " * len(rest) if inside else rest)
                    return "".join(fragments)[len(prefix) :]
                end = found + len(marker)
                if inside:
                    fragments.append(" " * (end - position))
                    inside = False
                else:
                    preceding = text[position:found]
                    scan_inline_code(preceding)
                    escaped = state.get("inline_escape", False)
                    scan_inline_code("<")
                    fragments.append(preceding)
                    if state.get("inline_code") or escaped:
                        fragments.append(marker)
                    else:
                        fragments.append(" " * len(marker))
                        inside = True
                position = end

        def prose(value):
            if not value:
                return
            for index, line in enumerate(value.split("\n")):
                if index:
                    state.pop("comment_tail", None)
                    thematic = state.pop("thematic_prefix", None)
                    previous_lists = state.pop("thematic_lists", ())
                    thematic_line = (
                        thematic is not None
                        and len(thematic) == 3
                        and thematic[0] in "-*_"
                    )
                    heading_prefix = state.pop("heading_prefix", None)
                    heading_line = state.pop("heading_line", False)
                    if (
                        heading_line
                        or thematic_line
                        or (
                            heading_prefix
                            and re.fullmatch(r" {0,3}#{1,6}\r?", heading_prefix)
                        )
                        or state.get("line", "") == ""
                    ):
                        state.update(backtick_run=0, inline_code=0, inline_escape=False)
                    else:
                        scan_inline_code("\n")
                    candidate = state.pop("fence_candidate", None)
                    if candidate is not None:
                        marker, count, whitespace, valid_info, base = candidate
                        fence = state.get("fence")
                        if fence is None and count >= 3 and valid_info:
                            state["fence"] = (marker, count, base)
                            state.pop("html_comment", None)
                            state.update(
                                backtick_run=0, inline_code=0, inline_escape=False
                            )
                        elif (
                            fence is not None
                            and marker == fence[0]
                            and count >= fence[1]
                            and whitespace is not False
                        ):
                            state.pop("fence")
                    # A marker-only item ends if another blank line follows.
                    state.pop("pending_list_indent", None)
                    pending_marker = state.pop("list_prefix", "").rstrip(" \t\r")
                    if thematic_line:
                        state["list_indents"] = previous_lists
                    elif self._list_marker.fullmatch(pending_marker):
                        # Confirm this indentation only on the immediately
                        # following content line.
                        state["pending_list_indent"] = (
                            state.get("indent", 0) + len(pending_marker) + 1
                        )
                    state["line"] = ""
                    state["indent"] = 0
                    state.pop("indented_prose", None)

                # Resolve a possible list marker before interpreting its
                # body as inline code or an HTML comment.
                trimmed_start = line.lstrip(" \t\r")
                if (
                    trimmed_start
                    and state.get("line", "") == ""
                    and not state.get("html_comment")
                ):
                    indent = state.get("indent", 0)
                    leading = line[: len(line) - len(trimmed_start)]
                    column = indent % 4
                    indent += len((" " * column + leading).expandtabs(4)) - column
                    levels = (
                        *state.get("list_indents", ()),
                        state.get("pending_list_indent") or 0,
                    )
                    base = max(
                        (level for level in levels if level <= indent), default=0
                    )
                    if indent - base >= 4:
                        state["indented_prose"] = True
                        state.pop("comment_tail", None)

                list_prefix_pending = (
                    not state.get("html_comment")
                    and not state.get("fence")
                    and (
                        bool(state.get("list_prefix"))
                        or (
                            state.get("line", "") == ""
                            and bool(trimmed_start)
                            and trimmed_start[0] in "-+*0123456789"
                        )
                    )
                )
                if not state.get("fence"):
                    heading_prefix = state.get("heading_prefix", "")
                    if heading_prefix is not None and not state.get("html_comment"):
                        # The longest valid heading prefix is three spaces,
                        # six hashes and a separator. No heading text is held.
                        prefix = (heading_prefix + line[:10])[:10]
                        if re.match(r" {0,3}#{1,6}[ \t]", prefix):
                            state["heading_line"] = True
                            state.update(
                                backtick_run=0, inline_code=0, inline_escape=False
                            )
                            state["heading_prefix"] = None
                        elif re.fullmatch(r" {0,3}(?:#{1,6}\r?)?", prefix):
                            state["heading_prefix"] = prefix
                        else:
                            state["heading_prefix"] = None
                    if (
                        not state.get("heading_line")
                        and not list_prefix_pending
                        and not state.get("indented_prose")
                    ):
                        if (
                            "<" in line
                            or state.get("html_comment")
                            or state.get("comment_tail")
                        ):
                            line = scan_prose_context(line)
                        else:
                            scan_inline_code(line)
                    scan_thematic_line(line)
                candidate = state.get("fence_candidate")
                if candidate is None:
                    pending_list = state.pop("list_prefix", "")
                    if pending_list:
                        line = pending_list + line
                    elif state.get("line", "") is None:
                        continue
                    indent = state.get("indent", 0)
                    trimmed = line.lstrip(" \t\r")
                    leading = line[: len(line) - len(trimmed)]
                    column = indent % 4
                    indent += len((" " * column + leading).expandtabs(4)) - column
                    state["indent"] = indent
                    if not trimmed:
                        continue
                    line = trimmed
                    base = list_base(indent)
                    state["line"] = None
                    if indent - base > 3:
                        continue
                    new_list_paragraph = False
                    ordered_lists = state.get("ordered_lists", ())
                    found_list_marker = False
                    while (
                        state.get("fence") is None
                        and indent - base <= 3
                        and line
                        and line[0] in "-+*0123456789"
                    ):
                        marker = self._list_marker.match(line)
                        if marker is None:
                            if len(line) <= 9 and line.isascii() and line.isdigit():
                                state["list_prefix"] = line
                                line = ""
                            break
                        rest = line[marker.end() :]
                        content = rest.lstrip(" \t\r")
                        gap = rest[: len(rest) - len(content)]
                        if not content:
                            state["list_prefix"] = marker[0] + gap[:5]
                            line = ""
                            break
                        column = indent % 4
                        width = (
                            len((" " * column + marker[0] + gap).expandtabs(4)) - column
                        )
                        padding = width - len(marker[0])
                        base = (
                            indent + len(marker[0]) + (padding if padding <= 4 else 1)
                        )
                        item_marker = marker[0]
                        ordered = item_marker[-1] in ".)"
                        continues_ordered = any(
                            column == indent and delimiter == item_marker[-1]
                            for column, delimiter, _ in ordered_lists
                        )
                        interrupts = (
                            item_marker in ("-", "+", "*", "1.", "1)")
                            or continues_ordered
                        )
                        new_list_paragraph = new_list_paragraph or interrupts
                        found_list_marker = True
                        ordered_lists = tuple(
                            entry for entry in ordered_lists if entry[0] < indent
                        )
                        if ordered and (interrupts or not state.get("inline_code")):
                            ordered_lists += ((indent, item_marker[-1], base),)
                        state["list_indents"] += (base,)
                        indent += width
                        state["indent"] = indent
                        line = content
                    if not found_list_marker and line:
                        ordered_lists = tuple(
                            entry for entry in ordered_lists if indent >= entry[2]
                        )
                    state["ordered_lists"] = ordered_lists
                    if new_list_paragraph:
                        state.update(backtick_run=0, inline_code=0, inline_escape=False)
                    if list_prefix_pending and line and indent - base <= 3:
                        if "<" in line or state.get("comment_tail"):
                            line = scan_prose_context(line)
                        else:
                            scan_inline_code(line)
                    if not line or indent - base > 3 or line[0] not in ("`", "~"):
                        continue
                    candidate = (line[0], 0, None, True, base)

                marker, count, whitespace, valid_info, base = candidate
                if whitespace is None:
                    rest = line.lstrip(marker)
                    count += len(line) - len(rest)
                    line = rest
                if line:
                    whitespace = whitespace is not False and not line.strip(" \t\r")
                    valid_info = valid_info and (marker != "`" or "`" not in line)
                state["fence_candidate"] = (marker, count, whitespace, valid_info, base)
            events.append((value, None, None))

        while pos < len(text):
            wrapper_end = state.get("literal_wrapper_end")
            if wrapper_end:
                close = text.find(wrapper_end, pos)
                if close == -1:
                    held = (
                        0
                        if final
                        else self._partial_marker_length(text[pos:], [wrapper_end])
                    )
                    end = len(text) - held
                    prose(text[pos:end])
                    pos = end
                    break
                end = close + len(wrapper_end)
                prose(text[pos:end])
                pos = end
                state.pop("literal_wrapper_end")
                continue
            if state.get("after_call"):
                tail = self._tail.match(text, pos)
                if tail:
                    pos = tail.end()
                rest = text[pos:].lstrip()
                if not final and (
                    not rest
                    or any(marker.startswith(rest) for marker in self._tail_markers)
                ):
                    break
                state["after_call"] = False
            start = self._bare_start.search(text, pos)
            if start is None:
                held = (
                    0
                    if final
                    else self._partial_marker_length(
                        text[pos:], (*self._bare_markers, *self.tool_call_start_tokens)
                    )
                )
                end = len(text) - held
                prose(text[pos:end])
                pos = end
                break
            prose(text[pos : start.start()])
            pos = start.start()
            indent = state.get("indent", 0)
            indented_code = (
                state.get("line", "") == "" and indent - list_base(indent) >= 4
            )
            if state.get("html_comment"):
                prose(start[0])
                pos = start.end()
                continue
            inline_code = state.get("inline_code", 0)
            if (
                inline_code
                and not state.get("fence")
                and not indented_code
                and state.get("line", "") == ""
            ):
                # An unmatched delimiter is ordinary prose. Wait until a
                # complete matching run is visible before suppressing a call.
                scanned = state.pop("inline_probe", 0)
                probe = pos + max(0, scanned - inline_code - 1)
                # A fence starts a new block. A still-growing fence line
                # may gain an invalid info string, so wait for its newline.
                # A bullet or an ordered item starting at 1 can interrupt
                # a paragraph. Further list markers may nest the fence.
                fence_prefix = (
                    r"\n {0,3}(?:(?:[-+*]|1[.)])[ \t]{1,4}"
                    r"(?:(?:[-+*]|[0-9]{1,9}[.)])[ \t]{1,4})*)?"
                )
                fence_pattern = (
                    fence_prefix
                    + r"(?:~{3,}[^\r\n]*|`{3,}[^`\r\n]*)(?P<fence_end>\r?\n|\r?\Z)|"
                )
                if not final:
                    fence_pattern += (
                        fence_prefix
                        + r"(?P<partial_fence>~{1,2}|`{1,2}|(?:[-+*]|[0-9]{1,9}[.)]?)[ \t]{0,4}|)\Z|"
                    )
                ordered_items = "".join(
                    rf"|\n {{{column}}}[0-9]{{1,9}}{re.escape(delimiter)}"
                    r"[ \t]+(?=[^ \t\r\n])"
                    for column, delimiter, content_indent in state.get(
                        "ordered_lists", ()
                    )
                    if indent >= content_indent
                )
                boundary_pattern = re.compile(
                    fence_pattern
                    + rf"(?P<ticks>(?<!{chr(96)}){chr(96)}{{{inline_code}}}(?!{chr(96)}))"
                    r"|(?P<list_item>\n {0,3}(?:[-+*]|1[.)])[ \t]+(?=[^ \t\r\n])"
                    + ordered_items
                    + ")"
                    + r"|\n[ \t\r]*(?P<blank>\n|\Z)"
                    r"|\n {0,3}#{1,6}(?:(?P<heading>[ \t]|\r?\n)|(?P<partial_heading>\r?\Z))"
                    rf"|\n{self._thematic_pattern}(?=\r?\n|\r?\Z)"
                )
                matching = boundary_pattern.search(text, probe)
                while (
                    matching
                    and matching["rule"]
                    and matching["rule"].count(matching["mark"]) < 3
                    and text.startswith(("\n", "\r\n"), matching.end())
                ):
                    matching = boundary_pattern.search(text, matching.end())
                if (
                    matching
                    and matching["ticks"]
                    and (final or matching.end() < len(text))
                ):
                    prose(start[0])
                    pos = start.end()
                    continue
                paragraph_ended = matching is not None and (
                    matching["blank"] == "\n"
                    or matching["heading"] is not None
                    or matching["list_item"] is not None
                    or (
                        matching["fence_end"] is not None
                        and (final or matching["fence_end"].endswith("\n"))
                    )
                    or (
                        matching["rule"] is not None
                        and matching["rule"].count(matching["mark"]) >= 3
                        and (final or text.startswith(("\n", "\r\n"), matching.end()))
                    )
                )
                if not final and not paragraph_ended:
                    # Keep the first newline of a partial paragraph boundary.
                    state["inline_probe"] = (
                        matching.start() - pos
                        if matching
                        and (
                            matching["blank"] == ""
                            or matching["partial_heading"] is not None
                            or matching["rule"] is not None
                            or matching["fence_end"] is not None
                            or matching.groupdict().get("partial_fence") is not None
                        )
                        else len(text) - pos
                    )
                    break
                state["inline_code"] = 0
            if start[0].endswith("tool_calls>") and not state.get("fence"):
                following = text[start.end() :].lstrip()
                if any(
                    following.startswith(marker)
                    and len(following) > len(marker)
                    and following[len(marker)].isspace()
                    for marker in self._bare_markers
                ):
                    state["literal_wrapper_end"] = "</" + start[0][1:]
                elif not final and any(
                    marker.startswith(following) for marker in self._bare_markers
                ):
                    break
                prose(start[0])
                pos = start.end()
                continue
            if state.get("fence") or indented_code or state.get("line", "") != "":
                prose(text[pos : start.end()])
                pos = start.end()
                continue
            head = BARE_HEAD.match(text, pos)
            if head is None:
                name_quote = text.find('"', start.end())
                name_tail = (
                    text[name_quote + 1 : name_quote + 258] if name_quote != -1 else ""
                )
                if (
                    not final
                    and len(text) - pos <= 256
                    and not re.search(r"[\r\n<>]", name_tail.split('"', 1)[0])
                    and _partial_wrapped_invoke(
                        text, pos, self._call_start(start[0].startswith(self._DSML))
                    )
                ):
                    break
                prose(text[pos : start.end()])
                pos = start.end()
                continue
            schema = (
                saved_schema if checkpoint is not None else self._tool_schema(head[1])
            )
            end, parameters, resume = scan_bare_invoke(
                text,
                head,
                checkpoint,
                final,
                at_wrapper_boundary,
                is_string_parameter=lambda key: self._schema_parameter_is_string(
                    schema or {}, key
                ),
            )
            checkpoint = None
            if resume is not None:
                # The next delta starts with the held candidate, so keep
                # its offsets relative to the start of that candidate.
                position, saved, search_from, json_state, wrapper_probe = resume
                state["bare_schema"] = schema
                state["bare_checkpoint"] = (
                    position - pos,
                    saved,
                    search_from - pos if search_from else 0,
                    json_state,
                    wrapper_probe,
                )
                if schema is None and search_from and json_state is None:
                    # The tool cannot dispatch. Release bytes the scanner has
                    # passed, while keeping its frame opaque to nested invokes.
                    safe = search_from - pos
                    if safe > released:
                        events.append((text[pos + released : pos + safe], None, None))
                        released = safe
                if released:
                    state["bare_released"] = released
                break
            if parameters is None:
                if released:
                    if pos + released < end:
                        events.append((text[pos + released : end], None, None))
                    state.update(line=None, heading_prefix=None, thematic_prefix=None)
                    released = 0
                else:
                    prose(text[pos:end])
                pos = end
                continue
            args = self._bare_arguments(schema, parameters)
            if args is None:
                # The frame is complete even though it cannot dispatch.
                # Preserve its bytes without interpreting its arguments as prose.
                if pos + released < end:
                    events.append((text[pos + released : end], None, None))
                released = 0
                state.update(line=None, heading_prefix=None, thematic_prefix=None)
            else:
                events.append((None, head[1], args))
                state["after_call"] = True
            pos = end
        if pos < len(text):
            state["pending"] = text[pos:]
        return events

    def _wrapper_inside_bare_value(
        self, text: str, view: str, offset: int, boundary: Dict[str, Any]
    ) -> Union[bool, InvokeHeadProbe]:
        """Classify a wrapper opener, or defer it until its invoke head arrives."""
        boundary.pop("bare_value", None)
        cursor = boundary.get("offset", 0)
        if cursor == 0 and not any(
            0 <= text.find(marker, 0, offset) for marker in self._bare_markers
        ):
            return False
        state = dict(boundary.get("prose", {}))
        checked = boundary.get("checked_wrapper_offset", 0)
        for match in BARE_WRAPPER_OPEN.finditer(view, max(cursor, checked), offset):
            dsml = match[0].startswith(self._DSML)
            call_start = self._call_start(dsml)
            following = match.end()
            while following < offset and view[following].isspace():
                following += 1
            if not view.startswith(call_start, following):
                # A later opener is already visible, so this tag cannot
                # still acquire a valid invoke prefix in a subsequent delta.
                boundary["checked_wrapper_offset"] = match.end()
                continue
            closer = self._wrapper_tags(dsml)[1]
            close = self.block_end(
                view,
                match.end(),
                closer,
                call_start,
                lambda value, index: invoke_end(value, index, dsml),
            )
            if close == -1 or close + len(closer) > offset:
                return False
            self._bare_content(state, text[cursor : match.start()], final=True)
            cursor = close + len(closer)
            boundary.update(offset=cursor, prose=dict(state))
        self._bare_content(state, text[cursor:offset], at_wrapper_boundary=True)
        checkpoint = state.get("bare_checkpoint")
        if not checkpoint or not checkpoint[2]:
            if not state.get("pending"):
                boundary.update(offset=offset, prose=state)
            return False
        json_state = checkpoint[3]
        if json_state is not None and not json_state[1]:
            # A wrapper outside a JSON string cannot belong to that value.
            return False
        opener = BARE_WRAPPER_OPEN.match(text, offset)
        assert opener is not None
        call_start = self._call_start(opener[0].startswith(self._DSML))
        head = scan_wrapped_invoke_head(text, opener.end(), call_start)
        if json_state is None:
            boundary["bare_value"] = state
            if head is True:
                return InvokeHeadProbe(offset, "bare_value")
            return True if head is False else head._replace(stage="raw_" + head.stage)
        # A strict invoke head has unescaped quotes, which cannot belong to
        # the open JSON string. Defer the decision for a partial head.
        return not head if isinstance(head, bool) else head

    def _wrapper_view(
        self,
        text: str,
        previous_length: Optional[int] = None,
        *,
        final: bool = False,
        decision: Optional[Dict[str, Optional[int]]] = None,
    ) -> str:
        """Hide literal wrappers, keeping unresolved openers out of the parser."""
        if not request_tools_var.get():
            return text
        request = request_tool_state_var.get()
        saved = (
            request.get(self._WRAPPER_VIEW_PROGRESS) if request is not None else None
        )
        if saved is not None and saved[0] is text and (not final or saved[3] is None):
            if decision is not None:
                decision.update(pending=saved[3], deferred=saved[4])
            return saved[1]

        floor = 0
        view = text
        boundary: Dict[str, Any] = {}
        masked: List[int] = []
        deferred = None
        previous_pending = None
        head_probe = None
        progress = prefix = None
        cache_key = (
            (self._WRAPPER_VIEW_PROGRESS, repr(request_tools_var.get()))
            if request is None and previous_length is not None
            else None
        )
        if cache_key is not None and previous_length is not None:
            progress = self._stream_progress()
            prefix = progress.prefix(text, previous_length)
            cached = progress.take(cache_key, prefix)
            if cached is not None:
                offsets, saved_boundary, previous_pending, deferred, head_probe = cached
                floor = (
                    previous_pending
                    if previous_pending is not None
                    else previous_length
                )
                boundary = dict(saved_boundary)
                masked = [offset for offset in offsets if offset < floor]
                if masked:
                    parts = []
                    start = 0
                    for offset in masked:
                        parts.append(text[start:offset])
                        start = offset + 1
                    parts.append(text[start:])
                    view = " ".join(parts)
        if (
            saved is not None
            and previous_length == len(saved[0])
            and text.startswith(saved[0])
        ):
            _, previous_view, boundary, previous_pending, deferred, head_probe = saved
            floor = (
                previous_pending if previous_pending is not None else previous_length
            )
            if previous_view is not saved[0]:
                view = previous_view[:floor] + text[floor:]

        pending = None
        next_head_probe = None
        for match in BARE_WRAPPER_OPEN.finditer(text, max(0, floor - 18)):
            if match.end() <= floor:
                continue
            offset = match.start()
            if offset == previous_pending and head_probe is not None:
                if head_probe.stage in ("bare_value", "bare_value_closed"):
                    literal = head_probe
                else:
                    call_start = self._call_start(match[0].startswith(self._DSML))
                    raw = head_probe.stage.startswith("raw_")
                    probe = (
                        head_probe._replace(stage=head_probe.stage[4:])
                        if raw
                        else head_probe
                    )
                    head = scan_wrapped_invoke_head(
                        text, match.end(), call_start, probe
                    )
                    if raw and head is True:
                        literal = InvokeHeadProbe(offset, "bare_value")
                    elif raw and isinstance(head, InvokeHeadProbe):
                        literal = head._replace(stage="raw_" + head.stage)
                    else:
                        literal = not head if isinstance(head, bool) else head
            else:
                literal = self._wrapper_inside_bare_value(text, view, offset, boundary)
            if isinstance(literal, InvokeHeadProbe) and literal.stage in (
                "bare_value",
                "bare_value_closed",
            ):
                dsml = match[0].startswith(self._DSML)
                _, closer = self._wrapper_tags(dsml)
                probe = max(match.end(), literal.offset - len(closer) + 1)
                closer_at = text.find(closer, probe)
                saw_closer = literal.stage == "bare_value_closed" or closer_at != -1
                check_outer = saw_closer and (
                    text.find("</invoke>", probe) != -1
                    or text.find("</｜DSML｜invoke>", probe) != -1
                )
                finished = final or previous_length is None
                if finished or check_outer:
                    state = boundary["bare_value"]
                    candidate = state["pending"] + text[offset:]
                    bare_head = BARE_HEAD.match(candidate)
                    assert bare_head is not None
                    bare_schema = state["bare_schema"] or {}
                    _, parameters, _ = scan_bare_invoke(
                        candidate,
                        bare_head,
                        state["bare_checkpoint"],
                        final=finished,
                        is_string_parameter=lambda key: self._schema_parameter_is_string(
                            bare_schema, key
                        ),
                    )
                    if parameters is not None:
                        literal = True
                    elif finished:
                        call_start = self._call_start(dsml)

                        def close_wrapper(body: int) -> int:
                            return self.block_end(
                                text,
                                body,
                                closer,
                                call_start,
                                lambda value, index: invoke_end(
                                    value, index, dsml, True
                                ),
                            )

                        closing = close_wrapper(match.end())
                        literal = closing == -1
                        if closing != -1:
                            for following in BARE_WRAPPER_OPEN.finditer(
                                text, match.end(), closing
                            ):
                                if following[0] != match[0]:
                                    continue
                                if (
                                    scan_wrapped_invoke_head(
                                        text, following.end(), call_start
                                    )
                                    is not True
                                ):
                                    continue
                                # The later frame owns this closer. Keep the
                                # unfinished earlier frame in the original text.
                                if close_wrapper(
                                    following.end()
                                ) == closing and not wrapped_opener_inside_parameter(
                                    text,
                                    match.end(),
                                    following.start(),
                                    dsml,
                                ):
                                    literal = True
                                    break
                if isinstance(literal, InvokeHeadProbe):
                    stage = "bare_value_closed" if saw_closer else "bare_value"
                    literal = InvokeHeadProbe(len(text), stage)
            if (
                isinstance(literal, InvokeHeadProbe)
                and not final
                and previous_length is not None
            ):
                pending = offset
                next_head_probe = literal
                if deferred is None:
                    deferred = previous_length
                break
            if literal is True and "bare_value" in boundary:
                boundary.update(offset=offset, prose=boundary.pop("bare_value"))
            if literal is not False:
                view = view[:offset] + " " + view[offset + 1 :]
                if cache_key is not None:
                    masked.append(offset)

        cached_deferred = deferred if pending is not None else None
        if request is not None:
            request[self._WRAPPER_VIEW_PROGRESS] = (
                text,
                view,
                boundary,
                pending,
                cached_deferred,
                next_head_probe,
            )
        elif (
            cache_key is not None
            and progress is not None
            and prefix is not None
            and not final
        ):
            progress.save(
                cache_key,
                prefix,
                text,
                (tuple(masked), boundary, pending, cached_deferred, next_head_probe),
            )
        if decision is not None:
            decision.update(pending=pending, deferred=deferred)
        return view

    def _wrapped_invokes(
        self, text, dsml, start=0, final=False, end_of=None, checkpoint=None
    ):
        opening, closing = self._wrapper_tags(dsml)
        # A wrapper marker can occur inside an argument. Follow actual block
        # boundaries from the start before applying the committed call offset.
        known_block = checkpoint[1] if checkpoint and checkpoint[0] == start else -1
        cursor = max(0, known_block)
        while (
            block := find_block_start(
                text, opening, cursor, self._call_start(dsml), final
            )
        ) != -1:
            body = block + len(opening)
            scan_from = max(body, start)
            stop = self.block_end(
                text,
                scan_from if block == known_block else body,
                closing,
                self._call_start(dsml),
                end_of or (lambda value, index: invoke_end(value, index, dsml, final)),
            )
            if stop != -1 and scan_from >= stop:
                cursor = stop + len(closing)
                continue
            for name, value, end in iter_invokes(
                text, dsml, scan_from, final=final, end_of=end_of
            ):
                if stop != -1 and end > stop:
                    break
                if checkpoint is not None:
                    checkpoint[:] = [end, block]
                yield name, value, end
            if stop == -1:
                break
            cursor = stop + len(closing)

    def _recover_stream_content(self, text, previous_length, spans, calls, final=False):
        request = request_tool_state_var.get()
        progress = self._stream_progress()
        key: Union[str, Tuple[str, str]] = self._BARE_CONTENT_PROGRESS
        if request is not None:
            state = request.setdefault(key, {})
        else:
            # Direct callers may share a parser and the same generated prefix
            # while using different tool schemas.
            key = (key, repr(request_tools_var.get()))
            prefix = progress.prefix(text, previous_length)
            state = dict(progress.take(key, prefix) or {})
        events = []
        ordered = [(start, 0, end) for start, end in spans]
        ordered.extend((end, 1, (name, args)) for name, args, end in calls)
        for offset, kind, payload in sorted(
            ordered, key=lambda item: (item[0], -item[1])
        ):
            if kind == 0:
                if state.get("offset", offset) < offset:
                    events.extend(self._bare_content(state, "", final=True))
                events.extend(self._bare_content(state, text[offset:payload]))
                state["offset"] = payload
            else:
                events.extend(self._bare_content(state, "", final=True))
                name, args = payload
                events.append((None, name, args))
                state["offset"] = offset
        if final:
            events.extend(self._bare_content(state, "", final=True))
            if request is not None:
                request.pop(key, None)
        elif request is None:
            progress.save(key, prefix, text, state)
        return events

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
        view = self._wrapper_view(model_output, final=True)
        has_any = any(tok in view for tok in self.tool_call_start_tokens)
        if not has_any:
            results = self._bare_content({}, model_output, final=True)
            return (
                results
                if any(name for _, name, _ in results)
                else [(model_output, None, None)]
            )

        dsml = self._detect_format(view)
        wrapper_start, wrapper_end = self._wrapper_tags(dsml)

        results = []

        content_start = 0
        bare_state: Dict[str, Any] = {}
        position = 0
        while (
            block := find_block_start(
                view, wrapper_start, position, self._call_start(dsml)
            )
        ) != -1:
            body = block + len(wrapper_start)
            close = self.block_end(
                view,
                body,
                wrapper_end,
                self._call_start(dsml),
                lambda text, index: invoke_end(text, index, dsml, True),
            )
            if close == -1:
                break
            position = close + len(wrapper_end)
            invokes = list(iter_invokes(view, dsml, body, close, True))
            if not invokes:
                continue
            content = model_output[content_start:block]
            if content:
                results.extend(self._bare_content(bare_state, content, final=True))
            for invoke_name, invoke_content, _ in invokes:
                param_dict = self._parse_invoke_params(invoke_content, dsml)
                results.append((None, invoke_name, param_dict))
            content_start = position

        content = model_output[content_start:]
        if content:
            results.extend(self._bare_content(bare_state, content, final=True))
        return (
            results
            if any(name for _, name, _ in results)
            else [(model_output, None, None)]
        )

    def locate_argument_start(self, text: str) -> Optional[ArgumentStart]:
        request = request_tool_state_var.get()
        if request is not None and (
            not request.get("v4-has-wrapper")
            or request.get(self._BARE_CONTENT_PROGRESS, {}).get("pending", "").strip()
        ):
            # A wrapped reader must not take the index of a pending bare call.
            return None
        decision: Dict[str, Optional[int]] = {}
        text = self._wrapper_view(text, decision=decision)
        if decision.get("pending") is not None:
            return None
        dsml = self._detect_format(text)
        return dsml_argument_start(
            text,
            "tool_calls",
            self._DSML[1:] if dsml else "",
            lambda body: self._parse_invoke_params(body, dsml),
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: List[str],
        current_text: str,
        delta_text: str,
        *,
        _prepared_view: Optional[str] = None,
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
            request = request_tool_state_var.get()
            previous_length = len(current_text) - len(delta_text)
            view = _prepared_view
            if view is None:
                decision: Dict[str, Optional[int]] = {}
                view = self._wrapper_view(
                    current_text, previous_length, decision=decision
                )
                if decision.get("pending") is not None:
                    return None
                deferred = decision.get("deferred")
                if deferred is not None:
                    previous_length = deferred
                    delta_text = current_text[deferred:]
            probe = (
                view[max(0, previous_length - 32) :] if request is not None else view
            )
            wrapped = bool(request and request.get("v4-has-wrapper")) or any(
                token in probe for token in self.tool_call_start_tokens
            )
            if not wrapped:
                floor = (
                    previous_length
                    - self._partial_marker_length(
                        current_text[max(0, previous_length - 32) : previous_length],
                        self.tool_call_start_tokens,
                    )
                    if request is None
                    else request.get("v4-plain-offset", 0)
                )
                end = len(current_text) - self._partial_marker_length(
                    current_text[-32:], self.tool_call_start_tokens
                )
                if request is not None:
                    request["v4-plain-offset"] = end
                    self._advance_content_released(end)
                results = self._recover_stream_content(
                    current_text, previous_length, [(floor, end)], []
                )
                return results[0] if len(results) == 1 else results or None
            if request is not None:
                request["v4-has-wrapper"] = True

            # Inside tool-call region: return the invokes whose closing tag
            # arrived in this delta
            dsml = self._detect_format(view)
            # The end of an invoke is read once per delta, for the block scan
            # and for the count of complete invokes
            ends: Dict[int, int] = {}

            def end_of(text: str, index: int) -> int:
                if text is not view:
                    return invoke_end(text, index, dsml)
                if index not in ends:
                    ends[index] = invoke_end(text, index, dsml)
                return ends[index]

            # Text outside the tool call blocks is content, even when it
            # shares a chunk with a marker.
            wrapper_start, wrapper_end = self._wrapper_tags(dsml)
            spans: List[Tuple[int, int]] = []
            self._text_outside_blocks(
                view,
                delta_text,
                wrapper_start,
                wrapper_end,
                self.tool_call_start_tokens,
                call_start=self._call_start(dsml),
                call_end=end_of,
                call_close=invoke_close_tag(dsml),
                block_follows=self._call_start(dsml),
                content_spans=spans,
            )
            calls = []
            progress = self._stream_progress()
            prefix = progress.prefix(view, previous_length)
            checkpoint_key = ("v4-wrapper-checkpoint", dsml)
            checkpoint = list(progress.take(checkpoint_key, prefix) or ())
            # New invokes are counted, not located: an invoke that a cut short
            # JSON string left open ends before this delta, but is only known
            # to be complete now.
            for invoke_name, invoke_body, end in self._new_in_delta(
                ("invokes", dsml),
                view,
                previous_length,
                lambda text, start: self._wrapped_invokes(
                    text, dsml, start, end_of=end_of, checkpoint=checkpoint
                ),
                invoke_close_tag(dsml),
            ):
                param_dict = self._parse_invoke_params(invoke_body, dsml)
                calls.append((invoke_name, param_dict, end))
            if checkpoint:
                progress.save(checkpoint_key, prefix, view, tuple(checkpoint))
            results = self._recover_stream_content(
                current_text, previous_length, spans, calls
            )

            if not results:
                # Buffering — no invoke completed in this delta
                return None
            return results[0] if len(results) == 1 else results

        except Exception as e:
            logger.error("Error in DeepSeek V4 streaming tool call extraction: %s", e)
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

        def keep_other_tool_streams(kind: Hashable) -> bool:
            # This stream's entries were taken during flush. The remaining
            # schema-keyed entries for the same text belong to other streams.
            return (
                isinstance(kind, tuple)
                and len(kind) == 2
                and kind[0]
                in (self._BARE_CONTENT_PROGRESS, self._WRAPPER_VIEW_PROGRESS)
            )

        decision: Dict[str, Optional[int]] = {}
        view = self._wrapper_view(
            current_text, len(current_text), final=True, decision=decision
        )
        replayed: List[ToolCall] = []
        deferred = decision.get("deferred")
        if deferred is not None:
            result = self.extract_tool_calls_streaming(
                [], current_text, current_text[deferred:], _prepared_view=view
            )
            replayed.extend(
                result if isinstance(result, list) else [result] if result else []
            )
        if not any(tok in view for tok in self.tool_call_start_tokens):
            held = self._partial_marker_length(
                current_text[-32:], self.tool_call_start_tokens
            )
            events = self._recover_stream_content(
                current_text,
                len(current_text),
                [(len(current_text) - held, len(current_text))] if held else [],
                [],
                final=True,
            )
            self._finish_stream(current_text, keep=keep_other_tool_streams)
            if view != current_text:
                self._finish_stream(view, keep=keep_other_tool_streams)
            return replayed + events
        dsml = self._detect_format(view)
        wrapper_start, wrapper_end = self._wrapper_tags(dsml)
        emitted = len(list(self._wrapped_invokes(view, dsml)))
        calls = [
            (name, self._parse_invoke_params(body, dsml), end)
            for name, body, end in list(self._wrapped_invokes(view, dsml, final=True))[
                emitted:
            ]
        ]
        spans: List[Tuple[int, int]] = []
        self._text_outside_blocks(
            view,
            "",
            wrapper_start,
            wrapper_end,
            self.tool_call_start_tokens,
            call_start=self._call_start(dsml),
            call_end=lambda text, index: invoke_end(text, index, dsml, True),
            call_close=invoke_close_tag(dsml),
            final=True,
            block_follows=self._call_start(dsml),
            content_spans=spans,
        )
        events = self._recover_stream_content(
            current_text, len(current_text), spans, calls, final=True
        )
        self._finish_stream(current_text, keep=keep_other_tool_streams)
        if view != current_text:
            self._finish_stream(view, keep=keep_other_tool_streams)
        return replayed + events
