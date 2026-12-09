"""Find the end of a DeepSeek invoke or call by reading its arguments."""

import json
import re
from typing import Callable, Iterator, NamedTuple, Optional, Tuple, Union

from .abstract_tool_parser import ToolParser, find_block_start, find_outside_json_string

_DSML = "<｜DSML｜"


def _tags(dsml: bool) -> Tuple[re.Pattern, re.Pattern, str, str, str]:
    """
    Return the invoke open, parameter open, parameter close and invoke close
    patterns and the text that starts an invoke.
    """
    prefix = _DSML if dsml else "<"
    close = "</" + prefix[1:]
    return (
        re.compile(rf'{re.escape(prefix)}invoke\s+name="([^"]+)"\s*>'),
        re.compile(
            rf'\s*{re.escape(prefix)}parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>'
        ),
        f"{close}parameter>",
        f"{close}invoke>",
        f"{prefix}invoke",
    )


_TAGS = {dsml: _tags(dsml) for dsml in (True, False)}


def detect_dsml(text: str, dsml_wrapper: str, plain_wrapper: str) -> bool:
    """
    Return True when the first tool calls block of ``text`` is written with
    DSML tags, False when it is written with plain ones.

    The tags of the other format may appear anywhere: in the prose around a
    block or in an argument of a call. A tag opens a block only when an invoke
    follows it (or may still follow, at the end of the text), so the first
    such tag decides. Once a block tag is followed by its invoke the format is
    settled; a tag that ends the text may still be overruled by the next text,
    which shows it was not a block. Without one, the
    format is DSML when its tag is in the text.

    ``dsml_wrapper`` and ``plain_wrapper`` are the tags that open the tool
    calls block of each format.
    """
    first = {}
    for dsml, wrapper in ((True, dsml_wrapper), (False, plain_wrapper)):
        position = find_block_start(text, wrapper, 0, _TAGS[dsml][4])
        if position != -1:
            first[dsml] = position
    if first:
        return min(first, key=first.__getitem__)
    return dsml_wrapper in text


def invoke_close_tag(dsml: bool) -> str:
    """Return the text every invoke ends with."""
    return _TAGS[dsml][3]


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _parameter_close(
    text: str,
    value: int,
    is_json: bool,
    parameter_close: str,
    invoke_start: str,
    final: bool,
    reliable: bool = True,
    *,
    use_progress: bool = True,
) -> Tuple[int, bool]:
    """
    Return ``(close, reliable)``: the index of the closing tag of the parameter
    whose value starts at ``value``, or -1 while it is still open, and whether
    the parameters that follow in the invoke can still be read by their JSON
    strings.

    A JSON value may hold the closing tag inside one of its strings. When the
    text up to the tag found that way is not JSON, an odd quote moved the
    boundary: the value ends at its first closing tag and the invoke is
    malformed, so none of its later values is read by its strings either (the
    first closing tag ends each). That is decided by the text up to the tag
    only, so it is the same while the text is still arriving and once it is
    complete.
    """
    first = text.find(parameter_close, value)
    if not is_json or not reliable or first == -1:
        return first, reliable
    # A string cut short before the next invoke does not hide the tag
    close = find_outside_json_string(
        text, parameter_close, value, invoke_start, final, use_progress=use_progress
    )
    if close not in (-1, first) and not _is_json(text[value:close]):
        return first, False
    return close, True


def invoke_end(text: str, opening: int, dsml: bool, final: bool = False) -> int:
    """
    Return the index just past the invoke that starts at ``opening``, or -1
    while it is still open.

    The parameters are read one by one: a value ends at its closing tag, which
    for a JSON value is the first one outside a JSON string, so a literal
    ``</invoke>`` inside a value does not end the invoke. Text that is not a
    parameter falls back to the first closing tag, and so does a value that an
    odd quote made not JSON, with every value after it in the invoke (see
    ``_parameter_close``). With ``final`` the text is complete, so a JSON
    string still open at its end was cut short and the first closing tag counts.
    """
    open_tag, parameter_open, parameter_close, invoke_close, invoke_start = _TAGS[dsml]
    head = open_tag.match(text, opening)
    if head is None:
        close = text.find(invoke_close, opening + 1)
        return -1 if close == -1 else close + len(invoke_close)
    position = head.end()
    reliable = True
    while True:
        parameter = parameter_open.match(text, position)
        if parameter is None:
            close = text.find(invoke_close, position)
            return -1 if close == -1 else close + len(invoke_close)
        close, reliable = _parameter_close(
            text,
            parameter.end(),
            parameter[2] == "false",
            parameter_close,
            invoke_start,
            final,
            reliable,
        )
        if close == -1:
            return -1
        position = close + len(parameter_close)


def iter_parameters(
    body: str, dsml: bool, final: bool = False
) -> Iterator[Tuple[str, bool, str]]:
    """
    Yield ``(name, is_json, value)`` for each complete parameter of an invoke
    ``body``, read as ``invoke_end`` reads them, so the value of a JSON
    parameter may hold a closing tag inside one of its strings.
    """
    _, parameter_open, parameter_close, _, invoke_start = _TAGS[dsml]
    position = 0
    reliable = True
    while (parameter := parameter_open.search(body, position)) is not None:
        value = parameter.end()
        is_json = parameter[2] == "false"
        close, reliable = _parameter_close(
            body,
            value,
            is_json,
            parameter_close,
            invoke_start,
            final,
            reliable,
            # The sliced body uses different offsets from the whole stream.
            use_progress=False,
        )
        if close == -1:
            return
        yield parameter[1], is_json, body[value:close]
        position = close + len(parameter_close)


def iter_invokes(
    text: str,
    dsml: bool,
    start: int = 0,
    stop: Optional[int] = None,
    final: bool = False,
    end_of: Optional[Callable[[str, int], int]] = None,
) -> Iterator[Tuple[str, str, int]]:
    """
    Yield ``(name, body, end)`` for each complete invoke in ``text[start:stop]``,
    where ``body`` is what lies between the open and the closing tag and
    ``end`` is the index just past the closing tag. ``final`` is as in
    ``invoke_end``, which ``end_of(text, index)`` may stand in for.
    """
    open_tag, _, _, invoke_close, _ = _TAGS[dsml]
    text = text if stop is None else text[:stop]
    position = start
    while (head := open_tag.search(text, position)) is not None:
        end = (
            end_of(text, head.start())
            if end_of
            else invoke_end(text, head.start(), dsml, final)
        )
        if end == -1:
            return
        yield head[1], text[head.end() : end - len(invoke_close)], end
        position = end


# The existing wrapped scanner continues to use the exact dialect.
_BARE = r"(?:｜DSML｜)?"
BARE_HEAD = re.compile(rf'<{_BARE}invoke\s+name="([^"]+)"\s*>')
_BARE_PARAM = re.compile(
    rf'\s*<{_BARE}parameter\s+name="([^"]+)"' rf'(?:\s+string="(true|false)")?\s*>'
)
BARE_WRAPPER_OPEN = re.compile(rf"<{_BARE}tool_calls>")
_BARE_PARAM_END = re.compile(rf"</{_BARE}parameter>")
_BARE_END = re.compile(rf"\s*</{_BARE}invoke>")
_BARE_WRAPPER_BOUNDARY = re.compile(
    rf"</{_BARE}(?:parameter|tool_calls)>|<{_BARE}tool_calls>"
)

_BARE_BODY_TAGS = tuple(
    f"<{slash}{prefix}{name}"
    for prefix in ("", "｜DSML｜")
    for slash, name in (("", "parameter"), ("/", "invoke>"))
)
# Retain enough overlap for either parameter closing tag.
_BARE_END_OVERLAP = len("</｜DSML｜parameter>") - 1


_BARE_JSON_PREFIX = re.compile(r'[ \t\r\n]*(?:["{\[]|$)')
_BARE_JSON_TOKEN = re.compile(
    rf"(?P<close></{_BARE}parameter>)"
    r'|(?P<space>[ \t\r\n]+)|(?P<number>[-0-9])|true|false|null|["{}\[\],:]'
)
_BARE_JSON_PARTIAL_TOKENS = (
    "true",
    "false",
    "null",
    "</parameter>",
    "</｜DSML｜parameter>",
)
_BARE_JSON_STRING_TOKEN = re.compile(r'["\\\x00-\x1f]')
_BARE_JSON_SIMPLE_ESCAPES = frozenset('"\\/bfnrt')
_BARE_JSON_HEX = re.compile(r"[0-9A-Fa-f]{0,4}")
_BARE_JSON_NUMBER_TAIL = re.compile(r"[-+0-9.eE]*")
_BARE_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_BARE_JSON_VALUE_END = {
    "root": "done",
    "array_first": "array_end",
    "array_value": "array_end",
    "object_value": "object_end",
}
_BARE_JSON_TRANSITIONS = {
    ("object_first", '"'): "object_colon",
    ("object_key", '"'): "object_colon",
    ("object_colon", ":"): "object_value",
    ("object_end", ","): "object_key",
    ("array_end", ","): "array_value",
}
_BARE_JSON_CONTAINER_END = {
    ("object_first", "}"),
    ("object_end", "}"),
    ("array_first", "]"),
    ("array_end", "]"),
}


def _bare_json_end(text, offset, checkpoint):
    """Resume a JSON value until its closing tag or an invalid token."""
    levels, quoted, number_length = checkpoint or (("root",), False, 0)
    frames = list(levels)
    while True:
        if quoted:
            token = _BARE_JSON_STRING_TOKEN.search(text, offset)
            if token is None:
                return None, len(text), (tuple(frames), True, 0)
            offset = token.end()
            if token[0] == '"':
                quoted = False
            elif token[0] != "\\":
                return None, offset, None
            elif offset == len(text):
                return None, token.start(), (tuple(frames), True, 0)
            elif text[offset] in _BARE_JSON_SIMPLE_ESCAPES:
                offset += 1
            elif text[offset] == "u":
                digits = _BARE_JSON_HEX.match(text, offset + 1)
                assert digits is not None
                offset = digits.end()
                if offset - digits.start() != 4:
                    if offset == len(text):
                        return None, token.start(), (tuple(frames), True, 0)
                    return None, offset, None
            else:
                return None, offset, None
            continue

        if number_length:
            tail = _BARE_JSON_NUMBER_TAIL.match(text, offset)
            assert tail is not None
            number_start = offset - number_length
            offset = tail.end()
            if offset == len(text):
                return None, offset, (tuple(frames), False, offset - number_start)
            if not _BARE_JSON_NUMBER.fullmatch(text, number_start, offset):
                return None, offset, None
            number_length = 0

        token = _BARE_JSON_TOKEN.match(text, offset)
        if token is None:
            tail = text[offset : offset + _BARE_END_OVERLAP + 1]
            if any(marker.startswith(tail) for marker in _BARE_JSON_PARTIAL_TOKENS):
                return None, offset, (tuple(frames), False, 0)
            return None, offset, None

        offset = token.end()
        kind = token.lastgroup
        if kind == "space":
            continue
        frame = frames[-1]
        if kind == "close":
            if frame == "done":
                return token, offset, None
            return None, token.start(), None

        value = token[0]
        transition = (frame, value)
        if transition in _BARE_JSON_CONTAINER_END:
            frames.pop()
        elif transition in _BARE_JSON_TRANSITIONS:
            frames[-1] = _BARE_JSON_TRANSITIONS[transition]
            quoted = value == '"'
        elif frame in _BARE_JSON_VALUE_END and (
            value in ('"', "{", "[", "true", "false", "null") or kind == "number"
        ):
            frames[-1] = _BARE_JSON_VALUE_END[frame]
            if kind == "number":
                number_length = 1
                continue
            if value == "{":
                frames.append("object_first")
            elif value == "[":
                frames.append("array_first")
            else:
                quoted = value == '"'
        else:
            return None, offset, None


class _WrapperProbe(NamedTuple):
    # Offsets are relative to the wrapper opener, except parameter, which is
    # relative to the first nested invoke.
    markers: int
    candidates: int
    parameter: int
    closer: int
    outer_end: Optional[int]
    head: Optional["InvokeHeadProbe"] = None


def _wrapped_parameter_boundary(text, start, boundary, dsml, probe):
    """Return opacity, the next probe, and whether a full invoke precedes the boundary."""
    invoke_open, parameter_open, parameter_close, invoke_close, invoke_start = _TAGS[
        dsml
    ]
    overlap = len(parameter_close) - 1
    if probe and text.find(parameter_close, start + probe, boundary) == -1:
        return True, max(probe, boundary - overlap - start), False
    position = start
    completed_invoke = False
    while (head := invoke_open.search(text, position, boundary)) is not None:
        position = head.end()
        reliable = True
        while (parameter := parameter_open.match(text, position, boundary)) is not None:
            value = parameter.end()
            if text.find(parameter_close, value, boundary) == -1:
                return True, max(value, boundary - overlap) - start, False
            close, reliable = _parameter_close(
                text,
                value,
                parameter[2] == "false",
                parameter_close,
                invoke_start,
                False,
                reliable,
                use_progress=False,
            )
            if close == -1 or close >= boundary:
                return True, 0, False
            position = close + len(parameter_close)
        close = text.find(invoke_close, position, boundary)
        if close == -1:
            return False, 0, False
        completed_invoke = reliable and not text[position:close].strip()
        position = close + len(invoke_close)
        whitespace = _INVOKE_HEAD_SPACE.match(text, position, boundary)
        assert whitespace is not None
        position = whitespace.end()
    return False, 0, completed_invoke


def wrapped_opener_inside_parameter(
    text: str, body: int, opener: int, dsml: bool
) -> bool:
    """Keep wrapper-like text opaque inside an already complete frame."""
    invoke_open = _TAGS[dsml][0]
    first = invoke_open.search(text, body, opener)
    if first is None:
        return False
    inside, _, _ = _wrapped_parameter_boundary(text, first.start(), opener, dsml, 0)
    return inside


def _partial_bare_body_tag(text):
    if any(tag.startswith(text) for tag in _BARE_BODY_TAGS):
        return True
    return text.startswith(("<parameter", "<｜DSML｜parameter")) and (
        re.search(r"[<>]", text[1:]) is None
    )


class InvokeHeadProbe(NamedTuple):
    offset: int
    stage: str


_INVOKE_HEAD_SPACE = re.compile(r"\s*")


def scan_wrapped_invoke_head(
    text: str, start: int, call_start: str, probe: Optional[InvokeHeadProbe] = None
) -> Union[bool, InvokeHeadProbe]:
    """Return whether a strict invoke head starts here, or its resume point."""
    offset, stage = probe or (start, "leading")
    while True:
        if stage in ("leading", "spacing", "closing"):
            whitespace = _INVOKE_HEAD_SPACE.match(text, offset)
            assert whitespace is not None
            offset = whitespace.end()
            if offset == len(text):
                return InvokeHeadProbe(offset, stage)
            if stage == "closing":
                return text[offset] == ">"
            stage = "tag" if stage == "leading" else "attribute"

        if stage in ("tag", "attribute"):
            literal = call_start if stage == "tag" else 'name="'
            available = text[offset : offset + len(literal)]
            if not literal.startswith(available):
                return False
            if len(available) < len(literal):
                return InvokeHeadProbe(offset, stage)
            offset += len(literal)
            stage = "separator" if stage == "tag" else "first_name"
        elif stage == "separator":
            if offset == len(text):
                return InvokeHeadProbe(offset, stage)
            if not text[offset].isspace():
                return False
            stage = "spacing"
        elif stage == "first_name":
            if offset == len(text):
                return InvokeHeadProbe(offset, stage)
            if text[offset] == '"':
                return False
            offset += 1
            stage = "name"
        else:
            quote = text.find('"', offset)
            if quote == -1:
                return InvokeHeadProbe(len(text), "name")
            offset = quote + 1
            stage = "closing"


def _partial_wrapped_invoke(text: str, start: int, call_start: str) -> bool:
    return isinstance(
        scan_wrapped_invoke_head(text, start, call_start), InvokeHeadProbe
    )


def scan_bare_invoke(
    text,
    head,
    checkpoint=None,
    final=False,
    at_wrapper_boundary=False,
    *,
    is_string_parameter,
):
    """Return (end, parameters, checkpoint); end is -1 while incomplete.

    On rejection, parameters and checkpoint are both None, and end points
    to the first byte that did not belong to the candidate.
    """
    position, parameters, search_from, json_state, wrapper_probe = checkpoint or (
        head.end(),
        (),
        0,
        None,
        None,
    )
    while True:
        if not search_from:
            whitespace = _INVOKE_HEAD_SPACE.match(text, position)
            assert whitespace is not None
            position = whitespace.end()
            closing = _BARE_END.match(text, position)
            if closing:
                return closing.end(), parameters, None
        parameter = _BARE_PARAM.match(text, position)
        if not parameter:
            rest = text[position:]
            if not final and _partial_bare_body_tag(rest):
                return -1, None, (position, parameters, 0, None, None)
            return position, None, None
        start = parameter.end()
        # Only containers and quoted strings can hide a closing tag inside
        # JSON quotes. Scalars and legacy unquoted text use the raw boundary.
        if (
            parameter[2] != "true"
            and not (
                parameter[2] is None and is_string_parameter(head[1], parameter[1])
            )
            and (
                json_state is not None
                or (not search_from and _BARE_JSON_PREFIX.match(text, start))
            )
        ):
            end, offset, next_json_state = _bare_json_end(
                text, search_from or start, json_state
            )
            if end is not None and _is_json(text[start : end.start()]):
                parameters += ((parameter[1], parameter[2], text[start : end.start()]),)
                position, search_from, json_state = end.end(), 0, None
                continue
            if end is None and next_json_state is not None:
                if not final:
                    return (
                        -1,
                        None,
                        (position, parameters, offset, next_json_state, None),
                    )
                # A viable JSON prefix can contain literal closing tags.
                # Finished input cannot turn those tags into frame delimiters.
                return len(text), None, None
            # The JSON scan stops at an unquoted closer, so any earlier
            # closer was inside a string even if a later token was invalid.
            fallback_at = end.start() if end is not None else offset
            if _BARE_PARAM_END.search(text, start, fallback_at) is not None:
                return fallback_at, None, None
            # Unquoted legacy text is allowed as a parameter value as well.
            search_from, json_state = start, None
        search_from = search_from or start
        if wrapper_probe is not None and wrapper_probe.head is not None:
            wrapper = BARE_WRAPPER_OPEN.match(text, search_from)
            assert wrapper is not None
            call_start = _TAGS[wrapper[0].startswith(_DSML)][4]
            probe = wrapper_probe.head
            result = scan_wrapped_invoke_head(
                text,
                wrapper.end(),
                call_start,
                probe._replace(offset=probe.offset + search_from),
            )
            if isinstance(result, InvokeHeadProbe) and not final:
                return (
                    -1,
                    None,
                    (
                        position,
                        parameters,
                        search_from,
                        None,
                        wrapper_probe._replace(
                            head=result._replace(offset=result.offset - search_from),
                        ),
                    ),
                )
            if result is not True:
                search_from = wrapper.end()
            wrapper_probe = None

        while True:
            if wrapper_probe is not None and not (final or at_wrapper_boundary):
                probe = search_from + max(0, wrapper_probe.markers - _BARE_END_OVERLAP)
                if _BARE_WRAPPER_BOUNDARY.search(text, probe) is None:
                    return (
                        -1,
                        None,
                        (
                            position,
                            parameters,
                            search_from,
                            None,
                            wrapper_probe._replace(markers=len(text) - search_from),
                        ),
                    )
            end = _BARE_PARAM_END.search(text, search_from)
            wrapper = BARE_WRAPPER_OPEN.search(
                text, search_from, len(text) if end is None else end.start()
            )
            if wrapper is None:
                break
            dsml = wrapper[0].startswith(_DSML)
            call_start = _TAGS[dsml][4]
            inner_head = scan_wrapped_invoke_head(text, wrapper.end(), call_start)
            if inner_head is not True:
                if not final and isinstance(inner_head, InvokeHeadProbe):
                    return (
                        -1,
                        None,
                        (
                            position,
                            parameters,
                            wrapper.start(),
                            None,
                            _WrapperProbe(
                                0,
                                0,
                                0,
                                0,
                                None,
                                inner_head._replace(
                                    offset=inner_head.offset - wrapper.start()
                                ),
                            ),
                        ),
                    )
                search_from = wrapper.end()
                continue
            whitespace = _INVOKE_HEAD_SPACE.match(text, wrapper.end())
            assert whitespace is not None
            following = whitespace.end()
            outer_dsml = head[0].startswith(_DSML)
            outer_end = (
                _BARE_PARAM_END.match(text, wrapper.start() + wrapper_probe.outer_end)
                if wrapper_probe is not None and wrapper_probe.outer_end is not None
                else None
            )
            marker_probe = len(text)
            candidate_probe = (
                wrapper.start() + wrapper_probe.candidates
                if wrapper_probe
                else wrapper.end()
            )
            parameter_probe = wrapper_probe.parameter if wrapper_probe else 0
            if end is not None and outer_end is None:
                candidate_probe = max(candidate_probe, end.start())
                for candidate in _BARE_PARAM_END.finditer(text, candidate_probe):
                    after = candidate.end()
                    candidate_probe = after
                    complete = (
                        _BARE_END.match(text, after) is not None
                        or _BARE_PARAM.match(text, after) is not None
                    )
                    if not complete and (
                        final or not _partial_bare_body_tag(text[after:].lstrip())
                    ):
                        continue
                    inside, parameter_probe, completed_invoke = (
                        _wrapped_parameter_boundary(
                            text, following, candidate.start(), dsml, parameter_probe
                        )
                    )
                    # An incomplete inner invoke can share its closing tags
                    # with the outer frame only when the dialects agree.
                    if inside or (dsml == outer_dsml and not completed_invoke):
                        continue
                    if complete:
                        outer_end = candidate
                    else:
                        candidate_probe = marker_probe = candidate.start()
                    break
                else:
                    candidate_probe = max(
                        candidate_probe, len(text) - _BARE_END_OVERLAP
                    )

            # A complete nested wrapper wins over an apparent outer close.
            # A new wrapper after that candidate starts a separate frame.
            next_wrapper = None
            if outer_end is not None:
                next_probe = outer_end.end()
                if wrapper_probe is not None and wrapper_probe.outer_end is not None:
                    next_probe = max(
                        next_probe,
                        wrapper.start() + wrapper_probe.markers - _BARE_END_OVERLAP,
                    )
                for opener in BARE_WRAPPER_OPEN.finditer(text, next_probe):
                    nested_dsml = opener[0].startswith(_DSML)
                    nested_invoke, _, _, _, nested_start = _TAGS[nested_dsml]
                    after_opener = opener.end()
                    whitespace = _INVOKE_HEAD_SPACE.match(text, after_opener)
                    assert whitespace is not None
                    after_opener = whitespace.end()
                    if nested_invoke.match(text, after_opener):
                        inside, _, _ = _wrapped_parameter_boundary(
                            text, following, opener.start(), dsml, 0
                        )
                        if inside:
                            continue
                        next_wrapper = opener
                        break
                    if not final:
                        if _partial_wrapped_invoke(text, after_opener, nested_start):
                            marker_probe = min(marker_probe, opener.start())
                            break
            closer = "</" + wrapper[0][1:]
            boundary = next_wrapper.start() if next_wrapper is not None else len(text)
            closer_probe = (
                wrapper.start() + wrapper_probe.closer
                if wrapper_probe
                else wrapper.end()
            )
            closer_position = text.find(closer, closer_probe, boundary)
            close = -1
            if closer_position != -1:
                bounded = text if boundary == len(text) else text[:boundary]
                close = ToolParser.block_end(
                    bounded,
                    wrapper.end(),
                    closer,
                    call_start,
                    lambda value, index: invoke_end(value, index, dsml, final),
                )
            if close == -1:
                independent_boundary = (
                    at_wrapper_boundary
                    and not _wrapped_parameter_boundary(
                        text, following, len(text), dsml, 0
                    )[0]
                )
                if outer_end is not None and (
                    final or independent_boundary or next_wrapper is not None
                ):
                    end = outer_end
                    break
                if not final:
                    return (
                        -1,
                        None,
                        (
                            position,
                            parameters,
                            wrapper.start(),
                            None,
                            _WrapperProbe(
                                marker_probe - wrapper.start(),
                                candidate_probe - wrapper.start(),
                                parameter_probe,
                                (
                                    closer_position
                                    if closer_position != -1
                                    else max(closer_probe, len(text) - len(closer) + 1)
                                )
                                - wrapper.start(),
                                (
                                    outer_end.start() - wrapper.start()
                                    if outer_end is not None
                                    else None
                                ),
                            ),
                        ),
                    )
                return len(text), None, None
            search_from = close + len(closer)
            wrapper_probe = None
        if end is None:
            if final:
                # An unfinished value is opaque even if it contains markup.
                return len(text), None, None
            return (
                -1,
                None,
                (
                    position,
                    parameters,
                    max(search_from, len(text) - _BARE_END_OVERLAP),
                    None,
                    None,
                ),
            )
        parameters += ((parameter[1], parameter[2], text[start : end.start()]),)
        position, search_from, json_state = end.end(), 0, None
        wrapper_probe = None
