"""Find the end of a DeepSeek invoke or call by reading its arguments."""

import json
import re
from typing import Callable, Iterator, Optional, Tuple

from .abstract_tool_parser import find_block_start, find_outside_json_string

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
