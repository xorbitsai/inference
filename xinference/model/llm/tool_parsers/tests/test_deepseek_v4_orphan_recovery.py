# CI: linux
import json

import pytest

from ...utils import ChatModelMixin
from ..abstract_tool_parser import request_tools_var
from ..deepseek_v4_tool_parser import DeepseekV4ToolParser
from .test_streaming_partial_markers import _stream_through_chat, _valid_calls

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "required": ["code"],
                "properties": {
                    "code": {"type": "string"},
                    "flag": {"type": "boolean"},
                    "object": {"type": "object"},
                    "array": {"type": "array"},
                },
            },
        },
    }
]
OPEN = '<｜DSML｜tool_calls><｜DSML｜invoke name="write">'
PARAM = '<｜DSML｜parameter name="code" string="true">'
END = "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
WRAPPED = OPEN + PARAM + "wrapped" + END
BARE = '<invoke name="write"><｜DSML｜parameter name="code">404</parameter></invoke>'


def chunks(text, sizes):
    pos = index = 0
    while pos < len(text):
        size = sizes[index % len(sizes)]
        yield text[pos : pos + size]
        pos += size
        index += 1


@pytest.mark.parametrize("sizes", [(1,), (257,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "text, expected_content, values",
    [
        (BARE + "\n" + WRAPPED, "\n", ["404", "wrapped"]),
        (
            '<invoke name="write">bad\n' + BARE,
            '<invoke name="write">bad\n',
            ["404"],
        ),
        (
            "Example <tool_calls> marker\n" + BARE,
            "Example <tool_calls> marker\n",
            ["404"],
        ),
        (WRAPPED + "\n" + BARE, "\n", ["wrapped", "404"]),
        (
            '<invoke name="write">held\n' + WRAPPED,
            '<invoke name="write">held\n',
            ["wrapped"],
        ),
        ('<invoke name="write" id="1">tail', '<invoke name="write" id="1">tail', []),
        ('<invoke name="">tail', '<invoke name="">tail', []),
        ('<invoke name="write"></invoke>', '<invoke name="write"></invoke>', []),
        (
            WRAPPED + '\n<invoke name="unknown"></invoke>',
            '\n<invoke name="unknown"></invoke>',
            ["wrapped"],
        ),
        (
            "\x60\x60\x60\n" + BARE + "\n\x60\x60\x60",
            "\x60\x60\x60\n" + BARE + "\n\x60\x60\x60",
            [],
        ),
        (BARE + " \n</｜DSML｜tool_calls>", "", ["404"]),
        (BARE + " suffix </par", " suffix </par", ["404"]),
        (OPEN + PARAM + "a</parameter>b" + END, "", ["a</parameter>b"]),
    ],
)
def test_orphan_chat_boundaries(sizes, text, expected_content, values):
    expected = [("write", {"code": value}) for value in values]
    reasons = []
    content, calls = _stream_through_chat(
        "deepseek-v4", chunks(text, sizes), tools=TOOLS, finish_reasons=reasons
    )
    assert content == expected_content
    assert len(calls) == len(expected)
    assert [(name, json.loads(args)) for name, args in calls] == expected
    assert reasons == ["tool_calls" if expected else "stop"]
    token = request_tools_var.set(TOOLS)
    try:
        parsed = DeepseekV4ToolParser().extract_tool_calls(text)
    finally:
        request_tools_var.reset(token)
    assert "".join(event[0] or "" for event in parsed) == expected_content
    assert [(name, args) for _, name, args in parsed if name] == expected


@pytest.mark.parametrize("bare_prefix", ["", BARE + "\n"])
def test_wrapped_quoted_markup_keeps_incremental_arguments(bare_prefix):
    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    history, state = [""], {}

    def feed(content, finish=None):
        chunk = {
            "id": "fixture",
            "choices": [
                {"index": 0, "delta": {"content": content}, "finish_reason": finish}
            ],
        }
        result = model._post_process_completion_chunk(
            None,
            "fixture",
            chunk,
            previous_texts=history,
            tool_call_state=state,
            tools=TOOLS,
        )
        return [
            item["function"]["arguments"]
            for choice in (result or {}).get("choices", [])
            for item in choice["delta"].get("tool_calls") or []
        ]

    if bare_prefix:
        assert [json.loads(args) for args in feed(bare_prefix)] == [{"code": "404"}]
    first = feed(OPEN + PARAM + '<parameter name="quoted">')
    second = feed("a</parameter>b")
    assert first and second
    final = feed(END, "stop")
    assert json.loads("".join(first + second + final)) == {
        "code": '<parameter name="quoted">a</parameter>b'
    }


@pytest.mark.parametrize("sizes", [(1,), (7, 3, 64)])
def test_bare_missing_string_decodes_json_and_preserves_non_json(sizes):
    text = (
        '<invoke name="write"><parameter name="code">404</parameter>'
        '<parameter name="flag">true</parameter>'
        '<parameter name="object">{"a": 1}</parameter>'
        '<parameter name="array">[1, 2]</parameter>'
        '<parameter name="fallback">raw</parameter></invoke>'
    )
    content, calls = _stream_through_chat(
        "deepseek-v4", chunks(text, sizes), tools=TOOLS
    )
    assert content == ""
    expected = [
        (
            "write",
            {
                "code": "404",
                "flag": True,
                "object": {"a": 1},
                "array": [1, 2],
                "fallback": "raw",
            },
        )
    ]
    assert [(name, json.loads(args)) for name, args in calls] == expected
    token = request_tools_var.set(TOOLS)
    try:
        assert DeepseekV4ToolParser().extract_tool_calls(text) == [
            (None, name, args) for name, args in expected
        ]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("sizes", [(1,), (256,), (3, 11, 1, 36)])
def test_wrapped_mixed_tags_do_not_use_bare_recovery(sizes):
    mixed = (
        "<｜DSML｜tool_calls>\n"
        '<invoke name="write"><parameter name="code">x</parameter></invoke>\n'
        "</｜DSML｜tool_calls>"
    )
    test_orphan_chat_boundaries(sizes, mixed + "\n" + BARE, mixed + "\n", ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7, 14, 41)])
def test_wrapper_marker_in_argument_does_not_hide_next_invoke(sizes):
    closer = "</｜DSML｜tool_calls>"
    value = "literal <｜DSML｜tool_calls> marker"
    second = OPEN.removeprefix("<｜DSML｜tool_calls>")
    text = (
        OPEN + PARAM + value + END.removesuffix(closer) + second + PARAM + "next" + END
    )
    test_orphan_chat_boundaries(sizes, text, "", [value, "next"])


def test_bare_parameter_closer_search_resumes_from_previous_delta(monkeypatch):
    from .. import invoke_scan

    closer = invoke_scan._BARE_PARAM_END

    class Counter:
        searched = 0

        def search(self, text, start):
            self.searched += len(text) - start
            return closer.search(text, start)

        def match(self, text, start):
            return closer.match(text, start)

    counter = Counter()
    monkeypatch.setattr(invoke_scan, "_BARE_PARAM_END", counter)
    value = "abcdefgh" * 10000
    text = '<invoke name="write"><parameter name="code" string="true">' + value
    text += "</｜DSML｜parameter></invoke>"
    content, calls = _stream_through_chat(
        "deepseek-v4", chunks(text, (8,)), tools=TOOLS
    )
    assert content == ""
    assert [(name, json.loads(args)) for name, args in calls] == [
        ("write", {"code": value})
    ]
    assert counter.searched <= 5 * len(text)


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
def test_bare_json_value_hides_mixed_closing_tags(sizes):
    value = {"v": "a</parameter></invoke>b"}
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + json.dumps(value)
        + "</｜DSML｜parameter></invoke>"
    )
    test_orphan_chat_boundaries(sizes, text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_bare_value_hides_wrapped_calls(sizes):
    value = "a" + WRAPPED + "middle" + WRAPPED + "b"
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
def test_bare_json_value_hides_unclosed_wrapper(sizes):
    value = {"v": 'a<tool_calls><invoke b"\\c'}
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + json.dumps(value)
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries(sizes, text, "", [value])


def test_bare_json_string_scan_resumes_after_quoted_closer(monkeypatch):
    from .. import invoke_scan

    original = invoke_scan._bare_json_end
    scanned = 0

    def count(text, offset, quoted):
        nonlocal scanned
        end, resume, in_string = original(text, offset, quoted)
        scanned += resume - offset
        return end, resume, in_string

    monkeypatch.setattr(invoke_scan, "_bare_json_end", count)
    value = {"v": "a</parameter></invoke>" + "x" * 40000}
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + json.dumps(value)
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((8,), text, "", [value])
    assert scanned <= 3 * len(text)


@pytest.mark.parametrize("direct", [False, True])
def test_wrapped_boundary_check_does_not_revisit_completed_wrappers(
    monkeypatch, direct
):
    from .. import deepseek_v4_tool_parser
    from ..abstract_tool_parser import request_tool_state_var

    parser = DeepseekV4ToolParser
    classify = parser._wrapper_inside_bare_value
    invoke_end = deepseek_v4_tool_parser.invoke_end
    classifying = False
    scanned = []

    def count(text, index, dsml, final=False):
        if classifying:
            scanned.append(index)
        return invoke_end(text, index, dsml, final)

    def track(self, text, view, offset, boundary):
        nonlocal classifying
        classifying = True
        try:
            return classify(self, text, view, offset, boundary)
        finally:
            classifying = False

    monkeypatch.setattr(deepseek_v4_tool_parser, "invoke_end", count)
    monkeypatch.setattr(parser, "_wrapper_inside_bare_value", track)
    if direct:
        parser = DeepseekV4ToolParser()
        text = WRAPPED * 100
        current = ""
        events = []
        request = request_tool_state_var.set(None)
        tools = request_tools_var.set(TOOLS)
        try:
            for delta in chunks(text, (8,)):
                current += delta
                result = parser.extract_tool_calls_streaming([], current, delta)
                events.extend(
                    result if isinstance(result, list) else [result] if result else []
                )
            events.extend(parser.flush_streaming_tool_calls(text))
        finally:
            request_tools_var.reset(tools)
            request_tool_state_var.reset(request)
        assert events == [(None, "write", {"code": "wrapped"})] * 100
    else:
        content, calls = _stream_through_chat(
            "deepseek-v4", chunks(WRAPPED * 100, (8,)), tools=TOOLS
        )
        assert content == ""
        assert len(calls) == 100
        assert [(name, json.loads(args)) for name, args in calls] == [
            ("write", {"code": "wrapped"})
        ] * 100
    assert len(scanned) == len(set(scanned)) == 99


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "value",
    [
        'say "hello',
        '[INFO] say "hello',
        '{note: say "hello',
        '{true "hello',
        '[1 "hello',
    ],
)
def test_bare_legacy_text_with_quote_does_not_hide_next_wrapper(sizes, value):
    text = (
        '<invoke name="write"><parameter name="code">'
        + value
        + "</parameter></invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
@pytest.mark.parametrize("prefix", ["", "｜DSML｜"])
def test_bare_string_preserves_incomplete_wrapped_invoke_reference(sizes, prefix):
    value = f"a<{prefix}tool_calls><{prefix}invoke b"
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries(sizes, text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
@pytest.mark.parametrize("outer,inner", [("", "｜DSML｜"), ("｜DSML｜", "")])
def test_bare_string_preserves_unclosed_wrapper_in_other_dialect(sizes, outer, inner):
    value = f'a<{inner}tool_calls><{inner}invoke name="write">b'
    text = (
        f'<{outer}invoke name="write"><{outer}parameter name="code" string="true">'
        + value
        + f"</{outer}parameter>\n</{outer}invoke>"
    )
    test_orphan_chat_boundaries(sizes, text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_unclosed_literal_wrapper_does_not_borrow_next_wrapper_closer(sizes):
    value = 'a<｜DSML｜tool_calls><｜DSML｜invoke name="write">b'
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter>\n</invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_outer_closing_pair_inside_nested_wrapped_value_is_opaque(sizes):
    value = "a" + OPEN + PARAM + "x</parameter></invoke>y" + END + "b"
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_bare_json_container_structure_across_chunks(sizes):
    value = [{"key": [True, None, False, -123.45, 'a\\"b</parameter></invoke>']}, {}]
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + json.dumps(value)
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries(sizes, text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "value", ['"say \\q hello', '"say \\u00xz hello', '"say\nhello']
)
def test_invalid_json_string_does_not_hide_next_wrapper(sizes, value):
    text = (
        '<invoke name="write"><parameter name="code">'
        + value
        + "</parameter></invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (257,), (3, 11, 1, 36)])
def test_bare_json_unicode_and_exponent_across_chunks(sizes):
    encoded = (
        r'{"code":"\u4f60\u597d\/\t\n</parameter></invoke>","value":[-1.7e+2,0,4E-3]}'
    )
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + encoded
        + "</parameter></invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [json.loads(encoded), "wrapped"])


def test_bare_json_number_scan_does_not_revisit_digits(monkeypatch):
    from .. import invoke_scan

    original = invoke_scan._BARE_JSON_NUMBER_TAIL

    class Counter:
        scanned = 0

        def match(self, text, start):
            match = original.match(text, start)
            self.scanned += match.end() - start
            return match

    counter = Counter()
    monkeypatch.setattr(invoke_scan, "_BARE_JSON_NUMBER_TAIL", counter)
    encoded = "[0." + "0" * 80000 + "1]"
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + encoded
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((8,), text, "", [json.loads(encoded)])
    assert counter.scanned <= 2 * len(encoded)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("outer,inner", [("", "｜DSML｜"), ("｜DSML｜", "")])
@pytest.mark.parametrize("with_next_call", [False, True])
def test_completed_inner_invoke_missing_only_wrapper_closer(
    sizes, outer, inner, with_next_call
):
    wrapper = (
        f'<{inner}tool_calls><{inner}invoke name="write">'
        f'<{inner}parameter name="code" string="true">inside</{inner}parameter>'
        f"</{inner}invoke>"
    )
    value = "a" + wrapper + "b"
    text = (
        f'<{outer}invoke name="write"><{outer}parameter name="code" string="true">'
        + value
        + f"</{outer}parameter>\n</{outer}invoke>"
    )
    values = [value]
    content = ""
    if with_next_call:
        text += f"\n{wrapper}</{inner}tool_calls>"
        content = "\n"
        values.append("inside")
    test_orphan_chat_boundaries(sizes, text, content, values)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("flag_prefix", ["", "｜DSML｜"])
def test_incomplete_literal_wrapper_preserves_next_argument(sizes, flag_prefix):
    value = "a" + WRAPPED.removesuffix("</｜DSML｜tool_calls>") + "b"
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter>"
        + f'<{flag_prefix}parameter name="flag" string="false">true</{flag_prefix}parameter>'
        + "</invoke>\n"
        + WRAPPED
    )
    expected = [
        ("write", {"code": value, "flag": True}),
        ("write", {"code": "wrapped"}),
    ]
    content, calls = _stream_through_chat(
        "deepseek-v4", chunks(text, sizes), tools=TOOLS
    )
    assert content == "\n"
    assert [(name, json.loads(args)) for name, args in calls] == expected
    token = request_tools_var.set(TOOLS)
    try:
        events = DeepseekV4ToolParser().extract_tool_calls(text)
    finally:
        request_tools_var.reset(token)
    assert "".join(content or "" for content, _, _ in events) == "\n"
    assert [(name, args) for _, name, args in events if name] == expected


def test_wrapped_literal_does_not_rescan_unclosed_value(monkeypatch):
    from .. import invoke_scan

    original = invoke_scan._BARE_PARAM_END

    class Counter:
        scanned = 0

        def search(self, text, start):
            match = original.search(text, start)
            self.scanned += (match.end() if match else len(text)) - start
            return match

        def match(self, text, start):
            return original.match(text, start)

        def finditer(self, text, start):
            for match in original.finditer(text, start):
                self.scanned += match.end() - start
                start = match.end()
                yield match
            self.scanned += len(text) - start

    counter = Counter()
    monkeypatch.setattr(invoke_scan, "_BARE_PARAM_END", counter)
    value = OPEN + PARAM + "x" * 80000 + END
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((8,), text, "", [value])
    assert counter.scanned <= 10 * len(value)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "parameter_prefix,invoke_prefix",
    [("｜DSML｜", ""), ("", "｜DSML｜"), ("｜DSML｜", "｜DSML｜")],
)
def test_mixed_outer_closers_before_next_real_wrapper(
    sizes, parameter_prefix, invoke_prefix
):
    value = "a" + WRAPPED.removesuffix("</｜DSML｜tool_calls>") + "b"
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + f"</{parameter_prefix}parameter></{invoke_prefix}invoke>\n"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


def test_wrapped_literal_does_not_recheck_previous_closing_candidates(monkeypatch):
    from .. import invoke_scan

    original = invoke_scan._BARE_PARAM_END

    class Counter:
        candidates = 0

        def search(self, *args):
            return original.search(*args)

        def match(self, *args):
            return original.match(*args)

        def finditer(self, *args):
            for match in original.finditer(*args):
                self.candidates += 1
                yield match

    counter = Counter()
    monkeypatch.setattr(invoke_scan, "_BARE_PARAM_END", counter)
    repeats = 1000
    value = OPEN + PARAM + "x</parameter></invoke>" * repeats + END
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((8,), text, "", [value])
    assert counter.candidates <= 5 * repeats


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("prefix", ["", "｜DSML｜"])
@pytest.mark.parametrize("with_next_call", [False, True])
def test_same_dialect_completed_inner_invoke_missing_wrapper_closer(
    sizes, prefix, with_next_call
):
    wrapper = WRAPPED if prefix else WRAPPED.replace("｜DSML｜", "")
    value = "a" + wrapper.removesuffix(f"</{prefix}tool_calls>") + "b"
    text = (
        f'<{prefix}invoke name="write"><{prefix}parameter name="code" string="true">'
        + value
        + f"</{prefix}parameter></{prefix}invoke>"
    )
    if with_next_call:
        test_orphan_chat_boundaries(
            sizes, text + "\n" + wrapper, "\n", [value, "wrapped"]
        )
    else:
        test_orphan_chat_boundaries(sizes, text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("prefix", ["", "｜DSML｜"])
@pytest.mark.parametrize("next_parameter", [False, True])
def test_complete_inner_wrapper_wins_over_apparent_outer_boundary(
    sizes, prefix, next_parameter
):
    wrapper = WRAPPED if prefix else WRAPPED.replace("｜DSML｜", "")
    fragment = f"</{prefix}parameter>"
    if next_parameter:
        fragment += (
            f'<{prefix}parameter name="flag" string="false">true</{prefix}parameter>'
        )
    else:
        fragment += f"</{prefix}invoke>"
    value = (
        wrapper.removesuffix(f"</{prefix}tool_calls>")
        + fragment
        + f"</{prefix}tool_calls>"
    )
    text = (
        f'<{prefix}invoke name="write"><{prefix}parameter name="code" string="true">'
        + value
        + f"</{prefix}parameter></{prefix}invoke>\n"
        + wrapper
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_wrapper_in_later_inner_argument_does_not_become_an_independent_call(sizes):
    plain = WRAPPED.replace("｜DSML｜", "")
    value = (
        plain.removesuffix("</tool_calls>")
        + '</parameter></invoke><invoke name="write"><parameter name="code" string="true">'
        + WRAPPED
        + "</parameter></invoke></tool_calls>"
    )
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>\n"
        + plain
    )
    test_orphan_chat_boundaries(sizes, text, "\n", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "opening,not_a_closer,closer",
    [
        (chr(96) * 3 + "text", "~~~", chr(96) * 3),
        (chr(96) * 4 + "text", chr(96) * 3, chr(96) * 5 + "  "),
        (chr(96) * 3 + "text", chr(96) * 3 + "example", chr(96) * 3),
        ("~~~~text", "~~~ suffix", "~~~~"),
    ],
)
def test_bare_example_stays_opaque_until_matching_code_fence_closes(
    sizes, opening, not_a_closer, closer
):
    content = "\n".join((opening, not_a_closer, BARE, closer, ""))
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("invalid_indent", ["    ", "\t"])
def test_indented_false_fence_closer_preserves_bare_example(sizes, invalid_indent):
    fence = chr(96) * 3
    content = "\n".join(
        (fence + "text", invalid_indent + fence, BARE, "   " + fence, "")
    )
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("marker", ["- ", "42. "])
@pytest.mark.parametrize("inline", [True, False])
def test_list_fence_uses_list_content_indentation(sizes, marker, inline):
    indent = " " * len(marker)
    fence = chr(96) * 3
    opening = (
        marker + fence + "text"
        if inline
        else marker + "example\n" + indent + fence + "text"
    )
    content = "\n".join(
        (opening, indent + "    " + fence, indent + BARE, indent + "   " + fence, "")
    )
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_list_fence_ends_at_list_dedent(sizes):
    fence = chr(96) * 3
    content = "- " + fence + "text\n  " + BARE + "\n"
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("markers", ["- - ", "1. 2. ", "- 12. + "])
def test_fence_in_same_line_nested_list_preserves_bare_example(sizes, markers):
    indent = " " * len(markers)
    fence = chr(96) * 3
    content = "\n".join((markers + fence + "text", indent + BARE, indent + fence, ""))
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "markers,indent,following_indent,separator",
    [
        ("-", "  ", "", "\n"),
        ("1.  ", "   ", "", "\r\n"),
        ("- -", "    ", "  ", "\n"),
    ],
)
def test_fence_after_marker_only_line_ends_at_dedent(
    sizes, markers, indent, following_indent, separator
):
    fence = chr(96) * 3
    content = separator.join((markers, indent + fence + "text", indent + BARE, ""))
    test_orphan_chat_boundaries(
        sizes, content + following_indent + BARE, content + following_indent, ["404"]
    )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_digits_on_their_own_do_not_give_fence_a_list_context(sizes):
    fence = chr(96) * 3
    content = "\n".join(("1", "  " + fence + "text", BARE, fence, ""))
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "marker,indent,blank,separator",
    [("-", "  ", "", "\n"), ("1.", "   ", " \t", "\r\n")],
)
def test_extra_blank_line_ends_marker_only_list_before_fence(
    sizes, marker, indent, blank, separator
):
    fence = chr(96) * 3
    content = separator.join((marker, blank, indent + fence + "text", BARE, fence, ""))
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_blank_lines_keep_existing_list_context_before_fence(sizes):
    fence = chr(96) * 3
    content = "\n".join(("- example", "", "", "  " + fence + "text", "  " + BARE, ""))
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("flush_order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("with_wrapper", [False, True])
def test_direct_interleaved_flush_preserves_other_schema(flush_order, with_wrapper):
    from ..abstract_tool_parser import request_tool_state_var

    schemas = [
        TOOLS,
        [{"function": {"name": "write", "parameters": {"required": ["extra"]}}}],
    ]
    value = WRAPPED.removesuffix("</｜DSML｜tool_calls>")
    bare = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>"
    )
    text = WRAPPED + "\n" + bare if with_wrapper else bare
    parser = DeepseekV4ToolParser()
    request_token = request_tool_state_var.set(None)
    try:
        streamed = []
        for tools in schemas:
            token = request_tools_var.set(tools)
            try:
                events = parser.extract_tool_calls_streaming([], text, text)
            finally:
                request_tools_var.reset(token)
            streamed.append(
                events if isinstance(events, list) else [events] if events else []
            )

        for index in flush_order:
            token = request_tools_var.set(schemas[index])
            try:
                events = parser.flush_streaming_tool_calls(text)
            finally:
                request_tools_var.reset(token)
            combined = streamed[index] + events
            expected_calls = [("write", {"code": "wrapped"})] if with_wrapper else []
            content = "\n" if with_wrapper else ""
            if index == 0:
                expected_calls.append(("write", {"code": value}))
            else:
                content += bare
            assert [
                (name, args) for _, name, args in combined if name
            ] == expected_calls
            assert "".join(part or "" for part, _, _ in combined) == content
    finally:
        request_tool_state_var.reset(request_token)


def test_direct_wrapper_view_keeps_rejected_frame_value_opaque():
    from ..abstract_tool_parser import request_tool_state_var

    parser = DeepseekV4ToolParser()
    prefix = '<invoke name="write"><parameter name="code" string="true">' + WRAPPED
    full = prefix + "</parameter></invoke>"
    schemas = (TOOLS, [{"function": {"name": "another_tool"}}])
    request = request_tool_state_var.set(None)
    try:
        for text, previous_length in ((prefix, 0), (full, len(prefix))):
            for schema in schemas:
                token = request_tools_var.set(schema)
                try:
                    decision = {}
                    view = parser._wrapper_view(
                        text, previous_length, final=text is full, decision=decision
                    )
                finally:
                    request_tools_var.reset(token)
                assert (
                    decision.get("pending") is not None
                    or "<｜DSML｜tool_calls>" not in view
                )
                assert len(view) == len(text)
    finally:
        request_tool_state_var.reset(request)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("attribute", ["", ' string="false"'])
@pytest.mark.parametrize(
    "value",
    ['{"v":"a</parameter></invoke>b', '["a</｜DSML｜parameter></｜DSML｜invoke>b'],
)
def test_incomplete_json_prefix_stays_text_at_finish(sizes, finish, attribute, value):
    name = "code" if attribute else "object"
    text = f'<invoke name="write"><parameter name="{name}"{attribute}>' + value
    reasons = []
    content, calls = _stream_through_chat(
        "deepseek-v4",
        chunks(text, sizes),
        tools=TOOLS,
        finish=finish,
        finish_reasons=reasons,
    )
    assert content == text
    assert calls == []
    assert reasons == [finish]
    token = request_tools_var.set(TOOLS)
    try:
        assert DeepseekV4ToolParser().extract_tool_calls(text) == [(text, None, None)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_incomplete_json_prefix_does_not_drop_previous_valid_call(sizes):
    incomplete = (
        '<invoke name="write"><parameter name="code" string="false">'
        '{"v":"a</parameter></invoke>b'
    )
    reasons = []
    content, calls = _stream_through_chat(
        "deepseek-v4",
        chunks(WRAPPED + "\n" + incomplete, sizes),
        tools=TOOLS,
        finish="length",
        finish_reasons=reasons,
    )
    assert content == "\n" + incomplete
    assert _valid_calls(calls) == [("write", {"code": "wrapped"})]
    assert reasons == ["length"]


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("invalid", ["\n", "\\q", "\\u00xz"])
def test_late_json_error_does_not_reuse_quoted_closers(sizes, finish, invalid):
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        '{"v":"a</parameter></invoke>b' + invalid
    )
    reasons = []
    content, calls = _stream_through_chat(
        "deepseek-v4",
        chunks(text, sizes),
        tools=TOOLS,
        finish=finish,
        finish_reasons=reasons,
    )
    assert content == text
    assert calls == []
    assert reasons == [finish]
    token = request_tools_var.set(TOOLS)
    try:
        assert DeepseekV4ToolParser().extract_tool_calls(text) == [(text, None, None)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("next_call", [WRAPPED, BARE])
def test_late_json_error_preserves_next_independent_tool_call(sizes, next_call):
    prefix = (
        '<invoke name="write"><parameter name="code" string="false">'
        '{"v":"a</｜DSML｜parameter></｜DSML｜invoke>b\n'
    )
    test_orphan_chat_boundaries(
        sizes,
        prefix + next_call,
        prefix,
        ["wrapped" if next_call == WRAPPED else "404"],
    )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_wrapped_call_after_incomplete_json_without_newline(sizes):
    broken = (
        '<invoke name="write"><parameter name="code" string="false">'
        '{"v":"a</parameter></invoke>b'
    )
    test_orphan_chat_boundaries(sizes, broken + WRAPPED, broken, ["wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_escaped_wrapper_head_in_bare_json_stays_opaque(sizes):
    value = {"v": "literal " + WRAPPED}
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + json.dumps(value, ensure_ascii=False)
        + "</parameter></invoke>"
        + WRAPPED
    )
    test_orphan_chat_boundaries(sizes, text, "", [value, "wrapped"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
def test_flush_releases_deferred_partial_wrapper_head(sizes):
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        '{"v":"a</parameter></invoke>b<｜DSML｜tool_calls><｜DSML｜invoke'
    )
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("finish_partial", [False, True])
def test_direct_flush_replays_deferred_json_wrapper_bytes(finish_partial):
    from ..abstract_tool_parser import request_tool_state_var

    broken = (
        '<invoke name="write"><parameter name="code" string="false">'
        '{"v":"a</parameter></invoke>b'
    )
    marker = "<｜DSML｜tool_calls>"
    parser = DeepseekV4ToolParser()
    request = request_tool_state_var.set(None)
    token = request_tools_var.set(TOOLS)
    try:
        prefix = broken + marker
        assert parser.extract_tool_calls_streaming([], prefix, prefix) is None
        if finish_partial:
            assert parser.flush_streaming_tool_calls(prefix, "length") == [
                (prefix, None, None)
            ]
        else:
            rest = WRAPPED[len(marker) :]
            full = prefix + rest
            assert parser.extract_tool_calls_streaming([], full, rest) == [
                (broken, None, None),
                (None, "write", {"code": "wrapped"}),
            ]
            assert parser.flush_streaming_tool_calls(full) == []
    finally:
        request_tools_var.reset(token)
        request_tool_state_var.reset(request)


@pytest.mark.parametrize(
    "body", [" this is prose " + "x" * 80000, " " * 80000 + "ordinary prose"]
)
def test_wrapper_like_prose_scans_only_new_invoke_head_bytes(monkeypatch, body):
    from .. import deepseek_v4_tool_parser
    from ..invoke_scan import InvokeHeadProbe

    parser = DeepseekV4ToolParser
    classify = parser._wrapper_inside_bare_value
    scan = deepseek_v4_tool_parser.scan_wrapped_invoke_head
    classifications = 0
    scanned = 0

    def count_classification(self, text, view, offset, boundary):
        nonlocal classifications
        classifications += 1
        return classify(self, text, view, offset, boundary)

    def count_scan(text, start, call_start, probe=None):
        nonlocal scanned
        offset = probe.offset if probe is not None else start
        result = scan(text, start, call_start, probe)
        if isinstance(result, InvokeHeadProbe):
            scanned += result.offset - offset
        return result

    monkeypatch.setattr(parser, "_wrapper_inside_bare_value", count_classification)
    monkeypatch.setattr(deepseek_v4_tool_parser, "scan_wrapped_invoke_head", count_scan)
    value = {"v": "<｜DSML｜tool_calls><｜DSML｜invoke" + body}
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + json.dumps(value, ensure_ascii=False)
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((8,), text, "", [value])
    assert classifications == 2  # streaming and non-streaming
    assert scanned <= len(value["v"])


def test_partial_head_inside_raw_string_does_not_rescan_prefix(monkeypatch):
    from .. import invoke_scan

    scanner = invoke_scan.scan_wrapped_invoke_head
    scanned = 0

    def count(text, start, call_start, probe=None):
        nonlocal scanned
        result = scanner(text, start, call_start, probe)
        if isinstance(result, invoke_scan.InvokeHeadProbe):
            scanned += result.offset - (probe.offset if probe else start)
        return result

    monkeypatch.setattr(invoke_scan, "scan_wrapped_invoke_head", count)
    value = '<｜DSML｜tool_calls><｜DSML｜invoke name="' + "x" * 80000
    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + value
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((8,), text, "", [value])
    assert scanned <= 4 * len(value)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("value", ['"hello', '{"unfinished', '["hello'])
def test_omitted_string_uses_declared_type_for_boundaries(sizes, value):
    text = (
        '<invoke name="write"><parameter name="code">' + value + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries(sizes, text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize(
    "prefix,indent", [("", "    "), ("", "\t"), ("- example\n\n", "      ")]
)
def test_indented_code_does_not_admit_bare_example(sizes, prefix, indent):
    text = prefix + indent + BARE
    test_orphan_chat_boundaries(sizes, text, text, [])


def test_impossible_bare_header_streams_before_flush():
    parser = DeepseekV4ToolParser()
    token = request_tools_var.set(TOOLS)
    try:
        text = "<invoke is the XML tag used here."
        result = parser.extract_tool_calls_streaming([], text, text)
        events = result if isinstance(result, list) else [result]
        assert all(event is not None and event[1] is None for event in events)
        assert "".join(event[0] or "" for event in events) == text
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("value", ["x", '{"a":'])
def test_unclosed_bare_parameter_preserves_following_wrapper(sizes, value):
    prefix = '<invoke name="write">\n<parameter name="code">' + value + "\n"
    test_orphan_chat_boundaries(sizes, prefix + WRAPPED, prefix, ["wrapped"])


@pytest.mark.parametrize("value", ["404", "true", "null"])
@pytest.mark.parametrize(
    "schema",
    [
        {"type": ["string", "null"]},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "string"}, {"type": "null"}]},
    ],
)
def test_union_schema_preserves_raw_string(monkeypatch, schema, value):
    monkeypatch.setitem(
        TOOLS[0]["function"]["parameters"]["properties"], "code", schema
    )
    text = (
        '<invoke name="write"><parameter name="code">' + value + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((1, 7), text, "", [value])


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "[1e999]"])
def test_nonfinite_bare_values_stay_raw(value):
    text = (
        '<invoke name="write"><parameter name="code" string="false">'
        + value
        + "</parameter></invoke>"
    )
    test_orphan_chat_boundaries((1, 7), text, "", [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("inner_complete", [True, False])
def test_unclosed_bare_followed_by_incomplete_wrapper_stays_text(sizes, inner_complete):
    prefix = '<invoke name="write">\n<parameter name="code">x\n'
    partial = (
        WRAPPED.removesuffix("</｜DSML｜tool_calls>")
        if inner_complete
        else OPEN + PARAM
    )
    text = prefix + partial
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("size", [1, 7, 1024])
def test_complete_bare_with_wrapper_literal_is_emitted_before_flush(size):
    from ..abstract_tool_parser import request_tool_state_var

    text = (
        '<invoke name="write"><parameter name="code" string="true">'
        + WRAPPED
        + "</parameter></invoke>"
    )
    parser = DeepseekV4ToolParser()
    request = request_tool_state_var.set({})
    tools = request_tools_var.set(TOOLS)
    try:
        current = ""
        events = []
        for delta in chunks(text, (size,)):
            current += delta
            result = parser.extract_tool_calls_streaming([], current, delta)
            events.extend(
                result if isinstance(result, list) else [result] if result else []
            )
        assert events == [(None, "write", {"code": WRAPPED})]
        assert parser.flush_streaming_tool_calls(current) == []
    finally:
        request_tools_var.reset(tools)
        request_tool_state_var.reset(request)


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("inner_complete", [True, False])
@pytest.mark.parametrize("separator", ["\n", " ", ""])
@pytest.mark.parametrize("dsml", [True, False])
def test_incomplete_wrapper_cannot_borrow_next_wrapper_closer(
    sizes, inner_complete, dsml, separator
):
    prefix = '<invoke name="write"><parameter name="code">x\n'
    partial = (
        WRAPPED.removesuffix("</｜DSML｜tool_calls>")
        if inner_complete
        else OPEN + PARAM
    )
    expected_content = prefix + partial + separator
    next_wrapper = WRAPPED.replace("wrapped", "actual")
    if not dsml:
        expected_content = expected_content.replace("｜DSML｜", "")
        next_wrapper = next_wrapper.replace("｜DSML｜", "")
    text = expected_content + next_wrapper
    if inner_complete:
        test_orphan_chat_boundaries(sizes, text, expected_content, ["actual"])
    else:
        # The same bytes form a complete earlier string parameter. Its
        # contents take precedence over inferring a second wrapper.
        end_tags = END if dsml else END.replace("｜DSML｜", "")
        test_orphan_chat_boundaries(
            sizes, text, prefix, [separator + next_wrapper.removesuffix(end_tags)]
        )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("dsml", [True, False])
@pytest.mark.parametrize("with_parameter", [True, False])
def test_wrapped_parameter_literal_does_not_steal_closer(sizes, dsml, with_parameter):
    prefix = '<invoke name="write"><parameter name="code">x\n'
    value = "literal " + OPEN + (PARAM if with_parameter else "") + " harmless"
    wrapper = OPEN + PARAM + value + END
    if not dsml:
        value = value.replace("｜DSML｜", "")
        wrapper = wrapper.replace("｜DSML｜", "")
    test_orphan_chat_boundaries(sizes, prefix + wrapper, prefix, [value])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("with_call", [False, True])
def test_multiline_inline_code_keeps_bare_example_as_content(sizes, width, with_call):
    delimiter = chr(96) * width
    content = "Example: " + delimiter + "\n" + BARE + "\n" + delimiter + "\n"
    test_orphan_chat_boundaries(
        sizes,
        content + (BARE if with_call else ""),
        content,
        ["404"] if with_call else [],
    )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("separator", ["\n\n", "\n \t\n", "\r\n \t\r\n"])
def test_inline_code_delimiters_do_not_pair_across_blank_line(sizes, separator):
    tick = chr(96)
    prefix = "Example: " + tick + "\n"
    suffix = separator + tick + "\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("heading", ["# New section", "   ######\tSection", "##"])
def test_inline_code_delimiters_do_not_pair_across_atx_heading(sizes, heading):
    tick = chr(96)
    prefix = "Example: " + tick + "\n"
    suffix = "\n" + heading + "\n" + tick + "\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize(
    "line", ["#not a heading", "####### too many", "    # indented"]
)
def test_heading_like_prose_does_not_break_inline_code_span(sizes, line):
    tick = chr(96)
    text = "Example: " + tick + "\n" + BARE + "\n" + line + "\n" + tick + "\n"
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "heading",
    ["# New section", "   ######\tSection", "##", "# heading with " + chr(96)],
)
def test_preceding_atx_heading_resets_inline_code_context(sizes, heading):
    tick = chr(96)
    prefix = "Example: " + tick + "\n" + heading + "\n"
    suffix = "\n" + tick + "\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_preceding_heading_like_prose_keeps_inline_code_context(sizes):
    tick = chr(96)
    text = "Example: " + tick + "\n#not a heading\n" + BARE + "\n" + tick + "\n"
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("rule", ["***", "  * * * ", "---", "___", "- \t- -"])
@pytest.mark.parametrize("before", [False, True])
def test_thematic_break_stops_inline_delimiter_pairing(sizes, rule, before):
    tick = chr(96)
    prefix = "Example: " + tick + "\n"
    suffix = "\n" + tick + "\n"
    if before:
        prefix += rule + "\n"
    else:
        suffix = "\n" + rule + suffix
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("line", ["**", "*- *", "*** examples", "    ***"])
def test_thematic_like_prose_keeps_inline_code_span(sizes, line):
    tick = chr(96)
    text = "Example: " + tick + "\n" + BARE + "\n" + line + "\n" + tick + "\n"
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("fence", [chr(96) * 3, "~~~"])
@pytest.mark.parametrize("separator", ["\n", "\r\n"])
def test_inline_delimiter_does_not_pair_inside_later_fence(sizes, fence, separator):
    tick = chr(96)
    prefix = "Example: " + tick + separator
    suffix = separator.join(("", " " + fence + "text", tick, BARE, fence, ""))
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_invalid_backtick_fence_info_does_not_end_inline_span(sizes):
    tick = chr(96)
    text = "Example: " + tick + "\n" + BARE + "\n" + tick * 3 + "bad" + tick + "\n"
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("marker", ["- ", "1. ", "- + "])
@pytest.mark.parametrize("fence", ["~~~", chr(96) * 3])
def test_inline_delimiter_does_not_pair_inside_later_list_fence(sizes, marker, fence):
    tick = chr(96)
    indent = " " * len(marker)
    prefix = "Example: " + tick + "\n"
    suffix = "\n".join(
        ("", marker + fence + "text", indent + tick, indent + BARE, indent + fence, "")
    )
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_later_ordered_list_marker_other_than_one_does_not_interrupt_span(sizes):
    tick = chr(96)
    text = "Example: " + tick + "\n" + BARE + "\n2. ~~~text\n   " + tick + "\n"
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize(
    "items", [("- outer", "  - inner"), ("1. outer", "   - inner")]
)
@pytest.mark.parametrize("fence", ["~~~", chr(96) * 3])
def test_inline_delimiter_does_not_reach_separate_nested_list_fence(
    sizes, items, fence
):
    tick = chr(96)
    indent = " " * (len(items[1]) - len(items[1].lstrip()) + 2)
    prefix = "Example: " + tick + "\n"
    suffix = "\n".join(
        (
            "",
            *items,
            indent + fence + "text",
            indent + tick,
            indent + BARE,
            indent + fence,
            "",
        )
    )
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("marker", ["-", "1. ", "2. text"])
def test_noninterrupting_list_line_does_not_break_inline_span(sizes, marker):
    tick = chr(96)
    text = "Example: " + tick + "\n" + BARE + "\n" + marker + "\n" + tick + "\n"
    test_orphan_chat_boundaries(sizes, text, text, [])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("marker", ["- ", "1. ", "- + "])
@pytest.mark.parametrize("own_inline", [True, False])
def test_entering_list_starts_new_inline_code_context(sizes, marker, own_inline):
    tick = chr(96)
    indent = " " * len(marker)
    prefix = "Example: " + tick + "\n" + marker + "item"
    prefix += (" " + tick if own_inline else "") + "\n" + indent
    suffix = "\n" + indent + tick + "\n"
    text = prefix + BARE + suffix
    test_orphan_chat_boundaries(
        sizes,
        text,
        text if own_inline else prefix + suffix,
        [] if own_inline else ["404"],
    )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("delimiter", [".", ")"])
@pytest.mark.parametrize("before", [True, False])
def test_ordered_list_siblings_have_separate_inline_context(sizes, delimiter, before):
    tick = chr(96)
    first = f"1{delimiter} item " + tick + "\n"
    second = f"2{delimiter} item\n"
    prefix = first + (second if before else "") + "   "
    suffix = "\n" + ("" if before else second) + "   " + tick + "\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE + suffix, prefix + suffix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (3, 11, 1, 36)])
def test_inline_pending_bare_call_keeps_wrapped_wire_index_order(sizes):
    prefix = "Example: " + chr(96) + "\n"
    test_orphan_chat_boundaries(
        sizes, prefix + BARE + "\n" + WRAPPED, prefix + "\n", ["404", "wrapped"]
    )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_html_comment_keeps_bare_example_opaque(sizes):
    content = "<!-- example\n" + chr(96) * 3 + "\n" + BARE + "\n-->\n"
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize(
    "schema", [{"enum": ["404"]}, {"const": "404"}, {"allOf": [{"type": "string"}]}]
)
def test_omitted_string_with_flat_tool_schema(monkeypatch, schema):
    monkeypatch.setitem(
        TOOLS[0]["function"]["parameters"]["properties"], "code", schema
    )
    monkeypatch.setattr(
        __import__(__name__, fromlist=["TOOLS"]), "TOOLS", [TOOLS[0]["function"]]
    )
    test_orphan_chat_boundaries((1, 7), BARE, "", ["404"])


@pytest.mark.parametrize(
    "parameter",
    [
        '<parameter name="code">again</parameter>',
        '<parameter name="unknown">extra</parameter>',
    ],
)
def test_duplicate_and_closed_schema_parameters_stay_text(monkeypatch, parameter):
    monkeypatch.setitem(
        TOOLS[0]["function"]["parameters"], "additionalProperties", False
    )
    text = BARE.removesuffix("</invoke>") + parameter + "</invoke>"
    test_orphan_chat_boundaries((1, 7), text, text, [])


@pytest.mark.parametrize(
    "text",
    [
        '<invoke name="broken\nmore text',
        "Example: " + chr(96) + ' <invoke name="write">',
    ],
)
def test_non_candidate_invoke_prose_is_released_before_flush(text):
    token = request_tools_var.set(TOOLS)
    try:
        result = DeepseekV4ToolParser().extract_tool_calls_streaming([], text, text)
        events = result if isinstance(result, list) else [result] if result else []
        assert "".join(content or "" for content, _, _ in events) == text
        assert not any(name for _, name, _ in events)
    finally:
        request_tools_var.reset(token)


def test_no_tools_keeps_bare_stream_as_content():
    reasons = []
    content, calls = _stream_through_chat(
        "deepseek-v4", chunks(BARE, (1, 7)), tools=None, finish_reasons=reasons
    )
    assert (content, calls, reasons) == (BARE, [], ["stop"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("width", [1, 2])
def test_inline_comment_marker_does_not_hide_next_call(sizes, width):
    delimiter = chr(96) * width
    prefix = "Example: " + delimiter + "<!--" + delimiter + "\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE, prefix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_comment_marker_in_fence_info_does_not_hide_next_call(sizes):
    prefix = "~~~<!--\n" + BARE + "\n~~~\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE, prefix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_real_comment_after_inline_code_stays_opaque(sizes):
    tick = chr(96)
    prefix = "Example: " + tick + "code" + tick + " <!--\n" + BARE + "\n-->\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE, prefix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_heading_inside_html_comment_does_not_delay_comment_close(sizes):
    prefix = "<!--\n" + BARE + "\n# still comment -->\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE, prefix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("marker", ["- ", "1. ", "- + "])
@pytest.mark.parametrize("previous_inline", [True, False])
def test_list_body_opens_html_comment_in_its_own_context(
    sizes, marker, previous_inline
):
    indent = " " * len(marker)
    prefix = "Example: " + chr(96) + "\n" if previous_inline else ""
    content = prefix + marker + "<!--\n" + indent + BARE + "\n" + indent + "-->\n"
    test_orphan_chat_boundaries(sizes, content + BARE, content, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_indented_comment_marker_does_not_hide_real_call(sizes, indent):
    prefix = indent + "<!--\n\n"
    test_orphan_chat_boundaries(sizes, prefix + BARE, prefix, ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
@pytest.mark.parametrize("with_call", [False, True])
def test_rejected_frame_keeps_nested_invoke_opaque(sizes, with_call):
    rejected = (
        '<invoke name="unknown">\n<parameter name="example" string="true">\n'
        + BARE
        + "\n</parameter>\n</invoke>\n"
    )
    test_orphan_chat_boundaries(
        sizes,
        rejected + (BARE if with_call else ""),
        rejected,
        ["404"] if with_call else [],
    )


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,)])
def test_bare_call_checks_required_under_allof(monkeypatch, sizes):
    schema = TOOLS[0]["function"]["parameters"]
    monkeypatch.delitem(schema, "required")
    monkeypatch.setitem(schema, "allOf", [{"allOf": [{"required": ["code"]}]}])
    monkeypatch.setitem(
        schema, "anyOf", [{"required": ["flag"]}, {"required": ["code"]}]
    )
    missing = '<invoke name="write"></invoke>'
    test_orphan_chat_boundaries(sizes, missing, missing, [])
    test_orphan_chat_boundaries(sizes, BARE, "", ["404"])


@pytest.mark.parametrize("sizes", [(1,), (7,), (1024,), (3, 11, 1, 36)])
@pytest.mark.parametrize("name", ["unknown", "write"])
@pytest.mark.parametrize("value", ["<!--", "~~~", chr(96) * 3, chr(96), "# heading"])
def test_rejected_frame_parameter_does_not_change_prose_context(sizes, name, value):
    # The known tool is rejected because its required code field is missing.
    rejected = (
        f'<invoke name="{name}">\n<parameter name="example" string="true">\n'
        + value
        + "\n</parameter>\n</invoke>\n"
    )
    test_orphan_chat_boundaries(sizes, rejected + BARE, rejected, ["404"])
