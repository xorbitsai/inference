# CI: linux
import asyncio
import gc
import json
import tracemalloc

import pytest

from ...utils import ChatModelMixin
from .. import abstract_tool_parser, deepseek_v3_1_tool_parser, invoke_scan
from ..abstract_tool_parser import find_outside_json_string
from ..deepseek_v3_1_tool_parser import DeepseekV3_1ToolParser
from ..deepseek_v3_2_tool_parser import DeepseekV3_2ToolParser
from ..deepseek_v4_tool_parser import DeepseekV4ToolParser
from ..glm5_tool_parser import Glm5ToolParser
from ..kimi_k3_tool_parser import KimiK3ToolParser
from ..minicpm5_tool_parser import MiniCPM5ToolParser
from ..seed_oss_tool_parser import SeedOssToolParser

# Plain text that keeps ending a chunk on "<" or on a longer prefix of a tool
# call tag ("<tool", "<function_calls", "<｜", ...) without ever opening one.
PLAIN_TEXT = (
    "if a < b and b <c then print(a<b); "
    "<tool is not <tool_call, <function_calls is not <function_call>! "
    "<｜ and <｜DSML or <｜tool▁calls are only prefixes."
)

PARSERS = {
    "deepseek-v3.1": (
        DeepseekV3_1ToolParser,
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
        '{"location": "Beijing"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    ),
    "deepseek-v3.2": (
        DeepseekV3_2ToolParser,
        '<｜DSML｜function_calls><｜DSML｜invoke name="get_weather">'
        '<｜DSML｜parameter name="location" string="true">Beijing'
        "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>",
    ),
    "deepseek-v4": (
        DeepseekV4ToolParser,
        '<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather">'
        '<｜DSML｜parameter name="location" string="true">Beijing'
        "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
    ),
    "deepseek-v3.2-plain": (
        DeepseekV3_2ToolParser,
        '<function_calls><invoke name="get_weather">'
        '<parameter name="location" string="true">Beijing'
        "</parameter></invoke></function_calls>",
    ),
    "deepseek-v4-plain": (
        DeepseekV4ToolParser,
        '<tool_calls><invoke name="get_weather">'
        '<parameter name="location" string="true">Beijing'
        "</parameter></invoke></tool_calls>",
    ),
    "glm5": (
        Glm5ToolParser,
        "<tool_call>get_weather<arg_key>location</arg_key>"
        "<arg_value>Beijing</arg_value></tool_call>",
    ),
    "seed-oss": (
        SeedOssToolParser,
        "<seed:tool_call>\n<function=get_weather>\n"
        "<parameter=location>Beijing</parameter>\n</function>\n</seed:tool_call>",
    ),
}


def _stream(parser, chunks):
    """Feed chunks the way ChatModelMixin._post_process_completion_chunk does."""
    previous_texts = [""]
    contents = []
    tool_calls = []
    for delta_text in chunks:
        current_text = previous_texts[-1] + delta_text
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta_text
        )
        previous_texts[-1] = current_text
        if result is None:
            continue
        for content, name, args, *_ in result if isinstance(result, list) else [result]:
            if name is not None:
                tool_calls.append((name, args))
            elif content:
                contents.append(content)
    # The stream is over: what a string cut short at the end hid is complete
    flush = getattr(parser, "flush_streaming_tool_calls", None)
    for content, name, args in flush("".join(previous_texts)) if flush else []:
        if name is not None:
            tool_calls.append((name, args))
        elif content:
            contents.append(content)
    return "".join(contents), tool_calls


def _splits(text):
    yield [text]
    for i in range(1, len(text)):
        yield [text[:i], text[i:]]
    yield list(text)


@pytest.mark.parametrize("parser_name", PARSERS)
def test_streaming_releases_held_text_that_is_not_a_tool_call(parser_name):
    parser_cls, _ = PARSERS[parser_name]
    for chunks in _splits(PLAIN_TEXT):
        content, tool_calls = _stream(parser_cls(), chunks)
        assert content == PLAIN_TEXT, chunks
        assert tool_calls == []


@pytest.mark.parametrize("parser_name", PARSERS)
def test_streaming_keeps_text_before_a_split_tool_call_tag(parser_name):
    parser_cls, tool_call = PARSERS[parser_name]
    prefix = "Checking a < b first. "
    opening_tag = tool_call[: tool_call.index(">") + 1]
    # Each split leaves only part of the opening tag at the end of chunk one,
    # so the parser must hold it back and later decide it is a real tag.
    for split in range(1, len(opening_tag)):
        chunks = [prefix + tool_call[:split], tool_call[split:]]
        content, tool_calls = _stream(parser_cls(), chunks)
        assert content == prefix, chunks
        assert tool_calls == [("get_weather", {"location": "Beijing"})], chunks


@pytest.mark.parametrize("parser_name", PARSERS)
def test_streaming_keeps_text_around_tool_calls(parser_name):
    parser_cls, first = PARSERS[parser_name]
    second = first.replace("Beijing", "Paris")
    text = "A " + first + " B " + second + " C <tag> D"
    expected_calls = [
        ("get_weather", {"location": "Beijing"}),
        ("get_weather", {"location": "Paris"}),
    ]
    for chunks in _splits(text):
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected_calls, chunks
        assert content == "A  B  C <tag> D", chunks


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
def test_streaming_text_may_mention_the_other_format(parser_name):
    parser_cls, tool_call = PARSERS[parser_name]
    wrapper = "function_calls" if parser_name == "deepseek-v3.2" else "tool_calls"
    text = f"{tool_call} Use <{wrapper}> tags next time."
    for chunks in _splits(text):
        content, tool_calls = _stream(parser_cls(), chunks)
        assert content == f" Use <{wrapper}> tags next time.", chunks
        assert len(tool_calls) == 1, chunks


# The marker that closes the tool calls block of each format.
WRAPPER_END = {
    "deepseek-v3.1": "<｜tool▁calls▁end｜>",
    "deepseek-v3.2": "</｜DSML｜function_calls>",
    "deepseek-v4": "</｜DSML｜tool_calls>",
    "deepseek-v3.2-plain": "</function_calls>",
    "deepseek-v4-plain": "</tool_calls>",
}


# The marker that closes a single call of each format.
CALL_END = {
    "deepseek-v3.1": "<｜tool▁call▁end｜>",
    "deepseek-v3.2": "</｜DSML｜invoke>",
    "deepseek-v4": "</｜DSML｜invoke>",
    "deepseek-v3.2-plain": "</invoke>",
    "deepseek-v4-plain": "</invoke>",
}


def _chunks_of(text, size):
    return [text[i : i + size] for i in range(0, len(text), size)]


@pytest.mark.parametrize("parser_name", WRAPPER_END)
def test_streaming_ignores_block_end_marker_inside_an_argument(parser_name):
    parser_cls, tool_call = PARSERS[parser_name]
    marker = WRAPPER_END[parser_name]
    # The marker that closes the call itself, which a wrapper end may follow
    call_end = CALL_END[parser_name]
    for value in (
        f"example = {marker}; print(example)",
        f"example = {call_end}; print(example)",
        f"example = {call_end}{marker}; print(example)",
    ):
        text = "A " + tool_call.replace("Beijing", value) + " B"
        for chunks in [*_splits(text), _chunks_of(text, 17)]:
            content, tool_calls = _stream(parser_cls(), chunks)
            assert tool_calls == [("get_weather", {"location": value})], chunks
            assert content == "A  B", chunks


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("plain", (False, True))
def test_streaming_ignores_end_markers_inside_a_json_argument(parser_name, plain):
    name = parser_name + "-plain" if plain else parser_name
    parser_cls, tool_call = PARSERS[name]
    call_end = CALL_END[name]
    marker = WRAPPER_END[name]
    value = f"example = {call_end}{marker}; print(example)"
    # A JSON value ends at its closing tag outside of its strings
    json_call = tool_call.replace('string="true">Beijing', 'string="false">"VALUE"')
    text = "A " + json_call.replace("VALUE", value) + " B"
    for chunks in [*_splits(text), _chunks_of(text, 17)]:
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == [("get_weather", {"location": value})], chunks
        assert content == "A  B", chunks


def _calls_of(parser, text):
    return [(name, args) for _, name, args in parser.extract_tool_calls(text) if name]


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("plain", (False, True))
def test_a_call_after_malformed_json_is_kept(parser_name, plain):
    name = parser_name + "-plain" if plain else parser_name
    parser_cls, tool_call = PARSERS[name]
    # The string is never closed, so it must not hide the call that follows
    malformed = tool_call.replace('string="true">Beijing', 'string="false">{"a": "b}')
    valid = tool_call.replace("Beijing", "Paris")
    wrapper_start = valid[: valid.index("<", 1)]
    wrapper_end = WRAPPER_END[name]
    text = "A " + malformed.removesuffix(wrapper_end) + valid[len(wrapper_start) :]
    text += " B"
    expected = _calls_of(parser_cls(), text)
    assert [args for _, args in expected] == [
        {"location": '{"a": "b}'},
        {"location": "Paris"},
    ]
    for chunks in [[text], *(_chunks_of(text, n) for n in (1, 3, 8, 17))]:
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected, chunks
        assert content == "A  B", chunks


@pytest.mark.parametrize("second", ("{}", '{"location": "Paris"}'))
def test_a_v3_1_call_after_an_unterminated_string_is_kept(second):
    parser_cls, tool_call = PARSERS["deepseek-v3.1"]
    # The string is never closed. The call after it has no quote at all when
    # its arguments are {}, so nothing shows the string was cut short until
    # the stream is over.
    malformed = tool_call.replace('{"location": "Beijing"}', '{"a": "b}')
    valid = tool_call.replace('{"location": "Beijing"}', second)
    wrapper_start = "<｜tool▁calls▁begin｜>"
    wrapper_end = "<｜tool▁calls▁end｜>"
    text = "A " + malformed.removesuffix(wrapper_end) + valid[len(wrapper_start) :]
    text += " B"
    expected = _calls_of(parser_cls(), text)
    assert expected == [("get_weather", json.loads(second))]
    for chunks in [[text], *(_chunks_of(text, n) for n in (1, 3, 8, 17))]:
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected, chunks
        assert content == "A  B", chunks


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("plain", (False, True))
@pytest.mark.parametrize("after", ("", " B"))
def test_a_call_with_an_odd_quote_in_its_json_value_is_kept(parser_name, plain, after):
    name = parser_name + "-plain" if plain else parser_name
    parser_cls, tool_call = PARSERS[name]
    # Nothing follows the call, so the open string is the end of the output
    wrapper_start = tool_call[: tool_call.index(">") + 1]
    tag = "" if plain else "｜DSML｜"
    call = (
        f'{wrapper_start}<{tag}invoke name="get_weather">'
        f'<{tag}parameter name="location" string="false">27" monitor</{tag}parameter>'
        f'<{tag}parameter name="n" string="false">3</{tag}parameter>'
        f"</{tag}invoke>{WRAPPER_END[name]}"
    )
    text = "A " + call + after
    expected = [("get_weather", {"location": '27" monitor', "n": 3})]
    assert _calls_of(parser_cls(), text) == expected
    for chunks in [[text], *(_chunks_of(text, n) for n in (1, 3, 8, 17))]:
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected, chunks
        assert content == "A " + after, chunks


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("plain", (False, True))
def test_a_quote_after_the_block_does_not_hide_a_call_with_an_odd_quote(
    parser_name, plain
):
    name = parser_name + "-plain" if plain else parser_name
    parser_cls, tool_call = PARSERS[name]
    call = tool_call.replace('string="true">Beijing', 'string="false">27" monitor')
    text = "A " + call + ' then "done'
    expected = [("get_weather", {"location": '27" monitor'})]
    assert _calls_of(parser_cls(), text) == expected
    for chunks in [[text], *(_chunks_of(text, n) for n in (1, 3, 17))]:
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected, chunks
        assert content == 'A  then "done', chunks


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("plain", (False, True))
def test_streaming_and_extraction_agree_on_a_call_with_an_odd_quote(parser_name, plain):
    name = parser_name + "-plain" if plain else parser_name
    parser_cls, tool_call = PARSERS[name]
    wrapper_start = tool_call[: tool_call.index(">") + 1]
    tag = "" if plain else "｜DSML｜"
    # An odd quote in the first value moves the end of the invoke: the second
    # value is read as the text up to its first closing tag, by streaming and
    # by extraction alike, although a string written after it would end later
    text = (
        f"pre {wrapper_start}"
        f'<{tag}invoke name="f0">'
        f'<{tag}parameter name="p0" string="false">27" mon</{tag}parameter>'
        f'<{tag}parameter name="p1" string="false">"x</{tag}parameter>'
        f"</{tag}invoke>"
        f'<{tag}invoke name=\\"z\\">"</{tag}parameter></{tag}invoke>'
        f'<{tag}invoke name="f1">'
        f'<{tag}parameter name="p0" string="false">"q"</{tag}parameter>'
        f"</{tag}invoke>{WRAPPER_END[name]} post"
    )
    expected = [
        ("f0", {"p0": '27" mon', "p1": '"x'}),
        ("f1", {"p0": "q"}),
    ]
    assert _calls_of(parser_cls(), text) == expected
    for chunks in (_chunks_of(text, 1), _chunks_of(text, 8), [text]):
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected, [len(chunk) for chunk in chunks][:2]
        assert content == "pre  post", [len(chunk) for chunk in chunks][:2]


# A JSON value that holds the markers that close a call and open the next one
LITERAL_CALL_BOUNDARY = {
    "deepseek-v3.1": (
        "escaped fixture <｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        "<｜tool▁call▁begin｜>example<｜tool▁sep｜> literal tail"
    ),
    "deepseek-v3.2": (
        "escaped fixture </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"
        '<｜DSML｜invoke name="example"> literal tail'
    ),
    "deepseek-v4": (
        "escaped fixture </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
        '<｜DSML｜invoke name="example"> literal tail'
    ),
    "deepseek-v3.2-plain": (
        "escaped fixture </parameter></invoke></function_calls>"
        '<invoke name="example"> literal tail'
    ),
    "deepseek-v4-plain": (
        "escaped fixture </parameter></invoke></tool_calls>"
        '<invoke name="example"> literal tail'
    ),
}


def _json_call(name, value):
    parser_cls, tool_call = PARSERS[name]
    encoded = json.dumps(value, ensure_ascii=False)
    if name == "deepseek-v3.1":
        return tool_call.replace(
            '{"location": "Beijing"}', '{"location": ' + encoded + "}"
        )
    return tool_call.replace('string="true">Beijing', 'string="false">' + encoded)


@pytest.mark.parametrize("parser_name", LITERAL_CALL_BOUNDARY)
def test_a_valid_json_string_keeps_call_boundary_markers(parser_name):
    parser_cls, _ = PARSERS[parser_name]
    values = [LITERAL_CALL_BOUNDARY[parser_name]]
    if parser_name == "deepseek-v3.1":
        # The call begin token without a separator after the function name
        values.append(values[0].replace("<｜tool▁sep｜>", " "))
    for value in values:
        text = "A " + _json_call(parser_name, value) + " B"
        expected = [("get_weather", {"location": value})]
        assert _calls_of(parser_cls(), text) == expected
        for chunks in [*_splits(text), _chunks_of(text, 17)]:
            content, tool_calls = _stream(parser_cls(), chunks)
            assert tool_calls == expected, chunks
            assert content == "A  B", chunks


@pytest.mark.parametrize("parser_name", LITERAL_CALL_BOUNDARY)
def test_a_valid_json_string_keeps_boundary_markers_before_a_second_call(parser_name):
    parser_cls, _ = PARSERS[parser_name]
    value = LITERAL_CALL_BOUNDARY[parser_name]
    first = _json_call(parser_name, value)
    second = PARSERS[parser_name][1].replace("Beijing", "Paris")
    text = "A " + first + " B " + second + " C"
    expected = [
        ("get_weather", {"location": value}),
        ("get_weather", {"location": "Paris"}),
    ]
    assert _calls_of(parser_cls(), text) == expected
    for chunks in [_chunks_of(text, 1), _chunks_of(text, 17), [text]]:
        content, tool_calls = _stream(parser_cls(), chunks)
        assert tool_calls == expected, chunks
        assert content == "A  B  C", chunks


def test_find_outside_json_string():
    marker = "<end>"
    # Only a marker outside of a string counts
    assert find_outside_json_string('{"a": "<end>"}<end>', marker, 0) == 14
    assert find_outside_json_string('{"a": "\\"<end>"}<end>', marker, 0) == 16
    # A string that is still open hides the rest of the text
    assert find_outside_json_string('{"a": "x<end>', marker, 0) == -1
    # ... unless the text is complete: then it was cut short
    assert find_outside_json_string('{"a": "x<end>', marker, 0, final=True) == 8
    assert find_outside_json_string("no marker at all", marker, 0) == -1
    # A string cut short by the start of a following call: its closing quote
    # is one of the next call's, and what follows it is not JSON
    text = '{"a": "x<end><call>{"b": 1}<end>'
    assert find_outside_json_string(text, marker, 0, "<call>") == 8
    # ... while the call start still inside the open string is not decided yet
    assert find_outside_json_string('{"a": "x<end><call>{', marker, 0, "<call>") == -1
    # A closed string that holds the marker is kept whole, also when it holds
    # the start of a call, and whatever follows its closing quote
    assert find_outside_json_string('{"a": "x<end>"}<end>', marker, 0, "<call>") == 15
    text = '"x<end><call>y"<end>'
    assert find_outside_json_string(text, marker, 0, "<call>") == 15
    assert find_outside_json_string(text[:-3], marker, 0, "<call>") == -1
    assert (
        find_outside_json_string('{"a": "x<end><call>y"}<end>', marker, 0, "<call>")
        == 22
    )
    # A value that ends after its closed string keeps the marker in the string
    # also when the text is complete: nothing is left to close it
    for closed in ('"x<end>"', '{"a": "x<end>"', '{"a": "x<end>"}', '["x<end>", 1'):
        assert find_outside_json_string(closed, marker, 0, "<call>", True) == -1
    # ... while text that is not a JSON value was cut short by an odd quote
    assert find_outside_json_string('27" x<end> y"', marker, 0, "<call>", True) == 5


class _Counter:
    """Count the JSON string reads and boundary searches of a streaming parse."""

    def __init__(self, monkeypatch):
        self.string_reads = 0
        self.string_chars = 0
        self.searches = 0
        pattern = abstract_tool_parser._JSON_STRING_BODY
        search = abstract_tool_parser.find_outside_json_string

        class CountingPattern:
            def match(_, text, start):
                self.string_reads += 1
                match = pattern.match(text, start)
                self.string_chars += (match.end() if match else len(text)) - start + 1
                return match

        def counting_search(*args, **kwargs):
            self.searches += 1
            return search(*args, **kwargs)

        monkeypatch.setattr(
            abstract_tool_parser, "_JSON_STRING_BODY", CountingPattern()
        )
        for module in (
            abstract_tool_parser,
            invoke_scan,
            deepseek_v3_1_tool_parser,
        ):
            monkeypatch.setattr(
                module, "find_outside_json_string", counting_search, raising=False
            )


@pytest.mark.parametrize("name", ["deepseek-v3.1", "deepseek-v4"])
@pytest.mark.parametrize(
    "shape", ("long string", "many strings", "marker", "two calls", "many calls")
)
def test_a_growing_json_argument_is_not_rescanned_on_every_delta(
    name, shape, monkeypatch
):
    parser_cls, tool_call = PARSERS[name]
    if shape == "long string":
        value = "".join(chr(97 + i % 26) + " " for i in range(16384))
    else:
        # Thousands of short strings, as in a JSON array of words
        value = ["word" + str(i % 10) for i in range(4000)]
        if shape == "marker":
            marker = (
                CALL_END[name] if name == "deepseek-v3.1" else "</｜DSML｜parameter>"
            )
            value[0] = "x" + marker + "y"
    text = _json_call_text(name, tool_call, value)
    expected = [("get_weather", {"location": value})]
    if shape == "two calls":
        # A long second call, read next to the big first one on every delta
        text += tool_call.replace("Beijing", "z" * 6000)
        expected.append(("get_weather", {"location": "z" * 6000}))
    if shape == "many calls":
        # Many small JSON calls, each read once they are complete
        text = ""
        expected = []
        for i in range(100):
            small = _json_call_text(name, tool_call, f"city {i}")
            text += small
            expected.append(("get_weather", {"location": f"city {i}"}))
    counter = _Counter(monkeypatch)
    chunks = _chunks_of(text, 8)
    content, tool_calls = _stream(parser_cls(), chunks)
    assert tool_calls == expected
    assert not content
    # Reading the whole value again on each delta reads each string hundreds of
    # times and searches every complete call again on every delta
    strings = 4000 if shape in ("many strings", "marker", "two calls") else 0
    assert counter.string_reads <= 10 * strings + 20 * len(expected)
    assert counter.searches <= 3 * len(chunks), counter.searches


def _json_call_text(name, tool_call, value):
    encoded = json.dumps(value)
    if name == "deepseek-v3.1":
        return tool_call.replace(
            '{"location": "Beijing"}', '{"location": ' + encoded + "}"
        )
    return tool_call.replace('string="true">Beijing', 'string="false">' + encoded)


def _stream_together(parser, texts, size):
    """Feed the texts to one parser in turn, one delta of each at a time."""
    histories = [[""] for _ in texts]
    seen = [[] for _ in texts]
    for offset in range(0, max(map(len, texts)), size):
        for index, text in enumerate(texts):
            delta = text[offset : offset + size]
            if not delta:
                continue
            current = histories[index][-1] + delta
            result = parser.extract_tool_calls_streaming(
                histories[index], current, delta
            )
            histories[index][-1] = current
            if result is None:
                continue
            for _, name, args, *_ in result if isinstance(result, list) else [result]:
                if name:
                    seen[index].append(args)
    return seen


def _calls_with_cities(name, tool_call, index, steps):
    """
    A text of ``steps`` JSON calls and the arguments it holds. The city of each
    call has six letters whichever ``index`` and step it is made for, so texts
    of different ``index`` have the same length at every point.
    """
    text = "A "
    expected = []
    for step in range(steps):
        city = "".join(chr(97 + index // 26**k % 26) for k in range(3)) + "".join(
            chr(97 + (step * 3 + k) % 26) for k in range(3)
        )
        text += _json_call_text(name, tool_call, city) + " "
        expected.append({"location": city})
    return text, expected


@pytest.mark.parametrize(
    "parser_name", ["deepseek-v3.1", "deepseek-v3.2", "deepseek-v4"]
)
@pytest.mark.parametrize("streams", ("two", "twins", "many"))
def test_streams_that_share_a_parser_do_not_share_progress(
    parser_name, streams, monkeypatch
):
    parser_cls, tool_call = PARSERS[parser_name]
    # Streams of one parser fed in turn, one delta of each at a time, with
    # texts of the same length at every step. "twins" have the same text, and
    # "many" are more streams than the progress of a parser can hold at once
    # in one place. Each delta is read against the progress of its own stream
    # only, so a stream reads as little as it would alone.
    count = 70 if streams == "many" else 2
    texts = [
        _calls_with_cities(
            parser_name,
            tool_call,
            0 if streams == "twins" else index,
            10 if streams == "many" else 24,
        )
        for index in range(count)
    ]
    assert len({len(text) for text, _ in texts}) == 1
    assert len({text for text, _ in texts}) == (1 if streams == "twins" else count)

    counter = _Counter(monkeypatch)
    for text, expected in texts:
        assert _stream_together(parser_cls(), [text], 5) == [expected]
    reads_alone, searches_alone = counter.string_reads, counter.searches

    counter.string_reads = counter.searches = 0
    seen = _stream_together(parser_cls(), [text for text, _ in texts], 5)
    assert seen == [expected for _, expected in texts]
    # Progress lost to another stream is read again from the start, which
    # reads the calls already complete on every delta
    assert counter.string_reads <= 1.1 * reads_alone + 20
    assert counter.searches <= 1.1 * searches_alone + 20


def _save(progress, kind, text, value, length=0):
    """Save ``value`` as the progress of ``text``, read as a stream does."""
    progress.save(kind, progress.prefix(text, length), text, value)


def _take(progress, kind, text, length):
    return progress.take(kind, progress.prefix(text, length))


def test_stream_progress_keeps_the_entries_of_streams_it_cannot_tell_apart():
    progress = abstract_tool_parser._StreamProgress()
    # Same length and same last characters, different text
    first, second = "a" + "t" * 40, "b" + "t" * 40
    _save(progress, "kind", first, 1)
    _save(progress, "kind", second, 2)
    assert _take(progress, "kind", "c" + "t" * 40 + "x", len(first)) is None
    assert _take(progress, "kind", second + "x", len(second)) == 2
    assert _take(progress, "kind", first + "x", len(first)) == 1
    # A stream with the same text finds the entry that was just used
    assert _take(progress, "kind", first + "y", len(first)) == 1
    # What was taken is not found again by a text that does not extend it
    assert _take(progress, "kind", "d" + "t" * 40 + "x", len(first)) is None


def test_stream_progress_keeps_the_kinds_of_one_text_apart():
    progress = abstract_tool_parser._StreamProgress()
    _save(progress, "blocks", "text", 1)
    _save(progress, "calls", "text", 2)
    assert _take(progress, "calls", "text and more", 4) == 2
    assert _take(progress, "blocks", "text and more", 4) == 1
    assert _take(progress, "other", "text and more", 4) is None


def test_stream_progress_keeps_the_latest_entries_of_many_streams():
    progress = abstract_tool_parser._StreamProgress()
    limit = progress.LIMIT
    texts = [f"{index:06d}" + "t" * index for index in range(limit + 50)]
    for index, text in enumerate(texts):
        _save(progress, "kind", text, index)
    assert len(progress._saved) == limit
    assert _take(progress, "kind", texts[0] + "x", len(texts[0])) is None
    for index in range(50, limit + 50):
        assert _take(progress, "kind", texts[index] + "x", len(texts[index])) == index


@pytest.mark.parametrize(
    "text", ["", "plain text", "｜DSML｜ \u00e9 \U0001f600", "a\ud800b"]
)
def test_the_digest_of_a_text_is_the_same_read_at_once_or_piece_by_piece(text):
    progress = abstract_tool_parser._StreamProgress()
    for length in range(len(text) + 1):
        prefix = abstract_tool_parser._Prefix(text, length)
        whole = abstract_tool_parser._Prefix(text, len(text))
        assert prefix.extended(text) == whole.key()
        for end in range(length, len(text) + 1):
            part = abstract_tool_parser._Prefix(text[:end], length)
            assert (
                part.extended(text[:end])
                == abstract_tool_parser._Prefix(text[:end], end).key()
            )
    # Progress saved at one length is found by a delta that extends it
    for length in range(len(text)):
        _save(progress, "kind", text[:length], length)
        assert _take(progress, "kind", text, length) == length


def test_stream_progress_forgets_a_stream_that_finished():
    progress = abstract_tool_parser._StreamProgress()
    finished, other = "finished " * 50, "other " * 50
    for text in (finished, other):
        _save(progress, "blocks", text, 1)
        _save(progress, "calls", text, 2)
        assert _take(progress, "calls", text + "x", len(text)) == 2
    progress.drop(finished)
    assert _take(progress, "blocks", finished + "x", len(finished)) is None
    # What was used stays, for a stream with the same text that ends after it
    assert _take(progress, "calls", finished + "x", len(finished)) == 2
    # The stream that is still being read keeps what it saved
    assert _take(progress, "blocks", other + "x", len(other)) == 1
    assert _take(progress, "calls", other + "x", len(other)) == 2


@pytest.mark.parametrize(
    "parser_name", ["deepseek-v3.1", "deepseek-v3.2", "deepseek-v4"]
)
def test_finished_streams_do_not_keep_their_text(parser_name):
    parser_cls, tool_call = PARSERS[parser_name]
    parser = parser_cls()
    size = 100_000

    def finish_stream(index):
        # Every stream has a text of its own, as the text of a request has
        value = ("word %d " % index) * (size // 8)
        text = "A " + _json_call_text(parser_name, tool_call, value) + " B"
        content, tool_calls = _stream(parser, _chunks_of(text, 5000))
        assert content == "A  B"
        assert tool_calls == [("get_weather", {"location": value})]
        return len(text)

    finish_stream(0)
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        total = sum(finish_stream(index) for index in range(1, 21))
        gc.collect()
        kept = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    # Twenty streams of a text of 100 thousand characters each: what the
    # parser keeps does not grow with the size of the text
    assert total > 1_000_000
    assert kept < total // 20, (kept, total)
    # Nothing is left for the streams that finished, and what was used a
    # moment ago is a few numbers and digests
    progress = parser._progress
    assert not progress._saved
    assert len(progress._used) <= progress.USED


@pytest.mark.parametrize(
    "parser_name", ["deepseek-v3.1", "deepseek-v3.2", "deepseek-v4"]
)
def test_a_call_whose_end_has_not_arrived_is_not_read(parser_name, monkeypatch):
    parser_cls, tool_call = PARSERS[parser_name]
    value = "word " * 3000
    text = _json_call_text(parser_name, tool_call, value)
    # Everything before the end of the call: it cannot be complete, so the
    # deltas of a call that is still open are not read for its boundary
    open_call = text[: text.index(CALL_END[parser_name])]
    counter = _Counter(monkeypatch)
    seen = _stream_together(parser_cls(), [open_call], 8)
    assert seen == [[]]
    assert (counter.searches, counter.string_reads) == (0, 0)


FORMATS = (
    "deepseek-v3.1",
    "deepseek-v3.2",
    "deepseek-v4",
    "deepseek-v3.2-plain",
    "deepseek-v4-plain",
)


def _stream_through_chat(
    parser_name, chunks, tools=None, finish="stop", finish_reasons=None, last=""
):
    """
    Stream ``chunks`` through ChatModelMixin and return the concatenated
    ``delta.content`` and the arguments of each tool call index, then send an
    chunk that ends the stream with ``finish`` (empty, or holding ``last``).
    The finish reasons of the output choices are appended to ``finish_reasons``
    when it is given.
    """
    model = ChatModelMixin()
    model.tool_parser = PARSERS[parser_name][0]()
    history, state = [""], {}
    content, calls = "", {}
    for text, reason in [(chunk, None) for chunk in chunks] + [(last, finish)]:
        chunk = {
            "id": "fixture",
            "model": "fixture",
            "choices": [
                {"index": 0, "delta": {"content": text}, "finish_reason": reason}
            ],
        }
        out = model._post_process_completion_chunk(
            None,
            "fixture",
            chunk,
            previous_texts=history,
            tool_call_state=state,
            tools=tools,
        )
        for choice in out["choices"] if out else ():
            content += choice["delta"].get("content") or ""
            if finish_reasons is not None and choice.get("finish_reason"):
                finish_reasons.append(choice["finish_reason"])
            for call in choice["delta"].get("tool_calls") or ():
                function = call["function"]
                name, arguments = calls.setdefault(call["index"], ["", ""])
                calls[call["index"]][0] = function.get("name") or name
                calls[call["index"]][1] = arguments + (function.get("arguments") or "")
    return content, list(calls.values())


def _valid_calls(calls):
    valid = []
    for name, arguments in calls:
        try:
            valid.append((name, json.loads(arguments)))
        except ValueError:
            pass
    return valid


def _cut_short_call(parser_name):
    """A call whose argument has an unmatched quote, and what it is read as."""
    tool_call = PARSERS[parser_name][1]
    if parser_name == "deepseek-v3.1":
        return tool_call.replace('{"location": "Beijing"}', '{"location": "b}'), None
    cut = tool_call.replace('string="true">Beijing', 'string="false">27" monitor')
    return cut, ("get_weather", {"location": '27" monitor'})


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
def test_text_between_blocks_is_released_when_a_cut_short_block_closes_late(
    parser_name, size
):
    cut, read_as = _cut_short_call(parser_name)
    valid = PARSERS[parser_name][1].replace("Beijing", "Paris")
    text = "before " + cut + " between " + valid + " after"
    chunks = [text] if size is None else _chunks_of(text, size)
    content, calls = _stream_through_chat(parser_name, chunks)
    assert content == "before  between  after"
    expected = [("get_weather", {"location": "Paris"})]
    assert _valid_calls(calls) == ([read_as] if read_as else []) + expected


@pytest.mark.parametrize("size", (1, 17, None))
def test_text_between_blocks_is_released_when_the_stream_ends_in_the_first(size):
    parser_name = "deepseek-v3.1"
    cut, _ = _cut_short_call(parser_name)
    valid = PARSERS[parser_name][1].replace('{"location": "Beijing"}', "{}")
    text = "before " + cut + " between " + valid + " after"
    chunks = [text] if size is None else _chunks_of(text, size)
    content, calls = _stream_through_chat(parser_name, chunks)
    assert content == "before  between  after"
    assert _valid_calls(calls) == [("get_weather", {})]


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
def test_a_partial_marker_after_the_last_block_is_released_at_the_end(
    parser_name, size
):
    text = PARSERS[parser_name][1] + " value <"
    chunks = [text] if size is None else _chunks_of(text, size)
    content, calls = _stream_through_chat(parser_name, chunks)
    assert content == " value <"
    assert _valid_calls(calls) == [("get_weather", {"location": "Beijing"})]


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
def test_a_partial_marker_in_text_without_a_block_is_released_at_the_end(
    parser_name, size
):
    text = "if a <"
    chunks = [text] if size is None else _chunks_of(text, size)
    content, calls = _stream_through_chat(parser_name, chunks)
    assert content == text
    assert calls == []


@pytest.mark.parametrize("parser_name", FORMATS)
def test_text_between_blocks_is_released_with_the_tools_of_the_request(parser_name):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    cut, _ = _cut_short_call(parser_name)
    valid = PARSERS[parser_name][1].replace("Beijing", "Paris")
    text = "before " + cut + " between " + valid + " after"
    content, calls = _stream_through_chat(parser_name, _chunks_of(text, 17), tools)
    assert content == "before  between  after"
    assert _valid_calls(calls)[-1] == ("get_weather", {"location": "Paris"})


def _send(model, request, delta, finish=None, tools=None):
    """Send one chunk of a request through ``model`` and return its content."""
    history, state = request
    chunk = {
        "id": "fixture",
        "model": "fixture",
        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": finish}],
    }
    out = model._post_process_completion_chunk(
        None,
        "fixture",
        chunk,
        previous_texts=history,
        tool_call_state=state,
        tools=tools,
    )
    choices = out["choices"] if out else ()
    return "".join(choice["delta"].get("content") or "" for choice in choices)


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17))
@pytest.mark.parametrize("staggered", (False, True))
def test_identical_streams_on_one_parser_both_release_the_held_text(
    parser_name, size, staggered
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    cut, _ = _cut_short_call(parser_name)
    # The block stays open until the end of the stream, so only the flush of
    # each stream can release the text after it
    text = "before " + cut + " after"
    parser = PARSERS[parser_name][0]()
    models = []
    for _ in range(3):
        model = ChatModelMixin()
        model.tool_parser = parser
        models.append(model)
    requests = [([""], {}) for _ in models]
    contents = ["", ""]
    for delta in _chunks_of(text, size):
        for index in range(2):
            contents[index] += _send(models[index], requests[index], delta, None, tools)
    if staggered:
        # The first request finishes, and a third one then streams a valid
        # call and more deltas than the parser keeps progress for
        contents[0] += _send(models[0], requests[0], "", "stop", tools)
        other = PARSERS[parser_name][1].replace("Beijing", "Paris") + "x" * 80
        for delta in _chunks_of(other, 1):
            _send(models[2], requests[2], delta, None, tools)
        contents[1] += _send(models[1], requests[1], "", "stop", tools)
    else:
        for index in range(2):
            contents[index] += _send(models[index], requests[index], "", "stop", tools)
    assert contents == ["before  after"] * 2


# What the output may end with after the closed string: nothing, or a cut inside
# a number or a literal that continues the array
CUTS_AFTER_THE_STRING = ("", ", 1.", ", -", ", tr", ", nul", ", 12e")


def _call_cut_after_a_json_string(parser_name, value, tail=""):
    """
    The start of a call whose argument is the complete JSON string ``value``,
    and nothing after it but ``tail``: the closing tags never arrive. With a
    ``tail`` the string is the first item of an array that ``tail`` continues.
    """
    encoded = json.dumps(value, ensure_ascii=False)
    encoded = "[" + encoded + tail if tail else encoded
    if parser_name == "deepseek-v3.1":
        return (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
            '{"location": ' + encoded
        )
    tool_call = PARSERS[parser_name][1]
    head = tool_call.split('string="true">')[0]
    return head + 'string="false">' + encoded


def _literal_end_markers(parser_name):
    """The markers that end the parameter, the call and the block, then text."""
    if parser_name == "deepseek-v3.1":
        return CALL_END[parser_name] + WRAPPER_END[parser_name] + " HELLO"
    plain = parser_name.endswith("-plain")
    parameter = "</parameter>" if plain else "</｜DSML｜parameter>"
    return parameter + CALL_END[parser_name] + WRAPPER_END[parser_name] + " HELLO"


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("finish_chunk", (True, False))
@pytest.mark.parametrize("use_tools", (False, True))
@pytest.mark.parametrize("tail", CUTS_AFTER_THE_STRING)
def test_end_markers_in_a_closed_json_string_stay_out_of_content_at_the_limit(
    parser_name, size, finish_chunk, use_tools, tail
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    value = "escaped fixture " + _literal_end_markers(parser_name)
    text = "A " + _call_cut_after_a_json_string(parser_name, value, tail)
    chunks = [text] if size is None else _chunks_of(text, size)
    if not finish_chunk:
        chunks, last = chunks[:-1], chunks[-1]
    else:
        last = ""
    content, calls = _stream_through_chat(
        parser_name,
        chunks,
        tools if use_tools else None,
        finish="length",
        last=last,
    )
    assert content == "A "
    assert "HELLO" not in content
    assert _valid_calls(calls) == []


def _call_start_with_raw_value(parser_name, raw):
    """The start of a call whose argument is ``raw``, written as it is."""
    if parser_name == "deepseek-v3.1":
        return (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
            '{"location": ' + raw
        )
    head = PARSERS[parser_name][1].split('string="true">')[0]
    return head + 'string="false">' + raw


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("finish_chunk", (True, False))
@pytest.mark.parametrize("use_tools", (False, True))
def test_end_markers_in_a_closed_string_stay_skipped_when_a_second_string_is_open(
    parser_name, size, finish_chunk, use_tools
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    markers = _literal_end_markers(parser_name)
    # The first string is closed and holds the end markers. The output ends
    # inside the second string, which holds them too.
    raw = '["first ' + markers + '", "second ' + markers
    text = "A " + _call_start_with_raw_value(parser_name, raw)
    chunks = [text] if size is None else _chunks_of(text, size)
    last = ""
    if not finish_chunk:
        chunks, last = chunks[:-1], chunks[-1]
    reasons = []
    content, calls = _stream_through_chat(
        parser_name,
        chunks,
        tools if use_tools else None,
        finish="length",
        finish_reasons=reasons,
        last=last,
    )
    assert content == "A "
    assert "HELLO" not in content
    assert reasons == ["length"]
    assert _valid_calls(calls) == []


BOTH_FORMATS = (
    "deepseek-v3.2",
    "deepseek-v4",
    "deepseek-v3.2-plain",
    "deepseek-v4-plain",
)


def _other_start_tag(parser_name):
    """The tag that opens a tool calls block in the other format."""
    wrapper = "function_calls" if "v3.2" in parser_name else "tool_calls"
    return (
        f"<{wrapper}>" if not parser_name.endswith("-plain") else f"<｜DSML｜{wrapper}>"
    )


@pytest.mark.parametrize("parser_name", BOTH_FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("use_tools", (False, True))
def test_the_format_of_the_tool_block_is_kept_when_text_names_the_other_one(
    parser_name, size, use_tools
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    other = _other_start_tag(parser_name)
    call = PARSERS[parser_name][1]
    cases = {
        # the other format's tag in the text after the block
        "prose": (
            "A " + call + " B " + other + " is the other format",
            "A  B " + other + " is the other format",
            "Beijing",
        ),
        # ... and in an argument of the call
        "argument": (
            "A " + _json_call(parser_name, "x " + other + " y") + " B",
            "A  B",
            "x " + other + " y",
        ),
        # ... and in text before the block
        "before": (
            "Use " + other + " tags. " + call + " B",
            "Use " + other + " tags.  B",
            "Beijing",
        ),
    }
    for case, (text, content, location) in cases.items():
        chunks = [text] if size is None else _chunks_of(text, size)
        got, calls = _stream_through_chat(
            parser_name, chunks, tools if use_tools else None
        )
        assert got == content, case
        assert _valid_calls(calls) == [("get_weather", {"location": location})], case
        # ... and the same call is read from the complete output
        parser = PARSERS[parser_name][0]()
        assert _calls_of(parser, text) == [("get_weather", {"location": location})]


@pytest.mark.parametrize("parser_name", BOTH_FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
def test_a_tag_with_no_call_after_it_is_text_when_streamed_and_extracted(
    parser_name, size
):
    own = "<function_calls>" if "v3.2" in parser_name else "<tool_calls>"
    if not parser_name.endswith("-plain"):
        own = own.replace("<", "<｜DSML｜")
    text = "Use " + own + " tags. " + PARSERS[parser_name][1] + " B"
    chunks = [text] if size is None else _chunks_of(text, size)
    streamed, calls = _stream_through_chat(parser_name, chunks)
    extracted = PARSERS[parser_name][0]().extract_tool_calls(text)
    contents = "".join(content or "" for content, name, _ in extracted if not name)
    assert streamed == contents == "Use " + own + " tags.  B"
    assert _valid_calls(calls) == [("get_weather", {"location": "Beijing"})]


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("use_tools", (False, True))
def test_a_start_tag_at_the_end_of_the_output_is_text_when_streamed_and_extracted(
    parser_name, size, use_tools
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    call = PARSERS[parser_name][1]
    start_tag = call[: call.index(">") + 1]
    if parser_name == "deepseek-v3.1":
        start_tag = call.split("<｜tool▁call▁begin｜>")[0]
    # A call, text, then a tag that opens a block but is never followed by one
    text = "A " + call + " B " + start_tag
    chunks = [text] if size is None else _chunks_of(text, size)
    streamed, calls = _stream_through_chat(
        parser_name, chunks, tools if use_tools else None
    )
    assert streamed == "A  B " + start_tag
    assert _valid_calls(calls) == [("get_weather", {"location": "Beijing"})]
    extracted = PARSERS[parser_name][0]().extract_tool_calls(text)
    contents = "".join(content or "" for content, name, _ in extracted if not name)
    assert contents == streamed
    assert _calls_of(PARSERS[parser_name][0](), text) == [
        ("get_weather", {"location": "Beijing"})
    ]


@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("finish", ("stop", "length"))
@pytest.mark.parametrize("use_tools", (False, True))
def test_a_v3_1_call_without_a_call_begin_token_is_not_released_as_content(
    size, finish, use_tools
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    # The wrapper is followed by the name and the separator, and the closing
    # tag of the wrapper never arrives
    text = (
        'A <｜tool▁calls▁begin｜>get_weather<｜tool▁sep｜>{"location": "Beijing"}'
        "<｜tool▁call▁end｜>"
    )
    chunks = [text] if size is None else _chunks_of(text, size)
    content, calls = _stream_through_chat(
        "deepseek-v3.1", chunks, tools if use_tools else None, finish=finish
    )
    assert content == "A "
    assert _valid_calls(calls) == [("get_weather", {"location": "Beijing"})]
    extracted = DeepseekV3_1ToolParser().extract_tool_calls(text)
    assert "".join(c or "" for c, name, _ in extracted if not name) == "A "


@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("use_tools", (False, True))
def test_a_v3_1_call_cut_before_its_separator_stays_out_of_content_at_the_limit(
    size, use_tools
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    text = "A <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_wea"
    chunks = [text] if size is None else _chunks_of(text, size)
    reasons = []
    content, calls = _stream_through_chat(
        "deepseek-v3.1",
        chunks,
        tools if use_tools else None,
        finish="length",
        finish_reasons=reasons,
    )
    assert content == "A "
    assert reasons == ["length"]
    assert _valid_calls(calls) == []


@pytest.mark.parametrize("parser_name", ["deepseek-v3.1", "deepseek-v4"])
def test_a_request_does_not_hash_the_text_it_streamed_again_on_every_delta(
    parser_name, monkeypatch
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    hashed = []
    encode = abstract_tool_parser._encode
    monkeypatch.setattr(
        abstract_tool_parser,
        "_encode",
        lambda text: hashed.append(len(text)) or encode(text),
    )
    text = _json_call(parser_name, "x" * 20000)
    content, calls = _stream_through_chat(parser_name, _chunks_of(text, 16), tools)
    assert _valid_calls(calls) == [("get_weather", {"location": "x" * 20000})]
    # Each character is hashed a few times (once for each reader), not once for
    # every delta that follows it
    assert sum(hashed) < 8 * len(text)


def _block_start_tag(parser_name):
    """The tag that opens the block of calls, and the start of the call in it."""
    call = PARSERS[parser_name][1]
    if parser_name == "deepseek-v3.1":
        return call.split("<｜tool▁call▁begin｜>")[0], "<｜tool▁call▁begin｜>"
    wrapper = call[: call.index(">") + 1]
    first = call[len(wrapper) :]
    return wrapper, first[: first.index(" ")]


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("use_tools", (False, True))
@pytest.mark.parametrize("finish_chunk", (True, False))
@pytest.mark.parametrize("cut", (0, 1, 5, -1))
def test_a_partial_call_start_after_a_wrapper_stays_out_of_content_at_the_limit(
    parser_name, size, use_tools, finish_chunk, cut
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    wrapper, call_start = _block_start_tag(parser_name)
    # The output ends inside the start of the first call (cut == -1: just
    # before its last character, cut == 0: right after the wrapper)
    partial = call_start[: len(call_start) - 1 if cut == -1 else cut]
    text = "A " + wrapper + partial
    chunks = [text] if size is None else _chunks_of(text, size)
    last = ""
    if not finish_chunk:
        chunks, last = chunks[:-1], chunks[-1]
    reasons = []
    content, calls = _stream_through_chat(
        parser_name,
        chunks,
        tools if use_tools else None,
        finish="length",
        finish_reasons=reasons,
        last=last,
    )
    assert content == "A "
    assert reasons == ["length"]
    assert _valid_calls(calls) == []


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("use_tools", (False, True))
@pytest.mark.parametrize("cut", (0, 1, -1))
def test_a_wrapper_with_no_call_after_it_is_text_when_the_stream_stops(
    parser_name, size, use_tools, cut
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    wrapper, call_start = _block_start_tag(parser_name)
    partial = call_start[: len(call_start) - 1 if cut == -1 else cut]
    text = "A " + wrapper + partial
    chunks = [text] if size is None else _chunks_of(text, size)
    content, calls = _stream_through_chat(
        parser_name, chunks, tools if use_tools else None, finish="stop"
    )
    assert content == text
    assert _valid_calls(calls) == []


@pytest.mark.parametrize("parser_name", FORMATS)
@pytest.mark.parametrize("size", (1, 17, None))
@pytest.mark.parametrize("use_tools", (False, True))
@pytest.mark.parametrize("finish_chunk", (True, False))
@pytest.mark.parametrize("shape", ("first", "second"))
def test_end_markers_in_the_first_open_json_string_stay_out_of_content_at_the_limit(
    parser_name, size, use_tools, finish_chunk, shape
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    # The output ends inside a string that is valid JSON so far and that holds
    # the markers that would end the parameter, the call and the block
    raw = '"echo ' if shape == "first" else '["clean", "echo '
    text = (
        "A "
        + _call_start_with_raw_value(parser_name, raw)
        + _literal_end_markers(parser_name)
    )
    chunks = [text] if size is None else _chunks_of(text, size)
    last = ""
    if not finish_chunk:
        chunks, last = chunks[:-1], chunks[-1]
    reasons = []
    content, calls = _stream_through_chat(
        parser_name,
        chunks,
        tools if use_tools else None,
        finish="length",
        finish_reasons=reasons,
        last=last,
    )
    assert content == "A "
    assert reasons == ["length"]
    assert _valid_calls(calls) == []
    assert not any(args for _, args in calls if args.strip() == '{"location": "echo ')


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("plain", (False, True))
@pytest.mark.parametrize("finish", ("stop", "length"))
def test_a_call_after_malformed_json_is_kept_whatever_ends_the_stream(
    parser_name, plain, finish
):
    name = parser_name + "-plain" if plain else parser_name
    parser_cls, tool_call = PARSERS[name]
    malformed = tool_call.replace('string="true">Beijing', 'string="false">{"a": "b}')
    valid = tool_call.replace("Beijing", "Paris")
    wrapper_start = valid[: valid.index("<", 1)]
    text = (
        "A " + malformed.removesuffix(WRAPPER_END[name]) + valid[len(wrapper_start) :]
    )
    content, calls = _stream_through_chat(
        name, _chunks_of(text, 17), [{"function": {"name": "get_weather"}}], finish
    )
    assert content == "A "
    assert _valid_calls(calls)[-1] == ("get_weather", {"location": "Paris"})


@pytest.mark.parametrize(
    "name", ["deepseek-v3.1", "deepseek-v4", "deepseek-v3.2-plain"]
)
def test_the_scan_of_an_open_json_argument_resumes_across_deltas(name, monkeypatch):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    markers = _literal_end_markers(name)
    words = ["word" + str(i % 10) for i in range(4000)]

    def run(tail):
        # The marker is in the last item, which is still open while the text
        # after it arrives. The items before it are closed strings.
        value = [*words, markers + "x" * tail]
        text = "A " + _json_call(name, value) + " B"
        counter = _Counter(monkeypatch)
        content, calls = _stream_through_chat(name, _chunks_of(text, 8), tools)
        assert content == "A  B"
        assert _valid_calls(calls) == [("get_weather", {"location": value})]
        return counter.string_reads

    short, long = run(3000), run(6000)
    # 375 more deltas must not read the 4000 closed strings again each
    assert long - short < 20 * 375, (short, long)
    assert long < 4 * 4000, long


@pytest.mark.parametrize(
    "name",
    [
        "deepseek-v3.1",
        "deepseek-v3.2",
        "deepseek-v3.2-plain",
        "deepseek-v4",
        "deepseek-v4-plain",
    ],
)
def test_a_long_open_json_string_is_scanned_incrementally(name, monkeypatch):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    markers = _literal_end_markers(name)
    value = markers + ("x" * 13 + '\\"') * 2048
    text = "A " + _json_call(name, value) + " B"
    counter = _Counter(monkeypatch)
    content, calls = _stream_through_chat(name, _chunks_of(text, 8), tools)
    assert content == "A  B"
    assert _valid_calls(calls) == [("get_weather", {"location": value})]
    assert counter.string_chars < 8 * len(text), counter.string_chars


@pytest.mark.parametrize(
    "name", ["deepseek-v3.1", "deepseek-v4", "deepseek-v3.2-plain"]
)
def test_the_scan_resumes_after_a_string_with_the_markers_and_a_call_start(
    name, monkeypatch
):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    markers = _literal_end_markers(name)
    call_start = _block_start_tag(name)[1]
    words = ["word" + str(i % 10) for i in range(4000)]

    def run(tail):
        # The first item holds the markers and the start of a call, then the
        # marker is in the last item, which is still open.
        value = [markers + call_start + "y", *words, markers + "x" * tail]
        text = "A " + _json_call(name, value) + " B"
        counter = _Counter(monkeypatch)
        content, calls = _stream_through_chat(name, _chunks_of(text, 8), tools)
        assert content == "A  B"
        assert _valid_calls(calls) == [("get_weather", {"location": value})]
        return counter.string_reads

    short, long = run(3000), run(6000)
    assert long - short < 20 * 375, (short, long)


def test_a_slice_scan_does_not_leave_progress_for_the_next_invoke():
    # The first parameter of each invoke is scanned as a slice with the same
    # position and marker. Only 32 strings are read before progress is kept,
    # and the second call must not resume from the first one's entry.
    def call(value):
        return (
            '<invoke name="get_weather"><parameter name="location" '
            'string="false">' + value + "</parameter></invoke>"
        )

    first = '["</parameter>", ' + '"w", ' * 40 + '"w"]'
    second = '["xxxxxxxxxxxx", ' + '"w", ' * 41 + '"open'
    text = "A <tool_calls>" + call(first) + call(second) + "</tool_calls> B"
    expected = DeepseekV4ToolParser  # placeholder replaced below
    del expected
    for size in (8, None):
        content, calls = _stream_through_chat(
            "deepseek-v4-plain",
            [text] if size is None else _chunks_of(text, size),
        )
        arguments = [json.loads(args) for _, args in calls if args.strip()]
        assert len(arguments) == 2
        assert arguments[1] == {"location": second}, (size, arguments)


@pytest.mark.parametrize(
    "parser_cls,text",
    [
        (Glm5ToolParser, "Use <"),
        (Glm5ToolParser, "Use <tool"),
        (MiniCPM5ToolParser, "Use <"),
        (MiniCPM5ToolParser, "Use <func"),
        (KimiK3ToolParser, "Use <"),
        (KimiK3ToolParser, "Use <|open|>tools"),
    ],
)
@pytest.mark.parametrize("same_chunk", [False, True])
def test_text_ending_in_a_partial_start_tag_reaches_the_chat_stream(
    parser_cls, text, same_chunk
):
    # Text that ends like the start of a tool call is held back while more
    # may follow, and must be released when the stream ends.
    model = ChatModelMixin()
    model.tool_parser = parser_cls()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"

    def completion(delta, finish_reason):
        return {
            "id": "test",
            "object": "text_completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "text": delta, "finish_reason": finish_reason}],
        }

    async def chunks():
        if same_chunk:
            yield completion(text, "stop")
        else:
            yield completion(text, None)
            yield completion("", "stop")

    async def collect():
        return [c async for c in model._async_to_tool_completion_chunks(chunks())]

    choices = [c["choices"][0] for c in asyncio.run(collect())]
    content = "".join(c["delta"].get("content") or "" for c in choices)
    calls = [call for c in choices for call in c["delta"].get("tool_calls") or []]

    assert content == text
    assert calls == []
    assert choices[-1]["finish_reason"] == "stop"
    # The non-streaming path reports the same text.
    assert parser_cls().extract_tool_calls(text) == [(text, None, None)]
