# CI: linux

import json

import pytest

from ..abstract_tool_parser import request_tools_var
from ..argument_stream import ArgumentStream, ToolArgumentsDelta
from ..deepseek_v3_1_tool_parser import DeepseekV3_1ToolParser

_WEATHER_CALL = (
    '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>weather<｜tool▁sep｜>{"city": "上海"}'
    "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
)


@pytest.mark.parametrize(
    "before, after", [("Checking. ", ""), ("", " Done."), (" \n", "\t")]
)
def test_nonstreaming_preserves_surrounding_content(before, after):
    assert DeepseekV3_1ToolParser().extract_tool_calls(
        before + _WEATHER_CALL + after
    ) == [
        *([(before, None, None)] if before else []),
        (None, "weather", {"city": "上海"}),
        *([(after, None, None)] if after else []),
    ]


@pytest.mark.parametrize("between", [" Next. ", " \n"])
def test_nonstreaming_preserves_content_between_call_blocks(between):
    text = _WEATHER_CALL + between + _WEATHER_CALL.replace("上海", "北京")
    assert DeepseekV3_1ToolParser().extract_tool_calls(text) == [
        (None, "weather", {"city": "上海"}),
        (between, None, None),
        (None, "weather", {"city": "北京"}),
    ]


@pytest.mark.parametrize(
    "text", ["plain text", _WEATHER_CALL.split("<｜tool▁call▁end｜>")[0]]
)
def test_nonstreaming_keeps_unparseable_content(text):
    assert DeepseekV3_1ToolParser().extract_tool_calls(text) == [(text, None, None)]


def test_extract_tool_calls_single_call():
    """Test extracting a single tool call."""
    parser = DeepseekV3_1ToolParser()

    test_case = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'

    expected_results = [(None, "get_current_weather", {"location": "上海"})]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def test_extract_tool_calls_multiple_calls():
    """Test extracting multiple tool calls."""
    parser = DeepseekV3_1ToolParser()

    test_case = (
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )

    expected_results = [
        (None, "get_current_weather", {"location": "上海"}),
        (None, "get_time", {"timezone": "UTC+8"}),
    ]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def test_extract_tool_calls_same_function_different_arguments():
    """Parallel calls to one function with different arguments are all kept."""
    parser = DeepseekV3_1ToolParser()

    test_case = (
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "北京"}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )

    expected_results = [
        (None, "get_current_weather", {"location": "北京"}),
        (None, "get_current_weather", {"location": "上海"}),
    ]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def test_extract_tool_calls_no_tool_call():
    """Test when no tool call is present."""
    parser = DeepseekV3_1ToolParser()

    test_case = "This is a normal response without any tool calls."

    expected_results = [(test_case, None, None)]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def _weather_call(city: str) -> str:
    return (
        "<｜tool▁call▁begin｜>weather<｜tool▁sep｜>"
        + json.dumps({"city": city}, ensure_ascii=False)
        + "<｜tool▁call▁end｜>"
    )


def _stream_tool_calls(deltas):
    parser = DeepseekV3_1ToolParser()
    previous_texts = [""]
    calls = []
    for delta in deltas:
        current_text = previous_texts[-1] + delta
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta
        )
        previous_texts[-1] = current_text
        if result is not None:
            events = result if isinstance(result, list) else [result]
            calls.extend(event for event in events if event[1] is not None)
    return calls


@pytest.mark.parametrize("call_count", [2, 3])
@pytest.mark.parametrize("previous_count", [0, 1])
def test_streaming_calls_completed_in_one_engine_text_delta(call_count, previous_count):
    cities = ("北京", "上海", "广州")[:call_count]
    calls = [_weather_call(city) for city in cities]
    previous = "<｜tool▁calls▁begin｜>" + "".join(calls[:previous_count])
    delta = "".join(calls[previous_count:]) + "<｜tool▁calls▁end｜>"

    assert _stream_tool_calls([previous, delta, ""]) == [
        (None, "weather", {"city": city}) for city in cities
    ]


@pytest.mark.parametrize("call_count", [2, 3])
def test_streaming_calls_completed_in_separate_deltas(call_count):
    cities = ("北京", "上海", "广州")[:call_count]
    deltas = ["<｜tool▁calls▁begin｜>"]
    deltas += [_weather_call(city) for city in cities]
    deltas += ["<｜tool▁calls▁end｜>", ""]

    assert _stream_tool_calls(deltas) == [
        (None, "weather", {"city": city}) for city in cities
    ]


@pytest.mark.parametrize("batched", [False, True])
def test_streaming_preserves_exact_duplicate_occurrences(batched):
    deltas = ["<｜tool▁calls▁begin｜>", _weather_call("上海"), _weather_call("上海")]
    deltas += ["<｜tool▁calls▁end｜>"]
    text = "".join(deltas)
    expected = (None, "weather", {"city": "上海"})

    # #5602 deduplicates non-streaming output; streaming emits each occurrence.
    assert DeepseekV3_1ToolParser().extract_tool_calls(text) == [expected]
    assert _stream_tool_calls([text] if batched else deltas) == [expected, expected]


@pytest.mark.parametrize("invalid_index", [0, 1, 2])
def test_streaming_batch_keeps_valid_calls_around_invalid_json(invalid_index):
    calls = [_weather_call("北京"), _weather_call("上海")]
    calls.insert(invalid_index, _weather_call("广州").replace('{"city": "广州"}', "{"))
    text = "<｜tool▁calls▁begin｜>" + "".join(calls) + "<｜tool▁calls▁end｜>"

    assert _stream_tool_calls([text]) == [
        (None, "weather", {"city": "北京"}),
        (None, "weather", {"city": "上海"}),
    ]


@pytest.mark.parametrize("call_count", [2, 3])
def test_streaming_converter_keeps_all_completed_calls(call_count):
    from ...utils import ChatModelMixin

    mixin = ChatModelMixin()
    mixin.tool_parser = DeepseekV3_1ToolParser()
    cities = ("北京", "上海", "广州")[:call_count]
    text = "<｜tool▁calls▁begin｜>" + "".join(_weather_call(city) for city in cities)
    text += "<｜tool▁calls▁end｜>"
    chunk = mixin._post_process_completion_chunk(
        None,
        "test-model",
        {"choices": [{"delta": {"content": text}, "finish_reason": None}]},
        previous_texts=[""],
        tool_call_state={},
    )

    calls = chunk["choices"][0]["delta"]["tool_calls"]
    assert [
        (
            call["index"],
            call["function"]["name"],
            json.loads(call["function"]["arguments"]),
        )
        for call in calls
    ] == [(index, "weather", {"city": city}) for index, city in enumerate(cities)]


@pytest.mark.parametrize("call_count", [2, 3])
@pytest.mark.parametrize("chunk_size", [1, 7, 64, None])
def test_streaming_tool_calls_match_nonstreaming_for_rendered_template(
    call_count, chunk_size
):
    from ...llm_family import BUILTIN_LLM_FAMILIES
    from ...utils import ChatModelMixin

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "Deepseek-V3.1")
    cities = ("北京", "上海", "广州")[:call_count]
    text = ChatModelMixin._compile_jinja_template(family.chat_template).render(
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "weather", "arguments": {"city": city}}}
                    for city in cities
                ],
            }
        ],
        bos_token="",
        thinking=False,
        add_generation_prompt=False,
    )
    # The engine omits this configured stop string from generated text.
    text = text.removesuffix("<｜end▁of▁sentence｜>")
    chunk_size = chunk_size or len(text)
    deltas = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    expected = [(None, "weather", {"city": city}) for city in cities]

    nonstreaming_calls = [
        event
        for event in DeepseekV3_1ToolParser().extract_tool_calls(text)
        if event[1] is not None
    ]
    assert nonstreaming_calls == expected
    assert _stream_tool_calls(deltas) == nonstreaming_calls


STREAMING_TEST_CASES = [
    # (previous_texts, current_text, delta_text)
    ([""], "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁begin｜>"),
    (["<｜tool▁calls▁begin｜>"], "<｜tool▁calls▁begin｜>get", "get"),
    (["<｜tool▁calls▁begin｜>get"], "<｜tool▁calls▁begin｜>get_current", "_current"),
    (
        ["<｜tool▁calls▁begin｜>get_current"],
        "<｜tool▁calls▁begin｜>get_current_weather",
        "_weather",
    ),
    (
        ["<｜tool▁calls▁begin｜>get_current_weather"],
        "<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>",
        "<｜tool▁sep｜>",
    ),
    (
        ["<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>"],
        "<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{",
        "{",
    ),
    (
        ["<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location',
        '"location',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":',
        '":',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "',
        ' "',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海',
        "上海",
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}',
        '"}',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜>',
        "<｜tool▁call▁end｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜>'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁end｜>',
        "<｜tool▁call▁end｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁end｜>'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁end｜>',
        "",
    ),
]

STREAMING_TEST_MUTI_CASES = [
    # (previous_texts, current_text, delta_text)
    ([""], "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁begin｜>"),
    (["<｜tool▁calls▁begin｜>"], "<｜tool▁calls▁begin｜>get", "get"),
    (["<｜tool▁calls▁begin｜>get"], "<｜tool▁calls▁begin｜>get_current", "_current"),
    (
        ["<｜tool▁calls▁begin｜>get_current"],
        "<｜tool▁calls▁begin｜>get_current_weather",
        "_weather",
    ),
    (
        ["<｜tool▁calls▁begin｜>get_current_weather"],
        "<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>",
        "<｜tool▁sep｜>",
    ),
    (
        ["<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>"],
        "<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{",
        "{",
    ),
    (
        ["<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location',
        '"location',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":',
        '":',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "',
        ' "',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海',
        "上海",
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}',
        '"}',
    ),
    (
        ['<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}'],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜>',
        "<｜tool▁call▁end｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜>'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>',
        "<｜tool▁call▁begin｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time',
        "get_time",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>',
        "<｜tool▁sep｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}',
        '{"timezone": "UTC+8"}',
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}<｜tool▁call▁end｜>',
        "<｜tool▁call▁end｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}<｜tool▁call▁end｜>'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
        "<｜tool▁calls▁end｜>",
    ),
    (
        [
            '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location":"上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
        ],
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC+8"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
        "",
    ),
]


def test_extract_tool_calls_streaming_full_sequence():
    """Test streaming extraction through a complete tool call sequence."""
    parser = DeepseekV3_1ToolParser()

    tool_call_detected = False
    detected_result = None

    for previous_texts, current_text, delta_text in STREAMING_TEST_CASES:
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta_text
        )

        # When tool call is complete, we should get the parsed result
        if result is not None and result[1] is not None:
            tool_call_detected = True
            detected_result = result

    assert tool_call_detected, "Tool call should be detected during streaming"
    assert detected_result == (
        None,
        "get_current_weather",
        {"location": "上海"},
    ), f"Expected tool call result, but got {detected_result}"


def test_extract_tool_calls_streaming_multi_sequence():
    """Test streaming extraction through a complete multiple tool calls sequence."""
    parser = DeepseekV3_1ToolParser()
    detected_results = []

    for previous_texts, current_text, delta_text in STREAMING_TEST_MUTI_CASES:
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta_text
        )

        if result is not None and result[1] is not None:
            detected_results.append(result)

    expected_results = [
        (None, "get_current_weather", {"location": "上海"}),
        (None, "get_time", {"timezone": "UTC+8"}),
    ]

    assert (
        len(detected_results) == 2
    ), f"Expected 2 tool calls, but got {len(detected_results)}"
    assert (
        detected_results == expected_results
    ), f"Expected {expected_results}, but got {detected_results}"


def test_extract_tool_calls_streaming_split_token():
    """Test streaming extraction when tokens are split across chunks."""
    parser = DeepseekV3_1ToolParser()

    # Case 1: Split end token <｜tool▁call▁end｜>
    # Split as "<｜tool▁call" and "▁end｜>"
    previous_texts = [
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}'
    ]
    current_text_base = (
        '<｜tool▁calls▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "上海"}'
    )

    # Step 1: Part 1 of end token
    delta1 = "<｜tool▁call"
    current_text1 = current_text_base + delta1
    result1 = parser.extract_tool_calls_streaming(previous_texts, current_text1, delta1)
    # Should be None (waiting)
    assert result1 is None, f"Expected None for partial token, got {result1}"

    # Step 2: Part 2 of end token
    delta2 = "▁end｜>"
    current_text2 = current_text1 + delta2
    previous_texts.append(current_text1)
    result2 = parser.extract_tool_calls_streaming(previous_texts, current_text2, delta2)

    # Should detect tool call now
    expected = (None, "get_current_weather", {"location": "上海"})
    assert (
        result2 == expected
    ), f"Expected {expected} after split token join, got {result2}"


def test_extract_tool_calls_invalid_json():
    """Test behavior with invalid JSON in tool calls."""
    parser = DeepseekV3_1ToolParser()

    # Non-streaming
    invalid_json_input = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>func<｜tool▁sep｜>{invalid_json<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    result = parser.extract_tool_calls(invalid_json_input)
    # Should return raw content or handle gracefully (current implementation returns raw content in tuple)
    assert result[0][0] is not None, "Should return raw content for invalid JSON"
    assert result[0][1] is None

    # Streaming
    # If JSON is invalid, streaming should eventually return None or log error, but not crash
    # Note: Current implementation swallows invalid JSON in streaming loop and returns None
    previous = [""]
    current = "<｜tool▁calls▁begin｜>func<｜tool▁sep｜>{invalid_json<｜tool▁call▁end｜>"
    delta = "<｜tool▁call▁end｜>"

    result_stream = parser.extract_tool_calls_streaming(previous, current, delta)
    # Since JSON is invalid, it won't extract. It returns None (swallowing content).
    assert result_stream is None


def test_extract_tool_calls_streaming_long_calls_in_small_deltas():
    parser = DeepseekV3_1ToolParser()
    first = {"path": "main.py", "content": "print(1)\n" * 500}
    second = {"path": "b.py", "content": "x = 1"}
    deltas = ["Writing.", "<｜tool▁calls▁begin｜>"]
    for arguments in (first, second):
        args = json.dumps(arguments)
        deltas += ["<｜tool▁call▁begin｜>", "write_file", "<｜tool▁sep｜>"]
        deltas += [args[i : i + 3] for i in range(0, len(args), 3)]
        deltas += ["<｜tool▁call▁end｜>"]
    deltas += ["<｜tool▁calls▁end｜>"]

    previous_texts = [""]
    calls = []
    for delta in deltas:
        current_text = previous_texts[-1] + delta
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta
        )
        previous_texts[-1] = current_text
        if result is not None and result[1] is not None:
            calls.append(result)

    assert calls == [(None, "write_file", first), (None, "write_file", second)]


_CALLS_BEGIN = "<｜tool▁calls▁begin｜>"
_CALL_BEGIN = "<｜tool▁call▁begin｜>"
_SEP = "<｜tool▁sep｜>"
_CALL_END = "<｜tool▁call▁end｜>"
_CALLS_END = "<｜tool▁calls▁end｜>"


def _stream(text, size):
    parser = DeepseekV3_1ToolParser()
    previous_texts = [""]
    content, calls = [], []
    events = []
    for index in range(0, len(text), size):
        delta = text[index : index + size]
        current_text = previous_texts[-1] + delta
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta
        )
        previous_texts[-1] = current_text
        if result is not None:
            events += result if isinstance(result, list) else [result]
    events += parser.flush_streaming_tool_calls(previous_texts[-1])
    for text_part, name, arguments in events:
        if name is not None:
            calls.append((name, arguments))
        elif text_part:
            content.append(text_part)
    return "".join(content), calls


@pytest.mark.parametrize("size", [1, 5, 8, 10_000])
def test_streaming_flush_releases_no_markup_after_a_cut_short_string(size):
    # The string of the second call is never closed, so the call after it is
    # read as its tail. The stream must not hand any of that markup back as
    # text, only the text after the block.
    text = (
        f"pre {_CALLS_BEGIN}{_CALL_BEGIN}f0{_SEP}{{}}{_CALL_END}"
        f'{_CALL_BEGIN}f1{_SEP}{{"a": "x{_CALL_END}'
        f"{_CALL_BEGIN}z}}{_CALL_END}{_CALLS_END} post"
    )
    assert _stream(text, size) == ("pre  post", [("f0", {})])


@pytest.mark.parametrize("size", [1, 5, 8, 10_000])
def test_streaming_flush_keeps_a_call_after_a_cut_short_string(size):
    text = (
        f"pre {_CALLS_BEGIN}{_CALL_BEGIN}f0{_SEP}{{}}{_CALL_END}"
        f'{_CALL_BEGIN}f1{_SEP}{{"a": "x{_CALL_END}'
        f'{_CALL_BEGIN}f2{_SEP}{{"b": 1}}{_CALL_END}{_CALLS_END} post'
    )
    content, calls = _stream(text, size)
    assert content == "pre  post"
    assert calls == [("f0", {}), ("f2", {"b": 1})]


@pytest.mark.parametrize("second_call", [False, True])
@pytest.mark.parametrize("begin", ["", _CALL_BEGIN])
def test_argument_stream_keeps_literal_call_markers_in_json(second_call, begin):
    args = {"message": f'Escaped quote: " {_CALL_BEGIN}other{_SEP}{{}}{_CALL_END}'}
    text = (
        f"{_CALLS_BEGIN}{begin}log{_SEP}"
        f"{json.dumps(args, ensure_ascii=False)}{_CALL_END}"
    )
    expected = [(0, "log", args)]
    if second_call:
        text += f'{_CALL_BEGIN}other{_SEP}{{"ok": true}}{_CALL_END}'
        expected.append((1, "other", {"ok": True}))
    text += _CALLS_END

    literal_end = text.index(_CALL_END)
    token = request_tools_var.set(
        [{"function": {"name": name}} for name in ("log", "other")]
    )
    try:
        for split in range(1, len(text)):
            parser = DeepseekV3_1ToolParser()
            stream = ArgumentStream()
            prefix = text[:split]
            events = stream.advance(
                parser, parser.locate_argument_start, [], prefix, prefix, None
            )
            if split in (literal_end, literal_end + len(_CALL_END)):
                assert [(event[1], event[3]) for event in events if event[1]] == [
                    ("log", 0)
                ]
            events += stream.advance(
                parser,
                parser.locate_argument_start,
                [prefix],
                text,
                text[split:],
                "stop",
            )
            calls = {}
            for _, name, arguments, index in (event for event in events if event[1]):
                fragments = calls.setdefault((index, name), [])
                fragments.append(
                    arguments.value
                    if isinstance(arguments, ToolArgumentsDelta)
                    else json.dumps(arguments)
                )

            assert list(calls) == [(index, name) for index, name, _ in expected], split
            assert [
                (index, name, json.loads("".join(fragments)))
                for (index, name), fragments in calls.items()
            ] == expected, split
            assert not stream.incomplete, split
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize(
    "name,payload",
    [
        ("f", "[1, 2]"),
        ("f", '"hi"'),
        ("f", "42"),
        ("f", "null"),
        ("f", "true"),
        ("", "{}"),
        ("   ", "{}"),
    ],
)
def test_non_object_arguments_and_empty_names_are_rejected(name, payload):
    from ...utils import ChatModelMixin

    parser = DeepseekV3_1ToolParser()
    bad_call = f"<｜tool▁call▁begin｜>{name}<｜tool▁sep｜>{payload}<｜tool▁call▁end｜>"
    expected_bad_call = (
        f"<｜tool▁call▁begin｜>{name.strip()}<｜tool▁sep｜>{payload}<｜tool▁call▁end｜>"
    )
    text = f"<｜tool▁calls▁begin｜>{bad_call}<｜tool▁calls▁end｜>"

    assert parser.extract_tool_calls(text) == [(expected_bad_call, None, None)]
    assert parser.extract_tool_calls_streaming([""], text, text) is None
    assert parser.flush_streaming_tool_calls(text, "stop") == []

    sibling = (
        f"<｜tool▁calls▁begin｜>{bad_call}"
        f'{_weather_call("上海")}<｜tool▁calls▁end｜>'
    )
    assert parser.extract_tool_calls(sibling) == [
        (expected_bad_call, None, None),
        (None, "weather", {"city": "上海"}),
    ]
    assert _stream_tool_calls([sibling]) == [(None, "weather", {"city": "上海"})]

    model = ChatModelMixin()
    model.tool_parser = DeepseekV3_1ToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"
    choice = model._post_process_completion(
        None,
        "test-model",
        {
            "id": "test",
            "object": "text_completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        },
    )["choices"][0]
    assert choice["message"]["tool_calls"] == []
    assert choice["message"]["content"] == text
    assert choice["finish_reason"] == "stop"
