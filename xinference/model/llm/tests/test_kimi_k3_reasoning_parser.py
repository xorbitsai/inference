# CI: linux
import pytest

from ..reasoning_parser import KimiK3ReasoningParser


def test_extract_reasoning_and_response():
    parser = KimiK3ReasoningParser(reasoning_content=True)
    output = (
        "<|open|>think<|sep|>reason"
        "<|close|>think<|sep|>"
        "<|open|>response<|sep|>answer"
        "<|close|>response<|sep|><|close|>message<|sep|>"
    )
    assert parser.extract_reasoning_content(output) == ("reason", "answer")


def test_extract_reasoning_when_open_marker_is_generation_prefix():
    parser = KimiK3ReasoningParser(reasoning_content=True)
    output = (
        "reason<|close|>think<|sep|>"
        "<|open|>response<|sep|>answer<|close|>response<|sep|>"
    )
    assert parser.extract_reasoning_content(output) == ("reason", "answer")


def test_default_mode_normalizes_xtml_without_returning_reasoning():
    parser = KimiK3ReasoningParser(reasoning_content=False)
    output = (
        "reason<|close|>think<|sep|>"
        "<|open|>response<|sep|>answer<|close|>response<|sep|>"
    )
    assert parser.check_content_parser()
    assert parser.extract_reasoning_content(output) == (None, "answer")


def test_streaming_does_not_leak_split_xtml_markers():
    parser = KimiK3ReasoningParser(reasoning_content=True)
    first = parser.extract_reasoning_content_streaming("", "reason<|cl", "reason<|cl")
    assert first == {"reasoning_content": "reason", "content": None}

    current = "reason<|close|>think<|sep|>" "<|open|>response<|sep|>answer<|close|>res"
    second = parser.extract_reasoning_content_streaming("reason<|cl", current, current)
    assert second == {"content": "answer"}


@pytest.mark.parametrize("answer", ["The operator is <", "<", "2 <|", "a < b"])
def test_answer_that_ends_like_a_marker(answer):
    parser = KimiK3ReasoningParser(reasoning_content=True)
    output = (
        f"reason<|close|>think<|sep|><|open|>response<|sep|>{answer}"
        "<|close|>response<|sep|><|close|>message<|sep|>"
    )
    assert parser.extract_reasoning_content(output) == ("reason", answer)

    content = ""
    for end in range(1, len(output) + 1):
        delta = parser.extract_reasoning_content_streaming(
            output[: end - 1], output[:end], output[end - 1]
        )
        content += delta.get("content") or ""
    assert content == answer
