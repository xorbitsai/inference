# CI: linux
import pytest

from ..llama3_tool_parser import Llama3ToolParser


class TestLlama3ToolParserSafeParsing:
    """Tests for Llama3 tool parser with safe eval replacement."""

    def setup_method(self):
        self.parser = Llama3ToolParser()

    # ── Normal parsing (JSON format) ──────────────────────────────────

    def test_parse_valid_json_tool_call(self):
        """Standard JSON tool call should parse correctly."""
        model_output = '{"name": "get_weather", "parameters": {"location": "Beijing"}}'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "get_weather", {"location": "Beijing"})]

    def test_parse_json_with_nested_parameters(self):
        """JSON with nested dict parameters should parse correctly."""
        model_output = (
            '{"name": "search", "parameters": '
            '{"query": "test", "options": {"limit": 10, "offset": 0}}}'
        )
        result = self.parser.extract_tool_calls(model_output)
        assert result == [
            (None, "search", {"query": "test", "options": {"limit": 10, "offset": 0}})
        ]

    def test_parse_json_with_list_parameter(self):
        """JSON with list parameter should parse correctly."""
        model_output = (
            '{"name": "multi_search", "parameters": {"queries": ["a", "b", "c"]}}'
        )
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "multi_search", {"queries": ["a", "b", "c"]})]

    def test_parse_json_with_null_value(self):
        """JSON with null values should parse correctly."""
        model_output = '{"name": "test_func", "parameters": {"value": null}}'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "test_func", {"value": None})]

    def test_parse_json_with_boolean_values(self):
        """JSON with boolean values should parse correctly."""
        model_output = (
            '{"name": "toggle", "parameters": {"enabled": true, "verbose": false}}'
        )
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "toggle", {"enabled": True, "verbose": False})]

    def test_parse_json_with_numeric_values(self):
        """JSON with integer and float parameters should parse correctly."""
        model_output = '{"name": "calculate", "parameters": {"x": 42, "y": 3.14}}'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "calculate", {"x": 42, "y": 3.14})]

    def test_parse_json_empty_parameters(self):
        """JSON with empty parameters dict should parse correctly."""
        model_output = '{"name": "no_args_func", "parameters": {}}'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "no_args_func", {})]

    # ── Normal parsing (Python literal format) ────────────────────────

    def test_parse_python_literal_with_true_false_none(self):
        """Python dict with True/False/None should parse via ast.literal_eval."""
        model_output = "{'name': 'check', 'parameters': {'flag': True, 'value': None}}"
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "check", {"flag": True, "value": None})]

    def test_parse_python_literal_with_single_quotes(self):
        """Python dict with single quotes should parse correctly."""
        model_output = "{'name': 'get_weather', 'parameters': {'location': 'Shanghai'}}"
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(None, "get_weather", {"location": "Shanghai"})]

    # ── Security: RCE prevention ──────────────────────────────────────

    def test_reject_os_system_call(self):
        """Malicious os.system() call must not execute."""
        malicious = "__import__('os').system('echo PWNED')"
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    def test_reject_subprocess_call(self):
        """Malicious subprocess call must not execute."""
        malicious = "__import__('subprocess').check_output(['id'])"
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    def test_reject_builtins_exploit_via_class(self):
        """Class-based builtins exploit must not execute (CVE PoC from issue)."""
        malicious = "().__class__.__bases__[0].__subclasses__()"
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    def test_reject_eval_within_eval(self):
        """Nested eval must not execute."""
        malicious = 'eval(\'__import__("os").system("id")\')'
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    def test_reject_exec_call(self):
        """exec() call must not execute."""
        malicious = "exec('import os; os.system(\"whoami\")')"
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    def test_reject_lambda(self):
        """Lambda expressions must not execute."""
        malicious = "(lambda: __import__('os').system('id'))()"
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    def test_reject_compile_exec(self):
        """compile() + exec() chain must not execute."""
        malicious = "exec(compile('import os; os.system(\"id\")', '<string>', 'exec'))"
        result = self.parser.extract_tool_calls(malicious)
        assert result == [(malicious, None, None)]

    # ── Edge cases: malformed input ───────────────────────────────────

    def test_empty_string(self):
        """Empty string should return as content."""
        result = self.parser.extract_tool_calls("")
        assert result == [("", None, None)]

    def test_plain_text(self):
        """Plain text should return as content."""
        result = self.parser.extract_tool_calls("Hello, I cannot help with that.")
        assert result == [("Hello, I cannot help with that.", None, None)]

    def test_incomplete_json(self):
        """Truncated JSON should return as content."""
        result = self.parser.extract_tool_calls('{"name": "func", "parameters": {')
        assert result == [('{"name": "func", "parameters": {', None, None)]

    def test_missing_name_key(self):
        """Dict missing 'name' key should return as content."""
        model_output = '{"function": "test", "parameters": {}}'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(model_output, None, None)]

    def test_missing_parameters_key(self):
        """Dict missing 'parameters' key should return as content."""
        model_output = '{"name": "test", "args": {}}'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(model_output, None, None)]

    def test_non_dict_json(self):
        """JSON array (not dict) should return as content."""
        model_output = '[{"name": "test"}]'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(model_output, None, None)]

    def test_json_string_value(self):
        """A plain JSON string should return as content."""
        model_output = '"just a string"'
        result = self.parser.extract_tool_calls(model_output)
        assert result == [(model_output, None, None)]


@pytest.mark.parametrize(
    "model_output",
    [
        '{"name": "demo", "parameters": 7000000000}',
        '{"name": 7, "parameters": {}}',
        "{'name': 'demo', 'parameters': ['a', 'b']}",
        '{"name": "", "parameters": {}}',
    ],
)
def test_non_call_object_stays_content_in_both_modes(model_output):
    parser = Llama3ToolParser()
    assert parser.extract_tool_calls_streaming([""], model_output, model_output) is None
    assert parser.flush_streaming_content(model_output) == model_output
    assert parser.extract_tool_calls(model_output) == [(model_output, None, None)]


def test_streaming_python_literal_tool_call():
    parser = Llama3ToolParser()
    first = "{'name': 'write', 'parameters': {'append':"
    rest = " True}}"
    assert parser.extract_tool_calls_streaming([""], first, first) is None
    assert parser.extract_tool_calls_streaming([first], first + rest, rest) == [
        (None, "write", {"append": True})
    ]


def test_llama_3_3_instruct_parses_tool_calls_with_llama3_parser():
    from ...llm_family import BUILTIN_LLM_FAMILIES
    from ...utils import LLAMA3_TOOL_CALL_FAMILY
    from .. import TOOL_PARSERS

    family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "llama-3.3-instruct"
    )
    assert "tools" in family.model_ability
    assert family.model_name in LLAMA3_TOOL_CALL_FAMILY
    parser = TOOL_PARSERS[family.tool_parser]()
    model_output = '{"name": "get_weather", "parameters": {"location": "Paris"}}'
    assert parser.extract_tool_calls(model_output) == [
        (None, "get_weather", {"location": "Paris"})
    ]


def test_tool_call_followed_by_text_matches_streaming():
    parser = Llama3ToolParser()
    call = '{"name": "get_weather", "parameters": {"location": "Paris"}}'
    model_output = call + "\n\nI will check the weather in Paris."

    expected = [
        (None, "get_weather", {"location": "Paris"}),
        ("\n\nI will check the weather in Paris.", None, None),
    ]
    assert parser.extract_tool_calls(model_output) == expected
    assert parser.extract_tool_calls_streaming([""], model_output, model_output) == (
        expected
    )


def test_python_literal_tool_call_followed_by_text():
    parser = Llama3ToolParser()
    model_output = "{'name': 'write', 'parameters': {'append': True}} Done."
    assert parser.extract_tool_calls(model_output) == [
        (None, "write", {"append": True}),
        (" Done.", None, None),
    ]


def test_tool_call_followed_by_markdown_heading_matches_streaming():
    # ast.literal_eval reads a trailing "### ..." line as a Python comment, so
    # the whole-output parse used to accept the call and drop the heading.
    parser = Llama3ToolParser()
    call = '{"name": "get_weather", "parameters": {"location": "Paris"}}'
    model_output = call + "\n\n### Next steps"

    expected = [
        (None, "get_weather", {"location": "Paris"}),
        ("\n\n### Next steps", None, None),
    ]
    assert parser.extract_tool_calls(model_output) == expected
    assert parser.extract_tool_calls_streaming([""], model_output, model_output) == (
        expected
    )


def test_python_literal_tool_call_followed_by_heading_keeps_heading():
    parser = Llama3ToolParser()
    model_output = "{'name': 'write', 'parameters': {'append': True}}\n# Notes"
    assert parser.extract_tool_calls(model_output) == [
        (None, "write", {"append": True}),
        ("\n# Notes", None, None),
    ]


def _stream(text, size):
    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = Llama3ToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"

    def chunks():
        pieces = [text[i : i + size] for i in range(0, len(text), size)]
        for piece, reason in [(piece, None) for piece in pieces] + [("", "stop")]:
            yield {
                "id": "test",
                "object": "text_completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "text": piece, "finish_reason": reason}],
            }

    choices = [
        chunk["choices"][0] for chunk in model._to_tool_completion_chunks(chunks())
    ]
    content = "".join(choice["delta"].get("content") or "" for choice in choices)
    calls = [
        (call["function"]["name"], call["function"]["arguments"])
        for choice in choices
        for call in choice["delta"].get("tool_calls") or []
    ]
    return content, calls, choices[-1]["finish_reason"]


# The chat template writes "Environment: ipython" for a request with tools, and
# Llama 3.1 and 3.3 can then start a call with this special token.
PYTHON_TAG_CALL = """<|python_tag|>{
    "type": "function",
    "name": "trending_songs",
    "parameters": {
        "n": "10",
        "genre": "all"
    }
}"""


def test_tool_call_after_python_tag():
    parser = Llama3ToolParser()
    call = (None, "trending_songs", {"n": "10", "genre": "all"})
    assert parser.extract_tool_calls(PYTHON_TAG_CALL) == [call]
    assert parser.extract_tool_calls(PYTHON_TAG_CALL + " Done.") == [
        call,
        (" Done.", None, None),
    ]


@pytest.mark.parametrize("size", [1, 5, 14, 500])
def test_streaming_tool_call_after_python_tag(size):
    content, calls, finish_reason = _stream(PYTHON_TAG_CALL, size)
    assert content == ""
    assert calls == [("trending_songs", '{"n": "10", "genre": "all"}')]
    assert finish_reason == "tool_calls"


@pytest.mark.parametrize("size", [1, 5, 14, 500])
@pytest.mark.parametrize(
    "text",
    [
        "<|python_tag|>print(7 * 6)",
        '<|python_tag|>{"answer": 42}',
        "<|python_tag|>",
        "<|python",
        " <b>Hi</b> there",
    ],
)
def test_text_that_is_not_a_call_stays_content(text, size):
    assert Llama3ToolParser().extract_tool_calls(text) == [(text, None, None)]
    assert _stream(text, size) == (text, [], "stop")
