# CI: linux

import pytest

from ..llm_family import CustomLLMFamilyV2, match_llm
from ..reasoning_parser import MuseReasoningParser, ReasoningParser
from ..sglang.core import SGLANGVisionModel
from ..tool_parsers.muse_tool_parser import MuseToolParser
from ..vllm.core import VLLMMultiModel


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize(
    "fmt,q,suffix", [("pytorch", "none", ""), ("fp4", "FP4", "-NVFP4")]
)
def test_muse_registration(hub, fmt, q, suffix, monkeypatch):
    import sys

    family = match_llm("Muse-Spark-Open", fmt, 816, q, download_hub=hub)
    assert family is not None
    spec = family.model_specs[0]
    assert spec.model_hub == hub
    if hub == "huggingface":
        assert spec.model_metadata is None
    else:
        metadata = spec.model_metadata
        assert metadata is not None
        assert metadata.config_source == (
            f"https://modelscope.cn/models/{spec.model_id}/resolve/master/config.json"
        )
        assert metadata.config_sha256 and len(metadata.config_sha256) == 64
    assert spec.model_id == "meta-models/Muse-Spark-Open-816B-A42B" + suffix
    assert spec.activated_size_in_billions == 42
    assert family.chat_tool_parser_group == "muse"
    for engine in (VLLMMultiModel, SGLANGVisionModel):
        monkeypatch.setattr(engine, "_has_cuda_device", lambda: True)
        monkeypatch.setattr(engine, "_is_linux", lambda: True)
        monkeypatch.setattr(
            engine.__module__
            + "._virtual_env_allows_missing_"
            + ("vllm" if engine is VLLMMultiModel else "sglang"),
            lambda: True,
        )
        if sys.version_info < (3, 11):
            assert engine.match_json(family, spec, q)[0] is False
        else:
            assert engine.match_json(family, spec, q) is True


def test_muse_channels():
    text = (
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>ok<|eot|>"
    )
    parser = MuseReasoningParser(True)
    assert parser.extract_reasoning_content(text) == ("plan", "ok")
    assert MuseReasoningParser().extract_reasoning_content(text) == (None, "ok")
    chunks = [
        parser.extract_reasoning_content_streaming(text[:i], text[: i + 1], c)
        for i, c in enumerate(text)
    ]
    assert "".join(c.get("content") or "" for c in chunks) == "ok"
    assert "".join(c.get("reasoning_content") or "" for c in chunks) == "plan"


def test_muse_calls():
    raw = (
        ' to=a<|message|><atem:function_calls><atem:invoke name="a">'
        '<atem:parameter name="x">1</atem:parameter></atem:invoke>'
        "</atem:function_calls><|eom|><|start|>assistant to=b<|message|>"
        '<atem:function_calls><atem:invoke name="b"></atem:invoke></atem:function_calls>'
    )
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    parser = MuseToolParser()
    assert parser.extract_tool_calls(text) == [(None, "a", {"x": 1}), (None, "b", {})]
    events = [
        parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
        for i, c in enumerate(text)
    ]
    assert list(filter(None, events)) == [(None, "a", {"x": 1}, 0), (None, "b", {}, 1)]


def test_muse_tool_history():
    from ..utils import ChatModelMixin

    template = (
        "{%- set args = tc.function.arguments -%}{%- for k, v in args.items() -%}"
    )
    call = {"function": {"name": "a", "arguments": '{"x": 1}'}}
    history = [{"role": "assistant", "content": None, "tool_calls": [call]}]
    messages = ChatModelMixin()._prepare_chat_template_messages(history, template)
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    assert isinstance(call["function"]["arguments"], str)


@pytest.mark.parametrize(
    "engine,minimum,older",
    [(VLLMMultiModel, "0.33.0", "0.32.0"), (SGLANGVisionModel, "0.5.23", "0.5.22")],
)
def test_muse_versions(engine, minimum, older, monkeypatch):
    from types import SimpleNamespace

    from ..tool_parsers import muse_tool_parser

    monkeypatch.setattr(muse_tool_parser, "sys", SimpleNamespace(version_info=(3, 11)))
    from packaging.version import Version

    family = match_llm("Muse-Spark-Open", "fp4", 816, "FP4")
    spec = family.model_specs[0]
    module = engine.__module__
    monkeypatch.setattr(engine, "_has_cuda_device", lambda: True)
    monkeypatch.setattr(engine, "_is_linux", lambda: True)
    name = "vllm" if engine is VLLMMultiModel else "sglang"
    assert any(p.startswith(f"{name}>={minimum} ") for p in family.virtualenv.packages)
    monkeypatch.setattr(module + "._virtual_env_allows_missing_" + name, lambda: False)
    monkeypatch.setattr(module + "." + name.upper() + "_INSTALLED", True)
    for version in (older, minimum):
        if engine is VLLMMultiModel:
            monkeypatch.setattr(module + ".VLLM_VERSION", Version(version))
        else:
            monkeypatch.setattr(
                module + "._get_sglang_version", lambda: Version(version)
            )
        result = engine.match_json(family, spec, "FP4")
        if version == minimum:
            assert result is True
        else:
            assert result[0] is False and minimum in result[1]


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_muse_keeps_recipient_tokens(monkeypatch, effort):
    import asyncio
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    class BeforeSampling(Exception):
        pass

    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", SimpleNamespace(SamplingParams=object)
    )
    model = object.__new__(VLLMMultiModel)
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    model.reasoning_parser = MuseReasoningParser()
    capture = Mock(side_effect=BeforeSampling)
    monkeypatch.setattr(model, "_sanitize_generate_config", capture)
    config = {"chat_template_kwargs": {"reasoning_effort": effort}}
    with pytest.raises(BeforeSampling):
        asyncio.run(VLLMMultiModel.async_generate.__wrapped__(model, "prompt", config))
    assert capture.call_args.args[0]["skip_special_tokens"] is False


@pytest.mark.parametrize("ending", ["<|eom|>", "<|eot|>", "<|end_of_text|>"])
def test_muse_complete_boundaries(ending):
    parser = MuseReasoningParser()
    body = "a <|eotopic and <|end_of_tester|>"
    raw = " to=user<|message|>" + body + ending
    assert parser.extract_reasoning_content(raw) == (None, body)
    for i in range(len(raw) + 1):
        first = parser.extract_reasoning_content_streaming("", raw[:i], raw[:i])
        second = parser.extract_reasoning_content_streaming(raw[:i], raw, raw[i:])
        assert (first.get("content") or "") + (second.get("content") or "") == body


@pytest.mark.parametrize(
    "body", ["a <", "a <|sta", "a <|eo", "a <|end_of_te", "a <|eotopic"]
)
@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("tools", [False, True])
def test_muse_stream_tail(body, chat, asynchronous, tools):
    chunks = [
        _chunk((0, part, None), chat=chat) for part in " to=user<|message|>" + body
    ]
    chunks.append(_chunk((0, "", "stop"), chat=chat))
    choices = _stream(chunks, asynchronous, use_tools=tools)
    assert "".join(c["delta"].get("content") or "" for c in choices) == body
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"]


@pytest.mark.parametrize("visible", [True, False])
def test_muse_reasoning_flush(visible):
    from ..utils import ChatModelMixin

    parser = MuseReasoningParser(visible)
    chunks = [
        _chunk((0, " to=self<|message|>plan <|eo", None)),
        _chunk((0, "", "length")),
    ]
    output = list(ChatModelMixin._to_chat_completion_chunks(iter(chunks), parser))
    deltas = [c["choices"][0]["delta"] for c in output]
    assert "".join(d.get("reasoning_content") or "" for d in deltas) == (
        "plan <|eo" if visible else ""
    )
    assert not any(d.get("content") for d in deltas)


_SEP = "<|eom|><|start|>assistant"
_CALL = ' to=a<|message|><atem:function_calls><atem:invoke name="a"></atem:invoke></atem:function_calls>'


def _chunk(*parts, chat=False):
    choices = []
    for index, text, finish in parts:
        choice = {"index": index, "finish_reason": finish}
        if chat:
            choice["delta"] = {"content": text}
        else:
            choice["text"] = text
        choices.append(choice)
    return dict(
        id="1",
        model="muse",
        created=1,
        object="chat.completion.chunk" if chat else "text_completion",
        choices=choices,
    )


def _stream(chunks, asynchronous, use_tools=True):
    import asyncio

    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.model_uid = "muse"
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    tools = [{"type": "function", "function": {"name": "a"}}] if use_tools else None
    model.reasoning_parser = MuseReasoningParser(True).for_request(tools)
    model.tool_parser = MuseToolParser()

    async def feed():
        for chunk in chunks:
            yield chunk

    async def collect():
        if not use_tools:
            return [
                c
                async for c in model._async_to_chat_completion_chunks(
                    feed(), model.reasoning_parser
                )
            ]
        return [
            c async for c in model._async_to_tool_completion_chunks(feed(), tools=tools)
        ]

    if not asynchronous and not use_tools:
        result = list(
            model._to_chat_completion_chunks(iter(chunks), model.reasoning_parser)
        )
    else:
        result = (
            asyncio.run(collect())
            if asynchronous
            else list(model._to_tool_completion_chunks(iter(chunks), tools=tools))
        )
    return [choice for chunk in result for choice in chunk["choices"]]


@pytest.mark.parametrize("cuda_version", ["12.8", "13.0"])
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize("fmt,quantization", [("pytorch", "none"), ("fp4", "FP4")])
def test_muse_kernel_dependencies(cuda_version, engine, fmt, quantization):
    from ....core.utils import (
        filter_virtualenv_packages_by_markers,
        merge_virtual_env_packages,
        normalize_sglang_kernel_packages,
    )
    from ....core.virtual_env_manager import expand_engine_dependency_placeholders

    family = match_llm("Muse-Spark-Open", fmt, 816, quantization)
    assert family is not None and family.virtualenv is not None
    expanded = expand_engine_dependency_placeholders(family.virtualenv.packages, engine)
    packages = merge_virtual_env_packages(expanded, [])
    active = filter_virtualenv_packages_by_markers(packages, engine, cuda_version)
    normalized, modern = normalize_sglang_kernel_packages(active)

    # The old kernel can be a bare requirement or a CUDA-specific wheel URL.
    assert not any("sgl-kernel" in pkg.lower().replace("_", "-") for pkg in normalized)
    assert modern == (engine == "sglang")
    if engine == "sglang":
        assert normalized.count("sglang-kernel") == 1
        assert "sglang>=0.5.23" in normalized


def test_muse_media_dependencies():
    family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    assert family is not None and family.virtualenv is not None
    assert {
        'qwen_omni_utils ; #engine# == "vllm"',
        'audioread ; #engine# == "vllm"',
        'qwen-vl-utils!=0.0.9 ; #engine# == "sglang"',
    }.issubset(family.virtualenv.packages)


@pytest.mark.parametrize("visible", [True, False])
def test_muse_non_streaming_multiple_choices(visible):
    from ..utils import ChatModelMixin

    completion = {
        "id": "test",
        "model": "Muse-Spark-Open",
        "created": 1,
        "object": "text_completion",
        "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        "choices": [
            {
                "index": i,
                "text": f" to=self<|message|>plan{i}{_SEP} to=user<|message|>answer{i}<|eot|>",
                "logprobs": None,
                "finish_reason": finish,
            }
            for i, finish in enumerate(("stop", "length"))
        ],
    }
    result = ChatModelMixin._to_chat_completion(
        completion, MuseReasoningParser(visible)
    )
    assert len(result["choices"]) == 2
    for i, choice in enumerate(result["choices"]):
        assert choice["index"] == i
        assert choice["finish_reason"] == ("stop", "length")[i]
        assert choice["message"]["content"] == f"answer{i}"
        assert choice["message"].get("reasoning_content") == (
            f"plan{i}" if visible else None
        )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "tail,reason", [(_CALL, "tool_calls"), (" to=user<|message|>done", "stop")]
)
def test_muse_single_terminal_event(asynchronous, tail, reason):
    choices = _stream(
        [
            _chunk((0, " to=self<|message|>pla", None)),
            _chunk((0, "n" + _SEP + tail, "stop")),
        ],
        asynchronous,
    )
    assert "".join(c["delta"].get("reasoning_content") or "" for c in choices) == "plan"
    assert [c["finish_reason"] for c in choices] == [None] * (len(choices) - 1) + [
        reason
    ]
    if reason == "tool_calls":
        assert sum(len(c["delta"].get("tool_calls") or []) for c in choices) == 1
    else:
        assert "".join(c["delta"].get("content") or "" for c in choices) == "done"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fragmented", [False, True])
def test_muse_interleaved_commentary(asynchronous, fragmented):
    raw = _CALL + _SEP + " to=commentary<|message|>working" + _SEP + _CALL
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    assert MuseToolParser().extract_tool_calls(text) == [
        (None, "a", {}),
        ("working", None, None),
        (None, "a", {}),
    ]
    chunks = [_chunk((0, part, None)) for part in (list(raw) if fragmented else [raw])]
    choices = _stream(chunks + [_chunk((0, "", "stop"))], asynchronous)
    events = []
    for choice in choices:
        delta = choice["delta"]
        if delta.get("content"):
            events.append(delta["content"])
        for call in delta.get("tool_calls") or []:
            events.append(str(call["index"]))
    assert "".join(events) == "0working1"
    assert choices[-1]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("tail", ["", "<|eot|>", "<|end_of_text|>"])
def test_muse_no_empty_flush(asynchronous, chat, tail):
    chunks = [
        _chunk((0, " to=user<|message|>ok", None), chat=chat),
        _chunk((0, tail, "stop"), chat=chat),
    ]
    choices = _stream(chunks, asynchronous, use_tools=False)
    assert [c["finish_reason"] for c in choices] == [None, "stop"]
    assert choices[0]["delta"]["content"] == "ok"
    assert not choices[1]["delta"].get("content")


@pytest.mark.parametrize("prefix", ["", " to=commentary<|message|>working" + _SEP])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_muse_truncated_tool_output(prefix, asynchronous):
    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.reasoning_parser = MuseReasoningParser()
    model.tool_parser = MuseToolParser()
    family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    raw = prefix + _CALL.split("</atem:invoke>")[0]
    expected = "working" if prefix else ""
    result = model._post_process_completion(
        family,
        "muse",
        _chunk((0, raw, "length")),
        tools=[{"type": "function", "function": {"name": "a"}}],
    )["choices"][0]
    assert result["finish_reason"] == "length"
    assert result["message"]["content"] == expected
    assert not result["message"]["tool_calls"]
    choices = _stream([_chunk((0, raw, "length"))], asynchronous)
    assert "".join(c["delta"].get("content") or "" for c in choices) == expected
    assert not any(c["delta"].get("tool_calls") for c in choices)
    assert choices[-1]["finish_reason"] == "length"


@pytest.mark.parametrize("visible", [True, False])
def test_muse_no_tools(visible):
    raw = (
        " to=self<|message|>plan" + _SEP + _CALL + _SEP + " to=user<|message|>ok<|eot|>"
    )
    shared = MuseReasoningParser(visible)
    tools = [{"type": "function", "function": {"name": "a"}}]
    parser = shared.for_request(None)
    assert shared.for_request(tools) is shared
    assert "<atem:function_calls>" in shared.extract_reasoning_content(raw)[1]
    assert shared.for_request([]).extract_reasoning_content(raw)[1] == "ok"
    assert parser.extract_reasoning_content(raw) == ("plan" if visible else None, "ok")
    chunks = [
        parser.extract_reasoning_content_streaming(raw[:i], raw[: i + 1], c)
        for i, c in enumerate(raw)
    ]
    assert "".join(c.get("content") or "" for c in chunks) == "ok"
    assert "".join(c.get("reasoning_content") or "" for c in chunks) == (
        "plan" if visible else ""
    )


_PARAM = '<atem:parameter name="x">1</atem:parameter>'


@pytest.mark.parametrize(
    "body,required,expected",
    [
        ('<atem:parameter name="x">1', [], None),
        (_PARAM * 2, [], None),
        *[
            (_PARAM.replace(">1<", f">{value}<"), [], None)
            for value in ("1e999", "NaN", "Infinity", "-Infinity", '{"x":[1e999]}')
        ],
        (_PARAM.replace(">1<", '>["NaN",1.5]<'), [], {"x": ["NaN", 1.5]}),
        ("", ["x"], None),
        ("", [], {}),
        (_PARAM, ["x"], {"x": 1}),
    ],
)
def test_muse_parameter_validation(body, required, expected):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    raw = _CALL.replace("</atem:invoke>", body + "</atem:invoke>")
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    parser = MuseToolParser()
    function = {"name": "a", "parameters": {"type": "object", "required": required}}
    token = request_tools_var.set([{"type": "function", "function": function}])
    try:
        calls = parser.extract_tool_calls(text)
        events = [
            parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            for i, c in enumerate(text)
        ]
        assert calls == (
            [("", None, None)] if expected is None else [(None, "a", expected)]
        )
        assert list(filter(None, events)) == (
            [] if expected is None else [(None, "a", expected, 0)]
        )
    finally:
        request_tools_var.reset(token)


def test_default_parser_for_request():
    parser = ReasoningParser()
    assert parser.for_request(None) is parser
    assert (
        parser.for_request([{"type": "function", "function": {"name": "a"}}]) is parser
    )


_EXAMPLE = "<|start|>assistant" + _CALL + " end"
_SPLIT_EOM = " to=commentary<|message|>A<|eo" + _SEP + " to=user<|message|>m|>"
_TOKEN = "The token <|start|>assistant means start."
_UNDECLARED = _CALL.replace("to=a", "to=b").replace('name="a"', 'name="b"')


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize(
    "raw, expected, names",
    [
        (_UNDECLARED, "", []),
        (" to=self<|message|>plan" + _CALL, "", ["a"]),
        (" to=self<|message|>plan" + _CALL.lstrip(), "", ["a"]),
        (_CALL.replace("to=a", "to=tool"), "", ["a"]),
        (_UNDECLARED.replace("to=b", "to=tool"), "", []),
        (_CALL.replace("to=a", "to=b"), "", []),
        (_SPLIT_EOM + "B", "A<|eom|>B", []),
        (_SPLIT_EOM + _EXAMPLE, "A<|eom|>" + _EXAMPLE, []),
        (_SPLIT_EOM + _EXAMPLE + _SEP + _CALL, "A<|eom|>" + _EXAMPLE, ["a"]),
        (
            " to=user<|message|>A<|eo" + _SEP + " to=commentary<|message|>m|>B",
            "A<|eom|>B",
            [],
        ),
        (" to=user<|message|><|sta", "<|sta", []),
        (" to=user<|message|><tag> <|eo", "<tag> <|eo", []),
        (" to=user<|message|>" + _TOKEN, _TOKEN, []),
        (" to=user<|message|>" + _EXAMPLE, _EXAMPLE, []),
        (" to=user<|message|>Example: " + _EXAMPLE, "Example: " + _EXAMPLE, []),
        (" to=user<|message|>" + _EXAMPLE + _SEP + _CALL, _EXAMPLE, ["a"]),
        (_CALL + _SEP + " to=user<|message|>" + _EXAMPLE, _EXAMPLE, ["a"]),
        (_UNDECLARED + _SEP + _CALL, "", ["a"]),
        (" to=user<|message|>" + _CALL, _CALL, []),
        (" to=commentary<|message|>" + _CALL + _SEP + _CALL, _CALL, ["a"]),
    ],
)
def test_muse_tool_boundaries(raw, expected, names, asynchronous, fragmented):
    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.reasoning_parser = MuseReasoningParser()
    model.tool_parser = MuseToolParser()
    family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    result = model._post_process_completion(
        family,
        "muse",
        _chunk((0, raw, "stop")),
        tools=[{"type": "function", "function": {"name": "a"}}],
    )["choices"][0]
    reason = "tool_calls" if names else "stop"
    assert result["finish_reason"] == reason
    message = result["message"]
    assert message["content"] == expected
    assert [call["function"]["name"] for call in message["tool_calls"]] == names

    chunks = [_chunk((0, part, None)) for part in (list(raw) if fragmented else [raw])]
    choices = _stream(chunks + [_chunk((0, "", "stop"))], asynchronous)
    assert "".join(c["delta"].get("content") or "" for c in choices) == expected
    calls = [call for c in choices for call in c["delta"].get("tool_calls") or []]
    assert [call["function"]["name"] for call in calls] == names
    assert [call["index"] for call in calls] == list(range(len(names)))
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == [reason]


@pytest.mark.parametrize("body", [_TOKEN, _EXAMPLE, "<tag>text</tag>"])
def test_muse_literal_without_tools(body):
    parser = MuseReasoningParser().for_request(None)
    raw = " to=user<|message|>" + body + "<|eot|>"
    assert parser.extract_reasoning_content(raw) == (None, body)
    chunks = [
        parser.extract_reasoning_content_streaming(raw[:i], raw[: i + 1], c)
        for i, c in enumerate(raw)
    ]
    assert "".join(chunk.get("content") or "" for chunk in chunks) == body


def test_muse_nonfinite_string_parameter():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    token = request_tools_var.set(
        [{"type": "function", "function": {"name": "a", "parameters": schema}}]
    )
    try:
        raw = _CALL.replace(
            "</atem:invoke>", _PARAM.replace(">1<", ">NaN<") + "</atem:invoke>"
        )
        _, text = MuseReasoningParser().extract_reasoning_content(raw)
        assert MuseToolParser().extract_tool_calls(text) == [(None, "a", {"x": "NaN"})]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize("middle", ["", _CALL + _SEP])
def test_muse_multi_channel_stream_without_tools(asynchronous, fragmented, middle):
    raw = (
        " to=commentary<|message|>working"
        + _SEP
        + middle
        + " to=user<|message|>ok<|eot|>"
    )
    chunks = [_chunk((0, part, None)) for part in (list(raw) if fragmented else [raw])]
    choices = _stream(chunks + [_chunk((0, "", "stop"))], asynchronous, use_tools=False)
    assert "".join(c["delta"].get("content") or "" for c in choices) == "workingok"
    assert not any(c["delta"].get("tool_calls") for c in choices)
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"]


@pytest.mark.parametrize("visible", [True, False])
def test_spark_implicit_reasoning(visible):
    raw = "<|message|>one" + _SEP + "<|message|>two" + _SEP + " to=user<|message|>ok"
    parser = MuseReasoningParser(visible).for_request(None)
    assert parser.extract_reasoning_content(raw) == (
        "onetwo" if visible else None,
        "ok",
    )
    ds = [
        parser.extract_reasoning_content_streaming(raw[:i], raw[: i + 1], c)
        for i, c in enumerate(raw)
    ]
    assert "".join(d.get("reasoning_content") or "" for d in ds) == (
        "onetwo" if visible else ""
    )
    assert "".join(d.get("content") or "" for d in ds) == "ok"


def _muse_engine(engine):
    model = object.__new__(engine)
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    model.reasoning_parser = MuseReasoningParser(True)
    model._model_config = {}
    model.model_uid = "muse"
    return model


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
@pytest.mark.parametrize("name", ["self", "user", "commentary"])
def test_muse_reserved_tools(engine, name):
    import asyncio

    model = _muse_engine(engine)
    chat = (
        engine.async_chat.__wrapped__ if engine is VLLMMultiModel else engine.async_chat
    )
    from ....api.restful_api import InferenceRequestRejected, RESTfulAPI
    from ....core.exceptions import InvalidModelRequestError

    with pytest.raises(InvalidModelRequestError, match=name) as exc:
        asyncio.run(
            chat(
                model, [], {"tools": [{"type": "function", "function": {"name": name}}]}
            )
        )
    with pytest.raises(InferenceRequestRejected) as response:
        RESTfulAPI.handle_request_limit_error(exc.value, sanitize=True)
    assert response.value.status_code == 400
    assert name in response.value.detail


def _native_schema(fmt):
    return {
        "native_json_schema": '{"type":"object"}',
        "empty_schema_dict": {},
        "empty_schema_string": "{}",
    }[fmt]


_JSON_FORMATS = [
    (engine, fmt)
    for engine in (VLLMMultiModel, SGLANGVisionModel)
    for fmt in ("json_object", "json_schema")
] + [
    (SGLANGVisionModel, fmt)
    for fmt in ("native_json_schema", "empty_schema_dict", "empty_schema_string")
]


@pytest.mark.parametrize("engine,fmt", _JSON_FORMATS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_tools", [False, True])
def test_muse_raw_json(engine, stream, fmt, with_tools):
    import asyncio
    from unittest.mock import AsyncMock

    model = _muse_engine(engine)
    chat = (
        engine.async_chat.__wrapped__ if engine is VLLMMultiModel else engine.async_chat
    )
    raw = '{"answer":42}'

    async def feed():
        for c in raw:
            yield _chunk((0, c, None))
        yield _chunk((0, "", "stop"))

    async def run():
        config = {"stream": stream, "response_format": {"type": fmt}}
        tools = (
            [{"type": "function", "function": {"name": "a"}}] if with_tools else None
        )
        if tools:
            config.update(tools=iter(tools), tool_choice="auto")
        if fmt == "json_schema":
            config["response_format"]["json_schema"] = {
                "name": "answer",
                "schema": {"type": "object"},
            }
        if engine is SGLANGVisionModel and fmt not in ("json_object", "json_schema"):
            config.pop("response_format")
            config["json_schema"] = _native_schema(fmt)

        async def prepare(messages, request):
            declared = list(request.pop("tools", []))
            assert declared == (tools or [])
            if engine is VLLMMultiModel:
                return {}, declared, {}, request
            return "prompt", None, declared, {}, request

        model._prepare_chat_inputs = prepare
        model.async_generate = AsyncMock(
            return_value=feed() if stream else {**_chunk((0, raw, "stop")), "usage": {}}
        )
        result = await chat(model, [], config)
        if stream:
            return "".join(
                [c["choices"][0]["delta"].get("content") or "" async for c in result]
            )
        return result["choices"][0]["message"]["content"]

    assert asyncio.run(run()) == raw


@pytest.mark.parametrize(
    "config, expected",
    [
        ({}, None),
        ({"json_schema": None}, None),
        ({"json_schema": {}}, {}),
        ({"json_schema": "{}"}, {}),
        ({"json_schema": {"type": "object"}}, {"type": "object"}),
        (
            {"json_schema": None, "response_format": {"type": "json_object"}},
            {"type": "object"},
        ),
        (
            {
                "json_schema": None,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": {"type": "integer"}},
                },
            },
            {"type": "integer"},
        ),
    ],
)
def test_muse_sglang_sampling(config, expected):
    import asyncio
    import json
    from unittest.mock import AsyncMock

    from ..core import chat_context_var
    from ..sglang.core import LARGE_MODEL_SGLANG_LAUNCH_TIMEOUT

    model = _muse_engine(SGLANGVisionModel)
    assert model._get_launch_timeout() == LARGE_MODEL_SGLANG_LAUNCH_TIMEOUT
    model._active_request_ids = set()
    model._non_stream_generate = AsyncMock(
        return_value={
            "text": "42" if expected == {"type": "integer"} else "{}",
            "meta_info": {
                "finish_reason": "stop",
                "prompt_tokens": 1,
                "completion_tokens": 1,
            },
        }
    )
    model.abort_request = AsyncMock()
    token = chat_context_var.set({"enable_thinking": False})
    try:
        result = asyncio.run(model.async_generate("prompt", config))
        assert result["choices"][0]["finish_reason"] == "stop"
        model.abort_request.assert_not_awaited()
        params = model._non_stream_generate.call_args.kwargs
        if expected is None:
            assert "json_schema" not in params
        else:
            assert json.loads(params["json_schema"]) == expected
        assert params["skip_special_tokens"] is False
    finally:
        chat_context_var.reset(token)


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
def test_muse_custom_and_python(engine, monkeypatch):
    from types import SimpleNamespace

    from ..tool_parsers import muse_tool_parser

    model = _muse_engine(engine)
    model.reasoning_parser = None
    family = model.model_family.copy(deep=True)
    family.model_name = "custom-muse"
    family.model_family = "Muse-Spark-Open"
    family.architectures = None
    family = CustomLLMFamilyV2.parse_raw(family.json())
    model.model_family = family
    assert muse_tool_parser.is_muse_family(family)
    model.prepare_parse_reasoning_content(True)
    assert isinstance(model.reasoning_parser, MuseReasoningParser)
    assert family.has_architecture("MuseSparkForConditionalGeneration")
    monkeypatch.setattr(muse_tool_parser, "sys", SimpleNamespace(version_info=(3, 10)))
    assert "3.11" in engine.match_json(family, family.model_specs[0], "none")[1]
    with pytest.raises(ValueError, match="Python"):
        engine.validate_launch(family)


@pytest.mark.parametrize("visible", [True, False])
def test_muse_request_visibility(visible):
    from ..core import chat_context_var

    parser = MuseReasoningParser(not visible)
    token = chat_context_var.set({"reasoning_content": visible})
    try:
        raw = " to=self<|message|>plan" + _CALL
        reasoning, content = parser.extract_reasoning_content(raw)
        assert reasoning == ("plan" if visible else None)
        assert MuseToolParser().extract_tool_calls(content) == [(None, "a", {})]
        ds = [
            parser.extract_reasoning_content_streaming(raw[:i], raw[: i + 1], c)
            for i, c in enumerate(raw)
        ]
        assert "".join(d.get("reasoning_content") or "" for d in ds) == (
            reasoning or ""
        )
        assert "".join(d.get("content") or "" for d in ds) == content
    finally:
        chat_context_var.reset(token)


def test_muse_literal_parameter():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    value = '<atem:parameter name="x">'
    raw = _CALL.replace(
        "</atem:invoke>", _PARAM.replace(">1<", ">" + value + "<") + "</atem:invoke>"
    )
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    schema = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        parser = MuseToolParser()
        assert parser.extract_tool_calls(text) == [(None, "a", {"x": value})]
        events = [
            parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            for i, c in enumerate(text)
        ]
        assert list(filter(None, events)) == [(None, "a", {"x": value}, 0)]
    finally:
        request_tools_var.reset(token)


def test_muse_multimodal_tool_replay():
    from jinja2 import Environment, StrictUndefined

    from ..utils import ChatModelMixin

    # Minimal native template contract. Results may arrive out of call order.
    template = """
    {%- set names = {} -%}
    {%- for message in messages -%}
      {%- if message.role == 'user' -%}
        {%- for item in message.content -%}
          {%- if item.type == 'image_url' -%}<|image|>
          {%- else -%}{{ item.text }}{%- endif -%}
        {%- endfor -%}
      {%- elif message.role == 'assistant' -%}
        {%- for tc in message.tool_calls -%}
          {%- set _ = names.update({tc.id: tc.function.name}) -%}
          {%- set args = tc.function.arguments -%}
          to={{ tc.function.name }}<|message|>
          {%- for key, value in args.items() -%}
            <atem:parameter name="{{ key }}">{{ value }}</atem:parameter>
          {%- endfor -%}
        {%- endfor -%}
      {%- elif message.role == 'tool' -%}
        {{ names[message.tool_call_id] }}={{ message.content }}
      {%- endif -%}
    {%- endfor -%}
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "first"}},
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": "second"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "one",
                    "type": "function",
                    "function": {"name": "left", "arguments": '{"image":1}'},
                },
                {
                    "id": "two",
                    "type": "function",
                    "function": {"name": "right", "arguments": '{"image":2}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "two", "content": "blue"},
        {"role": "tool", "tool_call_id": "one", "content": "red"},
    ]
    prepared = ChatModelMixin()._prepare_chat_template_messages(messages, template)
    assert [
        part["image_url"]["url"]
        for part in prepared[0]["content"]
        if part["type"] == "image_url"
    ] == ["first", "second"]
    rendered = (
        Environment(undefined=StrictUndefined)
        .from_string(template)
        .render(messages=prepared)
    )
    assert rendered == (
        "<|image|>compare<|image|>"
        'to=left<|message|><atem:parameter name="image">1</atem:parameter>'
        'to=right<|message|><atem:parameter name="image">2</atem:parameter>'
        "right=blueleft=red"
    )


@pytest.mark.parametrize("engine,fmt", _JSON_FORMATS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "a"}}]
)
def test_muse_forced_tools_with_json(engine, stream, fmt, choice):
    import asyncio
    from unittest.mock import AsyncMock

    from ....core.exceptions import InvalidModelRequestError

    model = _muse_engine(engine)
    model._prepare_chat_inputs = AsyncMock()
    model.async_generate = AsyncMock()
    chat = (
        engine.async_chat.__wrapped__ if engine is VLLMMultiModel else engine.async_chat
    )
    response_format = {"type": fmt}
    if fmt == "json_schema":
        response_format["json_schema"] = {
            "name": "answer",
            "schema": {"type": "object"},
        }
    config = {
        "stream": stream,
        "response_format": response_format,
        "tools": [{"type": "function", "function": {"name": "a"}}],
        "tool_choice": choice,
    }
    if engine is SGLANGVisionModel and fmt not in ("json_object", "json_schema"):
        config.pop("response_format")
        config["json_schema"] = _native_schema(fmt)
    with pytest.raises(InvalidModelRequestError, match="forced tool_choice"):
        asyncio.run(chat(model, [], config))
    model._prepare_chat_inputs.assert_not_awaited()
    model.async_generate.assert_not_awaited()
