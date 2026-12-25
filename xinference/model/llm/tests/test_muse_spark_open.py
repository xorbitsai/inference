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
    assert "hybrid" in family.model_ability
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
        from ..memory import (
            ModelLayersInfo,
            estimate_llm_gpu_memory_details,
            unsupported_memory_reason,
        )

        assert not unsupported_memory_reason(metadata)
        assert len(metadata.attention_layers()) == 62
        assert metadata.num_experts == 256 and metadata.num_experts_per_tok == 8
        assert metadata.vision.spatial_merge_size == 2
        assert metadata.weights_source == metadata.config_source.replace(
            "config.json", "model.safetensors.index.json"
        )
        assert len(metadata.weights_sha256) == 64
        assert metadata.weights_bytes == (533010718720 if suffix else 1644333137920)
        info = ModelLayersInfo.from_metadata(metadata)
        estimate = estimate_llm_gpu_memory_details(
            info, 816, q, 4096, fmt, engine="vllm"
        )
        assert abs(estimate.model_mem - metadata.weights_bytes / 1024**2) < 1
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


@pytest.mark.parametrize(
    "cached,runtime,accepted",
    [(None, "0.33.0", True), ("0.32.0", "0.34.0", True), ("0.34.0", "0.32.0", False)],
)
def test_muse_load_uses_runtime_version(monkeypatch, cached, runtime, accepted):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from packaging.version import Version

    from ..vllm import core

    model = object.__new__(VLLMMultiModel)
    model.model_family = match_llm("Muse-Spark-Open", "fp4", 816, "FP4")
    monkeypatch.setattr(core, "VLLM_VERSION", Version(cached) if cached else None)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=runtime))
    load = Mock()
    monkeypatch.setattr(core.VLLMModel, "load", load)
    if accepted:
        model.load()
        load.assert_called_once()
    else:
        with pytest.raises(ValueError, match="requires vLLM >= 0.33.0"):
            model.load()
        load.assert_not_called()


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


@pytest.mark.parametrize(
    "engine,fmt",
    _JSON_FORMATS
    + [
        (e, fmt)
        for e in (VLLMMultiModel, SGLANGVisionModel)
        for fmt in ("anthropic", "empty_alias")
    ],
)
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
        if fmt == "anthropic":
            config["_anthropic_request"] = True
        if fmt in ("anthropic", "empty_alias"):
            config["response_format"]["type"] = "json_schema"
        if fmt in ("json_schema", "anthropic"):
            config["response_format"]["json_schema"] = {
                "name": "answer",
                "schema": {"type": "object"},
            }
        if engine is SGLANGVisionModel and fmt not in (
            "json_object",
            "json_schema",
            "anthropic",
            "empty_alias",
        ):
            config.pop("response_format")
            config["json_schema"] = _native_schema(fmt)

        if fmt == "empty_alias":
            config["response_format"]["json_schema"] = {
                "name": "answer",
                "schema_": None,
                "schema": {},
            }
            if engine is VLLMMultiModel:
                config["guided_json"] = None
        if fmt == "json_object" and engine is VLLMMultiModel:
            config["guided_json_object"] = False

        async def prepare(messages, request):
            if fmt == "empty_alias":
                assert request["response_format"]["json_schema"]["schema_"] == {}
                assert "guided_json" not in request
            if fmt == "json_object":
                assert "guided_json_object" not in request
            declared = list(request.pop("tools", []))
            assert declared == (tools or [])
            context = request.get("chat_template_kwargs", {})
            if fmt == "anthropic":
                assert context["enable_thinking"] is False
            if engine is VLLMMultiModel:
                return {}, declared, context, request
            return "prompt", None, declared, context, request

        model._prepare_chat_inputs = prepare
        model.async_generate = AsyncMock(
            return_value=feed() if stream else {**_chunk((0, raw, "stop")), "usage": {}}
        )
        result = await chat(model, [], config)
        assert not model.async_generate.await_args.kwargs["tools"]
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


@pytest.mark.parametrize(
    "value", ['<atem:parameter name="x">', "a</atem:invoke>b", "</atem:invoke>"]
)
def test_muse_literal_parameter(value):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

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
        events.extend(parser.flush_streaming_tool_calls(text, "stop"))
        assert list(filter(None, events)) == [(None, "a", {"x": value}, 0)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
def test_muse_multimodal_tool_replay(engine, monkeypatch):
    import asyncio
    import sys
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from jinja2 import Environment, StrictUndefined

    # Minimal native template contract. Results may arrive out of call order.
    template = """
    {{- tools[0].function.name -}}{%- set names = {} -%}
    {%- for message in messages -%}
      {%- if message.role == 'user' -%}
        {%- for item in message.content -%}
          {%- if item.type == 'image' -%}<|image|>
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
        {{ names[message.tool_call_id] }}={{ message.content[0].text }}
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
    model = _muse_engine(engine)
    model.model_family = model.model_family.copy(deep=True)
    model.model_family.chat_template = None

    def render(messages, **kwargs):
        return (
            Environment(undefined=StrictUndefined)
            .from_string(template)
            .render(messages=messages, **kwargs)
        )

    tokenizer = SimpleNamespace(chat_template=template, apply_chat_template=render)

    def vision(messages, **kwargs):
        images = [
            item["image"] for item in messages[0]["content"] if item["type"] == "image"
        ]
        return (images, None, {}) if kwargs else (images, None)

    media = SimpleNamespace(
        process_vision_info=vision, process_mm_info=None, process_audio_info=None
    )
    monkeypatch.setattr(
        engine.__module__ + ".materialize_messages_media", lambda *args: None
    )
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", media)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", media)
    config = {"tools": [{"type": "function", "function": {"name": "inspect"}}]}
    if engine is VLLMMultiModel:
        model._get_chat_template_and_tokenizer = AsyncMock(
            return_value=(template, tokenizer)
        )
        config["stop_token_ids"] = []
        inputs, *_ = asyncio.run(model._prepare_chat_inputs(messages, config))
        rendered = inputs["prompt"]
        images = inputs["multi_modal_data"]["image"]
    else:
        model._get_tokenizer = lambda *args: tokenizer
        rendered, images, *_ = asyncio.run(model._prepare_chat_inputs(messages, config))
    assert images == ["first", "second"]
    assert rendered == (
        "inspect<|image|>compare<|image|>"
        'to=left<|message|><atem:parameter name="image">1</atem:parameter>'
        'to=right<|message|><atem:parameter name="image">2</atem:parameter>'
        "right=blueleft=red"
    )


@pytest.mark.parametrize(
    "engine,fmt",
    _JSON_FORMATS + [(e, None) for e in (VLLMMultiModel, SGLANGVisionModel)],
)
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
    if fmt is None:
        config.pop("response_format")
    elif engine is SGLANGVisionModel and fmt not in ("json_object", "json_schema"):
        config.pop("response_format")
        config["json_schema"] = _native_schema(fmt)
    with pytest.raises(InvalidModelRequestError, match="forced tool_choice"):
        asyncio.run(chat(model, [], config))
    model._prepare_chat_inputs.assert_not_awaited()
    model.async_generate.assert_not_awaited()


@pytest.mark.parametrize("fmt,q", [("fp4", "FP4"), ("pytorch", "none")])
def test_muse_sglang_expert_parallelism(fmt, q):
    model = _muse_engine(SGLANGVisionModel)
    model.model_family = match_llm("Muse-Spark-Open", fmt, 816, q)
    model.model_spec = model.model_family.model_specs[0]
    model._n_worker = 2
    model._get_cuda_count = lambda: 8
    assert model._sanitize_model_config({})["ep_size"] == 16
    assert model._sanitize_model_config({"tp_size": 8, "ep_size": 8})["ep_size"] == 8
    for config in [{"ep_size": 1}, {"tp_size": 3}]:
        with pytest.raises(ValueError, match="ep_size"):
            model._sanitize_model_config(config)


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "a"}}, "none"]
)
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("omitted", [False, True])
def test_muse_anthropic_tool_choice(engine, choice, stream, monkeypatch, omitted):
    import asyncio
    from types import MethodType
    from unittest.mock import AsyncMock

    model = _muse_engine(engine)
    if engine is VLLMMultiModel:
        monkeypatch.setattr(engine.__module__ + ".StructuredOutputsParams", object)
        model.async_chat = MethodType(engine.async_chat.__wrapped__, model)

    async def prepare(messages, config):
        context = config["chat_template_kwargs"]
        assert not config.get("tools")
        if choice != "none":
            assert config["response_format"]["type"] == "json_schema"
        if engine is VLLMMultiModel:
            return {}, None, context, config
        return "prompt", None, None, context, config

    model._prepare_chat_inputs = prepare
    raw = (
        '[{"name":"a","arguments":{}}]' if choice != "none" else " to=user<|message|>ok"
    )

    async def feed():
        yield _chunk((0, raw, None))
        yield _chunk((0, "", "stop"))

    model.async_generate = AsyncMock(
        return_value=(
            feed()
            if stream and choice == "none"
            else {**_chunk((0, raw, "stop")), "usage": {}}
        )
    )

    async def run():
        config = {
            "_anthropic_request": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": stream,
            "tool_choice": choice,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "user" if choice == "none" else "a"},
                }
            ],
        }
        if isinstance(choice, dict):
            config["tools"].append({"type": "function", "function": {"name": "user"}})
        if omitted and choice != "none":
            config.pop("chat_template_kwargs")
        result = await model.async_chat([], config)
        if choice == "none" and stream:
            assert (
                "".join(
                    [
                        c["choices"][0]["delta"].get("content") or ""
                        async for c in result
                    ]
                )
                == "ok"
            )
        elif choice == "none":
            assert result["choices"][0]["message"]["content"] == "ok"
        elif stream:
            chunks = [c async for c in result]
            calls = [
                t
                for c in chunks
                for ch in c["choices"]
                for t in ch["delta"].get("tool_calls") or []
            ]
            assert calls[0]["function"]["name"] == "a"
        else:
            assert (
                result["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
                == "a"
            )

    asyncio.run(run())


@pytest.mark.parametrize("gap", ["", "\n  "])
@pytest.mark.parametrize("args", [{}, {"x": "OK"}])
@pytest.mark.parametrize("prefix", [False, True])
def test_muse_recover_after_unclosed_parameter(gap, args, prefix):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    first = '<atem:invoke name="a"></atem:invoke>' if prefix else ""
    broken = '<atem:invoke name="a"><atem:parameter name="x">hello</atem:invoke>'
    parameter = '<atem:parameter name="x">OK</atem:parameter>' if args else ""
    raw = (
        " to=tool<|message|><atem:function_calls>"
        f'{first}{broken}{gap}<atem:invoke name="b">{parameter}</atem:invoke>'
        "</atem:function_calls>"
    )
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    schema = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set(
        [{"function": {"name": name, "parameters": schema}} for name in ("a", "b")]
    )
    try:
        parser = MuseToolParser()
        truncated = text.split("</atem:function_calls>")[0]
        assert (
            parser.extract_tool_calls_streaming(
                [truncated[:-1]], truncated, truncated[-1]
            )
            is None
        )
        expected = ([(None, "a", {})] if prefix else []) + [(None, "b", args)]
        assert parser.extract_tool_calls(text + "<|eom|>") == expected
        events = [
            parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            for i, c in enumerate(text)
        ]
        assert len(list(filter(None, events))) == int(prefix)
        events.append(
            parser.extract_tool_calls_streaming([text], text + "<|eom|>", "<|eom|>")
        )
        assert list(filter(None, events)) == [
            (*call, index) for index, call in enumerate(expected)
        ]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("recipient", ["a", "tool"])
@pytest.mark.parametrize("embedded", ["a", "b"])
@pytest.mark.parametrize("gap", ["", "\n  "])
@pytest.mark.parametrize("wrapper", ["", "</atem:function_calls>"])
def test_muse_literal_sibling_in_string(recipient, embedded, gap, wrapper):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    value = f'hello</atem:invoke>{gap}<atem:invoke name="{embedded}"></atem:invoke>{wrapper}world'
    raw = (
        f" to={recipient}<|message|><atem:function_calls>"
        f'<atem:invoke name="a"><atem:parameter name="x">{value}</atem:parameter></atem:invoke>'
        "</atem:function_calls>"
    )
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    schema = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set(
        [{"function": {"name": name, "parameters": schema}} for name in ("a", "b")]
    )
    try:
        parser = MuseToolParser()
        expected = (None, "a", {"x": value})
        assert parser.extract_tool_calls(text) == [expected]
        events = []
        for i, char in enumerate(text):
            event = parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], char)
            if event:
                assert "</atem:parameter></atem:invoke>" in text[: i + 1]
                events.append(event)
        events.extend(parser.flush_streaming_tool_calls(text, "stop"))
        assert events == [(*expected, 0)]
        following = (
            text.rsplit("</atem:function_calls>", 1)[0]
            + '<atem:invoke name="a"></atem:invoke></atem:function_calls>'
        )
        assert parser.extract_tool_calls(following) == [expected, (None, "a", {})]
        streamed = [
            parser.extract_tool_calls_streaming([following[:i]], following[: i + 1], c)
            for i, c in enumerate(following)
        ]
        assert list(filter(None, streamed)) == [(*expected, 0), (None, "a", {}, 1)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("async_mode", [False, True])
def test_muse_multiple_siblings_after_broken_parameter(async_mode):
    raw = (
        " to=tool<|message|><atem:function_calls>"
        '<atem:invoke name="a"><atem:parameter name="x">bad</atem:invoke>'
        '<atem:invoke name="a"></atem:invoke>'
        '<atem:invoke name="a"><atem:parameter name="x">ok</atem:parameter></atem:invoke>'
        "</atem:function_calls>"
    )
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    assert MuseToolParser().extract_tool_calls(text + "<|eom|>") == [
        (None, "a", {}),
        (None, "a", {"x": "ok"}),
    ]
    next_channel = raw + _SEP + _CALL
    choices = _stream(
        [_chunk((0, c, None)) for c in next_channel] + [_chunk((0, "", "stop"))],
        async_mode,
    )
    assert [
        call["index"]
        for choice in choices
        for call in choice["delta"].get("tool_calls") or []
    ] == [0, 1, 2]
    for reason, suffix, expected in [
        ("stop", "", []),
        ("length", "", []),
        ("length", _SEP + " to=self<|message|>private", [0, 1]),
        ("stop", "<|eot|>", [0, 1]),
    ]:
        choices = _stream(
            [_chunk((0, c, None)) for c in raw] + [_chunk((0, suffix, reason))],
            async_mode,
        )
        calls = [
            call
            for choice in choices
            for call in choice["delta"].get("tool_calls") or []
        ]
        assert [call["index"] for call in calls] == expected


def test_muse_truncated_sibling_recovery():
    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.reasoning_parser = MuseReasoningParser()
    model.tool_parser = MuseToolParser()
    family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    raw = (
        " to=tool<|message|><atem:function_calls>"
        '<atem:invoke name="a"><atem:parameter name="x">hello</atem:invoke>'
        '<atem:invoke name="a"></atem:invoke></atem:function_calls>'
    )
    for text, reason, count in [
        (raw, "length", 0),
        (_CALL + _SEP + raw, "length", 1),
        (raw + _SEP + _CALL, "length", 2),
        (raw, "stop", 0),
        (raw, "tool_calls", 0),
        (raw + _SEP + " to=self<|message|>private", "length", 1),
        (raw + "<|eot|>", "stop", 1),
    ]:
        choice = model._post_process_completion(
            family,
            "muse",
            _chunk((0, text, reason)),
            tools=[{"type": "function", "function": {"name": "a"}}],
        )["choices"][0]
        assert choice["finish_reason"] == (
            "tool_calls" if count and reason == "stop" else reason
        )
        assert len(choice["message"]["tool_calls"]) == count


def test_muse_ambiguous_nested_argument():
    raw = (
        " to=tool<|message|><atem:function_calls>"
        '<atem:invoke name="a"><atem:parameter name="x">hello</atem:invoke>'
        '<atem:invoke name="b"><atem:parameter name="x">ok</atem:parameter></atem:invoke>'
        "world</atem:parameter></atem:invoke></atem:function_calls>"
    )
    _, text = MuseReasoningParser().extract_reasoning_content(raw)
    parser = MuseToolParser()
    assert parser.extract_tool_calls(text) == [("", None, None)]
    assert not any(
        parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
        for i, c in enumerate(text)
    )


@pytest.mark.parametrize(
    "cause",
    [None, "custom", 123, 200001, 200008, "<|eot|>", "<|eom|>", "<|end_of_text|>"],
)
def test_muse_stop_boundary(cause):
    from ..tool_parsers.muse_tool_parser import muse_stop_boundary

    expected = "<|eom|>" if cause in (200001, 200008) else ""
    assert muse_stop_boundary("stop", cause) == expected
    assert muse_stop_boundary({"type": "stop", "matched": cause}) == expected
    assert not muse_stop_boundary("length", cause)


@pytest.mark.parametrize("separate_stop", [False, True])
@pytest.mark.parametrize("tool_reply", [False, True])
@pytest.mark.parametrize("matched", [200008, "<|eot|>"])
def test_muse_sglang_single_terminal_chunk(separate_stop, tool_reply, matched):
    import asyncio

    model = _muse_engine(SGLANGVisionModel)
    model._active_request_ids = set()
    model.tool_parser = MuseToolParser()
    tools = [{"type": "function", "function": {"name": "a"}}]
    raw = (
        " to=tool<|message|><atem:function_calls>"
        '<atem:invoke name="a"><atem:parameter name="x">bad</atem:invoke>'
        '<atem:invoke name="a"></atem:invoke></atem:function_calls>'
        if tool_reply
        else " to=user<|message|>ok"
    )

    async def feed(*args, **kwargs):
        meta = {"prompt_tokens": 1, "completion_tokens": 2, "finish_reason": None}
        yield meta, raw[:-1]
        if separate_stop:
            yield meta, raw[-1]
        yield {
            **meta,
            "finish_reason": {"type": "stop", "matched": matched},
            "_muse_output_ids": [200008],
        }, ("" if separate_stop else raw[-1])

    async def collect():
        model._stream_generate = feed
        config = model._sanitize_chat_config({"stream": True})
        assert "<|eot|>" in config["stop"]
        stream = await model.async_generate("prompt", config, tools=tools)
        return [
            choice
            async for chunk in model._async_to_tool_completion_chunks(
                stream, tools=tools
            )
            for choice in chunk["choices"]
        ]

    choices = asyncio.run(collect())
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == [
        "tool_calls" if tool_reply else "stop"
    ]
    assert "".join(c["delta"].get("content") or "" for c in choices) == (
        "" if tool_reply else "ok"
    )
    assert [
        call["function"]["name"]
        for c in choices
        for call in c["delta"].get("tool_calls") or []
    ] == (["a"] if tool_reply else [])


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
@pytest.mark.parametrize("forced", [True, False])
def test_muse_anthropic_preflight(engine, forced, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from ..core import LLM

    model = _muse_engine(engine)
    if engine is VLLMMultiModel:
        monkeypatch.setattr(engine.__module__ + ".StructuredOutputsParams", object)
    monkeypatch.setattr(
        LLM,
        "prepare_anthropic_request",
        lambda self, messages, config: {
            "messages": messages,
            "generate_config": config,
        },
    )
    model.async_count_tokens = AsyncMock(return_value=1)
    config = (
        {"tool_choice": "required"}
        if forced
        else {"response_format": {"type": "json_schema"}}
    )
    prepared = asyncio.run(model.async_prepare_anthropic_request([], config))
    assert (
        prepared["generate_config"]["chat_template_kwargs"]["enable_thinking"] is False
    )
    assert "chat_template_kwargs" not in config


@pytest.mark.parametrize(
    "ref,expected",
    [
        ("#/$defs/id", "12345"),
        ("#/definitions/id", "12345"),
        ("#/$defs/num", 12345),
        ("#/$defs/cycle", "12345"),
        ("#/$defs/unknown", "12345"),
        (
            "literal",
            'hello</atem:invoke><atem:invoke name="b"><atem:parameter name="y">quoted',
        ),
    ],
)
def test_muse_named_string_arguments(ref, expected):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {
        "properties": {"x": {"$ref": ref} if ref != "literal" else {"type": "string"}},
        "$defs": {
            "id": {"$ref": "#/definitions/id"},
            "num": {"type": "integer"},
            "cycle": {"$ref": "#/$defs/cycle"},
        },
        "definitions": {"id": {"type": "string"}},
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        raw = (
            ' to=a<|message|><atem:function_calls><atem:invoke name="a">'
            f'<atem:parameter name="x">{expected}</atem:parameter></atem:invoke></atem:function_calls><|eom|>'
        )
        _, text = MuseReasoningParser().extract_reasoning_content(raw)
        parser = MuseToolParser()
        result = (None, "a", {"x": expected})
        assert parser.extract_tool_calls(text) == [result]
        events = [
            parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            for i, c in enumerate(text)
        ]
        assert list(filter(None, events)) == [(*result, 0)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("embedded", ["a", "b"])
@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "world",
        "</atem:function_calls>world",
        '<atem:invoke name="a"></atem:invoke>world',
        '<atem:invoke name="b"><atem:parameter name="z">42</atem:parameter></atem:invoke>world',
    ],
)
@pytest.mark.parametrize("branch", [None, "oneOf", "anyOf"])
def test_muse_complete_quoted_invocation(embedded, suffix, branch):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {"properties": {"x": {"type": "string"}}}
    if branch:
        schema = {branch: [schema, {"required": ["other"]}]}
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        inner = (
            f'hello</atem:invoke><atem:invoke name="{embedded}">'
            '<atem:parameter name="y">quoted</atem:parameter></atem:invoke>'
        )
        prefix = (
            "<|start|>assistant to=a<|message|><atem:function_calls>"
            '<atem:invoke name="a"><atem:parameter name="x">' + inner
        )
        text = (
            prefix
            + suffix
            + '</atem:parameter><atem:parameter name="n">2</atem:parameter></atem:invoke></atem:function_calls><|eom|>'
        )
        parser = MuseToolParser()
        expected = (None, "a", {"x": inner + suffix, "n": 2})
        assert parser.extract_tool_calls(prefix) == [("", None, None)]
        assert parser.extract_tool_calls(text) == [expected]
        for i, c in enumerate(text):
            event = parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            assert event == (
                (*expected, 0)
                if i + 1 == text.rindex("</atem:function_calls>")
                else None
            )
        following = (
            text.rsplit("</atem:function_calls>", 1)[0]
            + '<atem:invoke name="a"></atem:invoke></atem:function_calls><|eom|>'
        )
        assert parser.extract_tool_calls(following) == [expected, (None, "a", {})]
        assert parser.extract_tool_calls_streaming([], following, following) == [
            (*expected, 0),
            (None, "a", {}, 1),
        ]
    finally:
        request_tools_var.reset(token)


def test_muse_root_schema_reference():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {
        "$ref": "#/$defs/Input",
        "$defs": {"Input": {"$ref": "#/definitions/Args"}, "Id": {"type": "string"}},
        "definitions": {
            "Args": {
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/Id"}},
                "required": ["x"],
            }
        },
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        parser = MuseToolParser()
        for value in ("", "12345"):
            param = (
                f'<atem:parameter name="x">{value}</atem:parameter>' if value else ""
            )
            text = "<|start|>assistant" + _CALL.replace(
                "</atem:invoke>", param + "</atem:invoke>"
            )
            expected = (None, "a", {"x": value})
            assert parser.extract_tool_calls(text) == (
                [expected] if value else [("", None, None)]
            )
            events = [
                parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
                for i, c in enumerate(text)
            ]
            events.extend(parser.flush_streaming_tool_calls(text, "stop"))
            assert list(filter(None, events)) == ([(*expected, 0)] if value else [])
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("keys", ["x", "y", "xy"])
def test_muse_schema_sibling_constraints(keys):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {
        "$ref": "#/$defs/Args",
        "properties": {"y": {"type": "integer"}},
        "required": ["y"],
        "$defs": {"Args": {"properties": {"x": {"type": "string"}}, "required": ["x"]}},
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        params = "".join(
            f'<atem:parameter name="{key}">12345</atem:parameter>' for key in keys
        )
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>", params + "</atem:invoke>"
        )
        parser = MuseToolParser()
        expected = (None, "a", {"x": "12345", "y": 12345})
        assert parser.extract_tool_calls(text) == (
            [expected] if keys == "xy" else [("", None, None)]
        )
        assert parser.extract_tool_calls_streaming([], text, text) == (
            (*expected, 0) if keys == "xy" else None
        )
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("recipient", ["a", "tool"])
@pytest.mark.parametrize("examples", [1, 2])
@pytest.mark.parametrize("following", [False, True])
def test_muse_direct_invocation_examples(recipient, examples, following):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:

        def call(value):
            return f'<atem:invoke name="a"><atem:parameter name="x">{value}</atem:parameter></atem:invoke>'

        quoted = "example " + call("quoted") * examples
        value = quoted + "world"
        header = f"<|start|>assistant to={recipient}<|message|><atem:function_calls>"
        text = (
            header
            + call(value)
            + (call("real") if following else "")
            + "</atem:function_calls><|eom|>"
        )
        parser = MuseToolParser()
        expected = [(None, "a", {"x": value})]
        if following:
            expected.append((None, "a", {"x": "real"}))
        cut = text[: text.index("world")]
        assert parser.extract_tool_calls(cut) == [("", None, None)]
        assert parser.extract_tool_calls(text) == expected
        events = []
        for i, char in enumerate(text):
            event = parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], char)
            if event:
                assert i + 1 >= len(header + call(value))
                events.extend(event if isinstance(event, list) else [event])
        assert events == [(*item, index) for index, item in enumerate(expected)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("recipient", ["a", "tool"])
@pytest.mark.parametrize("ending", ["<|eom|>", "</atem:function_calls><|eom|>"])
@pytest.mark.parametrize("complete", [False, True])
def test_muse_nested_parameter_boundaries(recipient, ending, complete):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        opening = '<atem:invoke name="a"><atem:parameter name="x">'
        closing = "</atem:parameter></atem:invoke>"

        def call(value):
            return opening + value + closing

        header = f"<|start|>assistant to={recipient}<|message|><atem:function_calls>"
        value = call("one" + call("two") + "tail") + "world"
        if complete:
            body = call(value) + call("real")
            expected = [(None, "a", {"x": value}), (None, "a", {"x": "real"})]
        else:
            body = opening + call("one") + call("two")
            expected = []
        text = header + body + ending
        parser = MuseToolParser()
        assert parser.extract_tool_calls(text) == (expected or [("", None, None)])
        for i, c in enumerate(text):
            event = parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            if complete and i + 1 == len(
                header + call(value) + '<atem:invoke name="a">'
            ):
                assert event == (*expected[0], 0)
            elif complete and i + 1 == len(header + body + ending):
                assert event == (*expected[1], 1)
            else:
                assert event is None
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("recipient", ["a", "tool"])
@pytest.mark.parametrize("reason", ["stop", "length"])
@pytest.mark.parametrize("complete", [True, False])
def test_muse_nested_completion_without_outer_boundary(recipient, reason, complete):
    import asyncio
    import json

    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.model_uid = "muse"
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    model.reasoning_parser = MuseReasoningParser()
    model.tool_parser = MuseToolParser()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "a",
                "parameters": {"properties": {"x": {"type": "string"}}},
            },
        }
    ]
    start = '<atem:invoke name="a"><atem:parameter name="x">'
    close = "</atem:parameter></atem:invoke>"
    inner = '<atem:invoke name="b"><atem:parameter name="y">quoted' + close
    raw = f" to={recipient}<|message|><atem:function_calls>"
    if complete:
        value = "example " + inner + "world"
        raw += start + value + close + start + "real" + close + "</atem:function_calls>"
        expected = [{"x": value}, {"x": "real"}]
    else:
        raw += start + "hello</atem:invoke>" + inner + "world<|eom|>"
        expected = []
    full = model._post_process_completion(
        model.model_family, "muse", _chunk((0, raw, reason)), tools=tools
    )["choices"][0]

    async def feed():
        for c in raw:
            yield _chunk((0, c, None))
        yield _chunk((0, "", reason))

    async def collect():
        return [
            choice
            async for chunk in model._async_to_tool_completion_chunks(
                feed(), tools=tools
            )
            for choice in chunk["choices"]
        ]

    choices = asyncio.run(collect())
    streamed = [
        call for choice in choices for call in choice["delta"].get("tool_calls") or []
    ]
    for calls in (full["message"]["tool_calls"], streamed):
        assert [json.loads(call["function"]["arguments"]) for call in calls] == expected
    assert [
        choice["finish_reason"] for choice in choices if choice["finish_reason"]
    ] == [full["finish_reason"]]


@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("tools_enabled", [False, True])
def test_muse_visible_logprobs(visible, tools_enabled):
    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.model_uid = "muse"
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    tools = [{"type": "function", "function": {"name": "a"}}] if tools_enabled else None
    parser = MuseReasoningParser(visible).for_request(tools)
    model.reasoning_parser = parser
    model.tool_parser = MuseToolParser()
    tokens = [
        " to=self<|message|>",
        "answer",
        " private",
        _SEP + " to=user<|message|>",
        "answer",
    ]

    def chunk(parts, reason, offset=0):
        c = _chunk((0, "".join(parts), reason))
        c["choices"][0]["logprobs"] = {
            "tokens": parts,
            "token_logprobs": [-float(offset + i + 1) for i in range(len(parts))],
            "top_logprobs": [{}] * len(parts),
        }
        c["usage"] = {}
        return c

    def full(parts):
        c = chunk(parts, "stop")
        result = (
            model._post_process_completion(model.model_family, "muse", c, tools=tools)
            if tools
            else model._to_chat_completion(c, parser)
        )
        return result["choices"][0]["logprobs"]

    assert full(["".join(tokens)]) is None
    expected = full(tokens)
    assert [(e["token"], e["logprob"]) for e in expected["content"]] == [
        ("answer", -5.0)
    ]
    chunks = [chunk([part], None, i) for i, part in enumerate(tokens)] + [
        _chunk((0, "", "stop"))
    ]
    stream = (
        model._to_tool_completion_chunks(iter(chunks), tools=tools)
        if tools
        else model._to_chat_completion_chunks(iter(chunks), parser)
    )
    probs = [
        c["logprobs"] for item in stream for c in item["choices"] if c.get("logprobs")
    ]
    assert probs == [expected]


@pytest.mark.parametrize(
    "schema",
    [
        {"type": ["string", "null"]},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"$ref": "#/$defs/id"}, {"type": "null"}]},
        {"allOf": [{"$ref": "#/$defs/id"}]},
        {"$ref": "#/$defs/nullable"},
    ],
)
def test_muse_nullable_string(schema):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    root = {
        "properties": {"x": schema},
        "$defs": {
            "id": {"type": "string"},
            "nullable": {
                "anyOf": [{"$ref": "#/$defs/nullable"}, {"$ref": "#/$defs/id"}]
            },
        },
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": root}}])
    try:
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>",
            '<atem:parameter name="x">90210</atem:parameter></atem:invoke>',
        )
        p = MuseToolParser()
        assert p.extract_tool_calls(text) == [(None, "a", {"x": "90210"})]
        assert p.extract_tool_calls_streaming([], text, text) is None
        assert p.extract_tool_calls_streaming([text], text + "<|eom|>", "<|eom|>") == (
            None,
            "a",
            {"x": "90210"},
            0,
        )
    finally:
        request_tools_var.reset(token)


def test_muse_invalid_unicode():
    text = "<|start|>assistant" + _CALL.replace(
        "</atem:invoke>",
        r'<atem:parameter name="x">{"id":"\ud800"}</atem:parameter></atem:invoke>',
    )
    p = MuseToolParser()
    assert p.extract_tool_calls(text) == [("", None, None)]
    assert not p.extract_tool_calls_streaming([], text, text)


@pytest.mark.parametrize(
    "reason,matched,ids,expected",
    [
        ("stop", None, [1, 200001], True),
        ("stop", "custom", [200001], False),
        ("length", None, [200001], False),
        ("stop", None, [], False),
        ("stop", None, [3], False),
    ],
)
def test_muse_vllm_eos_recovery(reason, matched, ids, expected):
    from types import SimpleNamespace

    from ..tool_parsers.muse_tool_parser import muse_vllm_stop_boundary

    sample = SimpleNamespace(finish_reason=reason, stop_reason=matched, token_ids=ids)
    boundary = muse_vllm_stop_boundary(sample)
    text = (
        "<|start|>assistant to=tool<|message|><atem:function_calls>"
        '<atem:invoke name="a"><atem:parameter name="x">bad</atem:invoke>'
        '<atem:invoke name="a"></atem:invoke></atem:function_calls>'
    )
    p = MuseToolParser()
    assert p.extract_tool_calls(text + boundary) == (
        [(None, "a", {})] if expected else [("", None, None)]
    )
    assert p.extract_tool_calls_streaming([text], text + boundary, boundary) == (
        (None, "a", {}, 0) if expected else None
    )


def test_muse_native_chat_logprobs():
    from ..utils import ChatModelMixin

    parser = MuseReasoningParser().for_request(None)
    tokens = [" to=self<|message|>", "private", _SEP + " to=user<|message|>", "public"]
    raw = "".join(tokens)

    def probs():
        return {"content": [{"token": token, "logprob": -1.0} for token in tokens]}

    choice = {
        "message": {"content": raw},
        "logprobs": probs(),
        "finish_reason": "stop",
        "index": 0,
    }
    result = ChatModelMixin._to_chat_completion(
        {"object": "chat.completion", "choices": [choice]}, parser
    )
    chunk = {
        "object": "chat.completion.chunk",
        "choices": [
            {
                "delta": {"content": raw},
                "logprobs": probs(),
                "index": 0,
                "finish_reason": None,
            }
        ],
    }
    streamed = ChatModelMixin._to_chat_completion_chunk(chunk, parser, [""])
    for response in (result, streamed):
        assert response["choices"][0]["logprobs"] == {
            "content": [{"token": "public", "logprob": -1.0}]
        }


def test_muse_named_reserved_choice():
    from ....core.exceptions import InvalidModelRequestError
    from ..tool_parsers.muse_tool_parser import validate_muse_tools

    config = {
        "tools": [{"function": {"name": n}} for n in ("weather", "user")],
        "tool_choice": {"type": "function", "function": {"name": "user"}},
    }
    with pytest.raises(InvalidModelRequestError, match="reserves tool name"):
        validate_muse_tools(config, anthropic=True)


@pytest.mark.parametrize("fragmented", [True, False])
@pytest.mark.parametrize("asynchronous", [True, False])
@pytest.mark.parametrize("visible", [True, False])
@pytest.mark.parametrize("crossing", [None, "first", "last"])
def test_muse_mixed_tool_logprobs(fragmented, asynchronous, visible, crossing):
    import asyncio

    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.model_uid = "muse"
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    model.reasoning_parser = MuseReasoningParser(visible)
    model.tool_parser = MuseToolParser()
    tools = [{"type": "function", "function": {"name": "a"}}]
    tokens = [
        " to=self<|message|>",
        "answer",
        _SEP + " to=commentary<|message|>",
        "answer",
        _SEP + _CALL,
        _SEP + " to=user<|message|>",
        "done",
    ]

    if crossing:
        tokens[-1] = "answer"
        pos = 2 if crossing == "first" else 5
        tokens[pos : pos + 2] = [tokens[pos] + tokens[pos + 1]]

    def chunks():
        for i in range(len(tokens) if fragmented else 1):
            parts = tokens[i : i + 1] if fragmented else tokens
            c = _chunk((0, "".join(parts), None))
            c["choices"][0]["logprobs"] = {
                "tokens": parts,
                "token_logprobs": [-float(i + j + 1) for j in range(len(parts))],
            }
            yield c
        yield _chunk((0, "", "stop"))

    async def feed():
        for c in chunks():
            yield c

    async def collect():
        return [
            c async for c in model._async_to_tool_completion_chunks(feed(), tools=tools)
        ]

    result = (
        asyncio.run(collect())
        if asynchronous
        else list(model._to_tool_completion_chunks(chunks(), tools=tools))
    )
    entries = []
    segments = []
    for chunk in result:
        for choice in chunk["choices"]:
            text = choice["delta"].get("content")
            if not text:
                assert not choice.get("logprobs")
                continue
            segments.append(choice.get("logprobs"))
            if not choice.get("logprobs"):
                continue
            probs = choice["logprobs"]["content"]
            assert "".join(item["token"] for item in probs) == text
            entries.extend((item["token"], item["logprob"]) for item in probs)
    if crossing:
        assert [bool(p) for p in segments] == [crossing == "last", crossing == "first"]
        assert entries == [("answer", -6.0 if crossing == "first" else -4.0)]
        return
    assert entries == [("answer", -4.0), ("done", -7.0)]


@pytest.mark.parametrize("keys", ["x", "y", "xy"])
def test_muse_root_allof(keys):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    root = {
        "allOf": [
            {"$ref": "#/$defs/base"},
            {"allOf": [{"properties": {"y": {"type": "integer"}}, "required": ["y"]}]},
        ],
        "$defs": {
            "base": {
                "properties": {"x": {"type": ["string", "null"]}},
                "required": ["x"],
            }
        },
        "anyOf": [{"required": ["z"]}, {"required": ["x"]}],
        "oneOf": [{"required": ["other"]}, {"required": ["y"]}],
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": root}}])
    try:
        params = "".join(
            f'<atem:parameter name="{key}">90210</atem:parameter>' for key in keys
        )
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>", params + "</atem:invoke>"
        )
        parser = MuseToolParser()
        expected = (None, "a", {"x": "90210", "y": 90210})
        assert parser.extract_tool_calls(text) == (
            [expected] if keys == "xy" else [("", None, None)]
        )
        assert parser.extract_tool_calls_streaming([], text, text) == (
            (*expected, 0) if keys == "xy" else None
        )
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize(
    "prefix,complete_marker",
    [("<", False), ("<|eo", False), ("<|end_of_", False), ("<", True), ("<|eo", True)],
)
def test_muse_pending_marker_logprobs(prefix, complete_marker):
    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    model.model_uid = "muse"
    model.model_family = match_llm("Muse-Spark-Open", "pytorch", 816, "none")
    model.reasoning_parser = MuseReasoningParser()
    model.tool_parser = MuseToolParser()
    tools = [{"type": "function", "function": {"name": "a"}}]
    marker = "<|eom|>"

    first = [" to=commentary<|message|>", "x", prefix]
    if complete_marker:
        # A real EOM spans the two chunks and contributes no visible text.
        second = [marker[len(prefix) :], _SEP[len(marker) :] + _CALL]
    else:
        second = ["y", _SEP + _CALL]
    second.extend([_SEP + " to=user<|message|>", "answer"])

    def feed():
        for parts in (first, second):
            c = _chunk((0, "".join(parts), None))
            c["choices"][0]["logprobs"] = {
                "tokens": parts,
                "token_logprobs": [-float(i + 1) for i in range(len(parts))],
            }
            yield c
        yield _chunk((0, "", "stop"))

    result = model._to_tool_completion_chunks(feed(), tools=tools)
    rows = [
        (
            c["delta"].get("content"),
            [p["logprob"] for p in (c.get("logprobs") or {}).get("content", [])],
        )
        for chunk in result
        for c in chunk["choices"]
        if c["delta"].get("content")
    ]
    expected = [("x", [-2.0])]
    if not complete_marker:
        expected.append((prefix + "y", []))
    assert rows == expected + [("answer", [-4.0])]


@pytest.mark.parametrize("engine", [SGLANGVisionModel, VLLMMultiModel])
@pytest.mark.parametrize("terminal", ["<|eot|>", "<|end_of_text|>"])
@pytest.mark.parametrize("tools_enabled", [True, False])
def test_muse_engine_terminal_logprobs(engine, terminal, tools_enabled):
    from types import SimpleNamespace

    from ..utils import ChatModelMixin

    model = _muse_engine(engine)
    model.tool_parser = MuseToolParser()
    tools = [{"type": "function", "function": {"name": "a"}}] if tools_enabled else None
    tokens = [
        " to=self<|message|>",
        "private",
        _SEP + " to=user<|message|>",
        "answer",
        terminal,
    ]
    raw = "".join(tokens[:-1]) + ("<|eom|>" if tools else "")

    def chunk(reason):
        c = _chunk((0, raw, reason))
        if engine is SGLANGVisionModel:
            lp = engine._build_logprobs(
                {"output_token_logprobs": [(-1.0, i, t) for i, t in enumerate(tokens)]}
            )
        else:
            lp = engine._build_logprobs(
                SimpleNamespace(
                    token_ids=list(range(len(tokens))),
                    logprobs=[
                        {i: SimpleNamespace(decoded_token=t, logprob=-1.0)}
                        for i, t in enumerate(tokens)
                    ],
                )
            )
        c["choices"][0]["logprobs"] = lp
        c["usage"] = {}
        return c

    parser = model.reasoning_parser.for_request(tools)
    c = chunk("stop")
    full = (
        model._post_process_completion(model.model_family, "muse", c, tools=tools)
        if tools
        else ChatModelMixin._to_chat_completion(c, parser)
    )
    chunks = iter([chunk(None), _chunk((0, "", "stop"))])
    stream = (
        model._to_tool_completion_chunks(chunks, tools=tools)
        if tools
        else model._to_chat_completion_chunks(chunks, parser)
    )
    for results in ([full], stream):
        assert [
            entry["token"]
            for result in results
            for choice in result["choices"]
            for entry in (choice.get("logprobs") or {}).get("content", [])
        ] == ["answer"]


@pytest.mark.parametrize(
    "schema,value,expected",
    [
        ({"type": ["string", "null"], "enum": ["true", None]}, "null", None),
        ({"type": ["string", "null"], "enum": ["true", None]}, "true", "true"),
        ({"anyOf": [{"enum": ["true", "false"]}, {"type": "null"}]}, "null", None),
        ({"oneOf": [{"$ref": "#/$defs/id"}, {"type": "null"}]}, "null", None),
        ({"enum": ["[true]", [1]]}, "[true]", "[true]"),
        ({"enum": ["[true]", [True]]}, "[true]", [True]),
        ({"enum": ['{"x":[false]}', {"x": [0]}]}, '{"x":[false]}', '{"x":[false]}'),
        ({"enum": ['{"x":[false]}', {"x": [False]}]}, '{"x":[false]}', {"x": [False]}),
        ({"enum": ["red", '"red"']}, '"red"', '"red"'),
        ({"enum": ["red", '"red"']}, "red", "red"),
        (
            {"anyOf": [{"type": "string", "pattern": "^[A-Z]+$"}, {"type": "integer"}]},
            "42",
            42,
        ),
        (
            {"oneOf": [{"type": "string", "pattern": "^[A-Z]+$"}, {"type": "integer"}]},
            "ABC",
            "ABC",
        ),
        ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "42", "42"),
        ({"oneOf": [{"type": "boolean"}, {"type": "string"}]}, "true", "true"),
        ({"type": ["string", "integer"]}, "42", "42"),
        ({"enum": ["true", None]}, "true", "true"),
        ({"enum": ["true", None]}, "null", None),
        ({"enum": ["1", True]}, "1", "1"),
        ({"enum": ["true", True]}, "true", True),
        ({"enum": ["true", "false"]}, "true", "true"),
        ({"enum": ["1", "2"]}, "1", "1"),
        ({"const": "null"}, "null", "null"),
        ({"enum": [1, 2]}, "1", 1),
        ({"const": 2}, "2", 2),
        ({"anyOf": [{"$ref": "#/$defs/id"}, {"type": "null"}]}, "1", "1"),
    ],
)
def test_muse_scalar_constraints(schema, value, expected):
    root = {"properties": {"x": schema}, "$defs": {"id": {"enum": ["1", "2"]}}}
    _check_muse_scalar(root, value, expected)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("value,expected", [("null", None), ("true", "true")])
def test_muse_root_allof_enum(reverse, value, expected):
    branches = [
        {"properties": {"x": {"type": ["string", "null"]}}},
        {"properties": {"x": {"enum": ["true", None]}}},
    ]
    if reverse:
        branches.reverse()
    _check_muse_scalar({"allOf": branches}, value, expected)


@pytest.mark.parametrize("invalid", [{"type": "str"}, {"$schema": []}])
def test_muse_invalid_enum_schema_fallback(invalid):
    schema = {**invalid, "enum": [None, "true"]}
    _check_muse_scalar({"properties": {"x": schema}}, "null", None)


def test_muse_zero_multiple_enum_fallback():
    schema = {"enum": ["true", 1], "multipleOf": 0}
    _check_muse_scalar({"properties": {"x": schema}}, "1", 1)


@pytest.mark.parametrize(
    "schema",
    [
        {"additionalProperties": {"type": "string"}},
        {
            "patternProperties": {"^x": {"type": "string"}},
            "additionalProperties": {"type": "integer"},
        },
        {
            "allOf": [{"$ref": "#/$defs/base"}],
            "$defs": {"base": {"additionalProperties": {"type": "string"}}},
        },
        {"oneOf": [{"properties": {"x": {"type": "string"}}}, {"required": ["y"]}]},
        {"anyOf": [{"properties": {"x": {"type": "string"}}}, {"required": ["y"]}]},
    ],
)
def test_muse_enclosing_string_constraints(schema):
    _check_muse_scalar({"type": "object", **schema}, "42", "42")


@pytest.mark.parametrize("keyword", ["oneOf", "anyOf"])
@pytest.mark.parametrize("kind,expected", [("id", "42"), ("count", 42)])
def test_muse_enclosing_branches(keyword, kind, expected):
    root = {
        keyword: [
            {
                "properties": {"kind": {"const": tag}, "x": {"type": typ}},
                "required": ["kind", "x"],
            }
            for tag, typ in [("id", "string"), ("count", "integer")]
        ]
    }
    _check_muse_parameters(
        root, {"x": "42", "kind": kind}, {"x": expected, "kind": kind}
    )


@pytest.mark.parametrize(
    "kind,value",
    [
        ("object", {"body": "<atem:parameter>"}),
        ("array", [{"body": "<atem:parameter name=example>"}]),
    ],
)
def test_muse_json_parameter_marker(kind, value):
    import json

    _check_muse_scalar({"properties": {"x": {"type": kind}}}, json.dumps(value), value)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("reverse", [False, True])
def test_muse_independent_object_branches(keyword, reverse):
    groups = [
        {keyword: [{"properties": {key: {"type": "string"}}}, {"required": ["other"]}]}
        for key in ("x", "y")
    ]
    if reverse:
        groups.reverse()
    values = {"x": "42", "y": "43"}
    _check_muse_parameters({"allOf": groups}, values, values)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("value", ["red", '"red"'])
def test_muse_branch_literal_quotes(keyword, value):
    root = {
        keyword: [
            {"properties": {"x": {"enum": ["red", '"red"']}}},
            {"required": ["other"]},
        ]
    }
    _check_muse_scalar(root, value, value)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("count,quoted", [(1, True), (7, False), (16, False)])
def test_muse_discriminated_arguments(keyword, reverse, count, quoted):
    keys = [f"x{i}" for i in range(count)]
    literal = '"red"' if quoted else "42"
    string = {"enum": ["red", '"red"']} if quoted else {"type": "string"}

    def branch(tag, constraint):
        return {
            "properties": {"kind": {"const": tag}, **dict.fromkeys(keys, constraint)},
            "required": ["kind", *keys],
        }

    branches = [branch("id", string), branch("count", {"type": "integer"})]
    if reverse:
        branches.reverse()
    values = {**dict.fromkeys(keys, literal), "kind": "id"}
    _check_muse_parameters({keyword: branches}, values, values)
    if not quoted:
        values["kind"] = "count"
        _check_muse_parameters(
            {keyword: branches}, values, {**dict.fromkeys(keys, 42), "kind": "count"}
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_muse_correlated_arguments(reverse):
    keys = [f"x{i:02}" for i in range(16)]
    branches = [
        {
            "properties": {
                k: {"type": "string" if i % 2 == parity else "integer"}
                for i, k in enumerate(keys)
            }
        }
        for parity in (0, 1)
    ]
    root = {"oneOf": branches[::-1] if reverse else branches}
    expected = {k: "42" if i % 2 == 0 else 42 for i, k in enumerate(keys)}
    _check_muse_parameters(root, dict.fromkeys(keys, "42"), expected)


def test_muse_nested_branch_arguments():
    root = {
        "anyOf": [
            {
                "properties": {"x": {"type": "string"}},
                "oneOf": [
                    {"properties": {"y": {"type": "string"}}},
                    {"required": ["z"]},
                ],
            }
        ]
    }
    _check_muse_parameters(root, {"x": "42", "y": "true"}, {"x": "42", "y": "true"})


@pytest.mark.parametrize("count", [4, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_muse_independent_pairs(count, reverse):
    groups = []
    values = {}
    expected = {}
    for i in range(count):
        a, b = f"a{i}", f"b{i}"
        branches = [
            {"properties": {a: {"type": x}, b: {"type": y}}}
            for x, y in [("string", "integer"), ("integer", "string")]
        ]
        groups.append({"oneOf": branches[::-1] if reverse else branches})
        values.update({a: "42", b: "42"})
        expected.update({a: "42", b: 42})
    _check_muse_parameters({"allOf": groups}, values, expected)


@pytest.mark.parametrize("extra", ["a", "z"])
def test_muse_independent_unconstrained_value(extra):
    root = {
        "oneOf": [
            {"properties": {"x": {"type": a}, "y": {"type": b}}}
            for a, b in [("string", "integer"), ("integer", "string")]
        ]
    }
    _check_muse_parameters(
        root, {extra: "42", "x": "42", "y": "42"}, {extra: 42, "x": "42", "y": 42}
    )
    root["properties"] = {extra: {}}
    _check_muse_parameters(
        root, {extra: "42", "x": "42", "y": "42"}, {extra: 42, "x": "42", "y": 42}
    )


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("branch", [True, False])
@pytest.mark.parametrize("inner_first", [True, False])
def test_muse_mixed_literal_tags(before, branch, inner_first):
    schema = {"properties": {"x": {"type": "string"}}}
    if branch:
        schema = {"oneOf": [schema, {"required": ["missing"]}]}
    inner = '<atem:invoke name="b"><atem:parameter name="y">quoted</atem:parameter></atem:invoke>'
    literal = "write </atem:parameter> here"
    value = literal + inner if before else inner + literal
    if inner_first:
        value = inner + value
    _check_muse_parameters(schema, {"x": value, "n": "2"}, {"x": value, "n": 2})


def test_muse_literal_closer():
    value = "Write </atem:parameter> here literally"
    _check_muse_scalar({"properties": {"x": {"type": "string"}}}, value, value)


@pytest.mark.parametrize("value", ["NaN", "1e999", "Infinity", "-Infinity"])
def test_muse_branch_finite_reading(value):
    _check_muse_scalar(
        {"oneOf": [{"properties": {"x": {"type": t}}} for t in ("number", "string")]},
        value,
        value,
    )


def test_muse_unsatisfiable_branches():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    root = {
        "oneOf": [{"properties": {"x": {"type": kind}}} for kind in ("array", "object")]
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": root}}])
    try:
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>", _PARAM + "</atem:invoke>"
        )
        parser = MuseToolParser()
        assert parser.extract_tool_calls(text) == [("", None, None)]
        assert parser.extract_tool_calls_streaming([], text, text) is None
    finally:
        request_tools_var.reset(token)


def test_muse_local_anchor():
    root = {
        "$defs": {"counter": {"$anchor": "Count", "type": "integer"}},
        "properties": {"x": {"$ref": "#Count"}},
    }
    _check_muse_scalar(root, "42", 42)


@pytest.mark.parametrize("keyword", ["oneOf", "anyOf"])
@pytest.mark.parametrize("tag,expected", [("id", "42"), ("count", 42)])
def test_muse_ref_union(keyword, tag, expected):
    defs = {
        name: {
            "properties": {"kind": {"const": name}, "x": {"type": kind}},
            "required": ["kind", "x"],
        }
        for name, kind in [("id", "string"), ("count", "integer")]
    }
    root = {"$defs": defs, keyword: [{"$ref": f"#/$defs/{name}"} for name in defs]}
    _check_muse_parameters(root, {"kind": tag, "x": "42"}, {"kind": tag, "x": expected})


def test_muse_condition_without_direct_property():
    root = {"if": {"properties": {"x": {"type": "integer"}}}, "then": False}
    _check_muse_scalar(root, "42", "42")


def test_muse_flush_json_fragment_as_text():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    root = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set([{"function": {"name": "a", "parameters": root}}])
    try:
        value = '{"body": "unfinished'
        param = f'<atem:parameter name="x">{value}</atem:parameter>'
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>", param + "</atem:invoke>"
        )
        parser = MuseToolParser()
        assert parser.extract_tool_calls(text) == [(None, "a", {"x": value})]
        assert parser.extract_tool_calls_streaming([], text, text) is None
        assert parser.flush_streaming_tool_calls(text, "stop") == [
            (None, "a", {"x": value}, 0)
        ]
    finally:
        request_tools_var.reset(token)


def test_muse_flush_bare_invocation():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    schema = {"properties": {"x": {"type": "string"}}}
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:function_calls>", ""
        ).replace("</atem:invoke>", _PARAM + "</atem:invoke>")
        parser = MuseToolParser()
        assert parser.extract_tool_calls_streaming([], text, text) is None
        assert parser.flush_streaming_tool_calls(text, "stop") == [
            (None, "a", {"x": "1"}, 0)
        ]
        wrapped = text + "</atem:function_calls>"
        assert parser.extract_tool_calls_streaming([], wrapped, wrapped) is None
        assert parser.flush_streaming_tool_calls(wrapped, "stop") == [
            (None, "a", {"x": "1"}, 0)
        ]
        assert parser.flush_streaming_tool_calls(wrapped + "<|eom|>", "stop") == []
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("nested", [False, True])
def test_muse_conditional_priority(nested):
    values = dict.fromkeys([f"a{i}" for i in range(9)] + ["z"], "42")
    target = {"properties": {"z": {"type": "integer"}}}
    condition = {
        "if": {"properties": {"a0": {"type": "string"}}},
        "then": {"anyOf": [target]} if nested else target,
        "else": False,
    }
    root = {
        "properties": {key: {"type": ["integer", "string"]} for key in values},
        "anyOf": [condition],
    }
    _check_muse_parameters(root, values, {**values, "z": 42}, incremental=True)


@pytest.mark.parametrize("count", [6, 16])
@pytest.mark.parametrize("mode", ["numeric", "text"])
def test_muse_conditional_fields(count, mode):
    fields = dict.fromkeys([f"x{i}" for i in range(count)], "42")
    root = {
        "properties": {
            "mode": {"enum": ["numeric", "text"]},
            **{k: {"type": ["string", "integer"]} for k in fields},
        },
        "if": {
            "description": "Select numeric arguments",
            "properties": {"mode": {"const": "numeric"}},
        },
        "then": {"properties": {k: {"type": "integer"} for k in fields}},
        "else": {"properties": {k: {"type": "string"} for k in fields}},
    }
    expected = dict.fromkeys(fields, 42) if mode == "numeric" else fields
    _check_muse_parameters(
        root, {"mode": mode, **fields}, {"mode": mode, **expected}, incremental=True
    )


def test_muse_blank_native_schema():
    import asyncio

    from ....core.exceptions import InvalidModelRequestError

    model = _muse_engine(SGLANGVisionModel)
    with pytest.raises(InvalidModelRequestError, match="schema object"):
        asyncio.run(model.async_chat([], {"json_schema": "  "}))


def test_muse_ambiguous_condition_before_dependents():
    fields = dict.fromkeys([f"a{i}" for i in range(10)], "42")
    root = {
        "properties": {k: {"type": ["string", "integer"]} for k in [*fields, "z"]},
        "if": {"properties": {"z": {"type": "integer"}}},
        "then": {"properties": {k: {"type": "integer"} for k in fields}},
        "else": False,
    }
    _check_muse_parameters(
        root, {**fields, "z": "1"}, {**dict.fromkeys(fields, 42), "z": 1}
    )


def test_muse_conditional_exclusion():
    root = {
        "properties": {"x": {"type": ["string", "integer"]}},
        "anyOf": [{"if": {"properties": {"x": {"type": "string"}}}, "then": False}],
    }
    _check_muse_scalar(root, "42", 42)


@pytest.mark.parametrize("kind", ["object", "array"])
@pytest.mark.parametrize("wrapper", ["", "</atem:function_calls>"])
def test_muse_json_literal_closer(kind, wrapper):
    import json

    value = {"body": f"</atem:parameter></atem:invoke>{wrapper}Y"}
    if kind == "array":
        value = [value]
    _check_muse_parameters(
        {"properties": {"x": {"type": kind}}},
        {"x": json.dumps(value)},
        {"x": value},
        incremental=True,
    )


@pytest.mark.parametrize("sibling", [False, True])
def test_muse_adjacent_literal_closers(sibling):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    value = "X</atem:parameter></atem:invoke>Y"
    schema = {
        "properties": {"x": {"type": "string"}},
        "required": ["x", "n"] if sibling else ["x"],
    }
    token = request_tools_var.set([{"function": {"name": "a", "parameters": schema}}])
    try:
        params = f'<atem:parameter name="x">{value}</atem:parameter>'
        expected = {"x": value}
        if sibling:
            params += '<atem:parameter name="n">2</atem:parameter>'
            expected["n"] = 2
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>", params + "</atem:invoke>"
        )
        parser = MuseToolParser()
        assert parser.extract_tool_calls(text) == [(None, "a", expected)]
        events = []
        for i, c in enumerate(text):
            event = parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], c)
            if event:
                events.append(event)
        assert events == [(None, "a", expected, 0)]
    finally:
        request_tools_var.reset(token)


def _check_muse_scalar(root, value, expected):
    _check_muse_parameters(root, {"x": value}, {"x": expected})


def _check_muse_parameters(root, values, expected, *, incremental=False):
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    token = request_tools_var.set([{"function": {"name": "a", "parameters": root}}])
    try:
        text = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>",
            "".join(
                f'<atem:parameter name="{key}">{value}</atem:parameter>'
                for key, value in values.items()
            )
            + "</atem:invoke>",
        )
        parser = MuseToolParser()
        assert parser.extract_tool_calls(text) == [(None, "a", expected)]
        event = parser.extract_tool_calls_streaming([], text, text)
        events = [event] if event else []
        events.extend(parser.flush_streaming_tool_calls(text, "stop"))
        assert events == [(None, "a", expected, 0)]
        if incremental:
            events = []
            for i, char in enumerate(text):
                event = parser.extract_tool_calls_streaming(
                    [text[:i]], text[: i + 1], char
                )
                if event:
                    events.append(event)
            events.extend(parser.flush_streaming_tool_calls(text, "stop"))
            assert events == [(None, "a", expected, 0)]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize(
    "matched,ids,recover",
    [
        ("<|eot|>", [200008], True),
        ("<|end_of_text|>", [200001], True),
        ("<|eot|>", [10], False),
        ("<|eot|>", [], False),
        ("custom", [200008], False),
    ],
)
def test_muse_sglang_output_ids(matched, ids, recover):
    import asyncio
    from unittest.mock import AsyncMock

    model = _muse_engine(SGLANGVisionModel)
    model._active_request_ids = set()
    model.tool_parser = MuseToolParser()
    model._non_stream_generate = AsyncMock(
        return_value={
            "text": " to=tool<|message|>",
            "output_ids": ids,
            "meta_info": {
                "finish_reason": {"type": "stop", "matched": matched},
                "prompt_tokens": 1,
                "completion_tokens": 2,
            },
        }
    )
    c = asyncio.run(
        model.async_generate(
            "prompt",
            model._sanitize_chat_config({}),
            tools=[{"function": {"name": "a"}}],
        )
    )
    assert c["choices"][0]["text"].endswith("<|eom|>") == recover


def test_muse_unsampled_eom_logprobs():
    parser = MuseReasoningParser()
    tokens = [" to=user<|message|>", "answer"]
    lp = {"content": [{"token": token, "logprob": -1.0} for token in tokens]}
    raw = "".join(tokens)
    assert parser.visible_logprobs(lp, raw + "<|eom|>", "answer") == {
        "content": [lp["content"][1]]
    }
    assert parser.visible_logprobs(lp, raw + "unexpected", "answer") is None
    assert parser.visible_logprobs(lp, raw + "<|eot|>", "answer") is None


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("schema", [None, {"name": "answer"}, {"schema_": None}])
def test_muse_missing_schema(engine, stream, schema):
    import asyncio
    from unittest.mock import AsyncMock

    from ....core.exceptions import InvalidModelRequestError

    model = _muse_engine(engine)
    model._prepare_chat_inputs = AsyncMock()
    chat = (
        engine.async_chat.__wrapped__ if engine is VLLMMultiModel else engine.async_chat
    )
    fmt = {"type": "json_schema", "json_schema": schema}
    with pytest.raises(InvalidModelRequestError, match="schema object"):
        asyncio.run(chat(model, [], {"stream": stream, "response_format": fmt}))
    model._prepare_chat_inputs.assert_not_awaited()


@pytest.mark.parametrize("stream", [False, True])
def test_muse_delayed_grammar(stream):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ....core.exceptions import InvalidModelRequestError

    model = _muse_engine(VLLMMultiModel)
    model._structured_outputs_config = lambda: SimpleNamespace(
        reasoning_parser="muse", enable_in_reasoning=False
    )
    model._prepare_chat_inputs = AsyncMock(return_value=({}, [], {}, {}))
    model.async_generate = AsyncMock()
    with pytest.raises(InvalidModelRequestError, match="first token"):
        asyncio.run(
            VLLMMultiModel.async_chat.__wrapped__(
                model,
                [],
                {"stream": stream, "response_format": {"type": "json_object"}},
            )
        )
    model.async_generate.assert_not_awaited()


def test_muse_merge_size():
    from ..model_metadata import ModelMetadata

    config = {
        "text_config": {
            "vocab_size": 128,
            "num_attention_heads": 4,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
        },
        "architectures": ["MuseSparkForConditionalGeneration"],
        "vision_config": {
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 16,
            "merge_size": 2,
        },
    }
    assert ModelMetadata.from_config(config).vision.spatial_merge_size == 2
    config["architectures"] = ["Other"]
    assert ModelMetadata.from_config(config).vision.spatial_merge_size == 1


@pytest.mark.parametrize("matched", [None, "other", "<|eom|>"])
def test_muse_caller_stop_logprobs(matched):
    from ..tool_parsers.muse_tool_parser import trim_muse_stop_logprobs
    from ..utils import ChatModelMixin

    tokens = [" to=user<|message|>", "answer", "<|eom|>"]
    choice = _chunk((0, "".join(tokens[:-1]), "stop"))["choices"][0]
    choice["logprobs"] = {
        "tokens": tokens,
        "token_logprobs": [-1.0, -2.0, -3.0],
        "top_logprobs": [{}] * 3,
        "text_offset": [0, 19, 25],
    }
    trim_muse_stop_logprobs(choice, matched)
    assert choice["text"] == "".join(tokens[:-1])
    response = ChatModelMixin._to_chat_completion(
        {**_chunk((0, "", "stop")), "choices": [choice], "usage": {}},
        MuseReasoningParser().for_request(None),
    )
    probs = response["choices"][0]["logprobs"]
    if matched == "<|eom|>":
        assert [entry["token"] for entry in probs["content"]] == ["answer"]
    else:
        assert probs is None


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
@pytest.mark.parametrize("forced", [True, False])
def test_muse_constrained_thinking_preflight(engine, forced):
    import asyncio

    from ....core.exceptions import InvalidModelRequestError

    model = _muse_engine(engine)
    config = (
        {"tool_choice": "required"}
        if forced
        else {"response_format": {"type": "json_schema"}}
    )
    config["chat_template_kwargs"] = {"thinking": True, "enable_thinking": True}
    with pytest.raises(InvalidModelRequestError, match="cannot combine thinking"):
        asyncio.run(model.async_prepare_anthropic_request([], config))


@pytest.mark.parametrize("count", [6, 10, 16, 32])
@pytest.mark.parametrize("operator", ["anyOf", "oneOf", "not", "allOf", "$ref"])
def test_muse_mixed_condition(operator, count):
    numeric = {"properties": {"mode": {"const": "numeric"}}}
    text = {"properties": {"mode": {"const": "text"}}}
    condition = {
        "not": {"not": text},
        "$ref": {"$ref": "#/$defs/numeric"},
        "allOf": {"allOf": [numeric]},
    }.get(operator, {operator: [numeric, text]})
    keys = [f"x{i}" for i in range(count)]
    root = {
        "$defs": {"numeric": numeric},
        "if": condition,
        "properties": {k: {"type": ["string", "integer"]} for k in keys},
        "then": {
            "properties": {
                k: {"type": "string" if k == "x0" else "integer"} for k in keys
            }
        },
    }
    values = {**dict.fromkeys(keys, "42"), "mode": "numeric"}
    expected = {**dict.fromkeys(keys, 42), "x0": "42", "mode": "numeric"}
    _check_muse_parameters(root, values, expected, incremental=True)


@pytest.mark.parametrize(
    "value",
    [
        "a</atem:parameter></atem:invoke></atem:function_calls>b",
        'a</atem:parameter><atem:parameter name="y">zzz',
    ],
)
@pytest.mark.parametrize("shape", ["direct", "allOf", "ref", "nested"])
def test_muse_closed_string_boundary(value, shape):
    root = {"properties": {"x": {"type": "string"}}, "additionalProperties": False}
    if shape == "allOf":
        root = {"allOf": [root, {"properties": {"y": {"type": "string"}}}]}
    elif shape in ("ref", "nested"):
        ref = {"$ref": "#/$defs/base"}
        root = {
            "$defs": {"base": root},
            **(ref if shape == "ref" else {"allOf": [ref]}),
        }
    _check_muse_parameters(root, {"x": value}, {"x": value}, incremental=True)


def test_muse_closed_real_sibling():
    root = {
        "properties": {"x": {"type": "string"}, "y": {"type": "integer"}},
        "additionalProperties": False,
    }
    _check_muse_parameters(
        root, {"x": "hello", "y": "42"}, {"x": "hello", "y": 42}, incremental=True
    )


def test_muse_recover_json_sibling():
    from ..tool_parsers.muse_tool_parser import _recover_siblings

    param = '<atem:parameter name="x">{"text":"</atem:parameter>"}</atem:parameter>'
    body = f'<atem:invoke name="a">{param}</atem:invoke></atem:function_calls>'
    assert _recover_siblings(body, 0) == [("a", param)]


@pytest.mark.parametrize("count", [6, 8, 16, 32])
@pytest.mark.parametrize(
    "branch", ["else", "then", "partial", "annotated", "exclude_strings"]
)
def test_muse_many_condition_inputs(count, branch):
    values = dict.fromkeys([f"x{i}" for i in range(count)], "42")
    integers = {"properties": {k: {"type": "integer"} for k in values}}
    root = {"properties": {k: {"type": ["string", "integer"]} for k in values}}
    if branch == "else":
        root.update({"if": integers, "else": False})
    elif branch in ("then", "annotated"):
        predicate: dict = {"not": integers}
        if branch == "annotated":
            predicate["description"] = "Reject non-numeric arguments"
        root.update({"if": predicate, "then": False})
    elif branch == "exclude_strings":
        strings = [{"properties": {k: {"type": "string"}}} for k in values]
        root.update({"if": {"anyOf": strings}, "then": False})
    else:
        values["mode"] = "text"
        condition = {
            "properties": {**integers["properties"], "mode": {"const": "number"}}
        }
        root.update({"if": condition, "then": True, "else": integers})
    expected = dict.fromkeys(integers["properties"], 42)
    if branch == "partial":
        expected["mode"] = "text"
    _check_muse_parameters(root, values, expected, incremental=True)


def test_muse_closed_pattern_sibling():
    root = {
        "allOf": [
            {
                "properties": {"x": {"type": "string"}},
                "patternProperties": {"^n[0-9]+$": {"type": "integer"}},
                "additionalProperties": False,
            }
        ]
    }
    _check_muse_parameters(
        root, {"x": "hello", "n1": "42"}, {"x": "hello", "n1": 42}, incremental=True
    )


def _muse_exclude_uniform_types():
    # Both uniform readings fail. A mixed reading needs a search step.
    return {
        "not": {
            "anyOf": [
                {"properties": {key: {"type": kind} for key in ("x", "y")}}
                for kind in ("integer", "string")
            ]
        }
    }


def test_muse_argument_search_limit(monkeypatch):
    from ..tool_parsers import muse_tool_parser as parser

    monkeypatch.setattr(parser, "_MAX_ARGUMENT_STATES", 1)
    raw = {"x": "42", "y": "42"}
    root = _muse_exclude_uniform_types()
    with pytest.raises(RuntimeError, match="argument search limit"):
        parser._resolve_object_arguments(root, raw, raw)
    # A proven contradiction does not exhaust the search budget.
    assert parser._resolve_object_arguments({"anyOf": [False]}, raw, raw) is None


@pytest.mark.parametrize("identifier", ["x0", "x15"])
def test_muse_mixed_exclusions(identifier):
    values = dict.fromkeys([f"x{i}" for i in range(16)], "42")
    excluded = [
        {"properties": {k: {"type": "integer" if k == identifier else "string"}}}
        for k in values
    ]
    root = {
        "properties": {k: {"type": ["integer", "string"]} for k in values},
        "if": {"description": "Invalid types", "anyOf": excluded},
        "then": False,
    }
    expected = {**dict.fromkeys(values, 42), identifier: "42"}
    _check_muse_parameters(root, values, expected, incremental=True)


def test_muse_search_limit_preserves_next_call(caplog):
    from ..tool_parsers import muse_tool_parser as parser
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    # Exercise the real budget with a negative constraint that rules out
    # every reading except one, without using an explicit object constant.
    raw = dict.fromkeys([f"x{i}" for i in range(10)], "42")
    schema = {
        "not": {
            "anyOf": [
                {"properties": {key: {"type": "string" if key == "x1" else "integer"}}}
                for key in raw
            ]
        }
    }
    with pytest.raises(parser._ArgumentSearchLimit):
        parser._resolve_object_arguments(schema, raw, raw)
    token = request_tools_var.set(
        [
            {"function": {"name": "a", "parameters": schema}},
            {"function": {"name": "b", "parameters": {}}},
        ]
    )
    try:
        fields = "".join(f'<atem:parameter name="{k}">42</atem:parameter>' for k in raw)
        bad = "<|start|>assistant" + _CALL.replace(
            "</atem:invoke>", fields + "</atem:invoke>"
        )
        good = "<|start|>assistant" + _CALL.replace("to=a", "to=b").replace(
            'name="a"', 'name="b"'
        )
        text = bad + "<|eom|>" + good + "<|eom|>"
        model = MuseToolParser()
        assert model.extract_tool_calls(text) == [(None, "b", {})]
        assert "argument search exhausted" in caplog.text
        assert model.extract_tool_calls_streaming([], text, text) == (None, "b", {}, 0)
    finally:
        request_tools_var.reset(token)


def test_muse_nested_json_string_fallback():
    import sys

    value = "[" * (sys.getrecursionlimit() + 50) + "]" * (sys.getrecursionlimit() + 50)
    root = {
        "properties": {"x": {"type": ["string", "array"]}},
        "anyOf": [{"required": ["x"]}],
    }
    _check_muse_parameters(root, {"x": value}, {"x": value})


@pytest.mark.parametrize("required", [False, True])
def test_muse_open_literal_wrapper(required):
    value = "a</atem:parameter></atem:invoke></atem:function_calls>"
    root = {"properties": {"x": {"type": "string"}}}
    values = {"x": value}
    if required:
        root["required"] = ["y"]
        values["y"] = "zzz"
    _check_muse_parameters(root, values, values, incremental=True)


def test_muse_open_extra_sibling():
    # This is also the wire representation of a literal unescaped sibling
    # marker in x. An open schema permits y, so preserve the valid call.
    root = {"properties": {"x": {"type": "string"}}}
    values = {"x": "a", "y": "zzz"}
    _check_muse_parameters(root, values, values, incremental=True)


def test_muse_recursive_decode_still_checks_schema(monkeypatch):
    from ..tool_parsers import muse_tool_parser as parser

    def too_deep(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr(parser.json, "loads", too_deep)
    raw = {"x": "42"}
    assert parser._prefer_string_parameter({}, {}, "42", False, has_enum=True)
    assert parser._resolve_object_arguments({"anyOf": [False]}, raw, raw) is None


@pytest.mark.parametrize("shape", ["const", "enum", "double_not", "ref", "conditional"])
def test_muse_exact_object_readings(shape):
    values = dict.fromkeys(
        [f"x{i}" for i in range(10 if shape == "double_not" else 16)], "42"
    )
    expected = {**values, "x1": 42}
    root = {"const": expected}
    if shape == "double_not":
        root = {"not": {"not": root}}
    elif shape == "enum":
        root = {
            "allOf": [
                {"enum": [{**values, "x0": 42}, expected]},
                {"properties": {"x0": {"type": "string"}}},
            ]
        }
    elif shape == "ref":
        root = {"$defs": {"exact": root}, "$ref": "#/$defs/exact"}
    elif shape == "conditional":
        root = {"if": {"required": ["x0"]}, "then": root}
    _check_muse_parameters(root, values, expected, incremental=True)


def test_muse_exact_object_constraints():
    from ..tool_parsers import muse_tool_parser as parser

    raw = {"x": "1"}
    resolve = parser._resolve_object_arguments
    assert resolve({"enum": [{"x": True}]}, raw, raw) is None
    assert resolve({"const": {"x": 1, "y": 2}}, raw, raw) is None
    assert (
        resolve(
            {
                "not": {"not": {"const": {"x": 1}}},
                "properties": {"x": {"type": "string"}},
            },
            raw,
            raw,
        )
        is None
    )
    # The inner sibling prevents cancellation of these negations.
    root = {"not": {"not": {"const": {"x": 1}}, "required": ["missing"]}}
    assert resolve(root, raw, raw) == raw


def test_muse_object_enum_keeps_correlated_fields():
    from ..tool_parsers import muse_tool_parser as parser

    raw = {"x": "42", "y": "42"}
    enum = [{"x": "42", "y": 42}, {"x": 42, "y": "42"}]
    assert parser._resolve_object_arguments({"enum": enum}, raw, raw) in enum
    root = {"enum": enum, "allOf": [{"const": raw}]}
    assert parser._resolve_object_arguments(root, raw, raw) is None


@pytest.mark.parametrize("recipient", ["self", "user", "commentary", "a"])
def test_muse_reasoning_window(monkeypatch, recipient):
    parser = MuseReasoningParser(True)
    history = [""]
    split = parser._split
    sizes = []

    def record(text, streaming=False):
        sizes.append(len(text))
        return split(text, streaming)

    raw = (
        f" to={recipient}<|message|>"
        + "x > 雪 " * 800
        + _SEP
        + " to=user<|message|>done"
    )
    expected = split(raw, True)
    monkeypatch.setattr(parser, "_split", record)
    chunks = [
        parser.extract_reasoning_content_for_stream(history, c, finished=False)
        for c in raw
    ]
    assert history[-1] == raw
    assert (
        tuple(
            "".join(chunk.get(key, "") for chunk in chunks)
            for key in ("reasoning_content", "content")
        )
        == expected
    )
    assert max(sizes) <= 128 + len(_SEP + " to=user<|message|>")


def test_muse_atem_scan_budget(monkeypatch):
    from ..tool_parsers.abstract_tool_parser import request_tool_state_var

    parser = MuseToolParser()
    events, parse = parser._events, parser._parse_parameters
    sizes, decoded = [], []

    def record(text, *args):
        sizes.append(len(text))
        return events(text, *args)

    def count(name, body):
        decoded.append(name)
        return parse(name, body)

    monkeypatch.setattr(parser, "_events", record)
    monkeypatch.setattr(parser, "_parse_parameters", count)
    start = "<|start|>assistant to=tool<|message|><atem:function_calls>"
    raw = (
        start
        + "".join(
            f'<atem:invoke name="a"><atem:parameter name="x">{value}</atem:parameter></atem:invoke>'
            for value in ["x > " * 1200, *range(32)]
        )
        + "</atem:function_calls>"
    )
    token = request_tool_state_var.set({})
    try:
        calls = []
        for i, char in enumerate(raw):
            event = parser.extract_tool_calls_streaming([raw[:i]], raw[: i + 1], char)
            if event:
                calls.append(event)
        assert [event[3] for event in calls] == list(range(33))
        assert parser.flush_streaming_tool_calls(raw, "stop") == []
        assert len(decoded) == 33
        assert sum(sizes) < 10 * len(raw)
    finally:
        request_tool_state_var.reset(token)


@pytest.mark.parametrize("size", [1, 13, 137])
def test_muse_interleaved_windows(size):
    from ..tool_parsers.abstract_tool_parser import request_tool_state_var

    reasoning, tool = MuseReasoningParser(True), MuseToolParser()
    inputs = [
        " to=self<|message|>"
        + "thinking " * 40
        + _CALL
        + _SEP
        + " to=user<|message|>answer",
        " to=user<|message|>" + "answer" * 60 + _SEP + _CALL + _SEP + _CALL,
    ]
    inputs = ["<|start|>assistant" + raw for raw in inputs]
    histories = [[""], [""]]
    states = [{}, {}]
    for i in range(0, max(map(len, inputs)), size):
        for raw, history, state in zip(inputs, histories, states):
            piece = raw[i : i + size]
            if not piece:
                continue
            prev, cur = raw[:i], raw[: i + size]
            expected = ReasoningParser.extract_reasoning_content_for_stream(
                reasoning, [prev], piece, finished=False
            )
            assert (
                reasoning.extract_reasoning_content_for_stream(
                    history, piece, finished=False
                )
                == expected
            )
            expected_tool = tool.extract_tool_calls_streaming([prev], cur, piece)
            token = request_tool_state_var.set(state)
            try:
                assert (
                    tool.extract_tool_calls_streaming([prev], cur, piece)
                    == expected_tool
                )
            finally:
                request_tool_state_var.reset(token)


@pytest.mark.parametrize("engine", [VLLMMultiModel, SGLANGVisionModel])
@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.asyncio
async def test_muse_buffered_scores(engine, stop, monkeypatch):
    from types import SimpleNamespace

    from ..utils import ChatModelMixin
    from ..vllm.tests.test_multiple_choices import _model, _sample

    header = " to=user<|message|>"
    first = [header, "A", "ST"]
    last = ["OP" if stop else "X"]
    if engine is VLLMMultiModel:
        steps = []
        for text, tokens, reason in [
            (header + "A", first, None),
            (header + ("A" if stop else "ASTX"), first + last, "stop"),
        ]:
            sample = _sample(0, text, reason)
            sample.stop_reason = "STOP" if reason and stop else None
            sample.token_ids = list(range(len(tokens)))
            sample.logprobs = [
                {i: SimpleNamespace(decoded_token=t, logprob=-1.0 - i)}
                for i, t in enumerate(tokens)
            ]
            steps.append([sample])
        model = _model(monkeypatch, steps)
        model.model_family.model_name = "Muse-Spark-Open"
    else:
        model = _muse_engine(engine)
        model._active_request_ids = set()

        async def feed(*args, **kwargs):
            yield dict(
                prompt_tokens=1,
                completion_tokens=3,
                finish_reason=None,
                output_token_logprobs=[(-1.0 - i, i, t) for i, t in enumerate(first)],
            ), header + "A"
            yield dict(
                prompt_tokens=1,
                completion_tokens=4,
                finish_reason={"type": "stop", "matched": "STOP" if stop else None},
                output_token_logprobs=[(-4.0, 3, last[0])],
            ), ("" if stop else "STX")

        model._stream_generate = feed
    stream = await model.async_generate("prompt", {"stream": True, "max_tokens": 16})
    rows = []
    async for chunk in ChatModelMixin._async_to_chat_completion_chunks(
        stream, MuseReasoningParser().for_request(None)
    ):
        for choice in chunk["choices"]:
            entries = (choice.get("logprobs") or {}).get("content", [])
            rows.extend((item["token"], item["logprob"]) for item in entries)
    assert rows == [("A", -2.0)] + ([] if stop else [("ST", -3.0), ("X", -4.0)])


def test_muse_partial_token_scores():
    from ..muse_logprobs import MuseScoreBuffer

    buf = MuseScoreBuffer()
    scores = dict(
        tokens=["A", "text"],
        token_logprobs=[-1.0, -2.0],
        top_logprobs=[{}, {"text": -2.0}],
        text_offset=[0, 1],
    )
    first = dict(text="Ate", logprobs=scores)
    buf.align(first, False)
    last = dict(text="xt", logprobs=None)
    buf.align(last, True)
    assert first["text"] + last["text"] == "Atext"
    for key in scores:
        assert first["logprobs"][key] + last["logprobs"][key] == scores[key]


@pytest.mark.parametrize("tools", [False, True])
def test_muse_joint_unicode_and_missing_score(tools):
    from unittest.mock import Mock

    from ..muse_logprobs import group_unicode_scores
    from ..utils import ChatModelMixin

    tokens = [
        " to=self<|message|>",
        "private",
        _SEP + " to=user<|message|>",
        "A",
        "�",
        "�",
        "�",
        "?",
        "B",
    ]
    raw = "".join(tokens).replace("���", "🫠")
    meta = {
        "output_token_logprobs": [
            (None if i in (0, 7) else -float(i), i, t) for i, t in enumerate(tokens)
        ]
    }
    c = _chunk((0, raw, "stop"))
    c["usage"] = {}
    choice = c["choices"][0]
    choice["logprobs"] = SGLANGVisionModel._build_logprobs(meta)
    tokenizer = Mock()
    tokenizer.decode.return_value = "🫠"
    group_unicode_scores(choice, meta, lambda: tokenizer)
    tokenizer.decode.assert_called_once_with([4, 5, 6], skip_special_tokens=False)
    model = _muse_engine(SGLANGVisionModel)
    model.tool_parser = MuseToolParser()
    response = (
        model._post_process_completion(
            model.model_family, "muse", c, tools=[{"function": {"name": "a"}}]
        )
        if tools
        else ChatModelMixin._to_chat_completion(
            c, model.reasoning_parser.for_request(None)
        )
    )
    result = response["choices"][0]
    assert result["message"]["content"] == "A🫠?B"
    assert [e["logprob"] for e in result["logprobs"]["content"]] == [
        -3.0,
        -4.0,
        -5.0,
        -6.0,
        -8.0,
    ]


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_muse_missing_stream_score(tools, asynchronous):
    parts = [
        " to=self<|message|>",
        "secret",
        _SEP + " to=user<|message|>",
        "A",
        "?",
        "B",
    ]
    chunk = _chunk((0, "".join(parts), None))
    chunk["choices"][0]["logprobs"] = {
        "tokens": parts,
        "token_logprobs": [-1.0, -2.0, None, -4.0, None, -6.0],
    }
    choices = _stream([chunk, _chunk((0, "", "stop"))], asynchronous, use_tools=tools)
    assert [
        (e["token"], e["logprob"])
        for choice in choices
        for e in (choice.get("logprobs") or {}).get("content", [])
    ] == [("A", -4.0), ("B", -6.0)]


def test_muse_recursive_serialization(monkeypatch):
    from unittest.mock import Mock

    from ..tool_parsers import muse_tool_parser as parser

    dumps = Mock(side_effect=RecursionError)
    monkeypatch.setattr(parser.json, "dumps", dumps)
    assert MuseToolParser()._parse_parameters("a", "") is None
    dumps.assert_called_once()


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.asyncio
async def test_muse_stream_unicode(split):
    from unittest.mock import Mock

    from ..utils import ChatModelMixin

    model = _muse_engine(SGLANGVisionModel)
    model._active_request_ids = set()
    tokenizer = Mock()
    tokenizer.decode.return_value = "🫠"
    model._get_tokenizer = lambda: tokenizer
    header = " to=user<|message|>"
    rows = [
        (-float(i), i, token) for i, token in enumerate([header, "A", "�", "�", "B"])
    ]

    async def feed(*args, **kwargs):
        if split:
            yield dict(
                prompt_tokens=1,
                completion_tokens=3,
                finish_reason=None,
                output_token_logprobs=rows[:3],
            ), header + "A"
        yield dict(
            prompt_tokens=1,
            completion_tokens=5,
            finish_reason={"type": "stop"},
            output_token_logprobs=rows[3:] if split else rows,
        ), ("" if split else header + "A") + "🫠B"

    model._stream_generate = feed
    stream = await model.async_generate("prompt", {"stream": True, "max_tokens": 16})
    entries = []
    async for chunk in ChatModelMixin._async_to_chat_completion_chunks(
        stream, MuseReasoningParser().for_request(None)
    ):
        for choice in chunk["choices"]:
            entries.extend((choice.get("logprobs") or {}).get("content", []))
    assert [e["logprob"] for e in entries] == [-1, -2, -3, -4]
    tokenizer.decode.assert_any_call([2, 3], skip_special_tokens=False)


@pytest.mark.parametrize("first,second", [("你", "好"), ("🙂", "🫠")])
def test_muse_adjacent_unicode_stream(first, second):
    from ..muse_logprobs import MuseSGLangStream, score_spans
    from ..utils import _completion_logprobs_to_chat_logprobs

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return bytes(ids).decode("utf-8", errors="replace")

    left, right = ("A" + first).encode(), (second + "B").encode()
    rows = [
        (-float(i), byte, bytes([byte]).decode(errors="replace"))
        for i, byte in enumerate(left + right)
    ]
    for n in range(1, len(second.encode())):
        stream = MuseSGLangStream()
        cut = len(left) + n
        for text, batch, start, stop, reason in [
            ("A" + first, rows[:cut], 0, len(left), None),
            (second + "B", rows[cut:], len(left), len(rows), {"type": "stop"}),
        ]:
            meta = dict(output_token_logprobs=batch, finish_reason=reason)
            choice = dict(text=text, logprobs=SGLANGVisionModel._build_logprobs(meta))
            assert stream.process(choice, meta, Tokenizer) == text
            scores = choice["logprobs"]
            assert scores is not None
            assert scores["token_logprobs"] == [-float(i) for i in range(start, stop)]
            chat = _completion_logprobs_to_chat_logprobs(scores)
            assert chat is not None
            spans = score_spans(chat["content"], scores)
            assert "".join(token for token, _ in spans) == text
        assert not stream.pending and not stream.rows
