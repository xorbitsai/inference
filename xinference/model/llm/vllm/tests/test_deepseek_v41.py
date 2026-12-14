# CI: linux
from types import SimpleNamespace

import pytest
from packaging import version

from ...llm_family import match_llm
from .. import core
from .test_speculative_config import _model_for_config


@pytest.fixture(
    params=[
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-1017",
        "DeepSeek-V4.1-Flash-1214",
    ]
)
def model_name(request):
    return request.param


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_model_registration(hub, model_name):
    family = match_llm(
        model_name,
        model_format="fp8",
        model_size_in_billions=552,
        quantization="fp8",
        download_hub=hub,
    )
    assert family is not None
    assert family.architectures == ["DeepseekV41ForCausalLM"]
    assert "vision" in family.model_ability
    assert family.context_length == 1048576
    assert family.tool_parser == "deepseek-v4.1"
    assert family.model_specs[0].model_id == f"deepseek-ai/{model_name}"
    assert family.model_name == model_name


@pytest.mark.parametrize(
    "vllm_version, expected",
    [("0.21.0", False), ("0.30.0.dev1", True), ("0.30.0", True)],
)
def test_multimodal_version_gate(monkeypatch, vllm_version, expected, model_name):
    monkeypatch.setattr(
        core,
        "_get_effective_vllm_version_for_family",
        lambda _: version.parse(vllm_version),
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", True)
    monkeypatch.setattr(core.VLLMMultiModel, "_has_cuda_device", lambda: True)
    monkeypatch.setattr(core.VLLMMultiModel, "_is_linux", lambda: True)
    family = _model_for_config("DeepseekV41ForCausalLM").model_family
    family.model_name = model_name
    family.model_ability = ["chat", "vision"]
    result = core.VLLMMultiModel.match_json(
        family, SimpleNamespace(model_format="fp8"), "fp8"
    )
    assert (result if isinstance(result, bool) else result[0]) is expected
    if not expected:
        assert "0.30.0" in result[1]
        assert model_name in result[1]
        assert vllm_version in result[1]


def test_tokenizer_and_cache_defaults(monkeypatch, tmp_path, model_name):
    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.30.0.dev1"))
    model = _model_for_config("DeepseekV41ForCausalLM", model_path=tmp_path)
    model.model_family.model_name = model_name
    config = model._sanitize_model_config({})
    assert config["tokenizer_mode"] == "deepseek_v41"
    assert "block_size" not in config
    config = model._sanitize_model_config(
        {"tokenizer_mode": "custom", "block_size": 128}
    )
    assert config["tokenizer_mode"] == "custom"
    assert config["block_size"] == 128


@pytest.mark.asyncio
# vLLM's real DeepSeek-V4.1 tokenizer inherits transformers' get_chat_template,
# which raises when no Jinja template is set.
@pytest.mark.parametrize("raises_on_template_lookup", [False, True])
async def test_native_prompt_encoder(model_name, raises_on_template_lookup):
    model = object.__new__(core.VLLMMultiModel)
    model.model_uid = "deepseek-v41-test"
    model.model_family = _model_for_config("DeepseekV41ForCausalLM").model_family
    model.model_family.model_name = model_name
    model.model_family.model_ability = ["chat", "vision", "tools"]
    model.model_family.chat_template = ""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "test.png"}},
            ],
        }
    ]
    tools = [{"type": "function", "function": {"name": "weather"}}]

    class Tokenizer:
        chat_template = None

        def apply_chat_template(self, actual_messages, **kwargs):
            assert actual_messages == messages
            assert kwargs["tools"] == tools
            assert kwargs["enable_thinking"] is False
            assert kwargs["reasoning_effort"] == 25
            assert "chat_template" not in kwargs
            return "v41-native-prompt"

    class TemplateLookupTokenizer(Tokenizer):
        def get_chat_template(self, chat_template=None, tools=None):
            assert chat_template is None
            raise ValueError(
                "Cannot use chat template functions because "
                "tokenizer.chat_template is not set and no template argument "
                "was passed!"
            )

    tokenizer = TemplateLookupTokenizer() if raises_on_template_lookup else Tokenizer()

    async def get_tokenizer(_):
        return tokenizer

    model._get_tokenizer = get_tokenizer
    template, resolved = await model._get_chat_template_and_tokenizer()
    assert template is None
    assert (
        model.get_full_context(
            messages,
            template,
            tokenizer=resolved,
            tools=tools,
            enable_thinking=False,
            reasoning_effort=25,
        )
        == "v41-native-prompt"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_version", [None, "0.30.0", "0.34.0"])
async def test_image_chat_preserves_openai_parts(
    monkeypatch, model_name, legacy_version
):
    family = match_llm(model_name, download_hub="huggingface")
    assert family is not None
    await _check_image_chat(monkeypatch, family, legacy_version=legacy_version)


@pytest.mark.asyncio
async def test_image_chat_after_alias_parent_refresh(monkeypatch):
    from ... import llm_family

    parent = match_llm("DeepSeek-V4.1-Flash", download_hub="huggingface")
    assert parent is not None
    alias = parent.copy(
        update={
            "model_name": "deepseek-refresh-alias",
            "model_family": parent.model_name,
            "architectures": None,
            "tool_parser": None,
        }
    )
    catalog = [parent, alias]
    monkeypatch.setattr(llm_family, "BUILTIN_LLM_FAMILIES", catalog)
    matched = match_llm(alias.model_name, download_hub="huggingface")
    assert matched is not None
    catalog.clear()
    assert matched.to_description()["supports_chat_tools"] is True
    await _check_image_chat(monkeypatch, matched)


@pytest.mark.asyncio
async def test_parallel_tool_images_follow_prompt_order(monkeypatch):
    family = match_llm("DeepSeek-V4.1-Flash-1214", model_format="fp8")
    assert family is not None
    messages = [
        {"role": "user", "content": "Compare the forecasts."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": city,
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{}"},
                }
                for city in ("Paris", "Rome", "Oslo")
            ],
        },
    ]
    for city in ("Oslo", "Paris", "Rome"):
        messages.append(
            {
                "role": "tool",
                "tool_call_id": city,
                "content": [_image_part(city)],
            }
        )
    await _check_image_chat(monkeypatch, family, messages, [1, 2, 0])


@pytest.mark.asyncio
@pytest.mark.parametrize("image_order", [[], [1], [-1], [0, 0]])
async def test_invalid_image_order_is_rejected(monkeypatch, image_order):
    family = match_llm("DeepSeek-V4.1-Flash-1214", model_format="fp8")
    assert family is not None
    with pytest.raises(ValueError, match="image_order"):
        await _check_image_chat(monkeypatch, family, image_order=image_order)


def _image_part(name):
    return {
        "type": "image_url",
        "image_url": {"url": f"https://example.com/{name}.png"},
    }


async def _check_image_chat(
    monkeypatch, family, messages=None, image_order=(0,), *, legacy_version=None
):
    import sys
    from types import ModuleType

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse(legacy_version or "0.35.0"))
    model = object.__new__(core.VLLMMultiModel)
    model.model_uid = "deepseek-v41-image-test"
    model.model_family = family
    model.reasoning_parser = None
    expected = ["Paris", "Rome", "Oslo"]
    if messages is None:
        expected = ["test"]
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "describe"}, _image_part("test")],
            }
        ]
    tools = [{"type": "function", "function": {"name": "weather"}}]
    token_ids = [0] + [129264] * len(expected) + [42]

    class Tokenizer:
        chat_template = None

        def apply_chat_template(self, actual_messages, **kwargs):
            assert actual_messages == messages
            assert kwargs["tools"] == tools
            if legacy_version:
                assert kwargs["tokenize"] is False
                assert "image_order" not in kwargs
                assert "return_dict" not in kwargs
                return "v41-native-prompt"
            assert kwargs["tokenize"] is True
            assert kwargs["return_dict"] is False
            kwargs["image_order"].extend(image_order)
            return token_ids

    async def get_tokenizer(_):
        return Tokenizer()

    def materialize(*_):
        pass

    def process_vision_info(actual_messages, **kwargs):
        return (
            [
                part["image"]
                for message in actual_messages
                for part in message["content"]
                if part["type"] == "image"
            ],
            None,
            {},
        )

    async def generate(inputs, *args, **kwargs):
        if legacy_version:
            assert "prompt_token_ids" not in inputs
            assert inputs["prompt"] == "v41-native-prompt"
        else:
            assert "prompt" not in inputs
            assert inputs["prompt_token_ids"] == token_ids
        assert inputs["multi_modal_data"]["image"] == [
            _image_part(name)["image_url"]["url"] for name in expected
        ]
        return {"choices": []}

    media_module = ModuleType("qwen_omni_utils")
    media_module.process_vision_info = process_vision_info
    media_module.process_mm_info = None
    media_module.process_audio_info = None
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", media_module)
    monkeypatch.setattr(core, "materialize_messages_media", materialize)
    model._get_tokenizer = get_tokenizer
    model.async_generate = generate
    model._sanitize_chat_config = lambda config: config
    model._post_process_completion = lambda *args: {"ok": True}
    # Bypass only the engine-installed decorator; exercise the complete chat path.
    result = await core.VLLMMultiModel.async_chat.__wrapped__(
        model,
        messages,
        {"tools": tools, "chat_template_kwargs": {"enable_thinking": False}},
    )
    assert result == {"ok": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_tools", [False, True])
@pytest.mark.parametrize("as_json", [False, True])
async def test_effort_none_disables_reasoning_in_chat(
    monkeypatch, stream, use_tools, as_json, model_name
):
    import copy
    import json
    import sys
    from types import ModuleType

    from ...core import chat_context_var

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.35.0"))
    model = object.__new__(core.VLLMMultiModel)
    model.model_uid = "v41-effort-none"
    model.model_family = _model_for_config("DeepseekV41ForCausalLM").model_family
    model.model_family.model_name = model_name
    model.model_family.model_ability = [
        "chat",
        "vision",
        "hybrid",
        "reasoning",
        "tools",
    ]
    model.model_family.chat_template = ""
    model.model_family.reasoning_start_tag = "<think>"
    model.model_family.reasoning_end_tag = "</think>"
    model.model_family.tool_parser = "deepseek-v4.1"
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model.prepare_parse_tool_calls()
    model._sanitize_chat_config = lambda config: config
    output = "The answer is 42."
    if use_tools:
        output += (
            '<｜DSML｜ calls><｜DSML｜ invoke name="weather">'
            '<｜DSML｜ parameter name="city" string="true">杭州'
            "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        )

    class Tokenizer:
        chat_template = None

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert kwargs["thinking"] is False
            assert kwargs["reasoning_effort"] == "none"
            assert kwargs["tokenize"] is True
            if not use_tools:
                assert kwargs["tools"] is None
            return [0, 42, 43]

    async def get_tokenizer(_):
        return Tokenizer()

    async def generate(inputs, config, **kwargs):
        assert chat_context_var.get()["enable_thinking"] is False
        assert not model.reasoning_parser.check_content_parser()
        assert inputs["prompt_token_ids"] == [0, 42, 43]
        completion = {
            "id": "test-completion",
            "object": "text_completion",
            "created": 1,
            "model": model.model_uid,
            "choices": [
                {"text": output, "index": 0, "logprobs": None, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        if stream:

            async def chunks():
                # Split natural-language output from the tool-call region.
                for text in [output[:17], output[17:]]:
                    chunk = copy.deepcopy(completion)
                    chunk["choices"][0].update(text=text, finish_reason=None)
                    yield chunk
                completion["choices"][0]["text"] = ""
                yield completion

            return chunks()
        return completion

    media_module = ModuleType("qwen_omni_utils")
    media_module.process_vision_info = lambda *args, **kwargs: (None, None, {})
    media_module.process_mm_info = None
    media_module.process_audio_info = None
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", media_module)
    monkeypatch.setattr(core, "materialize_messages_media", lambda *args: None)
    model._get_tokenizer = get_tokenizer
    model.async_generate = generate
    template_kwargs = {
        "reasoning_effort": "none",
        "enable_thinking": True,
        "thinking": True,
    }
    config = {
        "stream": stream,
        "chat_template_kwargs": (
            json.dumps(template_kwargs) if as_json else template_kwargs
        ),
    }
    if use_tools:
        config["tools"] = [{"type": "function", "function": {"name": "weather"}}]
    token = chat_context_var.set({})
    try:
        result = await core.VLLMMultiModel.async_chat.__wrapped__(
            model, [{"role": "user", "content": "hello"}], config
        )
        if stream:
            chunks = [chunk async for chunk in result]
            deltas = [
                chunk["choices"][0]["delta"] for chunk in chunks if chunk.get("choices")
            ]
            assert (
                "".join(delta.get("content") or "" for delta in deltas)
                == "The answer is 42."
            )
            assert not any(delta.get("reasoning_content") for delta in deltas)
            calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
        else:
            message = result["choices"][0]["message"]
            assert message["content"] == "The answer is 42."
            assert not message.get("reasoning_content")
            calls = message.get("tool_calls", [])
        assert len(calls) == (1 if use_tools else 0)
        if use_tools:
            assert calls[0]["function"]["name"] == "weather"
            assert json.loads(calls[0]["function"]["arguments"]) == {"city": "杭州"}
        assert template_kwargs["enable_thinking"] is True
        assert model.reasoning_parser.enable_thinking is True
    finally:
        chat_context_var.reset(token)
