# CI: linux
import base64
import os
import sys
from io import BytesIO
from types import SimpleNamespace

import pytest
from packaging import version

from ..llm_family import match_llm
from ..sglang import core as sg
from ..transformers.core import PytorchChatModel
from ..vllm import core as vl


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize(
    "fmt,quant,suffix",
    [("pytorch", "none", "-BF16"), ("fp8", "FP8", "-FP8"), ("fp8", "MXFP8", "")],
)
def test_glm54(monkeypatch, hub, fmt, quant, suffix):
    family = match_llm(
        "glm-5.4",
        model_format=fmt,
        model_size_in_billions=754,
        quantization=quant,
        download_hub=hub,
    )
    spec = family.model_specs[0]
    if hub == "huggingface":
        org, domain, branch = "zai-org", "huggingface.co", "main"
    else:
        org, domain, branch = "ZhipuAI", "modelscope.cn/models", "master"
    assert spec.model_id == f"{org}/GLM-5.4{suffix}"
    assert spec.model_metadata.config_source == (
        f"https://{domain}/{spec.model_id}/resolve/{branch}/config.json"
    )
    assert {
        "vllm @ git+https://github.com/vllm-project/vllm.git@"
        'f7cfc345b990792972fa1fbde2c08fbc2e52ae18 ; #engine# == "vllm"',
        "sglang @ git+https://github.com/sgl-project/sglang.git@"
        'd02244e9373bc948a5e4ae218b7f9c2c0b087240#subdirectory=python ; #engine# == "sglang"',
        "transformers @ git+https://github.com/huggingface/transformers.git@"
        'c9a275744daae829fea9af9917d3342a50f50fb3 ; #engine# == "Transformers"',
    } <= set(family.virtualenv.packages)
    assert {
        'accelerate>=1.1.0 ; #engine# == "Transformers"',
        '#system_torch# ; #engine# == "Transformers"',
        '#system_torchvision# ; #engine# == "Transformers"',
    } <= set(family.virtualenv.packages)
    assert 'torchvision ; #engine# == "Transformers"' not in family.virtualenv.packages
    # qwen_omni_utils imports audioread even for image-only requests.
    assert 'audioread ; #engine# == "vllm"' in family.virtualenv.packages
    assert set(family.virtualenv.online_only_engines) == {
        "sglang",
        "vllm",
        "transformers",
    }
    assert PytorchChatModel.match_json(family, spec, quant)[0] is False
    assert all(
        package.endswith(
            ('"vllm"', '"sglang"', '"MLX"', '"llama.cpp"', '"Transformers"')
        )
        for package in family.virtualenv.packages
    )
    model = object.__new__(vl.VLLMMultiModel)
    model.model_family = family
    model.prepare_parse_reasoning_content(True, True)
    assert model.reasoning_parser.allow_disable_thinking is False
    monkeypatch.setattr(vl, "VLLM_INSTALLED", True)
    monkeypatch.setattr(sg, "SGLANG_INSTALLED", True)
    monkeypatch.setattr(vl, "_virtual_env_allows_missing_vllm", lambda: True)
    monkeypatch.setattr(sg, "_virtual_env_allows_missing_sglang", lambda: True)
    for cls in (vl.VLLMMultiModel, sg.SGLANGVisionModel):
        monkeypatch.setattr(cls, "_has_cuda_device", lambda: True)
        monkeypatch.setattr(cls, "_is_linux", lambda: True)
        assert cls.match_json(family, spec, quant) is True


@pytest.mark.parametrize(
    "cls,module",
    [
        (vl.VLLMMultiModel, "vllm"),
        (sg.SGLANGVisionModel, "sglang.srt.models.registry"),
    ],
)
def test_glm54_runtime_registry(monkeypatch, cls, module):
    model = object.__new__(cls)
    model.model_family = match_llm(
        "glm-5.4", model_format="fp8", model_size_in_billions=754, quantization="FP8"
    )
    if cls is sg.SGLANGVisionModel:
        monkeypatch.setitem(sys.modules, "sglang.srt.models.glm_loop", None)
    architectures = set()
    registry = SimpleNamespace(get_supported_archs=lambda: architectures)
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(ModelRegistry=registry))
    monkeypatch.setattr(
        vl, "VLLM_VERSION", version.parse("0.17.2rc1.dev11545+gd523fb57c")
    )
    monkeypatch.setattr(vl, "VLLM_INSTALLED", True)
    monkeypatch.setattr(sg, "SGLANG_INSTALLED", True)
    monkeypatch.setattr(vl, "_virtual_env_allows_missing_vllm", lambda: False)
    monkeypatch.setattr(sg, "_virtual_env_allows_missing_sglang", lambda: False)
    monkeypatch.setattr(cls, "_has_cuda_device", lambda: True)
    monkeypatch.setattr(cls, "_is_linux", lambda: True)
    args = (model.model_family, model.model_family.model_specs[0], "FP8")
    assert cls.match_json(*args)[0] is False
    with pytest.raises(ValueError, match="GlmLoopForConditionalGeneration"):
        model.load()
    architectures.add("GlmLoopForConditionalGeneration")
    assert cls.match_json(*args) is True
    monkeypatch.setattr(cls.__bases__[0], "load", lambda self: "loaded")
    assert model.load() == "loaded"


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [vl.VLLMMultiModel, sg.SGLANGVisionModel])
@pytest.mark.parametrize("effort", ["low", "high", "max"])
@pytest.mark.parametrize("flag", [True, False, None, "OUTER"])
async def test_glm54_request(monkeypatch, cls, effort, flag, tmp_path):
    from PIL import Image

    from ..core import chat_context_var

    model = object.__new__(cls)
    model.model_path = str(tmp_path)
    model.model_family = match_llm(
        "glm-5.4", model_format="fp8", model_size_in_billions=754, quantization="MXFP8"
    )
    model.prepare_parse_reasoning_content(True, True)
    model.prepare_parse_tool_calls()
    image = Image.new("RGB", (32, 32))
    data = BytesIO()
    image.save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()

    def read_media(messages, **kwargs):
        assert messages[0]["content"][0]["type"] == "image"
        return ([image], None, {}) if kwargs else ([image], None)

    media = SimpleNamespace(
        process_vision_info=read_media, process_audio_info=None, process_mm_info=None
    )
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", media)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", media)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "inspect"},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"count":2}'},
                }
            ],
        },
        {"role": "tool", "content": "found"},
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup", "description": "lookup items"},
        }
    ]
    config = {
        "tools": tools,
        "chat_template_kwargs": {
            "enable_thinking": False,
            "reasoning_effort": effort,
            "reasoning_content": flag,
        },
    }
    if cls is vl.VLLMMultiModel:
        with pytest.raises(vl.InvalidModelRequestError, match="text only"):
            await model._prepare_chat_inputs(messages, config)
        messages[0]["content"] = "inspect"
        media.process_vision_info = lambda *args, **kwargs: (None, None, {})
    result = await model._prepare_chat_inputs(messages, config)
    if cls is vl.VLLMMultiModel:
        inputs, passed, kwargs, params = result
        prompt = inputs["prompt"]
        assert "multi_modal_data" not in inputs
        assert params["chat_template_kwargs"]["enable_thinking"] is True
    else:
        prompt, images, passed, kwargs, params = result
        assert images[0].startswith("data:image/jpeg;base64,")
    assert kwargs["reasoning_content"] is flag
    assert chat_context_var.get()["reasoning_content"] is flag
    assert "<think>True</think>" not in prompt and "<think>False</think>" not in prompt
    assert "OUTER" not in prompt
    assert passed == tools
    assert kwargs["enable_thinking"] is True
    assert f"Reasoning Effort: {effort.title()}" in prompt
    assert ("<|image|>" in prompt) == (cls is sg.SGLANGVisionModel)
    assert "lookup items" in prompt
    assert "<tool_response>found</tool_response>" in prompt
    assert prompt.endswith("<|assistant|><think>")
    call = prompt[
        prompt.rindex("<tool_call>") : prompt.rindex("</tool_call>")
        + len("</tool_call>")
    ]
    assert model.tool_parser.extract_tool_calls(call) == [
        (None, "lookup", {"count": 2})
    ]

    previous = [""]
    events = []
    for delta in call:
        current = previous[-1] + delta
        event = model.tool_parser.extract_tool_calls_streaming(previous, current, delta)
        previous[-1] = current
        if event is not None:
            events.extend(event if isinstance(event, list) else [event])
    assert events == [(None, "lookup", {"count": 2})]


def test_glm54_transformers_routing():
    from ..llm_family import check_engine_by_spec_parameters_with_virtual_env as route
    from ..transformers.multimodal.glm_loop import GlmLoopModel

    assert route("Transformers", "glm-5.4", "pytorch", 754, "none") is GlmLoopModel
    with pytest.raises(ValueError):
        route("Transformers", "glm-5.4", "fp8", 754, "FP8")
    with pytest.raises(ValueError):
        route("vLLM", "glm-5.4", "ggufv2", 754, "Q4_K_M")


def test_glm54_transformers_history(monkeypatch):
    from ..transformers.multimodal import glm_loop

    monkeypatch.setattr(glm_loop, "_decode_image", lambda url: url)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "first"}},
                {"type": "image_url", "image_url": {"url": "second"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"n":2}'},
                }
            ],
        },
        {"role": "tool", "content": "done"},
    ]
    processed = glm_loop.GlmLoopModel._get_processed_msgs(messages)
    assert processed[0]["content"] == [
        {"type": "text", "text": "describe"},
        {"type": "image", "image": "first"},
        {"type": "image", "image": "second"},
    ]
    assert processed[1]["tool_calls"][0]["function"]["arguments"] == {"n": 2}
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"n":2}'


def test_glm54_deferred_engines():
    from ..llm_family import get_llm_family_by_name

    family = get_llm_family_by_name("glm-5.4")
    assert {spec.model_format for spec in family.model_specs} == {"pytorch", "fp8"}
    assert '#mlx_dependencies# ; #engine# == "MLX"' in family.virtualenv.packages
    assert (
        '#llama_cpp_dependencies# ; #engine# == "llama.cpp"'
        in family.virtualenv.packages
    )


@pytest.mark.parametrize("flag", [True, False, None, "OUTER"])
def test_glm54_render_preserves_message_reasoning(flag):
    from ..transformers.multimodal.glm_loop import GlmLoopModel

    model = object.__new__(GlmLoopModel)
    model.model_family = match_llm("glm-5.4", "pytorch", 754, "none")
    model.prepare_parse_reasoning_content(True, True)
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer", "reasoning_content": "history"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "third"},
    ]
    config = {"chat_template_kwargs": {"reasoning_content": flag}}
    template = model.model_family.chat_template
    expected = model.get_full_context(messages, template)
    assert "<think>history</think>" in expected
    assert (
        model.get_full_context(messages, template, reasoning_content=flag) == expected
    )

    def render(turns, **kwargs):
        assert "reasoning_content" not in kwargs
        assert turns[1]["reasoning_content"] == "history"
        return SimpleNamespace(to=lambda device: expected)

    model._processor = SimpleNamespace(apply_chat_template=render)
    model._model = SimpleNamespace(device="cpu")
    assert model.build_inputs_from_messages(messages, config) == expected
    assert config["chat_template_kwargs"]["reasoning_content"] is flag


@pytest.mark.parametrize("engine", ["vLLM", "SGLang", "Transformers"])
def test_glm54_launch_preflight(monkeypatch, engine):
    from ...utils import virtualenv_discovery_var
    from .. import llm_family
    from ..cache_manager import LLMCacheManager
    from ..core import create_llm_model_instance
    from ..transformers.multimodal import glm_loop

    module, cls = {
        "vLLM": (vl, vl.VLLMMultiModel),
        "SGLang": (sg, sg.SGLANGVisionModel),
        "Transformers": (glm_loop, glm_loop.GlmLoopModel),
    }[engine]
    family = match_llm("glm-5.4", "pytorch", 754, "none")
    # Simulate an adapter registered while on-demand installation was enabled.
    monkeypatch.setattr(
        llm_family, "check_engine_by_spec_parameters", lambda *args: cls
    )
    monkeypatch.setattr(
        LLMCacheManager, "cache", lambda self: pytest.fail("download started")
    )
    monkeypatch.setattr(module, "_glm54_runtime_error", lambda: "missing GLM Loop")
    with pytest.raises(ValueError, match="missing GLM Loop"):
        create_llm_model_instance(
            "test", "glm-5.4", engine, "pytorch", 754, "none", enable_virtual_env=False
        )
    token = virtualenv_discovery_var.set(True)
    try:
        cls.validate_launch(family)
        virtualenv_discovery_var.set(False)
        monkeypatch.setattr(module, "_glm54_runtime_error", lambda: None)
        cls.validate_launch(family)
    finally:
        virtualenv_discovery_var.reset(token)


def test_glm54_transformers_discovery(monkeypatch):
    from ...utils import get_engine_params_by_name
    from ..llm_family import LLM_ENGINES, SUPPORTED_ENGINES
    from ..transformers.multimodal.glm_loop import GlmLoopModel

    monkeypatch.setitem(SUPPORTED_ENGINES, "Transformers", [GlmLoopModel])
    monkeypatch.setitem(
        LLM_ENGINES["glm-5.4"], "Transformers", [{"llm_class": GlmLoopModel}]
    )
    runtime = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "transformers", runtime)
    monkeypatch.setattr(GlmLoopModel, "check_lib", lambda: True)
    with pytest.raises(ValueError, match="GlmLoopForConditionalGeneration"):
        object.__new__(GlmLoopModel).load()
    params = get_engine_params_by_name("LLM", "glm-5.4", enable_virtual_env=False)
    assert not isinstance(params.get("Transformers"), list)
    runtime.GlmLoopForConditionalGeneration = object
    params = get_engine_params_by_name("LLM", "glm-5.4", enable_virtual_env=False)
    assert isinstance(params["Transformers"], list)


def test_glm54_forced_tools(monkeypatch):
    model = object.__new__(vl.VLLMMultiModel)
    model.model_family = match_llm("glm-5.4", "pytorch", 754, "none")
    model.prepare_parse_reasoning_content(True, True)
    monkeypatch.setattr(model, "_validate_forced_tools", lambda config: None)
    tool = {"type": "function", "function": {"name": "lookup"}}
    for choice in ("required", tool):
        config = {"tools": [tool], "tool_choice": choice}
        assert model._uses_openai_forced_tools(config)
        prepared = model._prepare_openai_forced_tool_config(config)
        assert prepared["_structured_reasoning"] is True
        assert prepared["chat_template_kwargs"]["enable_thinking"] is True
    assert not model._uses_openai_forced_tools({"tool_choice": "auto"})
    with pytest.raises(ValueError, match="declared tool"):
        model._prepare_openai_forced_tool_config({"tools": [], "tool_choice": tool})


def test_glm54_sglang_timeout():
    model = object.__new__(sg.SGLANGVisionModel)
    model.model_family = match_llm("glm-5.4", "pytorch", 754, "none")
    assert model._get_launch_timeout() == sg.LARGE_MODEL_SGLANG_LAUNCH_TIMEOUT


def test_glm54_sglang_entry(monkeypatch):
    entry = type("GlmLoopForConditionalGeneration", (), {})
    disabled = set()
    envs = SimpleNamespace(
        SGLANG_DISABLED_MODEL_ARCHS=SimpleNamespace(get=lambda: disabled)
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.environ", SimpleNamespace(envs=envs))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.models.glm_loop",
        SimpleNamespace(EntryClass=[entry], GlmLoopForConditionalGeneration=entry),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.models.registry", None)
    assert sg._glm54_runtime_error() is None
    disabled.add("glm_loop")
    assert sg._glm54_runtime_error()


def test_glm54_sampling():
    from ..transformers.multimodal.glm_loop import GlmLoopModel

    build = object.__new__(GlmLoopModel).build_generate_kwargs
    assert build({}) == {"max_new_tokens": 512, "do_sample": True}
    assert build({"do_sample": False, "temperature": 0.7}) == {
        "max_new_tokens": 512,
        "do_sample": False,
    }
    sampling = dict(temperature=0.7, top_p=0.8, top_k=10, repetition_penalty=1.2)
    assert build(dict(sampling, max_tokens=20)) == dict(
        sampling, do_sample=True, max_new_tokens=20
    )
    assert build(dict(sampling, temperature=0)) == dict(
        do_sample=False, max_new_tokens=512, repetition_penalty=1.2
    )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("choice", ["auto", "none"])
@pytest.mark.parametrize("nested", [False, True])
def test_glm54_tool_choice(stream, choice, nested):
    from unittest.mock import Mock

    from ..transformers.multimodal.glm_loop import GlmLoopModel

    model = object.__new__(GlmLoopModel)
    model.model_family = match_llm("glm-5.4", "pytorch", 754, "none")
    model.prepare_parse_reasoning_content(True, True)
    model.prepare_parse_tool_calls()
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    context = {"reasoning_effort": "high"}
    if nested:
        context["tools"] = tools
    config = dict(
        stream=stream, tool_choice=choice, tools=tools, chat_template_kwargs=context
    )

    class PromptRendered(Exception):
        pass

    model._processor = Mock()
    model._processor.apply_chat_template.side_effect = PromptRendered
    with pytest.raises(PromptRendered):
        result = model.build_direct_chat_result(
            [{"role": "user", "content": "hello"}], config
        )
        if stream:
            next(result)
    rendered = model._processor.apply_chat_template.call_args.kwargs
    if choice == "auto":
        assert rendered["tools"] == tools
    else:
        assert "tools" not in rendered
    assert rendered["reasoning_effort"] == "high"
    assert config["tools"] == tools
    assert context.get("tools") == (tools if nested else None)


def test_glm54_vllm_text_only(monkeypatch):
    monkeypatch.setattr(vl, "VLLM_VERSION", version.parse("0.34.1rc1"))
    family = match_llm("glm-5.4", "pytorch", 754, "none")
    model = vl.VLLMMultiModel("glm54-test", family, "/models/test", {})
    model._device_count = 1
    limits = {"image": 0, "video": 0}
    for config in ({}, {"limit_mm_per_prompt": '{"image":0}'}):
        assert model._sanitize_model_config(config)["limit_mm_per_prompt"] == limits
        assert model.get_limit_mm_per_prompt() == limits
    for disabled in (False, "false", "0", " No "):
        normalized = model._sanitize_model_config({"enable_mm_embeds": disabled})
        assert normalized["enable_mm_embeds"] is False
    for config in (
        {"enable_mm_embeds": True},
        {"limit_mm_per_prompt": {"image": 1}},
        {"limit_mm_per_prompt": {"video": {"count": 1}}},
    ):
        with pytest.raises(ValueError, match="text only"):
            model._sanitize_model_config(config)


def test_glm54_transformers_vision():
    from ..transformers.multimodal.glm_loop import GlmLoopModel

    family = match_llm("glm-5.4", "pytorch", 754, "none").copy(deep=True)
    family.model_ability = ["chat"]
    assert GlmLoopModel.match_json(family, family.model_specs[0], "none")[0] is False
    for part in (
        {"type": "audio"},
        {"type": "video_url"},
        {"type": "image_url"},
        {"type": "unknown"},
    ):
        with pytest.raises(vl.InvalidModelRequestError):
            GlmLoopModel._get_processed_msgs([{"role": "user", "content": [part]}])


def test_glm54_real_processor():
    """Set GLM54_PROCESSOR_PATH to a local BF16 processor directory."""
    path = os.environ.get("GLM54_PROCESSOR_PATH")
    if not path:
        pytest.skip("GLM-5.4 processor files not configured")
    from PIL import Image
    from transformers import AutoProcessor

    from ..transformers.multimodal.glm_loop import GlmLoopModel

    model = object.__new__(GlmLoopModel)
    model._model = SimpleNamespace(device="cpu")
    model._processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model.model_family = match_llm("glm-5.4", "pytorch", 754, "none")
    model.prepare_parse_reasoning_content(True, True)
    buf = BytesIO()
    Image.new("RGB", (224, 224)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "lookup items",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    batch = model.build_inputs_from_messages(messages, {"tools": tools})
    assert batch["pixel_values"].numel() > 0
    prompt = model._processor.tokenizer.decode(batch["input_ids"][0])
    assert "lookup items" in prompt and "describe" in prompt


@pytest.mark.parametrize("virtual_env", [True, False])
@pytest.mark.parametrize(
    "config",
    [
        {"limit_mm_per_prompt": {"image": 1}},
        {"limit_mm_per_prompt": '{"video":{"count":1}}'},
        {"limit_mm_per_prompt": "invalid"},
        {"enable_mm_embeds": True},
        {"enable_mm_embeds": "true"},
        {"enable_mm_embeds": "1"},
        {"enable_mm_embeds": " YES "},
    ],
)
def test_glm54_reject_media_before_download(monkeypatch, virtual_env, config):
    from .. import llm_family
    from ..cache_manager import LLMCacheManager
    from ..core import create_llm_model_instance

    route = "check_engine_by_spec_parameters"
    if virtual_env:
        route += "_with_virtual_env"
    monkeypatch.setattr(llm_family, route, lambda *args, **kwargs: vl.VLLMMultiModel)
    monkeypatch.setattr(vl, "_glm54_runtime_error", lambda: None)
    monkeypatch.setattr(
        LLMCacheManager, "cache", lambda self: pytest.fail("download started")
    )
    with pytest.raises(ValueError, match="GLM-5.4"):
        create_llm_model_instance(
            "test",
            "glm-5.4",
            "vLLM",
            "pytorch",
            754,
            "none",
            enable_virtual_env=virtual_env,
            **config,
        )


@pytest.mark.parametrize("disabled", [False, "false", "0", " FALSE "])
def test_glm54_config_only_preflight(monkeypatch, disabled):
    from ...utils import virtualenv_discovery_var
    from .. import llm_family
    from ..cache_manager import LLMCacheManager
    from ..core import create_llm_model_instance

    monkeypatch.setattr(vl.VLLMMultiModel, "validate_launch", None)
    monkeypatch.setattr(
        llm_family, "check_engine_by_spec_parameters", lambda *args: vl.VLLMMultiModel
    )

    class CacheReached(Exception):
        pass

    def stop_at_cache(self):
        raise CacheReached

    monkeypatch.setattr(LLMCacheManager, "cache", stop_at_cache)
    args = ("test", "glm-5.4", "vLLM", "pytorch", 754, "none")
    previous = virtualenv_discovery_var.get()
    with pytest.raises(ValueError, match="text only"):
        create_llm_model_instance(
            *args, enable_virtual_env=False, enable_mm_embeds="true"
        )
    assert virtualenv_discovery_var.get() is previous
    with pytest.raises(CacheReached):
        create_llm_model_instance(
            *args, enable_virtual_env=False, enable_mm_embeds=disabled
        )
    assert virtualenv_discovery_var.get() is previous


def test_glm54_offline_processor():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        Glm4vImageProcessor,
        Glm4vProcessor,
        Glm4vVideoProcessor,
        PreTrainedTokenizerFast,
    )

    from ..transformers.multimodal.glm_loop import GlmLoopModel

    # CI's Transformers predates Glm5Next. Exercise real content traversal and
    # GLM-5.4 Jinja rendering with a local vocabulary and structured text parts.
    backend = Tokenizer(
        WordLevel(
            {
                "[UNK]": 0,
                "hello": 1,
                "lookup": 2,
                "reply": 3,
                "<|image|>": 4,
                "<|video|>": 5,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    model = object.__new__(GlmLoopModel)
    model.model_family = match_llm("glm-5.4", "pytorch", 754, "none")
    model._model = SimpleNamespace(device="cpu")
    model.prepare_parse_reasoning_content(True, True)
    model._processor = Glm4vProcessor(
        image_processor=Glm4vImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Glm4vVideoProcessor(),
        chat_template=model.model_family.chat_template,
    )
    messages = [
        {"role": role, "content": [{"type": "text", "text": text}]}
        for role, text in [("user", "hello"), ("assistant", "reply"), ("user", "hello")]
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    for enabled in (False, True):
        config = {"chat_template_kwargs": {"reasoning_content": None}}
        if enabled:
            config["tools"] = tools
        ids = model.build_inputs_from_messages(messages, config)["input_ids"][
            0
        ].tolist()
        assert ids.count(1) == 2 and 3 in ids
        assert (2 in ids) == enabled


@pytest.mark.asyncio
@pytest.mark.parametrize("modality", ["image", "video"])
async def test_glm54_vllm_media_preflight(modality):
    from ....api.protocols.anthropic_capabilities import SupportLevel

    family = match_llm("glm-5.4", "pytorch", 754, "none")
    model = vl.VLLMMultiModel("glm54-test", family, "/models/test", {})
    model._explicit_limit_mm_per_prompt = {"image": 0, "video": 0}
    caps = model.get_anthropic_capabilities()
    assert caps.vision == SupportLevel.UNSUPPORTED
    assert caps.max_images_per_prompt == 0
    key = f"{modality}_url"
    messages = [{"role": "user", "content": [{"type": key, key: {"url": "x"}}]}]
    with pytest.raises(vl.InvalidModelRequestError, match="Use SGLang or Transformers"):
        await model.async_preflight_multimodal_request(messages)
