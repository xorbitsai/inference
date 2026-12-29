# CI: linux
import base64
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
    for engine in ("vllm", "sglang"):
        assert any(
            package.startswith(f"{engine} @ git+https://github.com/")
            for package in family.virtualenv.packages
        )
    # qwen_omni_utils imports audioread even for image-only requests.
    assert 'audioread ; #engine# == "vllm"' in family.virtualenv.packages
    assert set(family.virtualenv.online_only_engines) == {"sglang", "vllm"}
    assert PytorchChatModel.match_json(family, spec, quant)[0] is False
    assert all(
        package.endswith(('"vllm"', '"sglang"'))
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
async def test_glm54_request(monkeypatch, cls, effort, tmp_path):
    from PIL import Image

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
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": effort},
    }
    result = await model._prepare_chat_inputs(messages, config)
    if cls is vl.VLLMMultiModel:
        inputs, passed, kwargs, params = result
        prompt = inputs["prompt"]
        assert inputs["multi_modal_data"]["image"] == [image]
        assert params["chat_template_kwargs"]["enable_thinking"] is True
    else:
        prompt, images, passed, kwargs, params = result
        assert images[0].startswith("data:image/jpeg;base64,")
    assert passed == tools
    assert kwargs["enable_thinking"] is True
    assert f"Reasoning Effort: {effort.title()}" in prompt
    assert "<|image|>" in prompt and "lookup items" in prompt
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
