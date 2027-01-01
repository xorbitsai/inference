# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
import copy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .. import BUILTIN_LLM_FAMILIES
from ..core import LLM
from ..reasoning_controls import ReasoningEffortConfig, normalize_reasoning_controls
from ..utils import ChatModelMixin


def family(name):
    return next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == name)


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, 1),
        (100, 100),
        ("none", "none"),
        ("low", 50),
        ("medium", 62),
        ("high", 75),
        ("max", 100),
    ],
)
@pytest.mark.parametrize(
    "name",
    ["DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1214"],
)
def test_deepseek_native_effort(name, value, expected):
    capability = family(name).get_reasoning_effort()
    config = normalize_reasoning_controls({"reasoning_effort": value}, capability)
    assert config == {"chat_template_kwargs": {"reasoning_effort": expected}}


@pytest.mark.parametrize(
    "value", [True, False, 0, 101, 1.5, "75", "minimal", "xhigh", [], {}, None]
)
def test_invalid_deepseek_effort(value):
    with pytest.raises(ValueError, match="Invalid reasoning_effort"):
        normalize_reasoning_controls(
            {"reasoning_effort": value},
            family("DeepSeek-V4.1-Flash-1017").get_reasoning_effort(),
        )


@pytest.mark.parametrize("value", ["low", "high", "max"])
def test_glm_effort_reaches_official_template(value):
    model = family("glm-5.3")
    config = normalize_reasoning_controls(
        {"reasoning_effort": value}, model.get_reasoning_effort()
    )
    prompt = ChatModelMixin()._build_from_raw_template(
        [{"role": "user", "content": "hello"}],
        model.chat_template,
        **config["chat_template_kwargs"],
    )
    assert f"Reasoning Effort: {value.capitalize()}" in prompt


def test_glm_medium_is_a_declared_alias_for_high():
    # OpenAI clients send "medium" by default. GLM-5.3 has no medium level, so
    # the capability declares where it goes instead of the template's silent
    # fallback to Max for unknown names.
    model = family("glm-5.3")
    capability = model.get_reasoning_effort()
    assert capability.dict()["aliases"] == {"medium": "high"}
    config = normalize_reasoning_controls({"reasoning_effort": "medium"}, capability)
    assert config == {"chat_template_kwargs": {"reasoning_effort": "high"}}
    prompt = ChatModelMixin()._build_from_raw_template(
        [{"role": "user", "content": "hello"}],
        model.chat_template,
        **config["chat_template_kwargs"],
    )
    assert "Reasoning Effort: High" in prompt


@pytest.mark.parametrize("value", ["minimal", "xhigh", "Medium", 50])
def test_no_silent_glm_fallback_for_undeclared_effort(value):
    with pytest.raises(ValueError, match="low, medium, high, max"):
        normalize_reasoning_controls(
            {"reasoning_effort": value}, family("glm-5.3").get_reasoning_effort()
        )


def test_equivalent_aliases_and_independent_budget_do_not_mutate_request():
    request = {
        "reasoning_effort": "high",
        "max_tokens": 4096,
        "thinking_budget": 1024,
        "chat_template_kwargs": '{"reasoning_effort": 75, "custom": true}',
    }
    original = copy.deepcopy(request)
    config = normalize_reasoning_controls(
        request, family("DeepSeek-V4.1-Flash-1017").get_reasoning_effort()
    )
    assert request == original
    assert config["chat_template_kwargs"] == {
        "reasoning_effort": 75,
        "custom": True,
        "thinking_budget": 1024,
        "enable_thinking": True,
    }


@pytest.mark.parametrize(
    "config",
    [
        {
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        {"thinking_budget": 10, "chat_template_kwargs": {"thinking_budget": 20}},
        {"thinking_budget": True},
        {"thinking_budget": 0},
        {"thinking_budget": "10"},
        {"thinking_budget": 10, "max_tokens": 10},
        {"thinking_budget": 10, "chat_template_kwargs": {"enable_thinking": False}},
    ],
)
def test_conflicts_and_invalid_budgets(config):
    with pytest.raises(ValueError):
        normalize_reasoning_controls(config, family("glm-5.3").get_reasoning_effort())


def test_unknown_capability_is_not_inferred_from_reasoning_ability():
    assert family("qwen3").get_reasoning_effort() is None
    with pytest.raises(NotImplementedError, match="declared native"):
        normalize_reasoning_controls({"reasoning_effort": "high"}, None)


def test_custom_family_inherits_or_declares_effort():
    custom = family("glm-5.3").copy(deep=True)
    custom.model_family = "glm-5.3"
    custom.model_name = "local-glm"
    custom.reasoning_effort = None
    assert custom.to_description()["reasoning_effort"]["values"] == [
        "low",
        "medium",
        "high",
        "max",
    ]
    custom.reasoning_effort = ReasoningEffortConfig(values=["medium"])
    assert custom.get_reasoning_effort().values == ["medium"]


def test_budget_preflight_checks_backend_and_options():
    from ..mlx.core import MLXChatModel
    from ..reasoning_parser import ReasoningParser

    model = object.__new__(MLXChatModel)
    model.model_family = family("glm-5.3")
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    model._tokenizer = SimpleNamespace(
        encode=lambda text, **kw: list(text.encode()), unk_token_id=None, eos_token_id=0
    )
    config = model.prepare_reasoning_request({"thinking_budget": 10, "max_tokens": 30})
    assert config["_mlx_thinking_budget"] == 10
    assert config["chat_template_kwargs"]["enable_thinking"] is True
    with pytest.raises(NotImplementedError, match="structured output"):
        model.prepare_reasoning_request(
            {"thinking_budget": 10, "response_format": {"type": "json_object"}}
        )
    model.reasoning_parser = None
    with pytest.raises(NotImplementedError, match="reasoning markers"):
        model.prepare_reasoning_request({"thinking_budget": 10})


@pytest.mark.parametrize(
    "constraint",
    [
        {"guided_json": {"type": "object"}},
        {"guided_json": {}},
        {"guided_regex": "[a-z]+"},
        {"guided_choice": ["yes", "no"]},
        {"guided_grammar": 'root ::= "yes"'},
        {"guided_json_object": True},
    ],
)
def test_budget_rejects_guided_constraints_before_decoding(constraint):
    model = SimpleNamespace(
        _reasoning_effort_capability=lambda: None,
        reasoning_parser=SimpleNamespace(reasoning_end_tag="</think>"),
        _apply_thinking_budget=Mock(),
    )
    with pytest.raises(NotImplementedError, match="structured output"):
        LLM.prepare_reasoning_request(
            model, {"thinking_budget": 10, "max_tokens": 30, **constraint}
        )
    model._apply_thinking_budget.assert_not_called()
    assert LLM.prepare_reasoning_request(model, constraint) == constraint


def test_budget_accepts_inactive_guided_options():
    model = SimpleNamespace(
        _reasoning_effort_capability=lambda: None,
        reasoning_parser=SimpleNamespace(reasoning_end_tag="</think>"),
        _apply_thinking_budget=Mock(),
    )
    config = LLM.prepare_reasoning_request(
        model,
        {
            "thinking_budget": 10,
            "max_tokens": 30,
            "guided_json": None,
            "guided_json_object": False,
            "guided_regex": None,
            "guided_choice": [],
            "guided_grammar": "",
            "guided_decoding_backend": "xgrammar",
            "guided_whitespace_pattern": "[ ]*",
        },
    )
    model._apply_thinking_budget.assert_called_once_with(config)


def test_anthropic_effort_is_native_and_preserves_system_prompt():
    from ..transformers.core import PytorchChatModel

    model = object.__new__(PytorchChatModel)
    model.model_family = family("glm-5.3")
    model.model_uid = "glm"
    model.reasoning_parser = None
    model.count_tokens = lambda *args: 10
    messages = [
        {"role": "system", "content": "Keep this unchanged"},
        {"role": "user", "content": "hi"},
    ]
    prepared = LLM.prepare_anthropic_request(
        model,
        messages,
        {
            "reasoning_effort": "high",
            "_anthropic_requested_features": ["reasoning_effort"],
        },
    )
    assert prepared["messages"] == messages
    assert (
        prepared["generate_config"]["chat_template_kwargs"]["reasoning_effort"]
        == "high"
    )
    assert model.get_anthropic_capabilities().reasoning_effort == "native"


@pytest.mark.parametrize(
    "engine,native",
    [
        ("vllm", "thinking_token_budget"),
        ("sglang", "max_thinking_tokens"),
        ("mlx", "_mlx_thinking_budget"),
    ],
)
def test_budget_is_only_enforced_on_pd_decode(engine, native):
    from ..mlx.core import MLXChatModel
    from ..sglang.core import SGLANGChatModel
    from ..vllm.core import VLLMChatModel

    model = object.__new__(
        {"vllm": VLLMChatModel, "sglang": SGLANGChatModel, "mlx": MLXChatModel}[engine]
    )
    config = {
        "max_tokens": 1,
        native: 1024,
        "_pd_kv_transfer_params": {"do_remote_decode": True},
        "chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 1024},
    }
    model._apply_thinking_budget(config)
    assert native not in config
    assert config["chat_template_kwargs"]["thinking_budget"] == 1024


@pytest.mark.parametrize(
    "capability",
    [
        {"values": []},
        {"values": ["high", "high"]},
        {"values": ["high"], "integer_range": [100, 1]},
        {"values": ["high"], "aliases": {"high": 50}},
        {"values": ["high"], "integer_range": [1, 100], "aliases": {"medium": 50}},
        {"values": ["high"], "integer_range": [1, 100], "aliases": {"high": 101}},
        {"values": ["high"], "integer_range": [1, 100], "aliases": {"high": True}},
        {"values": ["medium", "high"], "aliases": {"medium": "max"}},
        {"values": ["high"], "aliases": {"high": "high"}},
        {
            "values": ["low", "medium", "high"],
            "aliases": {"low": "medium", "medium": "high"},
        },
        {"values": ["medium", "high"], "aliases": {"medium": ""}},
    ],
)
def test_invalid_capability_declarations(capability):
    with pytest.raises(ValueError):
        ReasoningEffortConfig.parse_obj(capability)


def test_name_alias_declaration_round_trips():
    capability = ReasoningEffortConfig.parse_obj(
        {"values": ["low", "medium", "high"], "aliases": {"medium": "high"}}
    )
    assert capability.normalize("medium", "reasoning_effort") == "high"
    assert capability.normalize("low", "reasoning_effort") == "low"
    assert ReasoningEffortConfig.parse_obj(capability.dict()) == capability


def test_effort_capabilities_are_version_specific():
    old = family("DeepSeek-V4-Flash").get_reasoning_effort()
    updated = family("DeepSeek-V4-Flash-0731").get_reasoning_effort()
    assert old.values == ["high", "max"]
    assert updated.values == ["low", "high", "max"]
    with pytest.raises(ValueError):
        old.normalize("low", "reasoning_effort")
    assert updated.normalize("low", "reasoning_effort") == "low"


def test_runtime_budget_capability_checks_mlx_without_generating():
    from ..mlx.core import MLXChatModel
    from ..reasoning_parser import ReasoningParser

    model = object.__new__(MLXChatModel)
    model.model_family = family("glm-5.3")
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    model._tokenizer = SimpleNamespace(
        encode=lambda text, **kw: list(text.encode()), eos_token_id=0
    )
    assert model.get_reasoning_capabilities() == {"supports_thinking_budget": True}
    model._xavier = object()
    assert model.get_reasoning_capabilities() == {"supports_thinking_budget": False}
    model._xavier = None
    model.reasoning_parser = None
    assert model.get_reasoning_capabilities() == {"supports_thinking_budget": False}


@pytest.mark.parametrize(
    "request_",
    [
        {"thinking_budget": 0},
        {"chat_template_kwargs": {"thinking_budget": 0, "reasoning_content": True}},
        {"chat_template_kwargs": '{"thinking_budget": 0}'},
    ],
)
def test_seed_oss_zero_budget_closes_reasoning_in_its_template(request_):
    seed = family("seed-oss")
    config = normalize_reasoning_controls(request_, None, template_zero_budget=True)
    context = config["chat_template_kwargs"]
    assert context["thinking_budget"] == 0
    assert "enable_thinking" not in context
    render = ChatModelMixin()._build_from_raw_template
    messages = [{"role": "user", "content": "hello"}]
    assert render(messages, seed.chat_template).endswith("assistant\n")
    assert render(messages, seed.chat_template, **context).endswith(
        "assistant\n<seed:think>\n<seed:cot_budget_reflect>The current thinking "
        "budget is 0, so I will directly start answering the question."
        "</seed:cot_budget_reflect>\n</seed:think>"
    )


@pytest.mark.parametrize(
    "config",
    [
        {"thinking_budget": False},
        {"thinking_budget": -1},
        {"thinking_budget": 0.0},
        {"thinking_budget": "0"},
        {"thinking_budget": 10, "max_tokens": 10},
        {"thinking_budget": 10, "chat_template_kwargs": {"enable_thinking": False}},
    ],
)
def test_template_budget_families_keep_the_other_budget_rules(config):
    with pytest.raises(ValueError):
        normalize_reasoning_controls(config, None, template_zero_budget=True)


def test_zero_budget_preflight_needs_no_native_budget():
    from ..transformers.core import PytorchChatModel

    model = object.__new__(PytorchChatModel)
    model.reasoning_parser = None
    request = {"chat_template_kwargs": {"thinking_budget": 0}, "max_tokens": 30}
    custom = family("seed-oss").copy(deep=True)
    custom.model_family = "seed-oss"
    custom.model_name = "local-seed"
    for seed in (family("seed-oss"), custom):
        model.model_family = seed
        assert model.prepare_reasoning_request(request) == request
    model.model_family = family("qwen3")
    with pytest.raises(ValueError, match="positive integer"):
        model.prepare_reasoning_request(request)


@pytest.mark.parametrize(
    "engine,native",
    [
        ("vllm", "thinking_token_budget"),
        ("sglang", "max_thinking_tokens"),
        ("mlx", "_mlx_thinking_budget"),
    ],
)
def test_template_zero_budget_is_never_an_engine_budget(monkeypatch, engine, native):
    from ..mlx.core import MLXChatModel
    from ..reasoning_parser import SeedOssReasoningParser
    from ..sglang.core import SGLANGChatModel
    from ..vllm.core import VLLMChatModel

    def sampling(*, thinking_token_budget=None):
        pass

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=sampling))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(
            GenerateReqInput=SimpleNamespace(
                __dataclass_fields__={"max_thinking_tokens": None}
            )
        ),
    )
    seed = family("seed-oss")
    model = object.__new__(
        {"vllm": VLLMChatModel, "sglang": SGLANGChatModel, "mlx": MLXChatModel}[engine]
    )
    model.reasoning_parser = SeedOssReasoningParser(
        True, seed.reasoning_start_tag, seed.reasoning_end_tag
    )
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            reasoning_config=SimpleNamespace(
                reasoning_start_str=seed.reasoning_start_tag,
                reasoning_end_str=seed.reasoning_end_tag,
            )
        )
    )
    model._model_config = {"enable_strict_thinking": True}
    model._tokenizer = SimpleNamespace(
        encode=lambda text, **kw: list(text.encode()), unk_token_id=None, eos_token_id=0
    )
    # Generation applies the budget again, after chat_template_kwargs gained
    # the parser's enable_thinking default.
    config = {"chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 0}}
    model._apply_thinking_budget(config)
    assert native not in config
