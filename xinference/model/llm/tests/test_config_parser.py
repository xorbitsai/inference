# CI: linux
import json

import pytest

from xinference.model.llm.config_parser import (
    _resolve_config_and_dir,
    build_llm_registration_from_local_config,
)
from xinference.model.llm.llm_family import BUILTIN_LLM_PROMPT_STYLE, CustomLLMFamilyV2
from xinference.model.llm.utils import ChatModelMixin


@pytest.fixture(autouse=True)
def allow_test_model_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("XINFERENCE_MODEL_REGISTER_ROOTS", str(tmp_path))


def _write_config(model_dir, config):
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config))


@pytest.mark.parametrize("ref_name", ["main", "master"])
def test_auto_register_huggingface_cache_root(tmp_path, ref_name):
    cache_root = tmp_path / "models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B"
    revision = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
    snapshot_dir = cache_root / "snapshots" / revision
    _write_config(
        snapshot_dir,
        {
            "architectures": ["Qwen2ForCausalLM"],
            "text_config": {
                "hidden_size": 3584,
                "model_size_in_billions": 7,
                "num_hidden_layers": 28,
                "max_position_embeddings": 131072,
            },
        },
    )
    (cache_root / "refs").mkdir()
    (cache_root / "refs" / ref_name).write_text(revision)

    result = build_llm_registration_from_local_config(
        str(cache_root), "deepseek-r1-distill-qwen"
    )

    assert result["context_length"] == 131072
    assert result["model_specs"] == [
        {
            "model_uri": str(snapshot_dir),
            "model_format": "pytorch",
            "model_size_in_billions": "7",
            "quantization": "none",
        }
    ]


@pytest.mark.parametrize("filename", ["config.json", "model.safetensors"])
def test_auto_register_explicit_snapshot_file_symlink(tmp_path, filename):
    snapshot_dir = tmp_path / "snapshots" / "revision"
    snapshot_dir.mkdir(parents=True)
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    config_blob = blobs_dir / "config-hash"
    config_blob.write_text(
        json.dumps({"max_position_embeddings": 4096, "model_size_in_billions": 7})
    )
    (snapshot_dir / "config.json").symlink_to(config_blob)
    weights_blob = blobs_dir / "weights-hash"
    weights_blob.write_bytes(b"weights")
    (snapshot_dir / "model.safetensors").symlink_to(weights_blob)
    (snapshot_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"})
    )

    result = build_llm_registration_from_local_config(
        str(snapshot_dir / filename), "custom"
    )

    assert result["context_length"] == 4096
    assert "chat" in result["model_ability"]
    assert result["model_specs"][0]["model_size_in_billions"] == "7"
    assert result["model_specs"][0]["model_uri"] == str(snapshot_dir)


def test_auto_register_uses_config_before_architecture_estimate(tmp_path):
    model_dir = tmp_path / "custom-qwen"
    _write_config(
        model_dir,
        {
            "max_position_embeddings": 4096,
            "text_config": {
                "hidden_size": 2048,
                "model_size_in_billions": 0.8,
                "num_hidden_layers": 24,
                "max_position_embeddings": 262144,
            },
        },
    )

    result = build_llm_registration_from_local_config(str(model_dir), "qwen3.5")

    assert result["context_length"] == 4096
    assert result["model_specs"][0]["model_size_in_billions"] == "0_8"


@pytest.mark.parametrize(
    "model_dir_name",
    [
        "ERNIE-4.5-300B-47B-PT-4bit",
        "TinyLlama-1.1B-step-50K-105b-GGUF",
    ],
)
def test_auto_register_does_not_infer_size_from_path(tmp_path, model_dir_name):
    model_dir = tmp_path / model_dir_name
    _write_config(
        model_dir,
        {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_parameters_in_billions": 6.6,
        },
    )

    result = build_llm_registration_from_local_config(str(model_dir), "custom")

    assert result["model_specs"][0]["model_size_in_billions"] == "6_6"


def test_huggingface_cache_root_requires_unambiguous_snapshot(tmp_path):
    cache_root = tmp_path / "models--org--model-7B"
    _write_config(cache_root / "snapshots" / "revision-a", {})
    _write_config(cache_root / "snapshots" / "revision-b", {})

    with pytest.raises(ValueError, match="Multiple Hugging Face snapshots"):
        _resolve_config_and_dir(str(cache_root))


@pytest.mark.parametrize(
    "quantization_config, model_format, quantization",
    [
        (
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
            },
            "fp8",
            "FP8",
        ),
        (
            {"quant_method": "bitsandbytes", "load_in_4bit": True},
            "bnb",
            "4-bit",
        ),
        (
            {"quant_method": "bitsandbytes", "load_in_8bit": True},
            "bnb",
            "8-bit",
        ),
    ],
)
def test_auto_register_quantization_without_bits(
    tmp_path, quantization_config, model_format, quantization
):
    model_dir = tmp_path / "quantized-model"
    _write_config(
        model_dir,
        {
            "max_position_embeddings": 4096,
            "model_size_in_billions": 8,
            "quantization_config": quantization_config,
        },
    )

    result = build_llm_registration_from_local_config(str(model_dir), "custom")

    assert result["model_specs"][0]["model_format"] == model_format
    assert result["model_specs"][0]["quantization"] == quantization


@pytest.fixture
def windows_default_encoding(monkeypatch):
    # Text files opened without an encoding use the locale encoding, which is
    # cp1252 or gbk on Windows. Reproduce that on every platform.
    import builtins

    from xinference.model.llm import config_parser

    def _open(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs and not args[1:2]:
            kwargs["encoding"] = "cp1252"
        return builtins.open(file, mode, *args, **kwargs)

    monkeypatch.setattr(config_parser, "open", _open, raising=False)


def test_auto_register_reads_utf8_tokenizer_config(tmp_path, windows_default_encoding):
    model_dir = tmp_path / "deepseek-r1-distill"
    _write_config(
        model_dir,
        {"max_position_embeddings": 4096, "model_size_in_billions": 7},
    )
    template = "{{ '<｜begin▁of▁sentence｜>' + messages[0]['content'] }}"
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template}, ensure_ascii=False),
        encoding="utf-8",
    )

    result = build_llm_registration_from_local_config(str(model_dir), "custom")

    assert "chat" in result["model_ability"]
    assert result["chat_template"] == template


def test_auto_register_reads_utf8_chat_template_file(
    tmp_path, windows_default_encoding
):
    model_dir = tmp_path / "deepseek-r1-distill"
    _write_config(
        model_dir,
        {"max_position_embeddings": 4096, "model_size_in_billions": 7},
    )
    template = "{{ '<｜begin▁of▁sentence｜>' + messages[0]['content'] }}"
    (model_dir / "chat_template.jinja").write_text(template, encoding="utf-8")

    result = build_llm_registration_from_local_config(str(model_dir), "custom")

    assert "chat" in result["model_ability"]
    assert result["chat_template"] == template


@pytest.mark.parametrize("source", ["tokenizer_config.json", "chat_template.jinja"])
def test_auto_register_custom_family_renders_messages(tmp_path, source):
    template = (
        "{% for m in messages %}[{{ m.role }}] {{ m.content }} {% endfor %}"
        "[assistant] "
    )
    _write_config(tmp_path, {"model_size_in_billions": 1})
    if source.endswith(".json"):
        content = json.dumps({"chat_template": template})
    else:
        content = template
    (tmp_path / source).write_text(content, encoding="utf-8")

    result = build_llm_registration_from_local_config(str(tmp_path), "custom")
    family = CustomLLMFamilyV2.parse_raw(
        json.dumps({"version": 2, "model_name": "my-model", **result})
    )

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hello."},
    ]
    model = ChatModelMixin()
    model.model_family = family
    prompt = model.get_full_context(messages, family.chat_template)
    assert prompt == "[system] Be brief. [user] Say hello. [assistant] "
    assert family.stop is None
    assert family.stop_token_ids is None


# DeepSeek-V4-Flash has a built-in style with an empty template.
@pytest.mark.parametrize("family", ["deepseek-r1-distill-qwen", "DeepSeek-V4-Flash"])
def test_auto_register_keeps_builtin_prompt_style(tmp_path, family):
    _write_config(tmp_path, {"model_size_in_billions": 7})
    (tmp_path / "chat_template.jinja").write_text("checkpoint", encoding="utf-8")

    result = build_llm_registration_from_local_config(str(tmp_path), family)

    style = BUILTIN_LLM_PROMPT_STYLE[family]
    for key in (
        "chat_template",
        "stop",
        "stop_token_ids",
        "reasoning_start_tag",
        "reasoning_end_tag",
    ):
        assert result[key] == style[key]


@pytest.mark.parametrize("template", [None, " \n "])
def test_auto_register_without_template_is_generate_only(tmp_path, template):
    _write_config(tmp_path, {"model_size_in_billions": 1})
    if template is not None:
        (tmp_path / "chat_template.jinja").write_text(template, encoding="utf-8")

    result = build_llm_registration_from_local_config(str(tmp_path), "custom")

    assert result["model_ability"] == ["generate"]
    assert "chat_template" not in result
