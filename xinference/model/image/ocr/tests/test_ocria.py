# CI: linux

import base64
import io
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from .. import ocria
from ..ocria import LlamaCppOCRiaModel, OCRiaModel


@pytest.fixture
def available_mps_device(monkeypatch):
    get_available_device = Mock(return_value="mps")
    monkeypatch.setattr(ocria, "get_available_device", get_available_device)
    return get_available_device


@pytest.fixture
def transformers_runtime(monkeypatch):
    runtime = ModuleType("transformers")
    runtime.__version__ = "5.3.0"
    runtime.AutoProcessor = Mock()
    runtime.AutoModelForImageTextToText = Mock()
    monkeypatch.setitem(sys.modules, "transformers", runtime)
    return runtime


@pytest.mark.parametrize(
    "generation_args, max_new_tokens",
    [
        ({}, 24576),
        ({"max_tokens": 32}, 32),
        ({"max_tokens": 32, "max_new_tokens": 64}, 64),
    ],
)
def test_ocria_uses_local_prompt_and_preserves_markdown(
    transformers_runtime,
    available_mps_device,
    tmp_path,
    generation_args,
    max_new_tokens,
):
    system_prompt = "Transcribe this page exactly.\n"
    (tmp_path / "prompt.txt").write_text(system_prompt, encoding="utf-8")
    processor = transformers_runtime.AutoProcessor.from_pretrained.return_value
    model = (
        transformers_runtime.AutoModelForImageTextToText.from_pretrained.return_value
    )
    model.to.return_value = model.eval.return_value = model
    model.device = torch.device("cpu")
    model.dtype = torch.float32

    # Include nested code fences to distinguish them from the model's wrapper.
    markdown = (
        "# Heading\n\n"
        '<table><tr><td colspan="2">Header</td></tr></table>\n\n'
        "$x^2$\n\n```mermaid\ngraph TD\n```\n\n    indented text"
    )
    processor.decode.return_value = f"```markdown\n{markdown}\n```\n"
    encoded = processor.apply_chat_template.return_value
    input_ids = torch.tensor([[1, 2]])
    encoded.to.return_value = {"input_ids": input_ids}

    def generate(**kwargs):
        assert torch.is_inference_mode_enabled()
        return torch.tensor([[1, 2, 3, 4]])

    model.generate.side_effect = generate
    adapter = OCRiaModel("ocria-test", str(tmp_path), device="cpu", cpu_offload=True)
    with Image.new("RGBA", (10, 20)) as page:
        assert (
            adapter.ocr(
                page,
                prompt="Generic UI prompt",
                request_id="request",
                model_size="gundam",
                test_compress=False,
                save_results=False,
                eval_mode=True,
                enable_thinking=True,
                **generation_args,
            )
            == markdown
        )

    transformers_runtime.AutoProcessor.from_pretrained.assert_called_once_with(
        str(tmp_path), local_files_only=True
    )
    transformers_runtime.AutoModelForImageTextToText.from_pretrained.assert_called_once_with(
        str(tmp_path), local_files_only=True, dtype=torch.float32
    )
    available_mps_device.assert_not_called()
    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once_with()
    template_call = processor.apply_chat_template.call_args
    system, user = template_call.args[0]
    assert system == {
        "role": "system",
        "content": [{"type": "text", "text": system_prompt}],
    }
    assert user["role"] == "user"
    (page_content,) = user["content"]
    assert page_content["type"] == "image"
    assert page_content["image"].mode == "RGB"
    assert page_content["image"].size == (10, 20)
    assert template_call.kwargs == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt",
        "enable_thinking": False,
    }
    encoded.to.assert_called_once_with(device=model.device, dtype=model.dtype)
    model.generate.assert_called_once_with(
        input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False
    )
    assert processor.decode.call_args.args[0].tolist() == [3, 4]
    assert processor.decode.call_args.kwargs == {
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }


def test_ocria_load_requires_cached_prompt(transformers_runtime, tmp_path):
    adapter = OCRiaModel("ocria-test", str(tmp_path), device="cpu")
    with pytest.raises(FileNotFoundError, match="prompt.txt"):
        adapter.load()
    transformers_runtime.AutoProcessor.from_pretrained.assert_not_called()
    transformers_runtime.AutoModelForImageTextToText.from_pretrained.assert_not_called()


def test_ocria_load_rejects_incompatible_transformers(transformers_runtime):
    transformers_runtime.__version__ = "5.2.0"
    with pytest.raises(ImportError, match=r"transformers>=5\.3\.0"):
        OCRiaModel("ocria-test").load()


@pytest.fixture
def llamacpp_runtime(monkeypatch):
    runtime = ModuleType("xllamacpp")
    runtime.CommonParams = Mock(
        return_value=SimpleNamespace(
            model=SimpleNamespace(path=""),
            mmproj=SimpleNamespace(path=""),
            cpuparams=SimpleNamespace(n_threads=-1),
            cpuparams_batch=SimpleNamespace(n_threads=-1),
            no_extra_bufts=False,
        )
    )
    runtime.llama_flash_attn_type = SimpleNamespace(LLAMA_FLASH_ATTN_TYPE_ENABLED=1)
    runtime.Server = Mock()
    monkeypatch.setitem(sys.modules, "xllamacpp", runtime)
    return runtime


@pytest.fixture
def gguf_checkpoint(tmp_path):
    model_path = tmp_path / "OCRia-1-Q8_0.gguf"
    original = tmp_path / "storage"
    original.mkdir()
    (original / model_path.name).touch()
    model_path.symlink_to(original / model_path.name)
    projector = tmp_path / "mmproj-OCRia-1-f16.gguf"
    projector.touch()
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("OCRia system prompt.\n", encoding="utf-8")
    return SimpleNamespace(model=model_path, projector=projector, prompt=prompt_path)


@pytest.mark.parametrize("use_directory", [False, True])
def test_ocria_gguf_uses_only_local_system_prompt_and_image(
    llamacpp_runtime, available_mps_device, gguf_checkpoint, use_directory
):
    file_path = gguf_checkpoint.model
    model_spec = SimpleNamespace(
        model_name="OCRia-1",
        model_format="ggufv2",
        model_ability=["ocr"],
        quantization="Q8_0",
        model_file_name_template="OCRia-1-{quantization}.gguf",
        multimodal_projector=gguf_checkpoint.projector.name,
        ocr_prompt_file=gguf_checkpoint.prompt.name,
    )
    assert LlamaCppOCRiaModel.match(model_spec)
    launch_options = (
        {
            "n_ctx": 4096,
            "n_batch": 128,
            "n_threads": 2,
            "no_extra_bufts": True,
            "image_max_tokens": 512,
        }
        if use_directory
        else {}
    )
    generation_options = (
        {"max_tokens": 64, "max_new_tokens": 32} if use_directory else {}
    )
    model = LlamaCppOCRiaModel(
        "ocria-gguf-test",
        str(file_path.parent if use_directory else file_path),
        model_spec=model_spec,
        device="cpu",
        **launch_options,
    )
    server = llamacpp_runtime.Server.return_value
    markdown = "## Document\n\n<table><tr><td>$x^2$</td></tr></table>\n\n```mermaid\ngraph TD\n```"

    server.handle_chat_completions.return_value = {
        "choices": [{"message": {"content": f"```markdown\n{markdown}\n```"}}]
    }
    with Image.new("RGBA", (10, 20)) as page:
        assert (
            model.ocr(
                page,
                prompt="UI prompt",
                system_prompt="Ignored system prompt",
                chat_template_kwargs={"enable_thinking": True},
                **generation_options,
            )
            == markdown
        )

    params = llamacpp_runtime.Server.call_args.args[0]
    available_mps_device.assert_not_called()
    assert params.model.path == str(file_path)
    assert params.mmproj.path == str(gguf_checkpoint.projector)
    assert params.use_jinja is True
    assert params.n_parallel == 1
    assert params.endpoint_metrics is True
    assert params.n_ctx == (4096 if use_directory else 32768)
    assert params.flash_attn_type == 1
    assert params.n_gpu_layers == 0
    assert params.mmproj_use_gpu is False
    assert params.no_extra_bufts is use_directory
    if use_directory:
        assert params.n_batch == 128
        assert params.image_max_tokens == 512
        assert params.cpuparams.n_threads == params.cpuparams_batch.n_threads == 2
    request = server.handle_chat_completions.call_args.args[0]
    assert request["model"] == "ocria-gguf-test"
    assert request["stream"] is False
    assert request["max_tokens"] == (32 if use_directory else 24576)
    assert request["temperature"] == 0
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    system, user = request["messages"]
    assert system == {"role": "system", "content": "OCRia system prompt.\n"}
    assert user["role"] == "user"
    (page_content,) = user["content"]
    assert page_content["type"] == "image_url"
    url = page_content["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as encoded:
        assert encoded.mode == "RGB"
        assert encoded.size == (10, 20)
    model.stop()
    assert model._model is None


@pytest.mark.parametrize("missing", ["projector", "prompt"])
def test_ocria_gguf_requires_all_local_files(
    llamacpp_runtime, gguf_checkpoint, missing
):
    missing_path = getattr(gguf_checkpoint, missing)
    missing_path.unlink()
    model = LlamaCppOCRiaModel(
        "ocria-gguf-test", str(gguf_checkpoint.model), device="cpu"
    )
    with pytest.raises(FileNotFoundError, match=missing_path.name):
        model.load()
    llamacpp_runtime.Server.assert_not_called()


@pytest.mark.parametrize(
    "response, message",
    [
        ({"error": "inference error"}, "inference error"),
        ({"code": 400, "message": "invalid OCR request"}, "invalid OCR request"),
        ({}, "returned no OCR choices"),
    ],
)
def test_ocria_gguf_reports_backend_response_errors(
    llamacpp_runtime, gguf_checkpoint, response, message
):
    server = llamacpp_runtime.Server.return_value
    server.handle_chat_completions.return_value = response
    model = LlamaCppOCRiaModel(
        "ocria-gguf-test", str(gguf_checkpoint.model), device="cpu"
    )
    with Image.new("RGB", (10, 10)) as page, pytest.raises(RuntimeError, match=message):
        model.ocr(page)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["stop", "length"])
async def test_ocria_gguf_async_collects_text_only(reason):
    def generate(request, callback):
        assert request["stream"] and request["return_progress"]
        assert request["max_tokens"] == 32
        for text in (None, "```markdown\n", "text", "\n```"):
            assert not callback({"choices": [{"delta": {"content": text}}]})
        assert not callback({"choices": [{"delta": {}, "finish_reason": reason}]})

    model = LlamaCppOCRiaModel("ocria")
    model._model = SimpleNamespace(handle_chat_completions=generate)
    with Image.new("RGB", (10, 10)) as page:
        assert await model.async_ocr(page, max_tokens=32) == "text"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last, message",
    [
        ({"error": "inference error"}, "inference error"),
        ({"message": "invalid request"}, "invalid request"),
        ({"choices": [{"delta": None}]}, "Invalid OCR response"),
        (None, "incomplete OCR response"),
    ],
)
async def test_ocria_gguf_async_rejects_partial_output(last, message):
    def generate(request, callback):
        assert not callback({"choices": [{"delta": {"content": "partial"}}]})
        if last is not None:
            assert callback(last)

    model = LlamaCppOCRiaModel("ocria")
    metrics = Mock(
        side_effect=[
            f"llamacpp:requests_processing {busy}\nllamacpp:requests_deferred 0"
            for busy in (1, 0)
        ]
    )
    model._model = SimpleNamespace(
        handle_chat_completions=generate, handle_metrics=metrics
    )
    with Image.new("RGB", (10, 10)) as page, pytest.raises(RuntimeError, match=message):
        await model.async_ocr(page)
    assert metrics.call_count == 2
