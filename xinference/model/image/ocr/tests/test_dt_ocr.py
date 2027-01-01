# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# CI: linux

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from PIL import Image

from .....core.exceptions import InvalidModelRequestError
from .. import dt_ocr
from ..dt_ocr import DTOCRModel, VLLMDTOCRModel


@pytest.fixture
def adapter(monkeypatch):
    processor = Mock()
    processor.apply_chat_template.return_value = "chat"
    processor.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
    processor.batch_decode.return_value = ["  First line\n第二行 "]
    model = Mock(device=torch.device("cpu"))
    model.to.return_value = model.eval.return_value = model
    model.generate.return_value = torch.tensor([[1, 2, 3]])
    runtime = SimpleNamespace(
        AutoProcessor=Mock(),
        AutoModelForImageTextToText=Mock(),
        StoppingCriteriaList=list,
    )
    runtime.AutoProcessor.from_pretrained.return_value = processor
    runtime.AutoModelForImageTextToText.from_pretrained.return_value = model
    monkeypatch.setitem(sys.modules, "transformers", runtime)
    monkeypatch.setattr(dt_ocr, "complete", lambda path, files: True)
    instance = DTOCRModel("ocr", "local", device="cpu", batch_size=2)
    instance.load()
    instance._document = Mock()
    return instance


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["text", "formula", "table"])
async def test_region_inference(adapter, task):
    adapter.load()
    loader = sys.modules["transformers"].AutoModelForImageTextToText.from_pretrained
    loader.assert_called_once_with("local", dtype=torch.float32)
    processor = adapter._processor
    with Image.new("RGBA", (3000, 1200)) as image:
        data = await adapter.async_ocr(
            image, task=task, return_dict=True, table_format="otsl", max_new_tokens=42
        )
        assert image.size == (3000, 1200)
    assert data["raw"] == data["text"] == "First line\n第二行"
    adapter._document.prepare.assert_not_called()
    prepared = processor.call_args.kwargs["images"][0]
    assert prepared.mode == "RGB" and prepared.width == 2048
    args, kwargs = processor.apply_chat_template.call_args
    assert kwargs["enable_thinking"] is False and kwargs["add_generation_prompt"]
    assert args[0][0]["content"] == [
        {"type": "text", "text": dt_ocr._PROMPTS[task]},
        {"type": "image"},
    ]
    generation = adapter._model.generate.call_args.kwargs
    assert generation["max_new_tokens"] == 42 and not generation["do_sample"]
    assert processor.batch_decode.call_args.args[0].tolist() == [[3]]


@pytest.mark.asyncio
async def test_document_batches_and_closes_crops(adapter):
    crops = [(t, Image.new("RGB", (12, 12))) for t in ("text", "table", "formula")]
    page = {"layout_result": []}
    document = adapter._document
    document.prepare.return_value = page, crops
    document.finish.return_value = {"page_id": 1, "markdown": "page", "blocks": []}
    adapter._recognize = AsyncMock(side_effect=[["a", "b"], ["c"]])
    with Image.new("RGB", (120, 80)) as image:
        assert await adapter.async_ocr(image, layout_device="cpu") == "page"
    document.prepare.assert_called_once_with(image, "cpu")
    document.finish.assert_called_once_with(page, ["a", "b", "c"], "html")
    for _, crop in crops:
        with pytest.raises(ValueError):
            crop.getpixel((0, 0))
    adapter.stop()
    document.close.assert_called_once()
    assert adapter._model is None and adapter._processor is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "translate"},
        {"task": []},
        {"table_format": "csv"},
        {"return_dict": "false"},
        {"max_new_tokens": True},
        {"max_new_tokens": 0},
        {"max_tokens": 1.5},
        {"temperature": float("nan")},
        {"top_p": 2},
        {"repetition_penalty": 0},
    ],
)
@pytest.mark.asyncio
async def test_invalid_options_before_layout(adapter, kwargs):
    with Image.new("RGB", (10, 10)) as image, pytest.raises(InvalidModelRequestError):
        await adapter.async_ocr(image, **kwargs)
    adapter._document.prepare.assert_not_called()


@pytest.mark.asyncio
async def test_layout_disconnect_releases_crops_and_skips_waiters(adapter):
    started, release = threading.Event(), threading.Event()
    crop = Image.new("RGB", (12, 12))

    def prepare(*args):
        started.set()
        assert release.wait(5)
        return {}, [("text", crop)]

    adapter._document.prepare.side_effect = prepare
    with Image.new("RGB", (120, 80)) as image:
        active = asyncio.create_task(adapter.async_ocr(image))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            waiting = asyncio.create_task(adapter.async_ocr(image))
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            active.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await active
    adapter._document.prepare.assert_called_once()
    adapter._model.generate.assert_not_called()
    with pytest.raises(ValueError):
        crop.getpixel((0, 0))


@pytest.mark.asyncio
async def test_transformers_disconnect_waits_for_native_generation(adapter):
    started, stopped = threading.Event(), threading.Event()

    def generate(**kwargs):
        started.set()
        stop = kwargs["stopping_criteria"][0]
        while not stop() and not stopped.wait(0.01):
            pass
        stopped.set()
        return torch.tensor([[1, 2, 3]])

    adapter._model.generate.side_effect = generate
    with Image.new("RGB", (40, 20)) as image:
        job = asyncio.create_task(adapter.async_ocr(image, task="text"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(job, 5)
            assert stopped.is_set()
        finally:
            stopped.set()


@pytest.mark.asyncio
async def test_vllm_region_concurrency_order_and_cancellation(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=2)),
    )
    instance = VLLMDTOCRModel("ocr", "local")
    instance._processor = Mock()
    instance._processor.apply_chat_template.side_effect = lambda msg, **kw: msg[0][
        "content"
    ][0]["text"]
    waiting = asyncio.Event()
    release = asyncio.Event()
    ids, closed = [], []

    async def generate(prompt, params, rid):
        assert params.max_tokens == 123 and params.temperature == 0
        assert "image" in prompt["multi_modal_data"]
        ids.append(rid)
        try:
            if len(ids) == 2:
                waiting.set()
            await release.wait()
            yield SimpleNamespace(outputs=[SimpleNamespace(text=prompt["prompt"])])
        finally:
            closed.append(rid)

    instance._model = SimpleNamespace(
        generate=generate, model_config=SimpleNamespace(max_model_len=192)
    )
    instance._processor.image_processor.merge_size = 2
    instance._processor.image_processor.get_number_of_image_patches.return_value = 256
    instance._processor.tokenizer.encode.return_value = [1, 2, 3, 4, 5, 6]
    with Image.new("RGB", (20, 20)) as image:
        batch = [("formula", image), ("text", image)]
        opts = dt_ocr._generation({})
        job = asyncio.create_task(instance._recognize(batch, opts))
        await asyncio.wait_for(waiting.wait(), 3)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert len(set(ids)) == 2 and sorted(ids) == sorted(closed)
        release.set()
        assert await instance._recognize(batch, opts) == [
            dt_ocr._PROMPTS[t] for t, _ in batch
        ]

        instance._model.model_config.max_model_len = 69
        with pytest.raises(InvalidModelRequestError, match="max_model_len"):
            await instance._recognize(batch, opts)
