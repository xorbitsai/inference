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

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ....core.exceptions import InvalidModelRequestError
from ..core import EmbeddingModelFamilyV2
from ..transformers import ovis_omni


@pytest.fixture
def model():
    family = EmbeddingModelFamilyV2(
        version=2,
        model_name="Ovis-Omni-Embedding-3B",
        dimensions=2048,
        max_tokens=32768,
        language=["multilingual"],
        model_specs=[
            {
                "model_format": "pytorch",
                "model_hub": "huggingface",
                "model_id": "ATH-MaaS/Ovis-Omni-Embedding-3B",
                "model_revision": "main",
                "quantization": "none",
            }
        ],
    )
    return ovis_omni.OvisOmniEmbeddingModel(
        "ovis-omni", "/unused", family, batch_size=2
    )


class FakeInputs(dict):
    @property
    def attention_mask(self):
        return self["attention_mask"]

    def to(self, **kwargs):
        return self


def test_pools_last_non_padding_and_keeps_batch_order(model, monkeypatch):
    samples = [
        "text",
        {"image": "image"},
        {"text": "mixed", "image": "image"},
        {"video": "video"},
        {"audio": "audio"},
    ]
    modalities = []

    def process(batch):
        modalities.extend(
            [part["type"] for part in sample[0]["content"]] for sample in batch
        )
        # Cover both padding sides and a final partial batch.
        return FakeInputs(
            attention_mask=torch.tensor([[1, 1, 0], [0, 1, 1]][: len(batch)])
        )

    calls = 0

    def forward(*, attention_mask, use_cache):
        nonlocal calls
        assert use_cache is False
        hidden = torch.zeros(len(attention_mask), 3, 2048, dtype=torch.bfloat16)
        for row in range(len(attention_mask)):
            hidden[row, :, calls] = 1
            hidden[row, 0, calls + 8] = 5
            hidden[row, 2, calls + (8 if row == 0 else 1)] = 3
            hidden[row, 1, calls + (8 if row == 1 else 1)] = 3
            calls += 1
        return SimpleNamespace(logits=hidden)

    monkeypatch.setattr(model, "_process_inputs", process)
    model._model = Mock(side_effect=forward, device="cpu", dtype=torch.bfloat16)

    result = model._create_embedding(samples, model_uid="ovis")
    assert modalities == [
        ["text"],
        ["image"],
        ["text", "image"],
        ["video"],
        ["audio"],
    ]
    assert result["usage"] == {"prompt_tokens": 10, "total_tokens": 10}
    assert [item["index"] for item in result["data"]] == list(range(len(samples)))
    for index, item in enumerate(result["data"]):
        vector = torch.tensor(item["embedding"])
        assert len(vector) == 2048
        assert torch.isfinite(vector).all()
        assert torch.linalg.vector_norm(vector).item() == pytest.approx(1.0)
        assert vector.tolist()[index + 1] == pytest.approx(3 / 10**0.5)
        assert vector.tolist()[index + 8] == 0


def test_native_processor_receives_media_and_video_timing(model, monkeypatch):
    process_mm_info = Mock(
        return_value=(["audio"], ["image"], ["one", "two"], {"fps": [1.0, 4.0]})
    )
    vision = SimpleNamespace()
    monkeypatch.setitem(
        sys.modules, "qwen_omni_utils", SimpleNamespace(process_mm_info=process_mm_info)
    )
    monkeypatch.setitem(
        sys.modules, "qwen_omni_utils.v2_5", SimpleNamespace(vision_process=vision)
    )
    monkeypatch.setattr(ovis_omni, "ensure_qwen_video_reader", Mock())
    model._processor = Mock(return_value={})
    model._processor.apply_chat_template.return_value = ["chat"]
    model._processor.video_processor.temporal_patch_size = 2

    conversation = ovis_omni.normalize_embedding_inputs(
        {
            "text": "text",
            "input_audio": {"data": "YWJj", "format": "wav"},
            "image": "data:image/png;base64,YWJj",
            "video": ["data:video/mp4;base64,YWJj", "data:video/mp4;base64,ZGVm"],
        },
        model_name=model._model_name,
        allow_audio=True,
    )
    inputs = model._process_inputs(conversation)
    assert inputs["video_second_per_grid"].tolist() == [2.0, 0.5]
    model._processor.apply_chat_template.assert_called_once_with(
        conversation, tokenize=False, add_generation_prompt=False
    )
    process_mm_info.assert_called_once_with(
        conversation, use_audio_in_video=False, return_video_kwargs=True
    )
    model._processor.assert_called_once_with(
        text=["chat"],
        audio=["audio"],
        images=["image"],
        videos=["one", "two"],
        padding=True,
        return_tensors="pt",
    )


def test_rejects_non_native_dimensions_before_inference(model):
    with pytest.raises(InvalidModelRequestError, match="2048 dimensions"):
        model._create_embedding("text", dimensions=1024)


def test_rejects_input_longer_than_model_context(model, monkeypatch):
    model.model_family.max_tokens = 2
    monkeypatch.setattr(
        model,
        "_process_inputs",
        lambda samples: FakeInputs(attention_mask=torch.tensor([[1, 1, 1]])),
    )
    with pytest.raises(InvalidModelRequestError, match="Input has 3 tokens"):
        model._create_embedding("text")
