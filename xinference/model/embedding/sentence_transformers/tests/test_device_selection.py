# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# CI: linux

from __future__ import annotations

import warnings
from unittest.mock import Mock

import pytest
import torch

from ...embed_family import BUILTIN_EMBEDDING_MODELS
from ..adapters import qwen
from ..core import (
    SentenceTransformerEmbeddingModel,
    _resolve_sentence_transformer_device,
)


class _PublicDeviceModel:
    def __init__(self, device):
        self.device = device

    @property
    def _target_device(self):
        raise AssertionError("Deprecated _target_device must not be accessed")


class _ExplicitDeviceModel:
    @property
    def device(self):
        raise AssertionError("Model device must not be read when device is explicit")

    @property
    def _target_device(self):
        raise AssertionError("Deprecated _target_device must not be accessed")


def test_resolve_sentence_transformer_device_uses_public_property() -> None:
    model = _PublicDeviceModel(torch.device("cpu"))

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        device = _resolve_sentence_transformer_device(model, None)

    assert device == torch.device("cpu")
    assert not any("_target_device" in str(item.message) for item in records)


def test_resolve_sentence_transformer_device_preserves_explicit_device() -> None:
    model = _ExplicitDeviceModel()

    assert _resolve_sentence_transformer_device(model, "cuda:1") == "cuda:1"


def test_resolve_sentence_transformer_device_preserves_supported_values() -> None:
    for device in ("cpu", "cuda", "cuda:1", "mps"):
        model = _PublicDeviceModel(device)
        assert _resolve_sentence_transformer_device(model, None) == device


@pytest.mark.parametrize("device, device_map", [("cpu", "cpu"), (None, "auto")])
@pytest.mark.parametrize("model_name", ["Qwen3-Embedding-0.6B", "gte-Qwen2"])
def test_qwen_models_load_on_requested_device(
    monkeypatch, model_name, device, device_map
) -> None:
    load_model = Mock()
    monkeypatch.setattr(qwen, "is_flash_attn_available", lambda: True)
    monkeypatch.setattr(qwen, "_device_mapped_transformer", lambda _: load_model)
    family = BUILTIN_EMBEDDING_MODELS[model_name][0]
    engine = SentenceTransformerEmbeddingModel("mock", "/unused", family, device=device)
    engine._adapter.load_model(Mock(), None, None)

    options = load_model.call_args.kwargs["model_kwargs"]
    assert options["device_map"] == device_map
    if model_name == "Qwen3-Embedding-0.6B":
        assert ("attn_implementation" in options) == (device != "cpu")
