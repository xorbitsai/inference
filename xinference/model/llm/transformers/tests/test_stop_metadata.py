# CI: linux
from types import SimpleNamespace

import pytest

from xinference.model.llm.transformers.core import PytorchModel
from xinference.model.llm.transformers.ling3 import Ling3PytorchChatModel
from xinference.model.llm.transformers.utils import _find_stop_sequence


def test_find_stop_sequence_returns_earliest_match():
    assert _find_stop_sequence("answer<END>tail", ["tail", "<END>"]) == "<END>"


def test_find_stop_sequence_returns_none_without_match():
    assert _find_stop_sequence("answer", ["<END>"]) is None


@pytest.mark.parametrize(
    "stop,expected",
    [
        ([""], None),
        (["", "<END>"], "<END>"),
    ],
)
def test_find_stop_sequence_ignores_empty_strings(stop, expected):
    assert _find_stop_sequence("answer<END>tail", stop) == expected


@pytest.mark.parametrize(
    "stop,expected",
    [
        ("", []),
        ([""], []),
        (["", "<END>"], ["<END>"]),
        ("<END>", "<END>"),
    ],
)
def test_pytorch_sanitize_generate_config_filters_empty_stop(stop, expected):
    model = SimpleNamespace(model_uid="stop-test")
    config = PytorchModel._sanitize_generate_config(model, {"stop": stop})
    assert config["stop"] == expected


@pytest.mark.parametrize(
    "stop,expected",
    [
        ("", None),
        ([""], None),
        (["", "<END>"], ["<END>"]),
        ("<END>", ["<END>"]),
    ],
)
def test_ling3_build_generate_kwargs_filters_empty_stop(stop, expected):
    model = object.__new__(Ling3PytorchChatModel)
    model.model_family = SimpleNamespace(stop_token_ids=[1])
    model._tokenizer = SimpleNamespace(pad_token_id=0)
    kwargs = model.build_generate_kwargs({"stop": stop})
    assert kwargs.get("stop_strings") == expected
