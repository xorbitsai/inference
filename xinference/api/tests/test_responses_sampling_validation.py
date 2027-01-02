# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Invalid sampling parameters on /v1/responses are rejected with 400."""

import pytest

from ..protocols.openai_responses import ResponsesProtocolError, parse_responses_request


@pytest.mark.parametrize(
    "fields, param",
    [
        ({"max_output_tokens": 0}, "max_output_tokens"),
        ({"max_output_tokens": -1}, "max_output_tokens"),
        ({"max_output_tokens": "x"}, "max_output_tokens"),
        ({"max_output_tokens": []}, "max_output_tokens"),
        ({"temperature": "x"}, "temperature"),
        ({"temperature": -5}, "temperature"),
        ({"top_p": "x"}, "top_p"),
        ({"top_p": 5}, "top_p"),
    ],
)
def test_invalid_sampling_params_are_rejected(fields, param):
    with pytest.raises(ResponsesProtocolError) as exc:
        parse_responses_request({"model": "m", "input": "hi", **fields})

    assert exc.value.status_code == 400
    assert exc.value.param == param


@pytest.mark.parametrize("encode", [str, lambda value: value])
def test_valid_sampling_params_are_kept(encode):
    req = parse_responses_request(
        {
            "model": "m",
            "input": "hi",
            "max_output_tokens": encode(5),
            "temperature": encode(0.5),
            "top_p": encode(0.9),
        }
    )

    assert req.chat_body["max_tokens"] == 5
    assert req.chat_body["temperature"] == 0.5
    assert req.chat_body["top_p"] == 0.9


def test_null_sampling_params_are_unset():
    req = parse_responses_request(
        {
            "model": "m",
            "input": "hi",
            "max_output_tokens": None,
            "temperature": None,
            "top_p": None,
        }
    )

    assert "max_tokens" not in req.chat_body
