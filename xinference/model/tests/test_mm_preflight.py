# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
from types import SimpleNamespace as NS

import pytest

from ... import inference_diagnostics as diagnostics
from ..llm.vllm import mm_preflight as preflight
from ..llm.vllm.prefill import PrefillPolicy


def _messages(url="data:image/png;base64,AA==", text="hello"):
    image = dict(type="image_url", image_url={"url": url})
    return [dict(role="user", content=[image, dict(type="text", text=text)])]


def _config(**kwargs):
    return dict(
        dict(
            cache_salt="tenant",
            stream=True,
            stream_options=dict(include_usage=True),
            max_tokens=8,
            temperature=0.0,
        ),
        **kwargs,
    )


class _Model:
    _scheduler_generation = 1

    def __init__(self):
        self.calls = 0
        self.go = asyncio.Event()
        self.go.set()
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()
        self.error = None

    async def async_count_tokens(self, messages, config):
        self.calls += 1
        capture = diagnostics.mm_preflight.get()
        self.started.set()
        try:
            await self.go.wait()
            if self.error:
                capture["partial"] = True
                error, self.error = self.error, None
                raise error
            capture.update(
                ids=(1, 2),
                images=((0, 1, "a"),),
                base=b"x",
                _raw_ids=(object(), (), (1,)),
            )
            return 2
        finally:
            self.stopped.set()


async def _request(model, messages=None, config=None):
    capture = {}
    token = diagnostics.mm_preflight.set(capture)
    try:
        assert (
            await preflight.count(
                model, messages or _messages(), config or _config(), capture
            )
            == 2
        )
        assert diagnostics.mm_preflight.get() is capture
        return capture
    finally:
        diagnostics.mm_preflight.reset(token)


@pytest.mark.asyncio
async def test_preflight_shares_only_active_work():
    model = _Model()
    first, *others = await asyncio.gather(*(_request(model) for _ in range(32)))
    assert model.calls == 1 and not model._mm_preflight_running
    assert first["mm_joined"] == 0
    first["created"] = 123
    for item in others:
        assert item["mm_joined"] == 1 and "created" not in item
        assert item["_raw_ids"] is first["_raw_ids"]
    assert (await _request(model))["mm_joined"] == 0
    assert model.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [0, 1])
async def test_cancellation_is_local_until_the_last_caller(cancel):
    model = _Model()
    model.go.clear()
    tasks = [asyncio.create_task(_request(model)) for _ in range(2)]
    await asyncio.wait_for(model.started.wait(), 1)
    tasks[cancel].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[cancel]
    assert not model.stopped.is_set()
    model.go.set()
    assert (await tasks[1 - cancel])["mm_joined"] == 1 - cancel
    assert model.calls == 1 and not model._mm_preflight_running

    model = _Model()
    model.go.clear()
    task = asyncio.create_task(_request(model))
    await asyncio.wait_for(model.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(model.stopped.wait(), 1)
    assert not model._mm_preflight_running


@pytest.mark.asyncio
async def test_error_retries_followers_in_their_own_context():
    model = _Model()
    model.error = ValueError("invalid input")
    error, follower = await asyncio.gather(
        _request(model), _request(model), return_exceptions=True
    )
    assert isinstance(error, ValueError)
    assert "images" in follower and "partial" not in follower
    assert model.calls == 2 and not model._mm_preflight_running
    model.error = ValueError("no retry for native fallback")
    with pytest.raises(ValueError):
        await _request(model, config=_config(cache_salt=""))
    assert model.calls == 3


@pytest.mark.asyncio
async def test_exact_input_and_generation():
    model = _Model()
    reverse = _messages()
    reverse[0] = dict(reversed(list(reverse[0].items())))
    captures = await asyncio.gather(
        _request(model),
        _request(model, messages=reverse),
        _request(model, messages=_messages(text="other")),
        _request(model, messages=_messages(url="data:image/png;base64,AQ==")),
        _request(model, config=_config(cache_salt="other")),
        _request(model, config=_config(max_tokens=9)),
        _request(model, config=dict(reversed(list(_config().items())))),
    )
    assert model.calls == len(captures)
    assert all(item["mm_joined"] == 0 for item in captures)

    model = _Model()
    model.go.clear()
    old = asyncio.create_task(_request(model))
    await asyncio.wait_for(model.started.wait(), 1)
    model._scheduler_generation += 1
    current = asyncio.create_task(_request(model))
    await asyncio.sleep(0)
    assert len(model._mm_preflight_running) == 2
    model.go.set()
    previous, latest = await asyncio.gather(old, current)
    assert "mm_joined" not in previous and latest["mm_joined"] == 0
    assert model.calls == 3 and not model._mm_preflight_running


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [0, 1])
async def test_caller_mutation_before_shared_count_starts(changed):
    class RecordingModel(_Model):
        async def async_count_tokens(self, messages, config):
            image, text = messages[0]["content"]
            diagnostics.mm_preflight.get()["seen"] = (
                config["cache_salt"],
                image["image_url"]["url"],
                text["text"],
            )
            return await super().async_count_tokens(messages, config)

    model = RecordingModel()
    args = [(_messages(), _config()) for _ in range(2)]
    tasks = [asyncio.create_task(_request(model, *pair)) for pair in args]

    def modify():
        messages, config = args[changed]
        config["cache_salt"] = "other"
        image, text = messages[0]["content"]
        image["image_url"]["url"] = "data:image/png;base64,AQ=="
        text["text"] = "changed"

    # Both keys are computed before this callback, the leader's count after.
    asyncio.get_running_loop().call_soon(modify)
    rows = await asyncio.gather(*tasks)
    assert model.calls == 2 and not model._mm_preflight_running
    assert "mm_joined" not in rows[changed]
    assert rows[changed]["seen"] == ("other", "data:image/png;base64,AQ==", "changed")
    assert rows[1 - changed]["mm_joined"] == 1 - changed
    assert rows[1 - changed]["seen"] == (
        "tenant",
        "data:image/png;base64,AA==",
        "hello",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["order", "nested_order", "number", "bool", "signed_zero", "nested_type", "error"],
)
async def test_changed_input_retries_without_old_result_or_error(change):
    model = _Model()
    model.go.clear()
    messages, config = _messages(), _config(priority=1)
    task = asyncio.create_task(_request(model, messages, config))
    await asyncio.wait_for(model.started.wait(), 1)
    if change == "order":
        config["cache_salt"] = config.pop("cache_salt")
    elif change == "nested_order":
        text = messages[0]["content"][1]
        text["type"] = text.pop("type")
    elif change == "number":
        config["priority"] = 1.0
    elif change == "bool":
        config["priority"] = True
    elif change == "signed_zero":
        config["temperature"] = -0.0
    elif change == "nested_type":
        config["stream_options"]["include_usage"] = 1
    else:
        config["cache_salt"] = "other"
        model.error = ValueError("old validation failure")
    model.go.set()
    capture = await task
    assert "mm_joined" not in capture and "partial" not in capture
    assert model.calls == 2 and not model._mm_preflight_running


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        dict(max_tokens=8),
        _config(cache_salt=""),
        _config(cache_salt="  "),
        _config(cache_salt="bad\nsalt"),
        _config(lora_name="x"),
        _config(tools=[]),
        _config(chat_template_kwargs={}),
        _config(chat_template="custom"),
        _config(mm_processor_kwargs={}),
        _config(temperature=float("nan")),
        _config(stream_options={"custom": True}),
        _config(unknown=None),
    ],
)
async def test_unsupported_config_is_native(config):
    model = _Model()
    await asyncio.gather(*(_request(model, config=config) for _ in range(2)))
    assert model.calls == 2 and not hasattr(model, "_mm_preflight_running")


@pytest.mark.asyncio
async def test_ambiguous_input_and_limits(monkeypatch):
    class CustomString(str):
        pass

    role = _messages()
    role[0]["role"] = CustomString("user")
    kind = _messages()
    kind[0]["content"][0]["type"] = CustomString("image_url")
    key = _messages()
    key[0]["content"][1] = {CustomString("type"): "text", "text": "hello"}
    two = _messages()
    two[0]["content"].append(two[0]["content"][0])
    extra = _messages()
    extra[0]["content"][0]["image_url"]["detail"] = "auto"
    for messages in (
        role,
        kind,
        key,
        two,
        extra,
        _messages(url="https://example.org/a.png"),
        _messages(url="file:///a"),
        _messages(url="data:image/png;base64,http://bad"),
        _messages(text="x" * preflight._MAX_CHARS),
    ):
        model = _Model()
        await asyncio.gather(*(_request(model, messages=messages) for _ in range(2)))
        assert model.calls == 2 and not hasattr(model, "_mm_preflight_running")

    monkeypatch.setattr(preflight, "_MAX_FLIGHTS", 1)
    monkeypatch.setattr(preflight, "_MAX_CALLERS", 2)
    model = _Model()
    captures = await asyncio.gather(
        _request(model),
        _request(model),
        _request(model),
        _request(model, messages=_messages(text="new")),
    )
    assert [c.get("mm_joined") for c in captures] == [0, 1, None, None]
    assert model.calls == 3 and not model._mm_preflight_running


@pytest.mark.asyncio
async def test_unbound_capture_uses_native_context():
    model = _Model()
    caller, other = {}, {}
    token = diagnostics.mm_preflight.set(caller)
    try:
        assert await preflight.count(model, _messages(), _config(), other) == 2
        assert (
            "ids" in caller
            and not other
            and not hasattr(model, "_mm_preflight_running")
        )
    finally:
        diagnostics.mm_preflight.reset(token)


@pytest.mark.asyncio
async def test_share_preflight_switch(monkeypatch):
    from ..llm.vllm.core import VLLMModel

    assert PrefillPolicy().mm_share_preflight is None
    for invalid in (0, 2, True, 1.0):
        with pytest.raises(ValueError):
            PrefillPolicy.parse({"mm_share_preflight": invalid})

    async def run():
        token = diagnostics.mm_preflight.set({})
        try:
            result = await VLLMModel.async_preflight_multimodal_request(
                model, _messages(), _config()
            )
            assert result["input_tokens"] == 2
            return result["_mm_shadow_handle"]
        finally:
            diagnostics.mm_preflight.reset(token)

    for enabled, admission, arch, template in (
        (False, True, True, ""),
        (True, False, True, ""),
        (True, True, False, ""),
        (True, True, True, "custom"),
        (True, True, True, ""),
    ):
        monkeypatch.setattr(diagnostics, "MM_ADMISSION", admission)
        model = _Model()
        model._context_length = 8192
        model._enforce_multimodal_limits = VLLMModel._enforce_multimodal_limits
        model.model_family = NS(
            has_architecture=lambda name: arch, chat_template=template
        )
        model._prefill = NS(
            policy=PrefillPolicy.parse({"mm_share_preflight": 1} if enabled else {})
        )
        handles = await asyncio.gather(run(), run())
        assert len(set(handles)) == 2
        assert model.calls == (
            1 if enabled and admission and arch and not template else 2
        )
