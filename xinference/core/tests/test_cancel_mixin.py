# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0
# CI: linux

import asyncio

import pytest

from ..utils import CancelMixin, RequestIdConflictError


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["", 1, [], {}, object()])
async def test_add_running_task_rejects_bad_handle(bad):
    mixin = CancelMixin()
    request_id = f"bad-{id(mixin)}"
    with pytest.raises(RequestIdConflictError):
        mixin._add_running_task(request_id, bad)


def test_log_async_redacts_execution_handles(caplog):
    import logging

    from ..utils import log_async

    logger = logging.getLogger("test_cancel_mixin.log_async_redaction")
    caplog.set_level(logging.DEBUG, logger=logger.name)

    handle1 = "execution-handle-secret-9f1c"
    handle2 = "inference-execution-handle-secret-2b7e"
    business_value = "business-kwarg-visible-4d2a"
    received = {}

    @log_async(logger=logger)
    async def decorated(**kwargs):
        received.update(kwargs)
        return "ok"

    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(
            decorated(
                execution_handle=handle1,
                inference_execution_handle=handle2,
                business_kwarg=business_value,
            )
        )
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    assert result == "ok"
    assert received == {
        "execution_handle": handle1,
        "inference_execution_handle": handle2,
        "business_kwarg": business_value,
    }
    assert handle1 not in caplog.text
    assert handle2 not in caplog.text
    assert business_value in caplog.text


async def _registered_task(mixin, request_id, registered, finish):
    registered.set_result(mixin._add_running_task(request_id))
    await finish.wait()


async def _start_registered(mixin, request_id):
    registered = asyncio.get_running_loop().create_future()
    finish = asyncio.Event()
    task = asyncio.create_task(_registered_task(mixin, request_id, registered, finish))
    handle = await asyncio.wait_for(registered, 3)
    return task, finish, handle


@pytest.mark.asyncio
async def test_add_running_task_returns_live_execution_handle():
    mixin = CancelMixin()
    task, finish, handle = await _start_registered(mixin, "request")
    try:
        assert isinstance(handle, str)
        assert handle
        assert mixin._request_handles["request"] == handle
        assert mixin._execution_handles[handle][0] == "request"
        assert mixin._is_execution_handle_valid("request", handle)
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_conditional_cancel_requires_matching_live_handle():
    mixin = CancelMixin()
    task, _finish, handle = await _start_registered(mixin, "request")
    try:
        assert (
            mixin._cancel_running_task(
                "request", block_duration=0, execution_handle="wrong"
            )
            is False
        )
        assert not task.done()
        assert (
            mixin._cancel_running_task(
                "request", block_duration=0, execution_handle=handle
            )
            is True
        )
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_invalid_handle_does_not_cancel_another_task():
    mixin = CancelMixin()
    task_a, finish_a, handle_a = await _start_registered(mixin, "request-a")
    task_b, finish_b, handle_b = await _start_registered(mixin, "request-b")
    try:
        assert (
            mixin._cancel_running_task(
                "request-a", block_duration=0, execution_handle="unknown"
            )
            is False
        )
        assert (
            mixin._cancel_running_task(
                "request-b", block_duration=0, execution_handle=handle_a
            )
            is False
        )
        assert not task_a.done()
        assert not task_b.done()
        assert mixin._is_execution_handle_valid("request-a", handle_a)
        assert mixin._is_execution_handle_valid("request-b", handle_b)
    finally:
        finish_a.set()
        finish_b.set()
        await asyncio.gather(task_a, task_b, return_exceptions=True)


@pytest.mark.asyncio
async def test_same_request_id_reuse_invalidates_old_handle():
    mixin = CancelMixin()
    first, finish_first, first_handle = await _start_registered(mixin, "request")
    finish_first.set()
    await first
    second, _finish_second, second_handle = await _start_registered(mixin, "request")
    try:
        assert second_handle != first_handle
        assert not mixin._is_execution_handle_valid("request", first_handle)
        assert (
            mixin._cancel_running_task(
                "request", block_duration=0, execution_handle=first_handle
            )
            is False
        )
        assert not second.done()
        assert (
            mixin._cancel_running_task(
                "request", block_duration=0, execution_handle=second_handle
            )
            is True
        )
        with pytest.raises(asyncio.CancelledError):
            await second
    finally:
        if not second.done():
            second.cancel()
            await asyncio.gather(second, return_exceptions=True)


@pytest.mark.asyncio
async def test_unconditional_cancel_remains_unchanged():
    mixin = CancelMixin()
    task, _finish, handle = await _start_registered(mixin, "request")
    try:
        assert mixin._cancel_running_task("request", block_duration=0) is None
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not mixin._is_execution_handle_valid("request", handle)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_duplicate_live_request_id_still_conflicts():
    mixin = CancelMixin()
    task, finish, handle = await _start_registered(mixin, "request")
    try:
        with pytest.raises(
            RequestIdConflictError, match="Duplicate request id: request"
        ):
            mixin._add_running_task("request")
        assert not task.done()
        assert mixin._is_execution_handle_valid("request", handle)
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_add_running_task_rejects_live_execution_handle_collision():
    mixin = CancelMixin()
    handle = "trusted-handle"

    assert mixin._add_running_task("request-1", handle) == handle
    with pytest.raises(RequestIdConflictError, match="already bound") as exc_info:
        mixin._add_running_task("request-2", handle)
    assert "trusted-handle" not in str(exc_info.value)
    assert mixin._request_handles["request-1"] == handle
    assert mixin._execution_handles[handle][0] == "request-1"
