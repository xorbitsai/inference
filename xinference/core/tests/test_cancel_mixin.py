# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0
# CI: linux

import asyncio

import pytest

from ..utils import CancelMixin, RequestIdConflictError, _ExecutionHandleConflictError


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["", 1, [], {}, object()])
async def test_add_running_task_rejects_bad_handle(bad):
    mixin = CancelMixin()
    request_id = f"bad-{id(mixin)}"
    with pytest.raises(ValueError, match="invalid internal execution handle"):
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


def test_log_async_redacts_positional_execution_handle(caplog):
    import asyncio
    import logging

    from ..utils import log_async

    logger = logging.getLogger("test_cancel_mixin.log_async_positional_redaction")
    caplog.set_level(logging.DEBUG, logger=logger.name)

    execution_handle = "execution-handle-positional-secret-7b3e"
    business_value = "business-positional-visible-2c9f"
    return_value = "return-visible-6a4d"

    @log_async(logger=logger)
    async def decorated(execution_handle, business_value):
        return return_value

    result = asyncio.run(decorated(execution_handle, business_value))

    assert result == return_value
    assert business_value in caplog.text
    assert execution_handle not in caplog.text


async def _registered_task(mixin, request_id, registered, finish):
    registered.set_result(mixin._add_running_task(request_id))
    await finish.wait()


@pytest.mark.asyncio
async def test_stale_cleanup_does_not_remove_other_live_request():
    mixin = CancelMixin()
    task_a, finish_a, handle_h = await _start_registered(mixin, "request-a")
    task_b = finish_b = handle_b = None
    try:
        finish_a.set()
        await asyncio.wait_for(task_a, timeout=1.0)

        task_b, finish_b, handle_b = await _start_registered(mixin, "request-b")
        assert handle_b != handle_h

        mixin._cleanup_execution_handle("request-a", handle_h, task_a)

        assert not task_b.done()
        assert handle_b in mixin._execution_handles
        assert mixin._request_handles.get("request-b") == handle_b
    finally:
        finish_a.set()
        if not task_a.done():
            task_a.cancel()
        await asyncio.gather(task_a, return_exceptions=True)
        mixin._cleanup_execution_handle("request-a", handle_h, task_a)

        if task_b is not None:
            finish_b.set()
            try:
                await asyncio.wait_for(task_b, timeout=1.0)
            except asyncio.TimeoutError:
                task_b.cancel()
                await asyncio.gather(task_b, return_exceptions=True)
            mixin._cleanup_execution_handle("request-b", handle_b, task_b)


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
        assert not mixin._is_execution_handle_valid("request", "wrong")
        assert not task.done()
        assert mixin._is_execution_handle_valid("request", handle)
        mixin._cancel_running_task("request", block_duration=0)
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
        assert not mixin._is_execution_handle_valid("request-a", "unknown")
        assert not mixin._is_execution_handle_valid("request-b", handle_a)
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
        mixin._cleanup_execution_handle("request", first_handle, first)
        assert not mixin._is_execution_handle_valid("request", first_handle)
        assert not second.done()
        assert mixin._is_execution_handle_valid("request", second_handle)
        mixin._cancel_running_task("request", block_duration=0)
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
    with pytest.raises(
        _ExecutionHandleConflictError, match="internal execution handle collision"
    ) as exc_info:
        mixin._add_running_task("request-2", handle)
    assert "trusted-handle" not in str(exc_info.value)
    assert mixin._request_handles["request-1"] == handle
    assert mixin._execution_handles[handle][0] == "request-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("lease_kind", ["realtime", "kv_lease"])
async def test_handle_collision_on_isolated_stream_lease(lease_kind):
    from ..model import _RealtimeFileStream
    from ..model_generation import _KVRequest

    handle = "trusted-handle"
    mixin = CancelMixin()

    if lease_kind == "realtime":
        lease = _RealtimeFileStream(None, "first", handle)
        mixin._realtime_file_streams = [lease]
        with pytest.raises(
            _ExecutionHandleConflictError,
            match="internal execution handle collision",
        ):
            mixin._add_running_task("other", handle)
        lease.done.set_result(None)
    else:
        request = _KVRequest("first", None, None, lease="uid", execution_handle=handle)
        mixin._kv_stream_leases = {"uid": request}
        with pytest.raises(
            _ExecutionHandleConflictError,
            match="internal execution handle collision",
        ):
            mixin._add_running_task("other", handle)
        request.cancelled = True
        with pytest.raises(
            _ExecutionHandleConflictError,
            match="internal execution handle collision",
        ):
            mixin._add_running_task("other", handle)
        del mixin._kv_stream_leases["uid"]

    assert mixin._add_running_task("other", handle) == handle


@pytest.mark.asyncio
async def test_add_running_task_ownership_race_after_done_before_cleanup():
    mixin = CancelMixin()
    H = "fixed-execution-handle-f6"
    wake_b = asyncio.Event()
    finish_b = asyncio.Event()
    b_started = asyncio.Event()
    b_registered = asyncio.Event()
    a_task = None
    timing_ok = False

    async def run_b():
        nonlocal timing_ok
        b_started.set()
        await wake_b.wait()
        timing_ok = (
            a_task is not None
            and a_task.done()
            and mixin._request_handles.get("request-a") == H
            and mixin._execution_handles.get(H, (None,))[0] == "request-a"
        )
        mixin._add_running_task("request-b", execution_handle=H)
        b_registered.set()
        await finish_b.wait()

    async def run_a():
        mixin._add_running_task("request-a", execution_handle=H)
        wake_b.set()

    b_task = asyncio.create_task(run_b())
    try:
        await asyncio.wait_for(b_started.wait(), timeout=5)
        a_task = asyncio.create_task(run_a())
        await asyncio.wait_for(b_registered.wait(), timeout=5)
        await asyncio.wait_for(a_task, timeout=5)

        assert timing_ok, "B did not register after A completed but before A cleanup"
        assert "request-a" not in mixin._request_handles
        assert mixin._request_handles["request-b"] == H
        assert mixin._execution_handles[H][0] == "request-b"
        assert mixin._is_execution_handle_valid("request-b", H) is True
        assert mixin._is_execution_handle_valid("request-a", H) is False
    finally:
        wake_b.set()
        finish_b.set()
        tasks = (b_task,) if a_task is None else (a_task, b_task)
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=5,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("same_request_id", [False, True])
async def test_add_running_task_same_handle_reuse_by_request_id(same_request_id):
    mixin = CancelMixin()
    handle = "fixed-execution-handle-f6"
    wake_b = asyncio.Event()
    finish_b = asyncio.Event()
    b_started = asyncio.Event()
    b_registered = asyncio.Event()
    timing_ok = False

    async def run_a():
        mixin._add_running_task("request-a", execution_handle=handle)
        wake_b.set()

    async def run_b():
        nonlocal timing_ok
        await wake_b.wait()
        assert a_task.done()
        assert mixin._execution_handles[handle][0] == "request-a"
        timing_ok = True
        b_started.set()
        request_id = "request-a" if same_request_id else "request-b"
        mixin._add_running_task(request_id, execution_handle=handle)
        b_registered.set()
        await finish_b.wait()

    a_task = asyncio.create_task(run_a())
    b_task = asyncio.create_task(run_b())
    try:
        await asyncio.wait_for(b_started.wait(), timeout=5)
        await asyncio.wait_for(b_registered.wait(), timeout=5)
        assert timing_ok
        if same_request_id:
            assert mixin._execution_handles[handle][0] == "request-a"
            assert mixin._is_execution_handle_valid("request-a", handle) is True
            assert not b_task.done()
        else:
            assert mixin._execution_handles[handle][0] == "request-b"
            assert mixin._is_execution_handle_valid("request-b", handle) is True
            assert mixin._is_execution_handle_valid("request-a", handle) is False
    finally:
        finish_b.set()
        wake_b.set()
        await asyncio.gather(a_task, b_task, return_exceptions=True)
