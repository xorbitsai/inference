# CI: linux
import asyncio

import pytest

from xinference.router.admission import AdmissionRejected, CapacityGate


@pytest.mark.asyncio
async def test_queue_full_rejected_and_release_wakes_waiter() -> None:
    gate = CapacityGate(
        "long",
        max_active=1,
        max_queue=1,
        queue_timeout_seconds=1,
        retry_after_seconds=10,
    )
    await gate.acquire()
    waiter = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    with pytest.raises(AdmissionRejected) as exc_info:
        await gate.acquire()
    assert exc_info.value.reason == "queue_full"
    await gate.release()
    await waiter
    snapshot = await gate.snapshot()
    assert snapshot.active == 1
    assert snapshot.waiting == 0
    await gate.release()


@pytest.mark.asyncio
async def test_cancelled_waiter_passes_wakeup_to_next_request() -> None:
    gate = CapacityGate(
        "long",
        max_active=1,
        max_queue=2,
        queue_timeout_seconds=5,
        retry_after_seconds=1,
    )
    await gate.acquire()
    first = asyncio.create_task(gate.acquire())
    second = asyncio.create_task(gate.acquire())
    try:
        await asyncio.sleep(0)
        assert (await gate.snapshot()).waiting == 2
        await gate.release()
        # Cancel after notification but before the waiter can resume.
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, timeout=1)
        snapshot = await gate.snapshot()
        assert snapshot.active == 1
        assert snapshot.waiting == 0
        await gate.release()
    finally:
        first.cancel()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)


@pytest.mark.asyncio
async def test_queue_timeout_does_not_leak_capacity() -> None:
    gate = CapacityGate(
        "short",
        max_active=1,
        max_queue=1,
        queue_timeout_seconds=0.01,
        retry_after_seconds=1,
    )
    await gate.acquire()
    with pytest.raises(AdmissionRejected) as exc_info:
        await gate.acquire()
    assert exc_info.value.reason == "queue_timeout"
    snapshot = await gate.snapshot()
    assert snapshot.active == 1
    assert snapshot.waiting == 0
    await gate.release()
