# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bound CPU work before submitting a TRT-LLM request."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any, Callable, TypeVar

_T = TypeVar("_T")
# No tokenization pass just to choose where to tokenize.
OFFLOAD_CHARS = 4096
OFFLOAD_MESSAGES = 64
_WORKERS = 2


class PromptExecutor:
    """Keep long inputs out of the actor loop and its default executor."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(
            max_workers=_WORKERS, thread_name_prefix="trt-prompt"
        )
        self._slots = asyncio.Semaphore(_WORKERS)
        self.pending: dict[str, asyncio.Task] = {}
        self._closed = False

    async def run(self, request_id: str, fn: Callable[..., _T], *args: Any) -> _T:
        if request_id in self.pending:
            raise ValueError("A TRT-LLM request with this ID is already active")
        task = asyncio.current_task()
        assert task is not None
        self.pending[request_id] = task
        try:
            await self._slots.acquire()
            try:
                if self._closed:
                    raise asyncio.CancelledError
                future = asyncio.get_running_loop().run_in_executor(
                    self._pool, copy_context().run, fn, *args
                )
            except BaseException:
                self._slots.release()
                raise
            # Cancelling an await cannot stop a running tokenizer. Keep its slot
            # until the thread returns, even if the client has disconnected.
            future.add_done_callback(self._completed)
            result = await asyncio.shield(future)
            if self._closed:
                raise asyncio.CancelledError
            return result
        finally:
            self.pending.pop(request_id, None)

    def _completed(self, future: asyncio.Future) -> None:
        self._slots.release()
        if not future.cancelled():
            future.exception()  # Consume late failures after cancellation.

    def abort(self, request_id: str) -> bool:
        task = self.pending.get(request_id)
        return task.cancel() if task is not None else False

    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
