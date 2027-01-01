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

import asyncio
import logging
import time
from collections import deque
from typing import Dict, List, Optional, Set, Union

from ...core.replica_load import BacklogTimer, EngineLoad
from .core import (
    XINFERENCE_NON_STREAMING_ABORT_FLAG,
    XINFERENCE_STREAMING_ABORT_FLAG,
    XINFERENCE_STREAMING_DONE_FLAG,
    XINFERENCE_STREAMING_ERROR_FLAG,
    AbortRequestMessage,
)
from .request import InferenceRequest

logger = logging.getLogger(__name__)


class BatchScheduler:
    def __init__(self, model):
        self._waiting_queue: deque[InferenceRequest] = deque()  # type: ignore
        self._running_queue: deque[InferenceRequest] = deque()  # type: ignore
        self._model = model
        self._id_to_req = {}
        self._abort_req_ids: Set[str] = set()  # type: ignore
        self._running = False
        self._task = None
        self._in_flight = 0
        self._backlog = BacklogTimer()

    async def start(self):
        """Start the scheduler background task"""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        """Stop the scheduler background task"""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def get_max_num_seqs(self):
        assert self._model is not None
        return self._model.get_max_num_seqs()

    def _check_request_aborted(self, req: InferenceRequest):
        if req.request_id and req.request_id in self._abort_req_ids:
            req.aborted = True
            req.stopped = True

    def _handle_request(self) -> Optional[List[InferenceRequest]]:
        if self._model is None:
            return None
        max_num_seqs = self.get_max_num_seqs()
        # currently, FCFS strategy
        running_list: List[InferenceRequest] = []
        while len(self._running_queue) > 0:
            if len(running_list) == max_num_seqs:
                break
            req = self._running_queue.popleft()
            self._check_request_aborted(req)
            running_list.append(req)

        waiting_list: List[InferenceRequest] = []
        waiting_batch_key = None
        get_prefill_batch_key = getattr(
            self._model, "get_batching_prefill_compatibility_key", None
        )
        if len(running_list) < max_num_seqs:
            while len(self._waiting_queue) > 0:
                req = self._waiting_queue.popleft()
                self._check_request_aborted(req)
                req_batch_key = (
                    get_prefill_batch_key(req) if get_prefill_batch_key else None
                )
                if waiting_list and req_batch_key != waiting_batch_key:
                    # A processor applies chat-template kwargs to the entire batch.
                    # Keep requests with different template inputs for the next step
                    # instead of leaking tools or reasoning settings across requests.
                    self._waiting_queue.appendleft(req)
                    break
                if not waiting_list:
                    waiting_batch_key = req_batch_key
                waiting_list.append(req)
                if len(running_list) + len(waiting_list) == max_num_seqs:
                    break
        # must waiting_list in front
        return waiting_list + running_list

    @staticmethod
    def _empty_cache():
        # Function-level import to avoid circular dependency
        from ..llm.transformers.utils import empty_cache

        empty_cache()

    async def _fail_batch_requests(
        self, req_list: List[InferenceRequest], error: Exception
    ):
        """Fail a batch without stopping the scheduler task.

        Requests are removed from the scheduler queues and are completed with
        an explicit error so a model or cache failure cannot leave callers
        waiting forever.
        """
        error_message = f"Batch inference failed: {error}"
        failed_requests = set(req_list)
        self._running_queue = deque(
            req for req in self._running_queue if req not in failed_requests
        )

        for req in req_list:
            req.stopped = True
            req.error_msg = error_message
            req.kv_cache = None

            rid = req.request_id
            if rid is not None:
                self._id_to_req.pop(rid, None)
                self._abort_req_ids.discard(rid)

            if req.stream:
                await req.future_or_queue.put(
                    XINFERENCE_STREAMING_ERROR_FLAG + error_message
                )
            else:
                future = req.future_or_queue
                if not future.done():
                    future.set_exception(RuntimeError(error_message))

    async def step(self):
        req_list = self._handle_request()
        self._update_backlog()
        if not req_list:
            return
        self._in_flight = len(req_list)
        # Requests with different LoRAs cannot share a forward or a KV cache.
        groups: Dict[Optional[str], List[InferenceRequest]] = {}
        for req in req_list:
            groups.setdefault(self._get_lora_name(req), []).append(req)
        try:
            for group in groups.values():
                await self._step_requests(group)
        finally:
            self._in_flight = 0

    def _get_lora_name(self, req: InferenceRequest) -> Optional[str]:
        get_lora_name = getattr(self._model, "get_lora_name", None)
        return get_lora_name(req) if get_lora_name else None

    def _update_backlog(self) -> None:
        self._backlog.update(len(self._waiting_queue), time.monotonic())

    def get_engine_load(self) -> EngineLoad:
        waiting = len(self._waiting_queue)
        return EngineLoad(
            waiting,
            self._backlog.age(time.monotonic()),
            max(self._in_flight, len(self._running_queue)),
        )

    async def _step_requests(self, req_list: List[InferenceRequest]) -> None:
        try:
            # Fresh prefills precede running requests, but have no cache row yet.
            cached_requests = [
                r for r in req_list if not r.is_prefill and r.kv_cache is not None
            ]
            aborted_indexes = {
                idx for idx, r in enumerate(cached_requests) if r.aborted
            }
            if aborted_indexes:
                surviving_requests = [r for r in cached_requests if not r.aborted]
                if surviving_requests:
                    reduced_kv_cache = self._model.build_reduced_kv_cache(
                        cached_requests[0].kv_cache, aborted_indexes
                    )
                    for r in surviving_requests:
                        r.kv_cache = reduced_kv_cache
                for r in cached_requests:
                    if r.aborted:
                        r.kv_cache = None

            active_requests = [r for r in req_list if not r.aborted]
            if active_requests:
                self._model.batch_inference(active_requests)
        except Exception as e:
            logger.exception("Batch inference failed: %s", e)
            await self._fail_batch_requests(req_list, e)
            self._empty_cache()
            return

        # Snapshot row ownership before terminal delivery clears cache references.
        # Retired aborts and invalid prefills must not shift completion indexes.
        cached_requests = [r for r in req_list if r.kv_cache is not None]
        stopped_batch_indexes = {
            idx for idx, r in enumerate(cached_requests) if r.stopped
        }
        for r in req_list:
            if r.stream:
                for completion in r.completion:
                    await r.future_or_queue.put(completion)
                r.completion = []

            if not r.stopped:
                self._running_queue.append(r)
            else:
                # set kv_cache to None for collection
                r.kv_cache = None
                rid = r.request_id
                # clear data structure
                if rid is not None:
                    self._id_to_req.pop(rid, None)
                    self._abort_req_ids.discard(rid)

                if r.aborted:  # stop due to abort
                    # handle abort result
                    if r.stream:
                        await r.future_or_queue.put(XINFERENCE_STREAMING_ABORT_FLAG)
                    else:
                        r.future_or_queue.set_result(
                            XINFERENCE_NON_STREAMING_ABORT_FLAG
                        )
                else:
                    if r.error_msg is None:  # normal stop
                        if not r.stream:
                            r.future_or_queue.set_result(r.completion[0])
                        else:
                            await r.future_or_queue.put(XINFERENCE_STREAMING_DONE_FLAG)
                    # Abnormal stop, currently indicates that the parameter check does not pass,
                    # and does not participate in the inference
                    else:
                        if not r.stream:
                            r.future_or_queue.set_exception(ValueError(r.error_msg))
                        else:
                            await r.future_or_queue.put(
                                XINFERENCE_STREAMING_ERROR_FLAG + r.error_msg
                            )

        # Some requests have been completed. Batch size needs to be reduced for kv cache.
        active_requests = [r for r in req_list if not r.stopped]
        if stopped_batch_indexes and active_requests:
            kv_cache = active_requests[0].kv_cache
            try:
                reduced_kv_cache = self._model.build_reduced_kv_cache(
                    kv_cache, stopped_batch_indexes
                )
            except Exception as e:
                logger.exception("KV cache reduction failed: %s", e)
                await self._fail_batch_requests(active_requests, e)
                self._empty_cache()
                return
            for r in active_requests:
                r.kv_cache = reduced_kv_cache

        self._empty_cache()

    async def add_request(
        self,
        prompt_or_messages: Union[str, List[Dict]],
        future_or_queue,
        call_ability,
        *args,
        **kwargs,
    ):
        req = InferenceRequest(
            prompt_or_messages, future_or_queue, True, call_ability, *args, **kwargs
        )
        rid = req.request_id
        if rid is not None:
            if rid in self._id_to_req:
                raise KeyError(f"Request id: {rid} has already existed!")
            self._id_to_req[rid] = req
        self._waiting_queue.append(req)
        self._update_backlog()

    async def abort_request(self, req_id: str) -> str:
        """
        Abort a request.
        Abort a submitted request. If the request is finished or not found, this method will be a no-op.
        """
        if req_id not in self._id_to_req:
            logger.info(f"Request id: {req_id} not found. No-op for xinference.")
            return AbortRequestMessage.NOT_FOUND.name
        else:
            self._abort_req_ids.add(req_id)
            logger.info(f"Request id: {req_id} found to be aborted.")
            return AbortRequestMessage.DONE.name

    async def _run(self):
        while self._running:
            try:
                # wait 10ms
                await asyncio.sleep(0.01)
                await self.step()
            except asyncio.CancelledError:
                logger.debug("Scheduler stopped")
                raise
            except Exception as e:
                # Keep the scheduler alive for subsequent requests. Known
                # batch failures are handled in step() and complete their
                # requests explicitly; this is a final guard for unexpected
                # scheduler errors.
                logger.exception("Scheduler step failed: %s", e)
                await asyncio.sleep(0.1)
