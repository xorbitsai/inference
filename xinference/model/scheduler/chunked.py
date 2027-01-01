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
"""Continuous batching scheduler with chunked prefills.

Compared with the step batching in :mod:`~xinference.model.scheduler.batch`,
this scheduler does two things differently:

* prompts are split into chunks: one chunk per step for each prefill request,
  bounded by ``prefill_chunk_size`` and by a per-step token budget.  A long
  prompt therefore no longer occupies the device for a full prompt forward and
  no longer stalls the requests that are already decoding;
* the physical batch is not ``max_num_seqs`` wide unconditionally: requests are
  grouped by their real sequence lengths (bounded by ``max_padding_ratio`` and
  by a padded-cache budget), so a few long sequences cannot inflate the padded
  KV cache of every short request.  Per-request caches themselves are never
  padded, see :mod:`~xinference.model.llm.transformers.kv_cache`.
"""

import asyncio
import concurrent.futures
import itertools
import logging
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .batch import BatchScheduler
from .core import (
    XINFERENCE_NON_STREAMING_ABORT_FLAG,
    XINFERENCE_STREAMING_ABORT_FLAG,
    XINFERENCE_STREAMING_DONE_FLAG,
    XINFERENCE_STREAMING_ERROR_FLAG,
)
from .request import InferenceRequest

logger = logging.getLogger(__name__)

_IDLE_INTERVAL = 0.005
# How many waiting requests are ranked per admission decision (bounded work).
_ADMISSION_WINDOW = 32
# Defer a shared-prefix follower at most this many steps before admitting it.
_MAX_PREFIX_DEFERRALS = 6


class _PhysicalBatch:
    """One forward pass: a list of ``(request, token_count)`` pairs."""

    __slots__ = ("specs", "padded_slots", "max_len")

    def __init__(self, specs: List[Tuple[InferenceRequest, int]], max_len: int):
        self.specs = specs
        self.max_len = max_len
        self.padded_slots = len(specs) * max_len

    def __len__(self) -> int:
        return len(self.specs)


class ChunkedPrefillScheduler(BatchScheduler):
    """Scheduler that feeds the model with chunked prefill forwards."""

    def __init__(self, model):
        super().__init__(model)
        capabilities = model.chunked_prefill_capabilities()
        assert capabilities is not None
        self._capabilities = capabilities
        self._max_num_seqs = int(capabilities["max_num_seqs"])
        self._max_num_batched_tokens = int(capabilities["max_num_batched_tokens"])
        self._prefill_chunk_size = int(capabilities["prefill_chunk_size"])
        self._max_padding_ratio = float(capabilities["max_padding_ratio"])
        self._uniform_prefill_chunks = bool(
            capabilities.get("uniform_prefill_chunks", False)
        )
        self._min_sliding_window: Optional[int] = capabilities.get("min_sliding_window")
        # Upper bound of ``batch * padded_cache_len`` per physical batch,
        # derived from the memory budget of a gathered cache.  One sequence
        # alone is always allowed (a long context must fit).
        kv_bytes_per_token = int(capabilities.get("kv_bytes_per_token") or 0)
        if kv_bytes_per_token > 0:
            cache_budget = int(capabilities.get("max_batch_cache_bytes") or (1 << 30))
            self._max_padded_cache_tokens = max(
                self._max_num_batched_tokens,
                cache_budget // kv_bytes_per_token,
            )
        else:  # pragma: no cover - defensive
            self._max_padded_cache_tokens = max(self._max_num_batched_tokens * 4, 16384)
        self._last_stats: Dict[str, float] = {}
        self._steps_since_empty = 0
        self._lpm_enabled = bool(capabilities.get("lpm_scheduling", False))
        self._prefix_min_tokens = int(capabilities.get("prefix_cache_min_tokens", 0))
        self._prefill_schedule_policy = str(
            capabilities.get("prefill_schedule_policy", "fcfs")
        )
        self._overlap_enabled = bool(capabilities.get("overlap_scheduling", True))
        self._accept_seq = 0
        # Wakes the scheduling loop as soon as a request arrives/aborts while
        # the scheduler is idle; polling would add up to a few ms to TTFT.
        self._wake_event = asyncio.Event()
        # A single worker thread serialises prompt preparation (tokenizer /
        # chat template / processor) so it does not stall the decode loop.
        self._prepare_executor: Optional[concurrent.futures.Executor] = None

    # ------------------------------------------------------------------
    # queue helpers
    # ------------------------------------------------------------------
    def _active_requests(self) -> List[InferenceRequest]:
        return list(self._running_queue)

    def _remove_from_running(self, req: InferenceRequest) -> None:
        try:
            self._running_queue.remove(req)
        except ValueError:
            pass

    def _release(self, req: InferenceRequest) -> None:
        self._remove_from_running(req)
        rid = req.request_id
        if rid is not None:
            self._id_to_req.pop(rid, None)
            self._abort_req_ids.discard(rid)
        req.kv_cache = None
        try:
            self._model.free_chunked_request(req)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to release chunked KV cache: %s", e)

    async def _deliver(self, requests: Iterable[InferenceRequest]) -> None:
        for req in requests:
            try:
                if req.stream:
                    for completion in req.completion:
                        await req.future_or_queue.put(completion)
                    req.completion = []
                if not req.stopped:
                    continue
                self._release(req)
                if req.aborted:
                    if req.stream:
                        await req.future_or_queue.put(XINFERENCE_STREAMING_ABORT_FLAG)
                    elif not req.future_or_queue.done():
                        req.future_or_queue.set_result(
                            XINFERENCE_NON_STREAMING_ABORT_FLAG
                        )
                elif req.error_msg is not None:
                    if req.stream:
                        await req.future_or_queue.put(
                            XINFERENCE_STREAMING_ERROR_FLAG + req.error_msg
                        )
                    elif not req.future_or_queue.done():
                        req.future_or_queue.set_exception(RuntimeError(req.error_msg))
                elif req.stream:
                    await req.future_or_queue.put(XINFERENCE_STREAMING_DONE_FLAG)
                elif not req.future_or_queue.done():
                    req.future_or_queue.set_result(req.completion[0])
            except Exception as e:
                # One broken caller (e.g. an already cancelled future) must not
                # stop the remaining requests from being delivered/cleaned up.
                logger.warning("Failed to deliver request %s: %s", req.request_id, e)

    async def _sweep_aborted(self) -> None:
        candidates = list(self._waiting_queue) + list(self._running_queue)
        for req in candidates:
            if req.request_id and req.request_id in self._abort_req_ids:
                req.aborted = True
                req.stopped = True
        aborted = [req for req in candidates if req.aborted]
        if not aborted:
            return
        for req in aborted:
            try:
                self._waiting_queue.remove(req)
            except ValueError:
                pass
        self._update_backlog()
        await self._deliver(aborted)

    async def _sweep_stopped_waiting(self) -> None:
        """Deliver waiting requests stopped during prompt preparation.

        ``prefetch_requests`` tokenizes/renders prompts on a worker thread; a
        failing chat template marks the request stopped + error_msg before it is
        queued.  Such requests must take the same terminal path as any other
        stopped request (error to the future / stream, release the cache and the
        ``_id_to_req`` entry) instead of silently disappearing from the queue.
        """
        stopped = [req for req in self._waiting_queue if req.stopped]
        if not stopped:
            return
        for req in stopped:
            try:
                self._waiting_queue.remove(req)
            except ValueError:  # pragma: no cover - defensive
                pass
        self._update_backlog()
        await self._deliver(stopped)

    async def _fail_requests(
        self, req_list: Sequence[InferenceRequest], error: Exception
    ) -> None:
        message = f"Batch inference failed: {error}"
        for req in req_list:
            req.stopped = True
            req.error_msg = message
        await self._deliver(req_list)

    # ------------------------------------------------------------------
    # batching helpers
    # ------------------------------------------------------------------
    def _bucket(
        self,
        items: List[Tuple[InferenceRequest, int]],
        padded_len_of,
        *,
        group_key=None,
        max_rows: Optional[int] = None,
        max_padded_tokens: Optional[int] = None,
    ) -> List[_PhysicalBatch]:
        """Group ``(request, tokens)`` pairs to limit padded cache waste."""
        if not items:
            return []
        max_rows = max_rows or self._max_num_seqs
        max_padded_tokens = max_padded_tokens or self._max_padded_cache_tokens
        if group_key is not None:
            partitioned: Dict[object, List[Tuple[InferenceRequest, int]]] = {}
            for item in items:
                partitioned.setdefault(group_key(item), []).append(item)
            batches: List[_PhysicalBatch] = []
            for key in sorted(partitioned, key=repr):
                batches.extend(
                    self._bucket(
                        partitioned[key],
                        padded_len_of,
                        max_rows=max_rows,
                        max_padded_tokens=max_padded_tokens,
                    )
                )
            return batches

        ordered = sorted(items, key=padded_len_of)
        batches = []
        current: List[Tuple[InferenceRequest, int]] = []
        current_max = 0
        current_sum = 0
        for item in ordered:
            length = padded_len_of(item)
            if not current:
                current = [item]
                current_max = length
                current_sum = length
                continue
            new_max = max(current_max, length)
            new_sum = current_sum + length
            new_rows = len(current) + 1
            waste = new_rows * new_max - new_sum
            allowed = new_rows <= max_rows
            if allowed and new_rows > 1:
                # one long sequence alone is always allowed
                if new_rows * new_max > max_padded_tokens:
                    allowed = False
            if allowed and waste > self._max_padding_ratio * new_sum:
                allowed = False
            if allowed:
                current.append(item)
                current_max = new_max
                current_sum = new_sum
            else:
                batches.append(_PhysicalBatch(current, current_max))
                current = [item]
                current_max = length
                current_sum = length
        if current:
            batches.append(_PhysicalBatch(current, current_max))
        return batches

    @staticmethod
    def _prefill_padded_len(spec: Tuple[InferenceRequest, int]) -> int:
        req, tokens = spec
        return req.extra_kwargs.get("chunked_cache_len", 0) + tokens

    @staticmethod
    def _decode_padded_len(spec: Tuple[InferenceRequest, int]) -> int:
        req, _tokens = spec
        return req.extra_kwargs.get("chunked_cache_len", 0) + 1

    def _prefill_needs_uniform_chunks(
        self, specs: Sequence[Tuple[InferenceRequest, int]]
    ) -> bool:
        if self._uniform_prefill_chunks:
            return True
        if self._min_sliding_window is None or len(specs) < 2:
            return False
        # The cache and the chunk are padded separately, so their combined
        # width can exceed the window even when every row fits on its own.
        cache_len = max(
            req.extra_kwargs.get("chunked_cache_len", 0) for req, _ in specs
        )
        chunk_len = max(tokens for _, tokens in specs)
        return cache_len + chunk_len > self._min_sliding_window

    def _plan_prefill_chunks(
        self, prefill_reqs: List[InferenceRequest], budget: int
    ) -> List[Tuple[InferenceRequest, int]]:
        if not prefill_reqs or budget <= 0:
            return []
        if self._prefill_schedule_policy == "shortest_remaining":
            # Finish short prompts first: they free request slots sooner and
            # lower the average TTFT (SGLang's shortest-prefill-first idea).
            budget_hint = max(1, budget // max(1, len(prefill_reqs)))
            prefill_reqs = sorted(
                prefill_reqs,
                key=lambda req: (
                    self._model.chunked_prefill_remaining(req) > budget_hint,
                    self._model.chunked_prefill_remaining(req),
                    int(req.extra_kwargs.get("chunk_accept_seq", 0)),
                ),
            )
        count = len(prefill_reqs)
        per_request = max(1, budget // count)
        # Like vLLM's chunked-prefill scheduling, a lone prefill request may
        # fill the whole per-step token budget: long prompts finish sooner
        # (lower TTFT).  With several prefill requests the chunk size keeps
        # acting as the fairness quantum.
        single_prefill = count == 1
        remaining_budget = budget
        specs: List[Tuple[InferenceRequest, int]] = []
        for req in prefill_reqs:
            if remaining_budget <= 0:
                break
            remaining = self._model.chunked_prefill_remaining(req)
            if remaining <= 0:
                continue
            if single_prefill:
                take = min(remaining, remaining_budget)
            else:
                take = min(remaining, self._prefill_chunk_size, per_request)
            take = max(1, min(take, remaining_budget))
            specs.append((req, take))
            remaining_budget -= take
        # Hybrid models cannot share one forward between different chunk
        # lengths (padding would corrupt linear-attention states), but they can
        # still run separate batches per chunk length: the scheduler groups the
        # specs by `tokens` below.  Do not shrink every request to the
        # shortest chunk, that would slow long prompts down substantially.
        return specs

    # ------------------------------------------------------------------
    # admission (LPM + in-batch prefix sharing)
    # ------------------------------------------------------------------
    @staticmethod
    def _shared_prefix_len(left, right) -> int:
        limit = min(len(left), len(right))
        matched = 0
        while matched < limit and left[matched] == right[matched]:
            matched += 1
        return matched

    def _candidate_prefix_match(self, req: InferenceRequest) -> int:
        tokens = req.extra_kwargs.get("chunk_prompt_tokens")
        if not tokens:
            return 0
        try:
            return self._model.chunked_prefix_match_length(tokens)
        except Exception:  # pragma: no cover - defensive
            return 0

    def _rank_candidates(
        self, window: List[InferenceRequest]
    ) -> List[InferenceRequest]:
        """Order waiting requests: cache-hit first (LPM), then arrival order."""
        prepared = [
            req for req in window if req.extra_kwargs.get("chunk_prompt_tokens")
        ]
        unprepared = [
            req for req in window if not req.extra_kwargs.get("chunk_prompt_tokens")
        ]
        prepared.sort(
            key=lambda req: (
                -self._candidate_prefix_match(req),
                int(req.extra_kwargs.get("chunk_accept_seq", 0)),
            )
        )
        unprepared.sort(
            key=lambda req: int(req.extra_kwargs.get("chunk_accept_seq", 0))
        )
        return prepared + unprepared

    def _select_candidates(
        self,
        ranked: List[InferenceRequest],
        slots: int,
        prefills: Sequence[InferenceRequest],
    ) -> List[InferenceRequest]:
        """Pick up to ``slots`` requests; defer shared-prefix followers.

        When a request would recompute a prompt prefix that another request is
        already prefilling, let the leader run first: its prompt KV is then
        snapshotted by the prefix cache and the follower only prefills its
        suffix.
        """
        leaders: List = [self._candidate_tokens(req) for req in prefills]
        leaders = [tokens for tokens in leaders if tokens]
        selected: List[InferenceRequest] = []
        for req in ranked:
            if len(selected) >= slots:
                break
            tokens = req.extra_kwargs.get("chunk_prompt_tokens")
            if not tokens:
                # Not prepared yet: admit and let prepare_requests tokenize it
                # synchronously (avoids stalling admission on the worker).
                selected.append(req)
                continue
            match = self._candidate_prefix_match(req)
            shared = (
                max(self._shared_prefix_len(tokens, leader) for leader in leaders)
                if leaders
                else 0
            )
            deferrals = int(req.extra_kwargs.get("chunk_prefix_deferrals", 0))
            if (
                self._lpm_enabled
                and shared >= self._prefix_min_tokens
                and match < shared
                and deferrals < _MAX_PREFIX_DEFERRALS
            ):
                req.extra_kwargs["chunk_prefix_deferrals"] = deferrals + 1
                continue
            req.extra_kwargs["chunk_prefix_deferrals"] = 0
            selected.append(req)
            leaders.append(tokens)
        return selected

    @staticmethod
    def _candidate_tokens(req: InferenceRequest):
        tokens = req.extra_kwargs.get("chunk_prompt_tokens")
        if tokens:
            return tokens
        return req.prompt_tokens or []

    def _admit_requests(
        self,
        slots: int,
        prefills: Sequence[InferenceRequest],
    ) -> List[InferenceRequest]:
        if slots <= 0 or not self._waiting_queue:
            return []
        window = [
            req
            for req in itertools.islice(self._waiting_queue, _ADMISSION_WINDOW * 2)
            if not req.stopped
        ][:_ADMISSION_WINDOW]
        if not window:
            return []
        ranked = self._rank_candidates(window) if self._lpm_enabled else window
        selected = self._select_candidates(ranked, slots, prefills)
        admitted: List[InferenceRequest] = []
        for req in selected:
            try:
                self._waiting_queue.remove(req)
            except ValueError:  # pragma: no cover - defensive
                continue
            admitted.append(req)
        self._update_backlog()
        return admitted

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------
    async def step(self) -> bool:
        await self._sweep_aborted()
        await self._sweep_stopped_waiting()

        running = self._active_requests()
        decodes = [req for req in running if not req.is_prefill][: self._max_num_seqs]
        prefills = [req for req in running if req.is_prefill]

        # Start waiting requests while slots are available.
        slots = self._max_num_seqs - len(decodes) - len(prefills)
        new_requests = self._admit_requests(slots, prefills)
        if not new_requests and not decodes and not prefills and self._waiting_queue:
            # Safety: never leave work queued with an idle scheduler (e.g. all
            # candidates were deferred).
            fallback = None
            while self._waiting_queue:
                candidate = self._waiting_queue.popleft()
                self._update_backlog()
                if candidate.stopped:
                    await self._deliver([candidate])
                    continue
                fallback = candidate
                break
            if fallback is not None:
                new_requests = [fallback]
        if new_requests:
            try:
                self._model.prepare_chunked_requests(new_requests)
            except Exception as e:  # pragma: no cover - defensive
                logger.exception("Failed to prepare chunked prefill requests: %s", e)
                await self._fail_requests(new_requests, e)
                new_requests = []
            started = []
            for req in new_requests:
                if req.stopped:
                    await self._deliver([req])
                else:
                    self._running_queue.append(req)
                    started.append(req)
            prefills.extend(started)

        if not decodes and not prefills:
            return False

        budget = self._max_num_batched_tokens
        decode_budget = min(len(decodes), budget)
        prefill_budget = max(0, budget - decode_budget)

        for req in decodes:
            cache = self._model.chunked_request_cache_length(req)
            req.extra_kwargs["chunked_cache_len"] = cache
        for req in prefills:
            req.extra_kwargs["chunked_cache_len"] = (
                self._model.chunked_request_cache_length(req)
            )

        decode_specs = [(req, 1) for req in decodes]
        prefill_specs = self._plan_prefill_chunks(prefills, prefill_budget)

        # Requests with different LoRAs cannot share a forward.
        decode_batches = self._bucket(
            decode_specs,
            self._decode_padded_len,
            group_key=lambda spec: self._get_lora_name(spec[0]),
            max_padded_tokens=max(self._max_padded_cache_tokens, budget),
        )
        if self._prefill_needs_uniform_chunks(prefill_specs):
            prefill_batches = self._bucket(
                prefill_specs,
                self._prefill_padded_len,
                group_key=lambda spec: (spec[1], self._get_lora_name(spec[0])),
                max_padded_tokens=max(self._max_padded_cache_tokens, budget),
            )
        else:
            prefill_batches = self._bucket(
                prefill_specs,
                self._prefill_padded_len,
                group_key=lambda spec: self._get_lora_name(spec[0]),
                max_padded_tokens=max(self._max_padded_cache_tokens, budget),
            )

        batches = decode_batches + prefill_batches
        overlap = self._overlap_enabled and len(batches) > 1
        if overlap:
            # Overlap keeps the gathered cache of every launched batch alive
            # until it is finished; only do that when the extra transient
            # memory still fits the configured cache budget.
            total_slots = sum(batch.padded_slots for batch in batches)
            if total_slots > self._max_padded_cache_tokens:
                overlap = False
        touched: List[InferenceRequest] = []
        if not overlap:
            for batch in decode_batches + prefill_batches:
                specs = batch.specs
                if not specs:
                    continue
                try:
                    touched.extend(self._model.chunked_forward(specs))
                except Exception as e:  # pragma: no cover - defensive
                    logger.exception("Chunked forward failed: %s", e)
                    await self._fail_requests([req for req, _tokens in specs], e)
                    self._empty_cache()
            self._last_stats = self._step_stats(
                decode_specs, prefill_specs, decode_batches, prefill_batches
            )
            await self._finish_step(touched)
            return True
        # Launch every physical forward first: host-side preparation for batch
        # N+1 overlaps the GPU kernels of batch N (SGLang-style overlap
        # scheduling, without their worker/event-loop machinery).
        pending_batches: List[Tuple[List[Tuple[InferenceRequest, int]], Any]] = []
        for batch in batches:
            specs = batch.specs
            if not specs:
                continue
            try:
                pending_batch = self._model.chunked_launch(specs)
            except Exception as e:
                logger.exception("Chunked forward failed: %s", e)
                await self._fail_requests([req for req, _tokens in specs], e)
                self._empty_cache()
                continue
            if pending_batch is not None:
                pending_batches.append((specs, pending_batch))
        for specs, pending_batch in pending_batches:
            try:
                touched.extend(self._model.chunked_finish(pending_batch))
            except Exception as e:
                logger.exception("Chunked batch finish failed: %s", e)
                await self._fail_requests([req for req, _tokens in specs], e)
                self._empty_cache()

        self._last_stats = self._step_stats(
            decode_specs, prefill_specs, decode_batches, prefill_batches
        )
        await self._finish_step(touched)
        return True

    @staticmethod
    def _step_stats(
        decode_specs,
        prefill_specs,
        decode_batches,
        prefill_batches,
    ) -> Dict[str, float]:
        return {
            "decode_requests": float(len(decode_specs)),
            "prefill_requests": float(len(prefill_specs)),
            "prefill_tokens": float(sum(tokens for _req, tokens in prefill_specs)),
            "decode_tokens": float(len(decode_specs)),
            "forwards": float(len(decode_batches) + len(prefill_batches)),
        }

    async def _finish_step(self, touched: List[InferenceRequest]) -> None:
        freed = any(req.stopped for req in touched)
        await self._deliver(touched)
        # `torch.cuda.empty_cache` synchronizes and returns blocks to the
        # driver, so calling it on every step adds a large per-token overhead
        # for decode-heavy workloads.  Only do it when a request released its
        # cache, with a periodic fallback for fragmentation.
        self._steps_since_empty += 1
        if freed or self._steps_since_empty >= 64:
            self._steps_since_empty = 0
            self._empty_cache()

    def stats(self) -> Dict[str, float]:
        stats = dict(self._last_stats)
        memory = self._model.chunked_cache_memory_bytes()
        stats["cache_memory_bytes"] = float(memory)
        return stats

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def _ensure_prepare_executor(self) -> concurrent.futures.Executor:
        if self._prepare_executor is None:
            self._prepare_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="xinf-prompt-prepare"
            )
        return self._prepare_executor

    async def _prefetch_request(self, req: InferenceRequest) -> None:
        """Tokenize one request in the worker thread (overlaps with decode)."""
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(
                self._ensure_prepare_executor(),
                self._model.prefetch_chunked_requests,
                [req],
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Async prompt preparation failed: %s", e)
            if not req.stopped:
                req.stopped = True
                req.error_msg = str(e)

    async def add_request(self, *args, **kwargs):
        await super().add_request(*args, **kwargs)
        req = self._waiting_queue[-1] if self._waiting_queue else None
        if req is not None:
            req.extra_kwargs["chunk_accept_seq"] = self._accept_seq
            self._accept_seq += 1
            if self._model.chunked_prefill_configured():
                # Keep the request out of the queue during prompt preparation.
                self._waiting_queue.pop()
                self._update_backlog()
                try:
                    await self._prefetch_request(req)
                finally:
                    self._waiting_queue.append(req)
                    self._update_backlog()
        self._wake_event.set()

    async def abort_request(self, req_id: str) -> str:
        result = await super().abort_request(req_id)
        self._wake_event.set()
        return result

    async def _run(self):
        while self._running:
            try:
                did_work = await self.step()
                if not did_work:
                    self._wake_event.clear()
                    if not self._waiting_queue:
                        await self._wake_event.wait()
                    else:
                        # Should be unreachable; protects against a hot loop.
                        await asyncio.sleep(0.001)
                else:
                    # ``step`` can make progress without a suspending await
                    # (putting chunks into the unbounded output queues does not
                    # suspend the producer).  Yield so stream consumers, new
                    # submissions and abort handlers on this loop can run
                    # between active steps.
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                logger.debug("Chunked prefill scheduler stopped")
                raise
            except Exception as e:
                logger.exception("Chunked prefill scheduler step failed: %s", e)
                await asyncio.sleep(0.1)

    async def stop(self):
        # Settle every outstanding request before the owning event loop goes
        # away: callers may be blocked on a future/queue that only this loop
        # completes (shutdown, model reload, multimodal runner close).
        pending = list(self._waiting_queue) + list(self._running_queue)
        if pending:
            for req in pending:
                req.stopped = True
                if req.error_msg is None:
                    req.error_msg = "Model is stopping"
            await self._deliver(pending)
        await super().stop()
        if self._prepare_executor is not None:
            self._prepare_executor.shutdown(wait=False)
            self._prepare_executor = None
        try:
            self._model.clear_chunked_requests()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to clear chunked prefill state: %s", e)
        self._waiting_queue.clear()
        self._update_backlog()
        self._running_queue.clear()
        self._id_to_req.clear()
        self._abort_req_ids.clear()
