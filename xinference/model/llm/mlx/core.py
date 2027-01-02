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
import concurrent.futures
import copy
import hashlib
import importlib
import inspect
import json
import logging
import os
import pathlib
import platform
import sys
import threading
import time
import uuid
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    TypedDict,
    Union,
    cast,
)

import xoscar as xo

from .... import inference_diagnostics
from ....cache_isolation import cache_scope, redact_cache_salt, validate_cache_salt
from ....constants import XINFERENCE_MAX_TOKENS, XINFERENCE_TRUST_REMOTE_CODE
from ....core.replica_capabilities import InferenceFeature
from ....core.replica_load import EngineLoad
from ....fields import max_tokens_field
from ....types import (
    ChatCompletion,
    ChatCompletionChunk,
    Completion,
    CompletionChunk,
    CompletionUsage,
    LoRA,
)
from ....utils import dependency_import_guard
from ...utils import check_dependency_available
from ..context_length import ContextLengthExceeded
from ..core import LLM, chat_context_var
from ..llm_family import LLMFamilyV2, LLMSpecV1
from ..media import upright_images, validate_messages_media
from ..prefill import PrefillMixin
from ..qwen4 import (
    QWEN4_MOE_ARCHITECTURE,
    qwen4_chat_context,
    qwen4_order_tool_images,
    qwen4_prompt_ids,
)
from ..tool_controls import (
    convert_forced_completion,
    is_forced_tool_choice,
    iter_forced_completion,
    prepare_forced_tools,
    single_tool_chunks,
    single_tool_completion,
    single_tool_stream,
    stream_forced_completion,
)
from ..tool_parsers.glm4_tool_parser import Glm4ToolParser
from ..utils import (
    CHAT_TEMPLATE_TOOL_PARSER_GROUPS,
    MULTIMODAL_CHAT_TEMPLATE_TOOL_PARSER_GROUPS,
    ChatModelMixin,
    _decode_image,
    continuous_usage_requested,
    drop_repeated_bos,
    generate_completion_chunk,
    get_context_length_from_config,
    normalize_response_format,
    normalize_stop_sequences,
    strip_empty_stop_strings,
    with_continuous_usage,
    with_prompt_reasoning,
)

logger = logging.getLogger(__name__)

_mlx_vlm_stream_lock = threading.Lock()
_mlx_executor_lock = threading.Lock()
_DEFAULT_MLX_PROMPT_CACHE_SIZE = 2
_QWEN4_MLX_TRUST_REMOTE_CODE_ERROR = (
    "This Qwen4 checkpoint requires its native tokenizer. Set "
    "XINFERENCE_TRUST_REMOTE_CODE=1 in the model environment or on the "
    "worker. If the launch request sets trust_remote_code, set it to true."
)


async def _await_mlx_cleanup(task: asyncio.Future) -> None:
    """Retain native ownership if cancellation arrives during cleanup itself."""
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        if not task.cancelled():
            task.exception()
        raise


def _ensure_mlx_vlm_thread_local_stream() -> Any:
    """Use an MLX generation stream that is safe across worker threads."""
    import mlx.core as mx

    mlx_vlm_generate = importlib.import_module("mlx_vlm.generate")
    thread_local_stream_type = getattr(mx, "ThreadLocalStream", None)
    new_thread_local_stream = getattr(mx, "new_thread_local_stream", None)
    if thread_local_stream_type is None or new_thread_local_stream is None:
        return mlx_vlm_generate

    generation_stream = getattr(mlx_vlm_generate, "generation_stream", None)
    if not isinstance(generation_stream, thread_local_stream_type):
        with _mlx_vlm_stream_lock:
            generation_stream = getattr(mlx_vlm_generate, "generation_stream", None)
            if not isinstance(generation_stream, thread_local_stream_type):
                setattr(
                    mlx_vlm_generate,
                    "generation_stream",
                    new_thread_local_stream(mx.default_device()),
                )
                logger.debug(
                    "Replaced mlx-vlm generation stream with a thread-local stream"
                )

    return mlx_vlm_generate


class _StopStringBuffer:
    """Withhold decoded suffixes that may become a request's stop string."""

    def __init__(self, stop: Optional[Union[str, List[str]]]) -> None:
        self._stops = normalize_stop_sequences(stop)
        self._pending = ""
        self.stopped = False

    def append(self, text: str) -> str:
        pending = self._pending + text
        positions = [pending.find(stop) for stop in self._stops if stop in pending]
        if positions:
            self._pending = ""
            self.stopped = True
            return pending[: min(positions)]
        held = max(
            (
                size
                for stop in self._stops
                for size in range(1, min(len(stop), len(pending) + 1))
                if pending.endswith(stop[:size])
            ),
            default=0,
        )
        ready = len(pending) - held
        self._pending = pending[ready:]
        return pending[:ready]

    def flush(self) -> str:
        pending, self._pending = self._pending, ""
        return pending


class _BatchDetokenizer:
    """Decode one request without emitting incomplete byte sequences."""

    def __init__(self, tokenizer: Any, skip_special_tokens: bool) -> None:
        from tokenizers import Tokenizer

        self._stream: Optional[Any] = None
        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        if isinstance(backend, Tokenizer):
            try:
                from tokenizers.decoders import DecodeStream
            except ImportError:
                # Older tokenizers versions and slow tokenizers use joint decode.
                pass
            else:
                self._stream = DecodeStream(skip_special_tokens=skip_special_tokens)
                tokenizer = backend
        self._tokenizer = tokenizer
        self._decode_kwargs = {"skip_special_tokens": skip_special_tokens}
        if self._stream is None and not isinstance(tokenizer, Tokenizer):
            # Cleanup must not rewrite text that has already been emitted.
            self._decode_kwargs["clean_up_tokenization_spaces"] = False
        self._tokens: List[int] = []
        self._offset = 0

    def _decode(self) -> str:
        return self._tokenizer.decode(self._tokens, **self._decode_kwargs)

    def append(self, token: int) -> str:
        self._tokens.append(token)
        if self._stream is not None:
            text = self._stream.step(self._tokenizer, token) or ""
        else:
            text = self._decode()
            if text.endswith("�"):
                return ""
            text = text[self._offset :]
        self._offset += len(text)
        return text

    def finalize(self) -> str:
        # DecodeStream has no finalizer. Recover its buffered suffix, including
        # literal replacement characters or an incomplete final byte sequence.
        text = self._decode()[self._offset :]
        self._offset += len(text)
        return text


class MLXBatchModel:
    """Wrapper around MLX-LM BatchGenerator for continuous batching."""

    # Class-level storage for multiple batch generators keyed by sampling params.
    _batch_generators: Dict[Tuple[float, float, int], Dict[str, Any]] = {}
    _model_ref = None
    _tokenizer_ref = None
    _batch_size = 4
    _max_context_length = 2048
    _stop_tokens: set = set()
    _lock: Optional[asyncio.Lock] = None  # Will be initialized lazily
    _mlx_lm_version: Optional[str] = None  # Cache mlx-lm version

    def __init__(
        self,
        model,
        tokenizer,
        batch_size: int = 4,
        max_context_length: int = 2048,
        prompt_cache_size: int = _DEFAULT_MLX_PROMPT_CACHE_SIZE,
        prompt_cache_bytes: Optional[int] = None,
        xavier=None,
    ):
        # Store references for creating new generators on demand
        MLXBatchModel._model_ref = model
        MLXBatchModel._tokenizer_ref = tokenizer
        MLXBatchModel._batch_size = batch_size
        MLXBatchModel._max_context_length = max_context_length
        eos_token_ids = tokenizer.eos_token_ids
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        MLXBatchModel._stop_tokens = set(eos_token_ids or [])
        self._prompt_cache: Optional[Any] = None
        self._prompt_cache_model_key = id(model)
        self._xavier = xavier
        if self._is_new_mlx_lm() and prompt_cache_size > 0:
            try:
                from mlx_lm.models.cache import LRUPromptCache

                cache_kwargs = {"max_size": prompt_cache_size}
                if prompt_cache_bytes is not None:
                    cache_kwargs["max_bytes"] = prompt_cache_bytes
                self._prompt_cache = LRUPromptCache(**cache_kwargs)
            except ImportError:
                logger.warning(
                    "Installed mlx-lm does not support reusable prompt caches"
                )

    @staticmethod
    def _get_lock() -> asyncio.Lock:
        """Get or create the async lock."""
        if MLXBatchModel._lock is None:
            MLXBatchModel._lock = asyncio.Lock()
        return MLXBatchModel._lock

    @staticmethod
    def _get_mlx_lm_version() -> str:
        """Get mlx-lm version and cache it."""
        if MLXBatchModel._mlx_lm_version is None:
            try:
                import mlx_lm

                MLXBatchModel._mlx_lm_version = mlx_lm.__version__
            except (ImportError, AttributeError):
                MLXBatchModel._mlx_lm_version = "0.0.0"
        return MLXBatchModel._mlx_lm_version

    @staticmethod
    def _align_logits_processors(batch_generator) -> None:
        """Keep per-request logits processors aligned with their rows.

        Before mlx-lm 0.32, GenerationBatch.filter() skips the processor list
        when no row has a processor, leaving stale slots behind. A request
        added later then gets one of those empty slots instead of its own
        processors, so e.g. its repetition penalty is never applied.
        """
        generation_batch = getattr(batch_generator, "_generation_batch", None)
        if generation_batch is None or not hasattr(generation_batch, "filter"):
            return
        original_filter = generation_batch.filter

        def filter(keep):
            processors = list(generation_batch.logits_processors or [])
            original_filter(keep)
            if len(generation_batch.logits_processors or []) != len(
                generation_batch.uids
            ) and len(processors) > max(keep, default=-1):
                generation_batch.logits_processors = [processors[i] for i in keep]

        generation_batch.filter = filter

    @staticmethod
    def _is_new_mlx_lm() -> bool:
        """Check if mlx-lm version is >= 0.31.2 (new API)."""
        version = MLXBatchModel._get_mlx_lm_version()
        try:
            from packaging import version as pkg_version

            return pkg_version.parse(version) >= pkg_version.parse("0.31.2")
        except Exception:
            # Fallback: check if new API exists
            try:
                from mlx_lm.generate import BatchGenerator

                # Check if next_generated method exists (new API)
                return hasattr(BatchGenerator, "next_generated")
            except ImportError:
                return False

    def _get_or_create_generator(
        self,
        temperature: float,
        top_p: float,
        top_k: Optional[Union[int, float]],
    ):
        """Get or create a BatchGenerator for the given sampling parameters."""
        top_k = int(top_k) if top_k is not None else 0
        key = (round(temperature, 6), round(top_p, 6), top_k)

        if key not in MLXBatchModel._batch_generators:
            logger.info(
                "Creating new BatchGenerator for temperature=%s, top_p=%s, top_k=%s",
                temperature,
                top_p,
                top_k,
            )
            from mlx_lm.generate import BatchGenerator
            from mlx_lm.sample_utils import make_sampler

            # Create sampler with specific settings
            sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)

            # Create batch generator
            batch_generator = BatchGenerator(
                model=MLXBatchModel._model_ref,
                max_tokens=MLXBatchModel._max_context_length,
                stop_tokens=MLXBatchModel._stop_tokens,
                sampler=sampler,
                completion_batch_size=MLXBatchModel._batch_size,
                prefill_batch_size=1,  # Use 1 for lowest latency
            )
            MLXBatchModel._align_logits_processors(batch_generator)

            MLXBatchModel._batch_generators[key] = {
                "generator": batch_generator,
                "queues": {},  # uid -> asyncio.Queue
                "pending": {},  # uid -> list of results
                "active": set(),  # active uids
                "cache_boundaries": {},  # uid -> stable prefix token count
                "cache_salts": {},
                "xavier_prompts": {},
                "xavier_writes": {},
                "task": None,
            }

        return MLXBatchModel._batch_generators[key]

    def _scoped_prompt_cache_key(self, cache_salt=None):
        scope = cache_scope(cache_salt)
        return (
            self._prompt_cache_model_key
            if scope is None
            else (self._prompt_cache_model_key, scope)
        )

    def resident_prefix(self, tokens: List[int], salt: Optional[str]) -> int:
        # Optional read-only lookup on the batch loop. fetch_nearest_cache
        # would copy KV buffers for every waiter before admission.
        trie = getattr(self._prompt_cache, "_trie", None)
        if trie is None or len(tokens) < 2:
            return 0
        try:
            key = self._scoped_prompt_cache_key(salt)
            match = trie.search(key, tokens)
            shorter = len(match.shorter or ())
            candidate = match.exact or match.longer
            common = len(tokens) if match.exact is not None else match.common_prefix
            if candidate is not None and common > shorter:
                from mlx_lm.models.cache import can_trim_prompt_cache

                if can_trim_prompt_cache(trie.get(key, candidate).prompt_cache):
                    return min(len(tokens) - 1, common)
            return shorter
        except Exception:
            # Older mlx-lm layouts lack a non-copying lookup.
            logger.debug("MLX cache residency unavailable", exc_info=True)
            return 0

    def _fetch_prompt_cache(
        self, prompt_tokens: List[int], cache_salt: Optional[str] = None
    ) -> Tuple[Optional[List[Any]], List[int], int]:
        if self._prompt_cache is None or len(prompt_tokens) < 2:
            return None, prompt_tokens, 0

        cache, remaining_tokens = self._prompt_cache.fetch_nearest_cache(
            self._scoped_prompt_cache_key(cache_salt), prompt_tokens
        )
        if cache is None:
            return None, prompt_tokens, 0

        cached_token_count = len(prompt_tokens) - len(remaining_tokens)
        if not remaining_tokens:
            from mlx_lm.models.cache import trim_prompt_cache

            if trim_prompt_cache(cache, 1) != 1:
                return None, prompt_tokens, 0
            cached_token_count -= 1
            remaining_tokens = prompt_tokens[-1:]

        logger.debug(
            "MLX batch prompt cache hit: reused %d of %d tokens",
            cached_token_count,
            len(prompt_tokens),
        )
        return cache, remaining_tokens, cached_token_count

    def _insert_request(
        self,
        batch_generator: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        prompt_cache_prefix_len: Optional[int],
        external_cache=None,
        cache_salt: Optional[str] = None,
        logits_processors: Optional[List[Any]] = None,
    ) -> Tuple[int, int, Optional[int]]:
        if not self._is_new_mlx_lm():
            old_kwargs: Dict[str, Any] = {"max_tokens": max_tokens}
            if logits_processors:
                old_kwargs["logits_processors"] = [logits_processors]
            request_ids = batch_generator.insert([prompt_tokens], **old_kwargs)
            return request_ids[0], 0, None

        if external_cache is not None and external_cache[0] is not None:
            cache, cached_token_count = external_cache
            remaining_tokens = prompt_tokens[cached_token_count:]
        else:
            cache, remaining_tokens, cached_token_count = self._fetch_prompt_cache(
                prompt_tokens,
                **({"cache_salt": cache_salt} if cache_salt is not None else {}),
            )
        insert_kwargs: Dict[str, Any] = {"max_tokens": [max_tokens]}
        if logits_processors:
            # The generator is shared by every request with the same sampler,
            # so penalties are per-request processors of this sequence only.
            insert_kwargs["logits_processors"] = [logits_processors]
        if cache is not None:
            insert_kwargs.update(
                caches=[cache],
                all_tokens=[prompt_tokens[:cached_token_count]],
            )

        cache_boundary = None
        if (
            prompt_cache_prefix_len is not None
            and cached_token_count < prompt_cache_prefix_len < len(prompt_tokens)
        ):
            uncached_prefix_len = prompt_cache_prefix_len - cached_token_count
            segments = [
                remaining_tokens[:uncached_prefix_len],
                remaining_tokens[uncached_prefix_len:],
            ]
            request_ids = batch_generator.insert_segments([segments], **insert_kwargs)
            cache_boundary = prompt_cache_prefix_len
        else:
            request_ids = batch_generator.insert([remaining_tokens], **insert_kwargs)
        return request_ids[0], cached_token_count, cache_boundary

    def _store_segment_prompt_caches(
        self, batch_generator: Any, prompt_results: List[Any], gen_dict: Dict[str, Any]
    ) -> None:
        if self._prompt_cache is None:
            return

        for result in prompt_results:
            cache_boundary = gen_dict["cache_boundaries"].get(result.uid)
            if cache_boundary is None or not result.end_of_segment:
                continue

            extracted = batch_generator.extract_cache([result.uid]).get(result.uid)
            if extracted is None:
                continue
            prompt_cache, cached_tokens = extracted
            if len(cached_tokens) != cache_boundary:
                continue

            salt = gen_dict.get("cache_salts", {}).get(result.uid)
            if getattr(self, "_xavier", None) is not None:
                prompt_cache = self._xavier.track_prefix(
                    prompt_cache, cached_tokens, salt
                )
            self._prompt_cache.insert_cache(
                self._scoped_prompt_cache_key(salt),
                list(cached_tokens),
                prompt_cache,
                cache_type="system",
            )
            gen_dict["cache_boundaries"].pop(result.uid, None)
            logger.debug(
                "Stored MLX batch prompt cache with %d tokens; cached sequences: %d",
                len(cached_tokens),
                len(self._prompt_cache),
            )

    def _ensure_background_worker(self, gen_dict):
        """Ensure background worker is running for this generator."""
        if gen_dict["task"] is None:
            loop = asyncio.get_event_loop()
            gen_dict["task"] = loop.create_task(self._background_worker(gen_dict))

    def _store_xavier_prompt_caches(self, batch_generator, prompt_results, gen_dict):
        if getattr(self, "_xavier", None) is None:
            return
        prompts = gen_dict["xavier_prompts"]
        for result in prompt_results:
            if not result.end_of_prompt or result.uid not in prompts:
                continue
            tokens, cached_tokens = prompts.pop(result.uid)
            try:
                extracted = batch_generator.extract_cache([result.uid]).get(result.uid)
                if extracted is not None:
                    cache, _ = extracted
                    gen_dict["xavier_writes"][result.uid] = self._xavier.publish(
                        cache,
                        tokens[:-1],
                        cached_tokens,
                        **(
                            {"cache_salt": gen_dict["cache_salts"][result.uid]}
                            if gen_dict.get("cache_salts", {}).get(result.uid)
                            is not None
                            else {}
                        ),
                    )
            except Exception:
                logger.warning("MLX Xavier prefix publication failed", exc_info=True)

    async def _background_worker(self, gen_dict):
        """Background worker that continuously calls next() and distributes results."""
        key = f"temp={gen_dict['generator'].sampler}"
        logger.info(f"Starting BatchGenerator background worker for {key}")
        batch_generator = gen_dict["generator"]

        while True:
            try:
                # Get next batch of results for ALL active requests
                # Use different API based on mlx-lm version
                if MLXBatchModel._is_new_mlx_lm():
                    # Use next() so stable prompt segment boundaries are visible.
                    prompt_results, batch_results = batch_generator.next()
                    self._store_segment_prompt_caches(
                        batch_generator, prompt_results, gen_dict
                    )
                    self._store_xavier_prompt_caches(
                        batch_generator, prompt_results, gen_dict
                    )
                else:
                    # Old API (mlx-lm < 0.31.2): use next() and unpack
                    batch_results = batch_generator.next()

                if not batch_results and (
                    not MLXBatchModel._is_new_mlx_lm() or not prompt_results
                ):
                    # No active requests, sleep briefly
                    await asyncio.sleep(0.001)
                    continue

                # Distribute results to respective request queues
                async with MLXBatchModel._get_lock():
                    for result in batch_results:
                        if result.uid in gen_dict["queues"]:
                            queue = gen_dict["queues"][result.uid]
                            # Put result in queue
                            try:
                                queue.put_nowait(result)
                            except asyncio.QueueFull:
                                logger.warning(f"Queue full for uid {result.uid}")
                        else:
                            # Queue not ready yet, cache the result
                            if result.uid not in gen_dict["pending"]:
                                gen_dict["pending"][result.uid] = []
                            gen_dict["pending"][result.uid].append(result)
                            logger.debug(
                                f"Cached result for uid {result.uid}, queue not ready yet"
                            )

                        # Remove from active requests if finished
                        if result.finish_reason is not None:
                            if result.uid in gen_dict["active"]:
                                gen_dict["active"].remove(result.uid)
                                logger.debug(
                                    f"Request {result.uid} finished, removed from active set"
                                )

                # Small delay to prevent busy waiting
                await asyncio.sleep(0.0001)

            except Exception as e:
                logger.error(f"Error in background worker: {e}", exc_info=True)
                await asyncio.sleep(0.01)

    async def generate_stream(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        request_id: Optional[str] = None,
        skip_special_tokens: bool = True,
        prompt_cache_prefix_len: Optional[int] = None,
        prepared_cache=None,
        prompt_token_ids: Optional[List[int]] = None,
        cache_salt: Optional[str] = None,
        stop: Optional[Union[str, List[str]]] = None,
        repetition_penalty: Optional[float] = None,
        repetition_context_size: Optional[int] = 20,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        stop_token_ids: Optional[Union[int, List[int]]] = None,
        observe_prefill: Optional[Callable[..., None]] = None,
    ) -> AsyncGenerator[CompletionChunk, None]:
        """Async stream generate method using BatchGenerator."""
        # Get or create generator for this sampling configuration
        gen_dict = self._get_or_create_generator(temperature, top_p, top_k)
        batch_generator = gen_dict["generator"]

        # Ensure background worker is running for this generator
        self._ensure_background_worker(gen_dict)

        # Prepare request
        assert MLXBatchModel._tokenizer_ref is not None
        tokenizer = MLXBatchModel._tokenizer_ref
        prompt_tokens = (
            prompt_token_ids
            if prompt_token_ids is not None
            else tokenizer.encode(prompt)
        )
        input_echo_len = len(prompt_tokens)

        # Create queue first
        queue: asyncio.Queue = asyncio.Queue()

        validate_cache_salt(cache_salt)
        external_cache = prepared_cache
        insert_args = (
            batch_generator,
            prompt_tokens,
            max_tokens,
            prompt_cache_prefix_len,
        )
        insert_options = {}
        if external_cache is not None:
            insert_options["external_cache"] = external_cache
        if cache_salt is not None:
            insert_options["cache_salt"] = cache_salt
        if repetition_penalty or presence_penalty or frequency_penalty:
            from mlx_lm.sample_utils import make_logits_processors

            # Same window as the serial path: 0 means the whole history there
            # (tokens[-0:]), so only a missing size falls back to the default.
            insert_options["logits_processors"] = make_logits_processors(
                repetition_penalty=repetition_penalty,
                repetition_context_size=(
                    20 if repetition_context_size is None else repetition_context_size
                ),
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
        if isinstance(stop_token_ids, int):
            stop_token_ids = [stop_token_ids]
        request_stop_ids = set(stop_token_ids or [])
        # Acquire before native insertion: cancellation while waiting must not
        # leave an unregistered native UID outside the cleanup owner.
        async with MLXBatchModel._get_lock():
            inserted_uid, cached_prompt_tokens, cache_boundary = self._insert_request(
                *insert_args, **insert_options
            )
            if cache_salt is not None:
                gen_dict.setdefault("cache_salts", {})[inserted_uid] = cache_salt
            remote_cached_tokens = (
                external_cache[1] if external_cache is not None else 0
            )
            if (
                getattr(self, "_xavier", None) is not None
                and remote_cached_tokens < input_echo_len - 1
            ):
                gen_dict["xavier_prompts"][inserted_uid] = (
                    prompt_tokens,
                    remote_cached_tokens,
                )
            if cache_boundary is not None:
                gen_dict["cache_boundaries"][inserted_uid] = cache_boundary

            logger.debug(
                "Inserted request %s into batch (temp=%s, top_p=%s, top_k=%s)",
                inserted_uid,
                temperature,
                top_p,
                top_k,
            )

            gen_dict["active"].add(inserted_uid)
            gen_dict["queues"][inserted_uid] = queue

            # Check if there are any pending results (early results that arrived before queue was ready)
            if inserted_uid in gen_dict["pending"]:
                logger.debug(
                    f"Found {len(gen_dict['pending'][inserted_uid])} pending results for uid {inserted_uid}"
                )
                for result in gen_dict["pending"][inserted_uid]:
                    try:
                        queue.put_nowait(result)
                    except asyncio.QueueFull:
                        logger.warning(
                            f"Queue full for uid {inserted_uid} while adding pending results"
                        )
                del gen_dict["pending"][inserted_uid]

        try:
            chunk_id = str(uuid.uuid4())
            token_count = 0
            stop_buffer = _StopStringBuffer(stop)
            finished = False
            removed = False
            stop_token_hit = False
            detokenizer = _BatchDetokenizer(tokenizer, skip_special_tokens)

            # Wait for results from background worker
            while True:
                try:
                    # Wait for result with short timeout (so we can check if request is still active)
                    result = await asyncio.wait_for(queue.get(), timeout=0.5)
                    finished = result.finish_reason is not None
                    if observe_prefill is not None and (
                        result.token is not None or finished
                    ):
                        observe_prefill(input_echo_len, cached_prompt_tokens)
                        observe_prefill = None

                    token_text = ""
                    if result.token is not None:
                        token_count += 1
                        if result.token in request_stop_ids:
                            # A request stop token ends the output without
                            # being part of it, as on the non-batched path.
                            stop_token_hit = True
                        else:
                            token_text = detokenizer.append(result.token)
                    if finished or stop_token_hit:
                        token_text += detokenizer.finalize()

                    if result.token is not None or token_text:
                        token_text = stop_buffer.append(token_text)
                        if (stop_buffer.stopped or stop_token_hit) and not finished:
                            async with MLXBatchModel._get_lock():
                                batch_generator.remove([inserted_uid])
                                gen_dict["active"].discard(inserted_uid)
                            removed = True

                        # Generate completion chunk
                        completion_chunk = generate_completion_chunk(
                            chunk_text=token_text,
                            finish_reason=None,
                            chunk_id=chunk_id,
                            model_uid=None,
                            prompt_tokens=input_echo_len,
                            completion_tokens=token_count,
                            total_tokens=input_echo_len + token_count,
                        )
                        completion_chunk["usage"]["prompt_tokens_details"] = {
                            "cached_tokens": cached_prompt_tokens
                        }
                        yield completion_chunk

                    # Check if generation is finished
                    if finished or stop_buffer.stopped or stop_token_hit:
                        # Generate final chunk with finish reason
                        finish_reason = (
                            "length"
                            if not stop_buffer.stopped
                            and not stop_token_hit
                            and result.finish_reason == "length"
                            else "stop"
                        )
                        # Flush content through chat/reasoning parsing before
                        # emitting the empty terminal chunk, without new tokens.
                        for text, reason in (
                            (stop_buffer.flush(), None),
                            ("", finish_reason),
                        ):
                            if not text and reason is None:
                                continue
                            completion_chunk = generate_completion_chunk(
                                chunk_text=text,
                                finish_reason=reason,
                                chunk_id=chunk_id,
                                model_uid=None,
                                prompt_tokens=input_echo_len,
                                completion_tokens=token_count,
                                total_tokens=input_echo_len + token_count,
                            )
                            completion_chunk["usage"]["prompt_tokens_details"] = {
                                "cached_tokens": cached_prompt_tokens
                            }
                            yield completion_chunk
                        logger.debug(
                            f"Request {inserted_uid} finished with {finish_reason}"
                        )
                        return

                except asyncio.TimeoutError:
                    # Check if request is still in active set
                    async with MLXBatchModel._get_lock():
                        is_active = inserted_uid in gen_dict["active"]

                    if not is_active:
                        # Request has finished (removed from active set by background worker)
                        logger.debug(
                            f"Request {inserted_uid} is no longer active, finishing"
                        )
                        return
                    # Otherwise, continue waiting (request is still being processed)

        except Exception as e:
            logger.error(f"Error in generate_stream for request: {e}", exc_info=True)
            # Generate error chunk
            completion_chunk = generate_completion_chunk(
                chunk_text="",
                finish_reason="error",
                chunk_id=chunk_id,
                model_uid=None,
                prompt_tokens=input_echo_len,
                completion_tokens=token_count,
                total_tokens=input_echo_len + token_count,
            )
            completion_chunk["usage"]["prompt_tokens_details"] = {
                "cached_tokens": cached_prompt_tokens
            }
            yield completion_chunk
        finally:

            async def cleanup():
                # Clean up queue using the correct uid.
                async with MLXBatchModel._get_lock():
                    if not removed and (
                        not finished or getattr(self, "_xavier", None) is not None
                    ):
                        batch_generator.remove([inserted_uid])
                    if inserted_uid in gen_dict["queues"]:
                        del gen_dict["queues"][inserted_uid]
                        logger.debug(f"Cleaned up queue for uid {inserted_uid}")
                    if inserted_uid in gen_dict["pending"]:
                        del gen_dict["pending"][inserted_uid]
                    if inserted_uid in gen_dict["active"]:
                        gen_dict["active"].remove(inserted_uid)
                    gen_dict["cache_boundaries"].pop(inserted_uid, None)
                    gen_dict.get("cache_salts", {}).pop(inserted_uid, None)
                    if getattr(self, "_xavier", None) is not None:
                        gen_dict["xavier_prompts"].pop(inserted_uid, None)
                if getattr(self, "_xavier", None) is not None:
                    write = gen_dict["xavier_writes"].pop(inserted_uid, None)
                    await self._xavier.flush([write] if write is not None else [])

            await _await_mlx_cleanup(asyncio.create_task(cleanup()))

    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stream: bool = False,
        skip_special_tokens: bool = True,
        prompt_cache_prefix_len: Optional[int] = None,
        prepared_cache=None,
        prompt_token_ids: Optional[List[int]] = None,
        cache_salt: Optional[str] = None,
        stop: Optional[Union[str, List[str]]] = None,
        repetition_penalty: Optional[float] = None,
        repetition_context_size: Optional[int] = 20,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        stop_token_ids: Optional[Union[int, List[int]]] = None,
        observe_prefill: Optional[Callable[..., None]] = None,
    ) -> Tuple[str, CompletionUsage, str]:
        """Async generate method using BatchGenerator."""
        # Non-streaming: collect all tokens
        result_text = ""
        finish_reason = "stop"
        usage = CompletionUsage(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            prompt_tokens_details={"cached_tokens": 0},
        )
        async for chunk in self.generate_stream(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            request_id=None,
            observe_prefill=observe_prefill,
            skip_special_tokens=skip_special_tokens,
            prompt_cache_prefix_len=prompt_cache_prefix_len,
            prepared_cache=prepared_cache,
            prompt_token_ids=prompt_token_ids,
            stop=stop,
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            stop_token_ids=stop_token_ids,
            **({"cache_salt": cache_salt} if cache_salt is not None else {}),
        ):
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            if chunk.get("choices") and len(chunk["choices"]) > 0:
                choice = chunk["choices"][0]
                result_text += choice.get("text", "")
                finish_reason = choice.get("finish_reason") or finish_reason
        return result_text, usage, finish_reason


class MLXModelConfig(TypedDict, total=False):
    prefill_admission: Union[bool, Dict[str, int]]
    _xinference_auto_yarn: Dict[str, Any]
    _xavier_cache_config: dict
    revision: Optional[str]
    max_gpu_memory: str
    trust_remote_code: bool
    context_length: Optional[int]
    reasoning_content: bool
    enable_thinking: bool
    # distributed
    address: Optional[str]
    shard: Optional[int]
    n_worker: Optional[int]
    # batch configuration
    allow_batch: bool
    batch_size: int
    prompt_cache_size: int
    prompt_cache_bytes: Optional[int]
    # speculative decoding, currently only the MLX vision engine consumes them.
    # ``draft_model_path`` is resolved by ``create_llm_model_instance`` from the
    # spec's ``draft_model_id`` when ``enable_mtp`` is passed at launch time.
    draft_model_path: Optional[str]
    num_speculative_tokens: Optional[int]


class MLXGenerateConfig(TypedDict, total=False):
    cache_salt: Optional[str]
    _pd_kv_transfer_params: dict
    max_tokens: int
    temperature: float
    repetition_penalty: Optional[float]
    repetition_context_size: Optional[float]
    presence_penalty: Optional[float]
    frequency_penalty: Optional[float]
    top_p: float
    top_k: int
    logit_bias: Optional[Dict[int, float]]
    stop: Optional[Union[str, List[str]]]
    stop_token_ids: Optional[Union[int, List[int]]]
    stream: bool
    stream_options: Optional[Union[dict, None]]
    tools: Optional[List[Dict]]
    lora_name: Optional[str]
    prompt_cache_prefix_len: Optional[int]
    _anthropic_cache_ttl: int
    _anthropic_cache_created_tokens: int
    _anthropic_cache_creation: Dict[str, int]
    _anthropic_cache_control: Dict[str, Any]
    _mlx_cache_boundaries: List[Tuple[int, int]]
    _mlx_prompt_cache: Any
    _mlx_structured_thinking: bool
    _mlx_thinking_budget: int
    response_format: Dict[str, Any]
    parallel_tool_calls: bool
    tool_choice: Any
    chat_template_kwargs: Dict[str, Any]
    _require_structured_output: bool


class _TokenizedPrompt(str):
    """Keep token IDs local to one rendered text prompt, outside request options."""

    tokens: List[int]

    def __new__(cls, text: str, tokens: List[int]) -> "_TokenizedPrompt":
        prompt = super().__new__(cls, text)
        prompt.tokens = tokens
        return prompt


def _prompt_cache_key(
    model: Any, lora_name: Optional[str], salt: Optional[str]
) -> Tuple[Any, ...]:
    key = (model, lora_name)
    return key if salt is None else (*key, cache_scope(salt))


@dataclass
class PromptCache:
    cache: List[Any] = field(default_factory=list)
    model_key: Tuple[Any, ...] = ("", None)
    tokens: List[int] = field(default_factory=list)

    def matches(self, key: Tuple[Any, ...], prompt: List[int]) -> bool:
        return (
            self.model_key == key
            and len(self.tokens) < len(prompt)
            and self.tokens == prompt[: len(self.tokens)]
        )


class _CachedTextVisionModel:
    """Keep text rotary offsets when older mlx-vlm resets embedding state."""

    def __init__(self, model: Any):
        self._model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def get_input_embeddings(self, *args, **kwargs):
        result = self._model.get_input_embeddings(*args, **kwargs)
        import mlx.core as mx

        self._model.language_model._position_ids = None
        self._model.language_model._rope_deltas = mx.array(0)
        return result


class MLXModel(PrefillMixin, LLM, ChatModelMixin):
    replica_autoscaling = "native"
    _cancel_async_request_on_abort = True

    def get_request_priority_capacity(
        self, generate_config: Optional[Dict] = None
    ) -> int:
        if getattr(self, "_batch_model", None) is None:
            return 1
        if generate_config is not None:
            config = generate_config
            try:
                context = (
                    self._get_chat_template_kwargs_from_generate_config(config) or {}
                )
            except TypeError:
                # Completions ignore chat-only options; defer their validation to chat.
                return 1
            if (
                normalize_response_format(config.get("response_format"))
                or is_forced_tool_choice(config)
                or config.get("_mlx_thinking_budget") is not None
                or context.get("thinking_budget") is not None
                or config.get("_mlx_cache_boundaries")
                # Chat resolves these checkpoints after rendering the prompt.
                or config.get("_anthropic_cache_control")
            ):
                return 1
        return self._model_config.get("batch_size", 4)

    supports_cache_salt = True
    supports_tool_controls = True
    supports_shared_prefix_budget = False
    sampling_features: frozenset[InferenceFeature] = frozenset({"text_response_format"})
    _rank_to_addresses: Optional[Dict[int, str]]
    _context_length_limit: Optional[int] = None
    allow_batch: bool = False

    def get_inference_capabilities(self) -> set[InferenceFeature]:
        features = super().get_inference_capabilities()
        if getattr(self, "_xavier", None) is None:
            features.add("response_format")
            if "tools" in features:
                features.add("forced_tool_choice")
        elif not self.supports_shared_prefix_budget:
            features.discard("thinking_budget")
        return features

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        model_config: Optional[MLXModelConfig] = None,
        peft_model: Optional[List[LoRA]] = None,
    ):
        LLM.__init__(self, model_uid, model_family, model_path)
        ChatModelMixin.__init__(self)
        self._use_fast_tokenizer = True
        self._model_config: MLXModelConfig = self._sanitize_model_config(model_config)
        if isinstance(self, MLXVisionModel):
            # mlx-vlm uses synchronous generation outside the text batcher.
            cast(dict, self._model_config).pop("prefill_admission", None)
        else:
            self._init_prefill(cast(dict, self._model_config))
        self._auto_yarn_parameters = self._model_config.pop(
            "_xinference_auto_yarn", None
        )
        self._context_length_limit = self._model_config.get("context_length")
        self._context_length: Optional[int] = None
        # for distributed
        assert model_config is not None
        self._address = model_config.pop("address", None)
        self._n_worker = model_config.pop("n_worker", 1)
        self._shard = model_config.pop("shard", 0)
        self._driver_info = model_config.pop("driver_info", None)  # type: ignore
        self._rank_to_addresses = None
        self._loading_thread = None
        self._loading_error = None
        self._all_worker_started = asyncio.Event()
        self._max_kv_size = None
        self._prompt_cache: Optional[PromptCache] = None
        self._model_generation_config: Dict[str, Any] = {}
        if peft_model is not None:
            raise ValueError("MLX engine has not supported lora yet")
        # used to call async
        self._loop = None
        self._batch_model = None
        self._fallback_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._fallback_lock: Optional[asyncio.Lock] = None
        self._fallback_active = False
        self._fallback_stopping = False
        self._xavier_config = self._model_config.pop("_xavier_cache_config", None)
        self._xavier = None

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        # loop will be passed into ModelWrapper,
        # to call aynsc method with asyncio.run_coroutine_threadsafe
        self._loop = loop  # type: ignore

    def _cleanup_memory(self):
        import gc

        import mlx.core as mx

        # mandatory recycling
        gc.collect()
        # clear the MLX cache
        mx.clear_cache()

    @property
    def driver_info(self) -> Optional[dict]:
        return self._driver_info

    def set_shard_info(self, shard: int, address: str):
        # set shard info to rank 0
        if self._rank_to_addresses is None:
            self._rank_to_addresses = {}
        self._rank_to_addresses[shard] = address
        if len(self._rank_to_addresses) == self._n_worker:
            self._all_worker_started.set()

    async def get_rank_addresses(self) -> Optional[Dict[int, str]]:
        await self._all_worker_started.wait()
        return self._rank_to_addresses

    def _sanitize_model_config(
        self, model_config: Optional[MLXModelConfig]
    ) -> MLXModelConfig:
        if model_config is None:
            model_config = MLXModelConfig()
        model_config.setdefault("revision", self.model_spec.model_revision)
        if not (
            isinstance(self, MLXVisionModel)
            and self.model_family.has_architecture(QWEN4_MOE_ARCHITECTURE)
        ):
            model_config["trust_remote_code"] = (
                bool(
                    model_config.get("trust_remote_code", XINFERENCE_TRUST_REMOTE_CODE)
                )
                and XINFERENCE_TRUST_REMOTE_CODE
            )
        model_config.setdefault("reasoning_content", False)
        model_config.setdefault("enable_thinking", False)
        return model_config

    def set_xavier_config(self, config: dict) -> None:
        if (
            not config.get("native_scale_in")
            or config.get("autoscaling_lmcache")
            or self._xavier_config is not None
            or isinstance(self, MLXVisionModel)
        ):
            raise ValueError("MLX replica handoff requires native Xavier text replicas")
        self._xavier_config = dict(config["cpu_prefix_cache"], native_scale_in=True)

    async def preserve_replica_prefix_cache(self, lease: str) -> None:
        if self._batch_model is None or self._xavier is None:
            raise RuntimeError("MLX Xavier replica cache is unavailable")
        await asyncio.wait_for(
            self._xavier.preserve(lease, self._batch_model._prompt_cache), timeout=110
        )

    def enable_engine_load_reporting(self) -> None:
        if (self._n_worker or 1) != 1 or (
            self._xavier_config is not None
            and not self._xavier_config.get("native_scale_in")
        ):
            raise ValueError("MLX replica autoscaling requires ordinary replicas")

    def get_engine_load(self) -> EngineLoad:
        batch_model = self._batch_model
        # MLX tracks live batch UIDs without a version-independent waiting
        # split. Count them as owned work and let admission pressure drive scale-up.
        active = 0
        if batch_model is not None:
            active = sum(
                len(batch["active"]) for batch in batch_model._batch_generators.values()
            )
        return EngineLoad(
            running=active + int(getattr(self, "_fallback_active", False))
        )

    def _sanitize_generate_config(
        self,
        generate_config: Optional[MLXGenerateConfig],
    ) -> MLXGenerateConfig:
        if generate_config is None:
            generate_config = MLXGenerateConfig()

        validate_cache_salt(generate_config.get("cache_salt"))
        if not normalize_response_format(generate_config.get("response_format")):
            generate_config.pop("response_format", None)
        model_defaults = self._model_generation_config
        generate_config.setdefault(
            "temperature", model_defaults.get("temperature", 0.0)
        )
        generate_config.setdefault("logit_bias", None)
        generate_config.setdefault("repetition_penalty", None)
        generate_config.setdefault("repetition_context_size", 20)
        generate_config.setdefault("top_p", model_defaults.get("top_p", 1.0))
        generate_config.setdefault("top_k", model_defaults.get("top_k", 0))
        top_k = generate_config.get("top_k")
        generate_config["top_k"] = int(top_k) if top_k is not None else 0

        max_tokens = max_tokens_field.default or XINFERENCE_MAX_TOKENS
        if not generate_config.get("max_tokens") and max_tokens:
            generate_config["max_tokens"] = max_tokens  # type: ignore
        # An empty stop matches every output at offset zero and blocks family fallback.
        stop = generate_config.get("stop")
        if isinstance(stop, (str, list)):
            generate_config["stop"] = strip_empty_stop_strings(stop)  # type: ignore
        return generate_config

    def prepare_reasoning_request(self, config: Dict) -> Dict:
        config = super().prepare_reasoning_request(config)
        if config.get("_mlx_thinking_budget") is not None:
            if getattr(self, "_xavier", None) is not None:
                raise NotImplementedError(
                    "MLX Xavier models do not support thinking budgets"
                )
            if (
                isinstance(self, MLXVisionModel)
                and "logits_processors"
                not in inspect.signature(
                    _ensure_mlx_vlm_thread_local_stream().generate_step
                ).parameters
            ):
                raise NotImplementedError(
                    "Installed mlx-vlm does not support thinking budgets"
                )
        return config

    def prepare_anthropic_request(
        self, messages: List[Dict], config: Dict
    ) -> Dict[str, Any]:
        _, normalized = self._prepare_chat_controls(config, anthropic=True)
        config = dict(normalized)
        if (
            config.get("response_format")
            or is_forced_tool_choice(config)
            or config.get("_mlx_thinking_budget") is not None
        ):
            if getattr(self, "_xavier", None) is not None:
                raise NotImplementedError(
                    "MLX Xavier models do not support constrained output or thinking budgets"
                )
            from .structured import JSONLogitsProcessor, json_schema

            checked = config
            if is_forced_tool_choice(config):
                _, checked, _ = prepare_forced_tools(messages, config)
            if checked.get("response_format"):
                JSONLogitsProcessor(
                    self._tokenizer, json_schema(checked["response_format"])
                )
            if (
                isinstance(self, MLXVisionModel)
                and "logits_processors"
                not in inspect.signature(
                    _ensure_mlx_vlm_thread_local_stream().generate_step
                ).parameters
            ):
                raise NotImplementedError(
                    "Installed mlx-vlm does not support constrained decoding"
                )
            context = config["chat_template_kwargs"]
            if (
                is_forced_tool_choice(config)
                and context.get("thinking_budget") is not None
            ):
                raise ValueError(
                    "Forced tool choice is incompatible with manual thinking"
                )
        return super().prepare_anthropic_request(messages, config)

    def _prepare_chat_controls(
        self, config: Optional[Union[MLXGenerateConfig, Dict]], anthropic: bool = False
    ) -> Tuple[bool, MLXGenerateConfig]:
        config = cast(MLXGenerateConfig, dict(config or {}))
        reasoning_parser = self.reasoning_parser
        is_qwen4 = QWEN4_MOE_ARCHITECTURE in (
            getattr(self.model_family, "architectures", None) or []
        )
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, None if is_qwen4 else reasoning_parser
            )
            or {}
        )
        if is_qwen4:
            context = qwen4_chat_context(
                context, bool(reasoning_parser and reasoning_parser.enable_thinking)
            )
        if anthropic:
            context["_anthropic_request"] = True
        if not normalize_response_format(config.get("response_format")):
            config.pop("response_format", None)
        elif not context.get("_anthropic_request"):
            context["enable_thinking"] = False
            if is_qwen4:
                context["reasoning_effort"] = "off"
        config["chat_template_kwargs"] = context
        self._apply_thinking_budget(cast(Dict[str, Any], config))
        if config.get("tool_choice") == "none":
            config.pop("tools", None)
        return config.get("parallel_tool_calls", True), config

    def _prepare_reasoning_prompt(
        self, prompt: str, config: Union[MLXGenerateConfig, Dict]
    ) -> str:
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, self.reasoning_parser
            )
            or {}
        )
        parser = self.reasoning_parser
        if not (
            context.get("enable_thinking")
            and parser
            and (
                config.get("response_format")
                or config.get("_mlx_thinking_budget") is not None
            )
        ):
            return prompt
        start, end = parser.reasoning_start_tag, parser.reasoning_end_tag
        if start and end and start.startswith("<") and end.startswith("<"):
            if prompt.rfind(start) <= prompt.rfind(end):
                prompt += start if start.endswith("\n") else start + "\n"
        return prompt

    def _apply_thinking_budget(self, config: Dict) -> None:
        if (config.get("_pd_kv_transfer_params") or {}).get("do_remote_decode"):
            # Prefill uses the same prompt but generates only a handoff token.
            config.pop("_mlx_thinking_budget", None)
            return
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, self.reasoning_parser
            )
            or {}
        )
        budget = context.get("thinking_budget")
        # 0 is a template-level budget (Seed-OSS), never an engine budget.
        if not budget or not context.get("enable_thinking"):
            return
        parser = self.reasoning_parser
        if parser is None or not (
            parser.reasoning_start_tag or parser.reasoning_end_tag
        ):
            return
        from .structured import ReasoningBudgetLogitsProcessor

        if not (parser.reasoning_start_tag or "").startswith("<"):
            raise NotImplementedError("MLX thinking budgets require reasoning markers")
        ReasoningBudgetLogitsProcessor(
            self._tokenizer, parser.reasoning_end_tag, budget
        )
        config["_mlx_thinking_budget"] = budget

    def _get_eos_token_ids(
        self, stop_token_ids: Optional[Union[int, List[int]]] = None
    ) -> List[int]:
        eos = getattr(self._tokenizer, "eos_token_ids", None)
        if eos is None:
            eos = [self._tokenizer.eos_token_id]
        result = {eos} if isinstance(eos, int) else set(eos)
        family_stop = getattr(
            getattr(self, "model_family", None), "stop_token_ids", None
        )
        for stops in (family_stop, stop_token_ids):
            if isinstance(stops, int):
                result.add(stops)
            elif stops:
                result.update(stops)
        return sorted(token for token in result if token is not None)

    def _structured_processor(self, config: MLXGenerateConfig) -> List[Any]:
        from .structured import (
            JSONLogitsProcessor,
            ReasoningBudgetLogitsProcessor,
            json_schema,
        )

        processors: List[Any] = []
        eos_token_ids = self._get_eos_token_ids(config.get("stop_token_ids"))
        budget = config.get("_mlx_thinking_budget")
        if budget is not None:
            parser = self.reasoning_parser
            if parser is None:
                raise NotImplementedError(
                    "MLX thinking budgets require a reasoning parser"
                )
            processors.append(
                ReasoningBudgetLogitsProcessor(
                    self._tokenizer, parser.reasoning_end_tag, budget, eos_token_ids
                )
            )
        if not config.get("response_format"):
            return processors
        end = None
        if config.get("_mlx_structured_thinking") and self.reasoning_parser:
            end = self.reasoning_parser.reasoning_end_tag
        return processors + [
            JSONLogitsProcessor(
                self._tokenizer,
                json_schema(config["response_format"]),
                end,
                eos_token_ids,
            )
        ]

    def count_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ) -> int:
        _, controls = self._prepare_chat_controls(generate_config)
        config = copy.deepcopy(dict(controls))
        if is_forced_tool_choice(config):
            messages, config, _ = prepare_forced_tools(messages, config)
        return super().count_tokens(messages, config)

    def _set_explicit_cache_boundaries(
        self,
        messages: List[Dict],
        prompt: str,
        template: str,
        tokenizer: Any,
        context: Dict,
        control: Optional[Dict],
        config: Optional[MLXGenerateConfig],
        full_prompt_tokens: Optional[List[int]] = None,
    ) -> None:
        if control is None or config is None:
            return
        boundaries: Dict[int, int] = {}
        prompt_tokens = (
            self._tokenizer.encode(prompt)
            if full_prompt_tokens is None
            else full_prompt_tokens
        )
        for checkpoint in control.get("breakpoints", [control]):
            length = self._get_reusable_prompt_prefix_len(
                messages,
                prompt,
                template,
                tokenizer,
                context.copy(),
                checkpoint,
                prompt_tokens,
            )
            if length is not None:
                boundaries[length] = max(boundaries.get(length, 0), checkpoint["ttl"])
        if boundaries:
            config["_mlx_cache_boundaries"] = sorted(boundaries.items())

    def _prepare_explicit_prompt_cache(
        self,
        tokens: List[int],
        boundaries: List[Tuple[int, int]],
        config: MLXGenerateConfig,
    ) -> Tuple[List[int], List[Any], int]:
        from .prompt_cache import TimedPromptCache

        started = time.monotonic()
        language_model = getattr(self._model, "language_model", self._model)
        model_key = _prompt_cache_key(
            id(language_model), config.get("lora_name"), config.get("cache_salt")
        )
        if getattr(self, "_explicit_cache_key", None) != model_key:
            self._explicit_cache_key = model_key
            self._explicit_cache = TimedPromptCache(
                max_size=max(
                    1,
                    self._model_config.get(
                        "prompt_cache_size", _DEFAULT_MLX_PROMPT_CACHE_SIZE
                    ),
                ),
                max_bytes=self._model_config.get("prompt_cache_bytes"),
            )
        cache, cached = self._explicit_cache.fetch(
            tokens, [end for end, _ttl in boundaries], dict(boundaries)
        )
        if cache is None:
            from mlx_lm.models.cache import make_prompt_cache

            cache = make_prompt_cache(language_model, self._max_kv_size)
        position = cached
        written = 0
        creation = {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}
        for boundary, ttl in boundaries:
            if boundary <= cached:
                continue
            import mlx.core as mx

            if hasattr(language_model, "_rope_deltas"):
                language_model._rope_deltas = mx.array(0) if position else None
                language_model._position_ids = None
            for start in range(position, boundary, 1024):
                language_model(
                    mx.array(tokens[start : min(start + 1024, boundary)])[None, :],
                    cache=cache,
                )
                mx.eval([entry.state for entry in cache])
            if self._explicit_cache.store(tokens[:boundary], cache, ttl, started):
                written += boundary - position
                creation[
                    (
                        "ephemeral_1h_input_tokens"
                        if ttl == 3600
                        else "ephemeral_5m_input_tokens"
                    )
                ] += (boundary - position)
            position = boundary
        config["_anthropic_cache_created_tokens"] = written
        config["_anthropic_cache_creation"] = creation
        return tokens[position:], cache, cached

    def _update_model_generation_config(self, config: Dict[str, Any]) -> None:
        nested_config = config.get("generation_config")
        model_defaults = (
            {key: value for key, value in nested_config.items() if value is not None}
            if isinstance(nested_config, dict)
            else {}
        )
        for key in ("temperature", "top_p", "top_k"):
            value = config.get(key)
            if value is not None:
                model_defaults[key] = value
        self._model_generation_config = model_defaults

    def _get_reusable_prompt_prefix_len(
        self,
        messages: List[Dict],
        full_prompt: str,
        chat_template: str,
        tokenizer: Any,
        context_kwargs: Dict[str, Any],
        cache_control: Optional[Dict[str, Any]] = None,
        full_prompt_tokens: Optional[List[int]] = None,
    ) -> Optional[int]:
        cache_tokenizer = self._tokenizer
        if cache_tokenizer is None or not messages:
            return None

        prefix_messages = copy.deepcopy(
            cache_control["messages"] if cache_control is not None else messages
        )
        if cache_control is not None and "tools" in cache_control:
            context_kwargs["tools"] = cache_control["tools"]
        if cache_control is not None:
            # A checkpoint ends at message content, before the next assistant
            # prefix; otherwise it cannot survive appending a conversation turn.
            context_kwargs["add_generation_prompt"] = False
        if cache_control is None:
            prefix_messages[-1]["content"] = ""
        elif not any(message.get("role") == "user" for message in prefix_messages):
            prefix_messages.append({"role": "user", "content": ""})
        try:
            prefix_prompt = self.get_full_context(
                prefix_messages,
                chat_template,
                tokenizer=tokenizer,
                **context_kwargs,
            )
            prefix_prompt = drop_repeated_bos(prefix_prompt, cache_tokenizer)
            prompt_tokens = (
                cache_tokenizer.encode(full_prompt)
                if full_prompt_tokens is None
                else full_prompt_tokens
            )
            prefix_tokens = (
                prompt_tokens
                if prefix_prompt == full_prompt
                else cache_tokenizer.encode(prefix_prompt)
            )
            prefix_len = 0
            for prompt_token, prefix_token in zip(prompt_tokens, prefix_tokens):
                if prompt_token != prefix_token:
                    break
                prefix_len += 1
            if cache_control is not None:
                prefix_len = min(prefix_len, len(prompt_tokens) - 1)
            if 0 < prefix_len < len(prompt_tokens):
                logger.debug(
                    "Reusable chat prompt prefix: %d of %d tokens",
                    prefix_len,
                    len(prompt_tokens),
                )
                return prefix_len
        except Exception:
            logger.debug(
                "Failed to calculate reusable chat prompt prefix",
                exc_info=True,
            )
        return None

    def _load_model(self, **kwargs):
        if self._model_config.pop("draft_model_path", None):
            self._model_config.pop("num_speculative_tokens", None)
            raise ValueError(
                "Speculative decoding is only supported by the MLX vision engine "
                "for now, e.g. gemma-4 with its `*-it-assistant` drafter."
            )
        with dependency_import_guard("mlx_lm"):
            import mlx.core as mx
            from mlx_lm import load

        tokenizer_config = dict(
            use_fast=self._use_fast_tokenizer,
            trust_remote_code=kwargs["trust_remote_code"],
            revision=kwargs["revision"],
        )
        logger.debug(
            "loading model with tokenizer config: %s, model config: %s",
            tokenizer_config,
            self._model_config,
        )

        cache_limit_gb = kwargs.get("cache_limit_gb", None)
        if cache_limit_gb:
            logger.debug(f"Setting cache limit to {cache_limit_gb} GB")
            mx.metal.set_cache_limit(cache_limit_gb * 1024 * 1024 * 1024)

        self._max_kv_size = kwargs.get("max_kv_size", None)
        self._prompt_cache = PromptCache()

        model, tokenizer = load(
            self.model_path,
            tokenizer_config=tokenizer_config,
            model_config=self._model_config,
        )
        if self._auto_yarn_parameters:
            from .yarn import apply_auto_yarn

            apply_auto_yarn(model, self._auto_yarn_parameters)
        if stop_token_ids := self.model_family.stop_token_ids:
            for stop_token_id in stop_token_ids:
                # mlx_lm's TokenizerWrapper used to expose ``add_eos_token``
                # as a method; newer versions removed it and HF tokenizers in
                # transformers>=5 expose ``add_eos_token`` as a bool attribute.
                # Fall back to extending the wrapper's eos token id set.
                add_eos = getattr(tokenizer, "add_eos_token", None)
                if callable(add_eos):
                    add_eos(stop_token_id)
                else:
                    eos_ids = getattr(tokenizer, "_eos_token_ids", None)
                    if eos_ids is None:
                        eos_ids = set()
                        try:
                            setattr(tokenizer, "_eos_token_ids", eos_ids)
                        except Exception:
                            pass
                    try:
                        if isinstance(eos_ids, set):
                            eos_ids.add(stop_token_id)
                        elif isinstance(eos_ids, list):
                            if stop_token_id not in eos_ids:
                                eos_ids.append(stop_token_id)
                        else:
                            logger.warning(
                                "Unsupported type %s for tokenizer._eos_token_ids; "
                                "stop token %s was not registered.",
                                type(eos_ids).__name__,
                                stop_token_id,
                            )
                    except Exception:
                        logger.warning(
                            "Failed to register stop token %s on tokenizer.",
                            stop_token_id,
                            exc_info=True,
                        )

        # Store model and tokenizer for batch model creation later
        self._model = model
        self._tokenizer = tokenizer

        return model, tokenizer

    def _load_model_shard(self, **kwargs):
        with dependency_import_guard("mlx_lm"):
            import mlx.core as mx
            from mlx_lm.utils import load_model, load_tokenizer

        # Ensure some attributes correctly inited by model actor
        assert (
            self._loop is not None and self._rank_to_addresses is not None
        ), "Service not started correctly"

        tokenizer_config = dict(
            use_fast=self._use_fast_tokenizer,
            trust_remote_code=kwargs["trust_remote_code"],
            revision=kwargs["revision"],
        )
        logger.debug(
            "loading model with tokenizer config: %s, model config: %s, shard: %d, n_worker: %d",
            tokenizer_config,
            self._model_config,
            self._shard,
            self._n_worker,
        )

        cache_limit_gb = kwargs.get("cache_limit_gb", None)
        if cache_limit_gb:
            logger.debug(f"Setting cache limit to {cache_limit_gb} GB")
            mx.metal.set_cache_limit(cache_limit_gb * 1024 * 1024 * 1024)

        self._max_kv_size = kwargs.get("max_kv_size", None)
        self._prompt_cache = PromptCache()

        self._model, config = load_model(
            pathlib.Path(self.model_path),
            lazy=True,
            get_model_classes=self._get_classes,
        )
        if self._auto_yarn_parameters:
            from .yarn import apply_auto_yarn

            apply_auto_yarn(self._model, self._auto_yarn_parameters)
        model = self._model.model
        model.rank = self._shard
        model.world_size = self._n_worker
        model.model_uid = self.model_uid
        model.loop = self._loop
        model.address = self._address
        model.rank_to_addresses = self._rank_to_addresses

        # create actors and so forth
        model.prepare()
        # real load the partial weights
        model.partition_layers()
        mx.eval(model.parameters())

        self._tokenizer = load_tokenizer(
            pathlib.Path(self.model_path),
            tokenizer_config,
            eos_token_ids=config.get("eos_token_id", None),
        )

    @staticmethod
    def _get_classes(config: dict):
        """
        Retrieve the model and model args classes based on the configuration
        that supported distributed inference.

        Args:
            config (dict): The model configuration.

        Returns:
            A tuple containing the Model class and the ModelArgs class.
        """
        from mlx_lm.utils import MODEL_REMAPPING

        model_type = config["model_type"]
        model_type = MODEL_REMAPPING.get(model_type, model_type)
        arch_module = f"xinference.model.llm.mlx.distributed_models.{model_type}"
        try:
            arch = importlib.import_module(arch_module)
        except ImportError as exc:
            if isinstance(exc, ModuleNotFoundError) and exc.name == arch_module:
                msg = (
                    f"Model type {model_type} not supported for distributed inference."
                )
            else:
                msg = (
                    f"Failed to import distributed model type {model_type}: "
                    f"{type(exc).__name__}: {exc}"
                )
            logger.error(msg)
            raise ValueError(msg) from exc

        return arch.Model, arch.ModelArgs

    def load(self):
        reasoning_content = self._model_config.pop("reasoning_content")
        enable_thinking = self._model_config.pop("enable_thinking", True)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        self.prepare_parse_tool_calls()

        kwargs = {}
        kwargs["revision"] = self._model_config.get(
            "revision", self.model_spec.model_revision
        )
        kwargs["trust_remote_code"] = self._model_config.get("trust_remote_code")
        kwargs["cache_limit_gb"] = self._model_config.pop("cache_limit_gb", None)

        if self._n_worker <= 1:
            self._model, self._tokenizer = self._load_model(**kwargs)
        else:

            def _load():
                try:
                    if self._shard == 0:
                        self._driver_info = {"address": self._address}
                        self.set_shard_info(0, self._address)
                    else:
                        assert self._driver_info is not None
                        driver_address = self._driver_info["address"]

                        async def wait_for_all_shards():
                            model_ref = await xo.actor_ref(
                                address=driver_address, uid=self.raw_model_uid
                            )
                            # set shard info
                            await model_ref.set_shard_info(self._shard, self._address)
                            # wait for all shards
                            self._rank_to_addresses = (
                                await model_ref.get_rank_addresses()
                            )

                        asyncio.run_coroutine_threadsafe(
                            wait_for_all_shards(), self._loop
                        ).result()

                    self._load_model_shard(**kwargs)
                except Exception:
                    logger.exception("Loading mlx shard model failed")
                    self._loading_error = sys.exc_info()

            # distributed inference
            self._loading_thread = threading.Thread(target=_load)
            self._loading_thread.start()

    def wait_for_load(self):
        from mlx_lm.utils import load_config

        if self._loading_thread:
            self._loading_thread.join()
            if self._loading_error:
                _, err, tb = self._loading_error
                raise err.with_traceback(tb)

        # get context length
        config = load_config(Path(self.model_path))
        config.update(self._model_config)
        self._update_model_generation_config(config)
        self._context_length = get_context_length_from_config(
            config, context_length=self._model_config.get("context_length")
        )
        if self._xavier_config and (
            self._xavier_config.get("heterogeneous")
            or self._xavier_config.get("shared_prefix")
        ):
            self._context_length = (
                self._model_config.get("context_length") or self._context_length
            )
        if self._xavier_config is not None:
            from .xavier import configure_xavier

            self._xavier = configure_xavier(
                self._model,
                self.model_path,
                self._model_config,
                self._xavier_config,
                self._n_worker,
            )
            if not self.allow_batch:
                raise ValueError(
                    "MLX Xavier requires the continuous batching text engine"
                )
            assert self._loop is not None, "Service not started correctly"
            asyncio.run_coroutine_threadsafe(
                self._xavier.initialize(), self._loop
            ).result()

        # Update allow_batch based on distributed inference
        # Only enable continuous batching for non-distributed inference (single worker)
        n_worker = self._n_worker if self._n_worker is not None else 1
        if self.__class__.allow_batch and n_worker > 1:
            # Distributed inference: disable continuous batching
            self.allow_batch = False

        # Create MLXBatchModel for continuous batching after context length is available
        # Only enable continuous batching for non-distributed inference (single worker)
        if (
            self._batch_model is None
            and hasattr(self, "_model")
            and hasattr(self, "_tokenizer")
            and self.allow_batch  # Check instance-level allow_batch
        ):
            batch_size = self._model_config.get("batch_size", 4)
            prompt_cache_size = self._model_config.get(
                "prompt_cache_size", _DEFAULT_MLX_PROMPT_CACHE_SIZE
            )
            prompt_cache_bytes = self._model_config.get("prompt_cache_bytes")
            self._batch_model = MLXBatchModel(
                model=self._model,
                tokenizer=self._tokenizer,
                batch_size=batch_size,
                max_context_length=self._context_length,
                prompt_cache_size=prompt_cache_size,
                prompt_cache_bytes=prompt_cache_bytes,
                xavier=self._xavier,
            )
            # The actor's priority queue owns batch slots even while a long
            # prompt is waiting here. Leave room for a short request.
            self.limit_prefill_capacity(batch_size)

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("mlx_lm", "mlx_lm")
        if dep_check != True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if llm_spec.model_format not in ["mlx"]:
            return False, "MLX base engine only supports mlx format"
        if sys.platform != "darwin" or platform.processor() != "arm":
            return False, "MLX base engine only works on Apple silicon Macs"
        if "generate" not in llm_family.model_ability:
            return False, "MLX base engine requires generate ability"
        if "chat" in llm_family.model_ability or "vision" in llm_family.model_ability:
            return False, "MLX base engine does not handle chat or vision models"
        if getattr(llm_spec, "language_model_only", False):
            return False, "This MLX checkpoint requires mlx-vlm"
        return True

    def _get_prompt_cache(
        self,
        prompt,
        lora_name: Optional[str] = None,
        model: Any = None,
        cache_salt: Optional[str] = None,
    ):
        assert self._prompt_cache is not None
        cache_len = len(self._prompt_cache.tokens)
        model_key = _prompt_cache_key(self.model_path, lora_name, cache_salt)
        if not self._prompt_cache.matches(model_key, prompt):
            from mlx_lm.models.cache import make_prompt_cache

            self._prompt_cache.model_key = model_key
            self._prompt_cache.cache = make_prompt_cache(
                model or self._model, self._max_kv_size
            )
            self._prompt_cache.tokens = []
            logger.debug("Making new prompt cache for %s", self.model_uid)
        else:
            prompt = prompt[cache_len:]
            logger.debug("Cache hit for %s", self.model_uid)
        self._prompt_cache.tokens.extend(prompt)
        return prompt

    def _fallback_resident_prefix(
        self, tokens: List[int], config: MLXGenerateConfig
    ) -> int:
        # The serial worker may still be mutating KV and its token ledger.
        if self._fallback_active:
            return 0
        lora, salt = config.get("lora_name"), config.get("cache_salt")
        boundaries = config.get("_mlx_cache_boundaries")
        if boundaries:
            model = getattr(self._model, "language_model", self._model)
            key = _prompt_cache_key(id(model), lora, salt)
            if getattr(self, "_explicit_cache_key", None) != key:
                return 0
            return self._explicit_cache.resident_prefix(
                tokens, [end for end, _ in boundaries]
            )
        if (
            config.get("response_format")
            or config.get("_mlx_thinking_budget") is not None
        ):
            return 0
        cache = self._prompt_cache
        if cache is not None and cache.matches(
            _prompt_cache_key(self.model_path, lora, salt), tokens
        ):
            return len(cache.tokens)
        return 0

    def _generate_stream_inner(self, **kwargs):
        try:
            from mlx_lm.utils import (
                make_logits_processors,
                make_sampler,
                stream_generate,
            )
        except ImportError:
            # for mlx-lm >= 0.22.3
            from mlx_lm.generate import stream_generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

        sampler = make_sampler(
            temp=kwargs.pop("temperature"),
            top_p=kwargs.pop("top_p"),
            top_k=kwargs.pop("top_k"),
        )
        prompt_token_ids = kwargs.pop("prompt_token_ids")
        kwargs.pop("stop_token_ids", None)
        logits_processors = make_logits_processors(
            logit_bias=kwargs.pop("logits_bias", None),
            repetition_penalty=kwargs.pop("repetition_penalty"),
            repetition_context_size=kwargs.pop("repetition_context_size"),
            presence_penalty=kwargs.pop("presence_penalty", None),
            frequency_penalty=kwargs.pop("frequency_penalty", None),
        )
        logits_processors.extend(kwargs.pop("logits_processors", []))
        first_tokens = []
        try:
            for response in stream_generate(
                self._model,
                self._tokenizer,
                prompt_token_ids,
                sampler=sampler,
                logits_processors=logits_processors,
                **kwargs,
            ):
                if first_tokens is not None:
                    # mlx-lm flushes buffered text on EOS without decoding EOS.
                    reason = getattr(response, "finish_reason", None)
                    if reason != "stop":
                        first_tokens.append(response.token)
                    if first_tokens and (response.text or reason is not None):
                        # mlx-lm's BPE detokenizer drops the output's leading space.
                        decoded = self._tokenizer.decode(
                            first_tokens, clean_up_tokenization_spaces=False
                        )
                        if decoded == " " + response.text:
                            response.text = decoded
                        first_tokens = None
                yield response
        finally:
            # after completing the inference, clear the memory.
            self._cleanup_memory()

    def _get_max_tokens(self, input_length: int, max_tokens: Optional[int]) -> int:
        if self._context_length_limit is not None:
            remaining = self._context_length_limit - input_length
            if remaining <= 0:
                raise ContextLengthExceeded(
                    f"Prompt has {input_length} tokens, but context_length is "
                    f"{self._context_length_limit}; at least one output token is required."
                )
            return remaining if max_tokens is None else min(max_tokens, remaining)
        if max_tokens is not None:
            return max_tokens
        assert self._context_length is not None
        return self._context_length - input_length

    def _prepare_inputs(
        self, prompt: Union[str, Dict[str, Any]], kwargs
    ) -> Tuple[Any, int, int]:
        prompt_token_ids = (
            prompt.tokens
            if isinstance(prompt, _TokenizedPrompt)
            else self._tokenizer.encode(prompt)
        )
        input_echo_len = len(prompt_token_ids)
        if self._context_length_limit is not None:
            self._get_max_tokens(input_echo_len, kwargs.get("max_tokens"))
        if kwargs.get("_mlx_cache_boundaries"):
            remaining, cache, cached = self._prepare_explicit_prompt_cache(
                prompt_token_ids, kwargs["_mlx_cache_boundaries"], kwargs
            )
            kwargs["_mlx_prompt_cache"] = cache
            return remaining, input_echo_len, cached
        if (
            kwargs.get("response_format")
            or kwargs.get("_mlx_thinking_budget") is not None
        ):
            from mlx_lm.models.cache import make_prompt_cache

            kwargs["_mlx_prompt_cache"] = make_prompt_cache(
                self._model, self._max_kv_size
            )
            return prompt_token_ids, input_echo_len, 0
        uncached_prompt_token_ids = self._get_prompt_cache(
            prompt_token_ids,
            kwargs.get("lora_name"),
            **(
                {"cache_salt": kwargs["cache_salt"]}
                if kwargs.get("cache_salt") is not None
                else {}
            ),
        )
        if self._prompt_cache is not None:
            kwargs["_mlx_prompt_cache"] = self._prompt_cache.cache
        cached_prompt_tokens = input_echo_len - len(uncached_prompt_token_ids)
        return uncached_prompt_token_ids, input_echo_len, cached_prompt_tokens

    def _generate_stream(
        self,
        prompt: Union[str, Dict[str, Any]],
        kwargs: MLXGenerateConfig,
        prepared_inputs: Optional[Tuple[Any, int, int]] = None,
    ):
        completed = False
        try:
            yield from self._generate_stream_impl(prompt, kwargs, prepared_inputs)
            completed = True
        finally:
            if not completed and getattr(self, "_prompt_cache", None) is not None:
                # Prefill/decode can mutate KV before the token ledger is committed.
                self._prompt_cache = PromptCache()

    def _generate_stream_impl(
        self,
        prompt: Union[str, Dict[str, Any]],
        kwargs: MLXGenerateConfig,
        prepared_inputs: Optional[Tuple[Any, int, int]] = None,
    ):
        model_uid = self.model_uid
        max_tokens = kwargs.get("max_tokens")
        chunk_id = str(uuid.uuid4())
        stop_token_ids = kwargs.get("stop_token_ids")
        if isinstance(stop_token_ids, int):
            stop_token_ids = [stop_token_ids]
        else:
            stop_token_ids = stop_token_ids or []
        eos_token_ids = self._get_eos_token_ids()
        stream = kwargs.get("stream", False)
        stream_options = kwargs.pop("stream_options", None)
        include_usage = (
            stream_options.get("include_usage", False)
            if isinstance(stream_options, dict)
            else False
        )

        prompt_token_ids, input_echo_len, cached_prompt_tokens = (
            prepared_inputs
            if prepared_inputs is not None
            else self._prepare_inputs(prompt, kwargs)
        )
        cache_created_tokens = kwargs.pop("_anthropic_cache_created_tokens", 0)
        cache_creation = kwargs.pop("_anthropic_cache_creation", None)
        max_tokens = self._get_max_tokens(input_echo_len, max_tokens)

        output_tokens = 0
        stopped = False
        stop_buffer = _StopStringBuffer(kwargs.get("stop"))
        start = time.perf_counter()
        tokens = []
        # For VLM models, let generate_step handle cache creation internally
        # to avoid incompatible cache types between mlx_lm and mlx_vlm
        stream_kwargs = {
            "prompt_token_ids": prompt_token_ids,
            "max_tokens": max_tokens,
            "temperature": kwargs["temperature"],
            "top_p": kwargs["top_p"],
            "top_k": kwargs["top_k"],
            "repetition_penalty": kwargs["repetition_penalty"],
            "repetition_context_size": kwargs["repetition_context_size"],
            "stop_token_ids": stop_token_ids,
            # Don't pass prompt_cache for VLM models to let mlx_vlm handle it
        }
        for name in ("presence_penalty", "frequency_penalty"):
            if kwargs.get(name):
                stream_kwargs[name] = kwargs[name]
        processors = self._structured_processor(kwargs)
        if processors:
            stream_kwargs["logits_processors"] = processors
        if kwargs.get("_mlx_prompt_cache") is not None:
            stream_kwargs["prompt_cache"] = kwargs["_mlx_prompt_cache"]

        iterator = self._generate_stream_inner(**stream_kwargs)
        try:
            for chunk_resp in iterator:
                previous_output_tokens = output_tokens
                output_tokens = getattr(
                    chunk_resp, "generation_tokens", output_tokens + 1
                )
                token = chunk_resp.token
                if output_tokens > previous_output_tokens:
                    tokens.append(token)

                is_eos = token in eos_token_ids
                stopped = is_eos or token in stop_token_ids
                # Native terminal responses carry buffered detokenizer text.
                # Suppress a nonterminal stop token's own text instead.
                native_stop = getattr(chunk_resp, "finish_reason", None) == "stop"
                out = "" if stopped and not (is_eos or native_stop) else chunk_resp.text
                if stream:
                    # this special character is mainly for qwen
                    out = out.strip("")
                out = stop_buffer.append(out)
                stopped = stopped or stop_buffer.stopped

                completion_usage = CompletionUsage(
                    prompt_tokens=input_echo_len,
                    completion_tokens=output_tokens,
                    total_tokens=(input_echo_len + output_tokens),
                    prompt_tokens_details={"cached_tokens": cached_prompt_tokens},
                    cache_creation_input_tokens=cache_created_tokens,
                )
                if cache_creation is not None:
                    completion_usage["cache_creation"] = cache_creation

                completion_chunk = generate_completion_chunk(
                    chunk_text=out,
                    finish_reason=None,
                    chunk_id=chunk_id,
                    model_uid=model_uid,
                    prompt_tokens=input_echo_len,
                    completion_tokens=output_tokens,
                    total_tokens=(input_echo_len + output_tokens),
                )
                completion_chunk["usage"] = completion_usage
                yield completion_chunk, completion_usage

                if stopped:
                    break
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

        elapsed = time.perf_counter() - start
        generation_speed = output_tokens / elapsed if elapsed > 0 else 0.0
        logger.info("Average generation speed: %.2f tokens/s.", generation_speed)

        if (
            self._prompt_cache
            and not kwargs.get("_mlx_cache_boundaries")
            and not kwargs.get("response_format")
            and kwargs.get("_mlx_thinking_budget") is None
        ):
            self._prompt_cache.tokens.extend(tokens)  # type: ignore

        if not stopped and output_tokens >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        completion_usage = CompletionUsage(
            prompt_tokens=input_echo_len,
            completion_tokens=output_tokens,
            total_tokens=(input_echo_len + output_tokens),
            prompt_tokens_details={"cached_tokens": cached_prompt_tokens},
            cache_creation_input_tokens=cache_created_tokens,
        )
        if cache_creation is not None:
            completion_usage["cache_creation"] = cache_creation
        for text, reason in ((stop_buffer.flush(), None), ("", finish_reason)):
            if not text and reason is None:
                continue
            completion_chunk = generate_completion_chunk(
                text,
                finish_reason=reason,
                chunk_id=chunk_id,
                model_uid=model_uid,
                prompt_tokens=input_echo_len,
                completion_tokens=output_tokens,
                total_tokens=(input_echo_len + output_tokens),
            )
            completion_chunk["usage"] = completion_usage
            yield completion_chunk, completion_usage

        if include_usage:
            completion_chunk = CompletionChunk(
                id=chunk_id,
                object="text_completion",
                created=int(time.time()),
                model=model_uid,
                choices=[],
            )
            completion_chunk["usage"] = completion_usage
            yield completion_chunk, completion_usage

    def _run_non_drivers(
        self, method: str, stream: bool, *args, **kwargs
    ) -> Optional[concurrent.futures.Future]:
        assert self._n_worker is not None and self._shard is not None
        if self._n_worker == 1 or self._shard > 0:
            # only run for distributed driver
            return None

        async def run_other_shard(shard: int):
            assert self._rank_to_addresses is not None
            address = self._rank_to_addresses[shard]
            model_actor_ref = await xo.actor_ref(
                address=address, uid=self.raw_model_uid
            )
            # we don't actually need to get the result from shard >= 1
            if stream:
                async for _ in await getattr(model_actor_ref, method)(*args, **kwargs):
                    pass
            else:
                await getattr(model_actor_ref, method)(*args, **kwargs)

        async def run_non_driver_shards():
            logger.debug("Start to run non driver %s", method)
            coros = []
            for rank in range(1, self._n_worker):
                coros.append(run_other_shard(rank))
            await asyncio.gather(*coros)

        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(run_non_driver_shards(), self._loop)

    def stop(self):
        with _mlx_executor_lock:
            self._fallback_stopping = True
            # An active request closes its iterator on the worker before shutdown.
            if getattr(self, "_fallback_active", False):
                return
            executor = getattr(self, "_fallback_executor", None)
            self._fallback_executor = None
        if executor is not None:
            executor.shutdown(wait=False)

    async def _iterate_fallback(self, prompt, config):
        if getattr(self, "_fallback_lock", None) is None:
            self._fallback_lock = asyncio.Lock()
        async with self._fallback_lock:
            with _mlx_executor_lock:
                if getattr(self, "_fallback_stopping", False):
                    raise RuntimeError("MLX model is stopping")
                if getattr(self, "_fallback_executor", None) is None:
                    self._fallback_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix=f"mlx-{self.model_uid}"
                    )
                executor = self._fallback_executor
                self._fallback_active = True
            loop = asyncio.get_running_loop()
            iterator = self._generate_stream(prompt, config)

            def advance():
                try:
                    return True, next(iterator)
                except StopIteration:
                    return False, None

            try:
                while True:
                    if getattr(self, "_fallback_stopping", False):
                        raise RuntimeError("MLX model is stopping")
                    present, item = await loop.run_in_executor(executor, advance)
                    if not present:
                        break
                    yield item
            finally:
                try:
                    # Queued behind an in-flight decode even when the caller cancels.
                    await _await_mlx_cleanup(
                        loop.run_in_executor(executor, iterator.close)
                    )
                finally:
                    with _mlx_executor_lock:
                        self._fallback_active = False
                        stopping = getattr(self, "_fallback_stopping", False)
                        if stopping:
                            self._fallback_executor = None
                    if stopping:
                        executor.shutdown(wait=False)

    def supports_agent_cache_lifecycle(self) -> bool:
        cache = getattr(self, "_xavier", None)
        return cache is not None and cache.role is None

    async def _encode_prompt(self, prompt: str) -> List[int]:
        if isinstance(prompt, _TokenizedPrompt):
            return prompt.tokens
        return await asyncio.to_thread(self._tokenizer.encode, prompt)

    async def async_generate(
        self,
        prompt: Union[str, Dict[str, Any]],
        generate_config: Optional[MLXGenerateConfig] = None,
        request_id: Optional[str] = None,
    ) -> Union[Completion, AsyncGenerator[CompletionChunk, None]]:
        logger.debug(
            "Enter async_generate, prompt: %s, generate config: %s",
            prompt,
            redact_cache_salt(generate_config),
        )

        generate_config = self._sanitize_generate_config(generate_config)

        assert self._model is not None
        assert self._tokenizer is not None

        transfer = generate_config.get("_pd_kv_transfer_params")
        xavier = getattr(self, "_xavier", None)
        xavier_inputs = {}
        if xavier is not None:
            if (
                generate_config.get("response_format")
                or is_forced_tool_choice(generate_config)
                or generate_config.get("_mlx_thinking_budget") is not None
            ):
                raise NotImplementedError(
                    "MLX Xavier models do not support constrained output or thinking budgets"
                )
            if xavier.role == "prefill":
                if (
                    not isinstance(transfer, dict)
                    or not transfer.get("do_remote_decode")
                    or generate_config.get("stream")
                ):
                    raise ValueError(
                        "MLX prefill replicas require a non-streaming PD request"
                    )
                if not isinstance(prompt, str):
                    raise ValueError("MLX Xavier requires a text prompt")
                tokens = await self._encode_prompt(prompt)
                if self._context_length_limit is not None:
                    generate_config["max_tokens"] = self._get_max_tokens(
                        len(tokens), generate_config.get("max_tokens")
                    )
                prefill_options = (
                    dict(transfer=transfer, generate_config=generate_config)
                    if getattr(xavier, "config", {}).get("heterogeneous")
                    else {}
                )
                if generate_config.get("cache_salt") is not None:
                    prefill_options["generate_config"] = generate_config
                metadata = await xavier.prefill(
                    self._model,
                    tokens,
                    generate_config.get("prompt_cache_prefix_len"),
                    **prefill_options,
                )
                prefill_completion = Completion(
                    id=str(uuid.uuid4()),
                    object="text_completion",
                    created=int(time.time()),
                    model=self.model_uid,
                    choices=[
                        dict(text="", index=0, logprobs=None, finish_reason="stop")
                    ],
                    usage=CompletionUsage(
                        prompt_tokens=len(tokens),
                        completion_tokens=0,
                        total_tokens=len(tokens),
                    ),
                )
                cast(Dict[str, Any], prefill_completion)[
                    "_pd_kv_transfer_params"
                ] = metadata
                return prefill_completion
            if xavier.role == "decode" and (
                not isinstance(transfer, dict) or not transfer.get("do_remote_prefill")
            ):
                raise ValueError(
                    "MLX decode replicas require Xavier PD handoff metadata"
                )
            if xavier.role is None and transfer is not None:
                raise ValueError(
                    "MLX remote prefill requires explicit P/D replica roles"
                )
            if not isinstance(prompt, str):
                raise ValueError("MLX Xavier requires a text prompt")
            tokens = await self._encode_prompt(prompt)
            from ..xavier.cache_lifecycle import CACHE_SESSION_ARG, bind_cache_session

            cache_session = cast(Dict[str, Any], generate_config).pop(
                CACHE_SESSION_ARG, None
            )
            if self.supports_agent_cache_lifecycle() and cache_session is not None:
                await bind_cache_session(
                    xavier.config,
                    cache_session,
                    xavier.keys(tokens[:-1], generate_config.get("cache_salt")),
                )
            # Claim/copy/release the lease before returning a lazy stream. Even
            # an unconsumed or disconnected response cannot strand the handoff.
            xavier_inputs = dict(
                prepared_cache=await xavier.fetch(
                    tokens,
                    transfer,
                    cache_salt=generate_config.get("cache_salt"),
                    prefix_len=generate_config.get("prompt_cache_prefix_len"),
                ),
                prompt_token_ids=tokens,
            )

        if generate_config.get("cache_salt") is not None:
            xavier_inputs["cache_salt"] = generate_config["cache_salt"]

        prompt_text = prompt.get("prompt", "") if isinstance(prompt, dict) else prompt
        prompt_tokens = xavier_inputs.get("prompt_token_ids")
        if isinstance(prompt_text, _TokenizedPrompt):
            prompt_tokens = prompt_text.tokens
        estimate = 0
        if self._prefill is not None and prompt_tokens is None:
            if len(prompt_text) * 4 + 8 < self._prefill.policy.long_tokens:
                estimate = len(prompt_text.encode("utf-8", errors="replace")) + 8
            else:
                prompt_tokens = await self._encode_prompt(prompt_text)
        if self._batch_model is None and self._context_length_limit is not None:
            if prompt_tokens is None:
                prompt_tokens = await self._encode_prompt(prompt_text)
            generate_config["max_tokens"] = self._get_max_tokens(
                len(prompt_tokens),
                generate_config.get("max_tokens"),
            )
        request_id = request_id or str(uuid.uuid4())
        salt = generate_config.get("cache_salt")

        stream = generate_config.get("stream", False)

        diagnostics = inference_diagnostics.current_chat.get()
        # If batch model is available (non-distributed inference), use continuous batching
        if (
            self._batch_model is not None
            and not generate_config.get("response_format")
            and generate_config.get("_mlx_thinking_budget") is None
            and not generate_config.get("_mlx_cache_boundaries")
        ):
            max_tokens = generate_config.get("max_tokens")
            if max_tokens is None or self._context_length_limit is not None:
                if prompt_tokens is None:
                    prompt_tokens = await self._encode_prompt(prompt_text)
                max_tokens = self._get_max_tokens(len(prompt_tokens), max_tokens)
            if prompt_tokens is not None:
                xavier_inputs["prompt_token_ids"] = prompt_tokens

            # Only the built-in batcher exposes its first native token.
            native_feedback = self._prefill is not None and isinstance(
                self._batch_model, MLXBatchModel
            )

            def batch_admission():
                resident = 0
                count = len(prompt_tokens) if prompt_tokens is not None else estimate
                if (
                    self._prefill is not None
                    and prompt_tokens is not None
                    and count >= self._prefill.policy.long_tokens
                ):
                    prepared = xavier_inputs.get("prepared_cache")
                    if prepared is not None and prepared[0] is not None:
                        resident = prepared[1]
                    elif isinstance(self._batch_model, MLXBatchModel):
                        resident = self._batch_model.resident_prefix(
                            prompt_tokens, salt
                        )
                return self._admit_prefill(request_id, count, salt, resident)

            if stream:
                # Return async generator for streaming
                async def stream_generator():
                    last_chunk = None
                    async with (
                        batch_admission() as observe,
                        aclosing(
                            self._batch_model.generate_stream(
                                prompt=prompt_text,
                                max_tokens=max_tokens,
                                temperature=generate_config.get("temperature", 1.0),
                                top_p=generate_config.get("top_p", 1.0),
                                top_k=generate_config.get("top_k", 0),
                                request_id=request_id,
                                **(
                                    {"observe_prefill": observe}
                                    if native_feedback
                                    else {}
                                ),
                                skip_special_tokens=generate_config.get(
                                    "skip_special_tokens", True
                                ),
                                prompt_cache_prefix_len=generate_config.get(
                                    "prompt_cache_prefix_len"
                                ),
                                stop=generate_config.get("stop"),
                                repetition_penalty=generate_config.get(
                                    "repetition_penalty"
                                ),
                                repetition_context_size=generate_config.get(
                                    "repetition_context_size", 20
                                ),
                                presence_penalty=generate_config.get(
                                    "presence_penalty"
                                ),
                                frequency_penalty=generate_config.get(
                                    "frequency_penalty"
                                ),
                                stop_token_ids=generate_config.get("stop_token_ids"),
                                **xavier_inputs,
                            )
                        ) as chunks,
                    ):
                        async for chunk in chunks:
                            # Set model_uid for each chunk
                            if hasattr(chunk, "get"):
                                chunk["model"] = self.model_uid
                                if chunk.get("choices") and len(chunk["choices"]) > 0:
                                    chunk["choices"][0]["index"] = 0
                            last_chunk = chunk
                            yield chunk

                    if diagnostics is not None and isinstance(last_chunk, dict):
                        diagnostics.usage(last_chunk.get("usage"))
                    stream_options = generate_config.get("stream_options")
                    if (
                        isinstance(stream_options, dict)
                        and stream_options.get("include_usage")
                        and last_chunk is not None
                        and last_chunk.get("usage") is not None
                    ):
                        usage_chunk = last_chunk.copy()
                        usage_chunk["choices"] = []
                        yield usage_chunk

                return stream_generator()
            else:
                # Non-streaming: get full result and return completion
                async with batch_admission() as observe:
                    if native_feedback:
                        xavier_inputs["observe_prefill"] = observe
                    (
                        result,
                        batch_usage,
                        finish_reason,
                    ) = await self._batch_model.generate(
                        prompt=prompt_text,
                        max_tokens=max_tokens,
                        temperature=generate_config.get("temperature", 1.0),
                        top_p=generate_config.get("top_p", 1.0),
                        top_k=generate_config.get("top_k", 0),
                        stream=False,
                        skip_special_tokens=generate_config.get(
                            "skip_special_tokens", True
                        ),
                        prompt_cache_prefix_len=generate_config.get(
                            "prompt_cache_prefix_len"
                        ),
                        stop=generate_config.get("stop"),
                        repetition_penalty=generate_config.get("repetition_penalty"),
                        repetition_context_size=generate_config.get(
                            "repetition_context_size", 20
                        ),
                        presence_penalty=generate_config.get("presence_penalty"),
                        frequency_penalty=generate_config.get("frequency_penalty"),
                        stop_token_ids=generate_config.get("stop_token_ids"),
                        **xavier_inputs,
                    )

                # Return completion object
                completion = Completion(
                    id=str(uuid.uuid4()),
                    object="text_completion",
                    created=int(time.time()),
                    model=self.model_uid,
                    choices=[
                        {
                            "text": str(result),
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    ],
                    usage=batch_usage,
                )
                return completion

        # Constrained/cache requests and distributed inference use the serial
        # generator. Advance it on a dedicated worker, keeping the actor responsive.
        async def fallback():
            count = len(prompt_tokens) if prompt_tokens is not None else estimate
            resident = 0
            if (
                self._prefill is not None
                and prompt_tokens is not None
                and count >= self._prefill.policy.long_tokens
            ):
                resident = self._fallback_resident_prefix(
                    prompt_tokens, generate_config
                )
            serial_prompt = prompt
            if prompt_tokens is not None and not isinstance(prompt, _TokenizedPrompt):
                serial_prompt = _TokenizedPrompt(prompt_text, prompt_tokens)
            async with (
                self._admit_prefill(request_id, count, salt, resident) as observe,
                aclosing(
                    self._iterate_fallback(serial_prompt, generate_config)
                ) as chunks,
            ):
                first = True
                async for chunk, usage in chunks:
                    if first and usage is not None:
                        details = usage.get("prompt_tokens_details") or {}
                        observe(
                            usage.get("prompt_tokens"), details.get("cached_tokens")
                        )
                        first = False
                    yield chunk, usage

        if stream:

            async def stream_generator():
                async with aclosing(fallback()) as chunks:
                    last_usage = None
                    async for chunk, usage in chunks:
                        chunk["model"] = self.model_uid
                        last_usage = usage
                        yield chunk
                    if diagnostics is not None:
                        diagnostics.usage(last_usage)

            return stream_generator()
        else:
            # Non-streaming: collect all chunks and return completion
            text = ""
            finish_reason = None
            usage: Optional[CompletionUsage] = None
            async for chunk, chunk_usage in fallback():
                if chunk.get("choices") and len(chunk["choices"]) > 0:
                    text += chunk["choices"][0].get("text", "")
                    finish_reason = chunk["choices"][0].get("finish_reason")
                usage = chunk_usage

            return Completion(
                id=str(uuid.uuid4()),
                object="text_completion",
                created=int(time.time()),
                model=self.model_uid,
                choices=[
                    {
                        "text": text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                usage=(
                    usage
                    if usage is not None
                    else CompletionUsage(
                        prompt_tokens=0, completion_tokens=0, total_tokens=0
                    )
                ),
            )


class MLXChatModel(MLXModel, ChatModelMixin):
    replica_autoscaling = "native"
    allow_batch: bool = True

    def _sanitize_generate_config(
        self,
        generate_config: Optional[MLXGenerateConfig],
    ) -> MLXGenerateConfig:
        generate_config = super()._sanitize_generate_config(generate_config)
        if (not generate_config.get("stop")) and self.model_family.stop:
            generate_config["stop"] = self.model_family.stop.copy()
        if (
            generate_config.get("stop_token_ids", None) is None
            and self.model_family.stop_token_ids
        ):
            generate_config["stop_token_ids"] = self.model_family.stop_token_ids.copy()

        return generate_config

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if llm_spec.model_format not in ["mlx"]:
            return False, "MLX chat engine only supports mlx format"
        if sys.platform != "darwin" or platform.processor() != "arm":
            return False, "MLX chat engine only works on Apple silicon Macs"
        if "chat" not in llm_family.model_ability:
            return False, "MLX chat engine requires chat ability"
        if "vision" in llm_family.model_ability:
            return False, "MLX chat engine does not support vision models"
        if getattr(llm_spec, "language_model_only", False):
            return False, "This MLX checkpoint requires mlx-vlm"
        return True

    async def async_chat(
        self,
        messages: List[Dict],
        generate_config: Optional[MLXGenerateConfig] = None,
        request_id: Optional[str] = None,
    ) -> Union[ChatCompletion, AsyncGenerator[ChatCompletionChunk, None]]:
        messages = self.prefill_messages(messages)
        continuous_usage = continuous_usage_requested(
            cast(Optional[Dict[str, Any]], generate_config)
        )
        parallel, generate_config = self._prepare_chat_controls(generate_config)
        if is_forced_tool_choice(generate_config):
            messages, config, validators = prepare_forced_tools(
                messages, cast(Dict[str, Any], generate_config)
            )
            config["stream"] = False
            completion = await self.async_chat(
                messages, cast(MLXGenerateConfig, config), request_id
            )
            assert isinstance(completion, dict)
            result = convert_forced_completion(completion, validators)
            if generate_config.get("stream"):
                return stream_forced_completion(
                    result,
                    (generate_config.get("stream_options") or {}).get(
                        "include_usage", False
                    ),
                )
            return result
        generate_config.pop("parallel_tool_calls", None)
        generate_config.pop("tool_choice", None)
        cache_control = generate_config.pop("_anthropic_cache_control", None)
        tools = generate_config.pop("tools", []) if generate_config else None
        if tools is not None and not isinstance(tools, list):
            tools = list(tools)
        chat_template_kwargs = (
            self._get_chat_template_kwargs_from_generate_config(
                generate_config, self.reasoning_parser
            )
            or {}
        )
        chat_context_var.set(chat_template_kwargs)
        generate_config["_mlx_structured_thinking"] = bool(
            chat_template_kwargs.get("enable_thinking")
        )
        full_context_kwargs = chat_template_kwargs.copy()
        if tools and (
            self.model_family.chat_tool_parser_group in CHAT_TEMPLATE_TOOL_PARSER_GROUPS
            or isinstance(self.tool_parser, Glm4ToolParser)
        ):
            full_context_kwargs["tools"] = tools
        chat_template = self.model_family.chat_template
        tokenizer = None
        if not chat_template:
            tokenizer = self._tokenizer
            if tokenizer is not None:
                chat_template = getattr(tokenizer, "chat_template", None)
        if not chat_template:
            raise ValueError(
                f"chat_template is required for model {self.model_uid}, but none was provided."
            )
        prefix_context_kwargs = full_context_kwargs.copy()
        full_prompt = self.get_full_context(
            messages, chat_template, tokenizer=tokenizer, **full_context_kwargs
        )
        full_prompt = drop_repeated_bos(full_prompt, self._tokenizer)

        full_prompt = self._prepare_reasoning_prompt(full_prompt, generate_config)

        def prepare_prefixes() -> Tuple[Optional[List[int]], Optional[int]]:
            tokens = (
                self._tokenizer.encode(full_prompt)
                if self._tokenizer is not None
                else None
            )
            self._set_explicit_cache_boundaries(
                messages,
                full_prompt,
                chat_template,
                tokenizer,
                prefix_context_kwargs,
                cache_control,
                generate_config,
                tokens,
            )
            prefix_len = self._get_reusable_prompt_prefix_len(
                messages,
                full_prompt,
                chat_template,
                tokenizer,
                prefix_context_kwargs,
                None,
                tokens,
            )
            return tokens, prefix_len

        full_prompt_tokens, prefix_len = await asyncio.to_thread(prepare_prefixes)
        if prefix_len is not None:
            if generate_config is None:
                generate_config = MLXGenerateConfig()
            generate_config["prompt_cache_prefix_len"] = prefix_len

        generate_config = self._sanitize_generate_config(generate_config)

        prompt = (
            _TokenizedPrompt(full_prompt, full_prompt_tokens)
            if full_prompt_tokens is not None
            else full_prompt
        )
        stream = generate_config.get("stream", False)
        if stream:
            # Use async_generate for streaming
            chunks = await self.async_generate(prompt, generate_config)
            assert hasattr(
                chunks, "__aiter__"
            ), "async_generate should return AsyncGenerator for streaming"

            async def _log_streaming_chunks():
                full_text = ""
                full_reasoning = ""
                async with aclosing(
                    cast(AsyncGenerator[CompletionChunk, None], chunks)
                ) as source:
                    async for chunk in source:
                        choices = chunk.get("choices")
                        if choices:
                            first = choices[0]
                            delta = first.get("delta")
                            if isinstance(delta, dict):
                                delta_reasoning = delta.get("reasoning_content")
                                if isinstance(delta_reasoning, str):
                                    full_reasoning += delta_reasoning
                                delta_text = delta.get("content")
                                if delta_text:
                                    full_text += delta_text
                            else:
                                text = first.get("text")
                                if isinstance(text, str):
                                    full_text += text
                        yield chunk
                logger.debug(
                    "[MLX] Full accumulated output: reasoning=%r, content=%r",
                    full_reasoning,
                    full_text,
                )

            stream_ctx = with_continuous_usage(chat_template_kwargs, continuous_usage)
            if tools:
                result_chunks = self._async_to_tool_completion_chunks(
                    _log_streaming_chunks(),
                    with_prompt_reasoning(
                        stream_ctx, full_prompt, self.reasoning_parser
                    ),
                    tools,
                )
                return (
                    single_tool_stream(result_chunks)
                    if parallel is False
                    else result_chunks
                )
            return self._async_to_chat_completion_chunks(
                _log_streaming_chunks(), self.reasoning_parser, stream_ctx
            )
        else:
            # Use async_generate for non-streaming
            c = await self.async_generate(prompt, generate_config)
            assert not hasattr(
                c, "__aiter__"
            ), "async_generate should return Completion for non-streaming"
            c = cast(Completion, c)
            transfer = cast(Dict[str, Any], c).get("_pd_kv_transfer_params")
            if transfer:
                result = self._to_chat_completion(c, self.reasoning_parser)
                cast(Dict[str, Any], result)["_pd_kv_transfer_params"] = transfer
                return result
            if tools:
                token = chat_context_var.set(
                    with_prompt_reasoning(
                        chat_template_kwargs, full_prompt, self.reasoning_parser
                    )
                )
                try:
                    result = self._post_process_completion(
                        self.model_family, self.model_uid, c, tools
                    )
                finally:
                    chat_context_var.reset(token)
                return single_tool_completion(result) if parallel is False else result
            return self._to_chat_completion(c, self.reasoning_parser)


class MLXVisionModel(MLXModel, ChatModelMixin):
    replica_autoscaling = "native"
    allow_batch: bool = False
    support_draft_model: bool = True

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        model_config: Optional[MLXModelConfig] = None,
        peft_model: Optional[List[LoRA]] = None,
    ):
        super().__init__(
            model_uid,
            model_family,
            model_path,
            model_config,
            peft_model,
        )
        if self._xavier_config is not None:
            raise ValueError("MLX Xavier does not support vision models")
        self._mlx_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._draft_model: Optional[Any] = None
        self._draft_kind: Optional[str] = None
        self._draft_block_size: Optional[int] = None
        self._reusable_prompt_cache: Optional[Any] = None
        self._reusable_prompt_cache_model_key: Optional[int] = None

    def _run_on_mlx_thread(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        executor = self._mlx_executor
        if executor is None:
            with _mlx_executor_lock:
                if self._mlx_executor is None:
                    self._mlx_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix=f"mlx-{self.model_uid}",
                    )
                executor = self._mlx_executor
        return executor.submit(fn, *args, **kwargs).result()

    def stop(self):
        with _mlx_executor_lock:
            executor = self._mlx_executor
            self._mlx_executor = None
        if executor is not None:
            executor.shutdown(wait=False)
        super().stop()

    def _iterate_on_mlx_thread(
        self, iterator: Iterator[CompletionChunk]
    ) -> Iterator[CompletionChunk]:
        def _next_or_done():
            try:
                return True, next(iterator)
            except StopIteration:
                return False, None

        try:
            while True:
                has_item, item = self._run_on_mlx_thread(_next_or_done)
                if not has_item:
                    break
                yield item
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                self._run_on_mlx_thread(close)

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("mlx_vlm", "mlx_vlm")
        if dep_check != True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if llm_spec.model_format not in ["mlx"]:
            return False, "MLX vision engine only supports mlx format"
        if sys.platform != "darwin" or platform.processor() != "arm":
            return False, "MLX vision engine only works on Apple silicon Macs"
        if "vision" not in llm_family.model_ability and not getattr(
            llm_spec, "language_model_only", False
        ):
            return False, "MLX vision engine requires vision ability"
        return True

    def _sanitize_generate_config(
        self,
        generate_config: Optional[MLXGenerateConfig],
    ) -> MLXGenerateConfig:
        generate_config = super()._sanitize_generate_config(generate_config)
        if (not generate_config.get("stop")) and self.model_family.stop:
            generate_config["stop"] = self.model_family.stop.copy()
        if (
            generate_config.get("stop_token_ids", None) is None
            and self.model_family.stop_token_ids
        ):
            generate_config["stop_token_ids"] = self.model_family.stop_token_ids.copy()

        return generate_config

    def generate(
        self,
        prompt: Union[str, Dict[str, Any]],
        generate_config: Optional[MLXGenerateConfig] = None,
        from_chat: bool = False,
    ) -> Union[Completion, Iterator[CompletionChunk]]:
        stream = bool(generate_config and generate_config.get("stream", False))
        result = self._run_on_mlx_thread(
            self._generate, prompt, generate_config, from_chat
        )
        if stream:
            assert isinstance(result, Iterator)
            return self._iterate_on_mlx_thread(result)
        assert not isinstance(result, Iterator)
        return result

    def _generate(
        self,
        prompt: Union[str, Dict[str, Any]],
        generate_config: Optional[MLXGenerateConfig] = None,
        from_chat: bool = False,
    ) -> Union[Completion, Iterator[CompletionChunk]]:
        """Generate method for vision models (not using continuous batching)."""
        generate_config = self._sanitize_generate_config(generate_config)
        logger.debug(
            "[MLXVisionModel] generation params: %s", redact_cache_salt(generate_config)
        )

        assert self._model is not None
        assert self._tokenizer is not None

        prepared_inputs = None
        if self._context_length_limit is not None:
            # Count processed image tokens before returning a lazy stream.
            prepared_inputs = self._prepare_inputs(prompt, generate_config)
            generate_config["max_tokens"] = self._get_max_tokens(
                prepared_inputs[1], generate_config.get("max_tokens")
            )

        stream = generate_config.get("stream", False)

        if stream:
            # _generate_stream yields (chunk, usage) tuples; unwrap for the caller
            # so that _to_chat_completion_chunks receives plain CompletionChunk objects.
            def _unwrap():
                for chunk, _usage in self._generate_stream(
                    prompt, generate_config, prepared_inputs
                ):
                    yield chunk

            return _unwrap()
        else:
            # Non-streaming: collect all chunks and return completion
            text = ""
            finish_reason = None
            usage: Optional[CompletionUsage] = None
            for chunk, chunk_usage in self._generate_stream(
                prompt, generate_config, prepared_inputs
            ):
                if chunk.get("choices") and len(chunk["choices"]) > 0:
                    text += chunk["choices"][0].get("text", "")
                    finish_reason = chunk["choices"][0].get("finish_reason")
                usage = chunk_usage

            return Completion(
                id=str(uuid.uuid4()),
                object="text_completion",
                created=int(time.time()),
                model=self.model_uid,
                choices=[
                    {
                        "text": text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                usage=(
                    usage
                    if usage is not None
                    else CompletionUsage(
                        prompt_tokens=0, completion_tokens=0, total_tokens=0
                    )
                ),
            )

    def wait_for_load(self):
        """Override parent wait_for_load to skip MLXBatchModel creation."""
        if self._loading_thread:
            self._loading_thread.join()
            if self._loading_error:
                _, err, tb = self._loading_error
                raise err.with_traceback(tb)

    def _load_model(self, **kwargs):
        load_kwargs = {}
        if self.model_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            model_config = Path(self.model_path) / "config.json"
            if model_config.is_file() and json.loads(
                model_config.read_text(encoding="utf-8")
            ).get("omlx_oqh"):
                raise ValueError("This Qwen4 oQh checkpoint requires the oMLX runtime")
            # The worker builds the adapter before the model process receives
            # its environment, so resolve the opt-in here.
            trust = bool(kwargs.get("trust_remote_code", True)) and os.environ.get(
                "XINFERENCE_TRUST_REMOTE_CODE", ""
            ).lower() in ("1", "true", "yes")
            if not trust:
                tokenizer_config = Path(self.model_path) / "tokenizer_config.json"
                if tokenizer_config.is_file():
                    config = json.loads(tokenizer_config.read_text(encoding="utf-8"))
                    requires_trust = config.get(
                        "tokenizer_class"
                    ) == "Qwen4Tokenizer" and bool(
                        (config.get("auto_map") or {}).get("AutoTokenizer")
                    )
                else:
                    requires_trust = "XINFERENCE_TRUST_REMOTE_CODE" in (
                        getattr(self.model_spec, "environment_variables", None) or {}
                    )
                if requires_trust:
                    raise ValueError(_QWEN4_MLX_TRUST_REMOTE_CODE_ERROR)
            load_kwargs["trust_remote_code"] = trust

        with dependency_import_guard("mlx_vlm"):
            from mlx_vlm import load

        self._prompt_cache = PromptCache()

        model, processor = load(self.model_path, **load_kwargs)
        from .yarn import apply_auto_yarn, configured_yarn_parameters

        parameters = self._auto_yarn_parameters
        if parameters is None and self.model_family.has_architecture(
            "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"
        ):
            parameters = configured_yarn_parameters(
                self.model_path, self._model_config, self.model_family.context_length
            )
        if parameters:
            apply_auto_yarn(model, parameters)
        return model, processor

    def _load_draft_model(self, draft_model_path: str) -> Tuple[Any, str]:
        """Load the speculative drafter, e.g. a Gemma 4 ``*-it-assistant``
        checkpoint. Must run on the dedicated MLX thread, same as the target
        model, so that both share one thread-local generation stream."""
        try:
            from mlx_vlm.speculative.drafters import load_drafter
        except ImportError as exc:
            raise ImportError(
                "Speculative decoding requires mlx-vlm>=0.5.0. "
                f"Import failed: {type(exc).__name__}: {exc}"
            ) from exc

        generate_step = _ensure_mlx_vlm_thread_local_stream().generate_step
        if "draft_model" not in inspect.signature(generate_step).parameters:
            raise RuntimeError(
                "The installed mlx-vlm does not support speculative decoding, "
                "you can upgrade it by `pip install -U mlx-vlm`"
            )

        # ``kind`` is auto-detected from the drafter's ``model_type``, so a
        # gemma4_assistant checkpoint resolves to "mtp" on its own.
        draft_model, draft_kind = load_drafter(draft_model_path)
        try:
            from mlx_vlm.speculative.drafters import validate_drafter_compatibility
        except ImportError:
            # not available on older mlx-vlm, generate_step validates as well
            pass
        else:
            # fail at load time instead of on the first request
            validate_drafter_compatibility(self._model, draft_model, draft_kind)
        logger.info(
            "Loaded drafter %s for %s, kind: %s",
            draft_model_path,
            self.model_uid,
            draft_kind,
        )
        return draft_model, draft_kind

    def load(self):
        self._run_on_mlx_thread(self._load)

    def _load(self):
        from mlx_lm.utils import load_config

        if self._n_worker > 1:
            raise NotImplementedError(
                "Distributed inference is not supported for vision models"
            )

        reasoning_content = self._model_config.pop("reasoning_content")
        enable_thinking = self._model_config.pop("enable_thinking", True)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        self.prepare_parse_tool_calls()

        kwargs = {}
        kwargs["revision"] = self._model_config.get(
            "revision", self.model_spec.model_revision
        )
        kwargs["trust_remote_code"] = self._model_config.get("trust_remote_code", True)
        kwargs["cache_limit_gb"] = self._model_config.pop("cache_limit_gb", None)

        draft_model_path = self._model_config.pop("draft_model_path", None)
        from ..core import parse_num_speculative_tokens

        # None keeps the depth the drafter was trained for
        self._draft_block_size = parse_num_speculative_tokens(
            self._model_config.pop("num_speculative_tokens", None)
        )

        self._model, self._processor = self._load_model(**kwargs)
        self._tokenizer = self._processor.tokenizer
        self._init_reusable_prompt_cache()

        if draft_model_path:
            self._draft_model, self._draft_kind = self._load_draft_model(
                draft_model_path
            )

        # get context length
        config = load_config(Path(self.model_path))
        config.update(self._model_config)
        self._update_model_generation_config(config)
        self._context_length = get_context_length_from_config(
            config, context_length=self._model_config.get("context_length")
        )

    def _init_reusable_prompt_cache(self) -> None:
        generate_step = _ensure_mlx_vlm_thread_local_stream().generate_step
        self._cache_has_checkpoint_api = (
            "prompt_cache_checkpoint" in inspect.signature(generate_step).parameters
        )
        self._anthropic_cache_expiry: Dict[str, float] = {}
        self._cache_has_prompt_cache_api = (
            "prompt_cache" in inspect.signature(generate_step).parameters
        )
        if not self._cache_has_prompt_cache_api:
            logger.debug("Installed mlx-vlm does not support prompt caches")
            return

        prompt_cache_size = self._model_config.get(
            "prompt_cache_size", _DEFAULT_MLX_PROMPT_CACHE_SIZE
        )
        if prompt_cache_size <= 0:
            return

        try:
            from mlx_lm.models.cache import LRUPromptCache
        except ImportError:
            logger.warning("Installed mlx-lm does not support reusable prompt caches")
            return

        cache_kwargs = {"max_size": prompt_cache_size}
        prompt_cache_bytes = self._model_config.get("prompt_cache_bytes")
        if prompt_cache_bytes is not None:
            cache_kwargs["max_bytes"] = prompt_cache_bytes
        self._reusable_prompt_cache = LRUPromptCache(**cache_kwargs)
        self._reusable_prompt_cache_model_key = id(self._model.language_model)

    def _reusable_cache_key(self, cache_salt=None):
        scope = cache_scope(cache_salt)
        return (
            self._reusable_prompt_cache_model_key
            if scope is None
            else (self._reusable_prompt_cache_model_key, scope)
        )

    def _fetch_reusable_prompt_cache(
        self, prompt_tokens: List[int], cache_salt: Optional[str] = None
    ) -> Tuple[Optional[List[Any]], List[int], int]:
        if self._reusable_prompt_cache is None or len(prompt_tokens) < 2:
            return None, prompt_tokens, 0

        expiries = getattr(self, "_anthropic_cache_expiry", {})
        if any(time.monotonic() >= expiry for expiry in expiries.values()):
            # The upstream cache can trim a longer entry to a shared prefix and
            # does not expose which stored entry was used. Evict before lookup
            # so a partial match cannot bypass an expired entry's lifetime.
            self._reusable_prompt_cache.trim_to(n_sequences=0)
            expiries.clear()
        cache, remaining_tokens = self._reusable_prompt_cache.fetch_nearest_cache(
            self._reusable_cache_key(cache_salt), prompt_tokens
        )
        if cache is None:
            return None, prompt_tokens, 0

        cached_token_count = len(prompt_tokens) - len(remaining_tokens)
        if not remaining_tokens:
            from mlx_lm.models.cache import trim_prompt_cache

            if trim_prompt_cache(cache, 1) != 1:
                return None, prompt_tokens, 0
            cached_token_count -= 1
            remaining_tokens = prompt_tokens[-1:]

        logger.debug(
            "MLX-VLM prompt cache hit: reused %d of %d tokens",
            cached_token_count,
            len(prompt_tokens),
        )
        return cache, remaining_tokens, cached_token_count

    def _prepare_reusable_prompt_cache(
        self,
        prompt_tokens: List[int],
        prompt_cache_prefix_len: Optional[int],
        ttl: Optional[int] = None,
        cache_salt: Optional[str] = None,
    ) -> Tuple[List[int], Dict[str, Any], int]:
        if len(getattr(self, "_anthropic_cache_expiry", {})) > max(
            128, self._model_config.get("prompt_cache_size", 2) * 4
        ):
            self._init_reusable_prompt_cache()
        reusable_prompt_cache = self._reusable_prompt_cache
        if (
            reusable_prompt_cache is None
            or prompt_cache_prefix_len is None
            or not 0 < prompt_cache_prefix_len < len(prompt_tokens)
        ):
            return prompt_tokens, {}, 0

        cache, remaining_tokens, cached_token_count = self._fetch_reusable_prompt_cache(
            prompt_tokens,
            **({"cache_salt": cache_salt} if cache_salt is not None else {}),
        )
        if cache is None:
            from mlx_vlm.models.cache import make_prompt_cache

            cache = make_prompt_cache(self._model.language_model, self._max_kv_size)

        cache_kwargs: Dict[str, Any] = {"prompt_cache": cache}
        if cached_token_count < prompt_cache_prefix_len:
            checkpoint_len = prompt_cache_prefix_len - cached_token_count

            def store_checkpoint(processed_tokens: int, prompt_cache: List[Any]):
                if processed_tokens != checkpoint_len:
                    return
                checkpoint_tokens = prompt_tokens[:prompt_cache_prefix_len]
                reusable_prompt_cache.insert_cache(
                    self._reusable_cache_key(cache_salt),
                    checkpoint_tokens,
                    copy.deepcopy(prompt_cache),
                    cache_type="system",
                )
                if ttl is not None:
                    key = hashlib.sha256(str(checkpoint_tokens).encode()).hexdigest()
                    self._anthropic_cache_expiry[key] = time.monotonic() + ttl
                logger.debug(
                    "Stored MLX-VLM prompt cache with %d tokens; cached sequences: %d",
                    len(checkpoint_tokens),
                    len(reusable_prompt_cache),
                )

            if getattr(self, "_cache_has_checkpoint_api", True):
                cache_kwargs.update(
                    prompt_cache_checkpoint=store_checkpoint,
                    prompt_cache_checkpoint_len=checkpoint_len,
                )
            else:
                # Older mlx-vlm supports cache reuse but no checkpoint callback.
                # Prefill the stable text prefix on the same MLX thread, then
                # continue generation with the remaining prompt and that cache.
                import mlx.core as mx

                if hasattr(self._model.language_model, "_rope_deltas"):
                    self._model.language_model._rope_deltas = (
                        mx.array(0) if cached_token_count else None
                    )
                    self._model.language_model._position_ids = None

                for start in range(0, checkpoint_len, 1024):
                    part = remaining_tokens[start : min(start + 1024, checkpoint_len)]
                    self._model.language_model(
                        inputs=mx.array(part)[None, :], cache=cache
                    )
                    mx.eval([entry.state for entry in cache])
                store_checkpoint(checkpoint_len, cache)
                remaining_tokens = remaining_tokens[checkpoint_len:]
        return remaining_tokens, cache_kwargs, cached_token_count

    def _draft_generate_kwargs(self) -> Dict[str, Any]:
        """Extra ``generate_step`` kwargs enabling speculative decoding."""
        if self._draft_model is None:
            return {}
        draft_kwargs: Dict[str, Any] = {
            "draft_model": self._draft_model,
            "draft_kind": self._draft_kind,
        }
        if self._draft_block_size:
            # otherwise fall back to the block size configured by the drafter
            draft_kwargs["draft_block_size"] = self._draft_block_size
        return draft_kwargs

    def _generate_stream_inner(self, **kwargs):
        import mlx.core as mx

        try:
            from mlx_lm.utils import GenerationResponse
        except ImportError:
            # for mlx-lm >= 0.22.3
            from mlx_lm.generate import GenerationResponse
        mlx_vlm_generate = _ensure_mlx_vlm_thread_local_stream()
        generate_step = mlx_vlm_generate.generate_step

        inputs = kwargs.pop("prompt_token_ids")
        stop_token_ids = kwargs.pop("stop_token_ids", [])
        eos_token_ids = self._get_eos_token_ids(stop_token_ids)

        extra_kwargs = kwargs.copy()
        input_ids, pixel_values, mask, kwargs = inputs
        kwargs.update(extra_kwargs)
        # The drafter has neither the request-local grammar state nor the
        # explicit checkpoint's KV state. Decode these requests on the target.
        explicit_cache = kwargs.pop("_mlx_explicit_cache", False)
        if not explicit_cache and not kwargs.get("logits_processors"):
            kwargs.update(self._draft_generate_kwargs())
        generation_model = self._model
        if (
            pixel_values is None
            and kwargs.get("prompt_cache")
            and not self._cache_has_checkpoint_api
            and hasattr(self._model.language_model, "_rope_deltas")
        ):
            generation_model = _CachedTextVisionModel(self._model)

        detokenizer = self._processor.detokenizer

        detokenizer.reset()
        tic = time.perf_counter()
        try:
            for n, (token, logprobs) in enumerate(
                generate_step(
                    input_ids, generation_model, pixel_values, mask, **kwargs
                ),
            ):
                if n == 0:
                    prompt_time = time.perf_counter() - tic
                    prompt_tps = len(input_ids) / prompt_time
                    tic = time.perf_counter()
                if token in eos_token_ids:
                    break
                detokenizer.add_token(token)

                # Yield the last segment if streaming
                yield GenerationResponse(
                    text=detokenizer.last_segment,
                    token=token,
                    logprobs=logprobs,
                    from_draft=False,
                    prompt_tokens=len(input_ids),
                    prompt_tps=prompt_tps,
                    generation_tokens=n + 1,
                    generation_tps=(n + 1) / (time.perf_counter() - tic),
                    peak_memory=mx.metal.get_peak_memory() / 1e9,
                )

            detokenizer.finalize()
            yield GenerationResponse(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                from_draft=False,
                prompt_tokens=len(input_ids),
                prompt_tps=prompt_tps,
                generation_tokens=n + 1,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                peak_memory=mx.metal.get_peak_memory() / 1e9,
                finish_reason="stop" if token in eos_token_ids else "length",
            )
        finally:
            # after completing the inference, clear the memory
            self._cleanup_memory()

    def _prepare_inputs(
        self, prompt: Union[str, Dict[str, Any]], kwargs
    ) -> Tuple[Any, int, int]:
        import mlx.core as mx
        from mlx_vlm import prepare_inputs

        if isinstance(prompt, str):
            prompt = {"prompt": prompt}
        prompt_str = prompt.get("prompt")
        native_ids = prompt.get("prompt_token_ids")
        images = prompt.get("multi_modal_data", {}).get("image")
        if images and not isinstance(images, list):
            images = [images]
        resize_shape = kwargs.pop("resize_shape", None)

        processor = self._processor
        tokenizer = processor if hasattr(processor, "encode") else processor.tokenizer
        prompt_token_ids = (
            tokenizer.encode(prompt_str) if native_ids is None else native_ids
        )
        input_token_len = len(prompt_token_ids)
        prompt_cache_prefix_len = kwargs.pop("prompt_cache_prefix_len", None)
        cache_ttl = kwargs.pop("_anthropic_cache_ttl", None)
        cached_prompt_tokens = 0

        if not images:
            if self._context_length_limit is not None:
                self._get_max_tokens(input_token_len, kwargs.get("max_tokens"))
            if kwargs.get("_mlx_cache_boundaries") and getattr(
                self, "_cache_has_prompt_cache_api", False
            ):
                prompt_token_ids, cache, cached_prompt_tokens = (
                    self._prepare_explicit_prompt_cache(
                        prompt_token_ids, kwargs["_mlx_cache_boundaries"], kwargs
                    )
                )
                prompt_tokens = mx.array(prompt_token_ids)
                return (
                    (
                        prompt_tokens[None, :],
                        None,
                        None,
                        {"prompt_cache": cache, "_mlx_explicit_cache": True},
                    ),
                    input_token_len,
                    cached_prompt_tokens,
                )
            (
                prompt_token_ids,
                prompt_cache_kwargs,
                cached_prompt_tokens,
            ) = self._prepare_reusable_prompt_cache(
                prompt_token_ids,
                prompt_cache_prefix_len,
                cache_ttl,
                **(
                    {"cache_salt": kwargs["cache_salt"]}
                    if kwargs.get("cache_salt") is not None
                    else {}
                ),
            )
            if (
                cache_ttl is not None
                and prompt_cache_prefix_len is not None
                and prompt_cache_kwargs
            ):
                kwargs["_anthropic_cache_created_tokens"] = max(
                    0, prompt_cache_prefix_len - cached_prompt_tokens
                )
            prompt_tokens = mx.array(prompt_token_ids)
            input_ids = prompt_tokens[None, :]
            pixel_values = mask = None
            kwargs = prompt_cache_kwargs
        elif native_ids is not None:
            # Expand encoder-produced placeholders in token space to match the image grid.
            image_processor = processor.image_processor
            image_inputs = image_processor(images=images, return_tensors="np")
            grid = image_inputs["image_grid_thw"]
            image_token_id = processor.image_token_id
            if prompt_token_ids.count(image_token_id) != len(grid):
                raise ValueError("Qwen4 requires one image placeholder per image")
            tokens_per_image = iter(grid.prod(axis=1) // image_processor.merge_size**2)
            expanded_ids: List[int] = []
            for token_id in prompt_token_ids:
                count = int(next(tokens_per_image)) if token_id == image_token_id else 1
                expanded_ids.extend([token_id] * count)
            input_ids = mx.array([expanded_ids])
            pixel_values = mx.array(image_inputs["pixel_values"])
            mask = mx.ones_like(input_ids)
            kwargs = {"image_grid_thw": mx.array(grid)}
            input_token_len = len(expanded_ids)
        else:
            prompt_tokens = mx.array(prompt_token_ids)
            image_token_index = getattr(self._model.config, "image_token_index", None)
            # Check if processor supports audio to avoid feature_extractor errors
            supports_audio = hasattr(processor, "feature_extractor") or (
                hasattr(processor, "audio_tokenizer")
                and processor.audio_tokenizer is not None
            )

            # For processors that don't support audio (like Qwen3VLProcessor),
            # explicitly set audio=None to prevent mlx-vlm from trying to process audio
            if not supports_audio:
                inputs = prepare_inputs(
                    processor=processor,
                    images=images,
                    audio=None,
                    prompts=prompt_str,
                    image_token_index=image_token_index,
                    resize_shape=resize_shape,
                )
            else:
                inputs = prepare_inputs(
                    processor=processor,
                    images=images,
                    prompts=prompt_str,
                    image_token_index=image_token_index,
                    resize_shape=resize_shape,
                )
            input_ids = inputs["input_ids"]
            pixel_values = inputs["pixel_values"]
            mask = inputs["attention_mask"]
            kwargs = {
                k: v
                for k, v in inputs.items()
                if k not in ["input_ids", "pixel_values", "attention_mask"]
            }
            input_token_len = int(mask.sum())
        return (
            (input_ids, pixel_values, mask, kwargs),
            input_token_len,
            cached_prompt_tokens,
        )

    def _prepare_chat_inputs(
        self, messages: List[Dict], generate_config: Optional[MLXGenerateConfig]
    ):
        cache_control = (
            generate_config.pop("_anthropic_cache_control", None)
            if generate_config
            else None
        )
        validate_messages_media(messages)
        messages = self._transform_messages(messages)  # type: ignore
        tools = generate_config.pop("tools", []) if generate_config else None
        if tools is not None and not isinstance(tools, list):
            tools = list(tools)

        model_family = self.model_family.model_family or self.model_family.model_name
        chat_template_kwargs: Dict[str, Any] = {}

        if QWEN4_MOE_ARCHITECTURE in (
            getattr(self.model_family, "architectures", None) or []
        ):
            chat_template_kwargs = (
                self._get_chat_template_kwargs_from_generate_config(
                    generate_config, self.reasoning_parser
                )
                or {}
            )
            chat_context_var.set(chat_template_kwargs)
            messages = qwen4_order_tool_images(messages)
            images = []
            for message in messages:
                for part in message.get("content") or []:
                    if part["type"] == "image":
                        if "vision" not in self.model_family.model_ability:
                            raise ValueError("This Qwen4 checkpoint accepts text only")
                        images.append(_decode_image(part["image"]))
                    elif part["type"] in ("video", "audio"):
                        raise ValueError("Qwen4 on MLX supports text and image inputs")
            inputs = {
                "prompt_token_ids": qwen4_prompt_ids(
                    self._tokenizer, messages, tools, chat_template_kwargs
                ),
                "multi_modal_data": {"image": images},
            }
            return inputs, tools, chat_template_kwargs, generate_config

        if "internvl2" not in model_family.lower():
            from qwen_vl_utils import process_vision_info

            chat_template_kwargs = (
                self._get_chat_template_kwargs_from_generate_config(
                    generate_config, self.reasoning_parser
                )
                or {}
            )
            chat_context_var.set(chat_template_kwargs)
            full_context_kwargs = chat_template_kwargs.copy()
            if (
                tools
                and self.model_family.chat_tool_parser_group
                in MULTIMODAL_CHAT_TEMPLATE_TOOL_PARSER_GROUPS
            ):
                full_context_kwargs["tools"] = tools
            chat_template = self.model_family.chat_template
            tokenizer = None
            if not chat_template:
                tokenizer = self._tokenizer
                if tokenizer is not None:
                    chat_template = getattr(tokenizer, "chat_template", None)
            if not chat_template:
                raise ValueError(
                    f"chat_template is required for model {self.model_uid}, but none was provided."
                )
            prompt = self.get_full_context(
                messages,
                chat_template,
                tokenizer=tokenizer,
                **full_context_kwargs,
            )
            prompt = self._prepare_reasoning_prompt(prompt, generate_config or {})
            images, video_inputs = process_vision_info(upright_images(messages))
            if video_inputs:
                raise ValueError("Not support video input now.")
            if not images:
                # With images, the processor decides about special tokens.
                prompt = drop_repeated_bos(prompt, self._tokenizer)
                full_prompt_tokens = (
                    self._tokenizer.encode(prompt) if cache_control else None
                )
                self._set_explicit_cache_boundaries(
                    messages,
                    prompt,
                    chat_template,
                    tokenizer,
                    full_context_kwargs,
                    cache_control,
                    generate_config,
                    full_prompt_tokens,
                )
                prefix_len = self._get_reusable_prompt_prefix_len(
                    messages,
                    prompt,
                    chat_template,
                    tokenizer,
                    full_context_kwargs.copy(),
                    cache_control,
                    full_prompt_tokens,
                )
                if prefix_len is not None:
                    if generate_config is None:
                        generate_config = MLXGenerateConfig()
                    generate_config["prompt_cache_prefix_len"] = prefix_len
                    if cache_control is not None:
                        generate_config["_anthropic_cache_ttl"] = cache_control["ttl"]
        else:
            prompt, images = self.get_specific_prompt(model_family, messages)  # type: ignore

        if not images:
            inputs = {
                "prompt": prompt,
            }
        elif len(images) == 1:
            inputs = {
                "prompt": prompt,
                "multi_modal_data": {"image": images[-1]},  # type: ignore
            }
        else:
            inputs = {
                "prompt": prompt,
                "multi_modal_data": {"image": images},  # type: ignore
            }
        return inputs, tools, chat_template_kwargs, generate_config

    def count_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ) -> int:
        return self._run_on_mlx_thread(
            self._count_chat_tokens, messages, generate_config
        )

    def _count_chat_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict]
    ) -> int:
        _, controls = self._prepare_chat_controls(generate_config)
        generate_config = dict(controls)
        if is_forced_tool_choice(generate_config):
            messages, generate_config, _ = prepare_forced_tools(
                messages, dict(generate_config)
            )
        inputs, _tools, _context, _config = self._prepare_chat_inputs(
            copy.deepcopy(messages),
            cast(Optional[MLXGenerateConfig], copy.deepcopy(generate_config)),
        )
        _prepared, count, _cached = self._prepare_inputs(inputs, {})
        return count

    def chat(
        self,
        messages: List[Dict],
        generate_config: Optional[MLXGenerateConfig] = None,
    ) -> Union[ChatCompletion, Iterator[ChatCompletionChunk]]:
        continuous_usage = continuous_usage_requested(
            cast(Optional[Dict[str, Any]], generate_config)
        )
        parallel, generate_config = self._prepare_chat_controls(generate_config)
        if is_forced_tool_choice(generate_config):
            messages, config, validators = prepare_forced_tools(
                messages, cast(Dict[str, Any], generate_config)
            )
            config["stream"] = False
            completion = self.chat(messages, cast(MLXGenerateConfig, config))
            assert isinstance(completion, dict)
            result = convert_forced_completion(completion, validators)
            if generate_config.get("stream"):
                return iter_forced_completion(
                    result,
                    (generate_config.get("stream_options") or {}).get(
                        "include_usage", False
                    ),
                )
            return result
        generate_config.pop("parallel_tool_calls", None)
        generate_config.pop("tool_choice", None)
        (
            inputs,
            tools,
            chat_template_kwargs,
            generate_config,
        ) = self._prepare_chat_inputs(messages, generate_config)
        generate_config = self._sanitize_generate_config(generate_config)
        generate_config["_mlx_structured_thinking"] = bool(
            chat_template_kwargs.get("enable_thinking")
        )

        stream = generate_config.get("stream", False)
        if stream:
            it = self.generate(inputs, generate_config)
            assert isinstance(it, Iterator)

            def _log_streaming_chunks():
                full_text = ""
                full_reasoning = ""
                for chunk in it:
                    choices = chunk.get("choices")
                    if choices:
                        first = choices[0]
                        delta = first.get("delta")
                        if isinstance(delta, dict):
                            delta_reasoning = delta.get("reasoning_content")
                            if isinstance(delta_reasoning, str):
                                full_reasoning += delta_reasoning
                            delta_text = delta.get("content")
                            if isinstance(delta_text, str):
                                full_text += delta_text
                        elif first.get("text"):
                            text = first["text"]
                            if text:
                                full_text += text  # type: ignore[arg-type]
                    yield chunk
                logger.debug(
                    "[MLX] Full accumulated output: reasoning=%r, content=%r",
                    full_reasoning,
                    full_text,
                )

            stream_ctx = with_continuous_usage(chat_template_kwargs, continuous_usage)
            if tools:
                result_chunks = self._to_tool_completion_chunks(
                    _log_streaming_chunks(),
                    with_prompt_reasoning(stream_ctx, inputs, self.reasoning_parser),
                    tools,
                )
                return (
                    single_tool_chunks(result_chunks)
                    if parallel is False
                    else result_chunks
                )
            return self._to_chat_completion_chunks(
                _log_streaming_chunks(), self.reasoning_parser, stream_ctx
            )
        else:
            c = self.generate(inputs, generate_config)
            assert not isinstance(c, Iterator)
            if tools:
                token = chat_context_var.set(
                    with_prompt_reasoning(
                        chat_template_kwargs, inputs, self.reasoning_parser
                    )
                )
                try:
                    result = self._post_process_completion(
                        self.model_family, self.model_uid, c, tools
                    )
                finally:
                    chat_context_var.reset(token)
                return single_tool_completion(result) if parallel is False else result
            return self._to_chat_completion(c, self.reasoning_parser)
