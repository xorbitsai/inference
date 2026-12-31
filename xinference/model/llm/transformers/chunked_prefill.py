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
"""Chunked prefill engine for the transformers engine.

The regular batching implementation forwards whole prompts and keeps one dense
KV cache for the entire batch.  Long prompts therefore block the other requests
in the step, and every request pays the memory of the longest one.

This engine splits prompts into chunks and schedules one chunk per step for
each prefill request, using :mod:`~xinference.model.llm.transformers.kv_cache`
to keep exactly the computed tokens in memory.  Decode requests run every step
in parallel with the prefill chunks, so a long prompt no longer stalls short
generations, and memory scales with the real token counts instead of the
padded batch length.

The design intentionally stays within the Hugging Face forward contract:
``input_ids``, a full-length 2D ``attention_mask`` (padded cache positions are
masked with 0), absolute ``position_ids`` and a ``DynamicCache``.  A model only
enables the path after a probe proves that chunked and padded forwards match
the plain forward pass (see :meth:`ChunkedPrefillEngine.probe`).
"""

import inspect
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import TopPLogitsWarper

from ....device_utils import empty_cache
from ....types import max_tokens_field
from ...scheduler.request import InferenceRequest
from . import prefill_sdpa as sdpa
from .kv_cache import (
    CacheTraits,
    KVCachePool,
    KVStorageError,
    RequestKVCache,
    analyse_cache,
    gather_batch_cache,
    scatter_batch_cache,
)
from .prefix_cache import (
    DEFAULT_PREFIX_CACHE_BYTES,
    DEFAULT_PREFIX_CACHE_ENTRIES,
    DEFAULT_PREFIX_CACHE_MIN_TOKENS,
    PrefixCache,
)
from .utils import (
    _decode_visible_tokens,
    _find_stop_sequence,
    _get_completion,
    _get_token_from_logits,
    _hold_stop_prefix,
    _use_repetition_penalty,
    _widen_fp16_scores,
    get_max_src_len,
    prepare_logits_processor,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192
DEFAULT_PREFILL_CHUNK_SIZE = 4096
DEFAULT_MAX_PADDING_RATIO = 3.0
DEFAULT_MAX_BATCH_CACHE_BYTES = 1 << 30
_PROBE_TOKENS = 8
# Limit full-vocabulary tensors for both processing and pending random draws.
_MAX_SAMPLING_ELEMENTS = 1 << 20
# Batch short histories together. Above this size, keep repetition-penalty
# histories within a factor of two instead of padding to an outlier.
_MIN_HISTORY_BUCKET = 4096
_SamplingParams = Tuple[float, float, float, int]
_SamplingGroup = Tuple[_SamplingParams, int]


def _positive_int(value, default: int) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _pad_token_id(tokenizer) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    try:
        return int(pad) if pad is not None else 0
    except (TypeError, ValueError):
        return 0


def _batched_top_p(scores: torch.Tensor, top_p: float) -> torch.Tensor:
    """Match TopPLogitsWarper with min_tokens_to_keep=1 for each request."""
    # Reuse one row of sort workspace. A matrix-wide CUDA cumsum can also
    # round differently at the nucleus boundary in low precision.
    values = torch.empty_like(scores[0])
    indices = torch.empty_like(values, dtype=torch.long)
    remove = torch.zeros_like(scores, dtype=torch.bool)
    for row, mask in zip(scores, remove):
        torch.sort(row, out=(values, indices))
        below = values.softmax(dim=-1).cumsum(dim=-1) <= 1 - top_p
        # Leave the highest-scoring token unmasked, even at a rounded cutoff.
        mask.scatter_(0, indices[:-1], below[:-1])
    return scores.masked_fill(remove, -math.inf)


def build_batch_inputs(
    caches: Sequence[RequestKVCache],
    chunks: Sequence[Sequence[int]],
    device: torch.device,
):
    """Build padded input ids / positions / attention mask for one forward.

    The chunks are left-padded with zeros inside the batch (a row's real tokens
    are its right-most columns), matching the way the gathered cache is
    left-padded.  All tensors are created with vectorised torch ops so there is
    at most one host-to-device copy per tensor.
    """
    chunk_len = max((len(chunk) for chunk in chunks), default=1)
    lengths = [int(cache.length) for cache in caches]
    padded_cache_len = max(lengths) if lengths else 0

    padded_chunks = [
        [0] * (chunk_len - len(chunk)) + [int(token) for token in chunk]
        for chunk in chunks
    ]
    input_ids = torch.tensor(padded_chunks, dtype=torch.long, device=device)

    n = torch.tensor([len(chunk) for chunk in chunks], dtype=torch.long, device=device)
    cache_len = torch.tensor(lengths, dtype=torch.long, device=device)
    arange = torch.arange(chunk_len, dtype=torch.long, device=device)
    start = chunk_len - n
    new_mask = arange.unsqueeze(0) >= start.unsqueeze(1)
    positions = cache_len.unsqueeze(1) + (arange.unsqueeze(0) - start.unsqueeze(1))
    position_ids = torch.where(
        new_mask,
        positions,
        torch.zeros((), dtype=torch.long, device=device),
    )

    cols = torch.arange(padded_cache_len + chunk_len, dtype=torch.long, device=device)
    cache_region = (cols.unsqueeze(0) < padded_cache_len) & (
        cols.unsqueeze(0) >= (padded_cache_len - cache_len).unsqueeze(1)
    )
    chunk_region = cols.unsqueeze(0) >= (padded_cache_len + chunk_len - n).unsqueeze(1)
    attention_mask = (cache_region | chunk_region).to(torch.long)
    return input_ids, position_ids, attention_mask, padded_cache_len


class _DecodeGroup:
    """A set of requests sharing one persistent dense decode cache.

    While the group membership and the per-row logical lengths stay consistent,
    decode steps reuse ``cache`` directly instead of rebuilding the whole batch
    cache every step (the expensive gather).  When membership changes the cache
    is flushed back into the per-request exact storage first.
    """

    __slots__ = ("reqs", "lengths", "cache", "cache_len")

    def __init__(self, reqs: List[Any], lengths: List[int]):
        self.reqs: List[Optional[Any]] = list(reqs)
        self.lengths = list(lengths)
        self.cache = None
        self.cache_len = 0

    def membership_matches(self, reqs: Sequence[Any]) -> bool:
        if len(reqs) != len(self.reqs):
            return False
        return all(a is b for a, b in zip(self.reqs, reqs))


class ChunkedPrefillEngine:
    """Builds and runs chunked-prefill batch steps for one loaded model."""

    def __init__(self, model_obj: Any, model_config: Dict[str, Any]):
        self._model_obj = model_obj
        self._model = model_obj._model
        self._tokenizer = model_obj._tokenizer
        self._model_uid = getattr(model_obj, "model_uid", "model")
        self._config = self._sanitize_config(model_config)
        self._traits: Optional[CacheTraits] = None
        self._pool: Optional[KVCachePool] = None
        self._disabled_reason: Optional[str] = None
        self._input_device: Optional[torch.device] = None
        self._cache_kwarg: str = "cache"
        self._logits_to_keep_supported: bool = False
        self._pad_token_id: int = 0
        self._peak_cache_bytes = 0
        self._decode_cache_enabled = False
        self._direct_prefill = False
        self._continuation_mask: Optional[sdpa.MaskFactory] = None
        self._decode_groups: Dict[Tuple[int, ...], _DecodeGroup] = {}
        self._prefix_cache: Optional[PrefixCache] = None
        self._decode_cache_hits = 0
        self._step_stats: Dict[str, float] = {
            "steps": 0.0,
            "prefill_tokens": 0.0,
            "decode_tokens": 0.0,
            "forwards": 0.0,
        }

    # ------------------------------------------------------------------
    # configuration / capabilities
    # ------------------------------------------------------------------
    @staticmethod
    def _sanitize_config(model_config: Dict[str, Any]) -> Dict[str, Any]:
        max_num_seqs = _positive_int(model_config.get("max_num_seqs"), 16)
        budget = _positive_int(
            model_config.get("max_num_batched_tokens"), DEFAULT_MAX_NUM_BATCHED_TOKENS
        )
        budget = max(budget, max_num_seqs)
        chunk_size = _positive_int(
            model_config.get("prefill_chunk_size"), DEFAULT_PREFILL_CHUNK_SIZE
        )
        chunk_size = min(chunk_size, budget)
        try:
            padding_ratio = float(
                model_config.get("max_padding_ratio", DEFAULT_MAX_PADDING_RATIO)
            )
        except (TypeError, ValueError):
            padding_ratio = DEFAULT_MAX_PADDING_RATIO
        block_size = _positive_int(model_config.get("kv_cache_block_size"), 64)
        try:
            max_batch_cache_bytes = int(
                model_config.get("max_batch_cache_bytes")
                or DEFAULT_MAX_BATCH_CACHE_BYTES
            )
        except (TypeError, ValueError):
            max_batch_cache_bytes = DEFAULT_MAX_BATCH_CACHE_BYTES
        max_batch_cache_bytes = max(1, max_batch_cache_bytes)
        return {
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": budget,
            "prefill_chunk_size": chunk_size,
            "max_padding_ratio": max(0.0, padding_ratio),
            "kv_cache_block_size": block_size,
            "max_batch_cache_bytes": max_batch_cache_bytes,
            "enable_decode_cache": bool(model_config.get("enable_decode_cache", True)),
            "enable_direct_prefill": bool(
                model_config.get("enable_direct_prefill", True)
            ),
            "enable_prefix_cache": bool(model_config.get("enable_prefix_cache", False)),
            "enable_lpm_scheduling": bool(
                model_config.get("enable_lpm_scheduling", True)
            ),
            "enable_overlap_scheduling": bool(
                model_config.get("enable_overlap_scheduling", True)
            ),
            "prefill_schedule_policy": str(
                model_config.get("prefill_schedule_policy", "fcfs")
            ),
            "prefix_cache_max_bytes": max(
                1,
                _positive_int(
                    model_config.get("prefix_cache_max_bytes"),
                    DEFAULT_PREFIX_CACHE_BYTES,
                ),
            ),
            "prefix_cache_max_entries": max(
                1,
                _positive_int(
                    model_config.get("prefix_cache_max_entries"),
                    DEFAULT_PREFIX_CACHE_ENTRIES,
                ),
            ),
            "prefix_cache_min_tokens": max(
                1,
                _positive_int(
                    model_config.get("prefix_cache_min_tokens"),
                    DEFAULT_PREFIX_CACHE_MIN_TOKENS,
                ),
            ),
            "enabled": bool(model_config.get("enable_chunked_prefill", True)),
        }

    @property
    def config(self) -> Dict[str, Any]:
        return self._config

    @property
    def traits(self) -> Optional[CacheTraits]:
        return self._traits

    @property
    def pool(self) -> Optional[KVCachePool]:
        return self._pool

    @property
    def supported(self) -> bool:
        return self._traits is not None and self._pool is not None

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    @property
    def decode_cache_enabled(self) -> bool:
        return self._decode_cache_enabled

    def capabilities(self) -> Optional[Dict[str, Any]]:
        if not self.supported:
            return None
        assert self._traits is not None
        return {
            "max_num_seqs": self._config["max_num_seqs"],
            "max_num_batched_tokens": self._config["max_num_batched_tokens"],
            "prefill_chunk_size": self._config["prefill_chunk_size"],
            "max_padding_ratio": self._config["max_padding_ratio"],
            "max_batch_cache_bytes": self._config["max_batch_cache_bytes"],
            "kv_bytes_per_token": self.kv_bytes_per_token(),
            "uniform_prefill_chunks": self._traits.uniform_chunk_required,
            "min_sliding_window": self._traits.min_sliding_window,
            "decode_cache": self._decode_cache_enabled,
            "prefix_cache": self._prefix_cache is not None,
            "lpm_scheduling": (
                self._prefix_cache is not None
                and bool(self._config.get("enable_lpm_scheduling", True))
            ),
            "overlap_scheduling": bool(
                self._config.get("enable_overlap_scheduling", True)
            ),
            "prefix_cache_min_tokens": (
                self._prefix_cache.min_tokens if self._prefix_cache is not None else 0
            ),
            "prefill_schedule_policy": str(
                self._config.get("prefill_schedule_policy", "fcfs")
            ),
        }

    def kv_bytes_per_token(self) -> int:
        """Device memory of one token of key+value states, all layers."""
        if self._traits is None:
            return 0
        total = 0
        for layer_traits in self._traits.layers:
            if not layer_traits.attention:
                continue
            element_size = 2
            if layer_traits.kv_dtype is not None:
                try:
                    element_size = torch.tensor(
                        [], dtype=layer_traits.kv_dtype
                    ).element_size()
                except TypeError:  # pragma: no cover - defensive
                    element_size = 2
            assert layer_traits.num_heads is not None
            assert layer_traits.head_dim is not None
            total += (
                layer_traits.num_heads
                * layer_traits.head_dim
                * element_size
                * 2  # key and value
            )
        return int(total)

    def cache_memory_bytes(self) -> int:
        return self._pool.memory_bytes() if self._pool is not None else 0

    def peak_cache_memory_bytes(self) -> int:
        return self._peak_cache_bytes

    def stats(self) -> Dict[str, float]:
        stats = dict(self._step_stats)
        stats["decode_cache_hits"] = float(self._decode_cache_hits)
        if self._prefix_cache is not None:
            stats["prefix_cache_hits"] = float(self._prefix_cache.hits)
            stats["prefix_cache_saved_tokens"] = float(self._prefix_cache.saved_tokens)
            stats["prefix_cache_bytes"] = float(self._prefix_cache.memory_bytes)
        return stats

    # ------------------------------------------------------------------
    # probing
    # ------------------------------------------------------------------
    def probe(self) -> bool:
        """Detect whether the loaded model can run on the chunked path.

        A short forward pass is executed to inspect the cache layout, then a
        chunked continuation and a padded multi-request forward are compared
        against plain forwards.  Any mismatch disables the path, so a model
        with unusual attention semantics silently keeps using the previous
        batching implementation.
        """
        if not self._config["enabled"]:
            self._disabled_reason = "chunked prefill disabled by model config"
            return False
        if not (
            hasattr(DynamicCache, "get_mask_sizes")
            and hasattr(DynamicCache, "get_query_offset")
        ):
            self._disabled_reason = (
                "installed transformers has no layer-based Cache API"
            )
            return False
        try:
            self._input_device = self._detect_input_device()
            self._cache_kwarg = self._detect_cache_kwarg()
            self._logits_to_keep_supported = self._detect_logits_to_keep()
            self._pad_token_id = _pad_token_id(self._tokenizer)
            probe_ids = self._probe_token_ids()
            template_cache = self._probe_cache(probe_ids)
            traits = analyse_cache(
                template_cache, self._model_obj.get_runtime_context_length()
            )
            self._traits = traits
            self._pool = KVCachePool(
                traits, block_size=self._config["kv_cache_block_size"]
            )
            self._direct_prefill = False
            self._continuation_mask = None
            self._self_test(probe_ids)
            # The persistent decode cache cannot be rebuilt from a trimmed
            # sliding-window dense cache without extra work, so keep the simple
            # per-step gather for those models.
            self._decode_cache_enabled = (
                bool(self._config.get("enable_decode_cache", True))
                and not self._traits.has_sliding
            )
            if (
                bool(self._config.get("enable_prefix_cache", False))
                and not self._traits.has_sliding
                # Cached prefixes are looked up by token ids only, but their
                # key/value states depend on the LoRA that computed them.
                and len(getattr(self._model_obj, "_peft_model", None) or []) < 2
            ):
                assert self._pool is not None
                self._prefix_cache = PrefixCache(
                    self._traits,
                    self._config["kv_cache_block_size"],
                    max_bytes=int(self._config["prefix_cache_max_bytes"]),
                    max_entries=int(self._config["prefix_cache_max_entries"]),
                    min_tokens=int(self._config["prefix_cache_min_tokens"]),
                )
        except KVStorageError as exc:
            self._disabled_reason = str(exc)
            logger.info("Chunked prefill disabled for %s: %s", self._model_uid, exc)
            return False
        except Exception as exc:  # pragma: no cover - defensive
            if sdpa.is_device_error(exc):
                raise
            self._disabled_reason = f"probe failed: {exc.__class__.__name__}: {exc}"
            logger.warning(
                "Chunked prefill probe failed for %s: %s",
                self._model_uid,
                exc,
                exc_info=True,
            )
            return False
        finally:
            empty_cache()
        logger.info(
            "Chunked prefill enabled for %s (%s, uniform_chunks=%s)",
            self._model_uid,
            self._traits,
            self._traits.uniform_chunk_required,
        )
        return True

    def _detect_input_device(self) -> torch.device:
        try:
            embed = self._model.get_input_embeddings()
            return embed.weight.device
        except Exception as exc:  # pragma: no cover - defensive
            if sdpa.is_device_error(exc):
                raise
            device = getattr(self._model_obj, "_device", "cpu")
            if isinstance(device, str) and device != "auto":
                return torch.device(device)
            return next(self._model.parameters()).device

    def _detect_cache_kwarg(self) -> str:
        try:
            params = inspect.signature(self._model.forward).parameters
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return "cache"
        if "cache" in params:
            return "cache"
        if "past_key_values" in params:
            return "past_key_values"
        return "cache"

    def _detect_logits_to_keep(self) -> bool:
        try:
            params = inspect.signature(self._model.forward).parameters
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return False
        return "logits_to_keep" in params

    def _probe_token_ids(self) -> List[int]:
        tokenizer = self._tokenizer
        candidates = [
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        ]
        valid = [int(tok) for tok in candidates if tok is not None and int(tok) >= 0]
        base = valid[0] if valid else 1
        vocab = getattr(tokenizer, "vocab_size", None)
        if vocab is None:
            vocab = getattr(self._model.config, "vocab_size", None)
        if vocab is None:
            try:
                vocab = self._model.config.get_text_config().vocab_size
            except Exception as exc:
                if sdpa.is_device_error(exc):
                    raise
                vocab = None
        ids = [base] * _PROBE_TOKENS
        # Mix in a few ordinary ids when they are inside the vocabulary, so the
        # probe does not only exercise one embedding.
        if vocab:
            for offset in range(4):
                token = (base + 17 * (offset + 1)) % max(2, int(vocab))
                ids[2 + offset] = token
        return ids

    def _probe_cache(self, probe_ids: List[int]):
        segment = torch.tensor([probe_ids], dtype=torch.long, device=self._input_device)
        with torch.inference_mode():
            out = self._model(input_ids=segment, use_cache=True)
        return self._get_output_cache(out)

    @staticmethod
    def _get_output_cache(out):
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        return cache

    def _raw_forward_logits(self, token_ids: List[int]) -> torch.Tensor:
        segment = torch.tensor([token_ids], dtype=torch.long, device=self._input_device)
        kwargs: Dict[str, Any] = {"input_ids": segment, "use_cache": False}
        if self._logits_to_keep_supported:
            kwargs["logits_to_keep"] = 1
        with torch.inference_mode():
            out = self._model(**kwargs)
        return self._last_logits(out.logits)

    @staticmethod
    def _last_logits(logits: torch.Tensor) -> torch.Tensor:
        if logits.dim() == 3:
            return logits[:, -1, :]
        return logits

    def _self_test(self, probe_ids: List[int]) -> None:
        """Compare chunked/padded forwards with plain forwards on the model."""
        assert self._traits is not None and self._pool is not None
        reference = self._raw_forward_logits(probe_ids)

        # 1) single-request chunked prefill
        cache = self._pool.create("self-test")
        cache.reserve(len(probe_ids))
        chunks = [probe_ids[:3], probe_ids[3:6], probe_ids[6:]]
        logits = None
        for chunk in chunks:
            logits = self._forward_arrays([cache], [chunk])
        assert logits is not None
        self._assert_close("chunked prefill", logits[0], reference[0])
        self._pool.free("self-test")

        # 2) padded multi-request decode
        long_ids = list(probe_ids)
        short_ids = list(probe_ids[:5])
        long_ref = self._raw_forward_logits(long_ids)
        short_ref = self._raw_forward_logits(short_ids)
        long_token = int(long_ref[0].argmax())
        short_token = int(short_ref[0].argmax())

        def _prefill(name, ids):
            cache = self._pool.create(name)
            cache.reserve(len(ids))
            self._forward_arrays([cache], [ids])
            return cache

        long_cache = _prefill("long", long_ids)
        short_cache = _prefill("short", short_ids)
        batched = self._forward_arrays(
            [long_cache, short_cache], [[long_token], [short_token]]
        )
        solo_long = _prefill("solo-long", long_ids)
        solo_short = _prefill("solo-short", short_ids)
        solo_long_logits = self._forward_arrays([solo_long], [[long_token]])
        solo_short_logits = self._forward_arrays([solo_short], [[short_token]])
        self._assert_decode_match("padded decode long", batched[0], solo_long_logits[0])
        self._assert_decode_match(
            "padded decode short", batched[1], solo_short_logits[0]
        )
        for name in ("long", "short", "solo-long", "solo-short"):
            self._pool.free(name)

        # 3) hybrid models must not pad the chunk dimension: batch equal chunks.
        #    Cache lengths may differ, the padded cache dimension is masked.
        if self._traits.uniform_chunk_required:
            ids_a = list(probe_ids)
            ids_b = list(reversed(probe_ids))
            cache_a = self._pool.create("chunk-a")
            cache_a.reserve(len(ids_a))
            self._forward_arrays([cache_a], [ids_a[:4]])
            cache_b = self._pool.create("chunk-b")
            cache_b.reserve(len(ids_b))
            self._forward_arrays([cache_b], [ids_b[:2]])
            solo_a = self._pool.create("solo-chunk-a")
            solo_a.reserve(len(ids_a))
            self._forward_arrays([solo_a], [ids_a[:4]])
            solo_a_logits = self._forward_arrays([solo_a], [ids_a[4:7]])
            solo_b = self._pool.create("solo-chunk-b")
            solo_b.reserve(len(ids_b))
            self._forward_arrays([solo_b], [ids_b[:2]])
            solo_b_logits = self._forward_arrays([solo_b], [ids_b[2:5]])
            batched = self._forward_arrays([cache_a, cache_b], [ids_a[4:7], ids_b[2:5]])
            self._assert_close("equal-chunk batch a", batched[0], solo_a_logits[0])
            self._assert_close("equal-chunk batch b", batched[1], solo_b_logits[0])
            self._assert_close(
                "equal-chunk full a",
                batched[0],
                self._raw_forward_logits(ids_a[:7])[0],
            )
            self._assert_close(
                "equal-chunk full b",
                batched[1],
                self._raw_forward_logits(ids_b[:5])[0],
            )
            for name in (
                "chunk-a",
                "chunk-b",
                "solo-chunk-a",
                "solo-chunk-b",
            ):
                self._pool.free(name)

        self._direct_prefill, self._continuation_mask = self._probe_continuation(
            probe_ids, reference
        )

    def _probe_continuation(
        self, ids: List[int], reference: torch.Tensor
    ) -> Tuple[bool, Optional[sdpa.MaskFactory]]:
        """Opt in independently. A rejected optimization must not disable batching."""
        traits = self._traits
        assert traits is not None
        if traits.has_sliding or not sdpa.standard_decoder(self._model):
            return False, None

        prefix = RequestKVCache(traits)
        prefix_ids, chunk = ids[:3], ids[3:]

        direct = self._config["enable_direct_prefill"]

        def check(factory: Optional[sdpa.MaskFactory]) -> None:
            # Copy the prefix for each attempt. Never retry on a cache that
            # may already have consumed part of the chunk.
            trial = RequestKVCache(traits)
            trial.reserve(len(ids))
            trial.copy_from(prefix, prefix.length)
            pending = self._launch_arrays_once(
                [trial], [chunk], direct=direct, mask_factory=factory, probing=True
            )
            result = self._finish_arrays(pending)
            self._assert_close("continuation", result[0], reference[0])
            if direct:
                for layer in traits.layers:
                    if not layer.attention:
                        continue
                    before = prefix.attention_state(layer.idx)
                    after = trial.attention_state(layer.idx)
                    if (
                        before is None
                        or after is None
                        or any(
                            not torch.equal(old, new[:, :, : prefix.length])
                            for old, new in zip(before, after)
                        )
                    ):
                        raise KVStorageError("Direct append modified the cached prefix")

        try:
            self._forward_arrays([prefix], [prefix_ids])
            if direct:
                check(None)
        except Exception as exc:
            if sdpa.is_device_error(exc):
                raise
            logger.debug("Direct KV append unavailable", exc_info=True)
            direct = False

        if prefix.length != len(prefix_ids) or self._input_device is None:
            return False, None
        factory = sdpa.probe_mask(
            self._model, traits, self._input_device, prefix.length, len(chunk), check
        )
        return direct, factory

    def _tolerance(self) -> float:
        # Continuing a sequence in a new chunk is not bit-exact against a full
        # prefill even in the native implementation (the chunked delta rule and
        # the attention kernels accumulate in a different order).  The probe is
        # a layout check, so the threshold is loose for low precision weights and
        # tight for float32.
        dtype = None
        if self._traits is not None:
            for layer_traits in self._traits.layers:
                if layer_traits.kv_dtype is not None:
                    dtype = layer_traits.kv_dtype
                    break
        if dtype == torch.float32:
            return 0.05
        return 2.0

    def _assert_close(self, name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        diff = (got.float() - ref.float()).abs().max().item()
        if not math.isfinite(diff) or diff > self._tolerance():
            raise KVStorageError(
                f"{name} probe mismatch (max logit diff {diff:.4g}); model keeps the "
                f"previous batching path"
            )

    def _assert_decode_match(
        self, name: str, got: torch.Tensor, ref: torch.Tensor
    ) -> None:
        if int(got.argmax()) != int(ref.argmax()):
            raise KVStorageError(f"{name} probe produced a different token")
        self._assert_close(name, got, ref)

    # ------------------------------------------------------------------
    # request preparation
    # ------------------------------------------------------------------
    def _copy_cached_prefix(self, req: InferenceRequest, cache: RequestKVCache) -> int:
        """Seed ``cache`` with a cached prompt prefix, returning its length."""
        if self._prefix_cache is None or self._traits is None:
            return 0
        prompt = req.prompt_tokens or []
        if len(prompt) < 2:
            return 0
        try:
            matched, entry = self._prefix_cache.match(prompt)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Prefix cache lookup failed: %s", e)
            self._prefix_cache = None
            return 0
        if entry is None or matched <= 0:
            return 0
        # Keep at least one prompt token to compute the next-token logits.
        matched = min(matched, len(prompt) - 1)
        if matched < self._prefix_cache.min_tokens:
            return 0
        if self._traits.has_linear and matched != len(entry.tokens):
            # Linear-attention state is only valid exactly at a boundary that
            # was actually computed for this token stream.
            return 0
        try:
            cache.copy_from(entry.cache, matched)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Prefix cache copy failed: %s", e)
            return 0
        if cache.length <= 0:  # pragma: no cover - defensive
            return 0
        self._prefix_cache.record_hit(matched)
        req.extra_kwargs["chunked_prefix_len"] = matched
        return matched

    def _maybe_cache_prefix(self, req: InferenceRequest, cache: RequestKVCache) -> None:
        """Snapshot a request's prompt KV once its prefill has completed."""
        if self._prefix_cache is None:
            return
        prompt = req.prompt_tokens or []
        if len(prompt) < self._prefix_cache.min_tokens or cache.length < len(prompt):
            return
        try:
            self._prefix_cache.add(prompt, cache)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Prefix cache insert failed, disabling it: %s", e)
            self._prefix_cache.clear()
            self._prefix_cache = None

    def prefetch_requests(self, req_list: List[InferenceRequest]) -> None:
        """Prepare prompt token ids without touching the per-request KV cache.

        Safe to run from a worker thread: the scheduler uses it to tokenize
        waiting requests while the GPU is busy (lower TTFT under load) and to
        rank admission by prefix-cache hits.  A failing template/processor is
        recorded as a terminal error on that request only, so it cannot poison
        its neighbours in a later admission step.
        """
        if not self.supported:
            return
        for req in req_list:
            if (
                not req.is_prefill
                or req.stopped
                or req.extra_kwargs.get("chunk_prompt_tokens")
            ):
                continue
            try:
                self._model_obj.prepare_batch_inference([req])
                if req.stopped:
                    continue
                if not req.extra_kwargs.get("chunk_prompt_tokens"):
                    prompt = (
                        req.full_prompt if req.full_prompt is not None else req.prompt
                    )
                    token_ids = self._model_obj.build_prompt_token_ids([prompt], [req])[
                        0
                    ]
                    req.extra_kwargs["chunk_prompt_tokens"] = [
                        int(token) for token in token_ids
                    ]
            except Exception as e:
                logger.warning(
                    "Prompt preparation failed for request %s: %s",
                    req.request_id,
                    e,
                )
                req.stopped = True
                req.error_msg = str(e)

    def prefix_match_length(self, tokens: Sequence[int]) -> int:
        """Length of the cached prompt prefix that ``tokens`` can reuse."""
        if self._prefix_cache is None or self._traits is None:
            return 0
        if len(tokens) < 2:
            return 0
        try:
            matched, entry = self._prefix_cache.match(tokens)
        except Exception:  # pragma: no cover - defensive
            return 0
        if entry is None or matched <= 0:
            return 0
        matched = min(matched, len(tokens) - 1)
        if matched < self._prefix_cache.min_tokens:
            return 0
        if self._traits.has_linear and matched != len(entry.tokens):
            return 0
        return matched

    def prepare_requests(self, req_list: List[InferenceRequest]) -> None:
        """Tokenize prompts and initialise per-request cache state."""
        pending = [
            req
            for req in req_list
            if req.is_prefill and not req.extra_kwargs.get("chunk_prefill_ready")
        ]
        if not pending:
            return
        # Requests prepared on the worker thread already carry their token ids
        # (and their rendered prompt/tools); do not render them a second time
        # on the scheduler loop.
        unprepared = [
            req for req in pending if not req.extra_kwargs.get("chunk_prompt_tokens")
        ]
        if unprepared:
            try:
                self._model_obj.prepare_batch_inference(unprepared)
            except Exception as e:
                # Isolate a failing prompt so its neighbours in the same
                # admission step still make progress.
                logger.warning("Batch prompt preparation failed: %s", e)
                for req in unprepared:
                    if req.stopped:
                        continue
                    try:
                        self._model_obj.prepare_batch_inference([req])
                    except Exception as req_exc:
                        req.stopped = True
                        req.error_msg = str(req_exc)
        alive = [req for req in pending if not req.stopped]
        if not alive:
            return
        missing = [
            req for req in alive if not req.extra_kwargs.get("chunk_prompt_tokens")
        ]
        if missing:
            prompts = [
                req.full_prompt if req.full_prompt is not None else req.prompt
                for req in missing
            ]
            try:
                token_ids_list = self._model_obj.build_prompt_token_ids(
                    prompts, missing
                )
            except Exception as e:
                logger.warning("Batch prompt tokenization failed: %s", e)
                token_ids_list = None
            if token_ids_list is None:
                for req, prompt in zip(missing, prompts):
                    try:
                        token_ids = self._model_obj.build_prompt_token_ids(
                            [prompt], [req]
                        )[0]
                        req.extra_kwargs["chunk_prompt_tokens"] = [
                            int(token) for token in token_ids
                        ]
                    except Exception as req_exc:
                        req.stopped = True
                        req.error_msg = str(req_exc)
            else:
                for req, token_ids in zip(missing, token_ids_list):
                    req.extra_kwargs["chunk_prompt_tokens"] = [
                        int(token) for token in token_ids
                    ]
        alive = [req for req in pending if not req.stopped]
        if not alive:
            return
        context_len = self._model_obj.get_context_len()
        for req in alive:
            try:
                token_ids = req.extra_kwargs.pop("chunk_prompt_tokens", None)
                if token_ids is None:  # pragma: no cover - defensive
                    logger.warning(
                        "Prepared request is missing its prompt tokens; skipping it"
                    )
                    req.stopped = True
                    req.error_msg = "Prompt preparation failed"
                    continue
                token_ids = [int(token) for token in token_ids]
                max_src_len = get_max_src_len(context_len, req)
                if max_src_len < 0:
                    req.stopped = True
                    req.error_msg = "Max tokens exceeds model's max length"
                    continue
                req.prompt_tokens = token_ids[-max_src_len:]
                resolved_max_new_tokens = self._resolve_max_new_tokens(req, context_len)
                if resolved_max_new_tokens <= 0:
                    req.stopped = True
                    req.error_msg = "Max tokens exceeds model's max length"
                    continue
                assert self._pool is not None
                cache = self._pool.create(req)
                cache.reserve(len(req.prompt_tokens))
                req.extra_kwargs["chunk_prefill_computed"] = self._copy_cached_prefix(
                    req, cache
                )
                req.extra_kwargs["chunk_prefill_ready"] = True
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Failed to prepare chunked prefill request: %s", exc)
                req.stopped = True
                req.error_msg = str(exc)

    def _resolve_max_new_tokens(self, req: InferenceRequest, context_len: int) -> int:
        max_new_tokens = int(
            req.sanitized_generate_config.get("max_tokens")
            or max_tokens_field.default
            or 0
        )
        if max_new_tokens == 0:
            max_new_tokens = context_len - len(req.prompt_tokens)
            logger.debug("No max_tokens set, setting to: %s", max_new_tokens)
        req.effective_max_new_tokens = max_new_tokens
        # ``get_generate_configs`` reads the sanitized config, so record the
        # resolved budget there too: a server may pass max_tokens=None and rely
        # on the model-side default, and some chat configs omit the field.
        req.sanitized_generate_config["max_tokens"] = int(max_new_tokens)
        return int(max_new_tokens)

    # ------------------------------------------------------------------
    # forward execution
    # ------------------------------------------------------------------
    def _start_offset(self, req: InferenceRequest) -> int:
        assert self._pool is not None
        cache = self._pool.get(req)
        return cache.length if cache is not None else 0

    def remaining_prefill_tokens(self, req: InferenceRequest) -> int:
        if not req.is_prefill:
            return 0
        computed = int(req.extra_kwargs.get("chunk_prefill_computed", 0))
        return max(0, len(req.prompt_tokens or []) - computed)

    def run_batch(
        self, group: Sequence[Tuple[InferenceRequest, int]]
    ) -> List[InferenceRequest]:
        """Run one physical forward for ``group`` (launch + finish)."""
        pending = self.launch_batch(group)
        return self.finish_batch(pending)

    def launch_batch(self, group: Sequence[Tuple[InferenceRequest, int]]):
        """Start one physical forward without waiting for its result.

        The scheduler launches all groups of a step before finishing any of
        them, so host-side work for later groups overlaps the GPU kernels of
        earlier ones (the decode cache reuse makes the groups independent).
        """
        if not group:
            return None
        assert self._pool is not None
        if self._decode_cache_enabled and all(
            not req.is_prefill for req, _tokens in group
        ):
            return self._launch_decode_group(group)
        caches: List[RequestKVCache] = []
        chunks: List[List[int]] = []
        for req, token_count in group:
            cache = self._pool.get(req)
            if cache is None:  # pragma: no cover - defensive
                raise KVStorageError("missing per-request KV cache")
            caches.append(cache)
            if req.is_prefill:
                offset = int(req.extra_kwargs.get("chunk_prefill_computed", 0))
                chunk = req.prompt_tokens[offset : offset + token_count]
                if not chunk:  # pragma: no cover - defensive
                    raise KVStorageError("empty prefill chunk")
            else:
                last_token = req.new_tokens[-1] if req.new_tokens else None
                if last_token is None:  # pragma: no cover - defensive
                    raise KVStorageError("decode request has no generated token")
                chunk = [int(last_token)]
            chunks.append(chunk)
        arrays = self._launch_arrays(caches, chunks)
        self._step_stats["forwards"] += 1
        return {
            "kind": "prefill",
            "group": group,
            "caches": caches,
            "chunks": chunks,
            "arrays": arrays,
        }

    def finish_batch(self, pending) -> List[InferenceRequest]:
        if pending is None:
            return []
        if pending["kind"] == "decode":
            return self._finish_decode_group(pending)
        arrays = pending["arrays"]
        logits = self._finish_arrays(arrays)
        group = pending["group"]
        caches = pending["caches"]
        chunks = pending["chunks"]
        reqs = [req for req, _ in group]
        sample_rows = []
        for row, req in enumerate(reqs):
            cache = caches[row]
            if req.is_prefill:
                consumed = len(chunks[row])
                computed = int(req.extra_kwargs.get("chunk_prefill_computed", 0))
                req.extra_kwargs["chunk_prefill_computed"] = computed + consumed
                self._step_stats["prefill_tokens"] += consumed
                if req.extra_kwargs["chunk_prefill_computed"] < len(req.prompt_tokens):
                    continue
                self._maybe_cache_prefix(req, cache)
                req.is_prefill = False
            else:
                self._step_stats["decode_tokens"] += 1
            sample_rows.append(row)
        if not sample_rows:
            return []
        tokens = self._sample_tokens(reqs, logits, sample_rows)
        touched = [reqs[row] for row in sample_rows]
        for req, token in zip(touched, tokens):
            self._handle_generated_token(req, token)
        self._model_obj.handle_batch_inference_results(touched)
        return touched

    # ------------------------------------------------------------------
    # persistent decode cache
    # ------------------------------------------------------------------
    def _launch_decode_group(self, group: Sequence[Tuple[InferenceRequest, int]]):
        """Start one decode step, reusing the persistent dense cache if possible."""
        assert self._traits is not None and self._pool is not None
        reqs = [req for req, _tokens in group]
        caches: List[RequestKVCache] = []
        for req in reqs:
            cache = self._pool.get(req)
            if cache is None:  # pragma: no cover - defensive
                raise KVStorageError("missing per-request KV cache")
            caches.append(cache)
        key = tuple(id(req) for req in reqs)
        lengths = [cache.length for cache in caches]
        padded_cache_len = max(lengths) if lengths else 0
        if padded_cache_len <= 0:  # pragma: no cover - defensive
            raise KVStorageError("decode request has an empty cache")

        cache_obj = None
        grp = self._decode_groups.get(key)
        if (
            grp is not None
            and grp.cache is not None
            and grp.cache_len == padded_cache_len
            and grp.membership_matches(reqs)
        ):
            cache_obj = grp.cache
            self._decode_cache_hits += 1
        else:
            self._flush_decode_groups_for(reqs)

        logits, out_cache = self._forward_decode(
            reqs, caches, padded_cache_len, cache_obj
        )
        self._step_stats["forwards"] += 1
        self._step_stats["decode_tokens"] += len(reqs)

        # Keep the dense cache for the next step, update logical lengths.  The
        # per-request storage stays stale until the group is flushed.
        for cache in caches:
            cache.length += 1
        if grp is None or cache_obj is None:
            grp = _DecodeGroup(reqs, [length + 1 for length in lengths])
        else:
            grp.lengths = [length + 1 for length in lengths]
        grp.cache = out_cache
        grp.cache_len = padded_cache_len + 1
        self._decode_groups[key] = grp
        return {
            "kind": "decode",
            "reqs": reqs,
            "logits": logits,
            "grp": grp,
            "key": key,
        }

    def _finish_decode_group(self, pending) -> List[InferenceRequest]:
        reqs = pending["reqs"]
        logits = pending["logits"]
        grp: _DecodeGroup = pending["grp"]
        key = pending["key"]
        tokens = self._greedy_token_ids(reqs, logits)
        if tokens is None:
            tokens = self._sample_tokens(reqs, logits)
        touched: List[InferenceRequest] = []
        for row, req in enumerate(reqs):
            self._handle_generated_token(req, tokens[row])
            touched.append(req)
            if req.stopped:
                grp.reqs[row] = None
        if all(req is None for req in grp.reqs):
            grp.cache = None
            self._decode_groups.pop(key, None)
        if touched:
            self._model_obj.handle_batch_inference_results(touched)
        return touched

    def _forward_decode(
        self,
        reqs: Sequence[InferenceRequest],
        caches: Sequence[RequestKVCache],
        padded_cache_len: int,
        cache_obj,
    ) -> Tuple[torch.Tensor, Any]:
        assert self._traits is not None
        chunks: List[List[int]] = []
        for req in reqs:
            last_token = req.new_tokens[-1] if req.new_tokens else None
            if last_token is None:  # pragma: no cover - defensive
                raise KVStorageError("decode request has no generated token")
            chunks.append([int(last_token)])
        input_ids, position_ids, attention_mask, checked_cache_len = build_batch_inputs(
            caches, chunks, self._input_device
        )
        if checked_cache_len != padded_cache_len:  # pragma: no cover - defensive
            raise KVStorageError("decode cache length mismatch")
        device = self._input_device

        if cache_obj is None:
            kv_device = None
            for layer_traits in self._traits.layers:
                if layer_traits.attention and layer_traits.kv_device is not None:
                    kv_device = layer_traits.kv_device
                    break
            cache_obj, cache_len = gather_batch_cache(
                self._traits,
                caches,
                self._model.config,
                kv_device or device,
            )
            if cache_len != padded_cache_len:  # pragma: no cover - defensive
                raise KVStorageError("gathered cache length mismatch")

        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": True,
            self._cache_kwarg: cache_obj,
        }
        if self._logits_to_keep_supported:
            kwargs["logits_to_keep"] = 1
        with torch.inference_mode():
            out = self._model(**kwargs)
        logits = self._last_logits(out.logits)
        out_cache = self._get_output_cache(out)
        if out_cache is None:
            raise KVStorageError("model did not return its KV cache")
        return logits, out_cache

    def _flush_decode_groups_for(self, reqs: Sequence[InferenceRequest]) -> None:
        """Move requests out of persistent decode caches into exact storage."""
        req_ids = {id(req) for req in reqs}
        for key, grp in list(self._decode_groups.items()):
            if grp.cache is None:
                self._decode_groups.pop(key, None)
                continue
            if any(req is not None and id(req) in req_ids for req in grp.reqs):
                self._extract_decode_group(grp)
                self._decode_groups.pop(key, None)

    def _extract_decode_group(self, grp: _DecodeGroup) -> None:
        cache_obj = grp.cache
        if cache_obj is None or self._traits is None or self._pool is None:
            return
        for row, req in enumerate(grp.reqs):
            if req is None or req.stopped:
                continue
            tpl = self._pool.get(req)
            if tpl is None:  # pragma: no cover - defensive
                continue
            length = grp.lengths[row]
            self._extract_decode_row(cache_obj, tpl, row, length)
            tpl.set_length(length)

    def _extract_decode_row(
        self, cache_obj, tpl: RequestKVCache, row: int, length: int
    ) -> None:
        assert self._traits is not None
        for layer_traits in self._traits.layers:
            layer = cache_obj.layers[layer_traits.idx]
            if layer_traits.attention:
                keys = getattr(layer, "keys", None)
                values = getattr(layer, "values", None)
                if keys is None or values is None or keys.numel() == 0:
                    continue
                take = min(length, keys.shape[-2])
                tpl.replace_attention(
                    layer_traits,
                    keys[row : row + 1, :, -take:, :],
                    values[row : row + 1, :, -take:, :],
                )
            if layer_traits.linear:
                conv: Dict[int, torch.Tensor] = {}
                rec: Dict[int, torch.Tensor] = {}
                for state_idx in range(layer_traits.n_states):
                    if layer.is_conv_states_initialized.get(state_idx) and (
                        layer.conv_states.get(state_idx) is not None
                    ):
                        conv[state_idx] = layer.conv_states[state_idx][row : row + 1]
                    if layer.is_recurrent_states_initialized.get(state_idx) and (
                        layer.recurrent_states.get(state_idx) is not None
                    ):
                        rec[state_idx] = layer.recurrent_states[state_idx][
                            row : row + 1
                        ]
                if conv or rec:
                    tpl.replace_linear(layer_traits, conv, rec)

    def _mark_request_gone(self, req: InferenceRequest) -> None:
        """Drop a finished/aborted request from the persistent decode caches."""
        for key, grp in list(self._decode_groups.items()):
            for row, cached_req in enumerate(grp.reqs):
                if cached_req is req:
                    grp.reqs[row] = None
            if all(cached_req is None for cached_req in grp.reqs):
                grp.cache = None
                self._decode_groups.pop(key, None)

    def _greedy_token_ids(
        self, reqs: Sequence[InferenceRequest], logits: torch.Tensor
    ) -> Optional[List[int]]:
        """Return next tokens with a single GPU sync when every row is greedy.

        Preserve the existing argmax tie break only for all-greedy decode
        batches without a repetition penalty. Other batches use topk or sample.
        """
        token_logits = self._last_logits(logits)
        eos_token_id = self._tokenizer.eos_token_id
        stop_token_ids = self._model_obj.get_builtin_stop_token_ids()
        for req in reqs:
            configs = req.get_generate_configs(eos_token_id, stop_token_ids)
            temperature = configs[5]
            repetition_penalty = configs[6]
            top_p = configs[7]
            if not (temperature < 1e-5 or top_p < 1e-8):
                return None
            if _use_repetition_penalty(repetition_penalty):
                return None
        return [int(token) for token in token_logits.argmax(dim=-1).tolist()]

    def _sample_tokens(
        self,
        reqs: Sequence[InferenceRequest],
        logits: torch.Tensor,
        sample_rows: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Sample selected source rows in order without gathering all logits."""
        logits = self._last_logits(logits)
        eos = self._tokenizer.eos_token_id
        stops = self._model_obj.get_builtin_stop_token_ids()
        if sample_rows is None:
            sample_rows = range(len(reqs))
        if len(sample_rows) == 1:
            row = sample_rows[0]
            params = reqs[row].get_generate_configs(eos, stops)[5:]
            return [
                _get_token_from_logits(reqs[row], row, logits.unsqueeze(1), *params)
            ]

        max_rows = max(1, _MAX_SAMPLING_ELEMENTS // logits.size(-1))
        greedy: Dict[_SamplingGroup, List[int]] = {}
        draws: List[Tuple[int, _SamplingGroup]] = []
        for row in sample_rows:
            req = reqs[row]
            params = req.get_generate_configs(eos, stops)[5:]
            temperature, penalty, top_p, _ = params
            bucket = 0
            if _use_repetition_penalty(penalty):
                length = len(req.prompt_tokens) + len(req.new_tokens)
                bucket = (length // _MIN_HISTORY_BUCKET).bit_length()
            key = (params, bucket)
            if temperature < 1e-5 or top_p < 1e-8:
                greedy.setdefault(key, []).append(row)
            else:
                draws.append((row, key))

        tokens: Dict[int, torch.Tensor] = {}
        for (params, _), rows in greedy.items():
            num_batches = math.ceil(len(rows) / max_rows)
            size = math.ceil(len(rows) / num_batches)
            for start in range(0, len(rows), size):
                batch = rows[start : start + size]
                # Preserve the scalar path's topk tie break, including on prefill.
                indices = torch.topk(
                    self._process_scores(reqs, logits, batch, params), 2, dim=-1
                ).indices[:, 0]
                tokens.update(zip(batch, indices.unbind()))

        # Group only within a window of consecutive random draws. A row view
        # keeps the entire score tensor alive until its window has been sampled.
        for start in range(0, len(draws), max_rows):
            window = draws[start : start + max_rows]
            tokens.update(self._sample_window(reqs, logits, window))
        return torch.stack([tokens[i] for i in sample_rows]).tolist()

    def _sample_window(
        self,
        reqs: Sequence[InferenceRequest],
        logits: torch.Tensor,
        window: List[Tuple[int, _SamplingGroup]],
    ) -> Dict[int, torch.Tensor]:
        groups: Dict[_SamplingGroup, List[int]] = {}
        for row, key in window:
            groups.setdefault(key, []).append(row)
        scores: Dict[int, torch.Tensor] = {}
        for (params, _), rows in groups.items():
            batch = self._process_scores(reqs, logits, rows, params)
            scores.update(zip(rows, batch.unbind()))
        # One draw per request, in the original order, preserves the RNG stream.
        return {
            row: torch.multinomial(scores[row].softmax(dim=-1), num_samples=2)[0]
            for row, _ in window
        }

    def _process_scores(
        self,
        reqs: Sequence[InferenceRequest],
        logits: torch.Tensor,
        rows: List[int],
        params: _SamplingParams,
    ) -> torch.Tensor:
        _, penalty, top_p, _ = params
        processors = prepare_logits_processor(*params)
        apply_top_p = bool(processors) and isinstance(processors[-1], TopPLogitsWarper)
        if apply_top_p:
            processors.pop()
        if rows[-1] - rows[0] + 1 == len(rows):
            scores = logits[rows[0] : rows[-1] + 1]
        else:
            scores = torch.stack([logits[i] for i in rows])
        history = None
        if _use_repetition_penalty(penalty):
            history = self._penalty_history(reqs, rows, logits.device)
        scores = processors(history, _widen_fp16_scores(scores))
        return _batched_top_p(scores, top_p) if apply_top_p else scores

    @staticmethod
    def _penalty_history(
        reqs: Sequence[InferenceRequest], rows: List[int], device: torch.device
    ) -> torch.Tensor:
        histories = [reqs[i].prompt_tokens + reqs[i].new_tokens for i in rows]
        width = max(map(len, histories))
        # The penalty applies once per distinct token. Repeating a real token
        # keeps padding from penalising an unseen token (including token 0).
        for ids in histories:
            if len(ids) < width:
                ids.extend([ids[0]] * (width - len(ids)))
        return torch.as_tensor(histories, device=device)

    def _forward_arrays(
        self,
        caches: Sequence[RequestKVCache],
        chunks: Sequence[Sequence[int]],
        is_prefill: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        """Forward one padded batch built from per-request caches."""
        return self._finish_arrays(self._launch_arrays(caches, chunks))

    def _launch_arrays(
        self,
        caches: Sequence[RequestKVCache],
        chunks: Sequence[Sequence[int]],
    ):
        """Retry unsupported masks once with fresh KV, local to this batch."""
        try:
            return self._launch_arrays_once(
                caches,
                chunks,
                direct=self._direct_prefill,
                mask_factory=self._continuation_mask,
            )
        except sdpa.ContinuationUnavailable:
            logger.debug("Using native continuation attention", exc_info=True)
        # Release failed forward tensors before gathering the uncommitted prefix.
        return self._launch_arrays_once(
            caches, chunks, direct=self._direct_prefill, mask_factory=None
        )

    def _launch_arrays_once(
        self,
        caches: Sequence[RequestKVCache],
        chunks: Sequence[Sequence[int]],
        *,
        direct: bool,
        mask_factory: Optional[sdpa.MaskFactory],
        probing: bool = False,
    ):
        assert self._traits is not None and self._pool is not None
        chunk_len = max(len(chunk) for chunk in chunks)
        device = self._input_device
        for layer_traits in self._traits.layers:
            if layer_traits.attention and layer_traits.kv_device is not None:
                device = layer_traits.kv_device
                break

        input_ids, position_ids, attention_mask, padded_cache_len = build_batch_inputs(
            caches, chunks, self._input_device
        )

        # Reject padded/small batches before walking the module tree. A single
        # row may still append directly even if it needs the native mask.
        continuation = padded_cache_len > 0 and chunk_len > 1
        direct = (
            continuation
            and direct
            and len(caches) == 1
            and sdpa.can_share_kv(self._model)
        )
        assert device is not None
        gather_args = (self._traits, caches, self._model.config, device)
        cache_obj, cache_len = gather_batch_cache(
            *gather_args, prefill_width=chunk_len if direct else 0
        )
        assert cache_len == padded_cache_len
        bias = None
        if (
            continuation
            and mask_factory is not None
            and (
                probing
                or chunk_len * (cache_len + chunk_len)
                >= sdpa.MIN_SDPA_PREFILL_TOKENS**2
            )
            and all(c.length == cache_len for c in caches)
            and all(len(chunk) == chunk_len for chunk in chunks)
            and sdpa.supports_continuation_bias(
                self._model, self._traits, self._input_device
            )
        ):
            bias = sdpa.continuation_bias(
                mask_factory, chunk_len, cache_len + chunk_len, probing=probing
            )

        # Gather and mask construction can release the GIL. Validate the
        # decoder again before exposing the request's storage to attention.
        if direct or bias is not None:
            if sdpa.standard_decoder(self._model):
                if bias is not None:
                    attention_mask = bias
            elif direct:
                del cache_obj
                cache_obj, _ = gather_batch_cache(*gather_args)
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": True,
            self._cache_kwarg: cache_obj,
        }
        if self._logits_to_keep_supported:
            kwargs["logits_to_keep"] = 1
        with (
            torch.inference_mode(),
            sdpa.prefill_context(
                self._model,
                self._traits,
                self._input_device,
                chunks,
                chunk_len,
                cache_len,
            ),
        ):
            out = self._model(**kwargs)
        logits = self._last_logits(out.logits)
        out_cache = self._get_output_cache(out)
        if out_cache is None:
            raise KVStorageError("model did not return its KV cache")
        return {
            "caches": caches,
            "chunks": chunks,
            "out_cache": out_cache,
            "logits": logits,
            "padded_cache_len": padded_cache_len,
            "chunk_len": chunk_len,
        }

    def _finish_arrays(self, pending) -> torch.Tensor:
        """Scatter the states of a launched forward back into the request caches."""
        assert self._traits is not None and self._pool is not None
        caches = pending["caches"]
        chunks = pending["chunks"]
        chunk_lengths = [len(chunk) for chunk in chunks]
        scatter_batch_cache(
            self._traits,
            pending["out_cache"],
            caches,
            chunk_lengths,
            pending["padded_cache_len"],
            pending["chunk_len"],
        )
        for cache, n in zip(caches, chunk_lengths):
            cache.length += n
        self._peak_cache_bytes = max(self._peak_cache_bytes, self._pool.memory_bytes())
        self._step_stats["steps"] += 1
        return pending["logits"]

    # ------------------------------------------------------------------
    # generation bookkeeping
    # ------------------------------------------------------------------
    def _handle_generated_token(self, req: InferenceRequest, token: int) -> None:
        """Update a request after one generated token, mirroring the legacy path."""
        tokenizer = self._tokenizer
        (
            max_new_tokens,
            stream_interval,
            include_usage,
            stop_str,
            stop_token_ids,
            _temperature,
            _repetition_penalty,
            _top_p,
            _top_k,
        ) = req.get_generate_configs(
            tokenizer.eos_token_id, self._model_obj.get_builtin_stop_token_ids()
        )
        req.append_new_token(token)
        if req.effective_max_new_tokens is not None:
            max_new_tokens = req.effective_max_new_tokens
        req.visible_new_tokens_count = min(len(req.new_tokens), max_new_tokens)
        visible_tokens = req.new_tokens[: req.visible_new_tokens_count]
        stop_token_hit = bool(visible_tokens) and visible_tokens[-1] in stop_token_ids
        length_hit = len(req.new_tokens) >= max_new_tokens
        # Stop strings are checked against the visible output even when the
        # length cap is reached: legacy batching prefers the stop string when
        # both happen on the same token.
        check_stop_string = stop_str is not None and not stop_token_hit
        stopped = False
        finish_reason: Optional[str] = None

        needs_output = (
            check_stop_string
            or (
                req.stream
                and (
                    stop_token_hit
                    or length_hit
                    or req.visible_new_tokens_count % stream_interval == 0
                )
            )
            or (not req.stream and (stop_token_hit or length_hit))
        )
        output: Optional[str] = None
        matched_stop: Optional[str] = None
        if needs_output:
            # A stop token ends the output without being part of it, as in
            # the non-streaming result.
            output = _decode_visible_tokens(
                req,
                tokenizer,
                req.visible_new_tokens_count - 1 if stop_token_hit else None,
            )
        if check_stop_string and output is not None:
            stops = [stop_str] if isinstance(stop_str, str) else list(stop_str)
            matched_stop = _find_stop_sequence(output, stops)
            if matched_stop is not None:
                output = output[: output.find(matched_stop)]
                req.extra_kwargs["chunked_stop_output"] = output
                stopped = True
                finish_reason = "stop"
                if not req.stream:
                    needs_output = True
        if not stopped:
            if stop_token_hit:
                stopped = True
                finish_reason = "stop"
            elif length_hit:
                stopped = True
                finish_reason = "length"

        req.stopped = stopped
        req.finish_reason = finish_reason

        stop_output = req.extra_kwargs.get("chunked_stop_output")
        if req.stream:
            if output is None and (
                req.stopped or req.visible_new_tokens_count % stream_interval == 0
            ):
                output = _decode_visible_tokens(req, tokenizer)
            if output is not None and (
                req.stopped or req.visible_new_tokens_count % stream_interval == 0
            ):
                if stop_output is not None:
                    output = stop_output
                assert output is not None
                if not req.stream_started:
                    req.stream_started = True
                    req.completion.append("<bos_stream>")
                visible_output = output.strip("\ufffd")
                if stop_str and not req.stopped:
                    visible_output = _hold_stop_prefix(visible_output, stop_str)
                output = visible_output[req.last_output_length :]
                req.last_output_length += len(output)
                req.outputs.append(output)
                req.completion.append(
                    self._completion_chunk(
                        req,
                        chunk_text=output,
                        finish_reason=None,
                        stop_sequence=None,
                    )
                )
                if req.stopped:
                    req.completion.append(
                        self._completion_chunk(
                            req,
                            chunk_text="",
                            finish_reason=req.finish_reason,
                            stop_sequence=matched_stop,
                        )
                    )
                    req.completion.append("<eos_stream>")
                    req.outputs.append("<eos_stream>")
                    if include_usage:
                        req.completion.append(
                            self._completion_chunk(
                                req,
                                chunk_text=None,
                                finish_reason=None,
                                stop_sequence=None,
                                has_choice=False,
                                has_content=False,
                            )
                        )
        elif req.stopped:
            visible_count = req.visible_new_tokens_count
            if stop_output is not None:
                text = stop_output
                completion_tokens = max(0, len(req.new_tokens) - 1)
            elif req.finish_reason == "stop":
                completion_tokens = max(0, min(len(req.new_tokens) - 1, visible_count))
                text = tokenizer.decode(
                    req.new_tokens[:completion_tokens],
                    skip_special_tokens=True,
                    spaces_between_special_tokens=False,
                    clean_up_tokenization_spaces=True,
                )
            else:
                completion_tokens = min(len(req.new_tokens), visible_count)
                text = tokenizer.decode(
                    req.new_tokens[:completion_tokens],
                    skip_special_tokens=True,
                    spaces_between_special_tokens=False,
                    clean_up_tokenization_spaces=True,
                )
            req.completion = [
                _get_completion(
                    text,
                    req.chunk_id,
                    req.finish_reason,
                    self._model_uid,
                    req,
                    completion_tokens,
                    matched_stop,
                )
            ]

    def _completion_chunk(
        self,
        req: InferenceRequest,
        *,
        chunk_text: Optional[str],
        finish_reason: Optional[str],
        stop_sequence: Optional[str],
        has_choice: bool = True,
        has_content: bool = True,
    ):
        from ..utils import generate_completion_chunk

        return generate_completion_chunk(
            chunk_text=chunk_text,
            finish_reason=finish_reason,
            chunk_id=req.chunk_id,
            model_uid=self._model_uid,
            prompt_tokens=len(req.prompt_tokens),
            completion_tokens=req.visible_new_tokens_count,
            total_tokens=len(req.prompt_tokens) + req.visible_new_tokens_count,
            stop_sequence=stop_sequence,
            has_choice=has_choice,
            has_content=has_content,
        )

    def request_cache_length(self, req: InferenceRequest) -> int:
        if self._pool is None:
            return 0
        cache = self._pool.get(req)
        return cache.length if cache is not None else 0

    def free_request(self, req: InferenceRequest) -> None:
        self._mark_request_gone(req)
        if self._pool is not None:
            self._pool.free(req)

    def reset(self) -> None:
        self._decode_groups.clear()
        self._decode_cache_hits = 0
        if self._prefix_cache is not None:
            self._prefix_cache.clear()
        if self._pool is not None:
            self._pool.clear()
        self._peak_cache_bytes = 0
        self._step_stats = dict.fromkeys(self._step_stats, 0.0)


def extract_engine_config(model_config: Dict[str, Any]) -> Dict[str, Any]:
    """Read chunked prefill settings, providing defaults for the launcher."""
    return {
        "max_num_seqs": model_config.get("max_num_seqs", 16),
        "max_num_batched_tokens": model_config.get(
            "max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS
        ),
        "prefill_chunk_size": model_config.get(
            "prefill_chunk_size", DEFAULT_PREFILL_CHUNK_SIZE
        ),
        "max_padding_ratio": model_config.get(
            "max_padding_ratio", DEFAULT_MAX_PADDING_RATIO
        ),
        "max_batch_cache_bytes": model_config.get(
            "max_batch_cache_bytes", DEFAULT_MAX_BATCH_CACHE_BYTES
        ),
        "kv_cache_block_size": model_config.get("kv_cache_block_size", 64),
        "enable_decode_cache": model_config.get("enable_decode_cache", True),
        "enable_direct_prefill": model_config.get("enable_direct_prefill", True),
        "enable_prefix_cache": model_config.get("enable_prefix_cache", False),
        "enable_lpm_scheduling": model_config.get("enable_lpm_scheduling", True),
        "enable_overlap_scheduling": model_config.get(
            "enable_overlap_scheduling", True
        ),
        "prefill_schedule_policy": model_config.get("prefill_schedule_policy", "fcfs"),
        "prefix_cache_max_bytes": model_config.get(
            "prefix_cache_max_bytes", DEFAULT_PREFIX_CACHE_BYTES
        ),
        "prefix_cache_max_entries": model_config.get(
            "prefix_cache_max_entries", DEFAULT_PREFIX_CACHE_ENTRIES
        ),
        "prefix_cache_min_tokens": model_config.get(
            "prefix_cache_min_tokens", DEFAULT_PREFIX_CACHE_MIN_TOKENS
        ),
        "enable_chunked_prefill": model_config.get("enable_chunked_prefill", True),
    }
