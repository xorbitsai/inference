"""Copy-based prefix cache for the transformers chunked-prefill engine.

vLLM (automatic prefix caching) and SGLang (RadixAttention) implement prefix
reuse on top of a paged KV pool and a radix tree.  This engine deliberately keeps
*exact* per-request KV storage, so the cheapest portable variant is a snapshot
copy: once a prompt has been prefilled, its KV is kept as an ordinary
``RequestKVCache``; a later request whose prompt shares a long prefix copies
that prefix into its own storage and only prefills the suffix.  No memory
planning is involved - entries are plain dense tensors with an LRU byte budget.

Limitations (documented, by design):

* only exact-prefix matches are reused (no block hashing / reference counts);
* sliding-window models are not cached (their stored keys are trimmed to the
  window, so a prefix boundary copy would need window-relative bookkeeping);
* hybrid (linear attention) models only reuse a prefix when the cached entry's
  prompt is an exact prefix of the new prompt (their recurrent state is only
  valid at the entry boundary).
"""

import logging
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .kv_cache import CacheTraits, RequestKVCache

logger = logging.getLogger(__name__)

DEFAULT_PREFIX_CACHE_BYTES = 256 * 1024 * 1024
DEFAULT_PREFIX_CACHE_ENTRIES = 32
DEFAULT_PREFIX_CACHE_MIN_TOKENS = 32
# Entries are indexed by their first tokens so a lookup only scans candidates
# that can possibly share a prefix.
_BUCKET_TOKENS = 8


class PrefixCacheEntry:
    """One snapshot of a prefilled prompt."""

    __slots__ = ("tokens", "cache", "last_used", "memory_bytes")

    def __init__(self, tokens: Tuple[int, ...], cache: RequestKVCache):
        self.tokens = tokens
        self.cache = cache
        self.last_used = time.monotonic()
        self.memory_bytes = cache.memory_bytes()


class PrefixCache:
    """LRU cache of prefilled prompt KV snapshots."""

    def __init__(
        self,
        traits: CacheTraits,
        block_size: int,
        max_bytes: int = DEFAULT_PREFIX_CACHE_BYTES,
        max_entries: int = DEFAULT_PREFIX_CACHE_ENTRIES,
        min_tokens: int = DEFAULT_PREFIX_CACHE_MIN_TOKENS,
    ):
        self._traits = traits
        self._block_size = block_size
        self._max_bytes = max(1, int(max_bytes))
        self._max_entries = max(1, int(max_entries))
        self._min_tokens = max(1, int(min_tokens))
        self._entries: "Dict[int, PrefixCacheEntry]" = {}
        self._buckets: Dict[Tuple[int, ...], List[int]] = {}
        self._next_id = 0
        self._memory_bytes = 0
        self.hits = 0
        self.saved_tokens = 0

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def min_tokens(self) -> int:
        return self._min_tokens

    @property
    def memory_bytes(self) -> int:
        return self._memory_bytes

    def __len__(self) -> int:
        return len(self._entries)

    # ------------------------------------------------------------------
    # lookup
    # ------------------------------------------------------------------
    @staticmethod
    def _bucket_key(tokens: Sequence[int]) -> Tuple[int, ...]:
        return tuple(int(token) for token in tokens[: min(_BUCKET_TOKENS, len(tokens))])

    def match(self, tokens: Sequence[int]) -> Tuple[int, Optional[PrefixCacheEntry]]:
        """Return ``(matched_prefix_len, entry)`` for ``tokens``."""
        if len(tokens) < self._min_tokens:
            return 0, None
        best_len = 0
        best: Optional[PrefixCacheEntry] = None
        for entry_id in self._buckets.get(self._bucket_key(tokens), ()):
            entry = self._entries.get(entry_id)
            if entry is None:
                continue
            limit = min(len(tokens), len(entry.tokens))
            matched = 0
            while matched < limit and entry.tokens[matched] == tokens[matched]:
                matched += 1
            if matched > best_len:
                best_len = matched
                best = entry
        if best is None:
            return 0, None
        best.last_used = time.monotonic()
        return best_len, best

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------
    def add(self, tokens: Sequence[int], source: RequestKVCache) -> bool:
        """Snapshot ``source`` (a just-prefilled prompt) into the cache."""
        if len(tokens) < self._min_tokens:
            return False
        if source.length < len(tokens):  # pragma: no cover - defensive
            return False
        tokens = tuple(int(token) for token in tokens)
        bucket = self._bucket_key(tokens)
        for entry_id in list(self._buckets.get(bucket, ())):
            entry = self._entries.get(entry_id)
            if entry is not None and entry.tokens == tokens:
                entry.last_used = time.monotonic()
                return True
        # Reject before allocating tensors or displacing useful entries. Only
        # snapshots that fit need to make room before the first tensor copy.
        memory = source.memory_bytes(prefix_length=len(tokens))
        if memory > self._max_bytes:
            return False
        self._evict_until_fits(memory, source)
        cache = RequestKVCache(self._traits, block_size=self._block_size)
        try:
            cache.copy_from(source, len(tokens))
        except Exception:  # pragma: no cover - defensive
            cache.free()
            raise
        entry = PrefixCacheEntry(tokens, cache)
        entry_id = self._next_id
        self._next_id += 1
        self._entries[entry_id] = entry
        self._buckets.setdefault(bucket, []).append(entry_id)
        self._memory_bytes += entry.memory_bytes
        return True

    def _evict_until_fits(self, new_bytes: int, source: RequestKVCache) -> None:
        while self._entries and (
            len(self._entries) >= self._max_entries
            or self._memory_bytes + new_bytes > self._max_bytes
        ):
            oldest_id = min(
                self._entries, key=lambda entry_id: self._entries[entry_id].last_used
            )
            evicted = self._pop(oldest_id)
            # A shorter prefix may be copied from the entry being evicted.
            if evicted is not source:
                evicted.free()

    def _pop(self, entry_id: int) -> RequestKVCache:
        entry = self._entries.pop(entry_id)
        self._memory_bytes -= entry.memory_bytes
        bucket = self._bucket_key(entry.tokens)
        bucket_entries = self._buckets.get(bucket)
        if bucket_entries is not None:
            try:
                bucket_entries.remove(entry_id)
            except ValueError:  # pragma: no cover - defensive
                pass
            if not bucket_entries:
                self._buckets.pop(bucket, None)
        return entry.cache

    def record_hit(self, matched_tokens: int) -> None:
        self.hits += 1
        self.saved_tokens += int(matched_tokens)

    def clear(self) -> None:
        for entry in self._entries.values():
            entry.cache.free()
        self._entries.clear()
        self._buckets.clear()
        self._memory_bytes = 0
        self.hits = 0
        self.saved_tokens = 0
