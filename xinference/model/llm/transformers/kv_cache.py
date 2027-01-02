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
"""Exact per-request KV cache storage for chunked-prefill batching.

The regular transformers batching path keeps one dense ``DynamicCache`` for the
whole batch.  Every request pays for the longest sequence in the batch, both in
the prompt prefill and in decode, which wastes a large amount of device memory
when request lengths differ.

This module stores each request's cache separately and never pads it.  A batch
step then gathers the required requests into one dense ``DynamicCache`` (only
for the duration of the forward pass) and scatters the newly computed states
back.  The persistent memory therefore only holds real tokens, and a long
request no longer inflates the footprint of every short request in the batch.
"""

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers.cache_utils import DynamicCache

try:
    from transformers.cache_utils import DynamicLayer
except ImportError:  # transformers before the layer-based cache API
    DynamicLayer = object  # type: ignore[assignment,misc]

# The layer-based Cache API (``cache.layers`` + ``CacheLayerMixin``) exists from
# transformers 5.x on.  Xinference also supports 4.x (the CI model constraints
# pin 4.57), where the chunked path has to fall back to the previous step
# batching, so these optional symbols are imported defensively.
try:  # pragma: no cover - exercised on transformers >= 5
    from transformers.cache_utils import CacheLayerMixin, LinearAttentionCacheLayerMixin

    _HAS_LAYER_CACHE_API = True
except ImportError:  # pragma: no cover - transformers 4.x
    CacheLayerMixin = None  # type: ignore[assignment,misc]
    LinearAttentionCacheLayerMixin = None  # type: ignore[assignment,misc]
    _HAS_LAYER_CACHE_API = False

logger = logging.getLogger(__name__)

# Cache capacity is allocated in blocks of this many tokens.  It bounds the
# padding waste per request (block_size - 1 tokens) while keeping reallocation
# copies amortised for decode.
DEFAULT_CACHE_BLOCK_SIZE = 64


class KVStorageError(RuntimeError):
    """The model's cache layout is not supported by the chunked prefill path."""


class LayerTraits:
    """Describes one cache layer of the loaded model."""

    __slots__ = (
        "idx",
        "linear",
        "attention",
        "sliding",
        "sliding_window",
        "n_states",
        "num_heads",
        "head_dim",
        "kv_dtype",
        "kv_device",
        "state_shapes",
        "state_dtypes",
        "state_devices",
        "dummy",
    )

    def __init__(
        self,
        idx: int,
        linear: bool = False,
        attention: bool = False,
        sliding: bool = False,
        sliding_window: Optional[int] = None,
        n_states: int = 1,
        dummy: bool = False,
    ):
        self.idx = idx
        self.linear = linear
        self.attention = attention
        self.sliding = sliding
        self.sliding_window = sliding_window
        self.n_states = n_states
        self.dummy = dummy
        # attention layer metadata (filled by ``analyse_cache``)
        self.num_heads: Optional[int] = None
        self.head_dim: Optional[int] = None
        self.kv_dtype: Optional[torch.dtype] = None
        self.kv_device: Optional[torch.device] = None
        # linear layer metadata: state_idx -> shape without the batch dim
        self.state_shapes: Dict[str, Dict[int, Tuple[int, ...]]] = {
            "conv": {},
            "rec": {},
        }
        self.state_dtypes: Dict[str, Dict[int, torch.dtype]] = {"conv": {}, "rec": {}}
        self.state_devices: Dict[str, Dict[int, torch.device]] = {
            "conv": {},
            "rec": {},
        }

    @property
    def needs_attention_mask(self) -> bool:
        return self.attention

    def __repr__(self) -> str:
        kind = "linear" if self.linear else ("attention" if self.attention else "dummy")
        return f"<LayerTraits {self.idx} {kind} sliding={self.sliding}>"


class CacheTraits:
    """Model-wide KV cache traits detected from a probe forward pass."""

    def __init__(
        self,
        layers: List[LayerTraits],
        cache_cls: type,
        has_linear: bool,
        has_sliding: bool,
        context_len: Optional[int] = None,
    ):
        self.layers = layers
        self.cache_cls = cache_cls
        self.has_linear = has_linear
        self.has_sliding = has_sliding
        self._context_len = context_len
        self.min_sliding_window = min(
            (
                layer.sliding_window
                for layer in layers
                if layer.sliding and layer.sliding_window is not None
            ),
            default=None,
        )

    @property
    def hybrid(self) -> bool:
        return self.has_linear

    @property
    def uniform_chunk_required(self) -> bool:
        """Whether to require equal chunk lengths by default on prefill.

        Linear attention layers consume padding tokens in the recurrent/conv
        state update.  A window smaller than the context can lose keys when
        padding inserts columns between a row's cached keys and its new tokens.
        """
        return self.has_linear or (
            self.min_sliding_window is not None
            and (
                self._context_len is None or self.min_sliding_window < self._context_len
            )
        )

    def __repr__(self) -> str:
        return (
            f"<CacheTraits layers={len(self.layers)} linear={self.has_linear} "
            f"sliding={self.has_sliding} cls={self.cache_cls.__name__}>"
        )


def has_layer_cache_api() -> bool:
    """Whether the installed transformers exposes the layer-based Cache API."""
    return _HAS_LAYER_CACHE_API and hasattr(DynamicCache, "get_mask_sizes")


def _is_linear_attention_layer(layer) -> bool:
    if LinearAttentionCacheLayerMixin is not None:
        return isinstance(layer, LinearAttentionCacheLayerMixin)
    # transformers 4.x / unknown layer classes: fall back to the state layout.
    return hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states")


def _is_attention_cache_layer(layer) -> bool:
    if CacheLayerMixin is not None:
        return isinstance(layer, CacheLayerMixin)
    return hasattr(layer, "keys") and hasattr(layer, "values")


def _is_linear_only(layer) -> bool:
    return _is_linear_attention_layer(layer) and not _is_attention_cache_layer(layer)


def _is_mixed_linear_attention(layer) -> bool:
    return _is_linear_attention_layer(layer) and _is_attention_cache_layer(layer)


_LINEAR_STATE_ATTRIBUTES = {
    "conv": "conv_states",
    "rec": "recurrent_states",
}


def _get_state_tensor(layer, kind: str, state_idx: int):
    container = getattr(layer, _LINEAR_STATE_ATTRIBUTES[kind], None)
    if container is None:
        return None
    return container.get(state_idx)


def analyse_cache(cache, context_len: Optional[int] = None) -> CacheTraits:
    """Inspect a cache object produced by the model and validate its layout."""
    if cache is None:
        raise KVStorageError("model did not return a KV cache (use_cache ignored?)")
    if not isinstance(cache, DynamicCache):
        raise KVStorageError(f"unsupported cache class: {type(cache).__name__}")
    if len(cache) == 0:
        raise KVStorageError("model returned an empty KV cache")

    layers: List[LayerTraits] = []
    has_linear = False
    has_sliding = False
    for idx, layer in enumerate(cache.layers):
        linear = _is_linear_attention_layer(layer)
        attention = _is_attention_cache_layer(layer)
        if not linear and not attention:
            try:
                from transformers.cache_utils import DummyLayer
            except ImportError:  # pragma: no cover - transformers 4.x
                DummyLayer = None  # type: ignore[assignment,misc]

            if DummyLayer is not None and isinstance(layer, DummyLayer):
                layers.append(LayerTraits(idx, dummy=True))
                continue
            raise KVStorageError(
                f"unsupported cache layer type {type(layer).__name__} at {idx}"
            )

        traits = LayerTraits(
            idx,
            linear=linear,
            attention=attention,
            sliding=bool(getattr(layer, "is_sliding", False)),
            sliding_window=getattr(layer, "sliding_window", None),
            n_states=getattr(layer, "number_of_states", 1),
        )
        if traits.sliding:
            if not traits.sliding_window:
                raise KVStorageError(f"sliding layer {idx} has no window size")
            has_sliding = True
        if linear:
            has_linear = True
            _analyse_linear_layer(traits, layer)
        if attention:
            _analyse_attention_layer(traits, layer)
        layers.append(traits)

    if not any(t.attention for t in layers):
        # Without a full attention layer the mask creation API used by
        # transformers cannot size the KV mask, so the path is not usable.
        raise KVStorageError("cache has no full-attention layer")
    return CacheTraits(
        layers,
        type(cache),
        has_linear=has_linear,
        has_sliding=has_sliding,
        context_len=context_len,
    )


def _analyse_attention_layer(traits: LayerTraits, layer) -> None:
    keys = getattr(layer, "keys", None)
    values = getattr(layer, "values", None)
    if keys is None or keys.numel() == 0:
        raise KVStorageError(f"attention layer {traits.idx} has no key states")
    if keys.dim() != 4:
        raise KVStorageError(
            f"unsupported key shape {tuple(keys.shape)} at layer {traits.idx}"
        )
    if values is None or values.shape != keys.shape:
        raise KVStorageError(f"key/value shape mismatch at layer {traits.idx}")
    traits.num_heads = keys.shape[1]
    traits.head_dim = keys.shape[3]
    traits.kv_dtype = keys.dtype
    traits.kv_device = keys.device


def _analyse_linear_layer(traits: LayerTraits, layer) -> None:
    for kind in ("conv", "rec"):
        for state_idx in range(traits.n_states):
            tensor = _get_state_tensor(layer, kind, state_idx)
            if tensor is None:
                continue
            if tensor.dim() < 1:
                raise KVStorageError(
                    f"unsupported {kind} state shape at layer {traits.idx}"
                )
            traits.state_shapes[kind][state_idx] = tuple(tensor.shape[1:])
            traits.state_dtypes[kind][state_idx] = tensor.dtype
            traits.state_devices[kind][state_idx] = tensor.device


class RequestKVCache:
    """Exact (unpadded) KV cache of a single request.

    Attention layers are stored as ``(1, num_heads, capacity, head_dim)``
    tensors with an in-place append.  Sliding-window layers only keep the last
    ``sliding_window - 1`` keys and compact the window on append.  Linear
    attention layers keep their fixed-shape conv / recurrent states.
    """

    def __init__(
        self,
        traits: CacheTraits,
        block_size: int = DEFAULT_CACHE_BLOCK_SIZE,
    ):
        self._traits = traits
        self._block_size = max(1, int(block_size))
        self.length = 0
        # layer_idx -> [keys, values]; each with shape (1, heads, capacity, dim)
        self._kv: Dict[int, List[torch.Tensor]] = {}
        self._kv_capacity: Dict[int, int] = {}
        # tokens really stored per layer: equal to the logical request length
        # for full attention and bounded by ``sliding_window - 1`` otherwise
        self._kv_stored: Dict[int, int] = {}
        # layer_idx -> {"conv": {state_idx: tensor}, "rec": {...}}
        self._linear: Dict[int, Dict[str, Dict[int, torch.Tensor]]] = {}

    # ------------------------------------------------------------------
    # state access
    # ------------------------------------------------------------------
    def reserve(self, tokens: int) -> None:
        """Pre-allocate enough capacity for ``tokens`` cached tokens."""
        tokens = int(tokens)
        if tokens <= self.length:
            return
        target = int(math.ceil(tokens / self._block_size) * self._block_size)
        for traits in self._traits.layers:
            if not traits.attention:
                continue
            layer_target = target
            if traits.sliding:
                layer_target = min(target, traits.sliding_window - 1)  # type: ignore[operator]
            capacity = self._kv_capacity.get(traits.idx, 0)
            if capacity < layer_target:
                self._grow_attention(traits, layer_target)

    def _grow_attention(self, traits: LayerTraits, capacity: int) -> None:
        assert traits.num_heads is not None and traits.head_dim is not None
        old = self._kv.get(traits.idx)
        new_keys = torch.zeros(
            1,
            traits.num_heads,
            capacity,
            traits.head_dim,
            dtype=traits.kv_dtype,
            device=traits.kv_device,
        )
        new_values = torch.zeros_like(new_keys)
        if old is not None:
            stored = self._kv_stored.get(traits.idx, 0)
            if stored:
                new_keys[:, :, :stored, :] = old[0][:, :, :stored, :]
                new_values[:, :, :stored, :] = old[1][:, :, :stored, :]
        self._kv[traits.idx] = [new_keys, new_values]
        self._kv_capacity[traits.idx] = capacity

    def append_attention(
        self, traits: LayerTraits, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Append ``(1, heads, n, dim)`` states to the request cache."""
        n = keys.shape[-2]
        if n == 0:
            return
        if traits.sliding:
            keep = traits.sliding_window - 1  # type: ignore[operator]
            stored = self._kv_stored.get(traits.idx, 0)
            if stored + n > keep:
                # Slide the window: concatenate the stored keys and the new
                # ones, and keep the last ``keep`` tokens.
                capacity = self._kv_capacity.get(traits.idx, 0)
                if capacity < keep:
                    self._grow_attention(traits, keep)
                view = self._kv[traits.idx]
                combined_k = torch.cat([view[0][:, :, :stored, :], keys], dim=-2)[
                    :, :, -keep:, :
                ]
                combined_v = torch.cat([view[1][:, :, :stored, :], values], dim=-2)[
                    :, :, -keep:, :
                ]
                stored = combined_k.shape[-2]
                view[0][:, :, :stored, :] = combined_k
                view[1][:, :, :stored, :] = combined_v
                self._kv_stored[traits.idx] = stored
                return
            needed = stored + n
            capacity = self._kv_capacity.get(traits.idx, 0)
            if capacity < needed:
                self._grow_attention(
                    traits,
                    int(math.ceil(needed / self._block_size) * self._block_size),
                )
            view = self._kv[traits.idx]
            view[0][:, :, stored:needed, :] = keys
            view[1][:, :, stored:needed, :] = values
            self._kv_stored[traits.idx] = needed
            return

        needed = self.length + n
        capacity = self._kv_capacity.get(traits.idx, 0)
        if capacity < needed:
            self._grow_attention(
                traits,
                int(math.ceil(needed / self._block_size) * self._block_size),
            )
        stored = self._kv_stored.get(traits.idx, 0)
        view = self._kv[traits.idx]
        view[0][:, :, stored : stored + n, :] = keys
        view[1][:, :, stored : stored + n, :] = values
        self._kv_stored[traits.idx] = stored + n

    def replace_attention(
        self, traits: LayerTraits, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Replace this layer's stored KV with exactly ``keys``/``values``.

        Used to move a request out of a persistent decode batch cache.
        """
        n = keys.shape[-2]
        if n == 0:
            return
        if traits.sliding:
            keep = traits.sliding_window - 1  # type: ignore[operator]
            keys = keys[:, :, -keep:, :]
            values = values[:, :, -keep:, :]
            n = keys.shape[-2]
        capacity = self._kv_capacity.get(traits.idx, 0)
        if capacity < n:
            self._grow_attention(
                traits,
                int(math.ceil(n / self._block_size) * self._block_size),
            )
        view = self._kv[traits.idx]
        view[0][:, :, :n, :] = keys
        view[1][:, :, :n, :] = values
        self._kv_stored[traits.idx] = n

    def replace_linear(
        self,
        traits: LayerTraits,
        conv_states: Optional[Dict[int, torch.Tensor]],
        recurrent_states: Optional[Dict[int, torch.Tensor]],
    ) -> None:
        """Replace this layer's conv/recurrent states (decode cache extraction)."""
        entry = self._linear.setdefault(traits.idx, {"conv": {}, "rec": {}})
        for kind, states in (("conv", conv_states), ("rec", recurrent_states)):
            if not states:
                continue
            target = entry[kind]
            for state_idx, tensor in states.items():
                if tensor is None:
                    continue
                target[state_idx] = tensor.detach().clone()

    def copy_from(self, source: "RequestKVCache", length: int) -> None:
        """Copy the first ``length`` cached states from ``source``."""
        length = int(length)
        if length <= 0:
            return
        for traits in self._traits.layers:
            if traits.attention:
                state = source.attention_state(traits.idx)
                if state is None:
                    continue
                keys, values = state
                take = min(length, keys.shape[-2])
                if take <= 0:
                    continue
                # Copy the *first* tokens: the source is a prefilled prompt and
                # the matched prefix always starts at token 0.
                if take < keys.shape[-2]:
                    keys = keys[:, :, :take, :]
                    values = values[:, :, :take, :]
                if traits.idx in self._kv:
                    # A live request owns its buffers. Copy straight into them.
                    self.replace_attention(traits, keys, values)
                else:
                    # A fresh snapshot needs no append capacity or zero fill.
                    self._kv[traits.idx] = [
                        keys.detach().clone(),
                        values.detach().clone(),
                    ]
                    self._kv_capacity[traits.idx] = take
                    self._kv_stored[traits.idx] = take
            if traits.linear:
                linear = source.linear_state(traits.idx)
                conv = linear.get("conv") or {}
                rec = linear.get("rec") or {}
                if conv or rec:
                    self.replace_linear(traits, conv, rec)
        self.length = max(self.length, length)

    def append_linear(
        self,
        traits: LayerTraits,
        conv_states: Optional[Dict[int, torch.Tensor]],
        recurrent_states: Optional[Dict[int, torch.Tensor]],
    ) -> None:
        entry = self._linear.setdefault(traits.idx, {"conv": {}, "rec": {}})
        for kind, states in (("conv", conv_states), ("rec", recurrent_states)):
            if not states:
                continue
            target = entry[kind]
            for state_idx, tensor in states.items():
                if tensor is None:
                    continue
                target[state_idx] = tensor.detach().clone()

    def set_length(self, length: int) -> None:
        self.length = int(length)

    def has_attention_state(self) -> bool:
        return any(capacity > 0 for capacity in self._kv_capacity.values())

    def attention_state(
        self, layer_idx: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        entry = self._kv.get(layer_idx)
        if entry is None:
            return None
        stored = self._kv_stored.get(layer_idx, 0)
        return entry[0][:, :, :stored, :], entry[1][:, :, :stored, :]

    def linear_state(self, layer_idx: int) -> Dict[str, Dict[int, torch.Tensor]]:
        return self._linear.get(layer_idx, {"conv": {}, "rec": {}})

    def memory_bytes(self, *, prefix_length: Optional[int] = None) -> int:
        """Bytes held, or required for a compact prefix copied into an empty cache."""
        if prefix_length is not None and prefix_length <= 0:
            return 0
        total = 0
        for idx, (keys, values) in self._kv.items():
            size = keys.nbytes + values.nbytes
            if prefix_length is not None:
                # Match copy_from, excluding the request's spare block capacity.
                take = min(prefix_length, self._kv_stored.get(idx, 0))
                if not take:
                    continue
                size = size // self._kv_capacity[idx] * take
            total += size
        # Linear states are copied in full regardless of the prefix length.
        for entry in self._linear.values():
            for states in entry.values():
                for tensor in states.values():
                    total += tensor.numel() * tensor.element_size()
        return total

    def free(self) -> None:
        self._kv.clear()
        self._kv_capacity.clear()
        self._kv_stored.clear()
        self._linear.clear()
        self.length = 0

    def __repr__(self) -> str:
        return f"<RequestKVCache length={self.length} layers={len(self._kv)}>"


class _ReservedDynamicLayer(DynamicLayer):
    """One continuation forward over a request's preallocated full KV.

    Only the unused tail may be written. The request still exposes the old
    prefix until scatter, even if the forward fails after updating this layer.
    """

    def __init__(self, storage: List[torch.Tensor], past: int, width: int):
        self._storage: Optional[List[torch.Tensor]] = None
        super().__init__()
        self.device = storage[0].device
        self.is_initialized = True
        self._storage = storage
        self._length = past
        self._past = past
        self._end = past + width

    def _materialize(self) -> None:
        # The normal decoder only calls get_seq_length and update. A hook can
        # appear even after gather. Give direct attribute users an independent
        # dense layer so an in-place edit cannot corrupt the request prefix.
        if self._storage is not None:
            self._keys, self._values = (
                t[:, :, : self._length].clone() for t in self._storage
            )
            self._storage = None

    @property
    def keys(self):
        self._materialize()
        return self._keys

    @keys.setter
    def keys(self, value):
        self._materialize()
        self._keys = value

    @property
    def values(self):
        self._materialize()
        return self._values

    @values.setter
    def values(self, value):
        self._materialize()
        self._values = value

    def get_seq_length(self) -> int:
        if self._storage is not None:
            return self._length
        return super().get_seq_length()

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._storage is None:
            return super().update(key_states, value_states, *args, **kwargs)
        k, v = self._storage
        tail = slice(self._past, self._end)
        new_keys, new_values = k[:, :, tail], v[:, :, tail]
        if (
            self.get_seq_length() != self._past
            or key_states.shape != new_keys.shape
            or value_states.shape != key_states.shape
            or key_states.dtype != k.dtype
            or value_states.dtype != v.dtype
            or key_states.device != k.device
            or value_states.device != v.device
        ):
            return super().update(key_states, value_states, *args, **kwargs)
        new_keys.copy_(key_states)
        new_values.copy_(value_states)
        self._length = self._end
        return k[:, :, : self._end], v[:, :, : self._end]


def gather_batch_cache(
    traits: CacheTraits,
    templates: Sequence[RequestKVCache],
    config,
    device: torch.device,
    *,
    prefill_width: int = 0,
) -> Tuple[DynamicCache, int]:
    """Build a padded dense ``DynamicCache`` from per-request caches.

    Returns the cache object plus the padded cache length.  The returned cache
    is only used for one forward pass; ``scatter_batch_cache`` writes the new
    states back into the per-request caches.
    """
    lengths = [tpl.length for tpl in templates]
    cache_len = max(lengths) if lengths else 0
    batch = len(templates)
    try:
        cache = DynamicCache(config=config)
    except TypeError:
        raise KVStorageError("DynamicCache cannot be built from the model config")
    if len(cache) < len(traits.layers):
        raise KVStorageError(
            f"cache template has {len(cache)} layers, model expects "
            f"{len(traits.layers)}"
        )

    # Persistent decode batches must always own their storage. Only a single
    # prefill row can be represented by a view without padding or copying.
    direct = batch == 1 and cache_len > 0 and prefill_width > 1
    for layer_traits in traits.layers:
        layer = cache.layers[layer_traits.idx]
        if layer_traits.dummy:
            continue
        if (
            direct
            and type(layer) is DynamicLayer
            and layer_traits.attention
            and not layer_traits.linear
            and not layer_traits.sliding
            and templates[0]._kv_stored.get(layer_traits.idx) == cache_len
            and templates[0]._kv_capacity.get(layer_traits.idx, 0)
            >= cache_len + prefill_width
        ):
            cache.layers[layer_traits.idx] = _ReservedDynamicLayer(
                templates[0]._kv[layer_traits.idx], cache_len, prefill_width
            )
            continue
        if layer_traits.attention:
            _gather_attention_layer(
                layer, layer_traits, templates, lengths, cache_len, batch, device
            )
        if layer_traits.linear:
            _gather_linear_layer(layer, layer_traits, templates, batch, device)
    return cache, cache_len


def _gather_attention_layer(
    layer,
    traits: LayerTraits,
    templates: Sequence[RequestKVCache],
    lengths: Sequence[int],
    cache_len: int,
    batch: int,
    device: torch.device,
) -> None:
    stored_lengths = []
    for tpl in templates:
        state = tpl.attention_state(traits.idx)
        stored_lengths.append(0 if state is None else state[0].shape[-2])
    padded_len = max(stored_lengths) if stored_lengths else 0
    sample = None
    for tpl in templates:
        state = tpl.attention_state(traits.idx)
        if state is not None and state[0].shape[-2] > 0:
            sample = state
            break
    if sample is None:
        # Nothing cached yet (fresh prefill batch): leave the layer empty so
        # that the model starts a new sequence.
        layer.keys = torch.zeros(
            0,
            dtype=traits.kv_dtype or torch.float32,
            device=traits.kv_device or device,
        )
        layer.values = torch.zeros(
            0,
            dtype=traits.kv_dtype or torch.float32,
            device=traits.kv_device or device,
        )
        layer.is_initialized = False
        if traits.sliding:
            layer.cumulative_length = 0
        return

    keys = torch.zeros(
        batch,
        sample[0].shape[1],
        padded_len,
        sample[0].shape[3],
        dtype=sample[0].dtype,
        device=sample[0].device,
    )
    values = torch.zeros_like(keys)
    for row, tpl in enumerate(templates):
        state = tpl.attention_state(traits.idx)
        if state is None:
            continue
        n = stored_lengths[row]
        if n == 0:
            continue
        keys[row, :, padded_len - n :, :] = state[0][0, :, -n:, :]
        values[row, :, padded_len - n :, :] = state[1][0, :, -n:, :]
    layer.keys = keys
    layer.values = values
    layer.is_initialized = True
    layer.device = keys.device
    if traits.sliding:
        # ``cumulative_length`` sizes the sliding-window mask.  It has to be
        # the real (padded) cache length: the mask then applies the window in
        # the same right-aligned column space our keys use.
        layer.cumulative_length = cache_len
    return


def _gather_linear_layer(
    layer,
    traits: LayerTraits,
    templates: Sequence[RequestKVCache],
    batch: int,
    device: torch.device,
) -> None:
    for kind in ("conv", "rec"):
        initialized = {}
        for state_idx in range(traits.n_states):
            shape = traits.state_shapes[kind].get(state_idx)
            if shape is None:
                initialized[state_idx] = False
                continue
            buf = torch.zeros(
                batch,
                *shape,
                dtype=traits.state_dtypes[kind][state_idx],
                device=traits.state_devices[kind][state_idx],
            )
            for row, tpl in enumerate(templates):
                tensor = tpl.linear_state(traits.idx)[kind].get(state_idx)
                if tensor is None:
                    continue
                buf[row].copy_(tensor[0])
            if kind == "conv":
                layer.conv_states[state_idx] = buf
                layer.is_conv_states_initialized[state_idx] = True
                layer.conv_kernel_size[state_idx] = shape[-1]
            else:
                layer.recurrent_states[state_idx] = buf
                layer.is_recurrent_states_initialized[state_idx] = True
            initialized[state_idx] = True
        if kind == "conv":
            for state_idx, ok in initialized.items():
                if not ok:
                    layer.conv_states[state_idx] = None
                    layer.is_conv_states_initialized[state_idx] = False
        else:
            for state_idx, ok in initialized.items():
                if not ok:
                    layer.recurrent_states[state_idx] = None
                    layer.is_recurrent_states_initialized[state_idx] = False
    has_previous = any(
        layer.is_conv_states_initialized.get(idx, False)
        or layer.is_recurrent_states_initialized.get(idx, False)
        for idx in range(traits.n_states)
    )
    for state_idx in range(traits.n_states):
        layer.has_previous_state[state_idx] = has_previous
    layer.cumulative_length_linear = torch.tensor(
        max((tpl.length for tpl in templates), default=0),
        dtype=int,
        device=traits.state_devices["conv"].get(
            0, traits.state_devices["rec"].get(0, device)
        ),
    )
    layer.device = layer.cumulative_length_linear.device
    layer.dtype = (
        next(iter(layer.conv_states.values())).dtype
        if layer.conv_states and layer.conv_states.get(0) is not None
        else None
    )


def scatter_batch_cache(
    traits: CacheTraits,
    cache: DynamicCache,
    templates: Sequence[RequestKVCache],
    chunk_lengths: Sequence[int],
    padded_cache_len: int,
    padded_chunk_len: int,
) -> None:
    """Write the states computed by one forward pass back into request caches."""
    for layer_traits in traits.layers:
        if layer_traits.dummy:
            continue
        layer = cache.layers[layer_traits.idx]
        if layer_traits.linear:
            _scatter_linear_layer(layer, layer_traits, templates)
        if layer_traits.attention:
            _scatter_attention_layer(
                layer,
                layer_traits,
                templates,
                chunk_lengths,
                padded_cache_len,
                padded_chunk_len,
            )


def _scatter_attention_layer(
    layer,
    traits: LayerTraits,
    templates: Sequence[RequestKVCache],
    chunk_lengths: Sequence[int],
    padded_cache_len: int,
    padded_chunk_len: int,
) -> None:
    if isinstance(layer, _ReservedDynamicLayer) and layer._storage is not None:
        tpl = templates[0]
        total_len = layer.get_seq_length()
        if (
            layer._storage is tpl._kv.get(traits.idx)
            and total_len == padded_cache_len + padded_chunk_len
        ):
            tpl._kv_stored[traits.idx] = total_len
            return
    keys = getattr(layer, "keys", None)
    values = getattr(layer, "values", None)
    if keys is None or values is None or keys.numel() == 0:
        return
    total_len = keys.shape[-2]
    for row, tpl in enumerate(templates):
        n = int(chunk_lengths[row])
        if n <= 0:
            continue
        # The new tokens are always the right-most ones of the dense chunk.
        # A sliding-window layer may already be trimmed to its window, so a
        # prefill chunk can be longer than the dense cache: only the newest
        # ``window - 1`` tokens matter, and they are the right-most columns.
        take = min(n, total_len)
        start = total_len - take
        new_keys = keys[row : row + 1, :, start:total_len, :]
        new_values = values[row : row + 1, :, start:total_len, :]
        if new_keys.shape[-2] == 0:  # pragma: no cover - defensive
            continue
        tpl.append_attention(traits, new_keys, new_values)


def _scatter_linear_layer(
    layer, traits: LayerTraits, templates: Sequence[RequestKVCache]
) -> None:
    batch = len(templates)
    for state_idx in range(traits.n_states):
        conv = None
        rec = None
        if layer.is_conv_states_initialized.get(state_idx) and (
            layer.conv_states.get(state_idx) is not None
        ):
            conv = layer.conv_states[state_idx]
        if layer.is_recurrent_states_initialized.get(state_idx) and (
            layer.recurrent_states.get(state_idx) is not None
        ):
            rec = layer.recurrent_states[state_idx]
        if conv is None and rec is None:
            continue
        if conv is not None and conv.shape[0] != batch:
            continue
        if rec is not None and rec.shape[0] != batch:
            continue
        for row, tpl in enumerate(templates):
            tpl.append_linear(
                traits,
                {state_idx: conv[row : row + 1] if conv is not None else None},
                {state_idx: rec[row : row + 1] if rec is not None else None},
            )


class KVCachePool:
    """Tracks one :class:`RequestKVCache` per in-flight request."""

    def __init__(self, traits: CacheTraits, block_size: int = DEFAULT_CACHE_BLOCK_SIZE):
        self._traits = traits
        self._block_size = block_size
        self._caches: Dict[int, RequestKVCache] = {}

    @property
    def traits(self) -> CacheTraits:
        return self._traits

    def create(self, request) -> RequestKVCache:
        key = id(request)
        cache = self._caches.get(key)
        if cache is None:
            cache = RequestKVCache(self._traits, block_size=self._block_size)
            self._caches[key] = cache
        return cache

    def get(self, request) -> Optional[RequestKVCache]:
        return self._caches.get(id(request))

    def free(self, request) -> None:
        cache = self._caches.pop(id(request), None)
        if cache is not None:
            cache.free()

    def clear(self) -> None:
        for cache in self._caches.values():
            cache.free()
        self._caches.clear()

    def memory_bytes(self) -> int:
        return sum(cache.memory_bytes() for cache in self._caches.values())

    def __len__(self) -> int:
        return len(self._caches)
