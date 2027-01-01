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
"""Thread-local SDPA optimizations for full and continuation prefills.

The two optional PyTorch dispatch entry points live here. Never change the
process-wide backend flags. Incompatible calls use the decoder's native path.
"""

import logging
import sys
from contextlib import nullcontext
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

from .kv_cache import CacheTraits, KVStorageError

logger = logging.getLogger(__name__)
MaskFactory = Callable[[int, int], Any]

# Only intercept long prefills where materializing the attention matrix is
# expensive enough to justify expanding the KV heads for one layer at a time.
MIN_SDPA_PREFILL_TOKENS = 2048
# Recurrent layers do not benefit from the mode but still pay its dispatch
# overhead. Wait for longer prompts on hybrid models.
_MIN_HYBRID_SDPA_PREFILL_TOKENS = 4096
# Without explicit layer types, a short causal probe cannot distinguish a
# full decoder from one that switches masks only at longer context lengths.
_IMPLICIT_FULL_ATTENTION = frozenset(
    {
        "cohere",
        "gemma",
        "glm",
        "gpt2",
        "gpt_neox",
        "granite",
        "llama",
        "mistral",
        "olmo",
        "olmo2",
        "opt",
        "phi",
        "phi3",
        "qwen3_moe",
        "stablelm",
        "starcoder2",
    }
)


def is_device_error(exc: Exception) -> bool:
    """Keep asynchronous device failures visible through optional probes."""
    if isinstance(
        exc, (torch.cuda.OutOfMemoryError, getattr(torch, "AcceleratorError", ()))
    ):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    # Older torch versions report device errors as plain RuntimeError.
    message = str(exc).lower()
    return any(
        tag in message
        for tag in (
            "cuda error",
            "cuda runtime error",
            "hip error",
            "device-side assert",
            "illegal memory access",
            "out of memory",
            "cublas_status",
            "cudnn_status",
        )
    )


def _can_fallback(exc: Exception) -> bool:
    """Only retry known dispatch failures, never OOM or CUDA execution errors."""
    if is_device_error(exc):
        return False
    message = str(exc)
    return (
        isinstance(exc, (AttributeError, TypeError, ValueError, NotImplementedError))
        or message.lower().startswith(
            (
                "no kernel found to launch",
                "no available kernel",
                "no supported kernel",
                "no viable backend",
            )
        )
        or (
            any(
                op in message
                for op in ("_efficient_attention_forward", "_fused_sdp_choice")
            )
            and ("Schema:" in message or "Declaration:" in message)
        )
    )


class _PrefillSDPA(torch.overrides.TorchFunctionMode):
    """Avoid the quadratic math fallback for unmasked causal GQA.

    Some CUDA builds (notably Windows) lack Flash Attention. Their efficient
    kernel accepts equal head counts but not native grouped queries. Inspect
    the actual SDPA call after Transformers has prepared its mask. The mode
    stays local to the forward's thread and preserves global backend settings.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.nn.functional.scaled_dot_product_attention
            and len(args) == 3
            and kwargs.get("enable_gqa") is True
            and kwargs.get("is_causal") is True
            and kwargs.get("attn_mask") is None
            and not kwargs.get("dropout_p", 0.0)
        ):
            expanded = self._efficient_inputs(*args, **kwargs)
            if expanded is not None:
                try:
                    return func(*expanded, **dict(kwargs, enable_gqa=False))
                except RuntimeError as exc:
                    if not _can_fallback(exc):
                        raise
                    # Release repeated KV before retrying this SDPA call only.
                    del expanded
                    logger.debug("Using native grouped attention", exc_info=True)
        return func(*args, **kwargs)

    @staticmethod
    def supports_device(device: torch.device) -> bool:
        if device.type != "cuda" or not callable(
            getattr(torch, "_fused_sdp_choice", None)
        ):
            return False
        cuda = torch.backends.cuda
        try:
            # Flash may be built into torch but unavailable on this GPU.
            return cuda.mem_efficient_sdp_enabled() and not (
                cuda.is_flash_attention_available()
                and cuda.flash_sdp_enabled()
                and torch.cuda.get_device_capability(device)[0] >= 8
            )
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            if not _can_fallback(exc):
                raise
            logger.debug("Unable to check SDPA capabilities", exc_info=True)
            return False

    @staticmethod
    def _backend(query, key, value, **kwargs) -> Optional[int]:
        # Public can_use_* helpers report eligibility, not the winner under
        # the caller's priority order. Only handle errors from the probe.
        try:
            choice = torch._fused_sdp_choice(query, key, value, **kwargs)
            if isinstance(choice, torch.backends.cuda.SDPBackend):
                return int(choice)
            return choice if type(choice) is int else None
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            if not _can_fallback(exc):
                raise
            logger.debug("Unable to probe prefill SDPA dispatch", exc_info=True)
            return None

    @classmethod
    def _efficient_inputs(
        cls, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if (
            query.ndim != 4
            or key.ndim != 4
            or key.shape != value.shape
            or query.shape[0] != key.shape[0]
            or query.shape[2:] != key.shape[2:]
            or not key.shape[1]
            or query.shape[1] <= key.shape[1]
            or query.shape[1] % key.shape[1]
            or query.dtype not in (torch.float16, torch.bfloat16)
            or query.dtype != key.dtype
            or query.dtype != value.dtype
            or query.device != key.device
            or query.device != value.device
            or not cls.supports_device(query.device)
        ):
            return None
        backend = getattr(torch.backends.cuda, "SDPBackend", None)
        if (
            backend is None
            or not hasattr(backend, "MATH")
            or not hasattr(backend, "EFFICIENT_ATTENTION")
        ):
            return None
        if cls._backend(query, key, value, **kwargs) != int(backend.MATH):
            return None

        # Probe with zero-stride views before allocating a full pair of KV
        # tensors. These views only describe the shape, never the head mapping.
        kwargs["enable_gqa"] = False
        candidate = cls._backend(
            query, key[:, :1].expand_as(query), value[:, :1].expand_as(query), **kwargs
        )
        if candidate != int(backend.EFFICIENT_ATTENTION):
            return None

        # Dispatch can depend on strides. Confirm the actual layout too.
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
        expanded_backend = cls._backend(query, key, value, **kwargs)
        if expanded_backend == int(backend.EFFICIENT_ATTENTION):
            return query, key, value
        return None


class ContinuationUnavailable(NotImplementedError):
    """Retry the current batch with a materialized decoder mask."""


def _standard_sdpa_mask() -> bool:
    # A registered implementation can change semantics only past a length
    # threshold. The short startup probe cannot rule that out.
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

        return ALL_MASK_ATTENTION_FUNCTIONS["sdpa"] is sdpa_mask
    except (ImportError, KeyError, AttributeError, TypeError):
        return False


def _standard_attention(config) -> bool:
    # Cache.update returns views to attention, independently of whether the
    # public keys/values attributes are isolated. Unknown kernels may edit
    # those tensors in place. Never infer safety from a short probe alone.
    name = getattr(config, "_attn_implementation", None)
    if name not in ("sdpa", "eager"):
        return False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if name == "eager":
            # Eager is the model's own fallback, unless explicitly overridden.
            return name not in ALL_ATTENTION_FUNCTIONS
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        return ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_attention_forward
    except (ImportError, KeyError, AttributeError, TypeError):
        return False


def _device_alignment_only(module, state) -> bool:
    # Accelerate wraps forward even for a single device. Accept only the
    # standard wrapper around the original method, without weight offloading.
    hook = state.get("_hf_hook")
    wrapper = getattr(state["forward"], "func", None)
    original = state.get("_old_forward")
    return (
        type(hook).__module__ == "accelerate.hooks"
        and type(hook).__name__ == "AlignDevicesHook"
        and not getattr(hook, "offload", True)
        and getattr(wrapper, "__module__", None) == "accelerate.hooks"
        and getattr(original, "__self__", None) is module
        and getattr(original, "__func__", None) is type(module).forward
    )


def _uses_masked_efficient_attention(query, key, value, scale) -> bool:
    # Match the native additive mask's shape and alignment without materializing
    # the attention matrix. The selector inspects metadata, never the contents.
    backend = getattr(torch.backends.cuda, "SDPBackend", None)
    if backend is None or not hasattr(backend, "EFFICIENT_ATTENTION"):
        return False
    width = key.shape[-2]
    row = query.new_empty((1, 1, 1, (width + 7) // 8 * 8))
    mask = row[..., :width].expand(query.shape[0], 1, query.shape[-2], width)
    choice = _PrefillSDPA._backend(query, key, value, attn_mask=mask, scale=scale)
    return choice == int(backend.EFFICIENT_ATTENTION)


def _efficient_continuation(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs
) -> torch.Tensor:
    """Run just this lower-right SDPA call on the efficient CUDA kernel.

    CausalBias prefers Flash even when the original masked call used efficient
    attention. sdpa_kernel changes process-wide flags, so use the same ATen
    operator as CausalBias's efficient branch without changing backend policy.
    """
    if (
        kwargs.keys() - {"attn_mask", "scale", "dropout_p", "is_causal", "enable_gqa"}
        or kwargs.get("dropout_p", 0.0)
        or kwargs.get("enable_gqa", False)
        or query.ndim != 4
        or key.ndim != 4
        or key.shape != value.shape
        or query.shape[:2] != key.shape[:2]
        or query.shape[-1] != key.shape[-1]
        or not (query.device == key.device == value.device)
        or not (query.dtype == key.dtype == value.dtype)
        or query.dtype not in (torch.float16, torch.bfloat16)
        or not torch.is_inference_mode_enabled()
    ):
        raise ContinuationUnavailable("Unsupported continuation SDPA inputs")

    cuda = torch.backends.cuda
    try:
        params = cuda.SDPAParams(query, key, value, None, 0.0, False, False)
        eligible = (
            cuda.mem_efficient_sdp_enabled()
            and cuda.can_use_efficient_attention(params)
        )
        op = torch.ops.aten._efficient_attention_forward.default
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        if not _can_fallback(exc):
            raise
        raise ContinuationUnavailable("Cannot probe efficient attention") from exc
    if not eligible:
        raise ContinuationUnavailable("Efficient attention is unavailable")

    query = query.transpose(1, 2)
    try:
        result = op(
            query,
            key.transpose(1, 2),
            value.transpose(1, 2),
            bias=None,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            max_seqlen_q=None,
            max_seqlen_k=None,
            dropout_p=0.0,
            custom_mask_type=int(kwargs["attn_mask"].variant),
            compute_log_sumexp=False,
            scale=kwargs.get("scale"),
        )
    except (TypeError, RuntimeError) as exc:
        if not _can_fallback(exc):
            raise
        raise ContinuationUnavailable("Incompatible efficient attention") from exc
    if (
        not isinstance(result, tuple)
        or not result
        or not isinstance(result[0], torch.Tensor)
        or result[0].shape != query.shape
        or result[0].dtype != query.dtype
        or result[0].device != query.device
    ):
        raise ContinuationUnavailable("Unexpected efficient attention result")
    return result[0].transpose(1, 2)


def _lower_right_mask_type() -> type:
    """Load PyTorch's optional bias API only for eligible SDPA models."""
    from torch.nn.attention.bias import CausalBias, CausalVariant

    class _LowerRightMask(CausalBias):
        def __new__(cls, width: int, total: int):
            # Tensor.__new__ would interpret the integer constructor arguments
            # as storage dimensions. The bias only needs metadata.
            return super().__new__(cls)

        def __init__(self, width: int, total: int):
            super().__init__(CausalVariant.LOWER_RIGHT, width, total)
            self._mask_shape = torch.Size((1, 1, width, total))

        @property
        def shape(self) -> torch.Size:
            # Transformers forwards precomputed 4D masks unchanged.
            return self._mask_shape

        @property
        def ndim(self) -> int:
            return 4

        def to(self, *args, **kwargs):
            # Accelerate may move all input tensors to the execution device.
            # A symbolic mask has no data. Only a device-only move is a no-op.
            if (
                len(args) == 1
                and isinstance(args[0], (str, int, torch.device))
                and not kwargs.keys() - {"non_blocking"}
            ):
                return self
            raise ContinuationUnavailable("Expected a device-only mask transfer")

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func is not torch.nn.functional.scaled_dot_product_attention
                or len(args) != 3
                or not isinstance(kwargs.get("attn_mask"), cls)
                or kwargs.get("is_causal")
                or (args[0].shape[-2], args[1].shape[-2])
                != kwargs["attn_mask"].shape[-2:]
            ):
                raise ContinuationUnavailable("Expected direct SDPA mask forwarding")
            if args[0].is_cuda:
                # CausalBias tests eligibility, not the caller's backend order.
                if not _uses_masked_efficient_attention(*args, kwargs.get("scale")):
                    raise ContinuationUnavailable("Keep native SDPA backend")
                if sys.platform == "linux":
                    return _efficient_continuation(*args, **kwargs)
                try:
                    return super().__torch_function__(func, types, args, kwargs)
                except (TypeError, RuntimeError) as exc:
                    if not _can_fallback(exc):
                        raise
                    raise ContinuationUnavailable("Incompatible causal bias") from exc
            return super().__torch_function__(func, types, args, kwargs)

    return _LowerRightMask


class _ContinuationMaskProbe(torch.overrides.TorchFunctionMode):
    """Check the decoder's real SDPA masks once, on the tiny startup input."""

    def __init__(self, past: int, width: int, device: torch.device):
        super().__init__()
        self.expected = torch.ones(
            width, past + width, dtype=torch.bool, device=device
        ).tril_(diagonal=past)
        self.calls = 0
        self.bias_type: Optional[type] = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention:
            mask = kwargs.get("attn_mask")
            if kwargs.get("is_causal"):
                raise KVStorageError("unexpected upper-left causal attention")
            if self.bias_type is not None:
                if not isinstance(mask, self.bias_type):
                    raise KVStorageError("decoder did not forward the causal bias")
            elif (
                type(mask) is not torch.Tensor
                or mask.dtype != torch.bool
                or mask.shape != (1, 1, *self.expected.shape)
                or not torch.equal(mask[0, 0], self.expected)
            ):
                raise KVStorageError("decoder uses a custom continuation mask")
            self.calls += 1
        return func(*args, **kwargs)


def can_share_kv(model) -> bool:
    """Cheap checks before gathering, repeated at the forward boundary."""
    # A custom forward or a hook may build a length-dependent mask or
    # mutate the past KV in place. Neither is safe for the fast paths.
    if not type(model).__module__.startswith("transformers.models."):
        return False
    hooks = vars(torch.nn.modules.module)
    if hooks.get("_global_forward_pre_hooks", True) or hooks.get(
        "_global_forward_hooks", True
    ):
        return False
    config = getattr(model.config, "text_config", model.config)
    state = vars(model)
    return not (
        state.get("_forward_pre_hooks", True) or state.get("_forward_hooks", True)
    ) and _standard_attention(config)


def standard_decoder(model) -> bool:
    if not can_share_kv(model):
        return False
    config = getattr(model.config, "text_config", model.config)
    for module in model.modules():
        # Linear projections (including quantized Linear subclasses) see
        # activations only, never the mask or the cache object.
        if isinstance(module, torch.nn.Linear):
            continue
        state = vars(module)
        # A layer can have a separate config and dispatch to its own backend.
        layer_config = state.get("config")
        if (
            layer_config is not None
            and layer_config is not config
            and "layer_idx" in state
            and getattr(layer_config, "_attn_implementation", None)
            != config._attn_implementation
        ):
            return False
        if (
            not type(module).__module__.startswith(("transformers.", "torch.nn."))
            or ("forward" in state and not _device_alignment_only(module, state))
            or state.get("_forward_pre_hooks", True)
            or state.get("_forward_hooks", True)
        ):
            return False
    return True


def supports_continuation_bias(
    model, traits: CacheTraits, device: Optional[torch.device]
) -> bool:
    config = getattr(model.config, "text_config", model.config)
    if (
        device is None
        or device.type != "cuda"
        or torch.are_deterministic_algorithms_enabled()
        or traits.has_sliding
        or getattr(config, "_attn_implementation", None) != "sdpa"
        or not getattr(config, "is_causal", True)
        or getattr(config, "sliding_window", None)
        or getattr(config, "attention_chunk_size", None)
        or not _standard_sdpa_mask()
    ):
        return False
    # Do not run the recurrent layers twice if the backend is disabled.
    # The final decision still depends on each layer's actual Q/K/V.
    try:
        if not torch.backends.cuda.mem_efficient_sdp_enabled() or not callable(
            getattr(torch, "_fused_sdp_choice", None)
        ):
            return False
    except (AttributeError, RuntimeError, TypeError) as exc:
        if not _can_fallback(exc):
            raise
        return False
    layers = traits.layers
    kinds = getattr(config, "layer_types", None)
    if (
        kinds is None
        and getattr(config, "model_type", None) not in _IMPLICIT_FULL_ATTENTION
    ):
        return False
    if kinds is not None and (
        not isinstance(kinds, (tuple, list)) or len(kinds) != len(layers)
    ):
        return False
    for i, layer in enumerate(layers):
        kind = kinds[i] if kinds is not None else "full_attention"
        if layer.linear:
            if layer.attention or kind not in ("linear_attention", "conv"):
                return False
        elif (
            not layer.attention
            or kind != "full_attention"
            or layer.kv_device != device
            or layer.kv_dtype not in (torch.float16, torch.bfloat16)
        ):
            return False
    return True


def prefill_context(
    model,
    traits: CacheTraits,
    device: Optional[torch.device],
    chunks: Sequence[Sequence[int]],
    chunk_len: int,
    cache_len: int,
):
    minimum = (
        _MIN_HYBRID_SDPA_PREFILL_TOKENS if traits.hybrid else MIN_SDPA_PREFILL_TOKENS
    )
    if cache_len or chunk_len < minimum or any(len(c) != chunk_len for c in chunks):
        return nullcontext()

    # Mixed stacks may have both full and windowed or recurrent layers.
    # Let each SDPA call decide: explicit masks and non-causal calls pass
    # through unchanged. The text decoder can have its own backend.
    config = model.config
    text_config = getattr(config, "text_config", config)
    if (
        device is None
        or getattr(text_config, "_attn_implementation", None) != "sdpa"
        or not _PrefillSDPA.supports_device(device)
        or not _standard_attention(text_config)
        or not _standard_sdpa_mask()
    ):
        return nullcontext()
    # Avoid dispatch overhead if every layer uses ordinary multi-head
    # attention or needs an explicit sliding-window mask.
    heads = getattr(text_config, "num_attention_heads", None)
    if not any(
        layer.attention
        and (not layer.sliding_window or chunk_len < layer.sliding_window)
        and (not isinstance(heads, int) or layer.num_heads != heads)
        for layer in traits.layers
    ):
        return nullcontext()
    return _PrefillSDPA()


def continuation_bias(factory: MaskFactory, width: int, total: int, *, probing: bool):
    """A lower-right bias aligns query i with the end of the cached prefix."""
    try:
        return factory(width, total)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        if probing or not _can_fallback(exc):
            raise
        logger.debug("Unable to prepare continuation mask", exc_info=True)
        return None


def probe_mask(
    model,
    traits: CacheTraits,
    device: torch.device,
    past: int,
    width: int,
    check: Callable[[Optional[MaskFactory]], None],
) -> Optional[MaskFactory]:
    """Compare the actual decoder mask and each candidate on disposable KV."""
    if not supports_continuation_bias(model, traits, device):
        return None
    try:
        mask_type = _lower_right_mask_type()
        probe = _ContinuationMaskProbe(past, width, device)
        layers = sum(t.attention for t in traits.layers)
        with probe:
            check(None)
        if probe.calls != layers:
            return None
    except Exception as exc:
        if is_device_error(exc):
            raise
        logger.debug("Continuation mask unavailable", exc_info=True)
        return None

    config = getattr(model.config, "text_config", model.config)
    kinds = getattr(config, "layer_types", None)
    candidates = []
    if kinds is not None:
        # Unpadded recurrent and convolution layers need no mask.
        empty_masks = dict.fromkeys(kinds)

        def mask_map(width: int, total: int):
            return {**empty_masks, "full_attention": mask_type(width, total)}

        candidates.append(mask_map)
    if not traits.has_linear:
        candidates.append(mask_type)

    probe.bias_type = mask_type
    for factory in candidates:
        probe.calls = 0
        try:
            with probe:
                check(factory)
            if probe.calls == layers:
                return factory
        except Exception as exc:
            if is_device_error(exc):
                raise
            logger.debug("Decoder rejected continuation mask", exc_info=True)
    return None
