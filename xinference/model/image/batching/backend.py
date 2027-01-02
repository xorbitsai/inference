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

"""Diffusers execution backend for image continuous batching."""

from __future__ import annotations

import collections
import copy
import inspect
import itertools
import logging
import queue
import random
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from ....device_utils import get_available_device
from ..utils import MAX_IMAGE_SEED, handle_image_result, resolve_image_seed_list
from .config import ImageBatchingConfig
from .features import (
    SEQUENCE_FIRST_TEXT_ENCODER_PIPELINES,
    VAE_UPCAST_PIPELINES,
    _denoiser_attr,
)
from .fusion import BatchCoordinator, ForwardCoalescer
from .scheduler import BatchingRequest, ImageBatchBackend, RequestCancelled

if TYPE_CHECKING:
    from ..stable_diffusion.core import DiffusionModel

logger = logging.getLogger(__name__)

_UNCACHEABLE = object()
_CACHE_MISS = object()

_TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3")
# Prompt embeddings for repeated prompts are cached per model; entries larger
# than this are skipped and the total cache is bounded as well.
_MAX_EMBEDDING_ENTRY_BYTES = 64 * 1024 * 1024
_MAX_EMBEDDING_CACHE_BYTES = 256 * 1024 * 1024


def _hashable_key(obj: Any) -> Any:
    """Convert prompt-encoding arguments into an embedding-cache key."""
    if isinstance(obj, (torch.device, torch.dtype)):
        return ("torch", repr(obj))
    if isinstance(obj, torch.Tensor) or isinstance(obj, torch.Generator):
        return _UNCACHEABLE
    if callable(obj):
        return _UNCACHEABLE
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, (list, tuple)):
        items = tuple(_hashable_key(item) for item in obj)
        if any(item is _UNCACHEABLE for item in items):
            return _UNCACHEABLE
        return (type(obj).__name__, items)
    if isinstance(obj, dict):
        pairs = []
        for key in sorted(obj, key=repr):
            value = _hashable_key(obj[key])
            if value is _UNCACHEABLE:
                return _UNCACHEABLE
            pairs.append((repr(key), value))
        return ("dict", tuple(pairs))
    return _UNCACHEABLE


def _tree_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_tree_bytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_tree_bytes(item) for item in obj.values())
    return 0


def _cacheable_output(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor) or obj is None:
        return True
    if isinstance(obj, (bool, int, float, str, bytes)):
        return True
    if isinstance(obj, (list, tuple)):
        return all(_cacheable_output(item) for item in obj)
    if isinstance(obj, dict):
        return all(_cacheable_output(item) for item in obj.values())
    return False


def _pipeline_device(pipeline: Any) -> torch.device:
    """Device the pipeline executes on, not the host's default accelerator.

    A pipeline can deliberately run on CPU while the host has MPS/CUDA (for
    example after ``DiffusionPipeline(..., device="cpu")``); generators must
    live on the pipeline's device or diffusers rejects them.
    """
    try:
        device = getattr(pipeline, "_execution_device", None)
    except Exception:  # noqa: BLE001 - optional diffusers property
        device = None
    if device is not None:
        try:
            return torch.device(device)
        except (TypeError, RuntimeError):
            pass
    for attr in (
        "unet",
        "transformer",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
    ):
        module = getattr(pipeline, attr, None)
        if isinstance(module, torch.nn.Module):
            try:
                return next(module.parameters()).device
            except (AttributeError, StopIteration, TypeError):
                continue
    return torch.device(get_available_device())


class _EmbeddingCache:
    """Small thread-safe LRU cache for prompt embeddings."""

    def __init__(self, max_entries: int):
        self.max_entries = max(0, int(max_entries))
        self._entries: "collections.OrderedDict[Any, Any]" = collections.OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Any) -> Any:
        if key is None or self.max_entries <= 0:
            return _CACHE_MISS
        with self._lock:
            value = self._entries.get(key, _CACHE_MISS)
            if value is _CACHE_MISS:
                self.misses += 1
                return _CACHE_MISS
            self._entries.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: Any, value: Any) -> None:
        if key is None or self.max_entries <= 0:
            return
        size = _tree_bytes(value)
        if size <= 0 or size > _MAX_EMBEDDING_ENTRY_BYTES:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= _tree_bytes(previous)
            self._entries[key] = value
            self._bytes += size
            while self._entries and (
                len(self._entries) > self.max_entries
                or self._bytes > _MAX_EMBEDDING_CACHE_BYTES
            ):
                _old_key, old_value = self._entries.popitem(last=False)
                self._bytes -= _tree_bytes(old_value)
                self.evictions += 1

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "entries": len(self._entries),
                "bytes": self._bytes,
                "evictions": self.evictions,
            }


class DiffusersBatchBackend(ImageBatchBackend):
    """Runs unmodified diffusers pipeline calls on worker threads.

    Per-request pipeline copies share weights/components but own their scheduler
    state; the denoiser forward wrapper coalesces concurrent step calls.
    """

    def __init__(self, model: "DiffusionModel", config: ImageBatchingConfig):
        self._model = model
        self._config = config
        self._pipeline = model._model
        self.max_rows = config.max_fused_rows
        self._denoiser_attr = _denoiser_attr(self._pipeline)
        self._coordinator: Optional[BatchCoordinator] = None
        self._forward: Optional[ForwardCoalescer] = None
        self._text_forwards: List[ForwardCoalescer] = []
        self._text_coordinators: List[BatchCoordinator] = []
        self._text_attrs: List[str] = []
        self._embedding_cache = _EmbeddingCache(config.embedding_cache_size)
        self._copies: "queue.Queue[Any]" = queue.Queue()
        self._vae_lock = threading.Lock()
        self._vae_modules: List[Any] = []
        self._decode_stream: Optional[Any] = None
        self._vae_overlap_enabled = config.vae_decode_overlap
        self._coalesce_text_enabled = config.coalesce_text_encoder
        self._active_requests = 0
        self.pool_size = config.max_num_seqs
        self._prepared = False

    def set_active_requests(self, count: int) -> None:
        """Scheduler hint used to skip the fusion window for solo requests."""
        self._active_requests = count

    @property
    def coordinator_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        if self._coordinator is not None:
            stats["denoise"] = dict(self._coordinator.stats)
        for attr, coordinator in zip(self._text_attrs, self._text_coordinators):
            stats[f"text.{attr}"] = dict(coordinator.stats)
        stats["embedding_cache"] = self._embedding_cache.stats()
        return stats

    # -- ImageBatchBackend ---------------------------------------------
    def prepare(self) -> None:
        if self._prepared:
            return
        assert self._denoiser_attr is not None
        denoiser = getattr(self._pipeline, self._denoiser_attr)
        if isinstance(denoiser, (list, tuple)):
            denoiser = denoiser[0]
        self._coordinator = BatchCoordinator(
            denoiser.forward,
            window_ms=self._config.fusion_window_ms,
            max_batch=self._config.max_num_seqs,
            max_rows=self.max_rows,
            active_provider=lambda: self._active_requests,
        )
        self._forward = ForwardCoalescer(denoiser, self._coordinator)
        self._forward.install()

        vae = getattr(self._pipeline, "vae", None)
        vae_upcasts = type(self._pipeline).__name__ in VAE_UPCAST_PIPELINES
        self.pool_size = self._config.max_num_seqs
        if vae_upcasts:
            # Every copy owns a VAE copy to isolate the in-place fp16->fp32
            # upcast; cap the number of copies so the feature stays within a
            # 16 GiB GPU budget for SDXL-sized VAEs.
            self.pool_size = min(self.pool_size, 4)
            logger.info(
                "Image batching for %s uses %d pipeline copies (VAE upcast "
                "isolation); request batching_max_size is %d",
                type(self._pipeline).__name__,
                self.pool_size,
                self._config.max_num_seqs,
            )
        scheduler = self._pipeline.scheduler
        clones = []
        for _ in range(self.pool_size):
            clone = copy.copy(self._pipeline)
            clone.scheduler = copy.deepcopy(scheduler)
            if vae_upcasts and vae is not None:
                # SDXL/Kolors upcast the VAE in-place around decoding, which is
                # not safe when several pipeline calls share one module.
                clone.vae = copy.deepcopy(vae)
            try:
                clone.set_progress_bar_config(disable=True)
            except Exception:  # noqa: BLE001 - optional API
                pass
            clones.append(clone)

        if vae_upcasts:
            self._vae_modules = [clone.vae for clone in clones if clone.vae is not None]
        elif vae is not None:
            self._vae_modules = [vae]
        if torch.cuda.is_available() and self._config.vae_decode_overlap:
            self._decode_stream = torch.cuda.Stream()
        for module in self._vae_modules:
            if hasattr(module, "decode"):
                self._install_vae_decode(module)
        self._install_text_encoder_coalescers()
        if self._config.embedding_cache_size > 0:
            for clone in clones:
                encode_prompt = getattr(clone, "encode_prompt", None)
                if callable(encode_prompt):
                    clone.encode_prompt = self._make_cached_encode_prompt(encode_prompt)
        for clone in clones:
            self._copies.put(clone)
        self._prepared = True
        logger.debug(
            "Prepared diffusers image batching backend: denoiser=%s copies=%d "
            "vae_upcast=%s text_encoders=%s embedding_cache=%d",
            self._denoiser_attr,
            self.pool_size,
            vae_upcasts,
            self._text_attrs,
            self._config.embedding_cache_size,
        )

    # -- text encoder coalescing / prompt cache -------------------------
    def _install_text_encoder_coalescers(self) -> None:
        if not self._config.coalesce_text_encoder:
            return
        if type(self._pipeline).__name__ in SEQUENCE_FIRST_TEXT_ENCODER_PIPELINES:
            return
        # Text encoders are cheaper than the denoiser, but some pipelines issue
        # several encode calls per request.  Keep the text window small so a
        # request does not pay the full denoiser window on every encode call.
        window_ms = self._config.text_fusion_window_ms
        max_rows = min(self._config.max_fused_rows, 8)
        for attr in _TEXT_ENCODER_ATTRS:
            module = getattr(self._pipeline, attr, None)
            if not isinstance(module, torch.nn.Module):
                continue
            coordinator = BatchCoordinator(
                module.forward,
                window_ms=window_ms,
                max_batch=self._config.max_num_seqs,
                max_rows=max_rows,
                active_provider=lambda: self._active_requests,
            )
            forward = ForwardCoalescer(module, coordinator)
            forward.install()
            self._text_attrs.append(attr)
            self._text_coordinators.append(coordinator)
            self._text_forwards.append(forward)

    def _make_cached_encode_prompt(self, encode_prompt: Any):
        """Cache ``encode_prompt`` results for repeated prompts.

        Cached tensors are treated as read-only and may be shared by concurrent
        requests; diffusers pipelines never mutate prompt embeddings in place.
        """
        cache = self._embedding_cache

        def cached_encode_prompt(*args: Any, **kwargs: Any) -> Any:
            arg_keys: List[Any] = [_hashable_key(arg) for arg in args]
            kwarg_keys: List[Any] = [
                (repr(name), _hashable_key(kwargs[name]))
                for name in sorted(kwargs, key=repr)
            ]
            if any(item is _UNCACHEABLE for item in arg_keys) or any(
                value is _UNCACHEABLE for _, value in kwarg_keys
            ):
                return encode_prompt(*args, **kwargs)
            key = (tuple(arg_keys), tuple(kwarg_keys))
            hit = cache.get(key)
            if hit is not _CACHE_MISS:
                return hit
            result = encode_prompt(*args, **kwargs)
            if _cacheable_output(result):
                cache.put(key, result)
            return result

        return cached_encode_prompt

    # -- VAE decode -----------------------------------------------------
    def _install_vae_decode(self, vae: Any) -> None:
        decode = vae.decode
        vae_lock = self._vae_lock
        stream = self._decode_stream
        use_stream = stream is not None
        if use_stream:
            # A model can live on CUDA while an individual component sits on
            # CPU (or the reverse); only use the side stream for CUDA weights.
            try:
                parameter = next(vae.parameters(), None)
            except (AttributeError, TypeError, StopIteration):
                parameter = None
            use_stream = parameter is None or parameter.device.type == "cuda"

        def overlapped_decode(*args: Any, **kwargs: Any) -> Any:
            with vae_lock:
                if not use_stream or not self._vae_overlap_enabled:
                    return decode(*args, **kwargs)
                assert stream is not None
                current = torch.cuda.current_stream()
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    result = decode(*args, **kwargs)
                    done = torch.cuda.Event()
                    done.record()
                current.wait_event(done)
                return result

        vae.decode = overlapped_decode

    def close(self) -> None:
        if self._coordinator is not None:
            self._coordinator.close()
            self._coordinator = None
        if self._forward is not None:
            self._forward.uninstall()
            self._forward = None
        for forward in self._text_forwards:
            forward.uninstall()
        self._text_forwards = []
        for coordinator in self._text_coordinators:
            coordinator.close()
        self._text_coordinators = []
        self._text_attrs = []
        for module in self._vae_modules:
            try:
                del module.decode
            except AttributeError:
                pass
        self._vae_modules = []
        self._decode_stream = None
        while True:
            try:
                self._copies.get_nowait()
            except queue.Empty:
                break
        self._prepared = False
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def run(self, request: BatchingRequest) -> List[Any]:
        assert self._forward is not None
        pipeline = self._copies.get()
        text_forwards = self._text_forwards if self._coalesce_text_enabled else []
        forwards = [self._forward, *text_forwards]
        for forward in forwards:
            forward.tls.active = True
        try:
            call_kwargs = self._build_call_kwargs(pipeline, request)
            with torch.inference_mode():
                output = pipeline(**call_kwargs)
            images = list(output.images)
            if images and isinstance(images[0], (list, tuple)):
                images = list(itertools.chain.from_iterable(images))
            return images
        finally:
            for forward in forwards:
                forward.tls.active = False
            self._copies.put(pipeline)

    def format(self, request: BatchingRequest, images: List[Any]) -> Any:
        return handle_image_result(request.response_format, images)

    # -- request preparation -------------------------------------------
    def _build_call_kwargs(
        self, pipeline: Any, request: BatchingRequest
    ) -> Dict[str, Any]:
        kwargs = dict(request.generate_kwargs)
        kwargs["prompt"] = request.prompt
        for key in (
            "loras",
            "controlnet",
            "use_lightning",
            "is_padded",
            "origin_size",
            "progressor",
            "request_id",
            "_priority_managed",
        ):
            kwargs.pop(key, None)
        sampler_name = kwargs.pop("sampler_name", None)
        scheduler_name = self._model._normalize_scheduler_name(
            kwargs.pop("scheduler", None)
        )
        # The public request.n is authoritative for admission; do not let a
        # conflicting num_images_per_prompt expand the generated batch beyond
        # the image/pixel budget accounted for by the scheduler.
        n = int(request.n)

        base_scheduler = pipeline.scheduler
        pipeline.scheduler = copy.deepcopy(self._pipeline.scheduler)
        if sampler_name:
            scheduler_obj = self._model._get_scheduler(
                pipeline, sampler_name, scheduler_name
            )
            if scheduler_obj is not None and self._model._need_set_scheduler(
                scheduler_obj
            ):
                pipeline.scheduler = scheduler_obj
        del base_scheduler

        seed = kwargs.pop("seed", None)
        device = _pipeline_device(pipeline)
        seeds = resolve_image_seed_list(seed, n)
        if seeds is not None:
            kwargs["generator"] = [
                torch.Generator(device=device).manual_seed(value) for value in seeds
            ]
        elif seed is not None and seed != -1:
            kwargs["generator"] = torch.Generator(device=device).manual_seed(int(seed))
        else:
            kwargs["generator"] = torch.Generator(device=device).manual_seed(
                random.SystemRandom().randrange(MAX_IMAGE_SEED + 1)
            )
        kwargs["num_images_per_prompt"] = n
        try:
            call_parameters = dict(inspect.signature(pipeline.__call__).parameters)
        except (AttributeError, TypeError, ValueError):
            call_parameters = {}
        if "callback_on_step_end" in call_parameters:
            kwargs["callback_on_step_end"] = self._make_step_callback(pipeline, request)
        elif "callback" in call_parameters:
            # PixArt Alpha/Sigma only declare the legacy callback API and
            # silently ignore callback_on_step_end through **kwargs.
            kwargs["callback"] = self._make_legacy_step_callback(pipeline, request)
            kwargs["callback_steps"] = 1
        else:
            kwargs["callback_on_step_end"] = self._make_step_callback(pipeline, request)
        self._model._filter_kwargs(pipeline, kwargs)
        return kwargs

    def _report_step(self, pipeline: Any, request: BatchingRequest, step: int) -> None:
        request.steps_done = max(request.steps_done, step + 1)
        # Mirror the serial path's progress contract: report local progress up
        # to 1.0 so StageProgressors that wrap this call advance exactly like
        # the serial path.  Do not cap below 1.0; the outer Progressor context
        # handles the final transition.
        num_steps = getattr(pipeline, "num_timesteps", None)
        try:
            num_steps = int(num_steps) if num_steps is not None else 0
        except (TypeError, ValueError):
            num_steps = 0
        if num_steps <= 0:
            timesteps = getattr(pipeline.scheduler, "timesteps", None)
            try:
                num_steps = len(timesteps) if timesteps is not None else 0
            except TypeError:
                num_steps = 0
        if num_steps <= 0:
            num_steps = int(request.generate_kwargs.get("num_inference_steps") or 1)
        local_progress = min((step + 1) / max(num_steps, 1), 1.0)
        progressor = request.progressor
        if progressor is not None:
            try:
                progressor.set_progress(local_progress, info="image batching")
            except Exception:  # noqa: BLE001 - progress must never fail a request
                pass
        if request.cancel_event.is_set():
            raise RequestCancelled()

    def _make_step_callback(self, pipeline: Any, request: BatchingRequest):
        def on_step_end(*callback_args):
            callback_kwargs = callback_args[-1]
            try:
                step = int(callback_args[-3])
            except (IndexError, TypeError, ValueError):
                step = 0
            self._report_step(pipeline, request, step)
            return callback_kwargs

        return on_step_end

    def _make_legacy_step_callback(self, pipeline: Any, request: BatchingRequest):
        def on_step(step: int, timestep: Any = None, latents: Any = None):
            try:
                step = int(step)
            except (TypeError, ValueError):
                step = 0
            self._report_step(pipeline, request, step)
            return None

        return on_step
