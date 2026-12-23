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

"""Forward-call coalescing for diffusers pipelines.

Each request runs the *unmodified* diffusers pipeline call in its own worker
thread on a per-request pipeline copy (shared weights, private scheduler).  A
wrapper installed on the shared denoiser module (``unet``/``transformer``)
submits every denoise-step forward call to a :class:`BatchCoordinator`.  The
coordinator fuses calls with identical tensor contracts into one forward pass
and slices the results back to the callers.

This is what turns independent pipeline calls into step-level continuous
batching without re-implementing any diffusion loop: requests join at their own
step 0 and leave at their own final step.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# Dynamic imports keep this module usable in CPU-only CI where diffusers is
# not installed.


class FusionError(Exception):
    """The concurrent calls cannot be expressed as one fused forward."""


def is_tensor(obj: Any) -> bool:
    return isinstance(obj, torch.Tensor)


def iter_tensors(obj: Any):
    if is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from iter_tensors(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_tensors(value)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            yield from iter_tensors(getattr(obj, field.name))


def first_tensor(obj: Any) -> Optional[torch.Tensor]:
    return next(iter_tensors(obj), None)


def contains_tensor_sequence(obj: Any) -> bool:
    """True when ``obj`` is a list/tuple carrying per-sample tensors.

    Some pipelines (e.g. Z-Image) pass latents as ``[Tensor[C, ...], ...]``.
    The first dimension of each element is the channel count, not a batch row,
    so fusing these calls along that axis would corrupt them.  Such calls are
    kept out of tensor-axis fusion and executed as separate forwards.
    """
    if isinstance(obj, (list, tuple)):
        return any(is_tensor(item) or contains_tensor_sequence(item) for item in obj)
    if isinstance(obj, dict):
        return any(contains_tensor_sequence(value) for value in obj.values())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return any(
            contains_tensor_sequence(getattr(obj, field.name))
            for field in dataclasses.fields(obj)
        )
    return False


def rows_of(obj: Any) -> int:
    tensor = first_tensor(obj)
    if tensor is None or tensor.dim() == 0:
        return 1
    return int(tensor.shape[0])


def spec_of(obj: Any):
    """Structural signature; calls can be fused only when their specs match."""
    if is_tensor(obj):
        return ("T", tuple(obj.shape), str(obj.dtype), str(obj.device))
    if obj is None:
        return ("None",)
    if isinstance(obj, bool):
        return ("B", obj)
    if isinstance(obj, int):
        return ("I", obj)
    if isinstance(obj, float):
        return ("F", obj)
    if isinstance(obj, str):
        return ("S", obj)
    if isinstance(obj, bytes):
        return ("By", obj)
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, tuple(spec_of(item) for item in obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # HuggingFace ModelOutput objects are both dataclasses and dict
        # subclasses; the dataclass branch preserves their concrete type.
        return (
            "DC",
            type(obj).__name__,
            tuple(
                (field.name, spec_of(getattr(obj, field.name)))
                for field in dataclasses.fields(obj)
            ),
        )
    if isinstance(obj, dict):
        return ("D", tuple((key, spec_of(obj[key])) for key in sorted(obj)))
    return ("O", type(obj).__name__, repr(obj))


def _fuse_tensor(tensors: List[torch.Tensor], rows: List[int]) -> torch.Tensor:
    first = tensors[0]
    if first.dim() == 0:
        # Per-row scalar such as the diffusion timestep: expand each call's
        # scalar to the number of rows it contributes, then concatenate.
        return torch.cat(
            [tensor.expand(rows_i) for tensor, rows_i in zip(tensors, rows)], dim=0
        )
    if all(tensor.shape[0] == rows_i for tensor, rows_i in zip(tensors, rows)):
        if not all(
            tensor.shape[1:] == first.shape[1:]
            and tensor.dtype == first.dtype
            and tensor.device == first.device
            for tensor in tensors
        ):
            raise FusionError(
                "cannot fuse tensors with different non-batch shapes/dtypes: "
                f"{[tuple(tensor.shape) for tensor in tensors]}"
            )
        return torch.cat(tensors, dim=0)
    if all(tensor.shape == first.shape for tensor in tensors) and all(
        torch.equal(tensor, first) for tensor in tensors
    ):
        # Shared, non-batch tensor (e.g. FLUX txt_ids/img_ids).
        return first
    if all(tensor.shape[0] == 1 for tensor in tensors) and all(
        torch.equal(tensor, first) for tensor in tensors
    ):
        return first
    raise FusionError(
        "cannot fuse tensors: "
        f"shapes={[tuple(tensor.shape) for tensor in tensors]} rows={rows}"
    )


def fuse_tree(objs: List[Any], rows: Optional[List[int]] = None) -> Any:
    """Recursively concatenate a list of structurally identical call arguments.

    ``rows`` is the per-call batch size; it is used to expand 0-d per-row
    scalars (the diffusion timestep).
    """
    if not objs:
        raise FusionError("cannot fuse an empty list")
    first = objs[0]
    if rows is None:
        rows = [rows_of(obj) for obj in objs]
    if is_tensor(first):
        return _fuse_tensor(objs, rows)
    if first is None:
        if not all(obj is None for obj in objs):
            raise FusionError("None value mismatch")
        return None
    if isinstance(first, (bool, int, float, str, bytes)):
        if not all(obj == first for obj in objs):
            raise FusionError(f"scalar value mismatch: {first!r}")
        return first
    if isinstance(first, (list, tuple)):
        if not all(type(obj) is type(first) and len(obj) == len(first) for obj in objs):
            raise FusionError("list/tuple shape mismatch")
        fused = [
            fuse_tree([obj[index] for obj in objs], rows) for index in range(len(first))
        ]
        return tuple(fused) if isinstance(first, tuple) else fused
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        if not all(type(obj) is type(first) for obj in objs):
            raise FusionError("dataclass type mismatch")
        return type(first)(
            **{
                field.name: fuse_tree([getattr(obj, field.name) for obj in objs], rows)
                for field in dataclasses.fields(first)
            }
        )
    if isinstance(first, dict):
        keys = set(first)
        if not all(isinstance(obj, dict) and set(obj) == keys for obj in objs):
            raise FusionError("dict keys mismatch")
        return {key: fuse_tree([obj[key] for obj in objs], rows) for key in first}
    if all(obj == first for obj in objs):
        return first
    raise FusionError(f"unsupported argument type {type(first)!r}")


def split_tree(obj: Any, sizes: List[int]) -> List[Any]:
    """Inverse of :func:`fuse_tree`; splits an output object per caller.

    Tensor results are views into the fused output (``torch.split``), so callers
    must treat fused results as read-only.
    """
    total = sum(sizes)
    if is_tensor(obj):
        if obj.dim() > 0 and obj.shape[0] == total and len(sizes) > 1:
            return list(torch.split(obj, sizes, dim=0))
        return [obj for _ in sizes]
    if isinstance(obj, (list, tuple)):
        element_parts = [split_tree(item, sizes) for item in obj]
        transposed = [
            [part[index] for part in element_parts] for index in range(len(sizes))
        ]
        return (
            [tuple(row) for row in transposed] if isinstance(obj, tuple) else transposed
        )
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # ModelOutput objects are dict subclasses as well; rebuild the original
        # type so downstream integer/attribute indexing keeps working.
        fields = dataclasses.fields(obj)
        field_parts = {
            field.name: split_tree(getattr(obj, field.name), sizes) for field in fields
        }
        return [
            type(obj)(
                **{field.name: field_parts[field.name][index] for field in fields}
            )
            for index in range(len(sizes))
        ]
    if isinstance(obj, dict):
        dict_parts = {key: split_tree(value, sizes) for key, value in obj.items()}
        return [
            {key: dict_parts[key][index] for key in dict_parts}
            for index in range(len(sizes))
        ]
    return [obj for _ in sizes]


_SHARED_POSITION_KEY_HINTS = ("ids", "position", "pos_embed")


def _is_shared_position_kwarg(name: str) -> bool:
    """Whether a forward kwarg is a shared position/ID tensor.

    FLUX-style transformers take shared ``txt_ids``/``img_ids`` tensors whose
    leading dimension can equal the per-call row count even though they are not
    batch rows.  These must not be concatenated along the batch axis.
    """
    lowered = name.lower()
    return any(hint in lowered for hint in _SHARED_POSITION_KEY_HINTS)


def _shared_values_equal(lhs: Any, rhs: Any) -> bool:
    if is_tensor(lhs) or is_tensor(rhs):
        if not (is_tensor(lhs) and is_tensor(rhs)):
            return False
        return (
            lhs.shape == rhs.shape
            and lhs.dtype == rhs.dtype
            and lhs.device == rhs.device
            and bool(torch.equal(lhs, rhs))
        )
    try:
        return bool(lhs == rhs)
    except (TypeError, ValueError):
        return False


def _split_shared_kwargs(
    kwargs_list: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract shared position/ID kwargs before batch-axis tensor fusion."""
    shared: Dict[str, Any] = {}
    stripped: List[Dict[str, Any]] = []
    for kwargs in kwargs_list:
        call_kwargs = dict(kwargs)
        for key, value in kwargs.items():
            if not _is_shared_position_kwarg(key):
                continue
            if key in shared:
                if not _shared_values_equal(shared[key], value):
                    raise FusionError(
                        f"shared position tensor {key!r} differs between calls"
                    )
            else:
                shared[key] = value
            call_kwargs.pop(key, None)
        stripped.append(call_kwargs)
    return stripped, shared


class _PendingCall:
    __slots__ = (
        "spec",
        "args",
        "kwargs",
        "rows",
        "fusible",
        "event",
        "result",
        "error",
    )

    def __init__(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        self.spec = (spec_of(args), spec_of(kwargs))
        self.args = args
        self.kwargs = kwargs
        tensor = first_tensor(args)
        if tensor is None:
            tensor = first_tensor(kwargs)
        if tensor is None:
            self.rows = 1
        elif tensor.dim() == 0:
            self.rows = 1
        else:
            self.rows = int(tensor.shape[0])
        self.fusible = not any(
            contains_tensor_sequence(arg) for arg in args
        ) and not any(contains_tensor_sequence(value) for value in kwargs.values())
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class BatchCoordinator:
    """Fuses concurrent denoiser forward calls issued from worker threads."""

    def __init__(
        self,
        orig_forward: Callable[..., Any],
        window_ms: float = 3.0,
        max_batch: int = 8,
        max_rows: int = 32,
        active_provider: Optional[Callable[[], int]] = None,
    ):
        self._orig_forward = orig_forward
        self._window_s = max(0.0, window_ms) / 1000.0
        self._max_batch = max(1, int(max_batch))
        self._max_rows = max(1, int(max_rows))
        self._active_provider = active_provider
        self._cv = threading.Condition()
        self._pending: List[_PendingCall] = []
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="xinference-image-coalescer", daemon=True
        )
        self.stats = {
            "solo_calls": 0,
            "fused_calls": 0,
            "fused_rows": 0,
            "fusion_errors": 0,
            "max_group_rows": 0,
        }
        self._thread.start()

    # -- called from worker threads -------------------------------------
    def submit(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        call = _PendingCall(args, kwargs)
        with self._cv:
            if self._closed:
                return self._orig_forward(*args, **kwargs)
            self._pending.append(call)
            self._cv.notify()
        if not call.event.wait(timeout=600.0):
            raise RuntimeError("image forward coalescer timed out waiting for a batch")
        if call.error is not None:
            raise call.error
        return call.result

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout=5.0)

    # -- coordinator thread ---------------------------------------------
    def _collect(self) -> List[_PendingCall]:
        with self._cv:
            while not self._pending and not self._closed:
                self._cv.wait(timeout=1.0)
            if not self._pending:
                return []
            if not self._pending[0].fusible:
                # Per-sample list contracts (e.g. Z-Image latents) cannot be
                # concatenated along the first dimension; run each call solo
                # instead of spending the fusion window on it.
                return [self._pending.pop(0)]
            window_s = self._window_s
            target_calls = self._max_batch
            if self._active_provider is not None:
                try:
                    active = int(self._active_provider())
                    if active <= 1:
                        # A solo request has nobody to merge with: do not add
                        # the fusion window to every denoise step.
                        window_s = 0.0
                    else:
                        # All currently active requests may already be waiting;
                        # do not sit out the whole window when they are.
                        target_calls = min(self._max_batch, active)
                except Exception:  # noqa: BLE001 - hint must never break batching
                    pass
            if window_s > 0.0 and len(self._pending) < target_calls:
                deadline = time.monotonic() + window_s
                while len(self._pending) < target_calls:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cv.wait(timeout=remaining)
            # Keep every call in _pending until the group is returned, so a
            # failure in this method still finds all of them (see _run).
            first = self._pending[0]
            group = [first]
            rest: List[_PendingCall] = []
            rows = first.rows
            for call in self._pending[1:]:
                if not call.fusible:
                    rest.append(call)
                elif (
                    call.spec == first.spec
                    and len(group) < self._max_batch
                    and rows + call.rows <= self._max_rows
                ):
                    group.append(call)
                    rows += call.rows
                else:
                    rest.append(call)
            self._pending = rest
            return group

    def _run_group(self, group: List[_PendingCall]) -> None:
        try:
            if len(group) == 1:
                with torch.inference_mode():
                    group[0].result = self._orig_forward(
                        *group[0].args, **group[0].kwargs
                    )
                self.stats["solo_calls"] += 1
                return
            try:
                fused_args = fuse_tree(
                    [call.args for call in group], [call.rows for call in group]
                )
                stripped_kwargs, shared_kwargs = _split_shared_kwargs(
                    [call.kwargs for call in group]
                )
                fused_kwargs = fuse_tree(stripped_kwargs, [call.rows for call in group])
                if shared_kwargs:
                    fused_kwargs.update(shared_kwargs)
                with torch.inference_mode():
                    fused_output = self._orig_forward(*fused_args, **fused_kwargs)
                parts = split_tree(fused_output, [call.rows for call in group])
            except FusionError:
                logger.debug("image forward fusion failed, falling back to solo calls")
                self.stats["fusion_errors"] += 1
                with torch.inference_mode():
                    for call in group:
                        call.result = self._orig_forward(*call.args, **call.kwargs)
                        self.stats["solo_calls"] += 1
                return
            for call, part in zip(group, parts):
                call.result = part
            total_rows = sum(call.rows for call in group)
            self.stats["fused_calls"] += 1
            self.stats["fused_rows"] += total_rows
            self.stats["max_group_rows"] = max(self.stats["max_group_rows"], total_rows)
        except BaseException as exc:  # noqa: BLE001 - propagate to every waiter
            for call in group:
                call.error = exc
        finally:
            for call in group:
                call.event.set()

    def _fail_pending(self, exc: BaseException) -> None:
        # Close under the lock submit() takes: a later call runs its forward
        # directly instead of queueing behind a collector that is gone.
        with self._cv:
            self._closed = True
            pending, self._pending = self._pending, []
        for call in pending:
            call.error = exc
            call.event.set()

    def _run(self) -> None:
        while True:
            try:
                group = self._collect()
            except BaseException as exc:  # noqa: BLE001 - propagate to every waiter
                self._fail_pending(exc)
                logger.exception(
                    "Image batch collection failed, disabling fusion on this coordinator"
                )
                return
            if not group:
                return
            self._run_group(group)


class ForwardCoalescer:
    """Installs the coalescing wrapper on a shared denoiser module.

    ``module.forward`` is replaced by an instance attribute so the module keeps
    its identity/type (important for ``save_pretrained``/``from_pipe``/hooks).
    """

    def __init__(self, module: torch.nn.Module, coordinator: BatchCoordinator):
        self._module = module
        self._coordinator = coordinator
        self._orig_forward = module.forward
        self._tls = threading.local()

    def install(self) -> None:
        orig_forward = self._orig_forward
        coordinator = self._coordinator
        tls = self._tls

        def coalesced_forward(*args, **kwargs):
            if getattr(tls, "active", False):
                return coordinator.submit(args, kwargs)
            return orig_forward(*args, **kwargs)

        self._module.forward = coalesced_forward

    def uninstall(self) -> None:
        try:
            del self._module.forward
        except AttributeError:
            pass

    @property
    def tls(self) -> threading.local:
        return self._tls


def format_stats(stats: Dict[str, Any]) -> str:
    return (
        "image batching: fused_calls={fused_calls} fused_rows={fused_rows} "
        "solo_calls={solo_calls} fusion_errors={fusion_errors} "
        "max_group_rows={max_group_rows}".format(**stats)
    )


def chunked(items: List[Any], size: int):
    """Yield consecutive chunks of ``items`` (small helper used by decode)."""
    iterator = iter(items)
    while True:
        chunk = list(itertools.islice(iterator, size))
        if not chunk:
            return
        yield chunk
