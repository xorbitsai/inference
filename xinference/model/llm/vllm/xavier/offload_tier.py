# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Share vLLM-owned offload chunks without interpreting KV or recurrent state."""

import asyncio
import hashlib
import logging
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import wait
from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np
import xoscar as xo
from vllm import __version__ as VLLM_VERSION
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadKey,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
)
from vllm.v1.kv_offload.file_mapper import FileMapper

try:
    from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
except ImportError:  # vLLM < 0.35
    from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
try:
    from vllm.v1.kv_offload.tiering.base import SecondaryTierRequestContext
except ImportError:
    SecondaryTierRequestContext = RequestOffloadingContext
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager, TransferJob
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from ...xavier.actor_loop import acquire_actor_loop, release_actor_loop
from ...xavier.contract import fingerprint_metadata

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec
    from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
    from vllm.v1.kv_offload.tiering.base import ParentContext

logger = logging.getLogger(__name__)
_RPC_TIMEOUT = 5
_MAX_BATCH_BYTES = 16 * 1024**2


class _Client(threading.local):
    """The xoscar ref, its loop and any mapping belong to one worker."""

    def __init__(self):
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.ref = None
        self.mapped = None


class _XavierLookup(AsyncLookupManager):
    def __init__(self, tier: "XavierOffloadTier", *, serial: bool):
        self._tier = tier
        self._serial = serial
        super().__init__(tier.tier_type)

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        if self._serial:
            # Keep replica handoff ordered with its transfers.
            return self._tier._executor.submit(
                self._tier._contains, keys, req_context
            ).result()
        # vLLM owns the calling thread and has no public teardown hook.
        # Only the resolved ActorRef (address and uid) survives between
        # batches on this thread. Loop-bound clients must drain here.
        try:
            return self._tier._contains(keys, req_context)
        finally:
            self._tier._release_loop(keep_ref=True)


class XavierOffloadTier(SecondaryTierManager):
    medium = Medium.CPU
    cache_hit_source = CacheHitSource.P2P

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        tier_type: str,
        address: str,
        uid: bytes,
        model_hash: str,
        state_dtypes: list[str],
        checkpoint_identity: Optional[str] = None,
        prefix_hash_algorithm: Optional[str] = None,
        backpressure_detector: Optional["BackpressureDetector"] = None,
        native_scale_in: bool = False,
        primary_kv_view: Optional[memoryview] = None,
        parent_ctx: Optional["ParentContext"] = None,
    ) -> None:
        # vLLM 0.36 passes the primary view inside a shared parent context.
        super().__init__(
            offloading_spec,
            parent_ctx if parent_ctx is not None else primary_kv_view,
            tier_type,
            backpressure_detector,
        )
        self.locality = Locality.REMOTE
        self._native_scale_in = native_scale_in
        self._address = address
        self._uid = uid
        # One chunk occupies a row in the primary tier. Keep group IDs in
        # OffloadKey and include the actual host layout in the namespace.
        self._rows = np.asarray(self._primary_kv_view)
        self._page_bytes = self._rows.shape[1]
        mapper = FileMapper.from_offloading_spec("", offloading_spec)
        layout = mapper.get_run_config()
        if checkpoint_identity is not None:
            # EngineCore finishes all worker mappings before constructing
            # the scheduler's secondary tier. Drop the names now so even a
            # forced exit releases the region with its last mapping.
            offloading_spec._scheduler_mmap._unlink()
            layout["model_name"] = checkpoint_identity
            layout["prefix_keys"] = {
                "algorithm": prefix_hash_algorithm,
                "python_hash_seed": os.getenv("PYTHONHASHSEED"),
            }
        self._namespace = fingerprint_metadata(
            {
                "vllm": VLLM_VERSION,
                "model": model_hash,
                "layout": layout,
                "cache_layout": offloading_spec.config.kv_cache_layout,
                "worker_bytes": offloading_spec.config.worker_kv_bytes_per_block,
                "chunk_bytes": self._page_bytes,
                "state_dtypes": state_dtypes,
                "conv_state_layout": get_conv_state_layout(),
            }
        )
        self._batch_size = max(1, min(128, _MAX_BATCH_BYTES // self._page_bytes))
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="xavier-kv"
        )
        self._client = _Client()
        self._jobs: dict[Future[JobResult], TransferJob] = {}
        if checkpoint_identity is not None:
            # Reject a mismatched deployment namespace before the replica is READY.
            try:
                self._scale_in_rpc("contains", time.monotonic() + _RPC_TIMEOUT, [])
            except Exception:
                # Never join a timed-out probe here. Release its loop on the
                # owning thread after the bounded transport wait unwinds.
                self._executor.submit(self._release_loop)
                self._executor.shutdown(wait=False)
                raise
        self._lookup = _XavierLookup(self, serial=checkpoint_identity is not None)
        self._gate = threading.Lock()
        self._closed = False
        self._stopped = threading.Event()

    def _rpc(self, method: str, *args, deadline: Optional[float] = None):
        # Resolve the actor separately on each calling thread. Only the
        # transfer executor maps the primary rows into the shared arena.
        async def call():
            if self._client.ref is None:
                ref = await xo.actor_ref(address=self._address, uid=self._uid)
                config = await ref.configure_pages(self._namespace, self._page_bytes)
                if method == "configure_pages" and isinstance(config, dict):
                    self._client.mapped = self._attach(config.get("hybrid_pages"))
                self._client.ref = ref
                if method == "configure_pages":
                    return config
            return await getattr(self._client.ref, method)(
                *((self._namespace, *args) if method != "bind_cache_session" else args)
            )

        if self._client.loop is None:
            self._client.loop = acquire_actor_loop()
        timeout: float = _RPC_TIMEOUT
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise TimeoutError("Replica KV storage handoff timed out")
        try:
            return self._client.loop.run_until_complete(xo.wait_for(call(), timeout))
        except Exception:
            self._client.ref = None
            self._client.mapped = None
            raise

    @staticmethod
    def _key(key: OffloadKey) -> str:
        # The actor uses SHA-256 keys. OffloadKey also includes the group ID.
        return hashlib.sha256(key).hexdigest()

    def _contains(
        self, keys: list[OffloadKey], req_context: Optional[ReqContext] = None
    ) -> list[bool]:
        from ...xavier.cache_lifecycle import CACHE_SESSION_ARG

        session = (
            (req_context.kv_transfer_params or {}).get(CACHE_SESSION_ARG)
            if req_context
            else None
        )
        if isinstance(session, dict):
            try:
                self._rpc(
                    "bind_cache_session",
                    session,
                    [self._key(key) for key in keys[:4096]],
                )
            except Exception:
                logger.debug("Agent offload binding unavailable", exc_info=True)
        hits = []
        for start in range(0, len(keys), 4096):
            hits.extend(
                self._rpc(
                    "contains", [self._key(k) for k in keys[start : start + 4096]]
                )
            )
        return hits

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        found = self._lookup.lookup(key, req_context)
        if found is None:
            return LookupResult.RETRY
        return LookupResult.HIT if found else LookupResult.MISS

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return SecondaryTierRequestContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup.cleanup(req_context.req_id)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup.flush()

    def submit_store(self, job_metadata: TransferJob) -> None:
        with self._gate:
            if self._closed:
                raise RuntimeError("Xavier offload tier is closed")
            # On vLLM 0.36, claim promotion slots under the manager lock.
            # A declined allocation is a completed no-op. vLLM tracks the miss.
            if (
                job_metadata.is_promotion
                and hasattr(job_metadata, "materialize")
                and not job_metadata.materialize()
            ):
                future: Future[JobResult] = Future()
                future.set_result(JobResult(job_id=job_metadata.job_id, success=True))
            else:
                future = self._executor.submit(self._transfer, job_metadata)
            self._jobs[future] = job_metadata

    submit_load = submit_store

    @property
    def scale_in_batch_size(self) -> int:
        return self._batch_size

    def _scale_in_rpc(self, method: str, deadline: float, *args):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Replica KV storage handoff timed out")
        future = self._executor.submit(self._rpc, method, *args, deadline=deadline)
        try:
            return future.result(timeout=remaining)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError("Replica KV storage handoff timed out") from exc

    def scale_in_prepare(
        self, keys: list[OffloadKey], lease: str, deadline: float
    ) -> None:
        if not self._native_scale_in:
            return
        for offset in range(0, len(keys), 4096):
            hashes = [self._key(key) for key in keys[offset : offset + 4096]]
            if not self._scale_in_rpc("prepare_scale_in", deadline, hashes, lease):
                raise RuntimeError(
                    "Native Xavier cannot reserve the complete replica KV inventory. "
                    "Check xavier_cache_bytes and the scale-in lease"
                )

    def scale_in_missing(
        self, keys: list[OffloadKey], deadline: float
    ) -> list[OffloadKey]:
        hashes = [self._key(key) for key in keys]
        found = self._scale_in_rpc("verified_pages", deadline, hashes)
        return [key for key, present in zip(keys, found, strict=True) if not present]

    def scale_in_publish(self, keys, slots, deadline: float) -> None:
        pending = [(self._key(key), row) for key, row in zip(keys, slots, strict=True)]
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "Shared Xavier storage could not store every replica KV block"
                )
            accepted = self._scale_in_rpc(
                "put",
                deadline,
                [key for key, _ in pending],
                [self._rows[row].tobytes() for _, row in pending],
            )
            pending = [
                entry
                for entry, saved in zip(pending, accepted, strict=True)
                if not saved
            ]
            if pending:
                if self._native_scale_in:
                    raise RuntimeError("Native Xavier lost its KV reservation")
                # L1 eviction and cascades to disk run asynchronously. Keep the
                # vLLM staging rows pinned while retrying only rejected writes.
                time.sleep(max(0.0, min(0.1, deadline - time.monotonic())))

    def scale_in_confirm(
        self, keys: list[OffloadKey], lease: str, deadline: float
    ) -> None:
        for offset in range(0, len(keys), 4096):
            if time.monotonic() >= deadline:
                raise TimeoutError("Replica KV handoff timed out")
            hashes = [self._key(key) for key in keys[offset : offset + 4096]]
            if not self._scale_in_rpc("reserve_scale_in", deadline, hashes, lease):
                raise RuntimeError(
                    "Shared Xavier storage could not reserve every replica KV block"
                )

    def _attach(self, info):
        if not info or sys.platform != "linux":
            return None
        from ...xavier.backends.torch.shared_pages import map_pages
        from ...xavier.local_directory import _boot_id

        try:
            if info["boot_id"] != _boot_id() or info["page_bytes"] != self._page_bytes:
                return None
            nonce = info["nonce"]
            pages = map_pages(
                info["path"], bytes.fromhex(nonce), self._page_bytes, info["slots"]
            )
            return nonce, pages.numpy()
        except (OSError, ValueError, RuntimeError, KeyError):
            logger.debug("Xavier shared pages inaccessible, using RPC", exc_info=True)
            return None

    def _local_transfer(self, keys, rows, write):
        if self._client.mapped is None:
            return None
        nonce, pages = self._client.mapped
        # A single-use pipe identifies exactly this live operation to the
        # actor, even after a timeout, fd reuse, or an EngineCore crash.
        try:
            read, write_fd = os.pipe()
        except OSError:
            return None
        try:
            stat = os.fstat(read)
            marker = (threading.get_native_id(), read, stat.st_dev, stat.st_ino)
            reservation = self._rpc("reserve_pages", nonce, keys, write, marker)
            if reservation is False:
                self._client.mapped = None
                return None
            if reservation is None:
                return False
            ticket, slots = reservation
            ok = False
            try:
                for row, slot in zip(rows, slots, strict=True):
                    if write and slot == -1:
                        continue
                    if not 0 <= slot < len(pages):
                        raise ValueError("Invalid Xavier shared page slot")
                    if write:
                        pages[slot] = self._rows[row]
                    else:
                        self._rows[row] = pages[slot]
                ok = True
            finally:
                finished = self._rpc("finish_pages", ticket, ok)
            return finished
        finally:
            os.close(read)
            os.close(write_fd)

    def _transfer(self, job: TransferJob) -> JobResult:
        started = time.monotonic()
        keys = [self._key(key) for key in job.keys]
        transferred = 0
        try:
            if self._client.ref is None:
                self._rpc("configure_pages", self._page_bytes)
            # RPC payload limits apply only to byte copies.
            start = 0
            while start < len(keys):
                end = min(
                    start
                    + (4096 if self._client.mapped is not None else self._batch_size),
                    len(keys),
                )
                local = self._local_transfer(
                    keys[start:end], job.chunk_ids[start:end], not job.is_promotion
                )
                if local is False:
                    break
                if local is True:
                    transferred += end - start
                    start = end
                    continue
                end = start + self._batch_size
                batch = keys[start:end]
                rows = job.chunk_ids[start:end]
                if job.is_promotion:
                    pages = self._rpc("get", batch)
                    if len(pages) != len(batch):
                        # An eviction after lookup makes this promotion a miss.
                        # vLLM keeps the primary rows private until completion.
                        break
                    for row, page in zip(rows, pages):
                        self._rows[row] = np.frombuffer(page, dtype=np.uint8)
                else:
                    published = self._rpc(
                        "put", batch, [self._rows[row].tobytes() for row in rows]
                    )
                    if not all(published):
                        break
                transferred += len(batch)
                start += len(batch)
        except Exception:
            logger.warning("Xavier offload transfer failed", exc_info=True)
        return JobResult(
            job_id=job.job_id,
            success=transferred == len(keys),
            transfer_time=time.monotonic() - started,
            transfer_bytes=transferred * self._page_bytes,
        )

    def get_finished_jobs(self) -> Iterable[JobResult]:
        for future in list(self._jobs):
            if future.done():
                job = self._jobs.pop(future)
                result = future.result()
                if job.is_promotion and not result.success:
                    self._lookup.mark_miss(job.keys)
                yield result

    def has_pending_work(self) -> bool:
        return bool(self._jobs)

    def drain_jobs(self) -> None:
        with self._gate:
            jobs = list(self._jobs)
        wait(jobs)

    def _release_loop(self, *, keep_ref: bool = False) -> None:
        if not keep_ref:
            self._client.ref = None
            self._client.mapped = None
        loop, self._client.loop = self._client.loop, None
        if loop is not None:
            release_actor_loop(loop)

    def shutdown(self) -> None:
        with self._gate:
            closing = self._closed
            self._closed = True
        if closing:
            self._stopped.wait()
            return
        # Drain accepted lookups before releasing the transfer loop on
        # its owning thread. Never hold the gate across a join or an RPC.
        try:
            try:
                self._lookup.shutdown()
            finally:
                self._executor.submit(self._release_loop).result()
        finally:
            # Worker shutdown waits for the last CPU copy, even on failure.
            self._executor.shutdown()
            del self._rows
            self._stopped.set()
