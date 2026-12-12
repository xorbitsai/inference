# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""vLLM V1 adapter for canonical Xavier GPU pages shared with SGLang."""

import asyncio
import logging
import math
import os
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
import xoscar as xo
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata

from ...xavier.actor_loop import release_actor_loop
from ...xavier.backends.torch.pd import CrossEngineGPUActor, canonical_vllm_views
from ...xavier.contract import KVCacheContract
from ...xavier.parallel import ParallelKV, ParallelPrefillRef
from ...xavier.pd_contract import (
    build_pd_contract,
    prompt_digest,
    validate_handoff_scope,
)
from ...xavier.transport import gpu_pool_options
from .v1_connector import XavierConnector

logger = logging.getLogger(__name__)


def configure_cross_engine(model_path, model_config, cache_config):
    if model_config is None:
        raise ValueError("Missing cross-engine vLLM model configuration")
    if any(
        model_config.get(name)
        for name in (
            "hf_overrides",
            "rope_scaling",
            "rope_theta",
            "lora_modules",
            "speculative_config",
            "kv_transfer_config",
            "tokenizer",
            "tokenizer_revision",
            "model_loader_extra_config",
        )
    ) or model_config.get("load_format", "auto") not in ("auto", "safetensors"):
        raise ValueError(
            "Cross-engine Xavier requires local weights without semantic overrides"
        )
    dtype = cache_config.get("logical_dtype", "float16")
    allowed = ("half", "float16") if dtype == "float16" else ("bfloat16",)
    if model_config.get("dtype", "auto") not in (
        None,
        "auto",
        *allowed,
    ) or model_config.get("kv_cache_dtype", "auto") not in ("auto", dtype):
        raise ValueError(f"Cross-engine Xavier PD requires {dtype} weights and KV")
    if model_config.get("quantization") not in (None, "none"):
        raise ValueError("Cross-engine Xavier PD requires unquantized weights")
    if model_config.get("block_size", 64) != 64:
        raise ValueError("Cross-engine Xavier PD requires 64-token pages")
    contract = build_pd_contract(
        model_path, model_config.get("max_model_len"), logical_dtype=dtype
    )
    cache_config["contract"] = contract.to_dict()
    plan = ParallelKV(
        model_config.get("tensor_parallel_size", 1),
        model_config.get("pipeline_parallel_size", 1),
    )
    cache_config["parallel_contract"] = (plan.tp, plan.pp)
    model_config.update(dtype=dtype, block_size=64)
    # Prefix reuse within P remains native. D owns complete per-request pages.
    if cache_config.get("role") == "decode":
        model_config["enable_prefix_caching"] = False


@dataclass
class CrossEngineMetadata(KVConnectorMetadata):
    direct_sends: set[str] = field(default_factory=set)
    direct_store: bool = False
    loads: list[tuple[str, int, list[int]]] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    pending_aborts: dict[str, int] = field(default_factory=dict)
    prefix_meta: object = None


class CrossEngineConnector(XavierConnector):
    _shards_snapshots = False
    _supports_parallel_contract = True

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.contract = KVCacheContract.from_dict(self._xavier_config["contract"])
        self._global_contract = self.contract
        self._parallel = ParallelKV(self._tp_size, self._pp_size)
        self._local_layer_indices = None
        if (
            self._block_size != self.contract.block_size
            or vllm_config.model_config.dtype
            != getattr(torch, self.contract.logical_dtype)
        ):
            raise ValueError("Cross-engine vLLM KV differs from the dtype contract")
        self._history_enabled = False
        self._pool = None
        self._directory = None
        self._cross_requests = {}
        self._cross_allocated = {}
        self._cross_prepare_errors = {}
        self._pending_aborts = {}
        self._prefix_history = None
        if self._is_producer and self._xavier_config.get("prefix_cache"):
            from .prefix import PrefixConnector

            self._prefix_history = PrefixConnector(
                vllm_config,
                role,
                kv_cache_config,
                cache_config={
                    **self._xavier_config["prefix_cache"],
                    "contract": self.contract.to_dict(),
                },
            )

    async def directory(self):
        if self._directory is None:
            self._directory = await xo.actor_ref(
                address=self._xavier_config["address"], uid=self._xavier_config["uid"]
            )
        return self._directory

    async def _get_transfer_ref(self):
        if self._transfer_ref is None:
            directory = await self.directory()
            peers = (await directory.get_stats())["peers"]
            if self._parallel.size > 1 and self._snapshot_shard is None:
                self._transfer_ref = ParallelPrefillRef(
                    [
                        await xo.actor_ref(
                            address=peers[
                                self._parallel.replica_rank(self._rank, shard)
                            ],
                            uid=f"{CrossEngineGPUActor.default_uid()}-{self._parallel.replica_rank(self._rank, shard)}",
                        )
                        for shard in range(self._parallel.size)
                    ],
                    self._parallel,
                )
                return self._transfer_ref
            rank = (
                self._rank
                if self._parallel.size == 1
                else self._parallel.replica_rank(self._rank, self._snapshot_shard)
            )
            self._transfer_ref = await xo.actor_ref(
                address=peers[rank],
                uid=f"{CrossEngineGPUActor.default_uid()}-{rank}",
            )
        return self._transfer_ref

    async def _ensure_gpu_cache_mapping(self):
        from torch.multiprocessing.reductions import reduce_tensor
        from xoscar.backends.allocate_strategy import ProcessIndex

        async with self._gpu_mapping_lock:
            if not self._gpu_cache_mapped:
                caches = canonical_vllm_views(
                    self._registered_kv_caches,
                    self._num_cache_blocks,
                    self.contract,
                    layer_indices=self._local_layer_indices,
                )
                directory = await self.directory()
                await directory.configure(
                    self._parallel.namespace(self._global_contract),
                    self._global_contract.to_dict(),
                )
                options = gpu_pool_options(self._xavier_config["host"], os.environ)
                self._pool = await xo.create_actor_pool(
                    options["external_address"],
                    n_process=1,
                    subprocess_start_method="spawn",
                    auto_recover=False,
                )
                await self._pool.start()
                descriptors = {
                    name: reduce_tensor(cache)[1] for name, cache in caches.items()
                }
                torch.cuda.synchronize()
                rank = (
                    self._rank
                    if self._parallel.size == 1
                    else self._parallel.replica_rank(self._rank, self._snapshot_shard)
                )
                self._transfer_ref = await xo.create_actor(
                    CrossEngineGPUActor,
                    SimpleNamespace(
                        gpu_id=torch.cuda.current_device(), aux_item_lens=[]
                    ),
                    self.contract,
                    directory,
                    self._parallel.namespace(self._global_contract),
                    rank,
                    ipc_descriptors=descriptors,
                    allocate_strategy=ProcessIndex(1),
                    address=self._pool.external_address,
                    uid=f"{CrossEngineGPUActor.default_uid()}-{rank}",
                )
                if self._parallel.size > 1:
                    await directory.register_parallel_peer(
                        self._rank,
                        self._snapshot_shard,
                        (self._tp_size, self._pp_size),
                        self._coverage,
                        self._transfer_ref.address,
                    )
                else:
                    await directory.register_peer(
                        self._rank, self._transfer_ref.address
                    )
                self._gpu_cache_mapped = True
        return self._transfer_ref

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        if self._parallel.size > 1:
            layers = sorted(
                {
                    int(match.group(1))
                    for name in kv_caches
                    if (match := re.search(r"(?:^|\.)layers\.(\d+)\.", name))
                }
            )
            self._local_layer_indices = layers
            self.contract, self._coverage = self._parallel.fragment(
                self._global_contract, self._snapshot_shard, layers
            )
        self._call(self._ensure_gpu_cache_mapping())
        if self._prefix_history is not None:
            self._prefix_history.register_kv_caches(kv_caches)

    async def _prepare(self, request):
        params = request.kv_transfer_params or {}
        handoff = params.get("sglang_xavier")
        mode = "host" if self._xavier_config.get("host_handoff") else "gpu"
        if not isinstance(handoff, dict) or handoff.get("mode") != mode:
            raise ValueError("Missing cross-engine Xavier handoff room")
        validate_handoff_scope(handoff, getattr(request, "cache_salt", None))
        room = handoff["room"]
        if params.get("xavier_prompt_digest") != prompt_digest(
            request.prompt_token_ids, getattr(request, "cache_salt", None)
        ):
            raise ValueError(
                "Cross-engine Xavier prompt was not prepared with these token IDs"
            )
        return room

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self._prefix_history is not None:
            return self._prefix_history.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        if not self._is_consumer:
            return 0, False
        params = request.kv_transfer_params or {}
        if params.get("do_remote_prefill") is False:
            return 0, False
        try:
            if len(request.prompt_token_ids) < 2:
                raise ValueError(
                    "Cross-engine vLLM decode requires at least two prompt tokens"
                )
            room = self._call(self._prepare(request))
        except Exception as error:
            logger.warning("Cross-engine request preparation failed: %s", error)
            self._cross_prepare_errors[request.request_id] = str(error)
            room = 0
        tokens = max(len(request.prompt_token_ids) - 1 - num_computed_tokens, 0)
        if request.request_id in self._cross_prepare_errors:
            # Even a one-token request reaching this internal hook must fail
            # through the load callback, rather than kill the scheduler.
            tokens = max(len(request.prompt_token_ids) - num_computed_tokens, 0)
        if tokens:
            self._cross_requests[request.request_id] = room
        return tokens, bool(tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if self._prefix_history is not None:
            self._prefix_history.update_state_after_alloc(
                request, blocks, num_external_tokens
            )
            return
        if request.request_id not in self._cross_requests or not num_external_tokens:
            return
        ids = blocks.get_block_ids()
        self._cross_allocated[request.request_id] = (
            self._cross_requests[request.request_id],
            list(ids[0]),
        )
        request.kv_transfer_params["do_remote_prefill"] = False

    def build_connector_meta(self, scheduler_output):
        meta = CrossEngineMetadata(
            self._direct_sends,
            bool(scheduler_output.num_scheduled_tokens),
            pending_aborts=self._pending_aborts,
        )
        self._direct_sends = set()
        self._pending_aborts = {}
        if self._prefix_history is not None:
            meta.prefix_meta = self._prefix_history.build_connector_meta(
                scheduler_output
            )
        for request_id, (room, destinations) in self._cross_allocated.items():
            meta.loads.append((request_id, room, destinations))
            if request_id in self._cross_prepare_errors:
                meta.errors[request_id] = self._cross_prepare_errors.pop(request_id)
        self._cross_allocated.clear()
        return meta

    def start_load_kv(self, forward_context, **kwargs):
        meta = self._get_connector_metadata()
        if meta.prefix_meta is not None:
            self._prefix_history._get_connector_metadata = lambda: meta.prefix_meta
            self._prefix_history.start_load_kv(forward_context, **kwargs)
        self._direct_sends.update(meta.direct_sends)
        self._pending_aborts.update(meta.pending_aborts)
        for request_id, room, destinations in meta.loads:

            async def submit(
                room=room, destinations=destinations, request_id=request_id
            ):
                async def receive():
                    try:
                        if request_id in meta.errors:
                            raise ValueError(meta.errors[request_id])
                        actor = await self._ensure_gpu_cache_mapping()
                        fragment_room = (
                            self._parallel.room(room, self._snapshot_shard)
                            if self._parallel.size > 1
                            else room
                        )
                        return await actor.receive(fragment_room, destinations, 0)
                    except Exception:
                        # The actor fences writes before returning an error.
                        # Report it per request; raising here kills EngineCore.
                        # kv_load_failure_policy=fail prevents local prefill.
                        logger.warning(
                            "Cross-engine KV load submission failed", exc_info=True
                        )
                        return set(destinations)

                task = asyncio.create_task(receive())
                self._gpu_load_jobs[task] = [request_id]

            self._call(submit())

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        if self._is_producer and self._get_connector_metadata().direct_store:
            torch.cuda.synchronize()
        meta = self._get_connector_metadata()
        if meta.prefix_meta is not None:
            self._prefix_history._get_connector_metadata = lambda: meta.prefix_meta
            # The worker-local proxy acknowledges an owned, bounded CPU
            # snapshot. Its independent actor performs LMCache I/O afterwards.
            self._prefix_history.wait_for_save()

    def request_finished(self, request, block_ids):
        if self._prefix_history is not None:
            self._prefix_history.request_finished(request, block_ids)
        self._cross_requests.pop(request.request_id, None)
        self._cross_prepare_errors.pop(request.request_id, None)
        if self._is_producer and (request.kv_transfer_params or {}).get(
            "do_remote_decode"
        ):
            from vllm.v1.request import RequestStatus

            if request.status == RequestStatus.FINISHED_ABORTED:
                return False, None
            room, actor = None, None
            try:
                room = self._call(self._prepare(request))
                count = math.ceil(len(request.prompt_token_ids) / self._block_size)
                pages = block_ids[:count]
                if len(pages) != count or not request.output_token_ids:
                    raise RuntimeError("Incomplete cross-engine vLLM prefill")
                actor = self._call(self._get_transfer_ref())
                self._call(
                    actor.register_prefill(
                        room,
                        request.request_id,
                        pages,
                        request.output_token_ids[0],
                        len(request.prompt_token_ids),
                    )
                )
            except Exception as error:
                logger.warning("Cross-engine prefill handoff failed", exc_info=True)
                hold = False
                if actor is not None:
                    try:
                        self._call(actor.abort(room))
                    except Exception:
                        # An uncertain registration can still read these slots.
                        # Keep them pinned until the transfer actor reports done.
                        logger.warning(
                            "Cross-engine prefill abort failed", exc_info=True
                        )
                        hold = True
                        self._direct_sends.add(request.request_id)
                        self._pending_aborts[request.request_id] = room
                return hold, {"xavier_error": str(error)}
            self._direct_sends.add(request.request_id)
            return True, dict(
                do_remote_prefill=True,
                sglang_xavier=request.kv_transfer_params["sglang_xavier"],
            )
        return False, None

    def get_finished(self, finished_req_ids):
        drained = set()
        for request_id, room in list(self._pending_aborts.items()):
            try:
                actor = self._call(self._get_transfer_ref())
                fragment_room = (
                    self._parallel.room(room, self._snapshot_shard)
                    if self._parallel.size > 1 and self._snapshot_shard is not None
                    else room
                )
                self._call(actor.abort(fragment_room))
            except Exception:
                logger.warning("Cross-engine abort retry failed", exc_info=True)
            else:
                drained.add(request_id)
                self._direct_sends.discard(request_id)
                self._pending_aborts.pop(request_id)
        try:
            sent, received = super().get_finished(finished_req_ids)
            for request_id in sent:
                self._pending_aborts.pop(request_id, None)
            return drained | sent, received
        except Exception:
            # Preserve pinned requests for a retry if the actor RPC is unavailable.
            logger.warning("Cross-engine completion polling failed", exc_info=True)
            return drained, set()

    def request_finished_all_groups(self, request, block_ids):
        return self.request_finished(request, list(block_ids[0]))

    def shutdown(self):
        if self._prefix_history is not None:
            self._prefix_history.shutdown()
        if self._loop is None:
            return

        async def stop():
            if self._gpu_load_jobs:
                await asyncio.gather(*self._gpu_load_jobs, return_exceptions=True)
            if self._pool is not None:
                await xo.destroy_actor(self._transfer_ref)
                await self._pool.stop()

        try:
            self._call(stop())
        finally:
            release_actor_loop(self._loop)
            self._loop = None
