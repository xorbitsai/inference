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
import logging
import os
import sys
from copy import copy, deepcopy
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from packaging import version
from vllm import AsyncEngineArgs
from vllm import __version__ as VLLM_VERSION
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.usage.usage_lib import UsageContext

from .....constants import XINFERENCE_CACHE_DIR
from ...qwen4 import QWEN4_MOE_ARCHITECTURE
from ...xavier.backends.config import uses_replica_handoff
from ...xavier.contract import fingerprint_files, fingerprint_metadata
from ..utils import get_vllm_config_hash
from .transport import (
    XAVIER_CONNECTOR,
    XAVIER_CONNECTOR_MODULE,
    XAVIER_TRANSPORT_XAVIER,
    XAVIER_V0_VERSION_CUTOFF,
    set_xavier_transport_backend,
    standalone_zero_budget,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = logging.getLogger(__name__)

# vLLM uses a positive limit to enable its async KV queue. Leave admission to
# its block allocator, which accounts for the matched prefix and reservations.
_ASYNC_KV_QUEUE_ENABLED = sys.maxsize
_QWEN4_HANDOFF_VERSION = "0.36.0"


def configure_tokenizer_pool(config: dict, xavier_config: dict) -> None:
    """Prebuild HF tokenizers before the model and transfer actors share a loop."""
    if (
        config.get("tensor_parallel_size", 1) > 1
        and xavier_config.get("cache_backend", {}).get("name") == "lmcache"
        and config.get("runner", "auto") in ("auto", "generate")
        and not config.get("skip_tokenizer_init")
        and hasattr(AsyncEngineArgs, "renderer_num_workers")
    ):
        # vLLM creates one copy per renderer worker plus one for the caller.
        # A pool miss deep-copies the tokenizer on the calling thread.
        config.setdefault("renderer_num_workers", 4)


def _checkpoint_hashes(model_config: "ModelConfig") -> tuple[str, str]:
    """Identify local assets and the effective model config across workers."""
    normalized = copy(model_config)
    digests: dict[Path, str] = {}
    assets = {}
    for field in ("model", "model_weights", "tokenizer", "hf_config_path"):
        location = getattr(model_config, field, None)
        if not location:
            continue
        root = Path(location).resolve()
        if root not in digests:
            files = (
                {"checkpoint": root}
                if root.is_file()
                else {
                    file.relative_to(root).as_posix(): file
                    for file in root.rglob("*")
                    if file.is_file()
                    and not any(
                        part.startswith(".") for part in file.relative_to(root).parts
                    )
                }
            )
            if not files:
                raise ValueError(
                    f"Xavier handoff requires local model assets for {field}"
                )
            digests[root] = fingerprint_files(
                files,
                cache_dir=Path(XINFERENCE_CACHE_DIR) / "xavier-fingerprints",
                workers=4,
            )
        assets[field] = digests[root]
        setattr(normalized, field, digests[root])
    checkpoint = fingerprint_metadata(assets)
    for field in ("hf_config", "hf_text_config"):
        config = getattr(normalized, field, None)
        if config is not None:
            config = deepcopy(config)
            config._name_or_path = checkpoint
            setattr(normalized, field, config)
    return checkpoint, get_vllm_config_hash(normalized)


class XavierEngine:
    _xavier_config: Optional[Dict] = None

    @staticmethod
    def _offload_connector_config(
        engine_args: AsyncEngineArgs,
        model_config: "ModelConfig",
        cache_config: Dict[str, Any],
        checkpoint_hashes: Optional[tuple[str, str]] = None,
    ) -> Dict[str, Any]:
        tier = {
            "type": "XavierOffloadTier",
            "module_path": "xinference.model.llm.vllm.xavier.offload_tier",
            "address": cache_config["address"],
            "uid": cache_config["uid"],
            "state_dtypes": [
                getattr(engine_args, name, "auto")
                for name in ("mamba_cache_dtype", "mamba_ssm_cache_dtype")
            ],
        }
        if checkpoint_hashes is None:
            tier["model_hash"] = get_vllm_config_hash(model_config)
        else:
            tier["checkpoint_identity"], tier["model_hash"] = checkpoint_hashes
            tier["prefix_hash_algorithm"] = getattr(
                engine_args, "prefix_caching_hash_algo", "sha256"
            )
        return dict(
            kv_connector="OffloadingConnector",
            kv_connector_module_path=None,
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": cache_config["capacity_bytes"],
                "secondary_tiers": [tier],
            },
        )

    @classmethod
    def _patch_replica_handoff_args(
        cls, engine_args: AsyncEngineArgs, xavier_config: Dict[str, Any]
    ) -> None:
        from vllm.config import KVTransferConfig

        if getattr(engine_args, "prefix_caching_hash_algo", "sha256") not in {
            "sha256",
            "sha256_cbor",
        }:
            raise ValueError(
                "Xavier handoff requires sha256 or sha256_cbor prefix keys"
            )
        if (
            getattr(engine_args, "enable_prefix_caching", None) is False
            or getattr(engine_args, "speculative_config", None) is not None
            or getattr(engine_args, "kv_offloading_size", None) is not None
            or getattr(engine_args, "kv_transfer_config", None) is not None
            or any(
                getattr(engine_args, name, 1) != 1
                for name in (
                    "data_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            )
        ):
            raise ValueError(
                "Xavier handoff requires prefix caching and DP=PCP=DCP=1, "
                "without speculation or separate KV offloading or transfer"
            )
        # Let EngineCore complete queued offloads before releasing the CPU tier.
        engine_args.shutdown_timeout = max(
            5, getattr(engine_args, "shutdown_timeout", 0)
        )
        model_config = engine_args.create_model_config()
        if getattr(engine_args, "scheduler_cls", None) is not None:
            raise ValueError("Replica KV handoff manages the vLLM scheduler")
        if getattr(engine_args, "distributed_executor_backend", None) not in (
            None,
            "uni",
            "mp",
        ):
            raise ValueError("Replica KV handoff requires the native vLLM executor")
        qwen4_runtime = version.parse(VLLM_VERSION).public == _QWEN4_HANDOFF_VERSION
        if qwen4_runtime and model_config.architecture != QWEN4_MOE_ARCHITECTURE:
            raise ValueError("Replica KV handoff on vLLM 0.36.0 requires Qwen4")
        scale_in = import_module(f"{__package__}.scale_in")
        if model_config.is_hybrid:
            if model_config.architecture not in scale_in.QWEN_HYBRID_ARCHITECTURES:
                raise ValueError(
                    "Hybrid replica KV handoff requires a supported Qwen model"
                )
            cls._configure_hybrid_prefix(engine_args, model_config)
        parallel = (
            engine_args.tensor_parallel_size * engine_args.pipeline_parallel_size > 1
        )
        executor = "ScaleInMultiprocExecutor" if parallel else "ScaleInUniProcExecutor"
        engine_args.distributed_executor_backend = getattr(scale_in, executor)
        engine_args.enable_prefix_caching = True
        connector = cls._offload_connector_config(
            engine_args,
            model_config,
            xavier_config["cpu_prefix_cache"],
            checkpoint_hashes=_checkpoint_hashes(model_config),
        )
        extra = connector["kv_connector_extra_config"]
        extra["xavier_scale_in_path"] = xavier_config["scale_in_path"]
        if qwen4_runtime:
            extra.update(
                spec_name="PaddedTieringSpec",
                spec_module_path=f"{__package__}.scale_in",
            )
        if xavier_config.get("native_scale_in"):
            extra["secondary_tiers"][0]["native_scale_in"] = True
        engine_args.kv_transfer_config = KVTransferConfig(
            **connector, kv_load_failure_policy="recompute"
        )

    @staticmethod
    def _configure_hybrid_prefix(
        engine_args: AsyncEngineArgs, model_config: "ModelConfig"
    ) -> None:
        if not model_config.is_hybrid:
            raise ValueError("vLLM Xavier xavier_cache_bytes requires a hybrid model")
        if model_config.is_multimodal_model and not getattr(
            getattr(model_config, "multimodal_config", None),
            "language_model_only",
            False,
        ):
            raise ValueError(
                "Xavier hybrid prefix sharing requires language_model_only=True"
            )
        if (
            getattr(engine_args, "disable_hybrid_kv_cache_manager", None)
            or getattr(engine_args, "enable_prefix_caching", None) is False
            or getattr(engine_args, "speculative_config", None) is not None
            or getattr(engine_args, "kv_offloading_size", None) is not None
            or getattr(engine_args, "kv_transfer_config", None) is not None
            or any(
                getattr(engine_args, name, 1) != 1
                for name in (
                    "data_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            )
        ):
            raise ValueError(
                "Xavier hybrid prefix sharing requires HMA and prefix caching, "
                "DP=PCP=DCP=1, without speculation or separate KV offloading or transfer"
            )
        if getattr(engine_args, "mamba_cache_mode", None) not in (
            None,
            "none",
            "align",
        ):
            raise ValueError(
                "Xavier hybrid prefix sharing requires mamba_cache_mode=align"
            )
        engine_args.enable_prefix_caching = True
        if version.parse(VLLM_VERSION) < version.parse("0.35.0"):
            engine_args.mamba_cache_mode = "align"

    @classmethod
    def _patch_hybrid_prefix_args(
        cls,
        engine_args: AsyncEngineArgs,
        model_config: "ModelConfig",
        xavier_config: Dict[str, Any],
        gpu_prefix: bool = False,
    ) -> None:
        from vllm.config import KVTransferConfig

        cls._configure_hybrid_prefix(engine_args, model_config)
        cache_config = xavier_config.get("cpu_prefix_cache")
        connectors: list[dict[str, Any]] = []
        if gpu_prefix:
            if getattr(engine_args, "async_scheduling", None):
                raise ValueError(
                    "Xavier GPU hybrid prefixes require async_scheduling=False"
                )
            engine_args.async_scheduling = False
            # The world size includes the coordinator at rank zero.
            if (
                xavier_config.get("world_size", 0) > 2
                and cache_config is None
                and hasattr(engine_args, "max_num_inflight_kv_loads")
                and engine_args.max_num_inflight_kv_loads is None
            ):
                engine_args.max_num_inflight_kv_loads = _ASYNC_KV_QUEUE_ENABLED
            # Only the legacy group API uses the executor alignment hook.
            if (
                version.parse(VLLM_VERSION) < version.parse("0.35.0")
                and getattr(engine_args, "prefix_match_unit", None) is None
                and getattr(engine_args, "nnodes", 1) == 1
            ):
                backend = getattr(engine_args, "distributed_executor_backend", None)
                parallel = (
                    getattr(engine_args, "tensor_parallel_size", 1)
                    * getattr(engine_args, "pipeline_parallel_size", 1)
                    > 1
                )
                executor = {
                    None: (
                        "XavierHybridMultiprocExecutor"
                        if parallel
                        else "XavierHybridUniProcExecutor"
                    ),
                    "uni": "XavierHybridUniProcExecutor",
                    "mp": "XavierHybridMultiprocExecutor",
                }.get(backend)
                if executor is not None:
                    if parallel:
                        from importlib import import_module

                        # vLLM checks supports_pp before resolving a dotted
                        # executor path. Pass the class so it sees the native
                        # MultiprocExecutor capability inherited by our hook.
                        engine_args.distributed_executor_backend = getattr(
                            import_module(f"{__package__}.prefix_executor"), executor
                        )
                    else:
                        engine_args.distributed_executor_backend = (
                            f"{__package__}.prefix_executor.{executor}"
                        )
            connectors.append(
                dict(
                    kv_connector="XavierHybridGPUConnector",
                    kv_connector_module_path="xinference.model.llm.vllm.xavier.hybrid_gpu",
                    kv_role="kv_both",
                    kv_connector_extra_config={"xavier_config": xavier_config},
                )
            )
        if cache_config is not None:
            connectors.append(
                XavierEngine._offload_connector_config(
                    engine_args, model_config, cache_config
                )
            )
        config = (
            connectors[0]
            if len(connectors) == 1
            else dict(
                kv_connector="XavierHybridTieredConnector",
                kv_connector_module_path="xinference.model.llm.vllm.xavier.hybrid_gpu",
                kv_role="kv_both",
                kv_connector_extra_config={"connectors": connectors},
            )
        )
        engine_args.kv_transfer_config = KVTransferConfig(
            **config, kv_load_failure_policy="recompute"
        )

    @classmethod
    def _patch_v1_engine_args(
        cls, engine_args: AsyncEngineArgs, xavier_config: Optional[Dict]
    ) -> None:
        from vllm.config import KVTransferConfig

        if getattr(engine_args, "enable_lora", False):
            raise ValueError("Xavier V1 currently supports models without LoRA")

        if xavier_config is None:
            xavier_config = {}
        if uses_replica_handoff(xavier_config):
            cls._patch_replica_handoff_args(engine_args, xavier_config)
            return
        xavier_config = dict(xavier_config)
        set_xavier_transport_backend(xavier_config, XAVIER_TRANSPORT_XAVIER)

        role = xavier_config.get("role")
        pipeline_parallel = getattr(engine_args, "pipeline_parallel_size", 1) > 1
        tensor_parallel = getattr(engine_args, "tensor_parallel_size", 1) != 1
        use_lmcache = xavier_config.get("cache_backend", {}).get("name") == "lmcache"
        new_parallel_path = pipeline_parallel or (
            tensor_parallel
            and (
                role in {"prefill", "decode"}
                or xavier_config.get("gpu_cache_bytes") is not None
                or xavier_config.get("cpu_prefix_cache")
            )
        )
        if (pipeline_parallel or tensor_parallel) and (
            (
                new_parallel_path
                and version.parse(VLLM_VERSION) < version.parse("0.34.0")
            )
            or (
                xavier_config.get("shared_prefix")
                and not xavier_config.get("parallel_contract")
            )
            or (
                xavier_config.get("heterogeneous")
                and not xavier_config.get("parallel_contract")
            )
            or any(
                getattr(engine_args, name, 1) != 1
                for name in (
                    "data_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            )
        ):
            raise ValueError(
                "Xavier TP/PP handoff requires vLLM >= 0.34.0 and DP=PCP=DCP=1; "
                "canonical cross-engine adapters require a sharded contract"
            )
        if role == "prefill":
            kv_role = "kv_producer"
            kv_rank = 0
        elif role == "decode":
            kv_role = "kv_consumer"
            kv_rank = 1
        else:
            kv_role = "kv_both"
            kv_rank = xavier_config.get("rank", 0)

        extra_config = dict(xavier_config.get("kv_connector_extra_config") or {})
        # Actor addresses, IDs and ranks affect transport, not compiled model
        # operations. Keep them in the connector config: additional_config is
        # included in vLLM's graph hash and would recompile on every launch.
        extra_config["xavier_config"] = xavier_config

        model_config = engine_args.create_model_config()
        recurrent = model_config.is_hybrid
        if (
            not recurrent
            and standalone_zero_budget(xavier_config)
            and version.parse(VLLM_VERSION) < version.parse("0.34.0")
        ):
            raise ValueError(
                "Xavier on an ordinary single replica requires vLLM >= 0.34.0"
            )
        if (
            recurrent
            and (tensor_parallel or pipeline_parallel)
            and not (
                xavier_config.get("cpu_prefix_cache")
                or xavier_config.get("gpu_cache_bytes") == 0
                or (
                    role in {"prefill", "decode"}
                    and xavier_config.get("gpu_cache_bytes") is not None
                )
            )
        ):
            raise ValueError(
                "Xavier recurrent TP/PP requires a prefix-cache or GPU P/D configuration"
            )
        gpu_prefix = (
            recurrent
            and role not in {"prefill", "decode"}
            and xavier_config.get("gpu_cache_bytes") == 0
        )
        if gpu_prefix and version.parse(VLLM_VERSION) < version.parse("0.32.0"):
            raise ValueError("Xavier GPU hybrid prefix sharing requires vLLM >= 0.32.0")
        if gpu_prefix or xavier_config.get("cpu_prefix_cache"):
            cls._patch_hybrid_prefix_args(
                engine_args, model_config, xavier_config, gpu_prefix
            )
            return
        world_size = xavier_config.get("world_size", 0)
        if (
            (tensor_parallel or pipeline_parallel)
            and (
                (use_lmcache and world_size >= 2)
                or (tensor_parallel and world_size > 2)
            )
            and hasattr(engine_args, "max_num_inflight_kv_loads")
            and engine_args.max_num_inflight_kv_loads is None
        ):
            # LMCache stages one read per store. Avoid reserving vLLM blocks
            # for a burst of requests queued behind the same storage reader.
            engine_args.max_num_inflight_kv_loads = (
                1 if use_lmcache else _ASYNC_KV_QUEUE_ENABLED
            )
        if (
            hasattr(engine_args, "max_num_inflight_kv_loads")
            and not tensor_parallel
            and not pipeline_parallel
            and role not in {"prefill", "decode"}
            and xavier_config.get("gpu_cache_bytes") is None
            and not xavier_config.get("shared_prefix")
            and not xavier_config.get("heterogeneous")
        ):
            native_snapshots = (
                sys.platform == "linux" and world_size > 2 and not use_lmcache
            )
            # Discovery can queue many probes, but bound actual receives
            # before vLLM allocates destination blocks.
            if engine_args.max_num_inflight_kv_loads is None:
                engine_args.max_num_inflight_kv_loads = (
                    1
                    if native_snapshots
                    and version.parse(VLLM_VERSION) >= version.parse("0.35.0")
                    else _ASYNC_KV_QUEUE_ENABLED
                )
            if native_snapshots and engine_args.max_num_inflight_kv_loads == 1:
                # Resolve once before spawning workers so all ranks of the
                # engine inherit the same threshold via the connector config.
                key = "XINFERENCE_XAVIER_ASYNC_SNAPSHOT_THRESHOLD_MIB"
                value = os.environ.get(key)
                if value is not None:
                    if not value.strip().isdecimal():
                        raise ValueError(f"{key} must be a non-negative integer in MiB")
                    xavier_config["async_snapshot_threshold_bytes"] = int(value) << 20
        if xavier_config.get("enforce_eager", recurrent) and not getattr(
            engine_args, "enforce_eager", False
        ):
            # Attention snapshots are exported after forward and support CUDA
            # graphs. Keep the existing eager default for recurrent handoff.
            engine_args.enforce_eager = True
            logger.info(
                "Set enforce_eager=True for Xavier V1 on vLLM %s.",
                VLLM_VERSION,
            )

        # vLLM's is_hybrid means attention plus recurrent state, not a mixture
        # of sliding-window and full attention. Only recurrent models need this
        # override: 0.21 disables HMA for every KV connector by default; 0.22+
        # checks SupportsHMA itself. Preserve an explicit user setting.
        if (
            recurrent
            and version.parse(VLLM_VERSION) < version.parse("0.22.0")
            and getattr(engine_args, "disable_hybrid_kv_cache_manager", None) is None
        ):
            engine_args.disable_hybrid_kv_cache_manager = False
        if getattr(engine_args, "enable_prefix_caching", None) is None:
            engine_args.enable_prefix_caching = not recurrent
        if recurrent:
            if getattr(engine_args, "async_scheduling", None) is None:
                engine_args.async_scheduling = False
            if engine_args.enable_prefix_caching or engine_args.async_scheduling:
                raise ValueError(
                    "Xavier recurrent handoff requires enable_prefix_caching=False "
                    "and async_scheduling=False"
                )

        transfer_kwargs: Dict[str, Any] = dict(
            kv_connector=(
                "PrefixConnector"
                if xavier_config.get("shared_prefix")
                else (
                    "CrossEngineConnector"
                    if xavier_config.get("heterogeneous")
                    else XAVIER_CONNECTOR
                )
            ),
            kv_connector_module_path=(
                "xinference.model.llm.vllm.xavier.prefix"
                if xavier_config.get("shared_prefix")
                else (
                    "xinference.model.llm.vllm.xavier.cross_engine"
                    if xavier_config.get("heterogeneous")
                    else XAVIER_CONNECTOR_MODULE
                )
            ),
            engine_id=xavier_config.get("engine_id"),
            kv_role=kv_role,
            kv_connector_extra_config=extra_config,
            kv_load_failure_policy=xavier_config.get(
                "kv_load_failure_policy",
                "fail" if xavier_config.get("heterogeneous") else "recompute",
            ),
        )
        # vLLM 0.32 removed kv_rank and kv_parallel_size. Preserve them only
        # when the installed configuration still declares these legacy fields.
        fields = getattr(KVTransferConfig, "__dataclass_fields__", None) or {}
        legacy = {
            "kv_rank": xavier_config.get("kv_rank", kv_rank),
            "kv_parallel_size": xavier_config.get("kv_parallel_size", 2),
        }
        transfer_kwargs.update({k: v for k, v in legacy.items() if k in fields})
        engine_args.kv_transfer_config = KVTransferConfig(**transfer_kwargs)

    @classmethod
    def from_engine_args(
        cls,
        engine_args: AsyncEngineArgs,
        engine_config=None,
        start_engine_loop: bool = True,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: Optional[Any] = None,
        xavier_config: Optional[Dict] = None,
    ) -> "AsyncLLMEngine":
        if (
            xavier_config
            and xavier_config.get("shared_prefix")
            and version.parse(VLLM_VERSION) < version.parse("0.21.0")
        ):
            raise RuntimeError("Cross-engine prefix caching requires vLLM >= 0.21.0")
        if (
            xavier_config
            and xavier_config.get("gpu_cache_bytes") is not None
            and version.parse(VLLM_VERSION) < version.parse("0.21.0")
        ):
            raise RuntimeError("Xavier GPU transfer requires vLLM >= 0.21.0")
        if uses_replica_handoff(xavier_config):
            # Qwen4 uses the new per-layer KV API in its pinned release.
            installed = version.parse(VLLM_VERSION)
            if installed.public != _QWEN4_HANDOFF_VERSION and (
                installed < version.parse("0.34.0") or installed.release[:2] != (0, 34)
            ):
                raise ValueError(
                    "Xavier handoff requires vLLM >= 0.34.0, < 0.35 or vLLM 0.36.0 for Qwen4"
                )
        if (
            xavier_config
            and xavier_config.get("cache_backend", {}).get("name") == "lmcache"
            and version.parse(VLLM_VERSION) < version.parse("0.21.0")
        ):
            raise RuntimeError("The Xavier LMCache backend requires vLLM V1 >= 0.21.0")
        if (
            xavier_config
            and xavier_config.get("cpu_prefix_cache")
            and version.parse(VLLM_VERSION) < version.parse("0.32.0")
        ):
            raise ValueError("Xavier hybrid prefix sharing requires vLLM >= 0.32.0")
        if version.parse(VLLM_VERSION) < XAVIER_V0_VERSION_CUTOFF:
            from .legacy_engine import XavierEngine as LegacyXavierEngine

            return LegacyXavierEngine.from_engine_args(
                engine_args,
                engine_config=engine_config,
                start_engine_loop=start_engine_loop,
                usage_context=usage_context,
                stat_loggers=stat_loggers,
                xavier_config=xavier_config,
            )
        if version.parse(VLLM_VERSION) < version.parse("0.21.0"):
            raise RuntimeError("Xavier V1 requires vLLM >= 0.21.0")
        cls._xavier_config = xavier_config
        cls._patch_v1_engine_args(engine_args, xavier_config)
        # Apply the explicit opt-out after Xavier's defaults. The scheduler
        # accepts None for ordinary admission and requires positive limits.
        if getattr(engine_args, "max_num_inflight_kv_loads", None) == 0:
            engine_args.max_num_inflight_kv_loads = None
        # EngineCore calls back into the actor runtime. Forking the loaded model
        # process can inherit actor clients whose event-loop threads are gone.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        logger.debug("Start Xavier V1 adapter for vLLM with config: %s", xavier_config)
        return AsyncLLMEngine.from_engine_args(
            engine_args,
            start_engine_loop,
            usage_context,
            stat_loggers,  # type: ignore[arg-type]
        )
