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
"""Per-replica placement configuration for first-time model launch.

``replica_config`` lets a caller pin each replica to a specific worker
(full ``ip:port``) and GPU on launch, instead of relying on the supervisor's
automatic load-balanced scheduling.

This module only owns the *structural* data model and pure validation
(lengths, uniqueness, ``n_gpu``/``gpu_idx`` consistency, ``replica_uid``
naming). Stateful checks (worker registered in the cluster, GPU index legal,
cross-replica GPU conflicts) live in the supervisor, which has access to the
cluster topology.
"""

from typing import Any, Dict, List, Literal, Optional, Union

from .._compat import BaseModel, Field, validator
from .utils import parse_replica_model_uid


class _PlacementConfigBase(BaseModel):
    class Config:
        extra = "forbid"


class DeviceConfig(_PlacementConfigBase):
    """Placement of one replica on a single worker.

    Each replica is restricted to exactly one device for now (no cross-worker
    sharding within a single replica); ``devices`` length is validated to be 1.
    """

    worker_ip: str  # full worker address "ip:port"
    n_gpu: Union[int, str] = "auto"  # int count, or "auto" for worker auto-allocation
    gpu_idx: Optional[List[int]] = None  # explicit GPU indexes; None/empty = auto

    @validator("worker_ip", pre=True)
    def _validate_worker_ip(cls, value):
        if not isinstance(value, str):
            raise TypeError("worker_ip must be a string")
        return value

    @validator("n_gpu", pre=True)
    def _validate_n_gpu(cls, value):
        if value != "auto" and (isinstance(value, bool) or not isinstance(value, int)):
            raise TypeError("n_gpu must be an integer or 'auto'")
        if value != "auto" and value < 0:
            raise ValueError("n_gpu must be a non-negative integer or 'auto'")
        return value

    @validator("gpu_idx", pre=True)
    def _validate_gpu_idx(cls, value):
        if value is None:
            return value
        if not isinstance(value, list):
            raise TypeError("gpu_idx must be a list of integers")
        if any(
            isinstance(index, bool) or not isinstance(index, int) for index in value
        ):
            raise TypeError("gpu_idx must contain only integers")
        if len(set(value)) != len(value):
            raise ValueError("gpu_idx must not contain duplicate indexes")
        return value


class ReplicaConfig(_PlacementConfigBase):
    """Placement spec for a single replica."""

    replica_uid: Optional[str] = None
    role: Literal["hybrid", "prefill", "decode"] = "hybrid"
    devices: List[DeviceConfig] = Field(default_factory=list)
    model_engine: Optional[str] = None
    engine_config: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "ReplicaConfig":
        return cls(**data)


def _is_reserved_replica_uid(uid: str) -> bool:
    """True if ``uid`` collides with an internal replica/rank identifier."""
    _, rep = parse_replica_model_uid(uid)
    return rep != -1 or uid.endswith("-rank0")


def normalize_replica_configs(
    model_uid: str,
    replica: int,
    configs: List[ReplicaConfig],
) -> List[ReplicaConfig]:
    """Validate structure and resolve each replica's stable user-facing UID.

    Returns a list aligned by replica index (length ``replica``), assigning
    ``{model_uid}-{index}`` when ``replica_uid`` is omitted. Raises ``ValueError``
    on any structural violation. Stateful validation (worker existence, GPU
    legality, cross-replica GPU conflicts) is intentionally not done here — it
    belongs to the supervisor which holds cluster topology.
    """
    if len(configs) != replica:
        raise ValueError(
            f"replica_config length ({len(configs)}) must equal replica ({replica})."
        )

    seen_uids: set = set()
    resolved: List[ReplicaConfig] = []
    for idx, cfg in enumerate(configs):
        if len(cfg.devices) != 1:
            raise ValueError(
                "Each replica_config entry must have exactly one device "
                f"(replica {idx} has {len(cfg.devices)}). "
                "Cross-worker sharding per replica is not supported yet."
            )
        device = cfg.devices[0]

        _validate_device_consistency(idx, device)

        replica_uid = cfg.replica_uid
        if replica_uid is not None:
            replica_uid = replica_uid.strip()
            if not replica_uid:
                raise ValueError(
                    f"replica_config[{idx}].replica_uid must not be empty or "
                    "whitespace-only."
                )
        else:
            replica_uid = f"{model_uid}-{idx}"

        if _is_reserved_replica_uid(replica_uid):
            raise ValueError(
                f"replica_uid '{replica_uid}' collides with a reserved internal "
                "replica/rank identifier; please choose another name."
            )
        if replica_uid in seen_uids:
            raise ValueError(
                f"Duplicate replica_uid '{replica_uid}' in replica_config."
            )
        seen_uids.add(replica_uid)
        resolved.append(cfg.copy(update={"replica_uid": replica_uid}))
    return resolved


def _validate_device_consistency(idx: int, device: DeviceConfig) -> None:
    """Check n_gpu / gpu_idx consistency for one device."""
    if not isinstance(device.n_gpu, int) and device.n_gpu != "auto":
        raise ValueError(
            f"replica_config[{idx}].devices[0].n_gpu must be an int or 'auto', "
            f"got {device.n_gpu!r}."
        )
    gpu_idx = device.gpu_idx or []
    if gpu_idx:
        if len(set(gpu_idx)) != len(gpu_idx):
            raise ValueError(
                f"replica_config[{idx}].devices[0].gpu_idx must not contain "
                "duplicate indexes."
            )
        if device.n_gpu != "auto" and device.n_gpu != len(gpu_idx):
            raise ValueError(
                f"replica_config[{idx}].devices[0].n_gpu ({device.n_gpu}) must equal "
                f"len(gpu_idx) ({len(gpu_idx)}), or be 'auto'."
            )
        if any(not isinstance(g, int) or g < 0 for g in gpu_idx):
            raise ValueError(
                f"replica_config[{idx}].devices[0].gpu_idx must be non-negative integers."
            )


def validate_pd_replica_configs(
    configs: Optional[List[ReplicaConfig]],
    model_engine: Optional[str],
    model_type: Optional[str],
    *,
    allow_shared_cache: bool = False,
) -> bool:
    """Validate a complete P/D topology before allocating any runtime resources."""
    engines = {
        (cfg.model_engine or model_engine or "").lower() for cfg in configs or []
    }
    reserved = {
        "model_python_executable",
        "model_uid",
        "model_name",
        "model_size_in_billions",
        "model_format",
        "quantization",
        "model_engine",
        "model_type",
        "model_path",
        "n_gpu",
        "n_worker",
        "shard",
        "driver_info",
        "gpu_idx",
        "worker_ip",
        "replica",
        "replica_uid",
        "replica_config",
        "role",
        "request_limits",
        "peft_model_config",
        "download_hub",
        "enable_virtual_env",
        "virtual_env_packages",
        "virtual_env_find_links",
        "envs",
        "xavier_config",
        "enable_xavier",
        "transfer_backend_type",
        "xavier_cache_bytes",
        "xavier_gpu_cache_bytes",
        "xavier_cache_backend",
        "xavier_cache_backend_config",
    }
    roles = {cfg.role for cfg in configs or []}
    if len(engines) > 1 and (
        "mlx" in engines
        or allow_shared_cache
        and not roles.intersection({"prefill", "decode"})
    ):
        # CUDA and Metal replicas need their own local checkpoint paths/formats.
        reserved -= {"model_path", "model_format"}
    for cfg in configs or []:
        invalid = {
            key for key in cfg.engine_config if key in reserved or key.startswith("_")
        }
        if invalid:
            raise ValueError(
                f"Reserved replica engine_config keys: {', '.join(sorted(invalid))}"
            )
    if not roles.intersection({"prefill", "decode"}):
        if any(cfg.model_engine or cfg.engine_config for cfg in configs or []):
            if not (
                allow_shared_cache
                and len(engines) > 1
                and engines <= {"vllm", "sglang", "mlx", "trt-llm"}
                and (model_type or "LLM").lower() == "llm"
            ):
                raise ValueError(
                    "Per-replica engine settings require explicit PD roles "
                    "or cross-engine Xavier sharing"
                )
        return False
    if (
        not engines <= {"vllm", "sglang", "mlx", "trt-llm"}
        or (model_type or "LLM").lower() != "llm"
    ):
        raise ValueError(
            "PD separation requires model_type=LLM and model_engine=vLLM, SGLang, MLX or TRT-LLM"
        )
    if roles != {"prefill", "decode"}:
        raise ValueError(
            "PD separation requires both prefill and decode replicas, without hybrid replicas"
        )
    if "mlx" in engines and len(engines) > 1:
        role_engines = {
            role: {
                (cfg.model_engine or model_engine or "").lower()
                for cfg in configs or []
                if cfg.role == role
            }
            for role in ("prefill", "decode")
        }
        if not any(
            role_engines[role] == {"mlx"}
            and role_engines[other] <= {"vllm", "sglang", "trt-llm"}
            for role, other in (("prefill", "decode"), ("decode", "prefill"))
        ):
            raise ValueError(
                "Cross-engine MLX PD requires MLX on one role and NVIDIA on the other"
            )
    return True


def resolve_pd_block_size(configs: List[ReplicaConfig], kwargs: Dict[str, Any]) -> None:
    """Give every vLLM P/D replica the same KV ``block_size``.

    Prefill and decode exchange KV blocks page by page, so their page layouts
    must match. Each replica merges its ``engine_config`` over the shared launch
    options independently, so a size set on one role alone would otherwise
    leave the other role on the engine default. Resolve it once here: share a
    single explicit size with every replica and reject conflicting sizes.
    """
    default_size = kwargs.get("block_size")
    sizes = []
    for cfg in configs:
        size = cfg.engine_config.get("block_size")
        if size is None:
            size = default_size
        if size is not None and size not in sizes:
            sizes.append(size)
    if len(sizes) > 1:
        raise ValueError(
            "Prefill and decode replicas must use the same block_size, got "
            + ", ".join(str(size) for size in sizes)
        )
    if sizes:
        kwargs["block_size"] = sizes[0]
    else:
        kwargs.pop("block_size", None)
