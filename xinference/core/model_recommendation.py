"""Read-only launch recommendations; no capacity or launch guarantee."""

import math
import re
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Union

from .._compat import BaseModel, Field, validator

_MEMORY_BUDGET_FRACTION = 0.8

MEMORY_WORKLOAD_LIMITS = {
    "context_length": 2**31 - 1,
    "concurrency": 65535,
    "vision_tokens": 2**31 - 1,
    "vision_tokens_per_image": 2**31 - 1,
    "prefix_cache_bytes": 2**63 - 1,
}
MEMORY_WORKLOAD_FIELDS = set(MEMORY_WORKLOAD_LIMITS)


class RecommendationModelNotFound(LookupError):
    """All workers confirmed the model is absent."""


class RecommendationConstraints(BaseModel):
    model_size_in_billions: Optional[Union[int, str]] = None
    worker_ip: Optional[str] = None
    enable_virtual_env: Optional[bool] = None
    n_gpu: Optional[Union[int, Literal["auto"]]] = "auto"
    gpu_idx: Optional[Union[int, List[int]]] = None
    context_length: Optional[int] = None
    concurrency: int = 1
    vision_tokens: int = 0
    vision_tokens_per_image: int = 0
    prefix_cache_bytes: int = 0

    class Config:
        extra = "forbid"
        smart_union = True

    @validator("model_size_in_billions", pre=True)
    def validate_size(cls, value):
        if (
            type(value) not in (int, str)
            or not re.fullmatch(r"\d+(?:[._]\d+)?", str(value))
            or size_value(value) <= 0
        ):
            raise ValueError(
                "model_size_in_billions must be a positive integer or decimal string"
            )
        return value

    @validator("worker_ip", pre=True)
    def validate_worker(cls, value):
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError("worker_ip must be a non-empty host or actor address")
        return value

    @validator("enable_virtual_env", pre=True)
    def validate_venv(cls, value):
        if type(value) is not bool:
            raise ValueError("enable_virtual_env must be a boolean")
        return value

    @validator("n_gpu", pre=True)
    def validate_gpu_count(cls, value):
        if (
            value is not None
            and value != "auto"
            and not (type(value) is int and value > 0)
        ):
            raise ValueError("n_gpu must be a positive integer, 'auto', or null (CPU)")
        return value

    @validator("gpu_idx", pre=True)
    def validate_gpu_indices(cls, value):
        if value is None:
            return value
        indices = [value] if type(value) is int else value
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or i < 0 for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError(
                "gpu_idx must be a non-negative integer or non-empty unique list"
            )
        return value

    @validator(*MEMORY_WORKLOAD_LIMITS, pre=True)
    def validate_memory_workload(cls, value, field):
        minimum = 1 if field.name in ("context_length", "concurrency") else 0
        maximum = MEMORY_WORKLOAD_LIMITS[field.name]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(
                f"{field.name} must be an integer between {minimum} and {maximum}"
            )
        return value

    def memory_options(self) -> dict:
        return self.dict(include=MEMORY_WORKLOAD_FIELDS, exclude_none=True)


class ModelRecommendationRequest(BaseModel):
    model_name: str
    model_type: Literal["LLM", "embedding", "rerank", "audio"] = "LLM"
    constraints: RecommendationConstraints = Field(
        default_factory=RecommendationConstraints
    )

    class Config:
        extra = "forbid"

    @validator("constraints")
    def validate_model_constraints(cls, value, values):
        if (
            values.get("model_type", "LLM") != "LLM"
            and value.model_size_in_billions is not None
        ):
            raise ValueError(
                "model_size_in_billions is only supported for LLM recommendations"
            )
        if (
            values.get("model_type", "LLM") != "LLM"
            and value.__fields_set__ & MEMORY_WORKLOAD_FIELDS
        ):
            raise ValueError(
                "Memory workload constraints are only supported for LLM recommendations"
            )
        return value

    @validator("model_name", pre=True)
    def validate_name(cls, value):
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError("model_name must be a non-empty string")
        return value


def size_value(size: Union[int, str]) -> Decimal:
    return Decimal(str(size).replace("_", "."))


def message(code: str, text: str) -> Dict[str, str]:
    return {"code": code, "message": text}


def recommendation_context_length(
    requested: Optional[int], model_max: Optional[int], vision_tokens: int
) -> Optional[int]:
    """Default to the model's total context, including encoded image tokens."""
    if requested is not None:
        return requested
    if type(model_max) is int and model_max > vision_tokens:
        return model_max - vision_tokens
    return None


def spec_key(param: Dict[str, Any], quantization: str) -> tuple:
    return (
        param["model_format"],
        size_value(param["model_size_in_billions"]),
        quantization.lower(),
    )


def recommendation_memory_snapshot() -> dict:
    """Read memory counters without loading models or reserving resources."""
    import psutil

    from ..device_utils import get_gpu_info

    snapshot: Dict[str, Any] = {}
    try:
        snapshot["host_available_mib"] = psutil.virtual_memory().available / 1024**2
    except Exception:
        pass
    try:
        devices = get_gpu_info()
        available, totals = {}, {}
        for key, value in devices.items():
            key = f"gpu-{value['device_index']}" if "device_index" in value else key
            # Legacy `free` can be a sentinel or have backend-specific units.
            if "free_memory_mib" in value:
                available[key] = value["free_memory_mib"]
            if "total_memory_mib" in value:
                totals[key] = value["total_memory_mib"]
        snapshot["gpu_available_mib"] = available
        if totals:
            snapshot["gpu_total_mib"] = totals
    except Exception:
        pass
    return snapshot


def _valid_memory_reading(value: Any) -> bool:
    return isinstance(value, (float, int)) and math.isfinite(value) and value >= 0


def recommendation_memory_budget(
    worker: dict, constraints: RecommendationConstraints, device: str
) -> Optional[float]:
    """Conservative single-device budget; never sum independent GPU memory."""
    memory = worker.get("memory", {})
    indices = constraints.gpu_idx
    indices = [indices] if isinstance(indices, int) else indices
    count = len(indices) if indices is not None else constraints.n_gpu
    if isinstance(count, int) and count > 1:
        return None
    if device in ("cpu", "mps"):
        values = [memory.get("host_available_mib")]
    else:
        # Auto allocation does not pick the GPU with most free memory. Require
        # a fit on every eligible GPU instead of silently changing placement.
        values = [
            memory.get("gpu_available_mib", {}).get(f"gpu-{index}")
            for index in (indices if indices is not None else worker["gpu_indices"])
        ]
    if not values or not all(_valid_memory_reading(value) for value in values):
        return None
    return min(values) * _MEMORY_BUDGET_FRACTION


def recommendation_reservation_fits(
    worker: dict,
    constraints: RecommendationConstraints,
    device: str,
    engine: str,
    budget: Optional[float],
) -> bool:
    """Check the single-GPU default reservation separately from model footprint.

    Xinference sets vLLM utilization to 0.90 of total GPU memory. SGLang
    derives its cache budget from memory available at initialization.
    Never interpret unknown total-memory counters as a measured reservation.
    """
    if engine.lower() != "vllm" or device != "cuda" or budget is None:
        return True
    indices = constraints.gpu_idx
    indices = [indices] if isinstance(indices, int) else indices
    indices = worker["gpu_indices"] if indices is None else indices
    memory = worker.get("memory", {})
    for index in indices:
        total = memory.get("gpu_total_mib", {}).get(f"gpu-{index}")
        free = memory.get("gpu_available_mib", {}).get(f"gpu-{index}")
        if (
            not isinstance(total, (float, int))
            or not math.isfinite(total)
            or total <= 0
        ):
            continue
        if not isinstance(free, (float, int)) or not math.isfinite(free) or free < 0:
            continue
        reserved = total * 0.90
        if reserved > free:
            return False
    return True


def _strata_placement_fits(
    placement: Optional[dict],
    device: str,
    available: List[int],
    indices: Optional[List[int]],
    constraints: RecommendationConstraints,
) -> bool:
    if placement is None or placement["device"] != device:
        return False
    if constraints.vision_tokens or constraints.concurrency > 1:
        # The profile owns the image reader and batch slots. Discovery does not
        # start Strata to check the effective settings for either workload.
        return False
    if placement.get("prepare") or placement.get("single_gpu"):
        return (
            len(indices) == 1
            if indices is not None
            else constraints.n_gpu in ("auto", 1)
        )
    pinned, mask = placement.get("gpu_indices", set()), placement.get("gpu_mask")
    if not pinned and mask is None:
        return True
    if indices is None:
        count = 1 if constraints.n_gpu == "auto" else constraints.n_gpu
        if count != len(available) or (mask is not None and len(available) > 1):
            return False
        indices = available
    allocation = [str(index) for index in indices]
    return pinned.issubset(allocation) and (
        mask is None or mask == ",".join(allocation)
    )


def _strata_memory_fit(
    memory: dict,
    gpu_budget: Optional[float],
    host_available: Optional[float],
    prefix_cache_bytes: int,
) -> tuple[bool, Optional[Dict[str, str]]]:
    """Check each pool separately. Missing counters cannot establish a fit."""
    prefix = math.ceil(prefix_cache_bytes / 1024**2)
    if gpu_budget is not None and memory["min_gpu_mib"] + prefix > gpu_budget:
        return False, None
    resident = memory["resident_mib"] + prefix
    spill = max(0, resident - math.floor(gpu_budget)) if gpu_budget is not None else 0
    host = memory["host_mib"] + spill
    if host_available is None or not _valid_memory_reading(host_available):
        return True, None
    # Keep the larger of the usual 20% margin and Strata's system reserve.
    host_budget = min(
        host_available * _MEMORY_BUDGET_FRACTION, host_available - memory["reserve_mib"]
    )
    if host > host_budget:
        return False, None
    if gpu_budget is None:
        return True, None
    return True, message(
        "strata_memory_fit",
        f"At {memory['context']} tokens with {memory['kv']} KV, Strata estimates "
        f"{resident} MiB before offload against a {gpu_budget:.0f} MiB GPU budget. "
        f"Host RAM needs at least {host + memory['reserve_mib']} MiB including "
        f"{spill} MiB of overflow and a {memory['reserve_mib']} MiB system reserve "
        f"({host_available:.0f} MiB available).",
    )


def select_recommendation(
    request: ModelRecommendationRequest, workers: List[dict], warnings: List[dict]
) -> dict:
    if request.model_type != "LLM":
        return select_non_llm_recommendation(request, workers, warnings)
    from ..model.llm.context_length import CONTEXT_LENGTH_KEYS

    constraints = request.constraints
    candidates = []
    warnings = list(warnings)
    for worker in workers:
        indices = constraints.gpu_idx
        indices = [indices] if isinstance(indices, int) else indices
        devices = worker["gpu_indices"]
        host_gpu_count = worker["gpu_count"]
        if isinstance(constraints.n_gpu, int) and constraints.n_gpu > host_gpu_count:
            continue
        if indices is not None:
            if not set(indices) <= set(devices):
                continue
        elif isinstance(constraints.n_gpu, int) and constraints.n_gpu > len(devices):
            continue
        elif constraints.n_gpu == "auto" and host_gpu_count > 0 and not devices:
            # Launch would try to allocate one GPU and fail; do not silently
            # change an automatic GPU request to an explicit CPU launch.
            continue
        cpu = indices is None and (
            constraints.n_gpu is None or (not devices and worker["device"] != "mps")
        )
        device = "cpu" if cpu else worker["device"]
        budget = recommendation_memory_budget(worker, constraints, device)
        order = (
            ["mlx", "llama.cpp", "transformers"]
            if device == "mps"
            else (
                ["vllm", "sglang", "transformers", "llama.cpp"]
                if device == "cuda" and worker["platform"] == "Linux"
                else (
                    ["llama.cpp", "transformers"]
                    if device == "cpu"
                    else ["transformers", "llama.cpp"]
                )
            )
        )
        ready = {
            (engine, spec_key(p, q))
            for engine, params in worker["installed_engines"].items()
            if isinstance(params, list)
            for p in params
            for q in p["quantizations"]
        }
        for engine, params in worker["engines"].items():
            if not isinstance(params, list):
                continue
            if (
                constraints.context_length is not None
                and engine.lower() not in CONTEXT_LENGTH_KEYS
            ):
                continue
            is_strata = engine.lower() == "strata"
            if device == "cpu" and engine.lower() not in (
                "transformers",
                "llama.cpp",
                "strata",
            ):
                continue
            if engine.lower() == "mlx" and device != "mps":
                continue
            if not recommendation_reservation_fits(
                worker, constraints, device, engine, budget
            ):
                warnings.append(
                    message(
                        "vllm_reservation_exceeds_free",
                        f"vLLM's default GPU reservation exceeds free memory on worker {worker['worker_ip']}; its candidates were excluded.",
                    )
                )
                continue
            for param in params:
                size = size_value(param["model_size_in_billions"])
                if (
                    constraints.model_size_in_billions is not None
                    and size != size_value(constraints.model_size_in_billions)
                ):
                    continue
                for quant in param["quantizations"]:
                    if (
                        device in ("cpu", "mps")
                        and engine.lower() == "transformers"
                        and (
                            param["model_format"] != "pytorch"
                            or quant.lower() != "none"
                        )
                    ):
                        continue
                    if (
                        device == "cpu"
                        and engine.lower() == "llama.cpp"
                        and param["model_format"] != "ggufv2"
                    ):
                        continue
                    key = spec_key(param, quant)
                    if key not in worker["launch_specs"]:
                        continue
                    if is_strata and not _strata_placement_fits(
                        worker.get("strata_placements", {}).get(key),
                        device,
                        devices,
                        indices,
                        constraints,
                    ):
                        continue
                    cached = key in worker["cached_specs"]
                    installed = (engine, key) in ready
                    if is_strata and worker["strata_placements"][key].get(
                        "install_terminal"
                    ):
                        installed = False
                    if not worker["enable_virtual_env"] and not installed:
                        continue
                    estimate = worker.get("engine_memory_estimates", {}).get(
                        (engine, key), worker.get("memory_estimates", {}).get(key)
                    )
                    context_length = recommendation_context_length(
                        constraints.context_length,
                        worker.get("model_context_lengths", {}).get(key),
                        constraints.vision_tokens,
                    )
                    if (
                        context_length is None
                        or engine.lower() not in CONTEXT_LENGTH_KEYS
                    ):
                        estimate = None
                    verified = budget is not None and estimate is not None
                    if verified and estimate > budget:
                        continue
                    strata_fit = None
                    if is_strata and device == "cuda":
                        memory = worker["strata_placements"][key].get("memory")
                        if memory is not None:
                            fits, strata_fit = _strata_memory_fit(
                                memory,
                                budget,
                                worker.get("memory", {}).get("host_available_mib"),
                                constraints.prefix_cache_bytes,
                            )
                            if not fits:
                                continue
                            verified = strata_fit is not None
                    quant_order = [
                        "q4_k_m",
                        "4bit",
                        "int4",
                        "q4_0",
                        "q8_0",
                        "8bit",
                        "int8",
                        "none",
                        "bf16",
                        "fp16",
                    ]
                    qrank = (
                        quant_order.index(quant.lower())
                        if quant.lower() in quant_order
                        else len(quant_order)
                    )
                    erank = (
                        order.index(engine.lower())
                        if engine.lower() in order
                        else len(order)
                    )
                    rank = (
                        not verified,
                        -size if verified else size,
                        # Prefer a conventional fit, then an estimated Strata
                        # placement, then the existing unverified ordering.
                        strata_fit is not None,
                        not installed,
                        erank,
                        is_strata
                        and worker["strata_placements"][key].get("prepare", False),
                        qrank,
                        not cached,
                        engine,
                        param["model_format"],
                        quant,
                        worker["worker_ip"],
                    )
                    candidates.append(
                        (
                            rank,
                            worker,
                            param,
                            engine,
                            quant,
                            installed,
                            cached,
                            estimate if verified else None,
                            budget,
                            strata_fit,
                        )
                    )
    warnings.append(
        message(
            "memory_not_verified",
            "Estimates do not verify actual launch memory fit; resource availability may change and no resources are reserved.",
        )
    )
    if not candidates:
        return {
            "status": "no_recommendation",
            "config": None,
            "reasons": [
                message(
                    "no_viable_candidates",
                    "No worker has a supported configuration satisfying all constraints.",
                )
            ],
            "warnings": warnings,
        }
    _, worker, param, engine, quant, installed, cached, estimate, budget, strata_fit = (
        min(candidates, key=lambda c: c[0])
    )
    config = {
        "model_engine": engine,
        "model_format": param["model_format"],
        "model_size_in_billions": param["model_size_in_billions"],
        "quantization": quant,
        "worker_ip": worker["worker_ip"],
        "enable_virtual_env": worker["enable_virtual_env"],
    }
    config.update(
        {
            k: v
            for k, v in constraints.dict(exclude_unset=True).items()
            if k in ("n_gpu", "gpu_idx")
        }
    )
    context_length = recommendation_context_length(
        constraints.context_length,
        worker.get("model_context_lengths", {}).get(spec_key(param, quant)),
        constraints.vision_tokens,
    )
    tokens = (
        context_length + constraints.vision_tokens
        if context_length is not None
        else None
    )
    if tokens is not None and engine.lower() in CONTEXT_LENGTH_KEYS:
        config["context_length"] = tokens
        if engine.lower() == "llama.cpp":
            # Match the number of KV slots included in the workload estimate.
            config["n_parallel"] = constraints.concurrency
    estimated = estimate is not None or strata_fit is not None
    reasons = [
        message(
            "selection_policy",
            "Prefer the largest estimated fit, with full device fits ahead of hybrid placements at the same size. Fall back to the smallest unverified size. Break ties by installation, platform engine order, quantization, worker-local cache and lexical order.",
        ),
        message(
            "worker_platform",
            f"Selected {worker['worker_ip']}: {worker['platform']}/{worker['device']}.",
        ),
        message(
            "engine_installed" if installed else "virtual_env_candidate",
            (
                "Engine discovery passed in the worker environment."
                if installed
                else "Compatible virtual-environment candidate; dependencies may need installation at launch."
            ),
        ),
    ]
    reasons.append(
        message(
            (
                "size_constraint"
                if constraints.model_size_in_billions is not None
                else ("memory_fit_size" if estimated else "smallest_size_default")
            ),
            (
                "Preserved the requested model size."
                if constraints.model_size_in_billions is not None
                else (
                    "Selected the largest size estimated to fit the memory budget."
                    if estimated
                    else "Used the smallest unverified size because no candidate had a usable memory-fit estimate."
                )
            ),
        )
    )
    if strata_fit is not None:
        reasons.append(strata_fit)
    elif estimate is not None:
        reasons.append(
            message(
                "memory_estimate",
                f"Estimated {estimate} MiB against a memory budget of {budget:.0f} MiB (at most 80% of free memory). Assumes {constraints.concurrency} sequence(s), {context_length} text tokens plus {constraints.vision_tokens} vision tokens per sequence, FP16 KV cache and {constraints.prefix_cache_bytes} bytes of retained prefix cache. Includes recurrent state and conservative engine workspace bounds; not a launch guarantee. Engine preallocation and multi-GPU sharding are not modeled.",
            )
        )
    if cached:
        reasons.append(
            message(
                "exact_spec_cached",
                "The exact launch spec is cached on the selected worker.",
            )
        )
    if engine.lower() == "strata" and worker["strata_placements"][
        spec_key(param, quant)
    ].get("prepare"):
        warnings.append(
            message(
                "strata_prepare_on_launch",
                "The worker will prepare this model with Strata at launch. Missing files will be downloaded then.",
            )
        )
    if worker["enable_virtual_env"] and (engine.lower() != "strata" or not installed):
        warnings.append(
            message(
                "virtual_env_not_verified",
                "The launch virtual environment has not been created or checked; launch may install dependencies.",
            )
        )
    if constraints.gpu_idx is not None:
        warnings.append(
            message(
                "gpu_idx_overrides_n_gpu",
                "Launch uses gpu_idx in preference to n_gpu; both supplied values are preserved.",
            )
        )
    elif constraints.n_gpu == "auto":
        warnings.append(
            message(
                "n_gpu_auto",
                "n_gpu='auto' uses the existing launch allocation policy; this recommendation does not calculate a required GPU count.",
            )
        )
    return {
        "status": "recommended",
        "config": config,
        "reasons": reasons,
        "warnings": warnings,
    }


def non_llm_candidates(
    model_type: str, model_name: str, engines: dict, installed: dict
) -> List[dict]:
    """Resolve discovery tuples through the same read-only matchers as launch.

    Cache managers are deliberately not constructed here: their initialization
    can create directories. Cache preference remains LLM-only for now.
    """
    if model_type == "embedding":
        from ..model.embedding.embed_family import match_embedding as match
    elif model_type == "rerank":
        from ..model.rerank.rerank_family import match_rerank as match
    elif model_type == "audio":
        from ..model.audio.core import match_audio
    else:
        raise ValueError(f"Unsupported recommendation model type: {model_type}")
    candidates = []
    for engine, params in engines.items():
        if not isinstance(params, list):
            continue
        for param in params:
            config = {"model_engine": engine}
            for key in ("model_format", "quantization"):
                if param.get(key) is not None:
                    config[key] = param[key]
            try:
                if model_type == "audio":
                    # Audio discovery may have no format or quantization. Match
                    # the default variant, but do not invent hidden form fields.
                    family = match_audio(
                        model_name,
                        model_engine=engine,
                        quantization=param.get("quantization"),
                    )
                    if family.quantization is not None:
                        config["quantization"] = family.quantization
                else:
                    match(
                        model_name, param.get("model_format"), param.get("quantization")
                    )
            except (ValueError, IndexError):
                continue
            ready = installed.get(engine)
            candidates.append(
                {
                    "config": config,
                    "installed": isinstance(ready, list)
                    and any(
                        all(
                            p.get(key) == param.get(key)
                            for key in ("model_format", "quantization")
                        )
                        for p in ready
                    ),
                }
            )
    return candidates


def select_non_llm_recommendation(
    request: ModelRecommendationRequest, workers: List[dict], warnings: List[dict]
) -> dict:
    """Select discovered non-LLM tuples without inventing size or quantization."""
    constraints = request.constraints
    candidates = []
    for worker in workers:
        indices = constraints.gpu_idx
        indices = [indices] if isinstance(indices, int) else indices
        devices = worker["gpu_indices"]
        if indices is not None and not set(indices) <= set(devices):
            continue
        if isinstance(constraints.n_gpu, int) and (
            constraints.n_gpu > worker["gpu_count"]
            or (indices is None and constraints.n_gpu > len(devices))
        ):
            continue
        if (
            indices is None
            and constraints.n_gpu == "auto"
            and worker["gpu_count"] > 0
            and not devices
        ):
            continue
        cpu = indices is None and (
            constraints.n_gpu is None or (not devices and worker["device"] != "mps")
        )
        device = "cpu" if cpu else worker["device"]
        order = (
            ["mlx", "transformers", "pytorch", "diffusers", "vllm"]
            if request.model_type == "audio" and device == "mps"
            else (
                ["transformers", "pytorch", "diffusers", "vllm", "mlx"]
                if request.model_type == "audio"
                else ["sentence_transformers", "flag", "llama.cpp", "vllm"]
            )
        )
        for candidate in worker.get("candidates", []):
            config = candidate["config"]
            engine = config["model_engine"].lower()
            if engine == "mlx" and device != "mps":
                continue
            if engine == "vllm" and (device != "cuda" or worker["platform"] != "Linux"):
                continue
            if not candidate["installed"] and not worker["enable_virtual_env"]:
                continue
            quant = config.get("quantization", "none").lower()
            rank = (
                not candidate["installed"],
                order.index(engine) if engine in order else len(order),
                quant not in ("none", "fp32", "fp16", "bf16"),
                engine,
                config.get("model_format", ""),
                quant,
                worker["worker_ip"],
            )
            candidates.append((rank, worker, candidate))
    warnings = list(warnings) + [
        message(
            "memory_not_verified",
            "Memory fit and current resource availability are not verified; no resources are reserved.",
        )
    ]
    if not candidates:
        return {
            "status": "no_recommendation",
            "config": None,
            "reasons": [
                message(
                    "no_viable_candidates",
                    "No worker has a supported configuration satisfying all constraints.",
                )
            ],
            "warnings": warnings,
        }
    _, worker, candidate = min(candidates, key=lambda item: item[0])
    config = {
        **candidate["config"],
        "worker_ip": worker["worker_ip"],
        "enable_virtual_env": worker["enable_virtual_env"],
        **{
            key: value
            for key, value in constraints.dict(exclude_unset=True).items()
            if key in ("n_gpu", "gpu_idx")
        },
    }
    if worker["enable_virtual_env"]:
        warnings.append(
            message(
                "virtual_env_not_verified",
                "The launch virtual environment has not been created or checked; launch may install dependencies.",
            )
        )
    return {
        "status": "recommended",
        "config": config,
        "reasons": [
            message(
                "selection_policy",
                "Selected an available engine using model-type defaults, then unquantized variants and stable lexical ties. No model size or memory capacity is inferred.",
            ),
            message(
                (
                    "engine_installed"
                    if candidate["installed"]
                    else "virtual_env_candidate"
                ),
                (
                    "Engine is available in the worker environment."
                    if candidate["installed"]
                    else "Dependencies may need installation at launch."
                ),
            ),
        ],
        "warnings": warnings,
    }
