# Copyright 2022-2026 XProbe Inc.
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

import json
import os
import subprocess
from typing import Any, Dict, Optional

from packaging.version import Version

from ...xavier.transport import get_transport_host as get_transport_host
from ...xavier.transport import gpu_pool_options as gpu_pool_options
from ...xavier.transport import validate_gpu_cache_budget as validate_gpu_cache_budget

XAVIER_TRANSPORT_BACKEND_KEY = "vllm_transfer_backend_type"
XAVIER_TRANSPORT_BACKEND_ALIAS_KEY = "transfer_backend_type"

XAVIER_TRANSPORT_XAVIER = "xavier"
XAVIER_V0_VERSION_CUTOFF = Version("0.11.0")

XAVIER_CONNECTOR = "XavierConnector"
XAVIER_CONNECTOR_MODULE = "xinference.model.llm.vllm.xavier.v1_connector"


def normalize_xavier_transport_backend(backend: Optional[str]) -> str:
    if backend is None or backend == "":
        return XAVIER_TRANSPORT_XAVIER
    backend = str(backend).strip().lower()
    if backend not in ("xavier", "nixl"):
        raise ValueError(
            f"Unknown vLLM transfer backend: {backend!r}; use xavier or nixl"
        )
    return backend


def get_xavier_transport_backend(xavier_config: Optional[Dict[str, Any]]) -> str:
    if not xavier_config:
        return XAVIER_TRANSPORT_XAVIER
    return normalize_xavier_transport_backend(
        xavier_config.get(
            XAVIER_TRANSPORT_BACKEND_KEY,
            xavier_config.get(XAVIER_TRANSPORT_BACKEND_ALIAS_KEY),
        )
    )


def set_xavier_transport_backend(
    xavier_config: Dict[str, Any], backend: Optional[str]
) -> Dict[str, Any]:
    normalized = normalize_xavier_transport_backend(backend)
    xavier_config[XAVIER_TRANSPORT_BACKEND_KEY] = normalized
    xavier_config[XAVIER_TRANSPORT_BACKEND_ALIAS_KEY] = normalized
    return xavier_config


def uses_direct_handoff(config: Optional[Dict[str, Any]]) -> bool:
    """GPU P/D uses request-scoped handoff; CPU and hybrid caches stay unchanged."""
    return bool(
        config
        and config.get("gpu_cache_bytes") is not None
        and config.get("role") in {"prefill", "decode"}
    )


def standalone_zero_budget(config: Dict[str, Any]) -> bool:
    return (
        config.get("world_size") == 2
        and config.get("role") not in ("prefill", "decode")
        and config.get("gpu_cache_bytes") == 0
    )


def snapshot_gpu_budget(config: Dict[str, Any], parallel: Any) -> Optional[int]:
    """Return the GPU tier budget for ordinary Xavier snapshots."""
    budget = config.get("gpu_cache_bytes")
    tp = getattr(parallel, "tensor_parallel_size", 1)
    pp = getattr(parallel, "pipeline_parallel_size", 1)
    # Zero disables the extra GPU tier for a single replica or TP/PP shards.
    # Unsharded peers still use the GPU transport with a zero budget.
    if budget == 0 and (config.get("world_size") == 2 or tp * pp > 1):
        return None
    return budget


def model_has_no_recurrent_cache(python, env, model_path, options):
    """Use vLLM's model classification without loading weights or starting NIXL."""
    if not model_path:
        return False
    check = (
        "import json, sys; from vllm.config import ModelConfig; "
        "config = ModelConfig(model=sys.argv[1], skip_tokenizer_init=True, "
        "**json.loads(sys.argv[2])); raise SystemExit(config.is_hybrid)"
    )
    config = {
        name: options[name]
        for name in ("hf_config_path", "hf_overrides", "config_format", "model_impl")
        if name in options and options[name] is not None
    }
    try:
        result = subprocess.run(
            [python, "-c", check, str(model_path), json.dumps(config)],
            env={**os.environ, **env},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, TypeError, subprocess.TimeoutExpired):
        return False
    # Keep the existing NIXL requirement if the configuration cannot be inspected.
    return result.returncode == 0


def model_supports_live_shards(python: str, env: Dict[str, str]) -> bool:
    """Check the model interpreter before requesting a NIXL actor pool."""
    check = (
        "from importlib.metadata import version; "
        "from importlib.util import find_spec; "
        "from packaging.version import Version; "
        "raise SystemExit(not (find_spec('nixl') is not None "
        "and Version(version('xoscar')) >= Version('0.11.1') "
        "and Version(version('vllm')) >= Version('0.34.0')))"
    )
    try:
        result = subprocess.run(
            [python, "-c", check],
            env={**os.environ, **env},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0
