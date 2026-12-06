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
