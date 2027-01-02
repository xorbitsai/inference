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
"""Shared helpers for the xllamacpp model engines."""

import logging
import pprint
from typing import Any, List, Optional

from ..core.exceptions import InvalidModelRequestError
from .llm.context_length import ContextLengthExceeded

logger = logging.getLogger(__name__)


def context_length_error(error: Any) -> Optional[ContextLengthExceeded]:
    """Convert llama.cpp's rejection of an overlong prompt, if ``error`` is one."""
    if isinstance(error, dict) and error.get("type") == "exceed_context_size_error":
        return ContextLengthExceeded(
            str(error.get("message") or error),
            input_tokens=error.get("n_prompt_tokens"),
            max_model_len=error.get("n_ctx"),
            diagnostic_code="LLAMA_CPP_PROMPT_LENGTH_REJECTED",
        )
    return None


def rejected_input_error(error: Any) -> Optional[ValueError]:
    """Convert llama.cpp's rejection of an input (code 400), if ``error`` is one."""
    if context_error := context_length_error(error):
        return context_error
    if isinstance(error, dict) and error.get("code") == 400:
        return InvalidModelRequestError(str(error.get("message") or error))
    return None


def configure_gpu_layers(params: Any, model_path: str, projectors: List[str]) -> None:
    """Use native auto-fit when available, retaining legacy GPU estimation."""
    if params.n_gpu_layers != -1:
        return

    import xllamacpp

    estimate_gpu_layers = getattr(xllamacpp, "estimate_gpu_layers", None)
    if estimate_gpu_layers is None:
        # xllamacpp v2026.11.12361 removed the Python estimator. Keep -1 and
        # the configured splits/margins so Server can fit and retry natively.
        # Probe the API rather than the version to support unreleased builds.
        return

    # Legacy releases use INT32_MAX for all layers if estimation is unavailable.
    params.n_gpu_layers = 0x7FFFFFFF
    try:
        gpus = [
            info
            for info in xllamacpp.get_device_info()
            if info["type"]
            == xllamacpp.ggml_backend_dev_type.GGML_BACKEND_DEVICE_TYPE_GPU
        ]
        if gpus:
            logger.info(
                "Try to estimate num gpu layers, n_ctx: %s, n_batch: %s, n_parallel: %s, gpus:\n%s",
                params.n_ctx,
                params.n_batch,
                params.n_parallel,
                pprint.pformat(gpus),
            )
            estimate = estimate_gpu_layers(
                gpus=gpus,
                model_path=model_path,
                projectors=projectors,
                context_length=params.n_ctx,
                batch_size=params.n_batch,
                num_parallel=params.n_parallel,
                kv_cache_type="",
            )
            logger.info("Estimate num gpu layers: %s", estimate)
            if estimate.tensor_split:
                for i in range(len(estimate.tensor_split)):
                    params.tensor_split[i] = estimate.tensor_split[i]
            else:
                params.n_gpu_layers = estimate.layers
    except Exception as e:
        logger.exception("Estimate num gpu layers for llama.cpp backend failed: %s", e)
