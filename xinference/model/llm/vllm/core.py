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

import asyncio
import contextlib
import copy
import hashlib
import importlib
import inspect
import itertools
import json
import logging
import multiprocessing
import os
import sys
import threading
import time
import uuid
from collections.abc import Collection
from concurrent.futures import Future
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypedDict,
    Union,
    cast,
)

import xoscar as xo
from packaging import version
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from typing_extensions import NotRequired
from xoscar.utils import get_next_port

from .... import inference_diagnostics
from ....cache_isolation import redact_cache_salt, validate_cache_salt
from ....constants import XINFERENCE_MAX_TOKENS, XINFERENCE_TRUST_REMOTE_CODE
from ....core.exceptions import InvalidModelRequestError
from ....core.large_prefill import chat_route
from ....core.lifecycle import finish_before_cancelling
from ....core.replica_capabilities import InferenceFeature
from ....core.replica_load import EngineLoad, RuntimeLoad
from ....device_utils import is_npu_available, is_vacc_available
from ....request_priority import (
    VLLM_PRIORITY_DISABLED,
    VLLM_PRIORITY_VERSION,
    validate_request_priority,
)
from ....types import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Completion,
    CompletionChoice,
    CompletionChunk,
    CompletionLogprobs,
    CompletionUsage,
    LoRA,
)
from ....utils import dependency_import_guard, dependency_import_message
from ...utils import allow_trust_remote_code
from .. import BUILTIN_LLM_FAMILIES, LLM, LLMFamilyV2, LLMSpecV1
from ..context_length import (
    ContextLengthExceeded,
    _read_checkpoint_config,
    classify_vllm_context_error,
    normalize_runtime_positive_int,
    normalize_vllm_context_error,
)
from ..core import (
    chat_context_var,
    get_model_speculative_tokens_default,
    parse_bool_launch_arg,
)
from ..llm_family import (
    HY_MT3_MODEL_NAMES,
    MINICPM5_MOE_ARCHITECTURE,
    PytorchLLMSpecV2,
    cache_model_tokenizer_and_config,
)
from ..media import (
    materialize_messages_media,
    media_workspace,
    upright_images,
    validate_messages_media,
)
from ..muse_logprobs import MuseVLLMStream, prepare_vllm_scores
from ..qwen4 import QWEN4_MOE_ARCHITECTURE, qwen4_chat_context, qwen4_prompt_ids
from ..reasoning_controls import active_guided_constraints, has_reasoning_controls
from ..reasoning_parser import ReasoningParser
from ..tool_controls import (
    convert_forced_completion,
    is_forced_tool_choice,
    is_vllm_forced_tool_choice,
    omit_hy4_json_tools,
    prepare_forced_tools,
    single_tool_completion,
    single_tool_stream,
    stream_forced_completion,
    validate_forced_tool_choice,
    validate_hy4_forced_tools,
)
from ..tool_parsers.muse_tool_parser import (
    is_muse_family,
    muse_anthropic_config,
    muse_python_error,
    validate_muse_response_format,
    validate_muse_tools,
)
from ..utils import (
    CHAT_TEMPLATE_TOOL_PARSER_GROUPS,
    MULTIMODAL_CHAT_TEMPLATE_TOOL_PARSER_GROUPS,
    QWEN_TOOL_CALL_SYMBOLS,
    ChatModelMixin,
    continuous_usage_requested,
    drop_repeated_bos,
    generate_completion_chunk,
    hy4_prompt_is_closed,
    prompt_opens_reasoning,
    with_continuous_usage,
    with_prompt_reasoning,
)
from ..weight_cache import WeightCachedModel
from ..xavier.backends.config import uses_replica_handoff
from .utils import VLLM_ENGINE_DEAD_ERRORS, vllm_check
from .xavier.transport import XAVIER_V0_VERSION_CUTOFF

logger = logging.getLogger(__name__)

# A scheduler sample older than this is stale: vLLM records stats only while
# the engine has work (see VLLMModel.scheduler_metrics).
SCHEDULER_SAMPLE_MAX_AGE = 30.0
# Use the additive V1 logger API, so existing vLLM loggers stay enabled.
MIN_VLLM_SCHEDULER_LOGGER_VERSION = version.parse("0.10.2")

_MULTI_TOOL_PARSER_GROUPS = MULTIMODAL_CHAT_TEMPLATE_TOOL_PARSER_GROUPS | {"kimi-k3"}

_PYTORCH_QUANTIZATION_UNSUPPORTED_REASON = (
    "pytorch format with quantization requires "
    "quantization_method='compressed-tensors' for an offline-quantized checkpoint"
)

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig
    from vllm.executor.executor_base import ExecutorBase
    from vllm.outputs import RequestOutput

    from ..prefill import EnginePressure
    from .prefill_cache import SnapshotPrefix


VLLMMultimodalLimit = Union[int, Dict[str, Any]]


class VLLMModelConfig(TypedDict, total=False):
    kv_cache_memory_bytes: int
    prefill_admission: Union[bool, Dict[str, int]]
    xinference_vllm_executor_backend: str
    tokenizer_mode: Optional[str]
    trust_remote_code: bool
    tensor_parallel_size: int
    pipeline_parallel_size: int
    nnodes: int
    node_rank: int
    distributed_executor_backend: str
    block_size: int
    swap_space: NotRequired[int]  # GiB
    gpu_memory_utilization: float
    max_num_batched_tokens: int
    max_num_seqs: int
    quantization: Optional[str]
    max_model_len: Optional[int]
    limit_mm_per_prompt: Optional[Dict[str, VLLMMultimodalLimit]]
    guided_decoding_backend: Optional[str]
    scheduling_policy: Optional[str]
    reasoning_content: bool
    enable_thinking: bool
    model_quantization: Optional[str]
    mm_processor_kwargs: NotRequired[dict[str, Any]]
    min_pixels: NotRequired[int]
    max_pixels: NotRequired[int]
    enable_expert_parallel: bool
    kv_transfer_config: Optional[Union[str, Dict[str, Any], "KVTransferConfig"]]
    speculative_config: Optional[Dict[str, Any]]
    rope_scaling: Optional[Dict[str, Any]]
    hf_overrides: Optional[Dict[str, Any]]
    # engine-neutral speculative decoding options, translated into
    # speculative_config and never forwarded to the engine as-is
    draft_model_path: NotRequired[Optional[str]]
    num_speculative_tokens: NotRequired[Optional[int]]


class VLLMGenerateConfig(TypedDict, total=False):
    priority: int
    cache_salt: Optional[str]
    lora_name: Optional[str]
    n: int
    best_of: Optional[int]
    seed: Optional[int]
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    logprobs: Optional[int]
    prompt_logprobs: Optional[int]
    temperature: float
    top_p: float
    top_k: int
    thinking_token_budget: int
    max_tokens: int
    stop_token_ids: Optional[List[int]]
    stop: Optional[Union[str, List[str]]]
    stream: bool  # non-sampling param, should not be passed to the engine.
    stream_options: Optional[Union[dict, None]]
    skip_special_tokens: Optional[bool]
    response_format: Optional[dict]
    guided_json: Optional[Union[str, dict]]
    guided_regex: Optional[str]
    guided_choice: Optional[List[str]]
    guided_grammar: Optional[str]
    guided_json_object: Optional[bool]
    guided_decoding_backend: Optional[str]
    guided_whitespace_pattern: Optional[str]
    ignore_eos: Optional[bool]


class VLLMMultimodalPreflightResult(TypedDict):
    mode: str
    limits: Optional[Dict[str, int]]
    input_tokens: Optional[int]
    max_model_len: Optional[int]
    effective_max_tokens: Optional[int]
    _mm_shadow_handle: NotRequired[str]


def _get_vllm_runtime_version(version_string: str) -> version.Version:
    parsed = version.parse(version_string)
    if parsed.release == (0, 1) and parsed.is_devrelease:
        # The Qwen4 launch image was built from a checkout with no release
        # tags. Its generated 0.1.dev version otherwise selects legacy vLLM APIs.
        try:
            from vllm import ModelRegistry

            if QWEN4_MOE_ARCHITECTURE in ModelRegistry.get_supported_archs():
                return version.parse("0.34.0")
        except ImportError:
            pass
    return parsed


_VLLM_IMPORT_ERROR: Optional[str] = None
try:
    if is_vacc_available():
        import vllm_vacc  # noqa: F401

    import vllm  # noqa: F401

    if not getattr(vllm, "__version__", None):
        raise ImportError(
            f"Module 'vllm' loaded from {getattr(vllm, '__file__', None)!r} "
            "has no __version__ value."
        )

    VLLM_INSTALLED = True
    VLLM_VERSION = _get_vllm_runtime_version(vllm.__version__)
except ImportError as exc:
    VLLM_INSTALLED = False
    VLLM_VERSION = None
    _VLLM_IMPORT_ERROR = dependency_import_message("vllm", exc)


def _get_transformers_version() -> Optional[version.Version]:
    try:
        import transformers
    except ImportError:
        return None
    return version.parse(transformers.__version__)


DEFAULT_VLLM_VERSION = version.parse("0.21.0")
MUSE_MIN_VLLM_VERSION = version.parse("0.33.0")
KIMI_K31_MIN_VLLM_VERSION = version.parse("0.35.0")
HY_MT3_MIN_VLLM_VERSION = version.parse("0.21.0")
MIN_VLLM_REQUEST_PRIORITY_VERSION = version.parse("0.6.3")
MINICPM5_MOE_MIN_VLLM_VERSION = version.parse("0.35.0rc1.dev304")
MINICPMV47_MIN_VLLM_VERSION = version.parse("0.32.0")
QWEN4_MIN_VIRTUALENV_VLLM_VERSION = version.parse("0.35.0rc1.dev267")


def _is_gpt_oss_model(model_family: Optional["LLMFamilyV2"]) -> bool:
    if model_family is None:
        return False
    return model_family.has_architecture("GptOssForCausalLM") or (
        (model_family.model_family or model_family.model_name) == "gpt-oss"
    )


def _get_effective_vllm_version() -> version.Version:
    try:
        from ....constants import XINFERENCE_ENABLE_VIRTUAL_ENV
    except Exception:
        XINFERENCE_ENABLE_VIRTUAL_ENV = False
    if XINFERENCE_ENABLE_VIRTUAL_ENV:
        return DEFAULT_VLLM_VERSION
    elif VLLM_VERSION is not None:
        return VLLM_VERSION
    return version.parse("0.0.0")


def _virtual_env_allows_missing_vllm() -> bool:
    # Delegate to the shared helper so engine discovery honors the effective
    # request-level virtualenv flag (via virtualenv_discovery_var) instead of
    # only the process-global default; falls back to the global constant when
    # called outside a discovery scope (e.g. the launch path).
    try:
        from ...utils import virtual_env_allows_missing_engine
    except Exception:
        try:
            from ....constants import XINFERENCE_ENABLE_VIRTUAL_ENV
        except Exception:
            return False
        return bool(XINFERENCE_ENABLE_VIRTUAL_ENV)
    return virtual_env_allows_missing_engine()


def _glm54_runtime_error() -> Optional[str]:
    # Day-zero images can carry a version older than the public release.
    try:
        from vllm import ModelRegistry

        if "GlmLoopForConditionalGeneration" in ModelRegistry.get_supported_archs():
            return None
    except (ImportError, OSError, AttributeError):
        pass
    return "GLM-5.4 requires a vLLM build with GlmLoopForConditionalGeneration"


def _qwen4_runtime_error() -> Optional[str]:
    try:
        from vllm import ModelRegistry

        if QWEN4_MOE_ARCHITECTURE in ModelRegistry.get_supported_archs():
            return None
    except (ImportError, OSError):
        pass
    return "Qwen4 requires a Qwen4-enabled vLLM build."


def _get_virtualenv_vllm_version(
    llm_family: "LLMFamilyV2",
) -> Optional[version.Version]:
    """Return the vLLM lower bound declared by a model virtualenv."""
    virtualenv = getattr(llm_family, "virtualenv", None)
    packages = getattr(virtualenv, "packages", None) or []
    for package in packages:
        requirement_text = package.split(";", 1)[0].strip()
        try:
            requirement = Requirement(requirement_text)
        except InvalidRequirement:
            continue
        if canonicalize_name(requirement.name) != "vllm":
            continue

        lower_bounds: List[version.Version] = []
        for specifier in requirement.specifier:
            if specifier.operator not in {">=", ">", "~=", "=="}:
                continue
            if "*" in specifier.version:
                continue
            try:
                lower_bounds.append(version.parse(specifier.version))
            except version.InvalidVersion:
                continue
        if lower_bounds:
            return max(lower_bounds)
    return None


def _get_effective_vllm_version_for_family(
    llm_family: "LLMFamilyV2",
) -> version.Version:
    if _virtual_env_allows_missing_vllm():
        declared_version = _get_virtualenv_vllm_version(llm_family)
        if declared_version is not None:
            return declared_version
        return DEFAULT_VLLM_VERSION
    if VLLM_VERSION is not None:
        return VLLM_VERSION
    return version.parse("0.0.0")


def _minicpm5_moe_vllm_error(
    llm_family: LLMFamilyV2, *, allow_virtual_env: bool = True
) -> Optional[str]:
    use_virtual_env = allow_virtual_env and _virtual_env_allows_missing_vllm()
    installed = (
        _get_effective_vllm_version_for_family(llm_family)
        if use_virtual_env
        else VLLM_VERSION
    )
    if installed is None or installed < MINICPM5_MOE_MIN_VLLM_VERSION:
        return f"MiniCPM5 MoE requires vLLM >= {MINICPM5_MOE_MIN_VLLM_VERSION}."
    if use_virtual_env:
        return None

    try:
        from vllm import ModelRegistry

        if MINICPM5_MOE_ARCHITECTURE in ModelRegistry.get_supported_archs():
            return None
    except (ImportError, OSError):
        pass
    return "MiniCPM5 MoE requires a vLLM build with native MiniCPM5 MoE support."


GuidedDecodingParams: Optional[Type[Any]] = None
StructuredOutputsParams: Optional[Type[Any]] = None


def _init_guided_decoding_classes() -> None:
    # Also re-invoked from VLLMModel after VLLM_VERSION is reassigned at runtime.
    # Detect into locals and publish at the end so a concurrent async_generate
    # coroutine (paused at an await) never observes a transient None.
    global GuidedDecodingParams, StructuredOutputsParams
    if not (
        VLLM_INSTALLED
        and VLLM_VERSION is not None
        and VLLM_VERSION >= version.parse("0.6.3")
    ):
        return
    supports_guided = VLLM_VERSION < version.parse("1.12.0")
    try:
        import vllm.sampling_params as _sampling_params
    except ImportError:
        if supports_guided:
            logger.debug(
                "GuidedDecodingParams not found in vLLM %s, "
                "trying StructuredOutputsParams fallback.",
                VLLM_VERSION,
            )
        return

    local_guided: Optional[Type[Any]] = None
    local_structured: Optional[Type[Any]] = None

    if supports_guided and hasattr(_sampling_params, "GuidedDecodingParams"):
        local_guided = _sampling_params.GuidedDecodingParams
    elif supports_guided:
        logger.debug(
            "GuidedDecodingParams not found in vLLM %s, "
            "trying StructuredOutputsParams fallback.",
            VLLM_VERSION,
        )

    if hasattr(_sampling_params, "StructuredOutputsParams"):
        local_structured = _sampling_params.StructuredOutputsParams
    elif local_guided is None:
        logger.warning(
            "No guided decoding support found in vLLM %s "
            "(GuidedDecodingParams / StructuredOutputsParams).",
            VLLM_VERSION,
        )

    GuidedDecodingParams = local_guided
    StructuredOutputsParams = local_structured


_init_guided_decoding_classes()


def _append_unique(target: List[str], *items: str) -> None:
    for item in items:
        if item not in target:
            target.append(item)


VLLM_SUPPORTED_MULTI_MODEL_LIST: List[str] = []
VLLM_SUPPORTED_MODELS = [
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Spark2_5ForCausalLM",
]
VLLM_SUPPORTED_CHAT_MODELS = [
    "LlamaForCausalLM",
    "BaichuanForCausalLM",
    "InternLM2ForCausalLM",
    "QWenLMHeadModel",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "ChatGLMForConditionalGeneration",
    "GlmForCausalLM",
    "ChatGLMModel",
    "Qwen3_5MoeForCausalLM",
    "Spark2_5ForCausalLM",
]


def _update_vllm_supported_lists() -> None:
    effective_version = _get_effective_vllm_version()
    if effective_version >= version.parse("0.3.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "Qwen2ForCausalLM")
        _append_unique(VLLM_SUPPORTED_MODELS, "Qwen2ForCausalLM")

    if effective_version >= version.parse("0.3.2"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "GemmaForCausalLM")

    if effective_version >= version.parse("0.3.3"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "OrionForCausalLM")

    if effective_version >= version.parse("0.4.0"):
        _append_unique(
            VLLM_SUPPORTED_CHAT_MODELS, "Qwen2MoeForCausalLM", "CohereForCausalLM"
        )

    if effective_version >= version.parse("0.5.1"):
        _append_unique(
            VLLM_SUPPORTED_CHAT_MODELS,
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "Qwen3ForCausalLM",
        )

    if effective_version >= version.parse("0.6.1"):
        _append_unique(VLLM_SUPPORTED_MULTI_MODEL_LIST, "InternVLChatModel")

    if effective_version >= version.parse("0.6.2"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "MiniCPM3ForCausalLM")

    if effective_version >= version.parse("0.6.3"):
        _append_unique(VLLM_SUPPORTED_MODELS, "MllamaForConditionalGeneration")
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST,
            "MllamaForConditionalGeneration",
            "Qwen2VLForConditionalGeneration",
            "Qwen2AudioForConditionalGeneration",
        )

    if effective_version >= version.parse("0.7.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "InternLM3ForCausalLM")

    if effective_version >= version.parse("0.7.2"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST,
            "Qwen2_5_VLForConditionalGeneration",
            "Qwen2AudioForConditionalGeneration",
        )

    if effective_version >= version.parse("0.7.3"):
        _append_unique(VLLM_SUPPORTED_MULTI_MODEL_LIST, "Qwen2_5OmniModel")

    if effective_version >= version.parse("0.8.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "Gemma3ForCausalLM")
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "Gemma3ForConditionalGeneration"
        )

    if effective_version >= version.parse("0.8.4"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "Glm4ForCausalLM")

    if effective_version >= version.parse("0.9.1"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "MiniCPMForCausalLM")

    if effective_version >= version.parse("0.9.2"):
        _append_unique(
            VLLM_SUPPORTED_CHAT_MODELS,
            "Ernie4_5ForCausalLM",
            "Qwen3MoeForCausalLM",
        )
        _append_unique(VLLM_SUPPORTED_MULTI_MODEL_LIST, "Glm4vForConditionalGeneration")

    if effective_version >= version.parse("0.10.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "Glm4MoeForCausalLM")
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "Glm4vMoeForConditionalGeneration"
        )

    if effective_version > version.parse("0.10.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "GptOssForCausalLM")

    if effective_version >= version.parse("0.10.2"):
        _append_unique(
            VLLM_SUPPORTED_CHAT_MODELS, "SeedOssForCausalLM", "Qwen3NextForCausalLM"
        )
        _append_unique(VLLM_SUPPORTED_MULTI_MODEL_LIST, "MiniCPMV")

    if effective_version >= version.parse("0.11.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "DeepseekV32ForCausalLM")
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST,
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3OmniMoeForConditionalGeneration",
        )

    if effective_version >= version.parse("0.11.2"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "MiniMaxM2ForCausalLM")

    if effective_version >= version.parse("0.15.0"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "KimiK25ForConditionalGeneration"
        )
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "Glm4MoeLiteForCausalLM")

    if effective_version >= version.parse("0.16.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "GlmMoeDsaForCausalLM")

    if effective_version > version.parse("0.16.0"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST,
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        )

    if effective_version >= version.parse("0.19.0"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "Gemma4ForConditionalGeneration"
        )

    if effective_version >= version.parse("0.20.1"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "DeepseekV4ForCausalLM")

    if effective_version >= version.parse("0.21.0"):
        _append_unique(
            VLLM_SUPPORTED_CHAT_MODELS,
            "HunYuanDenseV1ForCausalLM",
            "HYV3ForCausalLM",
        )

    if effective_version >= version.parse("0.22.0"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "MiniCPMV4_6ForConditionalGeneration"
        )

    if is_npu_available() and effective_version >= version.parse("0.18.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "DeepseekV4ForCausalLM")

    if effective_version >= version.parse("0.24.0"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "MiniMaxM3SparseForConditionalGeneration"
        )

    if effective_version >= version.parse("0.27.0"):
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "KimiK3ForConditionalGeneration"
        )
    if effective_version >= KIMI_K31_MIN_VLLM_VERSION:
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "KimiK31ForConditionalGeneration"
        )

    if effective_version >= version.parse("0.28.0"):
        _append_unique(VLLM_SUPPORTED_CHAT_MODELS, "BailingMoeV3ForCausalLM")

    if effective_version >= version.parse("0.30.0.dev0"):
        _append_unique(VLLM_SUPPORTED_MULTI_MODEL_LIST, "DeepseekV41ForCausalLM")
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "Qwen4ExpForConditionalGeneration"
        )

    if effective_version >= MINICPMV47_MIN_VLLM_VERSION:
        _append_unique(
            VLLM_SUPPORTED_MULTI_MODEL_LIST, "MiniCPMV4_7ForConditionalGeneration"
        )


_update_vllm_supported_lists()


class VLLMModel(WeightCachedModel, LLM):
    replica_autoscaling = "native"
    supports_native_request_priority = True
    supports_cache_salt = True
    _weight_cache_engine = "vllm"
    allow_batch = True
    support_draft_model = True
    support_split_gguf = False
    supports_tool_controls = True
    supports_forced_tool_choice = True
    sampling_features: frozenset[InferenceFeature] = frozenset(
        {
            "logprobs",
            "prompt_logprobs",
            "n",
            "text_response_format",
            "response_format",
            "guided_decoding",
        }
    )

    if TYPE_CHECKING:
        _enable_weight_cache: bool
        _weight_cache_option: Optional[bool]

    def engine_controls(self):
        from ..engine_controls import VLLMControls

        return VLLMControls(self)

    def _model_family_name(self) -> Optional[str]:
        family = getattr(self, "model_family", None)
        return getattr(family, "model_family", None) or getattr(
            family, "model_name", None
        )

    def _prepare_openai_json_thinking(self, config: Dict, anthropic: bool) -> None:
        if anthropic:
            return
        context = ChatModelMixin.get_json_schema_thinking_context(
            config, self._model_family_name()
        )
        parser = getattr(self, "reasoning_parser", None)
        if (
            context is None
            or not parser
            or not parser.reasoning_start_tag
            or not parser.reasoning_end_tag
        ):
            return
        # An effort changes the native reasoning level and respects the launch
        # thinking mode, just as it does for requests without a schema.
        if not context.get(
            "enable_thinking", context.get("thinking", parser.enable_thinking)
        ):
            return
        structured = self._structured_outputs_config()
        if (
            not getattr(structured, "reasoning_parser", None)
            or getattr(structured, "enable_in_reasoning", False)
            or not self._supports_structured_decoding()
        ):
            if self._model_family_name() == "Hy4":
                raise InvalidModelRequestError(
                    "Hy4 JSON with thinking requires vLLM structured outputs with "
                    "a reasoning parser and enable_in_reasoning=False"
                )
            return
        schema = config["response_format"].get("json_schema") or {}
        if (
            config["response_format"]["type"] == "json_schema"
            and not isinstance(schema.get("schema_"), dict)
            and not isinstance(schema.get("schema"), dict)
        ):
            raise InvalidModelRequestError(
                "JSON Schema with thinking requires a schema object"
            )
        if active_guided_constraints(config):
            raise InvalidModelRequestError(
                "JSON Schema with thinking cannot use other guided constraints"
            )
        config["chat_template_kwargs"] = {**context, "enable_thinking": True}
        config["_structured_reasoning"] = True

    def _structured_outputs_config(self):
        return getattr(
            getattr(getattr(self, "_engine", None), "vllm_config", None),
            "structured_outputs_config",
            None,
        )

    def _force_structured_reasoning_extraction(
        self, config: Dict, context: Dict
    ) -> bool:
        if not config.get("_structured_reasoning") or context.get(
            "reasoning_content",
            getattr(self.reasoning_parser, "reasoning_content", False),
        ):
            return False
        context["reasoning_content"] = True
        chat_context_var.set(context)
        return True

    @staticmethod
    def _remove_reasoning_content(completion: ChatCompletion) -> None:
        for choice in completion["choices"]:
            choice["message"].pop("reasoning_content", None)

    def _use_legacy_constraints(
        self, config: Mapping[str, Any], anthropic: bool
    ) -> bool:
        constrained = (config.get("response_format") or {}).get("type") in {
            "json_schema",
            "json_object",
        } or active_guided_constraints(config)
        if anthropic or config.get("_structured_reasoning") or not constrained:
            return False
        return str(
            getattr(self._structured_outputs_config(), "reasoning_parser", "")
        ).startswith("xinference_")

    @staticmethod
    def _supports_structured_decoding() -> bool:
        return GuidedDecodingParams is not None or StructuredOutputsParams is not None

    def get_inference_capabilities(self) -> set[InferenceFeature]:
        features = super().get_inference_capabilities()
        if not self._supports_structured_decoding():
            features.difference_update(
                ("response_format", "guided_decoding", "forced_tool_choice")
            )
        return features

    def _validate_forced_tools(self, config: Dict) -> None:
        forced = is_forced_tool_choice(config)
        if forced or (config.get("response_format") or {}).get("type") in {
            "json_schema",
            "json_object",
        }:
            if not self._supports_structured_decoding():
                raise NotImplementedError(
                    "Structured output requires vLLM structured decoding"
                )
            context = self._get_chat_template_kwargs_from_generate_config(config, self.reasoning_parser) or {}  # type: ignore[attr-defined]
            if (
                context.get("enable_thinking")
                and self.reasoning_parser
                and self.reasoning_parser.reasoning_end_tag
            ):
                if forced and context.get("thinking_budget") is not None:
                    raise ValueError(
                        "Forced tool choice is incompatible with manual thinking"
                    )
                structured = self._structured_outputs_config()
                if not getattr(structured, "reasoning_parser", None) or getattr(
                    structured, "enable_in_reasoning", False
                ):
                    raise NotImplementedError(
                        "This engine cannot combine structured output with thinking; "
                        "it requires reasoning boundary support with constraints "
                        "disabled during thinking"
                    )

    def _uses_openai_forced_tools(self, config: Dict) -> bool:
        return is_vllm_forced_tool_choice(config, self._model_family_name())

    def _prepare_openai_forced_tool_config(self, config: Dict) -> Dict:
        if config.get("_pd_kv_transfer_params") is not None:
            raise NotImplementedError(
                "Forced tool choice is not supported for P/D models"
            )
        # The tool-call array is the only decoding constraint vLLM may receive.
        # A user guided_* option would replace it or make vLLM reject the
        # request. response_format applies only to text replies and is
        # replaced by prepare_forced_tools.
        conflicts = active_guided_constraints(config)
        if conflicts:
            raise ValueError(
                "Forced tool choice cannot be combined with " + ", ".join(conflicts)
            )
        # GLM-5.3 and GLM-5.4 always start with reasoning. DeepSeek defaults to no
        # thinking for forced calls unless an explicit control requests it.
        parser = getattr(self, "reasoning_parser", None)
        family = self._model_family_name()
        context = (
            ChatModelMixin._get_chat_template_kwargs_from_generate_config(
                config, parser if family == "Hy4" else None
            )
            or {}
        )
        effort = context.get("reasoning_effort")
        thinking = context.get("enable_thinking", context.get("thinking"))
        if thinking is None and effort is not None:
            thinking = getattr(parser, "enable_thinking", False)
        enabled = family in ("glm-5.3", "glm-5.4") or (
            thinking is True and effort != "none"
        )
        # The tool-call schema is applied after reasoning ends. Reject missing
        # markers before opening a stream instead of silently dropping thinking.
        if enabled and (
            not parser or not parser.reasoning_start_tag or not parser.reasoning_end_tag
        ):
            raise NotImplementedError(
                "Forced tool choice with thinking requires reasoning boundary markers"
            )
        config = {
            **config,
            "chat_template_kwargs": {
                **context,
                "enable_thinking": enabled,
                "thinking": enabled,
            },
        }
        if self._model_family_name() == "Hy4":
            validate_hy4_forced_tools(config)
        else:
            validate_forced_tool_choice(config)
        self._validate_forced_tools(config)
        if enabled:
            # Defer the tool-call grammar until the reasoning block closes,
            # both when counting the prompt and when generating the answer.
            config["_structured_reasoning"] = True
        return config

    def prepare_reasoning_request(self, config: Dict) -> Dict:
        config = super().prepare_reasoning_request(config)
        if self._uses_openai_forced_tools(config):
            config = self._prepare_openai_forced_tool_config(config)
        else:
            self._prepare_openai_json_thinking(dict(config), anthropic=False)
        return config

    async def _close_reasoning_input(
        self, prompt: Union[str, Dict[str, Any]]
    ) -> Union[str, Dict[str, Any]]:
        parser = self.reasoning_parser
        if isinstance(prompt, str):
            return ChatModelMixin._close_reasoning_prompt(prompt, parser)
        if "prompt_token_ids" not in prompt:
            return {
                **prompt,
                "prompt": ChatModelMixin._close_reasoning_prompt(
                    prompt["prompt"], parser
                ),
            }
        if not parser or not parser.reasoning_end_tag:
            return prompt
        # Native tokenizers distinguish control tokens from literal user text
        # with the same spelling.
        tokenizer = await self._get_tokenizer(None)
        end = tokenizer.convert_tokens_to_ids(parser.reasoning_end_tag)
        ids = prompt["prompt_token_ids"]
        return prompt if ids[-1] == end else {**prompt, "prompt_token_ids": [*ids, end]}

    def _prepare_structured_reasoning_prompt(
        self, prompt: Union[str, dict], config: Dict, context: Dict
    ) -> Union[str, dict]:
        parser = getattr(self, "reasoning_parser", None)
        if (
            not (
                config.get("_anthropic_request") or config.get("_structured_reasoning")
            )
            or (config.get("response_format") or {}).get("type")
            not in {"json_schema", "json_object"}
            or not context.get("enable_thinking")
            or not parser
            or not parser.reasoning_start_tag
            or not parser.reasoning_end_tag
        ):
            return prompt
        if isinstance(prompt, dict) and "prompt_token_ids" in prompt:
            # The native tokenizer already opens the reasoning block.
            return prompt
        if hy4_prompt_is_closed(prompt, parser):
            return prompt
        text = prompt["prompt"] if isinstance(prompt, dict) else prompt
        if text.rfind(parser.reasoning_start_tag) <= text.rfind(
            parser.reasoning_end_tag
        ):
            # Hybrid templates can replay closed reasoning in history without
            # opening this generation. Keep its grammar disabled until thinking ends.
            text += parser.reasoning_start_tag + "\n"
            return {**prompt, "prompt": text} if isinstance(prompt, dict) else text
        return prompt

    async def async_prepare_anthropic_request(self, messages: List[Dict], config: Dict):
        if is_muse_family(getattr(self, "model_family", None)):
            config = muse_anthropic_config(config)
        self._validate_forced_tools(config)
        self._apply_thinking_budget(dict(config))
        prepared = super().prepare_anthropic_request(messages, config)
        prepared_config = prepared["generate_config"]
        has_media = any(
            self._count_multimodal_items(prepared["messages"], item_type)
            for item_type in ("image", "video", "audio")
        )
        if has_media:
            preflight = await self.async_preflight_multimodal_request(
                prepared["messages"], prepared_config
            )
            effective_max_tokens = preflight.get("effective_max_tokens")
            if effective_max_tokens is not None:
                prepared_config["max_tokens"] = effective_max_tokens
            if preflight.get("input_tokens") is not None:
                prepared["input_tokens"] = preflight["input_tokens"]
                return prepared
        try:
            prepared["input_tokens"] = await self.async_count_tokens(
                prepared["messages"], prepared_config
            )
        except NotImplementedError:
            pass
        return prepared

    def _apply_thinking_budget(self, config: Dict) -> None:
        if (config.get("_pd_kv_transfer_params") or {}).get("do_remote_decode"):
            # Prefill uses the same prompt but generates only a handoff token.
            config.pop("thinking_token_budget", None)
            return
        parser = getattr(self, "reasoning_parser", None)
        context = (
            ChatModelMixin._get_chat_template_kwargs_from_generate_config(
                config, parser
            )
            or {}
        )
        budget = context.get("thinking_budget")
        # 0 is a template-level budget (Seed-OSS), never an engine budget.
        if not budget or not context.get("enable_thinking"):
            return
        if parser is None or not (
            parser.reasoning_start_tag or parser.reasoning_end_tag
        ):
            return
        from vllm import SamplingParams

        reasoning = getattr(
            getattr(getattr(self, "_engine", None), "vllm_config", None),
            "reasoning_config",
            None,
        )
        if (
            "thinking_token_budget" not in inspect.signature(SamplingParams).parameters
            or parser is None
            or reasoning is None
            or getattr(reasoning, "reasoning_start_str", None)
            != parser.reasoning_start_tag
            or getattr(reasoning, "reasoning_end_str", None) != parser.reasoning_end_tag
        ):
            raise NotImplementedError(
                "vLLM thinking budgets require native thinking_token_budget support "
                "and reasoning boundaries matching the Xinference parser"
            )
        config["thinking_token_budget"] = budget

    def _publishes_xavier_routing_prefixes(self) -> bool:
        # Ordinary Xavier snapshots use a different directory. A block tracker
        # alone does not mean that it receives token-prefix fingerprints.
        engine = getattr(self, "_engine", None)
        transfer = getattr(
            getattr(engine, "vllm_config", None), "kv_transfer_config", None
        )
        return getattr(transfer, "kv_connector", None) in (
            "XavierHybridGPUConnector",
            "XavierHybridTieredConnector",
        )

    async def get_chat_routing_tokens(
        self, messages: List[Dict], config: Dict
    ) -> Optional[List[int]]:
        if not self._publishes_xavier_routing_prefixes():
            return None
        if (
            self._uses_openai_forced_tools(config)
            or config.get("lora_name")
            or config.get("add_special_tokens") is False
            or config.get("truncate_prompt_tokens") is not None
            or config.get("prompt_logprobs") is not None
            or any(
                isinstance(message.get("content"), list)
                and any(
                    not isinstance(part, dict) or part.get("type") != "text"
                    for part in message["content"]
                )
                for message in messages
            )
        ):
            return None
        prepare_inputs = getattr(self, "_prepare_chat_inputs", None)
        if prepare_inputs is None:
            return None
        # Routing sees the request before REST normalizes its reasoning controls.
        # Apply the loaded model's rules so we hash the generation prompt.
        config = (
            self.prepare_reasoning_request(config)
            if has_reasoning_controls(config)
            else copy.deepcopy(config)
        )
        self._prepare_openai_json_thinking(config, anthropic=False)
        self._normalize_tool_choice_for_prompt(config)
        prompt, _, context, config = await prepare_inputs(
            copy.deepcopy(messages), config
        )
        prompt = self._prepare_structured_reasoning_prompt(
            prompt, config or {}, context
        )
        if isinstance(prompt, dict) and prompt.get("multi_modal_data"):
            return None
        tokenizer = await self._get_tokenizer(None)
        # Text input is tokenized by EngineCore with default special-token
        # handling when an explicit generation budget is supplied.
        tokens = await self._gen_tokens_prompt(tokenizer, prompt, {})
        return tokens["prompt_token_ids"]

    async def async_count_tokens(
        self, messages: List[Dict], config: Optional[Dict] = None
    ) -> int:
        prepare_inputs = getattr(self, "_prepare_chat_inputs", None)
        if prepare_inputs is None:
            raise NotImplementedError(
                "This vLLM model does not expose chat token counting"
            )
        config = copy.deepcopy(config or {})
        messages = copy.deepcopy(messages)
        # Count the same constrained prompt that async_chat sends to the engine.
        anthropic = config.pop("_anthropic_request", False)
        if is_forced_tool_choice(config):
            if anthropic:
                messages, config, _ = prepare_forced_tools(messages, config)
            elif self._uses_openai_forced_tools(config):
                config = self._prepare_openai_forced_tool_config(config)
                messages, config, _ = prepare_forced_tools(messages, config)
            else:
                validate_forced_tool_choice(config)
        config = config or {}
        self._prepare_openai_json_thinking(config, anthropic)
        config.pop("parallel_tool_calls", None)
        self._normalize_tool_choice_for_prompt(config)
        prompt, _tools, context, config = await prepare_inputs(messages, config)
        config = config or {}
        if anthropic:
            config["_anthropic_request"] = True
        prompt = self._prepare_structured_reasoning_prompt(prompt, config, context)
        lora = self._get_lora_request(config.get("lora_name"))
        tokenizer = await self._get_tokenizer(lora)
        engine_prompt = await self._gen_tokens_prompt(tokenizer, prompt, config)
        capture = inference_diagnostics.mm_preflight.get()
        if (
            capture is not None
            and inference_diagnostics.MM_ADMISSION
            and lora is None
            and isinstance(prompt, dict)
            and isinstance(prompt.get("prompt"), str)
            and "prompt_token_ids" not in prompt
            and engine_prompt.get("multi_modal_data")
            and getattr(
                getattr(getattr(self, "_prefill", None), "policy", None),
                "mm_reuse_token_ids",
                None,
            )
        ):
            from . import mm_shadow

            mm_shadow.remember_ids(
                self,
                capture,
                prompt["prompt"],
                engine_prompt["prompt_token_ids"],
                tokenizer,
                config,
            )
        return await self._count_prompt_tokens(engine_prompt, lora)

    @staticmethod
    def _normalize_tool_choice_for_prompt(config: Dict[str, Any]) -> None:
        """Match generation-time tool selection before rendering a prompt."""
        choice = config.pop("tool_choice", None)
        if choice == "none":
            config.pop("tools", None)

    async def _count_prompt_tokens(
        self, engine_prompt: Dict[str, Any], lora: Any = None
    ) -> int:
        """Count expanded media tokens without changing the engine media cache."""
        if engine_prompt.get("multi_modal_data"):
            base_input_tokens = len(engine_prompt["prompt_token_ids"])
            max_model_len = normalize_runtime_positive_int(
                getattr(self, "_context_length", None)
            )
            if max_model_len is not None and base_input_tokens >= max_model_len:
                logger.debug(
                    "Base multimodal prompt exhausts the model context: "
                    "input_tokens=%s max_model_len=%s",
                    base_input_tokens,
                    max_model_len,
                )
                raise ContextLengthExceeded(
                    f"Multimodal input uses {base_input_tokens} tokens, leaving "
                    f"no output capacity within max_model_len={max_model_len}",
                    input_tokens=base_input_tokens,
                    max_model_len=max_model_len,
                    stage="base_prompt_budget",
                    diagnostic_code="BASE_PROMPT_EXHAUSTS_CONTEXT",
                )
            processor = getattr(self._engine, "input_processor", None)
            renderer = getattr(processor, "renderer", None)
            mm_processor = getattr(renderer, "mm_processor", None)
            if processor is None or renderer is None or mm_processor is None:
                raise NotImplementedError(
                    "This vLLM version does not expose multimodal token counting"
                )
            from vllm import SamplingParams

            # Counting must not mark media as sent to EngineCore: a subsequent
            # generation would otherwise send only a cache hash whose data was
            # never delivered. Use a cache-free processor copy for this request.
            processor = copy.copy(processor)
            processor.renderer = copy.copy(renderer)
            processor.renderer.mm_processor = copy.copy(mm_processor)
            processor.renderer.mm_processor.cache = None
            processor.renderer._mm_cache_stats = None
            # Newer vLLM renderers pass their own sender cache into
            # MMProcessorInputs instead of reading mm_processor.cache, so the
            # copied renderer must not share it either.
            for cache_name in ("_mm_processor_cache", "_mm_processor_only_cache"):
                if hasattr(renderer, cache_name):
                    setattr(processor.renderer, cache_name, None)
            preprocessor = getattr(processor, "input_preprocessor", None)
            if preprocessor is not None:
                processor.input_preprocessor = copy.copy(preprocessor)
                processor.input_preprocessor.renderer = processor.renderer
            assert self._engine is not None
            tasks = await self._engine.get_supported_tasks()
            processed = await asyncio.to_thread(
                processor.process_inputs,
                f"count-{uuid.uuid4().hex}",
                engine_prompt,
                SamplingParams(max_tokens=1),
                supported_tasks=tasks,
                lora_request=lora,
            )
            capture = inference_diagnostics.mm_preflight.get()
            if capture is not None:
                from . import mm_shadow

                mm_shadow.capture(capture, processed, engine_prompt)
            return len(processed.prompt_token_ids)
        return len(engine_prompt["prompt_token_ids"])

    @staticmethod
    def _count_multimodal_items(messages: List[Dict], item_type: str) -> int:
        count = 0
        keys = {item_type, f"{item_type}_url"}
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in keys or any(key in part for key in keys):
                    count += 1
        return count

    def _compat_multimodal_limits(self) -> Dict[str, int]:
        abilities = set(
            getattr(getattr(self, "model_family", None), "model_ability", []) or []
        )
        if "omni" in abilities:
            return {"image": 2, "video": 2, "audio": 2}
        limits: Dict[str, int] = {}
        if "vision" in abilities:
            limits.update({"image": 2, "video": 2})
        if "audio" in abilities:
            limits["audio"] = 2
        return limits

    @staticmethod
    def _enforce_multimodal_limits(
        messages: List[Dict], limits: Optional[Dict[str, int]]
    ) -> None:
        for item_type, limit in (limits or {}).items():
            if type(limit) is not int or limit < 0:
                continue
            count = VLLMModel._count_multimodal_items(messages, item_type)
            if count > limit:
                raise ValueError(
                    f"At most {limit} {item_type}(s) may be provided in one prompt; "
                    f"received {count}."
                )

    async def async_preflight_multimodal_request(
        self, messages: List[Dict], config: Optional[Dict] = None
    ) -> VLLMMultimodalPreflightResult:
        """Validate one multimodal request against this loaded engine instance."""
        explicit_limits = getattr(self, "_explicit_limit_mm_per_prompt", None)
        self._enforce_multimodal_limits(messages, explicit_limits)

        max_model_len = normalize_runtime_positive_int(
            getattr(self, "_context_length", None)
        )
        if max_model_len is None:
            if explicit_limits is not None:
                return {
                    "mode": "explicit_limit",
                    "limits": dict(explicit_limits),
                    "input_tokens": None,
                    "max_model_len": None,
                    "effective_max_tokens": None,
                }
            limits = self._compat_multimodal_limits()
            self._enforce_multimodal_limits(messages, limits)
            return {
                "mode": "compat_fallback",
                "limits": limits,
                "input_tokens": None,
                "max_model_len": None,
                "effective_max_tokens": None,
            }

        context_error: Optional[ContextLengthExceeded] = None
        try:
            capture = inference_diagnostics.mm_preflight.get()
            policy = getattr(getattr(self, "_prefill", None), "policy", None)
            if (
                capture is not None
                and inference_diagnostics.MM_ADMISSION
                and getattr(policy, "mm_share_preflight", None)
                and self.model_family.has_architecture("DeepseekV41ForCausalLM")
                and not getattr(self.model_family, "chat_template", None)
            ):
                from . import mm_preflight

                input_tokens = await mm_preflight.count(self, messages, config, capture)
            else:
                input_tokens = await self.async_count_tokens(messages, config)
        except NotImplementedError:
            if explicit_limits is not None:
                return {
                    "mode": "explicit_limit",
                    "limits": dict(explicit_limits),
                    "input_tokens": None,
                    "max_model_len": max_model_len,
                    "effective_max_tokens": None,
                }
            limits = self._compat_multimodal_limits()
            self._enforce_multimodal_limits(messages, limits)
            return {
                "mode": "compat_fallback",
                "limits": limits,
                "input_tokens": None,
                "max_model_len": max_model_len,
                "effective_max_tokens": None,
            }
        except Exception as exc:
            parsed = classify_vllm_context_error(exc, max_model_len)
            if parsed is None:
                raise
            input_tokens, rejected_max_model_len = parsed
            logger.debug(
                "vLLM rejected an overlong multimodal prompt during preflight: "
                "input_tokens=%s max_model_len=%s",
                input_tokens,
                rejected_max_model_len,
            )
            context_error = ContextLengthExceeded(
                f"Multimodal input uses {input_tokens} tokens, leaving no output "
                f"capacity within max_model_len={rejected_max_model_len}",
                input_tokens=input_tokens,
                max_model_len=rejected_max_model_len,
                stage="multimodal_process",
                diagnostic_code="VLLM_PROMPT_LENGTH_REJECTED",
            )

        # Raise outside the vLLM exception handler so no optional-engine
        # exception remains attached to the actor-serialized exception chain.
        if context_error is not None:
            raise context_error from None

        remaining = max_model_len - input_tokens
        if remaining <= 0:
            raise ContextLengthExceeded(
                f"Multimodal input uses {input_tokens} tokens, leaving no output "
                f"capacity within max_model_len={max_model_len}",
                input_tokens=input_tokens,
                max_model_len=max_model_len,
                stage="expanded_prompt_budget",
                diagnostic_code="EXPANDED_PROMPT_EXHAUSTS_CONTEXT",
            )
        requested_max_tokens = (config or {}).get("max_tokens")
        effective_max_tokens = (
            min(requested_max_tokens, remaining)
            if type(requested_max_tokens) is int and requested_max_tokens > 0
            else remaining
        )
        result: VLLMMultimodalPreflightResult = {
            "mode": ("explicit_limit" if explicit_limits is not None else "adaptive"),
            "limits": (dict(explicit_limits) if explicit_limits is not None else None),
            "input_tokens": input_tokens,
            "max_model_len": max_model_len,
            "effective_max_tokens": effective_max_tokens,
        }

        capture = inference_diagnostics.mm_preflight.get()
        if capture:
            from . import mm_shadow

            handle = mm_shadow.store(self, capture, messages, config or {})
            if handle:
                result["_mm_shadow_handle"] = handle
        return result

    def supports_decision(self) -> bool:
        from vllm import SamplingParams

        config = getattr(self._engine, "model_config", None)
        return (
            "decision" in self.model_family.model_ability
            and self._engine is not None
            and not getattr(config, "skip_tokenizer_init", False)
            and "logprob_token_ids" in getattr(SamplingParams, "__struct_fields__", ())
            and getattr(config, "logprobs_mode", "raw_logprobs")
            in ("raw_logprobs", "processed_logprobs")
        )

    async def async_decision(self, payload: Dict, request_id: str) -> Dict:
        from vllm import SamplingParams

        from ..decision import DecisionRequest, run_decision

        if not self.supports_decision():
            raise NotImplementedError(
                "Decision requires a supported LLM and vLLM targeted token log probabilities"
            )
        tokenizer = await self._get_tokenizer(None)

        def generate(prompt: Dict, label_ids: List[int]):
            params = SamplingParams(
                max_tokens=1, temperature=0, logprob_token_ids=label_ids
            )
            assert self._engine is not None
            # Questions run sequentially. The previous engine request has
            # completed before the next one takes over this request ID.
            return self._track_engine_request(
                request_id, self._engine.generate(prompt, params, request_id)
            )

        return await run_decision(
            DecisionRequest.model_validate(payload),
            tokenizer,
            request_id,
            generate,
            chat_template=self.model_family.chat_template,
            context_length=normalize_runtime_positive_int(
                getattr(
                    getattr(self._engine, "model_config", None), "max_model_len", None
                )
            )
            or normalize_runtime_positive_int(getattr(self, "_context_length", None)),
        )

    async def _forced_tool_chat(self, messages, config, request_id, *, anthropic=True):
        if anthropic:
            self._validate_forced_tools(config)
        else:
            config = self._prepare_openai_forced_tool_config(config)
        stream = config.get("stream", False)
        include_usage = (config.get("stream_options") or {}).get("include_usage", False)
        context = self._get_chat_template_kwargs_from_generate_config(config, self.reasoning_parser) or {}  # type: ignore[attr-defined]
        expose_reasoning = context.get(
            "reasoning_content",
            getattr(self.reasoning_parser, "reasoning_content", False),
        )
        config = {
            **config,
            "chat_template_kwargs": {**context, "reasoning_content": True},
        }
        messages, config, validators = prepare_forced_tools(messages, config)
        if anthropic:
            config["_anthropic_request"] = True
        config["stream"] = False
        completion = await self.async_chat(messages, config, request_id=request_id)  # type: ignore[attr-defined]
        completion = convert_forced_completion(completion, validators)
        if self.reasoning_parser and not expose_reasoning:
            self._remove_reasoning_content(completion)
        if stream:
            return stream_forced_completion(completion, include_usage)
        return completion

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        model_config: Optional[VLLMModelConfig],
        peft_model: Optional[List[LoRA]] = None,
    ):
        super().__init__(model_uid, model_family, model_path)
        from ..prefill import PrefillAdmission, PrefillPolicy

        model_config = model_config.copy() if model_config else VLLMModelConfig()
        self._model_config = model_config
        # Older saved launches may still contain the retired option.
        cast(dict, model_config).pop("enable_kv_cache_handoff", None)
        self._kv_handoff = False
        self._kv_pool = None
        self._kv_source = None
        self._kv_target = None
        self._kv_generation = None
        raw_policy = cast(dict, model_config).pop("prefill_admission", None)
        if isinstance(raw_policy, str):
            raw_policy = json.loads(raw_policy)
        self._automatic_prefill = raw_policy is None
        self._prefill = (
            None
            if raw_policy is False
            else PrefillAdmission(
                (
                    PrefillPolicy()
                    if raw_policy is None or raw_policy is True
                    else PrefillPolicy.parse(raw_policy)
                ),
                pressure=self._prefill_pressure,
            )
        )
        self._engine = None
        self._active_request_ids: Set[str] = set()
        self.lora_modules = peft_model
        self.lora_requests: List[Any] = []
        self._xavier_config = cast(Dict[str, Any], model_config or {}).pop(
            "_xavier_cache_config", None
        )
        self._nixl_config = cast(Dict[str, Any], model_config or {}).pop(
            "_nixl_config", None
        )
        self._check_prefill_role(self._xavier_config)
        self._context_length: Optional[int] = None
        self._explicit_limit_mm_per_prompt: Optional[Dict[str, int]] = None
        # distributed inference
        self._device_count = None
        self._xinference_vllm_executor_backend = model_config.pop(  # type: ignore
            "xinference_vllm_executor_backend", None
        )
        self._address = model_config.pop("address", None)  # type: ignore
        self._n_worker = model_config.pop("n_worker", 1)  # type: ignore
        self._shard = model_config.pop("shard", 0)  # type: ignore
        self._driver_info = model_config.pop("driver_info", None)  # type: ignore
        self._loading_thread: Optional[threading.Thread] = None
        self._loading_error = None
        self._check_health_task = None
        self._log_stats_future: Optional[Future[None]] = None
        # variables used for distributed inference and multiple GPUs
        self._pool_addresses = None
        self._worker_addresses: Optional[Dict[int, List[str]]] = None
        self._all_worker_ready: Optional[threading.Event] = None
        # used to call async
        self._loop = None
        self._init_weight_cache(model_config or {})
        if raw_policy is not None:
            # Replacement generations reconstruct the wrapper from this snapshot.
            self._reload_config["prefill_admission"] = copy.deepcopy(raw_policy)
        if getattr(
            self, "_weight_cache_option", False
        ) is None and model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            # The supported vLLM build rejects Xinference's IPC loader mode.
            self._weight_cache_option = False

    def enable_engine_load_reporting(self) -> None:
        if self._nixl_config is not None or (
            self._xavier_config is not None
            and not uses_replica_handoff(self._xavier_config)
        ):
            raise ValueError("vLLM replica autoscaling requires ordinary replicas")
        self._autoscaling_abort_at = 0.0
        self._autoscaling_abort_confirmed_at = 0.0
        self._autoscaling_pending_aborts = 0
        self._autoscaling_abort_failed_at = 0.0

    _CACHE_HANDOFF_TIMEOUT = 120.0
    _CACHE_HANDOFF_RESUME_GRACE = 5.0
    _CACHE_HANDOFF_REPLY_GRACE = 5.0

    def _exit_unsettled_cache_handoff(self) -> NoReturn:
        import psutil

        logger.exception("Replica KV handoff did not settle; restarting the replica")
        # A cancelled frontend RPC cannot cancel a worker's copy. Stop this
        # model subpool's local EngineCore and ranks before triggering recovery.
        try:
            for child in reversed(psutil.Process().children(recursive=True)):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    logger.warning("Could not stop replica child %d", child.pid)
        finally:
            os._exit(1)

    async def preserve_replica_prefix_cache(self, lease: str) -> None:
        from pathlib import Path

        engine = self._engine
        marker_path = (self._xavier_config or {}).get("scale_in_path")
        if engine is None or marker_path is None:
            raise RuntimeError("Replica has no running Xavier handoff engine")
        marker = Path(marker_path)
        deadline = time.monotonic() + self._CACHE_HANDOFF_TIMEOUT
        pause_deadline = deadline - self._CACHE_HANDOFF_RESUME_GRACE
        copy_deadline = pause_deadline - self._CACHE_HANDOFF_REPLY_GRACE

        async def pause():
            await asyncio.wait_for(
                engine.pause_generation(mode="wait", clear_cache=False),
                timeout=max(0.0, pause_deadline - time.monotonic()),
            )

        async def handoff():
            try:
                # First complete any existing offload jobs. The second pause
                # dispatches the explicit handoff with the GPU pool quiescent.
                await pause()
                marker.write_text(json.dumps([lease, copy_deadline]))
                # A completed copy says nothing about the following rank
                # barrier. Any pause error can leave untagged replies queued.
                await pause()
                result = json.loads(marker.read_text())
                if not isinstance(result, dict) or result.get("lease") != lease:
                    raise RuntimeError("vLLM did not run the replica KV handoff")
                export_error = result["error"]
                marker.unlink()
                await asyncio.wait_for(
                    engine.resume_generation(),
                    timeout=max(0.0, deadline - time.monotonic()),
                )
            except (Exception, asyncio.CancelledError):
                with contextlib.suppress(OSError):
                    marker.unlink(missing_ok=True)
                self._exit_unsettled_cache_handoff()
            if export_error is not None:
                raise RuntimeError(export_error)

        await finish_before_cancelling(handoff())

    async def get_engine_load(self) -> Optional[EngineLoad]:
        engine = self._engine
        stats = self.__dict__.get("_scheduler_stats", {})
        if engine is None or len(stats) != 1 or self._autoscaling_pending_aborts:
            return None
        load = next(iter(stats.values()))
        # An abort submission error requires a later scheduler idle sample.
        if (
            self._autoscaling_abort_at > self._autoscaling_abort_confirmed_at
            and load.last_idle_at >= self._autoscaling_abort_failed_at
            and not self._active_request_ids
            and (
                load.updated_at < self._autoscaling_abort_at
                or load.waiting
                or load.running
            )
        ):
            await self._confirm_aborted_engine_idle()
        if self._engine is not engine or self._autoscaling_pending_aborts:
            return None
        if load.updated_at < self._autoscaling_abort_at and (
            self._autoscaling_abort_confirmed_at < self._autoscaling_abort_at
        ):
            return None
        if (
            load.last_idle_at < self._autoscaling_abort_failed_at
            and not load.waiting
            and not load.running
        ):
            return None
        active = len(self._active_request_ids)
        if load.updated_at < self._autoscaling_abort_confirmed_at:
            return EngineLoad(running=active)
        return EngineLoad(
            load.waiting,
            load.backlog_age(time.monotonic()),
            max(load.running, active - load.waiting),
        )

    def supports_chat_priority(self) -> bool:
        return (
            VLLM_VERSION is not None
            and VLLM_VERSION >= MIN_VLLM_REQUEST_PRIORITY_VERSION
            and (self._model_config or {}).get("scheduling_policy") == "priority"
        )

    def supports_agent_cache_lifecycle(self) -> bool:
        config = self._xavier_config or {}
        model_config = getattr(self._engine, "model_config", None)
        if not getattr(model_config, "is_hybrid", False):
            # The ordinary connector retains scheduler block IDs, shared by
            # all tensor and pipeline ranks. It needs vLLM's manager binding.
            return bool(
                self._engine is not None
                and config.get("block_tracker_uid")
                and config.get("role", "hybrid") == "hybrid"
                and config.get("gpu_cache_bytes") in (None, 0)
                and not config.get("shared_prefix")
                and not config.get("heterogeneous")
                and (getattr(self, "_model_config", None) or {}).get(
                    "enable_prefix_caching"
                )
                is not False
                and getattr(
                    getattr(
                        getattr(self._engine, "vllm_config", None), "cache_config", None
                    ),
                    "enable_prefix_caching",
                    True,
                )
                and VLLM_VERSION is not None
                and VLLM_VERSION >= version.parse("0.34.0")
            )
        return bool(
            (
                config.get("cpu_prefix_cache")
                or (
                    config.get("gpu_cache_bytes") == 0
                    and config.get("block_tracker_uid")
                )
            )
            and config.get("role", "hybrid") == "hybrid"
            and getattr(model_config, "is_hybrid", False)
            and VLLM_VERSION is not None
            and VLLM_VERSION >= version.parse("0.32.0")
        )

    def get_max_concurrent_requests(self) -> Optional[int]:
        """Expose configured sequence capacity as an advisory routing limit."""
        config = self._model_config or {}
        capacity = config.get("max_num_seqs")
        if type(capacity) is not int or capacity <= 0:
            return None
        parallel_size = config.get("data_parallel_size", 1)
        if (
            config.get("data_parallel_external_lb")
            or config.get("data_parallel_rank") is not None
        ):
            # An external-LB client serves only its own rank.
            parallel_size = 1
        elif config.get("data_parallel_hybrid_lb"):
            parallel_size = config.get("data_parallel_size_local")
        if type(parallel_size) is not int or parallel_size <= 0:
            return None
        return capacity * parallel_size

    def _check_prefill_role(self, value: Optional[Dict]) -> None:
        if getattr(self, "_prefill", None) is not None and (
            getattr(self, "_nixl_config", None) is not None
            or (value or {}).get("role") in ("prefill", "decode")
        ):
            if not self._automatic_prefill:
                raise ValueError("prefill_admission requires ordinary replicas")
            self._prefill = None

    def set_xavier_config(self, value: Optional[Dict]):
        self._check_prefill_role(value)
        if (
            value is None
            and self._xavier_config
            and (
                self._xavier_config.get("heterogeneous")
                or self._xavier_config.get("shared_prefix")
            )
        ):
            return
        self._xavier_config = value  # type: ignore

    def set_worker_addresses(self, shard: int, worker_addresses: List[str]):
        assert self._worker_addresses is not None
        self._worker_addresses[shard] = worker_addresses
        if (
            self._all_worker_ready is not None
            and len(self._worker_addresses) == self._n_worker
        ):
            self._all_worker_ready.set()

    @property
    def driver_info(self) -> Optional[dict]:
        return self._driver_info

    def _get_xinference_executor_backend(self) -> str:
        backend = self._xinference_vllm_executor_backend
        if backend is None:
            backend = os.getenv("XINFERENCE_VLLM_EXECUTOR_BACKEND", "auto")
        backend = str(backend).strip().lower()
        if backend not in {"auto", "native_mp", "xoscar"}:
            raise ValueError(
                "Xinference vLLM executor backend must be one of "
                "'auto', 'native_mp', or 'xoscar'; "
                f"got {backend!r}"
            )
        return backend

    def _get_allocated_device_count(self) -> int:
        accelerators = getattr(self.model_family, "accelerators", None)
        if accelerators:
            return len(accelerators)

        if self._device_count is not None:
            return self._device_count

        configured_tp = (self._model_config or {}).get("tensor_parallel_size")
        configured_pp = (self._model_config or {}).get("pipeline_parallel_size")
        if configured_tp is not None or configured_pp is not None:
            return int(configured_tp or 1) * int(configured_pp or 1)

        return self._get_cuda_count()

    def _native_mp_route(self) -> Tuple[bool, str]:
        backend = self._get_xinference_executor_backend()
        replica_handoff = uses_replica_handoff(self._xavier_config)
        if backend == "xoscar":
            if replica_handoff:
                raise ValueError("Xavier handoff requires the native vLLM executor")
            if self._enable_weight_cache:
                raise ValueError("Weight caching requires the native vLLM executor")
            return False, "explicit xoscar backend"

        if self._n_worker != 1:
            if backend == "native_mp":
                raise ValueError(
                    "native_mp only supports n_worker=1; "
                    "use xoscar for multi-worker deployment"
                )
            return False, "n_worker is not 1"

        if (
            self._xavier_config is not None
            and not replica_handoff
            and not getattr(self, "_kv_handoff", False)
        ):
            if backend == "native_mp":
                raise ValueError("native_mp is not supported with Xavier")
            return False, "Xavier is enabled"

        device_count = self._get_allocated_device_count()
        if device_count <= 1:
            if backend == "native_mp":
                raise ValueError("native_mp requires more than one allocated GPU")
            return False, "allocated GPU count is not greater than 1"

        if VLLM_VERSION is None:
            if backend == "native_mp":
                raise ValueError(
                    "Cannot select native_mp because vLLM version is unavailable "
                    "in the model environment"
                )
            return False, "vLLM version is unavailable"

        if not self._is_vllm_v1():
            if backend == "native_mp":
                raise ValueError("native_mp requires vLLM V1")
            return False, "vLLM V1 is not enabled"

        min_version = version.parse("0.28.0")
        if VLLM_VERSION < min_version:
            if backend == "native_mp":
                raise ValueError("native_mp requires vLLM >= " f"{min_version}")
            return False, f"vLLM version is lower than {min_version}"

        if backend == "native_mp":
            self._get_native_mp_parallelism()
            return True, "explicit native_mp backend"
        if replica_handoff:
            self._get_native_mp_parallelism()
            return True, "deployment-scoped Xavier cache"
        if self._enable_weight_cache:
            self._get_native_mp_parallelism()
            return True, "persistent GPU weight cache"
        if self.model_family.has_architecture(
            QWEN4_MOE_ARCHITECTURE
        ) or self.model_family.has_architecture("Qwen4ExpForConditionalGeneration"):
            self._get_native_mp_parallelism()
            return True, "Qwen4 single-worker multi-GPU auto route"
        return False, "auto route is limited to Qwen4 architectures"

    def _use_native_mp_executor(self) -> bool:
        use_native_mp, _ = self._native_mp_route()
        return use_native_mp

    def _get_native_mp_parallelism(self) -> Tuple[int, int]:
        device_count = self._get_allocated_device_count()
        model_config = self._model_config or {}
        configured_tp = model_config.get("tensor_parallel_size")
        configured_pp = model_config.get("pipeline_parallel_size")
        tensor_parallel_size = int(
            device_count if configured_tp is None else configured_tp
        )
        pipeline_parallel_size = int(1 if configured_pp is None else configured_pp)
        if tensor_parallel_size <= 0 or pipeline_parallel_size <= 0:
            raise ValueError(
                "native_mp tensor_parallel_size and pipeline_parallel_size "
                "must both be positive integers"
            )
        # The launcher assigns a distinct GPU to each rank. Sharing a GPU
        # requires an explicit rank-to-device map and NCCL multi-rank support.
        if tensor_parallel_size * pipeline_parallel_size != device_count:
            raise ValueError(
                "native_mp requires tensor_parallel_size * "
                "pipeline_parallel_size to equal the allocated GPU count; "
                f"got TP={tensor_parallel_size}, PP={pipeline_parallel_size}, "
                f"allocated_gpu_count={device_count}"
            )
        return tensor_parallel_size, pipeline_parallel_size

    def _has_unsupported_kv_layout(self) -> bool:
        # The rank probe remains authoritative. Skip shared storage when
        # checkpoint metadata already rules out the supported attention groups.
        config = self._model_config
        path = cast(Optional[str], config.get("hf_config_path") or self.model_path)
        saved = _read_checkpoint_config(self.model_family, "vllm", path)
        # A Hub ID or a non-HF directory can be valid for vLLM but unreadable
        # here. Leave unknown layouts with the native allocator.
        if not isinstance(saved, dict) or (config.get("hf_config_path") and not saved):
            return True
        overrides = self.parse_str_field_to_dict(
            config.get("hf_overrides"), "hf_overrides"
        )
        text = saved.get("text_config") or saved
        nested = overrides.get("text_config", {})
        if not isinstance(text, dict) or not isinstance(nested, dict):
            return True
        # A saved constructor flag can clear the window (e.g. Qwen2).
        # vLLM applies HF overrides after construction, so setting that flag
        # alone cannot clear an existing Mistral window.
        if text.get("use_sliding_window") is False:
            text = dict(text, sliding_window=None)
        text = {**text, **overrides, **nested}
        architectures = (
            text.get("architectures")
            or saved.get("architectures")
            or self.model_family.architectures
            or ()
        )
        if "DeepseekV41ForCausalLM" in architectures:
            return not (
                text.get("compress_ratios")
                and text.get("kv_source_layer_ids")
                and text.get("index_source_layer_ids")
                and text.get("index_topk")
                and text.get("sliding_window")
                and not config.get("disable_hybrid_kv_cache_manager")
            )
        if "GlmMoeDsaForCausalLM" in architectures:
            return not (
                self.model_family.model_name == "glm-5.3"
                and text.get("kv_lora_rank")
                and text.get("index_topk")
                and text.get("index_head_dim")
            )
        if (
            text.get("index_topk")
            or text.get("index_head_dim")
            or {
                "DeepseekV32ForCausalLM",
                "DeepseekV4ForCausalLM",
            }.intersection(architectures)
        ):
            return True
        layers = text.get("layer_types")
        if {"DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"}.intersection(
            architectures
        ):
            return not text.get("kv_lora_rank") or bool(
                layers or text.get("sliding_window")
            )
        if text.get("kv_lora_rank"):
            return True
        if layers and set(layers) == {"full_attention", "linear_attention"}:
            return (
                self._xavier_config is not None
                or not {
                    "Qwen3_5ForConditionalGeneration",
                    "Qwen3NextForCausalLM",
                }.intersection(architectures)
                or bool(config.get("disable_hybrid_kv_cache_manager"))
                or config.get("mamba_cache_mode") not in (None, "align")
            )
        if layers and all(layer == "full_attention" for layer in layers):
            return False
        if layers or "Gemma3ForCausalLM" in architectures:
            # Gemma 3 text checkpoints can generate layer_types at load time.
            mixed = (
                set(layers) == {"full_attention", "sliding_attention"}
                if layers
                else bool(text.get("sliding_window"))
            )
            return (
                not mixed
                or bool(config.get("disable_sliding_window"))
                or bool(config.get("disable_hybrid_kv_cache_manager"))
            )
        return bool(
            text.get("sliding_window")
            and config.get("disable_sliding_window") is not True
        )

    def _supports_xavier_kv_handoff(self) -> bool:
        # CPU snapshots live in the stable replica's TransferActor. Direct
        # GPU transports instead register mappings owned by a single engine.
        xavier = self._xavier_config
        return xavier is None or (
            xavier.get("role") == "hybrid"
            and self._get_allocated_device_count() > 1
            and bool(xavier.get("rank_address"))
            and not xavier["rank_address"].startswith("nixl://")
            and xavier.get("gpu_cache_bytes") is None
            and not xavier.get("cpu_prefix_cache")
            and not xavier.get("heterogeneous")
            and not xavier.get("shared_prefix")
            and not uses_replica_handoff(xavier)
        )

    def _resolve_weight_cache(self) -> None:
        if self._weight_cache is not None:
            return
        self._kv_handoff = False
        option = getattr(self, "_weight_cache_option", self._enable_weight_cache)
        if (
            option is not False
            # Weight-loader capability probes can run before model setup.
            and getattr(self, "model_family", None) is not None
            and self._supports_xavier_kv_handoff()
            and (
                not isinstance(self, VLLMMultiModel)
                or self.model_family.has_architecture("DeepseekV41ForCausalLM")
                or (
                    self._xavier_config is None
                    and self._model_config.get("language_model_only") is True
                    and self.model_family.model_name == "qwen3.5"
                )
            )
        ):
            import torch

            from .kv_handoff import configure

            # Check a copy before choosing the executor. Explicit engine
            # settings must survive an ordinary launch on an unsupported setup.
            try:
                configure(dict(getattr(self, "_model_config", {})), str(VLLM_VERSION))
            except ValueError as exc:
                logger.debug("Live KV handoff unavailable: %s", exc)
            else:
                self._kv_handoff = (
                    torch.cuda.is_available()
                    and not torch.version.hip
                    and not self._has_unsupported_kv_layout()
                )
        super()._resolve_weight_cache()
        self._kv_handoff = self._kv_handoff and self._enable_weight_cache

    @property
    def need_create_pools(self) -> bool:
        if getattr(self, "_weight_cache_option", False) is None:
            self._resolve_weight_cache()
        return not self._use_native_mp_executor()

    def set_pool_addresses(self, pool_addresses: List[str]):
        self._pool_addresses = pool_addresses  # type: ignore

    def get_pool_addresses(self) -> Optional[List[str]]:
        return self._pool_addresses

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        # loop will be passed into XinferenceDistributedExecutor,
        # to call aynsc method with asyncio.run_coroutine_threadsafe
        self._loop = loop  # type: ignore

    def get_limit_mm_per_prompt(self) -> Optional[Dict[str, int]]:
        """Return the effective multimodal item limits for request preflight."""
        explicit = self.get_explicit_limit_mm_per_prompt()
        if explicit is not None:
            return explicit
        return self._compat_multimodal_limits() or None

    def get_explicit_limit_mm_per_prompt(self) -> Optional[Dict[str, int]]:
        explicit = getattr(self, "_explicit_limit_mm_per_prompt", None)
        return dict(explicit) if explicit is not None else None

    def _is_vllm_v1(self) -> bool:
        """
        Check if vLLM v1 is being used.

        For vLLM >= 0.11.1: v1 is the default, no VLLM_USE_V1 env var needed
        For vLLM < 0.11.1: check VLLM_USE_V1 environment variable
        """
        from vllm import envs

        # For vLLM >= 0.11.1, v1 is default
        if VLLM_VERSION is not None and VLLM_VERSION > version.parse("0.11.0"):
            return True

        # For older versions, check the environment variable
        return envs.is_set("VLLM_USE_V1") and envs.VLLM_USE_V1

    def load(self):
        with dependency_import_guard("vllm"):
            import vllm
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine
            from vllm.lora.request import LoRARequest

        if not getattr(vllm, "__version__", None):
            raise ImportError(
                f"Module 'vllm' loaded from {getattr(vllm, '__file__', None)!r} "
                "has no __version__ value."
            )
        global VLLM_INSTALLED, VLLM_VERSION
        VLLM_INSTALLED = True
        VLLM_VERSION = _get_vllm_runtime_version(vllm.__version__)
        if hasattr(self, "_autoscaling_abort_at") and (
            VLLM_VERSION < version.parse("0.12.0") or is_vacc_available()
        ):
            raise ValueError("vLLM replica autoscaling requires vLLM V1 >= 0.12")
        if self.model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            error = _minicpm5_moe_vllm_error(self.model_family, allow_virtual_env=False)
            if error:
                raise ValueError(error)
        _init_guided_decoding_classes()
        # XINFERENCE_MODEL_UID is injected via the env= dict in
        # xinference.core.worker.WorkerActor._create_subpool so the sub-pool
        # and its vLLM descendants (EngineCore / GPU workers) inherit it. Do
        # NOT set os.environ here: load() runs in a worker thread under
        # concurrent launches, and os.environ.__setitem__ -> putenv is not
        # thread-safe; moreover the sub-pool was already forked by the time
        # this runs, so a main-process env mutation would never reach it.
        _update_vllm_supported_lists()

        from ..llm_family import LlamaCppLLMSpecV2

        if version.parse("0.3.1") <= VLLM_VERSION <= version.parse("0.3.3"):
            # from vllm v0.3.1 to v0.3.3, it uses cupy as NCCL backend
            # in which cupy will fork a process
            # only for xoscar >= 0.3.0, new process is allowed in subpool
            # besides, xinference set start method as forkserver for unix
            # we need to set it to fork to make cupy NCCL work
            multiprocessing.set_start_method("fork", force=True)

        self._device_count = self._get_cuda_count()
        if self._xavier_config and (
            self._xavier_config.get("heterogeneous")
            or self._xavier_config.get("shared_prefix")
        ):
            from .xavier.cross_engine import configure_cross_engine

            configure_cross_engine(
                self.model_path,
                self._model_config,
                self._xavier_config,
                tensor_parallel_size=self._device_count,
                pipeline_parallel_size=self._n_worker,
            )
        self._resolve_weight_cache()
        self._model_config = self._sanitize_model_config(self._model_config)
        if getattr(self, "_prefill", None) is not None and not isinstance(
            self, VLLMMultiModel
        ):
            from .prefill_config import configure_chunks

            configure_chunks(cast(dict, self._model_config), AsyncEngineArgs)
        reasoning_content = self._model_config.pop("reasoning_content")
        enable_thinking = self._model_config.pop("enable_thinking", False)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        parser = getattr(self, "reasoning_parser", None)
        if parser is not None:
            from ....constants import XINFERENCE_CACHE_DIR
            from .reasoning import (
                configure_structured_reasoning,
                configure_thinking_budget,
            )

            configure_thinking_budget(self._model_config, parser)
            configure_structured_reasoning(
                self._model_config, parser, XINFERENCE_CACHE_DIR
            )
        self.prepare_parse_tool_calls()
        if self._xavier_config is not None and not uses_replica_handoff(
            self._xavier_config
        ):
            # Preload and reload validation both parse strict vLLM arguments.
            # The replacement inherits this setting with its Xavier rank.
            self._xavier_config["transfer_block_num"] = self._model_config.pop(
                "xavier_transfer_block_num",
                self._xavier_config.get("transfer_block_num", 512),
            )
            self._reload_config.pop("xavier_transfer_block_num", None)
        if getattr(self, "_kv_handoff", False):
            self._get_native_mp_parallelism()
        self._prepare_weight_cache()
        if getattr(self, "_kv_handoff", False):
            from .kv_handoff import KVPool, generation, reset_retired_pool

            assert self._weight_cache is not None
            root = self._weight_cache.directory / "kv"
            # An initial or recovered model borrows weights, but owns fresh
            # KV allocations. Only an online replacement imports live KV.
            if self._kv_source is None and self._kv_pool is None:
                if self._borrow_weights is not None:
                    reset_retired_pool(root)
                self._kv_pool = KVPool(root, self._device_count)
            self._kv_generation = generation(
                root, cast(dict, self._model_config), self._kv_source, self._kv_target
            )
            self._kv_source = self._kv_target = None

        if (
            isinstance(self.model_spec, LlamaCppLLMSpecV2)
            and self.model_spec.model_format == "ggufv2"
        ):
            # gguf
            self._preprocess_load_gguf()

        if self.lora_modules is None:
            self.lora_requests = []
        elif VLLM_VERSION and VLLM_VERSION >= version.parse("0.14.0"):
            self.lora_requests = [
                LoRARequest(
                    lora_name=lora.lora_name,
                    lora_int_id=i,
                    lora_path=lora.local_path,
                )
                for i, lora in enumerate(self.lora_modules, start=1)
            ]
        else:
            self.lora_requests = [
                LoRARequest(
                    lora_name=lora.lora_name,
                    lora_int_id=i,
                    lora_local_path=lora.local_path,
                )
                for i, lora in enumerate(self.lora_modules, start=1)
            ]

        enable_lora = len(self.lora_requests) > 0
        max_loras = len(self.lora_requests)

        logger.info(
            f"Loading {self.model_uid} with following model config: {self._model_config}"
            f"Enable lora: {enable_lora}. Lora count: {max_loras}."
        )

        if self._nixl_config is not None:
            from .pd import configure_nixl_engine

            if isinstance(self, VLLMMultiModel) and not self._model_config.get(
                "language_model_only", False
            ):
                raise ValueError(
                    "Native NIXL PD requires text-only models or language_model_only=True"
                )
            if isinstance(self, VLLMMultiModel) and VLLM_VERSION < version.parse(
                "0.22.0"
            ):
                raise ValueError(
                    "Native NIXL PD for language_model_only models requires vLLM >= 0.22.0"
                )
            configure_nixl_engine(self._model_config, VLLM_VERSION, enable_lora)
        use_native_mp, native_mp_reason = self._native_mp_route()
        if self._xavier_config is not None and not use_native_mp:
            from .xavier.engine import XavierEngine, configure_tokenizer_pool

            configure_tokenizer_pool(
                cast(dict, self._model_config), self._xavier_config
            )
            xavier_args = dict(self._model_config)
            # vLLM 0.35 derives recurrent caching from the group manager.
            # Preserve the documented legacy option for hybrid prefix users.
            if (
                self._model_config.get("mamba_cache_mode") == "align"
                and (
                    self._xavier_config.get("cpu_prefix_cache")
                    or self._xavier_config.get("gpu_cache_bytes") == 0
                )
                and self._xavier_config.get("role") not in ("prefill", "decode")
                and "mamba_cache_mode"
                not in inspect.signature(AsyncEngineArgs).parameters
            ):
                xavier_args.pop("mamba_cache_mode", None)
            engine_args = AsyncEngineArgs(
                model=self.model_path,
                enable_lora=enable_lora,
                max_loras=max_loras,
                **xavier_args,
            )

            logger.debug(f"Start xavier for vllm with config: {self._xavier_config}")
            self._engine = XavierEngine.from_engine_args(
                engine_args,
                xavier_config=self._xavier_config,
                **self._scheduler_stat_logger_options(engine_args),
            )
        elif use_native_mp:
            (
                tensor_parallel_size,
                pipeline_parallel_size,
            ) = self._get_native_mp_parallelism()
            configured_backend = self._model_config.get("distributed_executor_backend")
            if configured_backend not in (None, "mp"):
                logger.warning(
                    "Overriding distributed_executor_backend=%r with 'mp' for "
                    "Xinference native_mp route of model %s",
                    configured_backend,
                    self.model_uid,
                )
            self._model_config["tensor_parallel_size"] = tensor_parallel_size
            self._model_config["pipeline_parallel_size"] = pipeline_parallel_size
            self._model_config["distributed_executor_backend"] = "mp"
            engine_args = AsyncEngineArgs(
                model=self.model_path,
                enable_lora=enable_lora,
                max_loras=max_loras,
                **self._weight_cache_engine_config(self._model_config),
            )
            self._enable_v1_if_supported(engine_args)

            def _load_native_mp():
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
                architectures = getattr(
                    self.model_family, "_resolve_architectures", lambda: None
                )()
                logger.info(
                    "vLLM executor route: model_uid=%s, model_name=%s, "
                    "requested_backend=%s, selected_backend=native_mp_local, "
                    "reason=%s, architecture=%s, n_worker=%s, "
                    "allocated_device_count=%s, vllm_version=%s, TP=%s, PP=%s, "
                    "distributed_executor_backend=mp, multiproc_method=spawn, "
                    "CUDA_VISIBLE_DEVICES=%s",
                    self.model_uid,
                    getattr(self.model_family, "model_name", None),
                    self._get_xinference_executor_backend(),
                    native_mp_reason,
                    architectures,
                    self._n_worker,
                    self._get_allocated_device_count(),
                    VLLM_VERSION,
                    tensor_parallel_size,
                    pipeline_parallel_size,
                    os.environ.get("CUDA_VISIBLE_DEVICES"),
                )
                try:
                    stat_loggers = self._scheduler_stat_logger_options(engine_args)
                    if self._xavier_config is None:
                        self._engine = AsyncLLMEngine.from_engine_args(
                            engine_args, **stat_loggers
                        )
                    else:
                        from .xavier.engine import XavierEngine

                        self._engine = XavierEngine.from_engine_args(
                            engine_args,
                            xavier_config=self._xavier_config,
                            **stat_loggers,
                        )
                except Exception:
                    logger.exception("Creating vllm native mp engine failed")
                    self._loading_error = sys.exc_info()

            self._loading_thread = threading.Thread(target=_load_native_mp)
            self._loading_thread.start()
            self._loading_thread.join(1)
        elif self._n_worker > 1 or (
            self._device_count > 1
            and VLLM_VERSION is not None
            and VLLM_VERSION >= version.parse("0.7.0")
        ):
            from vllm.config import VllmConfig

            # model across multiple workers or GPUs
            engine_args = AsyncEngineArgs(
                model=self.model_path,
                enable_lora=enable_lora,
                max_loras=max_loras,
                **self._model_config,
            )
            self._enable_v1_if_supported(engine_args)

            assert self._loop is not None
            self._worker_addresses = {}

            def _load():
                try:
                    assert self._pool_addresses

                    if self._shard > 0:
                        assert self._driver_info
                        address = self._driver_info["address"]

                        coro = xo.actor_ref(address, self.raw_model_uid)
                        model_ref = asyncio.run_coroutine_threadsafe(
                            coro, self._loop
                        ).result()
                        coro = model_ref.set_worker_addresses(
                            self._shard, self._pool_addresses
                        )
                        asyncio.run_coroutine_threadsafe(coro, self._loop).result()
                    else:
                        self.set_worker_addresses(0, self._pool_addresses)
                        self._driver_info = {"address": self._address}

                        if self._n_worker > 1:
                            self._all_worker_ready = threading.Event()
                            # if model across workers, wait for other workers ready
                            self._all_worker_ready.wait()

                        # gather all worker addresses
                        worker_addresses = list(
                            itertools.chain(
                                *[
                                    self._worker_addresses[shard]
                                    for shard in range(self._n_worker)
                                ]
                            )
                        )
                        assert worker_addresses
                        loop = self._loop

                        if not self._is_vllm_v1():
                            # vLLM v0
                            from .distributed_executor import (
                                XinferenceDistributedExecutor,
                            )

                            class XinferenceAsyncLLMEngine(AsyncLLMEngine):
                                @classmethod
                                def _get_executor_cls(
                                    cls, engine_config: VllmConfig
                                ) -> Type["ExecutorBase"]:
                                    return partial(  # type: ignore
                                        XinferenceDistributedExecutor,
                                        pool_addresses=worker_addresses,
                                        n_worker=self._n_worker,
                                        loop=loop,
                                    )

                            self._engine = XinferenceAsyncLLMEngine.from_engine_args(
                                engine_args
                            )
                        elif VLLM_VERSION >= version.parse("0.34.0"):
                            from .distributed_executor_v1 import (
                                XinferenceDistributedExecutorV1,
                            )

                            XinferenceDistributedExecutorV1.configure_engine_args(
                                engine_args, worker_addresses, self._n_worker
                            )
                            self._engine = AsyncLLMEngine.from_engine_args(
                                engine_args,
                                **self._scheduler_stat_logger_options(engine_args),
                            )
                        else:
                            from vllm.v1.executor.abstract import Executor

                            # Import the appropriate executor based on vLLM version
                            if VLLM_VERSION > version.parse("0.11.0"):
                                from .distributed_executor_v1 import (
                                    XinferenceDistributedExecutorV1,
                                )
                            else:
                                from .distributed_executor import (
                                    XinferenceDistributedExecutorV1,
                                )

                            # vLLM V1
                            # NOTE: loop has to be None for vLLM v1
                            # in v1, a new process called EngineCore will be created via fork by default
                            # in which executor is initialized, we cannot pass loop, or it will be stuck,
                            # instead, a new loop will be created inside executor
                            executor_cls = partial(  # type: ignore
                                XinferenceDistributedExecutorV1,
                                pool_addresses=worker_addresses,
                                n_worker=self._n_worker,
                            )
                            if VLLM_VERSION >= version.parse("0.19.0"):
                                executor_cls.supports_async_scheduling = XinferenceDistributedExecutorV1.supports_async_scheduling  # type: ignore
                            # patch vllm Executor.get_class
                            Executor.get_class = lambda vllm_config: executor_cls
                            self._engine = AsyncLLMEngine.from_engine_args(
                                engine_args,
                                **self._scheduler_stat_logger_options(engine_args),
                            )
                except Exception:
                    logger.exception("Creating vllm engine failed")
                    self._loading_error = sys.exc_info()

            self._loading_thread = threading.Thread(target=_load)
            self._loading_thread.start()
            # wait some time for init finish
            if self._shard == 0:
                self._loading_thread.join(1)
        else:
            engine_args = AsyncEngineArgs(
                model=self.model_path,
                enable_lora=enable_lora,
                max_loras=max_loras,
                **self._weight_cache_engine_config(self._model_config),
            )
            self._enable_v1_if_supported(engine_args)

            def _load():
                # Force spawn to avoid fork deadlock: vLLM v1 creates
                # EngineCore via fork, which inherits parent's multi-thread
                # lock state causing deadlock. spawn creates a clean process.
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
                try:
                    self._engine = AsyncLLMEngine.from_engine_args(
                        engine_args, **self._scheduler_stat_logger_options(engine_args)
                    )
                except Exception:
                    logger.exception("Creating vllm engine failed")
                    self._loading_error = sys.exc_info()

            self._loading_thread = threading.Thread(target=_load)
            self._loading_thread.start()
            self._loading_thread.join(1)

    def wait_for_load(self):
        if self._loading_thread:
            if getattr(self, "_kv_pool", None) is not None:
                self._kv_handoff = self._kv_pool.provision(
                    self._kv_generation, self._loading_thread
                )
            self._loading_thread.join()
            if self._loading_error:
                _, err, tb = self._loading_error
                raise err.with_traceback(tb)

        # set context length after engine inited
        # if shard > 0, the engine will be inited in another process
        if self._engine:
            self._set_context_length()
            if getattr(self, "_prefill_events", None) is not None:
                self._prefill_events.start()
            self._start_stats_logging()
            if getattr(self, "_prefill", None) is not None and self.__dict__.get(
                "_scheduler_stats"
            ):
                from ...vllm_load import track_scheduler_observations

                track_scheduler_observations(
                    getattr(self._engine, "engine_core", None), self._scheduler_stats
                )

        # Create health check here after engine is fully ready.
        # Previously in load(), but self._engine was None after
        # _loading_thread.join(1) for threaded paths (multi-GPU
        # and single-GPU), causing health check to be silently
        # skipped. This fix applies to ALL vLLM models that use
        # _loading_thread (both multi-GPU and single-GPU).
        # Use call_soon_threadsafe + create_task instead of
        # run_coroutine_threadsafe: the latter wraps the coroutine
        # in a concurrent.futures.Future whose exceptions are
        # silently swallowed if nobody checks the Future. create_task
        # produces an asyncio.Task whose unhandled exceptions are
        # logged by the asyncio default exception handler.
        self._check_health_task = None
        if self._engine and hasattr(self._engine, "check_health") and self._loop:
            logger.info(
                "Creating vLLM health check task for model %s",
                self.model_uid,
            )

            def _start_health_check():
                if self._engine is not None:
                    self._check_health_task = self._loop.create_task(
                        self._check_healthy()
                    )

            self._loop.call_soon_threadsafe(_start_health_check)

    def _start_stats_logging(self) -> None:
        # Embedded V1 engines don't run vLLM's API server lifespan. Without
        # its periodic do_log_stats(), speculative decoding retains one list
        # per scheduler step until the engine shuts down.
        engine = self._engine
        if (
            self._loop is None
            or self._log_stats_future is not None
            or not getattr(engine, "log_stats", False)
            or not callable(getattr(engine, "do_log_stats", None))
            or not self._is_vllm_v1()
        ):
            return

        from vllm import envs

        interval = getattr(envs, "VLLM_LOG_STATS_INTERVAL", 10.0)

        async def log_stats() -> None:
            while self._engine is engine:
                await asyncio.sleep(interval)
                if self._engine is not engine:
                    return
                try:
                    await engine.do_log_stats()
                except Exception:
                    logger.warning("Failed to log vLLM engine stats", exc_info=True)

        self._log_stats_future = asyncio.run_coroutine_threadsafe(
            log_stats(), self._loop
        )

    def _set_context_length(self):
        if not self._is_vllm_v1():
            # v0
            self._context_length = (
                self._engine.engine.vllm_config.model_config.max_model_len
            )
        else:
            # v1
            self._context_length = self._engine.model_config.max_model_len
        assert self._context_length is not None
        logger.debug("Model context length: %s", self._context_length)

    def _enable_v1_if_supported(self, engine_args: "vllm.AsyncEngineArgs"):
        # For vLLM >= 0.11.1, v1 is the default, no need to set environment variable
        if VLLM_VERSION >= version.parse("0.11.1"):
            logger.debug(
                "vLLM >= 0.11.1 detected, v1 is default, skip setting VLLM_USE_V1"
            )
            return

        if os.getenv("VLLM_USE_V1") is not None:
            logger.debug(
                "Setting vLLM v1 via environment variable already, skip checking"
            )
            return

        try:
            supported_func = engine_args._is_v1_supported_oracle
        except AttributeError:
            logger.debug(
                "Cannot get `EngineArgs._is_v1_supported_oracle` "
                "to decide enabling vLLM v1, perhaps vllm version is too old, "
                "version: %s",
                VLLM_VERSION,
            )
            return
        model_config = engine_args.create_model_config()
        old_main_thread = threading.main_thread()
        try:
            # HACK: patch main thread to let vllm pass check
            # vllm do some signal handling when on main thread
            # but they will skip registering signal if not on main thread,
            # however, the _is_v1_supported_oracle will return False
            # when not on main thread, we patched the main thread temporially,
            # It's OK because Xinference will take care of all processes
            threading.main_thread = lambda: threading.current_thread()

            if supported_func(model_config):
                logger.debug("Setting vLLM v1 by checking model config")
                os.environ["VLLM_USE_V1"] = "1"
            else:
                logger.debug("Use vLLM v0 due to not supported config")
        finally:
            # patch back
            threading.main_thread = lambda: old_main_thread

    def _preprocess_load_gguf(self):
        # check if it is multi gguf files
        if (
            not os.path.isfile(self.model_path)
            and self.model_spec.quantization_parts
            and self.quantization in self.model_spec.quantization_parts
        ):
            raise RuntimeError(
                "vllm does not support multiple gguf files, please merge them first and "
                "provide `model_path` with merged file"
            )

        if "tokenizer" not in self._model_config:
            # find pytorch format without quantization
            family = next(
                family
                for family in BUILTIN_LLM_FAMILIES
                if family.model_name == self.model_family.model_name
            ).copy()
            non_quant_specs = [
                spec
                for spec in family.model_specs
                if spec.quantization == "none"
                and spec.model_size_in_billions
                == self.model_spec.model_size_in_billions
            ]
            # The hub of the GGUF spec may not have this variant, and another
            # hub's copy of the same size serves the same tokenizer and config.
            non_quant_spec = next(
                (
                    spec
                    for spec in non_quant_specs
                    if spec.model_hub == self.model_spec.model_hub
                ),
                non_quant_specs[0],
            )
            family.model_specs = [non_quant_spec]
            path = cache_model_tokenizer_and_config(family)
            # other than gguf file, vllm requires to provide tokenizer and hf_config_path
            self._model_config["tokenizer"] = self._model_config["hf_config_path"] = (
                path
            )

        if not os.path.isfile(self.model_path):
            self.model_path = os.path.realpath(
                os.path.join(
                    self.model_path,
                    self.model_spec.model_file_name_template.format(
                        quantization=self.quantization
                    ),
                )
            )

    def _scheduler_stat_logger_options(
        self, engine_args: "vllm.AsyncEngineArgs"
    ) -> Dict[str, Any]:
        """Register a per-core logger on vLLM V1 with additive logger support."""
        # Each engine construction is a new generation: the replacement engine
        # starts without samples, and the actor clears the previous series.
        self._close_prefill_events()
        gate = getattr(self, "_prefill", None)
        if (
            gate is not None
            and VLLM_VERSION is not None
            and VLLM_VERSION >= version.parse("0.34.0")
        ):
            from .prefill_cache import KVEvents

            self._prefill_events = KVEvents.configure(engine_args)
        self._scheduler_stats: Dict[int, Any] = {}
        self._scheduler_generation = self.__dict__.get("_scheduler_generation", 0) + 1
        if hasattr(self, "_autoscaling_abort_at"):
            if getattr(engine_args, "data_parallel_size", 1) != 1:
                raise ValueError(
                    "vLLM replica autoscaling requires data_parallel_size=1"
                )
            if engine_args.disable_log_stats:
                raise ValueError(
                    "vLLM replica autoscaling requires scheduler statistics"
                )
        if (
            VLLM_VERSION is None
            or VLLM_VERSION < MIN_VLLM_SCHEDULER_LOGGER_VERSION
            or not self._is_vllm_v1()
            or engine_args.disable_log_stats
        ):
            return {}
        return {"stat_loggers": [self._scheduler_stat_logger]}

    def _scheduler_stat_logger(self, vllm_config, engine_index: int = 0):
        from ...vllm_load import VLLMSchedulerLoad

        load = VLLMSchedulerLoad()
        self.__dict__.setdefault("_scheduler_stats", {})[engine_index] = load
        return load

    async def _resident_prefill_tokens(
        self,
        ids: List[int],
        salt: Optional[str],
        snapshots: Optional["SnapshotPrefix"] = None,
    ) -> int:
        """Bound admission probes independently of engine queue timeouts."""
        config = self._xavier_config or {}
        local = 0

        async def probe():
            nonlocal local
            events = getattr(self, "_prefill_events", None)
            if events is not None:
                try:
                    local = await events.match(self._engine, ids, salt)
                except Exception:
                    logger.debug("GPU prefix unavailable", exc_info=True)
                if len(ids) - local < self._prefill.policy.long_tokens:
                    return local
            if (
                not config.get("block_tracker_uid")
                or not config.get("rank")
                or (snapshots is None and not self._publishes_xavier_routing_prefixes())
            ):
                return local
            tracker = await xo.actor_ref(
                address=config["block_tracker_address"], uid=config["block_tracker_uid"]
            )
            if snapshots is not None:
                size = self.__dict__.get("_snapshot_block_size")
                if size is None:
                    from ..xavier.constants import DEFAULT_TRANSFER_ACTOR_UID

                    transfer = await xo.actor_ref(
                        address=config["rank_address"],
                        uid=f"{DEFAULT_TRANSFER_ACTOR_UID}-{config['rank']}",
                    )
                    size = await transfer.get_snapshot_block_size_v1()
                    if type(size) is not int or size <= 0:
                        return local
                    self._snapshot_block_size = size
                return await snapshots.match(tracker, config, size, local)
            cached = await tracker.match_routing_prefixes(ids, salt)
            return max(local, cached.get(config["rank"], 0))

        task = asyncio.create_task(probe())
        try:
            return await xo.wait_for(task, 0.1)
        except asyncio.CancelledError:
            # xo.wait_for forwards timeouts, but not cancellation of a waiter.
            task.cancel()
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            raise
        except Exception:
            logger.debug("Prefill residency unavailable", exc_info=True)
            return local

    def _has_all_scheduler_cores(self) -> bool:
        config = getattr(self._engine, "vllm_config", None)
        # Hybrid and external load balancers may manage only a subset of DP.
        loads = self.__dict__.get("_scheduler_stats", {})
        client = getattr(self._engine, "engine_core", None)
        managed = getattr(client, "engine_ranks_managed", None)
        parallel = getattr(config, "parallel_config", None)
        if managed is not None:
            return isinstance(managed, Collection) and set(managed) == loads.keys()
        if getattr(parallel, "data_parallel_external_lb", False) is True:
            expected: Optional[int] = 1
        elif getattr(parallel, "data_parallel_hybrid_lb", False) is True:
            expected = getattr(parallel, "data_parallel_size_local", None)
        else:
            expected = getattr(parallel, "data_parallel_size", 1)
        return len(loads) == normalize_runtime_positive_int(expected)

    def runtime_load(self) -> Optional[RuntimeLoad]:
        from ..prefill import RECOVERY_SECONDS

        loads = self.__dict__.get("_scheduler_stats")
        if not loads or self._engine is None or not self._has_all_scheduler_cores():
            return None
        now = time.monotonic()
        # Never extrapolate a missing DP rank as idle. Prefer the original
        # observation time when the engine core shares our clock.
        ages = [now - (load.observed_at or load.updated_at) for load in loads.values()]
        if not all(load.updated_at > 0 for load in loads.values()) or not all(
            0 <= age <= RECOVERY_SECONDS for age in ages
        ):
            return None
        ratios = [load.kv_cache_usage for load in loads.values()]
        valid = [r for r in ratios if r is not None and 0 <= r <= 1]
        return RuntimeLoad(
            "vllm_scheduler",
            waiting=sum(load.waiting for load in loads.values()),
            running=sum(load.running for load in loads.values()),
            kv_usage=sum(valid) / len(loads) if len(valid) == len(loads) else None,
            age_seconds=max(ages),
        )

    def _prefill_pressure(self) -> "EnginePressure":
        from ..prefill import RECOVERY_SECONDS, EnginePressure

        engines = self.scheduler_metrics()
        fresh = [stat for stat in engines if stat["fresh"]]
        # A DP worker can still accept work while a peer is busy. Only
        # treat the entire replica as backed up if all cores report it.
        waiting = min((stat["waiting"] for stat in fresh), default=0)
        cores = max(1, len(engines))
        usage = (
            sum(
                ratio
                for stat in fresh
                if (ratio := stat["kv_cache_usage"]) is not None and 0 <= ratio <= 1
            )
            / cores
        )
        if len(fresh) < len(engines):
            waiting = 0
        config = getattr(self._engine, "vllm_config", None)
        cache = getattr(config, "cache_config", None)
        blocks = normalize_runtime_positive_int(getattr(cache, "num_gpu_blocks", None))
        block_size = normalize_runtime_positive_int(getattr(cache, "block_size", None))
        # vLLM sums the block counts of the engines managed by this client.
        kv_tokens = blocks * block_size if blocks and block_size else None
        scheduler = getattr(config, "scheduler_config", None)
        # Preserve the ordinary admission limit even when native running
        # capacity is smaller or no scheduler samples are available.
        sequences = normalize_runtime_positive_int(
            getattr(scheduler, "max_num_seqs", None)
        )
        active_limit = (
            normalize_runtime_positive_int(
                getattr(scheduler, "max_num_active_seqs", None)
            )
            or sequences
        )
        loads = self.__dict__.get("_scheduler_stats", {})
        parallel = getattr(config, "parallel_config", None)
        complete = self._has_all_scheduler_cores()
        # The 30s metrics retention window is too long for increasing admission.
        cutoff = time.monotonic() - RECOVERY_SECONDS
        clear = (
            complete
            and len(fresh) == cores
            and all(
                stat["waiting"] == 0
                and type(stat["running"]) is int
                and stat["running"] >= 0
                and stat["kv_cache_usage"] is not None
                and 0 <= stat["kv_cache_usage"] <= 1
                and getattr(loads.get(stat["engine_index"]), "updated_at", 0) >= cutoff
                for stat in fresh
            )
        )
        running = sum(s["running"] for s in fresh) if clear else 0
        watermark = getattr(scheduler, "watermark", None)
        # Older external-DP clients can sum remote READY blocks on rank zero.
        # A local logger alone does not establish ownership of that total.
        global_size = normalize_runtime_positive_int(
            getattr(parallel, "data_parallel_size", 1)
        )
        local_blocks = global_size == cores or (
            VLLM_VERSION is not None and VLLM_VERSION >= version.parse("0.32.0")
        )
        # A scheduler sample cannot account for later frontend registrations
        # or predict short-request fan-out. Keep both native queue caps fixed-step.
        rank_tokens = None
        kv_watermark = 0.0
        gate = getattr(self, "_prefill", None)
        # A sample delivered after a cancellation can still describe the
        # previous requests. Require native ordering on every managed rank.
        observed_at = min(
            (getattr(load, "observed_at", 0.0) for load in loads.values()), default=0.0
        )
        if (
            clear
            and getattr(scheduler, "max_num_queued_reqs", None) is None
            and getattr(scheduler, "max_num_queued_tokens", None) is None
            and active_limit
            and all(s["running"] < active_limit for s in fresh)
            and isinstance(watermark, (int, float))
            and not isinstance(watermark, bool)
            and 0 <= watermark < 1
            and (
                gate is None
                or (
                    observed_at >= cutoff
                    and gate.matches_scheduler(self._active_request_ids, observed_at)
                )
            )
        ):
            # Aggregate blocks alone cannot prove equal capacity across ranks.
            override = normalize_runtime_positive_int(
                getattr(cache, "num_gpu_blocks_override", None)
            )
            # A shared pool can serve several KV groups per request. Require
            # the engine's group-aware per-rank capacity to agree with a
            # single full-attention allocation before using the token bound.
            if (
                kv_tokens
                and (
                    (local_blocks and cores == 1)
                    or (override and blocks == override * cores)
                )
                and getattr(cache, "effective_attention_block_size", None) == block_size
                and getattr(cache, "kv_cache_size_tokens", None) == kv_tokens // cores
            ):
                rank_tokens = kv_tokens // cores
                kv_watermark = watermark
        return EnginePressure(
            waiting=waiting,
            kv_usage=usage,
            kv_tokens=kv_tokens,
            rank_kv_tokens=rank_tokens,
            kv_watermark=kv_watermark,
            max_sequences=sequences * cores if sequences else None,
            peak_kv_usage=max(s["kv_cache_usage"] for s in fresh) if clear else None,
            running=running,
        )

    def limit_prefill_capacity(self, request_limit: int) -> None:
        if self._prefill is not None:
            self._prefill.limit_capacity(request_limit)

    def prefill_metrics(self) -> Optional[Dict[str, float]]:
        gate = getattr(self, "_prefill", None)
        return gate.snapshot() if gate is not None else None

    def scheduler_metrics(self) -> List[Dict[str, Any]]:
        """Latest scheduler queue sample of each engine core.

        ``waiting`` counts requests the scheduler could not start yet,
        including those it skipped (for example waiting for a structured
        output grammar); ``skipped_waiting`` is that subset when vLLM reports
        it. vLLM records stats only while the engine has work, so ``fresh`` is
        False once a sample is older than ``SCHEDULER_SAMPLE_MAX_AGE``: the
        engine is idle, or stuck inside a step. An engine core without a
        sample yet is listed as not fresh. ``generation`` changes when the
        engine is replaced (for example on a same-instance reload).
        """
        now = time.monotonic()
        generation = self.__dict__.get("_scheduler_generation", 0)
        return [
            {
                "engine_index": index,
                "generation": generation,
                "fresh": bool(load.updated_at)
                and now - load.updated_at <= SCHEDULER_SAMPLE_MAX_AGE,
                "waiting": load.waiting,
                "skipped_waiting": load.skipped_waiting,
                "running": load.running,
                "kv_cache_usage": load.kv_cache_usage,
            }
            for index, load in sorted(self.__dict__.get("_scheduler_stats", {}).items())
        ]

    def stop(self):
        try:
            self._stop_engine()
        finally:
            if getattr(self, "_kv_pool", None) is not None:
                self._kv_pool.close()
                self._kv_pool = None
            if self._weight_cache is not None:
                self._weight_cache.stop()
                self._weight_cache = None

    def _close_prefill_events(self) -> None:
        events = self.__dict__.pop("_prefill_events", None)
        if events is not None:
            events.close()
        self.__dict__.pop("_snapshot_block_size", None)

    def _stop_engine(self):
        # though the vLLM engine will shutdown when deleted,
        # but some issue e.g. GH#1682 reported
        # when deleting, the engine exists still
        logger.info("Stopping vLLM engine")
        if self._log_stats_future is not None:
            self._log_stats_future.cancel()
            self._log_stats_future = None
        if self._check_health_task:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._check_health_task.cancel)
            else:
                self._check_health_task.cancel()
            self._check_health_task = None
        # Wait for loading thread to finish so EngineCore subprocess
        # can be properly shut down below.
        if self._loading_thread and self._loading_thread.is_alive():
            self._loading_thread.join(timeout=30)
        self._close_prefill_events()
        if self._engine:
            self._control_profile_engine = None
            if not self._is_vllm_v1():
                # v0
                if model_executor := getattr(
                    self._engine.engine, "model_executor", None
                ):
                    model_executor.shutdown()
                self._engine = None
            else:
                # v1
                self._engine.shutdown()
                self._engine = None

    async def init_xavier(self):
        if hasattr(self._engine, "init_xavier"):
            await self._engine.init_xavier()

    async def _check_healthy(self, interval: int = 30):
        logger.info("Begin to check health of vLLM")

        while self._engine is not None:
            try:
                await self._engine.check_health()
            except (RuntimeError, *VLLM_ENGINE_DEAD_ERRORS) as exc:
                if not isinstance(exc, RuntimeError) and not getattr(
                    self, "_kv_handoff", False
                ):
                    raise
                if getattr(self, "_kv_handoff", False) and (
                    self._check_health_task is None
                    or getattr(self, "_kv_retired", False)
                ):
                    return
                logger.info("Detecting vLLM is not health, prepare to quit the process")
                try:
                    self.stop()
                except Exception:
                    # ignore error when stop
                    pass
                # Just kill the process and let xinference auto-recover the model
                os._exit(1)
            else:
                await asyncio.sleep(interval)

    def parse_str_field_to_dict(
        self, field_value, field_name: str = "config_field", default: dict = {}
    ) -> dict:
        """
        Generic function: Parse a string-type configuration field to a dictionary.
        Returns an empty default dict and logs a warning if parsing fails.

        Applicable scenarios: JSON-formatted strings passed via webui
        (e.g., speculative_config, mm_processor_kwargs fields)

        Args:
            field_value: Value of the field to parse (may be str/dict/other types)
            field_name: Name of the field (used for log messages, e.g., "speculative_config")
            default: Default value returned when parsing fails, empty dict by default

        Returns:
            Parsed dictionary (returns default if parsing fails or input is non-string type)
        """
        # Non-string type: Return original value if it's a dict, otherwise return default
        if not isinstance(field_value, str):
            return field_value if isinstance(field_value, dict) else default

        # String type: Attempt JSON parsing
        try:
            parsed_dict = json.loads(field_value)
            # Ensure parsing result is a dictionary (avoid list/number etc. from JSON string)
            if isinstance(parsed_dict, dict):
                return parsed_dict
            else:
                logger.warning(
                    f"Parsed result of {field_name} is not a dictionary (type: {type(parsed_dict)}), "
                    f"using default empty dict"
                )
                return default
        except json.JSONDecodeError:
            logger.warning(
                f"Failed to parse {field_name} as JSON string, using default empty dict"
            )
            return default
        except Exception as e:
            logger.warning(
                f"Unexpected error parsing {field_name}: {str(e)}, using default empty dict"
            )
            return default

    # vLLM grew a dedicated Gemma 4 MTP path in 0.22.0; before that it treats an
    # assistant checkpoint as a generic draft model and fails to initialize
    # against a multimodal target.
    MTP_MIN_VLLM_VERSION = version.parse("0.22.0")
    # Gemma4AssistantConfig first shipped in Transformers 5.8.0.
    MTP_MIN_TRANSFORMERS_VERSION = version.parse("5.8.0")
    # Generic fallback for MTP families without a model-specific recipe.
    DEFAULT_NUM_SPECULATIVE_TOKENS = 1

    def _default_num_speculative_tokens(self) -> int:
        return get_model_speculative_tokens_default(
            getattr(self.model_family, "model_name", None),
            getattr(self.model_spec, "model_size_in_billions", None),
            self.DEFAULT_NUM_SPECULATIVE_TOKENS,
        )

    def _apply_draft_model(self, model_config: VLLMModelConfig) -> None:
        """Turn a downloaded drafter into vLLM's ``speculative_config``.

        ``draft_model_path`` / ``num_speculative_tokens`` are the engine-neutral
        launch options; they must never reach ``AsyncEngineArgs``, so they are
        consumed here whether or not they end up being used.
        """
        draft_model_path = model_config.pop("draft_model_path", None)  # type: ignore[typeddict-item]
        num_speculative_tokens = model_config.pop("num_speculative_tokens", None)  # type: ignore[typeddict-item]
        if not draft_model_path:
            return

        if model_config.get("speculative_config"):
            # An explicit speculative_config wins: the user is driving vLLM
            # directly and may be running a different method entirely.
            logger.info(
                "Ignoring the drafter of %s, speculative_config was set explicitly",
                self.model_uid,
            )
            return

        if VLLM_VERSION is not None and VLLM_VERSION < self.MTP_MIN_VLLM_VERSION:
            raise ValueError(
                f"Speculative decoding with a Gemma 4 style drafter needs "
                f"vllm>={self.MTP_MIN_VLLM_VERSION}, but {VLLM_VERSION} is installed. "
                f"Upgrade vLLM, or launch without `enable_mtp`."
            )
        transformers_version = _get_transformers_version()
        if transformers_version is None or (
            transformers_version < self.MTP_MIN_TRANSFORMERS_VERSION
        ):
            installed = (
                str(transformers_version)
                if transformers_version is not None
                else "not installed"
            )
            raise ValueError(
                "Speculative decoding with a Gemma 4 style drafter needs "
                f"transformers>={self.MTP_MIN_TRANSFORMERS_VERSION}, but "
                f"{installed} is installed. Upgrade Transformers, or launch "
                "without `enable_mtp`."
            )

        from ..core import parse_num_speculative_tokens

        requested = parse_num_speculative_tokens(num_speculative_tokens)
        model_config["speculative_config"] = {
            "method": "mtp",
            "model": draft_model_path,
            "num_speculative_tokens": (
                requested
                if requested is not None
                else self._default_num_speculative_tokens()
            ),
        }
        logger.info(
            "Speculative decoding enabled for %s: %s",
            self.model_uid,
            model_config["speculative_config"],
        )

    def _should_force_fp8(self) -> bool:
        """Keep the FP8 fallback only when checkpoint metadata permits it."""
        try:
            with open(os.path.join(self.model_path, "config.json")) as f:
                config = json.load(f)
        except FileNotFoundError:
            return True
        except (OSError, ValueError) as e:
            logger.warning("Cannot read checkpoint quantization config: %s", e)
            return False

        if not isinstance(config, dict):
            return False
        for section in (config, config.get("text_config")):
            if section is None:
                continue
            if not isinstance(section, dict):
                return False
            quant_config = section.get("quantization_config")
            if quant_config is None:
                continue
            if not isinstance(quant_config, dict):
                return False
            method = quant_config.get("quant_method")
            if method is not None:
                return isinstance(method, str) and method.lower() == "fp8"
        return True

    def _apply_rope_scaling(
        self, model_config: VLLMModelConfig, scaling: Dict[str, Any]
    ) -> None:
        overrides = self.parse_str_field_to_dict(
            model_config.get("hf_overrides"), "hf_overrides"
        )
        overrides, scaling = copy.deepcopy((overrides, scaling))
        saved = {}
        if self.model_spec.model_format != "ggufv2" and model_config.get(
            "config_format"
        ) in (None, "auto", "hf"):
            path = cast(str, model_config.get("hf_config_path") or self.model_path)
            saved = _read_checkpoint_config(self.model_family, "vllm", path)
        text = saved.get("text_config") if isinstance(saved, dict) else None
        nested = isinstance(text, dict)
        if nested and (VLLM_VERSION is None or VLLM_VERSION < version.parse("0.11.1")):
            overrides["rope_scaling"] = scaling
            model_config["hf_overrides"] = overrides
            return
        target = overrides.get("text_config", {}) if nested else overrides
        if not isinstance(saved, dict) or not saved or not isinstance(target, dict):
            overrides["rope_scaling"] = scaling
            model_config["hf_overrides"] = overrides
            return
        base = ("rope_theta", "partial_rotary_factor")
        aliases = ("rope_scaling", "rope_parameters")
        checkpoint = text if isinstance(text, dict) else saved
        native_type = "default"
        parameters: Dict[str, Any] = {}
        type_key = "rope_type"
        for owner, explicit in ((checkpoint, None), (target, scaling)):
            for source in (
                {key: owner.get(key) for key in base},
                *(owner.get(key) for key in aliases),
                explicit,
            ):
                if not isinstance(source, dict):
                    continue
                if any(isinstance(value, dict) for value in source.values()):
                    overrides["rope_scaling"] = scaling
                    model_config["hf_overrides"] = overrides
                    return
                fields = {
                    k: v for k, v in source.items() if v is not None or k not in base
                }
                if "rope_type" in fields or "type" in fields:
                    type_key = "rope_type" if "rope_type" in fields else "type"
                    fields.setdefault("rope_type", fields.pop("type", None))
                parameters.update(fields)
            if explicit is None and "mrope_section" in parameters:
                native_type = parameters.get("rope_type", "default")
        rope_type = parameters.get("rope_type", "default")
        if "mrope_section" in parameters and rope_type not in (
            "default",
            "mrope",
            "yarn",
            native_type,
        ):
            detail = f"{rope_type!r} is unsupported for multimodal RoPE (mrope_section)"
            raise ValueError(detail)
        if "mrope_section" in parameters and rope_type == "yarn":
            if VLLM_VERSION is not None and (
                version.parse("0.12.0") <= VLLM_VERSION < version.parse("0.17.0")
            ):
                raise ValueError(
                    "YaRN with multimodal RoPE (mrope_section) is unsupported on vLLM "
                    ">=0.12.0,<0.17.0. Use vLLM 0.11.2 or >=0.17.0."
                )
        if rope_type == "mrope":
            if "mrope_section" not in parameters:
                raise ValueError("'mrope' requires multimodal RoPE (mrope_section)")
            parameters["rope_type"] = "default"
        model_config["hf_overrides"] = overrides
        for key in (*base, *aliases):
            target.pop(key, None)
        if target is not overrides:
            overrides["text_config"] = target
        transformers_version = _get_transformers_version()
        if transformers_version and transformers_version.major < 5:
            legacy = {k: v for k, v in parameters.items() if k not in base}
            target.update({key: parameters[key] for key in base if key in parameters})
            if VLLM_VERSION is not None and VLLM_VERSION >= version.parse("0.11.1"):
                saved_rope = checkpoint.get("rope_scaling")
                if nested and isinstance(saved_rope, dict) and "type" in saved_rope:
                    legacy["type"] = legacy["rope_type"]
            elif type_key == "type":
                legacy["type"] = legacy.pop("rope_type")
            target["rope_scaling"] = copy.deepcopy(legacy)
            # vLLM may derive rope_parameters before applying overrides.
            loader = importlib.import_module("vllm.transformers_utils.config")
            if not hasattr(loader, "patch_rope_parameters"):
                return
        target["rope_parameters"] = parameters

    def _configure_kv_transfer(self, model_config: VLLMModelConfig) -> None:
        transfer = model_config.get("kv_transfer_config")
        if transfer is None:
            return
        if self._xavier_config is not None:
            raise ValueError("Xavier manages kv_transfer_config. Omit it.")

        from vllm.config import KVTransferConfig

        if isinstance(transfer, str):
            try:
                transfer = json.loads(transfer)
            except json.JSONDecodeError as exc:
                raise ValueError("kv_transfer_config must be a JSON object") from exc
        if isinstance(transfer, dict):
            transfer = KVTransferConfig(**transfer)
        if not isinstance(transfer, KVTransferConfig):
            raise ValueError("kv_transfer_config must be a JSON object")
        model_config["kv_transfer_config"] = transfer

    def _sanitize_model_config(
        self, model_config: Optional[VLLMModelConfig]
    ) -> VLLMModelConfig:
        if model_config is None:
            model_config = VLLMModelConfig()
        # Reload validation also sanitizes a copy of the wrapper snapshot.
        model_config.pop("prefill_admission", None)
        if getattr(self, "_kv_handoff", False):
            from .kv_handoff import configure

            configure(cast(dict, model_config), vllm.__version__)

        architectures = getattr(self.model_family, "architectures", []) or []
        if QWEN4_MOE_ARCHITECTURE in architectures:
            model_config.setdefault("tokenizer_mode", "qwen4")
            model_config.setdefault("max_model_len", -1)
        elif "DeepseekV41ForCausalLM" in architectures:
            model_config.setdefault("tokenizer_mode", "deepseek_v41")
        elif "DeepseekV32ForCausalLM" in architectures:
            model_config.setdefault("tokenizer_mode", "deepseek_v32")
        else:
            model_config.setdefault("tokenizer_mode", "auto")
        if "Spark2_5ForCausalLM" in architectures:
            # The official vLLM deployment uses the model's remote-code loader.
            model_config["trust_remote_code"] = allow_trust_remote_code(
                self.model_family
            )
        else:
            # Respect the XINFERENCE_TRUST_REMOTE_CODE setting.
            model_config["trust_remote_code"] = (
                bool(
                    model_config.get("trust_remote_code", XINFERENCE_TRUST_REMOTE_CODE)
                )
                and XINFERENCE_TRUST_REMOTE_CODE
            )
        model_config.setdefault("tensor_parallel_size", self._device_count)  # type: ignore
        model_config.setdefault("pipeline_parallel_size", self._n_worker)  # type: ignore
        if (
            self._n_worker > 1
            and VLLM_VERSION
            and VLLM_VERSION >= version.parse("0.11.0")
        ):
            # vLLM v1 requires nnodes/node_rank for multi-node world sizes.
            model_config.setdefault("nnodes", self._n_worker)  # type: ignore
            model_config.setdefault("node_rank", self._shard)  # type: ignore
            # Use mp backend to satisfy vLLM validation; executor is patched later.
            model_config.setdefault("distributed_executor_backend", "mp")
            # vLLM's init_distributed_environment overrides distributed_init_method
            # with parallel_config.master_addr/master_port when nnodes > 1.
            # We must set them to avoid falling back to the defaults
            # ("127.0.0.1" and 29501).
            if self._address and ":" in self._address:
                # rsplit keeps IPv6 hosts such as "fd00::1" in "fd00::1:31000".
                master_addr = self._address.rsplit(":", 1)[0].strip("[]")
            else:
                master_addr = self._address
            model_config.setdefault("master_addr", master_addr)  # type: ignore
            model_config.setdefault("master_port", get_next_port())  # type: ignore
        is_deepseek_v4 = "DeepseekV4ForCausalLM" in architectures
        if is_deepseek_v4:
            default_block_size = 128 if is_npu_available() else 256
        else:
            default_block_size = 16
        # A fixed block size of 16 rules out the sparse MLA backends used by
        # DeepSeek-V3.2 and GLM-5 and some dense MLA backends used by DeepSeek-V3/R1.
        is_mla = any(
            arch in architectures
            for arch in (
                "DeepseekV3ForCausalLM",
                "DeepseekV32ForCausalLM",
                "GlmMoeDsaForCausalLM",
                "GlmLoopForConditionalGeneration",
            )
        )
        # The V4.1 and Qwen4 sparse layouts also select their own block size.
        if not is_mla and not {
            "DeepseekV41ForCausalLM",
            QWEN4_MOE_ARCHITECTURE,
        }.intersection(architectures):
            model_config.setdefault("block_size", default_block_size)
        elif (
            is_mla
            and model_config.get("block_size") is None
            and (
                getattr(self, "_xavier_config", None)
                or getattr(self, "_nixl_config", None)
            )
        ):
            # Replicas that exchange KV blocks (Xavier, P/D) need one common
            # page size, but vLLM's own choice depends on the GPU: FlashAttention
            # MLA keeps 16 on Hopper while FlashInfer MLA picks 32 on Blackwell.
            # Modern CUDA MLA backends except CUTLASS MLA accept 64. Xavier V0
            # can use paged attention kernels that only accept sizes up to 32.
            legacy_xavier = (
                getattr(self, "_xavier_config", None)
                and VLLM_VERSION < XAVIER_V0_VERSION_CUTOFF
            )
            model_config["block_size"] = (
                default_block_size if legacy_xavier or is_npu_available() else 64
            )
        if VLLM_VERSION < version.parse("0.18.0"):
            model_config.setdefault("swap_space", 4)
        model_config.setdefault("gpu_memory_utilization", 0.90)
        model_config.setdefault("max_num_seqs", 256)

        if "model_quantization" in model_config:
            model_config["quantization"] = model_config.pop("model_quantization")

        if (
            self.model_spec.model_format == "fp8"
            and not self.model_family.has_architecture(
                "MiniCPMV4_7ForConditionalGeneration"
            )
        ):
            if model_config.get("quantization") in (None, "none"):
                # Catalog FP8 checkpoints can use another vLLM quantizer,
                # such as compressed-tensors. Let vLLM detect those itself.
                model_config["quantization"] = (
                    "fp8" if self._should_force_fp8() else None
                )
        else:
            model_config.setdefault("quantization", None)
        if (
            QWEN4_MOE_ARCHITECTURE in architectures
            and not model_config["trust_remote_code"]
        ):
            raise ValueError(
                "Qwen4's native tokenizer requires XINFERENCE_TRUST_REMOTE_CODE=1"
            )
        model_config.setdefault("max_model_len", None)
        if "HYV4VLForConditionalGeneration" in architectures:
            model_config.setdefault("enable_thinking", True)
            model_config.setdefault("reasoning_content", True)
        model_config.setdefault("reasoning_content", False)
        if (
            QWEN4_MOE_ARCHITECTURE in architectures
            or self.model_family.has_architecture("BailingMoeV3ForCausalLM")
            or self.model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE)
        ):
            model_config.setdefault("enable_thinking", True)

        config_dict_list = [
            "additional_config",
            "compilation_config",
            "model_loader_extra_config",
            "structured_outputs_config",
            "reasoning_config",
        ]
        for field in config_dict_list:
            if field in model_config:
                model_config[field] = self.parse_str_field_to_dict(  # type: ignore
                    model_config.get(field, {}), field
                )
        if "speculative_config" in model_config:
            model_config["speculative_config"] = self.parse_str_field_to_dict(
                model_config.get("speculative_config", {}), "speculative_config"
            )
        self._configure_kv_transfer(model_config)
        self._apply_draft_model(model_config)
        if "rope_scaling" in model_config:
            rope_scaling = self.parse_str_field_to_dict(
                model_config.pop("rope_scaling"), "rope_scaling"
            )
            if rope_scaling:
                self._apply_rope_scaling(model_config, rope_scaling)

        # Add scheduling policy if vLLM version is 0.6.3 or higher
        if VLLM_VERSION >= version.parse("0.6.3"):
            model_config.setdefault("scheduling_policy", "fcfs")
            # init mm_processor_kwargs params
            mm_processor_kwargs = self.parse_str_field_to_dict(
                model_config.get("mm_processor_kwargs", {}), "mm_processor_kwargs"
            )
            pixel_params: Dict[str, int] = {}
            if "min_pixels" in model_config:
                pixel_params["min_pixels"] = model_config.pop("min_pixels")
            if "max_pixels" in model_config:
                pixel_params["max_pixels"] = model_config.pop("max_pixels")
            if pixel_params or mm_processor_kwargs:
                model_config["mm_processor_kwargs"] = {
                    **mm_processor_kwargs,
                    **pixel_params,
                }

        return model_config

    @staticmethod
    def _sanitize_generate_config(
        generate_config: Optional[Dict] = None,
    ) -> VLLMGenerateConfig:
        if not generate_config:
            generate_config = {}

        sanitized = VLLMGenerateConfig()

        response_format = generate_config.pop("response_format", None)
        guided_json_object = None
        guided_json = None

        if response_format is not None:
            if response_format.get("type") == "json_object":
                guided_json_object = True
            elif response_format.get("type") == "json_schema":
                json_schema = response_format.get("json_schema")
                assert json_schema is not None
                # Real serialized key is the field name `schema_` (the model
                # aliases the reserved `schema`); fall back to `schema` for raw
                # passthrough. Check `is None` rather than truthiness so a valid
                # empty schema ({}) is not dropped.
                guided_json = json_schema.get("schema_")
                if guided_json is None:
                    guided_json = json_schema.get("schema")

        sanitized.setdefault("lora_name", generate_config.get("lora_name", None))
        sanitized.setdefault("n", generate_config.get("n", 1))
        if VLLM_VERSION < version.parse("0.21.0"):
            sanitized.setdefault("best_of", generate_config.get("best_of", None))
        sanitized.setdefault("seed", generate_config.get("seed", None))
        sanitized.setdefault(
            "presence_penalty", generate_config.get("presence_penalty", 0.0)
        )
        sanitized.setdefault(
            "frequency_penalty", generate_config.get("frequency_penalty", 0.0)
        )
        sanitized.setdefault(
            "repetition_penalty", generate_config.get("repetition_penalty", 1.0)
        )
        sanitized.setdefault("temperature", generate_config.get("temperature", 1.0))
        sanitized.setdefault("top_p", generate_config.get("top_p", 1.0))
        sanitized.setdefault("top_k", generate_config.get("top_k", -1))
        if generate_config.get("thinking_token_budget") is not None:
            sanitized["thinking_token_budget"] = generate_config[
                "thinking_token_budget"
            ]
        sanitized.setdefault(  # type: ignore
            "max_tokens",
            generate_config.get("max_tokens", XINFERENCE_MAX_TOKENS)  # type: ignore
            or XINFERENCE_MAX_TOKENS,
        )
        sanitized.setdefault("stop", generate_config.get("stop", None))
        sanitized.setdefault(
            "stop_token_ids", generate_config.get("stop_token_ids", None)
        )
        sanitized.setdefault("stream", generate_config.get("stream", False))
        sanitized.setdefault(
            "stream_options", generate_config.get("stream_options", None)
        )
        sanitized.setdefault(
            "skip_special_tokens", generate_config.get("skip_special_tokens", True)
        )
        sanitized.setdefault(
            "guided_json", generate_config.get("guided_json", guided_json)
        )
        sanitized.setdefault("guided_regex", generate_config.get("guided_regex", None))
        sanitized.setdefault(
            "guided_choice", generate_config.get("guided_choice", None)
        )
        sanitized.setdefault(
            "guided_grammar", generate_config.get("guided_grammar", None)
        )
        sanitized.setdefault(
            "guided_whitespace_pattern",
            generate_config.get("guided_whitespace_pattern", None),
        )
        sanitized.setdefault(
            "guided_json_object",
            generate_config.get("guided_json_object", guided_json_object),
        )
        # Legacy completions use an integer ``logprobs`` value directly. Chat
        # completions use ``logprobs`` as a boolean and put the requested count
        # in ``top_logprobs``. vLLM uses None, not 0, to disable logprobs.
        logprobs_req = generate_config.get("logprobs")
        if isinstance(logprobs_req, bool):
            top_logprobs_req = generate_config.get("top_logprobs")
            vllm_logprobs = max(int(top_logprobs_req or 0), 0) if logprobs_req else None
        else:
            vllm_logprobs = logprobs_req
        sanitized.setdefault("logprobs", vllm_logprobs)
        sanitized.setdefault(
            "prompt_logprobs", generate_config.get("prompt_logprobs", None)
        )
        # 1. Try to get from generate config
        ignore_eos_val = generate_config.get("ignore_eos")

        # 2. else, get from extra_body
        # sometimes Xinference put unrecognized params into extra_body
        if ignore_eos_val is None:
            extra_body = generate_config.get("extra_body")
            if isinstance(extra_body, dict):
                ignore_eos_val = extra_body.get("ignore_eos")

        # 3. write into sanitized
        sanitized.setdefault(
            "ignore_eos", ignore_eos_val if ignore_eos_val is not None else False
        )

        return sanitized

    @staticmethod
    def _supports_pytorch_quantization(
        llm_spec: PytorchLLMSpecV2,
    ) -> bool:
        # Precision labels alone do not distinguish checkpoint quantization
        # from quantizing an unquantized model at load time.
        return llm_spec.quantization == "none" or (
            llm_spec.quantization_method == "compressed-tensors"
        )

    def _weight_cache_unavailable_reason(self) -> Optional[str]:
        reason = super()._weight_cache_unavailable_reason()
        if reason is not None:
            return reason
        if (
            getattr(self.model_spec, "quantization_method", None)
            == "compressed-tensors"
        ):
            try:
                from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
                    CompressedTensorsLinearMethod,
                )
                from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
                    CompressedTensorsMoEMethod,
                )
            except ImportError:
                return "Cannot verify vLLM compressed-tensors IPC weight support"

            # Be conservative for the whole quantizer: linear support alone
            # cannot establish support for checkpoints containing fused MoE.
            for method in (CompressedTensorsLinearMethod, CompressedTensorsMoEMethod):
                if getattr(method, "supports_pre_processed_weights", False) is not True:
                    return "vLLM's compressed-tensors loader does not support preprocessed IPC weights for both linear and MoE methods"
        return None

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        try:
            importlib.import_module("vllm")
        except ImportError as exc:  # includes missing shared libs such as libcudart
            return False, f"Failed to import vLLM: {exc}"
        except OSError as exc:  # native extension load errors
            return False, f"Failed to load vLLM native extension: {exc}"
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if (
            not cls._has_cuda_device()
            and not cls._has_mlu_device()
            and not cls._has_vacc_device()
            and not cls._has_musa_device()
        ):
            return False, "vLLM requires CUDA or MLU GPUs or VACC GPUs or MUSA GPUs"
        if not cls._is_linux():
            return False, "vLLM backend is only supported on Linux"
        if llm_spec.model_format not in ["pytorch", "gptq", "awq", "fp4", "fp8", "bnb"]:
            return False, "vLLM supports pytorch/gptq/awq/fp4/fp8/bnb formats only"
        if llm_spec.model_format == "pytorch":
            if not cls._supports_pytorch_quantization(llm_spec):
                return False, _PYTORCH_QUANTIZATION_UNSUPPORTED_REASON
        if llm_spec.model_format == "awq":
            if "4" not in quantization:
                return False, "vLLM only supports 4-bit AWQ weights"
        if llm_spec.model_format == "gptq":
            if VLLM_INSTALLED and VLLM_VERSION >= version.parse("0.3.3"):
                if not any(q in quantization for q in ("3", "4", "8")):
                    return False, "gptq quantization must be 3/4/8 bit for vLLM >=0.3.3"
            else:
                if "4" not in quantization:
                    return False, "gptq quantization must be 4 bit for vLLM <0.3.3"
        if not llm_family.matches_supported_architectures(VLLM_SUPPORTED_MODELS):
            return (
                False,
                f"Model architectures {llm_family.architectures} are not supported by vLLM",
            )
        if "generate" not in llm_family.model_ability:
            return False, "vLLM base engine requires generate ability"
        if not VLLM_INSTALLED and not _virtual_env_allows_missing_vllm():
            return False, _VLLM_IMPORT_ERROR or "vLLM could not be loaded"
        return True

    @staticmethod
    def _prompt_logprobs(rows: List[Any]) -> List[Optional[Dict[str, Any]]]:
        # A prompt has one score table per position, with no prediction for
        # the first token. Use string IDs for both the JSON and SSE encoders.
        return [
            (
                None
                if row is None
                else {
                    str(token): {
                        "logprob": max(float(score.logprob), -9999.0),
                        "rank": score.rank,
                        "decoded_token": score.decoded_token,
                    }
                    for token, score in row.items()
                }
            )
            for row in rows
        ]

    @staticmethod
    def _build_logprobs(
        output: "RequestOutput", prompt_offset: int = 0
    ) -> Optional[CompletionLogprobs]:
        """Build a legacy-completions ``CompletionLogprobs`` from vLLM output.

        Returns ``None`` when the engine did not produce logprobs (i.e. the
        caller did not request them via ``generate_config``), preserving the
        previous behaviour. When logprobs are present, they are mapped to the
        ``text_offset`` / ``tokens`` / ``token_logprobs`` / ``top_logprobs``
        shape defined by ``CompletionLogprobs``.
        """
        output_logprobs = getattr(output, "logprobs", None)
        if not output_logprobs:
            return None
        token_ids = getattr(output, "token_ids", []) or []
        tokens: List[str] = []
        token_logprobs: List[Optional[float]] = []
        top_logprobs: List[Optional[Dict[str, float]]] = []
        text_offset: List[int] = []
        offset = prompt_offset
        for i, token_id in enumerate(token_ids):
            lp_dict = output_logprobs[i] if i < len(output_logprobs) else None
            if not lp_dict:
                tokens.append("")
                token_logprobs.append(None)
                top_logprobs.append(None)
                text_offset.append(offset)
                continue
            sampled = lp_dict.get(token_id)
            sampled_decoded = (
                getattr(sampled, "decoded_token", None) if sampled is not None else None
            )
            token_text = sampled_decoded if sampled_decoded else ""
            raw_token_lp = (
                getattr(sampled, "logprob", None) if sampled is not None else None
            )
            token_lp = (
                max(float(raw_token_lp), -9999.0) if raw_token_lp is not None else None
            )
            tokens.append(token_text)
            token_logprobs.append(token_lp)
            decoded_logprobs: Dict[str, float] = {}
            for lp in lp_dict.values():
                decoded_token = getattr(lp, "decoded_token", None)
                logprob = getattr(lp, "logprob", None)
                if decoded_token is not None and logprob is not None:
                    decoded_logprobs[decoded_token] = max(float(logprob), -9999.0)
            top_logprobs.append(decoded_logprobs)
            text_offset.append(offset)
            if token_text:
                offset += len(token_text)
        return CompletionLogprobs(
            text_offset=text_offset,
            token_logprobs=token_logprobs,
            tokens=tokens,
            top_logprobs=top_logprobs,
        )

    @staticmethod
    def _slice_logprobs(logprobs: CompletionLogprobs, start: int) -> CompletionLogprobs:
        """Return the newly generated portion of cumulative vLLM logprobs."""
        return CompletionLogprobs(
            text_offset=logprobs["text_offset"][start:],
            token_logprobs=logprobs["token_logprobs"][start:],
            tokens=logprobs["tokens"][start:],
            top_logprobs=logprobs["top_logprobs"][start:],
        )

    @staticmethod
    def _convert_request_output_to_completion_chunk(
        request_id: str,
        model: str,
        request_output: "RequestOutput",
        include_stop_sequence: bool = False,
    ) -> Tuple[CompletionChunk, Optional[str]]:
        choices: List[CompletionChoice] = []
        finish_reason = None
        prompt = getattr(request_output, "prompt", None)
        prompt_offset = len(prompt) if isinstance(prompt, str) else 0
        for output in request_output.outputs:
            choices.append(
                CompletionChoice(
                    text=output.text,
                    index=output.index,
                    logprobs=VLLMModel._build_logprobs(output, prompt_offset),
                    finish_reason=None,
                )
            )
            if (
                include_stop_sequence
                and output.finish_reason == "stop"
                and isinstance(getattr(output, "stop_reason", None), str)
            ):
                choices[-1]["stop_sequence"] = output.stop_reason
            finish_reason = output.finish_reason
        return (
            CompletionChunk(
                id=request_id,
                object="text_completion",
                created=int(time.time()),
                model=model,
                choices=choices,
            ),
            finish_reason,
        )

    @staticmethod
    def _collect_sample_outputs(
        latest: Dict[int, Any], request_output: "RequestOutput"
    ) -> List[Any]:
        """Record the newest output of each sample and return all of them.

        With ``n > 1``, vLLM V1 returns each sample in its own RequestOutput
        (``vllm/v1/engine/parallel_sampling.py``), so one RequestOutput does
        not hold every sample.
        """
        for output in request_output.outputs:
            latest[output.index] = output
        return [latest[index] for index in sorted(latest)]

    @staticmethod
    def _get_completion_usage(
        request_output: "RequestOutput", outputs: Optional[List[Any]] = None
    ) -> CompletionUsage:
        prompt_tokens = len(request_output.prompt_token_ids)
        completion_tokens = sum(
            len(output.token_ids)
            for output in (request_output.outputs if outputs is None else outputs)
        )
        usage = CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        cached_tokens = getattr(request_output, "num_cached_tokens", None)
        if cached_tokens is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
        return usage

    @staticmethod
    def _convert_request_output_to_completion(
        request_id: str,
        model: str,
        request_output: "RequestOutput",
        include_stop_sequence: bool = False,
    ) -> Completion:
        choices = []
        prompt = getattr(request_output, "prompt", None)
        prompt_offset = len(prompt) if isinstance(prompt, str) else 0
        for output in request_output.outputs:
            choices.append(
                CompletionChoice(
                    text=output.text,
                    index=output.index,
                    logprobs=VLLMModel._build_logprobs(output, prompt_offset),
                    finish_reason=output.finish_reason,
                )
            )
            if (
                include_stop_sequence
                and output.finish_reason == "stop"
                and isinstance(getattr(output, "stop_reason", None), str)
            ):
                choices[-1]["stop_sequence"] = output.stop_reason

        usage = VLLMModel._get_completion_usage(request_output)
        return Completion(
            id=request_id,
            object="text_completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage=usage,
        )

    def _get_lora_request(self, lora_name: Optional[str]) -> Any:
        """The LoRA that a request names, None for the base model."""
        if not lora_name:
            return None
        for lora in self.lora_requests:
            if lora.lora_name == lora_name:
                return lora
        if self.lora_requests:
            raise InvalidModelRequestError(f"LoRA `{lora_name}` is not loaded")
        return None

    def check_lora_name(self, lora_name: Optional[str]) -> None:
        """Raise if the model has LoRAs, but not the one that a request names."""
        self._get_lora_request(lora_name)

    async def _get_tokenizer(self, lora_request: Any) -> Any:
        import inspect

        try:
            # vLLM 0.11.0+ get_tokenizer doesn't accept lora_request parameter
            if (
                VLLM_VERSION >= version.parse("0.11.0")
                or VLLM_VERSION.base_version >= "0.11.0"
            ):
                result = self._engine.get_tokenizer()  # type: ignore
                # In vLLM v1 (>= 0.15.0), get_tokenizer may return tokenizer directly
                # instead of a coroutine. Check if we need to await.
                if inspect.iscoroutine(result):
                    return await result
                return result
            else:
                result = self._engine.get_tokenizer(lora_request)  # type: ignore
                if inspect.iscoroutine(result):
                    return await result
                return result
        except AttributeError:
            # Fallback to get_tokenizer_async for older versions
            try:
                result = self._engine.get_tokenizer_async(lora_request)  # type: ignore
                if inspect.iscoroutine(result):
                    return await result
                return result
            except (AttributeError, TypeError):
                # If all else fails, try without parameters
                result = self._engine.get_tokenizer()  # type: ignore
                if inspect.iscoroutine(result):
                    return await result
                return result

    def _tokenize(self, tokenizer: Any, prompt: str, config: dict) -> List[int]:
        truncate_prompt_tokens = config.get("truncate_prompt_tokens")
        add_special_tokens = config.get("add_special_tokens", True)

        if truncate_prompt_tokens is None:
            encoded = tokenizer(prompt, add_special_tokens=add_special_tokens)
        elif truncate_prompt_tokens < 0:
            # Negative means we cap at the model's max length
            encoded = tokenizer(
                prompt,
                add_special_tokens=add_special_tokens,
                truncation=True,
                max_length=self._context_length,
            )
        else:
            encoded = tokenizer(
                prompt,
                add_special_tokens=add_special_tokens,
                truncation=True,
                max_length=truncate_prompt_tokens,
            )

        return encoded.input_ids

    async def _gen_tokens_prompt(
        self, tokenizer, prompt: Union[str, dict], config: dict
    ):
        from vllm import TokensPrompt

        token_ids = await asyncio.to_thread(
            self._tokenize,
            tokenizer,
            prompt,  # type: ignore
            config,
        )
        return TokensPrompt(prompt_token_ids=token_ids)

    @vllm_check
    async def async_generate(
        self,
        prompt: Union[str, Dict[str, Any]],
        generate_config: Optional[Dict] = None,
        tools: object = False,
        request_id: Optional[str] = None,
    ) -> Union[Completion, AsyncGenerator[CompletionChunk, None]]:
        priority = validate_request_priority((generate_config or {}).get("priority", 0))
        if priority:
            if VLLM_VERSION < MIN_VLLM_REQUEST_PRIORITY_VERSION:
                raise ValueError(VLLM_PRIORITY_VERSION)
            if (self._model_config or {}).get(
                "scheduling_policy", "fcfs"
            ) != "priority":
                raise ValueError(VLLM_PRIORITY_DISABLED)
        cache_salt = validate_cache_salt((generate_config or {}).get("cache_salt"))
        with dependency_import_guard("vllm"):
            from vllm.sampling_params import SamplingParams

        use_native_cache_salt = False
        if cache_salt is not None:
            use_native_cache_salt = (
                VLLM_VERSION >= version.parse("0.11.0") or self._is_vllm_v1()
            )
            if use_native_cache_salt and VLLM_VERSION < version.parse("0.11.0"):
                from vllm.inputs.data import TextPrompt, TokensPrompt

                if not all(
                    "cache_salt" in prompt_type.__annotations__
                    for prompt_type in (TextPrompt, TokensPrompt)
                ):
                    raise ValueError("This vLLM V1 version does not support cache_salt")
            if not use_native_cache_salt:
                if not getattr(self, "_xavier_config", None):
                    raise ValueError("cache_salt on legacy vLLM requires Xavier")
                from .xavier.legacy_salt import XavierSamplingParams

                SamplingParams = XavierSamplingParams

        structured_reasoning = (generate_config or {}).pop(
            "_structured_reasoning", False
        )
        require_structured = (generate_config or {}).pop(
            "_require_structured_output", False
        ) or structured_reasoning
        if require_structured and VLLM_VERSION < version.parse("0.6.3"):
            raise NotImplementedError(
                "Structured output requires vLLM structured decoding"
            )
        # When enable_thinking is True, don't skip special tokens
        # Check chat_template_kwargs or reasoning_parser for enable_thinking
        enable_thinking = False
        if generate_config:
            chat_template_kwargs = generate_config.get("chat_template_kwargs")
            if chat_template_kwargs:
                if isinstance(chat_template_kwargs, dict):
                    enable_thinking = chat_template_kwargs.get("enable_thinking", False)
                elif isinstance(chat_template_kwargs, str):
                    try:
                        kwargs_dict = json.loads(chat_template_kwargs)
                        enable_thinking = kwargs_dict.get("enable_thinking", False)
                    except json.JSONDecodeError:
                        pass
            elif not enable_thinking and self.reasoning_parser:
                enable_thinking = self.reasoning_parser.is_enable_thinking()

        # Muse needs recipient delimiters even when only reasoning_effort is set.
        if is_muse_family(getattr(self, "model_family", None)):
            if generate_config is None:
                generate_config = {}
            generate_config["skip_special_tokens"] = False
        elif (enable_thinking or tools) and generate_config:
            generate_config["skip_special_tokens"] = False
        if (
            _is_gpt_oss_model(getattr(self, "model_family", None))
            and not tools
            and generate_config
        ):
            # Preserve Harmony control tokens so the channel parser can strip
            # framing without confusing analysis and final output.
            generate_config["skip_special_tokens"] = False

        anthropic = bool((generate_config or {}).get("_anthropic_request"))
        if generate_config is not None:
            self._apply_thinking_budget(generate_config)
        sanitized_generate_config = self._sanitize_generate_config(generate_config)
        if cache_salt is not None and not use_native_cache_salt:
            sanitized_generate_config["cache_salt"] = cache_salt
        if not structured_reasoning and self._use_legacy_constraints(
            sanitized_generate_config, anthropic
        ):
            prompt = await self._close_reasoning_input(prompt)
        logger.debug(
            "Enter generate, prompt: %s, generate config: %s",
            prompt,
            redact_cache_salt(generate_config),
        )

        lora_request = self._get_lora_request(
            sanitized_generate_config.pop("lora_name")
        )

        stream = sanitized_generate_config.pop("stream")
        stream_options = sanitized_generate_config.pop("stream_options", None)
        include_usage = (
            stream_options.get("include_usage", False)
            if isinstance(stream_options, dict)
            else False
        )

        if VLLM_INSTALLED and VLLM_VERSION >= version.parse("0.6.3"):
            # guided decoding only available for vllm >= 0.6.3;
            # GuidedDecodingParams / StructuredOutputsParams are resolved at
            # module load by _init_guided_decoding_classes().
            # Extract guided decoding parameters
            guided_params: dict[str, Any] = {}
            guided_json = sanitized_generate_config.pop("guided_json", None)
            # Check `is not None` rather than truthiness so a valid empty
            # schema ({}) is forwarded to vLLM instead of being dropped.
            if guided_json is not None:
                guided_params["json"] = guided_json

            guided_regex = sanitized_generate_config.pop("guided_regex", None)
            if guided_regex:
                guided_params["regex"] = guided_regex

            guided_choice = sanitized_generate_config.pop("guided_choice", None)
            if guided_choice:
                guided_params["choice"] = guided_choice

            guided_grammar = sanitized_generate_config.pop("guided_grammar", None)
            if guided_grammar:
                guided_params["grammar"] = guided_grammar

            guided_json_object = sanitized_generate_config.pop(
                "guided_json_object", None
            )
            if guided_json_object:
                guided_params["json_object"] = guided_json_object

            guided_backend = sanitized_generate_config.pop(
                "guided_decoding_backend", None
            )
            if guided_backend:
                guided_params["_backend"] = guided_backend

            guided_whitespace_pattern = sanitized_generate_config.pop(
                "guided_whitespace_pattern", None
            )
            if guided_whitespace_pattern:
                guided_params["whitespace_pattern"] = guided_whitespace_pattern

            # Create GuidedDecodingParams / StructuredOutputsParams if we have any guided parameters
            guided_options = None
            if guided_params and GuidedDecodingParams:
                try:
                    guided_options = GuidedDecodingParams(**guided_params)
                except Exception as e:
                    logger.warning(f"Failed to create GuidedDecodingParams: {e}")
                    guided_options = None
            elif guided_params and StructuredOutputsParams:
                try:
                    guided_options = StructuredOutputsParams(**guided_params)
                except Exception as e:
                    logger.warning(f"Failed to create StructuredOutputsParams: {e}")
                    guided_options = None

            if require_structured and guided_options is None:
                raise NotImplementedError(
                    "vLLM could not construct the required structured output constraint"
                )

            try:
                import inspect

                sp_sig = inspect.signature(SamplingParams)
                unsupported_keys = [
                    key
                    for key in list(sanitized_generate_config.keys())
                    if key not in sp_sig.parameters
                ]
                config_dict = cast(Dict[str, Any], sanitized_generate_config)
                for key in unsupported_keys:
                    config_dict.pop(key, None)
                if unsupported_keys:
                    logger.warning(
                        "Dropping unsupported sampling params for vLLM %s: %s",
                        VLLM_VERSION,
                        unsupported_keys,
                    )
                # For v0.9.2 and similar versions, prioritize guided_decoding over structured_outputs
                # structured_outputs was introduced later (around v0.11.0) and may not accept
                # GuidedDecodingParams in earlier versions even if the parameter exists
                if "guided_decoding" in sp_sig.parameters:
                    sampling_params = SamplingParams(
                        guided_decoding=guided_options, **sanitized_generate_config
                    )
                elif "structured_outputs" in sp_sig.parameters:
                    try:
                        sampling_params = SamplingParams(
                            structured_outputs=guided_options,
                            **sanitized_generate_config,
                        )
                    except TypeError as e:
                        if "structured_outputs" in str(e):
                            if require_structured:
                                raise
                            # structured_outputs parameter exists but doesn't accept GuidedDecodingParams
                            # Fall back to no guided decoding
                            logger.warning(
                                f"structured_outputs parameter failed: {e}. "
                                "Falling back to no guided decoding for vLLM version compatibility."
                            )
                            sampling_params = SamplingParams(
                                **sanitized_generate_config
                            )
                        else:
                            raise
                else:
                    if require_structured:
                        raise NotImplementedError(
                            "This vLLM SamplingParams does not support constrained decoding"
                        )
                    sampling_params = SamplingParams(**sanitized_generate_config)
            except Exception as e:
                if require_structured:
                    raise
                logger.warning(
                    f"Failed to create SamplingParams with guided decoding: {e}"
                )
                sampling_params = SamplingParams(**sanitized_generate_config)
        else:
            # ignore generate configs for older versions
            sanitized_generate_config.pop("guided_json", None)
            sanitized_generate_config.pop("guided_regex", None)
            sanitized_generate_config.pop("guided_choice", None)
            sanitized_generate_config.pop("guided_grammar", None)
            sanitized_generate_config.pop("guided_json_object", None)
            sanitized_generate_config.pop("guided_decoding_backend", None)
            sanitized_generate_config.pop("guided_whitespace_pattern", None)
            import inspect

            sp_sig = inspect.signature(SamplingParams)
            unsupported_keys = [
                key
                for key in list(sanitized_generate_config.keys())
                if key not in sp_sig.parameters
            ]
            config_dict = cast(Dict[str, Any], sanitized_generate_config)
            for key in unsupported_keys:
                config_dict.pop(key, None)
            if unsupported_keys:
                logger.warning(
                    "Dropping unsupported sampling params for vLLM %s: %s",
                    VLLM_VERSION,
                    unsupported_keys,
                )
            sampling_params = SamplingParams(**sanitized_generate_config)

        from ..xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag

        session = (generate_config or {}).get(CACHE_SESSION_ARG)
        if (
            isinstance(session, CacheSessionTag)
            and self.supports_agent_cache_lifecycle()
        ):
            sampling_params.extra_args = {
                CACHE_SESSION_ARG: session.to_dict(),
                "kv_transfer_params": {CACHE_SESSION_ARG: session.to_dict()},
            }

        if generate_config and "_pd_kv_transfer_params" in generate_config:
            from .xavier.transport import uses_direct_handoff

            if self._nixl_config is None and not uses_direct_handoff(
                self._xavier_config
            ):
                raise ValueError("KV handoff requires NIXL or Xavier direct PD")
            sampling_params.extra_args = {
                **(sampling_params.extra_args or {}),
                "kv_transfer_params": generate_config["_pd_kv_transfer_params"],
            }

        prompt_or_token_ids: Union[str, Dict[str, Any], List[int]] = prompt
        if sampling_params.max_tokens is None:
            # no max_tokens set, try to get the max tokens
            # this requires tokenizing
            tokenizer = await self._get_tokenizer(lora_request)
            prompt_or_token_ids = await self._gen_tokens_prompt(
                tokenizer,
                prompt,
                sanitized_generate_config,  # type: ignore
            )
            sampling_params.max_tokens = max_tokens = self._context_length - len(  # type: ignore
                prompt_or_token_ids["prompt_token_ids"]  # type: ignore
            )
            logger.debug("No max_tokens set, setting to: %s", max_tokens)

        if not request_id:
            request_id = str(uuid.uuid1())

        xavier_config = getattr(self, "_xavier_config", None)
        if (
            xavier_config
            and xavier_config.get("heterogeneous")
            and generate_config
            and "_pd_kv_transfer_params" in generate_config
        ):
            from ..xavier.pd_contract import prepare_pd_request

            if isinstance(prompt_or_token_ids, str):
                prompt_or_token_ids = await self._gen_tokens_prompt(
                    await self._get_tokenizer(lora_request),
                    prompt_or_token_ids,
                    cast(dict, sanitized_generate_config),
                )
            if isinstance(prompt_or_token_ids, list):
                prompt_or_token_ids = {"prompt_token_ids": prompt_or_token_ids}
            await prepare_pd_request(
                xavier_config,
                cast(Dict[str, Any], prompt_or_token_ids)["prompt_token_ids"],
                sampling_params.extra_args["kv_transfer_params"],
                cache_salt,
            )

        if use_native_cache_salt:
            if isinstance(prompt_or_token_ids, str):
                prompt_or_token_ids = {"prompt": prompt_or_token_ids}
            elif isinstance(prompt_or_token_ids, list):
                prompt_or_token_ids = {"prompt_token_ids": prompt_or_token_ids}
            prompt_or_token_ids = {**prompt_or_token_ids, "cache_salt": cache_salt}

        assert self._engine is not None
        start_wall_time = time.time()
        start_perf = time.perf_counter()
        logger.debug(
            "Generate start, request_id: %s, stream: %s, start_time: %s",
            request_id,
            stream,
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_wall_time)),
        )

        def submit():
            assert self._engine is not None
            stream = self._engine.generate(
                prompt_or_token_ids,
                sampling_params,
                request_id,
                lora_request=lora_request,
                **({"priority": priority} if priority else {}),
            )
            return self._track_engine_request(request_id, stream)

        diagnostics = inference_diagnostics.current_chat.get()
        admission = getattr(self, "_prefill", None)
        if admission is None:
            results_generator = submit()
        else:
            # Keep vLLM's input form, tokenizer flags and multimodal behavior.
            prompt_dict = (
                prompt_or_token_ids if isinstance(prompt_or_token_ids, dict) else {}
            )
            ids = (
                prompt_or_token_ids
                if isinstance(prompt_or_token_ids, list)
                else prompt_dict.get("prompt_token_ids")
            )
            text = (
                prompt_or_token_ids
                if isinstance(prompt_or_token_ids, str)
                else prompt_dict.get("prompt")
            )
            # Avoid running a second tokenizer for ordinary small text.
            # A byte-based upper estimate with room for special tokens
            # suffices far below the long-prompt threshold.
            estimate = admission.policy.long_tokens
            if (
                ids is None
                and isinstance(text, str)
                and not prompt_dict.get("multi_modal_data")
                and len(text) * 4 + 8 < estimate
            ):
                estimate = len(text.encode("utf-8", errors="replace")) + 8
            elif ids is None and isinstance(text, str):
                try:
                    tokenizer = await self._get_tokenizer(lora_request)
                    if (
                        inference_diagnostics.MM_ADMISSION
                        and prompt_dict.get("multi_modal_data")
                        and lora_request is None
                        and getattr(admission.policy, "mm_reuse_token_ids", None)
                    ):
                        from . import mm_shadow

                        # Admission only. vLLM still receives the original prompt.
                        ids = mm_shadow.reuse_ids(
                            self,
                            inference_diagnostics.mm_handle.get(),
                            text,
                            tokenizer,
                            dict(sanitized_generate_config),
                            cache_salt,
                        )
                    if ids is None:
                        ids = await asyncio.to_thread(
                            self._tokenize,
                            tokenizer,
                            text,
                            dict(sanitized_generate_config),
                        )
                except Exception:
                    # The estimate is optional. The engine still validates the
                    # original prompt if the shared tokenizer is busy or unavailable.
                    logger.debug("Prefill token estimate unavailable", exc_info=True)
            resident = 0
            resident_probe = None
            count = len(ids) if ids is not None else estimate
            if (
                ids
                and count >= admission.policy.long_tokens
                and not lora_request
                and not prompt_dict.get("multi_modal_data")
                and getattr(sampling_params, "prompt_logprobs", None) is None
                and not getattr(sampling_params, "skip_reading_prefix_cache", False)
                and (self._model_config or {}).get("enable_prefix_caching") is not False
            ):
                from .prefill_cache import SnapshotPrefix

                engine_config = getattr(self._engine, "vllm_config", None)
                transfer = getattr(engine_config, "kv_transfer_config", None)
                cache = getattr(engine_config, "cache_config", None)
                tracker = (xavier_config or {}).get("block_tracker_uid")
                hybrid = tracker and self._publishes_xavier_routing_prefixes()
                snapshots = None
                if (
                    tracker
                    and getattr(transfer, "kv_connector", None) == "XavierConnector"
                    and (
                        xavier_config.get("world_size", 0) > 2
                        or xavier_config.get("cache_backend", {}).get("name")
                        == "lmcache"
                    )
                ):
                    snapshots = SnapshotPrefix(
                        ids, cache_salt, getattr(engine_config, "parallel_config", None)
                    )
                if getattr(cache, "enable_prefix_caching", True) and (
                    hybrid or snapshots or getattr(self, "_prefill_events", None)
                ):
                    resident_probe = partial(
                        self._resident_prefill_tokens, ids, cache_salt, snapshots
                    )
                    resident = await resident_probe()
            schedule = admission.submit
            shadow = None
            if inference_diagnostics.MM_SHADOW and prompt_dict.get("multi_modal_data"):
                from . import mm_shadow

                shadow = await mm_shadow.observe(
                    self,
                    ids,
                    prompt_dict,
                    cache_salt,
                    sampling_params,
                    lora_request,
                    inference_diagnostics.mm_handle.get(),
                    request_id,
                )
                if shadow is not None:
                    count, resident, resident_probe = mm_shadow.admit(
                        self, shadow, count, sampling_params, cache_salt
                    )
                    if shadow.get("active"):
                        schedule = partial(mm_shadow.submit, admission)
            # The generator can be advanced in a different actor task. Capture
            # the internal reservation here, not at the first stream read.
            route = chat_route.get()
            if route is not None and not prompt_dict.get("multi_modal_data"):
                schedule = partial(schedule, route=route)
            if diagnostics is not None:
                schedule = partial(schedule, diagnostics=diagnostics)
            results_generator = schedule(
                request_id,
                count,
                submit,
                resident,
                shadow=shadow,
                resident_probe=resident_probe,
                # A multi-sample request can occupy several native slots. An
                # estimated length cannot establish full KV reservation either.
                allow_fast=(
                    ids is not None
                    and not prompt_dict.get("multi_modal_data")
                    and getattr(sampling_params, "n", None) == 1
                    and getattr(sampling_params, "best_of", None) in (None, 1)
                ),
                scope=(
                    hashlib.blake2b(cache_salt.encode(), digest_size=16).digest()
                    if cache_salt and count >= admission.policy.long_tokens
                    else b""
                ),
            )

        async def stream_results() -> AsyncGenerator[CompletionChunk, None]:
            previous_texts = [""] * sanitized_generate_config["n"]
            muse_stream = (
                MuseVLLMStream()
                if is_muse_family(getattr(self, "model_family", None))
                else None
            )
            previous_logprobs_counts = [0] * sanitized_generate_config["n"]
            prompt_tokens, completion_tokens, total_tokens = 0, 0, 0
            usage = CompletionUsage(
                prompt_tokens=0, completion_tokens=0, total_tokens=0
            )
            complete_response = ""
            match_tool_call_tmp_results: List[CompletionChunk] = []
            is_match_tool_call = False
            chunk = None
            finish_reason = None
            latest_outputs: Dict[int, Any] = {}
            sent_prompt_scores = False
            async for _request_output in results_generator:
                if _request_output.finished:
                    self._log_pd_request_metrics(_request_output)
                chunk, finish_reason = self._convert_request_output_to_completion_chunk(
                    request_id=request_id,
                    model=self.model_uid,
                    request_output=_request_output,
                    include_stop_sequence=anthropic,
                )

                if not sent_prompt_scores and getattr(
                    _request_output, "prompt_logprobs", None
                ):
                    chunk["prompt_logprobs"] = self._prompt_logprobs(
                        _request_output.prompt_logprobs
                    )
                    sent_prompt_scores = True
                if muse_stream is not None:
                    prepare_vllm_scores(_request_output, chunk["choices"])
                for position, choice in enumerate(chunk["choices"]):
                    # Index by sample: vLLM V1 can return the n samples in
                    # separate outputs, in any order.
                    i = choice["index"]
                    delta = choice["text"][len(previous_texts[i]) :]
                    previous_texts[i] = choice["text"]
                    choice["text"] = delta
                    logprobs = choice["logprobs"]
                    if logprobs is not None:
                        current_count = len(logprobs["tokens"])
                        choice["logprobs"] = self._slice_logprobs(
                            logprobs, previous_logprobs_counts[i]
                        )
                        previous_logprobs_counts[i] = current_count
                    if muse_stream is not None:
                        delta = muse_stream.process(
                            choice, _request_output, position, tools
                        )
                    complete_response += delta

                usage = self._get_completion_usage(
                    _request_output,
                    self._collect_sample_outputs(latest_outputs, _request_output),
                )
                if diagnostics is not None and _request_output.finished:
                    diagnostics.vllm_output(_request_output, usage)
                prompt_tokens = usage["prompt_tokens"]
                completion_tokens = usage["completion_tokens"]
                total_tokens = usage["total_tokens"]
                chunk["usage"] = usage

                if tools and not getattr(
                    getattr(self, "tool_parser", None),
                    "handles_tool_call_marker",
                    False,
                ):
                    """
                    The qwen2 tool call returns format like this:
                    <tool_call>
                    {...}
                    </tool_call>
                    Here is to match this.
                    """
                    if (len(QWEN_TOOL_CALL_SYMBOLS[0]) > len(complete_response)) and (
                        not QWEN_TOOL_CALL_SYMBOLS[0].startswith(complete_response)
                    ):
                        for c in match_tool_call_tmp_results:
                            yield c
                        match_tool_call_tmp_results.clear()
                        yield chunk
                    elif (len(QWEN_TOOL_CALL_SYMBOLS[0]) > len(complete_response)) and (
                        QWEN_TOOL_CALL_SYMBOLS[0].startswith(complete_response)
                    ):
                        match_tool_call_tmp_results.append(chunk)
                    else:
                        assert len(QWEN_TOOL_CALL_SYMBOLS[0]) <= len(complete_response)
                        if not is_match_tool_call and complete_response.startswith(
                            QWEN_TOOL_CALL_SYMBOLS[0]
                        ):
                            is_match_tool_call = True
                            match_tool_call_tmp_results.clear()

                        if not is_match_tool_call:
                            for c in match_tool_call_tmp_results:
                                yield c
                            match_tool_call_tmp_results.clear()
                            yield chunk
                        else:
                            chunk["choices"][0]["text"] = complete_response
                else:
                    yield chunk

            if is_match_tool_call:
                assert chunk is not None
                yield chunk

            elapsed = time.perf_counter() - start_perf
            completion_tps = (
                completion_tokens / elapsed if elapsed > 0 else completion_tokens
            )
            total_tps = total_tokens / elapsed if elapsed > 0 else total_tokens
            logger.debug(
                "Generate finished, request_id: %s, stop reason: %s, prompt tokens: %s, "
                "completion tokens: %s, all tokens: %s, elapsed: %.3fs, "
                "throughput: completion %.2f tok/s, total %.2f tok/s",
                request_id,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                elapsed,
                completion_tps,
                total_tps,
            )

            # match OpenAI API stream: one terminal chunk per sample
            terminal: List[Tuple[int, Optional[str], Optional[str]]] = []
            if sanitized_generate_config["n"] > 1 and latest_outputs:
                # Each sample finishes on its own, with its own reason.
                for index in sorted(latest_outputs):
                    output = latest_outputs[index]
                    stop_sequence = getattr(output, "stop_reason", None)
                    if not (
                        anthropic
                        and output.finish_reason == "stop"
                        and isinstance(stop_sequence, str)
                    ):
                        stop_sequence = None
                    terminal.append((index, output.finish_reason, stop_sequence))
            else:
                last_choice: Dict[str, Any] = (
                    dict(chunk["choices"][0]) if chunk and chunk["choices"] else {}
                )
                terminal.append((0, finish_reason, last_choice.get("stop_sequence")))
            for index, reason, stop_sequence in terminal:
                final_chunk = generate_completion_chunk(
                    chunk_text="",
                    finish_reason=reason,
                    chunk_id=request_id,
                    model_uid=self.model_uid,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    stop_sequence=stop_sequence,
                )
                final_chunk["choices"][0]["index"] = index
                final_chunk["usage"] = usage
                yield final_chunk

            if include_usage:
                chunk = CompletionChunk(
                    id=request_id,
                    object="text_completion",
                    created=int(time.time()),
                    model=self.model_uid,
                    choices=[],
                )
                chunk["usage"] = usage
                yield chunk

        if stream:
            return stream_results()
        else:
            final_output = None
            multiple_samples = sanitized_generate_config.get("n", 1) > 1
            final_outputs: Dict[int, Any] = {}
            prompt_scores = None
            async for request_output in results_generator:
                final_output = request_output
                if getattr(request_output, "prompt_logprobs", None):
                    prompt_scores = request_output.prompt_logprobs
                if multiple_samples:
                    self._collect_sample_outputs(final_outputs, request_output)

            assert final_output is not None
            if multiple_samples:
                # The last output may hold only the samples that finished last.
                final_output.outputs = self._collect_sample_outputs(
                    final_outputs, final_output
                )
            transfer = getattr(final_output, "kv_transfer_params", None)
            if (
                xavier_config
                and xavier_config.get("heterogeneous")
                and isinstance(transfer, dict)
                and transfer.get("xavier_error")
            ):
                raise RuntimeError(transfer["xavier_error"])
            self._log_pd_request_metrics(final_output)
            completion = self._convert_request_output_to_completion(
                request_id,
                model=self.model_uid,
                request_output=final_output,
                include_stop_sequence=anthropic,
            )
            if prompt_scores is not None:
                completion["prompt_logprobs"] = self._prompt_logprobs(prompt_scores)
            if is_muse_family(getattr(self, "model_family", None)):
                prepare_vllm_scores(final_output, completion["choices"], tools)
            if diagnostics is not None:
                diagnostics.vllm_output(final_output, completion["usage"])
            from .xavier.transport import uses_direct_handoff

            if (
                self._nixl_config is not None and self._nixl_config["role"] == "prefill"
            ) or (
                uses_direct_handoff(self._xavier_config)
                and self._xavier_config.get("role") == "prefill"
            ):
                completion["_pd_kv_transfer_params"] = getattr(
                    final_output, "kv_transfer_params", None
                )
            return completion

    def _log_pd_request_metrics(self, output: Any) -> None:
        config = self._nixl_config or self._xavier_config
        metrics = getattr(output, "metrics", None)
        if not config or metrics is None or not logger.isEnabledFor(logging.DEBUG):
            return
        fields = (
            (
                "arrival_time",
                "queued_ts",
                "scheduled_ts",
                "first_token_ts",
                "last_token_ts",
                "first_token_latency",
            )
            if VLLM_VERSION >= version.parse("0.21.0")
            else (
                "arrival_time",
                "first_scheduled_time",
                "first_token_time",
                "finished_time",
                "time_in_queue",
                "scheduler_time",
                "model_forward_time",
                "model_execute_time",
            )
        )
        values = {name: getattr(metrics, name, None) for name in fields}
        logger.debug(
            "PD engine metrics: model=%s role=%s request=%s metrics=%s",
            self.model_uid,
            config.get("role"),
            output.request_id,
            values,
        )

    def _track_engine_request(self, request_id: str, results_generator: Any) -> Any:
        """Track a vLLM request and abort it when consumption ends early."""
        self._active_request_ids.add(request_id)
        results_iterator = aiter(results_generator)

        async def tracked_results():
            completed = False
            terminal = False
            context_error: Optional[ContextLengthExceeded] = None
            try:
                try:
                    async for request_output in results_iterator:
                        if hasattr(self, "_autoscaling_abort_at") and getattr(
                            request_output, "finished", False
                        ):
                            terminal = True
                            self._active_request_ids.discard(request_id)
                        # vLLM V1 reports failed KV loads as terminal outputs, not
                        # exceptions. Raise before either completion conversion path.
                        if any(
                            output.finish_reason == "error"
                            for output in getattr(request_output, "outputs", ())
                        ):
                            raise RuntimeError(
                                f"vLLM request {request_id} failed "
                                "(finish_reason=error)"
                            )
                        yield request_output
                    completed = True
                except Exception as exc:
                    # vLLM may reject an overlong prompt (e.g. in its 0.32
                    # renderer) with an engine exception type the API process
                    # cannot import.  Replace it before it crosses the actor.
                    context_error = normalize_vllm_context_error(
                        exc, getattr(self, "_context_length", None)
                    )
                    if context_error is None:
                        raise
                # Raise outside the handler so the vLLM exception is not kept
                # as __context__ on the actor-serialized replacement.
                if context_error is not None:
                    raise context_error
            finally:
                try:
                    if not completed and not terminal:
                        await self.abort_request(request_id)
                except Exception:
                    logger.exception(
                        "Failed to abort interrupted vLLM request: %s", request_id
                    )
                finally:
                    self._active_request_ids.discard(request_id)
                    if not completed:
                        close = getattr(results_iterator, "aclose", None)
                        if close is not None:
                            try:
                                close_result = close()
                                if inspect.isawaitable(close_result):
                                    await close_result
                            except Exception:
                                logger.debug(
                                    "Failed to close interrupted vLLM result "
                                    "iterator: %s",
                                    request_id,
                                    exc_info=True,
                                )

        return tracked_results()

    async def abort_request(self, request_id: str) -> str:
        """Abort an active request in the underlying asynchronous vLLM engine."""
        from ...scheduler.core import AbortRequestMessage

        admission = getattr(self, "_prefill", None)
        if admission is not None and admission.abort(request_id):
            return AbortRequestMessage.DONE.name
        if self._engine is None or request_id not in self._active_request_ids:
            return AbortRequestMessage.NOT_FOUND.name

        abort = getattr(self._engine, "abort", None)
        if abort is None:
            return AbortRequestMessage.NO_OP.name

        # Claim the request before awaiting so concurrent aborts cannot invoke the
        # engine twice. Restore it if the engine rejects the abort, allowing the
        # stream cleanup path (or a later explicit abort) to retry.
        self._active_request_ids.discard(request_id)
        reporting = hasattr(self, "_autoscaling_abort_at")
        if reporting:
            self._autoscaling_abort_at = time.monotonic()
            self._autoscaling_pending_aborts += 1

        async def submit_abort() -> None:
            try:
                result = abort(request_id)
                if inspect.isawaitable(result):
                    await result
            except BaseException:
                self._active_request_ids.add(request_id)
                if reporting:
                    self._autoscaling_abort_failed_at = time.monotonic()
                raise
            finally:
                if reporting:
                    self._autoscaling_pending_aborts -= 1

        if reporting:
            await finish_before_cancelling(submit_abort())
        else:
            await submit_abort()

        logger.info("Aborted vLLM request: %s", request_id)
        return AbortRequestMessage.DONE.name

    async def _confirm_aborted_engine_idle(self) -> None:
        engine = self._engine
        barrier = getattr(engine, "is_sleeping", None)
        if not inspect.iscoroutinefunction(barrier):
            return
        aborted_at = self._autoscaling_abort_at
        try:
            # The utility RPC shares the ordered V1 EngineCore input channel
            # with abort. It gets a reply even when the scheduler emits no stats.
            await asyncio.wait_for(barrier(), timeout=0.2)
        except Exception:
            logger.debug("Could not confirm vLLM abort at EngineCore", exc_info=True)
            return
        if (
            self._engine is engine
            and not self._active_request_ids
            and self._autoscaling_abort_at == aborted_at
            and not self._autoscaling_pending_aborts
        ):
            self._autoscaling_abort_confirmed_at = time.monotonic()


class VLLMChatModel(VLLMModel, ChatModelMixin):
    replica_autoscaling = "native"

    @classmethod
    def validate_launch(cls, llm_family: "LLMFamilyV2") -> None:
        if llm_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            error = _minicpm5_moe_vllm_error(llm_family)
            if error:
                raise ValueError(error)
        if llm_family.model_name in HY_MT3_MODEL_NAMES:
            effective_version = _get_effective_vllm_version_for_family(llm_family)
            if effective_version < HY_MT3_MIN_VLLM_VERSION:
                raise ValueError(
                    f"{llm_family.model_name} requires vLLM >= {HY_MT3_MIN_VLLM_VERSION} "
                    f"(found {effective_version})"
                )

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if llm_spec.model_format not in [
            "pytorch",
            "gptq",
            "awq",
            "fp4",
            "fp8",
            "bnb",
            "ggufv2",
        ]:
            return (
                False,
                "vLLM chat mode supports pytorch/gptq/awq/fp4/fp8/bnb/ggufv2 formats only",
            )
        model_family = llm_family.model_family or llm_family.model_name
        if model_family == "glm-5.3":
            if _get_effective_vllm_version_for_family(llm_family) < version.parse(
                "0.28.0"
            ):
                return False, "GLM-5.3 requires vLLM >= 0.28.0"
        is_ling3 = llm_family.has_architecture("BailingMoeV3ForCausalLM")
        if is_ling3:
            if llm_spec.model_format not in ("pytorch", "fp8", "fp4"):
                return False, "Ling-3.0 vLLM supports pytorch/fp8/fp4 checkpoints only"
            if _get_effective_vllm_version_for_family(llm_family) < version.parse(
                "0.28.0"
            ):
                return False, "Ling-3.0 requires vLLM >= 0.28.0"
        if llm_spec.model_format == "pytorch":
            if not cls._supports_pytorch_quantization(llm_spec):
                return False, _PYTORCH_QUANTIZATION_UNSUPPORTED_REASON
        if llm_spec.model_format == "awq":
            if not any(q in quantization for q in ("4", "8")):
                return False, "awq quantization must be 4 or 8 bit for vLLM chat"
        if llm_spec.model_format == "gptq":
            if VLLM_INSTALLED and VLLM_VERSION >= version.parse("0.3.3"):
                if not any(q in quantization for q in ("3", "4", "8")):
                    return False, "gptq quantization must be 3/4/8 bit for vLLM >=0.3.3"
            else:
                if "4" not in quantization:
                    return False, "gptq quantization must be 4 bit for vLLM <0.3.3"
        is_hy_mt3 = llm_family.model_name in HY_MT3_MODEL_NAMES
        if llm_spec.model_format == "ggufv2":
            if is_hy_mt3:
                return False, "Hy-MT3 GGUF checkpoints require llama.cpp"
            if not (VLLM_INSTALLED and VLLM_VERSION >= version.parse("0.8.2")):
                return False, "ggufv2 support requires vLLM >= 0.8.2"
        if (
            llm_family.has_architecture("Qwen3_5MoeForCausalLM")
            and VLLM_INSTALLED
            and VLLM_VERSION < version.parse("0.27.0")
            and not _virtual_env_allows_missing_vllm()
        ):
            return False, "Qwen3_5MoeForCausalLM requires vLLM >= 0.27.0"
        supported_architectures = list(VLLM_SUPPORTED_CHAT_MODELS)
        if llm_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            error = _minicpm5_moe_vllm_error(llm_family)
            if error:
                return False, error
            _append_unique(supported_architectures, MINICPM5_MOE_ARCHITECTURE)
        if is_ling3:
            _append_unique(supported_architectures, "BailingMoeV3ForCausalLM")
        if (
            is_hy_mt3
            and _get_effective_vllm_version_for_family(llm_family)
            >= HY_MT3_MIN_VLLM_VERSION
        ):
            # The Hy-MT3 virtualenv installs a supporting version even when
            # these architectures were absent from the host runtime's registry.
            _append_unique(
                supported_architectures, "HunYuanDenseV1ForCausalLM", "HYV3ForCausalLM"
            )
        if not llm_family.matches_supported_architectures(supported_architectures):
            return (
                False,
                f"Model architectures {llm_family.architectures} are not supported by vLLM chat",
            )
        if "chat" not in llm_family.model_ability:
            return False, "vLLM chat engine requires chat ability"
        if not VLLM_INSTALLED and not _virtual_env_allows_missing_vllm():
            return False, _VLLM_IMPORT_ERROR or "vLLM could not be loaded"
        return True

    def _sanitize_chat_config(
        self,
        generate_config: Optional[Dict] = None,
    ) -> Dict:
        if not generate_config:
            generate_config = {}

        if "reasoning" not in getattr(self.model_family, "model_ability", []):
            if not generate_config.get("stop") and self.model_family.stop:
                generate_config["stop"] = self.model_family.stop.copy()
            if (
                not generate_config.get("stop_token_ids")
                and self.model_family.stop_token_ids
            ):
                generate_config["stop_token_ids"] = (
                    self.model_family.stop_token_ids.copy()
                )

        # if response_format exists，generate guided_json
        if "response_format" in generate_config:
            resp_format = generate_config["response_format"]
            if (
                isinstance(resp_format, dict)
                and resp_format.get("type") == "json_schema"
                and "json_schema" in resp_format
            ):
                schema = resp_format["json_schema"].get("schema_")
                if schema:
                    generate_config["guided_json"] = schema

        return generate_config

    @staticmethod
    def is_tool_call_chunk_start(chunk):
        return chunk["choices"][0]["text"].startswith(QWEN_TOOL_CALL_SYMBOLS[0])

    @staticmethod
    def is_tool_call_chunk_end(chunk):
        return chunk["choices"][0]["text"].endswith(QWEN_TOOL_CALL_SYMBOLS[1])

    async def _prepare_chat_inputs(
        self, messages: List[Dict], generate_config: Optional[Dict]
    ):
        # Preprocess messages to ensure content is not None
        messages = self.prefill_messages(messages)

        tools = (
            list(generate_config.pop("tools", None) or []) if generate_config else None
        )
        model_family = self.model_family.model_family or self.model_family.model_name
        chat_template_kwargs = (
            self._get_chat_template_kwargs_from_generate_config(
                generate_config, self.reasoning_parser
            )
            or {}
        )
        if model_family == "glm-5.3":
            # The shared parser normalizes this always-thinking model. Pass
            # the effective mode to decoding too, to retain special tokens.
            generate_config = dict(generate_config or {})
            generate_config["chat_template_kwargs"] = chat_template_kwargs
        chat_context_var.set(chat_template_kwargs)
        full_context_kwargs = chat_template_kwargs.copy()
        if tools:
            group = self.model_family.chat_tool_parser_group
            if group == "kimi-k3" or group in CHAT_TEMPLATE_TOOL_PARSER_GROUPS:
                full_context_kwargs["tools"] = tools
        chat_template = self.model_family.chat_template
        if self.model_family.has_architecture("Spark2_5ForCausalLM"):
            # The official checkpoint supplies its chat template in tokenizer_config.
            chat_template = None
        assert chat_template is not None or self.model_family.has_architecture(
            "Spark2_5ForCausalLM"
        )

        generate_config = self._sanitize_chat_config(generate_config)
        lora_request = self._get_lora_request(generate_config.get("lora_name"))
        tokenizer = await self._get_tokenizer(lora_request)
        logger.debug("tokenizer class: %s", type(tokenizer).__name__)
        full_prompt = self.get_full_context(
            messages,
            chat_template,
            tokenizer=tokenizer,
            **full_context_kwargs,
        )
        full_prompt = drop_repeated_bos(full_prompt, tokenizer)

        return full_prompt, tools, chat_template_kwargs, generate_config

    @vllm_check
    async def async_chat(
        self,
        messages: List[Dict],
        generate_config: Optional[Dict] = None,
        request_id: Optional[str] = None,
    ) -> Union[ChatCompletion, AsyncGenerator[ChatCompletionChunk, None]]:
        generate_config = dict(generate_config or {})
        continuous_usage = continuous_usage_requested(generate_config)
        anthropic = generate_config.pop("_anthropic_request", False)
        if (anthropic and is_forced_tool_choice(generate_config)) or (
            self._uses_openai_forced_tools(generate_config)
        ):
            return await self._forced_tool_chat(
                messages, generate_config, request_id, anthropic=anthropic
            )
        self._prepare_openai_json_thinking(generate_config, anthropic)
        plain_json = self._use_legacy_constraints(generate_config, anthropic)
        parallel_tool_calls = generate_config.pop("parallel_tool_calls", True)
        self._normalize_tool_choice_for_prompt(generate_config)
        (
            full_prompt,
            tools,
            chat_template_kwargs,
            generate_config,
        ) = await self._prepare_chat_inputs(messages, generate_config)
        generate_config = generate_config or {}
        if anthropic:
            generate_config["_anthropic_request"] = True
        parser = self.reasoning_parser
        chat_template_kwargs = {
            **(chat_template_kwargs or {}),
            "_anthropic_request": anthropic,
        }
        if plain_json:
            full_prompt = self._close_reasoning_prompt(full_prompt, parser)
            parser = None
        full_prompt = self._prepare_structured_reasoning_prompt(
            full_prompt, generate_config, chat_template_kwargs
        )
        stream = generate_config.get("stream", False)
        hide_reasoning = self._force_structured_reasoning_extraction(
            generate_config, chat_template_kwargs
        )
        parse_harmony = (
            _is_gpt_oss_model(getattr(self, "model_family", None)) and not tools
        )
        structured_output = plain_json or (
            (generate_config.get("response_format") or {}).get("type")
            in {"json_schema", "json_object"}
            or generate_config.get("guided_json") is not None
            or bool(generate_config.get("guided_json_object"))
        )
        expose_reasoning = chat_template_kwargs.get(
            "reasoning_content",
            getattr(self.reasoning_parser, "reasoning_content", False),
        )

        if stream:
            agen = await self.async_generate(
                full_prompt, generate_config, tools, request_id=request_id
            )
            assert isinstance(agen, AsyncGenerator)
            stream_ctx = with_continuous_usage(chat_template_kwargs, continuous_usage)
            if parse_harmony:
                from ..harmony import async_stream_harmony_chat_completion_chunks

                raw_stream = self._async_to_chat_completion_chunks(
                    agen, None, stream_ctx
                )
                return async_stream_harmony_chat_completion_chunks(
                    raw_stream,
                    expose_reasoning=expose_reasoning,
                    structured_output=structured_output,
                )
            if tools:
                result_stream = self._async_to_tool_completion_chunks(
                    agen, with_prompt_reasoning(stream_ctx, full_prompt, parser), tools
                )
            else:
                result_stream = self._async_to_chat_completion_chunks(
                    agen, parser, stream_ctx
                )
            if parallel_tool_calls is False:
                result_stream = cast(
                    AsyncGenerator[ChatCompletionChunk, None],
                    single_tool_stream(result_stream),
                )
            return (
                self._stream_without_reasoning(result_stream)
                if hide_reasoning
                else result_stream
            )
        else:
            c = await self.async_generate(
                full_prompt, generate_config, tools, request_id=request_id
            )
            assert not isinstance(c, AsyncGenerator)
            if tools:
                token = chat_context_var.set(
                    with_prompt_reasoning(chat_template_kwargs, full_prompt, parser)
                )
                try:
                    result = self._post_process_completion(
                        self.model_family, self.model_uid, c, tools
                    )
                finally:
                    chat_context_var.reset(token)
            elif parse_harmony:
                from ..harmony import parse_harmony_chat_completion

                raw_completion = self._to_chat_completion(c, None)
                result = await parse_harmony_chat_completion(
                    raw_completion,
                    expose_reasoning=expose_reasoning,
                    structured_output=structured_output,
                )
            else:
                result = self._to_chat_completion(c, parser)
            if hide_reasoning:
                self._remove_reasoning_content(result)
            if "prompt_logprobs" in c:
                result["prompt_logprobs"] = c["prompt_logprobs"]
            if "_pd_kv_transfer_params" in c:
                result["_pd_kv_transfer_params"] = cast(Dict[str, Any], c)[
                    "_pd_kv_transfer_params"
                ]
            if parallel_tool_calls is False:
                single_tool_completion(result)
            return result


class VLLMMultiModel(VLLMModel, ChatModelMixin):
    replica_autoscaling = "native"

    def _validate_glm_loop_content(self, messages: Sequence[Mapping[str, Any]]) -> None:
        if self.model_family.has_architecture("GlmLoopForConditionalGeneration"):
            for message in messages:
                content = message.get("content")
                if isinstance(content, list) and any(
                    not isinstance(part, dict) or part.get("type") != "text"
                    for part in content
                ):
                    raise InvalidModelRequestError(
                        "GLM-5.4 on vLLM supports text only. Use SGLang or Transformers for images."
                    )

    async def async_preflight_multimodal_request(
        self, messages: List[Dict], config: Optional[Dict] = None
    ) -> VLLMMultimodalPreflightResult:
        self._validate_glm_loop_content(messages)
        return await super().async_preflight_multimodal_request(messages, config)

    def get_anthropic_capabilities(self):
        from dataclasses import replace

        from ....api.protocols.anthropic_capabilities import SupportLevel

        capabilities = super().get_anthropic_capabilities()
        if self.model_family.has_architecture("GlmLoopForConditionalGeneration"):
            return replace(
                capabilities, vision=SupportLevel.UNSUPPORTED, max_images_per_prompt=0
            )
        return capabilities

    @classmethod
    def validate_launch(cls, llm_family: "LLMFamilyV2") -> None:
        error = muse_python_error(llm_family)
        if error:
            raise ValueError(error)
        if (
            llm_family.has_architecture("GlmLoopForConditionalGeneration")
            and not _virtual_env_allows_missing_vllm()
        ):
            error = _glm54_runtime_error()
            if error:
                raise ValueError(error)
        if llm_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            if not _virtual_env_allows_missing_vllm():
                error = _qwen4_runtime_error()
                if error:
                    raise ValueError(error)
            if not XINFERENCE_TRUST_REMOTE_CODE:
                raise ValueError(
                    "Qwen4's native tokenizer requires XINFERENCE_TRUST_REMOTE_CODE=1"
                )

    def load(self):
        if self.model_family.has_architecture("GlmLoopForConditionalGeneration"):
            error = _glm54_runtime_error()
            if error:
                raise ValueError(error)
        if self.model_family.has_architecture("MuseSparkForConditionalGeneration"):
            # The worker may have imported this module before activating the model virtualenv.
            with dependency_import_guard("vllm"):
                import vllm

            installed = _get_vllm_runtime_version(vllm.__version__)
            if installed < MUSE_MIN_VLLM_VERSION:
                raise ValueError(
                    f"Muse-Spark-Open requires vLLM >= {MUSE_MIN_VLLM_VERSION}; found {installed}"
                )
        if self.model_family.has_architecture("HYV4VLForConditionalGeneration"):
            with dependency_import_guard("vllm"):
                import vllm

            installed = _get_vllm_runtime_version(vllm.__version__)
            if installed < version.parse("0.35.0"):
                raise ValueError(f"Hy4 requires vLLM >= 0.35.0; found {installed}")
        if self.model_family.has_architecture("KimiK31ForConditionalGeneration"):
            # A reused virtualenv can differ from the version declared by the family.
            with dependency_import_guard("vllm"):
                import vllm

            installed = _get_vllm_runtime_version(vllm.__version__)
            if installed < KIMI_K31_MIN_VLLM_VERSION:
                raise ValueError(
                    f"{self.model_family.model_name} requires vLLM >= "
                    f"{KIMI_K31_MIN_VLLM_VERSION}; found {installed}"
                )
        if self.model_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            # The worker constructs the model before installing its runtime.
            # Check the installed registry in the model subprocess.
            error = _qwen4_runtime_error()
            if error:
                raise ValueError(error)
        return super().load()

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        error = muse_python_error(llm_family)
        if error:
            return False, error
        if (
            not cls._has_cuda_device()
            and not cls._has_mlu_device()
            and not cls._has_vacc_device()
            and not cls._has_musa_device()
        ):
            return (
                False,
                "vLLM multimodal engine requires CUDA or MLU GPUs or VACC GPUs or MUSA GPUs",
            )
        if not cls._is_linux():
            return False, "vLLM multimodal engine is only supported on Linux"
        if llm_spec.model_format not in ["pytorch", "gptq", "awq", "fp4", "fp8", "bnb"]:
            return (
                False,
                "vLLM multimodal engine supports pytorch/gptq/awq/fp4/fp8/bnb formats only",
            )
        if llm_spec.model_format == "pytorch":
            if not cls._supports_pytorch_quantization(llm_spec):
                return False, _PYTORCH_QUANTIZATION_UNSUPPORTED_REASON
        if llm_spec.model_format == "awq":
            if not any(q in quantization for q in ("4", "8")):
                return False, "awq quantization must be 4 or 8 bit for vLLM multimodal"
        if llm_spec.model_format == "gptq":
            if VLLM_INSTALLED and VLLM_VERSION >= version.parse("0.3.3"):
                if not any(q in quantization for q in ("3", "4", "8")):
                    return False, "gptq quantization must be 3/4/8 bit for vLLM >=0.3.3"
            else:
                if "4" not in quantization:
                    return False, "gptq quantization must be 4 bit for vLLM <0.3.3"
        supported_architectures = list(VLLM_SUPPORTED_MULTI_MODEL_LIST)
        if llm_family.has_architecture("GlmLoopForConditionalGeneration"):
            if not _virtual_env_allows_missing_vllm():
                error = _glm54_runtime_error()
                if error:
                    return False, error
            supported_architectures.append("GlmLoopForConditionalGeneration")
        if llm_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            if _virtual_env_allows_missing_vllm():
                if not cls._has_cuda_device():
                    return False, "Qwen4's vLLM virtualenv requires an NVIDIA CUDA GPU."
                declared_version = _get_virtualenv_vllm_version(llm_family)
                if (
                    declared_version is None
                    or declared_version < QWEN4_MIN_VIRTUALENV_VLLM_VERSION
                ):
                    return (
                        False,
                        f"Qwen4's vLLM virtualenv requires vLLM >= {QWEN4_MIN_VIRTUALENV_VLLM_VERSION}.",
                    )
            else:
                error = _qwen4_runtime_error()
                if error:
                    return False, error
            _append_unique(supported_architectures, QWEN4_MOE_ARCHITECTURE)
        effective_version = _get_effective_vllm_version_for_family(llm_family)
        if llm_family.has_architecture("HYV4VLForConditionalGeneration"):
            if effective_version < version.parse("0.35.0"):
                return False, "Hy4 requires vLLM >= 0.35.0"
            supported_architectures.append("HYV4VLForConditionalGeneration")
        if llm_family.has_architecture("MuseSparkForConditionalGeneration"):
            if effective_version < MUSE_MIN_VLLM_VERSION:
                return (
                    False,
                    f"Muse-Spark-Open requires vLLM >= {MUSE_MIN_VLLM_VERSION}",
                )
            _append_unique(supported_architectures, "MuseSparkForConditionalGeneration")
        if llm_family.has_architecture("Qwen4ExpForConditionalGeneration"):
            if effective_version < version.parse("0.30.0.dev0"):
                return (
                    False,
                    "Qwen3.8-Flash-Next requires vLLM >= 0.30.0.dev0 "
                    f"(nightly with Qwen4Exp support); found {effective_version}",
                )
            _append_unique(supported_architectures, "Qwen4ExpForConditionalGeneration")
        if llm_family.has_architecture("MiniCPMV4_7ForConditionalGeneration"):
            if effective_version < MINICPMV47_MIN_VLLM_VERSION:
                return (
                    False,
                    f"MiniCPM-V-4.7 requires vLLM >= {MINICPMV47_MIN_VLLM_VERSION}; "
                    f"found {effective_version}",
                )
            _append_unique(
                supported_architectures, "MiniCPMV4_7ForConditionalGeneration"
            )
        if llm_family.has_architecture("DeepseekV41ForCausalLM"):
            if effective_version < version.parse("0.30.0.dev0"):
                return (
                    False,
                    f"{llm_family.model_name} requires vLLM >= 0.30.0.dev0 "
                    f"(nightly with DeepseekV41 support); found {effective_version}",
                )
            _append_unique(supported_architectures, "DeepseekV41ForCausalLM")
        if effective_version >= version.parse("0.22.0"):
            _append_unique(
                supported_architectures, "MiniCPMV4_6ForConditionalGeneration"
            )
        if effective_version >= version.parse("0.24.0"):
            _append_unique(
                supported_architectures, "MiniMaxM3SparseForConditionalGeneration"
            )
        if effective_version >= version.parse("0.27.0"):
            _append_unique(supported_architectures, "KimiK3ForConditionalGeneration")
        if effective_version >= KIMI_K31_MIN_VLLM_VERSION:
            _append_unique(supported_architectures, "KimiK31ForConditionalGeneration")
        if not llm_family.matches_supported_architectures(supported_architectures):
            return (
                False,
                f"Model architectures {llm_family.architectures} are not supported by vLLM multimodal engine",
            )
        if (
            "vision" not in llm_family.model_ability
            and "audio" not in llm_family.model_ability
            and "omni" not in llm_family.model_ability
        ):
            return (
                False,
                "vLLM multimodal engine requires vision, audio, or omni ability",
            )
        # Align with VLLMChatModel: in virtualenv mode vLLM is installed on
        # demand, so a missing local install must not hide the engine at listing
        # time. Hardware/OS checks above stay unconditional because virtualenv
        # cannot add a GPU or change the OS.
        if not VLLM_INSTALLED and not _virtual_env_allows_missing_vllm():
            return False, _VLLM_IMPORT_ERROR or "vLLM could not be loaded"
        return True

    @staticmethod
    def _attach_video_metadata(
        videos: List[Any], fps_list: Optional[List[Any]]
    ) -> List[Any]:
        attached: List[Any] = []
        for idx, video in enumerate(videos):
            fps = fps_list[idx] if fps_list and idx < len(fps_list) else None
            data = video
            metadata: Dict[str, Any] = {}
            if (
                isinstance(video, tuple)
                and len(video) == 2
                and isinstance(video[1], dict)
            ):
                data = video[0]
                metadata = dict(video[1])

            shape = getattr(data, "shape", None)
            if not shape:
                raise ValueError("Decoded video does not expose a frame dimension")
            total_num_frames = int(shape[0])
            if total_num_frames <= 0:
                raise ValueError("Decoded video contains no frames")

            metadata.setdefault("total_num_frames", total_num_frames)
            metadata.setdefault("frames_indices", list(range(total_num_frames)))
            if fps is not None:
                if fps <= 0:
                    raise ValueError("Video fps must be greater than 0")
                metadata.setdefault("fps", fps)
                metadata.setdefault("duration", total_num_frames / fps)
            if len(shape) >= 3:
                metadata.setdefault("height", int(shape[-2]))
                metadata.setdefault("width", int(shape[-1]))
            attached.append((data, metadata))
        return attached

    @staticmethod
    def _parse_media_limits(
        raw_limit: Any,
    ) -> Tuple[Dict[str, VLLMMultimodalLimit], Dict[str, int]]:
        if isinstance(raw_limit, dict):
            candidate = raw_limit
        else:
            if isinstance(raw_limit, list):
                # Web UI may split the JSON string into multiple list items.
                raw_value = ",".join(str(item).strip() for item in raw_limit)
            else:
                raw_value = str(raw_limit)
            candidate = json.loads(raw_value)
        if not isinstance(candidate, dict):
            raise ValueError("expected an object")
        parsed_counts = {}
        for key, value in candidate.items():
            if not isinstance(key, str):
                raise ValueError("expected string modality names")
            if type(value) is int:
                count_value: Any = value
            elif isinstance(value, dict):
                count_value = value.get("count")
            else:
                count_value = None
            if type(count_value) is not int or count_value < 0:
                raise ValueError(
                    "expected non-negative integer limits or objects "
                    "with a non-negative integer count"
                )
            parsed_counts[key] = cast(int, count_value)
        return copy.deepcopy(candidate), parsed_counts

    @staticmethod
    def validate_launch_config(
        llm_family: "LLMFamilyV2", model_config: Dict[str, Any]
    ) -> None:
        if not llm_family.has_architecture("GlmLoopForConditionalGeneration"):
            return
        # GLM Loop media preprocessing requires vLLM's Rust frontend.
        raw_limit = model_config.get("limit_mm_per_prompt")
        counts: Dict[str, int] = {}
        if raw_limit is not None:
            try:
                _, counts = VLLMMultiModel._parse_media_limits(raw_limit)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid GLM-5.4 limit_mm_per_prompt") from exc
        if any(counts.values()) or parse_bool_launch_arg(
            model_config.get("enable_mm_embeds")
        ):
            raise ValueError(
                "GLM-5.4 on vLLM supports text only. Use SGLang or Transformers for images."
            )

    def _sanitize_model_config(
        self, model_config: Optional[VLLMModelConfig]
    ) -> VLLMModelConfig:
        if self.model_family.has_architecture("GlmLoopForConditionalGeneration"):
            self.validate_launch_config(
                self.model_family, cast(dict, model_config or {})
            )
            model_config = super()._sanitize_model_config(model_config)
            # Only disabled values pass preflight. Normalize UI strings for vLLM.
            if "enable_mm_embeds" in model_config:
                cast(dict, model_config)["enable_mm_embeds"] = False
            self._explicit_limit_mm_per_prompt = {"image": 0, "video": 0}
            model_config["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            return model_config

        had_explicit_limit = bool(
            isinstance(model_config, dict)
            and "limit_mm_per_prompt" in model_config
            and model_config.get("limit_mm_per_prompt") is not None
        )
        model_config = super()._sanitize_model_config(model_config)
        parsed_limit: Optional[Dict[str, VLLMMultimodalLimit]] = None
        parsed_counts: Optional[Dict[str, int]] = None
        if had_explicit_limit:
            raw_limit = model_config.get("limit_mm_per_prompt")
            try:
                parsed_limit, parsed_counts = self._parse_media_limits(raw_limit)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Failed to parse limit_mm_per_prompt %r; using compatibility "
                    "fallback for request preflight: %s",
                    raw_limit,
                    e,
                )
                had_explicit_limit = False

        self._explicit_limit_mm_per_prompt = (
            parsed_counts if had_explicit_limit else None
        )
        if parsed_limit is not None and VLLM_VERSION >= version.parse("0.5.5"):
            model_config["limit_mm_per_prompt"] = parsed_limit
        else:
            # Without an administrator limit, do not impose Xinference's former
            # two-item default on the engine. Request preflight applies that value
            # only when this loaded runtime cannot count expanded media tokens.
            model_config.pop("limit_mm_per_prompt", None)
        return model_config

    def _sanitize_chat_config(
        self,
        generate_config: Optional[Dict] = None,
    ) -> Dict:
        from ..utils import get_stop_token_ids_from_config_file

        if not generate_config:
            generate_config = {}
        if generate_config.get("stop_token_ids", None) is None:
            stop_token_ids = get_stop_token_ids_from_config_file(self.model_path)
            if stop_token_ids is not None:
                generate_config.setdefault("stop_token_ids", stop_token_ids)
            else:
                if self.model_family.stop_token_ids:
                    generate_config.setdefault(
                        "stop_token_ids", self.model_family.stop_token_ids.copy()
                    )
        return generate_config

    async def _gen_tokens_prompt(
        self, tokenizer, prompt: Union[str, dict], config: dict
    ):
        from vllm import TokensPrompt

        if isinstance(prompt, str):
            return await super()._gen_tokens_prompt(tokenizer, prompt, config)

        if "prompt_token_ids" in prompt:
            return prompt

        prompt_str = drop_repeated_bos(prompt["prompt"], tokenizer)
        multi_modal_data = prompt.get("multi_modal_data")

        token_ids = await asyncio.to_thread(
            self._tokenize,
            tokenizer,
            prompt_str,
            config,  # type: ignore
        )
        inputs = TokensPrompt(
            prompt_token_ids=token_ids, multi_modal_data=multi_modal_data
        )
        if prompt.get("mm_processor_kwargs"):
            inputs["mm_processor_kwargs"] = prompt["mm_processor_kwargs"]
        return inputs

    def _handle_base64_media(self, messages, temp_dir):
        import base64
        import binascii
        import mimetypes
        import re
        import tempfile
        from pathlib import Path

        # OpenAI-compatible image_url/video_url content parts carry the URL in
        # a nested ``{"url": ...}`` object.  qwen_omni_utils can consume
        # image data URIs directly, but its video readers require a path/URL,
        # so materialize both modalities consistently before transforming the
        # messages into Qwen's schema.
        data_uri_pattern = re.compile(
            r"data:([a-zA-Z0-9]+/[a-zA-Z0-9.+-]+);base64,(.*)",
            re.IGNORECASE | re.DOTALL,
        )

        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for content in msg["content"]:
                    if isinstance(content, dict):
                        media_key = next(
                            (
                                key
                                for key in ("image_url", "video_url")
                                if key in content
                            ),
                            None,
                        )
                        if media_key and isinstance(content[media_key], dict):
                            url = content[media_key].get("url", "")
                            if isinstance(url, str) and url[:5].lower() == "data:":
                                match = data_uri_pattern.fullmatch(url)
                                if match is None:
                                    raise ValueError(
                                        f"Invalid base64 data URI for {media_key}"
                                    )

                                mime_type, b64_data = match.groups()
                                try:
                                    normalized_b64_data = "".join(b64_data.split())
                                    decoded = base64.b64decode(
                                        normalized_b64_data, validate=True
                                    )
                                except (binascii.Error, ValueError) as exc:
                                    raise ValueError(
                                        f"Invalid base64 data URI for {media_key}"
                                    ) from exc
                                if not decoded:
                                    raise ValueError(
                                        f"Empty base64 data URI for {media_key}"
                                    )

                                clean_mime_type = mime_type.lower()
                                suffix = mimetypes.guess_extension(
                                    clean_mime_type, strict=False
                                )
                                if clean_mime_type in ("image/jpeg", "image/jpg"):
                                    suffix = ".jpg"
                                elif not suffix:
                                    suffix = ".bin"

                                with tempfile.NamedTemporaryFile(
                                    dir=temp_dir, delete=False, suffix=suffix
                                ) as tmp:
                                    tmp.write(decoded)
                                    content[media_key]["url"] = (
                                        Path(tmp.name).as_uri()
                                        if media_key == "video_url"
                                        else tmp.name
                                    )
                                    logger.debug(
                                        "Decoded base64 %s content to temporary file: %s",
                                        media_key,
                                        tmp.name,
                                    )

    async def _get_chat_template_and_tokenizer(self) -> Tuple[Optional[str], Any]:
        chat_template: Optional[str] = self.model_family.chat_template
        tokenizer = None
        if not chat_template:
            tokenizer = await self._get_tokenizer(None)
            if tokenizer is not None:
                chat_template = getattr(tokenizer, "chat_template", None)
        if not chat_template:
            supports_native_renderer = (
                (
                    self.model_family.has_architecture("DeepseekV41ForCausalLM")
                    or self.model_family.chat_tool_parser_group == "kimi-k3"
                )
                and tokenizer is not None
                and callable(getattr(tokenizer, "apply_chat_template", None))
            )
            if not supports_native_renderer:
                raise ValueError(
                    f"chat_template is required for model {self.model_uid}, but none was provided."
                )
        return chat_template, tokenizer

    async def _prepare_chat_inputs(
        self, messages: List[ChatCompletionMessage], generate_config: Optional[Dict]
    ):
        self._validate_glm_loop_content(messages)
        generate_config = dict(generate_config or {})
        omit_hy4_json_tools(
            generate_config,
            getattr(self, "model_family", None),
            native_json=generate_config.get("guided_json") is not None
            or bool(generate_config.get("guided_json_object")),
        )
        tools = (
            list(generate_config.pop("tools", None) or []) if generate_config else None
        )

        model_family = self.model_family.model_family or self.model_family.model_name
        audios, images, videos, video_kwargs = None, None, None, None
        chat_template_kwargs: Dict[str, Any] = {}
        is_minicpmv47 = model_family == "MiniCPM-V-4.7"
        is_qwen4 = self.model_family.has_architecture(QWEN4_MOE_ARCHITECTURE)
        is_deepseek_v41 = self.model_family.has_architecture("DeepseekV41ForCausalLM")
        processor_kwargs: Dict[str, Any] = dict(
            generate_config.pop("mm_processor_kwargs", None) or {}
        )
        max_num_frames = 128
        if is_minicpmv47:
            # vLLM processes MiniCPM video frames through the image processor;
            # frame sampling belongs here, not in the image processor kwargs.
            max_num_frames = processor_kwargs.pop("max_num_frames", 128)
            if (
                isinstance(max_num_frames, bool)
                or not isinstance(max_num_frames, int)
                or max_num_frames < 1
            ):
                raise ValueError("max_num_frames must be a positive integer")
        workspace = contextlib.ExitStack()
        try:
            if "internvl" not in model_family.lower():
                from qwen_omni_utils import (
                    process_audio_info,
                    process_mm_info,
                    process_vision_info,
                )

                # Work on a copy so request messages never retain paths that are
                # removed when the request-level temporary directory is cleaned.
                messages = copy.deepcopy(messages)
                temp_dir = workspace.enter_context(media_workspace("xinference-vllm-"))
                # qwen_omni_utils fetches urls itself and follows redirects, so the
                # bytes have to be pulled here instead.  to_thread: blocking I/O on
                # the model actor's event loop.
                await asyncio.to_thread(materialize_messages_media, messages, temp_dir)
                if (
                    "vision" in self.model_family.model_ability
                    or "omni" in self.model_family.model_ability
                ):
                    self._handle_base64_media(messages, temp_dir)

                # The V4.1 prompt encoder accepts OpenAI image_url parts,
                # while the media readers below need Qwen image parts.
                prompt_messages = messages if is_deepseek_v41 else None
                messages = self._transform_messages(messages)

                if is_qwen4:
                    chat_template_kwargs = qwen4_chat_context(
                        self._get_chat_template_kwargs_from_generate_config(
                            generate_config
                        )
                        or {},
                        cast(ReasoningParser, self.reasoning_parser).enable_thinking,
                    )
                    generate_config["chat_template_kwargs"] = chat_template_kwargs
                    chat_template = None
                    tokenizer = await self._get_tokenizer(None)
                else:
                    chat_template_kwargs = (
                        self._get_chat_template_kwargs_from_generate_config(
                            generate_config, self.reasoning_parser
                        )
                        or {}
                    )
                    if model_family in ("glm-5.4", "Hy4"):
                        generate_config["chat_template_kwargs"] = chat_template_kwargs
                    # V4.1 lets effort="none" override both thinking flags.
                    if (
                        is_deepseek_v41
                        and chat_template_kwargs.get("reasoning_effort") == "none"
                    ):
                        chat_template_kwargs["enable_thinking"] = False
                        chat_template_kwargs["thinking"] = False
                    (
                        chat_template,
                        tokenizer,
                    ) = await self._get_chat_template_and_tokenizer()
                chat_context_var.set(chat_template_kwargs)

                # These readers open files and fetch URLs; async_chat runs on the
                # model actor's event loop, so they must not block it.
                media_messages = await asyncio.to_thread(upright_images, messages)
                if "omni" in self.model_family.model_ability:
                    audios, images, videos, video_kwargs = await asyncio.to_thread(
                        process_mm_info,
                        media_messages,
                        use_audio_in_video=True,
                        return_video_kwargs=True,
                    )
                elif "audio" in self.model_family.model_ability:
                    audios = await asyncio.to_thread(
                        process_audio_info, messages, use_audio_in_video=False
                    )
                    if "vision" in self.model_family.model_ability:
                        images, videos, video_kwargs = await asyncio.to_thread(
                            process_vision_info,
                            media_messages,
                            return_video_kwargs=True,
                        )
                elif "vision" in self.model_family.model_ability:
                    images, videos, video_kwargs = await asyncio.to_thread(  # type: ignore
                        process_vision_info, media_messages, return_video_kwargs=True
                    )

                if is_qwen4:
                    prompt = await asyncio.to_thread(
                        qwen4_prompt_ids,
                        tokenizer,
                        messages,
                        tools,
                        chat_template_kwargs,
                    )
                elif (
                    prompt_messages is not None
                    and VLLM_VERSION is not None
                    and VLLM_VERSION >= version.parse("0.35.0")
                ):
                    # vLLM 0.35+ preserves literal tags in native IDs and reports
                    # image indices after sorting parallel tool results.
                    image_order: List[int] = []
                    render_kwargs = dict(chat_template_kwargs)
                    render_kwargs.update(
                        tokenize=True,
                        return_dict=False,
                        image_order=image_order,
                        tools=tools or None,
                    )
                    prompt = await asyncio.to_thread(
                        self.get_full_context,
                        prompt_messages,
                        chat_template,
                        tokenizer=tokenizer,
                        **render_kwargs,
                    )
                    image_count = len(images) if images else 0
                    if sorted(image_order) != list(range(image_count)):
                        raise ValueError(
                            f"DeepSeek-V4.1 returned invalid image_order {image_order} "
                            f"for {image_count} images"
                        )
                    if images:
                        images = [images[i] for i in image_order]
                else:
                    full_context_kwargs = chat_template_kwargs.copy()
                    if tools and (
                        is_deepseek_v41
                        or self.model_family.chat_tool_parser_group
                        in _MULTI_TOOL_PARSER_GROUPS
                    ):
                        full_context_kwargs["tools"] = tools
                    prompt = self.get_full_context(
                        prompt_messages if prompt_messages is not None else messages,
                        chat_template,
                        tokenizer=tokenizer,
                        **full_context_kwargs,
                    )
            else:
                # get_specific_prompt fetches through load_media_bytes, so the urls
                # only need gating here.
                await asyncio.to_thread(validate_messages_media, messages)
                prompt, images = await asyncio.to_thread(
                    self.get_specific_prompt, model_family, messages
                )
        finally:
            workspace.close()
        use_token_ids = is_qwen4 or (is_deepseek_v41 and isinstance(prompt, list))
        inputs: Dict[str, Any] = {
            ("prompt_token_ids" if use_token_ids else "prompt"): prompt,
            "multi_modal_data": {},
            "mm_processor_kwargs": processor_kwargs,
        }
        if images:
            inputs["multi_modal_data"]["image"] = images
        if videos:
            if is_minicpmv47:
                sampled_videos = []
                for video in videos:
                    if len(video) > max_num_frames:
                        indices = [
                            i * (len(video) - 1) // max(max_num_frames - 1, 1)
                            for i in range(max_num_frames)
                        ]
                        video = (
                            [video[i] for i in indices]
                            if isinstance(video, (list, tuple))
                            else video[indices]
                        )
                    sampled_videos.append(video)
                videos = sampled_videos
            else:
                fps_list = None
                if isinstance(video_kwargs, dict):
                    fps_list = video_kwargs.get("fps")
                videos = self._attach_video_metadata(videos, fps_list)
                if fps_list:
                    inputs["mm_processor_kwargs"]["video_fps"] = fps_list
            inputs["multi_modal_data"]["video"] = videos
        if audios:
            inputs["multi_modal_data"]["audio"] = audios
        if "omni" in self.model_family.model_ability:
            inputs["mm_processor_kwargs"]["use_audio_in_video"] = True
        if inputs["multi_modal_data"] == {}:
            inputs.pop("multi_modal_data")
        if inputs["mm_processor_kwargs"] == {}:
            inputs.pop("mm_processor_kwargs")
        generate_config = self._sanitize_chat_config(generate_config)

        return inputs, tools, chat_template_kwargs, generate_config

    @vllm_check
    async def async_chat(
        self,
        messages: List[ChatCompletionMessage],  # type: ignore
        generate_config: Optional[Dict] = None,
        request_id: Optional[str] = None,
    ) -> Union[ChatCompletion, AsyncGenerator[ChatCompletionChunk, None]]:
        generate_config = dict(generate_config or {})
        continuous_usage = continuous_usage_requested(generate_config)
        anthropic = generate_config.pop("_anthropic_request", False)
        muse = is_muse_family(getattr(self, "model_family", None))
        muse_json = muse and validate_muse_response_format(generate_config)
        response_format = generate_config.get("response_format") or {}
        hy4_json = self._model_family_name() == "Hy4" and response_format.get(
            "type"
        ) in {"json_schema", "json_object"}
        # Explicit null/false defaults must not mask response_format in
        # _sanitize_generate_config, including schemas built for forced tools.
        if muse_json or hy4_json:
            if generate_config.get("guided_json") is None:
                generate_config.pop("guided_json", None)
            if not generate_config.get("guided_json_object"):
                generate_config.pop("guided_json_object", None)
        if muse:
            validate_muse_tools(generate_config, anthropic=anthropic)
            if anthropic:
                generate_config = cast(
                    Dict[str, Any], muse_anthropic_config(generate_config)
                )
        if (anthropic and is_forced_tool_choice(generate_config)) or (
            self._uses_openai_forced_tools(generate_config)
        ):
            return await self._forced_tool_chat(
                messages, generate_config, request_id, anthropic=anthropic
            )
        self._prepare_openai_json_thinking(generate_config, anthropic)
        plain_json = self._use_legacy_constraints(generate_config, anthropic)
        # A grammar applied from token zero produces no Muse recipient header.
        raw_muse_output = (
            muse
            and not anthropic
            and not generate_config.get("_structured_reasoning")
            and (muse_json or bool(active_guided_constraints(generate_config)))
        )
        anthropic_schema = (
            muse
            and anthropic
            and (generate_config.get("_require_structured_output") or muse_json)
        )
        parallel_tool_calls = generate_config.pop("parallel_tool_calls", True)
        self._normalize_tool_choice_for_prompt(generate_config)
        (
            inputs,
            tools,
            chat_template_kwargs,
            generate_config,
        ) = await self._prepare_chat_inputs(messages, generate_config)
        generate_config = generate_config or {}
        if anthropic:
            generate_config["_anthropic_request"] = True
        # With thinking disabled the grammar applies before any Muse header.
        if (
            anthropic_schema
            and (chat_template_kwargs or {}).get("enable_thinking") is False
        ):
            raw_muse_output = True
        if raw_muse_output:
            structured = self._structured_outputs_config()
            if getattr(structured, "reasoning_parser", None) and not getattr(
                structured, "enable_in_reasoning", False
            ):
                raise InvalidModelRequestError(
                    "Muse-Spark-Open structured output requires constraints from the first token. "
                    "Remove the vLLM reasoning_parser or set enable_in_reasoning=True."
                )
        should_parse_tools = bool(tools) and not raw_muse_output
        parser = None if raw_muse_output else self.reasoning_parser
        if parser is not None:
            parser = parser.for_request(tools)
        chat_template_kwargs = {
            **(chat_template_kwargs or {}),
            "_anthropic_request": anthropic,
        }
        # A raw assistant prefill can already be inside reasoning even when
        # the template was told not to open a new reasoning block.
        if (
            hy4_json
            and not chat_template_kwargs.get("enable_thinking")
            and prompt_opens_reasoning(inputs, parser)
        ):
            chat_template_kwargs.update(enable_thinking=True, reasoning_effort="high")
            generate_config["chat_template_kwargs"] = chat_template_kwargs
            self._prepare_openai_json_thinking(generate_config, anthropic=False)
            chat_context_var.set(chat_template_kwargs)
            plain_json = False
        if plain_json:
            inputs = await self._close_reasoning_input(inputs)
            parser = None
        inputs = self._prepare_structured_reasoning_prompt(
            inputs, generate_config, chat_template_kwargs
        )
        if hy4_prompt_is_closed(inputs, parser):
            # Tool conversion reads the request context even without a parser.
            chat_template_kwargs["enable_thinking"] = False
            parser = None
        stream = generate_config.get("stream", False)
        hide_reasoning = self._force_structured_reasoning_extraction(
            generate_config, chat_template_kwargs
        )

        if stream:
            agen = await self.async_generate(
                inputs,
                generate_config,
                tools=should_parse_tools,
                request_id=request_id,
            )
            assert isinstance(agen, AsyncGenerator)
            stream_ctx = with_continuous_usage(chat_template_kwargs, continuous_usage)
            if should_parse_tools:
                result_stream = self._async_to_tool_completion_chunks(
                    agen, with_prompt_reasoning(stream_ctx, inputs, parser), tools
                )
            else:
                result_stream = self._async_to_chat_completion_chunks(
                    agen, parser, stream_ctx
                )
            if parallel_tool_calls is False:
                result_stream = cast(
                    AsyncGenerator[ChatCompletionChunk, None],
                    single_tool_stream(result_stream),
                )
            return (
                self._stream_without_reasoning(result_stream)
                if hide_reasoning
                else result_stream
            )
        else:
            c = await self.async_generate(
                inputs,
                generate_config,
                tools=should_parse_tools,
                request_id=request_id,
            )
            assert not isinstance(c, AsyncGenerator)
            if should_parse_tools:
                token = chat_context_var.set(
                    with_prompt_reasoning(chat_template_kwargs, inputs, parser)
                )
                try:
                    result = self._post_process_completion(
                        self.model_family, self.model_uid, c, tools
                    )
                finally:
                    chat_context_var.reset(token)
            else:
                result = self._to_chat_completion(c, parser)
            if hide_reasoning:
                self._remove_reasoning_content(result)
            if "prompt_logprobs" in c:
                result["prompt_logprobs"] = c["prompt_logprobs"]
            if "_pd_kv_transfer_params" in c:
                result["_pd_kv_transfer_params"] = cast(Dict[str, Any], c)[
                    "_pd_kv_transfer_params"
                ]
            if parallel_tool_calls is False:
                single_tool_completion(result)
            return result
