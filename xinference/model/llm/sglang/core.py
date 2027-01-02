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
import copy
import json
import logging
import multiprocessing
import os
import sys
import threading
import time
import uuid
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TypedDict,
    Union,
    cast,
)

from packaging.version import InvalidVersion, Version
from xoscar.utils import get_next_port

from .... import inference_diagnostics
from ....cache_isolation import redact_cache_salt, validate_cache_salt
from ....constants import XINFERENCE_MAX_TOKENS, XINFERENCE_TRUST_REMOTE_CODE
from ....core.exceptions import InvalidModelRequestError
from ....core.lifecycle import finish_before_cancelling
from ....core.replica_capabilities import InferenceFeature
from ....core.replica_load import BacklogTimer, EngineLoad, RuntimeLoad
from ....request_priority import SGLANG_PRIORITY_DISABLED, validate_request_priority
from ....types import (
    ChatCompletion,
    ChatCompletionChunk,
    Completion,
    CompletionChoice,
    CompletionChunk,
    CompletionLogprobs,
    CompletionUsage,
)
from ....utils import dependency_import_guard, dependency_import_message
from ...utils import check_dependency_available
from .. import LLMFamilyV2, LLMSpecV1
from ..core import LLM, chat_context_var, get_model_speculative_tokens_default
from ..llm_family import MINICPM5_MOE_ARCHITECTURE
from ..media import materialize_messages_media, media_workspace, upright_images
from ..muse_logprobs import MuseSGLangStream, prepare_sglang_scores
from ..prefill import RECOVERY_SECONDS, EnginePressure, PrefillMixin
from ..qwen4 import QWEN4_MOE_ARCHITECTURE, qwen4_chat_context, qwen4_prompt_ids
from ..reasoning_parser import ReasoningParser
from ..tool_controls import (
    convert_forced_completion,
    is_forced_tool_choice,
    omit_hy4_json_tools,
    prepare_forced_tools,
    single_tool_completion,
    single_tool_stream,
    stream_forced_completion,
    validate_hy4_forced_tools,
)
from ..tool_parsers.muse_tool_parser import (
    is_muse_family,
    muse_anthropic_config,
    muse_python_error,
    muse_sglang_stop_boundary,
    validate_muse_response_format,
    validate_muse_tools,
)
from ..utils import (
    CHAT_TEMPLATE_TOOL_PARSER_GROUPS,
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
from .gc_lifecycle import InitializationGCFreeze
from .logprobs import SGLangLogprobs, extract_entry, join_logprobs
from .streaming import is_abort_notification, iter_stream_events

logger = logging.getLogger(__name__)


class SGLANGModelConfig(TypedDict, total=False):
    prefill_admission: Union[bool, Dict[str, int]]
    incremental_streaming_output: bool
    enable_priority_scheduling: bool
    schedule_low_priority_values_first: bool
    page_size: int
    mamba_scheduler_strategy: str
    mamba_radix_cache_strategy: str
    mamba_track_interval: int
    tokenizer_mode: str
    trust_remote_code: bool
    tp_size: int
    pp_size: int
    ep_size: int
    mem_fraction_static: float
    log_level: str
    launch_timeout: float
    attention_reduce_in_fp32: bool  # For gemma
    triton_attention_reduce_in_fp32: bool
    quantization: Optional[str]
    dtype: Optional[str]
    # distributed
    nnodes: Optional[int]
    node_rank: Optional[int]
    dist_init_addr: Optional[str]
    reasoning_content: bool
    enable_thinking: bool
    limit_mm_data_per_request: Optional[Union[str, Dict[str, int]]]
    skip_server_warmup: bool
    # engine-neutral speculative decoding options, translated into the
    # speculative_* server args below and never forwarded to the engine as-is
    draft_model_path: Optional[str]
    num_speculative_tokens: Optional[int]
    speculative_algorithm: Optional[str]
    speculative_draft_model_path: Optional[str]
    speculative_num_steps: Optional[int]
    speculative_num_draft_tokens: Optional[int]
    speculative_eagle_topk: Optional[int]


class SGLANGGenerateConfig(TypedDict, total=False):
    priority: int
    presence_penalty: float
    frequency_penalty: float
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    stop: Optional[Union[str, List[str]]]
    ignore_eos: bool
    seed: Optional[int]
    sampling_seed: Optional[int]
    cache_salt: str
    stream: bool
    stream_options: Optional[Union[dict, None]]
    json_schema: Optional[Union[str, dict]]
    _require_structured_output: bool
    skip_special_tokens: bool
    require_reasoning: bool
    response_format: dict
    mm_processor_kwargs: Dict[str, Any]


_SGLANG_IMPORT_ERROR: Optional[str] = None
try:
    import sglang  # noqa: F401

    SGLANG_INSTALLED = True
except ImportError as exc:
    SGLANG_INSTALLED = False
    _SGLANG_IMPORT_ERROR = dependency_import_message(
        "sglang", exc, install_hint="Install with `pip install 'sglang[all]'`."
    )


def _virtual_env_allows_missing_sglang() -> bool:
    """Whether virtualenv mode should tolerate a missing SGLang install.

    When enabled, SGLang and its runtime are installed on demand, so engine
    listing must not depend on the library being present locally. Delegates to
    the shared helper so discovery honors the effective request-level flag
    (virtualenv_discovery_var), falling back to the global constant otherwise.
    """
    try:
        from ...utils import virtual_env_allows_missing_engine
    except Exception:
        try:
            from ....constants import XINFERENCE_ENABLE_VIRTUAL_ENV
        except Exception:
            return False
        return bool(XINFERENCE_ENABLE_VIRTUAL_ENV)
    return virtual_env_allows_missing_engine()


SGLANG_SUPPORTED_MODELS = [
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "Qwen2ForCausalLM",
    "OPTForCausalLM",
    "Spark2_5ForCausalLM",
]
SGLANG_SUPPORTED_CHAT_MODELS = [
    "LlamaForCausalLM",
    "QWenLMHeadModel",
    "Qwen2ForCausalLM",
    "Qwen2MoeForCausalLM",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "GemmaForCausalLM",
    "Gemma3ForCausalLM",
    "DeepseekV2ForCausalLM",
    "DeepseekV3ForCausalLM",
    "DeepseekV4ForCausalLM",
    "GlmMoeDsaForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3NextForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "HunYuanDenseV1ForCausalLM",
    "HYV3ForCausalLM",
    "Spark2_5ForCausalLM",
    "BailingMoeV3ForCausalLM",
    MINICPM5_MOE_ARCHITECTURE,
]
SGLANG_SUPPORTED_VISION_MODEL_LIST = [
    "HYV4VLForConditionalGeneration",
    "GlmLoopForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
    QWEN4_MOE_ARCHITECTURE,
    "Qwen4ExpForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Gemma3ForConditionalGeneration",
    "MiniCPMV",
    "MiniCPMV4_6ForConditionalGeneration",
    "MiniCPMV4_7ForConditionalGeneration",
    "MllamaForConditionalGeneration",
    "MuseSparkForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
    "MiniMaxM3SparseForConditionalGeneration",
    "DeepseekV41ForCausalLM",
]

LING3_FLASH_SGLANG_LAUNCH_TIMEOUT = 900.0
# Large checkpoints can exceed the default five-minute server wait.
LARGE_MODEL_SGLANG_LAUNCH_TIMEOUT = 3600.0
MINICPMV47_MIN_SGLANG_VERSION = Version("0.5.23")
HY_MT3_MOE_MIN_SGLANG_VERSION = Version("0.5.12")
# deepseek-recipe rendering (sglang.srt.parser.deepseek_recipe_renderer).
DEEPSEEK_V41_MIN_SGLANG_VERSION = Version("0.5.23")
KIMI_K31_MIN_SGLANG_VERSION = Version("1.0.0")
# 0.5.10 supports incremental text and IDs, but still sends cumulative scores.
INCREMENTAL_LOGPROBS_MIN_SGLANG_VERSION = Version("0.5.11")


def _prompt_payload(prompt: Union[str, List[int]], input_ids=None) -> Dict[str, Any]:
    """SGLang takes either text or token IDs; native renderers produce IDs."""
    if input_ids is not None:
        return {"input_ids": input_ids}
    if isinstance(prompt, list):
        return {"input_ids": prompt}
    return {"text": prompt}


def _image_data_url(path: str) -> str:
    import base64
    import mimetypes

    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as stream:
        return f"data:{mime};base64," + base64.b64encode(stream.read()).decode()


def _hy4_runtime_error() -> Optional[str]:
    # The 1.0.1 package contains the vision processor but only registers
    # the text-only Hy4 and the separate Flash architecture.
    try:
        from sglang.srt.models.registry import ModelRegistry

        if "HYV4VLForConditionalGeneration" in ModelRegistry.get_supported_archs():
            return None
    except (ImportError, OSError, AttributeError, RuntimeError):
        pass
    return "Hy4 requires a SGLang build with HYV4VLForConditionalGeneration"


def _glm54_runtime_error() -> Optional[str]:
    # Day-zero images can carry a version older than the public release.
    # The pinned build scans every model module on the first registry query.
    try:
        from sglang.srt.environ import envs
        from sglang.srt.models.glm_loop import (
            EntryClass,
            GlmLoopForConditionalGeneration,
        )

        if "glm_loop" not in envs.SGLANG_DISABLED_MODEL_ARCHS.get() and (
            EntryClass is GlmLoopForConditionalGeneration
            or isinstance(EntryClass, list)
            and GlmLoopForConditionalGeneration in EntryClass
        ):
            return None
    except Exception:
        # Other builds may register the architecture from a different module.
        pass
    try:
        from sglang.srt.models.registry import ModelRegistry

        if "GlmLoopForConditionalGeneration" in ModelRegistry.get_supported_archs():
            return None
    except (ImportError, OSError, AttributeError):
        pass
    return "GLM-5.4 requires a SGLang build with GlmLoopForConditionalGeneration"


def _qwen4_runtime_error() -> Optional[str]:
    if _virtual_env_allows_missing_sglang():
        # The built-in model pins the upstream day-zero source build.
        return None
    try:
        from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig

        if Qwen4MoeConfig.model_type == "qwen4_moe":
            return None
    except ImportError:
        pass
    return "Qwen4 requires a Qwen4-enabled SGLang build (lmsysorg/sglang:qwen4)."


def _get_sglang_version() -> Optional[Version]:
    try:
        runtime = getattr(sys.modules.get("sglang"), "__version__", None)
        return Version(runtime or package_version("sglang"))
    except (PackageNotFoundError, InvalidVersion):
        return None


def _kimi_k31_runtime_error(family: "LLMFamilyV2") -> Optional[str]:
    if not family.has_architecture("KimiK31ForConditionalGeneration"):
        return None
    installed = _get_sglang_version()
    if installed is None or installed < KIMI_K31_MIN_SGLANG_VERSION:
        return (
            f"{family.model_name} requires SGLang >= "
            f"{KIMI_K31_MIN_SGLANG_VERSION}; found {installed or 'not installed'}"
        )
    return None


def _minicpm5_moe_runtime_error(*, allow_virtual_env: bool = True) -> Optional[str]:
    if allow_virtual_env and _virtual_env_allows_missing_sglang():
        return None
    try:
        from sglang.srt.configs.minicpm5 import MiniCPM5Config

        if MiniCPM5Config.model_type == "minicpm5_moe":
            return None
    except ImportError:
        pass
    return "MiniCPM5 MoE requires a SGLang build with native MiniCPM5 MoE support."


def _minicpmv47_compatibility_error(
    llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1"
) -> Optional[str]:
    if not llm_family.has_architecture("MiniCPMV4_7ForConditionalGeneration"):
        return None
    if sys.version_info >= (3, 14):
        return (
            "MiniCPM-V-4.7 SGLang requires Python 3.11-3.13; "
            f"found {sys.version_info[0]}.{sys.version_info[1]}"
        )
    if llm_spec.model_format == "bnb":
        return (
            "MiniCPM-V-4.7 BNB checkpoints are not supported by SGLang: "
            "quantization-state names do not match the native model"
        )
    return None


class SGLANGModel(PrefillMixin, WeightCachedModel, LLM, ChatModelMixin):
    replica_autoscaling = "native"
    supports_native_request_priority = True
    supports_cache_salt = True
    _weight_cache_engine = "sglang"
    allow_batch = True
    support_draft_model = True
    supports_tool_controls = True

    supports_forced_tool_choice = True
    sampling_features: frozenset[InferenceFeature] = frozenset(
        {"logprobs", "text_response_format", "response_format"}
    )

    def engine_controls(self):
        from ..engine_controls import SGLangControls

        return SGLangControls(self)

    def supports_chat_priority(self) -> bool:
        return bool(
            (getattr(self, "_model_config", None) or {}).get(
                "enable_priority_scheduling", False
            )
        )

    @classmethod
    def validate_launch(cls, model_family: "LLMFamilyV2") -> None:
        """Reject incompatible launches before downloading checkpoints."""
        compatibility_error = _minicpmv47_compatibility_error(
            model_family, model_family.model_specs[0]
        )
        if compatibility_error:
            raise ValueError(compatibility_error)

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        model_config: Optional[SGLANGModelConfig],
    ):
        LLM.__init__(self, model_uid, model_family, model_path)
        # Every instance needs the base checkpoint checks. Request-specific
        # preflight runs in the factory before caching, with its venv setting.
        SGLANGModel.validate_launch(model_family)
        self._model_config = model_config
        self._engine = None
        self._address = model_config.pop("address", None)  # type: ignore
        self._n_worker = model_config.pop("n_worker", 1)  # type: ignore
        self._shard = model_config.pop("shard", 0)  # type: ignore
        self._driver_info = model_config.pop("driver_info", None)  # type: ignore
        self._loading_thread = None
        self._loading_error = None
        # Snapshot the policy for replacements before admission consumes it.
        self._init_weight_cache(model_config or {})
        self._init_prefill(cast(dict, model_config))
        self._prefill_tokenizer: Any = None
        self._prefill_tokenizer_lock = asyncio.Lock()
        if getattr(
            self, "_weight_cache_option", False
        ) is None and model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            # On GB10, CUDA IPC weights can fail during the first prefill.
            self._weight_cache_option = False
        self._xavier_handoff = None
        self._nixl_handoff = None
        self._active_request_ids: set[str] = set()
        self._gc_freeze = InitializationGCFreeze()

    @property
    def driver_info(self) -> Optional[dict]:
        return self._driver_info

    def set_xavier_config(self, config: dict) -> None:
        from pathlib import Path

        from ..xavier.backends.config import uses_replica_handoff

        if not uses_replica_handoff(config):
            raise ValueError("SGLang requires a replica KV handoff configuration")
        cache = dict(config["cpu_prefix_cache"])
        if isinstance(cache["uid"], bytes):
            cache["uid"] = cache["uid"].decode()
        cache["scale_in"] = "native" if config.get("native_scale_in") else "lmcache"
        self._scale_in_directory = Path(config["scale_in_path"]).parent
        # The Worker probes weight retention before load consumes this key.
        # Keep the same Xavier eligibility check when preparing the runtime.
        self._reload_config["_xavier_cache_config"] = dict(cache)
        cast(dict, self._model_config)["_xavier_cache_config"] = cache

    async def preserve_replica_prefix_cache(self, lease: str) -> None:
        from .kv_handoff import _send

        # Cancelling to_thread alone would settle the drain while ranks still
        # hold the lease. Let _send revoke the command and join them first.
        await finish_before_cancelling(
            asyncio.to_thread(_send, self, "scale_in", lease)
        )

    def enable_engine_load_reporting(self) -> None:
        config = cast(Dict[str, Any], self._model_config or {})
        if (
            self._n_worker != 1
            or config.get("dp_size", 1) != 1
            or (
                (config.get("_xavier_cache_config") or config.get("pp_size", 1) != 1)
                and not hasattr(self, "_scale_in_directory")
            )
            or config.get("_nixl_config")
        ):
            raise ValueError(
                "SGLang replica autoscaling requires one Worker and DP=1. "
                "PP>1 requires Xavier replica handoff."
            )
        self._replica_load_backlog = BacklogTimer()
        self._replica_load_session: Optional[Any] = None

    @staticmethod
    def _parse_scheduler_counts(text: str) -> Optional[Tuple[int, int]]:
        from prometheus_client.parser import text_string_to_metric_families

        names = (
            "sglang:num_queue_reqs",
            "sglang:num_running_reqs",
            "sglang:num_grammar_queue_reqs",
        )
        counts: Dict[str, int] = {}
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                if sample.name not in names:
                    continue
                # All stages execute the same requests. Count the ingress
                # scheduler once even when SRT exports every TP rank.
                if (
                    sample.labels.get("pp_rank", "0") != "0"
                    or sample.labels.get("tp_rank", "0") != "0"
                ):
                    continue
                if sample.value < 0 or not float(sample.value).is_integer():
                    return None
                counts[sample.name] = counts.get(sample.name, 0) + int(sample.value)
        if names[0] not in counts or names[1] not in counts:
            return None
        waiting = counts[names[0]] + counts.get(names[2], 0)
        return waiting, counts[names[1]]

    async def _scheduler_counts(self, session, engine) -> Optional[Tuple[int, int]]:
        async with session.get(engine.url + "/metrics") as response:
            response.raise_for_status()
            text = await response.text()
        # Parsing every exported histogram on the actor loop stalls streaming.
        return await asyncio.to_thread(self._parse_scheduler_counts, text)

    async def runtime_load(self) -> Optional[RuntimeLoad]:
        # Diagnostics must not enable metrics or mutate the autoscaler's
        # backlog clock. Never scrape on the request routing path.
        engine = self._engine
        if engine is None:
            return None
        config = self._model_config or {}
        if config.get("enable_metrics") and config.get("dp_size", 1) == 1:
            import aiohttp

            started = time.monotonic()
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=0.2)
            ) as session:
                counts = await self._scheduler_counts(session, engine)
            if self._engine is not engine or counts is None:
                return None
            return RuntimeLoad(
                "sglang_scheduler", *counts, age_seconds=time.monotonic() - started
            )
        return RuntimeLoad("sglang_handles", owned=len(self._active_request_ids))

    async def get_engine_load(self) -> Optional[EngineLoad]:
        import aiohttp

        if self._engine is None or "_replica_load_session" not in self.__dict__:
            return None
        session = self._replica_load_session
        if session is None:
            session = self._replica_load_session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=0.2)
            )
        counts = await self._scheduler_counts(session, self._engine)
        if counts is None:
            return None
        waiting, running = counts
        now = time.monotonic()
        self._replica_load_backlog.update(waiting, now)
        # Reuse the existing load poll. A stale sample cannot throttle new work.
        self._prefill_busy_until = now + RECOVERY_SECONDS if waiting else 0.0
        return EngineLoad(waiting, self._replica_load_backlog.age(now), running)

    def _prefill_pressure(self) -> EnginePressure:
        busy = time.monotonic() < getattr(self, "_prefill_busy_until", 0.0)
        return EnginePressure(waiting=int(busy))

    async def close_engine_load_reporting(self) -> None:
        session = self.__dict__.pop("_replica_load_session", None)
        if session is not None:
            await session.close()

    def _supports_kv_handoff(self, version: str) -> bool:
        from .kv_handoff import supported

        return (
            self._n_worker == 1
            and self._reload_config.get("_nixl_config") is None
            and not (self._reload_config.get("_xavier_cache_config") or {}).get("role")
            and supported(self.model_path, self._model_config or {}, version)
        )

    def _reload_parameters(self) -> Dict[str, str]:
        parameters = super()._reload_parameters()
        if (
            getattr(self, "_kv_handoff", False)
            and getattr(self, "_kv_compression_ratios", None) is not None
        ):
            # SRT sizes V4.1 compressor state and SWA from these settings.
            # The replacement must map the serving engine's exact layout.
            parameters.pop("max_running_requests", None)
            parameters.pop("chunked_prefill_size", None)
        return parameters

    def _resolve_weight_cache(self) -> None:
        # The Worker probes retention before load() sanitizes the config.
        # PP and Xavier are eligible only together with the shared KV pool.
        if self._weight_cache is not None:
            return
        from ..weight_cache import package_version

        self.__dict__.pop("_kv_handoff", None)
        option = getattr(self, "_weight_cache_option", self._enable_weight_cache)
        if option is not False and self._supports_kv_handoff(package_version("sglang")):
            self._kv_handoff = True
        super()._resolve_weight_cache()
        if not self._enable_weight_cache:
            self.__dict__.pop("_kv_handoff", None)

    def load(self):
        # ModelActor can retry a transient CUDA failure on this same object.
        # Keep the original launch arguments and any already prepared daemon.
        config = copy.deepcopy(self._model_config)
        try:
            self._load_runtime()
        except Exception as exc:
            if "busy or unavailable" in str(exc):
                self._model_config = config
            raise

    def _load_runtime(self):
        if self._model_config.get("enable_lmcache") and (
            self._model_config.get("_xavier_cache_config") is not None
            or self._model_config.get("_nixl_config") is not None
        ):
            raise ValueError(
                "SGLang native LMCache requires a replica without Xavier or P/D"
            )

        is_minicpm5_moe = self.model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE)
        if is_minicpm5_moe:
            error = _minicpm5_moe_runtime_error(allow_virtual_env=False)
            if error:
                raise ValueError(error)

        with dependency_import_guard(
            "sglang", install_hint="Install with `pip install 'sglang[all]'`."
        ):
            venv_bin = os.path.dirname(sys.executable)
            if venv_bin:
                path_entries = os.environ.get("PATH", "").split(os.pathsep)
                if venv_bin not in path_entries:
                    os.environ["PATH"] = os.pathsep.join(
                        [venv_bin] + ([p for p in path_entries if p] or [])
                    )
            import sglang as sgl

        cache_config = self._model_config.pop("_xavier_cache_config", None)  # type: ignore[typeddict-item]
        nixl_config = self._model_config.pop("_nixl_config", None)  # type: ignore[typeddict-item]
        self._model_config = self._sanitize_model_config(self._model_config)
        if hasattr(self, "_replica_load_backlog"):
            self._model_config["enable_metrics"] = True
        if nixl_config is not None:
            from .pd import configure_nixl

            configure_nixl(
                self._model_config, nixl_config, sgl.__version__, self._n_worker
            )
        if cache_config is not None:
            from .xavier.config import configure_xavier

            if self._n_worker != 1:
                raise ValueError("SGLang Xavier requires one worker per replica")
            # Names the writing replica in transfer logs and statistics. The
            # worker tags each replica's process with its replica model UID.
            cache_config.setdefault(
                "replica", os.environ.get("XINFERENCE_MODEL_UID") or self.model_uid
            )
            cache_config["sglang_version"] = sgl.__version__
            configure_xavier(self.model_path, self._model_config, cache_config)
            self._xavier_cache_config = cache_config
            if cache_config.get("role"):
                from sglang.srt.plugins.hook_registry import HookRegistry

                from ...llm.xavier.transport import get_transport_host
                from .xavier.gpu import GPU_CONFIG_ENV
                from .xavier.plugin import register

                cache_config["host"] = get_transport_host(
                    cache_config.get("host") or self._address
                )
                os.environ[GPU_CONFIG_ENV] = json.dumps(cache_config)
                plugins = os.environ.get("SGLANG_PLUGINS")
                if plugins:
                    os.environ["SGLANG_PLUGINS"] = plugins + ",xinference_xavier"
                # Also install in the Runtime parent, including when another
                # engine already loaded SGLang's general plugins in this process.
                register()
                HookRegistry.apply_hooks()
        reasoning_content = self._model_config.pop("reasoning_content")
        enable_thinking = self._model_config.pop("enable_thinking", is_minicpm5_moe)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        self.prepare_parse_tool_calls()
        from .reasoning import configure_structured_reasoning

        configure_structured_reasoning(
            self._model_config,
            getattr(self, "reasoning_parser", None),
            self.model_family.stop,
        )

        # gen port for sgl Runtime,
        # this is useful for sglang service on a same machine.
        # sglang typically find a port between [port, 40000]
        # we need to ensure the generated port < 40000
        sgl_port = None
        for _ in range(10):
            sgl_port = get_next_port()
            if sgl_port >= 40000:
                sgl_port = None
            else:
                break
        if sgl_port is None:
            raise ValueError("Failed to find a port for sglang")

        # fork may cause sglang stuck, force set to spawn
        multiprocessing.set_start_method("spawn", force=True)

        from .runtime import create_runtime, prepare_jit_cache

        # The weight daemon compiles JIT kernels before Runtime starts.
        prepare_jit_cache()
        from .kv_handoff import start_runtime

        if getattr(self, "_kv_source", None) and not self._supports_kv_handoff(
            sgl.__version__
        ):
            raise ValueError("Replacement does not support the serving SGLang KV pool")
        self._prepare_weight_cache()

        logged_config = {
            key: "***" if key in ("api_key", "admin_api_key") else value
            for key, value in self._model_config.items()
        }
        # Runtime receives native LMCache settings from _model_config. With
        # SGLang 0.5.23 and LMCache 0.5.6 or 0.5.8, PP>1 can stall when one
        # stage enters a cache collective while its peer sends pipeline output.
        if self._n_worker > 1:
            # distributed inference
            self._model_config["nnodes"] = self._n_worker
            self._model_config["node_rank"] = self._shard
            # model across multiple workers
            if self._shard == 0:
                # distributed, need to init driver_info
                assert self._driver_info is None
                # This must run inside Xoscar pool
                dist_init_addr = (
                    f"{self._address.split(':', 1)[0]}:{get_next_port()}"  # noqa: E231
                )
                self._driver_info = {"dist_init_addr": dist_init_addr}
                self._model_config["dist_init_addr"] = dist_init_addr
            else:
                assert self._driver_info is not None
                self._model_config["dist_init_addr"] = self._driver_info[
                    "dist_init_addr"
                ]

            logger.info(
                f"Loading {self.model_uid}, shard({self._shard} of {self._n_worker}) with following model config: {logged_config}"
            )

            def _load():
                try:
                    self._engine = create_runtime(
                        sgl.Runtime,
                        model_path=self.model_path,
                        tokenizer_path=self.model_path,
                        port=sgl_port,
                        **self._model_config,
                    )
                except Exception:
                    logger.exception("Creating sglang Runtime failed")
                    self._loading_error = sys.exc_info()

            self._loading_thread = threading.Thread(target=_load)
            self._loading_thread.start()
            if self._shard == 0:
                # wait for 3 seconds to ensure torch distributed inited first
                self._loading_thread.join(3)
        else:
            logger.info(
                f"Loading {self.model_uid} with following model config: {logged_config}"
            )

            def launch():
                return create_runtime(
                    sgl.Runtime,
                    model_path=self.model_path,
                    tokenizer_path=self.model_path,
                    port=sgl_port,
                    **self._model_config,
                )

            self._engine = (
                start_runtime(self, launch)
                if getattr(self, "_kv_handoff", False)
                or hasattr(self, "_scale_in_directory")
                else launch()
            )
            if cache_config is not None and cache_config.get("role"):
                from .xavier.pd import SGLangXavierHandoff

                self._xavier_handoff = SGLangXavierHandoff(
                    cache_config, self._get_tokenizer()
                )
            elif nixl_config is not None:
                from .pd import SGLangNixlHandoff

                self._nixl_handoff = SGLangNixlHandoff(nixl_config)
            if self._xavier_handoff is not None or self._nixl_handoff is not None:
                # Freeze the initialized wrapper in its dedicated model process.
                # New request cycles remain collectible. Apply the same policy
                # to both transports so their P/D comparison stays equivalent.
                self._gc_freeze.start()

    def get_pd_bootstrap(self) -> dict:
        handoff = getattr(self, "_nixl_handoff", None)
        if handoff is None or handoff.role != "prefill":
            raise ValueError("SGLang bootstrap requires a native NIXL prefill replica")
        return dict(host=handoff.config["host"], port=handoff.config["port"])

    def _get_launch_timeout(self) -> float:
        if self.model_family.has_architecture("BailingMoeV3ForCausalLM"):
            return LING3_FLASH_SGLANG_LAUNCH_TIMEOUT
        if self.model_family.has_architecture(
            "DeepseekV4ForCausalLM",
            "DeepseekV41ForCausalLM",
            "GlmLoopForConditionalGeneration",
            "GlmMoeDsaForCausalLM",
            "KimiK31ForConditionalGeneration",
            "MuseSparkForConditionalGeneration",
        ):
            return LARGE_MODEL_SGLANG_LAUNCH_TIMEOUT
        return 300.0

    def wait_for_load(self):
        if self._loading_thread:
            if self._shard == 0:
                # for the shard 0, we wait it to complete
                # the sglang will serve forever for the other shards,
                # so we only check if any error happens.
                self._loading_thread.join()
            if self._loading_error:
                _, err, tb = self._loading_error
                raise err.with_traceback(tb)

    def stop(self):
        try:
            self._stop_engine()
        finally:
            try:
                if getattr(self, "_kv_pool", None) is not None:
                    from .kv_handoff import close_pool

                    close_pool(self._kv_pool)
                    self._kv_pool = None
            finally:
                if self._weight_cache is not None:
                    self._weight_cache.stop()
                    self._weight_cache = None

    def _stop_engine(self):
        try:
            if self._engine is not None:
                logger.info("Stopping SGLang engine, sglang pid: %s", self._engine.pid)
                self._engine.shutdown()
                self._engine = None
        finally:
            self._control_profile_engine = None
            self._prefill_tokenizer = None
            self._gc_freeze.close()

    # Generic fallback for NEXTN families without a model-specific recipe.
    DEFAULT_SPECULATIVE_NUM_DRAFT_TOKENS = 6

    def _default_num_speculative_tokens(self) -> int:
        return get_model_speculative_tokens_default(
            getattr(self.model_family, "model_name", None),
            getattr(self.model_spec, "model_size_in_billions", None),
            self.DEFAULT_SPECULATIVE_NUM_DRAFT_TOKENS,
        )

    def _apply_draft_model(self, model_config: SGLANGModelConfig) -> None:
        """Turn a downloaded drafter into SGLang's ``speculative_*`` server args.

        ``draft_model_path`` / ``num_speculative_tokens`` are the engine-neutral
        launch options; the whole model_config is splatted into the engine, so
        they must be consumed here whether or not they end up being used.
        """
        draft_model_path = model_config.pop("draft_model_path", None)  # type: ignore[typeddict-item]
        num_speculative_tokens = model_config.pop("num_speculative_tokens", None)  # type: ignore[typeddict-item]
        if not draft_model_path:
            return

        if model_config.get("speculative_algorithm"):
            # The user is configuring SGLang's speculative decoding directly.
            logger.info(
                "Ignoring the drafter of %s, speculative_algorithm was set explicitly",
                self.model_uid,
            )
            return

        from ..core import parse_num_speculative_tokens

        requested = parse_num_speculative_tokens(num_speculative_tokens)
        num_draft_tokens = (
            requested
            if requested is not None
            else self._default_num_speculative_tokens()
        )
        model_config["speculative_algorithm"] = "NEXTN"
        model_config["speculative_draft_model_path"] = draft_model_path
        # an explicitly provided count wins, like the two keys below. Coerce the
        # entry itself, not just the local: the Web UI submits strings, and the
        # engine expects an int.
        provided = parse_num_speculative_tokens(
            model_config.get("speculative_num_draft_tokens")
        )
        effective_draft_tokens = provided if provided is not None else num_draft_tokens
        model_config["speculative_num_draft_tokens"] = effective_draft_tokens
        # one bonus token from the target plus one draft per step
        model_config.setdefault(
            "speculative_num_steps", max(1, effective_draft_tokens - 1)
        )
        model_config.setdefault("speculative_eagle_topk", 1)
        logger.info(
            "Speculative decoding enabled for %s: NEXTN with %s, %s draft tokens",
            self.model_uid,
            draft_model_path,
            effective_draft_tokens,
        )

    def _sanitize_model_config(
        self, model_config: Optional[SGLANGModelConfig]
    ) -> SGLANGModelConfig:
        if model_config is None:
            model_config = SGLANGModelConfig()
        cast(dict, model_config).pop("prefill_admission", None)
        self._apply_draft_model(model_config)

        version = _get_sglang_version()
        if version is not None and version >= INCREMENTAL_LOGPROBS_MIN_SGLANG_VERSION:
            model_config.setdefault("incremental_streaming_output", True)
        # GH#2169. SGLang 1.0 removed this option, even when set to False.
        if (
            version is not None
            and version.major == 0
            and not self.model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE)
        ):
            if version >= Version("0.2.14"):
                model_config.setdefault("triton_attention_reduce_in_fp32", False)
            else:
                model_config.setdefault("attention_reduce_in_fp32", False)

        cuda_count = self._get_cuda_count()
        model_config.setdefault("tokenizer_mode", "auto")
        if self.model_family.has_architecture("Qwen4ExpForConditionalGeneration"):
            # QSA compressed addressing requires 64-token pages with the GDN
            # cache strategy used by SGLang's Flash-Next deployment recipe.
            model_config.setdefault("page_size", 64)
            model_config.setdefault("mamba_scheduler_strategy", "extra_buffer")
            model_config.setdefault("mamba_track_interval", 64)
        if self.model_family.has_architecture("MiniCPMV4_7ForConditionalGeneration"):
            model_config.setdefault("mamba_radix_cache_strategy", "extra_buffer")
            # Native processors also work for quantized snapshots whose
            # auto_map references remote processor files they do not include.
            model_config.setdefault("trust_remote_code", False)
        # Respect the XINFERENCE_TRUST_REMOTE_CODE setting.
        model_config["trust_remote_code"] = (
            bool(model_config.get("trust_remote_code", XINFERENCE_TRUST_REMOTE_CODE))
            and XINFERENCE_TRUST_REMOTE_CODE
        )
        if "tp_size" not in model_config:
            devices = cuda_count * self._n_worker
            pp = model_config.get("pp_size", 1)
            if type(pp) is not int or pp < 1 or devices % pp:
                raise ValueError("SGLang pp_size must divide the available GPU count")
            model_config["tp_size"] = devices // pp
        if is_muse_family(self.model_family):
            # Both BF16 and NVFP4 require expert tensor parallelism of one.
            tp = model_config["tp_size"]
            ep = model_config.setdefault("ep_size", tp)
            if ep != tp or ep < 1 or 256 % ep:
                raise ValueError(
                    "Muse-Spark-Open requires ep_size == tp_size and ep_size "
                    f"to divide 256 experts (got ep_size={ep}, tp_size={tp})"
                )
        # See https://github.com/sgl-project/sglang/blob/00023d622a6d484e67ef4a0e444f708b8fc861c8/python/sglang/srt/server_args.py#L100-L109
        mem_fraction_static = model_config.get("mem_fraction_static")
        if mem_fraction_static is None:
            tp_size = model_config.get("tp_size", cuda_count)
            if tp_size >= 16:
                model_config["mem_fraction_static"] = 0.79
            elif tp_size >= 8:
                model_config["mem_fraction_static"] = 0.81
            elif tp_size >= 4:
                model_config["mem_fraction_static"] = 0.85
            elif tp_size >= 2:
                model_config["mem_fraction_static"] = 0.87
            else:
                model_config["mem_fraction_static"] = 0.88
        limits = model_config.get("limit_mm_data_per_request")
        if isinstance(limits, str):
            # Normalize before taking the retained-weight reload snapshot.
            limits = json.loads(limits) if limits.strip() else None
            model_config["limit_mm_data_per_request"] = limits
        if (
            isinstance(limits, dict)
            and type(limits.get("image")) is int
            and limits["image"] == 0
            and {"vision", "omni"}.intersection(self.model_family.model_ability)
        ):
            # SGLang's default vision warmup sends an image, which a zero
            # request limit rejects. This derived flag is not in the reload
            # snapshot, so a positive image limit restores normal warmup.
            model_config.setdefault("skip_server_warmup", True)
        model_config.setdefault("log_level", "info")
        model_config.setdefault("launch_timeout", self._get_launch_timeout())
        if (
            self.model_family.has_architecture(QWEN4_MOE_ARCHITECTURE)
            and not model_config["trust_remote_code"]
        ):
            raise ValueError(
                "Qwen4's native tokenizer requires XINFERENCE_TRUST_REMOTE_CODE=1"
            )
        if self.model_family.has_architecture("HYV4VLForConditionalGeneration"):
            model_config.setdefault("reasoning_content", True)
            model_config.setdefault("enable_thinking", True)
        model_config.setdefault("reasoning_content", False)
        if self.model_family.has_architecture(
            "BailingMoeV3ForCausalLM", QWEN4_MOE_ARCHITECTURE
        ):
            model_config.setdefault("enable_thinking", True)
        self._apply_fp4_config(model_config)

        return model_config

    def _apply_fp4_config(self, model_config: SGLANGModelConfig) -> None:
        if self.model_spec.model_format != "fp4":
            return

        if "quantization" in model_config:
            logger.warning(
                "SGLang fp4 expects offline-quantized weights; ignoring quantization=%s",
                model_config["quantization"],
            )
            model_config.pop("quantization", None)
        model_config.setdefault("dtype", "bfloat16")

    @staticmethod
    def _sanitize_generate_config(
        generate_config: Optional[SGLANGGenerateConfig] = None,
    ) -> SGLANGGenerateConfig:
        if generate_config is None:
            generate_config = SGLANGGenerateConfig()

        validate_cache_salt(generate_config.get("cache_salt"))
        generate_config.setdefault("presence_penalty", 0.0)
        generate_config.setdefault("frequency_penalty", 0.0)
        generate_config.setdefault("temperature", 1.0)
        generate_config.setdefault("top_p", 1.0)
        generate_config.setdefault("top_k", -1)
        max_tokens = (
            generate_config.pop("max_tokens", XINFERENCE_MAX_TOKENS)  # type: ignore
            or XINFERENCE_MAX_TOKENS
        )
        generate_config.setdefault("max_new_tokens", max_tokens)  # type: ignore
        generate_config.setdefault("stop", [])
        generate_config.setdefault("stream", False)
        stream_options = generate_config.get("stream_options")
        generate_config.setdefault("stream_options", stream_options)
        generate_config.setdefault("ignore_eos", False)
        # SGLang's SamplingParams names the OpenAI ``seed`` ``sampling_seed`` and
        # rejects unknown keys, so a raw ``seed`` fails the whole request.
        seed = generate_config.pop("seed", None)
        if seed is not None:
            generate_config.setdefault("sampling_seed", seed)
        response_format = generate_config.pop("response_format", None)
        if response_format:
            if response_format.get("type") == "json_object":
                generate_config.setdefault(
                    "json_schema", json.dumps({"type": "object"})
                )
            elif response_format.get("type") == "json_schema":
                schema_config = response_format.get("json_schema") or {}
                schema = schema_config.get("schema_", schema_config.get("schema"))
                if not isinstance(schema, dict):
                    raise ValueError("Structured output requires a JSON schema object")
                generate_config.setdefault("json_schema", json.dumps(schema))
        require_structured = generate_config.pop("_require_structured_output", False)
        if require_structured and not generate_config.get("json_schema"):
            raise NotImplementedError("SGLang requires a structured output constraint")

        # Map the OpenAI logprobs request to sglang's native engine params. The
        # raw OpenAI keys must not reach sglang's SamplingParams (#3553: passing
        # them crashes the msgspec.Struct with unknown kwargs); sglang reads
        # return_logprob/top_logprobs_num/return_text_in_logprobs as top-level
        # GenerateReqInput fields, lifted out of sampling_params by the generate
        # methods so the engine both produces and returns logprob data.
        logprobs_req = generate_config.pop("logprobs", None)  # type: ignore
        top_logprobs_req = generate_config.pop("top_logprobs", None)  # type: ignore
        # A request is active when the caller explicitly opted in. For chat
        # completions ``logprobs`` is a bool flag (False = opt out); for legacy
        # /v1/completions it is an int count where 0 means "selected-token
        # logprob, no alternatives". A bare truthiness check treated completion
        # 0 as opt-out, so ``return_logprob`` was never sent and the response
        # stayed ``logprobs=None``. Distinguish chat False from completion int 0.
        if logprobs_req is not None and logprobs_req is not False:
            if isinstance(logprobs_req, bool):
                # chat completions: logprobs is a flag, top_logprobs holds the count
                top_k = max(int(top_logprobs_req or 0), 0)
            else:
                # legacy completions: logprobs is the requested count directly
                top_k = max(int(logprobs_req or 0), 0)
            generate_config["return_logprob"] = True  # type: ignore
            generate_config["top_logprobs_num"] = top_k  # type: ignore
            generate_config["return_text_in_logprobs"] = True  # type: ignore

        return generate_config

    def supports_agent_cache_lifecycle(self) -> bool:
        config = getattr(self, "_xavier_cache_config", None)
        # Session pinning addresses single-pool pages by their prompt keys.
        return bool(
            self._engine is not None
            and config
            and not config.get("role")
            and not config.get("pools")
        )

    def _get_tokenizer(self, lora_request: Any = None) -> Any:
        if self._engine is None:
            return None
        return self._engine.get_tokenizer()

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("sglang", "sglang")
        if dep_check != True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if not cls._has_cuda_device():
            return False, "SGLang requires CUDA GPUs"
        if not cls._is_linux():
            return False, "SGLang backend is only supported on Linux"
        if llm_spec.model_format not in ["pytorch", "gptq", "awq", "fp8", "bnb"]:
            return (
                False,
                "SGLang supports pytorch/gptq/awq/fp8/bnb formats only",
            )
        if llm_spec.model_format == "fp4":
            return (
                False,
                "SGLang does not support fp4 online quantization; use offline fp4 weights with a compatible SGLang version",
            )
        if llm_spec.model_format == "pytorch":
            if quantization not in (None, "none"):
                return (
                    False,
                    "pytorch format with quantization is not supported by SGLang",
                )
        if not llm_family.matches_supported_architectures(SGLANG_SUPPORTED_MODELS):
            return (
                False,
                f"Model architectures {llm_family.architectures} are not supported by SGLang",
            )
        if "generate" not in llm_family.model_ability:
            return False, "SGLang base engine requires generate ability"
        if not SGLANG_INSTALLED and not _virtual_env_allows_missing_sglang():
            return False, _SGLANG_IMPORT_ERROR or "SGLang could not be loaded"
        return True

    @staticmethod
    def _get_completion_usage(meta_info: Dict) -> CompletionUsage:
        usage = CompletionUsage(
            prompt_tokens=meta_info["prompt_tokens"],
            completion_tokens=meta_info["completion_tokens"],
            total_tokens=meta_info["prompt_tokens"] + meta_info["completion_tokens"],
        )
        cached_tokens = meta_info.get("cached_tokens")
        if cached_tokens is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
        return usage

    @staticmethod
    def _convert_state_to_completion_chunk(
        request_id: str,
        model: str,
        output_text: str,
        meta_info: Dict,
        text_offset_base: int = 0,
    ) -> CompletionChunk:
        finish_reason_raw = meta_info.get("finish_reason", None)
        finish_reason: Optional[str] = None
        if isinstance(finish_reason_raw, dict) and "type" in finish_reason_raw:
            finish_reason = (
                str(finish_reason_raw["type"])
                if finish_reason_raw["type"] is not None
                else None
            )
        elif isinstance(finish_reason_raw, str):
            finish_reason = finish_reason_raw
        choices: List[CompletionChoice] = [
            CompletionChoice(
                text=output_text,
                index=0,
                logprobs=SGLANGModel._build_logprobs(meta_info, text_offset_base),
                finish_reason=finish_reason,
            )
        ]
        usage = SGLANGModel._get_completion_usage(meta_info)
        chunk = CompletionChunk(
            id=request_id,
            object="text_completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage=usage,
        )
        return chunk

    @staticmethod
    def _convert_state_to_completion(
        request_id: str, model: str, output_text: str, meta_info: Dict
    ) -> Completion:
        finish_reason_raw = meta_info.get("finish_reason", None)
        finish_reason: Optional[str] = None
        if isinstance(finish_reason_raw, dict) and "type" in finish_reason_raw:
            finish_reason = (
                str(finish_reason_raw["type"])
                if finish_reason_raw["type"] is not None
                else None
            )
        elif isinstance(finish_reason_raw, str):
            finish_reason = finish_reason_raw
        choices = [
            CompletionChoice(
                text=output_text,
                index=0,
                logprobs=SGLANGModel._build_logprobs(meta_info),
                finish_reason=finish_reason,
            )
        ]

        usage = SGLANGModel._get_completion_usage(meta_info)
        return Completion(
            id=request_id,
            object="text_completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage=usage,
        )

    @staticmethod
    def _build_logprobs(
        meta_info: Dict, text_offset_base: int = 0
    ) -> Optional[CompletionLogprobs]:
        """Build a legacy ``CompletionLogprobs`` from sglang ``meta_info``.

        Mirrors ``vllm/core.py:_build_logprobs``: parallel
        ``text_offset`` / ``tokens`` / ``token_logprobs`` / ``top_logprobs``
        lists with a ``-9999.0`` floor and ``text_offset`` accumulation.
        ``text_offset_base`` shifts every ``text_offset`` by the number of
        completion characters already streamed, so each streamed chunk reports
        absolute offsets instead of restarting at 0 (vLLM gets the same result
        by building cumulative logprobs and then slicing).
        Returns ``None`` when ``meta_info`` carries no output logprob data
        (the caller did not request ``return_logprob``, or the fields are
        absent/malformed) -- no crash, no fabricated probabilities.
        """
        token_lps = meta_info.get("output_token_logprobs")
        if not token_lps:
            return None
        # current sglang field is output_top_logprobs; older releases used
        # output_topk_logprobs (a dict of decoded_text -> logprob).
        top_lps = meta_info.get("output_top_logprobs") or meta_info.get(
            "output_topk_logprobs"
        )
        tokens: List[str] = []
        token_logprobs: List[Optional[float]] = []
        top_logprobs: List[Optional[Dict[str, float]]] = []
        text_offset: List[int] = []
        chat_indices: List[int] = []
        offset = text_offset_base
        for i, entry in enumerate(token_lps):
            lp, token_text = extract_entry(entry)
            tokens.append(token_text or "")
            token_logprobs.append(max(float(lp), -9999.0) if lp is not None else None)
            top_entry = top_lps[i] if (top_lps and i < len(top_lps)) else None
            needs_chat_row = "�" in tokens[-1]
            if isinstance(top_entry, dict):
                top_dict = {
                    text: max(float(v), -9999.0)
                    for text, v in top_entry.items()
                    if v is not None
                }
                top_logprobs.append(top_dict or None)
                needs_chat_row |= any("�" in label for label in top_dict)
            elif top_entry:
                alt_top: Dict[str, float] = {}
                for alt in top_entry:
                    alt_lp, alt_text = extract_entry(alt)
                    if alt_text is not None and alt_lp is not None:
                        # Legacy top_logprobs is a mapping. Keep the highest
                        # ranked spelling and disambiguate collisions by ID.
                        if alt_text in alt_top:
                            needs_chat_row = True
                            alt_text = f"token_id:{alt[1]}"
                            while alt_text in alt_top:
                                alt_text = f"token_id:{alt_text}"
                        elif "�" in alt_text:
                            needs_chat_row = True
                        alt_top[alt_text] = max(float(alt_lp), -9999.0)
                top_logprobs.append(alt_top or None)
            else:
                top_logprobs.append(None)
            if needs_chat_row and lp is not None:
                chat_indices.append(i)
            text_offset.append(offset)
            if token_text:
                offset += len(token_text)
        scores = CompletionLogprobs(
            text_offset=text_offset,
            token_logprobs=token_logprobs,
            tokens=tokens,
            top_logprobs=top_logprobs,
        )
        if chat_indices:
            detailed = SGLangLogprobs(scores)
            for i in chat_indices:
                top_entry = top_lps[i] if top_lps and i < len(top_lps) else None
                detailed.add_row(i, token_lps[i], top_entry)
            return cast(CompletionLogprobs, detailed)
        return scores

    @classmethod
    def _filter_sampling_params(cls, sampling_params: dict):
        if not sampling_params.get("lora_name"):
            sampling_params.pop("lora_name", None)
        return sampling_params

    @staticmethod
    def _lift_logprob_request_params(sampling_params: dict) -> dict:
        """Pop sglang's top-level GenerateReqInput fields out of the
        sampling_params dict. sglang reads them off GenerateReqInput, not
        SamplingParams; leaving them in sampling_params crashes the msgspec
        SamplingParams with unknown kwargs (#3553).
        """
        top: Dict = {}
        for k in (
            "priority",
            "return_logprob",
            "top_logprobs_num",
            "return_text_in_logprobs",
            "cache_salt",
            "require_reasoning",
            "max_thinking_tokens",
            "bootstrap_host",
            "bootstrap_port",
            "bootstrap_room",
            "mm_processor_kwargs",
        ):
            if k in sampling_params:
                top[k] = sampling_params.pop(k)
        return top

    @staticmethod
    def _slice_stream_logprobs(meta_info: Dict, consumed: int) -> Tuple[Dict, int]:
        """Slice cumulative sglang streaming logprob arrays to the per-chunk delta.

        With ``incremental_streaming_output=False``, every
        streamed ``meta_info`` carries cumulative ``output_token_logprobs`` and
        ``output_top_logprobs``. Forwarding it unchanged re-emits earlier tokens
        on every chunk (chunk 1 -> ``[A]``, chunk 2 -> ``[A, B]`` instead of
        ``[B]``). This returns a shallow-copied ``meta_info`` whose logprob
        arrays hold only the not-yet-consumed tail, plus the new consumed count
        (the full cumulative length after this chunk). When this chunk carries
        no logprob data, ``meta_info`` is returned unchanged and the counter is
        untouched so a later cumulative chunk still slices correctly.
        """
        token_lps = meta_info.get("output_token_logprobs")
        if not token_lps:
            return meta_info, consumed
        total = len(token_lps)
        delta = dict(meta_info)
        delta["output_token_logprobs"] = token_lps[consumed:]
        top_lps = meta_info.get("output_top_logprobs") or meta_info.get(
            "output_topk_logprobs"
        )
        if isinstance(top_lps, list):
            sliced_top = top_lps[consumed:]
            if "output_top_logprobs" in meta_info:
                delta["output_top_logprobs"] = sliced_top
            elif "output_topk_logprobs" in meta_info:
                delta["output_topk_logprobs"] = sliced_top
            else:
                delta["output_top_logprobs"] = sliced_top
        return delta, total

    def _stream_output_modes(self, return_logprob: bool) -> Tuple[bool, bool]:
        """Return whether text and logprobs, respectively, arrive as deltas."""
        # Repeated text is valid. Read the protocol from the running engine
        # instead of guessing from the length or a common prefix.
        args = getattr(self._engine, "server_args", None)
        incremental = getattr(args, "incremental_streaming_output", None)
        if incremental is None:
            config = getattr(self, "_model_config", None) or {}
            incremental = config.get("incremental_streaming_output", False)
        if not incremental:
            return False, False
        if return_logprob:
            version = _get_sglang_version()
            if (
                version is not None
                and version < INCREMENTAL_LOGPROBS_MIN_SGLANG_VERSION
            ):
                return True, False
        return True, True

    async def _stream_generate(
        self,
        prompt: Union[str, List[int]],
        image_data: Optional[Union[List[str], str]] = None,
        request_id: Optional[str] = None,
        *,
        _coalesce_text: bool = False,
        _on_empty_usage: Optional[Callable[[Dict], None]] = None,
        **sampling_params,
    ):
        import aiohttp

        input_ids = sampling_params.pop("_xavier_input_ids", None)
        sampling_params = self._filter_sampling_params(sampling_params)
        json_data = {
            **_prompt_payload(prompt, input_ids),
            "rid": request_id,
            "image_data": image_data,
            "sampling_params": sampling_params,
            "stream": True,
            **self._lift_logprob_request_params(sampling_params),
        }
        incremental, incremental_logprobs = self._stream_output_modes(
            bool(json_data.get("return_logprob"))
        )
        pos = 0
        logprob_consumed = 0
        pending_tokens: List[Any] = []
        pending_top: List[Any] = []
        muse = is_muse_family(getattr(self, "model_family", None))
        last_output_ids = None

        timeout = aiohttp.ClientTimeout(total=3 * 3600)
        pd_decode = self._is_pd_decode()
        finished = False
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            async with session.post(
                self._engine.generate_url, json=json_data, headers=self._engine_headers()  # type: ignore
            ) as response:
                response.raise_for_status()
                coalesce = (
                    _coalesce_text
                    and incremental
                    and sampling_params.get("n", 1) == 1
                    and not json_data.get("return_logprob")
                    and not pd_decode
                    and not muse
                )
                async for data in iter_stream_events(
                    response.content.iter_any(), coalesce
                ):
                    if pd_decode:
                        finished = self._check_pd_finish(data["meta_info"]) or finished
                    meta_info = data["meta_info"]
                    if muse and data.get("output_ids"):
                        last_output_ids = data["output_ids"][-1:]
                    finish_reason = meta_info.get("finish_reason")
                    if isinstance(finish_reason, dict):
                        finish_reason = finish_reason.get("type")
                    # A queue notification need not carry a text field.
                    text = (
                        (data.get("text") or "")
                        if finish_reason == "abort"
                        else data["text"]
                    )
                    cur = text if incremental else text[pos:]
                    terminal = (
                        finish_reason is not None
                        and str(finish_reason).lower() != "none"
                    )
                    # Detokenization can hold text across token boundaries.
                    # A skipped delta's scores will not be sent again.
                    if incremental_logprobs and (pending_tokens or not cur):
                        tokens = meta_info.get("output_token_logprobs") or []
                        if tokens:
                            pending_tokens.extend(tokens)
                            top = (
                                meta_info.get("output_top_logprobs")
                                or meta_info.get("output_topk_logprobs")
                                or []
                            )
                            # A missing alternative row occupies a sampled
                            # position and must not shift the next delta.
                            pending_top.extend(top[: len(tokens)])
                            pending_top.extend([None] * (len(tokens) - len(top)))
                        if pending_tokens and (cur or terminal):
                            meta_info["output_token_logprobs"] = pending_tokens
                            meta_info["output_top_logprobs"] = pending_top
                            pending_tokens, pending_top = [], []
                    if not cur and not terminal:
                        # Detokenization can delay text even as usage advances.
                        # Keep scores buffered until the next visible delta.
                        if (
                            _on_empty_usage is not None
                            and meta_info.get("prompt_tokens") is not None
                            and meta_info.get("completion_tokens") is not None
                        ):
                            _on_empty_usage(meta_info)
                        continue
                    if not incremental_logprobs:
                        (
                            meta_info,
                            logprob_consumed,
                        ) = SGLANGModel._slice_stream_logprobs(
                            meta_info, logprob_consumed
                        )
                    if finish_reason == "stop" and last_output_ids:
                        meta_info["_muse_output_ids"] = last_output_ids
                    yield meta_info, cur
                    if not incremental:
                        pos += len(cur)
        if pd_decode and not finished:
            raise RuntimeError("SGLang PD decode stream ended without a finish reason")

    async def _non_stream_generate(
        self,
        prompt: Union[str, List[int]],
        image_data: Optional[Union[List[str], str]] = None,
        request_id: Optional[str] = None,
        **sampling_params,
    ) -> dict:
        import aiohttp

        input_ids = sampling_params.pop("_xavier_input_ids", None)
        sampling_params = self._filter_sampling_params(sampling_params)
        json_data = {
            **_prompt_payload(prompt, input_ids),
            "rid": request_id,
            "image_data": image_data,
            "sampling_params": sampling_params,
            **self._lift_logprob_request_params(sampling_params),
        }
        session_options: Dict[str, Any] = {"trust_env": True}
        if getattr(self, "_xavier_handoff", None) is not None:
            # The handoff has its own configurable progress/lease deadlines.
            # aiohttp's default total=300 must not shorten that wait.
            session_options["timeout"] = aiohttp.ClientTimeout(total=None)
        async with aiohttp.ClientSession(**session_options) as session:
            async with session.post(
                self._engine.generate_url, json=json_data, headers=self._engine_headers()  # type: ignore
            ) as response:
                response.raise_for_status()
                state = await response.json()
                if self._is_pd_decode():
                    self._check_pd_finish(state["meta_info"])
                return state

    def _is_pd_decode(self) -> bool:
        handoff = getattr(self, "_xavier_handoff", None) or getattr(
            self, "_nixl_handoff", None
        )
        return handoff is not None and handoff.role == "decode"

    @staticmethod
    def _check_pd_finish(meta_info: dict) -> bool:
        reason = meta_info.get("finish_reason")
        if isinstance(reason, dict):
            if reason.get("type") == "abort":
                raise RuntimeError(
                    f"SGLang PD decode aborted: {reason.get('message', 'KV transfer failed')}"
                )
            reason = reason.get("type")
        elif reason == "abort":
            raise RuntimeError("SGLang PD decode aborted")
        return reason is not None and str(reason).lower() != "none"

    async def check_kv_health(self) -> None:
        import aiohttp

        from .kv_handoff import health_timeout

        if self._engine is None:
            raise RuntimeError("SGLang engine is not running")
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=health_timeout())
        ) as session:
            async with session.get(
                self._engine.url + "/health", headers=self._engine_headers()
            ) as response:
                response.raise_for_status()

    def get_runtime_context_length(self) -> Optional[int]:
        import requests

        from ..context_length import normalize_runtime_positive_int

        if self._engine is None:
            return None
        with requests.get(
            self._engine.url + "/v1/models",
            headers=self._engine_headers(),
            timeout=2,
        ) as response:
            response.raise_for_status()
            # The base ModelCard exposes model_config.context_len. LoRA cards
            # have a parent and do not report their own context capacity.
            for card in response.json().get("data", []):
                if card.get("parent") is None:
                    return normalize_runtime_positive_int(card.get("max_model_len"))
            return None

    def _engine_headers(self) -> dict:
        api_key = getattr(self, "_model_config", {}).get("api_key")
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def abort_request(self, request_id: str) -> str:
        import aiohttp

        if self._prefill is not None and self._prefill.abort(request_id):
            return "DONE"
        # Explicit abort and interrupted-stream cleanup share one native operation.
        pending = self.__dict__.setdefault("_abort_request_futures", {})
        if request_id in pending:
            return await asyncio.shield(pending[request_id])
        if request_id not in self._active_request_ids:
            return "NO_OP"
        assert self._engine is not None
        future = pending[request_id] = asyncio.get_running_loop().create_future()
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=5), trust_env=True
            ) as session:
                async with session.post(
                    self._engine.url + "/abort_request",
                    json={"rid": request_id},
                    headers=self._engine_headers(),
                ) as response:
                    response.raise_for_status()
        except BaseException as exc:
            pending.pop(request_id, None)
            # A joined stream cleanup was not cancelled itself: give it a plain error.
            future.set_exception(
                exc
                if isinstance(exc, Exception)
                else RuntimeError(
                    f"Abort of SGLang request {request_id} was interrupted"
                )
            )
            future.exception()  # Also consume failures when there are no joiners.
            raise
        future.set_result("DONE")  # Retain success until the active stream is released.
        return "DONE"

    def _is_hy4_json(self, config: Dict[str, Any]) -> bool:
        family = getattr(self, "model_family", None)
        return getattr(family, "tool_parser", None) == "hy4" and (
            config.get("response_format") or {}
        ).get("type") in ("json_schema", "json_object")

    def _validate_structured_reasoning(self, thinking: bool) -> None:
        if not thinking and not getattr(self, "_model_config", {}).get(
            "reasoning_parser"
        ):
            return
        try:
            from sglang.srt.managers.io_struct import GenerateReqInput

            supported = "require_reasoning" in getattr(
                GenerateReqInput, "__dataclass_fields__", {}
            )
        except (ImportError, AttributeError):
            supported = False
        if not supported or not getattr(self, "_model_config", {}).get(
            "reasoning_parser"
        ):
            raise NotImplementedError(
                "This SGLang engine cannot combine structured output with thinking; "
                "it requires a reasoning parser and request-level reasoning constraints"
            )

    def _validate_hy4_structured_reasoning(self, thinking: bool) -> None:
        try:
            self._validate_structured_reasoning(thinking)
        except NotImplementedError as exc:
            raise InvalidModelRequestError(
                "Hy4 structured output requires SGLang request-level reasoning support. "
                "Install a compatible reasoning plugin or set enable_thinking=false "
                "and close any open assistant reasoning prefill."
            ) from exc

    def _preflight_hy4_reasoning(self, config: Dict, assistant: Optional[Dict]) -> None:
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, self.reasoning_parser
            )
            or {}
        )
        if assistant is not None:
            # Render only the final turn. The Hy4 template never appends a
            # generation prompt after an assistant message.
            prompt = self.get_full_context(
                self._transform_messages([assistant]),
                self.model_family.chat_template,
                **context,
            )
            thinking = prompt_opens_reasoning(prompt, self.reasoning_parser)
        else:
            thinking = bool(
                context.get("add_generation_prompt", True)
                and context.get("enable_thinking")
            )
        self._validate_hy4_structured_reasoning(thinking)

    def prepare_reasoning_request(self, config: Dict) -> Dict:
        config = dict(config)
        assistant = config.pop("_hy4_preflight_assistant", None)
        config = super().prepare_reasoning_request(config)
        if getattr(getattr(self, "model_family", None), "tool_parser", None) == "hy4":
            forced = is_forced_tool_choice(config)
            if forced:
                validate_hy4_forced_tools(config)
            if forced or self._is_hy4_json(config):
                self._preflight_hy4_reasoning(config, assistant)
        return config

    def _validate_forced_tools(self, config: Dict) -> None:
        if is_forced_tool_choice(config):
            context = (
                self._get_chat_template_kwargs_from_generate_config(
                    config, self.reasoning_parser
                )
                or {}
            )
            if (
                context.get("enable_thinking")
                and self.reasoning_parser
                and self.reasoning_parser.reasoning_end_tag
            ):
                if context.get("thinking_budget") is not None:
                    raise ValueError(
                        "Forced tool choice is incompatible with manual thinking"
                    )
                # Hy4 checks the final turn at preflight and the actual rendered
                # prompt in async_generate, including calls made without REST.
                family = getattr(self, "model_family", None)
                if getattr(family, "tool_parser", None) != "hy4":
                    self._validate_structured_reasoning(True)

    async def async_prepare_anthropic_request(self, messages: List[Dict], config: Dict):
        if is_muse_family(getattr(self, "model_family", None)):
            config = muse_anthropic_config(config)
        hy4 = getattr(getattr(self, "model_family", None), "tool_parser", None) == "hy4"
        if hy4 and is_forced_tool_choice(config):
            validate_hy4_forced_tools(config, anthropic=True)
        hy4_structured = hy4 and (
            is_forced_tool_choice(config) or self._is_hy4_json(config)
        )
        if hy4_structured:
            assistant = (
                messages[-1]
                if messages and messages[-1].get("role") == "assistant"
                else None
            )
            self._preflight_hy4_reasoning(config, assistant)
        self._validate_forced_tools(config)
        self._apply_thinking_budget(dict(config))
        if config.get("response_format") and not hy4_structured:
            context = (
                self._get_chat_template_kwargs_from_generate_config(
                    config, self.reasoning_parser
                )
                or {}
            )
            self._validate_structured_reasoning(
                bool(
                    context.get("enable_thinking")
                    and self.reasoning_parser
                    and self.reasoning_parser.reasoning_end_tag
                )
            )
        prepared = super().prepare_anthropic_request(messages, config)
        has_images = any(
            isinstance(message.get("content"), list)
            and any(part.get("type") == "image_url" for part in message["content"])
            for message in prepared["messages"]
        )
        # Image counting performs a native prefill. Reserve it for the explicit
        # count_tokens route, which falls back when input_tokens is zero.
        if not has_images:
            try:
                prepared["input_tokens"] = await self.async_count_tokens(
                    prepared["messages"], prepared["generate_config"]
                )
            except NotImplementedError:
                pass
        return prepared

    def _validate_hybrid_handoff_input(
        self,
        messages: Optional[List[Dict]] = None,
        image_data: Optional[Union[List[str], str]] = None,
    ) -> None:
        cache = getattr(self, "_xavier_cache_config", None) or {}
        if not cache.get("identity", {}).get("hybrid_layers"):
            return
        # SRT disables the vision processor but can still accept images. Its
        # language_model_only flag rejects these Qwen architectures at launch.
        if image_data or any(
            isinstance(message.get("content"), list)
            and any(
                not isinstance(part, dict) or part.get("type") != "text"
                for part in message["content"]
            )
            for message in messages or []
        ):
            raise InvalidModelRequestError(
                "SGLang hybrid Qwen Xavier handoff supports text input only"
            )

    async def async_count_tokens(
        self, messages: List[Dict], config: Optional[Dict] = None
    ) -> int:
        self._validate_hybrid_handoff_input(messages)
        config = copy.deepcopy(config or {})
        messages = copy.deepcopy(messages)
        if is_forced_tool_choice(config):
            messages, config, _ = prepare_forced_tools(messages, config)
        prepare = getattr(self, "_prepare_chat_inputs", None)
        tokenizer = self._get_tokenizer()
        if prepare is None or tokenizer is None:
            raise NotImplementedError(
                "This SGLang model does not expose chat token counting"
            )
        prompt, images, _tools, _context, _config = await prepare(messages, config)
        if images:
            if self._is_pd_decode():
                raise NotImplementedError(
                    "SGLang P/D decode replicas do not support image token counting"
                )
            # The native processor expands image placeholders into model-specific
            # tokens. A zero-output request runs that same processing/prefill path.
            result = await self._non_stream_generate(
                prompt,
                image_data=images,
                request_id=uuid.uuid4().hex,
                max_new_tokens=0,
            )
            return int(result["meta_info"]["prompt_tokens"])
        if isinstance(prompt, list):
            return len(prompt)
        return len(tokenizer.encode(prompt))

    def _apply_thinking_budget(self, config: Dict) -> None:
        if (config.get("_pd_kv_transfer_params") or {}).get("do_remote_decode"):
            # Prefill uses the same prompt but generates only a handoff token.
            config.pop("max_thinking_tokens", None)
            return
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, getattr(self, "reasoning_parser", None)
            )
            or {}
        )
        budget = context.get("thinking_budget")
        # 0 is a template-level budget (Seed-OSS), never an engine budget.
        if not budget or not context.get("enable_thinking"):
            return
        parser = getattr(self, "reasoning_parser", None)
        if parser is None or not (
            parser.reasoning_start_tag or parser.reasoning_end_tag
        ):
            return
        try:
            from sglang.srt.managers.io_struct import GenerateReqInput

            supported = "max_thinking_tokens" in getattr(
                GenerateReqInput, "__dataclass_fields__", {}
            )
        except ImportError:
            supported = False
        if not supported or not (self._model_config or {}).get(
            "enable_strict_thinking"
        ):
            raise NotImplementedError(
                "SGLang thinking budgets require request-level max_thinking_tokens "
                "and enable_strict_thinking=True"
            )
        config["max_thinking_tokens"] = budget
        config["require_reasoning"] = True

    async def _forced_tool_chat(self, messages, config, request_id):
        self._validate_forced_tools(config)
        stream = config.get("stream", False)
        include_usage = (config.get("stream_options") or {}).get("include_usage", False)
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, self.reasoning_parser
            )
            or {}
        )
        expose_reasoning = context.get(
            "reasoning_content",
            getattr(self.reasoning_parser, "reasoning_content", False),
        )
        config = {
            **config,
            "chat_template_kwargs": {**context, "reasoning_content": True},
        }
        messages, config, validators = prepare_forced_tools(messages, config)
        config["_anthropic_request"] = True
        config["stream"] = False
        completion = await self.async_chat(messages, config, request_id=request_id)
        completion = convert_forced_completion(completion, validators)
        if self.reasoning_parser and not expose_reasoning:
            for choice in completion["choices"]:
                choice["message"].pop("reasoning_content", None)
        if stream:
            return stream_forced_completion(completion, include_usage)
        return completion

    async def _prepare_chat_inputs(
        self, messages: List[Dict], generate_config: Dict
    ) -> Tuple[
        Union[str, List[int]], Optional[List[str]], Optional[List[Dict]], Dict, Dict
    ]:
        raise NotImplementedError("This SGLang model does not support chat")

    async def async_chat(
        self,
        messages: List[Dict],
        generate_config: Optional[Dict] = None,
        request_id: Optional[str] = None,
    ) -> Union[ChatCompletion, AsyncGenerator[ChatCompletionChunk, None]]:
        self._validate_hybrid_handoff_input(messages)
        config = dict(generate_config or {})
        continuous_usage = continuous_usage_requested(config)
        anthropic = config.get("_anthropic_request", False)
        muse = is_muse_family(getattr(self, "model_family", None))
        muse_json = muse and validate_muse_response_format(config)
        if muse:
            validate_muse_tools(config, anthropic=anthropic)
            if anthropic:
                config = muse_anthropic_config(config)
        self._apply_thinking_budget(config)
        hy4 = getattr(getattr(self, "model_family", None), "tool_parser", None) == "hy4"
        if hy4 and config.get("json_schema") is None:
            # A null native field must not mask the generated tool schema.
            config.pop("json_schema", None)
        if is_forced_tool_choice(config) and (anthropic or hy4):
            if hy4 and "json_schema" in config:
                raise InvalidModelRequestError(
                    "Forced tool choice cannot be combined with json_schema"
                )
            if hy4:
                validate_hy4_forced_tools(config, anthropic=anthropic)
            return await self._forced_tool_chat(messages, config, request_id)
        if muse or hy4:
            native_schema = config.get("json_schema")
            if native_schema is not None and not (
                isinstance(native_schema, dict)
                or (isinstance(native_schema, str) and native_schema.strip())
            ):
                raise InvalidModelRequestError(
                    "Hy4 requires a JSON schema object"
                    if hy4
                    else "Muse-Spark-Open requires a JSON schema object"
                )
            if hy4 and isinstance(native_schema, dict):
                config["json_schema"] = json.dumps(native_schema)
        hy4_json = self._is_hy4_json(config)
        if muse:
            plain_json = not anthropic and (muse_json or native_schema is not None)
        elif hy4:
            # Preserve token-zero constraints for native json_schema requests.
            plain_json = not anthropic and not hy4_json and native_schema is not None
        else:
            plain_json = not anthropic and (config.get("response_format") or {}).get(
                "type"
            ) in {"json_schema", "json_object"}
        raw_muse_output = muse and plain_json
        anthropic_schema = (
            muse
            and anthropic
            and (config.get("_require_structured_output") or muse_json)
        )
        parallel = config.pop("parallel_tool_calls", True)
        choice = config.pop("tool_choice", None)
        if choice == "none":
            config.pop("tools", None)
        prompt, images, tools, context, config = await self._prepare_chat_inputs(
            messages, config
        )
        # With thinking disabled the grammar applies before any Muse header.
        if anthropic_schema and (context or {}).get("enable_thinking") is False:
            raw_muse_output = True
        should_parse_tools = bool(tools) and not raw_muse_output
        parser = None if plain_json or raw_muse_output else self.reasoning_parser
        if parser is not None:
            parser = parser.for_request(tools)
        context = {**context, "_anthropic_request": anthropic}
        if hy4_json and parser and isinstance(prompt, str):
            context["enable_thinking"] = prompt_opens_reasoning(prompt, parser)
        if hy4_prompt_is_closed(prompt, parser):
            context["enable_thinking"] = False
            parser = None
        hide_reasoning = bool(
            hy4_json
            and parser
            and context.get("enable_thinking")
            and not context.get("reasoning_content", parser.reasoning_content)
        )
        if hide_reasoning:
            context["reasoning_content"] = True
        completion = await self.async_generate(
            prompt,
            image_data=images,
            generate_config=cast(SGLANGGenerateConfig, config),
            tools=tools if should_parse_tools else None,
            request_id=request_id,
        )
        if config.get("stream"):
            assert isinstance(completion, AsyncGenerator)
            stream_ctx = with_continuous_usage(context, continuous_usage)
            if should_parse_tools:
                chunks = self._async_to_tool_completion_chunks(
                    completion, with_prompt_reasoning(stream_ctx, prompt, parser), tools
                )
            else:
                chunks = self._async_to_chat_completion_chunks(
                    completion, parser, stream_ctx
                )
            if hide_reasoning:
                chunks = self._stream_without_reasoning(chunks)
            return (
                cast(
                    AsyncGenerator[ChatCompletionChunk, None],
                    single_tool_stream(chunks),
                )
                if parallel is False
                else chunks
            )
        assert not isinstance(completion, AsyncGenerator)
        if should_parse_tools:
            token = chat_context_var.set(with_prompt_reasoning(context, prompt, parser))
            try:
                result = self._post_process_completion(
                    self.model_family, self.model_uid, completion, tools
                )
            finally:
                chat_context_var.reset(token)
        elif hy4_json:
            token = chat_context_var.set(context)
            try:
                result = self._to_chat_completion(completion, parser)
            finally:
                chat_context_var.reset(token)
            if hide_reasoning:
                for choice in result["choices"]:
                    choice["message"].pop("reasoning_content", None)
        else:
            result = self._to_chat_completion(completion, parser)
        transfer = cast(Dict[str, Any], completion).get("_pd_kv_transfer_params")
        if transfer is not None:
            result["_pd_kv_transfer_params"] = transfer
        return (
            cast(ChatCompletion, single_tool_completion(result))
            if parallel is False
            else result
        )

    async def _cached_tokenizer(self) -> Any:
        # Caller holds the prefill tokenizer lock. Runtime.get_tokenizer()
        # may reconstruct the entire vocabulary, so keep it off the actor loop.
        tokenizer = self._prefill_tokenizer
        if tokenizer is None:
            engine = self._engine
            tokenizer = await asyncio.to_thread(self._get_tokenizer)
            if self._engine is engine:
                self._prefill_tokenizer = tokenizer
        return tokenizer

    async def _resolve_score_bytes(self, scores: SGLangLogprobs) -> None:
        if not scores.fragments:
            return
        try:
            async with self._prefill_tokenizer_lock:
                tokenizer = await self._cached_tokenizer()
            scores.resolve_bytes(tokenizer)
        except Exception:
            # A remote or custom tokenizer may not expose vocabulary bytes.
            # Never claim that the UTF-8 encoding of U+FFFD was sampled.
            logger.debug("SGLang logprob bytes unavailable", exc_info=True)

    async def _prefill_size(self, prompt: Union[str, List[int]], config: dict) -> int:
        if self._prefill is None:
            return 0
        ids = config.get("_xavier_input_ids")
        if ids is not None:
            return len(ids)
        if isinstance(prompt, list):
            return len(prompt)
        threshold = self._prefill.policy.long_tokens
        if len(prompt) * 4 + 8 < threshold:
            return len(prompt.encode("utf-8", errors="replace")) + 8
        try:
            # Runtime.get_tokenizer() can reconstruct the tokenizer on each
            # call. Keep construction and encoding off the actor loop. Small
            # prompts and pretokenized requests never wait on this lock.
            async with self._prefill_tokenizer_lock:
                tokenizer = await self._cached_tokenizer()
                return len(await asyncio.to_thread(tokenizer.encode, prompt))
        except Exception:
            # Tokenization can be delegated to the native HTTP server.
            logger.debug("Prefill token estimate unavailable", exc_info=True)
            return threshold

    async def async_generate(
        self,
        prompt: Union[str, List[int]],
        generate_config: Optional[SGLANGGenerateConfig] = None,
        *,
        image_data: Optional[Union[List[str], str]] = None,
        tools: Optional[List[Dict]] = None,
        request_id: Optional[str] = None,
    ) -> Union[Completion, AsyncGenerator[CompletionChunk, None]]:
        self._validate_hybrid_handoff_input(image_data=image_data)
        config = dict(generate_config or {})
        config_request_id = config.pop("request_id", None)
        if request_id is None and config_request_id is not None:
            request_id = str(config_request_id)
        priority = validate_request_priority(config.get("priority", 0))
        priority_enabled = self.supports_chat_priority()
        if priority and not priority_enabled:
            raise ValueError(SGLANG_PRIORITY_DISABLED)
        if priority_enabled:
            # Xinference uses lower values first, regardless of SGLang's
            # native scheduling direction (higher values first by default).
            lower_first = (self._model_config or {}).get(
                "schedule_low_priority_values_first", False
            )
            config["priority"] = priority if lower_first else -priority
        else:
            config.pop("priority", None)
        from ..xavier.cache_lifecycle import CACHE_SESSION_ARG

        cache_session = config.pop(CACHE_SESSION_ARG, None)
        anthropic = config.pop("_anthropic_request", False)
        hy4_json = self._is_hy4_json(config)
        transfer = config.pop("_pd_kv_transfer_params", None)
        pd: Any = getattr(self, "_xavier_handoff", None) or getattr(
            self, "_nixl_handoff", None
        )
        handoff = None
        pending_handoff = None

        async def release_handoff(active_handoff, failed):
            try:
                await pd.release(active_handoff, failed=failed)
            except Exception:
                logger.warning(
                    "Failed to release SGLang handoff for request %s",
                    request_id,
                    exc_info=True,
                )

        prefill = isinstance(transfer, dict) and transfer.get("do_remote_decode")
        if transfer is not None:
            if pd is None or image_data is not None:
                raise ValueError("KV handoff requires a SGLang text PD replica")
            if config.pop("n", 1) != 1:
                raise ValueError("SGLang PD requires n=1")
            if prefill:
                if pd.role != "prefill":
                    raise ValueError("Remote decode requires a SGLang prefill replica")
                config.update(
                    max_tokens=1,
                    max_new_tokens=1,
                    stream=False,
                )
        if "json_schema" in config and is_muse_family(
            getattr(self, "model_family", None)
        ):
            schema = config["json_schema"]
            if schema is None:
                # Let response_format supply the constraint when the native field is null.
                config.pop("json_schema")
            elif isinstance(schema, dict):
                # An empty object is a valid schema.
                config["json_schema"] = json.dumps(schema)
        sanitized_generate_config = self._sanitize_generate_config(
            cast(SGLANGGenerateConfig, config)
        )
        from ..xavier.cache_lifecycle import CacheSessionTag, bind_cache_session

        if (
            isinstance(cache_session, CacheSessionTag)
            and self.supports_agent_cache_lifecycle()
        ):
            from ..xavier.prefix import prefix_keys

            # Send these exact token IDs to SGLang, avoiding a second tokenizer
            # pass with potentially different BOS defaults in its HTTP server.
            tokens = (
                prompt
                if isinstance(prompt, list)
                else await asyncio.to_thread(self._get_tokenizer().encode, prompt)
            )
            await bind_cache_session(
                self._xavier_cache_config,
                cache_session,
                prefix_keys(
                    tokens,
                    self._xavier_cache_config["contract"]["block_size"],
                    sanitized_generate_config.get("cache_salt"),
                ),
            )
            cast(Dict[str, Any], sanitized_generate_config)[
                "_xavier_input_ids"
            ] = tokens
        parser = getattr(self, "reasoning_parser", None)
        thinking = bool(
            parser and parser.reasoning_end_tag and parser.is_enable_thinking()
        )
        if hy4_json and parser and isinstance(prompt, str):
            thinking = prompt_opens_reasoning(prompt, parser)
        if thinking or tools or is_muse_family(getattr(self, "model_family", None)):
            sanitized_generate_config["skip_special_tokens"] = False
        if sanitized_generate_config.get("json_schema"):
            if anthropic or hy4_json:
                if not hy4_json and hy4_prompt_is_closed(prompt, parser):
                    thinking = False
                if hy4_json:
                    self._validate_hy4_structured_reasoning(thinking)
                else:
                    self._validate_structured_reasoning(thinking)
                if getattr(self, "_model_config", {}).get("reasoning_parser"):
                    sanitized_generate_config["require_reasoning"] = thinking
            else:
                # OpenAI historically constrained from the first generated token.
                # Old engines need neither a plugin nor the new request field.
                try:
                    self._validate_structured_reasoning(False)
                except NotImplementedError:
                    pass
                else:
                    if getattr(self, "_model_config", {}).get("reasoning_parser"):
                        sanitized_generate_config["require_reasoning"] = False
        logger.debug(
            "Enter generate, prompt: %s, generate config: %s",
            prompt,
            redact_cache_salt(generate_config),
        )
        stream = sanitized_generate_config.pop("stream")
        stream_options = sanitized_generate_config.pop("stream_options")

        include_usage = (
            stream_options.pop("include_usage", False)
            if isinstance(stream_options, dict)
            else False
        )

        # Validate generation options before reserving any shared KV capacity.
        async def prepare_handoff():
            nonlocal pending_handoff, handoff
            if transfer is None:
                return
            options = {}
            if getattr(self, "_xavier_handoff", None) is not None:
                options["cache_salt"] = (generate_config or {}).get("cache_salt")
            if prefill:
                pending_handoff = await pd.prepare(prompt, transfer, **options)
            else:
                handoff = await pd.accept(prompt, transfer, **options)
            active_handoff = pending_handoff if prefill else handoff
            assert active_handoff is not None
            cast(Dict[str, Any], sanitized_generate_config).update(
                bootstrap_host=active_handoff.get("host", "xavier"),
                bootstrap_port=active_handoff.get("port", 1),
                bootstrap_room=active_handoff["room"],
            )

        if not request_id:
            request_id = str(uuid.uuid1())
        admission = self._admit_prefill(
            request_id,
            await self._prefill_size(prompt, cast(dict, sanitized_generate_config)),
            sanitized_generate_config.get("cache_salt"),
        )

        async def non_stream(observe):
            nonlocal pending_handoff
            completed = False
            self._active_request_ids.add(request_id)
            try:
                await prepare_handoff()
                state = await self._non_stream_generate(
                    prompt,
                    image_data,
                    request_id=request_id,
                    **sanitized_generate_config,
                )
                # The JSON endpoint reports final usage, not first-token time.
                meta = state["meta_info"]
                if is_abort_notification(meta):
                    if pending_handoff is not None:
                        raise RuntimeError("SGLang PD prefill aborted")
                    # Queued requests have no prefill observation. A retracted
                    # non-streaming request may already have partial output.
                    output_text = state.get("text") or ""
                    meta = {
                        **meta,
                        "prompt_tokens": meta.get("prompt_tokens") or 0,
                        "completion_tokens": meta.get("completion_tokens") or 0,
                    }
                else:
                    output_text = state["text"]
                    observe(
                        meta.get("prompt_tokens"),
                        meta.get("cached_tokens"),
                        timed=False,
                    )
                if handoff is not None:
                    await pd.check_hit(meta, handoff)
                result = self._convert_state_to_completion(
                    request_id,
                    model=self.model_uid,
                    output_text=output_text
                    + (
                        muse_sglang_stop_boundary(
                            state["meta_info"].get("finish_reason"),
                            state.get("output_ids"),
                        )
                        if tools and is_muse_family(getattr(self, "model_family", None))
                        else ""
                    ),
                    meta_info=meta,
                )
                if meta.get("output_token_logprobs"):
                    logprobs = result["choices"][0]["logprobs"]
                    if isinstance(logprobs, SGLangLogprobs):
                        await self._resolve_score_bytes(logprobs)
                if is_muse_family(getattr(self, "model_family", None)):
                    prepare_sglang_scores(
                        result["choices"][0], state["meta_info"], self._get_tokenizer
                    )
                if prefill:
                    cast(Dict[str, Any], result)["_pd_kv_transfer_params"] = (
                        await pd.publish(pending_handoff)
                    )
                    pending_handoff = None
                completed = True
                return result
            finally:
                try:
                    if not completed:
                        try:
                            await self.abort_request(request_id)
                        except Exception:
                            logger.warning(
                                "Failed to abort SGLang request %s",
                                request_id,
                                exc_info=True,
                            )
                finally:
                    self._active_request_ids.discard(request_id)
                    self.__dict__.get("_abort_request_futures", {}).pop(
                        request_id, None
                    )
                if handoff is not None:
                    await release_handoff(handoff, failed=not completed)
                if pending_handoff is not None:
                    await release_handoff(pending_handoff, failed=True)

        if not stream:
            async with admission as observe:
                return await non_stream(observe)
        else:

            diagnostics = inference_diagnostics.current_chat.get()

            async def stream_results(observe) -> AsyncGenerator[CompletionChunk, None]:
                usage = CompletionUsage(
                    prompt_tokens=0, completion_tokens=0, total_tokens=0
                )
                output_chars = 0
                check_marker = bool(tools) and not getattr(
                    getattr(self, "tool_parser", None),
                    "handles_tool_call_marker",
                    False,
                )
                marker = QWEN_TOOL_CALL_SYMBOLS[0]
                prefix = ""
                pending_chunks: List[CompletionChunk] = []
                tool_text: List[str] = []
                tool_scores: List[CompletionLogprobs] = []
                chunk = None
                finish_reason = None
                terminal_ids = None
                handoff_checked = False
                saw_usage = False

                def record_empty_usage(meta: Dict) -> None:
                    nonlocal usage, saw_usage
                    if not saw_usage:
                        observe(meta["prompt_tokens"], meta.get("cached_tokens"))
                    usage = self._get_completion_usage(meta)
                    saw_usage = True

                muse = is_muse_family(getattr(self, "model_family", None))
                scores = MuseSGLangStream() if muse else None
                async for meta_info, out in self._stream_generate(
                    prompt,
                    image_data,
                    request_id=request_id,
                    _coalesce_text=not tools and not thinking,
                    _on_empty_usage=record_empty_usage,
                    **sanitized_generate_config,
                ):
                    if is_abort_notification(meta_info, usage["completion_tokens"]):
                        # Preserve the last observed counters (zero before
                        # prefill). The abort echo is not a new text delta.
                        finish_reason = "abort"
                        continue
                    if not saw_usage:
                        observe(
                            meta_info["prompt_tokens"], meta_info.get("cached_tokens")
                        )
                    if handoff is not None and not handoff_checked:
                        await pd.check_hit(meta_info, handoff)
                        # Native decode starts only after the full KV handoff.
                        # Completion is immutable; check before exposing output
                        # without a supervisor RPC for each decoded token.
                        handoff_checked = True
                    new_chunk = self._convert_state_to_completion_chunk(
                        request_id,
                        self.model_uid,
                        output_text=out,
                        meta_info=meta_info,
                        text_offset_base=output_chars
                        + (scores.pending_chars if scores is not None else 0),
                    )
                    if meta_info.get("output_token_logprobs"):
                        logprobs = new_chunk["choices"][0]["logprobs"]
                        if isinstance(logprobs, SGLangLogprobs):
                            await self._resolve_score_bytes(logprobs)
                    finish_reason = meta_info["finish_reason"]
                    terminal_ids = meta_info.get("_muse_output_ids")
                    if scores is not None:
                        out = scores.process(
                            new_chunk["choices"][0], meta_info, self._get_tokenizer
                        )
                    output_chars += len(out)
                    usage = new_chunk["usage"]
                    saw_usage = True
                    if not out:
                        # Keep terminal metadata without replacing buffered tool text.
                        continue
                    chunk = new_chunk
                    if finish_reason is not None:
                        # A final delta can carry text. Only final_chunk closes
                        # the stream, after all text and tool boundaries.
                        chunk["choices"][0]["finish_reason"] = None
                    # Only legacy Qwen tool calls need the entire response.
                    if check_marker or tool_text:
                        chunk_scores = chunk["choices"][0]["logprobs"]
                        if chunk_scores is not None:
                            tool_scores.append(chunk_scores)
                    if tool_text:
                        tool_text.append(out)
                        continue
                    if check_marker:
                        prefix += out
                        if prefix.startswith(marker):
                            tool_text.append(prefix)
                            pending_chunks.clear()
                            continue
                        if marker.startswith(prefix):
                            pending_chunks.append(chunk)
                            continue
                        check_marker = False
                        tool_scores.clear()
                        for pending in pending_chunks:
                            yield pending
                        pending_chunks.clear()
                    yield chunk

                # A truncated marker is ordinary text.
                for pending in pending_chunks:
                    yield pending
                if tool_text:
                    assert chunk is not None
                    chunk["choices"][0]["text"] = "".join(tool_text)
                    chunk["choices"][0]["logprobs"] = join_logprobs(tool_scores)
                    yield chunk

                boundary = (
                    scores.finish(finish_reason, terminal_ids, tools)
                    if scores is not None
                    else ""
                )
                if isinstance(finish_reason, dict):
                    finish_reason = finish_reason.get("type")
                finish_reason = (
                    "stop"
                    if finish_reason is None
                    or (
                        isinstance(finish_reason, str)
                        and finish_reason.lower() == "none"
                    )
                    else finish_reason
                )
                final_chunk = generate_completion_chunk(
                    boundary,
                    finish_reason=finish_reason,
                    chunk_id=request_id,
                    model_uid=self.model_uid,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    total_tokens=usage["total_tokens"],
                )
                if diagnostics is not None and saw_usage:
                    diagnostics.usage(usage)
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

            async def pd_stream():
                async with admission as observe:
                    completed = False
                    self._active_request_ids.add(request_id)
                    try:
                        await prepare_handoff()
                        async for chunk in stream_results(observe):
                            yield chunk
                        completed = True
                    finally:
                        try:
                            if not completed:
                                try:
                                    await self.abort_request(request_id)
                                except Exception:
                                    logger.warning(
                                        "Failed to abort SGLang request %s",
                                        request_id,
                                        exc_info=True,
                                    )
                        finally:
                            self._active_request_ids.discard(request_id)
                            self.__dict__.get("_abort_request_futures", {}).pop(
                                request_id, None
                            )
                        if handoff is not None:
                            await release_handoff(handoff, failed=not completed)

            return pd_stream()


class SGLANGChatModel(SGLANGModel):
    replica_autoscaling = "native"

    @classmethod
    def validate_launch(cls, model_family: "LLMFamilyV2") -> None:
        super().validate_launch(model_family)
        if model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            error = _minicpm5_moe_runtime_error()
            if error:
                raise ValueError(error)
        if (
            model_family.model_name == "Hy-MT3-30B-A3B"
            and not _virtual_env_allows_missing_sglang()
        ):
            installed = _get_sglang_version()
            if installed is None or installed < HY_MT3_MOE_MIN_SGLANG_VERSION:
                raise ValueError(
                    "Hy-MT3-30B-A3B requires SGLang >= "
                    f"{HY_MT3_MOE_MIN_SGLANG_VERSION} (found {installed or 'not installed'})"
                )

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        is_ling3 = llm_family.has_architecture("BailingMoeV3ForCausalLM")
        supported_formats = ["pytorch", "gptq", "awq", "fp8", "bnb"]
        # Offline ModelOpt checkpoints carry their own quantization config.
        if is_ling3 or llm_family.has_architecture("Qwen3_5MoeForCausalLM"):
            supported_formats.append("fp4")
        if llm_spec.model_format not in supported_formats:
            return (
                False,
                f"SGLang chat engine supports {'/'.join(supported_formats)} formats only",
            )
        if llm_spec.model_format == "pytorch":
            offline_ling_int4 = is_ling3 and quantization == "Int4"
            if quantization not in (None, "none") and not offline_ling_int4:
                return (
                    False,
                    "pytorch format with quantization is not supported by SGLang chat",
                )
        if not llm_family.matches_supported_architectures(SGLANG_SUPPORTED_CHAT_MODELS):
            return (
                False,
                f"Model architectures {llm_family.architectures} are not supported by SGLang chat",
            )
        if llm_family.has_architecture("GlmMoeDsaForCausalLM"):
            # Earlier GLM releases share the architecture string but use
            # different indexer layouts.
            if llm_family.model_name != "glm-5.3":
                return False, "SGLang DSA support is limited to GLM-5.3"
        if (
            llm_family.has_architecture("GlmMoeDsaForCausalLM", "DeepseekV4ForCausalLM")
            and not _virtual_env_allows_missing_sglang()
        ):
            installed = _get_sglang_version()
            if installed is None or installed < Version("0.5.23"):
                name = (
                    "GLM-5.3" if llm_family.model_name == "glm-5.3" else "DeepSeek-V4"
                )
                return False, f"{name} requires SGLang >= 0.5.23"
        if "chat" not in llm_family.model_ability:
            return False, "SGLang chat engine requires chat ability"
        if llm_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            error = _minicpm5_moe_runtime_error()
            if error:
                return False, error
        if not SGLANG_INSTALLED and not _virtual_env_allows_missing_sglang():
            return False, _SGLANG_IMPORT_ERROR or "SGLang could not be loaded"
        return True

    def _sanitize_chat_config(
        self,
        generate_config: Optional[Dict] = None,
    ) -> Dict:
        if not generate_config:
            generate_config = {}
        if self.model_family.stop:
            if (not generate_config.get("stop")) and self.model_family.stop:
                generate_config["stop"] = self.model_family.stop.copy()
        generate_config.pop("chat_template_kwargs", None)
        return generate_config

    @staticmethod
    def is_tool_call_chunk_start(chunk):
        return chunk["choices"][0]["text"].startswith(QWEN_TOOL_CALL_SYMBOLS[0])

    @staticmethod
    def is_tool_call_chunk_end(chunk):
        return chunk["choices"][0]["text"].endswith(QWEN_TOOL_CALL_SYMBOLS[1])

    async def _prepare_chat_inputs(
        self, messages: List[Dict], generate_config: Dict
    ) -> Tuple[
        Union[str, List[int]], Optional[List[str]], Optional[List[Dict]], Dict, Dict
    ]:
        # Handle empty chat_template by using empty string (sglang server will use model's default)
        chat_template: str = (
            self.model_family.chat_template if self.model_family.chat_template else ""
        )
        if not chat_template and self.model_family.has_architecture(
            "Spark2_5ForCausalLM"
        ):
            chat_template_path = os.path.join(self.model_path, "chat_template.jinja")
            try:
                with open(chat_template_path, encoding="utf-8") as template_file:
                    chat_template = template_file.read()
            except OSError as exc:
                raise ValueError(
                    "Spark-X2.5 SGLang requires chat_template.jinja from the "
                    "official model snapshot"
                ) from exc
        # Same as vLLM: templates expect string content, so null or missing
        # content on a tool-call turn would fail to render.
        messages = self.prefill_messages(messages)
        # fix: Object of type list_iterator is not JSON serializable
        tools = (
            list(generate_config.pop("tools", None) or []) if generate_config else None
        )
        chat_template_kwargs = (
            self._get_chat_template_kwargs_from_generate_config(
                generate_config, self.reasoning_parser
            )
            or {}
        )
        chat_context_var.set(chat_template_kwargs)
        full_context_kwargs = chat_template_kwargs.copy()
        if (
            tools
            and self.model_family.chat_tool_parser_group
            in CHAT_TEMPLATE_TOOL_PARSER_GROUPS
        ):
            full_context_kwargs["tools"] = tools
        if self.model_family.has_architecture(
            MINICPM5_MOE_ARCHITECTURE, "DeepseekV4ForCausalLM"
        ):
            full_context_kwargs["tokenizer"] = self._get_tokenizer()
        full_prompt = self.get_full_context(
            messages, chat_template, **full_context_kwargs
        )
        try:
            tokenizer = full_context_kwargs.get("tokenizer")
            if tokenizer is None and getattr(self, "_engine", None) is not None:
                tokenizer = self._prefill_tokenizer
                if tokenizer is None:
                    async with self._prefill_tokenizer_lock:
                        tokenizer = await self._cached_tokenizer()
            # SGLang encodes the text with the tokenizer's default special tokens.
            full_prompt = drop_repeated_bos(full_prompt, tokenizer)
        except Exception:
            # The SGLang server can encode the text without a tokenizer here.
            logger.debug("Repeated BOS check unavailable", exc_info=True)
        generate_config = self._sanitize_chat_config(generate_config)
        return full_prompt, None, tools, chat_template_kwargs, generate_config


class SGLANGVisionModel(SGLANGModel):
    replica_autoscaling = "native"
    _deepseek_recipe: Any = None

    @classmethod
    def validate_launch(cls, llm_family: LLMFamilyV2) -> None:
        error = muse_python_error(llm_family)
        if error:
            raise ValueError(error)
        super().validate_launch(llm_family)
        if (
            llm_family.has_architecture("HYV4VLForConditionalGeneration")
            and not _virtual_env_allows_missing_sglang()
        ):
            error = _hy4_runtime_error()
            if error:
                raise ValueError(error)
        if (
            llm_family.has_architecture("GlmLoopForConditionalGeneration")
            and not _virtual_env_allows_missing_sglang()
        ):
            error = _glm54_runtime_error()
            if error:
                raise ValueError(error)
        if llm_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            if not cls._is_linux() or not cls._has_cuda_device():
                raise ValueError("Qwen4's SGLang backend requires Linux with CUDA")
            error = _qwen4_runtime_error()
            if error:
                raise ValueError(error)
            if not XINFERENCE_TRUST_REMOTE_CODE:
                raise ValueError(
                    "Qwen4's native tokenizer requires XINFERENCE_TRUST_REMOTE_CODE=1"
                )

    def load(self):
        if self.model_family.has_architecture("HYV4VLForConditionalGeneration"):
            error = _hy4_runtime_error()
            if error:
                raise ValueError(error)
        if self.model_family.has_architecture("GlmLoopForConditionalGeneration"):
            error = _glm54_runtime_error()
            if error:
                raise ValueError(error)
        # Reused virtual environments may satisfy the shared SGLang requirement only.
        if self.model_family.has_architecture("MuseSparkForConditionalGeneration"):
            installed = _get_sglang_version()
            if installed is None or installed < Version("0.5.23"):
                raise ValueError("Muse-Spark-Open requires SGLang >= 0.5.23")
        error = _kimi_k31_runtime_error(self.model_family)
        if error:
            raise ValueError(error)
        return super().load()

    async def _prepare_deepseek_v41_inputs(
        self, messages: List[Dict], generate_config: Dict
    ) -> Tuple[List[int], Optional[List[str]], Optional[List[Dict]], Dict, Dict]:
        """Render through deepseek-recipe, as SGLang's own OpenAI server does.

        The checkpoint ships no Jinja template. The renderer returns prompt IDs
        with one image token per image and the images in placeholder order;
        SGLang's processor expands each image token for the vision tower.
        """
        from sglang.srt.parser.deepseek_recipe_renderer import (
            DeepSeekRecipe,
            parse_effort_budget,
        )

        generate_config = dict(generate_config or {})
        tools = list(generate_config.pop("tools", None) or []) or None
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                generate_config, self.reasoning_parser
            )
            or {}
        )
        effort = context.get("reasoning_effort")
        thinking = bool(context.get("enable_thinking", context.get("thinking")))
        if effort == "none":
            # As in vLLM's V4.1 renderer: no effort overrides both flags.
            thinking = False
        context["enable_thinking"] = context["thinking"] = thinking
        chat_context_var.set(context)
        if self._deepseek_recipe is None:
            self._deepseek_recipe = DeepSeekRecipe.from_hf_tokenizer(
                "dsv41", self._get_tokenizer()
            )
        body: Dict[str, Any] = {"thinking": thinking}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        budget = (
            parse_effort_budget(effort)
            if thinking and isinstance(effort, int) and not isinstance(effort, bool)
            else None
        )
        image_urls: List[str] = []
        with media_workspace("xinference-sglang-") as temp_dir:
            messages = copy.deepcopy(messages)
            # Fetch remote media here; SGLang receives data URLs only.
            await asyncio.to_thread(materialize_messages_media, messages, temp_dir)
            for message in messages:
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if not isinstance(part, dict) or part.get("type") == "text":
                        continue
                    if part.get("type") != "image_url":
                        raise ValueError("DeepSeek-V4.1 accepts text and image input")
                    image = part["image_url"]
                    url = image["url"] if isinstance(image, dict) else image
                    if not url.startswith("data:"):
                        url = await asyncio.to_thread(_image_data_url, url)
                    part["image_url"] = {"url": url}
            body["messages"] = messages
            prompt_ids = await asyncio.to_thread(
                self._deepseek_recipe.encode,
                body,
                effort_budget=budget,
                image_urls=image_urls,
            )
        generate_config = self._sanitize_chat_config(generate_config)
        generate_config.pop("chat_template_kwargs", None)
        return prompt_ids, image_urls or None, tools, context, generate_config

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        error = muse_python_error(llm_family)
        if error:
            return False, error
        if not cls._has_cuda_device():
            return False, "SGLang vision engine requires CUDA GPUs"
        if not cls._is_linux():
            return False, "SGLang vision engine is only supported on Linux"
        if (
            llm_family.has_architecture("HYV4VLForConditionalGeneration")
            and not _virtual_env_allows_missing_sglang()
        ):
            error = _hy4_runtime_error()
            if error:
                return False, error
        if llm_family.has_architecture("GlmLoopForConditionalGeneration"):
            if not _virtual_env_allows_missing_sglang():
                error = _glm54_runtime_error()
                if error:
                    return False, error
        if llm_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            error = _qwen4_runtime_error()
            if error:
                return False, error
        is_minicpmv47 = llm_family.has_architecture(
            "MiniCPMV4_7ForConditionalGeneration"
        )
        compatibility_error = _minicpmv47_compatibility_error(llm_family, llm_spec)
        if compatibility_error:
            return False, compatibility_error
        if is_minicpmv47 and not _virtual_env_allows_missing_sglang():
            installed = _get_sglang_version()
            if installed is None or installed < MINICPMV47_MIN_SGLANG_VERSION:
                return (
                    False,
                    f"MiniCPM-V-4.7 requires SGLang >= {MINICPMV47_MIN_SGLANG_VERSION}; found {installed or 'not installed'}",
                )
        if not _virtual_env_allows_missing_sglang():
            error = _kimi_k31_runtime_error(llm_family)
            if error:
                return False, error
        if (
            llm_family.has_architecture("DeepseekV41ForCausalLM")
            and not _virtual_env_allows_missing_sglang()
        ):
            installed = _get_sglang_version()
            if installed is None or installed < DEEPSEEK_V41_MIN_SGLANG_VERSION:
                return (
                    False,
                    "DeepSeek-V4.1 requires SGLang >= "
                    f"{DEEPSEEK_V41_MIN_SGLANG_VERSION}; found {installed or 'not installed'}",
                )
        if (
            llm_family.has_architecture("Qwen4ExpForConditionalGeneration")
            and not _virtual_env_allows_missing_sglang()
        ):
            installed = _get_sglang_version()
            if installed is None or installed < Version("0.5.22"):
                return (
                    False,
                    f"Qwen3.8-Flash-Next requires SGLang >= 0.5.22; found {installed or 'not installed'}",
                )
        if (
            llm_family.has_architecture("MuseSparkForConditionalGeneration")
            and not _virtual_env_allows_missing_sglang()
        ):
            installed = _get_sglang_version()
            if installed is None or installed < Version("0.5.23"):
                return False, "Muse-Spark-Open requires SGLang >= 0.5.23"
        supported_formats = ["pytorch", "gptq", "awq", "fp8", "bnb"]
        if llm_family.has_architecture(
            "MuseSparkForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen4ExpForConditionalGeneration",
        ):
            supported_formats.append("fp4")
        if llm_spec.model_format not in supported_formats:
            return (
                False,
                f"SGLang vision engine supports {'/'.join(supported_formats)} formats only",
            )
        if llm_spec.model_format == "pytorch":
            if quantization not in (None, "none") and not (
                is_minicpmv47 and llm_spec.quantization_method
            ):
                return (
                    False,
                    "pytorch format with quantization is not supported by SGLang vision",
                )
        if not llm_family.matches_supported_architectures(
            SGLANG_SUPPORTED_VISION_MODEL_LIST
        ):
            return (
                False,
                f"Model architectures {llm_family.architectures} are not supported by SGLang vision",
            )
        if "vision" not in llm_family.model_ability:
            return False, "SGLang vision engine requires vision ability"
        # Align with SGLANGChatModel: virtualenv installs SGLang on demand, so a
        # missing local install must not hide the engine. GPU/OS checks above
        # stay unconditional because virtualenv cannot add a GPU or change the OS.
        if not SGLANG_INSTALLED and not _virtual_env_allows_missing_sglang():
            return False, _SGLANG_IMPORT_ERROR or "SGLang could not be loaded"
        return True

    def _sanitize_chat_config(
        self,
        generate_config: Optional[Dict] = None,
    ) -> Dict:
        if not generate_config:
            generate_config = {}
        if self.model_family.stop:
            if (not generate_config.get("stop")) and self.model_family.stop:
                generate_config["stop"] = self.model_family.stop.copy()
        return generate_config

    async def _prepare_chat_inputs(
        self, messages: List[Dict], generate_config: Dict
    ) -> Tuple[
        Union[str, List[int]], Optional[List[str]], Optional[List[Dict]], Dict, Dict
    ]:
        import base64
        import copy
        from io import BytesIO

        has_architecture = getattr(self.model_family, "has_architecture", None)
        if (
            has_architecture is not None
            and has_architecture("DeepseekV41ForCausalLM") is True
        ):
            return await self._prepare_deepseek_v41_inputs(messages, generate_config)

        from PIL import Image
        from qwen_vl_utils import process_vision_info

        # qwen_vl_utils fetches urls itself and follows redirects, so the bytes are
        # pulled here and the messages rewritten to local copies; the reader then
        # has nothing left to resolve.  Work on a copy so the request never keeps
        # paths that vanish with the directory.
        with media_workspace("xinference-sglang-") as temp_dir:
            messages = copy.deepcopy(messages)
            # to_thread: blocking I/O on the model actor's event loop.
            await asyncio.to_thread(materialize_messages_media, messages, temp_dir)
            messages = self._transform_messages(messages)
            images, video_inputs = await asyncio.to_thread(
                lambda: process_vision_info(upright_images(messages))
            )
        if video_inputs:
            raise ValueError("Not support video input now.")

        if generate_config:
            omit_hy4_json_tools(
                generate_config,
                self.model_family,
                native_json=generate_config.get("json_schema") is not None,
            )
        tools = (
            list(generate_config.pop("tools", None) or []) if generate_config else None
        )
        if self.model_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            chat_template_kwargs = qwen4_chat_context(
                self._get_chat_template_kwargs_from_generate_config(generate_config)
                or {},
                cast(ReasoningParser, self.reasoning_parser).enable_thinking,
            )
            prompt = await asyncio.to_thread(
                qwen4_prompt_ids,
                self._get_tokenizer(),
                messages,
                tools,
                chat_template_kwargs,
            )
        else:
            chat_template = self.model_family.chat_template
            tokenizer = None
            if not chat_template:
                tokenizer = self._get_tokenizer(None)
                if tokenizer is not None:
                    chat_template = getattr(tokenizer, "chat_template", None)
            if not chat_template:
                # Kimi renders XTML through its tokenizer without a Jinja template.
                if (
                    self.model_family.chat_tool_parser_group != "kimi-k3"
                    or not callable(getattr(tokenizer, "apply_chat_template", None))
                ):
                    raise ValueError(
                        f"chat_template is required for model {self.model_uid}, but none was provided."
                    )
                chat_template = None
            chat_template_kwargs = (
                self._get_chat_template_kwargs_from_generate_config(
                    generate_config, self.reasoning_parser
                )
                or {}
            )
            full_context_kwargs = chat_template_kwargs.copy()
            if tools:
                full_context_kwargs["tools"] = tools
            prompt = self.get_full_context(
                messages, chat_template, tokenizer=tokenizer, **full_context_kwargs
            )
        chat_context_var.set(chat_template_kwargs)

        base64_images: Optional[List[str]] = None
        if images:
            base64_images = []
            for image in images:
                if isinstance(image, Image.Image):
                    buffered = BytesIO()
                    image.save(buffered, format="JPEG", quality=100)
                    base64_images.append(
                        "data:image/jpeg;base64,"
                        + base64.b64encode(buffered.getvalue()).decode()
                    )
                elif isinstance(image, str):
                    base64_images.append(image)
                else:
                    raise ValueError(
                        f"Unsupported image type: {type(image)}, only support PIL.Image and base64 string"
                    )

        generate_config = self._sanitize_chat_config(generate_config)
        generate_config.pop("chat_template_kwargs", None)
        return prompt, base64_images, tools, chat_template_kwargs, generate_config
