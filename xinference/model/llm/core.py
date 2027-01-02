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

import abc
import copy
import inspect
import json
import logging
import os
import platform
import warnings
from abc import abstractmethod
from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union

from ...core.replica_capabilities import InferenceFeature
from ...core.utils import parse_replica_model_uid
from ...types import PeftModelConfig
from .reasoning_controls import (
    TEMPLATE_THINKING_BUDGET_FAMILIES,
    active_guided_constraints,
    normalize_reasoning_controls,
)
from .reasoning_parser import (
    KimiK3ReasoningParser,
    MuseReasoningParser,
    ReasoningParser,
    SeedOssReasoningParser,
)
from .tool_parsers import TOOL_PARSERS
from .tool_parsers.muse_tool_parser import is_muse_family

if TYPE_CHECKING:
    from .llm_family import LLMFamilyV2, LLMSpecV1

logger = logging.getLogger(__name__)


LLM_VERSION_INFOS: Dict[str, List[Dict]] = defaultdict(list)


def get_llm_version_infos():
    import copy

    return copy.deepcopy(LLM_VERSION_INFOS)


def _template_zero_budget(model: Any) -> bool:
    family = getattr(model, "model_family", None)
    name = getattr(family, "model_family", None) or getattr(family, "model_name", None)
    return name in TEMPLATE_THINKING_BUDGET_FAMILIES


class LLM(abc.ABC):
    _auto_yarn_env: Optional[str] = None
    supports_cache_salt = False
    supports_full_duplex = False
    allow_batch = False
    supports_tool_controls = False
    # Forced selection needs extra decoding support beyond ordinary tool calls.
    supports_forced_tool_choice = False
    supports_shared_prefix_budget = True
    sampling_features: frozenset[InferenceFeature] = frozenset()
    supports_parallel_tool_controls = True
    supports_native_request_priority = False
    supports_request_priority_fallback = True
    # Opt in only when coroutine cancellation waits for native request cleanup.
    _cancel_async_request_on_abort = False
    # whether the engine can run speculative decoding with a paired drafter
    support_draft_model = False
    # whether the engine can load a GGUF quantization uploaded as split files
    support_split_gguf = True

    def supports_chat_priority(self) -> bool:
        """Whether this loaded engine can honor a nonzero chat priority."""
        return (
            not self.supports_native_request_priority
            and self.supports_request_priority_fallback
        )

    def get_request_priority_capacity(
        self, generate_config: Optional[Dict] = None
    ) -> int:
        """Total admission capacity, or a request's execution-path limit."""
        return 1

    def __init__(
        self,
        replica_model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        *args,
        **kwargs,
    ):
        self.model_uid, self.rep_id = parse_replica_model_uid(replica_model_uid)
        self.raw_model_uid = replica_model_uid
        self.model_family = model_family
        self.model_spec = model_family.model_specs[0]
        self.quantization = model_family.model_specs[0].quantization
        self.model_path = model_path
        self.reasoning_parser: Optional[ReasoningParser] = None
        self.tool_parser = None
        if args:
            raise ValueError(f"Unrecognized positional arguments: {args}")
        if kwargs:
            raise ValueError(f"Unrecognized keyword arguments: {kwargs}")

    def get_runtime_context_length(self) -> Optional[int]:
        """Return the loaded adapter's input-plus-output limit, if known."""
        from .context_length import normalize_runtime_positive_int

        length = normalize_runtime_positive_int(getattr(self, "_context_length", None))
        if length is not None:
            return length
        # Some multimodal Transformers loaders bypass the text loader which
        # populates _context_length. Inspect their loaded config, without the
        # config utility's historical 2048-token default.
        config = getattr(getattr(self, "_model", None), "config", None)
        if config is None:
            return None
        explicit = normalize_runtime_positive_int(
            getattr(self, "_pytorch_model_config", {}).get("context_length")
        )
        if explicit is not None:
            return explicit
        from .utils import _context_length_candidates

        candidates = _context_length_candidates(config, ("text_config",))
        return max(candidates) if candidates else None

    def count_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ) -> int:
        """Count the rendered chat prompt with the loaded model's tokenizer."""
        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is None or not hasattr(self, "get_full_context"):
            raise NotImplementedError("This engine does not expose chat token counting")
        if any(
            isinstance(m.get("content"), list)
            and any(p.get("type") != "text" for p in m["content"])
            for m in messages
        ):
            raise NotImplementedError(
                "This engine does not expose multimodal token counting"
            )
        config = copy.deepcopy(generate_config or {})
        context = self._get_chat_template_kwargs_from_generate_config(config, self.reasoning_parser) or {}  # type: ignore[attr-defined]
        if config.get("tools"):
            context["tools"] = config["tools"]
        template = self.model_family.chat_template or getattr(
            tokenizer, "chat_template", None
        )
        prompt = self.get_full_context(copy.deepcopy(messages), template, tokenizer=tokenizer, **context)  # type: ignore[attr-defined]
        prepare_prompt = getattr(self, "_prepare_reasoning_prompt", None)
        if prepare_prompt is not None:
            prompt = prepare_prompt(prompt, config)
        from .utils import drop_repeated_bos

        return len(tokenizer.encode(drop_repeated_bos(prompt, tokenizer)))

    def _reasoning_effort_capability(self):
        resolver = getattr(self.model_family, "get_reasoning_effort", None)
        return (
            resolver()
            if resolver
            else getattr(self.model_family, "reasoning_effort", None)
        )

    @classmethod
    def declared_inference_capabilities(
        cls,
        *,
        tools: bool,
        forced: bool,
        cache_salt: bool,
        zero_priority: bool,
        priority: bool,
        thinking_budget: bool,
    ) -> set[InferenceFeature]:
        """Combine adapter declarations and loaded-model checks at lifecycle boundaries."""
        features = set(cls.sampling_features)
        if tools:
            features.add("tools")
            if forced:
                features.add("forced_tool_choice")
        if cache_salt:
            features.add("cache_salt")
        if zero_priority or priority:
            features.add("zero_priority")
        if priority:
            features.add("priority")
        if thinking_budget:
            features.add("thinking_budget")
        return features

    def get_inference_capabilities(self) -> set[InferenceFeature]:
        return self.declared_inference_capabilities(
            tools=self.supports_tool_controls and self.model_family.supports_chat_tools,
            forced=self.supports_forced_tool_choice,
            cache_salt=self.supports_cache_salt,
            zero_priority=self.supports_native_request_priority
            or self.supports_request_priority_fallback,
            priority=self.supports_chat_priority(),
            thinking_budget=self.get_reasoning_capabilities()[
                "supports_thinking_budget"
            ],
        )

    def get_reasoning_capabilities(self) -> Dict[str, bool]:
        # Reuse request validation without generating tokens or retaining config.
        try:
            self.prepare_reasoning_request({"thinking_budget": 1, "max_tokens": 2})
        except (NotImplementedError, ValueError):
            return {"supports_thinking_budget": False}
        return {"supports_thinking_budget": True}

    def prepare_reasoning_request(self, config: Dict) -> Dict:
        """Preflight explicit OpenAI thinking budgets before opening a stream."""
        config = normalize_reasoning_controls(
            config,
            self._reasoning_effort_capability(),
            template_zero_budget=_template_zero_budget(self),
        )
        context = config.get("chat_template_kwargs") or {}
        # A template-level 0 is for the chat template, not the engine.
        if not context.get("thinking_budget"):
            return config
        parser = self.reasoning_parser
        apply_budget = getattr(self, "_apply_thinking_budget", None)
        if apply_budget is None or parser is None or not parser.reasoning_end_tag:
            raise NotImplementedError(
                "Thinking budgets require a supported engine and reasoning markers"
            )
        from .tool_controls import is_forced_tool_choice

        if is_forced_tool_choice(config):
            raise ValueError("Forced tool choice is incompatible with manual thinking")
        if (config.get("response_format") or {}).get("type") in {
            "json_object",
            "json_schema",
        } or active_guided_constraints(config):
            raise NotImplementedError(
                "OpenAI thinking budgets cannot be combined with structured output"
            )
        apply_budget(config)
        return config

    def prepare_anthropic_request(
        self, messages: List[Dict], config: Dict
    ) -> Dict[str, Any]:
        """Validate backend capabilities before starting an Anthropic response."""
        config = normalize_reasoning_controls(
            config,
            self._reasoning_effort_capability(),
            template_zero_budget=_template_zero_budget(self),
        )
        from ...api.protocols.anthropic_capabilities import plan_anthropic_compatibility

        requested_features = frozenset(config.pop("_anthropic_requested_features", []))
        content_metrics = config.pop("_anthropic_content_metrics", {})
        capabilities = self.get_anthropic_capabilities()
        engine = capabilities.engine
        plan = plan_anthropic_compatibility(
            requested_features, content_metrics, capabilities
        )
        for decision in plan.decisions:
            logger.info(
                "Anthropic compatibility decision: model=%s engine=%s "
                "feature=%s action=%s reason=%s revision=%s",
                self.model_uid,
                engine,
                decision.feature,
                decision.action,
                decision.reason,
                capabilities.revision,
            )
        if not plan.allowed:
            rejected = next(
                decision for decision in plan.decisions if decision.action == "rejected"
            )
            if rejected.feature == "vision.max_images_per_prompt":
                raise ValueError(
                    f"Model {self.model_uid} supports at most "
                    f"{plan.effective_max_images} images per prompt, but "
                    f"{content_metrics.get('total_images', 0)} were provided "
                    f"({content_metrics.get('direct_images', 0)} direct images, "
                    f"{content_metrics.get('tool_result_images', 0)} tool-result "
                    f"images, {content_metrics.get('document_pages', 0)} PDF pages)"
                )
            if rejected.feature == "vision":
                raise ValueError("Image input requires a model with vision support")
            raise NotImplementedError(
                f"Anthropic feature {rejected.feature} is not supported by "
                f"the {engine} engine"
            )
        context = config.get("chat_template_kwargs") or {}
        if isinstance(context, str):
            context = json.loads(context)
        config["chat_template_kwargs"] = {**context, "_anthropic_request": True}
        if engine in {"vllm", "sglang"}:
            config["_anthropic_request"] = True
        if config.get("response_format") and engine not in {
            "vllm",
            "sglang",
            "llama_cpp",
            "mlx",
        }:
            raise NotImplementedError(
                f"Structured JSON output is not supported by the {engine} engine"
            )
        if config.get("parallel_tool_calls") is False and not (
            self.supports_tool_controls and self.supports_parallel_tool_controls
        ):
            raise NotImplementedError(
                f"disable_parallel_tool_use is not supported by the {engine} engine"
            )
        if not self.supports_tool_controls:
            config.pop("parallel_tool_calls", None)
        choice = config.pop("tool_choice", None)
        if choice == "none":
            config.pop("tools", None)
        elif (
            choice is not None and choice != "auto" and not self.supports_tool_controls
        ):
            raise NotImplementedError(
                f"Forced tool_choice is not supported by the {engine} engine"
            )
        elif choice is not None and self.supports_tool_controls:
            config["tool_choice"] = choice
        cache_control = config.get("_anthropic_cache_control")
        has_images = any(
            isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
            for m in messages
        )
        cache_control_applied = (
            cache_control is not None
            and (
                hasattr(self, "_prepare_explicit_prompt_cache")
                or hasattr(self, "_prepare_reusable_prompt_cache")
            )
            and not has_images
            and getattr(self, "_xavier", None) is None
            and getattr(self, "_cache_has_prompt_cache_api", True)
            and getattr(self, "_model_config", {}).get("prompt_cache_size", 2) > 0
        )
        if cache_control is not None and not cache_control_applied:
            # Markers are cache hints: keep other engines' automatic caching
            # usable, and expose the difference through the response header.
            config.pop("_anthropic_cache_control", None)
        if has_images and "vision" not in self.model_family.model_ability:
            raise ValueError("Image input requires a model with vision support")
        prepared = copy.deepcopy(messages)
        try:
            input_tokens = self.count_tokens(prepared, config)
        except NotImplementedError:
            input_tokens = 0
        return {
            "messages": prepared,
            "generate_config": config,
            "input_tokens": input_tokens,
            "cache_control_applied": cache_control_applied,
        }

    def get_anthropic_capabilities(self):
        """Describe Anthropic features for this loaded model instance."""
        from ...api.protocols.anthropic_capabilities import (
            AnthropicBackendCapabilities,
            SupportLevel,
        )

        abilities = set(getattr(self.model_family, "model_ability", []) or [])
        engine = type(self).__module__.split(".")[-2]
        explicit_limit = getattr(self, "_explicit_limit_mm_per_prompt", None)
        raw_limit = (
            explicit_limit
            if explicit_limit is not None
            else getattr(self, "_model_config", {}).get("limit_mm_per_prompt")
        )
        max_images = raw_limit.get("image") if isinstance(raw_limit, dict) else None
        reasoning = (
            "reasoning" in abilities
            or getattr(self, "reasoning_parser", None) is not None
        )
        tools = "tools" in abilities or getattr(self, "tool_parser", None) is not None
        return AnthropicBackendCapabilities(
            engine=engine,
            vision=(
                SupportLevel.NATIVE
                if "vision" in abilities or "omni" in abilities
                else SupportLevel.UNSUPPORTED
            ),
            tools=SupportLevel.NATIVE if tools else SupportLevel.UNSUPPORTED,
            parallel_tools=(
                SupportLevel.NATIVE
                if tools
                and self.supports_tool_controls
                and self.supports_parallel_tool_controls
                else SupportLevel.UNSUPPORTED
            ),
            reasoning=(SupportLevel.NATIVE if reasoning else SupportLevel.UNSUPPORTED),
            reasoning_effort=(
                SupportLevel.NATIVE
                if self._reasoning_effort_capability()
                else SupportLevel.UNSUPPORTED
            ),
            adaptive_thinking=(
                SupportLevel.TRANSLATED if reasoning else SupportLevel.UNSUPPORTED
            ),
            structured_output=(
                SupportLevel.NATIVE
                if engine in {"vllm", "sglang", "llama_cpp", "mlx"}
                else SupportLevel.UNSUPPORTED
            ),
            prompt_cache=(
                SupportLevel.NATIVE
                if hasattr(self, "_prepare_explicit_prompt_cache")
                or hasattr(self, "_prepare_reusable_prompt_cache")
                else SupportLevel.DEGRADED
            ),
            max_images_per_prompt=max_images,
        )

    @classmethod
    @abstractmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        raise NotImplementedError

    @staticmethod
    def _is_darwin_and_apple_silicon():
        return platform.system() == "Darwin" and platform.processor() == "arm"

    @staticmethod
    def _is_linux():
        return platform.system() == "Linux"

    @staticmethod
    @lru_cache
    def _has_cuda_device():
        """
        Use pynvml to impl this interface.
        DO NOT USE torch to impl this, which will lead to some unexpected errors.
        """
        from pynvml import nvmlDeviceGetCount, nvmlInit, nvmlShutdown

        device_count = 0
        try:
            nvmlInit()
            device_count = nvmlDeviceGetCount()
        except Exception:
            pass
        finally:
            try:
                nvmlShutdown()
            except Exception:
                pass

        return device_count > 0

    @staticmethod
    @lru_cache
    def _has_mlu_device():
        """
        Use cnmon command to detect MLU devices.
        DO NOT USE torch to impl this, which will lead to some unexpected errors.
        """
        try:
            import subprocess

            result = subprocess.run(
                ["cnmon", "info"], capture_output=True, text=True, timeout=5
            )
            return "Card 0" in result.stdout
        except Exception:
            return False

    @staticmethod
    @lru_cache
    def _has_vacc_device():
        """
        Use glob command to detect VACC devices.
        DO NOT USE torch to impl this, which will lead to some unexpected errors.
        """
        try:
            import glob

            return len(glob.glob("/dev/vacc*")) > 0
        except Exception:
            return False

    @staticmethod
    @lru_cache
    def _has_musa_device():
        """
        Use pymtml to impl this interface.
        DO NOT USE torch to impl this, which will lead to some unexpected errors.
        """
        try:
            from pymtml import nvmlDeviceGetCount, nvmlInit, nvmlShutdown
        except Exception:
            return False

        device_count = 0
        try:
            nvmlInit()
            device_count = nvmlDeviceGetCount()
        except Exception:
            pass
        finally:
            try:
                nvmlShutdown()
            except Exception:
                pass

        return device_count > 0

    @staticmethod
    @lru_cache
    def _get_cuda_count():
        from ...device_utils import get_available_device_env_name
        from ...utils import cuda_count

        env_name = get_available_device_env_name()
        if env_name is None:
            return cuda_count()

        cuda_visible_devices = os.getenv(env_name, None)
        if cuda_visible_devices is None:
            return cuda_count()

        if cuda_visible_devices == "-1":
            return 0
        else:
            return len(cuda_visible_devices.split(","))

    @abstractmethod
    def load(self):
        raise NotImplementedError

    @classmethod
    def match(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> bool:
        if ("full_duplex" in llm_family.model_ability) != cls.supports_full_duplex:
            return False
        lib_result = cls.check_lib()
        if lib_result != True:
            return False
        match_result = cls.match_json(llm_family, llm_spec, quantization)
        return match_result == True

    @classmethod
    @abstractmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        raise NotImplementedError

    def prepare_parse_reasoning_content(
        self, reasoning_content: bool, enable_thinking: bool = True
    ):
        if "hybrid" not in self.model_family.model_ability and not enable_thinking:
            enable_thinking = True
            warnings.warn(
                "enable_thinking cannot be disabled for non hybrid model, will be ignored"
            )
        abilities = self.model_family.model_ability or []
        if is_muse_family(self.model_family):
            self.reasoning_parser = MuseReasoningParser(reasoning_content)
            return
        if self.model_family.model_name in ("Kimi-K3", "Kimi-K3.1-Pro"):
            self.reasoning_parser = KimiK3ReasoningParser(reasoning_content)
            return
        # Seed-OSS writes its own start tag, and thinking_budget=0 closes reasoning
        # in the prompt, so a missing tag means there is no reasoning.
        seed_oss = self.model_family.reasoning_start_tag == "<seed:think>"
        auto_insert_start_tag = (
            "hybrid" not in abilities
            or getattr(self.model_family, "tool_parser", None) == "hy4"
        ) and not seed_oss
        # Initialize reasoning parser if model has reasoning ability
        parser_class = SeedOssReasoningParser if seed_oss else ReasoningParser
        self.reasoning_parser = parser_class(
            reasoning_content,
            self.model_family.reasoning_start_tag,  # type: ignore
            self.model_family.reasoning_end_tag,  # type: ignore
            enable_thinking=enable_thinking,
            auto_insert_start_tag=auto_insert_start_tag,
            allow_disable_thinking=(
                getattr(self.model_family, "model_family", None)
                or self.model_family.model_name
            )
            not in ("glm-5.3", "glm-5.4", "MiniMax-M2.7"),
        )

    def prepare_parse_tool_calls(self):
        if self.model_family.tool_parser is None:
            return
        if self.model_family.tool_parser not in TOOL_PARSERS:
            return
        tool_parser = TOOL_PARSERS[self.model_family.tool_parser]
        self.tool_parser = tool_parser()


# Context variable for passing per-request chat context (e.g., chat_template_kwargs).
# This variable should be set at the beginning of each chat or stream_chat call.
# It allows downstream components (e.g., reasoning_parser) to access request-specific
# settings like 'enable_thinking', without requiring those values to be passed explicitly
# through every function layer.
#
# The context is automatically isolated per thread or coroutine, so concurrent requests
# will not interfere with each other.
chat_context_var: ContextVar[dict] = ContextVar("chat_context_var", default={})


def generate_llm_version_info(llm_family: "LLMFamilyV2") -> Dict[str, List[Dict]]:
    res = defaultdict(list)
    # Projector variants share a directory across hubs, but the filenames
    # inside it can differ. Keep one row per projector and check each layout.
    projector_rows: Dict[Tuple, Dict[Optional[str], Dict]] = {
        (spec.model_format, spec.model_size_in_billions, spec.quantization): {}
        for spec in llm_family.model_specs
        if getattr(spec, "multimodal_projectors", None)
    }
    seen = set()
    for spec in sorted(
        llm_family.model_specs, key=lambda spec: spec.model_hub != "huggingface"
    ):
        variant = (spec.model_format, spec.model_size_in_billions, spec.quantization)
        rows = projector_rows.get(variant)
        if rows is None and spec.model_hub != "huggingface" and variant in seen:
            continue
        seen.add(variant)
        _llm_family = llm_family.copy()
        _llm_family.model_specs = [spec]
        if rows is None:
            res[_llm_family.model_name].append(_llm_family.to_version_info())
            continue
        projectors = getattr(spec, "multimodal_projectors", None) or ()
        for projector in (*projectors, None):
            row = rows.get(projector)
            if row is None:
                row = rows[projector] = {}
                res[_llm_family.model_name].append(row)
            if not row.get("cache_status"):
                _llm_family.multimodal_projector = projector
                row.update(_llm_family.to_version_info())
    return res


def parse_bool_launch_arg(value: object) -> bool:
    """The Web UI submits additional parameters as plain strings, so ``"false"``
    must not be read as a truthy value."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


GEMMA_4_NUM_SPECULATIVE_TOKENS_BY_SIZE = {
    "2": 2,
    "4": 4,
    "12": 4,
    "26": 4,
    "31": 4,
}


def get_model_speculative_tokens_default(
    model_name: object, model_size: object, fallback: int
) -> int:
    """Return the model recipe's speculation depth when one is registered."""
    if model_name == "gemma-4":
        return GEMMA_4_NUM_SPECULATIVE_TOKENS_BY_SIZE.get(str(model_size), fallback)
    return fallback


def parse_num_speculative_tokens(value: object) -> Optional[int]:
    """Validate the engine-neutral speculation depth.

    ``None`` means the launch left it unset, so each engine applies its own
    default. Anything else has to be a positive integer: the Web UI submits
    additional parameters as strings, and a zero or negative depth is a
    contradiction with speculative decoding being enabled — substituting a
    default for it would silently ignore what the caller asked for.
    """
    if value is None or value == "":
        return None
    if isinstance(value, float) and not value.is_integer():
        # truncating 1.5 to 1 would be the same silent substitution
        raise ValueError(
            f"num_speculative_tokens must be a positive integer, got {value!r}"
        )
    try:
        parsed = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        raise ValueError(
            f"num_speculative_tokens must be a positive integer, got {value!r}"
        )
    if parsed <= 0:
        raise ValueError(
            f"num_speculative_tokens must be a positive integer, got {parsed}"
        )
    return parsed


def create_llm_model_instance(
    model_uid: str,
    model_name: str,
    model_engine: Optional[str],
    model_format: Optional[str] = None,
    model_size_in_billions: Optional[Union[int, str]] = None,
    quantization: Optional[str] = None,
    peft_model_config: Optional[PeftModelConfig] = None,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ] = None,
    model_path: Optional[str] = None,
    *,
    _xinference_llm_selection: Optional[AbstractContextManager[None]] = None,
    **kwargs,
) -> LLM:
    from .cache_manager import LLMCacheManager
    from .context_length import (
        CONTEXT_LENGTH_KEYS,
        configure_auto_yarn,
        map_context_length,
    )
    from .llm_family import (
        HY_MT3_MODEL_NAMES,
        LlamaCppLLMSpecV2,
        check_engine_by_spec_parameters,
        check_engine_by_spec_parameters_with_virtual_env,
        match_llm,
    )

    # Catalog selection only reads metadata. Keep adapter hooks and cache
    # manager construction outside this phase, including for local paths.
    with _xinference_llm_selection or nullcontext():
        if model_engine is None:
            raise ValueError("model_engine is required for LLM model")
        if model_engine.lower() == "strata" and model_format is None:
            model_format = "strata"
        # Validate early, but retain the per-request value while deriving YaRN.
        # llama.cpp's native n_ctx is the total capacity across all parallel slots.
        map_context_length(model_engine, kwargs)
        llm_family = match_llm(
            model_name,
            model_format,
            model_size_in_billions,
            quantization,
            download_hub,
            model_path,
        )
        if not llm_family:
            raise ValueError(
                f"Model not found, name: {model_name}, format: {model_format}, "
                f"size: {model_size_in_billions}, quantization: {quantization}"
            )
        if (model_engine.lower() == "strata") != (
            llm_family.model_specs[0].model_format == "strata"
        ):
            raise ValueError("The Strata engine requires a Strata model registration")

    cache_only = kwargs.pop("_xinference_cache_only", False)
    enable_virtual_env = kwargs.pop("enable_virtual_env", None)
    if enable_virtual_env is None:
        from ...constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV
    llm_cls = None
    if not enable_virtual_env:
        try:
            llm_cls = check_engine_by_spec_parameters(
                model_engine,
                llm_family.model_name,
                llm_family.model_specs[0].model_format,
                llm_family.model_specs[0].model_size_in_billions,
                llm_family.model_specs[0].quantization,
            )
        except ValueError:
            if not cache_only:
                raise
    # Cache-only requests may use an installable adapter when none is registered.
    if llm_cls is None:
        llm_cls = check_engine_by_spec_parameters_with_virtual_env(
            model_engine,
            llm_family.model_name,
            llm_family.model_specs[0].model_format,
            llm_family.model_specs[0].model_size_in_billions,
            llm_family.model_specs[0].quantization,
            llm_family=llm_family,
        )
    logger.debug(f"Launching {model_uid} with {llm_cls.__name__}")

    if kwargs.get("n_worker", 1) != 1 and llm_cls.supports_full_duplex:
        raise ValueError("Native full-duplex sessions require one worker per replica")
    if (
        getattr(llm_cls, "requires_serving_bundle", False)
        and not model_path
        and not cache_only
    ):
        raise ValueError(
            f"{model_engine} requires an exported {model_name} serving bundle via model_path"
        )
    validate_launch = getattr(llm_cls, "validate_launch", None)
    validate_config = getattr(llm_cls, "validate_launch_config", None)
    if not cache_only and (callable(validate_launch) or callable(validate_config)):
        from ..utils import virtualenv_discovery_var

        token = virtualenv_discovery_var.set(bool(enable_virtual_env))
        try:
            if callable(validate_launch):
                validate_launch(llm_family)
            if callable(validate_config):
                validate_config(llm_family, kwargs)
        finally:
            virtualenv_discovery_var.reset(token)

    multimodal_projector = kwargs.get("multimodal_projector")
    spec = llm_family.model_specs[0]
    if spec.model_format == "strata":
        from .strata.core import prepare_strata_profile
        from .strata.terminal import ensure_terminal

        if cache_only:
            raise ValueError(
                "Strata model files are managed by the Strata installation"
            )
        if model_path or multimodal_projector or peft_model_config:
            raise ValueError(
                "Configure Strata model files and adapters in its run config"
            )
        venv = kwargs.pop("_xinference_strata_venv", None)
        executable = ensure_terminal(venv if enable_virtual_env else None)
        resolved_model_path = str(
            prepare_strata_profile(
                llm_family, kwargs.pop("_xinference_model_env", None), executable
            )
        )
        # The replica must serve with the same binary the worker used for setup.
        kwargs["_xinference_strata_executable"] = executable
    elif model_path:
        resolved_model_path = model_path
    else:
        if (
            isinstance(spec, LlamaCppLLMSpecV2)
            and spec.quantization in (spec.quantization_parts or {})
            and not llm_cls.support_split_gguf
        ):
            # Fail before downloading shards that the engine cannot load.
            raise ValueError(
                f"Engine {model_engine} does not support the split GGUF files of "
                f"model {model_name} {spec.quantization}. Please merge them first "
                "and provide `model_path` with the merged file."
            )
        cache_manager = LLMCacheManager(llm_family, multimodal_projector)
        resolved_model_path = cache_manager.cache()

    # Hy-MT3 recommends an 8K inference context, while its checkpoint
    # config advertises a 256K positional limit.
    if llm_family.model_name in HY_MT3_MODEL_NAMES:
        native_context_key = CONTEXT_LENGTH_KEYS.get(model_engine.lower())
        if (
            native_context_key is not None
            and kwargs.get("context_length") is None
            and kwargs.get(native_context_key) is None
        ):
            kwargs["context_length"] = llm_family.context_length

    kwargs, context_env = configure_auto_yarn(
        llm_family, model_engine, kwargs, resolved_model_path
    )
    kwargs = map_context_length(model_engine, kwargs)

    # Speculative decoding: download the drafter checkpoint paired with this
    # spec (e.g. Gemma 4 ``*-it-assistant`` for MTP) unless the user points at
    # a local one. ``enable_mtp`` is not forwarded to the engine config.
    enable_mtp = parse_bool_launch_arg(kwargs.pop("enable_mtp", False))
    draft_quantization = kwargs.pop("draft_quantization", None)
    if (
        enable_mtp or kwargs.get("draft_model_path")
    ) and not llm_cls.support_draft_model:
        raise ValueError(
            f"Speculative decoding is not supported by engine {model_engine} "
            f"for model {model_name}."
        )
    if enable_mtp and not kwargs.get("draft_model_path"):
        kwargs["draft_model_path"] = LLMCacheManager(
            llm_family, use_draft_model=True, draft_quantization=draft_quantization
        ).cache()
    if kwargs.get("draft_model_path"):
        logger.info(
            "Launching %s with speculative decoding, drafter: %s",
            model_uid,
            kwargs["draft_model_path"],
        )

    peft_model = peft_model_config.peft_model if peft_model_config else None
    if peft_model is not None:
        if "peft_model" in inspect.signature(llm_cls.__init__).parameters:
            model = llm_cls(
                model_uid,
                llm_family,
                resolved_model_path,
                kwargs,
                peft_model,
            )
        else:
            logger.warning(
                f"Model not supported with lora, name: {model_name}, format: {model_format}, engine: {model_engine}. "
                f"Load this without lora."
            )
            model = llm_cls(model_uid, llm_family, resolved_model_path, kwargs)
    else:
        model = llm_cls(model_uid, llm_family, resolved_model_path, kwargs)
    model._auto_yarn_env = context_env
    return model
