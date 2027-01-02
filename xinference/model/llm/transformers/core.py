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
import inspect
import json
import logging
import os
from copy import deepcopy
from functools import lru_cache
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
    cast,
)

import torch

from ....constants import XINFERENCE_MAX_TOKENS, XINFERENCE_TRUST_REMOTE_CODE
from ....core.exceptions import InvalidModelRequestError
from ....core.replica_load import EngineLoad, RuntimeLoad
from ....device_utils import (
    get_device_preferred_dtype,
    gpu_count,
    is_hf_accelerate_supported,
)
from ....types import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionChoice,
    CompletionChunk,
    CreateCompletionTorch,
    LoRA,
    PytorchGenerateConfig,
    PytorchModelConfig,
)
from ....utils import dependency_import_guard
from ...scheduler.request import InferenceRequest
from ...utils import check_dependency_available, select_device
from ..core import LLM, chat_context_var
from ..llm_family import LLMFamilyV2, LLMSpecV1
from ..qwen4 import QWEN4_MOE_ARCHITECTURE
from ..tool_controls import single_tool_completion, single_tool_stream
from ..utils import (
    CHAT_TEMPLATE_TOOL_PARSER_GROUPS,
    ChatModelMixin,
    drop_repeated_bos,
    strip_empty_stop_strings,
    with_prompt_reasoning,
)
from .utils import (
    _get_pad_param,
    convert_to_cache_cls,
    get_context_length,
    get_first_populated_kv_cache_layer,
    get_kv_cache_layer,
    get_kv_cache_seq_length,
    get_linear_attention_states,
    get_max_src_len,
    pad_prefill_tokens,
    set_kv_cache_layer,
)

logger = logging.getLogger(__name__)

# Parameters this engine does not implement, with values that ask for nothing.
_IGNORED_PARAMS = {
    "frequency_penalty": 0,
    "guided_choice": None,
    "guided_decoding_backend": None,
    "guided_grammar": None,
    "guided_json": None,
    "guided_json_object": None,
    "guided_regex": None,
    "guided_whitespace_pattern": None,
    "logprobs": None,
    "presence_penalty": 0,
    "response_format": {"type": "text"},
    "seed": None,
}

# !!!!! Do not add model_name to this list; register architectures via `register_non_default_model` instead!
NON_DEFAULT_MODEL_LIST: List[str] = []


# Define the decorator to support multiple names registration
def register_non_default_model(*architectures: str):
    """
    Decorator for registering non-default model architectures.

    Args:
        *architectures (str): One or more architecture names to be treated as non-default.

    Returns:
        A decorator function that adds the provided model names to the NON_DEFAULT_MODEL_LIST.
    """

    def decorator(cls):
        """
        Inner decorator function that modifies the class by registering model names.

        Args:
            cls: The class to be decorated.

        Returns:
            The original class after registering the model names.
        """
        for name in architectures:
            if name not in NON_DEFAULT_MODEL_LIST:
                NON_DEFAULT_MODEL_LIST.append(name)
        return cls

    return decorator


class PytorchModel(LLM):
    replica_autoscaling = "native"
    allow_batch = True
    # Multimodal models set this to True: their regular path is direct chat, so
    # batching is only enabled when the chunked prefill engine works.
    _require_chunked_batching = False
    _peft_model: Optional[List[LoRA]] = None

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        pytorch_model_config: Optional[PytorchModelConfig] = None,
        peft_model: Optional[List[LoRA]] = None,
    ):
        super().__init__(model_uid, model_family, model_path)
        self._use_fast_tokenizer = True
        self._pytorch_model_config: PytorchModelConfig = self._sanitize_model_config(
            pytorch_model_config
        )
        self._context_length: Optional[int] = None
        self._peft_model = peft_model
        self._batch_scheduler: Optional[Any] = None
        self._chunked_engine = None
        self._chunked_runner = None
        self._warned_params: Set[str] = set()

    def warn_ignored_params(self, generate_config: Optional[Dict]) -> None:
        """Log each requested but unsupported parameter once per model."""
        config = generate_config or {}
        ignored = [
            name
            for name, noop in _IGNORED_PARAMS.items()
            if config.get(name) is not None
            and config[name] is not False  # logprobs=0 is a request, False is not
            and config[name] != noop
            and name not in self._warned_params
        ]
        if ignored:
            self._warned_params.update(ignored)
            logger.warning(
                "Transformers engine ignores unsupported parameters: %s",
                ", ".join(ignored),
            )

    def _sanitize_model_config(
        self, pytorch_model_config: Optional[PytorchModelConfig]
    ) -> PytorchModelConfig:
        if pytorch_model_config is None:
            pytorch_model_config = PytorchModelConfig()
        pytorch_model_config.setdefault("revision", self.model_spec.model_revision)
        pytorch_model_config.setdefault("gptq_ckpt", None)
        pytorch_model_config.setdefault("gptq_wbits", 16)
        pytorch_model_config.setdefault("gptq_groupsize", -1)
        pytorch_model_config.setdefault("gptq_act_order", False)
        pytorch_model_config.setdefault("device", "auto")
        # Respect the XINFERENCE_TRUST_REMOTE_CODE setting.
        pytorch_model_config["trust_remote_code"] = (
            bool(
                pytorch_model_config.get(
                    "trust_remote_code", XINFERENCE_TRUST_REMOTE_CODE
                )
            )
            and XINFERENCE_TRUST_REMOTE_CODE
        )
        pytorch_model_config.setdefault("max_num_seqs", 16)
        pytorch_model_config.setdefault("enable_tensorizer", False)
        pytorch_model_config.setdefault("reasoning_content", False)
        pytorch_model_config.setdefault("quantization_config", {})
        return pytorch_model_config

    def _sanitize_generate_config(
        self,
        generate_config: Optional[PytorchGenerateConfig],
    ) -> PytorchGenerateConfig:
        if generate_config is None:
            generate_config = PytorchGenerateConfig(**CreateCompletionTorch().dict())
        else:
            # Validate generate_config and fill default values to the generate config.
            generate_config = PytorchGenerateConfig(
                **CreateCompletionTorch(**generate_config).dict()
            )
        if not generate_config.get("max_tokens") and XINFERENCE_MAX_TOKENS:
            generate_config["max_tokens"] = XINFERENCE_MAX_TOKENS  # type: ignore
        # An empty stop matches every output at offset zero.
        stop = generate_config.get("stop")
        if isinstance(stop, (str, list)):
            generate_config["stop"] = strip_empty_stop_strings(stop)  # type: ignore
        generate_config["model"] = self.model_uid
        return generate_config

    def _check_tensorizer_integrity(self):
        if not self._pytorch_model_config.get("enable_tensorizer"):
            return False

        from .tensorizer_utils import check_tensorizer_integrity

        integrity = check_tensorizer_integrity(
            self.model_path,
            [component[0] for component in self._get_components()],
        )
        logger.info(f"Tensorizer files integrity: {integrity} {self.model_uid}")
        return integrity

    def _load_tensorizer(self, **kwargs):
        enable_tensorizer = self._pytorch_model_config.get("enable_tensorizer", None)
        if enable_tensorizer:
            from .tensorizer_utils import load_from_tensorizer

            component_metadata = [
                (name, type, kwargs)
                for name, _, type, kwargs in self._get_components(**kwargs)
            ]
            model, tokenizer = load_from_tensorizer(
                self.model_path, component_metadata, self._get_model_class(), **kwargs
            )
            return model, tokenizer

    def _save_tensorizer(self, **kwargs):
        enable_tensorizer = self._pytorch_model_config.get("enable_tensorizer", None)
        if enable_tensorizer:
            from .tensorizer_utils import save_to_tensorizer

            components = [(name, obj) for name, obj, _, _ in self._get_components()]
            save_to_tensorizer(self.model_path, self._model, components, **kwargs)

    def _get_model_class(self):
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM

    def _get_components(self, **kwargs):
        from transformers import AutoTokenizer

        return [
            (
                "tokenizer",
                getattr(self, "_tokenizer", None),
                AutoTokenizer,
                {
                    "use_fast": self._use_fast_tokenizer,
                    "trust_remote_code": (
                        bool(
                            kwargs.get(
                                "trust_remote_code", XINFERENCE_TRUST_REMOTE_CODE
                            )
                        )
                        and XINFERENCE_TRUST_REMOTE_CODE
                    ),
                    "revision": kwargs.get("revision"),
                    "code_revision": kwargs.get("code_revision", None),
                },
            )
        ]

    def _load_model(self, **kwargs):
        with dependency_import_guard("transformers"):
            from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            use_fast=self._use_fast_tokenizer,
            trust_remote_code=kwargs["trust_remote_code"],
            revision=kwargs["revision"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            low_cpu_mem_usage=True,
            **kwargs,
        )

        return model, tokenizer

    def _apply_lora(self):
        if self._peft_model is not None:
            with dependency_import_guard("peft"):
                from peft import PeftModel

            for i, peft_model in enumerate(self._peft_model):
                if i == 0:
                    self._model = PeftModel.from_pretrained(
                        self._model,
                        peft_model.local_path,
                        adapter_name=peft_model.lora_name,
                    )
                else:
                    self._model.load_adapter(
                        peft_model.local_path, adapter_name=peft_model.lora_name
                    )
                logger.info(
                    f"PEFT adaptor '{peft_model.lora_name}' successfully loaded for model '{self.model_uid}'."
                )

    def check_lora_name(self, lora_name: Optional[str]) -> None:
        """Raise if the model has LoRAs, but not the one that a request names."""
        loaded = [lora.lora_name for lora in self._peft_model or []]
        if lora_name and loaded and lora_name not in loaded:
            raise InvalidModelRequestError(f"LoRA `{lora_name}` is not loaded")

    def get_lora_name(self, req: InferenceRequest) -> Optional[str]:
        """Name of the LoRA that ``req`` runs with, None if no LoRA is loaded."""
        if not self._peft_model:
            return None
        lora_name = (req.generate_config or {}).get("lora_name")
        return lora_name or self._peft_model[0].lora_name

    def _activate_lora(self, req: InferenceRequest) -> None:
        lora_name = self.get_lora_name(req)
        if lora_name and lora_name != self._model.active_adapter:
            self._model.set_adapter(lora_name)

    def apply_bnb_quantization(
        self, kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        _kwargs = kwargs if kwargs is not None else {}
        quantization_config = (
            self._pytorch_model_config.get("quantization_config") or {}
        )
        if quantization_config:
            # If `load_in_4bit` is enabled, apply default quantization presets.
            if quantization_config.get("load_in_4bit", False):
                quantization_config.setdefault("bnb_4bit_compute_dtype", torch.float16)
                quantization_config.setdefault("bnb_4bit_use_double_quant", True)
                quantization_config.setdefault(
                    "llm_int8_skip_modules",
                    [
                        "lm_head",
                        "encoder",
                        "EncDecAttention",
                    ],
                )

            from transformers import BitsAndBytesConfig

            _kwargs["quantization_config"] = BitsAndBytesConfig(**quantization_config)
        return _kwargs

    def apply_fp_quantization(
        self, kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self.model_spec.model_format != "fp4":
            return kwargs if kwargs is not None else {}

        _kwargs = kwargs if kwargs is not None else {}
        quantization_config = (
            self._pytorch_model_config.get("quantization_config") or {}
        )

        try:
            from transformers import FPQuantConfig
        except ImportError as exc:
            raise ImportError(
                "FP4 quantization requires `transformers` with FPQuantConfig support. "
                f"Import failed: {type(exc).__name__}: {exc}"
            ) from exc

        if isinstance(quantization_config, FPQuantConfig):
            fp_config = quantization_config
        elif isinstance(quantization_config, dict):
            fp_kwargs = dict(quantization_config)
            fp_kwargs.setdefault("pseudoquantization", True)
            if "forward_dtype" not in fp_kwargs:
                model_quant = (self.model_spec.quantization or "").lower()
                if model_quant in ("mxfp4", "nvfp4"):
                    fp_kwargs["forward_dtype"] = model_quant
            fp_config = FPQuantConfig(**fp_kwargs)
        else:
            raise ValueError(
                "fp4 quantization_config must be a dict or FPQuantConfig instance"
            )

        _kwargs["quantization_config"] = fp_config
        return _kwargs

    def apply_quantization_config(
        self, kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self.model_spec.model_format == "fp4":
            return self.apply_fp_quantization(kwargs)
        if self.model_spec.model_format == "pytorch":
            return self.apply_bnb_quantization(kwargs)
        return kwargs if kwargs is not None else {}

    def load(self):
        num_gpus = gpu_count()
        device = self._pytorch_model_config.get("device", "auto")
        self._pytorch_model_config["device"] = select_device(device)
        self._device = self._pytorch_model_config["device"]

        kwargs = {}

        torch_dtype = self._pytorch_model_config.get("torch_dtype")
        if torch_dtype is not None:
            if isinstance(torch_dtype, str) and torch_dtype != "auto":
                torch_dtype = getattr(torch, torch_dtype)
            kwargs["torch_dtype"] = torch_dtype
        else:
            dtype = get_device_preferred_dtype(self._device)

            if dtype is not None:
                kwargs["torch_dtype"] = dtype
            else:
                raise ValueError(f"Device {self._device} is not supported in temporary")

        if self.model_spec.model_format == "fp4":
            kwargs["torch_dtype"] = torch.bfloat16

        kwargs["revision"] = self._pytorch_model_config.get(
            "revision", self.model_spec.model_revision
        )
        kwargs["trust_remote_code"] = self._pytorch_model_config.get(
            "trust_remote_code"
        )

        is_device_map_auto = False

        # This is required for Intel GPU to actually work with accelerate device_map until
        # https://github.com/intel/intel-extension-for-pytorch/issues/522
        # is resolved
        max_memory_env = os.getenv("ACCELERATE_MAX_MEMORY", None)

        if max_memory_env is not None:
            max_memory_raw = json.loads(max_memory_env)
            max_memory = {
                int(k) if k.isdigit() else k: max_memory_raw[k] for k in max_memory_raw
            }
            kwargs["max_memory"] = max_memory

        # handle quantization
        kwargs = self.apply_quantization_config(kwargs)

        if num_gpus > 0 and is_hf_accelerate_supported(self._device):
            kwargs.update({"device_map": "auto"})
            is_device_map_auto = True

        reasoning_content = self._pytorch_model_config.pop("reasoning_content")
        enable_thinking = self._pytorch_model_config.pop("enable_thinking", False)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        self.prepare_parse_tool_calls()

        logger.debug("Loading Transformers model with kwargs: %s", kwargs)

        if self._check_tensorizer_integrity():
            self._model, self._tokenizer = self._load_tensorizer(**kwargs)
        else:
            self._model, self._tokenizer = self._load_model(**kwargs)

        self._apply_lora()

        if not is_device_map_auto:
            self._model.to(self._device)

        self._save_tensorizer(**kwargs)

        # set context length
        self._context_length = self._pytorch_model_config.get(
            "context_length", get_context_length(self._model.config)
        )

        logger.debug(f"Model Memory: {self._model.get_memory_footprint()}")

        # Initialize batch scheduler if batching is enabled
        self._init_batch_scheduler()
        # Note: scheduler will be started when first request comes in

    def _init_batch_scheduler(self):
        """Create the continuous batching scheduler for this model.

        Models with a supported cache layout use chunked prefills; the others
        keep the regular step batching.  Multimodal models only batch when the
        chunked path is available, because their regular path is direct chat.
        """
        self._batch_scheduler = None
        self._chunked_engine = None
        if not self._should_use_batching():
            return
        engine = self._create_chunked_engine()
        if engine is not None:
            from ...scheduler.chunked import ChunkedPrefillScheduler

            self._chunked_engine = engine
            self._batch_scheduler = ChunkedPrefillScheduler(self)
            return
        if getattr(self, "_require_chunked_batching", False):
            return
        from ...scheduler.batch import BatchScheduler

        self._batch_scheduler = BatchScheduler(self)

    def _create_chunked_engine(self):
        from .chunked_prefill import ChunkedPrefillEngine, extract_engine_config
        from .prefill_sdpa import is_device_error

        if not self.supports_chunked_prompt_preparation():
            logger.info(
                "Chunked prefill disabled for %s: adapter uses custom prompt "
                "preparation (legacy batching is used instead)",
                self.model_uid,
            )
            return None
        try:
            engine = ChunkedPrefillEngine(
                self, extract_engine_config(self._pytorch_model_config)
            )
            if engine.probe():
                return engine
        except Exception as e:  # pragma: no cover - defensive
            if is_device_error(e):
                raise
            logger.warning(
                "Could not initialise chunked prefill for %s: %s", self.model_uid, e
            )
        return None

    def enable_engine_load_reporting(self) -> None:
        # The scheduler runs on the same event loop as the model actor. Direct
        # execution is owned by the actor through native stream cleanup.
        pass

    def runtime_load(self) -> Optional[RuntimeLoad]:
        if self._batch_scheduler is None:
            return None
        load = self._batch_scheduler.get_engine_load()
        return RuntimeLoad("transformers_batch", load.waiting, load.running)

    def get_engine_load(self) -> EngineLoad:
        scheduler = self._batch_scheduler
        return EngineLoad() if scheduler is None else scheduler.get_engine_load()

    def _should_use_batching(self) -> bool:
        """Check if this model should use batch scheduling"""
        # Apply the original allow_batching logic
        model_ability = getattr(self.model_family, "model_ability", [])

        # For multimodal models, check if they're in the allowed list
        if "vision" in model_ability or "audio" in model_ability:
            from ....core.model import XINFERENCE_BATCHING_ALLOWED_VISION_MODELS

            if (
                self.model_family.model_name
                in XINFERENCE_BATCHING_ALLOWED_VISION_MODELS
                or getattr(self.model_family, "model_family", None)
                in XINFERENCE_BATCHING_ALLOWED_VISION_MODELS
            ):
                max_num_seqs = self._pytorch_model_config.get("max_num_seqs", 16)
                return max_num_seqs > 1
            else:
                logger.warning(
                    f"Currently for multimodal models, "
                    f"xinference only supports {', '.join(XINFERENCE_BATCHING_ALLOWED_VISION_MODELS)} for batching. "
                    f"Your model {self.model_family.model_name} with model family {getattr(self.model_family, 'model_family', None)} is disqualified."
                )
                return False

        # For regular PytorchModel (non-multimodal), enable batching by default
        max_num_seqs = self._pytorch_model_config.get("max_num_seqs", 16)
        if max_num_seqs == 1:
            # Batch-only text models still need the scheduler with a single slot.
            if type(self)._direct_generate is not PytorchModel._direct_generate:
                return False
            if isinstance(self, PytorchChatModel):
                # Synchronous chat overrides already implement direct execution.
                return (
                    inspect.iscoroutinefunction(self.chat)
                    and type(self)._direct_chat is PytorchChatModel._direct_chat
                )
            return True
        return max_num_seqs > 1

    async def _ensure_scheduler_started(self):
        """Ensure the batch scheduler is started"""
        if self._batch_scheduler and not self._batch_scheduler._running:
            await self._batch_scheduler.start()

    async def generate(self, prompt: str, generate_config: Optional[dict] = None):
        """Generate method that handles both batching and non-batching"""
        self.check_lora_name((generate_config or {}).get("lora_name"))
        if self._batch_scheduler:
            await self._ensure_scheduler_started()
            # Use batching path
            from asyncio import Queue
            from concurrent.futures import Future as ConcurrentFuture

            # Check if streaming
            stream = generate_config and generate_config.get("stream", False)

            if stream:
                queue: Queue = Queue()
                await self._batch_scheduler.add_request(
                    prompt, queue, "generate", generate_config
                )
                # Return async generator for streaming
                return self._queue_to_async_generator(queue)
            else:
                future: ConcurrentFuture = ConcurrentFuture()
                await self._batch_scheduler.add_request(
                    prompt, future, "generate", generate_config
                )
                import asyncio

                fut = asyncio.wrap_future(future)
                return await fut
        else:
            # Use direct path - subclasses should implement this
            return await self._direct_generate(prompt, generate_config)

    async def _direct_generate(
        self, prompt: str, generate_config: Optional[dict] = None
    ):
        """Direct generate implementation - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement _direct_generate")

    async def _queue_to_async_generator(self, queue):
        """Convert queue to async generator for streaming"""
        from ...scheduler.core import (
            XINFERENCE_STREAMING_ABORT_FLAG,
            XINFERENCE_STREAMING_DONE_FLAG,
            XINFERENCE_STREAMING_ERROR_FLAG,
        )

        while True:
            item = await queue.get()
            if item == XINFERENCE_STREAMING_DONE_FLAG:
                break
            elif isinstance(item, str) and item.startswith(
                XINFERENCE_STREAMING_ERROR_FLAG
            ):
                raise ValueError(item[len(XINFERENCE_STREAMING_ERROR_FLAG) :])
            elif item == XINFERENCE_STREAMING_ABORT_FLAG:
                raise RuntimeError("Request was aborted")
            else:
                yield item

    async def abort_request(self, request_id: str) -> Optional[str]:
        """Abort a request - delegate to batch scheduler if available"""
        if self._batch_scheduler:
            return await self._batch_scheduler.abort_request(request_id)
        else:
            # For non-batching models, indicate that model doesn't handle abort
            return None

    async def stop_scheduler(self):
        """Stop the batch scheduler"""
        if self._batch_scheduler:
            await self._batch_scheduler.stop()

    def stop(self):
        """Stop the model and clean up resources"""
        import asyncio

        if self._batch_scheduler:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If in async context, create a task
                    asyncio.create_task(self.stop_scheduler())
                else:
                    # If not in async context, run sync
                    asyncio.run(self.stop_scheduler())
            except Exception as e:
                logger.warning(f"Failed to stop scheduler: {e}")
        # Clean up model resources if needed
        if hasattr(self, "_model"):
            del self._model
        if hasattr(self, "_tokenizer"):
            del self._tokenizer

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("transformers", "transformers")
        if dep_check != True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if llm_spec.model_format not in ["pytorch", "gptq", "awq", "bnb", "fp4"]:
            return (
                False,
                "Transformers engine supports pytorch/gptq/awq/bnb/fp4 formats only",
            )
        if llm_family.matches_supported_architectures(NON_DEFAULT_MODEL_LIST):
            return (
                False,
                f"Model architectures {llm_family.architectures} require a custom transformer implementation",
            )
        if "generate" not in llm_family.model_ability:
            return False, "Transformers engine requires generate ability"
        return True

    # ------------------------------------------------------------------
    # Chunked prefill hooks
    # ------------------------------------------------------------------
    def supports_chunked_prompt_preparation(self) -> bool:
        """Whether this adapter's prompt preparation fits chunked batching.

        The default tokenizer hook only accepts plain string prompts.  Chat
        adapters that return message lists (custom prefill inputs, e.g. Gemma4)
        must override ``build_prompt_token_ids`` as well; otherwise the chunked
        path would fail on the first request and the model keeps the legacy
        batching implementation.
        """
        if type(self).build_prompt_token_ids is not PytorchModel.build_prompt_token_ids:
            return True
        default_chat_model = globals().get("PytorchChatModel")
        full_prompt = getattr(type(self), "_get_full_prompt", None)
        if default_chat_model is None or full_prompt is None:
            return True
        return full_prompt is default_chat_model._get_full_prompt

    def build_prompt_token_ids(
        self, prompts: List, req_list: List[InferenceRequest]
    ) -> List[List[int]]:
        """Tokenize prompts for the chunked prefill path.

        Custom transformer implementations that already override
        ``build_prefill_inputs`` / ``build_prefill_kwargs`` need to override
        this hook with the same tokenization, otherwise the model keeps the
        previous batching implementation.
        """
        assert isinstance(prompts[0], str)
        inputs = self._tokenizer(list(prompts), padding=False).input_ids
        return [list(token_ids) for token_ids in inputs]

    def chunked_prefill_capabilities(self) -> Optional[Dict[str, Any]]:
        engine = self._chunked_engine
        return engine.capabilities() if engine is not None else None

    def chunked_prefill_configured(self) -> bool:
        return self._chunked_engine is not None

    def prefetch_chunked_requests(self, req_list: List[InferenceRequest]) -> None:
        if self._chunked_engine is not None:
            self._chunked_engine.prefetch_requests(req_list)

    def chunked_prefix_match_length(self, tokens) -> int:
        if self._chunked_engine is None:
            return 0
        return self._chunked_engine.prefix_match_length(tokens)

    def prepare_chunked_requests(self, req_list: List[InferenceRequest]) -> None:
        if self._chunked_engine is not None:
            self._chunked_engine.prepare_requests(req_list)

    def chunked_forward(self, specs: List[Tuple[InferenceRequest, int]]):
        if self._chunked_engine is None:  # pragma: no cover - defensive
            raise RuntimeError("chunked prefill engine is not initialised")
        self._activate_lora(specs[0][0])
        return self._chunked_engine.run_batch(specs)

    def chunked_launch(self, specs: List[Tuple[InferenceRequest, int]]):
        if self._chunked_engine is None:  # pragma: no cover - defensive
            raise RuntimeError("chunked prefill engine is not initialised")
        self._activate_lora(specs[0][0])
        return self._chunked_engine.launch_batch(specs)

    def chunked_finish(self, pending):
        if self._chunked_engine is None:  # pragma: no cover - defensive
            raise RuntimeError("chunked prefill engine is not initialised")
        return self._chunked_engine.finish_batch(pending)

    def free_chunked_request(self, req: InferenceRequest) -> None:
        if self._chunked_engine is not None:
            self._chunked_engine.free_request(req)

    def chunked_prefill_remaining(self, req: InferenceRequest) -> int:
        if self._chunked_engine is None:  # pragma: no cover - defensive
            return 0
        return self._chunked_engine.remaining_prefill_tokens(req)

    def chunked_request_cache_length(self, req: InferenceRequest) -> int:
        if self._chunked_engine is None:  # pragma: no cover - defensive
            return 0
        return self._chunked_engine.request_cache_length(req)

    def chunked_cache_memory_bytes(self) -> int:
        if self._chunked_engine is None:
            return 0
        return self._chunked_engine.cache_memory_bytes()

    def chunked_peak_cache_memory_bytes(self) -> int:
        if self._chunked_engine is None:
            return 0
        return self._chunked_engine.peak_cache_memory_bytes()

    def chunked_prefill_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if self._chunked_engine is not None:
            stats.update(self._chunked_engine.stats())
            stats["peak_cache_memory_bytes"] = float(
                self.chunked_peak_cache_memory_bytes()
            )
        if self._batch_scheduler is not None and hasattr(
            self._batch_scheduler, "stats"
        ):
            stats.update(self._batch_scheduler.stats())
        return stats

    def clear_chunked_requests(self) -> None:
        if self._chunked_engine is not None:
            self._chunked_engine.reset()

    def build_prefill_attention_mask(
        self, batch_size: int, seq_length: int, reqs: List[InferenceRequest]
    ):
        """
        Build attention mask for prefill phase.
        Padding `0` on the left.
        Note that the parameter `seq_length` is from `input_ids`.
        """
        data = []
        for r in reqs:
            real_len = seq_length - r.padding_len
            r.extra_kwargs["attention_mask_seq_len"] = real_len

            # Batch tokens are left-padded regardless of tokenizer.padding_side.
            x = torch.cat(
                [
                    torch.full((r.padding_len,), 0, dtype=torch.long),
                    torch.ones((real_len,), dtype=torch.long),
                ]
            )
            data.append(x)

        return torch.stack(data).to(self._device)

    def build_decode_attention_mask(
        self, batch_size: int, seq_length: int, reqs: List[InferenceRequest]
    ):
        """
        Build attention mask for decode phase.
        Note that the `seq_length` parameter is from merged kv_cache.
        So we need pad `0` on the left again.
        """
        data = []
        # Cache reduction removes batch rows, but keeps sequence padding from
        # earlier merges even after the longest request has finished.
        max_len = seq_length + 1
        for r in reqs:
            r.extra_kwargs["attention_mask_seq_len"] += 1
            real_len = r.extra_kwargs["attention_mask_seq_len"]
            pad_len = max_len - real_len

            x = torch.cat(
                [
                    torch.full((pad_len,), 0, dtype=torch.long),
                    torch.ones((real_len,), dtype=torch.long),
                ]
            )
            data.append(x)

        return torch.stack(data).to(self._device)

    def build_prefill_position_ids(
        self, batch_size: int, seq_length: int, reqs: List[InferenceRequest]
    ):
        """
        Build position ids for prefill phase.
        Padding `0` on the left.
        Note that the parameter `seq_length` is from `input_ids`.
        Record the `max_position_id` on request for the decode phase.
        """
        res = []
        for r in reqs:
            real_seq_len = seq_length - r.padding_len
            res.append(
                torch.cat(
                    [
                        torch.full((r.padding_len,), 0, dtype=torch.long),
                        torch.arange(0, real_seq_len, dtype=torch.long),
                    ]
                )
            )
            r.extra_kwargs["max_position_id"] = real_seq_len - 1
        return torch.stack(res).to(self._device)

    def build_decode_position_ids(
        self, batch_size: int, seq_length: int, reqs: List[InferenceRequest]
    ):
        """
        Build position ids for decode phase.
        For most models, just let the `max_position_id` in previous step += 1 and use the latest `max_position_id`
        """
        data = []
        for r in reqs:
            r.extra_kwargs["max_position_id"] += 1
            data.append([r.extra_kwargs["max_position_id"]])
        position_ids = torch.as_tensor(data, dtype=torch.long, device=self._device)
        return position_ids

    def build_prefill_token_type_ids(
        self, batch_size: int, seq_length: int, reqs: List[InferenceRequest]
    ):
        """
        Build token_type_ids for prefill phase.
        For most models, this is not required.
        """
        return None

    def build_decode_token_type_ids(
        self, batch_size: int, seq_length: int, reqs: List[InferenceRequest]
    ):
        """
        Build token_type_ids for decode phase.
        For most models, this is not required.
        """
        return None

    def build_prefill_inputs(self, prompts: List, req_list: List[InferenceRequest]):
        """
        Get inputs for inference. Models may have their own impl.
        """
        assert isinstance(prompts[0], str)
        inputs = self._tokenizer(prompts, padding=False).input_ids
        context_len = self.get_context_len()
        input_ids = torch.as_tensor(
            pad_prefill_tokens(inputs, context_len, req_list), device=self._device
        )
        return input_ids

    def build_prefill_kwargs(self, prompts: List, req_list: List[InferenceRequest]):
        """
        Get all inputs parameters for prefill phase. Models may have their own impl.
        """
        input_ids = self.build_prefill_inputs(prompts, req_list)
        res = {"input_ids": input_ids}
        batch_size, seq_len = input_ids.shape
        attention_mask = self.build_prefill_attention_mask(
            batch_size, seq_len, req_list
        )
        if attention_mask is not None:
            res["attention_mask"] = attention_mask
        position_ids = self.build_prefill_position_ids(batch_size, seq_len, req_list)
        if position_ids is not None:
            res["position_ids"] = position_ids
        token_type_ids = self.build_prefill_token_type_ids(
            batch_size, seq_len, req_list
        )
        if token_type_ids is not None:
            res["token_type_ids"] = token_type_ids
        return res

    def build_decode_kwargs(
        self,
        prompts: List,
        req_list: List[InferenceRequest],
        batch_size: int,
        seq_len: int,
    ):
        """
        Get all inputs parameters for decode phase. Models may have their own impl.
        """
        res = {"input_ids": torch.as_tensor(prompts, device=self._device)}
        attention_mask = self.build_decode_attention_mask(batch_size, seq_len, req_list)
        if attention_mask is not None:
            res["attention_mask"] = attention_mask
        position_ids = self.build_decode_position_ids(batch_size, seq_len, req_list)
        if position_ids is not None:
            res["position_ids"] = position_ids
        token_type_ids = self.build_decode_token_type_ids(batch_size, seq_len, req_list)
        if token_type_ids is not None:
            res["token_type_ids"] = token_type_ids
        return res

    @staticmethod
    def get_batch_size_and_seq_len_indexes_from_kv() -> Tuple[int, int]:
        """
        From huggingface transformers document, the `pask_key_values` has the shape of
        `(batch_size, num_heads, sequence_length, embed_size_per_head)`.
        However, for some models, the shape may be changed.
        """
        return 0, 2

    def get_dtype(self):
        raise NotImplementedError("Not implemented.")

    @lru_cache
    def get_context_len(self):
        assert self._context_length is not None
        return self._context_length

    def get_max_num_seqs(self) -> int:
        return self._pytorch_model_config.get("max_num_seqs")  # type: ignore

    def get_request_priority_capacity(
        self, generate_config: Optional[Dict] = None
    ) -> int:
        return (
            self.get_max_num_seqs()
            if getattr(self, "_batch_scheduler", None) is not None
            else 1
        )

    def prepare_sanitize_generate_config(self, req: InferenceRequest):
        return self._sanitize_generate_config(req.generate_config)

    def merge_kv_cache(self, past_cache, new_cache):
        from torch.nn.functional import pad
        from transformers import DynamicCache

        # Handle case where past_cache is None
        if past_cache is None:
            return new_cache

        # Convert both caches to DynamicCache if not already
        if not isinstance(past_cache, DynamicCache):
            past_cache = convert_to_cache_cls(past_cache)
        if not isinstance(new_cache, DynamicCache):
            new_cache = convert_to_cache_cls(new_cache)

        bs_idx, seq_len_idx = self.get_batch_size_and_seq_len_indexes_from_kv()

        # Handle empty caches
        if len(past_cache) == 0:
            return new_cache
        if len(new_cache) == 0:
            return past_cache

        def _merge_layer_tensors(layer_idx, past_k, past_v, new_k, new_v):
            if past_k is None and past_v is None and new_k is None and new_v is None:
                return None, None
            if any(x is None for x in (past_k, past_v, new_k, new_v)):
                raise ValueError(
                    f"Incomplete KV cache data at layer {layer_idx}; refusing to "
                    "drop requests while merging batches"
                )
            if past_k.dim() != new_k.dim() or past_v.dim() != new_v.dim():
                raise ValueError(
                    f"KV cache tensor dimension mismatch at layer {layer_idx}: "
                    f"past={past_k.shape}/{past_v.shape}, "
                    f"new={new_k.shape}/{new_v.shape}"
                )

            target_seq_len = max(past_k.shape[seq_len_idx], new_k.shape[seq_len_idx])

            def _pad_to_target(tensor):
                padding_len = target_seq_len - tensor.shape[seq_len_idx]
                return (
                    pad(tensor, _get_pad_param(seq_len_idx, padding_len))
                    if padding_len
                    else tensor
                )

            past_k, past_v = _pad_to_target(past_k), _pad_to_target(past_v)
            new_k, new_v = _pad_to_target(new_k), _pad_to_target(new_v)

            def _shape_without_batch(tensor):
                return tuple(
                    size for idx, size in enumerate(tensor.shape) if idx != bs_idx
                )

            if _shape_without_batch(past_k) != _shape_without_batch(new_k) or (
                _shape_without_batch(past_v) != _shape_without_batch(new_v)
            ):
                raise ValueError(
                    f"KV cache shape mismatch at layer {layer_idx}: "
                    f"past={past_k.shape}/{past_v.shape}, "
                    f"new={new_k.shape}/{new_v.shape}"
                )

            return (
                torch.cat((new_k, past_k), bs_idx).contiguous(),
                torch.cat((new_v, past_v), bs_idx).contiguous(),
            )

        model_config = getattr(getattr(self, "_model", None), "config", None)
        # Qwen3-Next has its own cache class in Transformers 4.
        cache_cls = (
            type(new_cache) if hasattr(new_cache, "recurrent_states") else DynamicCache
        )
        try:
            ret_kv = cache_cls(config=model_config)
        except TypeError:
            # Transformers before the layer-based cache API did not accept config.
            ret_kv = DynamicCache()
        max_layers = max(len(past_cache), len(new_cache))

        for idx in range(max_layers):
            self._merge_linear_attention_states(ret_kv, idx, past_cache, new_cache)
            past_k, past_v = get_kv_cache_layer(past_cache, idx)
            new_k, new_v = get_kv_cache_layer(new_cache, idx)
            merged_k, merged_v = _merge_layer_tensors(idx, past_k, past_v, new_k, new_v)
            if merged_k is None:
                continue
            ret_kv.update(merged_k, merged_v, idx)

            layers = getattr(ret_kv, "layers", None)
            if layers is not None and idx < len(layers):
                layer = layers[idx]
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length = max(
                        get_kv_cache_seq_length(past_cache, idx),
                        get_kv_cache_seq_length(new_cache, idx),
                    )

        past_shared = getattr(past_cache, "shared_layers", {})
        new_shared = getattr(new_cache, "shared_layers", {})
        shared_layers = {}
        for idx in set(past_shared) | set(new_shared):
            past_k, past_v = past_shared.get(idx, (None, None))
            new_k, new_v = new_shared.get(idx, (None, None))
            merged_k, merged_v = _merge_layer_tensors(
                f"shared: {idx}", past_k, past_v, new_k, new_v
            )
            if merged_k is not None:
                shared_layers[idx] = merged_k, merged_v
        if shared_layers:
            ret_kv.shared_layers = shared_layers

        return ret_kv

    @staticmethod
    def _merge_linear_attention_states(merged_cache, layer_idx, past_cache, new_cache):
        past_states = get_linear_attention_states(past_cache, layer_idx)
        new_states = get_linear_attention_states(new_cache, layer_idx)
        if past_states.keys() != new_states.keys():
            raise ValueError(
                f"Incomplete linear attention states at layer {layer_idx}; refusing "
                "to drop requests while merging batches"
            )
        layers = getattr(merged_cache, "layers", None)
        for (name, state_idx), new_state in new_states.items():
            state = torch.cat((new_state, past_states[name, state_idx]))
            if layers is None:
                getattr(merged_cache, name)[layer_idx] = state
            elif name == "conv_states":
                layers[layer_idx].update_conv_state(state, state_idx=state_idx)
            else:
                layers[layer_idx].update_recurrent_state(state, state_idx=state_idx)
        layer = layers[layer_idx] if layers is not None and new_states else None
        if hasattr(layer, "cumulative_length_linear"):  # Since Transformers 5.25.
            layer.cumulative_length_linear = torch.maximum(
                past_cache.layers[layer_idx].cumulative_length_linear,
                new_cache.layers[layer_idx].cumulative_length_linear,
            )

    def prepare_batch_inference(self, req_list: List[InferenceRequest]):
        # check some parameters
        for r in req_list:
            try:
                if r.sanitized_generate_config is None:
                    r.sanitized_generate_config = self.prepare_sanitize_generate_config(
                        r
                    )
                if r.is_prefill:
                    # check some generate params
                    max_src_len = get_max_src_len(self.get_context_len(), r)  # type: ignore
                    if max_src_len < 0:
                        r.stopped = True
                        r.error_msg = "Max tokens exceeds model's max length"
                        continue
                    if r.stream_interval <= 0:
                        r.stopped = True
                        r.error_msg = "`stream_interval` must be greater than 0"
                        continue
                    stop_str = r.sanitized_generate_config.get("stop", None)
                    if stop_str and (
                        not (
                            isinstance(stop_str, str) or isinstance(stop_str, Iterable)
                        )
                    ):
                        r.stopped = True
                        r.error_msg = "Invalid `stop` field type"
                        continue
            # Catch exception here. If not catch exception, the request would hang.
            except Exception as e:
                logger.exception(f"prepare inference error with {e}")
                r.stopped = True
                r.error_msg = str(e)

    def get_builtin_stop_token_ids(self) -> Tuple:
        from ..utils import get_stop_token_ids_from_config_file

        try:
            stop_token_ids = get_stop_token_ids_from_config_file(self.model_path)
        except OSError:
            # some model lacks of generation_config.json
            stop_token_ids = None
        if stop_token_ids is not None:
            return tuple(stop_token_ids)
        else:
            return (
                tuple(self.model_family.stop_token_ids)
                if self.model_family.stop_token_ids
                else tuple()
            )

    def handle_batch_inference_results(self, req_list: List[InferenceRequest]):
        for req in req_list:
            if req.error_msg is None:
                # nothing need handle for non-stream case
                if req.stream:
                    results = []
                    for i, c in enumerate(req.completion):
                        if c == "<bos_stream>":
                            chunk = req.completion[i + 1]
                            results.append(
                                CompletionChunk(
                                    id=chunk["id"],
                                    object=chunk["object"],
                                    created=chunk["created"],
                                    model=chunk["model"],
                                    choices=[
                                        CompletionChoice(
                                            text="",
                                            index=0,
                                            logprobs=None,
                                            finish_reason=None,
                                        )
                                    ],
                                )
                            )
                            continue
                        elif c == "<eos_stream>":
                            break
                        else:
                            results.append(c)

                    if req.stopped and req.include_usage:
                        results.append(req.completion[-1])
                    req.completion = results

    def batch_inference(self, req_list: List[InferenceRequest]):
        from .utils import batch_inference_one_step

        self.prepare_batch_inference(req_list)
        active_requests = [r for r in req_list if not r.stopped]
        if active_requests:
            # The scheduler only batches requests that share the same LoRA.
            self._activate_lora(active_requests[0])
        batch_inference_one_step(
            self, req_list, self.model_uid, self._model, self._tokenizer
        )
        self.handle_batch_inference_results(req_list)

    def build_reduced_kv_cache(self, cache, skipped_indexes: Set[int]):
        bs_idx, _ = self.get_batch_size_and_seq_len_indexes_from_kv()
        _, first_key, _ = get_first_populated_kv_cache_layer(cache)
        if first_key is None:
            return cache
        batch_size = first_key.shape[bs_idx]
        batch_slices = [num for num in range(batch_size) if num not in skipped_indexes]

        batch_select_indices = getattr(cache, "batch_select_indices", None)
        if any(get_linear_attention_states(cache, idx) for idx in range(len(cache))):
            # Only this method selects the states of linear attention layers too.
            batch_select_indices = cache.reorder_cache
        if batch_select_indices is not None:
            # A DynamicCache can contain layers on different devices when the
            # model is loaded with ``device_map="auto"``.  CPU indices are
            # accepted by PyTorch for tensors on any device and avoid tying
            # the selection to the device of the first cache layer.
            batch_select_indices(
                torch.as_tensor(batch_slices, dtype=torch.long, device="cpu")
            )
        else:
            for idx in range(len(cache)):
                key, value = get_kv_cache_layer(cache, idx)
                if key is None:
                    continue
                set_kv_cache_layer(
                    cache,
                    idx,
                    key.index_select(
                        bs_idx,
                        torch.tensor(batch_slices, device=key.device),
                    ).contiguous(),
                    value.index_select(
                        bs_idx,
                        torch.tensor(batch_slices, device=value.device),
                    ).contiguous(),
                )

        shared_layers = getattr(cache, "shared_layers", None)
        if shared_layers:
            for idx, (key, value) in shared_layers.items():
                shared_layers[idx] = (
                    key.index_select(
                        bs_idx,
                        torch.tensor(batch_slices, device=key.device),
                    ).contiguous(),
                    value.index_select(
                        bs_idx,
                        torch.tensor(batch_slices, device=value.device),
                    ).contiguous(),
                )
        return cache


class PytorchChatModel(PytorchModel, ChatModelMixin):
    replica_autoscaling = "native"

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        pytorch_model_config: Optional[PytorchModelConfig] = None,
        peft_model: Optional[List[LoRA]] = None,
    ):
        super().__init__(
            model_uid,
            model_family,
            model_path,
            pytorch_model_config,
            peft_model,
        )

    def count_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ) -> int:
        messages = self.prefill_messages(deepcopy(messages))
        return super().count_tokens(messages, generate_config)

    def _sanitize_generate_config(
        self,
        generate_config: Optional[PytorchGenerateConfig],
    ) -> PytorchGenerateConfig:
        generate_config = super()._sanitize_generate_config(generate_config)
        if (not generate_config.get("stop")) and self.model_family.stop is not None:
            generate_config["stop"] = self.model_family.stop.copy()
        # The family's stop ids are its end-of-turn tokens, which ignore_eos
        # asks to generate past.
        if (
            generate_config.get("stop_token_ids", None) is None
            and self.model_family.stop_token_ids is not None
            and not generate_config.get("ignore_eos", False)
        ):
            generate_config["stop_token_ids"] = self.model_family.stop_token_ids.copy()

        return generate_config

    @classmethod
    def match_json(
        cls, llm_family: "LLMFamilyV2", llm_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if llm_spec.model_format not in ["pytorch", "gptq", "awq", "bnb", "fp4"]:
            return (
                False,
                "Transformers chat engine supports pytorch/gptq/awq/bnb/fp4 formats only",
            )
        if (
            llm_spec.model_format == "fp4"
            and llm_family.is_builtin
            and llm_family.has_architecture("Qwen3_5MoeForCausalLM")
        ):
            return (
                False,
                "Qwen3.8-Max NVFP4 requires vLLM or SGLang; "
                "the Transformers FPQuant loader does not support ModelOpt weights",
            )
        if llm_family.has_architecture(QWEN4_MOE_ARCHITECTURE):
            return (
                False,
                "Qwen4 requires a dedicated multimodal adapter; use vLLM or SGLang",
            )
        if llm_family.has_architecture("Qwen4ExpForConditionalGeneration"):
            return (
                False,
                "Qwen3.8-Flash-Next requires a dedicated multimodal Transformers adapter; use vLLM",
            )
        if llm_family.has_architecture("MuseSparkForConditionalGeneration"):
            return False, "Use vLLM or SGLang for Muse-Spark-Open"
        if llm_family.has_architecture(
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        ):
            return (
                False,
                f"{llm_family.model_name} requires a dedicated multimodal Transformers adapter",
            )
        if llm_family.matches_supported_architectures(NON_DEFAULT_MODEL_LIST):
            return (
                False,
                f"Model architectures {llm_family.architectures} require a custom transformer implementation",
            )
        if "chat" not in llm_family.model_ability:
            return False, "Transformers chat engine requires chat ability"
        return True

    async def chat(
        self,
        messages: List[Dict],
        generate_config: Optional[PytorchGenerateConfig] = None,
    ) -> Union[
        ChatCompletion,
        Iterator[ChatCompletionChunk],
        AsyncIterator[ChatCompletionChunk],
    ]:
        """Chat method that handles both batching and non-batching"""
        self.check_lora_name((generate_config or {}).get("lora_name"))
        if generate_config and generate_config.get("tool_choice") == "none":
            generate_config = generate_config.copy()
            generate_config.pop("tools", None)
            context = self._get_chat_template_kwargs_from_generate_config(
                generate_config
            )
            if context and "tools" in context:
                del context["tools"]
                generate_config["chat_template_kwargs"] = context
        if self._batch_scheduler:
            await self._ensure_scheduler_started()
            # Use batching path
            from asyncio import Queue
            from concurrent.futures import Future as ConcurrentFuture

            # Check if streaming
            stream = generate_config and generate_config.get("stream", False)
            serial_tools = (
                generate_config
                and generate_config.get("tools")
                and generate_config.get("parallel_tool_calls") is False
            )

            if stream:
                queue: Queue = Queue()
                await self._batch_scheduler.add_request(
                    messages, queue, "chat", generate_config
                )
                # Return async generator for streaming
                chunks = self._queue_to_async_generator(queue)
                return single_tool_stream(chunks) if serial_tools else chunks
            else:
                future: ConcurrentFuture = ConcurrentFuture()
                await self._batch_scheduler.add_request(
                    messages, future, "chat", generate_config
                )
                import asyncio

                fut = asyncio.wrap_future(future)
                result = await fut
                # The scheduler returns a string marker for an aborted request.
                if serial_tools and isinstance(result, dict):
                    return single_tool_completion(cast(ChatCompletion, result))
                return result
        else:
            # Use direct path - call the original implementation
            return await self._direct_chat(messages, generate_config)

    async def _direct_chat(
        self,
        messages: List[Dict],
        generate_config: Optional[PytorchGenerateConfig] = None,
    ) -> Union[ChatCompletion, Iterator[ChatCompletionChunk]]:
        """Direct chat implementation - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement _direct_chat")

    def load(self):
        super().load()

    def _get_full_prompt(self, messages: List[Dict], tools, generate_config: dict):
        messages = self.prefill_messages(messages)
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
        assert self.model_family.chat_template is not None
        full_prompt = self.get_full_context(
            messages,
            self.model_family.chat_template,
            tokenizer=self._tokenizer,
            **full_context_kwargs,
        )
        return full_prompt

    def prepare_batch_inference(self, req_list: List[InferenceRequest]):
        super().prepare_batch_inference(req_list)
        for r in req_list:
            try:
                # A generate (completions) request carries a plain prompt
                # string, which must not go through the chat template.
                if not r.stopped and r.is_prefill and r.call_ability != "generate":
                    config = r.generate_config
                    tools = config.get("tools")
                    r.full_prompt = drop_repeated_bos(
                        self._get_full_prompt(r.prompt, tools, config),
                        self._tokenizer,
                    )
                    if tools:
                        r.tools = tools
            except Exception as e:
                logger.exception(f"prepare inference error with {e}")
                r.stopped = True
                r.error_msg = str(e)

    @property
    def _is_deepseek_v32_exp(self) -> bool:
        return (
            self.model_family.model_family or self.model_family.model_name
        ) == "DeepSeek-V3.2-Exp"

    def handle_chat_result_non_streaming(self, req: InferenceRequest):
        if req.tools:
            req.completion[0] = self._post_process_completion(
                self.model_family,
                self.model_uid,
                req.completion[0],
                req.tools,
                parse_tools_after_reasoning=self._is_deepseek_v32_exp,
            )
        else:
            req.completion[0] = self._to_chat_completion(
                req.completion[0], self.reasoning_parser
            )

    def handle_chat_result_streaming(self, req: InferenceRequest):
        results = []
        # Every tool parser runs on streamed output, as it does without
        # streaming and on the direct-chat path.
        parse_tools = bool(req.tools) and self.tool_parser is not None
        tool_reasoning_parser = None
        inline_reasoning = False
        if parse_tools:
            previous_tool_texts = req.extra_kwargs.setdefault(
                "previous_tool_texts", [""]
            )
            tool_call_state = req.extra_kwargs.setdefault("tool_call_state", {})
            if (
                self.reasoning_parser
                and self.reasoning_parser.reasoning_end_tag
                and self.reasoning_parser.is_enable_thinking()
            ):
                tool_reasoning_parser = self.reasoning_parser
                inline_reasoning = not tool_reasoning_parser.check_content_parser()
        for i, c in enumerate(req.completion):
            if c == "<bos_stream>":
                results.extend(
                    self._get_first_chat_completion_chunk(
                        req.completion[i + 1], self.reasoning_parser
                    )
                )
            elif c == "<eos_stream>":
                break
            else:
                chunk = self._to_chat_completion_chunk(
                    c,
                    None if tool_reasoning_parser else self.reasoning_parser,
                    req.previous_texts,
                    ensure_role=not (results or req.stream_started),
                )
                if not parse_tools:
                    results.append(chunk)
                    continue

                if tool_reasoning_parser and chunk["choices"]:
                    choice = chunk["choices"][0]
                    delta = choice["delta"]
                    delta.update(
                        tool_reasoning_parser.extract_reasoning_content_for_tool_stream(
                            req.previous_texts,
                            delta.get("content") or "",
                            finished=choice["finish_reason"] is not None,
                            keep_tags=inline_reasoning,
                        )
                    )
                reasoning_chunk, tool_chunk = self._split_reasoning_tool_chunk(chunk)
                if reasoning_chunk is not None:
                    if inline_reasoning:
                        delta = reasoning_chunk["choices"][0]["delta"]
                        delta["content"] = delta.pop("reasoning_content")
                    results.append(reasoning_chunk)
                if tool_chunk is not None:
                    context_token = (
                        chat_context_var.set(
                            {
                                **chat_context_var.get({}),
                                "_prompt_opens_reasoning": False,
                            }
                        )
                        if tool_reasoning_parser is not None
                        else None
                    )
                    try:
                        parsed_chunks = self._post_process_completion_chunks(
                            self.model_family,
                            self.model_uid,
                            tool_chunk,
                            previous_texts=previous_tool_texts,
                            tool_call_state=tool_call_state,
                            tools=req.tools,
                        )
                    finally:
                        if context_token is not None:
                            chat_context_var.reset(context_token)
                    if parsed_chunks and chunk.get("usage") is not None:
                        # The model actor reads the final chunk's usage for metrics.
                        parsed_chunks[-1]["usage"] = chunk["usage"]
                    results.extend(parsed_chunks)

        if req.stopped and req.include_usage:
            results.append(self._get_usage_chat_completion_chunk(req.completion[-1]))
        req.completion = results

    def handle_batch_inference_results(self, req_list: List[InferenceRequest]):
        for req in req_list:
            if req.error_msg is None and req.completion:
                # The `generate` function can be called for some chat models.
                # So that we cannot convert completion chunk to chat completion chunk.
                if req.call_ability == "generate":
                    results = []
                    for c in req.completion:
                        if c == "<bos_stream>":
                            continue
                        elif c == "<eos_stream>":
                            break
                        else:
                            results.append(c)
                    if req.stopped and req.include_usage:
                        results.append(req.completion[-1])
                    req.completion = results
                    continue

                # Batch prefill leaves the last request's chat-template context
                # set, so format each request with its own (reasoning parsers
                # read enable_thinking and thinking_budget from it).
                parser = self.reasoning_parser
                context = (
                    self._get_chat_template_kwargs_from_generate_config(
                        req.generate_config, parser
                    )
                    or {}
                )
                if (
                    req.tools
                    and self.tool_parser
                    and self._is_deepseek_v32_exp
                    and parser
                ):
                    # The Exp template can close reasoning in the prompt, including
                    # when generation resumes after a tool result.
                    if not (parser.reasoning_start_tag and parser.reasoning_end_tag):
                        context["enable_thinking"] = False
                    elif req.full_prompt.endswith(parser.reasoning_start_tag):
                        context["enable_thinking"] = True
                    elif req.full_prompt.endswith(
                        (parser.reasoning_end_tag, "<｜tool▁output▁end｜>")
                    ):
                        context["enable_thinking"] = False
                if req.tools and self.tool_parser:
                    context = with_prompt_reasoning(context, req.full_prompt, parser)
                token = chat_context_var.set(context)
                try:
                    if req.stream:
                        self.handle_chat_result_streaming(req)
                    else:
                        self.handle_chat_result_non_streaming(req)
                finally:
                    chat_context_var.reset(token)
