# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""TensorRT-LLM's Python LLM API, owned by a Xinference model process."""

import asyncio
import importlib.metadata
import inspect
import json
import logging
import sys
import time
import uuid
from copy import deepcopy
from typing import Any, AsyncGenerator, Callable, Dict, Optional, Union, cast

from .... import inference_diagnostics
from ....cache_isolation import validate_cache_salt
from ....constants import XINFERENCE_MAX_TOKENS
from ....core.replica_load import EngineLoad, RuntimeLoad
from ....request_priority import (
    TRT_PRIORITY_DISABLED,
    TRT_PRIORITY_VERSION,
    to_trt_request_priority,
    validate_request_priority,
)
from ....types import Completion, CompletionChunk, CompletionUsage
from ...utils import check_dependency_available
from ..context_length import ContextLengthExceeded, validate_context_length
from ..core import LLM, chat_context_var, parse_num_speculative_tokens
from ..prefill import EnginePressure, PrefillMixin
from ..utils import ChatModelMixin
from .preparation import OFFLOAD_CHARS, OFFLOAD_MESSAGES, PromptExecutor
from .streaming import coalesce_text
from .support import match_model

logger = logging.getLogger(__name__)


class TRTLLMModel(PrefillMixin, LLM, ChatModelMixin):
    replica_autoscaling = "native"
    allow_batch = True
    support_draft_model = True
    supports_request_priority_fallback = False
    _prompts: Optional[PromptExecutor] = None

    def engine_controls(self):
        from ..engine_controls import TRTControls

        return TRTControls(self)

    def set_xavier_config(self, config: dict) -> None:
        from ..xavier.backends.config import uses_replica_handoff

        if not uses_replica_handoff(config) or self._model_config.get(
            "_xavier_cache_config"
        ):
            raise ValueError("TRT-LLM replica handoff requires a shared Xavier cache")
        cache = dict(config["cpu_prefix_cache"])
        if isinstance(cache["uid"], bytes):
            cache["uid"] = cache["uid"].decode()
        cache["scale_in_path"] = config["scale_in_path"]
        self._model_config["_xavier_cache_config"] = cache

    async def preserve_replica_prefix_cache(self, lease: str) -> None:
        from ....core.lifecycle import finish_before_cancelling
        from .scale_in import preserve

        load = self.get_engine_load()
        if load is None or load.running:
            raise RuntimeError("TRT-LLM replica is not idle")
        await finish_before_cancelling(preserve(self._xavier_cache_config, lease))

    def enable_engine_load_reporting(self) -> None:
        cache = self._model_config.get("_xavier_cache_config")
        if (cache and not cache.get("scale_in_path")) or self._model_config.get(
            "_nixl_config"
        ):
            raise ValueError("TRT-LLM replica autoscaling requires ordinary replicas")
        self._retiring_requests: Dict[str, Any] = {}
        self._retirement_tasks: set[asyncio.Task[None]] = set()

    def get_engine_load(self) -> Optional[EngineLoad]:
        retiring = self.__dict__.get("_retiring_requests")
        if self._engine is None or retiring is None:
            return None
        for request_id, request in tuple(retiring.items()):
            if request.finished:
                retiring.pop(request_id, None)
        # Request handles own both queued and executing work. The handle API
        # does not expose a stable scheduler waiting/running split.
        preparing = len(self._prompts.pending) if self._prompts is not None else 0
        return EngineLoad(running=len(self._requests) + len(retiring) + preparing)

    def runtime_load(self) -> Optional[RuntimeLoad]:
        if self._engine is None:
            return None
        # Without autoscaling, only live adapter handles are tracked. Do not
        # claim that a cancelled handle has retired in the native scheduler.
        retiring = self.__dict__.get("_retiring_requests", {})
        pending = sum(not req.finished for req in retiring.values())
        preparing = len(self._prompts.pending) if self._prompts is not None else 0
        return RuntimeLoad(
            "trt_handles", owned=len(self._requests) + preparing + pending
        )

    def _prefill_pressure(self) -> EnginePressure:
        limit = self._model_config.get("max_batch_size")
        return EnginePressure(
            max_sequences=limit if type(limit) is int and limit > 0 else None
        )

    def _has_native_request(self, request_id: str) -> bool:
        if request_id in self._requests or (
            self._prompts is not None and request_id in self._prompts.pending
        ):
            return True
        retiring = self.__dict__.get("_retiring_requests", {})
        request = retiring.get(request_id)
        if request is None:
            return False
        if not request.finished:
            return True
        retiring.pop(request_id)
        return False

    async def _consume_retiring_request(self, request_id: str, request: Any) -> None:
        try:
            # TRT sets finished only when its terminal response is consumed.
            await request
        except Exception:
            logger.warning(
                "Could not consume TRT-LLM terminal response for %s",
                request_id,
                exc_info=True,
            )
        finally:
            retiring = self.__dict__.get("_retiring_requests", {})
            if request.finished and retiring.get(request_id) is request:
                retiring.pop(request_id)

    def _cancel_retirement_tasks(self) -> tuple[asyncio.Task[None], ...]:
        self.__dict__.pop("_retiring_requests", None)
        tasks = tuple(self.__dict__.get("_retirement_tasks", ()))
        for task in tasks:
            loop = task.get_loop()
            if not task.done() and not loop.is_closed():
                loop.call_soon_threadsafe(task.cancel)
        return tasks

    async def close_engine_load_reporting(self) -> None:
        tasks = self._cancel_retirement_tasks()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def supports_chat_priority(self) -> bool:
        return (
            self.supports_native_request_priority
            and self._priority_waiting_queue_policy == "priority"
        )

    def __init__(self, model_uid, model_family, model_path, model_config=None):
        super().__init__(model_uid, model_family, model_path)
        self._model_config = dict(model_config or {})
        self._init_prefill(self._model_config)
        self._engine = None
        self._tokenizer = None
        self._requests: Dict[str, Any] = {}
        self._cache_enabled = False
        self._pd = None
        # Set while an engine shutdown has not completed cleanly.
        self._unclean_shutdown = False

    @classmethod
    def check_lib(cls):
        return check_dependency_available("tensorrt_llm", "tensorrt-llm")

    @classmethod
    def match_json(cls, llm_family, llm_spec, quantization):
        if sys.platform != "linux":
            return False, "TRT-LLM requires Linux and NVIDIA CUDA GPUs"
        return match_model(llm_family, llm_spec, quantization)

    def load(self):
        from .compat import (
            configure_decode_graphs,
            prepare_runtime,
            validate_runtime_version,
        )

        config = dict(self._model_config)
        # Mixed deployments can disable Xinference weight retention for all
        # replicas. Neither TRT's engine nor Xavier accepts this platform flag.
        if "enable_weight_cache" in config:
            from ..weight_cache import parse_weight_cache_option

            if parse_weight_cache_option(config.pop("enable_weight_cache")):
                raise ValueError("enable_weight_cache requires vLLM or SGLang")
        connector = config.get("kv_connector_config")
        if connector is not None:
            if (
                config.get("_xavier_cache_config") is not None
                or config.get("_nixl_config") is not None
            ):
                raise ValueError(
                    "TRT-LLM manages kv_connector_config for Xavier and P/D. "
                    "Omit the explicit setting."
                )
            if isinstance(connector, str):
                try:
                    connector = json.loads(connector)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "kv_connector_config must be a JSON object"
                    ) from exc
            if not isinstance(connector, dict):
                raise ValueError("kv_connector_config must be a JSON object")
            # Forward the connector settings to TRT-LLM. For lmcache-mp with
            # LMCache 0.5.6 or 0.5.8, use the V1 KV pool for CUDA IPC and a
            # server with the fix for registering fused cross-layer tensors.
            config["kv_connector_config"] = connector

        runtime_version = importlib.metadata.version("tensorrt-llm")
        validate_runtime_version(config, runtime_version)
        from tensorrt_llm import LLM as Engine

        self._apply_draft_model(config)
        for name in ("address", "shard", "driver_info"):
            config.pop(name, None)
        if config.pop("n_worker", 1) != 1:
            raise ValueError("TRT-LLM currently requires one worker per replica")
        from .compat import supports_tensor_parallel

        if "tensor_parallel_size" not in config and supports_tensor_parallel(
            runtime_version
        ):
            from ....utils import cuda_count

            # Like vLLM, shard over every GPU allocated to this replica.
            if (devices := cuda_count()) > 1:
                pipeline = config.get("pipeline_parallel_size", 1)
                if type(pipeline) is not int or pipeline < 1 or devices % pipeline:
                    raise ValueError(
                        "TRT-LLM pipeline stages must divide the allocated GPU count"
                    )
                config["tensor_parallel_size"] = devices // pipeline
        cache_config = config.pop("_xavier_cache_config", None)
        native_pd = config.pop("_nixl_config", None)
        if cache_config is not None and native_pd is not None:
            raise ValueError("Choose either TRT-LLM native or Xavier transport")
        if config.get("speculative_config") is not None and (
            cache_config is not None or native_pd is not None
        ):
            raise ValueError(
                "TRT-LLM speculative decoding requires ordinary replicas "
                "without Xavier or P/D"
            )
        self._enable_thinking = config.pop("enable_thinking", True)
        reasoning = config.pop("reasoning_content", False)
        self.prepare_parse_reasoning_content(reasoning, self._enable_thinking)
        if config.get("max_seq_len") is None:
            config["max_seq_len"] = self.model_family.context_length
        self._context_length = validate_context_length(config["max_seq_len"])
        if config.get("backend", "pytorch") != "pytorch":
            raise ValueError("The TRT-LLM adapter requires the PyTorch backend")
        if "_mpi_session" in config or "mpi_session" in config:
            raise ValueError("The TRT-LLM MPI session is managed by Xinference")
        config["backend"] = "pytorch"
        try:
            parameters = inspect.signature(
                getattr(Engine, "generate_async", None)
            ).parameters
        except (TypeError, ValueError):
            parameters = {}
        native_priority = "priority" in parameters
        if native_priority:
            scheduler = config.get("scheduler_config") or {}
            if isinstance(scheduler, str):
                scheduler = json.loads(scheduler)
            if not isinstance(scheduler, dict):
                raise ValueError("scheduler_config must be a JSON object")
            config["scheduler_config"] = dict(scheduler)
            config["scheduler_config"].setdefault("waiting_queue_policy", "priority")
        pd_contract = None
        if native_pd is not None:
            from .pd import configure_native

            pd_contract = configure_native(self.model_path, config, native_pd)
        if cache_config is not None:
            from .xavier import configure_xavier

            configure_xavier(
                self.model_path, config, cache_config, engine_version=runtime_version
            )
            self._cache_enabled = True
            self._xavier_cache_config = cache_config
        elif native_pd is None and connector is None:
            configure_decode_graphs(config, runtime_version)
        try:
            prepare_runtime(config, engine_version=runtime_version)
            if isinstance(config.get("speculative_config"), dict):
                from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

                speculation = config["speculative_config"]
                decoding_type = speculation.get("decoding_type")
                try:
                    config["speculative_config"] = DecodingBaseConfig.from_dict(
                        speculation
                    )
                except (TypeError, ValueError, KeyError) as exc:
                    if decoding_type == "DraftTarget":
                        raise ValueError(
                            "The installed TRT-LLM version does not support this Draft/Target configuration"
                        ) from exc
                    raise
            self._engine = Engine(model=self.model_path, **config)
            self.supports_native_request_priority = native_priority
            # External connectors may use unsalted keys. P/D also owns the
            # native salt for handoff identity. Never discard a caller's salt.
            self.supports_cache_salt = (
                "cache_salt" in parameters
                and connector is None
                and native_pd is None
                and cache_config is None
            )
            self._priority_waiting_queue_policy = (
                config.get("scheduler_config") or {}
            ).get("waiting_queue_policy", "fcfs")
            self._tokenizer = self._engine.tokenizer
            self._prompts = PromptExecutor()
            tokenizer = getattr(self._tokenizer, "tokenizer", self._tokenizer)
            self._special_tokens = frozenset(
                getattr(tokenizer, "all_special_tokens", ()) or ()
            )
            role = (native_pd or cache_config or {}).get("role")
            if role is not None:
                from .pd import TRTLLMPD

                self._pd = TRTLLMPD(
                    role,
                    "nixl" if native_pd is not None else "xavier",
                    pd_contract,
                    engine_version=runtime_version,
                )
                self._pd.bind_engine(self._engine)
        except BaseException:
            self.stop()
            raise

    def get_runtime_context_length(self) -> Optional[int]:
        from ..context_length import normalize_runtime_positive_int

        adapter_limit = super().get_runtime_context_length()
        engine_limit = normalize_runtime_positive_int(
            getattr(getattr(self._engine, "args", None), "max_seq_len", None)
        )
        limits = [limit for limit in (adapter_limit, engine_limit) if limit is not None]
        return min(limits) if limits else None

    def _apply_draft_model(self, config: dict) -> None:
        """Consume common launch options before calling TRT's Python API."""
        draft = config.pop("draft_model_path", None)
        depth = config.pop("num_speculative_tokens", None)
        if isinstance(config.get("speculative_config"), str):
            try:
                parsed = json.loads(config["speculative_config"])
            except json.JSONDecodeError as exc:
                raise ValueError("speculative_config must be a JSON object") from exc
            if not isinstance(parsed, dict):
                raise ValueError("speculative_config must be a JSON object")
            config["speculative_config"] = parsed
        if config.get("speculative_config") is not None:
            if draft is not None or depth is not None:
                logger.warning(
                    "Ignoring draft_model_path and num_speculative_tokens: "
                    "speculative_config was set explicitly"
                )
            # TRT's config parser pops decoding_type; never mutate launch state.
            if isinstance(config["speculative_config"], dict):
                config["speculative_config"] = deepcopy(config["speculative_config"])
        elif draft:
            config["speculative_config"] = {
                "decoding_type": "DraftTarget",
                "speculative_model": draft,
                "max_draft_len": parse_num_speculative_tokens(depth) or 3,
            }
        elif parse_num_speculative_tokens(depth) is not None:
            raise ValueError(
                "num_speculative_tokens requires draft_model_path or speculative_config"
            )
        if config.get("speculative_config") is not None:
            config.setdefault("disable_overlap_scheduler", True)

    def stop(self):
        self._cancel_retirement_tasks()
        if self._prompts is not None:
            self._prompts.close()
        if self._pd is not None:
            try:
                self._pd.close()
            except Exception:
                logger.warning("Could not close TRT-LLM P/D handoffs", exc_info=True)
        for request in list(self._requests.values()):
            try:
                request.abort()
            except Exception:
                logger.warning(
                    "Could not abort TRT-LLM request during shutdown", exc_info=True
                )
        if self._cache_enabled:
            from .gpu import close_service

            # Stop the importer before freeing C++ memory. If stopping fails,
            # retain the owning engine so live DMA cannot access freed slots.
            close_service()
        # Read pins may be released only once no rank can still copy from the
        # pinned slots: after a clean shutdown, or when no engine ran. A failed
        # shutdown is remembered, since actor teardown calls stop() again.
        stopped = self._engine is None and not getattr(self, "_unclean_shutdown", False)
        try:
            if self._engine is not None:
                self._unclean_shutdown = True
                self._engine.shutdown()
                self._unclean_shutdown = False
                stopped = True
                if self._pd is not None:
                    self._pd.engine_stopped()
        finally:
            self._requests.clear()
            self._engine = None
            self._control_profile_engine = None
            if self._cache_enabled:
                connector = sys.modules.get("xinference.model.llm.trt_llm.connector")
                if connector is not None:
                    connector.close_clients(release_pins=stopped)
                config = getattr(self, "_xavier_cache_config", None) or {}
                if config.get("owner") and stopped:
                    from .xavier import release_owner

                    # Ranks may exit without closing their clients.
                    release_owner(config)
                elif config.get("owner"):
                    logger.warning(
                        "TRT-LLM did not shut down cleanly; keeping Xavier read "
                        "pins, as a rank may still read the pinned pages"
                    )

    async def release_pd_request(self, request_id: str) -> None:
        if self._pd is not None:
            await self._pd.release(request_id)

    async def abort_request(self, request_id: str) -> str:
        if self._prompts is not None and self._prompts.abort(request_id):
            return "DONE"
        if self._prefill is not None and self._prefill.abort(request_id):
            return "DONE"
        request = self._requests.get(request_id)
        if request is None:
            return "NO_OP"
        request.abort()
        return "DONE"

    def supports_agent_cache_lifecycle(self) -> bool:
        config = getattr(self, "_xavier_cache_config", None)
        return bool(self._engine is not None and config and not config.get("role"))

    @staticmethod
    def _validate_sampling(config: dict) -> None:
        for name in ("tools", "response_format", "prompt_logprobs", "echo"):
            if config.get(name):
                raise ValueError(
                    f"TRT-LLM does not support {name} through this adapter"
                )
        if config.get("logprobs") is not None and config["logprobs"] is not False:
            raise ValueError("TRT-LLM does not support logprobs through this adapter")
        if config.get("n", 1) != 1:
            raise ValueError("TRT-LLM currently requires n=1")
        maximum = config.get("max_tokens")
        if maximum is not None and (type(maximum) is not int or maximum <= 0):
            raise ValueError("max_tokens must be a positive integer")

    def _sampling_params(self, prompt: str, config: dict):
        from tensorrt_llm import SamplingParams

        tokens = self._tokenizer.encode(prompt, add_special_tokens=False)
        remaining = self._context_length - len(tokens)
        if remaining <= 0:
            raise ContextLengthExceeded("The prompt leaves no room for output tokens")
        maximum = config.get("max_tokens", XINFERENCE_MAX_TOKENS)
        options = {
            name: config[name]
            for name in (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "seed",
                "repetition_penalty",
                "presence_penalty",
                "frequency_penalty",
                "ignore_eos",
                "skip_special_tokens",
            )
            if name in config
        }
        options.update(
            max_tokens=min(maximum, remaining) if maximum is not None else remaining,
            stop=config.get("stop", self.model_family.stop),
            stop_token_ids=config.get(
                "stop_token_ids", self.model_family.stop_token_ids
            ),
        )
        if type(options["stop_token_ids"]) is int:
            options["stop_token_ids"] = [options["stop_token_ids"]]
        elif isinstance(options["stop_token_ids"], list):
            # TRT's SamplingParams._setup can append generation-config EOS IDs.
            options["stop_token_ids"] = options["stop_token_ids"].copy()
        if self.reasoning_parser is not None:
            options.setdefault("skip_special_tokens", False)
        return tokens, SamplingParams(**options)

    def _needs_streaming_stop(self, params) -> bool:
        # TRT also matches stop strings in decoded text. A match inside a token
        # can end a streaming request before the engine reaches max_tokens.
        stop = params.stop
        if not stop:
            return False
        # ignore_eos disables native stop words, even for special tokens.
        if params.ignore_eos and not params.skip_special_tokens:
            return True
        stops = [stop] if isinstance(stop, str) else stop
        return any(value not in self._special_tokens for value in stops)

    def _nonstream_text(self, choice, params) -> str:
        # A length limit can split a UTF-8 character. Full decode appends a
        # replacement character where TRT's incremental decoder holds the bytes.
        if choice.text.endswith("\ufffd") and choice.finish_reason == "length":
            decode = getattr(self._tokenizer, "decode_incrementally", None)
            if decode is not None:
                text, _ = decode(
                    choice.token_ids,
                    flush=True,
                    skip_special_tokens=params.skip_special_tokens,
                    stream_interval=self._model_config.get("stream_interval", 1),
                )
                return text
        return choice.text

    @staticmethod
    def _usage(output) -> CompletionUsage:
        prompt = len(output.prompt_token_ids)
        generated = sum(len(choice.token_ids) for choice in output.outputs)
        usage = CompletionUsage(
            prompt_tokens=prompt,
            completion_tokens=generated,
            total_tokens=prompt + generated,
        )
        # TRT reports reused prompt tokens, including connector imports.
        cached = getattr(output, "cached_tokens", None)
        if type(cached) is int:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        return usage

    async def async_generate(
        self,
        prompt: str,
        generate_config: Optional[dict] = None,
        request_id: Optional[str] = None,
    ) -> Union[Completion, AsyncGenerator[CompletionChunk, None]]:
        return await self._generate(prompt, dict(generate_config or {}), request_id)

    def _prepare_input(self, prompt: Union[str, Callable[[], str]], config: dict):
        from ..xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag

        tokens, params = self._sampling_params(
            prompt() if callable(prompt) else prompt, config
        )
        session = config.get(CACHE_SESSION_ARG)
        if (
            not isinstance(session, CacheSessionTag)
            or not self.supports_agent_cache_lifecycle()
        ):
            return tokens, params, None

        from ..xavier.contract import KVCacheContract, build_prefix_keys
        from ..xavier.prefix import prefix_keys

        cache = self._xavier_cache_config
        contract = KVCacheContract.from_dict(cache["contract"])
        keys = (
            prefix_keys(tokens, contract.block_size)
            if cache.get("shared_prefix")
            else [key.digest for key in build_prefix_keys(contract, tokens)]
        )
        return tokens, params, (cache, session, keys)

    async def _generate(
        self,
        prompt: Union[str, Callable[[], str]],
        config: dict,
        request_id: Optional[str],
    ) -> Union[Completion, AsyncGenerator[CompletionChunk, None]]:
        if "priority" in config and not self.supports_native_request_priority:
            raise ValueError(TRT_PRIORITY_VERSION)
        priority = validate_request_priority(config.pop("priority", 0))
        request_options: Dict[str, Any] = {}
        if self.supports_native_request_priority:
            if priority and not self.supports_chat_priority():
                raise ValueError(TRT_PRIORITY_DISABLED)
            request_options["priority"] = to_trt_request_priority(priority)
        salt = validate_cache_salt(config.pop("cache_salt", None))
        if salt is not None:
            if not self.supports_cache_salt:
                raise ValueError(
                    "TRT-LLM cache_salt is not supported by this configuration"
                )
            request_options["cache_salt"] = salt
        self._validate_sampling(config)
        request_id = request_id or str(uuid.uuid4())
        # A lazy or suspended stream can outlive the engine that prepared it.
        engine, pd = self._engine, self._pd

        def check_engine():
            if self._engine is not engine or engine is None:
                raise RuntimeError("TRT-LLM engine changed before request submission")

        if callable(prompt) or len(prompt) >= OFFLOAD_CHARS:
            if self._prompts is None:
                raise RuntimeError("TRT-LLM model is not loaded")
            if self._has_native_request(request_id):
                raise ValueError("A TRT-LLM request with this ID is already active")
            tokens, params, binding = await self._prompts.run(
                request_id, self._prepare_input, prompt, config
            )
        else:
            tokens, params, binding = self._prepare_input(prompt, config)
        if binding is not None:
            from ..xavier.cache_lifecycle import bind_cache_session

            await bind_cache_session(*binding)
        created = int(time.time())
        pd_state = None
        streaming = bool(config.get("stream"))
        native_streaming = (
            streaming or pd is not None or self._needs_streaming_stop(params)
        )
        prefill = pd is not None and pd.role == "prefill"
        if prefill and streaming:
            raise ValueError("TRT-LLM prefill requires a non-streaming P/D request")
        if pd is not None:
            check_engine()
            pd_state = await pd.prepare(
                request_id, tokens, config.get("_pd_kv_transfer_params")
            )
            if prefill:
                params.max_tokens = 1
        elif config.get("_pd_kv_transfer_params") is not None:
            raise ValueError("TRT-LLM remote prefill requires explicit P/D roles")

        def start():
            check_engine()
            if self._has_native_request(request_id):
                raise ValueError("A TRT-LLM request with this ID is already active")
            request = (
                pd.submit(engine, tokens, params, pd_state, **request_options)
                if pd is not None
                else engine.generate_async(
                    tokens, params, streaming=native_streaming, **request_options
                )
            )
            self._requests[request_id] = request
            return request

        def finish(request):
            try:
                if self._engine is engine and not request.finished:
                    request.abort()
            except Exception:
                logger.warning(
                    "Could not abort TRT-LLM request during cleanup", exc_info=True
                )
            finally:
                retiring = self.__dict__.get("_retiring_requests")
                if (
                    self._engine is engine
                    and retiring is not None
                    and not request.finished
                ):
                    retiring[request_id] = request
                    task = asyncio.create_task(
                        self._consume_retiring_request(request_id, request)
                    )
                    self._retirement_tasks.add(task)
                    task.add_done_callback(self._retirement_tasks.discard)
                if self._requests.get(request_id) is request:
                    self._requests.pop(request_id, None)
                if pd is not None and pd.backend == "xavier":
                    from .pd import forget_request

                    forget_request(request)

        owns_prepared_state = (
            pd_state is not None and pd is not None and pd.backend == "xavier"
        )

        diagnostics = inference_diagnostics.current_chat.get()

        admission = self._admit_prefill(request_id, len(tokens), salt)

        async def native_chunks(request, observe):
            first = True
            async for output in request:
                if first and (
                    getattr(output, "finished", False)
                    or any(
                        c.text_diff or len(getattr(c, "token_ids", ()))
                        for c in output.outputs
                    )
                ):
                    observe(len(tokens), getattr(output, "cached_tokens", None))
                    first = False
                if pd is not None:
                    pd.check_import(pd_state)
                chunk = CompletionChunk(
                    id=request_id,
                    object="text_completion",
                    created=created,
                    model=self.model_uid,
                    choices=[
                        dict(
                            text=choice.text_diff,
                            index=choice.index,
                            logprobs=None,
                            finish_reason=choice.finish_reason,
                        )
                        for choice in output.outputs
                    ],
                )
                # The shared chat parser consumes text only before finish.
                # A native terminal result may still contain generated text.
                if any(
                    c["text"] and c["finish_reason"] is not None
                    for c in chunk["choices"]
                ):
                    yield {
                        **chunk,
                        "choices": [
                            {**c, "finish_reason": None} for c in chunk["choices"]
                        ],
                    }
                    chunk["choices"] = [{**c, "text": ""} for c in chunk["choices"]]
                yield chunk

        async def stream():
            async with admission as observe:
                request = None
                try:
                    if owns_prepared_state:
                        yield None  # Enter cleanup before transferring this stream.
                    request = start()
                    chunks = native_chunks(request, observe)
                    empty = getattr(getattr(request, "aqueue", None), "empty", None)
                    if (
                        pd is None
                        and callable(empty)
                        and not (
                            self.reasoning_parser
                            and self.reasoning_parser.check_content_parser()
                        )
                    ):
                        chunks = coalesce_text(chunks, empty)
                    async for chunk in chunks:
                        yield chunk
                    if (config.get("stream_options") or {}).get("include_usage"):
                        yield CompletionChunk(
                            id=request_id,
                            object="text_completion",
                            created=created,
                            model=self.model_uid,
                            choices=[],
                            usage=self._usage(request),
                        )
                    elif diagnostics is not None:
                        try:
                            diagnostics.usage(self._usage(request))
                        except Exception:
                            logger.debug("Skipped TRT-LLM usage diagnostics")
                finally:
                    if request is not None:
                        finish(request)
                    if pd is not None:
                        await pd.release(request_id)

        if streaming:
            result_stream = stream()
            if owns_prepared_state:
                await anext(result_stream)
            return result_stream
        async with admission as observe:
            request = None
            published = False
            try:
                request = start()
                output = await request
                observe(
                    len(tokens), getattr(output, "cached_tokens", None), timed=False
                )
                if pd is not None:
                    pd.check_import(pd_state)
                result = Completion(
                    id=request_id,
                    object="text_completion",
                    created=created,
                    model=self.model_uid,
                    usage=self._usage(output),
                    choices=[
                        dict(
                            text=(
                                choice.text
                                if native_streaming
                                else self._nonstream_text(choice, params)
                            ),
                            index=choice.index,
                            logprobs=None,
                            finish_reason=choice.finish_reason,
                        )
                        for choice in output.outputs
                    ],
                )
                if prefill:
                    cast(Dict[str, Any], result)["_pd_kv_transfer_params"] = (
                        await pd.publish(request_id, tokens, output)
                    )
                    published = True
                return result
            finally:
                if request is not None:
                    finish(request)
                if pd is not None and (not prefill or not published):
                    await pd.release(request_id)

    async def async_chat(self, messages, generate_config=None, request_id=None):
        config = dict(generate_config or {})
        if config.get("tools"):
            raise ValueError(
                "TRT-LLM tool calling is not supported by this adapter yet"
            )
        size = 0
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if (
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                    ):
                        raise ValueError(
                            "TRT-LLM currently requires plain text messages"
                        )
                    size += len(part["text"]) + 1
            elif isinstance(content, str):
                size += len(content)
            elif content is not None:
                raise ValueError("TRT-LLM currently requires plain text messages")
        if config.get("chat_template_kwargs") is None:
            config.pop("chat_template_kwargs", None)
        context = (
            self._get_chat_template_kwargs_from_generate_config(
                config, self.reasoning_parser
            )
            or {}
        )
        context.setdefault("enable_thinking", self._enable_thinking)

        def render() -> str:
            return self.get_full_context(
                [dict(message) for message in messages],
                self.model_family.chat_template,
                tokenizer=self._tokenizer,
                **context,
            )

        # Render and encode a long conversation in one worker dispatch. Even a
        # short conversation can expand into a long prompt after rendering.
        large = size >= OFFLOAD_CHARS or len(messages) >= OFFLOAD_MESSAGES
        result = await self._generate(render if large else render(), config, request_id)
        if config.get("stream"):
            chunks = self._async_to_chat_completion_chunks(
                result, self.reasoning_parser, context
            )
            if self._pd is not None and self._pd.backend == "xavier":

                async def owned_chat():
                    try:
                        yield None
                        async for chunk in chunks:
                            yield chunk
                    finally:
                        try:
                            await chunks.aclose()
                        finally:
                            await result.aclose()

                owned = owned_chat()
                await anext(owned)
                return owned
            return chunks
        token = chat_context_var.set(context)
        try:
            response = self._to_chat_completion(result, self.reasoning_parser)
            if "_pd_kv_transfer_params" in result:
                response["_pd_kv_transfer_params"] = result["_pd_kv_transfer_params"]
            return response
        finally:
            chat_context_var.reset(token)
