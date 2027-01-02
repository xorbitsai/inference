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
import concurrent.futures
import glob
import itertools
import logging
import os
import queue
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, cast
from urllib.parse import urlsplit, urlunsplit

from packaging import version

from .... import inference_diagnostics
from ....constants import XINFERENCE_MAX_TOKENS
from ....core.replica_load import BacklogTimer, EngineLoad, RuntimeLoad
from ....types import (
    ChatCompletion,
    ChatCompletionChunk,
    Completion,
    CompletionChoice,
    CompletionChunk,
)
from ....utils import dependency_import_guard
from ..._llamacpp import configure_gpu_layers, context_length_error
from ...utils import check_dependency_available, virtual_env_allows_missing_engine
from ..core import LLM, chat_context_var, get_model_speculative_tokens_default
from ..llm_family import LLMFamilyV2, LLMSpecV1
from ..qwen4 import QWEN4_MOE_ARCHITECTURE
from ..utils import ChatModelMixin, normalize_response_format, normalize_stop_sequences

logger = logging.getLogger(__name__)

MINICPMV47_MIN_XLLAMACPP_VERSION = "2026.10.11870"
HY_MT3_MOE_MIN_XLLAMACPP_VERSION = "2026.10.11870"
QWEN4_MIN_XLLAMACPP_VERSION = "2026.12.13007"


def _runtime_version_error(
    model_family: LLMFamilyV2, *, allow_virtual_env: bool = False
) -> Optional[str]:
    architectures = getattr(model_family, "architectures", None) or []
    if "HYV4VLForConditionalGeneration" in architectures:
        model_name = "Hy4"
        minimum_version = "2026.12.13499"
    elif QWEN4_MOE_ARCHITECTURE in architectures:
        model_name = "Qwen4"
        minimum_version = QWEN4_MIN_XLLAMACPP_VERSION
    elif "MiniCPMV4_7ForConditionalGeneration" in architectures:
        model_name = "MiniCPM-V-4.7"
        minimum_version = MINICPMV47_MIN_XLLAMACPP_VERSION
    elif getattr(model_family, "model_name", None) == "Hy-MT3-30B-A3B":
        model_name = "Hy-MT3-30B-A3B"
        minimum_version = HY_MT3_MOE_MIN_XLLAMACPP_VERSION
    else:
        return None
    if allow_virtual_env and virtual_env_allows_missing_engine():
        return None
    try:
        from xllamacpp import __version__ as installed
    except (ImportError, OSError):
        installed = None
    if installed is not None:
        try:
            if version.parse(installed) >= version.parse(minimum_version):
                return None
        except (version.InvalidVersion, TypeError):
            pass
    return (
        f"{model_name} requires xllamacpp >= {minimum_version}; "
        f"found {installed or 'not installed'}"
    )


def _owned_native_stream(
    iterator: Iterator, task: concurrent.futures.Future
) -> Iterator:
    """Retain a native slot until its callback worker has actually finished."""

    def owned():
        try:
            yield None  # Establish cleanup even before the first client read.
            yield from iterator
        finally:
            try:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
            finally:
                task.result()

    result = owned()
    next(result)
    return result


def _schema_to_grammar(schema: Dict[str, Any]) -> Optional[str]:
    try:
        import xllamacpp
    except Exception as e:  # pragma: no cover - optional dependency
        logger.warning("json_schema provided but xllamacpp missing: %s", e)
        return None
    try:
        return xllamacpp.json_schema_to_grammar(schema)  # type: ignore[attr-defined]
    except Exception as e:  # pragma: no cover - conversion failure
        logger.warning("Failed to convert json_schema to grammar for xllamacpp: %s", e)
        return None


def _apply_response_format(generate_config: Dict[str, Any]) -> None:
    normalized = normalize_response_format(generate_config.get("response_format"))
    if normalized and normalized.get("type") == "json_object":
        # llama-server's chat parser constrains json_object output itself.
        return
    generate_config.pop("response_format", None)
    if not normalized or normalized.get("type") != "json_schema":
        return
    schema_dict = normalized.get("schema_dict")
    if not schema_dict:
        return
    grammar = _schema_to_grammar(schema_dict)
    if grammar:
        # xllamacpp rejects configs containing both json_schema and grammar
        generate_config.pop("json_schema", None)
        generate_config["grammar"] = grammar
    else:
        generate_config.setdefault("json_schema", schema_dict)


class _Done:
    pass


class _Error:
    def __init__(self, msg):
        self.msg = msg


def _error_message(msg: Any) -> str:
    if isinstance(msg, dict):
        for key in ("message", "msg", "error"):
            value = msg.get(key)
            if value:
                return _error_message(value)
    return str(msg)


def _request_error(msg: Any) -> Exception:
    return context_length_error(msg) or Exception(_error_message(msg))


def _get_error_payload(response: Any) -> Optional[Any]:
    if not isinstance(response, dict):
        return None
    if response.get("error"):
        return response["error"]
    if response.get("code"):
        return response
    return None


def _normalize_max_tokens(generate_config: Dict[str, Any]) -> None:
    if generate_config.get("max_tokens") is not None:
        return
    if XINFERENCE_MAX_TOKENS is not None:
        generate_config["max_tokens"] = XINFERENCE_MAX_TOKENS
    else:
        generate_config.pop("max_tokens", None)


def _map_repetition_penalty(generate_config: Dict[str, Any]) -> None:
    # llama-server reads ``repeat_penalty`` and silently ignores the
    # ``repetition_penalty`` name used by the Xinference API and other engines.
    if "repetition_penalty" in generate_config:
        penalty = generate_config.pop("repetition_penalty")
        generate_config.setdefault("repeat_penalty", penalty)


def _has_server_reasoning(response: Any) -> bool:
    """Whether llama-server already put the thinking in ``reasoning_content``.

    With its default ``reasoning_format`` (deepseek), llama-server strips the
    think block from ``content``. Re-parsing that content as raw model output
    would treat the answer as unfinished reasoning.
    """
    if not isinstance(response, dict):
        return False
    for choice in response.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        part = choice.get("message") or choice.get("delta")
        if isinstance(part, dict) and part.get("reasoning_content"):
            return True
    return False


class _ServerReasoningGuard:
    """One request's view of the reasoning parser that turns itself off once
    llama-server sends ``reasoning_content``.

    llama-server does not promise that reasoning arrives before the answer.
    If answer text comes first, the parser starts in the usual way. From the
    first chunk with ``reasoning_content`` on, the server's split is kept as
    is. Text that was already streamed cannot be relabelled.
    """

    def __init__(self, parser: Any):
        self._parser = parser
        self.server_split = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parser, name)

    def check_content_parser(self) -> bool:
        return not self.server_split and self._parser.check_content_parser()

    def prepare_reasoning_content_sync(self, chunks: Iterator[Any]) -> Iterator[Any]:
        # Once the server splits reasoning, stop synthesizing start tags too.
        boundary = []

        def raw_chunks() -> Iterator[Any]:
            for chunk in chunks:
                if self.server_split:
                    boundary.append(chunk)
                    break
                yield chunk

        yield from self._parser.prepare_reasoning_content_sync(raw_chunks())
        yield from boundary
        yield from chunks

    def watch(self, chunks: Iterator[Any]) -> Iterator[Any]:
        for chunk in chunks:
            if not self.server_split and _has_server_reasoning(chunk):
                self.server_split = True
            yield chunk


def _first_stream_field(chunk: Any) -> Optional[str]:
    """The first field of a streamed delta that settles how to parse the rest.

    Whitespace-only text does not count, since it does not show whether
    llama-server split the thinking out. A tool call ends the wait, so its
    arguments keep streaming as they arrive.
    """
    if not isinstance(chunk, dict):
        return None
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if not isinstance(delta, dict):
            continue
        for field in ("reasoning_content", "content"):
            text = delta.get(field)
            if isinstance(text, str) and text.strip():
                return field
        if delta.get("tool_calls"):
            return "tool_calls"
    return None


def _is_tool_call_arguments_parse_error(msg: Any) -> bool:
    return "Failed to parse tool call arguments as JSON" in _error_message(msg)


def _make_stream_stop_chunk(
    chunk: CompletionChunk, fallback_model: str
) -> ChatCompletionChunk:
    return {
        "id": str(chunk.get("id") or f"chatcmpl-{uuid.uuid4()}"),
        "model": str(chunk.get("model") or fallback_model),
        "created": int(chunk.get("created") or time.time()),
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }


def _prepare_stop_sequences(generate_config: Dict[str, Any]) -> List[str]:
    stop = generate_config.get("stop")
    stop_sequences = normalize_stop_sequences(stop)
    if isinstance(stop, (str, list)):
        if stop_sequences:
            generate_config["stop"] = stop if isinstance(stop, str) else stop_sequences
        else:
            generate_config.pop("stop", None)
    return stop_sequences


def _annotate_stop_sequence(
    response: Dict[str, Any],
    stop_sequences: Any,
    matched_stop_sequence: Optional[str] = None,
) -> Optional[str]:
    """Annotate a stop choice and carry early stream metadata forward."""
    normalized_stops = normalize_stop_sequences(stop_sequences)
    if not normalized_stops:
        return matched_stop_sequence

    verbose = response.pop("__verbose", None)
    candidates: List[Any] = []
    if isinstance(verbose, dict):
        candidates.append(verbose.get("stopping_word"))
    candidates.extend(
        response.get(key) for key in ("stopping_word", "stop_sequence", "stop")
    )
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if isinstance(choice, dict):
        candidates.extend(
            choice.get(key) for key in ("stop_sequence", "stopping_word", "stop")
        )

    for candidate in candidates:
        if isinstance(candidate, str) and candidate in normalized_stops:
            matched_stop_sequence = candidate
            break

    if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
        return matched_stop_sequence
    if choice.get("stop_sequence") is not None:
        return matched_stop_sequence
    if matched_stop_sequence is not None:
        choice["stop_sequence"] = matched_stop_sequence
        return matched_stop_sequence

    text = choice.get("text")
    if not isinstance(text, str):
        message = choice.get("message")
        text = message.get("content") if isinstance(message, dict) else None
    if isinstance(text, str):
        matches = [
            (text.find(stop), stop) for stop in normalized_stops if text.find(stop) >= 0
        ]
        if matches:
            matched_stop_sequence = min(matches)[1]
            choice["stop_sequence"] = matched_stop_sequence
    return matched_stop_sequence


class XllamaCppModel(LLM, ChatModelMixin):
    replica_autoscaling = "native"
    allow_batch = True
    support_draft_model = True

    def enable_engine_load_reporting(self) -> None:
        self._native_jobs: set[concurrent.futures.Future] = set()
        self._executor_backlog = BacklogTimer()

    def _submit_generation(self, fn) -> concurrent.futures.Future:
        assert self._executor is not None
        task = self._executor.submit(fn)
        jobs = getattr(self, "_native_jobs", None)
        if jobs is not None:
            jobs.add(task)
            task.add_done_callback(jobs.discard)
        return task

    def _executor_counts(self) -> Tuple[int, int]:
        # Executor-queued requests have not reached llama.cpp. Running
        # callbacks can still be queued in the server's native scheduler.
        waiting = running = 0
        for job in self._native_jobs.copy():
            if job.running():
                running += 1
            elif not job.done():
                waiting += 1
        return waiting, running

    def runtime_load(self) -> Optional[RuntimeLoad]:
        if not hasattr(self, "_native_jobs") or self._llm is None:
            return None
        return RuntimeLoad("llama_cpp_executor", *self._executor_counts())

    def get_engine_load(self) -> Optional[EngineLoad]:
        if self._llm is None:
            return None
        waiting, running = self._executor_counts()
        now = time.monotonic()
        self._executor_backlog.update(waiting, now)
        return EngineLoad(waiting, self._executor_backlog.age(now), running)

    def get_request_priority_capacity(
        self, generate_config: Optional[Dict] = None
    ) -> int:
        return self._request_priority_capacity

    def __init__(
        self,
        model_uid: str,
        model_family: "LLMFamilyV2",
        model_path: str,
        llamacpp_model_config: Optional[dict] = None,
    ):
        super().__init__(model_uid, model_family, model_path)  # type: ignore[call-arg]
        self._llamacpp_model_config = self._sanitize_model_config(llamacpp_model_config)
        self._llm = None
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    # Engine-neutral speculative options: read, never forwarded. The dotted-key
    # loop has to skip them rather than pop them — CommonParams has no such
    # attributes, so passing them through logs a failure for each on every
    # speculative launch, while removing them would lose the drafter on the
    # load retry, which reuses this instance and its config.
    DRAFT_OPTION_KEYS = ("draft_model_path", "num_speculative_tokens")
    # Which passthrough keys mean "the user is choosing the speculative mode
    # themselves". Tuning knobs like speculative.draft.n_min are not selectors
    # and must not disable the drafter.
    SPECULATIVE_SELECTOR_KEYS = (
        "speculative.types",
        "speculative.draft.mparams.path",
    )

    def _draft_options(self) -> Tuple[Optional[str], Optional[Any]]:
        return (
            self._llamacpp_model_config.get("draft_model_path"),
            self._llamacpp_model_config.get("num_speculative_tokens"),
        )

    def _default_num_speculative_tokens(self, fallback: int) -> int:
        return get_model_speculative_tokens_default(
            getattr(self.model_family, "model_name", None),
            getattr(self.model_spec, "model_size_in_billions", None),
            fallback,
        )

    def _apply_draft_model(
        self, params, draft_model_path: Optional[str], num_speculative_tokens: Any
    ) -> None:
        """Point llama.cpp at the drafter for MTP speculative decoding.

        ``draft-mtp`` covers Gemma 4 style assistants, which are a separate
        model sharing the target's KV cache; llama.cpp learned that
        architecture (``gemma4-assistant``) in xllamacpp 2026.6.9713.
        """
        if not draft_model_path:
            return

        if any(
            key in self._llamacpp_model_config for key in self.SPECULATIVE_SELECTOR_KEYS
        ):
            # The user is driving llama.cpp's speculative decoding directly, and
            # the dotted-key loop has already applied it.
            logger.info(
                "Ignoring the drafter of %s, speculative params were set explicitly",
                self.model_uid,
            )
            return

        if os.path.isdir(draft_model_path):
            # the cache dir holds the single drafter file
            # recursive=True or ** collapses to a single level, which would miss
            # a drafter sitting directly in the directory
            ggufs = sorted(
                glob.glob(
                    os.path.join(draft_model_path, "**", "*.gguf"), recursive=True
                )
            )
            if not ggufs:
                raise ValueError(f"No gguf drafter found under {draft_model_path}")
            draft_model_path = ggufs[0]

        try:
            from xllamacpp import common_speculative_type
        except ImportError as exc:
            raise ImportError(
                "Speculative decoding needs a xllamacpp that knows the "
                "`gemma4-assistant` architecture (xllamacpp>=2026.6.9713). "
                f"Import failed: {type(exc).__name__}: {exc}"
            ) from exc
        mtp = getattr(
            common_speculative_type, "COMMON_SPECULATIVE_TYPE_DRAFT_MTP", None
        )
        if mtp is None:
            raise ValueError(
                "The installed xllamacpp has no MTP speculative implementation, "
                "upgrade to xllamacpp>=2026.6.9713"
            )

        params.speculative.types = [mtp]
        params.speculative.draft.mparams.path = draft_model_path
        from ..core import parse_num_speculative_tokens

        requested = parse_num_speculative_tokens(num_speculative_tokens)
        params.speculative.draft.n_max = (
            requested
            if requested is not None
            else self._default_num_speculative_tokens(params.speculative.draft.n_max)
        )
        logger.info(
            "Speculative decoding enabled for %s: draft-mtp with %s, n_max %s",
            self.model_uid,
            draft_model_path,
            params.speculative.draft.n_max,
        )

    def _sanitize_model_config(self, llamacpp_model_config: Optional[dict]) -> dict:
        if llamacpp_model_config is None:
            llamacpp_model_config = {}

        if self.model_family.context_length:
            llamacpp_model_config.setdefault("n_ctx", self.model_family.context_length)
        llamacpp_model_config.setdefault("use_mmap", False)
        llamacpp_model_config.setdefault("use_mlock", True)

        if (
            self.model_family.has_architecture("LlamaForCausalLM")
            and self.model_spec.model_size_in_billions == 70
        ):
            llamacpp_model_config["use_mlock"] = False
            llamacpp_model_config["n_gqa"] = 8

        if self._is_darwin_and_apple_silicon():
            llamacpp_model_config.setdefault("n_gpu_layers", -1)
        elif self._is_linux():
            llamacpp_model_config.setdefault("n_gpu_layers", -1)
        llamacpp_model_config.setdefault(
            "reasoning_content",
            self.model_family.has_architecture("HYV4VLForConditionalGeneration"),
        )

        return llamacpp_model_config

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("xllamacpp", "xllamacpp")
        if dep_check is not True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls, llm_family: LLMFamilyV2, llm_spec: LLMSpecV1, quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        runtime_error = _runtime_version_error(llm_family, allow_virtual_env=True)
        if runtime_error:
            return False, runtime_error
        if llm_spec.model_format not in ["ggufv2"]:
            return False, "llama.cpp engine only supports ggufv2 format"
        if (
            "chat" not in llm_family.model_ability
            and "generate" not in llm_family.model_ability
        ):
            return False, "llama.cpp engine requires chat or generate ability"
        return True

    @classmethod
    def validate_launch(cls, model_family: LLMFamilyV2) -> None:
        """Reject incompatible runtimes before downloading checkpoints."""
        runtime_error = _runtime_version_error(model_family, allow_virtual_env=True)
        if runtime_error:
            raise ValueError(runtime_error)

    def load(self):
        with dependency_import_guard("xllamacpp"):
            from xllamacpp import CommonParams, Server, __version__

            # Loading must validate the installed runtime even in virtualenv mode.
            runtime_error = _runtime_version_error(self.model_family)
            if runtime_error:
                raise RuntimeError(runtime_error)
            try:
                if version.parse(__version__) < version.parse("0.2.0"):
                    raise RuntimeError(
                        "Please update xllamacpp to >= 0.2.0 by `pip install -U xllamacpp`"
                    )
            except version.InvalidVersion:
                pass  # If the version parse failed, we just skip the version check.

        reasoning_content = self._llamacpp_model_config.pop("reasoning_content")
        enable_thinking = self._llamacpp_model_config.pop("enable_thinking", True)
        self.prepare_parse_reasoning_content(
            reasoning_content, enable_thinking=enable_thinking
        )
        self.prepare_parse_tool_calls()

        from ..gguf_model_metadata import resolve_gguf_model_path

        model_path = resolve_gguf_model_path(self.model_path, self.model_spec)

        multimodal_projector = self._llamacpp_model_config.get(
            "multimodal_projector", ""
        )
        if not multimodal_projector:
            mmproj = ""
        elif os.path.isabs(multimodal_projector):
            mmproj = multimodal_projector
        else:
            # A single-file --model-path keeps the projector alongside the file;
            # joining onto it directly would yield ".../model.gguf/mmproj". A cache
            # directory keeps the projector at its root, even when the model's
            # shards sit in a per-quantization subdirectory.
            projector_dir = (
                os.path.dirname(model_path)
                if os.path.isfile(self.model_path)
                else self.model_path
            )
            mmproj = os.path.join(projector_dir, multimodal_projector)

        try:
            params = CommonParams()
            # Compatible with xllamacpp changes
            try:
                params.model = model_path
            except Exception:
                params.model.path = model_path
            params.mmproj.path = mmproj
            if self.model_family.chat_template:
                params.chat_template = self.model_family.chat_template
            params.use_jinja = True
            # This is the default value, could be overwritten by _llamacpp_model_config
            params.n_parallel = min(8, os.cpu_count() or 1)
            draft_options = self._draft_options()
            for k, v in self._llamacpp_model_config.items():
                if k in self.DRAFT_OPTION_KEYS:
                    continue
                try:
                    if k == "rope_scaling_type" and isinstance(v, str):
                        from xllamacpp import llama_rope_scaling_type

                        v = getattr(
                            llama_rope_scaling_type,
                            "LLAMA_ROPE_SCALING_TYPE_" + v.upper(),
                        )
                    if "." in k:
                        parts = k.split(".")
                        sub_param = params
                        for p in parts[:-1]:
                            sub_param = getattr(sub_param, p)
                        setattr(sub_param, parts[-1], v)
                    else:
                        setattr(params, k, v)
                except Exception as e:
                    if k.startswith(("rope_", "yarn_")):
                        raise ValueError(f"Failed to apply RoPE parameter {k}") from e
                    logger.error("Failed to set the param %s = %s, error: %s", k, v, e)
            self._apply_draft_model(params, *draft_options)
            n_threads = self._llamacpp_model_config.get("n_threads", os.cpu_count())
            params.cpuparams.n_threads = n_threads
            params.cpuparams_batch.n_threads = n_threads
            configure_gpu_layers(params, model_path, [mmproj] if mmproj else [])

            self._llm = Server(params)
            callback_workers = max(10, n_threads)
            self._request_priority_capacity = max(
                1, min(params.n_parallel, callback_workers)
            )
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=callback_workers
            )
        except AssertionError:
            raise RuntimeError(f"Load model {self.model_family.model_name} failed")

    def get_runtime_context_length(self) -> Optional[int]:
        import requests

        from ..context_length import normalize_runtime_positive_int

        address = getattr(self._llm, "listening_address", None)
        if not address:
            return None
        url = urlsplit(address)
        # The server may listen on all interfaces; query its loopback address.
        if url.hostname in {"0.0.0.0", "::"}:
            host = "[::1]" if url.hostname == "::" else "127.0.0.1"
            url = url._replace(netloc=f"{host}:{url.port}")
        config = self._llamacpp_model_config
        prefix = config.get("api_prefix", "").strip("/")
        url = url._replace(path=f"/{prefix}/props" if prefix else "/props")
        keys = config.get("api_keys") or []
        headers = {"Authorization": f"Bearer {keys[0]}"} if keys else {}
        with requests.get(urlunsplit(url), headers=headers, timeout=2) as response:
            response.raise_for_status()
            settings = response.json().get("default_generation_settings", {})
            # This is the resolved per-slot value, including engine rounding;
            # the launch-time n_ctx is the total pool across parallel slots.
            return normalize_runtime_positive_int(settings.get("n_ctx"))

    def generate(
        self, prompt: str, generate_config: Optional[dict] = None
    ) -> Union[Completion, Iterator[CompletionChunk]]:
        generate_config = dict(generate_config or {})
        _normalize_max_tokens(generate_config)
        _map_repetition_penalty(generate_config)
        _apply_response_format(generate_config)
        stream = generate_config.get("stream", False)
        stop_sequences = _prepare_stop_sequences(generate_config)
        capture_stop_sequence = bool(stop_sequences)
        q: queue.Queue = queue.Queue()

        def _handle_completion():
            data = generate_config
            data.pop("stopping_criteria", None)
            data.pop("logits_processor", None)
            data.pop("suffix", None)
            data.pop("best_of", None)
            if capture_stop_sequence:
                data["verbose"] = True
            data.update(
                {
                    "prompt": prompt,
                    "stream": stream,
                    "model": self.model_uid,
                }
            )
            try:

                def _callback(res):
                    if type(res) is list:
                        for r in res:
                            error = _get_error_payload(r)
                            q.put(_Error(error) if error else r)
                    else:
                        error = _get_error_payload(res)
                        q.put(_Error(error) if error else res)

                self._llm.handle_completions(data, _callback)
            except Exception as ex:
                logger.exception("handle_completions failed: %s", ex)
                q.put(_Error(str(ex)))
            q.put(_Done)

        native_task = self._submit_generation(_handle_completion)

        if stream:
            matched_stop_sequence = None

            def _to_iterator():
                nonlocal matched_stop_sequence
                while (r := q.get()) is not _Done:
                    if type(r) is _Error:
                        raise _request_error(r.msg)
                    if isinstance(r, dict):
                        matched_stop_sequence = _annotate_stop_sequence(
                            r, stop_sequences, matched_stop_sequence
                        )
                    yield r

            return _owned_native_stream(_to_iterator(), native_task)
        else:
            r = q.get()
            native_task.result()
            if type(r) is _Error:
                raise _request_error(r.msg)
            if isinstance(r, dict):
                _annotate_stop_sequence(r, stop_sequences)
            return r

    def _normalize_disabled_thinking_reasoning_content(
        self, response: ChatCompletion, tools: List[dict]
    ) -> ChatCompletion:
        if self.reasoning_parser and self.reasoning_parser.check_content_parser():
            return response
        if response.get("object") != "chat.completion":
            return response
        choices = response.get("choices")
        if not choices:
            return response
        choice = choices[0]
        message = cast(Dict[str, Any], choice.get("message") or {})
        reasoning_content = message.get("reasoning_content")
        if not reasoning_content:
            return response
        if message.get("content") or message.get("tool_calls"):
            response_dict = cast(Dict[str, Any], response.copy())
            choices_dicts = [cast(Dict[str, Any], dict(item)) for item in choices]
            response_dict["choices"] = choices_dicts
            choice_dict = choices_dicts[0]
            message = dict(message)
            choice_dict["message"] = message
            message.pop("reasoning_content", None)
            return cast(ChatCompletion, response_dict)

        logger.warning(
            "xllamacpp returned visible output in reasoning_content while thinking "
            "is disabled; normalizing it as message content."
        )
        if not tools or not self.tool_parser:
            response_dict = cast(Dict[str, Any], response.copy())
            choices_dicts = [cast(Dict[str, Any], dict(item)) for item in choices]
            response_dict["choices"] = choices_dicts
            choice_dict = choices_dicts[0]
            message = dict(message)
            choice_dict["message"] = message
            message["content"] = reasoning_content
            message.pop("reasoning_content", None)
            return cast(ChatCompletion, response_dict)

        completion_choice = CompletionChoice(
            index=choice.get("index", 0),
            text=reasoning_content,
            logprobs=None,
            finish_reason=choice.get("finish_reason"),
        )
        completion = Completion(
            id=response.get("id") or f"cmpl-{uuid.uuid4()}",
            object="text_completion",
            created=response.get("created") or int(time.time()),
            model=response.get("model") or self.model_uid,
            choices=[completion_choice],
            usage=response["usage"],
        )
        return self._post_process_completion(None, self.model_uid, completion, tools)

    def chat(
        self,
        messages: List[dict],
        generate_config: Optional[dict] = None,
    ) -> Union[ChatCompletion, Iterator[ChatCompletionChunk]]:
        generate_config = dict(generate_config or {})
        _normalize_max_tokens(generate_config)
        _map_repetition_penalty(generate_config)
        _apply_response_format(generate_config)
        stream = generate_config.get("stream", False)
        stop_sequences = _prepare_stop_sequences(generate_config)
        capture_stop_sequence = bool(stop_sequences)

        chat_template_kwargs = (
            self._get_chat_template_kwargs_from_generate_config(
                generate_config, self.reasoning_parser
            )
            or {}
        )
        chat_context_var.set(chat_template_kwargs)

        tools = (
            list(generate_config.pop("tools", None) or []) if generate_config else []
        )
        q: queue.Queue = queue.Queue()

        def _handle_chat_completion():
            data = generate_config
            data.pop("stopping_criteria", None)
            data.pop("logits_processor", None)
            data.pop("suffix", None)
            data.pop("best_of", None)
            if capture_stop_sequence:
                data["verbose"] = True
            data.update(
                {
                    "messages": messages,
                    "stream": stream,
                    "tools": tools,
                    "model": self.model_uid,
                }
            )
            if chat_template_kwargs:
                data["chat_template_kwargs"] = chat_template_kwargs

            try:

                def _callback(res):
                    if type(res) is list:
                        for r in res:
                            error = _get_error_payload(r)
                            q.put(_Error(error) if error else r)
                    else:
                        error = _get_error_payload(res)
                        q.put(_Error(error) if error else res)

                self._llm.handle_chat_completions(data, _callback)
            except Exception as ex:
                logger.exception("handle_chat_completions failed: %s", ex)
                q.put(_Error(str(ex)))
            q.put(_Done)

        diagnostics = inference_diagnostics.current_chat.get()
        native_task = self._submit_generation(_handle_chat_completion)

        if stream:
            matched_stop_sequence = None

            def _to_iterator():
                nonlocal matched_stop_sequence
                last_chunk = None
                while (r := q.get()) is not _Done:
                    if type(r) is _Error:
                        if (
                            tools
                            and last_chunk is not None
                            and _is_tool_call_arguments_parse_error(r.msg)
                        ):
                            logger.warning(
                                "xllamacpp failed to parse streamed tool call "
                                "arguments; ending stream with a synthetic stop "
                                "chunk so callers can validate or retry the "
                                "partial tool arguments. error=%s",
                                _error_message(r.msg),
                            )
                            yield _make_stream_stop_chunk(last_chunk, self.model_uid)
                            break
                        raise _request_error(r.msg)
                    last_chunk = r
                    if isinstance(r, dict):
                        if diagnostics is not None:
                            diagnostics.llama_output(r)
                        matched_stop_sequence = _annotate_stop_sequence(
                            r, stop_sequences, matched_stop_sequence
                        )
                    yield r

            def _to_chat_chunks():
                chunks = _to_iterator()
                held: List[Any] = []
                parser = self.reasoning_parser
                if parser is not None:
                    # Hold chunks until the first text shows whether
                    # llama-server split the thinking out itself.
                    for chunk in chunks:
                        held.append(chunk)
                        field = _first_stream_field(chunk)
                        if field == "reasoning_content":
                            parser = None
                        if field is not None:
                            break
                stream_chunks = itertools.chain(held, chunks)
                if parser is not None:
                    guard = _ServerReasoningGuard(parser)
                    stream_chunks = guard.watch(stream_chunks)
                    parser = cast(Any, guard)
                yield from self._to_chat_completion_chunks(stream_chunks, parser)

            return _owned_native_stream(_to_chat_chunks(), native_task)
        else:
            r = q.get()
            native_task.result()
            if type(r) is _Error:
                raise _request_error(r.msg)
            if isinstance(r, dict):
                if diagnostics is not None:
                    diagnostics.llama_output(r)
                _annotate_stop_sequence(r, stop_sequences)
            server_reasoning = _has_server_reasoning(r)
            r = self._normalize_disabled_thinking_reasoning_content(r, tools)
            return self._to_chat_completion(
                r, None if server_reasoning else self.reasoning_parser
            )
