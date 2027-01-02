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

import contextlib
import copy
import functools
import importlib.util
import inspect
import json
import logging
import os
import re
import time
import typing
import uuid
from datetime import datetime
from io import BytesIO
from typing import (
    Any,
    AsyncGenerator,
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

from PIL import Image

from ...types import (
    ChatCompletion,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionLogprob,
    ChatCompletionLogprobs,
    ChatCompletionMessage,
    ChatCompletionTopLogprob,
    Completion,
    CompletionChoice,
    CompletionChunk,
    CompletionLogprobs,
    CompletionUsage,
    ToolCallDelta,
    ToolCallDeltaFunction,
)
from ...utils import dependency_import_guard
from .core import chat_context_var
from .media import apply_exif_orientation, load_media_bytes
from .reasoning_parser import MuseReasoningParser, ReasoningParser
from .tool_controls import is_deepseek_v41_family
from .tool_parsers.abstract_tool_parser import (
    ToolArgumentsDelta,
    output_truncated_var,
    prompt_opens_reasoning_var,
    request_tool_state_var,
    request_tools_var,
)
from .tool_parsers.argument_stream import ArgumentStream
from .tool_parsers.glm4_tool_parser import Glm4ToolParser
from .tool_parsers.hy4_tool_parser import Hy4ToolParser
from .tool_parsers.llama3_tool_parser import Llama3StreamState, Llama3ToolParser
from .tool_parsers.qwen_tool_parser import QwenToolParser

logger = logging.getLogger(__name__)


def _token_logprob_bytes(token: str) -> Optional[List[int]]:
    """UTF-8 byte sequence of a logprob token, or ``None`` when not representable.

    OpenAI encodes chat logprob tokens as their UTF-8 byte sequence; non-UTF-8
    byte tokens surface as ``None`` so clients fall back to the token string.
    """
    if token is None:
        return None
    try:
        return list(token.encode("utf-8"))
    except (UnicodeEncodeError, AttributeError):
        return None


def _completion_logprobs_to_chat_logprobs(
    logprobs: Optional[CompletionLogprobs],
) -> Optional[ChatCompletionLogprobs]:
    """Convert legacy parallel-list completion logprobs to the chat ``content[]`` shape.

    vLLM emits ``/v1/completions`` logprobs in the legacy shape
    (``text_offset`` / ``tokens`` / ``token_logprobs`` / ``top_logprobs`` parallel
    lists); chat completions clients (``openai-python``) expect
    ``logprobs.content[]`` with per-token ``token`` / ``bytes`` / ``logprob`` /
    ``top_logprobs``. Surfacing the legacy shape on a chat choice leaves
    ``choice.logprobs.content`` ``None`` for standard chat clients, so convert at
    the chat builder boundary (both streaming and non-streaming, and through the
    tool post-processors). ``None`` input (logprobs not requested/produced) passes
    through as ``None``.
    """
    if logprobs is None:
        return None
    tokens = logprobs.get("tokens") or []
    token_logprobs = logprobs.get("token_logprobs") or []
    top_logprobs = logprobs.get("top_logprobs") or []
    # SGLang can supply distinct byte fragments with identical display text.
    # These rows cannot round-trip through a dictionary keyed by token text.
    chat_rows = getattr(logprobs, "chat_rows", None)
    content: List[ChatCompletionLogprob] = []
    for i, token in enumerate(tokens):
        logprob = token_logprobs[i] if i < len(token_logprobs) else None
        # The OpenAI chat-completions schema requires ``logprob: float`` on every
        # ``content[]`` entry; ``openai-python`` rejects ``null`` (reproduced with
        # 1.99.9: "Input should be a valid number"). The legacy
        # ``token_logprobs`` carries ``None`` for tokens whose logprob was not
        # computed (e.g. the first generated token in the legacy completion
        # shape). Rather than emit a fabricated probability, skip those tokens so
        # ``content[]`` reports only tokens whose logprob is actually known.
        if logprob is None:
            continue
        if chat_rows and i in chat_rows:
            content.append(chat_rows[i])
            continue
        raw_top = top_logprobs[i] if i < len(top_logprobs) else None
        top_list: List[ChatCompletionTopLogprob] = []
        if raw_top:
            for top_token, top_logprob in raw_top.items():
                top_list.append(
                    {
                        "token": top_token,
                        "bytes": _token_logprob_bytes(top_token),
                        "logprob": top_logprob,
                    }
                )
        content.append(
            {
                "token": token,
                "bytes": _token_logprob_bytes(token),
                "logprob": logprob,
                "top_logprobs": top_list,
            }
        )
    return {"content": content}


class MessageRoleOrderError(ValueError):
    """A ``system`` message appeared at a non-first position on a chat template
    that requires system-first ordering (e.g. the Qwen3 family)."""


def check_system_role_order(messages: List) -> None:
    """Raise ``MessageRoleOrderError`` if a ``system`` role appears at index > 0.

    Callers must gate this on the model description's ``strict_system_first``
    flag so lenient templates are never rejected (zero regression).
    """
    if not messages:
        return
    for idx, message in enumerate(messages):
        if idx == 0:
            continue
        if isinstance(message, dict):
            role = message.get("role")
        else:
            role = getattr(message, "role", None)
        if role == "system":
            raise MessageRoleOrderError(
                "messages: this model's chat template requires the 'system' "
                "role to be the first message; found a system message at "
                f"position {idx}. Merge all system instructions into "
                "messages[0]; for mid-conversation reminders/context use a "
                "'user' role message; tool results must use the 'tool' role "
                "with tool_call_id."
            )


_CONTEXT_LENGTH_KEYS: Tuple[str, ...] = (
    "max_sequence_length",
    "seq_length",
    "max_position_embeddings",
)
# A sliding attention window is not a context length. Use it only when a config
# declares none of the keys above: Qwen2 and Qwen2.5 set sliding_window=131072
# (with use_sliding_window=False) next to max_position_embeddings=32768.
_FALLBACK_CONTEXT_LENGTH_KEYS: Tuple[str, ...] = ("sliding_window",)


def _get_config_value(config: Union[dict, Any], key: str) -> Any:
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _collect_context_length_candidates(
    config: Union[dict, Any],
    nested_attrs: Iterable[str],
    keys: Tuple[str, ...] = _CONTEXT_LENGTH_KEYS,
) -> List[int]:
    candidates: List[int] = []
    for key in keys:
        value = _get_config_value(config, key)
        if value is not None:
            candidates.append(value)
    for nested_attr in nested_attrs:
        nested = _get_config_value(config, nested_attr)
        if nested is not None:
            candidates.extend(
                _collect_context_length_candidates(nested, nested_attrs, keys)
            )
    return candidates


def _context_length_candidates(
    config: Union[dict, Any], nested_attrs: Iterable[str]
) -> List[int]:
    """Valid declared context lengths, or valid sliding windows when none is declared."""
    from .context_length import normalize_runtime_positive_int

    # Both passes and the nested recursion walk nested_attrs, so it must be reusable.
    nested_attrs = tuple(nested_attrs)
    for keys in (_CONTEXT_LENGTH_KEYS, _FALLBACK_CONTEXT_LENGTH_KEYS):
        candidates = [
            value
            for raw in _collect_context_length_candidates(config, nested_attrs, keys)
            if (value := normalize_runtime_positive_int(raw)) is not None
        ]
        if candidates:
            return candidates
    return []


def get_context_length_from_config(
    config: Union[dict, Any],
    nested_attrs: Iterable[str] = ("text_config",),
    *,
    context_length: Optional[int] = None,
) -> int:
    """
    Determine a reasonable context length from model config dictionaries or
    HuggingFace config objects.
    """
    if context_length is not None:
        from .context_length import validate_context_length

        validate_context_length(context_length)
        return context_length
    candidates = _context_length_candidates(config, nested_attrs)
    if not candidates:
        return 2048
    return max(candidates)


DEEPSEEK_TOOL_CALL_FAMILY: Set[str] = set()
GEMMA_TOOL_CALL_FAMILY: Set[str] = set()
GLM4_TOOL_CALL_FAMILY: Set[str] = set()
LLAMA3_TOOL_CALL_FAMILY: Set[str] = set()
QWEN_TOOL_CALL_FAMILY: Set[str] = set()
GLM5_TOOL_CALL_FAMILY: Set[str] = set()
HY4_TOOL_CALL_FAMILY: Set[str] = set()
KIMI_K3_TOOL_CALL_FAMILY: Set[str] = set()
MINICPM5_TOOL_CALL_FAMILY: Set[str] = set()
MUSE_TOOL_CALL_FAMILY: Set[str] = set()

TOOL_CALL_FAMILIES_BY_PARSER_GROUP = {
    "deepseek": DEEPSEEK_TOOL_CALL_FAMILY,
    "gemma": GEMMA_TOOL_CALL_FAMILY,
    "glm4": GLM4_TOOL_CALL_FAMILY,
    "glm5": GLM5_TOOL_CALL_FAMILY,
    "hy4": HY4_TOOL_CALL_FAMILY,
    "kimi-k3": KIMI_K3_TOOL_CALL_FAMILY,
    "llama3": LLAMA3_TOOL_CALL_FAMILY,
    "minicpm5": MINICPM5_TOOL_CALL_FAMILY,
    "muse": MUSE_TOOL_CALL_FAMILY,
    "qwen": QWEN_TOOL_CALL_FAMILY,
}
CHAT_TEMPLATE_TOOL_PARSER_GROUPS = frozenset(
    {"deepseek", "gemma", "glm5", "hy4", "llama3", "minicpm5", "muse", "qwen"}
)
MULTIMODAL_CHAT_TEMPLATE_TOOL_PARSER_GROUPS = CHAT_TEMPLATE_TOOL_PARSER_GROUPS - {
    "deepseek",
    "llama3",
}


def get_tool_parser_group(tool_parser: Optional[str]) -> Optional[str]:
    if tool_parser is None:
        return None
    if tool_parser in ("qwen", "seed-oss") or tool_parser.startswith("minimax"):
        return "qwen"
    if tool_parser.startswith("deepseek"):
        return "deepseek"
    return tool_parser if tool_parser in TOOL_CALL_FAMILIES_BY_PARSER_GROUP else None


def supports_chat_tools(model_family: str) -> bool:
    """Whether the family is registered with a Chat Completions tool parser."""
    return any(
        model_family in families
        for families in TOOL_CALL_FAMILIES_BY_PARSER_GROUP.values()
    )


QWEN_TOOL_CALL_SYMBOLS = ["<tool_call>", "</tool_call>"]

# Chat-context key an engine sets when a stream asked for
# ``stream_options.continuous_usage_stats``.
CONTINUOUS_USAGE_CONTEXT_KEY = "_continuous_usage"


def continuous_usage_requested(generate_config: Optional[Dict[str, Any]]) -> bool:
    """Whether a stream asked for cumulative usage on every chunk.

    Mirrors the OpenAI-compatible servers of vLLM and SGLang:
    ``continuous_usage_stats`` takes effect together with ``include_usage``.
    Read it before generation, since engines consume ``include_usage``.
    """
    options = (generate_config or {}).get("stream_options")
    return (
        isinstance(options, dict)
        and options.get("include_usage") is True
        and options.get("continuous_usage_stats") is True
    )


class _StreamMetadata:
    """Keep request metadata across parsers that buffer, split or replace chunks."""

    __slots__ = ("continuous", "usage", "prompt_logprobs", "sent_prompt_logprobs")

    def __init__(self, ctx: Optional[Dict[str, Any]]) -> None:
        self.continuous = bool(ctx and ctx.get(CONTINUOUS_USAGE_CONTEXT_KEY))
        self.usage: Optional[CompletionUsage] = None
        self.prompt_logprobs: Optional[List[Optional[Dict[str, Any]]]] = None
        self.sent_prompt_logprobs = False

    def observe(self, chunk: CompletionChunk) -> CompletionChunk:
        if self.continuous and chunk.get("usage"):
            self.usage = chunk["usage"]
        if "prompt_logprobs" in chunk:
            # Hold scores outside the parser so buffering cannot drop them
            # and splitting a raw chunk cannot duplicate them.
            chunk = chunk.copy()
            scores = chunk.pop("prompt_logprobs")
            if not self.sent_prompt_logprobs and self.prompt_logprobs is None:
                self.prompt_logprobs = scores
        return chunk

    def track(self, chunks: Iterator[CompletionChunk]) -> Iterator[CompletionChunk]:
        try:
            for chunk in chunks:
                yield self.observe(chunk)
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()

    async def atrack(
        self, chunks: AsyncGenerator[CompletionChunk, None]
    ) -> AsyncGenerator[CompletionChunk, None]:
        try:
            async for chunk in chunks:
                yield self.observe(chunk)
        finally:
            await chunks.aclose()

    def stamp(
        self,
        chunk: ChatCompletionChunk,
        first_usage: Optional[CompletionUsage] = None,
    ) -> ChatCompletionChunk:
        if self.prompt_logprobs is not None and chunk.get("choices"):
            chunk["prompt_logprobs"] = self.prompt_logprobs
            self.prompt_logprobs = None
            self.sent_prompt_logprobs = True
        if self.usage and chunk.get("choices") and chunk.get("usage") is None:
            usage = ChatModelMixin._sanitize_usage(copy.deepcopy(self.usage))
            if usage is not None:
                chunk["usage"] = usage
        # A parser can buffer the first update, so continuous counters may be
        # newer than the initial snapshot used for Anthropic message_start.
        if first_usage is not None and chunk.get("usage") is None:
            chunk["usage"] = first_usage
        return chunk


def with_continuous_usage(
    ctx: Optional[Dict[str, Any]], requested: bool
) -> Dict[str, Any]:
    """Mark a chat context so its stream conversion attaches running usage.

    The key is always written, so a client-supplied ``chat_template_kwargs``
    entry of the same name can never enable it.
    """
    return {**(ctx or {}), CONTINUOUS_USAGE_CONTEXT_KEY: requested}


PROMPT_OPENS_REASONING_CONTEXT_KEY = "_prompt_opens_reasoning"


def prompt_opens_reasoning(
    prompt: Any, reasoning_parser: Optional[ReasoningParser]
) -> bool:
    """Return True when the rendered prompt ends inside an open reasoning tag."""
    if not reasoning_parser or not reasoning_parser.reasoning_start_tag:
        return False
    if isinstance(prompt, dict):
        prompt = prompt.get("prompt")
    if not isinstance(prompt, str):
        return False
    start = reasoning_parser.reasoning_start_tag.rstrip()
    if start == "<think:opensource>":
        # A raw assistant prefill may already contain part of the reasoning.
        # Ignore markers in previous turns and in the current user message.
        turn = prompt.rfind("<｜hy_start:opensource｜>")
        if turn >= 0 and not prompt.startswith(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>", turn
        ):
            return False
        offset = max(turn, 0)
        return prompt.rfind(start, offset) > max(
            prompt.rfind("</think:opensource>", offset),
            prompt.rfind("<｜hy_end:opensource｜>", offset),
        )
    return bool(start) and prompt.rstrip().endswith(start)


def hy4_prompt_is_closed(prompt: Any, parser: Optional[ReasoningParser]) -> bool:
    """Only override reasoning when the rendered Hy4 prompt is available."""
    if getattr(parser, "reasoning_start_tag", None) != "<think:opensource>":
        return False
    text = prompt.get("prompt") if isinstance(prompt, dict) else prompt
    return isinstance(text, str) and not prompt_opens_reasoning(text, parser)


def with_prompt_reasoning(
    ctx: Optional[Dict[str, Any]],
    prompt: Any,
    reasoning_parser: Optional[ReasoningParser],
) -> Dict[str, Any]:
    """Mark a chat context with whether the rendered prompt opened reasoning.

    The key is always written so a client-supplied ``chat_template_kwargs``
    entry cannot spoof prompt state.
    """
    return {
        **(ctx or {}),
        PROMPT_OPENS_REASONING_CONTEXT_KEY: prompt_opens_reasoning(
            prompt, reasoning_parser
        ),
    }


class ChatModelMixin:
    def __init__(self):
        # Only set attributes if they don't already exist
        # to avoid overriding values set by parent classes
        if not hasattr(self, "model_family"):
            self.model_family = None
        if not hasattr(self, "model_uid"):
            self.model_uid = None
        if not hasattr(self, "reasoning_parser"):
            self.reasoning_parser = None
        if not hasattr(self, "tool_parser"):
            self.tool_parser = None

    @staticmethod
    def _sanitize_usage(usage: Any) -> Optional[CompletionUsage]:
        """Normalize mapping- and object-style usage payloads."""
        if usage is None:
            return None

        if isinstance(usage, dict):
            usage_data = usage
        else:
            model_dump = getattr(usage, "model_dump", None)
            dumped_usage = model_dump() if callable(model_dump) else None
            if isinstance(dumped_usage, dict):
                usage_data = dumped_usage
            else:
                usage_data = {
                    key: getattr(usage, key, None)
                    for key in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "prompt_tokens_details",
                        "cache_creation_input_tokens",
                        "cache_creation",
                    )
                }

        required_keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        if any(usage_data.get(key) is None for key in required_keys):
            return None

        sanitized = CompletionUsage(
            prompt_tokens=usage_data["prompt_tokens"],
            completion_tokens=usage_data["completion_tokens"],
            total_tokens=usage_data["total_tokens"],
        )
        if usage_data.get("cache_creation_input_tokens") is not None:
            sanitized["cache_creation_input_tokens"] = usage_data[
                "cache_creation_input_tokens"
            ]
        if isinstance(usage_data.get("cache_creation"), dict):
            sanitized["cache_creation"] = usage_data["cache_creation"]
        prompt_tokens_details = usage_data.get("prompt_tokens_details")
        if prompt_tokens_details is not None:
            if not isinstance(prompt_tokens_details, dict):
                details_dump = getattr(prompt_tokens_details, "model_dump", None)
                dumped_details = details_dump() if callable(details_dump) else None
                if isinstance(dumped_details, dict):
                    prompt_tokens_details = dumped_details
                else:
                    prompt_tokens_details = {
                        "cached_tokens": getattr(
                            prompt_tokens_details, "cached_tokens", None
                        )
                    }
            if prompt_tokens_details.get("cached_tokens") is not None:
                sanitized["prompt_tokens_details"] = {
                    "cached_tokens": prompt_tokens_details["cached_tokens"]
                }
        return sanitized

    @staticmethod
    @functools.lru_cache
    def _compile_jinja_template(chat_template):
        """
        Copied from transformers source code.
        """
        with dependency_import_guard("jinja2"):
            from jinja2 import nodes
            from jinja2.exceptions import TemplateError
            from jinja2.ext import Extension
            from jinja2.sandbox import ImmutableSandboxedEnvironment

        class GenerationTag(Extension):
            """Render ``{% generation %}`` blocks, which mark assistant text for
            training in Transformers, as their plain content."""

            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                # A call block scopes variables the way Transformers does.
                return nodes.CallBlock(
                    self.call_method("_render"), [], [], body
                ).set_lineno(lineno)

            def _render(self, caller):
                return caller()

        def raise_exception(message):
            raise TemplateError(message)

        def strftime_now(format):
            return datetime.now().strftime(format)

        jinja_env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols", GenerationTag],
        )
        jinja_env.globals["raise_exception"] = raise_exception
        jinja_env.globals["strftime_now"] = strftime_now

        # Model templates use the Transformers filter's json.dumps options,
        # including ensure_ascii, which Jinja's built-in filter does not accept.
        # Like Transformers, keep non-ASCII text unless a template asks otherwise.
        def tojson(
            x, ensure_ascii=False, indent=None, separators=None, sort_keys=False
        ):
            return json.dumps(
                x,
                ensure_ascii=ensure_ascii,
                indent=indent,
                separators=separators,
                sort_keys=sort_keys,
            )

        jinja_env.filters["tojson"] = tojson
        return jinja_env.from_string(chat_template)

    @staticmethod
    @functools.lru_cache(maxsize=64)
    def _chat_template_needs_dict_arguments(chat_template: Optional[str]) -> bool:
        # Detect templates that iterate tool-call arguments as a mapping, or
        # serialize them with `tojson` without first checking for a string
        # (which double-encodes OpenAI's JSON-string arguments).
        # Content-driven (not name-driven) so future models copying this
        # template style are covered automatically.
        if chat_template is None:
            return False
        # Templates spell the same filter or assignment with or without spaces
        # (``arguments | items``), so match on a copy without them.
        compact = re.sub(r"\s*([|=])\s*", r"\1", chat_template)
        return (
            "tool_call.arguments|items" in compact
            or (
                "arguments=func['arguments']" in compact
                and "arguments.items()" in compact
            )
            or ("args=tc.function.arguments" in compact and "args.items()" in compact)
            or (
                (
                    "_args=tc.arguments" in compact
                    or "_args=tool_call.arguments" in compact
                )
                and "_args.items()" in compact
            )
            or "tool_call.function.arguments is not mapping" in chat_template
            or (
                "args_dict=tool_call.arguments" in compact
                and "args_dict.items()" in compact
            )
            or (
                re.search(r"(?:tool_call\.arguments|\['arguments'\])\|tojson", compact)
                is not None
                and re.search(
                    r"arguments(?:'\])?\s+is\s+(?:not\s+)?(?:string|mapping)",
                    chat_template,
                )
                is None
            )
        )

    @staticmethod
    @functools.lru_cache(maxsize=64)
    def _null_tool_content_template(chat_template: Optional[str]) -> Optional[str]:
        # Transformers may drop None-valued message keys before rendering.
        # Match only the positive assistant/null guard with a tool call inside
        # it. An explicit empty string must still take the other branch.
        if not chat_template:
            return None
        template, count = re.subn(
            r"(\{%\-?\s*(?:if|elif)\s+message\[['\"]role['\"]\]\s*==\s*"
            r"['\"]assistant['\"]\s+and\s+message\[['\"]content['\"]\])"
            r"(?=\s+is\s+none\s*\-?%\}"
            r"(?:(?!\{%\-?\s*(?:elif|else|endif)\b).)*"
            r"message(?:\[['\"]tool_calls['\"]\]|\.tool_calls))",
            r"\1|default(none)",
            chat_template,
            flags=re.DOTALL,
        )
        return template if count else None

    @staticmethod
    def _normalize_tool_call_arguments_to_dict(messages: List[Dict]) -> List[Dict]:
        # OpenAI spec sends tool_calls.function.arguments as a JSON-encoded
        # string, but Coder-style templates (Qwen3-Coder / qwen3.5 / qwen3.6)
        # require a dict to iterate via `|items`. The HF Jinja sandbox does
        # not register a `from_json` filter, so we normalize at the message
        # layer before template rendering.
        #
        # Non-mutating: callers may reuse the input `messages` for history
        # tracking / logging / serialization, so we deep-copy only the
        # affected message + tool_call + function dict when a string
        # argument is blank or successfully parsed. Messages without string
        # arguments are returned by reference (no copy).
        normalized: List[Dict] = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                normalized.append(message)
                continue
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list):
                normalized.append(message)
                continue
            # Identify indices that need rewriting (blank string arguments,
            # and string arguments that parse successfully into a JSON
            # object). Malformed JSON and
            # non-object JSON values (e.g. `"[]"`, `"null"`, `"1"`) are
            # left as-is: the Qwen templates iterate `tool_call.arguments|items`
            # which only works on mappings, so non-object values would still
            # crash downstream — leaving them untouched lets the template
            # surface the error naturally rather than masking it with a
            # confusing type mismatch. This matches the contract of the
            # existing `_normalize_tool_calls` helper.
            rewrites: Dict[int, Dict] = {}
            for i, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if not isinstance(args, str):
                    continue
                if not args.strip():
                    # Some clients send "" for a tool called without
                    # arguments; that means no arguments.
                    rewrites[i] = {**fn, "arguments": {}}
                    continue
                try:
                    parsed = json.loads(args)
                except json.JSONDecodeError:
                    # leave as-is so downstream surfaces the malformed JSON
                    continue
                if not isinstance(parsed, dict):
                    # JSON parsed but not an object (list / number / str /
                    # null / bool). Leave the original string so the
                    # template raises a clear error rather than silently
                    # producing garbage.
                    continue
                rewrites[i] = {**fn, "arguments": parsed}
            if not rewrites:
                normalized.append(message)
                continue
            new_tool_calls = list(tool_calls)
            for i, new_fn in rewrites.items():
                original_tc = tool_calls[i]
                new_tool_calls[i] = {**original_tc, "function": new_fn}
            normalized.append({**message, "tool_calls": new_tool_calls})
        return normalized

    def _build_from_raw_template(
        self, messages: List, chat_template: str, **kwargs
    ) -> str:
        compiled_template = self._compile_jinja_template(chat_template)
        rendered = compiled_template.render(
            messages=self._prepare_chat_template_messages(messages, chat_template),
            **{"add_generation_prompt": True, **kwargs},
        )
        return rendered

    def _prepare_chat_template_messages(
        self, messages: List[Dict], chat_template: Optional[str]
    ) -> List[Dict]:
        if self._chat_template_needs_dict_arguments(chat_template):
            messages = self._normalize_tool_call_arguments_to_dict(messages)
        return self.prefill_messages(
            messages,
            fill_tool_calls=self._null_tool_content_template(chat_template) is None,
        )

    @staticmethod
    def _close_reasoning_prompt(prompt: str, parser: Optional[ReasoningParser]) -> str:
        """Start legacy JSON constraints in a reasoning-ended prompt state."""
        if parser and parser.reasoning_start_tag and parser.reasoning_end_tag:
            start = prompt.rfind(parser.reasoning_start_tag)
            end = prompt.rfind(parser.reasoning_end_tag)
            if end > start:
                return prompt
            if start < 0:
                prompt += parser.reasoning_start_tag
            return prompt + parser.reasoning_end_tag + "\n"
        return prompt

    @staticmethod
    def prefill_messages(
        messages: List[Dict], *, fill_tool_calls: bool = False
    ) -> List[Dict]:
        """
        Fill missing content, deferring assistant tool-call content to the template.

        Args:
            messages: Original message list
            fill_tool_calls: Also replace null tool-call content with a string

        Returns:
            Processed message list without changing the original dictionaries
        """
        processed_messages = []

        for msg in messages:
            if isinstance(msg, dict):
                if (
                    msg.get("role") == "assistant"
                    and "tool_calls" in msg
                    and not msg["tool_calls"]
                ):
                    # A plain answer comes back with "tool_calls": [] or null.
                    # Templates such as Llama 3.1 test for the key, not its
                    # value, and would render the message as a tool call.
                    msg = {k: v for k, v in msg.items() if k != "tool_calls"}
                if msg.get("content") is None:
                    msg_copy = msg.copy()
                    msg_copy["content"] = (
                        None
                        if msg.get("role") == "assistant"
                        and msg.get("tool_calls")
                        and not fill_tool_calls
                        else ""
                    )
                    processed_messages.append(msg_copy)
                else:
                    processed_messages.append(msg)
            else:
                processed_messages.append(msg)

        return processed_messages

    def get_full_context(
        self,
        messages: List,
        chat_template: Optional[str],
        tokenizer=None,
        tokenize=False,
        **kwargs,
    ):
        family = (
            getattr(self.model_family, "model_family", None)
            or self.model_family.model_name
        )
        # GLM-5.3 and GLM-5.4 use reasoning_content for per-turn text.
        # A request-level value would leak into turns without reasoning.
        if family.lower() in {"glm-5.3", "glm-5.4"}:
            kwargs.pop("reasoning_content", None)
        thinking_modes = {
            "baichuan-m2": {True: "on", False: "off"},
            "minimax-m3": {True: "enabled", False: "disabled"},
        }.get(family.lower())
        enable_thinking = kwargs.get("enable_thinking")
        if thinking_modes is not None and isinstance(enable_thinking, bool):
            kwargs.setdefault("thinking_mode", thinking_modes[enable_thinking])
        if isinstance(
            getattr(self, "tool_parser", None), Glm4ToolParser
        ) and family.lower() in {"glm4-chat", "glm4-chat-1m", "glm4-0414"}:
            glm_messages = []
            for message in messages:
                if message.get("role") == "tool":
                    glm_messages.append({**message, "role": "observation"})
                elif message.get("tool_calls"):
                    if message.get("content"):
                        glm_messages.append(
                            {"role": "assistant", "content": message["content"]}
                        )
                    for call in message["tool_calls"]:
                        function = call["function"]
                        glm_messages.append(
                            {
                                "role": "assistant",
                                "metadata": function["name"],
                                "content": function["arguments"],
                            }
                        )
                else:
                    glm_messages.append(message)
            messages = glm_messages
        if (
            "vision" not in self.model_family.model_ability
            and "audio" not in self.model_family.model_ability
        ):  # type: ignore
            messages = self.convert_messages_with_content_list_to_str_conversion(
                messages
            )
        if tokenizer is not None:
            if self.model_family.model_name.lower().startswith(
                "deepseek-v4"
            ) and "DeepseekV41ForCausalLM" not in (
                getattr(self.model_family, "architectures", None) or []
            ):
                from ..utils import allow_trust_remote_code

                if not allow_trust_remote_code(self.model_family):
                    raise ValueError(
                        "Loading this model executes code shipped in the model "
                        "repository; set XINFERENCE_TRUST_REMOTE_CODE=1 to allow it."
                    )
                module = _load_deepseekv4_encoding_module(self.model_path)  # type: ignore

                target_func = getattr(module, "encode_messages")

                sig = inspect.signature(target_func)

                if kwargs.get("enable_thinking", False):
                    em_kwargs = {"thinking_mode": "thinking"}
                else:
                    em_kwargs = {"thinking_mode": "chat"}
                tools = kwargs.pop("tools", None)
                if tools:
                    messages = self._attach_deepseekv4_tools(messages, tools)
                for name in sig.parameters:
                    if name in kwargs:
                        em_kwargs[name] = kwargs.pop(name)

                prompt = target_func(messages, **em_kwargs)

                return prompt
            else:
                try:
                    selected_template = None
                    get_chat_template = getattr(tokenizer, "get_chat_template", None)
                    if callable(get_chat_template):
                        try:
                            selected_template = get_chat_template(
                                chat_template, tools=kwargs.get("tools")
                            )
                        except ValueError:
                            # Native renderers such as vLLM's DeepSeek-V4.1
                            # tokenizer have no Jinja template, and the
                            # transformers lookup raises. Template inspection
                            # is optional; rendering below still works.
                            selected_template = None
                    if selected_template is None:
                        selected_template = chat_template
                        if selected_template is None:
                            selected_template = getattr(
                                tokenizer, "chat_template", None
                            )
                    template_kwargs = {
                        "tokenize": tokenize,
                        "add_generation_prompt": True,
                        **kwargs,
                    }
                    null_template = self._null_tool_content_template(selected_template)
                    if null_template is not None and callable(get_chat_template):
                        template_kwargs["chat_template"] = null_template
                    elif chat_template is not None:
                        template_kwargs["chat_template"] = chat_template
                    full_context = tokenizer.apply_chat_template(
                        self._prepare_chat_template_messages(
                            messages, selected_template
                        ),
                        **template_kwargs,
                    )
                    logger.debug("Prompt: %s", full_context)
                    return full_context
                except Exception as e:
                    logger.warning(
                        f"tokenizer.apply_chat_template error. Maybe this is an old model: {e}"
                    )
                    if chat_template is None:
                        raise
                    assert chat_template is not None
                    return self._build_from_raw_template(
                        messages, chat_template, **kwargs
                    )
        else:
            # build from jinja
            # Compilation function uses a cache to avoid recompiling the same template
            if chat_template is None:
                raise ValueError("chat_template is required when tokenizer is not set")
            return self._build_from_raw_template(messages, chat_template, **kwargs)

    @staticmethod
    async def _stream_without_reasoning(
        chunks: AsyncGenerator[ChatCompletionChunk, None],
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        async with contextlib.aclosing(chunks):
            async for chunk in chunks:
                for choice in chunk["choices"]:
                    choice["delta"].pop("reasoning_content", None)
                yield chunk

    @staticmethod
    def get_json_schema_thinking_context(
        config: Dict[str, Any], family: Optional[str]
    ) -> Optional[dict]:
        fmt = (config.get("response_format") or {}).get("type")
        if family == "Hy4":
            if fmt not in ("json_schema", "json_object"):
                return None
        elif not is_deepseek_v41_family(family) or fmt != "json_schema":
            return None
        # Read the caller's controls without the model's launch defaults.
        context = (
            ChatModelMixin._get_chat_template_kwargs_from_generate_config(config) or {}
        )
        if family == "Hy4" and context.get("enable_thinking") is None:
            context.pop("enable_thinking", None)
        thinking = context.get("enable_thinking", context.get("thinking"))
        effort = context.get("reasoning_effort")
        if thinking is False or effort in ("none", "no_think"):
            return None
        # Hy4 inherits the launch default, resolved by the model worker.
        if family == "Hy4":
            return context
        return context if thinking is True or effort is not None else None

    @staticmethod
    def _get_chat_template_kwargs_from_generate_config(
        generate_config: Optional[Union[dict, Any]],
        reasoning_parser: Optional[ReasoningParser] = None,
    ) -> Optional[dict]:
        # An explicit null (sent by clients that serialize unset fields) means unset,
        # as everywhere else chat_template_kwargs is read.
        if generate_config and generate_config.get("chat_template_kwargs") is not None:
            kwargs = generate_config["chat_template_kwargs"]
            if isinstance(kwargs, str):
                try:
                    kwargs = json.loads(kwargs)
                except json.JSONDecodeError:
                    raise TypeError(
                        f"`chat_template_kwargs` should be json parsable, got: {kwargs}"
                    )
            if isinstance(kwargs, dict):
                kwargs = dict(kwargs)
                hy4 = (
                    getattr(reasoning_parser, "reasoning_start_tag", None)
                    == "<think:opensource>"
                )
                if hy4 and kwargs.get("enable_thinking") is None:
                    kwargs.pop("enable_thinking", None)
                if reasoning_parser and "enable_thinking" not in kwargs:
                    thinking = kwargs.get("thinking")
                    kwargs["enable_thinking"] = (
                        thinking
                        if isinstance(thinking, bool)
                        else reasoning_parser.enable_thinking
                    )
                if hy4:
                    enabled = kwargs["enable_thinking"] and kwargs.get(
                        "reasoning_effort"
                    ) not in ("none", "no_think")
                    kwargs.update(
                        enable_thinking=enabled,
                        reasoning_effort="high" if enabled else "no_think",
                    )
                if reasoning_parser and not reasoning_parser.allow_disable_thinking:
                    kwargs["enable_thinking"] = True
                    if "thinking" in kwargs:
                        kwargs["thinking"] = True
                return kwargs
            else:
                raise TypeError(
                    f"`chat_template_kwargs` but be a JSON parsable str or dict, got: {kwargs}"
                )
        elif reasoning_parser:
            # pass enable_thinking to chat template
            return {
                "enable_thinking": reasoning_parser.enable_thinking
                or not reasoning_parser.allow_disable_thinking
            }
        return None

    @staticmethod
    def _attach_deepseekv4_tools(messages: List[Dict], tools: List[Dict]) -> List[Dict]:
        prepared_messages = [dict(message) for message in messages]
        for message in prepared_messages:
            if message.get("role") in ("system", "developer"):
                existing_tools = message.get("tools") or []
                message["tools"] = [*existing_tools, *tools]
                return prepared_messages
        return [{"role": "system", "content": "", "tools": tools}, *prepared_messages]

    @staticmethod
    def convert_messages_with_content_list_to_str_conversion(
        messages: List[Dict],
    ) -> List[Dict]:
        """
        Handles messages with content list conversion, in order to support Cline, see GH#2659 .
        """
        for message in messages:
            msg_content = message.get("content")
            if isinstance(msg_content, list):
                # Join only text parts, so an image part adds no stray newline.
                texts = [item["text"] for item in msg_content if "text" in item]
                # Text parts can all be empty, e.g. a tool that returned nothing.
                # A lone non-text part is kept as is; several non-text parts
                # flatten to "" so a text-only template never sees a list.
                if texts or len(msg_content) != 1:
                    message["content"] = "\n".join(texts)
        return messages

    @staticmethod
    def get_specific_prompt(model_family: str, messages: List[ChatCompletionMessage]):
        """
        Inspired by FastChat. Format chat history into a prompt according to the prompty style of
        different models.
        """
        _messages = [x for x in messages]  # copy for not modifying the origin messages
        _messages.append({"role": "assistant", "content": ""})

        if "internvl" in model_family.lower():
            intra_message_sep = "<|im_end|>"
            ret = "<s>"
            images = []  # type: ignore
            for message in _messages:
                role = "<|im_start|>" + message["role"]
                content = message["content"]
                if isinstance(content, str):
                    if content:
                        ret += role + "\n" + content + intra_message_sep + "\n"
                    else:
                        ret += role + "\n"
                elif isinstance(content, list):
                    texts = []
                    image_urls = []
                    for c in content:
                        c_type = c.get("type")
                        if c_type == "text":
                            texts.append(c["text"])
                        elif c_type == "image_url":
                            image_urls.append(c["image_url"]["url"])
                    text = " ".join(texts)
                    image_futures = []
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor() as executor:
                        for image_url in image_urls:
                            fut = executor.submit(_decode_image, image_url)
                            image_futures.append(fut)
                    images.extend([fut.result() for fut in image_futures])
                    if len(image_futures) == 0:
                        ret += role + "\n" + text + intra_message_sep + "\n"
                    else:
                        placeholders = "\n".join(
                            f"Image-{i + 1}: <image>\n"
                            for i in range(
                                len(images) - len(image_futures), len(images)
                            )
                        )
                        ret += (
                            role
                            + "\n"
                            + f"{placeholders}\n{text}"
                            + intra_message_sep
                            + "\n"
                        )
            if len(images) == 1:
                ret = ret.replace("Image-1: <image>\n", "<image>\n")
            return ret, images
        else:
            raise ValueError(f"Invalid model family: {model_family}")

    @classmethod
    def _to_chat_completion_chunk(
        cls,
        chunk: CompletionChunk,
        reasoning_parser: Optional[ReasoningParser] = None,
        previous_texts: Optional[List[str]] = None,
        ensure_role: bool = False,
        started_indices: Optional[Set[int]] = None,
        texts_by_index: Optional[Dict[int, List[str]]] = None,
    ) -> ChatCompletionChunk:
        """``started_indices``, when given, replaces ``ensure_role``: the first
        delta of every choice index not in the set gets the assistant role,
        and the index is added to the set.

        ``texts_by_index``, when given, replaces ``previous_texts`` with one
        text history per choice index, so that with n > 1 each sample's
        reasoning is parsed on its own text."""

        def history(index: int, finished: bool) -> List[str]:
            if texts_by_index is None:
                assert previous_texts is not None
                return previous_texts
            if finished:
                return texts_by_index.pop(index, [""])
            return texts_by_index.setdefault(index, [""])

        choices = chunk.get("choices")
        if (
            chunk.get("object") == "chat.completion.chunk"
            and choices
            and "delta" in choices[0]
        ):
            # An engine can merge several samples into one chunk, so every
            # choice is parsed on its own history and gets its own role.
            for position, raw_choice in enumerate(choices):
                chat_choice = cast(ChatCompletionChunkChoice, raw_choice)
                index = chat_choice.get("index", position)
                delta = chat_choice["delta"]
                raw_delta = delta.get("content") or ""
                finished = chat_choice["finish_reason"] is not None
                stream_text = ""
                if reasoning_parser and reasoning_parser.check_content_parser():
                    if raw_delta or finished:
                        texts = history(index, finished)
                        parsed = reasoning_parser.extract_reasoning_content_for_stream(
                            texts, raw_delta, finished=finished
                        )
                        stream_text = texts[-1]
                        delta.pop("content", None)
                        delta.update(parsed)
                    if finished:
                        delta.setdefault("reasoning_content", None)
                if finished:
                    delta.setdefault("content", "")
                if isinstance(
                    reasoning_parser, MuseReasoningParser
                ) and chat_choice.get("logprobs"):
                    chat_choice["logprobs"] = reasoning_parser.visible_logprobs(
                        chat_choice["logprobs"],
                        raw_delta,
                        delta.get("content"),
                        stream_text,
                    )
                if started_indices is not None:
                    needs_role = index not in started_indices
                    started_indices.add(index)
                else:
                    needs_role = ensure_role and position == 0
                if needs_role:
                    if delta.get("role") is None:
                        delta["role"] = "assistant"
                    if "content" not in delta:
                        delta["content"] = None
            if chunk.get("usage") is not None:
                chunk["usage"] = cls._sanitize_usage(chunk.get("usage"))  # type: ignore
            # Already a ChatCompletionChunk, we don't need to convert chunk.
            return cast(ChatCompletionChunk, chunk)

        choices_list: List[ChatCompletionChunkChoice] = []
        for i, choice in enumerate(choices):  # type: ignore
            delta = ChatCompletionChunkDelta()
            stream_text = ""
            if "text" in choice:
                if reasoning_parser and reasoning_parser.check_content_parser():
                    finished = choice["finish_reason"] is not None
                    texts = history(choice.get("index", i), finished)
                    delta = reasoning_parser.extract_reasoning_content_for_stream(
                        texts, choice["text"], finished=finished
                    )
                    stream_text = texts[-1]
                    if finished:
                        delta.setdefault("reasoning_content", None)
                else:
                    delta["content"] = choice["text"]
            elif "tool_calls" in choice:
                # CompletionChoice keeps its non-streaming public type for
                # compatibility, while engine-provided chunks contain deltas.
                delta["tool_calls"] = cast(List[ToolCallDelta], choice["tool_calls"])
            choices_list.append(
                {
                    # A chunk may carry only some of the n samples.
                    "index": choice.get("index", i),
                    "delta": delta,
                    "logprobs": _completion_logprobs_to_chat_logprobs(
                        choice.get("logprobs")
                    ),
                    "finish_reason": choice["finish_reason"],
                }
            )
            if isinstance(reasoning_parser, MuseReasoningParser) and choice.get(
                "logprobs"
            ):
                choices_list[-1]["logprobs"] = reasoning_parser.visible_logprobs(
                    choices_list[-1]["logprobs"],
                    choice.get("text", ""),
                    delta.get("content"),
                    stream_text,
                    source=choice.get("logprobs"),
                )
            if "stop_sequence" in choice:
                choices_list[-1]["stop_sequence"] = choice["stop_sequence"]
        assert choices is not None
        usage = (
            cls._sanitize_usage(chunk.get("usage"))
            if choices and choices[0]["finish_reason"] is not None or not choices
            else None
        )
        chat_chunk = {
            "id": "chat" + chunk["id"],
            "model": chunk["model"],
            "created": chunk["created"],
            "object": "chat.completion.chunk",
            "choices": choices_list,
            "usage": usage,
        }
        if "prompt_logprobs" in chunk:
            chat_chunk["prompt_logprobs"] = chunk["prompt_logprobs"]
        if started_indices is not None:
            # With n > 1 every choice index starts its own message.
            role_choices = [
                c for c in choices_list if c["index"] not in started_indices
            ]
            started_indices.update(c["index"] for c in choices_list)
        else:
            role_choices = choices_list[:1] if ensure_role else []
        for role_choice in role_choices:
            role_delta: ChatCompletionChunkDelta = role_choice["delta"]
            if role_delta.get("role") is None:
                role_delta["role"] = "assistant"
            if "content" not in role_delta:
                role_delta["content"] = None
        return cast(ChatCompletionChunk, chat_chunk)

    @classmethod
    def _get_first_chat_completion_chunk(
        cls,
        chunk: CompletionChunk,
        reasoning_parser: Optional[ReasoningParser] = None,
    ) -> List[ChatCompletionChunk]:
        choices_list: List[ChatCompletionChunkChoice] = []
        chunks: List[ChatCompletionChunk] = []
        for i, choice in enumerate(chunk["choices"]):
            delta = ChatCompletionChunkDelta(role="assistant", content="")
            if reasoning_parser and reasoning_parser.check_content_parser():
                delta["content"] = None
                delta["reasoning_content"] = ""
            choices_list.append(
                ChatCompletionChunkChoice(
                    index=i,
                    delta=delta,
                    finish_reason=None,
                )
            )
        chat_chunk = ChatCompletionChunk(
            id="chat" + chunk["id"],
            model=chunk["model"],
            created=chunk["created"],
            object="chat.completion.chunk",
            choices=choices_list,
        )
        chunks.append(chat_chunk)
        if reasoning_parser:
            chunks.extend(reasoning_parser.prepare_first_reasoning_content_chunk(chunk))
        return chunks

    @classmethod
    def _get_chat_completion_chunk_id(
        cls,
        chunk: CompletionChunk,
        fallback_chunk: Optional[CompletionChunk] = None,
    ) -> str:
        source_chunk: Dict[str, Any] = cast(
            Dict[str, Any], chunk if chunk.get("id") else fallback_chunk or {}
        )
        chunk_id = source_chunk.get("id")
        if not chunk_id:
            return f"chatcmpl-{uuid.uuid4()}"
        chunk_id = str(chunk_id)
        if source_chunk.get("object") == "chat.completion.chunk":
            return chunk_id
        return "chat" + chunk_id

    @classmethod
    def _get_final_chat_completion_chunk(
        cls,
        chunk: CompletionChunk,
        fallback_chunk: Optional[CompletionChunk] = None,
    ) -> ChatCompletionChunk:
        fallback: Dict[str, Any] = cast(Dict[str, Any], fallback_chunk or {})
        chat_chunk: Dict[str, Any] = {
            "id": cls._get_chat_completion_chunk_id(chunk, fallback_chunk),
            "model": chunk.get("model") or fallback.get("model") or "",
            "created": chunk.get("created")
            or fallback.get("created")
            or int(time.time()),
            "object": "chat.completion.chunk",
            "choices": [
                ChatCompletionChunkChoice(
                    index=0, delta=ChatCompletionChunkDelta(), finish_reason="stop"
                )
            ],
        }
        usage = cls._sanitize_usage(chunk.get("usage"))
        if usage is not None:
            chat_chunk["usage"] = usage
        return cast(ChatCompletionChunk, chat_chunk)

    @classmethod
    def _finalize_chat_stream(
        cls,
        chunk: CompletionChunk,
        fallback_chunk: Optional[CompletionChunk],
        reasoning_parser: Optional[ReasoningParser],
        texts_by_index: Dict[int, List[str]],
    ) -> Tuple[Optional[ChatCompletionChunk], ChatCompletionChunk]:
        final = cls._get_final_chat_completion_chunk(chunk, fallback_chunk)
        if not reasoning_parser or not texts_by_index:
            return None, final

        pending = final.copy()
        pending["choices"] = []
        final["choices"] = []
        for index, texts in texts_by_index.items():
            delta = reasoning_parser.extract_reasoning_content_for_stream(
                texts, "", finished=True
            )
            if delta.get("reasoning_content") or delta.get("content"):
                pending["choices"].append(
                    ChatCompletionChunkChoice(
                        index=index, delta=delta, finish_reason=None
                    )
                )
            final["choices"].append(
                ChatCompletionChunkChoice(
                    index=index, delta=ChatCompletionChunkDelta(), finish_reason="stop"
                )
            )
        texts_by_index.clear()
        return pending if pending["choices"] else None, final

    @classmethod
    def _get_usage_chat_completion_chunk(
        cls,
        chunk: CompletionChunk,
        fallback_chunk: Optional[CompletionChunk] = None,
    ) -> ChatCompletionChunk:
        fallback: Dict[str, Any] = cast(Dict[str, Any], fallback_chunk or {})
        chat_chunk: Dict[str, Any] = {
            "id": cls._get_chat_completion_chunk_id(chunk, fallback_chunk),
            "model": chunk.get("model") or fallback.get("model") or "",
            "created": chunk.get("created")
            or fallback.get("created")
            or int(time.time()),
            "object": "chat.completion.chunk",
            "choices": [],
        }
        usage = cls._sanitize_usage(chunk.get("usage"))
        if usage is not None:
            chat_chunk["usage"] = usage
        return cast(ChatCompletionChunk, chat_chunk)

    @classmethod
    def _to_chat_completion_chunks(
        cls,
        chunks: Iterator[CompletionChunk],
        reasoning_parse: Optional[ReasoningParser] = None,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Iterator[ChatCompletionChunk]:
        texts_by_index: Dict[int, List[str]] = {}
        is_first_chunk = True
        started_indices: Set[int] = set()
        fallback_chunk: Optional[CompletionChunk] = None
        tracker = _StreamMetadata(ctx)
        if tracker.continuous:
            chunks = tracker.track(chunks)
        if reasoning_parse:
            chunks = reasoning_parse.prepare_reasoning_content_sync(chunks)
        while True:
            # Both parser iteration and conversion need the request context.
            # Reset before yielding: a synchronous stream can resume on a
            # different worker thread and must not leave request state behind.
            token = chat_context_var.set(ctx) if ctx is not None else None
            try:
                try:
                    chunk = next(chunks)
                except StopIteration:
                    break
                pending = None
                choices = chunk.get("choices")
                if not choices:
                    content = cast(Optional[str], chunk.get("content"))
                    if content is not None:
                        finish_reason = cast(Optional[str], chunk.get("finish_reason"))
                        chunk = chunk.copy()
                        chunk["choices"] = [
                            CompletionChoice(
                                index=0,
                                text=content,
                                logprobs=None,
                                finish_reason=finish_reason,
                            )
                        ]
                        choices = chunk["choices"]
                    elif chunk.get("usage") is not None:
                        r = cls._get_usage_chat_completion_chunk(chunk, fallback_chunk)
                    else:
                        pending, r = cls._finalize_chat_stream(
                            chunk, fallback_chunk, reasoning_parse, texts_by_index
                        )
                if choices:
                    r = cls._to_chat_completion_chunk(
                        chunk,
                        reasoning_parse,
                        started_indices=started_indices,
                        texts_by_index=texts_by_index,
                    )
                    if is_first_chunk and ctx and ctx.get("_anthropic_request"):
                        first_usage = cls._sanitize_usage(chunk.get("usage"))
                        if first_usage is not None:
                            r["usage"] = first_usage
                    is_first_chunk = False
                    fallback_chunk = chunk
            finally:
                if token is not None:
                    chat_context_var.reset(token)
            if pending is not None:
                yield tracker.stamp(pending)
            yield tracker.stamp(r)

    @classmethod
    def _tools_to_messages_for_deepseek(
        cls, messages: List[dict], tools: Iterable[dict]
    ):
        # deepseek integrates tool calls into messages
        # we follow the chat template rule to integrate tools into messages
        tool_call_message: Dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [],
        }

        for tool in tools:
            function_name = tool["function"]["name"]
            parameters = tool["function"].get("parameters", {}).get("properties", {})
            function_args_json = json.dumps(parameters)

            tool_call_message["tool_calls"].append(
                {
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "arguments": function_args_json,
                    },
                }
            )

        messages.append(tool_call_message)

    @classmethod
    async def _async_to_chat_completion_chunks(
        cls,
        chunks: AsyncGenerator[CompletionChunk, None],
        reasoning_parser: Optional[ReasoningParser] = None,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        def set_context():
            if ctx:
                chat_context_var.set(ctx)

        texts_by_index: Dict[int, List[str]] = {}
        full_text = ""
        is_first_chunk = True
        started_indices: Set[int] = set()
        fallback_chunk: Optional[CompletionChunk] = None
        tracker = _StreamMetadata(ctx)
        if tracker.continuous:
            chunks = tracker.atrack(chunks)
        upstream_chunks = chunks
        try:
            # Process chunks
            if reasoning_parser:
                set_context()
                chunks = reasoning_parser.prepare_reasoning_content_streaming(chunks)
            async for chunk in chunks:
                set_context()
                choices = chunk.get("choices")
                if not choices:
                    # usage
                    if chunk.get("usage") is not None:
                        chat_chunk = cls._get_usage_chat_completion_chunk(
                            chunk, fallback_chunk
                        )
                    else:
                        pending, chat_chunk = cls._finalize_chat_stream(
                            chunk, fallback_chunk, reasoning_parser, texts_by_index
                        )
                        if pending is not None:
                            yield tracker.stamp(pending)
                else:
                    if choices[0].get("text"):
                        full_text += choices[0]["text"]  # type: ignore

                    chat_chunk = cls._to_chat_completion_chunk(
                        chunk,
                        reasoning_parser,
                        started_indices=started_indices,
                        texts_by_index=texts_by_index,
                    )
                    if is_first_chunk and ctx and ctx.get("_anthropic_request"):
                        first_usage = cls._sanitize_usage(chunk.get("usage"))
                        if first_usage is not None:
                            chat_chunk["usage"] = first_usage
                    fallback_chunk = chunk
                    is_first_chunk = False
                yield tracker.stamp(chat_chunk)
            logger.debug("Chat finished, output: %s", full_text)
        finally:
            # async for does not close its iterator when this conversion
            # generator is closed early.  Close the original model stream
            # explicitly so engines can release the request immediately.
            await upstream_chunks.aclose()

    @staticmethod
    def _to_chat_completion(
        completion: Union[Completion, ChatCompletion],
        reasoning_parser: Optional[ReasoningParser] = None,
    ) -> ChatCompletion:
        # prepare reasoning content
        if reasoning_parser:
            completion = reasoning_parser.prepare_reasoning_content(completion)

        if completion.get("object") == "chat.completion" and completion.get("choices"):
            # Already a ChatCompletion
            for choice in completion["choices"]:
                message = choice["message"]  # type: ignore
                text = message["content"]  # Original content from the message
                if not isinstance(text, str) or not text:
                    if isinstance(reasoning_parser, MuseReasoningParser) and choice.get(
                        "logprobs"
                    ):
                        choice["logprobs"] = None
                    # No visible text (None or "", e.g. a tool-call-only
                    # message): keep it, including reasoning_content, as is.
                    continue

                if reasoning_parser and reasoning_parser.check_content_parser():
                    # Parse into reasoning and content parts
                    (
                        reasoning_val,
                        content_val,
                    ) = reasoning_parser.extract_reasoning_content(text)
                    message["content"] = content_val
                    if isinstance(reasoning_parser, MuseReasoningParser) and choice.get(
                        "logprobs"
                    ):
                        choice["logprobs"] = reasoning_parser.visible_logprobs(
                            choice["logprobs"], text, content_val
                        )
                    if reasoning_val is not None:
                        message["reasoning_content"] = reasoning_val
            return cast(ChatCompletion, completion)

        completion = cast(Completion, completion)
        choices = []
        for i, choice in enumerate(completion["choices"]):
            content = choice["text"]
            reasoning_content = None

            if reasoning_parser and reasoning_parser.check_content_parser():
                reasoning_content, content = reasoning_parser.extract_reasoning_content(  # type: ignore
                    choice
                )

            message = {"role": "assistant", "content": content}

            # add only reasoning_content is None
            if reasoning_content is not None:
                message["reasoning_content"] = reasoning_content

            choices.append(
                {
                    "index": i,
                    "message": message,
                    "logprobs": _completion_logprobs_to_chat_logprobs(
                        choice.get("logprobs")
                    ),
                    "finish_reason": choice["finish_reason"],
                }
            )
            if isinstance(reasoning_parser, MuseReasoningParser) and choice.get(
                "logprobs"
            ):
                choices[-1]["logprobs"] = reasoning_parser.visible_logprobs(
                    choices[-1]["logprobs"],
                    choice["text"],
                    content,
                    source=choice.get("logprobs"),
                )
            if "stop_sequence" in choice:
                choices[-1]["stop_sequence"] = choice["stop_sequence"]
        return {
            "id": "chat" + completion["id"],
            "object": "chat.completion",
            "created": completion["created"],
            "model": completion["model"],
            "choices": choices,  # type: ignore
            "usage": completion["usage"],
        }

    def _tool_prompt_opens_reasoning(self) -> bool:
        context = chat_context_var.get({})
        if PROMPT_OPENS_REASONING_CONTEXT_KEY in context:
            return bool(context[PROMPT_OPENS_REASONING_CONTEXT_KEY])
        return (
            isinstance(self.tool_parser, Hy4ToolParser)
            and self.reasoning_parser is not None
            and self.reasoning_parser.is_enable_thinking()
        )

    def _post_process_completion_chunk(self, *args, **kwargs):
        """Keep the single-result contract for one-shot callers such as ChatGLM."""
        chunks = self._post_process_completion_chunks(
            *args, split_content=False, **kwargs
        )
        return chunks[0] if chunks else None

    def _post_process_completion_chunks(
        self,
        model_family,
        model_uid,
        c,
        chunk_id=None,
        previous_texts: Optional[List[str]] = None,
        tool_call_state: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        split_content: bool = True,
    ) -> List[ChatCompletionChunk]:
        """Emit adjacent runs of text and calls in the order the parser returned them."""
        if not c.get("choices") or self.tool_parser is None:
            return [c]
        if previous_texts is None:
            previous_texts = [""]
        # ChatGLM's override is an engine ID; c may already be a chat chunk.
        _id = (
            "chat" + chunk_id
            if chunk_id is not None
            else self._get_chat_completion_chunk_id(c)
        )
        tool_result = None
        finish_reason = None
        token = request_tools_var.set(tools)
        state_token = request_tool_state_var.set(tool_call_state)
        reasoning_stripped = bool(
            (self.reasoning_parser and self.reasoning_parser.check_content_parser())
            or (tool_call_state and tool_call_state.get("after_inline_reasoning"))
        )
        prompt_reasoning_token = prompt_opens_reasoning_var.set(
            not reasoning_stripped and self._tool_prompt_opens_reasoning()
        )
        try:
            if isinstance(self.tool_parser, Glm4ToolParser) and "name" in c:
                tool_result = self.tool_parser.extract_tool_calls_streaming(
                    [],
                    c,
                    c,
                )
            else:
                finish_reason = c["choices"][0]["finish_reason"]
                delta_text = c["choices"][0]["delta"].get("content") or ""
                current_text = (
                    previous_texts[-1] + delta_text if previous_texts else delta_text
                )
                llama_state = None
                streamed = False
                if (
                    isinstance(self.tool_parser, QwenToolParser)
                    and tool_call_state is not None
                    and tools
                ):
                    prefixes = tool_call_state.setdefault("argument_prefixes", {})
                    fallbacks = tool_call_state.setdefault("argument_fallbacks", set())
                    tool_result = (
                        self.tool_parser.extract_tool_calls_with_argument_deltas(
                            previous_texts[-1],
                            current_text,
                            prefixes,
                            fallbacks,
                            finish_reason=finish_reason,
                        )
                        or None
                    )
                    if finish_reason is not None and (prefixes or fallbacks):
                        finish_reason = "length"
                elif (
                    isinstance(self.tool_parser, Llama3ToolParser)
                    and tool_call_state is not None
                ):
                    llama_state = tool_call_state.get("llama3_stream")
                    if llama_state is None:
                        llama_state = tool_call_state["llama3_stream"] = (
                            Llama3StreamState()
                        )
                    tool_result = self.tool_parser.extract_tool_calls_streaming(
                        previous_texts, current_text, delta_text, state=llama_state
                    )
                elif (
                    tool_call_state is not None
                    and tools
                    and (
                        locate := getattr(
                            self.tool_parser, "locate_argument_start", None
                        )
                    )
                ):
                    streamed = True
                    stream = tool_call_state.get("argument_stream")
                    if stream is None:
                        stream = tool_call_state["argument_stream"] = ArgumentStream()
                    tool_result = (
                        stream.advance(
                            self.tool_parser,
                            locate,
                            previous_texts,
                            current_text,
                            delta_text,
                            finish_reason,
                        )
                        or None
                    )
                    if finish_reason is not None and stream.incomplete:
                        finish_reason = "length"
                else:
                    tool_result = self.tool_parser.extract_tool_calls_streaming(
                        previous_texts,
                        current_text,
                        delta_text,
                    )
                if (
                    finish_reason is not None
                    and not (llama_state and llama_state.settled)
                    and (
                        flush := getattr(
                            self.tool_parser, "flush_streaming_content", None
                        )
                    )
                ):
                    suffix = flush(current_text)
                    if suffix:
                        if isinstance(tool_result, list):
                            tool_result.append((suffix, None, None))
                        elif tool_result:
                            tool_result = [tool_result, (suffix, None, None)]
                        else:
                            tool_result = (suffix, None, None)
                if (
                    finish_reason is not None
                    and not streamed
                    and not (llama_state and llama_state.settled)
                    and (
                        flush_calls := getattr(
                            self.tool_parser, "flush_streaming_tool_calls", None
                        )
                    )
                ):
                    late = flush_calls(current_text, finish_reason)
                    if late:
                        if isinstance(tool_result, list):
                            tool_result = tool_result + late
                        elif tool_result:
                            tool_result = [tool_result, *late]
                        else:
                            tool_result = late
                previous_texts[-1] = current_text
        finally:
            prompt_opens_reasoning_var.reset(prompt_reasoning_token)
            request_tool_state_var.reset(state_token)
            request_tools_var.reset(token)
        if tool_result is None and not finish_reason:
            return []
        tool_calls: List[ToolCallDelta] = []
        text_parts: List[str] = []
        preceding: List[ChatCompletionChunkDelta] = []
        if isinstance(tool_result, list):
            tool_results = tool_result
        elif tool_result is not None:
            tool_results = [tool_result]
        else:
            tool_results = []
        emitted_calls = 0
        ignored_incomplete_tool_call = False
        for tool_event in tool_results:
            if len(tool_event) == 4:
                parsed_content, func, args, tool_call_index = tool_event
                if func and tool_call_state is not None and tool_call_index is not None:
                    tool_call_state["next_index"] = max(
                        tool_call_state.get("next_index", 0), tool_call_index + 1
                    )
            else:
                parsed_content, func, args = tool_event
                tool_call_index = None
            if func and tool_call_index is None:
                if tool_call_state is None:
                    tool_call_index = emitted_calls
                else:
                    tool_call_index = tool_call_state.get("next_index", 0)
                    tool_call_state["next_index"] = tool_call_index + 1
            if func:
                # A caller without streaming state cannot reuse the same call ID
                # when the completed arguments arrive. Preserve its historical
                # one-shot behavior instead of finalizing an empty placeholder.
                if args is None and tool_call_state is None:
                    ignored_incomplete_tool_call = True
                    continue
                function_name: Optional[str] = func
                include_metadata = True
                if tool_call_state is None:
                    call_id = f"call_{uuid.uuid4()}"
                else:
                    call_ids = tool_call_state.setdefault("call_ids", {})
                    call_id = call_ids.get(tool_call_index)
                    if call_id is None:
                        call_id = call_ids[tool_call_index] = f"call_{uuid.uuid4()}"
                    sent_names = tool_call_state.setdefault("sent_names", set())
                    if tool_call_index in sent_names:
                        function_name = None
                    else:
                        sent_names.add(tool_call_index)
                    sent_metadata = tool_call_state.get("sent_metadata")
                    if sent_metadata is None:
                        sent_metadata = tool_call_state["sent_metadata"] = set()
                    include_metadata = tool_call_index not in sent_metadata
                    if include_metadata:
                        sent_metadata.add(tool_call_index)

                if isinstance(args, ToolArgumentsDelta):
                    arguments = args.value
                else:
                    arguments = (
                        "" if args is None else json.dumps(args, ensure_ascii=False)
                    )
                function_delta: ToolCallDeltaFunction = {"arguments": arguments}
                if function_name is not None:
                    function_delta["name"] = function_name
                tool_call_delta: ToolCallDelta = {
                    "index": tool_call_index,
                    "function": function_delta,
                }
                if include_metadata:
                    tool_call_delta["id"] = call_id
                    tool_call_delta["type"] = "function"
                # A client buffering a text preamble can skip the entire delta,
                # losing the call's ID, name and first argument fragment.
                if split_content and text_parts:
                    preceding.append(
                        {
                            "role": "assistant",
                            "content": "".join(text_parts),
                            "tool_calls": [],
                        }
                    )
                    text_parts = []
                tool_calls.append(tool_call_delta)
                emitted_calls += 1
            elif parsed_content:
                if split_content and tool_calls:
                    preceding.append(
                        {"role": "assistant", "content": "", "tool_calls": tool_calls}
                    )
                    tool_calls = []
                text_parts.append(parsed_content)

        if (
            ignored_incomplete_tool_call
            and not tool_calls
            and not text_parts
            and not finish_reason
        ):
            return []

        if emitted_calls:
            if tool_call_state is None:
                # Keep compatibility with one-shot streaming callers.
                finish_reason = "tool_calls"
            else:
                tool_call_state["seen"] = True
        if finish_reason == "stop" and tool_call_state and tool_call_state.get("seen"):
            finish_reason = "tool_calls"

        final_delta: ChatCompletionChunkDelta = {
            "role": "assistant",
            "content": "".join(text_parts),
            "tool_calls": tool_calls,
        }

        # For tool completion chunks, use None for usage, actual values for stop
        if finish_reason == "tool_calls":
            usage = None
        else:
            usage = self._sanitize_usage(c.get("usage"))
        last = {
            "id": _id,
            "model": model_uid,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "choices": [
                {
                    "index": 0,
                    "delta": final_delta,
                    # The streaming tool-completion helpers already converted
                    # legacy completion logprobs to the chat ``content[]`` shape
                    # via `_to_chat_completion_chunk`; pass it through unchanged
                    # here so a real logprob is not collapsed to ``{"content": []}``.
                    "logprobs": c["choices"][0].get("logprobs"),
                    "finish_reason": finish_reason,
                    **(
                        {"stop_sequence": c["choices"][0]["stop_sequence"]}
                        if "stop_sequence" in c["choices"][0]
                        else {}
                    ),
                }
            ],
            "usage": usage,
        }
        # Only the final delta carries the engine's finish and stop fields.
        # Muse assigns visible logprobs after the text and calls are split.
        chunks = []
        for delta in preceding:
            choice = {
                "index": 0,
                "delta": delta,
                "logprobs": None,
                "finish_reason": None,
            }
            chunks.append({**last, "choices": [choice], "usage": None})
        if chunks and finish_reason is None:
            chunks[0]["usage"] = usage
            last["usage"] = None
        chunks.append(last)
        if c["choices"][0].get("logprobs") and isinstance(
            getattr(self, "reasoning_parser", None), MuseReasoningParser
        ):
            MuseReasoningParser.distribute_logprobs(chunks, c["choices"][0]["logprobs"])
        return cast(List[ChatCompletionChunk], chunks)

    def _post_process_completion(
        self,
        model_family,
        model_uid,
        c,
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        parse_tools_after_reasoning: bool = False,
    ):
        if not self.tool_parser:
            return self._to_chat_completion(c, self.reasoning_parser)

        # Restore the start tag that the prompt opened, as the streaming tool
        # path and the path without tools do.
        if self.reasoning_parser:
            c = self.reasoning_parser.prepare_reasoning_content(c)

        _id = str(uuid.uuid4())
        # With n > 1 the completion holds one choice per sample; parse each.
        choices = [
            self._post_process_completion_choice(
                c,
                choice,
                choice.get("index", i),
                tools,
                parse_tools_after_reasoning=parse_tools_after_reasoning,
            )
            for i, choice in enumerate(c["choices"])
        ]

        # For tool completion chunks, use actual usage values when available
        usage = self._sanitize_usage(c.get("usage"))
        if not usage or not isinstance(usage, dict) or "prompt_tokens" not in usage:
            usage = {
                "prompt_tokens": -1,
                "completion_tokens": -1,
                "total_tokens": -1,
            }
        return {
            "id": "chat" + f"cmpl-{_id}",
            "model": model_uid,
            "object": "chat.completion",
            "created": int(time.time()),
            "choices": choices,
            "usage": usage,
        }

    def _post_process_completion_choice(
        self,
        c,
        choice,
        index: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        parse_tools_after_reasoning: bool = False,
    ) -> Dict[str, Any]:
        reasoning_content = None
        reasoning_prefix = ""

        text = choice["text"]
        parser = self.reasoning_parser
        show_reasoning = parser and parser.check_content_parser()
        reasoning_stripped = bool(
            parser
            and (
                show_reasoning
                or (
                    parse_tools_after_reasoning
                    and tools
                    and parser.is_enable_thinking()
                )
            )
        )
        if reasoning_stripped:
            reasoning, final_text = parser.extract_reasoning_content(text)
            final_text = final_text or ""
            if show_reasoning:
                reasoning_content = reasoning
            else:
                reasoning_prefix = text[: len(text) - len(final_text)]
            text = final_text
        elif parser and self._starts_with_inline_reasoning(text):
            final_text = text.partition(parser.reasoning_end_tag)[2]
            reasoning_prefix = text[: len(text) - len(final_text)]
            text = final_text
            reasoning_stripped = True

        # Then, extract tool calls from the processed text (without thinking tags)
        tool_calls = []
        failed_contents = []
        token = request_tools_var.set(tools)
        prompt_reasoning_token = prompt_opens_reasoning_var.set(
            not reasoning_stripped and self._tool_prompt_opens_reasoning()
        )
        truncated_token = output_truncated_var.set(
            choice.get("finish_reason") == "length"
        )
        try:
            if isinstance(self.tool_parser, Glm4ToolParser) and "name" in c:
                tool_result = self.tool_parser.extract_tool_calls(c)
            else:
                tool_result = self.tool_parser.extract_tool_calls(text)
        finally:
            output_truncated_var.reset(truncated_token)
            prompt_opens_reasoning_var.reset(prompt_reasoning_token)
            request_tools_var.reset(token)

        # Process tool results
        for tool_content, func, args in tool_result:
            if func:
                tool_calls.append(
                    {
                        "id": f"call_{str(uuid.uuid4())}",
                        "type": "function",
                        "function": {
                            "name": func,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
            else:
                if tool_content:
                    failed_contents.append(tool_content)

        # Some parsers filter protocol markers even when no call was recovered.
        if tool_calls or getattr(self.tool_parser, "filters_plain_text", False):
            content = "".join(failed_contents)
        else:
            # For non-tool calls, use the processed content from reasoning parser
            content = text

        # Like the streaming path, keep "length" so a client can tell that
        # the output, possibly a later call, was cut off.
        finish_reason = choice.get("finish_reason") or "stop"
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        m = {
            "role": "assistant",
            "content": reasoning_prefix + content if reasoning_prefix else content,
            "tool_calls": tool_calls,
        }
        # add only reasoning_content is None
        if reasoning_content is not None:
            m["reasoning_content"] = reasoning_content

        logprobs = _completion_logprobs_to_chat_logprobs(choice.get("logprobs"))
        if isinstance(parser, MuseReasoningParser):
            logprobs = parser.visible_logprobs(
                logprobs, choice["text"], content, source=choice.get("logprobs")
            )
        return {
            "index": index,
            "message": m,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
            **(
                {"stop_sequence": choice["stop_sequence"]}
                if "stop_sequence" in choice
                else {}
            ),
        }

    @staticmethod
    def _get_audio_url(audio_url: Union[str, Dict[str, str]]) -> str:
        return audio_url if isinstance(audio_url, str) else audio_url["url"]

    def _transform_messages(
        self,
        messages: Union[List[ChatCompletionMessage], List[dict]],
    ):
        transformed_messages = []
        for msg in messages:
            new_content = []
            content = msg.get("content")
            if isinstance(content, str):
                new_content.append({"type": "text", "text": content})
            elif isinstance(content, List):
                for item in content:  # type: ignore
                    if "text" in item:
                        new_content.append({"type": "text", "text": item["text"]})
                    elif "image_url" in item:
                        new_content.append(
                            {"type": "image", "image": item["image_url"]["url"]}
                        )
                    elif "video_url" in item:
                        new_content.append(
                            {"type": "video", "video": item["video_url"]["url"]}
                        )
                    elif "audio_url" in item:
                        new_content.append(
                            {
                                "type": "audio",
                                "audio": self._get_audio_url(item["audio_url"]),
                            }
                        )
                    else:
                        logger.warning(
                            "Unknown message type, message: %s, this message may be ignored",
                            msg,
                        )
            new_message = dict(msg)
            if msg.get("tool_calls") is not None:
                new_message["tool_calls"] = self._normalize_tool_calls(
                    msg["tool_calls"]
                )
            new_message["content"] = new_content if new_content else None
            if (
                not new_content
                and new_message.get("role") == "assistant"
                and new_message.get("tool_calls")
            ):
                # Tool-only turns are valid; vision templates cannot iterate null.
                new_message["content"] = ""
            transformed_messages.append(new_message)

        return transformed_messages

    @staticmethod
    def _normalize_tool_calls(tool_calls: Any) -> Any:
        if isinstance(tool_calls, (str, bytes)):
            return tool_calls
        if isinstance(tool_calls, dict):
            tool_calls = [tool_calls]
        try:
            normalized_tool_calls = list(tool_calls)
        except TypeError:
            return tool_calls

        for index, tool_call in enumerate(normalized_tool_calls):
            if not isinstance(tool_call, dict):
                continue

            normalized_tool_call = dict(tool_call)
            function = normalized_tool_call.get("function")
            if isinstance(function, dict) and "arguments" in function:
                target = dict(function)
                is_function_target = True
            else:
                target = normalized_tool_call
                is_function_target = False
            arguments = target.get("arguments")

            if isinstance(arguments, (str, bytes)):
                if not arguments or not arguments.strip():
                    arguments = {}
                else:
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Tool call arguments must be a valid JSON object"
                        ) from exc
            elif arguments is not None and not isinstance(arguments, dict):
                try:
                    arguments = dict(arguments)
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "Tool call arguments must be a mapping or JSON object string"
                    ) from exc

            if arguments is not None and not isinstance(arguments, dict):
                raise TypeError("Tool call arguments must decode to a JSON object")

            if "arguments" in target:
                target["arguments"] = arguments
            if is_function_target:
                normalized_tool_call["function"] = target
            normalized_tool_calls[index] = normalized_tool_call

        return normalized_tool_calls

    def _keeps_reasoning_inline(self) -> bool:
        """Return whether reasoning stays in the content, with its tags."""
        parser = self.reasoning_parser
        return bool(
            parser
            and parser.reasoning_start_tag
            and parser.reasoning_end_tag
            # Hy4 hides reasoning when parsing is disabled. Its tool parser
            # tracks the prompt and skips the hidden prefix itself.
            and not isinstance(self.tool_parser, Hy4ToolParser)
            and not parser.check_content_parser()
        )

    def _starts_with_inline_reasoning(self, text: str) -> bool:
        """Return whether ``text`` starts with reasoning kept in the content.

        Tool parsers must not read it: a call that the model drafts while it is
        thinking is not a call to execute.
        """
        if not self._keeps_reasoning_inline():
            return False
        assert self.reasoning_parser is not None
        return bool(
            chat_context_var.get({}).get(PROMPT_OPENS_REASONING_CONTEXT_KEY)
        ) or text.lstrip().startswith(self.reasoning_parser.reasoning_start_tag.strip())

    def _split_tool_chunk(
        self, chat_chunk: ChatCompletionChunk, tool_call_state: Dict[str, Any]
    ) -> Tuple[Optional[ChatCompletionChunk], Optional[ChatCompletionChunk]]:
        """Split a delta into reasoning and the text that the tool parser reads."""
        if (
            tool_call_state.get("after_inline_reasoning")
            or not chat_chunk.get("choices")
            or not self._keeps_reasoning_inline()
        ):
            return self._split_reasoning_tool_chunk(chat_chunk)

        assert self.reasoning_parser is not None
        start_tag = self.reasoning_parser.reasoning_start_tag.strip()
        end_tag = self.reasoning_parser.reasoning_end_tag
        choice = chat_chunk["choices"][0]
        delta = choice["delta"]
        text = delta.get("content") or ""
        # Sent reasoning, of which only a possible piece of the end tag is kept.
        sent = tool_call_state.get("inline_reasoning")
        if sent is None:
            pending = tool_call_state.pop("undecided_chunk", None)
            if pending is not None:
                text = pending["choices"][0]["delta"]["content"] + text
            if not self._starts_with_inline_reasoning(text):
                if choice["finish_reason"] is None and start_tag.startswith(
                    text.lstrip()
                ):
                    # The rest of the start tag can still follow.
                    # Keep the original stream identity if EOF arrives before
                    # another choice can disambiguate this prefix.
                    tool_call_state["undecided_chunk"] = {
                        **{k: v for k, v in chat_chunk.items() if k != "usage"},
                        "choices": [{**choice, "delta": {"content": text}}],
                    }
                    delta["content"] = ""
                    return chat_chunk, None
                tool_call_state["after_inline_reasoning"] = True
                delta["content"] = text
                return None, chat_chunk
            sent = ""

        end = (sent + text).find(end_tag)
        if end == -1:
            tool_call_state["inline_reasoning"] = (sent + text)[1 - len(end_tag) :]
            delta["content"] = text
            return chat_chunk, None
        tool_call_state["after_inline_reasoning"] = True
        end += len(end_tag) - len(sent)
        delta["reasoning_content"], delta["content"] = text[:end], text[end:]
        reasoning_chunk, tool_chunk = self._split_reasoning_tool_chunk(chat_chunk)
        assert reasoning_chunk is not None
        reasoning_choice = reasoning_chunk["choices"][0]
        reasoning_delta = reasoning_choice["delta"]
        reasoning_delta["content"] = reasoning_delta.pop("reasoning_content")
        if tool_chunk is not None:
            tool_chunk["choices"][0]["delta"].pop("reasoning_content")
            reasoning_choice["finish_reason"] = None
        return reasoning_chunk, tool_chunk

    @staticmethod
    def _split_reasoning_tool_chunk(
        chat_chunk: ChatCompletionChunk,
    ) -> Tuple[Optional[ChatCompletionChunk], Optional[ChatCompletionChunk]]:
        """Split a delta that crosses from reasoning into tool-call content."""
        if not chat_chunk.get("choices"):
            return None, chat_chunk

        choice = chat_chunk["choices"][0]
        delta = choice["delta"]
        reasoning_content = delta.get("reasoning_content")
        if reasoning_content is None:
            return None, chat_chunk

        content = delta.get("content")
        if not content:
            return chat_chunk, None

        reasoning_choices = list(chat_chunk["choices"])
        reasoning_choices[0] = cast(
            ChatCompletionChunkChoice,
            {
                **choice,
                "delta": {**delta, "content": None},
            },
        )
        content_choices = list(chat_chunk["choices"])
        content_choices[0] = cast(
            ChatCompletionChunkChoice,
            {
                **choice,
                "delta": {**delta, "reasoning_content": None},
            },
        )
        return (
            cast(ChatCompletionChunk, {**chat_chunk, "choices": reasoning_choices}),
            cast(ChatCompletionChunk, {**chat_chunk, "choices": content_choices}),
        )

    def _to_tool_completion_chunks(
        self,
        chunks: Iterator[CompletionChunk],
        ctx: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Iterator[ChatCompletionChunk]:
        def set_context():
            if ctx:
                chat_context_var.set(ctx)

        previous_texts = [""]
        previous_tools_texts = [""]
        tool_call_state: Dict[str, Any] = {"seen": False}
        fallback_chunk: Optional[CompletionChunk] = None
        tracker = _StreamMetadata(ctx)
        if self.reasoning_parser:
            set_context()
            # Observe the raw stream before a reasoning parser can replace a
            # chunk. Without a parser we can observe it directly in the loop.
            chunks = self.reasoning_parser.prepare_reasoning_content_sync(
                tracker.track(chunks)
            )
        choice_chunk_idx = 0
        first_usage = None
        for completion_chunk in chunks:
            set_context()
            if not self.reasoning_parser:
                completion_chunk = tracker.observe(completion_chunk)
            if not completion_chunk.get("choices"):
                pending = tool_call_state.pop("undecided_chunk", None)
                if pending is not None:
                    yield tracker.stamp(pending)
                if completion_chunk.get("usage") is not None:
                    yield self._get_usage_chat_completion_chunk(
                        completion_chunk, fallback_chunk
                    )
                else:
                    yield tracker.stamp(
                        self._get_final_chat_completion_chunk(
                            completion_chunk, fallback_chunk
                        )
                    )
                continue

            fallback_chunk = completion_chunk
            chat_chunk = self._to_chat_completion_chunk(
                completion_chunk,
                self.reasoning_parser,
                previous_texts,
                ensure_role=choice_chunk_idx == 0,
            )
            if choice_chunk_idx == 0 and ctx and ctx.get("_anthropic_request"):
                first_usage = self._sanitize_usage(completion_chunk.get("usage"))
            choice_chunk_idx += 1
            reasoning_chunk, tool_chunk = self._split_tool_chunk(
                chat_chunk, tool_call_state
            )
            if reasoning_chunk is not None:
                if isinstance(self.reasoning_parser, MuseReasoningParser):
                    reasoning_chunk["choices"][0]["logprobs"] = None
                yield tracker.stamp(reasoning_chunk, first_usage)
                first_usage = None
            if tool_chunk is None:
                continue
            for processed_chunk in self._post_process_completion_chunks(
                self.model_family,
                self.model_uid,
                tool_chunk,
                previous_texts=previous_tools_texts,
                tool_call_state=tool_call_state,
                tools=tools,
            ):
                yield tracker.stamp(processed_chunk, first_usage)
                first_usage = None

        pending = tool_call_state.pop("undecided_chunk", None)
        if pending is not None:
            yield tracker.stamp(pending)

    async def _async_to_tool_completion_chunks(
        self,
        chunks: AsyncGenerator[CompletionChunk, None],
        ctx: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        def set_context():
            if ctx:
                chat_context_var.set(ctx)

        i = 0
        first_usage = None
        previous_texts = [""]
        previous_tools_texts = [""]
        tool_call_state: Dict[str, Any] = {"seen": False}
        full_text = ""
        fallback_chunk: Optional[CompletionChunk] = None
        tracker = _StreamMetadata(ctx)
        upstream_chunks = tracker.atrack(chunks) if self.reasoning_parser else chunks
        try:
            if self.reasoning_parser:
                set_context()
                chunks = self.reasoning_parser.prepare_reasoning_content_streaming(
                    upstream_chunks
                )
            async for completion_chunk in chunks:
                set_context()
                if not self.reasoning_parser:
                    completion_chunk = tracker.observe(completion_chunk)
                if not completion_chunk.get("choices"):
                    pending = tool_call_state.pop("undecided_chunk", None)
                    if pending is not None:
                        yield tracker.stamp(pending)
                    if completion_chunk.get("usage") is not None:
                        yield self._get_usage_chat_completion_chunk(
                            completion_chunk, fallback_chunk
                        )
                    else:
                        yield tracker.stamp(
                            self._get_final_chat_completion_chunk(
                                completion_chunk, fallback_chunk
                            )
                        )
                    continue

                fallback_chunk = completion_chunk
                chat_chunk = self._to_chat_completion_chunk(
                    completion_chunk,
                    self.reasoning_parser,
                    previous_texts,
                    ensure_role=i == 0,
                )
                if i == 0 and ctx and ctx.get("_anthropic_request"):
                    first_usage = self._sanitize_usage(completion_chunk.get("usage"))
                i += 1
                reasoning_chunk, tool_chunk = self._split_tool_chunk(
                    chat_chunk, tool_call_state
                )
                if reasoning_chunk is not None:
                    if isinstance(self.reasoning_parser, MuseReasoningParser):
                        reasoning_chunk["choices"][0]["logprobs"] = None
                    yield tracker.stamp(reasoning_chunk, first_usage)
                    first_usage = None
                if tool_chunk is None:
                    continue
                for processed_chunk in self._post_process_completion_chunks(
                    self.model_family,
                    self.model_uid,
                    tool_chunk,
                    previous_texts=previous_tools_texts,
                    tool_call_state=tool_call_state,
                    tools=tools,
                ):
                    yield tracker.stamp(processed_chunk, first_usage)
                    first_usage = None
            pending = tool_call_state.pop("undecided_chunk", None)
            if pending is not None:
                yield tracker.stamp(pending)
            logger.debug("Chat finished, output: %s", full_text)
        finally:
            # Keep request cleanup deterministic when the converted tool stream
            # is closed before the model stream is exhausted.
            await upstream_chunks.aclose()


def get_model_version(
    model_name: str,
    model_format: str,
    model_size_in_billions: Union[str, int],
    quantization: str,
) -> str:
    return f"{model_name}--{model_size_in_billions}B--{model_format}--{quantization}"


def _decode_image(_url):
    return _decode_image_without_rgb(_url).convert("RGB")


def _decode_image_without_rgb(_url):
    return apply_exif_orientation(Image.open(BytesIO(load_media_bytes(_url))))


@typing.no_type_check
def generate_completion_chunk(
    chunk_text: Optional[str],
    finish_reason: Optional[str],
    chunk_id: str,
    model_uid: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    has_choice: bool = True,
    has_content: bool = True,
    stop_sequence: Optional[str] = None,
):
    choices = []
    if has_choice:
        choice = (
            CompletionChoice(
                text=chunk_text, index=0, logprobs=None, finish_reason=finish_reason
            )
            if has_content
            else CompletionChoice(index=0, logprobs=None, finish_reason=finish_reason)
        )
        if stop_sequence is not None:
            choice["stop_sequence"] = stop_sequence
        choices.append(choice)
    return CompletionChunk(
        id=chunk_id,
        object="text_completion",
        created=int(time.time()),
        model=model_uid,
        choices=choices,
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


def generate_completion(
    model_uid: str,
    response: str,
    prompt_tokens=-1,
    completion_tokens=-1,
    total_tokens=-1,
    finish_reason="stop",
) -> Completion:
    return Completion(
        id=str(uuid.uuid1()),
        object="text_completion",
        created=int(time.time()),
        model=model_uid,
        choices=[
            CompletionChoice(
                text=response, index=0, logprobs=None, finish_reason=finish_reason
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


def generate_chat_completion(
    model_uid: str,
    response: str,
    prompt_tokens=-1,
    completion_tokens=-1,
    total_tokens=-1,
    finish_reason="stop",
) -> ChatCompletion:
    return ChatCompletion(
        id="chat" + str(uuid.uuid1()),
        object="chat.completion",
        created=int(time.time()),
        model=model_uid,
        choices=[
            ChatCompletionChoice(
                index=0,
                message={"role": "assistant", "content": response},
                finish_reason=finish_reason,
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


@functools.lru_cache
def get_stop_token_ids_from_config_file(model_path: str) -> Optional[List[int]]:
    from transformers import GenerationConfig as TransformersGenerationConfig

    try:
        transformers_config = TransformersGenerationConfig.from_pretrained(model_path)
        if transformers_config.eos_token_id is not None:
            stop_token_ids = (
                transformers_config.eos_token_id
                if isinstance(transformers_config.eos_token_id, list)
                else [transformers_config.eos_token_id]
            )
            return stop_token_ids
        return None
    except OSError as e:
        logger.warning(
            "Failed to load model config from path %s: %s. Stop tokens will not be applied.",
            model_path,
            e,
        )
        return None


def normalize_stop_sequences(
    stop: Optional[Union[str, List[str]]],
) -> List[str]:
    """Normalize an OpenAI ``stop`` value to non-empty stop strings."""
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [item for item in stop if isinstance(item, str) and item]
    return []


def strip_empty_stop_strings(
    stop: Optional[Union[str, List[str]]],
) -> Optional[Union[str, List[str]]]:
    """Drop empty stop strings while keeping a non-empty string as a string."""
    if isinstance(stop, str):
        return stop if stop else []
    if isinstance(stop, list):
        return [item for item in stop if item != ""]
    return stop


def drop_repeated_bos(prompt: Any, tokenizer: Any) -> Any:
    """Drop the BOS text of a rendered chat prompt if encoding adds it again.

    Chat templates write the BOS token themselves, and engines encode the
    rendered text with the tokenizer's default special tokens. Tokenizers that
    add a BOS (Llama, Mistral, MiniCPM5) would start it with two.
    """
    bos_token = getattr(tokenizer, "bos_token", None)
    if (
        not isinstance(prompt, str)
        or not isinstance(bos_token, str)
        or not bos_token
        or not prompt.startswith(bos_token)
    ):
        return prompt
    bos_token_id = tokenizer.bos_token_id
    # The "a" separates the BOS from an EOS with the same id at the end.
    if list(tokenizer.encode(bos_token + "a"))[:2] == [bos_token_id, bos_token_id]:
        return prompt[len(bos_token) :]
    return prompt


def normalize_response_format(
    response_format: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Normalize OpenAI-style response_format into a simple dict.
    Returns:
        None if missing/unsupported, or a dict with keys:
            - type: "json_schema" | "json_object"
            - schema_dict: dict (only for json_schema)
    """
    if not response_format or not isinstance(response_format, dict):
        return None

    fmt_type = response_format.get("type")
    if fmt_type not in ("json_schema", "json_object"):
        return None

    normalized: Dict[str, Any] = {"type": fmt_type}
    if fmt_type == "json_schema":
        schema_block = response_format.get("json_schema") or {}
        schema_dict = schema_block.get("schema_") or schema_block.get("schema")
        if schema_dict:
            normalized["schema_dict"] = schema_dict
    return normalized


def parse_messages(messages: List[Dict]) -> Tuple:
    """
    Some older models still follow the old way of parameter passing.
    This function helps to parse out the needed information from OpenAI-compatible `messages`.
    """
    system_messages = [mess["content"] for mess in messages if mess["role"] == "system"]
    content_messages = [mess for mess in messages if mess["role"] != "system"]
    prompt = content_messages[-1]["content"]
    system_prompt = ". ".join(system_messages) if system_messages else None
    chat_history = content_messages[:-1]
    return prompt, system_prompt, chat_history


@functools.lru_cache
def _load_deepseekv4_encoding_module(model_path: str):
    module_path = os.path.join(
        model_path,
        "encoding",
        "encoding_dsv4.py",  # type: ignore
    )
    if not os.path.exists(module_path):
        raise FileNotFoundError(
            f"Missing {module_path}.Please verify the model repository files."
        )
    spec = importlib.util.spec_from_file_location("encoding_dsv4", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load encoding_dsv4 module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
