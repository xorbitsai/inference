# Copyright 2022-2026 Xinference Holdings Pte. Ltd
"""Stateless OpenAI Responses API on top of chat completions (Codex CLI, openai SDK).

Mapping follows xeonvs/responses-proxy; events match Codex's codex-api SSE parser."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Set

_UNSUPPORTED_FIELDS = ("previous_response_id", "conversation", "prompt")
_TEXT_PART_TYPES = {"input_text", "output_text", "text", "summary_text", "refusal"}
_ECHO_FIELDS = (
    "instructions",
    "max_output_tokens",
    "metadata",
    "parallel_tool_calls",
    "reasoning",
    "temperature",
    "text",
    "tool_choice",
    "tools",
    "top_p",
)


class ResponsesProtocolError(ValueError):
    def __init__(
        self,
        message: str,
        status_code: int = 400,
        param: Optional[str] = None,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.param = param
        self.code = code


@dataclass
class ResponsesRequest:
    model: str
    stream: bool
    chat_body: Dict[str, Any]
    custom_tools: Set[str]
    echo: Dict[str, Any]
    namespaced: Dict[str, tuple[str, str]] = field(default_factory=dict)
    response_id: str = field(default_factory=lambda: f"resp_{uuid.uuid4().hex}")
    created_at: int = field(default_factory=lambda: int(time.time()))


def responses_error(
    message: str,
    error_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "error": {"message": message, "type": error_type, "param": param, "code": code}
    }


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesProtocolError("Message content must be a string or an array")
    parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in _TEXT_PART_TYPES:
            parts.append(part.get("text") or part.get("refusal") or "")
    return "\n".join(parts)


def _content_parts(content: List[Any]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            raise ResponsesProtocolError("Content parts must be JSON objects")
        part_type = part.get("type")
        if part_type in _TEXT_PART_TYPES:
            parts.append({"type": "text", "text": part.get("text") or ""})
        elif part_type == "input_image":
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not url:
                raise ResponsesProtocolError(
                    "input_image requires image_url; file_id is not supported"
                )
            image: Dict[str, Any] = {"url": url}
            if part.get("detail"):
                image["detail"] = part["detail"]
            parts.append({"type": "image_url", "image_url": image})
        else:
            raise ResponsesProtocolError(f"Unsupported content part type: {part_type}")
    return parts


def _user_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesProtocolError("Message content must be a string or an array")
    parts = _content_parts(content)
    if all(part["type"] == "text" for part in parts):
        return "\n".join(part["text"] for part in parts)
    return parts


def _tool_output(output: Any) -> tuple[str, List[Dict[str, Any]]]:
    """Split a tool output into its text and its image parts."""
    if isinstance(output, str):
        return output, []
    if not isinstance(output, list):
        return json.dumps(output, ensure_ascii=False), []
    parts = _content_parts(output)
    text = "\n".join(part["text"] for part in parts if part["type"] == "text")
    return text, [part for part in parts if part["type"] == "image_url"]


def _reasoning_text(item: Dict[str, Any]) -> str:
    parts = []
    for key in ("summary", "content"):
        value = item.get(key)
        if not isinstance(value, list):
            continue
        for part in value:
            text = part.get("text") if isinstance(part, dict) else None
            if isinstance(text, str) and text:
                parts.append(text)
    return "\n".join(parts)


def _normalize_system(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    leading = 0
    while leading < len(messages) and messages[leading]["role"] == "system":
        leading += 1
    head = [m["content"] for m in messages[:leading] if m["content"]]
    # Many chat templates reject a system message anywhere but first, e.g.
    # Codex's mid-session <model_switch> developer message.
    rest = [
        {"role": "user", "content": m["content"]} if m["role"] == "system" else m
        for m in messages[leading:]
    ]
    return ([{"role": "system", "content": "\n\n".join(head)}] if head else []) + rest


def _flat_name(namespace: Optional[str], name: str) -> str:
    if not namespace:
        return name
    return namespace + name if namespace.endswith("__") else f"{namespace}__{name}"


def _input_to_messages(instructions: Any, raw_input: Any) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if instructions:
        if not isinstance(instructions, str):
            raise ResponsesProtocolError("instructions must be a string")
        messages.append({"role": "system", "content": instructions})
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
        return messages
    if not isinstance(raw_input, list):
        raise ResponsesProtocolError("input must be a string or an array of items")

    pending_calls: List[Dict[str, Any]] = []
    tool_outputs: List[Dict[str, Any]] = []
    tool_images: List[Dict[str, Any]] = []
    pending_reasoning: Optional[str] = None
    # A stream can interleave text and reasoning with calls. Keep them on
    # the same assistant message until the batch of tool results starts.
    open_assistant: Optional[Dict[str, Any]] = None

    def flush() -> None:
        nonlocal pending_reasoning, open_assistant
        if pending_calls:
            if open_assistant is None:
                open_assistant = {"role": "assistant", "content": None}
                messages.append(open_assistant)
            open_assistant["tool_calls"] = list(pending_calls)
            pending_calls.clear()
        if open_assistant is not None:
            if pending_reasoning:
                open_assistant["reasoning_content"] = pending_reasoning
                pending_reasoning = None
            open_assistant = None
        if tool_outputs:
            messages.extend(tool_outputs)
            tool_outputs.clear()
        # Chat tool messages carry text only, so images a tool returned follow
        # the whole batch of results as one user message.
        if tool_images:
            messages.append({"role": "user", "content": list(tool_images)})
            tool_images.clear()

    for item in raw_input:
        if not isinstance(item, dict):
            raise ResponsesProtocolError("input items must be JSON objects")
        item_type = item.get("type") or ("message" if "role" in item else None)
        in_call_batch = bool(pending_calls and not tool_outputs)
        if item_type == "message":
            role = item.get("role")
            content = item.get("content")
            if role != "assistant" or not in_call_batch:
                flush()
            if role in ("system", "developer"):
                messages.append({"role": "system", "content": _text(content)})
            elif role == "user":
                messages.append({"role": "user", "content": _user_content(content)})
            elif role == "assistant":
                if open_assistant is None:
                    open_assistant = {"role": "assistant", "content": ""}
                    messages.append(open_assistant)
                open_assistant["content"] += _text(content)
                continue
            else:
                raise ResponsesProtocolError(f"Unsupported message role: {role}")
            pending_reasoning = None
        elif item_type == "reasoning":
            if not in_call_batch:
                flush()
            text = _reasoning_text(item)
            if text:
                pending_reasoning = (
                    f"{pending_reasoning}\n{text}" if pending_reasoning else text
                )
        elif item_type in ("function_call", "custom_tool_call"):
            # Outputs already seen mean this call was made after them, not in
            # parallel with the pending ones.
            if tool_outputs:
                flush()
            arguments = (
                item.get("arguments") or "{}"
                if item_type == "function_call"
                else json.dumps({"input": item.get("input") or ""}, ensure_ascii=False)
            )
            name = _flat_name(item.get("namespace"), item.get("name") or "")
            pending_calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        elif item_type in ("function_call_output", "custom_tool_call_output"):
            text, images = _tool_output(item.get("output"))
            if images:
                text = text or f"The tool returned {len(images)} image(s)."
                tool_images.append(
                    {
                        "type": "text",
                        "text": f"Images from tool call {item.get('call_id')}:",
                    }
                )
                tool_images.extend(images)
            tool_outputs.append(
                {"role": "tool", "tool_call_id": item.get("call_id"), "content": text}
            )
        elif item_type == "item_reference":
            raise ResponsesProtocolError(
                "item_reference needs stored responses, which are not supported",
                code="unsupported_parameter",
            )
        else:
            # Hosted-tool items (web_search_call, local_shell_call, ...) have no chat
            # equivalent; rejecting them would break histories that contain them.
            continue
    flush()
    return _normalize_system(messages)


def _chat_tool(tool: Dict[str, Any], name: str) -> Dict[str, Any]:
    if tool.get("type") == "function":
        function: Dict[str, Any] = {
            "name": name,
            "parameters": tool.get("parameters")
            or {"type": "object", "properties": {}},
        }
        if tool.get("description"):
            function["description"] = tool["description"]
        if tool.get("strict") is not None:
            function["strict"] = tool["strict"]
        return {"type": "function", "function": function}
    description = tool.get("description") or ""
    fmt = tool.get("format") or {}
    if fmt.get("type") == "grammar" and fmt.get("definition"):
        description += (
            f"\n\nThe input must follow this {fmt.get('syntax', '')} "
            f"grammar:\n{fmt['definition']}"
        )
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description.strip(),
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            },
        },
    }


def _convert_tools(
    raw_tools: Any,
) -> tuple[List[Dict[str, Any]], Set[str], Dict[str, tuple[str, str]]]:
    tools: List[Dict[str, Any]] = []
    custom: Set[str] = set()
    namespaced: Dict[str, tuple[str, str]] = {}
    identities: Dict[str, tuple[Optional[str], str, str]] = {}

    def add(tool: Any, namespace: Optional[str] = None) -> None:
        if not isinstance(tool, dict):
            raise ResponsesProtocolError("tools must be JSON objects")
        # Hosted tools (web_search, file_search, mcp, ...) have no chat
        # equivalent here; the model simply does not see them.
        if tool.get("type") not in ("function", "custom"):
            return
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ResponsesProtocolError(f"{tool['type']} tools require a name")
        flat = _flat_name(namespace, name)
        # Tool choices and returned calls can only refer to the flattened name.
        identity = (namespace, name, tool["type"])
        if identities.setdefault(flat, identity) != identity:
            raise ResponsesProtocolError(
                f"Multiple tools map to the same chat function name: {flat}",
                param="tools",
            )
        if namespace:
            namespaced[flat] = (namespace, name)
        if tool["type"] == "custom":
            custom.add(flat)
        tools.append(_chat_tool(tool, flat))

    if raw_tools is not None and not isinstance(raw_tools, list):
        raise ResponsesProtocolError("tools must be an array", param="tools")
    for tool in raw_tools or []:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            inner_tools = tool.get("tools") or []
            if not isinstance(inner_tools, list):
                raise ResponsesProtocolError(
                    "namespace tools must be an array", param="tools"
                )
            for inner in inner_tools:
                add(inner, tool.get("name"))
        else:
            add(tool)
    return tools, custom, namespaced


def _apply_tool_choice(
    tools: List[Dict[str, Any]], choice: Any, custom_tools: Set[str]
) -> tuple[List[Dict[str, Any]], Any]:
    """Convert tool_choice, narrowing tools to the allowed_tools subset."""
    if choice == "required" and not tools:
        raise ResponsesProtocolError(
            "Forced tool_choice requires a declared tool", param="tool_choice"
        )
    if choice is None or isinstance(choice, str):
        return tools, choice
    if not isinstance(choice, dict):
        raise ResponsesProtocolError("tool_choice must be a string or an object")
    names = {tool["function"]["name"] for tool in tools}

    def resolve(entry: Dict[str, Any]) -> str:
        name = _flat_name(entry.get("namespace"), entry.get("name") or "")
        if name not in names:
            raise ResponsesProtocolError(
                f"tool_choice names a tool that is not in tools: {name}",
                param="tool_choice",
            )
        declared_type = "custom" if name in custom_tools else "function"
        if entry["type"] != declared_type:
            raise ResponsesProtocolError(
                f"tool_choice selects {name} as {entry['type']}, "
                f"but it is declared as {declared_type}",
                param="tool_choice",
            )
        return name

    if choice.get("type") in ("function", "custom"):
        return tools, {"type": "function", "function": {"name": resolve(choice)}}
    if choice.get("type") == "allowed_tools":
        mode = choice.get("mode") or "auto"
        if mode not in ("auto", "required"):
            raise ResponsesProtocolError(
                f"Unsupported allowed_tools mode: {mode}", param="tool_choice"
            )
        allowed = choice.get("tools")
        if not isinstance(allowed, list):
            raise ResponsesProtocolError(
                "allowed_tools needs a tools array", param="tool_choice"
            )
        # Hosted tools are dropped from tools too, so only function/custom
        # entries can narrow the list.
        keep = {
            resolve(entry)
            for entry in allowed
            if isinstance(entry, dict) and entry.get("type") in ("function", "custom")
        }
        subset = [tool for tool in tools if tool["function"]["name"] in keep]
        if not subset and mode == "required":
            raise ResponsesProtocolError(
                "allowed_tools requires a call but allows no function tools",
                param="tool_choice",
            )
        return subset, mode
    raise ResponsesProtocolError(
        f"Unsupported tool_choice type: {choice.get('type')}",
        param="tool_choice",
        code="unsupported_parameter",
    )


def _response_format(text: Any) -> Optional[Dict[str, Any]]:
    fmt = (text or {}).get("format") if isinstance(text, dict) else None
    if not isinstance(fmt, dict) or fmt.get("type") in (None, "text"):
        return None
    if fmt["type"] == "json_object":
        return {"type": "json_object"}
    if fmt["type"] == "json_schema":
        schema = {"name": fmt.get("name") or "response", "schema": fmt.get("schema")}
        for key in ("description", "strict"):
            if fmt.get(key) is not None:
                schema[key] = fmt[key]
        return {"type": "json_schema", "json_schema": schema}
    raise ResponsesProtocolError(f"Unsupported text.format type: {fmt['type']}")


def _chat_template_kwargs(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Accept the Chat Completions thinking extension.

    ``enable_thinking`` may be top-level or in ``extra_body``, as with Chat
    Completions. It is the only way to disable thinking for a request, since
    ``reasoning`` is echoed but not applied.
    """
    kwargs = raw.get("chat_template_kwargs")
    if kwargs is not None and not isinstance(kwargs, dict):
        raise ResponsesProtocolError(
            "chat_template_kwargs must be an object", param="chat_template_kwargs"
        )
    kwargs = dict(kwargs or {})
    enable_thinking = raw.get("enable_thinking")
    extra_body = raw.get("extra_body")
    if enable_thinking is None and isinstance(extra_body, dict):
        enable_thinking = extra_body.get("enable_thinking")
    if enable_thinking is not None:
        if not isinstance(enable_thinking, bool):
            raise ResponsesProtocolError(
                "enable_thinking must be a boolean", param="enable_thinking"
            )
        kwargs["enable_thinking"] = enable_thinking
        kwargs["thinking"] = enable_thinking
    return kwargs


_RESPONSES_PARAM_NAMES = {"max_tokens": "max_output_tokens"}


def _validate_chat_body(body: Dict[str, Any]) -> None:
    """Check the converted sampling parameters the way /v1/chat/completions does."""
    from ..._compat import ValidationError
    from ...types import CreateChatCompletion

    try:
        parsed = CreateChatCompletion.parse_obj(body)
        for key in ("max_tokens", "temperature", "top_p"):
            if key in body:
                body[key] = getattr(parsed, key)
    except ValidationError as exc:
        error = exc.errors()[0]
        name = str(error["loc"][0]) if error["loc"] else ""
        param = _RESPONSES_PARAM_NAMES.get(name, name) or None
        message = f"{param}: {error['msg']}" if param else error["msg"]
        raise ResponsesProtocolError(message, param=param) from exc


def parse_responses_request(raw: Any) -> ResponsesRequest:
    if not isinstance(raw, dict):
        raise ResponsesProtocolError("Request body must be a JSON object")
    model = raw.get("model")
    if not isinstance(model, str) or not model:
        raise ResponsesProtocolError("model is required", param="model")
    for name in _UNSUPPORTED_FIELDS:
        if raw.get(name):
            raise ResponsesProtocolError(
                f"{name} is not supported; send the full conversation in input",
                param=name,
                code="unsupported_parameter",
            )
    if raw.get("background"):
        raise ResponsesProtocolError(
            "background responses are not supported",
            param="background",
            code="unsupported_parameter",
        )

    stream = raw.get("stream") is True
    tools, custom_tools, namespaced = _convert_tools(raw.get("tools"))
    body: Dict[str, Any] = {
        "model": model,
        "messages": _input_to_messages(raw.get("instructions"), raw.get("input")),
        "stream": stream,
    }
    if raw.get("max_output_tokens") is not None:
        body["max_tokens"] = raw["max_output_tokens"]
    for key in ("temperature", "top_p"):
        if raw.get(key) is not None:
            body[key] = raw[key]
    reasoning = raw.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if effort is not None:
        if not isinstance(effort, str):
            raise ResponsesProtocolError(
                "reasoning.effort must be a string", param="reasoning.effort"
            )
        body["reasoning_effort"] = effort
    tools, choice = _apply_tool_choice(tools, raw.get("tool_choice"), custom_tools)
    if tools:
        body["tools"] = tools
        if choice is not None:
            body["tool_choice"] = choice
        if isinstance(raw.get("parallel_tool_calls"), bool):
            body["parallel_tool_calls"] = raw["parallel_tool_calls"]
    response_format = _response_format(raw.get("text"))
    if response_format:
        body["response_format"] = response_format
    template_kwargs = _chat_template_kwargs(raw)
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    if stream:
        body["stream_options"] = {"include_usage": True}

    _validate_chat_body(body)

    echo = {key: raw[key] for key in _ECHO_FIELDS if key in raw}
    return ResponsesRequest(
        model=model,
        stream=stream,
        chat_body=body,
        custom_tools=custom_tools,
        echo=echo,
        namespaced=namespaced,
    )


def _usage(usage: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    return {
        "input_tokens": prompt,
        "input_tokens_details": {
            "cached_tokens": prompt_details.get("cached_tokens") or 0
        },
        "output_tokens": completion,
        "output_tokens_details": {
            "reasoning_tokens": completion_details.get("reasoning_tokens") or 0
        },
        "total_tokens": usage.get("total_tokens") or prompt + completion,
    }


def _response_object(
    req: ResponsesRequest,
    status: str,
    output: List[Dict[str, Any]],
    usage: Optional[Dict[str, Any]] = None,
    error: Optional[Dict[str, Any]] = None,
    incomplete_reason: Optional[str] = None,
) -> Dict[str, Any]:
    echo = req.echo
    return {
        "id": req.response_id,
        "object": "response",
        "created_at": req.created_at,
        "status": status,
        "error": error,
        "incomplete_details": (
            {"reason": incomplete_reason} if incomplete_reason else None
        ),
        "instructions": echo.get("instructions"),
        "max_output_tokens": echo.get("max_output_tokens"),
        "model": req.model,
        "output": output,
        "parallel_tool_calls": echo.get("parallel_tool_calls", True),
        "previous_response_id": None,
        "reasoning": echo.get("reasoning") or {"effort": None, "summary": None},
        "store": False,
        "temperature": echo.get("temperature"),
        "text": echo.get("text") or {"format": {"type": "text"}},
        "tool_choice": echo.get("tool_choice", "auto"),
        "tools": echo.get("tools", []),
        "top_p": echo.get("top_p"),
        "truncation": "disabled",
        "usage": usage,
        "metadata": echo.get("metadata") or {},
    }


def _reasoning_item(item_id: str, text: str, status: str) -> Dict[str, Any]:
    return {
        "id": item_id,
        "type": "reasoning",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}] if text else [],
        "encrypted_content": None,
        "status": status,
    }


def _message_fields(message: Dict[str, Any]) -> Iterator[tuple[str, str]]:
    content = message.get("content")
    if isinstance(content, str) and content:
        yield "output_text", content
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal:
        yield "refusal", refusal


def _message_part(kind: str, text: str) -> Dict[str, Any]:
    if kind == "refusal":
        return {"type": "refusal", "refusal": text}
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _message_item(
    item_id: str, part: Optional[Dict[str, Any]], status: str
) -> Dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [] if part is None else [part],
    }


def _call_item(
    req: ResponsesRequest,
    item_id: str,
    call_id: str,
    name: str,
    arguments: str,
    status: str,
) -> Dict[str, Any]:
    item: Dict[str, Any] = {"id": item_id, "call_id": call_id, "status": status}
    namespace, item["name"] = req.namespaced.get(name, (None, name))
    if namespace:
        item["namespace"] = namespace
    if name not in req.custom_tools:
        return {"type": "function_call", "arguments": arguments, **item}
    try:
        parsed = json.loads(arguments)
    except ValueError:
        parsed = arguments
    tool_input = parsed.get("input", "") if isinstance(parsed, dict) else parsed
    if not isinstance(tool_input, str):
        tool_input = json.dumps(tool_input, ensure_ascii=False)
    return {"type": "custom_tool_call", "input": tool_input, **item}


def _reasoning_of(message: Dict[str, Any]) -> str:
    # vLLM's OpenAI server names the field ``reasoning``.
    value = message.get("reasoning_content") or message.get("reasoning")
    return value if isinstance(value, str) else ""


def responses_error_code(message: str, exc: Optional[Exception] = None) -> str:
    from ...model.llm.context_length import ContextLengthExceeded

    if isinstance(exc, ContextLengthExceeded):
        return "context_length_exceeded"
    lowered = message.lower()
    if (
        "context length" in lowered
        or "context window" in lowered
        or ("maximum" in lowered and "token" in lowered)
    ):
        return "context_length_exceeded"
    if "rate limit" in lowered:
        return "rate_limit_exceeded"
    return "server_error"


def chat_to_response(chat: Dict[str, Any], req: ResponsesRequest) -> Dict[str, Any]:
    choices = chat.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    output: List[Dict[str, Any]] = []
    reasoning = _reasoning_of(message)
    if reasoning:
        output.append(_reasoning_item(f"rs_{uuid.uuid4().hex}", reasoning, "completed"))
    for kind, text in _message_fields(message):
        part = _message_part(kind, text)
        output.append(_message_item(f"msg_{uuid.uuid4().hex}", part, "completed"))
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        output.append(
            _call_item(
                req,
                f"fc_{uuid.uuid4().hex}",
                call.get("id") or f"call_{uuid.uuid4().hex}",
                function.get("name") or "",
                arguments,
                "completed",
            )
        )
    truncated = choice.get("finish_reason") == "length"
    return _response_object(
        req,
        "incomplete" if truncated else "completed",
        output,
        usage=_usage(chat.get("usage")),
        incomplete_reason="max_output_tokens" if truncated else None,
    )


class _DeltaBuffer:
    """Join each delta at most twice without retaining a string per token."""

    def __init__(self) -> None:
        self._blocks: List[str] = []
        self._pending: List[str] = []

    def append(self, delta: str) -> None:
        self._pending.append(delta)
        if len(self._pending) == 128:
            self._blocks.append("".join(self._pending))
            self._pending.clear()

    def finish(self) -> str:
        text = "".join(self._blocks + self._pending)
        self._blocks.clear()
        self._pending.clear()
        return text


async def responses_stream_events(
    chunks: AsyncIterator[Dict[str, Any]], req: ResponsesRequest
) -> AsyncIterator[Dict[str, str]]:
    """Chat-completion chunks to Responses SSE events."""
    sequence = 0
    output: Dict[int, Dict[str, Any]] = {}
    next_done_index = 0
    active: Optional[Dict[str, Any]] = None
    calls: List[Dict[str, Any]] = []
    calls_by_id: Dict[tuple[int, str], Dict[str, Any]] = {}
    latest_call: Dict[int, Dict[str, Any]] = {}
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    started = False

    def event(event_type: str, **payload: Any) -> Dict[str, str]:
        nonlocal sequence
        data = {"type": event_type, "sequence_number": sequence, **payload}
        sequence += 1
        return {"event": event_type, "data": json.dumps(data, ensure_ascii=False)}

    def item_done(index: int) -> Dict[str, str]:
        return event(
            "response.output_item.done", output_index=index, item=output[index]
        )

    def emit_ready_items() -> List[Dict[str, str]]:
        nonlocal next_done_index
        events = []
        # A completed item may have to wait for an earlier call to finish.
        while next_done_index in output:
            events.append(item_done(next_done_index))
            next_done_index += 1
        return events

    def start() -> List[Dict[str, str]]:
        snapshot = _response_object(req, "in_progress", [])
        return [
            event("response.created", response=snapshot),
            event("response.in_progress", response=snapshot),
        ]

    def open_item(kind: str) -> List[Dict[str, str]]:
        nonlocal active
        index = len(output) + len(calls)
        if kind == "reasoning_text":
            item = _reasoning_item(f"rs_{uuid.uuid4().hex}", "", "in_progress")
            part: Dict[str, Any] = {"type": "reasoning_text", "text": ""}
        else:
            item = _message_item(f"msg_{uuid.uuid4().hex}", None, "in_progress")
            part = _message_part(kind, "")
        active = {"kind": kind, "item": item, "index": index, "text": _DeltaBuffer()}
        return [
            event("response.output_item.added", output_index=index, item=item),
            event(
                "response.content_part.added",
                item_id=item["id"],
                output_index=index,
                content_index=0,
                part=part,
            ),
        ]

    def close_active() -> List[Dict[str, str]]:
        nonlocal active
        if active is None:
            return []
        kind, index, text = active["kind"], active["index"], active["text"].finish()
        item_id = active["item"]["id"]
        if kind == "reasoning_text":
            item = _reasoning_item(item_id, text, "completed")
            part: Dict[str, Any] = {"type": "reasoning_text", "text": text}
        else:
            part = _message_part(kind, text)
            item = _message_item(item_id, part, "completed")
        payload: Dict[str, Any] = (
            {"refusal": text} if kind == "refusal" else {"text": text}
        )
        if kind == "output_text":
            payload["logprobs"] = []
        done = event(
            f"response.{kind}.done",
            item_id=item_id,
            output_index=index,
            content_index=0,
            **payload,
        )
        output[index] = item
        active = None
        return [
            done,
            event(
                "response.content_part.done",
                item_id=item_id,
                output_index=index,
                content_index=0,
                part=part,
            ),
            *emit_ready_items(),
        ]

    def append(kind: str, delta: str) -> List[Dict[str, str]]:
        events: List[Dict[str, str]] = []
        if active is None or active["kind"] != kind:
            events += close_active()
            events += open_item(kind)
        assert active is not None
        active["text"].append(delta)
        extra: Dict[str, Any] = {"logprobs": []} if kind == "output_text" else {}
        events.append(
            event(
                f"response.{kind}.delta",
                item_id=active["item"]["id"],
                output_index=active["index"],
                content_index=0,
                delta=delta,
                **extra,
            )
        )
        return events

    def call_delta(fragment: Dict[str, Any]) -> List[Dict[str, str]]:
        events = close_active()
        position = fragment.get("index", 0)
        function = fragment.get("function") or {}
        upstream_id = fragment.get("id") or None
        # Parallel calls can share index zero. An explicit ID can resume any
        # of them, while a fragment without an ID continues the latest one.
        state = latest_call.get(position)
        if upstream_id and state is not None and state["upstream_id"]:
            state = calls_by_id.get((position, upstream_id))
        if state is None:
            state = {
                "index": len(output) + len(calls),
                "item_id": f"fc_{uuid.uuid4().hex}",
                "call_id": upstream_id or f"call_{uuid.uuid4().hex}",
                "upstream_id": upstream_id,
                "name": function.get("name") or "",
                "arguments": _DeltaBuffer(),
            }
            calls.append(state)
            item = _call_item(
                req,
                state["item_id"],
                state["call_id"],
                state["name"],
                "",
                "in_progress",
            )
            events.append(
                event(
                    "response.output_item.added", output_index=state["index"], item=item
                )
            )
        elif function.get("name") and not state["name"]:
            state["name"] = function["name"]
        latest_call[position] = state
        if upstream_id:
            # A late ID is a lookup key. Keep the call_id already sent to the client.
            state["upstream_id"] = upstream_id
            calls_by_id[position, upstream_id] = state
        delta = function.get("arguments")
        if delta is not None and not isinstance(delta, str):
            delta = json.dumps(delta, ensure_ascii=False)
        if delta:
            state["arguments"].append(delta)
            if state["name"] not in req.custom_tools:
                events.append(
                    event(
                        "response.function_call_arguments.delta",
                        item_id=state["item_id"],
                        output_index=state["index"],
                        delta=delta,
                    )
                )
        return events

    def close_calls() -> List[Dict[str, str]]:
        events: List[Dict[str, str]] = []
        for state in calls:
            item = _call_item(
                req,
                state["item_id"],
                state["call_id"],
                state["name"],
                state["arguments"].finish() or "{}",
                "completed",
            )
            if item["type"] == "function_call":
                events.append(
                    event(
                        "response.function_call_arguments.done",
                        item_id=state["item_id"],
                        output_index=state["index"],
                        name=item["name"],
                        arguments=item["arguments"],
                    )
                )
            else:
                # Custom input is wrapped in JSON. Only the assembled arguments
                # give us the decoded input, including escapes split across chunks.
                if item["input"]:
                    events.append(
                        event(
                            "response.custom_tool_call_input.delta",
                            item_id=item["id"],
                            output_index=state["index"],
                            delta=item["input"],
                        )
                    )
                events.append(
                    event(
                        "response.custom_tool_call_input.done",
                        item_id=item["id"],
                        output_index=state["index"],
                        input=item["input"],
                    )
                )
            output[state["index"]] = item
            events.extend(emit_ready_items())
        return events

    try:
        async for chunk in chunks:
            if not started:
                started = True
                for item in start():
                    yield item
            error = chunk.get("error")
            if error:
                message = (
                    error.get("message") if isinstance(error, dict) else str(error)
                ) or "Model stream failed"
                # Open calls cannot resume after an error. Report only closed items.
                closed = sorted(output)
                for index in closed:
                    if index >= next_done_index:
                        yield item_done(index)
                failed = _response_object(
                    req,
                    "failed",
                    [output[i] for i in closed],
                    error={
                        "code": responses_error_code(
                            message, error if isinstance(error, Exception) else None
                        ),
                        "message": message,
                    },
                )
                yield event("response.failed", response=failed)
                return
            if chunk.get("usage"):
                usage = _usage(chunk["usage"])
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = _reasoning_of(delta)
                if reasoning:
                    for item in append("reasoning_text", reasoning):
                        yield item
                for kind, text in _message_fields(delta):
                    for item in append(kind, text):
                        yield item
                for fragment in delta.get("tool_calls") or []:
                    for item in call_delta(fragment):
                        yield item
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    finally:
        # Releases the model's serve count now rather than when GC collects it.
        close = getattr(chunks, "aclose", None)
        if close is not None:
            await close()

    if not started:
        for item in start():
            yield item
    for item in close_active() + close_calls():
        yield item
    truncated = finish_reason == "length"
    final = _response_object(
        req,
        "incomplete" if truncated else "completed",
        [output[i] for i in sorted(output)],
        usage=usage,
        incomplete_reason="max_output_tokens" if truncated else None,
    )
    yield event(
        "response.incomplete" if truncated else "response.completed", response=final
    )
