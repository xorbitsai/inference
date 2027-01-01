# Copyright 2022-2026 Xinference Holdings Pte. Ltd
"""Tool controls implemented through constrained decoding in Xinference engines."""

import copy
import json
import uuid
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    TypeVar,
    cast,
)

from referencing.exceptions import Unresolvable

from ...core.exceptions import InvalidModelRequestError
from ...types import ChatCompletionChunk

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

_CompletionT = TypeVar("_CompletionT", bound=Mapping[str, Any])
_DEEPSEEK_V41_FAMILIES = frozenset(
    {"deepseek-v4.1-flash", "deepseek-v4.1-flash-1017", "deepseek-v4.1-flash-1214"}
)
_ToolValidators = Dict[str, Optional["Validator"]]


class StrictToolArgumentsError(RuntimeError):
    """The model did not produce arguments conforming to a strict tool schema."""

    client_message = "Generated tool arguments failed strict schema validation."


def omit_hy4_json_tools(
    config: Dict[str, Any], model_family: Any, *, native_json: bool
) -> None:
    """Drop automatic tools before rendering Hy4 JSON prompts to avoid parsing literal XML."""
    if (
        config.get("tools")
        and getattr(model_family, "tool_parser", None) == "hy4"
        and (
            native_json
            or (config.get("response_format") or {}).get("type")
            in ("json_object", "json_schema")
        )
    ):
        config.pop("tools")


def is_forced_tool_choice(config: Mapping[str, Any]) -> bool:
    choice = config.get("tool_choice")
    return choice == "required" or isinstance(choice, dict)


def is_deepseek_v41_family(family: Any) -> bool:
    return isinstance(family, str) and family.lower() in _DEEPSEEK_V41_FAMILIES


def is_vllm_forced_tool_choice(config: Mapping[str, Any], family: Any) -> bool:
    return is_forced_tool_choice(config) and (
        is_deepseek_v41_family(family) or family in ("glm-5.3", "glm-5.4", "Hy4")
    )


def _select_forced_tools(
    tools: List[Dict[str, Any]], choice: Any
) -> List[Dict[str, Any]]:
    selected = tools
    if isinstance(choice, dict):
        name = choice.get("function", {}).get("name")
        selected = [t for t in tools if t["function"]["name"] == name]
    if not selected:
        raise ValueError("Forced tool_choice requires a declared tool")
    return selected


def validate_forced_tool_choice(config: Dict[str, Any]) -> None:
    """Reject a forced tool choice without a matching declared tool.

    For requests that keep native tool rendering. ``config["tools"]`` is
    materialized into a list so that any one-shot iterator stays usable.
    """
    tools = list(config.get("tools", None) or [])
    if "tools" in config:
        config["tools"] = tools
    _select_forced_tools(tools, config.get("tool_choice"))


def validate_hy4_forced_tools(
    config: Dict[str, Any], *, anthropic: bool = False
) -> None:
    # Anthropic forced tool selection takes precedence over output_config.format.
    if not anthropic and (config.get("response_format") or {}).get("type") in (
        "json_object",
        "json_schema",
    ):
        raise InvalidModelRequestError(
            "Forced tool choice cannot be combined with response_format"
        )
    try:
        validate_forced_tool_choice(config)
    except ValueError as exc:
        raise InvalidModelRequestError(str(exc)) from exc


def prepare_forced_tools(
    messages: List[Dict[str, Any]], config: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], _ToolValidators]:
    config = copy.deepcopy(dict(config))
    # Callers may pass any iterable (e.g. the one-shot iterator pydantic yields
    # for OpenAI ``Iterable[...]`` fields); it is enumerated and serialized below.
    tools = list(config.pop("tools", None) or [])
    choice = config.pop("tool_choice")
    parallel = config.pop("parallel_tool_calls", True)
    selected = _select_forced_tools(tools, choice)

    variants = []
    validators: _ToolValidators = {}
    for tool in selected:
        function = tool["function"]
        name = function["name"]
        if name in validators:
            raise ValueError(f"Forced tool names must be unique: {name!r}")
        schema = function.get("parameters")
        # Omitting the parameter schema declares a function with no arguments.
        if schema is None:
            schema = {"type": "object", "additionalProperties": False}
        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
            raise ValueError("Tool parameter schemas must describe objects")
        validators[name] = (
            _strict_tool_validator(name, schema)
            if function.get("strict") is True
            else None
        )
        # Constrain only the call envelope. Grammar backends such as llguidance
        # emit object properties in declaration order and reject an extra key
        # that equals a declared name, so a parameter schema here corrupts or
        # drops optional arguments the model writes in another order. The
        # arguments therefore follow the tool definitions in the prompt, as
        # with ``tool_choice="auto"``.
        variants.append(
            {
                "type": "object",
                "properties": {
                    "name": {"const": name},
                    "arguments": {"type": "object"},
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
        )
    constraint: Dict[str, Any] = {
        "type": "array",
        "items": {"oneOf": variants},
        "minItems": 1,
    }
    if parallel is False:
        constraint["maxItems"] = 1
    config["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "tool_calls", "schema": constraint, "strict": True},
    }
    config["_require_structured_output"] = True
    instruction = (
        "For this response, call the required tool(s). Return only a JSON array "
        "of objects with name and arguments. Use the following tool definitions:\n"
        + json.dumps(selected, ensure_ascii=False)
    )
    messages = copy.deepcopy(messages)
    if messages and messages[0].get("role") == "system":
        if isinstance(messages[0]["content"], list):
            messages[0]["content"].append({"type": "text", "text": instruction})
        else:
            messages[0]["content"] += "\n" + instruction
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return messages, config, validators


def _strict_tool_validator(name: str, schema: Dict[str, Any]) -> "Validator":
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
    from jsonschema.validators import validator_for
    from referencing import Registry

    validator_cls = (
        validator_for(schema, default=None)
        if "$schema" in schema
        else Draft202012Validator
    )
    if validator_cls is None:
        raise ValueError(f"Unsupported strict tool schema dialect for {name!r}")
    try:
        validator_cls.check_schema(schema)
    except SchemaError:
        raise ValueError(f"Invalid strict tool parameter schema for {name!r}") from None
    # Resolve local references without retrieving external schemas.
    return validator_cls(schema, registry=Registry())


def convert_forced_completion(
    completion: _CompletionT, validators: _ToolValidators
) -> _CompletionT:
    for choice in completion["choices"]:
        if choice.get("finish_reason") == "length":
            # Truncated arguments cannot be executed as a tool call.
            choice["message"]["content"] = None
            continue
        try:
            calls = json.loads(choice["message"]["content"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Constrained tool generation returned invalid JSON"
            ) from exc
        if not isinstance(calls, list) or not calls:
            raise RuntimeError("Constrained tool generation returned no tool calls")
        converted = []
        for call in calls:
            if (
                not isinstance(call, dict)
                or not isinstance(call.get("name"), str)
                or not isinstance(call.get("arguments"), dict)
            ):
                raise RuntimeError(
                    "Constrained tool generation returned invalid arguments"
                )
            name = call["name"]
            arguments = call["arguments"]
            if name not in validators:
                raise RuntimeError(
                    "Constrained tool generation returned an undeclared tool"
                )
            validator = validators[name]
            if validator is not None:
                try:
                    valid = validator.is_valid(arguments)
                except Unresolvable:
                    raise StrictToolArgumentsError(
                        f"Could not resolve a reference in the strict schema for {name!r}"
                    ) from None
                if not valid:
                    raise StrictToolArgumentsError(
                        StrictToolArgumentsError.client_message
                    )
            converted.append(
                {
                    "id": f"call_{uuid.uuid4().hex}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
        choice["message"]["content"] = None
        choice["message"]["tool_calls"] = converted
        choice["finish_reason"] = "tool_calls"
    return completion


async def stream_forced_completion(
    completion: Mapping[str, Any], include_usage: bool
) -> AsyncGenerator[ChatCompletionChunk, None]:
    for chunk in iter_forced_completion(completion, include_usage):
        yield chunk


def iter_forced_completion(
    completion: Mapping[str, Any], include_usage: bool
) -> Iterator[ChatCompletionChunk]:
    # Emit only complete, constrained arguments. Partial/truncated JSON must
    # never become an executable tool call.
    metadata = {k: completion[k] for k in ("id", "created", "model")}
    choices = []
    for choice in completion["choices"]:
        message = choice["message"]
        delta = {"role": "assistant", "content": message.get("content")}
        if message.get("reasoning_content"):
            delta["reasoning_content"] = message["reasoning_content"]
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {**call, "index": i} for i, call in enumerate(message["tool_calls"])
            ]
        choices.append(
            {
                "index": choice["index"],
                "delta": delta,
                "finish_reason": choice["finish_reason"],
            }
        )
    yield cast(
        ChatCompletionChunk,
        {
            **metadata,
            "object": "chat.completion.chunk",
            "choices": choices,
            "usage": completion.get("usage"),
        },
    )
    if include_usage:
        yield cast(
            ChatCompletionChunk,
            {
                **metadata,
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": completion.get("usage"),
            },
        )


def single_tool_completion(completion: _CompletionT) -> _CompletionT:
    for choice in completion.get("choices", []):
        message = choice["message"]
        if message.get("tool_calls"):
            message["tool_calls"] = message["tool_calls"][:1]
    return completion


def single_tool_chunks(chunks) -> Iterator[ChatCompletionChunk]:
    first_indexes: Dict[int, int] = {}
    try:
        for chunk in chunks:
            chunk = copy.deepcopy(chunk)
            for choice in chunk.get("choices", []):
                calls = choice["delta"].get("tool_calls")
                if calls:
                    index = first_indexes.setdefault(choice["index"], calls[0]["index"])
                    choice["delta"]["tool_calls"] = [
                        c for c in calls if c["index"] == index
                    ]
            yield chunk
    finally:
        chunks.close()


async def single_tool_stream(chunks) -> AsyncGenerator[ChatCompletionChunk, None]:
    first_indexes: Dict[int, int] = {}
    try:
        async for chunk in chunks:
            chunk = copy.deepcopy(chunk)
            for choice in chunk.get("choices", []):
                calls = choice["delta"].get("tool_calls")
                if calls:
                    index = first_indexes.setdefault(choice["index"], calls[0]["index"])
                    choice["delta"]["tool_calls"] = [
                        c for c in calls if c["index"] == index
                    ]
            yield chunk
    finally:
        await chunks.aclose()
