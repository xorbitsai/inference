import html
import json
import logging
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

from ....core.exceptions import InvalidModelRequestError
from . import register_tool_parser
from .abstract_tool_parser import ToolParser, request_tool_state_var, request_tools_var

_TextEvent = Tuple[str, None, None]
_ToolEvent = Tuple[None, str, Dict[str, Any]]
_StreamToolEvent = Tuple[None, str, Dict[str, Any], int]

_START = "<|start|>assistant"
_EOM = "<|eom|>"
_HEADER = re.compile(
    r"(?:^(?:<\|start\|>assistant)?|(?<=<\|eom\|>)\s*<\|start\|>assistant)"
    r"\s*(?:to=([^<\s]+))?<\|message\|>"
)
_BOUNDARIES = (_EOM, "<|eot|>", "<|end_of_text|>")
_BOUNDARY = re.compile("|".join(map(re.escape, _BOUNDARIES)))


def is_muse_family(family: Any) -> bool:
    return (
        getattr(family, "model_family", None) or getattr(family, "model_name", None)
    ) == "Muse-Spark-Open"


def muse_python_error(family: Any) -> Optional[str]:
    if sys.version_info < (3, 11) and family.has_architecture(
        "MuseSparkForConditionalGeneration"
    ):
        return "Muse-Spark-Open requires Python >= 3.11"
    return None


def muse_anthropic_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Muse requires constrained Anthropic decoding to start at token zero."""
    from ..tool_controls import is_forced_tool_choice

    if not (
        is_forced_tool_choice(config)
        or config.get("_require_structured_output")
        or (config.get("response_format") or {}).get("type")
        in ("json_schema", "json_object")
    ):
        return config
    kwargs = config.get("chat_template_kwargs")
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs)
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise InvalidModelRequestError("chat_template_kwargs must be an object")
    if (
        kwargs.get("enable_thinking")
        or kwargs.get("thinking")
        or kwargs.get("thinking_budget") is not None
    ):
        raise InvalidModelRequestError(
            "Muse-Spark-Open cannot combine thinking with structured output or forced tool choice. Disable thinking for this request."
        )
    return {**config, "chat_template_kwargs": {**kwargs, "enable_thinking": False}}


def validate_muse_response_format(config: Dict[str, Any]) -> bool:
    """Only bypass channel parsing for a usable JSON output constraint."""
    fmt = config.get("response_format") or {}
    if not isinstance(fmt, dict):
        raise InvalidModelRequestError(
            "Muse-Spark-Open requires a response_format object"
        )
    if fmt.get("type") != "json_schema":
        return fmt.get("type") == "json_object"
    spec = fmt.get("json_schema")
    if isinstance(spec, dict):
        schema = spec.get("schema_")
        if schema is None:
            schema = spec.get("schema")
        if isinstance(schema, dict):
            # Both engines accept the serialized alias, including an empty schema.
            config["response_format"] = {
                **fmt,
                "json_schema": {**spec, "schema_": schema},
            }
            return True
    raise InvalidModelRequestError("Muse-Spark-Open requires a JSON schema object")


def validate_muse_tools(config: Dict[str, Any], *, anthropic: bool = False) -> None:
    """Keep one-shot iterables available for prompt rendering after validation."""
    from ..tool_controls import is_forced_tool_choice

    if not anthropic and is_forced_tool_choice(config):
        raise InvalidModelRequestError(
            "Muse-Spark-Open does not support forced tool_choice. Use 'auto' or 'none'."
        )
    if config.get("tool_choice") == "none" or "tools" not in config:
        return
    tools = list(config["tools"] or [])
    config["tools"] = tools
    choice = config.get("tool_choice")
    if isinstance(choice, dict) and anthropic:
        from ..tool_controls import _select_forced_tools

        tools = _select_forced_tools(tools, choice)
    for tool in tools:
        function = tool.get("function", tool)
        if isinstance(function, dict) and function.get("name") in (
            "self",
            "user",
            "commentary",
        ):
            raise InvalidModelRequestError(
                f"Muse-Spark-Open reserves tool name '{function['name']}' for a message channel"
            )


# Spark can switch from self directly to an ATEM recipient without EOM.
_DIRECT_TOOL = re.compile(
    r" ?to=([^<\s]+)<\|message\|>\s*(?=<atem:(?:function_calls>|invoke ))"
)


def _pending_tool_header(body: str) -> int:
    """Hold only a suffix that could still become a direct tool header."""
    start = body.rfind("to=")
    if start >= 0:
        suffix = body[start + 3 :]
        if start and body[start - 1] == " ":
            start -= 1
        name, marker, tail = suffix.partition("<")
        if not any(c.isspace() for c in name):
            if not marker:
                return len(body) - start
            rest = marker + tail
            header = "<|message|>"
            if header.startswith(rest) or (
                rest.startswith(header)
                and any(
                    tag.startswith(rest[len(header) :].lstrip())
                    for tag in ("<atem:function_calls>", "<atem:invoke ")
                )
            ):
                return len(body) - start
    return ToolParser._partial_marker_length(body, (" to=", "to="))


def trim_muse_stop_logprobs(choice: Any, matched: Any) -> None:
    """Drop only whole tokens matching a stop string confirmed by the engine."""
    probs = choice.get("logprobs")
    if not probs or not isinstance(matched, str) or not matched:
        return
    tokens = probs["tokens"]
    if "".join(tokens) != choice["text"] + matched:
        return
    remaining = len(matched)
    for i in range(len(tokens) - 1, -1, -1):
        remaining -= len(tokens[i])
        if remaining < 0:
            return
        if not remaining:
            choice["logprobs"] = {
                key: values[:i] if isinstance(values, list) else values
                for key, values in probs.items()
            }
            return


def muse_vllm_stop_boundary(sample: Any) -> str:
    matched = getattr(sample, "stop_reason", None)
    # vLLM may consume the primary EOS before assigning a stop_reason.
    if sample.finish_reason == "stop" and matched is None:
        ids = getattr(sample, "token_ids", None)
        if ids is not None and len(ids):
            matched = int(ids[-1])
    return muse_stop_boundary(sample.finish_reason, matched)


def muse_sglang_stop_boundary(reason: Any, output_ids: Any) -> str:
    # A default string stop may mask the native EOS. Require token evidence
    # even when the matched text itself looks like a protocol delimiter.
    matched = reason.get("matched") if isinstance(reason, dict) else None
    if matched in (None, "<|eot|>", "<|end_of_text|>") and output_ids:
        kind = reason.get("type") if isinstance(reason, dict) else reason
        return muse_stop_boundary(kind, output_ids[-1])
    return muse_stop_boundary(reason)


def muse_stop_boundary(reason: Any, matched: Any = None) -> str:
    """Restore a stripped checkpoint stop, never infer closure from stop alone."""
    if isinstance(reason, dict):
        matched = reason.get("matched")
        reason = reason.get("type")
    if reason == "stop" and isinstance(matched, int) and matched in (200001, 200008):
        return _EOM
    return ""


def _channels(text: str, streaming: bool):
    """Only release a channel after its complete recipient is known."""
    for match in _HEADER.finditer(text):
        end = _BOUNDARY.search(text, match.end())
        body = text[match.end() : end.start() if end else None]
        if streaming and end is None:
            pending = ToolParser._partial_marker_length(body, _BOUNDARIES)
            if pending:
                body = body[:-pending]
        settled = end is not None
        recipient = match[1] or "self"
        if recipient == "self":
            direct = _DIRECT_TOOL.search(body)
            if direct and direct[1] not in ("user", "self", "commentary"):
                yield "self", body[: direct.start()], True
                yield direct[1], body[direct.end() :], settled
                continue
            if streaming and end is None:
                held = _pending_tool_header(body)
                if held:
                    body = body[:-held]
        yield recipient, body, settled


_INVOKE_OPEN = re.compile(r'<atem:invoke name="([^"]+)">')
_INVOKE_CLOSE = "</atem:invoke>"
_PARAMETER_CLOSE = "</atem:parameter>"
_CALLS_CLOSE = "</atem:function_calls>"
_SIBLING = re.compile(r'</atem:invoke>\s*(<atem:invoke name="[^"]+">)\s*')
_ARGUMENT_BOUNDARY = re.compile(r'<atem:parameter name="[^"]+">|</atem:invoke>')
_PARAMETER = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _recover_siblings(body: str, offset: int):
    """Accept only a complete sequence of calls ending at the wrapper close."""
    calls = []
    while opening := _INVOKE_OPEN.match(body, offset):
        offset = opening.end()
        while True:
            while offset < len(body) and body[offset].isspace():
                offset += 1
            if body.startswith(_INVOKE_CLOSE, offset):
                break
            param = _PARAMETER.match(body, offset)
            if not param or _SIBLING.search(param[2]):
                return []
            end = _json_parameter_end(body, param.start(2), param.end(2))
            if end < 0:
                return []
            offset = end + len(_PARAMETER_CLOSE)
        calls.append((html.unescape(opening[1]), body[opening.end() : offset]))
        offset += len(_INVOKE_CLOSE)
        while offset < len(body) and body[offset].isspace():
            offset += 1
    return calls if body[offset:].rstrip() == _CALLS_CLOSE else []


def _schema_layers(root: Dict[str, Any], schema: Any):
    """Keep constraints alongside each local reference, including across chains."""
    seen = set()
    while isinstance(schema, dict):
        yield schema
        if "$ref" not in schema:
            return
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#") or ref in seen:
            break
        seen.add(ref)
        from referencing import Registry
        from referencing.exceptions import Unresolvable
        from referencing.jsonschema import DRAFT202012

        try:
            resolver = Registry().resolver_with_root(DRAFT202012.create_resource(root))
            schema = resolver.lookup(ref).contents
        except (Unresolvable, ValueError, TypeError, AttributeError, KeyError):
            break
    # Unresolved types must not coerce a string identifier to a number.
    yield None


def _object_constraints(root: Dict[str, Any], branch: Optional[Dict[str, Any]] = None):
    """Only allOf and local references impose every branch's requirements."""
    pending = [root if branch is None else branch]
    seen = set()
    while pending:
        for layer in _schema_layers(root, pending.pop()):
            if layer is None:
                yield None
                continue
            if id(layer) in seen:
                continue
            seen.add(id(layer))
            yield layer
            branches = layer.get("allOf")
            if isinstance(branches, list):
                pending.extend(
                    branch for branch in branches if isinstance(branch, dict)
                )


def _prefer_string_parameter(
    root: Dict[str, Any],
    schema: Dict[str, Any],
    raw: str,
    fallback: bool,
    *,
    has_enum: bool,
) -> bool:
    """Resolve ambiguous bare ATEM values against the entire property schema."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import UnknownType
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    try:
        decoded = json.loads(raw)
    except (ValueError, RecursionError):
        return True
    # Keep local references rooted at the tool parameters. Never fetch remote schemas.
    try:
        validator = Draft202012Validator(root, registry=Registry()).evolve(
            schema=schema
        )
        # ATEM emits strings verbatim, including any literal quotes.
        # For non-enum unions keep the original string when both readings fit.
        if (
            isinstance(decoded, str) or (fallback and not has_enum)
        ) and validator.is_valid(raw):
            return True
        if validator.is_valid(decoded):
            return False
        return validator.is_valid(raw) or fallback
    except (
        UnknownType,
        Unresolvable,
        ArithmeticError,
        RecursionError,
        TypeError,
        ValueError,
        AttributeError,
        KeyError,
        re.error,
    ):
        # Non-strict tool schemas can be incomplete or cyclic.
        return fallback


def _schema_includes_string(
    root: Dict[str, Any], schema: Any, raw: Optional[str] = None
) -> bool:
    ambiguous = False
    has_enum = False
    includes_string = False
    # Combinators may refer back to themselves through local definitions.
    pending = [schema]
    seen = set()
    while pending:
        for layer in _schema_layers(root, pending.pop()):
            if layer is None:
                return True
            if id(layer) in seen:
                continue
            seen.add(id(layer))
            kind = layer.get("type")
            if isinstance(kind, list) or any(
                k in layer for k in ("anyOf", "oneOf", "allOf")
            ):
                ambiguous = True
            enum = layer.get("enum")
            if isinstance(enum, list) and enum:
                has_enum = True
                if all(isinstance(v, str) for v in enum):
                    includes_string = True
            if (
                isinstance(layer.get("const"), str)
                or kind == "string"
                or (isinstance(kind, list) and "string" in kind)
            ):
                includes_string = True
            for key in ("anyOf", "oneOf", "allOf"):
                options = layer.get(key)
                if isinstance(options, list):
                    pending.extend(
                        option for option in options if isinstance(option, dict)
                    )
    if (ambiguous or has_enum) and raw is not None:
        return _prefer_string_parameter(
            root, schema, raw, includes_string, has_enum=has_enum
        )
    return includes_string


# A quoted invocation can start directly in prose, without a preceding
# invoke closer. Only parameterized examples can hide the outer parameter end.
_QUOTED_INVOKE = re.compile(
    _INVOKE_OPEN.pattern + r'\s*(?=<atem:parameter name="[^"]+">)'
)


_LITERAL_TAG = re.compile(
    rf'{_QUOTED_INVOKE.pattern}|<atem:parameter name="[^"]+">|{_PARAMETER_CLOSE}|{_INVOKE_CLOSE}'
)


_AFTER_PARAMETER = re.compile(
    r'\s*(?:<atem:parameter name="[^"]+">|</atem:invoke>\s*(?:<atem:invoke name="[^"]+">|</atem:function_calls>)|\Z)'
)


def _json_parameter_end(body: str, start: int, end: int) -> int:
    """Skip literal closers in a complete JSON container before framing ATEM."""
    if end < 0 or not body[start:end].lstrip().startswith(("{", "[")):
        return end
    try:
        while body[start].isspace():
            start += 1
        _, stop = json.JSONDecoder().raw_decode(body, start)
    except (ValueError, RecursionError):
        # A complete ATEM wrapper can be part of an unfinished JSON string.
        # Check the prefix even when the string has since closed but the
        # surrounding container is still incomplete.
        try:
            json.loads(body[start:end])
        except json.JSONDecodeError as exc:
            if exc.msg.startswith("Unterminated string"):
                return -1
        except (ValueError, RecursionError):
            pass
        return end
    if stop > end:
        closer = body.find(_PARAMETER_CLOSE, stop)
        if closer >= 0 and not body[stop:closer].strip():
            return closer
        return -1
    return end


_NEXT_PARAMETER = re.compile(r'\s*<atem:parameter name="([^"]+)">')
_WRAPPER_END = re.compile(r"\s*</atem:invoke>\s*</atem:function_calls>")


def _string_end(body: str, end: int, name: str, *, streaming: bool = False) -> int:
    """Skip apparent separators that cannot introduce a legal sibling."""
    for tool in request_tools_var.get() or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function", tool)
        if not isinstance(fn, dict) or fn.get("name") != name:
            continue
        root = fn.get("parameters")
        if not isinstance(root, dict):
            break
        # Each closed layer must independently allow a real sibling.
        closed = [
            layer
            for layer in _object_constraints(root)
            if layer is not None and layer.get("additionalProperties") is False
        ]
        while end >= 0:
            pos = end + len(_PARAMETER_CLOSE)
            wrapper = _WRAPPER_END.match(body, pos)
            if wrapper:
                tail = body[wrapper.end() :].lstrip()
                if not tail:
                    # A later chunk may still continue this literal.
                    return -1 if streaming else end
                if tail.startswith(("<atem:function_calls>", "<atem:invoke ")):
                    return end
                if _PARAMETER_CLOSE not in tail:
                    return -1 if streaming else end
            else:
                sibling = _NEXT_PARAMETER.match(body, pos)
                if not sibling:
                    return end
                key = html.unescape(sibling[1])
                if all(
                    any(True for _ in _property_constraints(layer, key))
                    for layer in closed
                ):
                    return end
            end = body.find(_PARAMETER_CLOSE, pos)
        break
    return end


def _literal_end(
    body: str, start: int, end: int, name: str, *, allow_fallback: bool
) -> int:
    """Match nested examples without treating their closers as outer tags."""
    pending = [_PARAMETER_CLOSE]
    fallback = -1
    for tag in _LITERAL_TAG.finditer(body, start):
        if tag[1] is not None:
            # A named recipient may quote just a different tool's opening
            # tags after a literal invoke closer. Only that first example
            # admits the outer-only reading, never a sequence of examples.
            if (
                allow_fallback
                and len(pending) == 1
                and tag[1] != name
                and tag.start() < end
                and body[start : tag.start()].rstrip().endswith(_INVOKE_CLOSE)
            ):
                fallback = end
            else:
                fallback = -1
            pending.append(_INVOKE_CLOSE)
        elif tag[0] == pending[-1]:
            # A closer followed by prose belongs to the string. Keep scanning
            # the same nesting stack for further literal calls and closers.
            if len(pending) == 1 and not _AFTER_PARAMETER.match(body, tag.end()):
                continue
            pending.pop()
            if not pending:
                return tag.start()
        elif pending[-1] == _INVOKE_CLOSE and tag[0].startswith("<atem:parameter "):
            pending.append(_PARAMETER_CLOSE)
    return fallback


def _invocations(
    body: str,
    settled: bool,
    recipient: str,
    parser: "MuseToolParser",
    streaming: bool,
    consumed: Optional[List[int]] = None,
):
    """Only an invoke closer outside a parameter terminates the call."""
    offset = 0
    while opening := _INVOKE_OPEN.search(body, offset):
        offset = opening.end()
        while boundary := _ARGUMENT_BOUNDARY.search(body, offset):
            if boundary[0] == _INVOKE_CLOSE:
                if consumed is not None:
                    consumed[:] = [boundary.end()]
                yield html.unescape(opening[1]), body[opening.end() : boundary.start()]
                offset = boundary.end()
                break
            start = boundary.end()
            end = body.find(_PARAMETER_CLOSE, start)
            json_end = _json_parameter_end(body, start, end)
            if json_end < 0 and end >= 0:
                # A declared text field may intentionally contain a JSON
                # fragment. Only a final channel can disambiguate that case.
                param = _PARAMETER.match(body, boundary.start())
                if (streaming and not settled) or not (
                    param
                    and parser._is_string_parameter(
                        html.unescape(opening[1]), html.unescape(param[1])
                    )
                ):
                    return
                json_end = end
            if json_end != end:
                offset = json_end + len(_PARAMETER_CLOSE)
                continue
            if (
                end >= 0
                and (
                    _NEXT_PARAMETER.match(body, end + len(_PARAMETER_CLOSE))
                    or _WRAPPER_END.match(body, end + len(_PARAMETER_CLOSE))
                )
                and not _QUOTED_INVOKE.search(body, start, end)
            ):
                param = _PARAMETER.match(body, boundary.start())
                name = html.unescape(opening[1])
                if param and parser._is_string_parameter(name, html.unescape(param[1])):
                    end = _string_end(
                        body, end, name, streaming=streaming and not settled
                    )
                    if end < 0:
                        return
                    if end != json_end:
                        offset = end + len(_PARAMETER_CLOSE)
                        if not _AFTER_PARAMETER.match(body, offset):
                            return
                        continue
            # Direct examples belong to the string even for the generic
            # tool recipient. Preserve sibling recovery for malformed calls.
            limit = end if end >= 0 else len(body)
            quoted = _QUOTED_INVOKE.search(body, start, limit)
            if end >= 0 and (
                quoted or not _AFTER_PARAMETER.match(body, end + len(_PARAMETER_CLOSE))
            ):
                name = html.unescape(opening[1])
                direct = not quoted or (
                    not body[start : quoted.start()].rstrip().endswith(_INVOKE_CLOSE)
                )
                param = _PARAMETER.match(body, boundary.start())
                if (
                    (recipient == name or (recipient == "tool" and direct))
                    and param
                    and parser._is_string_parameter(name, html.unescape(param[1]))
                ):
                    # Balanced examples need no EOM. Only reinterpret an
                    # ambiguous closer when the channel and wrapper both end
                    # here, with no trailing text from the unfinished string.
                    tail = (
                        body[end + len(_PARAMETER_CLOSE) :].strip() if settled else ""
                    )
                    allow_fallback = (
                        recipient == name
                        and tail.startswith(_INVOKE_CLOSE)
                        and tail[len(_INVOKE_CLOSE) :].strip() == _CALLS_CLOSE
                    )
                    end = _literal_end(
                        body, start, end, name, allow_fallback=allow_fallback
                    )
                    if end < 0:
                        return
                    offset = end + len(_PARAMETER_CLOSE)
                    continue
            # Until the JSON container closes, a delimiter inside a JSON
            # string can look like a complete invocation in a stream prefix.
            if (
                end >= 0
                and body[start:end].lstrip().startswith(("{", "["))
                and not _AFTER_PARAMETER.match(body, end + len(_PARAMETER_CLOSE))
            ):
                return
            first = _SIBLING.search(body, start, limit)
            if first and (end < 0 or quoted):
                if settled:
                    yield from _recover_siblings(body, first.start(1))
                return
            if end < 0:
                return
            offset = end + len(_PARAMETER_CLOSE)
        else:
            return


def _property_constraints(layer: Dict[str, Any], key: str):
    """additionalProperties applies only to keys unmatched in this layer."""
    props = layer.get("properties")
    matched = False
    if isinstance(props, dict) and key in props:
        matched = True
        yield props[key]
    patterns = layer.get("patternProperties")
    if isinstance(patterns, dict):
        for pattern, constraint in patterns.items():
            try:
                if isinstance(pattern, str) and re.search(pattern, key):
                    matched = True
                    yield constraint
            except re.error:
                continue
    if not matched and isinstance(layer.get("additionalProperties"), dict):
        yield layer["additionalProperties"]


def _object_readings(root, values, validator, fixed=None):
    """Track possible readings per key. Index 0 is verbatim, 1 is JSON."""
    initial = {key: set(range(len(options))) for key, options in values.items()}
    if fixed:
        initial.update(fixed)
    cache = {}
    constrained = set()
    discriminators = set()

    def condition_keys(condition):
        # Collect dependencies only. Let jsonschema evaluate the actual
        # predicate, including nested alternatives and local references.
        keys = set()
        pending = [condition]
        seen = set()
        while pending:
            for part in _object_constraints(root, pending.pop()):
                if part is None or id(part) in seen:
                    continue
                seen.add(id(part))
                if any(
                    k in part
                    for k in (
                        "const",
                        "enum",
                        "dependentSchemas",
                        "unevaluatedProperties",
                        "$dynamicRef",
                    )
                ):
                    return set(values)
                for key in values:
                    if any(True for _ in _property_constraints(part, key)):
                        keys.add(key)
                for keyword in ("if", "then", "else", "not", "anyOf", "oneOf"):
                    children = part.get(keyword)
                    if not isinstance(children, list):
                        children = [children]
                    pending.extend(c for c in children if isinstance(c, dict))
        return keys

    def predicate_keys(condition):
        # Annotations do not change which instances satisfy a predicate.
        return set(condition) - {
            "title",
            "description",
            "$comment",
            "examples",
            "default",
        }

    def condition_result(condition, allowed):
        if isinstance(condition, bool):
            return condition
        if not isinstance(condition, dict):
            return None
        unresolved = {k for k in condition_keys(condition) if len(allowed[k]) > 1}
        if unresolved:
            # One satisfied disjunct settles the whole predicate, even if
            # other branches still depend on ambiguous arguments.
            if predicate_keys(condition) == {"anyOf"} and any(
                condition_result(child, allowed) is True for child in condition["anyOf"]
            ):
                return True
            # A predicate cannot hold if even one field has no compatible
            # reading. Overlapping domains alone do not prove it true.
            possible = resolve(condition)
            if possible is None or any(
                allowed[k].isdisjoint(possible[k]) for k in allowed
            ):
                return False
            discriminators.update(unresolved)
            return None
        # Preserve every key for required/property-count checks. Values
        # outside the predicate cannot affect the result.
        candidate = {k: values[k][min(indices)] for k, indices in allowed.items()}
        return validator.evolve(schema=condition).is_valid(candidate)

    def exact_readings(objects, allowed):
        # Match complete objects before projecting onto individual fields.
        # Use JSON Schema equality (Python treats True and 1 as equal).
        matches = {key: set() for key in allowed}
        for obj in objects:
            if not isinstance(obj, dict) or obj.keys() != allowed.keys():
                continue
            reading = {}
            for key, indices in allowed.items():
                check = validator.evolve(schema={"const": obj[key]})
                options = {i for i in indices if check.is_valid(values[key][i])}
                if not options:
                    break
                reading[key] = options
            else:
                for key, indices in reading.items():
                    matches[key].update(indices)
        return matches

    def visit(branch):
        # A recursive edge adds no new information. The full validator
        # still checks the resulting object, including oneOf exclusivity.
        cache[id(branch)] = initial
        allowed = initial.copy()
        for layer in _object_constraints(root, branch):
            if layer is None:
                continue
            if any(key not in values for key in layer.get("required", [])):
                return None
            # A condition may reference a key absent from direct properties.
            for keyword in ("if", "then", "else", "not"):
                condition = layer.get(keyword)
                if isinstance(condition, dict):
                    constrained.update(condition_keys(condition))
            for key, options in values.items():
                for constraint in _property_constraints(layer, key):
                    if not isinstance(constraint, (dict, bool)):
                        continue
                    constrained.add(key)
                    check = validator.evolve(schema=constraint)
                    allowed[key] = {
                        i for i in allowed[key] if check.is_valid(options[i])
                    }
                    if not allowed[key]:
                        return None
            for objects in (
                [layer["const"]] if "const" in layer else None,
                layer.get("enum"),
            ):
                if isinstance(objects, list):
                    constrained.update(values)
                    allowed = exact_readings(objects, allowed)
                    if not all(allowed.values()):
                        return None

            required = []
            negated = layer.get("not")
            if isinstance(negated, dict) and predicate_keys(negated) == {"not"}:
                # Only the inner negation must stand alone. Other constraints
                # on the outer layer still apply independently.
                required.append(negated["not"])
            if "if" in layer:
                condition = layer["if"]
                if layer.get("else") is False:
                    # Only the positive branch can succeed.
                    required.extend([condition, layer.get("then", True)])
                elif layer.get("then") is False:
                    # Negate the whole predicate, never individual fields.
                    required.append(layer.get("else", True))
                    if isinstance(condition, dict) and predicate_keys(condition) == {
                        "not"
                    }:
                        required.append(condition["not"])
                    elif condition_result(condition, allowed) is True:
                        return None
                else:
                    result = condition_result(condition, allowed)
                    if result is not None:
                        required.append(layer.get("then" if result else "else", True))
            for selected in required:
                if selected is False:
                    return None
                if isinstance(selected, dict):
                    child = resolve(selected)
                    if child is None:
                        return None
                    for key in allowed:
                        allowed[key] = allowed[key] & child[key]
                        if not allowed[key]:
                            return None
            for keyword in ("oneOf", "anyOf"):
                branches = layer.get(keyword)
                if not isinstance(branches, list):
                    continue
                viable = [
                    resolve(child) if isinstance(child, dict) else initial
                    for child in branches
                    if child is not False
                ]
                viable = [child for child in viable if child is not None]
                if not viable:
                    return None
                for key in allowed:
                    if any(child[key] != viable[0][key] for child in viable[1:]):
                        discriminators.add(key)
                    allowed[key] = allowed[key].intersection(
                        set().union(*(child[key] for child in viable))
                    )
                    if not allowed[key]:
                        return None
        return allowed

    def resolve(branch):
        if id(branch) not in cache:
            cache[id(branch)] = visit(branch)
        return cache[id(branch)]

    return resolve(root), constrained, discriminators


_MAX_ARGUMENT_STATES = 64


class _ArgumentSearchLimit(RuntimeError):
    """The search budget expired before a schema reading was confirmed."""


def _resolve_object_arguments(
    root: Dict[str, Any], args: Dict[str, Any], raw: Dict[str, str]
) -> Optional[Dict[str, Any]]:
    """Resolve ambiguous ATEM values against the complete object schema."""

    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import UnknownType
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    try:
        validator = Draft202012Validator(root, registry=Registry())
        values = {}
        for key, text in raw.items():
            try:
                decoded = json.loads(text)
                json.dumps(decoded, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except (ValueError, RecursionError):
                values[key] = [text]
            else:
                values[key] = [text, decoded]

        # Pin one ambiguous field at a time. Re-evaluating the branches
        # propagates its constraints to siblings before the next choice.
        pending: List[Dict[str, set]] = [{}]
        deferred: List[Dict[str, set]] = []
        for _ in range(_MAX_ARGUMENT_STATES):
            if not pending and not deferred:
                break
            fixed = (pending or deferred).pop()
            allowed, constrained, discriminators = _object_readings(
                root, values, validator, fixed
            )
            if allowed is None:
                continue
            candidate = {}
            ambiguous = []
            fallback = []
            for key in sorted(allowed):
                indices = allowed[key]
                options = values[key]
                if key not in constrained and len(indices) > 1:
                    candidate[key] = args[key]
                elif len(indices) == 1:
                    candidate[key] = options[next(iter(indices))]
                else:
                    # Try discriminators first, then fields affected by conditions.
                    if key in discriminators:
                        ambiguous.append(key)
                    else:
                        fallback.append(key)
                    literal = isinstance(options[1], str) or args[key] == options[0]
                    candidate[key] = options[0 if literal else 1]
            if validator.is_valid(candidate):
                return candidate
            if not fixed and (ambiguous or fallback):
                # Check common readings before branching. Keep fixed and
                # unconstrained fields intact, including string identifiers.
                for index in (1, 0):
                    alternative = candidate.copy()
                    for key in ambiguous + fallback:
                        alternative[key] = values[key][index]
                    if alternative != candidate and validator.is_valid(alternative):
                        return alternative
            if ambiguous or fallback:
                key = (ambiguous or fallback)[0]
                first = 0 if ambiguous or candidate[key] != values[key][0] else 1
                # Exhaust relevant combinations before spending the budget
                # on unrelated fields in a rejected branch.
                queue = pending if ambiguous else deferred
                queue.append({**fixed, key: {1 - first}})
                queue.append({**fixed, key: {first}})
        if pending or deferred:
            raise _ArgumentSearchLimit(
                "Muse tool argument search limit reached before resolving the schema"
            )
        # Never publish a candidate already rejected by the complete schema.
        return None
    except (
        UnknownType,
        Unresolvable,
        ArithmeticError,
        RecursionError,
        TypeError,
        ValueError,
        AttributeError,
        KeyError,
        re.error,
    ):
        # Preserve the non-strict fallback for invalid or recursive schemas.
        pass
    return args


@register_tool_parser("muse")
class MuseToolParser(ToolParser):
    # A truncated ATEM block is not user-facing text, even without a complete call.
    filters_plain_text = True

    @staticmethod
    def _is_string_parameter(
        function_name: Optional[str], parameter_name: str, raw: Optional[str] = None
    ) -> bool:
        for tool in request_tools_var.get() or ():
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(function, dict) or function.get("name") != function_name:
                continue
            root = function.get("parameters")
            if not isinstance(root, dict):
                return False
            # Framing must preserve a possible string before sibling values
            # are available to select the actual object branch.
            if raw is None:
                pending = [root]
                seen = set()
                while pending:
                    branch = pending.pop()
                    if id(branch) in seen:
                        continue
                    seen.add(id(branch))
                    for layer in _object_constraints(root, branch):
                        if layer is None or any(
                            _schema_includes_string(root, prop)
                            for prop in _property_constraints(layer, parameter_name)
                        ):
                            return True
                        for keyword in ("oneOf", "anyOf"):
                            options = layer.get(keyword)
                            if isinstance(options, list):
                                pending.extend(
                                    child
                                    for child in options
                                    if isinstance(child, dict)
                                )
                return False
            # Constraints from the root, local references and allOf apply together.
            constraints = []
            for layer in _object_constraints(root):
                if layer is None:
                    return True
                constraints.extend(_property_constraints(layer, parameter_name))
            if not constraints:
                return False
            schema = constraints[0] if len(constraints) == 1 else {"allOf": constraints}
            return _schema_includes_string(root, schema, raw)
        return False

    def _parse_parameters(self, name: str, body: str) -> Optional[Dict[str, Any]]:
        # Consume the entire argument list. A partial match must not turn a
        # malformed invocation into an apparently valid no-argument call.
        args: Dict[str, Any] = {}
        raw: Dict[str, str] = {}
        offset = 0
        while param := _PARAMETER.search(body, offset):
            key, value = html.unescape(param[1]), param[2]
            is_string = self._is_string_parameter(name, key, value)
            end = _json_parameter_end(body, param.start(2), param.end(2))
            if end < 0:
                # _invocations confirmed a final literal JSON fragment.
                end = param.end(2)
            if end == param.end(2) and is_string and not _QUOTED_INVOKE.search(value):
                end = _string_end(body, end, name)
                if end < 0:
                    return None
            if end != param.end(2):
                value = body[param.start(2) : end]
                is_string = self._is_string_parameter(name, key, value)
            elif (
                _QUOTED_INVOKE.search(value)
                or not _AFTER_PARAMETER.match(body, param.end())
            ) and (is_string or self._is_string_parameter(name, key)):
                is_string = True
                # _invocations already verified the enclosing call. The
                # fallback must consume the entire remaining argument list.
                end = _literal_end(
                    body,
                    param.start(2),
                    end,
                    name,
                    allow_fallback=not body[param.end() :].strip(),
                )
                if end < 0:
                    return None
                value = body[param.start(2) : end]
            if body[offset : param.start()].strip() or not key.strip() or key in args:
                return None
            offset = end + len(_PARAMETER_CLOSE)
            raw[key] = value
            if not is_string:
                try:
                    value = json.loads(value)
                except (ValueError, RecursionError):
                    if re.search(r"<atem:parameter(?:\s|>)", value):
                        return None
            args[key] = value
        if body[offset:].strip():
            return None
        tools = request_tools_var.get()
        for tool in tools or ():
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(function, dict) or function.get("name") != name:
                continue
            schema = function.get("parameters")
            if isinstance(schema, dict):
                alternatives = False
                for layer in _object_constraints(schema):
                    if layer is None:
                        continue
                    alternatives |= any(
                        key in layer
                        for key in ("oneOf", "anyOf", "if", "not", "const", "enum")
                    )
                    required = layer.get("required")
                    if isinstance(required, list) and any(
                        not isinstance(key, str) or key not in args for key in required
                    ):
                        return None
                if alternatives:
                    try:
                        resolved = _resolve_object_arguments(schema, args, raw)
                    except _ArgumentSearchLimit:
                        logging.getLogger(__name__).warning(
                            "Muse tool invocation skipped: argument search exhausted %d states",
                            _MAX_ARGUMENT_STATES,
                        )
                        return None
                    if resolved is None:
                        return None
                    args = resolved
            break
        else:
            # Standalone parsing has no request schema. An explicit list is authoritative.
            if tools is not None:
                return None
        # json.loads accepts NaN and can overflow a finite exponent to infinity.
        try:
            json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError):
            return None
        return args

    def _events(
        self,
        model_output: str,
        streaming: bool = False,
        consumed: Optional[List[int]] = None,
    ):
        events: List[Union[_TextEvent, _ToolEvent]] = []
        # Only the first channel can start without an explicit end marker.
        if not model_output.startswith(_START):
            prefix, end, rest = model_output.partition(_EOM)
            if streaming and not end:
                if _START.startswith(prefix):
                    return events
                pending = self._partial_marker_length(prefix, (_EOM,))
                if pending:
                    prefix = prefix[:-pending]
            if prefix:
                events.append((prefix, None, None))
            if not end:
                return events
            model_output = rest
        for name, body, settled in _channels(model_output, streaming):
            if name in {"user", "commentary"} and body:
                events.append((body, None, None))
            if name in {"user", "commentary", "self"}:
                continue
            # A channel boundary also confirms a final bare invocation.
            if (settled or not streaming) and body.rstrip().endswith(_INVOKE_CLOSE):
                body += _CALLS_CLOSE
            for function_name, arguments in _invocations(
                body, settled, name, self, streaming, consumed if not settled else None
            ):
                if name != "tool" and function_name != name:
                    continue
                args = self._parse_parameters(function_name, arguments)
                if args is not None:
                    events.append((None, function_name, args))
        return events

    def extract_tool_calls(self, model_output: str):
        return self._events(model_output) or [("", None, None)]

    def flush_streaming_tool_calls(
        self, current_text: str, finish_reason: str
    ) -> List[_StreamToolEvent]:
        """Release a bare invocation or a final ambiguous text parameter."""
        if not current_text.rstrip().endswith((_INVOKE_CLOSE, _CALLS_CLOSE)):
            return []
        state = request_tool_state_var.get()
        cache = state.get("muse_events") if state else None
        base = 0
        if cache and cache["length"] == len(current_text):
            base = cache["base"]
            current_text = cache["prefix"] + current_text[cache["offset"] :]
            previous = cache["events"]
        else:
            previous = self._events(current_text, True)
        emitted = sum(1 for _, name, _ in previous if name)
        calls = [
            (name, args)
            for _, name, args in self._events(current_text)
            if name and args is not None
        ]
        return [
            (None, name, args, base + i)
            for i, (name, args) in enumerate(calls)
            if i >= emitted
        ]

    def flush_streaming_content(self, text: str) -> Optional[str]:
        if text and _START.startswith(text) and text != _START:
            return text
        pending = self._partial_marker_length(text, _BOUNDARIES)
        if not pending:
            return None
        last = text.rsplit(_EOM, 1)[-1]
        if _EOM not in text and not last.startswith(_START):
            return text[-pending:] if _EOM.startswith(text[-pending:]) else None
        header = _HEADER.match(last)
        if header and header[1] in {"user", "commentary"}:
            return text[-pending:]
        return None

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ):
        prior = previous_text[-1] if previous_text else ""
        state = request_tool_state_var.get()
        cache = state.get("muse_events") if state is not None and prior else None
        offset, base, previous = 0, 0, None
        prefix = ""
        if cache is not None and cache["length"] == len(prior):
            offset, base, previous = cache["offset"], cache["base"], cache["events"]
            start = len(prior)
            cache["length"] = len(current_text)
            prefix = cache["prefix"]
            markers: Tuple[str, ...] = cache["markers"]
            if markers:
                # Include the overlap for a marker split across chunks.
                if not any(
                    current_text.find(tag, max(0, start - len(tag) + 1)) >= 0
                    for tag in markers
                ):
                    if cache["tool"]:
                        return None
                    left = start - self._partial_marker_length(prior, markers)
                    right = len(current_text) - self._partial_marker_length(
                        current_text, markers
                    )
                    return (
                        (current_text[left:right], None, None) if right > left else None
                    )
                if not cache["tool"]:
                    previous = self._events(prior[offset:], True)
        if previous is None:
            previous = self._events(prior, True) if prior else []
        window = prefix + current_text[offset:]
        header = None
        if window.startswith(_EOM):
            header = _HEADER.match(window, len(_EOM))
        elif window.startswith(_START):
            header = _HEADER.match(window)
        consumed: List[int] = []
        single = header is not None and not _BOUNDARY.search(window, header.end())
        current = self._events(window, True, consumed if single else None)
        events: List[Union[_TextEvent, _StreamToolEvent]] = []
        call_index = base
        for i, (content, name, args) in enumerate(current):
            if name:
                if i >= len(previous):
                    events.append((None, name, args, call_index))
                call_index += 1
            else:
                sent = len(previous[i][0]) if i < len(previous) else 0
                if content[sent:]:
                    events.append((content[sent:], None, None))
        if state is not None:
            # A complete EOM settles all preceding calls. Keep it as the
            # channel anchor so partial headers cannot leak as plain text.
            boundary = window.rfind(_EOM)
            if boundary > 0:
                offset += boundary - len(prefix)
                prefix = ""
                window = window[boundary:]
                current = self._events(window, True) if len(window) > len(_EOM) else []
                base = call_index - sum(1 for _, name, _ in current if name)
                header = _HEADER.match(window, len(_EOM))
            elif consumed and header and header[1] not in (None, "self"):
                # Only retire closers accepted by the ATEM parser, never a
                # literal closing tag inside a string or JSON argument.
                offset += header.end() + consumed[0] - len(prefix)
                prefix = window[: header.end()]
                base, current = call_index, []
            markers = ()
            tool = False
            if header and not _BOUNDARY.search(window, header.end()):
                if header[1] in ("user", "commentary"):
                    markers = _BOUNDARIES
                elif header[1] not in (None, "self"):
                    tool = True
                    markers = (
                        *_BOUNDARIES,
                        _INVOKE_CLOSE,
                        _CALLS_CLOSE,
                        "<atem:invoke ",
                        '">',
                    )
            elif (
                not offset
                and not window.startswith(_START)
                and not _START.startswith(window)
                and _EOM not in window
            ):
                markers = (_EOM,)
            state["muse_events"] = {
                "length": len(current_text),
                "offset": offset,
                "base": base,
                "events": current,
                "tool": tool,
                "markers": markers,
                "prefix": prefix,
            }
        return events[0] if len(events) == 1 else events or None
