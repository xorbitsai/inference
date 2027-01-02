# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Request constraints for ordinary replicas sharing cross-engine Xavier KV."""

import asyncio
import json
from typing import Any, Literal, Mapping, Optional, TypedDict

from .exceptions import InvalidModelRequestError, ModelNotReadyError

# Keep the RPC payload plain strings so retained processes can deserialize it.
InferenceFeature = Literal[
    "tools",
    "forced_tool_choice",
    "cache_salt",
    "echo",
    "lora_name",
    "priority",
    "zero_priority",
    "response_format",
    "text_response_format",
    "guided_decoding",
    "logprobs",
    "prompt_logprobs",
    "n",
    "thinking_budget",
    "multimodal",
]
_DIRECT_FEATURES: tuple[InferenceFeature, ...] = (
    "tools",
    "cache_salt",
    "echo",
    "lora_name",
)

# An empty set explicitly declines all optional features. None means a
# replica has not yet reported its capabilities for this generation.
ReplicaCapabilities = dict[int, Optional[frozenset[InferenceFeature]]]


async def supports_thinking_budget(model: Any) -> bool:
    from .rpc_context import actor_call

    result = await actor_call(model, "get_reasoning_capabilities")
    if isinstance(result, (str, bytes)):
        result = json.loads(result)
    return isinstance(result, dict) and result.get("supports_thinking_budget") is True


async def read_actor_capabilities(
    model: Any, description: Mapping[str, Any]
) -> frozenset[InferenceFeature]:
    """Read once at load or adoption, including actors retained across upgrades."""
    try:
        return frozenset(await model.get_inference_capabilities())
    except AttributeError as exc:
        if "get_inference_capabilities" not in str(exc):
            raise

    # Pre-protocol actors expose the model metadata and two live probes.
    # Use the adapter declarations, never the Supervisor's installed engine version.
    from ..model.llm.llm_family import SUPPORTED_ENGINES

    name = str(description.get("model_engine", "")).lower()
    adapter = next(
        (
            classes[0]
            for engine, classes in SUPPORTED_ENGINES.items()
            if engine.lower() == name and classes
        ),
        None,
    )
    if adapter is None:
        return frozenset()
    try:
        priority = await model.supports_chat_priority()
    except AttributeError:
        priority = False
    try:
        budget = await supports_thinking_budget(model)
    except AttributeError:
        budget = False
    features = adapter.declared_inference_capabilities(
        tools=adapter.supports_tool_controls
        and description.get("supports_chat_tools") is True,
        forced=adapter.supports_forced_tool_choice,
        cache_salt=adapter.supports_cache_salt,
        zero_priority=adapter.supports_native_request_priority
        or adapter.supports_request_priority_fallback,
        priority=priority is True,
        thinking_budget=budget is True and adapter.supports_shared_prefix_budget,
    )
    # Older versions could accept the sampling option but did not return the scores.
    features.discard("prompt_logprobs")
    return frozenset(features)


async def retained_capabilities(
    worker: Any, uid: str, description=None
) -> frozenset[InferenceFeature]:
    """Compatibility path for Workers without a load-time snapshot."""
    async with asyncio.timeout(10):
        model = await worker.get_model(model_uid=uid)
        if description is None:
            description = await worker.describe_model(model_uid=uid)
        return await read_actor_capabilities(model, description)


class RoutingOptions(TypedDict, total=False):
    required_features: tuple[InferenceFeature, ...]


def routing_options(
    config: Mapping[str, Any],
    *,
    n: Optional[int] = None,
    messages: Optional[list] = None,
) -> RoutingOptions:
    """Send feature names only, never prompt content, schemas or cache salts."""
    from ..model.llm.reasoning_controls import active_guided_constraints
    from ..model.llm.tool_controls import is_forced_tool_choice

    features = [key for key in _DIRECT_FEATURES if config.get(key)]
    if config.get("priority") is not None:
        features.append("priority" if config["priority"] else "zero_priority")
    # Accepting an explicit plain text format does not require a grammar.
    fmt = config.get("response_format")
    if fmt:
        plain = isinstance(fmt, dict) and fmt.get("type") == "text"
        features.append("text_response_format" if plain else "response_format")
    if is_forced_tool_choice(config):
        features.append("forced_tool_choice")
    if active_guided_constraints(config):
        features.append("guided_decoding")
    # Legacy completions use integer zero to request the sampled token's score.
    if config.get("logprobs") is not None and config["logprobs"] is not False:
        features.append("logprobs")
    if config.get("prompt_logprobs") is not None:
        features.append("prompt_logprobs")
    if n is not None and n > 1:
        features.append("n")
    template = config.get("chat_template_kwargs")
    if isinstance(template, str):
        try:
            template = json.loads(template)
        except (ValueError, RecursionError):
            template = None  # Leave validation to the protocol handler.
    if config.get("thinking_budget") or (
        isinstance(template, dict) and template.get("thinking_budget")
    ):
        features.append("thinking_budget")
    for message in messages or ():
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict)
            and (
                part.get("type")
                in ("image_url", "video_url", "audio_url", "input_audio", "input_image")
                or "image" in part
                or "video" in part
                or "audio" in part
            )
            for part in content
        ):
            features.append("multimodal")
            break
    return {"required_features": tuple(features)} if features else {}


def eligible_replicas(
    capabilities: ReplicaCapabilities,
    active: list[int],
    features: tuple[InferenceFeature, ...],
) -> Optional[set[int]]:
    """None keeps ordinary scheduling, including the unfiltered fast path."""
    if not capabilities or not features:
        return None
    required = frozenset(features)
    compatible = {
        idx
        for idx, supported in capabilities.items()
        if supported is not None and required <= supported
    }
    eligible = compatible.intersection(active)
    if not eligible:
        if (
            compatible
            or None in capabilities.values()
            or any(idx not in capabilities for idx in active)
        ):
            raise ModelNotReadyError("No compatible replica is currently ready")
        raise InvalidModelRequestError(
            "No replica in this cross-engine deployment supports the requested "
            f"combination of options: {', '.join(features)}"
        )
    # Even if all current replicas match, keep the filter through reservation
    # and never transfer the request to a later, unverified generation.
    return eligible
