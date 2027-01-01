# Copyright 2022-2026 Xinference Holdings Pte. Ltd
import inspect
from itertools import groupby
from typing import Any, Dict, List, Mapping, Optional, Sequence

QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"


def qwen4_order_tool_images(messages: List[Dict]) -> List[Dict]:
    """Match the native encoder's tool-result order before collecting images."""
    ordered = []
    call_positions: Dict[str, int] = {}
    for role, group in groupby(messages, key=lambda message: message.get("role")):
        batch = list(group)
        if role == "assistant":
            call_positions = {}
            for position, call in enumerate(batch[-1].get("tool_calls") or []):
                if isinstance(call, dict) and call.get("id") is not None:
                    call_positions.setdefault(str(call["id"]), position)
        if (
            role == "tool"
            and len(batch) > 1
            and any(
                part["type"] == "image"
                for message in batch
                for part in (message.get("content") or [])
            )
        ):
            result_ids = [
                message.get("tool_call_id", message.get("id")) for message in batch
            ]
            if all(
                result_id is not None and str(result_id) in call_positions
                for result_id in result_ids
            ):
                batch = [
                    message
                    for _, message in sorted(
                        zip(result_ids, batch),
                        key=lambda result: call_positions[str(result[0])],
                    )
                ]
        ordered.extend(batch)
    return ordered


def qwen4_chat_context(
    context: Dict[str, Any], default_thinking: bool
) -> Dict[str, Any]:
    """Resolve native effort before adding the launch-time thinking default."""
    context = dict(context)
    thinking = context.get("enable_thinking", context.get("thinking"))
    effort = context.get("reasoning_effort")
    if effort is not None:
        effort_thinking = effort != "off"
        if thinking is not None and thinking != effort_thinking:
            raise ValueError(
                "Conflicting enable_thinking and reasoning_effort for Qwen4"
            )
        thinking = effort_thinking
    context["enable_thinking"] = default_thinking if thinking is None else thinking
    return context


def qwen4_prompt_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    tools: Optional[List[Dict]],
    context: Dict[str, Any],
) -> List[int]:
    """Keep control tokens distinct from the same text typed by a user."""
    apply_chat_template = tokenizer.apply_chat_template
    options = {}
    # The native tokenizer already encodes chat segments separately.
    if "sanitize_control_tokens" in inspect.signature(apply_chat_template).parameters:
        options["sanitize_control_tokens"] = True
    return apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=context["enable_thinking"],
        reasoning_effort=context.get("reasoning_effort"),
        preserve_thinking=context.get("preserve_thinking", True),
        **options,
    )
