# Copyright 2022-2026 Xinference Holdings Pte. Ltd
from typing import Any, Dict, List, Mapping, Optional, Sequence

QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"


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
    return tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=context["enable_thinking"],
        reasoning_effort=context.get("reasoning_effort"),
        preserve_thinking=context.get("preserve_thinking", True),
    )
