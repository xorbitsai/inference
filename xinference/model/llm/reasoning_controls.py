# Copyright 2022-2026 Xinference Holdings Pte. Ltd
"""Model-declared reasoning effort and request-local thinking budgets."""

import copy
import json
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ..._compat import BaseModel, Field, StrictInt, validator

# Families whose chat template reads thinking_budget itself. For Seed-OSS, 0
# closes reasoning in the prompt; it is never an engine token budget.
TEMPLATE_THINKING_BUDGET_FAMILIES = frozenset({"seed-oss"})


class ReasoningEffortConfig(BaseModel):
    """Declared effort names, optional integer range and explicit aliases.

    An alias maps a declared name to an integer in ``integer_range`` or to
    another declared name the template renders natively (for example an
    OpenAI-standard ``medium`` on a model without that level). Aliases are part
    of the published capability, so a client can see what a name resolves to;
    undeclared names are still rejected.
    """

    values: List[str]
    integer_range: Optional[Tuple[int, int]] = None
    aliases: Dict[str, Union[StrictInt, str]] = Field(default_factory=dict)

    @validator("values")
    def validate_values(cls, value):
        if (
            not value
            or any(not item for item in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError("values must contain distinct, nonempty effort names")
        return value

    @validator("integer_range")
    def validate_range(cls, value):
        if value is not None and not 1 <= value[0] <= value[1]:
            raise ValueError("integer_range must be an increasing positive range")
        return value

    @validator("aliases")
    def validate_aliases(cls, value, values):
        names = values.get("values", [])
        bounds = values.get("integer_range")
        for name, target in value.items():
            if name not in names:
                raise ValueError("aliases must map declared names")
            if isinstance(target, str):
                # One hop to a name the template renders itself: no chains,
                # no self-reference, no undeclared target.
                if target == name or target not in names or target in value:
                    raise ValueError(
                        "a name alias must point to another declared, unaliased name"
                    )
            elif bounds is None or not bounds[0] <= target <= bounds[1]:
                raise ValueError("aliases must map declared names into integer_range")
        return value

    def normalize(self, value: Any, parameter: str) -> Union[str, int]:
        if isinstance(value, str) and value in self.values:
            return self.aliases.get(value, value)
        if (
            type(value) is int
            and self.integer_range is not None
            and self.integer_range[0] <= value <= self.integer_range[1]
        ):
            return value
        allowed = ", ".join(self.values)
        if self.integer_range is not None:
            allowed += f", or an integer from {self.integer_range[0]} to {self.integer_range[1]}"
        raise ValueError(f"Invalid {parameter}. Supported values are {allowed}.")


def normalize_reasoning_controls(
    config: Dict[str, Any],
    capability: Optional[ReasoningEffortConfig],
    template_zero_budget: bool = False,
) -> Dict[str, Any]:
    """Validate explicit controls without deriving effort from token limits."""
    config = copy.deepcopy(config)
    context = config.get("chat_template_kwargs") or {}
    if isinstance(context, str):
        context = json.loads(context)
    if not isinstance(context, dict):
        raise ValueError("chat_template_kwargs must be an object")
    has_effort = "reasoning_effort" in config
    has_template_effort = "reasoning_effort" in context
    if has_effort or has_template_effort:
        if capability is None:
            raise NotImplementedError(
                "This model has no declared native reasoning_effort support"
            )
        effort = capability.normalize(
            config["reasoning_effort"] if has_effort else context["reasoning_effort"],
            (
                "reasoning_effort"
                if has_effort
                else "chat_template_kwargs.reasoning_effort"
            ),
        )
        if (
            has_effort
            and has_template_effort
            and effort
            != capability.normalize(
                context["reasoning_effort"], "chat_template_kwargs.reasoning_effort"
            )
        ):
            raise ValueError("Conflicting reasoning_effort values")
        context["reasoning_effort"] = effort
        config.pop("reasoning_effort", None)
    if "thinking_budget" in config:
        budget = config.pop("thinking_budget")
        if "thinking_budget" in context and context["thinking_budget"] != budget:
            raise ValueError("Conflicting thinking_budget values")
        context["thinking_budget"] = budget
    budget = context.get("thinking_budget")
    # A template-level 0 is kept for the chat template only.
    template_zero = template_zero_budget and type(budget) is int and budget == 0
    if "thinking_budget" in context and not template_zero:
        if type(budget) is not int or budget < 1:
            raise ValueError("thinking_budget must be a positive integer")
        maximum = config.get("max_tokens")
        if maximum is not None and budget >= maximum:
            raise ValueError("thinking_budget must be less than max_tokens")
        if context.get("enable_thinking") is False or context.get("thinking") is False:
            raise ValueError("thinking_budget requires thinking to be enabled")
        context["enable_thinking"] = True
    if context or "chat_template_kwargs" in config:
        config["chat_template_kwargs"] = context
    return config


def has_reasoning_controls(config: Dict[str, Any]) -> bool:
    if "reasoning_effort" in config or "thinking_budget" in config:
        return True
    context = config.get("chat_template_kwargs") or {}
    if isinstance(context, str):
        context = json.loads(context)
    return isinstance(context, dict) and bool(
        {"reasoning_effort", "thinking_budget"} & context.keys()
    )


def active_guided_constraints(config: Mapping[str, Any]) -> List[str]:
    return (["guided_json"] if config.get("guided_json") is not None else []) + [
        key
        for key in (
            "guided_choice",
            "guided_regex",
            "guided_grammar",
            "guided_json_object",
        )
        if config.get(key)
    ]
