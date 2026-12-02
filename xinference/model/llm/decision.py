from __future__ import annotations

import asyncio
import json
import math
import string
import time
from collections.abc import AsyncIterator, Callable
from threading import Event
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .context_length import ContextLengthExceeded


class DecisionScoringError(RuntimeError):
    """The engine returned unusable probabilities for a decision question."""


class DecisionQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice", "noul", "score"]
    instructions: str
    criteria: dict[str, str | None] | list[str] | None = None

    @model_validator(mode="after")
    def validate_criteria(self) -> DecisionQuestion:
        if self.type == "choice" and isinstance(self.criteria, list):
            if len(set(self.criteria)) != len(self.criteria):
                raise ValueError("choice labels must be unique")
            self.criteria = dict.fromkeys(self.criteria)
        if self.type == "choice" and not (
            isinstance(self.criteria, dict) and 2 <= len(self.criteria) <= 26
        ):
            raise ValueError("choice requires 2 to 26 options")
        if self.type == "choice" and self.criteria and not all(self.criteria):
            raise ValueError("choice labels must be nonempty strings")
        if self.type == "score" and not (
            isinstance(self.criteria, list)
            and 2 <= len(self.criteria) <= 10
            and all(self.criteria)
        ):
            raise ValueError("score requires 2 to 10 levels")
        if (
            self.type == "noul"
            and self.criteria is not None
            and not (
                isinstance(self.criteria, dict)
                and self.criteria.keys() <= {"true", "false"}
            )
        ):
            raise ValueError("noul criteria accepts true and false descriptions")
        return self

    def options(self) -> tuple[list[str], dict[str, str | None]]:
        if self.type == "choice":
            assert isinstance(self.criteria, dict)
            labels = list(string.ascii_uppercase[: len(self.criteria)])
            return labels, self.criteria
        if self.type == "score":
            assert isinstance(self.criteria, list)
            levels: dict[str, str | None] = {
                str(i): name for i, name in enumerate(self.criteria)
            }
            return list(levels), levels
        criteria = self.criteria or {}
        assert isinstance(criteria, dict)
        return ["yes", "no"], {"yes": criteria.get("true"), "no": criteria.get("false")}


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    state: str | dict[str, Any] | list[Any]
    questions: dict[str, DecisionQuestion] = Field(min_length=1, max_length=64)
    instructions: str = ""
    chat_template_kwargs: dict[Literal["enable_thinking"], Literal[False]] = Field(
        default_factory=dict
    )
    cache_salt: str | None = None

    @model_validator(mode="after")
    def validate_question_ids(self) -> DecisionRequest:
        if any(not 1 <= len(name) <= 100 for name in self.questions):
            raise ValueError("question names must contain 1 to 100 characters")
        return self


def _encode_decision_prompt(
    tokenizer: Any,
    text: str,
    labels: list[str],
    chat_template: str | None,
    context_length: int | None,
    cancelled: Event,
) -> tuple[list[int], list[int]]:
    if cancelled.is_set():
        raise asyncio.CancelledError
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        chat_template=(
            chat_template if chat_template and chat_template.strip() else None
        ),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if cancelled.is_set():
        raise asyncio.CancelledError
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    if not prompt_ids:
        raise DecisionScoringError("Decision chat template rendered an empty prompt")
    if context_length is not None and len(prompt_ids) >= context_length:
        raise ContextLengthExceeded(
            "Decision prompt leaves no room for an output token",
            input_tokens=len(prompt_ids),
            max_model_len=context_length,
            stage="decision_prompt",
        )
    label_ids = []
    for label in labels:
        if cancelled.is_set():
            raise asyncio.CancelledError
        full_ids = tokenizer.encode(rendered + label, add_special_tokens=False)
        if full_ids[:-1] != prompt_ids:
            raise DecisionScoringError(
                f"Label {label!r} is not a single continuation token"
            )
        label_ids.append(full_ids[-1])
    return prompt_ids, label_ids


async def run_decision(
    request: DecisionRequest,
    tokenizer: Any,
    request_id: str,
    generate: Callable[[dict, list[int]], AsyncIterator[Any]],
    *,
    chat_template: str | None = None,
    context_length: int | None = None,
) -> dict:
    state = request.state
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False)
    answers, diagnostics = {}, {}
    input_tokens = 0
    for name, question in request.questions.items():
        labels, options = question.options()
        choices = "\n".join(
            f"{label}: {key}" + (f" - {description}" if description else "")
            for label, (key, description) in zip(labels, options.items())
        )
        text = (
            f"{state}\n\n{request.instructions}\n{question.instructions}\n{choices}\n"
            "Reply with only the label of the best option."
        )
        cancelled = Event()
        try:
            prompt_ids, label_ids = await asyncio.to_thread(
                _encode_decision_prompt,
                tokenizer,
                text,
                labels,
                chat_template,
                context_length,
                cancelled,
            )
        except asyncio.CancelledError:
            cancelled.set()
            raise
        prompt: dict[str, list[int] | str] = {"prompt_token_ids": prompt_ids}
        if request.cache_salt is not None:
            prompt["cache_salt"] = request.cache_salt
        result = None
        async for result in generate(prompt, label_ids):
            pass
        if result is None or not result.outputs:
            raise DecisionScoringError("vLLM returned no decision token")
        output = result.outputs[0]
        if not output.token_ids or not output.logprobs:
            raise DecisionScoringError("vLLM returned no decision token probabilities")
        logprobs = output.logprobs[0]
        if logprobs is None or any(
            logprobs.get(token_id) is None for token_id in label_ids
        ):
            raise DecisionScoringError("vLLM omitted decision label probabilities")
        scores = [logprobs[token_id].logprob for token_id in label_ids]
        peak = max(scores)
        if not math.isfinite(peak) or any(math.isnan(score) for score in scores):
            raise DecisionScoringError(
                "Model returned no usable decision probabilities"
            )
        weights = [math.exp(score - peak) for score in scores]
        total = sum(weights)
        winner = scores.index(peak)
        probabilities = {key: weight / total for key, weight in zip(options, weights)}
        answer: dict[str, str | float | dict[str, float] | dict[str, str | None]] = {
            "type": question.type,
            "probabilities": probabilities,
            "confidence": weights[winner] / total,
        }
        if question.type == "choice":
            answer["choice"] = list(options)[winner]
        elif question.type == "noul":
            answer["noul"] = probabilities["yes"]
        else:
            answer["score"] = sum(i * p for i, p in enumerate(probabilities.values()))
            answer["legend"] = options
        answers[name] = answer
        diagnostics[name] = {
            "label_mass": min(1.0, math.exp(peak) * total),
            "argmax_is_label": output.token_ids[0] in label_ids,
        }
        input_tokens += len(prompt_ids)
    return {
        "id": request_id,
        "object": "structured_decision",
        "created": int(time.time()),
        "model": request.model,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": len(answers)},
        "diagnostics": diagnostics,
    }
