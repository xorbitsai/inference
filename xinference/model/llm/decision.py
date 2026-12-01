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
        if self.type == "choice" and not (
            isinstance(self.criteria, dict) and 1 <= len(self.criteria) <= 255
        ):
            raise ValueError("choice requires 1 to 255 named options")
        if self.type == "score" and not (
            isinstance(self.criteria, list) and 2 <= len(self.criteria) <= 10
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
    state: Any = None
    questions: dict[str, DecisionQuestion] = Field(min_length=1, max_length=64)
    instructions: str = ""
    chat_template_kwargs: dict[Literal["enable_thinking"], Literal[False]] = Field(
        default_factory=dict
    )
    cache_salt: str | None = None
    images: list[str] | None = Field(default=None, max_length=8)
    audio: list[str] | None = Field(default=None, max_length=8)
    videos: list[str] | None = Field(default=None, max_length=8)

    @model_validator(mode="after")
    def validate_question_ids(self) -> DecisionRequest:
        if "" in self.questions:
            raise ValueError("question IDs must be non-empty")
        for kind, items in (
            ("image", self.images),
            ("audio", self.audio),
            ("video", self.videos),
        ):
            for item in items or ():
                metadata, separator, data = item.partition(",")
                if (
                    not metadata.startswith(f"data:{kind}/")
                    or not metadata.endswith(";base64")
                    or not separator
                    or not data
                ):
                    raise ValueError(f"{kind} inputs must be inline base64 data URLs")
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
            raise ValueError(f"Label {label!r} is not a single continuation token")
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
    if request.images or request.audio or request.videos:
        raise ValueError(
            "Media inputs require a dedicated decision model on this endpoint"
        )
    if any(
        question.type == "choice"
        and isinstance(question.criteria, dict)
        and len(question.criteria) > len(string.ascii_uppercase)
        for question in request.questions.values()
    ):
        raise ValueError("LLM choice requires 1 to 26 named options")
    state = request.state
    if not isinstance(state, str):
        state = "" if state is None else json.dumps(state, ensure_ascii=False)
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
        if result is None:
            raise RuntimeError("vLLM returned no decision token")
        output = result.outputs[0]
        logprobs = output.logprobs[0]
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
            "confidence": math.exp(peak),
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
            "label_mass": math.exp(peak) * total,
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
