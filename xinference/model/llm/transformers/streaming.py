# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

from threading import Event, Thread
from typing import Any, Callable, Dict, Generator, Iterator


class GenerationStream:
    """Text of one generation thread.

    ``finish_reason`` is final once the stream is exhausted.
    """

    def __init__(self, chunks: Generator, state: Dict[str, str]) -> None:
        self._chunks = chunks
        self._state = state

    @property
    def finish_reason(self) -> str:
        return self._state["finish_reason"]

    def __iter__(self) -> Iterator:
        return self

    def __next__(self) -> Any:
        return next(self._chunks)

    def close(self) -> None:
        self._chunks.close()


def _reached_token_limit(
    generate: Callable, kwargs: Dict[str, Any], output: Any, steps: int
) -> bool:
    """Whether generation ran out of tokens instead of ending with an EOS token."""
    sequences = getattr(output, "sequences", output)
    if not hasattr(sequences, "shape"):  # Not token ids, e.g. ids with audio.
        return False
    config = getattr(getattr(generate, "__self__", None), "generation_config", None)
    max_new_tokens = kwargs.get("max_new_tokens")
    if max_new_tokens is None:
        # Transformers prefers the model's own max_new_tokens over max_length.
        max_new_tokens = getattr(config, "max_new_tokens", None)
    if max_new_tokens is not None:
        # Count steps: the output only includes the prompt for some models.
        limit_hit = steps >= max_new_tokens
    elif kwargs.get("max_length") is not None:
        limit_hit = sequences.shape[-1] >= kwargs["max_length"]
    else:
        return False
    if not limit_hit:
        return False
    eos_token_id = kwargs.get("eos_token_id")
    if eos_token_id is None:
        eos_token_id = getattr(config, "eos_token_id", None)
    if eos_token_id is None:
        return True
    eos_token_ids = (
        eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
    )
    return int(sequences[0, -1]) not in eos_token_ids


def generate_stream(generate: Callable, kwargs: Dict[str, Any]) -> GenerationStream:
    """Own a Transformers generation thread through cancellation and completion."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    kwargs = dict(kwargs)
    streamer = kwargs["streamer"]
    cancelled = Event()
    errors = []
    # The thread must not reference the stream itself: dropping an unfinished
    # stream has to close it and cancel the generation.
    state = {"finish_reason": "stop"}

    class Cancelled(StoppingCriteria):
        steps = 0

        def __call__(self, input_ids, scores, **kwargs):
            self.steps += 1  # Called once for every generated token.
            return cancelled.is_set()

    criterion = Cancelled()

    kwargs["stopping_criteria"] = StoppingCriteriaList(
        [*(kwargs.get("stopping_criteria") or []), criterion]
    )

    def run():
        try:
            output = generate(**kwargs)
            if _reached_token_limit(generate, kwargs, output, criterion.steps):
                state["finish_reason"] = "length"
        except Exception as exc:
            errors.append(exc)
            streamer.end()

    thread = Thread(target=run, daemon=True)
    thread.start()

    def iterate():
        try:
            yield None  # Establish ownership before returning an unread iterator.
            yield from streamer
            thread.join()  # A streamer may end before generate returns or raises.
            if errors:
                raise errors[0]
        finally:
            cancelled.set()
            thread.join()

    chunks = iterate()
    next(chunks)
    return GenerationStream(chunks, state)
