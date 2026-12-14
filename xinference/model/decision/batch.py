# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

"""Text-only forward passes for Decision models in the shared batch queue."""

from typing import Any, Dict, Iterable, Iterator, List, Tuple, TypeVar

from ...core.exceptions import InvalidModelRequestError
from ..batch import BatchRequestError

_Row = TypeVar("_Row")


def _padded_batches(
    rows: Iterable[Tuple[int, _Row]], max_rows: int, max_tokens: int
) -> Iterator[List[_Row]]:
    """Limit padded work to one context window, even with very uneven inputs."""
    batch: List[_Row] = []
    width = 0
    for length, row in rows:
        if batch and (
            len(batch) >= max_rows or max(width, length) * (len(batch) + 1) > max_tokens
        ):
            yield batch
            batch = []
            width = 0
        width = max(width, length)
        batch.append(row)
    if batch:
        yield batch


def d3_text_batch(model, payloads: List[Dict[str, Any]], max_length: int) -> list:
    # Each D3 question is one independent row. Question names need only be unique
    # within a request, and prepare() may leave some questions with errors only.
    results: list = [None] * len(payloads)
    requests = {}
    rows = []
    for index, payload in enumerate(payloads):
        try:
            prepared = model.prepare(payload["state"], payload["questions"])
        except ValueError as exc:
            results[index] = BatchRequestError(InvalidModelRequestError(str(exc)))
            continue
        probabilities: Dict[str, List[float]] = {}
        requests[index] = (prepared, probabilities)
        for key in prepared.runnable:
            sequence = prepared.sequences[key]
            count = len(prepared.questions[key].keys)
            rows.append((len(sequence), (probabilities, key, sequence, count)))

    for batch in _padded_batches(rows, model.batch_size, max_length):
        scores = model.probabilities(
            [row[2] for row in batch], [row[3] for row in batch]
        )
        for (probabilities, key, _, _), score in zip(batch, scores, strict=True):
            probabilities[key] = score

    for index, (prepared, probabilities) in requests.items():
        tokens = sum(map(len, prepared.sequences.values()))
        result = model.respond(prepared, probabilities, tokens)
        results[index] = {**result, "model": payloads[index]["model"]}
    return results


def clef_text_batch(
    reference, model, processor, payloads: List[Dict[str, Any]], max_length: int
) -> list:
    import torch

    # The Clef head scores all fields of a record jointly. Keep the entire
    # schema together and let the reference collator pad independent records.
    results: list = [None] * len(payloads)
    rows = []
    for index, payload in enumerate(payloads):
        try:
            record = reference.encode_record(
                processor.tokenizer, payload, max_length=max_length, processor=processor
            )
        except ValueError as exc:
            results[index] = BatchRequestError(InvalidModelRequestError(str(exc)))
            continue
        rows.append((len(record.input_ids), (index, record)))

    with torch.inference_mode():
        for batch in _padded_batches(rows, len(payloads), max_length):
            inputs = reference.collate_records(
                [record for _, record in batch],
                processor.tokenizer.pad_token_id,
                next(model.parameters()).device,
            )
            for (index, record), logits in zip(batch, model(inputs), strict=True):
                payload = payloads[index]
                answers = {}
                for question, scores in zip(record.questions, logits, strict=True):
                    probabilities = dict(
                        zip(
                            question.option_ids,
                            scores.float().softmax(-1).tolist(),
                            strict=True,
                        )
                    )
                    answers[question.question_id] = reference.systemone_answer(
                        payload["questions"][question.question_id], probabilities
                    )
                results[index] = {
                    "model": payload["model"],
                    "answers": answers,
                    "usage": {
                        "input_tokens": len(record.input_ids),
                        "output_tokens": 0,
                    },
                }
    return results
