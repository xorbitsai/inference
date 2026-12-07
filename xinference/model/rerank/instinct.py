# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared prompt and label handling for ZooWork Instinct rerankers."""

import importlib
from itertools import chain
from typing import Any, Optional, Sequence

from packaging.version import Version

from ...core.exceptions import InvalidModelRequestError
from ..utils import check_dependency_available, virtual_env_allows_missing_engine

INSTINCT_MODELS = frozenset(
    f"zoowork-instinct-reranker-{size}" for size in ("0.8b", "2b", "4b")
)
INSTINCT_BATCH_SIZE = 16
INSTINCT_INPUT_LIMIT = 2048
INSTINCT_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
INSTINCT_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
INSTINCT_MIN_VERSIONS = {"transformers": "5.12.0", "vllm": "0.34.0"}


def check_instinct_dependency(package: str):
    if virtual_env_allows_missing_engine():
        return True
    result = check_dependency_available(package)
    if result is not True:
        return result
    try:
        require_instinct_version(package, importlib.import_module(package).__version__)
    except ValueError as error:
        return False, str(error)
    return True


def require_instinct_version(package: str, version: str) -> None:
    minimum = INSTINCT_MIN_VERSIONS[package]
    if Version(version) < Version(minimum):
        raise ValueError(f"ZooWork Instinct reranker requires {package}>={minimum}")


def validate_instinct_request(
    queries: Sequence[Any],
    documents: Sequence[Any],
    instruction: Optional[str],
    max_chunks_per_doc: Optional[int],
) -> None:
    if max_chunks_per_doc is not None:
        raise InvalidModelRequestError(
            "ZooWork Instinct reranker does not support max_chunks_per_doc"
        )
    if instruction is not None and not isinstance(instruction, str):
        raise InvalidModelRequestError("ZooWork Instinct instruction must be a string")
    if any(not isinstance(value, str) for value in chain(queries, documents)):
        raise InvalidModelRequestError(
            "ZooWork Instinct reranker requires text queries and documents"
        )


def instinct_label_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    # The reference scorer includes case and leading-space variants.
    groups = []
    for word in ("yes", "no"):
        ids: set[int] = set()
        for variant in (word, word.capitalize()):
            variant_ids = set()
            for text in (variant, " " + variant):
                tokens = tokenizer.encode(text, add_special_tokens=False)
                if len(tokens) == 1:
                    variant_ids.add(tokens[0])
            if not variant_ids:
                raise ValueError(f"Cannot map {variant!r} to a single token")
            ids.update(variant_ids)
        groups.append(sorted(ids))
    return groups[0], groups[1]


def instinct_prompts(
    tokenizer: Any,
    queries: Sequence[str],
    documents: Sequence[str],
    instruction: Optional[str],
) -> list[str]:
    def truncate(text: str) -> str:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return (
            tokenizer.decode(ids[:INSTINCT_INPUT_LIMIT])
            if len(ids) > INSTINCT_INPUT_LIMIT
            else text
        )

    if instruction is None:
        instruction = INSTINCT_DEFAULT_INSTRUCTION
    truncated_queries = {query: truncate(query) for query in dict.fromkeys(queries)}
    return [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": INSTINCT_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"<Instruct>: {instruction}\n<Query>: {truncated_queries[query]}"
                        f"\n<Document>: {truncate(document)}"
                    ),
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for query, document in zip(queries, documents, strict=True)
    ]
