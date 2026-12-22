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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .core import RerankModelFamilyV2


DEFAULT_RERANK_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
YUANBAO_V15_QUERY_TEMPLATE = ": {instruction}\n: {query}\n"
YUANBAO_V15_DOCUMENT_TEMPLATE = ": {doc}"
# The assistant header ends with one newline, followed by the four scoring newlines.
YUANBAO_V15_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n\n\n\n\n"


def is_yuanbao_v15_reranker(model_name: str) -> bool:
    return model_name.startswith("Tencent-Yuanbao-Reranker-v1.5-")


def is_yuanbao_reranker(model_name: str) -> bool:
    return model_name.startswith("Yuanbao-Reranker-") or is_yuanbao_v15_reranker(
        model_name
    )


def get_model_version(rerank_model: "RerankModelFamilyV2") -> str:
    return rerank_model.model_name


def is_qwen3_reranker(model_name: str) -> bool:
    name = model_name.lower()
    return any(family in name for family in ("qwen3", "r3-rerank", "yuanbao-reranker"))


instruction_cfg = {
    "minicpm-reranker": "Query: ",
}


def preprocess_sentence(query: str, instruction: Any, model_name: str) -> str:
    if instruction and isinstance(instruction, str):
        return f"{instruction}{query}"
    if instruction is None:
        for k, v in instruction_cfg.items():
            if k.lower() in model_name.lower():
                return f"{v}{query}"
    return query
