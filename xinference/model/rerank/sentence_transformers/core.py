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
import importlib.util
import inspect
import logging
import math
import os
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from xoscar import extensible

from ....core.exceptions import InvalidModelRequestError
from ....device_utils import get_available_device
from ....types import Document, DocumentObj, Meta, Rerank, RerankTokens
from ....utils import dependency_import_guard, make_hashable
from ...batch import BatchMixin, BatchRequestError
from ...utils import (
    allow_trust_remote_code,
    check_dependency_available,
    is_flash_attn_available,
)
from ..core import RerankModel, RerankModelFamilyV2, RerankSpecV1
from ..instinct import (
    INSTINCT_BATCH_SIZE,
    INSTINCT_MODELS,
    check_instinct_dependency,
    instinct_label_ids,
    instinct_prompts,
    require_instinct_version,
    validate_instinct_request,
)
from ..nemotron import (
    NEMOTRON_BF16_RERANK_MODELS,
    NEMOTRON_NVFP4_RERANK_MODELS,
    check_nemotron_dependencies,
    nemotron_messages,
    prepare_nemotron_request,
    validate_nemotron_dependencies,
    validate_nemotron_rerank_options,
)
from ..utils import (
    DEFAULT_RERANK_INSTRUCTION,
    YUANBAO_V15_DOCUMENT_TEMPLATE,
    YUANBAO_V15_QUERY_TEMPLATE,
    YUANBAO_V15_SUFFIX,
    is_qwen3_reranker,
    is_yuanbao_reranker,
    is_yuanbao_v15_reranker,
    preprocess_sentence,
)

logger = logging.getLogger(__name__)
_RERANK_MIN_SPLIT_CHARS = 256


def _sort_score_indices(scores: Any, count: int) -> List[int]:
    """Return document indices ordered by descending score, preserving ties and sinking NaN."""
    return sorted(
        range(count),
        key=lambda i: (math.isnan(score := float(scores[i])), -score),
    )


def _get_causal_lm_rerank_forward_kwargs(model: Any) -> Dict[str, Any]:
    """Return safe forward optimizations supported by a causal LM reranker."""
    forward = getattr(model, "forward", None)
    if forward is None:
        return {}
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return {}

    kwargs: Dict[str, Any] = {}
    if "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = 1
    if "use_cache" in parameters:
        kwargs["use_cache"] = False
    return kwargs


@contextmanager
def _count_forward_tokens(model: Any):
    """Collect the non-padding token count of each ``model.forward`` call.

    JinaForRanking.rerank() calls ``self.forward(**batch)`` directly, so a
    module forward hook would not see it; wrap the instance attribute instead.
    """
    counts: List[int] = []
    forward = getattr(model, "forward", None)
    if forward is None:
        yield counts
        return
    instance_forward = vars(model).get("forward")

    def counting_forward(*args, **kwargs):
        mask = kwargs.get("attention_mask")
        if mask is not None:
            counts.append(int(mask.sum()))
        return forward(*args, **kwargs)

    model.forward = counting_forward
    try:
        yield counts
    finally:
        if instance_forward is None:
            del model.forward
        else:
            model.forward = instance_forward


class SentenceTransformerRerankModel(RerankModel, BatchMixin):
    replica_autoscaling = "batch"

    def __init__(self, *args, **kwargs) -> None:
        RerankModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.rerank, **kwargs)  # type: ignore
        self._vl_reranker = None

    def load(self):
        # TODO: Split FlagReranker and sentence_transformers into different model_engines like FlagRerankModel
        logger.info("Loading rerank model: %s", self._model_path)
        if self.model_family.model_name in INSTINCT_MODELS:
            self._load_instinct()
            return
        enable_flash_attn = self._kwargs.pop(
            "enable_flash_attn", is_flash_attn_available()
        )

        is_yuanbao_v15 = is_yuanbao_v15_reranker(self.model_family.model_name)

        self._kwargs.pop("batch_size", None)
        self._kwargs.pop("batch_interval", None)

        if (
            enable_flash_attn
            and self.model_family.model_name not in NEMOTRON_BF16_RERANK_MODELS
            and not is_yuanbao_v15
        ):
            logger.warning(
                "flash_attn can only support fp16 and bf16, will force set `use_fp16` to True"
            )
            self._use_fp16 = True

        if self.model_family.model_name in NEMOTRON_BF16_RERANK_MODELS:
            from ...utils import neutralize_broken_torchcodec

            neutralize_broken_torchcodec()
            validate_nemotron_dependencies(
                "sentence_transformers", self.model_family.model_name
            )
            with dependency_import_guard("sentence_transformers"):
                from sentence_transformers import CrossEncoder
            model_kwargs = self._kwargs.pop("model_kwargs", {})
            model_kwargs.setdefault(
                "dtype", "float16" if self._use_fp16 else "bfloat16"
            )
            if enable_flash_attn:
                model_kwargs.setdefault("attn_implementation", "flash_attention_2")
            self._model = CrossEncoder(
                self._model_path,
                device=self._device,
                trust_remote_code=allow_trust_remote_code(self.model_family),
                model_kwargs=model_kwargs,
                activation_fn=torch.nn.Identity(),
                max_length=self.model_family.max_tokens,
                **self._kwargs,
            )
            self._tokenizer = self._model.tokenizer
            return

        if self.model_family.model_name.startswith("Qwen3-VL-Reranker"):
            module_path = os.path.join(
                self._model_path, "scripts", "qwen3_vl_reranker.py"
            )
            if not os.path.exists(module_path):
                raise FileNotFoundError(
                    f"Missing qwen3_vl_reranker.py under {self._model_path}. "
                    "Please verify the model repository files."
                )
            spec = importlib.util.spec_from_file_location(
                "qwen3_vl_reranker", module_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Failed to load reranker module from {module_path}")
            if not allow_trust_remote_code(self.model_family):
                raise ValueError(
                    "Loading this model executes code shipped in the model "
                    "repository; set XINFERENCE_TRUST_REMOTE_CODE=1 to allow it."
                )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._vl_reranker = module.Qwen3VLReranker(
                model_name_or_path=self._model_path, **self._kwargs
            )
            return

        if self.model_family.model_name.lower() == "jina-reranker-m0":
            with dependency_import_guard(
                "transformers",
                install_hint="Install with `pip install 'transformers>=4.47.3'`.",
            ):
                from transformers import AutoModel

            if not allow_trust_remote_code(self.model_family):
                raise ValueError(
                    "Loading this model executes code shipped in the model "
                    "repository; set XINFERENCE_TRUST_REMOTE_CODE=1 to allow it."
                )

            model_kwargs: Dict[str, Any] = {
                "device_map": self._device or "auto",
                "torch_dtype": torch.float16 if self._use_fp16 else "auto",
            }
            if enable_flash_attn:
                model_kwargs["attn_implementation"] = "flash_attention_2"
            model_kwargs.update(self._kwargs)
            logger.debug("Loading jina-reranker-m0 with kwargs %s", model_kwargs)
            self._model = AutoModel.from_pretrained(
                self._model_path,
                trust_remote_code=True,
                **model_kwargs,
            ).eval()
        elif self._uses_cross_encoder():
            # sentence-transformers >= 5.4 imports torchcodec at import time and
            # only tolerates ImportError/OSError; a broken (version-mismatched)
            # torchcodec raises RuntimeError and would abort loading of a
            # text-only model. Defuse it before importing sentence_transformers
            # (see #5208). Kept outside the try/except below so a mistake here
            # surfaces instead of being reported as a missing sentence-transformers.
            from ...utils import neutralize_broken_torchcodec

            neutralize_broken_torchcodec()

            with dependency_import_guard(
                "sentence_transformers",
                install_hint="Install with `pip install sentence-transformers`.",
            ):
                import sentence_transformers
                from sentence_transformers.cross_encoder import CrossEncoder

                if sentence_transformers.__version__ < "3.1.0":
                    raise ValueError(
                        "The sentence_transformers version must be greater than 3.1.0. "
                        "Please upgrade your version via `pip install -U sentence_transformers` or refer to "
                        "https://github.com/UKPLab/sentence-transformers"
                    )
            self._model = CrossEncoder(
                self._model_path,
                device=self._device,
                trust_remote_code=allow_trust_remote_code(self.model_family),
                max_length=getattr(self.model_family, "max_tokens"),
                **self._kwargs,
            )
            if self._use_fp16:
                self._model.model.half()
            self._tokenizer = self._model.tokenizer
        elif "jina-reranker-v3" in self.model_family.model_name.lower():
            # jina-reranker-v3 and v3.5 ship custom modeling code
            # (JinaForRanking) and their model cards score with its native
            # listwise `rerank()` API. The model has no yes/no scoring head,
            # so the Qwen3-Reranker scoring below does not apply to it.
            with dependency_import_guard("transformers"):
                from transformers import AutoModel, AutoTokenizer

            if not allow_trust_remote_code(self.model_family):
                raise ValueError(
                    "Loading this model executes code shipped in the model "
                    "repository; set XINFERENCE_TRUST_REMOTE_CODE=1 to allow it."
                )
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_path, trust_remote_code=True
            )
            model_kwargs: Dict[str, Any] = {
                "device_map": "auto",
                "torch_dtype": "auto",
                # JinaForRanking replaces lm_head with nn.Identity() and the
                # checkpoint has no lm_head weight, but the config enables
                # tie_word_embeddings; Transformers 5 then fails to load it.
                "tie_word_embeddings": False,
            }
            if enable_flash_attn:
                model_kwargs["attn_implementation"] = "flash_attention_2"
            model_kwargs.update(self._kwargs)
            logger.debug(
                "Loading %s with kwargs %s", self.model_family.model_name, model_kwargs
            )
            self._model = AutoModel.from_pretrained(
                self._model_path, trust_remote_code=True, **model_kwargs
            ).eval()
        elif is_qwen3_reranker(self.model_family.model_name):
            # Qwen3-Reranker and its text reranking derivatives.
            # now we use transformers
            # TODO: support engines for rerank models
            with dependency_import_guard("transformers"):
                from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self._model_path, padding_side="left"
            )
            is_yuanbao = is_yuanbao_reranker(self.model_family.model_name)
            if is_yuanbao and tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model_kwargs = {"device_map": "auto"}
            if is_yuanbao:
                model_kwargs.update(
                    device_map=self._device or "auto",
                    torch_dtype=torch.float16 if self._use_fp16 else "auto",
                )
            if enable_flash_attn:
                model_kwargs["attn_implementation"] = "flash_attention_2"
                if not is_yuanbao_v15:
                    model_kwargs["torch_dtype"] = torch.float16
            model_kwargs.update(self._kwargs)
            logger.debug("Loading qwen3 rerank with kwargs %s", model_kwargs)
            model = self._model = AutoModelForCausalLM.from_pretrained(
                self._model_path, **model_kwargs
            ).eval()
            max_length = getattr(self.model_family, "max_tokens")

            prefix = (
                "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
                'and the Instruct provided. Note that the answer can only be "yes" or "no".'
                "<|im_end|>\n<|im_start|>user\n"
            )
            suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            if is_yuanbao_v15:
                suffix = YUANBAO_V15_SUFFIX
            prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
            suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
            input_prefix = [] if is_yuanbao else prefix_tokens
            tokenizer_kwargs = {"add_special_tokens": False} if is_yuanbao else {}

            def process_inputs(pairs):
                inputs = tokenizer(
                    [prefix + pair for pair in pairs] if is_yuanbao else pairs,
                    padding=False,
                    truncation="longest_first",
                    return_attention_mask=False,
                    max_length=max_length - len(input_prefix) - len(suffix_tokens),
                    **tokenizer_kwargs,
                )
                for i, ele in enumerate(inputs["input_ids"]):
                    inputs["input_ids"][i] = input_prefix + ele + suffix_tokens
                inputs = tokenizer.pad(
                    inputs, padding=True, return_tensors="pt", max_length=max_length
                )
                for key in inputs:
                    inputs[key] = inputs[key].to(model.device)
                if is_yuanbao:
                    mask = inputs["attention_mask"]
                    inputs["position_ids"] = (mask.long().cumsum(-1) - 1).masked_fill(
                        mask == 0, 0
                    )
                return inputs

            token_false_id = tokenizer.convert_tokens_to_ids("no")
            token_true_id = tokenizer.convert_tokens_to_ids("yes")
            rerank_forward_kwargs = _get_causal_lm_rerank_forward_kwargs(model)

            @torch.inference_mode()
            def compute_logits(inputs, **kwargs):
                batch_scores = model(**inputs, **rerank_forward_kwargs).logits[:, -1, :]
                if is_yuanbao:
                    batch_scores = batch_scores.float()
                true_vector = batch_scores[:, token_true_id]
                false_vector = batch_scores[:, token_false_id]
                batch_scores = torch.stack([false_vector, true_vector], dim=1)
                batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
                scores = batch_scores[:, 1].exp().tolist()
                return scores

            self.process_inputs = process_inputs
            self.compute_logits = compute_logits

            self._tokenizer = tokenizer
        else:
            with dependency_import_guard("FlagEmbedding"):
                if self.model_family.type == "LLM-based":
                    from FlagEmbedding import FlagLLMReranker as FlagReranker
                elif self.model_family.type == "LLM-based layerwise":
                    from FlagEmbedding import LayerWiseFlagLLMReranker as FlagReranker
                else:
                    raise RuntimeError(
                        f"Unsupported Rank model type: {self.model_family.type}"
                    )
            self._model = FlagReranker(
                self._model_path,
                use_fp16=self._use_fp16,
                # FlagEmbedding has no "auto": it picks the device if none is given.
                devices=None if self._device == "auto" else self._device,
            )
            self._tokenizer = self._model.tokenizer
        # Note: In sentence-transformers 5.x, token tracking via wrapper is complex
        # due to signature compatibility issues. We'll track tokens manually
        # in the _rerank method instead.
        self._token_tracking_data = threading.local()

        # Create a simple wrapper for return value conversion only.
        # Models scored through a native API (e.g. jina-reranker-v3.5's
        # listwise `rerank()`) expose no `predict`; skip wrapping for them.
        if hasattr(self._model, "predict"):
            try:
                original_predict = self._model.predict

                def wrapped_predict(*args, **kwargs):
                    result = original_predict(*args, **kwargs)
                    # Convert SequenceClassifierOutput to dict if needed
                    if hasattr(result, "logits") and not hasattr(result, "scores"):
                        return {"scores": result.logits}
                    return result

                self._model.predict = wrapped_predict
            except Exception as e:
                logger.warning(f"Failed to wrap predict method: {e}")

    def _load_instinct(self) -> None:
        with dependency_import_guard("transformers"):
            from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

        require_instinct_version("transformers", __version__)
        model_kwargs = dict(self._kwargs)
        model_kwargs.pop("batch_size", None)
        model_kwargs.pop("batch_interval", None)
        if model_kwargs.pop("enable_flash_attn", False):
            model_kwargs.setdefault("attn_implementation", "flash_attention_2")
        model_kwargs.setdefault("dtype", "float16" if self._use_fp16 else "bfloat16")
        tokenizer = self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, padding_side="left"
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self._instinct_yes_ids, self._instinct_no_ids = instinct_label_ids(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(self._model_path, **model_kwargs)
        if model_kwargs.get("device_map") is None:
            device = self._device
            model.to(get_available_device() if device in (None, "auto") else device)
        self._model = model.eval()
        self._instinct_forward_kwargs = _get_causal_lm_rerank_forward_kwargs(model)

    def _reset_token_tracking(self):
        """Reset token tracking counters."""
        if not hasattr(self, "_token_tracking_data"):
            self._token_tracking_data = threading.local()
        self._token_tracking_data.n_tokens = 0
        self._token_tracking_data.input_tokens = []
        self._token_tracking_data.input_ids = []

    def _get_n_tokens(self) -> int:
        """Get tracked token count."""
        if hasattr(self, "_token_tracking_data"):
            return getattr(self._token_tracking_data, "n_tokens", 0)
        return 0

    def _get_input_tokens_slice(self, start: int, end: int) -> List[int]:
        """Get slice of input tokens."""
        if hasattr(self, "_token_tracking_data"):
            tokens = getattr(self._token_tracking_data, "input_tokens", [])
            return tokens[start:end]
        return []

    def _get_input_tokens(self) -> List[int]:
        """Get all input tokens."""
        if hasattr(self, "_token_tracking_data"):
            return getattr(self._token_tracking_data, "input_tokens", [])
        return []

    def _get_input_ids(self) -> List[int]:
        """Get all input ids."""
        if hasattr(self, "_token_tracking_data"):
            return getattr(self._token_tracking_data, "input_ids", [])
        return []

    def _uses_cross_encoder(self) -> bool:
        name = self.model_family.model_name
        return (
            self.model_family.type == "normal"
            and name.lower() != "jina-reranker-m0"
            and not is_qwen3_reranker(name)
            and "jina-reranker-v3" not in name.lower()
        )

    def _validate_rerank_options(
        self, max_chunks_per_doc: Optional[int], kwargs: Dict[str, Any]
    ) -> None:
        if max_chunks_per_doc is not None:
            raise InvalidModelRequestError(
                "rerank hasn't support `max_chunks_per_doc` parameter."
            )
        if "batch_size" in kwargs and self._uses_cross_encoder():
            size = kwargs["batch_size"]
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise InvalidModelRequestError("batch_size must be a positive integer")

    def _predict_sentence_pairs(self, pairs: List[List[Any]], **kwargs) -> torch.Tensor:
        """Keep native prediction semantics while isolating long text outliers."""
        assert self._model is not None
        predict_kwargs = dict(convert_to_numpy=False, convert_to_tensor=True, **kwargs)
        if (
            self.model_family.model_ability
            or not pairs
            or not all(all(isinstance(text, str) for text in pair) for pair in pairs)
        ):
            return self._model.predict(pairs, **predict_kwargs)

        lengths = [sum(len(text) for text in pair) for pair in pairs]
        indices = sorted(range(len(pairs)), key=lambda i: lengths[i], reverse=True)
        groups: List[List[int]] = [[]]
        longest = max(1, lengths[indices[0]])
        for index in indices:
            if longest > _RERANK_MIN_SPLIT_CHARS and longest > 2 * max(
                1, lengths[index]
            ):
                groups.append([])
                longest = max(1, lengths[index])
            groups[-1].append(index)
        if len(groups) == 1:
            return self._model.predict(pairs, **predict_kwargs)

        # predict() retains its own batch_size, prompts and activation handling.
        scores = torch.cat(
            [
                self._model.predict([pairs[i] for i in group], **predict_kwargs)
                for group in groups
            ]
        )
        original_order = torch.as_tensor(np.argsort(indices), device=scores.device)
        return scores[original_order]

    def _rerank(
        self,
        documents: List[Any],
        query: List[Any],
        top_n: Optional[int] = None,
        max_chunks_per_doc: Optional[int] = None,
        return_documents: Optional[bool] = True,
        return_len: Optional[bool] = False,
        **kwargs,
    ) -> List[Any]:
        # Pop batch offsets early so they are not forwarded to model APIs
        # (predict, compute_score, rerank, etc.). Only the jina-reranker-v3
        # (and v3.5) branch uses this to preserve per-request isolation.
        batch_offsets = kwargs.pop("_batch_offsets", None)
        if self._vl_reranker is not None:
            return self._rerank_vl(
                documents, query, batch_offsets=batch_offsets, **kwargs
            )
        if self.model_family.model_name in NEMOTRON_BF16_RERANK_MODELS:
            validate_nemotron_rerank_options(max_chunks_per_doc)
            return self._rerank_nemotron(documents, query, return_len, **kwargs)
        if self.model_family.model_name in INSTINCT_MODELS:
            instruction = kwargs.get("instruction")
            validate_instinct_request(query, documents, instruction, max_chunks_per_doc)
            return self._rerank_instinct(documents, query, instruction, return_len)
        assert self._model is not None
        self._validate_rerank_options(max_chunks_per_doc, kwargs)

        logger.info("Rerank with kwargs: %s, model: %s", kwargs, self._model)
        # ``instruction`` is applied to the query text below; it is not an
        # argument of CrossEncoder.predict() or of the model forward.
        instruction = kwargs.pop("instruction", None)

        sentence_combinations = [
            [
                preprocess_sentence(
                    pre_query,
                    instruction,
                    self.model_family.model_name,
                ),
                doc,
            ]
            for doc, pre_query in zip(documents, query)
        ]
        # reset token tracking
        if not hasattr(self, "_token_tracking_data"):
            self._token_tracking_data = threading.local()
        self._token_tracking_data.n_tokens = 0
        self._token_tracking_data.input_tokens = []
        self._token_tracking_data.input_ids = []

        similarity_scores: Any
        if self.model_family.model_name.lower() == "jina-reranker-m0":
            if not sentence_combinations:
                similarity_scores = []
            else:
                score_kwargs = dict(kwargs)
                score_kwargs.setdefault("max_length", self.model_family.max_tokens)
                similarity_scores = self._model.compute_score(
                    sentence_combinations, **score_kwargs
                )

                if not isinstance(similarity_scores, Sequence):
                    similarity_scores = [similarity_scores]
                elif (
                    isinstance(similarity_scores, list)
                    and len(similarity_scores) > 0
                    and isinstance(similarity_scores[0], Sequence)
                ):
                    similarity_scores = similarity_scores[0]
        elif self._uses_cross_encoder():
            logger.debug("Passing processed sentences: %s", sentence_combinations)

            if return_len:
                # Only tokenize separately when the caller needs token counts.
                try:
                    encoded = self._tokenizer(
                        sentence_combinations,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    )
                    if "attention_mask" in encoded:
                        self._token_tracking_data.n_tokens = (
                            encoded["attention_mask"].sum().item()
                        )
                        per_sample_tokens = (
                            encoded["attention_mask"].sum(dim=1).tolist()
                        )
                        self._token_tracking_data.input_tokens = per_sample_tokens
                except Exception as e:
                    logger.warning(f"Failed to track tokens: {e}")

            similarity_scores = self._predict_sentence_pairs(
                sentence_combinations, **kwargs
            ).cpu()
            if similarity_scores.dtype == torch.bfloat16:
                similarity_scores = similarity_scores.float()
        elif "jina-reranker-v3" in self.model_family.model_name.lower():
            # Native listwise API: returns dicts sorted by score desc, each
            # carrying the original document index. Map back to input order
            # so the shared sorting logic below works unchanged.
            #
            # Jina v3/v3.5 is genuinely listwise: its native implementation
            # computes query embeddings and block weights from the full
            # candidate set, so mixing documents from different requests
            # would change scores. Call rerank() once per original request
            # (using batch offsets) to preserve request isolation.
            if not documents:
                similarity_scores = []
            else:
                similarity_scores = [0.0] * len(documents)
                # rerank() runs one forward per block of documents. Record
                # each request's non-padding tokens on its first document, so
                # the per-request slice sums below give its own count.
                per_doc_tokens = [0] * len(documents)
                for offset, n in batch_offsets or [(0, len(documents))]:
                    req_docs = documents[offset : offset + n]
                    if not req_docs:
                        continue
                    with _count_forward_tokens(self._model) as counts:
                        results = self._model.rerank(query[offset], req_docs)
                    per_doc_tokens[offset] = sum(counts)
                    for r in results:
                        similarity_scores[offset + int(r["index"])] = float(
                            r["relevance_score"]
                        )
                if return_len:
                    self._token_tracking_data.input_tokens = per_doc_tokens
                    self._token_tracking_data.n_tokens = sum(per_doc_tokens)
        elif is_qwen3_reranker(self.model_family.model_name):
            is_yuanbao_v15 = is_yuanbao_v15_reranker(self.model_family.model_name)

            def format_instruction(instruction, query, doc):
                if is_yuanbao_v15:
                    return YUANBAO_V15_QUERY_TEMPLATE.format(
                        instruction=instruction or DEFAULT_RERANK_INSTRUCTION,
                        query=query,
                    ) + YUANBAO_V15_DOCUMENT_TEMPLATE.format(doc=doc)
                if instruction is None:
                    if "r3-rerank" in self.model_family.model_name.lower():
                        instruction = (
                            "Given a user request, retrieve the agent skill "
                            "that solves it."
                        )
                    else:
                        instruction = DEFAULT_RERANK_INSTRUCTION
                separator = (
                    "\n\n"
                    if is_yuanbao_reranker(self.model_family.model_name)
                    else "\n"
                )
                output = "<Instruct>: {instruction}{separator}<Query>: {query}{separator}<Document>: {doc}".format(
                    instruction=instruction, query=query, doc=doc, separator=separator
                )
                return output

            # reduce memory usage.
            micro_bs = 4
            similarity_scores = []
            for i in range(0, len(documents), micro_bs):
                sub_docs = documents[i : i + micro_bs]
                sub_queries = query[i : i + micro_bs]
                pairs = [
                    format_instruction(instruction, pre_query, doc)
                    for doc, pre_query in zip(sub_docs, sub_queries)
                ]
                # Tokenize the input texts
                inputs = self.process_inputs(pairs)
                if return_len:
                    per_sample_tokens = inputs["attention_mask"].sum(dim=1).tolist()
                    self._token_tracking_data.input_tokens.extend(per_sample_tokens)
                    self._token_tracking_data.n_tokens += sum(per_sample_tokens)
                similarity_scores.extend(self.compute_logits(inputs))
        else:
            # Related issue: https://github.com/xorbitsai/inference/issues/1775
            similarity_scores = self._model.compute_score(
                sentence_combinations, **kwargs
            )

            if not isinstance(similarity_scores, Sequence):
                similarity_scores = [similarity_scores]
            elif (
                isinstance(similarity_scores, list)
                and len(similarity_scores) > 0
                and isinstance(similarity_scores[0], Sequence)
            ):
                similarity_scores = similarity_scores[0]

        return similarity_scores

    def _normalize_vl_text(self, val: Any) -> Dict[str, Any]:
        if isinstance(val, dict):
            return val
        if isinstance(val, str):
            return {"text": val}
        raise ValueError("Unsupported input type for Qwen3-VL reranker.")

    def _rerank_vl(
        self,
        documents: List[Any],
        query: List[Any],
        batch_offsets: Optional[List[Tuple[int, int]]] = None,
        **kwargs,
    ) -> List[Any]:
        if self._vl_reranker is None:
            raise RuntimeError("Qwen3-VL reranker is not initialized.")

        if len(query) == 0 or len(documents) == 0:
            return []

        def process_request(
            request_query: Any, request_documents: List[Any]
        ) -> List[Any]:
            payload: Dict[str, Any] = {
                "query": self._normalize_vl_text(request_query),
                "documents": [
                    self._normalize_vl_text(document) for document in request_documents
                ],
            }
            for key in ("instruction", "fps", "max_frames"):
                if key in kwargs:
                    payload[key] = kwargs[key]
            return [float(score) for score in self._vl_reranker.process(payload)]

        if batch_offsets is None:
            return process_request(query[0], documents)

        scores = []
        for offset, size in batch_offsets:
            if size == 0:
                continue
            scores.extend(
                process_request(query[offset], documents[offset : offset + size])
            )
        return scores

    @extensible
    def rerank(
        self,
        documents: List[Any],
        query: Any,
        top_n: Optional[int] = None,
        max_chunks_per_doc: Optional[int] = None,
        return_documents: Optional[bool] = True,
        return_len: Optional[bool] = False,
        **kwargs,
    ) -> Rerank:
        documents, query = self._unwrap_text_inputs(documents, query)
        documents_size = len(documents)
        query_list = [query] * documents_size

        _start = time.monotonic()
        similarity_scores = self._rerank(
            documents,
            query_list,
            top_n,
            max_chunks_per_doc,
            return_documents,
            return_len,
            **kwargs,
        )
        _elapsed = time.monotonic() - _start
        _n_tokens = getattr(getattr(self, "_token_tracking_data", None), "n_tokens", 0)
        if _n_tokens > 0:
            logger.info(
                "Rerank completed, docs=%d, elapsed=%.3fs, tokens=%d",
                documents_size,
                _elapsed,
                _n_tokens,
            )
        else:
            logger.info(
                "Rerank completed, docs=%d, elapsed=%.3fs",
                documents_size,
                _elapsed,
            )
        sim_scores_argsort = _sort_score_indices(similarity_scores, documents_size)
        if top_n is not None:
            sim_scores_argsort = sim_scores_argsort[:top_n]
        if return_documents:
            docs = [
                DocumentObj(
                    index=int(arg),
                    relevance_score=float(similarity_scores[arg]),
                    document=Document(text=documents[arg]),
                )
                for arg in sim_scores_argsort
            ]
        else:
            docs = [
                DocumentObj(
                    index=int(arg),
                    relevance_score=float(similarity_scores[arg]),
                    document=None,
                )
                for arg in sim_scores_argsort
            ]
        if return_len:
            input_len = self._get_n_tokens()
            # Rerank Model output is just score or documents
            # while return_documents = True
            output_len = input_len

        # api_version, billed_units, warnings
        # is for Cohere API compatibility, set to None
        metadata = Meta(
            api_version=None,
            billed_units=None,
            tokens=(
                RerankTokens(input_tokens=input_len, output_tokens=output_len)
                if return_len
                else None
            ),
            warnings=None,
        )

        self._clean_cache_if_needed()

        return Rerank(id=str(uuid.uuid1()), results=docs, meta=metadata)

    @rerank.batch  # type: ignore
    def rerank(self, args_list, kwargs_list):
        is_nemotron = self.model_family.model_name in NEMOTRON_BF16_RERANK_MODELS
        is_instinct = self.model_family.model_name in INSTINCT_MODELS
        results_with_index = []
        grouped = defaultdict(
            lambda: {
                "documents": [],
                "query": [],
                "offsets": [],
                "kwargs": None,
                "indices": [],
            }
        )

        # 1. Group by kwargs hash
        for i, (args, kwargs) in enumerate(zip(args_list, kwargs_list)):
            try:
                documents, query, extra_kwargs = self._extract_rerank_kwargs(
                    args, kwargs
                )
            except (KeyError, TypeError) as error:
                results_with_index.append((i, BatchRequestError(error)))
                continue
            documents, query = self._unwrap_text_inputs(documents, query)
            if is_nemotron:
                try:
                    validate_nemotron_rerank_options(
                        extra_kwargs.get("max_chunks_per_doc")
                    )
                    documents = self._prepare_nemotron_batch_documents(
                        documents, query, extra_kwargs.get("instruction")
                    )
                except Exception as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue
            elif is_instinct:
                try:
                    validate_instinct_request(
                        [query],
                        documents,
                        extra_kwargs.get("instruction"),
                        extra_kwargs.get("max_chunks_per_doc"),
                    )
                except ValueError as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue
            elif self._vl_reranker is None:
                # Check before grouping: 1, 1.0 and True share a hash key.
                try:
                    self._validate_rerank_options(
                        extra_kwargs.get("max_chunks_per_doc"), extra_kwargs
                    )
                except InvalidModelRequestError as error:
                    results_with_index.append((i, BatchRequestError(error)))
                    continue

            # Options that compare equal can differ in type (1, True, 1.0 or 0, False).
            key = tuple(
                (name, type(value), make_hashable(value))
                for name, value in sorted(extra_kwargs.items())
            )
            group = grouped[key]
            group["kwargs"] = extra_kwargs

            current_offset = len(group["documents"])
            documents_size = len(documents)
            group["offsets"].append((current_offset, documents_size))
            group["documents"].extend(documents)
            group["query"].extend([query] * documents_size)
            group["indices"].append(i)  # remember original position

        # 2. Process each group separately
        for key, group in grouped.items():
            documents = group["documents"]
            query = group["query"]
            kwargs = group["kwargs"]
            offsets = group["offsets"]
            indices = group["indices"]
            try:
                score_list = self._rerank(
                    documents, query, _batch_offsets=offsets, **kwargs
                )
            except Exception as error:
                # Requests with other options are scored in their own group;
                # do not fail them with this group's error.
                results_with_index.extend(
                    (idx, BatchRequestError(error)) for idx in indices
                )
                continue
            top_n = kwargs.pop("top_n", None)
            return_documents = kwargs.pop("return_documents", None)
            return_len = kwargs.pop("return_len", None)

            # 3. Split and attach original index
            for (offset, n), idx in zip(offsets, indices):
                tmp_documents = group["documents"][offset : offset + n]
                if is_nemotron:
                    tmp_documents = [doc.original for doc in tmp_documents]
                tmp_queries = group["query"][offset : offset + n]
                data = score_list[offset : offset + n]
                sim_scores_argsort = _sort_score_indices(data, n)
                if top_n is not None:
                    sim_scores_argsort = sim_scores_argsort[:top_n]
                if return_documents:
                    docs = [
                        DocumentObj(
                            index=int(arg),
                            relevance_score=float(data[arg]),
                            document=Document(text=tmp_documents[arg]),
                        )
                        for arg in sim_scores_argsort
                    ]
                else:
                    docs = [
                        DocumentObj(
                            index=int(arg),
                            relevance_score=float(data[arg]),
                            document=None,
                        )
                        for arg in sim_scores_argsort
                    ]
                if return_len:
                    if (
                        self.model_family.type == "normal"
                        or is_qwen3_reranker(self.model_family.model_name)
                        or "jina-reranker-v3" in self.model_family.model_name.lower()
                    ):
                        input_len = sum(
                            self._get_input_tokens_slice(offset, offset + n)
                        )
                    else:
                        # flagEmbedding reranker, forward twice
                        # input_ids was sorted, so we should traverse all prompt to match them
                        input_len = 0
                        input_ids = self._get_input_ids()
                        input_tokens = self._get_input_tokens()
                        if input_ids and input_tokens:
                            for doc, q in zip(tmp_documents, tmp_queries):
                                for index, input_id in enumerate(input_ids):
                                    prompt = self._tokenizer.decode(input_id)
                                    if self.flag_engine_match_query_doc(prompt, q, doc):
                                        input_len += input_tokens[index] * 2
                                        break
                    # Rerank Model output is just score or documents
                    # while return_documents = True
                    output_len = input_len

                # api_version, billed_units, warnings
                # is for Cohere API compatibility, set to None
                metadata = Meta(
                    api_version=None,
                    billed_units=None,
                    tokens=(
                        RerankTokens(input_tokens=input_len, output_tokens=output_len)
                        if return_len
                        else None
                    ),
                    warnings=None,
                )

                result = Rerank(id=str(uuid.uuid1()), results=docs, meta=metadata)
                results_with_index.append((idx, result))

            self._clean_cache_if_needed()

        # 4. Sort by original call order
        results_with_index.sort(key=lambda x: x[0])
        results = [r for _, r in results_with_index]
        return results

    def _extract_rerank_kwargs(self, args, kwargs):
        """
        Extract the 'documents' and 'query' argument and remaining kwargs from (*args, **kwargs)
        for a given function.

        This uses inspect.signature(func).bind_partial() to automatically match
        both positional and keyword arguments, while handling bound methods
        (functions with 'self' as the first parameter).

        Args:
            func: The target function whose parameters define how to bind args/kwargs.
            args: The positional arguments passed to the function.
            kwargs: The keyword arguments passed to the function.

        Returns:
            A tuple (documents, query, extra_kwargs), where:
              - documents: The extracted 'documents' argument (never None).
              - query: The extracted 'query' argument (never None).
              - extra_kwargs: Remaining keyword arguments excluding 'documents' and 'query'.

        Raises:
            KeyError: If 'documents' or 'query' argument is not found.
            TypeError: If args/kwargs do not match the function signature.
        """
        sig = inspect.signature(self._rerank)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()

        if "documents" not in bound.arguments or "query" not in bound.arguments:
            raise KeyError("'documents' or 'query' argument not found in args/kwargs")

        documents = bound.arguments["documents"]
        query = bound.arguments["query"]

        extra_args = {
            k: v
            for k, v in bound.arguments.items()
            if k not in ("documents", "query", "kwargs")
        }
        extra_kwargs = {**extra_args, **bound.arguments.get("kwargs", {})}
        return documents, query, extra_kwargs

    @torch.inference_mode()
    def _rerank_instinct(
        self,
        documents: List[str],
        queries: List[str],
        instruction: Optional[str],
        return_len: Optional[bool],
    ) -> List[float]:
        self._reset_token_tracking()
        prompts = instinct_prompts(self._tokenizer, queries, documents, instruction)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        scores = [0.0] * len(prompts)
        counts = [0] * len(prompts)
        for start in range(0, len(order), INSTINCT_BATCH_SIZE):
            chunk = order[start : start + INSTINCT_BATCH_SIZE]
            inputs = self._tokenizer(
                [prompts[i] for i in chunk],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
            if return_len:
                for i, count in zip(
                    chunk, inputs["attention_mask"].sum(dim=1).tolist()
                ):
                    counts[i] = count
            inputs = inputs.to(self._model.device)
            logits = self._model(**inputs, **self._instinct_forward_kwargs).logits
            # The full-vocabulary softmax normalizer cancels in the ratio.
            last_logits = logits[:, -1, :].float()
            yes = last_logits[:, self._instinct_yes_ids].logsumexp(-1)
            no = last_logits[:, self._instinct_no_ids].logsumexp(-1)
            # MPS cannot represent float64. Convert the score deltas on CPU.
            probabilities = torch.sigmoid((yes - no).cpu().double()).tolist()
            for i, score in zip(chunk, probabilities):
                scores[i] = score
        if return_len:
            self._token_tracking_data.input_tokens = counts
            self._token_tracking_data.n_tokens = sum(counts)
        return scores

    def _prepare_nemotron_batch_documents(
        self, documents: List[Any], query: Any, instruction: Optional[str]
    ) -> List[Any]:
        return prepare_nemotron_request(documents, query)

    def _rerank_nemotron(
        self,
        documents: List[Any],
        queries: List[Any],
        return_len: Optional[bool],
        **kwargs,
    ) -> List[float]:
        if len(documents) != len(queries):
            raise ValueError(
                "Nemotron reranker query and documents must have equal length"
            )
        self._reset_token_tracking()
        instruction = kwargs.pop("instruction", None)
        pairs = []
        messages_for_counts = []
        for query, document in zip(queries, documents):
            messages = nemotron_messages(query, document)
            text_query = "\n\n".join(b["text"] for b in messages[0]["content"])
            if instruction:
                text_query = preprocess_sentence(
                    text_query, instruction, self.model_family.model_name
                )
            doc = {}
            texts = [b["text"] for b in messages[1]["content"] if b["type"] == "text"]
            if texts:
                doc["text"] = "\n\n".join(texts)
            for block in messages[1]["content"]:
                if block["type"] == "image":
                    doc["image"] = block["image"]
            pairs.append([text_query, doc])
            if return_len:
                messages[0]["content"] = [{"type": "text", "text": text_query}]
                messages[1]["content"] = [
                    {"type": kind, kind: value} for kind, value in doc.items()
                ]
                messages_for_counts.append(messages)
        if not pairs:
            return []
        if return_len:
            # Use the same multimodal processor/template, including image tokens.
            from transformers import AutoProcessor

            processor = getattr(self, "_nemotron_processor", None)
            if processor is None:
                processor = self._nemotron_processor = AutoProcessor.from_pretrained(
                    self._model_path
                )
            counts = []
            for messages in messages_for_counts:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.model_family.max_tokens,
                )
                counts.append(int(inputs["attention_mask"].sum()))
            self._token_tracking_data.input_tokens = counts
            self._token_tracking_data.n_tokens = sum(counts)
        kwargs.setdefault("batch_size", 1)
        scores = self._predict_sentence_pairs(pairs, **kwargs)
        return scores.reshape(-1).float().cpu().tolist()

    def _get_batch_size(self, *args, **kwargs) -> int:
        try:
            reranks = self._extract_rerank_kwargs(args, kwargs)[0]
        except (KeyError, TypeError):
            # Let the batch handler isolate binding errors to this caller.
            return 1
        if isinstance(reranks, list):
            return len(reranks)
        else:
            return 1

    @staticmethod
    def flag_engine_match_query_doc(prompt: str, query: str, doc: str) -> bool:
        """
        prompt: str, query: str, doc: str
        """
        try:
            a_start = prompt.index("A: ") + len("A: ")
        except ValueError:
            return False

        # from A: after exact match query
        a_slice = prompt[a_start : a_start + len(query)]
        if a_slice != query:
            return False

        doc_prompt = prompt[a_start + len(query) :]
        try:
            b_start = doc_prompt.index("B: ") + len("B: ")
        except ValueError:
            return False

        # from B: after exact match doc
        b_slice = doc_prompt[b_start : b_start + len(doc)]
        if b_slice != doc:
            return False
        sep = "\n"
        default_prompt = "Given a query A and a passage B, determine whether the passage contains an answer to the query by providing a prediction of either 'Yes' or 'No'."

        remain_prompt = doc_prompt[b_start + len(doc) :]
        if remain_prompt != f" {sep} {default_prompt}":
            return False

        return True

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        return True

    @classmethod
    def match_json(
        cls,
        model_family: RerankModelFamilyV2,
        model_spec: RerankSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        from ....constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        if model_family.model_name in INSTINCT_MODELS:
            if model_spec.model_format != "pytorch":
                return False, "ZooWork Instinct reranker supports pytorch format only"
            return check_instinct_dependency("transformers")

        if model_family.model_name in NEMOTRON_NVFP4_RERANK_MODELS:
            return False, "Nemotron NVFP4 rerank models require vLLM"
        if model_family.model_name in NEMOTRON_BF16_RERANK_MODELS:
            if model_spec.model_format != "pytorch":
                return False, "Nemotron reranker supports pytorch format only"
            return check_nemotron_dependencies(
                "sentence_transformers", model_family.model_name
            )

        if model_family.model_name.lower() == "jina-reranker-m0":
            if not XINFERENCE_ENABLE_VIRTUAL_ENV:
                dep_check = check_dependency_available("transformers", "transformers")
                if dep_check != True:
                    return dep_check
                dep_check = check_dependency_available("PIL", "Pillow")
                if dep_check != True:
                    return dep_check
            if model_spec.model_format not in ["pytorch"]:
                return False, "jina-reranker-m0 supports pytorch format only"
            return True

        if model_family.model_name.startswith("Qwen3-VL-Reranker"):
            if not XINFERENCE_ENABLE_VIRTUAL_ENV:
                dep_check = check_dependency_available("transformers", "transformers")
                if dep_check != True:
                    return dep_check
                dep_check = check_dependency_available("qwen_vl_utils", "qwen_vl_utils")
                if dep_check != True:
                    return dep_check
                dep_check = check_dependency_available("PIL", "Pillow")
                if dep_check != True:
                    return dep_check
                dep_check = check_dependency_available("scipy", "scipy")
                if dep_check != True:
                    return dep_check
            if model_spec.model_format not in ["pytorch"]:
                return False, "Qwen3-VL reranker supports pytorch format only"
            return True

        if is_yuanbao_reranker(model_family.model_name):
            if not XINFERENCE_ENABLE_VIRTUAL_ENV:
                dep_check = check_dependency_available("transformers", "transformers")
                if dep_check != True:
                    return dep_check
            if model_spec.model_format != "pytorch":
                return False, "Yuanbao-Reranker supports pytorch format only"
            return True

        # virtualenv mode: dependencies provided by child venv, skip import check
        if not XINFERENCE_ENABLE_VIRTUAL_ENV:
            dep_check = check_dependency_available(
                "sentence_transformers", "sentence-transformers"
            )
            if dep_check != True:
                return dep_check
        if model_spec.model_format not in ["pytorch"]:
            return False, "SentenceTransformer rerank engine requires pytorch format"
        return True
