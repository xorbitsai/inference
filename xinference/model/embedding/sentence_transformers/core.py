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

import logging
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    List,
    Optional,
    Tuple,
    Union,
    no_type_check,
)

import numpy as np

from ....core.exceptions import InvalidModelRequestError
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ....utils import dependency_import_guard
from ...batch import BatchMixin
from ..core import EmbeddingModel, EmbeddingModelFamilyV2, EmbeddingSpecV1
from ..multimodal import EmbeddingInput
from .adapters import get_adapter_class, match_adapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from .adapters.base import SentenceTransformerAdapter


logger = logging.getLogger(__name__)
SENTENCE_TRANSFORMER_MODEL_LIST: List[str] = []
# Keep short queries together to avoid extra model-forward overhead.
_SENTENCE_BATCH_MIN_SPLIT_CHARS = 256


def _get_sentence_batch_ranges(
    sentences: List[Any], batch_size: int, *, split_by_length: bool
) -> List[Tuple[int, int]]:
    """Split length-sorted text without padding short inputs to long outliers.

    Character length is the same inexpensive estimate used for encode sorting.
    Short inputs stay together even when their relative lengths differ widely.
    Structured inputs and non-sentence outputs retain fixed-size batches.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
    if not split_by_length or not all(isinstance(s, str) for s in sentences):
        return [
            (start, min(start + batch_size, len(sentences)))
            for start in range(0, len(sentences), batch_size)
        ]

    batches = []
    start = 0
    while start < len(sentences):
        longest = max(1, len(sentences[start]))
        end = start + 1
        while end < min(start + batch_size, len(sentences)):
            if longest > _SENTENCE_BATCH_MIN_SPLIT_CHARS and longest > 2 * max(
                1, len(sentences[end])
            ):
                break
            end += 1
        batches.append((start, end))
        start = end
    return batches


def _resolve_sentence_transformer_device(model: Any, device: Any) -> Any:
    """Use an explicit encode device or the model's public device property."""

    if device is not None:
        return device
    return model.device


class SentenceTransformerEmbeddingModel(EmbeddingModel, BatchMixin):
    replica_autoscaling = "batch"
    _decodes_token_arrays = True
    _model: Optional["SentenceTransformer"]

    def __init__(self, *args, **kwargs) -> None:
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        self._native_embedding_dimensions = self.model_family.dimensions
        self._adapter.validate_launch_options()

    @cached_property
    def _adapter(self) -> "SentenceTransformerAdapter":
        return get_adapter_class(self.model_family.model_name)(self)

    def _wrap_method(self) -> Callable[..., Awaitable[Embedding]]:
        enqueue = super()._wrap_method()

        async def create_embedding(
            model: "SentenceTransformerEmbeddingModel", *args: Any, **kwargs: Any
        ) -> Embedding:
            model._adapter.validate_request_dimensions(kwargs.get("dimensions"))
            return await enqueue(model, *args, **kwargs)

        return create_embedding

    def load(self) -> None:
        self._adapter.check_runtime()
        # sentence-transformers >= 5.4 imports torchcodec at import time and only
        # tolerates ImportError/OSError; a broken (version-mismatched) torchcodec
        # raises RuntimeError and would abort loading of a text-only model. Defuse
        # it before importing sentence_transformers (see #5208). Kept outside the
        # try/except below so a mistake here surfaces instead of being reported as
        # a missing sentence-transformers.
        from ...utils import neutralize_broken_torchcodec

        neutralize_broken_torchcodec()

        with dependency_import_guard(
            "sentence_transformers",
            install_hint="Install with `pip install sentence-transformers`.",
        ):
            import sentence_transformers
            from sentence_transformers import SentenceTransformer

            self._adapter.check_loaded_library(sentence_transformers.__version__)

            if sentence_transformers.__version__ < "3.1.0":
                raise ValueError(
                    "The sentence_transformers version must be greater than 3.1.0. "
                    "Please upgrade your version via `pip install -U sentence_transformers` or refer to "
                    "https://github.com/UKPLab/sentence-transformers"
                )

        self._adapter.load(SentenceTransformer)
        model = self._model
        if model is not None and hasattr(model, "tokenizer"):
            self._tokenizer = model.tokenizer

    def stop(self) -> None:
        self._adapter.stop()

    def _prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        return self._adapter.prepare_batch_inputs(sentences, **kwargs)

    def _truncate_value(self, value: Any, n_tokens: int) -> Any:
        return self._adapter.truncate_value(value, n_tokens, super()._truncate_value)

    def _create_embedding(self, sentences: EmbeddingInput, **kwargs: Any) -> Embedding:
        sentences = self._fix_langchain_openai_inputs(sentences)
        model_uid = kwargs.pop("model_uid", None)
        self._adapter.prepare_encode_kwargs(kwargs)
        all_embeddings, all_token_nums, token_counts = self._adapter.encode(
            sentences, kwargs
        )
        embedding_list = []
        for index, data in enumerate(all_embeddings):
            embedding_list.append(
                EmbeddingData(index=index, object="embedding", embedding=data.tolist())
            )
        usage = EmbeddingUsage(
            prompt_tokens=all_token_nums, total_tokens=all_token_nums
        )
        result = Embedding(
            object="list",
            model=model_uid,
            model_replica=self._model_uid,
            data=embedding_list,
            usage=usage,
        )

        # clean cache if possible
        self._clean_cache_if_needed(all_token_nums)

        if token_counts is None:
            return result
        return self._with_token_counts(result, token_counts)

    @no_type_check
    def _encode_text(
        self,
        model: "SentenceTransformer",
        sentences: Union[str, List[str]],
        prompt_name: Optional[str] = None,
        prompt: Optional[str] = None,
        batch_size: int = 32,
        show_progress_bar: bool = None,
        output_value: str = "sentence_embedding",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        device: str = None,
        normalize_embeddings: bool = False,
        dimensions: Optional[int] = None,
        **kwargs,
    ):
        """
        Computes sentence embeddings

        :param sentences: the sentences to embed
        :param batch_size: the batch size used for the computation
        :param show_progress_bar: Output a progress bar when encode sentences
        :param output_value:  Default sentence_embedding, to get sentence embeddings. Can be set to token_embeddings to get wordpiece token embeddings. Set to None, to get all output values
        :param convert_to_numpy: If true, the output is a list of numpy vectors. Else, it is a list of pytorch tensors.
        :param convert_to_tensor: If true, you get one large tensor as return. Overwrites any setting from convert_to_numpy
        :param device: Which torch.device to use for the computation
        :param normalize_embeddings: If set to true, returned vectors will have length 1. In that case, the faster dot-product (util.dot_score) instead of cosine similarity can be used.
        :param dimensions: Truncate each embedding to this many dimensions (OpenAI ``dimensions``), before normalization.

        :return:
           By default, a list of tensors is returned. If convert_to_tensor, a stacked tensor is returned. If convert_to_numpy, a numpy matrix is returned.
        """
        import torch
        from sentence_transformers.util import batch_to_device
        from tqdm.autonotebook import tqdm

        model.eval()
        if show_progress_bar is None:
            show_progress_bar = (
                logger.getEffectiveLevel() == logging.INFO
                or logger.getEffectiveLevel() == logging.DEBUG
            )

        if convert_to_tensor:
            convert_to_numpy = False

        truncate_dim = model.truncate_dim if dimensions is None else dimensions

        if output_value != "sentence_embedding":
            convert_to_tensor = False
            convert_to_numpy = False

        input_was_string = False
        if isinstance(sentences, str) or not hasattr(
            sentences, "__len__"
        ):  # Cast an individual sentence to a list with length 1
            sentences = [sentences]
            input_was_string = True

        if prompt is None:
            if prompt_name is not None:
                try:
                    prompt = model.prompts[prompt_name]
                except KeyError:
                    raise InvalidModelRequestError(
                        f"Prompt name '{prompt_name}' not found in the configured prompts dictionary with keys {list(model.prompts.keys())!r}."
                    )
            elif model.default_prompt_name is not None:
                prompt = model.prompts.get(model.default_prompt_name, None)
        else:
            if prompt_name is not None:
                logger.warning(
                    "Encode with either a `prompt`, a `prompt_name`, or neither, but not both. "
                    "Ignoring the `prompt_name` in favor of `prompt`."
                )

        extra_features = {}
        if prompt is not None:
            sentences = [prompt + sentence for sentence in sentences]

            # Some models (e.g. INSTRUCTOR, GRIT) require removing the prompt before pooling
            # Tracking the prompt length allow us to remove the prompt during pooling
            tokenized_prompt = model.tokenize([prompt])
            if "input_ids" in tokenized_prompt:
                extra_features["prompt_length"] = (
                    tokenized_prompt["input_ids"].shape[-1] - 1
                )

        device = _resolve_sentence_transformer_device(model, device)

        self._adapter.prepare_device(model, device)

        all_embeddings = []
        all_token_nums = 0
        token_counts = []
        length_sorted_idx = np.argsort([-self._text_length(sen) for sen in sentences])
        sentences_sorted = [sentences[idx] for idx in length_sorted_idx]

        batch_ranges = _get_sentence_batch_ranges(
            sentences_sorted,
            batch_size,
            split_by_length=(
                output_value == "sentence_embedding"
                and not self.model_family.model_ability
            ),
        )
        for start_index, end_index in tqdm(
            batch_ranges,
            desc="Batches",
            disable=not show_progress_bar,
        ):
            sentences_batch = sentences_sorted[start_index:end_index]
            features = model.tokenize(sentences_batch)
            features = batch_to_device(features, device)
            features.update(extra_features)
            # Counts are still in batch order and will be reordered with the vectors.
            batch_tokens, batch_counts = self._adapter.count_tokens(
                features, len(sentences_batch)
            )
            all_token_nums += batch_tokens
            token_counts.extend(batch_counts)

            with torch.no_grad():
                out_features = model.forward(features, **kwargs)

                from sentence_transformers.util import truncate_embeddings

                out_features["sentence_embedding"] = truncate_embeddings(
                    out_features["sentence_embedding"], truncate_dim
                )

                if output_value == "token_embeddings":
                    embeddings = []
                    for token_emb, attention in zip(
                        out_features[output_value], out_features["attention_mask"]
                    ):
                        last_mask_id = len(attention) - 1
                        while last_mask_id > 0 and attention[last_mask_id].item() == 0:
                            last_mask_id -= 1

                        embeddings.append(token_emb[0 : last_mask_id + 1])
                elif output_value is None:  # Return all outputs
                    embeddings = []
                    for sent_idx in range(len(out_features["sentence_embedding"])):
                        row = {
                            name: out_features[name][sent_idx] for name in out_features
                        }
                        embeddings.append(row)
                else:  # Sentence embeddings
                    embeddings = out_features[output_value]
                    embeddings = embeddings.detach()
                    if normalize_embeddings:
                        embeddings = torch.nn.functional.normalize(
                            embeddings, p=2, dim=1
                        )

                    # fixes for #522 and #487 to avoid oom problems on gpu with large datasets
                    if convert_to_numpy:
                        embeddings = embeddings.cpu()

                all_embeddings.extend(embeddings)

        all_embeddings = [all_embeddings[idx] for idx in np.argsort(length_sorted_idx)]
        token_counts = [token_counts[idx] for idx in np.argsort(length_sorted_idx)]

        if convert_to_tensor:
            if len(all_embeddings):
                all_embeddings = torch.stack(all_embeddings)
            else:
                all_embeddings = torch.Tensor()
        elif convert_to_numpy:
            all_embeddings = np.asarray([emb.numpy() for emb in all_embeddings])

        if input_was_string:
            all_embeddings = all_embeddings[0]

        return all_embeddings, all_token_nums, token_counts

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        return match_adapter(model_family.model_name, model_spec)
