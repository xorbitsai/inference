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

import asyncio
import logging
import uuid
from contextlib import nullcontext
from functools import cached_property
from typing import Any, List, Optional, Tuple, Union

from ....core.replica_load import EngineLoad
from ....device_utils import is_vacc_available
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ....utils import dependency_import_guard
from ...batch import BatchMixin
from ...llm.context_length import ContextLengthExceeded, classify_vllm_context_error
from ...utils import check_dependency_available
from ...vllm_load import VLLMPoolingLoad
from ..core import EmbeddingModel, EmbeddingModelFamilyV2, EmbeddingSpecV1
from ..multimodal import EmbeddingInput
from .adapters import get_adapter_class, match_adapter
from .adapters.base import VLLMEmbeddingAdapter, unpack_outputs

logger = logging.getLogger(__name__)


class VLLMEmbeddingModel(EmbeddingModel, BatchMixin):
    replica_autoscaling = "native"
    _decodes_token_arrays = True
    _pooling_load: Optional[VLLMPoolingLoad] = None

    # The backend can be either a synchronous LLM or an asynchronous engine.
    _model: Any
    _tokenizer: Any

    def __init__(self, *args, **kwargs):
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        self._context_length = None
        self._native_pooling = False

    @cached_property
    def _adapter(self) -> VLLMEmbeddingAdapter:
        return get_adapter_class(self.model_family.model_name)(self)

    def load(self) -> None:
        self._adapter.load()

    def _load_pooling(self) -> None:
        with dependency_import_guard("vllm"):
            if is_vacc_available():
                import vllm_vacc  # noqa: F401
            from packaging.version import Version
            from vllm import LLM
            from vllm import __version__ as vllm_version

        engine_version = Version(vllm_version)
        # vLLM 0.12 removed V0. VACC can provide a different engine.
        vllm_v1 = engine_version >= Version("0.12.0") and not is_vacc_available()
        load = self._pooling_load
        if not vllm_v1 and load is not None:
            raise ValueError(
                "vLLM embedding autoscaling requires vLLM V1 (vLLM >= 0.12, excluding VACC)"
            )
        self._kwargs.pop("batch_size", None)
        self._kwargs.pop("batch_interval", None)
        self._adapter.configure_load()

        native = (
            vllm_v1
            and engine_version >= Version("0.19.0")
            and self._adapter.native_pooling
        )
        if load is not None and not native:
            self._kwargs["disable_log_stats"] = False

        if native:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            self._kwargs.setdefault("runner", "pooling")
            engine_args = AsyncEngineArgs(model=self._model_path, **self._kwargs)
            if load is None:
                self._model = AsyncLLM.from_engine_args(engine_args)
            else:
                self._model = AsyncLLM.from_engine_args(
                    engine_args, stat_loggers=[load.stat_logger]
                )
            self._native_pooling = True
            # Submit requests immediately; vLLM owns the cross-request queue.
            self.create_embedding = self._async_create_embedding
        else:
            self._model = self._adapter.load_sync(LLM, engine_version)
        self._finish_pooling_load(native=native)

    def _finish_pooling_load(self, *, native: bool = False) -> None:
        self._tokenizer = self._model.get_tokenizer()
        if self._pooling_load is not None and not native:
            self._pooling_load.configure_sync(self._model)

    def enable_engine_load_reporting(self) -> None:
        self._pooling_load = VLLMPoolingLoad()

    def get_engine_load(self) -> Optional[EngineLoad]:
        load = self._pooling_load
        return load.get_engine_load(self._model) if load is not None else None

    def _prepare_embedding(
        self,
        sentences: EmbeddingInput,
        **kwargs,
    ):
        from packaging.version import Version
        from vllm import PoolingParams
        from vllm import __version__ as vllm_version

        sentences = self._fix_langchain_openai_inputs(sentences)
        model_uid = kwargs.pop("model_uid", None)

        dimensions, normalize_embedding = self._adapter.pooling_options(**kwargs)
        assert self._model is not None

        # Tokenizer-side context truncation applies to adapters with text inputs.
        if self._context_length is not None and self._adapter.truncate_context:
            truncated_sentences = []
            for sentence in sentences if isinstance(sentences, list) else [sentences]:
                # Use tokenizer to check token length
                tokens = self._tokenizer(sentence, add_special_tokens=True)
                if len(tokens.input_ids) > self._context_length:
                    # Truncate to maximum length
                    # Truncate one extra token to prevent overflow
                    truncated_tokens = tokens.input_ids[: self._context_length - 1]
                    truncated_sentence = self._tokenizer.decode(
                        truncated_tokens, skip_special_tokens=True
                    )
                    truncated_sentences.append(truncated_sentence)
                    logger.warning(
                        f"Sentence truncated from {len(tokens.input_ids)} tokens to {self._context_length} tokens"
                    )
                else:
                    truncated_sentences.append(sentence)

            # If original input is string, maintain string format
            if isinstance(sentences, str):
                sentences = truncated_sentences[0]
            else:
                sentences = truncated_sentences
        if Version(vllm_version) > Version("0.16.0"):
            pool_params = PoolingParams(
                dimensions=dimensions, use_activation=normalize_embedding
            )
        elif Version(vllm_version) > Version("0.10.1"):
            pool_params = PoolingParams(
                dimensions=dimensions, normalize=normalize_embedding
            )
        else:
            if not normalize_embedding:
                raise ValueError(
                    f"vLLM version {vllm_version} does not support "
                    f"unnormalized embeddings. "
                    f"Please upgrade to v0.10.1 or later."
                )
            pool_params = PoolingParams(dimensions=dimensions)
        return sentences, pool_params, model_uid

    def _embed_sync(self, prompts: Any, use_tqdm: bool = False, **kwargs):
        load = getattr(self, "_pooling_load", None)
        try:
            if load is None:
                return self._model.embed(prompts, use_tqdm=use_tqdm, **kwargs)
            count = len(prompts) if isinstance(prompts, list) else 1
            with load.sync_request(count) as progress:
                return self._model.embed(prompts, use_tqdm=progress, **kwargs)
        except Exception as exc:
            context_error = self._normalize_context_error(exc)
            # Older vLLM versions can keep prompts queued after a partial
            # admission failure. A retry could return those prompts' outputs.
            if (
                context_error is None
                or self._model.llm_engine.has_unfinished_requests()
            ):
                raise
        raise context_error

    def _create_embedding(self, sentences: Any, **kwargs: Any) -> Embedding:
        embeddings, token_counts = self._adapter.embed(sentences, **kwargs)
        result = self._format_embedding_outputs(
            embeddings, token_counts, kwargs.get("model_uid")
        )
        self._clean_cache_if_needed(result["usage"]["total_tokens"])
        return self._with_token_counts(result, token_counts)

    async def _async_create_embedding(self, sentences: Any, **kwargs) -> Embedding:
        from vllm.outputs import EmbeddingRequestOutput

        truncate_prompt_tokens = kwargs.pop("truncate_prompt_tokens", None)
        if truncate_prompt_tokens is not None:
            sentences = self._truncate_sentences(sentences, truncate_prompt_tokens)
        sentences, pool_params, model_uid = self._prepare_embedding(sentences, **kwargs)
        pool_params.task = "embed"
        prompts = [sentences] if isinstance(sentences, str) else sentences
        request_id = uuid.uuid4().hex

        async def encode(index: int, prompt: str):
            output = None
            async for output in self._model.encode(
                prompt, pool_params, f"{request_id}-{index}"
            ):
                pass
            if output is None:
                raise RuntimeError("vLLM returned no embedding output")
            return EmbeddingRequestOutput.from_base(output)

        load = self._pooling_load
        context_error = None
        with load.native_request() if load is not None else nullcontext():
            tasks = [asyncio.create_task(encode(i, p)) for i, p in enumerate(prompts)]
            try:
                outputs = await asyncio.gather(*tasks)
            except Exception as exc:
                # vLLM rejects an overlong input with an engine exception type
                # the API process may not import, which it then reports as a
                # 500. Replace it before it crosses the actor boundary.
                context_error = self._normalize_context_error(exc)
                if context_error is None:
                    raise
            finally:
                # Cancelling encode also aborts its request in vLLM.
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        # Raise outside the handler so the vLLM exception is not kept as
        # __context__ on the actor-serialized replacement.
        if context_error is not None:
            raise context_error
        # vLLM owns the worker's GPU allocations. Avoid collecting the actor's
        # Python heap every few requests while native inference is in flight.
        return self._format_embedding_outputs(*unpack_outputs(outputs), model_uid)

    @staticmethod
    def _normalize_context_error(exc: Exception) -> Optional[ContextLengthExceeded]:
        """Return an engine-free context-length error for a vLLM rejection."""
        if isinstance(exc, ContextLengthExceeded):
            return None
        parsed = classify_vllm_context_error(exc)
        if parsed is None:
            return None
        input_tokens, max_model_len = parsed
        # vLLM's renderer stops counting at max_model_len + 1 ("at least").
        return ContextLengthExceeded(
            f"Embedding input uses at least {input_tokens} tokens, exceeding "
            f"max_model_len={max_model_len}",
            input_tokens=input_tokens,
            max_model_len=max_model_len,
            diagnostic_code="VLLM_PROMPT_LENGTH_REJECTED",
        )

    def _format_embedding_outputs(
        self,
        embeddings: List[Any],
        token_counts: List[int],
        model_uid: Optional[str],
    ) -> Embedding:
        all_token_nums = sum(token_counts)
        usage = EmbeddingUsage(
            prompt_tokens=all_token_nums, total_tokens=all_token_nums
        )
        return Embedding(
            object="list",
            model=model_uid,
            model_replica=self._model_uid,
            data=[
                EmbeddingData(index=index, object="embedding", embedding=embedding)
                for index, embedding in enumerate(embeddings)
            ],
            usage=usage,
        )

    def _prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        return self._adapter.prepare_batch_inputs(sentences, **kwargs)

    def _truncate_value(self, value: Any, n_tokens: int) -> Any:
        return self._adapter.truncate_value(value, n_tokens, super()._truncate_value)

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        dep_check = check_dependency_available("vllm", "vLLM")
        if dep_check != True:
            return dep_check
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        return match_adapter(model_family.model_name, model_spec)

    def stop(self):
        if self._native_pooling and self._model is not None:
            self._model.shutdown()

    def wait_for_load(self):
        if self._native_pooling:
            return
        # set context length after engine inited
        self._set_context_length()

    def _set_context_length(self):
        """Set context length"""
        from packaging import version
        from vllm import __version__ as vllm_version
        from vllm import envs

        # For vLLM >= 0.11.1, v1 is default; older versions rely on env var.
        if version.parse(vllm_version) > version.parse("0.11.0"):
            use_v1 = True
        else:
            use_v1 = False
            if hasattr(envs, "VLLM_USE_V1"):
                try:
                    use_v1 = envs.is_set("VLLM_USE_V1") and envs.VLLM_USE_V1
                except AttributeError:
                    use_v1 = False

        if not use_v1:
            # v0
            self._context_length = (
                self._model.llm_engine.vllm_config.model_config.max_model_len
            )
        else:
            # v1
            logger.warning("vLLM v1 is not supported, ignore context length setting")
        logger.debug("Model context length: %s", self._context_length)
