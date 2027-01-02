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

import concurrent.futures
import importlib.util
import logging
import os
import platform
import sys
import uuid
from contextlib import nullcontext
from typing import Any, List, Optional

from packaging import version

from ....core.exceptions import InvalidModelRequestError
from ....core.replica_load import EngineLoad
from ....types import Document, DocumentObj, Meta, Rerank, RerankTokens
from ....utils import dependency_import_guard
from ..._llamacpp import configure_gpu_layers, configure_whole_input_batch
from ...llama_cpp_load import LlamaCppSchedulerLoad
from ..core import RerankModel, RerankModelFamilyV2, RerankSpecV1

logger = logging.getLogger(__name__)


class _Done:
    pass


class _Error:
    def __init__(self, msg):
        self.msg = msg


def _error_message(msg: Any) -> str:
    if isinstance(msg, dict):
        for key in ("message", "msg", "error"):
            value = msg.get(key)
            if value:
                return _error_message(value)
    return str(msg)


def _get_error_payload(response: Any) -> Optional[Any]:
    if not isinstance(response, dict):
        return None
    if response.get("error"):
        return response["error"]
    if response.get("code"):
        return response
    return None


class XllamaCppRerankModel(RerankModel):
    replica_autoscaling = "native"
    _scheduler_load: Optional[LlamaCppSchedulerLoad] = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._llm = None
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        llamacpp_model_config = self._kwargs.get("llamacpp_model_config")
        if llamacpp_model_config is None:
            # Launch-time llama.cpp options (e.g. ``n_ctx``, ``n_batch``,
            # ``n_ubatch``) arrive as flat kwargs from the CLI / REST API rather
            # than nested under a ``llamacpp_model_config`` dict. Mirror the LLM
            # llama.cpp backend, which treats the whole kwargs dict as its model
            # config, so user-supplied context/batch sizes are honored instead
            # of silently falling back to defaults (which caps reranking around
            # the default ubatch size).
            llamacpp_model_config = {
                k: v for k, v in self._kwargs.items() if k != "llamacpp_model_config"
            }
        self._llamacpp_model_config = self._sanitize_model_config(llamacpp_model_config)

    def _sanitize_model_config(self, llamacpp_model_config: Optional[dict]) -> dict:
        if llamacpp_model_config is None:
            llamacpp_model_config = {}
        else:
            # Copy so the defaults below are never written back into a
            # user-supplied ``llamacpp_model_config`` dict that may be reused.
            llamacpp_model_config = dict(llamacpp_model_config)

        llamacpp_model_config.setdefault("rerank", True)
        llamacpp_model_config.setdefault("use_mmap", False)
        llamacpp_model_config.setdefault("use_mlock", True)

        if self._is_darwin_and_apple_silicon():
            llamacpp_model_config.setdefault("n_gpu_layers", -1)
        elif self._is_linux():
            llamacpp_model_config.setdefault("n_gpu_layers", -1)

        return llamacpp_model_config

    def _is_darwin_and_apple_silicon(self):
        return sys.platform == "darwin" and platform.processor() == "arm"

    def _is_linux(self):
        return sys.platform.startswith("linux")

    def load(self):
        with dependency_import_guard("xllamacpp"):
            from xllamacpp import CommonParams, Server, __version__, llama_pooling_type

            try:
                if version.parse(__version__) < version.parse("0.2.2"):
                    raise RuntimeError(
                        "Please update xllamacpp to >= 0.2.2 by `pip install -U xllamacpp`"
                    )
            except version.InvalidVersion:
                pass  # If the version parse failed, we just skip the version check.

        # handle legacy cache.
        if (
            self._model_spec.model_file_name_split_template
            and self._quantization in self._model_spec.quantization_parts
        ):
            part = self._model_spec.quantization_parts[self._quantization]
            model_path = os.path.join(
                self._model_path,
                self._model_spec.model_file_name_split_template.format(
                    quantization=self._quantization, part=part[0]
                ),
            )
        else:
            model_path = os.path.join(
                self._model_path,
                self._model_spec.model_file_name_template.format(
                    quantization=self._quantization
                ),
            )

        try:
            params = CommonParams()
            params.embedding = True
            # Compatible with xllamacpp changes
            try:
                params.model = model_path
            except Exception:
                params.model.path = model_path

            # These are default values, could be overwritten by _llamacpp_model_config
            params.n_parallel = min(8, os.cpu_count() or 1)
            configure_whole_input_batch(
                params, self._llamacpp_model_config, self.model_family.max_tokens
            )
            params.pooling_type = llama_pooling_type.LLAMA_POOLING_TYPE_RANK
            for k, v in self._llamacpp_model_config.items():
                if k == "rerank":
                    continue
                try:
                    if "." in k:
                        parts = k.split(".")
                        sub_param = params
                        for p in parts[:-1]:
                            sub_param = getattr(sub_param, p)
                        setattr(sub_param, parts[-1], v)
                    else:
                        setattr(params, k, v)
                except Exception as e:
                    logger.warning(
                        "Failed to set the param %s = %s, error: %s", k, v, e
                    )
            if self._scheduler_load is not None:
                params.endpoint_metrics = True
            n_threads = self._llamacpp_model_config.get("n_threads", os.cpu_count())
            params.cpuparams.n_threads = n_threads
            params.cpuparams_batch.n_threads = n_threads
            configure_gpu_layers(params, model_path, [])

            self._llm = Server(params)
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(10, n_threads)
            )

        except AssertionError:
            raise RuntimeError(f"Load model {self._model_name} failed")
        pass

    def enable_engine_load_reporting(self) -> None:
        self._scheduler_load = LlamaCppSchedulerLoad()

    async def get_engine_load(self) -> Optional[EngineLoad]:
        load = self._scheduler_load
        return await load.get_engine_load(self._llm) if load is not None else None

    def rerank(
        self,
        documents: List[str],
        query: str,
        top_n: Optional[int],
        max_chunks_per_doc: Optional[int],
        return_documents: Optional[bool],
        return_len: Optional[bool],
        **kwargs,
    ) -> Rerank:
        if kwargs:
            raise RuntimeError("Unexpected keyword arguments: {}".format(kwargs))
        if max_chunks_per_doc is not None:
            raise InvalidModelRequestError(
                "rerank hasn't support `max_chunks_per_doc` parameter."
            )
        assert self._llm is not None
        documents, query = self._unwrap_text_inputs(documents, query)
        load = self._scheduler_load
        with load.request() if load is not None else nullcontext():
            result = self._llm.handle_rerank({"query": query, "documents": documents})
        error = _get_error_payload(result)
        if error:
            raise Exception(_error_message(error))
        if top_n is not None:
            result["results"] = result["results"][:top_n]
        reranked_docs = list(
            map(
                lambda doc: DocumentObj(
                    index=doc["index"],
                    relevance_score=doc["relevance_score"],
                    document=(
                        Document(text=documents[doc["index"]])
                        if return_documents
                        else None
                    ),
                ),
                result["results"],
            )
        )
        tokens = result["usage"]["total_tokens"]
        metadata = Meta(
            api_version=None,
            billed_units=None,
            tokens=(
                RerankTokens(input_tokens=tokens, output_tokens=tokens)
                if return_len
                else None
            ),
            warnings=None,
        )
        return Rerank(id=str(uuid.uuid4()), results=reranked_docs, meta=metadata)

    @classmethod
    def check_lib(cls) -> bool:
        return importlib.util.find_spec("xllamacpp") is not None

    @classmethod
    def match_json(
        cls,
        model_family: RerankModelFamilyV2,
        model_spec: RerankSpecV1,
        quantization: str,
    ) -> bool:
        if model_spec.model_format not in ["ggufv2"]:
            return False
        return True
