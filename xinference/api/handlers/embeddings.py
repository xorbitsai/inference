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

"""Embeddings, token conversion and reranking."""

import asyncio
import base64
import json
import logging
import struct
from typing import List, Union

import anyio
from fastapi import HTTPException, Request, Response

from ...core.exceptions import (
    InvalidModelRequestError,
    ModelNotReadyError,
    RequestQueueFullError,
)
from ..dependencies import APIHost, get_model
from ..schemas import CreateEmbeddingRequest, RerankRequest
from ..streaming_outcome import report_client_disconnect
from .common import _parse_kwargs, _sanitize_public_kwargs

logger = logging.getLogger("xinference.api.restful_api")


try:
    from pydantic_core import from_json as _embedding_from_json
except ImportError:  # Pydantic v1 or an older pydantic-core
    _embedding_from_json = None


def _encode_embeddings_base64(embedding: Union[bytes, str]) -> str:
    """Encode dense vectors as base64 little-endian float32, as OpenAI does.

    Preserve token boundaries by encoding each row of a multi-vector embedding
    separately. Sparse embeddings and optional query weights stay unchanged.
    """

    def encode_row(row: List[float]) -> str:
        packed = struct.pack(f"<{len(row)}f", *row)
        return base64.b64encode(packed).decode("ascii")

    # Parsing the model's JSON dominates base64 encoding for batched vectors.
    if _embedding_from_json is None:
        result = json.loads(embedding)
    else:
        try:
            result = _embedding_from_json(embedding)
        except ValueError:
            # Preserve inputs accepted by the standard library.
            result = json.loads(embedding)
    for item in result.get("data") or []:
        vector = item.get("embedding")
        if isinstance(vector, list):
            if vector and isinstance(vector[0], list):
                item["embedding"] = [encode_row(row) for row in vector]
            else:
                item["embedding"] = encode_row(vector)
    return json.dumps(result)


async def create_embedding(api: APIHost, request: Request) -> Response:
    try:
        payload = await request.json()
        body = CreateEmbeddingRequest.parse_obj(payload)
    except RecursionError:
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        ) from None
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    encoding_format = payload.get("encoding_format")
    if encoding_format is not None and encoding_format not in ("float", "base64"):
        raise HTTPException(
            status_code=400, detail="encoding_format must be 'float' or 'base64'"
        )
    model_uid = body.model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("embedding")
    api._check_model_access(request, model_uid, "embedding")
    exclude = {
        "model",
        "input",
        "user",
        "encoding_format",
    }
    kwargs = _sanitize_public_kwargs(
        {key: value for key, value in payload.items() if key not in exclude}
    )
    if "truncate_prompt_tokens" in kwargs:
        # Forward the integer the schema validated, not the raw JSON value.
        kwargs["truncate_prompt_tokens"] = body.truncate_prompt_tokens

    from ...extensions import resolve_replica_policy_provider

    provider = resolve_replica_policy_provider()

    embedding_input = body.input
    if (
        isinstance(embedding_input, list)
        and len(embedding_input) > 0
        and all(isinstance(t, int) and not isinstance(t, bool) for t in embedding_input)
    ):
        # A flat list of ints is ONE token array (OpenAI ``input: [1, 2]``).
        # Wrap it before batching, which would merge it with other requests.
        embedding_input = [embedding_input]

    async def serve():
        model = await get_model(api, model_uid)
        try:
            kwargs["model_uid"] = model_uid
            embedding = await model.create_embedding(embedding_input, **kwargs)
            if encoding_format == "base64":
                embedding = _encode_embeddings_base64(embedding)
            return Response(embedding, media_type="application/json")
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestQueueFullError as e:
            raise HTTPException(
                status_code=429, detail=e.args[0], headers={"Retry-After": "1"}
            ) from None
        except ModelNotReadyError as e:
            raise HTTPException(
                status_code=503, detail=str(e), headers={"Retry-After": "1"}
            ) from None
        except Exception as e:
            e = await api._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await api._report_error_event(model_uid, str(e))
            api.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    if provider is None:
        return await serve()

    async def wait_for_disconnect():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    generation = asyncio.create_task(serve())
    listener = asyncio.create_task(wait_for_disconnect())
    try:
        await asyncio.wait((generation, listener), return_when=asyncio.FIRST_COMPLETED)
        if generation.done():
            return generation.result()
        listener.result()
        report_client_disconnect(request)
        return Response(status_code=499)
    finally:
        for task in (generation, listener):
            if not task.done():
                task.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(generation, listener, return_exceptions=True)


async def convert_ids_to_tokens(api: APIHost, request: Request) -> Response:
    try:
        payload = await request.json()
        body = CreateEmbeddingRequest.parse_obj(payload)
    except RecursionError:
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        ) from None
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    model_uid = body.model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("embedding")
    api._check_model_access(request, model_uid, "embedding")
    exclude = {
        "model",
        "input",
        "user",
    }
    kwargs = _sanitize_public_kwargs(
        {key: value for key, value in payload.items() if key not in exclude}
    )

    model = await get_model(api, model_uid)

    try:
        decoded_texts = await model.convert_ids_to_tokens(body.input, **kwargs)
        return Response(decoded_texts, media_type="application/json")
    except Exception as e:
        e = await api._get_model_last_error(model.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))


async def rerank(api: APIHost, request: Request) -> Response:
    try:
        payload = await request.json()
        body = RerankRequest.parse_obj(payload)
    except RecursionError:
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        ) from None
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    model_uid = body.model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("rerank")
    api._check_model_access(request, model_uid, "rerank")
    parsed_kwargs = _parse_kwargs(body.kwargs)

    model = await get_model(api, model_uid)

    try:
        scores = await model.rerank(
            body.documents,
            body.query,
            top_n=body.top_n,
            max_chunks_per_doc=body.max_chunks_per_doc,
            return_documents=body.return_documents,
            return_len=body.return_len,
            **parsed_kwargs,
        )
        return Response(scores, media_type="application/json")
    except InvalidModelRequestError as e:
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except Exception as e:
        e = await api._get_model_last_error(model.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))
