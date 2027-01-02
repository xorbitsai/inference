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

"""Optical character recognition and document analysis."""

import asyncio
import json
import logging
import uuid
from typing import Optional

import anyio
from fastapi import File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected
from ..pdf_ocr import (
    DEFAULT_PDF_OCR_DPI,
    PDF_MAGIC,
    WHOLE_DOCUMENT_OCR_TASKS,
    is_pdf_upload,
    merge_ocr_page_results,
    rasterize_pdf,
    validate_pdf_for_parse,
)
from ..streaming import _run_non_streaming_request, _wait_for_disconnect
from ..streaming_outcome import report_client_disconnect
from .common import _open_upload_image, _parse_kwargs

logger = logging.getLogger("xinference.api.restful_api")


async def create_ocr(
    api: APIHost,
    request: Request,
    model: str = Form(...),
    image: UploadFile = File(media_type="application/octet-stream"),
    kwargs: Optional[str] = Form(None),
) -> Response:
    model_uid = model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")
    api._check_model_access(request, model_uid, "image")
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)
        head = image.file.read(len(PDF_MAGIC))
        image.file.seek(0)
        is_pdf = is_pdf_upload(image.content_type, head)
        # Whole-document tasks parse the PDF themselves and need the
        # original bytes plus every page at once, so they bypass the
        # per-page rasterizing path below.
        requested_task = parsed_kwargs.get("task")
        if (
            isinstance(requested_task, str)
            and requested_task in WHOLE_DOCUMENT_OCR_TASKS
        ):
            task = requested_task
            if not is_pdf:
                raise HTTPException(
                    status_code=400,
                    detail=f"OCR task {task!r} requires a PDF upload",
                )
            for unsupported in ("pages", "dpi"):
                if unsupported in parsed_kwargs:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"`{unsupported}` is not supported for OCR task "
                            f"{task!r}, which parses the whole document"
                        ),
                    )
            from ...model.image.ocr.deepdoc import MAX_PARSE_ZOOMIN, parse_zoomin

            data = image.file.read()
            try:
                # The model validates this too; it is needed here to
                # budget the raster before the bytes are handed over.
                zoomin = parse_zoomin(parsed_kwargs.get("zoomin"))
                await asyncio.to_thread(
                    validate_pdf_for_parse, data, zoomin, MAX_PARSE_ZOOMIN
                )
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve))
            try:
                result = await model_ref.ocr(
                    image=data,
                    **parsed_kwargs,
                )
            except ValueError as ve:
                # Bad `zoomin`/`image_scope` and friends are user input,
                # not a server fault.
                raise HTTPException(status_code=400, detail=str(ve))
            return Response(content=result, media_type="application/json")

        async def ocr_page(
            page: Image.Image, listener: Optional[asyncio.Task[None]] = None
        ) -> Response:
            # An RPC can still be sending the image when the client leaves.
            # Abort by a per-call ID, independent of reusable caller IDs.
            call_id = f"ocr-{uuid.uuid4().hex}"
            page_kwargs = dict(parsed_kwargs, _ocr_call_id=call_id)
            return await _run_non_streaming_request(
                request,
                model_ref,
                call_id,
                "ocr",
                model_ref.ocr(image=page, **page_kwargs),
                listener=listener,
            )

        if is_pdf:
            pages = parsed_kwargs.pop("pages", None)
            dpi = parsed_kwargs.pop("dpi", DEFAULT_PDF_OCR_DPI)
            try:
                page_iter = await asyncio.to_thread(
                    rasterize_pdf, image.file.read(), pages=pages, dpi=dpi
                )
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve))
            # Pages are rendered lazily, one at a time, so peak memory
            # stays at a single page regardless of document size.
            page_results = []
            # Page completion wins ties with disconnect. Keep the same
            # listener so the next page still sees a consumed disconnect.
            listener = asyncio.create_task(_wait_for_disconnect(request))
            try:
                while not listener.done():
                    item = await asyncio.to_thread(next, page_iter, None)
                    if item is None:
                        break
                    page_number, page_image = item
                    try:
                        if listener.done():
                            break
                        response = await ocr_page(page_image, listener)
                    finally:
                        page_image.close()
                    if response.status_code != 200:
                        return response
                    page_results.append((page_number, json.loads(response.body)))
                if listener.done():
                    listener.result()  # Propagate receive errors.
                    report_client_disconnect(request)
                    return Response(status_code=499)
            finally:
                listener.cancel()
                try:
                    page_iter.close()
                finally:
                    with anyio.CancelScope(shield=True):
                        await asyncio.gather(listener, return_exceptions=True)
            body = merge_ocr_page_results(page_results)
            return Response(content=body, media_type="application/json")
        with _open_upload_image(image.file, "image") as im:
            return await ocr_page(im)
    except asyncio.CancelledError:
        err_str = f"The request has been cancelled: {request_id}"
        logger.error(err_str)
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except HTTPException:
        raise
    except InvalidModelRequestError as e:
        raise InferenceRequestRejected(
            400, e.client_message, reason="invalid_model_request"
        ) from e
    except RequestIdConflictError as e:
        raise InferenceRequestRejected(
            409, e.client_message, reason="request_id_conflict"
        ) from e
    except Exception as e:
        e = await api._get_model_last_error(model_ref.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))


async def create_doc_analyze(
    api: APIHost,
    request: Request,
    model: str = Form(...),
    file: UploadFile = File(media_type="application/octet-stream"),
    kwargs: Optional[str] = Form(None),
) -> Response:
    if not file.filename or file.size == 0:
        raise HTTPException(status_code=400, detail="File can't be empty")
    model_uid = model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")
    api._check_model_access(request, model_uid, "image")
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="File can't be empty")
        file_name = file.filename
        data = await model_ref.docanalyze(
            file_bytes=file_bytes,
            file_name=file_name,
            **parsed_kwargs,
        )
        return Response(content=data, media_type="application/json")
    except asyncio.CancelledError:
        err_str = f"The request has been cancelled: {request_id}"
        logger.error(err_str)
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except HTTPException:
        raise
    except RequestIdConflictError as e:
        raise InferenceRequestRejected(
            409, e.client_message, reason="request_id_conflict"
        ) from e
    except Exception as e:
        e = await api._get_model_last_error(model_ref.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))
