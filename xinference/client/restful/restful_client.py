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
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)
from urllib.parse import quote

import requests
from requests.structures import CaseInsensitiveDict

from ..common import (
    IMAGE_DOWNLOAD_TIMEOUT,
    MESH_DOWNLOAD_CHUNK_SIZE,
    convert_float_to_int_or_str,
    encode_world_reference,
    is_http_url,
    iter_image_form_fields,
    mesh_output_file,
    normalize_endpoint,
    read_file_input,
    streaming_response_iterator,
)

if TYPE_CHECKING:
    from ...types import (
        AudioEmbedding,
        ChatCompletion,
        ChatCompletionChunk,
        Completion,
        CompletionChunk,
        Embedding,
        ImageList,
        PytorchGenerateConfig,
        VideoList,
    )


def _model_instance_path(model_uid: str, suffix: str = "") -> str:
    uid = quote(model_uid, safe="")
    if "/" in model_uid:
        return f"/v1/model-instances{suffix}?model_uid={uid}"
    return f"/v1/models/{uid}{suffix}"


class XinferenceAPIError(RuntimeError):
    """Error raised for failed Xinference API requests."""

    def __init__(
        self,
        prefix: str,
        status_code: int,
        message: str,
        code: Optional[Union[str, int]] = None,
        type: Optional[str] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._prefix = prefix
        self.status_code = int(status_code)
        self.code = code
        self.type = type
        self.message = message
        self.headers: CaseInsensitiveDict = CaseInsensitiveDict(headers or {})
        self.response = SimpleNamespace(
            status_code=self.status_code, headers=self.headers
        )
        super().__init__(f"{prefix}, detail: {message}")

    def __reduce__(self):
        # Pass constructor args so unpickling restores response.headers.
        return (
            type(self),
            (
                self._prefix,
                self.status_code,
                self.message,
                self.code,
                self.type,
                self.headers,
            ),
        )


def _error_text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value.strip() else None


def _error_code(value: Any) -> Optional[Union[str, int]]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return _error_text(value)


def _error_message(
    candidate: Any, include_validation_errors: bool = False
) -> Optional[str]:
    if isinstance(candidate, str):
        return _error_text(candidate)
    if isinstance(candidate, dict):
        return _error_text(candidate.get("message")) or _error_text(
            candidate.get("msg")
        )
    if include_validation_errors and isinstance(candidate, list):
        messages = []
        for item in candidate:
            if isinstance(item, dict):
                text = _error_text(item.get("msg"))
                if text is not None:
                    messages.append(text)
        if messages:
            return "; ".join(messages)
    return None


def _parse_error_payload(
    payload: Any,
) -> Tuple[Optional[str], Optional[Union[str, int]], Optional[str]]:
    if not isinstance(payload, dict):
        return None, None, None

    error_candidate = payload.get("error")
    detail_candidate = payload.get("detail")
    message = _error_message(error_candidate)
    if message is None:
        message = _error_message(detail_candidate, include_validation_errors=True)
    if message is None:
        message = _error_message(payload)

    code = None
    error_type = None
    for candidate in (error_candidate, detail_candidate, payload):
        if isinstance(candidate, dict):
            if code is None:
                code = _error_code(candidate.get("code"))
            if error_type is None:
                error_type = _error_text(candidate.get("type"))
    return message, code, error_type


def _build_http_error(
    prefix: str,
    status_code: int,
    reason: Optional[str],
    headers: Mapping[str, str],
    payload: Any = None,
) -> XinferenceAPIError:
    message, code, error_type = _parse_error_payload(payload)
    fallback = f"HTTP {int(status_code)}"
    if reason and reason.strip():
        fallback = f"{fallback} {reason.strip()}"
    return XinferenceAPIError(
        prefix, status_code, message or fallback, code, error_type, headers
    )


def _http_error(prefix: str, response: requests.Response) -> XinferenceAPIError:
    status, reason = int(response.status_code), response.reason
    headers = CaseInsensitiveDict(response.headers)
    try:
        payload = response.json()
    except (ValueError, TypeError, RecursionError, requests.RequestException):
        payload = None
    finally:
        response.close()
    return _build_http_error(prefix, status, reason, headers, payload)


def _get_error_string(response: requests.Response) -> str:
    try:
        if response.content:
            return response.json()["detail"]
    except Exception:
        pass
    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        return str(e)
    return "Unknown error"


def _streaming_response(
    response: requests.Response, *, chunk_size: Optional[int] = None
) -> Iterator[Any]:
    def iterate():
        try:
            # Enter the cleanup scope before returning an unconsumed stream.
            yield None
            if chunk_size is None:
                yield from streaming_response_iterator(response.iter_lines())
            else:
                yield from response.iter_content(chunk_size=chunk_size)
        finally:
            response.close()

    stream = iterate()
    next(stream)
    return stream


class RESTfulModelHandle:
    """
    A sync model interface (for RESTful client) which provides type hints that makes it much easier to use xinference
    programmatically.
    """

    def __init__(self, model_uid: str, base_url: str, auth_headers: Dict):
        self._model_uid = model_uid
        self._base_url = base_url
        self.auth_headers = auth_headers
        self.session = requests.Session()

    def close(self):
        """
        Close the session.
        """
        if self.session:
            self.session.close()
            self.session = None

    def __del__(self):
        if self.session:
            self.close()


def _duplex_start(parameters: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "event": "session.start",
        "protocol_version": 1,
        "task": "full_duplex",
        "input": {
            "audio": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
        },
        "parameters": parameters,
    }


class RESTfulDuplexModelHandle(RESTfulModelHandle):
    @contextmanager
    def connect(self, **parameters: Any) -> Iterator[Any]:
        """Open a duplex session. Read session.started before sending PCM or events."""
        from websockets.sync.client import connect

        url = self._base_url + _model_instance_path(self._model_uid, "/realtime")
        with connect(
            url.replace("http", "ws", 1),
            additional_headers=self.auth_headers,
            max_size=2097152,
            compression=None,
        ) as ws:
            ws.send(json.dumps(_duplex_start(parameters), ensure_ascii=False))
            yield ws


class RESTfulEmbeddingModelHandle(RESTfulModelHandle):
    def create_embedding(
        self,
        input: Union[
            str,
            List[str],
            List[int],
            List[List[int]],
            Dict[str, Any],
            List[Dict[str, Any]],
            List[Union[str, Dict[str, Any]]],
        ],
        **kwargs,
    ) -> "Embedding":
        """
        Create an Embedding from user input via RESTful APIs.

        Parameters
        ----------
        input: Union[str, List[str], List[int], List[List[int]], Dict[str, Any],
                     List[Dict[str, Any]], List[Union[str, Dict[str, Any]]]]
            Text, token IDs, or multimodal input. Multimodal dictionaries may
            contain text, image, video, or interleaved role/content messages.

        Returns
        -------
        Embedding
            Each input has one data item. Its embedding is a dense vector, a
            sparse mapping, or a matrix with one row per token. Multi-vector
            queries may also return a weight per row in ``weights``. With
            ``encoding_format="base64"``, each dense row is a base64 string.

        Raises
        ------
        RuntimeError
            Report the failure of embeddings and provide the error message.

        """
        url = f"{self._base_url}/v1/embeddings"
        request_body = {
            "model": self._model_uid,
            "input": input,
        }
        request_body.update(kwargs)
        response = self.session.post(url, json=request_body, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to create the embeddings, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def convert_ids_to_tokens(
        self, input: Union[List, List[List]], **kwargs
    ) -> List[str]:
        """
        Convert token IDs to human readable tokens via RESTful APIs.

        Parameters
        ----------
        input: Union[List, List[List]]
            Input token IDs to convert, can be a single list of token IDs or a list of token ID lists.
            To convert multiple sequences in a single request, pass a list of token ID lists.

        Returns
        -------
        list
            A list of decoded tokens in human readable format.

        Raises
        ------
        RuntimeError
            Report the failure of token conversion and provide the error message.

        """
        url = f"{self._base_url}/v1/convert_ids_to_tokens"
        request_body = {
            "model": self._model_uid,
            "input": input,
        }
        request_body.update(kwargs)
        response = self.session.post(url, json=request_body, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to decode token ids, detail: {_get_error_string(response)}"
            )
        response_data = response.json()
        return response_data


class RESTfulRerankModelHandle(RESTfulModelHandle):
    def rerank(
        self,
        documents: List[Union[str, Dict[str, Any]]],
        query: Union[str, Dict[str, Any]],
        top_n: Optional[int] = None,
        max_chunks_per_doc: Optional[int] = None,
        return_documents: Optional[bool] = None,
        return_len: Optional[bool] = None,
        **kwargs,
    ):
        """
        Returns an ordered list of documents ordered by their relevance to the provided query.

        Parameters
        ----------
        query: Union[str, Dict[str, Any]]
            Text or multimodal query.
        documents: List[Union[str, Dict[str, Any]]]
            Text or multimodal documents to rerank.
        top_n: int
            The number of results to return, defaults to returning all results
        max_chunks_per_doc: int
            The maximum number of chunks derived from a document
        return_documents: bool
            if return documents
        return_len: bool
            if return tokens len
        Returns
        -------
        Scores
           The scores of documents ordered by their relevance to the provided query

        Raises
        ------
        RuntimeError
            Report the failure of rerank and provide the error message.
        """
        url = f"{self._base_url}/v1/rerank"
        request_body = {
            "model": self._model_uid,
            "documents": documents,
            "query": query,
            "top_n": top_n,
            "max_chunks_per_doc": max_chunks_per_doc,
            "return_documents": return_documents,
            "return_len": return_len,
            "kwargs": json.dumps(kwargs),
        }
        request_body.update(kwargs)
        response = self.session.post(url, json=request_body, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to rerank documents, detail: {_get_error_string(response)}"
            )
        response_data = response.json()
        return response_data


class RESTfulImageModelHandle(RESTfulModelHandle):
    def text_to_image(
        self,
        prompt: str,
        n: int = 1,
        size: str = "1024*1024",
        response_format: str = "url",
        **kwargs,
    ) -> "ImageList":
        """
        Creates an image by the input text.

        Parameters
        ----------
        prompt: `str` or `List[str]`
            The prompt or prompts to guide image generation. If not defined, you need to pass `prompt_embeds`.
        n: `int`, defaults to 1
            The number of images to generate per prompt. Must be between 1 and 10.
        size: `str`, defaults to `1024*1024`
            The width*height in pixels of the generated image. Must be one of 256x256, 512x512, or 1024x1024.
        response_format: `str`, defaults to `url`
            The format in which the generated images are returned. Must be one of url or b64_json.
        Returns
        -------
        ImageList
            A list of image objects.
        """
        url = f"{self._base_url}/v1/images/generations"
        request_body = {
            "model": self._model_uid,
            "prompt": prompt,
            "n": n,
            "size": size,
            "response_format": response_format,
            "kwargs": json.dumps(kwargs),
        }
        response = self.session.post(url, json=request_body, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to create the images, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def image_to_image(
        self,
        image: Union[str, bytes, List[Union[str, bytes]]],
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs,
    ) -> "ImageList":
        """
        Creates an image by the input text.

        Parameters
        ----------
        image: `Union[str, bytes, List[Union[str, bytes]]]`
            The ControlNet input condition to provide guidance to the `unet` for generation. If the type is
            specified as `torch.FloatTensor`, it is passed to ControlNet as is. `PIL.Image.Image` can also be
            accepted as an image. The dimensions of the output image defaults to `image`'s dimensions. If height
            and/or width are passed, `image` is resized accordingly. If multiple ControlNets are specified in
            `init`, images must be passed as a list such that each element of the list can be correctly batched for
            input to a single ControlNet.
        prompt: `str` or `List[str]`
            The prompt or prompts to guide image generation. If not defined, you need to pass `prompt_embeds`.
        negative_prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the image generation. If not defined, one has to pass
            `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
            less than `1`).
        n: `int`, defaults to 1
            The number of images to generate per prompt. Must be between 1 and 10.
        size: `str`, defaults to `1024*1024`
            The width*height in pixels of the generated image. Must be one of 256x256, 512x512, or 1024x1024.
        response_format: `str`, defaults to `url`
            The format in which the generated images are returned. Must be one of url or b64_json.
        Returns
        -------
        ImageList
            A list of image objects.
            :param prompt:
            :param image:
        """
        url = f"{self._base_url}/v1/images/variations"
        if isinstance(image, list):
            image = [self._read_image(img) for img in image]
        else:
            image = self._read_image(image)
        params = {
            "model": self._model_uid,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "n": n,
            "size": size,
            "response_format": response_format,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        for key, value in iter_image_form_fields(params):
            files.append((key, (None, value)))

        # Handle both single image and list of images
        if isinstance(image, list):
            if len(image) == 0:
                raise ValueError("Image list cannot be empty")
            elif len(image) == 1:
                # Single image in list, use it directly
                files.append(("image", ("image", image[0], "application/octet-stream")))
            else:
                # Multiple images - send all images with same field name
                # FastAPI will collect them into a list
                for img_data in image:
                    files.append(
                        ("image", ("image", img_data, "application/octet-stream"))
                    )
        else:
            # Single image
            files.append(("image", ("image", image, "application/octet-stream")))
        response = self.session.post(url, files=files, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to variants the images, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def _download_if_url(self, image: Any) -> Any:
        """Download an http(s) URL; paths, bytes and file objects pass through."""
        if not (isinstance(image, str) and is_http_url(image)):
            return image
        # No auth headers: the Xinference credentials must not reach the image host.
        try:
            response = self.session.get(image, timeout=IMAGE_DOWNLOAD_TIMEOUT)
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            raise RuntimeError(
                f"Failed to download an image, detail: {error}"
            ) from error

    def _read_image(self, image: Any) -> Any:
        """Return the upload content of an image URL, local file path or bytes."""
        image = self._download_if_url(image)
        if isinstance(image, str):
            with open(image, "rb") as f:
                return f.read()
        return image

    def image_edit(
        self,
        images: Union[Union[str, bytes], List[Union[str, bytes]]],
        prompt: str,
        mask: Optional[Union[str, bytes]] = None,
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs,
    ) -> "ImageList":
        """
        Edit image(s) by the input text and optional mask.

        Parameters
        ----------
        images: `Union[Union[str, bytes], List[Union[str, bytes]]]`
            The input image(s) to edit. Can be:
            - Single image: file path, URL, or binary image data
            - Multiple images: list of file paths, URLs, or binary image data
            When multiple images are provided, the first image is used as the primary image
            and subsequent images are used as reference images for better editing results.
        prompt: `str`
            The prompt or prompts to guide image editing. If not defined, you need to pass `prompt_embeds`.
        mask: `Optional[Union[str, bytes]]`, optional
            An optional mask image. White pixels in the mask are repainted while black pixels are preserved.
            If provided, this will trigger inpainting mode. If not provided, this will trigger image-to-image mode.
        n: `int`, defaults to 1
            The number of images to generate per prompt. Must be between 1 and 10.
        size: `Optional[str]`, optional
            The width*height in pixels of the generated image. If not specified, uses the original image size.
        response_format: `str`, defaults to `url`
            The format in which the generated images are returned. Must be one of url or b64_json.
        **kwargs
            Additional parameters to pass to the model.

        Returns
        -------
        ImageList
            A list of edited image objects.

        Raises
        ------
        RuntimeError
            If the image editing request fails.

        Examples
        --------
        # Single image editing
        result = model.image_edit(
            images="path/to/image.png",
            prompt="make this image look like a painting"
        )

        # Multiple image editing with reference images
        result = model.image_edit(
            images=["primary_image.png", "reference1.jpg", "reference2.png"],
            prompt="edit the main image using the style from reference images"
        )
        """
        url = f"{self._base_url}/v1/images/edits"
        # The route takes uploaded files only, so URLs are downloaded here.
        if isinstance(images, list):
            images = [self._download_if_url(image) for image in images]
        else:
            images = self._download_if_url(images)
        mask = self._download_if_url(mask)
        params = {
            "model": self._model_uid,
            "prompt": prompt,
            "n": n,
            "size": size,
            "response_format": response_format,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        for key, value in params.items():
            if value is not None:
                files.append((key, (None, value)))

        try:
            # Handle single image or multiple images using requests format
            if isinstance(images, list):
                # Validate image list is not empty
                if len(images) == 0:
                    raise ValueError("Image list cannot be empty")
                # Multiple images - send as image[] array
                for i, img in enumerate(images):
                    if isinstance(img, str):
                        # File path - open file
                        f = open(img, "rb")
                        files.append(
                            (f"images[]", (f"image_{i}", f, "application/octet-stream"))
                        )
                    else:
                        # Binary data
                        files.append(
                            (
                                f"images[]",
                                (f"image_{i}", img, "application/octet-stream"),
                            )
                        )
            else:
                # Single image
                if isinstance(images, str):
                    # File path - open file
                    f = open(images, "rb")
                    files.append(("images", ("image", f, "application/octet-stream")))
                else:
                    # Binary data
                    files.append(
                        ("images", ("image", images, "application/octet-stream"))
                    )

            if mask is not None:
                if isinstance(mask, str):
                    # File path - open file
                    f = open(mask, "rb")
                    files.append(("mask", ("mask", f, "application/octet-stream")))
                else:
                    # Binary data
                    files.append(("mask", ("mask", mask, "application/octet-stream")))

            response = self.session.post(url, files=files, headers=self.auth_headers)
            if response.status_code != 200:
                raise RuntimeError(
                    f"Failed to edit the images, detail: {_get_error_string(response)}"
                )

            response_data = response.json()
            return response_data
        finally:
            # Close all opened files
            for file_item in files:
                if (
                    len(file_item) >= 2
                    and hasattr(file_item[1], "__len__")
                    and len(file_item[1]) >= 2
                ):
                    file_obj = file_item[1][1]
                    if hasattr(file_obj, "close"):
                        file_obj.close()

    def inpainting(
        self,
        image: Union[str, bytes],
        mask_image: Union[str, bytes],
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        size: Optional[str] = None,
        response_format: str = "url",
        **kwargs,
    ) -> "ImageList":
        """
        Inpaint an image by the input text.

        Parameters
        ----------
        image: `Union[str, bytes]`
            an image batch to be inpainted (which parts of the image to
            be masked out with `mask_image` and repainted according to `prompt`). For both numpy array and pytorch
            tensor, the expected value range is between `[0, 1]`. If it's a tensor or a list or tensors, the
            expected shape should be `(B, C, H, W)` or `(C, H, W)`. If it is a numpy array or a list of arrays, the
            expected shape should be `(B, H, W, C)` or `(H, W, C)`. It can also accept image latents as `image`, but
            if passing latents directly it is not encoded again.
        mask_image: `Union[str, bytes]`
            representing an image batch to mask `image`. White pixels in the mask
            are repainted while black pixels are preserved. If `mask_image` is a PIL image, it is converted to a
            single channel (luminance) before use. If it's a numpy array or pytorch tensor, it should contain one
            color channel (L) instead of 3, so the expected shape for pytorch tensor would be `(B, 1, H, W)`, `(B,
            H, W)`, `(1, H, W)`, `(H, W)`. And for numpy array would be for `(B, H, W, 1)`, `(B, H, W)`, `(H, W,
            1)`, or `(H, W)`.
        prompt: `str` or `List[str]`
            The prompt or prompts to guide image generation. If not defined, you need to pass `prompt_embeds`.
        negative_prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the image generation. If not defined, one has to pass
            `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
            less than `1`).
        n: `int`, defaults to 1
            The number of images to generate per prompt. Must be between 1 and 10.
        size: `str`, defaults to None
            The width*height in pixels of the generated image.
        response_format: `str`, defaults to `url`
            The format in which the generated images are returned. Must be one of url or b64_json.
        Returns
        -------
        ImageList
            A list of image objects.
            :param prompt:
            :param image:
        """
        url = f"{self._base_url}/v1/images/inpainting"
        image = self._read_image(image)
        mask_image = self._read_image(mask_image)
        params = {
            "model": self._model_uid,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "n": n,
            "size": size,
            "response_format": response_format,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        for key, value in iter_image_form_fields(params):
            files.append((key, (None, value)))
        files.append(("image", ("image", image, "application/octet-stream")))
        files.append(
            ("mask_image", ("mask_image", mask_image, "application/octet-stream"))
        )
        response = self.session.post(url, files=files, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to inpaint the images, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def ocr(self, image: Union[str, bytes], **kwargs):
        url = f"{self._base_url}/v1/images/ocr"
        image = self._read_image(image)
        params = {
            "model": self._model_uid,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        for key, value in params.items():
            files.append((key, (None, value)))
        files.append(("image", ("image", image, "application/octet-stream")))
        response = self.session.post(url, files=files, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to ocr the images, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data


class RESTfulVideoModelHandle(RESTfulModelHandle):
    def text_to_video(
        self,
        prompt: str,
        n: int = 1,
        **kwargs,
    ) -> "VideoList":
        """
        Creates a video by the input text.

        Parameters
        ----------
        prompt: `str` or `List[str]`
            The prompt or prompts to guide video generation. If not defined, you need to pass `prompt_embeds`.
        n: `int`, defaults to 1
            The number of videos to generate per prompt. Must be between 1 and 10.
        Returns
        -------
        VideoList
            A list of video objects.
        """
        url = f"{self._base_url}/v1/video/generations"
        request_body = {
            "model": self._model_uid,
            "prompt": prompt,
            "n": n,
            "kwargs": json.dumps(kwargs),
        }
        response = self.session.post(url, json=request_body, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to create the video, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def image_to_video(
        self,
        image: Union[str, bytes],
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        video: Optional[Union[str, bytes]] = None,
        **kwargs,
    ) -> "VideoList":
        """
        Creates a video by the input image and text.

        Parameters
        ----------
        image: `Union[str, bytes]`
            The input image to condition the generation on, as a local file path or bytes.
        prompt: `str` or `List[str]`
            The prompt or prompts to guide video generation. If not defined, you need to pass `prompt_embeds`.
        negative_prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the image generation.
        n: `int`, defaults to 1
            The number of videos to generate per prompt. Must be between 1 and 10.
        video: `Union[str, bytes]`, optional
            The driving video for character animation models.
        Returns
        -------
        VideoList
            A list of video objects.
        """
        url = f"{self._base_url}/v1/video/generations/image"
        params = {
            "model": self._model_uid,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "n": n,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        for key, value in iter_image_form_fields(params):
            files.append((key, (None, value)))
        files.append(
            ("image", ("image", read_file_input(image), "application/octet-stream"))
        )
        if video is not None:
            video_data = read_file_input(video)
            files.append(
                (
                    "video",
                    ("video", video_data, "application/octet-stream"),
                )
            )
        response = self.session.post(url, files=files, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to create the video from image, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def flf_to_video(
        self,
        first_frame: Union[str, bytes],
        last_frame: Union[str, bytes],
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        n: int = 1,
        **kwargs,
    ) -> "VideoList":
        """
        Creates a video by the first frame, last frame and text.

        Parameters
        ----------
        first_frame: `Union[str, bytes]`
            The first frame to condition the generation on, as a local file path or bytes.
        last_frame: `Union[str, bytes]`
            The last frame to condition the generation on, as a local file path or bytes.
        prompt: `str` or `List[str]`
            The prompt or prompts to guide video generation. If not defined, you need to pass `prompt_embeds`.
        negative_prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the image generation.
        n: `int`, defaults to 1
            The number of videos to generate per prompt. Must be between 1 and 10.
        Returns
        -------
        VideoList
            A list of video objects.
        """
        url = f"{self._base_url}/v1/video/generations/flf"
        params = {
            "model": self._model_uid,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "n": n,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        for key, value in iter_image_form_fields(params):
            files.append((key, (None, value)))
        for key, frame in (("first_frame", first_frame), ("last_frame", last_frame)):
            files.append(
                (key, ("image", read_file_input(frame), "application/octet-stream"))
            )
        response = self.session.post(url, files=files, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to create the video from image, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data


class RESTfulMeshModelHandle(RESTfulModelHandle):
    def image_to_mesh(
        self,
        image: Union[str, bytes],
        *,
        seed: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        textured: bool = False,
        request_id: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Generate a GLB from image bytes or a local image path.

        Return GLB bytes by default. With output_path, download in chunks and
        return the destination path.
        Set textured to generate textures on a model that supports it.
        """
        with self.session.post(
            f"{self._base_url}/v1/meshes/generations",
            data={
                "model": self._model_uid,
                "seed": seed,
                "num_inference_steps": num_inference_steps,
                "request_id": request_id,
                **({"textured": "true"} if textured else {}),
            },
            files={
                "image": ("image", read_file_input(image), "application/octet-stream")
            },
            headers=self.auth_headers,
            stream=output_path is not None,
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"Failed to generate the mesh, detail: {_get_error_string(response)}"
                )
            if output_path is None:
                return response.content
            destination = Path(output_path)
            with mesh_output_file(destination) as file:
                for chunk in response.iter_content(chunk_size=MESH_DOWNLOAD_CHUNK_SIZE):
                    file.write(chunk)
            return destination


class _RESTfulDecisionMixin(RESTfulModelHandle):
    def decide(
        self,
        state: Union[str, dict, list],
        questions: Dict[str, dict],
        *,
        images: Optional[List[str]] = None,
        **kwargs,
    ) -> dict:
        """Return the answers to named choice, score and noul questions."""
        payload = {
            **kwargs,
            "model": self._model_uid,
            "state": state,
            "questions": questions,
        }
        if images is not None:
            payload["images"] = images
        with self.session.post(
            f"{self._base_url}/v1/systemone", json=payload, headers=self.auth_headers
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"Decision inference failed: {_get_error_string(response)}"
                )
            return response.json()

    def decision(self, state, questions: dict, **kwargs) -> dict:
        return self.decide(state, questions, **kwargs)


class RESTfulDecisionModelHandle(_RESTfulDecisionMixin):
    pass


class RESTfulWorldModelHandle(RESTfulModelHandle):
    def generate(
        self,
        prompt: str,
        image: Optional[Union[str, bytes]] = None,
        video: Optional[Union[str, bytes]] = None,
        generation_config: Optional[Dict[str, Any]] = None,
        **model_kwargs,
    ) -> "VideoList":
        """Generate a world video from text and an optional image or video."""
        if image is not None and video is not None:
            raise ValueError("Only one of image and video may be provided")
        request_body = {
            "model": self._model_uid,
            "prompt": prompt,
            "image": (
                encode_world_reference(image, "image/png")
                if image is not None
                else None
            ),
            "video": (
                encode_world_reference(video, "video/mp4")
                if video is not None
                else None
            ),
            "generation_config": generation_config or {},
            "extra_body": model_kwargs,
        }
        response = self.session.post(
            f"{self._base_url}/v1/worlds/generations",
            json=request_body,
            headers=self.auth_headers,
        )
        if response.status_code != 200:
            raise RuntimeError(
                "Failed to generate the world, detail: "
                f"{_get_error_string(response)}"
            )
        return response.json()


class RESTfulGenerateModelHandle(_RESTfulDecisionMixin):
    def _engine_control(self, action: str, **options) -> dict:
        url = self._base_url + _model_instance_path(self._model_uid, "/" + action)
        data = {k: v for k, v in options.items() if v is not None}
        if action == "engine_capabilities":
            response = self.session.get(url, params=data, headers=self.auth_headers)
        else:
            response = self.session.post(url, json=data, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(f"Engine control failed: {_get_error_string(response)}")
        return response.json()

    def get_engine_capabilities(
        self, *, replica_id: Optional[int] = None, role: str = "all"
    ) -> dict:
        """Return the available cache and profiler controls for each selected replica."""
        return self._engine_control(
            "engine_capabilities", replica_id=replica_id, role=role
        )

    def flush_cache(
        self,
        *,
        replica_id: Optional[int] = None,
        role: str = "all",
        cache_type: str = "prefix",
        scope: str = "local",
    ) -> dict:
        """Flush engine caches. Check success and the individual replica results."""
        return self._engine_control(
            "flush_cache",
            replica_id=replica_id,
            role=role,
            cache_type=cache_type,
            scope=scope,
        )

    def start_profile(
        self,
        *,
        replica_id: Optional[int] = None,
        role: str = "all",
        num_steps: Optional[int] = None,
        activities: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
    ) -> dict:
        """Start native profiling. Supported options depend on the replica."""
        return self._engine_control(
            "start_profile",
            replica_id=replica_id,
            role=role,
            num_steps=num_steps,
            activities=activities,
            output_dir=output_dir,
        )

    def stop_profile(
        self, *, replica_id: Optional[int] = None, role: str = "all"
    ) -> dict:
        """Stop profiling on the selected replicas and flush their traces."""
        return self._engine_control("stop_profile", replica_id=replica_id, role=role)

    def generate(
        self,
        prompt: str,
        generate_config: Optional["PytorchGenerateConfig"] = None,
    ) -> Union["Completion", Iterator["CompletionChunk"]]:
        """
        Creates a completion for the provided prompt and parameters via RESTful APIs.

        Parameters
        ----------
        prompt: str
            The user's message or user's input.
        generate_config: Optional["PytorchGenerateConfig"]
            Additional configuration for the chat generation.
            "PytorchGenerateConfig" -> Configuration for pytorch model

        Returns
        -------
        Union["Completion", Iterator["CompletionChunk"]]
            Stream is a parameter in generate_config.
            When stream is set to True, the function will return Iterator["CompletionChunk"].
            When stream is set to False, the function will return "Completion".

        Raises
        ------
        RuntimeError
            Fail to generate the completion from the server. Detailed information provided in error message.

        """

        url = f"{self._base_url}/v1/completions"

        request_body: Dict[str, Any] = {"model": self._model_uid, "prompt": prompt}
        if generate_config is not None:
            for key, value in generate_config.items():
                request_body[key] = value

        stream = bool(generate_config and generate_config.get("stream"))

        response = self.session.post(
            url, json=request_body, stream=stream, headers=self.auth_headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to generate completion, detail: {_get_error_string(response)}"
            )

        if stream:
            return _streaming_response(response)

        response_data = response.json()
        return response_data


class RESTfulChatModelHandle(RESTfulGenerateModelHandle):
    def chat(
        self,
        messages: List[Dict],
        tools: Optional[List[Dict]] = None,
        enable_thinking: Optional[bool] = None,
        generate_config: Optional["PytorchGenerateConfig"] = None,
    ) -> Union["ChatCompletion", Iterator["ChatCompletionChunk"]]:
        """
        Given a list of messages comprising a conversation, the model will return a response via RESTful APIs.

        Parameters
        ----------
        messages: List[Dict]
            A list of messages comprising the conversation so far.
        tools: Optional[List[Dict]]
            A tool list.
        generate_config: Optional["PytorchGenerateConfig"]
            Additional configuration for the chat generation.
            "PytorchGenerateConfig" -> configuration for pytorch model
        enable_thinking: Optional[bool]
            Toggle thinking mode per request for hybrid reasoning LLMs.

        Returns
        -------
        Union["ChatCompletion", Iterator["ChatCompletionChunk"]]
            Stream is a parameter in generate_config.
            When stream is set to True, the function will return Iterator["ChatCompletionChunk"].
            When stream is set to False, the function will return "ChatCompletion".

        Raises
        ------
        RuntimeError
            Report the failure to generate the chat from the server. Detailed information provided in error message.

        """
        url = f"{self._base_url}/v1/chat/completions"

        request_body: Dict[str, Any] = {
            "model": self._model_uid,
            "messages": messages,
        }
        if tools is not None:
            request_body["tools"] = tools
        if generate_config is not None or enable_thinking is not None:
            merged_config: Dict[str, Any] = (
                dict(generate_config) if generate_config is not None else {}
            )
            if enable_thinking is not None:
                chat_template_kwargs = merged_config.get("chat_template_kwargs") or {}
                if isinstance(chat_template_kwargs, str):
                    try:
                        chat_template_kwargs = json.loads(chat_template_kwargs)
                    except json.JSONDecodeError:
                        chat_template_kwargs = {}
                if not isinstance(chat_template_kwargs, dict):
                    chat_template_kwargs = {}
                chat_template_kwargs = dict(chat_template_kwargs)
                chat_template_kwargs["enable_thinking"] = enable_thinking
                chat_template_kwargs["thinking"] = enable_thinking
                merged_config["chat_template_kwargs"] = chat_template_kwargs
            for key, value in merged_config.items():
                request_body[key] = value

        stream = bool(generate_config and generate_config.get("stream"))
        response = self.session.post(
            url, json=request_body, stream=stream, headers=self.auth_headers
        )

        if response.status_code != 200:
            raise _http_error("Failed to generate chat completion", response)

        if stream:
            return _streaming_response(response)

        response_data = response.json()
        return response_data


class RESTfulAudioModelHandle(RESTfulModelHandle):
    def create_embedding(self, audio: bytes) -> "AudioEmbedding":
        """Create a speaker embedding from encoded audio bytes."""
        url = f"{self._base_url}/v1/audio/embeddings"
        files = [("file", ("file", audio, "application/octet-stream"))]
        response = self.session.post(
            url,
            data={"model": self._model_uid},
            files=files,
            headers=self.auth_headers,
        )
        if response.status_code != 200:
            raise RuntimeError(
                "Failed to create the audio embedding, "
                f"detail: {_get_error_string(response)}"
            )
        return response.json()

    def transcriptions(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: Optional[str] = "json",
        temperature: Optional[float] = 0,
        timestamp_granularities: Optional[List[str]] = None,
        **kwargs,
    ):
        """
        Transcribes audio into the input language.

        Parameters
        ----------

        audio: bytes
            The audio file object (not file name) to transcribe, in one of these formats: flac, mp3, mp4, mpeg,
            mpga, m4a, ogg, wav, or webm.
        language: Optional[str]
            The language of the input audio. Supplying the input language in ISO-639-1
            (https://en.wikipedia.org/wiki/List_of_ISO_639_language_codes) format will improve accuracy and latency.
        prompt: Optional[str]
            An optional text to guide the model's style or continue a previous audio segment.
            The prompt should match the audio language.
        response_format: Optional[str], defaults to json
            The format of the transcript output, in one of these options: json, text, srt, verbose_json, or vtt.
        temperature: Optional[float], defaults to 0
            The sampling temperature, between 0 and 1. Higher values like 0.8 will make the output more random,
            while lower values like 0.2 will make it more focused and deterministic.
            If set to 0, the model will use log probability to automatically increase the temperature
            until certain thresholds are hit.
        timestamp_granularities: Optional[List[str]], default is None.
            The timestamp granularities to populate for this transcription. response_format must be set verbose_json
            to use timestamp granularities. Either or both of these options are supported: word, or segment.
            Note: There is no additional latency for segment timestamps, but generating word timestamps incurs
            additional latency.

        Returns
        -------
            The transcribed text.
        """
        url = f"{self._base_url}/v1/audio/transcriptions"
        params = {
            "model": self._model_uid,
            "language": language,
            "prompt": prompt,
            "response_format": response_format,
            "temperature": temperature,
            "timestamp_granularities[]": timestamp_granularities,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        files.append(("file", ("file", audio, "application/octet-stream")))
        response = self.session.post(
            url, data=params, files=files, headers=self.auth_headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to transcribe the audio, detail: {_get_error_string(response)}"
            )

        if response_format in ("text", "srt", "vtt"):
            return response.text

        response_data = response.json()
        return response_data

    def translations(
        self,
        audio: bytes,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: Optional[str] = "json",
        temperature: Optional[float] = 0,
        timestamp_granularities: Optional[List[str]] = None,
    ):
        """
        Translates audio into English.

        Parameters
        ----------

        audio: bytes
            The audio file object (not file name) to transcribe, in one of these formats: flac, mp3, mp4, mpeg,
            mpga, m4a, ogg, wav, or webm.
        language: Optional[str]
            The language of the input audio. Supplying the input language in ISO-639-1
            (https://en.wikipedia.org/wiki/List_of_ISO_639_language_codes) format will improve accuracy and latency.
        prompt: Optional[str]
            An optional text to guide the model's style or continue a previous audio segment.
            The prompt should match the audio language.
        response_format: Optional[str], defaults to json
            The format of the transcript output, in one of these options: json, text, srt, verbose_json, or vtt.
        temperature: Optional[float], defaults to 0
            The sampling temperature, between 0 and 1. Higher values like 0.8 will make the output more random,
            while lower values like 0.2 will make it more focused and deterministic.
            If set to 0, the model will use log probability to automatically increase the temperature
            until certain thresholds are hit.
        timestamp_granularities: Optional[List[str]], default is None.
            The timestamp granularities to populate for this transcription. response_format must be set verbose_json
            to use timestamp granularities. Either or both of these options are supported: word, or segment.
            Note: There is no additional latency for segment timestamps, but generating word timestamps incurs
            additional latency.

        Returns
        -------
            The translated text.
        """
        url = f"{self._base_url}/v1/audio/translations"
        params = {
            "model": self._model_uid,
            "language": language,
            "prompt": prompt,
            "response_format": response_format,
            "temperature": temperature,
            "timestamp_granularities[]": timestamp_granularities,
        }
        files: List[Any] = []
        files.append(("file", ("file", audio, "application/octet-stream")))
        response = self.session.post(
            url, data=params, files=files, headers=self.auth_headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to translate the audio, detail: {_get_error_string(response)}"
            )

        if response_format in ("text", "srt", "vtt"):
            return response.text

        response_data = response.json()
        return response_data

    def speech(
        self,
        input: str,
        voice: str = "",
        response_format: str = "mp3",
        speed: float = 1.0,
        stream: bool = False,
        prompt_speech: Optional[bytes] = None,
        prompt_latent: Optional[bytes] = None,
        **kwargs,
    ):
        """
        Generates audio from the input text.

        Parameters
        ----------

        input: str
            The text to generate audio for. The maximum length is 4096 characters.
        voice: str
            The voice to use when generating the audio.
        response_format: str
            The format to audio in.
        speed: str
            The speed of the generated audio.
        stream: bool
            Use stream or not.
        prompt_speech: bytes
            The audio bytes to be provided to the model.
        prompt_latent: bytes
            The latent bytes to be provided to the model.

        Returns
        -------
        bytes
            The generated audio binary.
        """
        url = f"{self._base_url}/v1/audio/speech"
        params = {
            "model": self._model_uid,
            "input": input,
            "voice": voice,
            "response_format": response_format,
            "speed": speed,
            "stream": stream,
            "kwargs": json.dumps(kwargs),
        }
        files: List[Any] = []
        if prompt_speech:
            files.append(
                (
                    "prompt_speech",
                    ("prompt_speech", prompt_speech, "application/octet-stream"),
                )
            )
        if prompt_latent:
            files.append(
                (
                    "prompt_latent",
                    ("prompt_latent", prompt_latent, "application/octet-stream"),
                )
            )
        if files:
            response = self.session.post(
                url, data=params, files=files, headers=self.auth_headers, stream=stream
            )
        else:
            response = self.session.post(
                url, json=params, headers=self.auth_headers, stream=stream
            )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to speech the text, detail: {_get_error_string(response)}"
            )

        if stream:
            return _streaming_response(response, chunk_size=1024)

        return response.content


class RESTfulFlexibleModelHandle(RESTfulModelHandle):
    def infer(
        self,
        *args,
        **kwargs,
    ):
        """
        Call flexible model.

        Parameters
        ----------

        kwargs: dict
            The inference arguments.


        Returns
        -------
        bytes
            The inference result.
        """
        url = f"{self._base_url}/v1/flexible/infers"
        params = {
            "model": self._model_uid,
            "args": args,
        }
        params.update(kwargs)

        response = self.session.post(url, json=params, headers=self.auth_headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to predict, detail: {_get_error_string(response)}"
            )

        return response.json()


class Client:
    def __init__(self, base_url, api_key: Optional[str] = None):
        self.base_url = normalize_endpoint(base_url)
        self._headers: Dict[str, str] = {}
        self._cluster_authed = False
        self.session = requests.Session()
        self._check_cluster_authenticated()
        if api_key is not None and self._cluster_authed:
            self._headers["Authorization"] = f"Bearer {api_key}"

    def close(self):
        """
        Close the session.
        """
        if self.session:
            self.session.close()
            self.session = None

    def __del__(self):
        if self.session:
            self.close()

    def _set_token(self, token: Optional[str]):
        if not self._cluster_authed or token is None:
            return
        self._headers["Authorization"] = f"Bearer {token}"

    def _get_token(self) -> Optional[str]:
        return (
            str(self._headers["Authorization"]).replace("Bearer ", "")
            if "Authorization" in self._headers
            else None
        )

    def _check_cluster_authenticated(self):
        url = f"{self.base_url}/v1/cluster/auth"
        response = self.session.get(url)
        # compatible with old version of xinference
        if response.status_code == 404:
            self._cluster_authed = False
        else:
            if response.status_code != 200:
                # The server's JSON detail when there is one; otherwise only the
                # status, because str(HTTPError) includes the URL and any
                # credentials embedded in it.
                try:
                    detail = response.json()["detail"]
                except Exception:
                    detail = f"{response.status_code} {response.reason}".strip()
                raise RuntimeError(
                    f"Failed to get cluster information, detail: {detail}"
                )
            response_data = response.json()
            self._cluster_authed = bool(response_data["auth"])

    def vllm_models(self) -> Dict[str, Any]:
        url = f"{self.base_url}/v1/models/vllm-supported"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to fetch VLLM models. detail: {_get_error_string(response)}"
            )

        try:
            return response.json()
        except Exception as e:
            raise RuntimeError(f"Error parsing JSON response: {e}")

    def login(self, username: str, password: str):
        if not self._cluster_authed:
            return
        url = f"{self.base_url}/token"

        payload = {"username": username, "password": password}

        response = self.session.post(url, json=payload)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to login, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        # Only bearer token for now
        access_token = response_data["access_token"]
        self._headers["Authorization"] = f"Bearer {access_token}"

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        """
        Retrieve the model specifications from the Server.

        Returns
        -------
        Dict[str, Dict[str, Any]]
            The collection of model specifications with their names on the server.

        """

        url = f"{self.base_url}/v1/models"

        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise _http_error("Failed to list model", response)

        response_data = response.json()
        model_list = response_data["data"]
        return {item["id"]: item for item in model_list}

    def launch_model(
        self,
        model_name: str,
        model_type: str = "LLM",
        model_engine: Optional[str] = None,
        model_uid: Optional[str] = None,
        model_size_in_billions: Optional[Union[int, str, float]] = None,
        model_format: Optional[str] = None,
        quantization: Optional[str] = None,
        replica: int = 1,
        n_worker: int = 1,
        n_gpu: Optional[Union[int, str]] = "auto",
        peft_model_config: Optional[Dict] = None,
        request_limits: Optional[int] = None,
        worker_ip: Optional[str] = None,
        gpu_idx: Optional[Union[int, List[int]]] = None,
        replica_config: Optional[List[Dict]] = None,
        model_path: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        enable_virtual_env: Optional[bool] = None,
        virtual_env_packages: Optional[List[str]] = None,
        envs: Optional[Dict[str, str]] = None,
        virtual_env_find_links: Optional[List[str]] = None,
        **kwargs,
    ) -> str:
        """
        Launch the model based on the parameters on the server via RESTful APIs.

        Parameters
        ----------
        model_name: str
            The name of model.
        model_type: str
            type of model.
        model_engine: Optional[str]
            Specify the inference engine to use when launching the model.
        model_uid: str
            UID of model, auto generate a UUID if is None.
        model_size_in_billions: Optional[Union[int, str, float]]
            The size (in billions) of the model.
        model_format: Optional[str]
            The format of the model.
        quantization: Optional[str]
            The quantization of model.
        replica: Optional[int]
            The replica of model, default is 1.
        n_worker: int
            Number of workers to run.
        n_gpu: Optional[Union[int, str]],
            The number of GPUs used by the model, default is "auto". If n_worker>1, means number of GPUs per worker.
            ``n_gpu=None`` means cpu only, ``n_gpu=auto`` lets the system automatically determine the best number of GPUs to use.
        peft_model_config: Optional[Dict]
            - "lora_list": A List of PEFT (Parameter-Efficient Fine-Tuning) model and path.
            - "image_lora_load_kwargs": A Dict of lora load parameters for image model
            - "image_lora_fuse_kwargs": A Dict of lora fuse parameters for image model
        request_limits: Optional[int]
            The number of request limits for this model, default is None.
            ``request_limits=None`` means no limits for this model.
        worker_ip: Optional[str]
            Specify the worker ip where the model is located in a distributed scenario.
        gpu_idx: Optional[Union[int, List[int]]]
            Specify the GPU index where the model is located.
        replica_config: Optional[List[Dict]]
            Per-replica placement spec. Each item is ``{"replica_uid": str|None,
            "devices": [{"worker_ip": "ip:port", "n_gpu": int|"auto",
            "gpu_idx": [int]|None}]}``. When set, each replica is pinned to the
            given worker/GPU. Do not combine it with worker_ip/n_gpu/gpu_idx.
            An omitted replica_uid defaults to ``{model_uid}-{replica_index}``.
            ``devices`` length must be 1 (no cross-worker sharding per replica).
        model_path: Optional[str]
            Model path, if gguf format, should be the file path, otherwise, should be directory of the model.
        enable_thinking: Optional[bool]
            Enable or disable thinking mode for hybrid reasoning LLMs (e.g., Qwen3). None uses
            the model default.
        enable_virtual_env: Optional[bool]
            If enable virtual env.
        virtual_env_packages: Optional[List[str]]
            Packages to specify in virtual env, can be used to override builtin packages in virtual env.
        virtual_env_find_links: Optional[List[str]]
            Worker-local wheel directories to use when installing virtual env packages.
        envs: Optional[Dict[str, str]]
            Environment variables to pass when launching model.

        **kwargs:
            Any other parameters been specified. e.g. multimodal_projector for multimodal inference with the llama.cpp backend.

        Returns
        -------
        str
            The unique model_uid for the launched model.

        """

        url = f"{self.base_url}/v1/models"

        # convert float to int or string since the RESTful API does not accept float.
        if isinstance(model_size_in_billions, float):
            model_size_in_billions = convert_float_to_int_or_str(model_size_in_billions)

        payload = {
            "model_uid": model_uid,
            "model_name": model_name,
            "model_engine": model_engine,
            "peft_model_config": peft_model_config,
            "model_type": model_type,
            "model_size_in_billions": model_size_in_billions,
            "model_format": model_format,
            "quantization": quantization,
            "replica": replica,
            "n_worker": n_worker,
            "n_gpu": n_gpu,
            "request_limits": request_limits,
            "worker_ip": worker_ip,
            "gpu_idx": gpu_idx,
            "replica_config": replica_config,
            "model_path": model_path,
            "enable_thinking": enable_thinking,
            "enable_virtual_env": enable_virtual_env,
            "virtual_env_packages": virtual_env_packages,
            "virtual_env_find_links": virtual_env_find_links,
            "envs": envs,
        }

        wait_ready = kwargs.pop("wait_ready", True)

        for key, value in kwargs.items():
            payload[str(key)] = value

        if wait_ready:
            response = self.session.post(url, json=payload, headers=self._headers)
        else:
            response = self.session.post(
                url, json=payload, headers=self._headers, params={"wait_ready": False}
            )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to launch model, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data["model_uid"]

    def get_autostart_config(self) -> Dict:
        url = f"{self.base_url}/v1/autostart/models"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get autostart config, detail: {_get_error_string(response)}"
            )
        return response.json()

    def get_autostart_model_summary(self) -> Dict:
        url = f"{self.base_url}/v1/autostart/models/summary"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get autostart model summary, detail: {_get_error_string(response)}"
            )
        return response.json()

    def upsert_autostart_model(self, entry: Dict) -> Dict:
        url = f"{self.base_url}/v1/autostart/models"
        response = self.session.post(url, json=entry, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to upsert autostart model, detail: {_get_error_string(response)}"
            )
        return response.json()

    def remove_autostart_model(self, model_uid: str) -> Dict:
        url = f"{self.base_url}/v1/autostart/models/{quote(model_uid, safe='')}"
        response = self.session.delete(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to remove autostart model, detail: {_get_error_string(response)}"
            )
        return response.json()

    def reload_model(
        self,
        model_uid: str,
        model_config: Dict[str, Any],
        drain_timeout: float = 300,
        python_executable: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start an asynchronous parameter reload with the same model UID.

        Engine changes require weight retention enabled at launch (automatic
        on supported configurations, or ``enable_weight_cache=True``);
        a standalone ``reasoning_content`` update does not. Use
        ``get_model_reload_status`` to wait for ready/error after HTTP 202.
        """
        url = self.base_url + _model_instance_path(model_uid, "/reload")
        payload = {"model_config": model_config, "drain_timeout": drain_timeout}
        if python_executable is not None:
            payload["python_executable"] = python_executable
        response = self.session.post(
            url,
            json=payload,
            headers=self._headers,
        )
        if response.status_code != 202:
            raise RuntimeError(
                f"Failed to reload model, detail: {_get_error_string(response)}"
            )
        return response.json()

    def get_model_runtime_info(self, model_uid: str) -> Dict[str, Any]:
        """Return runtime_context_length (tokens, or None) and per-replica limits."""
        url = f"{self.base_url}/v1/models/{quote(model_uid, safe='')}/runtime"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get model runtime info, detail: {_get_error_string(response)}"
            )
        return response.json()

    def get_model_reload_status(self, model_uid: str) -> Dict[str, Any]:
        """Return the latest reload operation, including its stage and error."""
        url = self.base_url + _model_instance_path(model_uid, "/reload")
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get reload status, detail: {_get_error_string(response)}"
            )
        return response.json()

    def get_model_reload_config(self, model_uid: str) -> Dict[str, Any]:
        """Return editable parameters, their types and current explicit values."""
        url = self.base_url + _model_instance_path(model_uid, "/reload/config")
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get reload config, detail: {_get_error_string(response)}"
            )
        return response.json()

    def terminate_model(self, model_uid: str):
        """
        Terminate the specific model running on the server.

        Parameters
        ----------
        model_uid: str
            The unique id that identify the model we want.

        Raises
        ------
        RuntimeError
            Report failure to get the wanted model with given model_uid. Provide details of failure through error message.

        """

        url = f"{self.base_url}{_model_instance_path(model_uid)}"

        response = self.session.delete(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to terminate model, detail: {_get_error_string(response)}"
            )

    def add_model_replica(
        self,
        model_uid: str,
        replica_config: Optional[Union[dict, List[dict]]] = None,
        replica: int = 1,
        model_engine: Optional[str] = None,
        n_gpu: Optional[Union[int, str]] = None,
    ) -> dict:
        """Add one or more replicas to a running model (scale-up).

        Parameters
        ----------
        model_uid : str
            The UID of the running model to extend.
        replica_config : Optional[Union[dict, List[dict]]]
            Optional single-device placement config, e.g.::

                {
                  "replica_uid": "my-replica-label",
                  "devices": [
                    {"worker_ip": "192.168.1.100:9999", "gpu_idx": [0, 1]}
                  ]
                }

            Omit to let the supervisor auto-select a worker and GPU.
        replica : int
            Number of replicas to add, default is 1.
        model_engine : Optional[str]
            Override the model engine for the new replicas only.
        n_gpu : Optional[Union[int, str]]
            Override GPU usage for the new replicas. Use 0 for CPU or ``"auto"``.

        Returns
        -------
        dict
            A single-replica result, or ``{"replica": int, "replicas": list}``
            when more than one replica is requested.
        """
        url = self.base_url + _model_instance_path(model_uid, "/replicas")
        payload: Dict[str, Any] = {}
        if replica_config is not None:
            payload["replica_config"] = replica_config
        if replica != 1:
            payload["replica"] = replica
        if model_engine is not None:
            payload["model_engine"] = model_engine
        if n_gpu is not None:
            payload["n_gpu"] = n_gpu
        response = self.session.post(url, json=payload, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to add model replica, detail: {_get_error_string(response)}"
            )
        return response.json()

    def terminate_model_replica(self, model_uid: str, replica_id: int) -> int:
        """Terminate a specific replica of a running model."""

        url = self.base_url + _model_instance_path(model_uid, f"/replicas/{replica_id}")

        response = self.session.delete(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to terminate model replica, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data["remaining_replicas"]

    def get_launch_model_progress(self, model_uid: str) -> dict:
        """
        Get progress of the specific model.

        Parameters
        ----------
        model_uid: str
            The unique id that identify the model we want.

        Returns
        -------
        result: dict
            Result that contains progress.

        Raises
        ------
        RuntimeError
            Report failure to get the wanted model with given model_uid. Provide details of failure through error message.
        """
        url = f"{self.base_url}/v1/models/{quote(model_uid, safe='')}/progress"

        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Fail to get model launching progress, detail: {_get_error_string(response)}"
            )
        return response.json()

    def cancel_launch_model(self, model_uid: str):
        """
        Cancel launching model.

        Parameters
        ----------
        model_uid: str
            The unique id that identify the model we want.

        Raises
        ------
        RuntimeError
            Report failure to get the wanted model with given model_uid. Provide details of failure through error message.
        """
        url = self.base_url + _model_instance_path(model_uid, "/cancel")

        response = self.session.post(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Fail to cancel launching model, detail: {_get_error_string(response)}"
            )

    def get_instance_info(self, model_name: str, model_uid: str):
        url = f"{self.base_url}/v1/models/instances"
        response = self.session.get(
            url,
            headers=self._headers,
            params={"model_name": model_name, "model_uid": model_uid},
        )
        if response.status_code != 200:
            raise RuntimeError("Failed to get instance info")
        response_data = response.json()
        return response_data

    def _get_supervisor_internal_address(self):
        url = f"{self.base_url}/v1/address"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError("Failed to get supervisor internal address")
        response_data = response.json()
        return response_data

    def get_model(self, model_uid: str) -> RESTfulModelHandle:
        """
        Launch the model based on the parameters on the server via RESTful APIs.

        Parameters
        ----------
        model_uid: str
            The unique id that identify the model.

        Returns
        -------
        ModelHandle
            The corresponding Model Handler based on the Model specified in the uid:
              - :obj:`xinference.client.handlers.GenerateModelHandle` -> provide handle to basic generate Model. e.g. Baichuan.
              - :obj:`xinference.client.handlers.ChatModelHandle` -> provide handle to chat Model. e.g. Baichuan-chat.


        Raises
        ------
        RuntimeError
            Report failure to get the wanted model with given model_uid. Provide details of failure through error message.

        """

        url = f"{self.base_url}{_model_instance_path(model_uid)}"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise _http_error("Failed to get the model description", response)
        desc = response.json()

        if desc["model_type"] == "LLM":
            if "chat" in desc["model_ability"]:
                return RESTfulChatModelHandle(
                    model_uid, self.base_url, auth_headers=self._headers
                )
            elif "generate" in desc["model_ability"]:
                return RESTfulGenerateModelHandle(
                    model_uid, self.base_url, auth_headers=self._headers
                )
            elif "full_duplex" in desc["model_ability"]:
                return RESTfulDuplexModelHandle(
                    model_uid, self.base_url, auth_headers=self._headers
                )
            else:
                raise ValueError(f"Unrecognized model ability: {desc['model_ability']}")
        elif desc["model_type"] == "embedding":
            return RESTfulEmbeddingModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "image":
            return RESTfulImageModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "rerank":
            return RESTfulRerankModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "audio":
            return RESTfulAudioModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "video":
            return RESTfulVideoModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "decision":
            return RESTfulDecisionModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "world":
            return RESTfulWorldModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "3d":
            if "image_to_mesh" not in desc["model_ability"]:
                raise ValueError(f"Unrecognized model ability: {desc['model_ability']}")
            return RESTfulMeshModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        elif desc["model_type"] == "flexible":
            return RESTfulFlexibleModelHandle(
                model_uid, self.base_url, auth_headers=self._headers
            )
        else:
            raise ValueError(f"Unknown model type: {desc['model_type']}")

    def describe_model(self, model_uid: str):
        """
        Get model information via RESTful APIs.

        Parameters
        ----------
        model_uid: str
            The unique id that identify the model.

        Returns
        -------
        dict
            A dictionary containing the following keys:

            - "model_type": str
               the type of the model determined by its function, e.g. "LLM" (Large Language Model)
            - "model_name": str
               the name of the specific LLM model family
            - "model_lang": List[str]
               the languages supported by the LLM model
            - "model_ability": List[str]
               the ability or capabilities of the LLM model
            - "model_description": str
               a detailed description of the LLM model
            - "model_format": str
               the format specification of the LLM model
            - "model_size_in_billions": int
               the size of the LLM model in billions
            - "quantization": str
               the quantization applied to the model
            - "revision": str
               the revision number of the LLM model specification
            - "context_length": int
               the maximum text length the LLM model can accommodate (include all input & output)

        Raises
        ------
        RuntimeError
            Report failure to get the wanted model with given model_uid. Provide details of failure through error message.

        """

        url = f"{self.base_url}{_model_instance_path(model_uid)}"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise _http_error("Failed to get the model description", response)
        return response.json()

    def register_model(
        self,
        model_type: str,
        model: str,
        persist: bool,
        worker_ip: Optional[str] = None,
    ):
        """
        Register a custom model.

        Parameters
        ----------
        model_type: str
            The type of model.
        model: str
            The model definition. (refer to: https://inference.readthedocs.io/en/latest/models/custom.html)
        worker_ip: Optional[str]
            The IP address of the worker on which the model is running.
        persist: bool


        Raises
        ------
        RuntimeError
            Report failure to register the custom model. Provide details of failure through error message.
        """
        url = f"{self.base_url}/v1/model_registrations/{model_type}"
        request_body = {"model": model, "worker_ip": worker_ip, "persist": persist}
        response = self.session.post(url, json=request_body, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to register model, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def unregister_model(self, model_type: str, model_name: str):
        """
        Unregister a custom model.

        Parameters
        ----------
        model_type: str
            The type of model.
        model_name: str
            The name of the model

        Raises
        ------
        RuntimeError
            Report failure to unregister the custom model. Provide details of failure through error message.
        """
        url = f"{self.base_url}/v1/model_registrations/{model_type}/{model_name}"
        response = self.session.delete(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to unregister model, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def list_model_registrations(
        self, model_type: str, detailed: bool = False
    ) -> List[Dict[str, Any]]:
        """
        List models registered on the server.

        Parameters
        ----------
        model_type: str
            The type of the model.
        detailed: bool
            Whether to display detailed information.

        Returns
        -------
        List[Dict[str, Any]]
            The collection of registered models on the server.

        Raises
        ------
        RuntimeError
            Report failure to list model registration. Provide details of failure through error message.

        """
        url = f"{self.base_url}/v1/model_registrations/{model_type}?detailed={'true' if detailed else 'false'}"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to list model registration, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def list_cached_models(
        self, model_name: Optional[str] = None, worker_ip: Optional[str] = None
    ) -> List[Dict[Any, Any]]:
        """
        Get a list of cached models.
        Parameters
        ----------
        model_name: Optional[str]
            The name of model.
        worker_ip: Optional[str]
            Specify the worker ip where the model is located in a distributed scenario.

        Returns
        -------
        List[Dict[Any, Any]]
            The collection of cached models on the server.

        Raises
        ------
        RuntimeError
            Raised when the request fails, including the reason for the failure.
        """

        url = f"{self.base_url}/v1/cache/models"
        params = {
            "model_name": model_name,
            "worker_ip": worker_ip,
        }
        response = self.session.get(url, headers=self._headers, params=params)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to list cached model, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        response_data = response_data.get("list")
        return response_data

    def list_deletable_models(
        self, model_version: str, worker_ip: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get the cached models with the model path cached on the server.
        Parameters
        ----------
        model_version: str
            The version of the model.
        worker_ip: Optional[str]
            Specify the worker ip where the model is located in a distributed scenario.
        Returns
        -------
        Dict[str, Dict[str,str]]]
            Dictionary with keys "model_name" and values model_file_location.
        """
        url = f"{self.base_url}/v1/cache/models/files"
        params = {
            "model_version": model_version,
            "worker_ip": worker_ip,
        }
        response = self.session.get(url, headers=self._headers, params=params)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get paths by model name, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def confirm_and_remove_model(
        self, model_version: str, worker_ip: Optional[str] = None
    ) -> bool:
        """
        Remove the cached models with the model name cached on the server.
        Parameters
        ----------
        model_version: str
            The version of the model.
        worker_ip: Optional[str]
            Specify the worker ip where the model is located in a distributed scenario.
        Returns
        -------
        str
            The response of the server.
        """
        url = f"{self.base_url}/v1/cache/models"
        params = {
            "model_version": model_version,
            "worker_ip": worker_ip,
        }
        response = self.session.delete(url, headers=self._headers, params=params)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to remove cached models, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data.get("result", False)

    def get_model_registration(
        self, model_type: str, model_name: str
    ) -> Dict[str, Any]:
        """
        Get the model with the model type and model name registered on the server.

        Parameters
        ----------
        model_type: str
            The type of the model.

        model_name: str
            The name of the model.
        Returns
        -------
        List[Dict[str, Any]]
            The collection of registered models on the server.
        """
        url = f"{self.base_url}/v1/model_registrations/{model_type}/{model_name}"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get model registration, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def query_engine_by_model_name(
        self,
        model_name: str,
        model_type: Optional[str] = "LLM",
        enable_virtual_env: Optional[bool] = None,
    ):
        """
        Get the engine parameters with the model name registered on the server.

        Parameters
        ----------
        model_name: str
            The name of the model.
        model_type: str
            Model type, LLM by default.
        Returns
        -------
        Dict[str, List[Dict[str, Any]]]
            The supported engine parameters of registered models on the server.
        """
        if not model_type:
            url = f"{self.base_url}/v1/engines/{model_name}"
        else:
            url = f"{self.base_url}/v1/engines/{model_type}/{model_name}"
        params = {}
        if enable_virtual_env is not None:
            params["enable_virtual_env"] = str(enable_virtual_env).lower()
        response = self.session.get(url, headers=self._headers, params=params)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to query engine parameters by model name, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def abort_request(
        self, model_uid: str, request_id: str, block_duration: float = 30
    ):
        """
        Abort a request.
        Abort a submitted request. If the request is finished or not found, this method will be a no-op.
        Currently, this interface is only supported when batching is enabled for models on transformers backend.

        Parameters
        ----------
        model_uid: str
            Model uid.
        request_id: str
            Request id.
        block_duration: float
            The duration to make the request id abort. If set to 0, the abort_request will be immediate, which may
            prevent it from taking effect if it arrives before the request operation.
        Returns
        -------
        Dict
            Return empty dict.
        """
        url = self.base_url + _model_instance_path(
            model_uid, f"/requests/{quote(request_id, safe='')}/abort"
        )
        response = self.session.post(
            url, headers=self._headers, json={"block_duration": block_duration}
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to abort request, detail: {_get_error_string(response)}"
            )

        response_data = response.json()
        return response_data

    def get_workers_info(self):
        url = f"{self.base_url}/v1/workers"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get workers info, detail: {_get_error_string(response)}"
            )
        response_data = response.json()
        return response_data

    def check_component_update(
        self, component: str, worker_address: Optional[str] = None
    ) -> Dict[str, Any]:
        """Check the package source on the selected component's machine."""
        if component not in {"api", "supervisor", "worker"}:
            raise ValueError("Unknown component")
        if component == "worker":
            if not worker_address:
                raise ValueError("worker_address is required")
            path = f"workers/{quote(worker_address, safe='')}"
        else:
            path = component
        response = self.session.get(
            f"{self.base_url}/v1/{path}/updates", headers=self._headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to check updates: {_get_error_string(response)}"
            )
        return response.json()

    def relaunch_api(
        self,
        python_executable: Optional[str] = None,
        request_id: Optional[str] = None,
        *,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Replace the distributed API process while existing requests drain."""
        response = self.session.post(
            f"{self.base_url}/v1/api/relaunch",
            json={
                "python_executable": python_executable,
                "request_id": request_id,
                **({"version": version} if version is not None else {}),
            },
            headers=self._headers,
        )
        if response.status_code != 202:
            raise RuntimeError(f"Failed to relaunch API: {_get_error_string(response)}")
        return response.json()

    def get_api_relaunch(self, operation_id: str) -> Dict[str, Any]:
        response = self.session.get(
            f"{self.base_url}/v1/api-relaunches/{quote(operation_id, safe='')}",
            headers=self._headers,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get API relaunch: {_get_error_string(response)}"
            )
        return response.json()

    def list_api_relaunches(self) -> List[Dict[str, Any]]:
        response = self.session.get(
            f"{self.base_url}/v1/api-relaunches", headers=self._headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to list API relaunches: {_get_error_string(response)}"
            )
        return response.json()

    def relaunch_supervisor(
        self,
        python_executable: Optional[str] = None,
        request_id: Optional[str] = None,
        *,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Replace the distributed Supervisor process while models remain running."""
        response = self.session.post(
            f"{self.base_url}/v1/supervisor/relaunch",
            json={
                "python_executable": python_executable,
                "request_id": request_id,
                **({"version": version} if version is not None else {}),
            },
            headers=self._headers,
        )
        if response.status_code != 202:
            raise RuntimeError(
                f"Failed to relaunch Supervisor: {_get_error_string(response)}"
            )
        return response.json()

    def get_supervisor_relaunch(self, operation_id: str) -> Dict[str, Any]:
        response = self.session.get(
            f"{self.base_url}/v1/supervisor-relaunches/{quote(operation_id, safe='')}",
            headers=self._headers,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get Supervisor relaunch: {_get_error_string(response)}"
            )
        return response.json()

    def list_supervisor_relaunches(self) -> List[Dict[str, Any]]:
        response = self.session.get(
            f"{self.base_url}/v1/supervisor-relaunches", headers=self._headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to list Supervisor relaunches: {_get_error_string(response)}"
            )
        return response.json()

    def relaunch_worker(
        self,
        worker_address: str,
        python_executable: Optional[str] = None,
        request_id: Optional[str] = None,
        *,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Relaunch a Worker and return its asynchronous operation status."""
        response = self.session.post(
            f"{self.base_url}/v1/workers/{quote(worker_address, safe='')}/relaunch",
            json={
                "python_executable": python_executable,
                "request_id": request_id,
                **({"version": version} if version is not None else {}),
            },
            headers=self._headers,
        )
        if response.status_code != 202:
            raise RuntimeError(
                f"Failed to relaunch worker: {_get_error_string(response)}"
            )
        return response.json()

    def get_worker_relaunch(self, operation_id: str) -> Dict[str, Any]:
        response = self.session.get(
            f"{self.base_url}/v1/worker-relaunches/{quote(operation_id, safe='')}",
            headers=self._headers,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get worker relaunch: {_get_error_string(response)}"
            )
        return response.json()

    def list_worker_relaunches(self) -> List[Dict[str, Any]]:
        response = self.session.get(
            f"{self.base_url}/v1/worker-relaunches", headers=self._headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to list worker relaunches: {_get_error_string(response)}"
            )
        return response.json()

    def get_supervisor_info(self):
        url = f"{self.base_url}/v1/supervisor"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get supervisor info, detail: {_get_error_string(response)}"
            )
        response_json = response.json()
        return response_json

    def get_progress(self, request_id: str):
        url = f"{self.base_url}/v1/requests/{quote(request_id, safe='')}/progress"
        response = self.session.get(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to get progress, detail: {_get_error_string(response)}"
            )
        response_json = response.json()
        return response_json

    def abort_cluster(self):
        url = f"{self.base_url}/v1/clusters"
        response = self.session.delete(url, headers=self._headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to abort cluster, detail: {_get_error_string(response)}"
            )
        response_json = response.json()
        return response_json
