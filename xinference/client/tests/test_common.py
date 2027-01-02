from contextlib import AsyncExitStack, closing
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, call

import aiohttp
import pytest
import requests

from ..common import (
    async_streaming_response_iterator,
    is_http_url,
    streaming_response_iterator,
)
from ..restful.async_restful_client import AsyncClient, AsyncRESTfulEmbeddingModelHandle
from ..restful.restful_client import Client, RESTfulEmbeddingModelHandle

_ENDPOINTS = [
    ("http://localhost:9997", "http://localhost:9997"),
    ("http://localhost:9997/", "http://localhost:9997"),
    ("http://localhost:9997//", "http://localhost:9997"),
    ("http://localhost:9997/proxy/path", "http://localhost:9997/proxy/path"),
    ("http://localhost:9997/proxy/path/", "http://localhost:9997/proxy/path"),
    ("http://localhost:9997/proxy/path//", "http://localhost:9997/proxy/path"),
]


@pytest.mark.parametrize(
    "value, expected",
    [
        ("http://example.com/a.png", True),
        ("HTTPS://example.com/a.png", True),
        ("a.png", False),
        ("/tmp/a.png", False),
        ("C:\\images\\a.png", False),
        ("file:///tmp/a.png", False),
        ("ftp://example.com/a.png", False),
    ],
)
def test_is_http_url(value, expected):
    assert is_http_url(value) is expected


@pytest.mark.parametrize("endpoint, base_url", _ENDPOINTS)
def test_client_normalizes_endpoint(monkeypatch, endpoint, base_url):
    session = MagicMock()
    session.get.return_value.status_code = 200
    session.get.return_value.json.side_effect = [
        {"auth": True},
        {"model_type": "embedding"},
    ]
    session.post.return_value.status_code = 200
    monkeypatch.setattr(requests, "Session", lambda: session)
    headers = {"Authorization": "Bearer test-key"}

    with closing(Client(endpoint, api_key="test-key")) as client:
        session.get.assert_called_once_with(f"{base_url}/v1/cluster/auth")
        assert client.base_url == base_url
        assert client._cluster_authed is True
        with closing(client.get_model("model")) as handle:
            session.get.assert_called_with(
                f"{base_url}/v1/models/model", headers=headers
            )
            assert handle._base_url == base_url
            handle.create_embedding("hello")
            session.post.assert_called_once_with(
                f"{base_url}/v1/embeddings",
                json={"model": "model", "input": "hello"},
                headers=headers,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint, base_url", _ENDPOINTS)
async def test_async_client_normalizes_endpoint(monkeypatch, endpoint, base_url):
    auth = MagicMock(status=200)
    auth.json = AsyncMock(return_value={"auth": True})
    auth.wait_for_close = AsyncMock()
    response = MagicMock(status=200)
    response.json = AsyncMock(return_value={"model_type": "embedding"})
    response.wait_for_close = AsyncMock()
    get = AsyncMock(side_effect=[auth, response])
    post = AsyncMock(return_value=response)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    headers = {"Authorization": "Bearer test-key"}

    async with AsyncExitStack() as stack:
        client = AsyncClient(endpoint, api_key="test-key")
        stack.push_async_callback(client.close)
        assert client.base_url == base_url
        get.assert_not_called()  # the cluster is probed on the first request
        handle = await client.get_model("model")
        stack.push_async_callback(handle.close)
        assert get.await_args_list == [
            call(f"{base_url}/v1/cluster/auth"),
            call(f"{base_url}/v1/models/model", headers=headers),
        ]
        assert client._cluster_authed is True
        assert handle._base_url == base_url
        await handle.create_embedding("hello")
        post.assert_awaited_once_with(
            f"{base_url}/v1/embeddings",
            json={"model": "model", "input": "hello"},
            headers=headers,
        )


@pytest.mark.asyncio
async def test_embedding_clients_preserve_multi_vector_results(monkeypatch):
    inputs = ["query", {"image": "photo.jpg", "text": "caption"}]
    options = dict(
        input_type="query", mode="compressed", target_modality="image", dimensions=2
    )
    payload = {"model": "model", "input": inputs, **options}
    result = {
        "data": [
            {"index": 0, "embedding": [[0.0, 1.0]], "weights": [1.0]},
            {"index": 1, "embedding": [[1.0, 0.0], [0.0, 1.0]], "weights": [0.2, 0.8]},
        ]
    }
    endpoint = "http://localhost:9997"
    url = f"{endpoint}/v1/embeddings"

    sync_response = MagicMock(status_code=200)
    sync_response.json.return_value = result
    sync_post = MagicMock(return_value=sync_response)
    monkeypatch.setattr(requests.Session, "post", sync_post)
    with closing(RESTfulEmbeddingModelHandle("model", endpoint, {})) as handle:
        assert handle.create_embedding(inputs, **options) == result
        sync_post.assert_called_once_with(url, json=payload, headers={})

    async_response = MagicMock(status=200)
    async_response.json = AsyncMock(return_value=result)
    async_response.wait_for_close = AsyncMock()
    async_post = AsyncMock(return_value=async_response)
    monkeypatch.setattr(aiohttp.ClientSession, "post", async_post)
    async_handle = AsyncRESTfulEmbeddingModelHandle("model", endpoint, {})
    try:
        assert await async_handle.create_embedding(inputs, **options) == result
        async_post.assert_awaited_once_with(url, json=payload, headers={})
    finally:
        await async_handle.close()


class _FakeContent:
    def __init__(self, lines):
        self._lines = lines

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for line in self._lines:
            yield line


class _FakeResponse:
    def __init__(self, lines):
        self.content = _FakeContent(lines)
        self.released = False
        self.closed = False

    def release(self):
        self.released = True

    async def wait_for_close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_async_streaming_response_iterator_releases_response_on_close():
    response = _FakeResponse(
        [
            b'data: {"choices": [{"text": "first"}]}',
            b'data: {"choices": [{"text": "second"}]}',
        ]
    )
    stream = async_streaming_response_iterator(response)

    first = await anext(stream)
    await stream.aclose()

    assert first["choices"][0]["text"] == "first"
    assert response.released is True
    assert response.closed is True


def test_streaming_response_iterator_stops_at_done():
    lines = [
        b'data: {"choices": [{"text": "first"}]}',
        b"data: [DONE]",
        b'data: {"choices": [{"text": "after done"}]}',
    ]

    assert list(streaming_response_iterator(iter(lines))) == [
        {"choices": [{"text": "first"}]}
    ]


@pytest.mark.asyncio
async def test_async_streaming_response_iterator_stops_at_done():
    response = _FakeResponse(
        [
            b'data: {"choices": [{"text": "first"}]}',
            b"data: [DONE]",
            b'data: {"choices": [{"text": "after done"}]}',
        ]
    )

    result = [chunk async for chunk in async_streaming_response_iterator(response)]

    assert result == [{"choices": [{"text": "first"}]}]
    assert response.released is True
    assert response.closed is True


def test_streaming_response_iterator_accepts_initial_utf8_bom():
    # The event-stream format permits one UTF-8 BOM at the start of the stream.
    lines = iter([b'\xef\xbb\xbfdata: {"text": "first"}', b'data: {"text": "second"}'])
    assert list(streaming_response_iterator(lines)) == [
        {"text": "first"},
        {"text": "second"},
    ]


@pytest.mark.asyncio
async def test_async_streaming_response_iterator_accepts_initial_utf8_bom():
    response = _FakeResponse(
        [b'\xef\xbb\xbfdata: {"text": "first"}', b'data: {"text": "second"}']
    )
    assert [chunk async for chunk in async_streaming_response_iterator(response)] == [
        {"text": "first"},
        {"text": "second"},
    ]
    assert response.released is True
    assert response.closed is True


def test_streaming_response_iterator_skips_empty_data():
    lines = iter(
        [b"data:", b"", b'data: {"text": "first"}', b"data:  ", b"data: [DONE]"]
    )
    assert list(streaming_response_iterator(lines)) == [{"text": "first"}]


@pytest.mark.asyncio
async def test_async_streaming_response_iterator_skips_empty_data():
    response = _FakeResponse(
        [
            b"data:\r\n",
            b"\r\n",
            b'data: {"text": "first"}\r\n',
            b"data:  \r\n",
            b"data: [DONE]\r\n",
        ]
    )
    result = [chunk async for chunk in async_streaming_response_iterator(response)]
    assert result == [{"text": "first"}]
    assert response.released is True
    assert response.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_uid, abort_path",
    [
        ("chat", "/v1/models/chat/requests/job%237%3Fpart%2520/abort"),
        (
            "org/chat",
            "/v1/model-instances/requests/job%237%3Fpart%2520/abort?model_uid=org%2Fchat",
        ),
    ],
)
async def test_clients_quote_request_ids(monkeypatch, model_uid, abort_path):
    endpoint = "http://localhost:9997"
    request_id = "job#7?part%20"
    progress_url = f"{endpoint}/v1/requests/job%237%3Fpart%2520/progress"
    abort_url = endpoint + abort_path
    sync_response = MagicMock(status_code=200)
    sync_response.json.return_value = {"auth": False}
    sync_get = MagicMock(return_value=sync_response)
    sync_post = MagicMock(return_value=sync_response)
    monkeypatch.setattr(requests.Session, "get", sync_get)
    monkeypatch.setattr(requests.Session, "post", sync_post)
    with closing(Client(endpoint)) as client:
        client.get_progress(request_id)
        client.abort_request(model_uid, request_id)
        assert sync_get.call_args.args[0] == progress_url
        assert sync_post.call_args.args[0] == abort_url

    response = MagicMock(status=200)
    response.json = AsyncMock(return_value={"auth": False})
    response.wait_for_close = AsyncMock()
    get = AsyncMock(return_value=response)
    post = AsyncMock(return_value=response)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    async_client = AsyncClient(endpoint)
    try:
        await async_client.get_progress(request_id)
        await async_client.abort_request(model_uid, request_id)
        assert get.await_args.args[0] == progress_url
        assert post.await_args.args[0] == abort_url
    finally:
        await async_client.close()
