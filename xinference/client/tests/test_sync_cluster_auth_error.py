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
# CI: linux

import pytest
import requests

from xinference.client.restful.restful_client import Client


def _response(status: int, body: bytes, content_type: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.headers["Content-Type"] = content_type
    response.url = "http://user:secret@xinference.test/v1/cluster/auth"
    response.reason = "Bad Gateway" if status == 502 else "Error"
    return response


@pytest.mark.parametrize(
    "status,body,content_type,detail",
    [
        # a proxy or a plain-text error page in front of the server
        (502, b"<html>Bad Gateway</html>", "text/html", "502 Bad Gateway"),
        (403, b"Forbidden", "text/plain", "403 Error"),
        # a JSON error without "detail"
        (500, b'{"error": "boom"}', "application/json", "500 Error"),
        # the server's own error body
        (403, b'{"detail": "IP not allowed"}', "application/json", "IP not allowed"),
    ],
)
def test_cluster_auth_error_raises_runtime_error(
    monkeypatch, status, body, content_type, detail
):
    monkeypatch.setattr(
        requests.Session,
        "get",
        lambda self, url, **kwargs: _response(status, body, content_type),
    )
    with pytest.raises(RuntimeError, match="Failed to get cluster information") as info:
        Client("http://user:secret@xinference.test")
    assert detail in str(info.value)
    # credentials in the endpoint URL must not reach the error message
    assert "secret" not in str(info.value)
    assert "user:" not in str(info.value)
