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
import os
import shlex
import sys

import aiohttp
import pytest
import requests

from .....client import Client
from .....core.utils import build_replica_model_uid
from ...llm_family import CustomLLMFamilyV2
from .. import core as strata_core
from ..core import StrataChatModel, _check_profile_devices, resolve_strata_profile

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Strata uses POSIX process supervision"
)

_REGISTRATION = {
    "version": 2,
    "model_name": "test-strata",
    "model_lang": ["en"],
    "model_ability": ["chat", "tools"],
    "model_specs": [
        {
            "model_format": "strata",
            "model_size_in_billions": 35,
            "quantization": "Q4",
            "strata_profile": "strata-test.json",
        }
    ],
}

_SERVER = r"""
import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["serve"])
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--host", choices=["127.0.0.1"], required=True)
parser.add_argument("--port", type=int, choices=[0], required=True)
parser.add_argument("--ready-file", type=Path, required=True)
parser.add_argument("--shutdown-timeout", type=int, required=True)
args = parser.parse_args()
profile = json.loads(args.profile.read_text())
mode = profile.get("mode")
key = os.environ["STRATA_API_KEY"]
assert os.environ["STRATA_EXIT_WITH_PARENT"] == "1"
if mode == "exit":
    raise SystemExit(17)
if mode == "timeout":
    time.sleep(120)

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.respond(200, {"status": "ok", "loaded": True, "api_key": True,
                           "model": "upstream-id", "max_context": 32768})

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer " + key:
            self.respond(401, {"error": {"message": "authentication required"}})
            return
        assert self.path == "/v1/chat/completions"
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["model"] == "strata-test-uid"
        assert "request_id" not in payload
        prompt = payload["messages"][-1]["content"]
        if prompt == "reject":
            self.respond(400, {"error": {"message": "bad Strata request"}})
            return
        usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5,
                 "prompt_tokens_details": {"cached_tokens": 2}}
        completion = {"id": "chatcmpl-test", "model": "upstream-id", "created": 1}
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for choices, final_usage in (
                ([{"index": 0, "delta": {"content": prompt}, "finish_reason": None}], None),
                ([{"index": 0, "delta": {}, "finish_reason": "stop"}], None),
                ([], usage),
            ):
                chunk = dict(completion, object="chat.completion.chunk", choices=choices, usage=final_usage)
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
                if prompt == "hold stream" and choices and choices[0]["delta"].get("content"):
                    release = args.profile.with_name("release-stream")
                    while not release.exists():
                        time.sleep(0.02)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.respond(200, dict(completion, object="chat.completion", usage=usage, choices=[
                {"index": 0, "message": {"role": "assistant", "content": prompt},
                 "finish_reason": "stop"}
            ]))

server = ThreadingHTTPServer((args.host, args.port), Handler)
record = {"schema_version": 1, "pid": os.getpid(), "bound_port": server.server_port,
          "bound_host": args.host, "api_state": "ready", "model_state": "ready"}
Path(profile["record"]).write_text(json.dumps(record))
args.ready_file.write_text(json.dumps(record))
server.serve_forever()
"""


@pytest.fixture
def strata_environment(tmp_path, monkeypatch):
    executable = tmp_path / "strata"
    server = tmp_path / "server.py"
    server.write_text(_SERVER, encoding="utf-8")
    executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(server))} "$@"\n',
        encoding="utf-8",
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("XINFERENCE_STRATA_PROFILE_DIR", str(tmp_path))
    record = tmp_path / "instance.json"
    profile = tmp_path / "strata-test.json"
    profile.write_text(
        json.dumps({"backend": "cpu", "record": str(record)}), encoding="utf-8"
    )
    return profile, record


def test_profile_resolution_rejects_symlink_outside_worker_directory(
    strata_environment,
):
    profile, _ = strata_environment
    assert resolve_strata_profile(profile.name) == profile.resolve()
    link = profile.parent / "outside.json"
    link.symlink_to(sys.executable)
    with pytest.raises(ValueError, match="not found"):
        resolve_strata_profile(link.name)


def test_strata_respects_worker_gpu_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    _check_profile_devices({"backend": "cuda", "gpu": [2, 3]})
    with pytest.raises(ValueError, match="allocated GPUs"):
        _check_profile_devices({"backend": "cuda", "gpu": 0})
    with pytest.raises(ValueError, match="allocated GPUs"):
        _check_profile_devices(
            {"backend": "cuda", "env": {"CUDA_VISIBLE_DEVICES": "0"}}
        )


@pytest.mark.parametrize(
    ("mode", "timeout", "error", "message"),
    [
        ("exit", 10, RuntimeError, "status 17"),
        ("timeout", 1, TimeoutError, "Timed out"),
    ],
)
def test_failed_strata_start_reaps_process(
    strata_environment, mode, timeout, error, message
):
    profile, _ = strata_environment
    profile.write_text(json.dumps({"backend": "cpu", "mode": mode}), encoding="utf-8")
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    model = StrataChatModel(
        "strata-test-uid-0", family, str(profile), {"strata_startup_timeout": timeout}
    )
    with pytest.raises(error, match=message):
        model.load()
    assert model._process is None
    assert model._url is None
    model.stop()


@pytest.mark.asyncio
async def test_strata_times_out_when_stream_stops_sending(
    strata_environment, monkeypatch
):
    profile, _ = strata_environment
    monkeypatch.setattr(strata_core, "_READ_TIMEOUT", 0.5)
    family = CustomLLMFamilyV2.parse_raw(json.dumps(_REGISTRATION))
    replica_uid = build_replica_model_uid("strata-test-uid", 0)
    model = StrataChatModel(replica_uid, family, str(profile), {})
    model.load()
    try:
        stream = await model.async_chat(
            [{"role": "user", "content": "hold stream"}], {"stream": True}
        )
        first_chunk = await anext(stream)
        assert first_chunk["choices"][0]["delta"]["content"] == "hold stream"
        with pytest.raises(aiohttp.ServerTimeoutError):
            await anext(stream)
    finally:
        model.stop()


def test_strata_rest_forwards_concurrent_streams(strata_environment, request):
    profile, _ = strata_environment
    endpoint, _ = request.getfixturevalue("setup_real_actor_pool")
    client = Client(endpoint)
    model_name = _REGISTRATION["model_name"]
    client.register_model("LLM", json.dumps(_REGISTRATION), persist=False)
    try:
        uid = client.launch_model(
            model_name=model_name,
            model_uid="strata-test-uid",
            model_engine="Strata",
            n_gpu=None,
        )
        url = f"{endpoint}/v1/chat/completions"
        body = {"model": uid, "stream": True}
        try:
            with requests.post(
                url,
                json={**body, "messages": [{"role": "user", "content": "hold stream"}]},
                stream=True,
                timeout=10,
            ) as first:
                first.raise_for_status()
                lines = first.iter_lines(chunk_size=1)
                try:
                    assert b"hold stream" in next(lines)
                    second = requests.post(
                        url,
                        json={
                            **body,
                            "messages": [{"role": "user", "content": "fast"}],
                        },
                        timeout=10,
                    )
                    second.raise_for_status()
                    second_lines = [
                        line
                        for line in second.iter_lines()
                        if line.startswith(b"data: ")
                    ]
                    second_chunk = json.loads(second_lines[0][6:])
                    assert second_chunk["choices"][0]["delta"]["content"] == "fast"
                    assert second_lines[-1] == b"data: [DONE]"
                finally:
                    profile.with_name("release-stream").touch()
                assert b"data: [DONE]" in list(lines)
        finally:
            client.terminate_model(uid)
    finally:
        client.unregister_model("LLM", model_name)


@pytest.mark.parametrize("builtin", [False, True], ids=["custom", "qwen4"])
def test_strata_rest_launch_chat_and_terminate(strata_environment, request, builtin):
    profile, record = strata_environment
    if builtin:
        for name in ("ud-q4_k_xl", "compact"):
            profile_config = json.loads(profile.read_text(encoding="utf-8"))
            profile_config["model_name"] = f"qwen4-35b-a3b-{name}"
            if name != "compact":
                profile_config["mode"] = "exit"
            profile.with_name(f"strata-qwen4-35b-a3b-{name}.json").write_text(
                json.dumps(profile_config), encoding="utf-8"
            )
    endpoint, _ = request.getfixturevalue("setup_real_actor_pool")
    client = Client(endpoint)
    model_name = "qwen4-35b-a3b" if builtin else _REGISTRATION["model_name"]
    if not builtin:
        client.register_model("LLM", json.dumps(_REGISTRATION), persist=False)
    try:
        engines = client.query_engine_by_model_name(model_name, enable_virtual_env=True)
        strata = engines["Strata"][0]
        assert strata["model_format"] == "strata"
        if builtin:
            assert strata["quantizations"] == ["UD-Q4_K_XL", "Compact"]
            assert all(
                spec["model_format"] != "strata"
                for engine, specs in engines.items()
                if engine != "Strata" and isinstance(specs, list)
                for spec in specs
            )
        model_uid = client.launch_model(
            model_name=model_name,
            model_uid="strata-test-uid",
            model_engine="Strata",
            quantization="Compact" if builtin else None,
            n_gpu=None,
        )
        try:
            assert "vision" not in client.describe_model(model_uid)["model_ability"]
            body = {
                "model": model_uid,
                "messages": [{"role": "user", "content": "hello"}],
            }
            url = f"{endpoint}/v1/chat/completions"
            response = requests.post(url, json=body, timeout=10)
            response.raise_for_status()
            assert response.json()["model"] == model_uid
            assert response.json()["choices"][0]["message"]["content"] == "hello"
            assert (
                response.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
            )

            with requests.post(
                url,
                json={
                    **body,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                stream=True,
                timeout=10,
            ) as stream:
                stream.raise_for_status()
                lines = [
                    line for line in stream.iter_lines() if line.startswith(b"data: ")
                ]
            assert lines[-1] == b"data: [DONE]"
            chunks = [json.loads(line[6:]) for line in lines[:-1]]
            assert all(chunk["model"] == model_uid for chunk in chunks)
            assert chunks[0]["choices"][0]["delta"]["content"] == "hello"
            assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 2

            body["messages"][0]["content"] = "reject"
            response = requests.post(url, json=body, timeout=10)
            assert response.status_code == 400
            assert "bad Strata request" in response.text
        finally:
            client.terminate_model(model_uid)
        owned = json.loads(record.read_text(encoding="utf-8"))
        with pytest.raises(ProcessLookupError):
            os.kill(owned["pid"], 0)
    finally:
        if not builtin:
            client.unregister_model("LLM", model_name)
