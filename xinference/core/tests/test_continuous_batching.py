# Copyright 2022-2026 XProbe Inc.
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

import sys
import threading
import time

import pytest

from ...client.restful.restful_client import Client as RESTfulClient
from ...model.scheduler.core import AbortRequestMessage


class BaseThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self._ex = None

    def run_internal(self):
        super().run()

    def run(self):
        try:
            self.run_internal()
        except BaseException as e:
            self._ex = e

    def join(self, timeout=None):
        super().join(timeout)
        if self._ex is not None:
            raise self._ex


class InferenceThread(BaseThread):
    def __init__(self, prompt, generate_config, client, model):
        super().__init__()
        self._prompt = [{"role": "user", "content": prompt}]
        self._generate_config = generate_config
        self._client = client
        self._model = model
        self._ex = None

    @property
    def stream(self):
        return self._generate_config.get("stream", False)

    def run_internal(self):
        if self.stream:
            results = []
            for res in self._model.chat(
                self._prompt, generate_config=self._generate_config
            ):
                results.append(res)
            assert len(results) > 0
        else:
            res = self._model.chat(self._prompt, generate_config=self._generate_config)
            assert isinstance(res, dict)
            choices = res["choices"]
            assert isinstance(choices, list)
            choice = choices[0]["message"]
            assert isinstance(choice, dict)
            content = choice["content"]
            assert len(content) > 0


class InferenceThreadWithError(InferenceThread):
    def run_internal(self):
        if self.stream:
            with pytest.raises(Exception):
                for res in self._model.chat(
                    self._prompt, generate_config=self._generate_config
                ):
                    print(res)
        else:
            with pytest.raises(Exception):
                self._model.chat(self._prompt, generate_config=self._generate_config)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="does not run on windows github CI due to its terrible runtime",
)
def test_continuous_batching(setup):
    endpoint, _ = setup
    client = RESTfulClient(endpoint)

    # launch model using client
    model_uid_res = client.launch_model(
        model_engine="transformers",
        model_type="LLM",
        model_name="qwen2.5-instruct",
        quantization="none",
        model_format="pytorch",
        model_size_in_billions="0_5",
    )
    assert model_uid_res == "qwen2.5-instruct"

    model = client.get_model(model_uid_res)

    # test correct
    thread1 = InferenceThread("1+1=3正确吗？", {"stream": True}, client, model)
    thread2 = InferenceThread(
        "中国的首都是哪座城市？", {"stream": False}, client, model
    )
    thread1.start()
    thread2.start()
    thread1.join()
    thread2.join()

    # test error generate config
    messages = [{"role": "user", "content": "你好"}]
    with pytest.raises(RuntimeError):
        model.chat(messages, generate_config={"max_tokens": 99999999999999999})

    with pytest.raises(RuntimeError):
        model.chat(messages, generate_config={"stream_interval": 0})

    # test error with other correct requests
    thread1 = InferenceThread("1+1=3正确吗？", {"stream": True}, client, model)
    thread2 = InferenceThread(
        "中国的首都是哪座城市？", {"stream": False}, client, model
    )
    thread3 = InferenceThreadWithError(
        "猫和狗有什么区别？",
        {"stream": True, "max_tokens": 99999999999999},
        client,
        model,
    )
    thread4 = InferenceThreadWithError(
        "简介篮球的发展历史。", {"stream": False, "stream_interval": 0}, client, model
    )

    thread1.start()
    thread2.start()
    thread3.start()
    thread4.start()
    thread1.join()
    thread2.join()
    thread3.join()
    thread4.join()

    # Wait for an actual chunk so the original request is registered before
    # attempting a duplicate ID. A thread starting does not imply admission.
    stream = model.chat(
        [
            {
                "role": "user",
                "content": "请写一篇两百字左右的短文，介绍篮球运动的发展历史。",
            }
        ],
        generate_config={"stream": True, "request_id": "duplicate", "max_tokens": 512},
    )
    assert next(stream)["choices"]
    with pytest.raises(RuntimeError, match="Duplicate request id"):
        model.chat(messages, generate_config={"request_id": "duplicate"})
    assert list(stream)

    # The API blocks aborted IDs for 30 seconds. Keep the negative cases
    # independent of the live stream, even when the model does not exist.
    assert (
        client.abort_request(model_uid_res, "missing")["msg"]
        == AbortRequestMessage.NOT_FOUND.name
    )
    assert (
        client.abort_request("abcd", "unknown-model")["msg"]
        == AbortRequestMessage.NO_OP.name
    )

    prompt = "请写一篇两百字左右的短文，介绍猫和狗的区别。"
    stream = model.chat(
        [{"role": "user", "content": prompt}],
        generate_config={
            "stream": True,
            "request_id": "abort-stream",
            "max_tokens": 512,
        },
    )
    assert next(stream)["choices"][0]["finish_reason"] is None
    result = client.abort_request(model_uid_res, "abort-stream")
    assert result["msg"] == AbortRequestMessage.DONE.name
    # ModelActor._track_stream ends an explicitly aborted stream with EOF.
    # Buffered chunks can arrive, but a normal stop/length finish must not.
    for chunk in stream:
        assert all(choice["finish_reason"] is None for choice in chunk["choices"])

    # A non-streaming request has no first chunk to synchronize on. Probe
    # without installing an abort block before the request is registered.
    thread = InferenceThread(
        prompt, {"request_id": "abort-nonstream", "max_tokens": 512}, client, model
    )
    thread.start()
    deadline = time.monotonic() + 30
    while True:
        result = client.abort_request(
            model_uid_res, "abort-nonstream", block_duration=0
        )
        if result["msg"] != AbortRequestMessage.NOT_FOUND.name or not thread.is_alive():
            break
        assert time.monotonic() < deadline, "Request never reached the scheduler"
        time.sleep(0.05)
    assert result["msg"] == AbortRequestMessage.DONE.name
    with pytest.raises(RuntimeError):
        thread.join(timeout=30)

    # correctly terminate model
    client.terminate_model(model_uid_res)
