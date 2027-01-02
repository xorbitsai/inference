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
import asyncio
import json
import logging
import os.path
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import openai
import pytest
import requests
from fastapi import HTTPException
from packaging import version

from ...model.embedding import BUILTIN_EMBEDDING_MODELS


class _DummyRequest:
    def __init__(self, payload):
        self._payload = payload
        self.state = SimpleNamespace()

    async def json(self):
        return self._payload


@pytest.mark.asyncio
async def test_rerank_multimodal_inputs_pass_through(monkeypatch):
    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    api = RESTfulAPI("localhost", "localhost", 9997)
    supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)

    model = AsyncMock()
    model.uid = "test-reranker"
    model.rerank = AsyncMock(return_value="{}")
    supervisor.get_model = AsyncMock(return_value=model)

    query = {"image": "https://example.com/query.png"}
    documents = [
        {"text": "caption"},
        {"video": "https://example.com/document.mp4"},
    ]
    response = await api.rerank(
        _DummyRequest(
            {"model": "test-reranker", "query": query, "documents": documents}
        )
    )

    assert response.status_code == 200
    model.rerank.assert_awaited_once_with(
        documents,
        query,
        top_n=None,
        max_chunks_per_doc=None,
        return_documents=False,
        return_len=False,
    )


@pytest.mark.asyncio
@pytest.mark.platform_slow
async def test_restful_api(setup):
    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_restful_api",
        "model_engine": "llama.cpp",
        "model_name": "qwen1.5-chat",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_restful_api"

    # launch n_gpu error
    payload = {
        "model_uid": "test_restful_api",
        "model_name": "qwen1.5-chat",
        "quantization": "q4_0",
        "n_gpu": -1,
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 400

    # same model uid
    payload = {
        "model_uid": "test_restful_api",
        "model_name": "qwen1.5-chat",
        "quantization": "q4_0",
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 400

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 1

    # describe
    response = requests.get(f"{endpoint}/v1/models/test_restful_api")
    response_data = response.json()
    assert response_data["model_name"] == "qwen1.5-chat"
    assert response_data["replica"] == 1
    # the engine selected at launch is surfaced so the Web UI can display it
    assert response_data["model_engine"] == "llama.cpp"

    response = requests.delete(f"{endpoint}/v1/models/bogus")
    assert response.status_code == 400

    # generate
    url = f"{endpoint}/v1/completions"
    payload = {
        "model": model_uid_res,
        "prompt": "Once upon a time, there was a very old computer.",
    }
    response = requests.post(url, json=payload)
    response.raise_for_status()
    completion = response.json()
    assert "text" in completion["choices"][0]

    payload = {
        "model": "bogus",
        "prompt": "Once upon a time, there was a very old computer.",
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 404

    payload = {
        "prompt": "Once upon a time, there was a very old computer.",
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 422

    # chat without user messages
    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "system",
                "content": "<任务> 识别用户输入的技术术语。请用{XXX} -> {XXX}的格式展示翻译前后的技术术语对应关系。\n<输入文本>\n今天天气\n<示例>\nTransformer -> Transformer\nToken -> Token\nZero Shot -> 零样本\nFew Shot -> 少样本\n<专有名词>",
            }
        ],
        "stop": ["\n"],
    }
    response = requests.post(url, json=payload)
    completion = response.json()
    assert "content" in completion["choices"][0]["message"]

    # chat
    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi what can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        "stop": ["\n"],
    }
    response = requests.post(url, json=payload)
    completion = response.json()
    assert "content" in completion["choices"][0]["message"]

    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi what can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 422

    payload = {
        "model": "bogus",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi what can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 404

    # allow duplicate system messages
    payload = {
        "model": model_uid_res,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "system", "content": "You are not a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi what can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
    }
    response = requests.post(url, json=payload)
    completion = response.json()
    assert "content" in completion["choices"][0]["message"]

    # allow the first message is not system message.
    payload = {
        "model": model_uid_res,
        "messages": [
            {"role": "user", "content": "Hello!"},
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "assistant", "content": "Hi what can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
    }
    response = requests.post(url, json=payload)
    completion = response.json()
    assert "content" in completion["choices"][0]["message"]

    # delete
    url = f"{endpoint}/v1/models/test_restful_api"
    response = requests.delete(url)

    # list
    response = requests.get(f"{endpoint}/v1/models")
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # delete again
    url = f"{endpoint}/v1/models/test_restful_api"
    response = requests.delete(url)
    assert response.status_code == 400

    # list model registration

    url = f"{endpoint}/v1/model_registrations/LLM"

    response = requests.get(url)

    assert response.status_code == 200
    model_regs = response.json()
    assert len(model_regs) > 0
    for model_reg in model_regs:
        assert model_reg["is_builtin"]

    # register_model

    model = """{
  "version": 2,
  "context_length":2048,
  "model_name": "custom_model",
  "model_lang": [
    "en", "zh"
  ],
  "model_ability": [
    "embed",
    "chat"
  ],
  "model_family": "other",
  "model_specs": [
    {
      "model_format": "pytorch",
      "model_size_in_billions": 7,
      "quantization": "none",
      "model_id": "ziqingyang/chinese-alpaca-2-7b"
    }
  ],
  "prompt_style": {
    "style_name": "ADD_COLON_SINGLE",
    "system_prompt": "Below is an instruction that describes a task. Write a response that appropriately completes the request.",
    "roles": [
      "Instruction",
      "Response"
    ],
    "intra_message_sep": "\\n\\n### "
  }
}"""

    url = f"{endpoint}/v1/model_registrations/LLM"

    payload = {"model": model, "persist": False}

    response = requests.post(url, json=payload)
    assert response.status_code == 200

    # check model version info after registration
    url = f"{endpoint}/v1/models/LLM/custom_model/versions"
    response = requests.get(url)
    version_infos = response.json()
    assert len(version_infos) == 1

    url = f"{endpoint}/v1/model_registrations/LLM"

    response = requests.get(url)

    assert response.status_code == 200
    new_model_regs = response.json()
    assert len(new_model_regs) == len(model_regs) + 1

    # get_model_registrations
    url = f"{endpoint}/v1/model_registrations/LLM/custom_model"
    response = requests.get(url, json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "custom_model" in data["model_name"]

    # unregister_model
    url = f"{endpoint}/v1/model_registrations/LLM/custom_model"

    response = requests.delete(url, json=payload)
    assert response.status_code == 200

    # check model version info after unregister
    url = f"{endpoint}/v1/models/LLM/custom_model/versions"
    response = requests.get(url)
    version_infos = response.json()
    assert len(version_infos) == 0

    url = f"{endpoint}/v1/model_registrations/LLM"

    response = requests.get(url)
    assert response.status_code == 200
    new_model_regs = response.json()
    assert len(new_model_regs) == len(model_regs)
    custom_model_reg = None
    for model_reg in new_model_regs:
        if model_reg["model_name"] == "custom_model":
            custom_model_reg = model_reg
    assert custom_model_reg is None


@pytest.mark.platform_slow
def test_restful_api_for_embedding(setup):
    model_name = "gte-base"
    # BUILTIN_EMBEDDING_MODELS stores a list of model families for each model name
    model_spec_list = BUILTIN_EMBEDDING_MODELS[model_name]
    # Use the first (latest) model family from the list
    model_spec = model_spec_list[0] if model_spec_list else None

    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_embedding",
        "model_name": model_name,
        "model_type": "embedding",
        # This API test also runs in the non-GPU macOS matrix.
        "device": "cpu",
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_embedding"

    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 1

    # describe: even without an explicitly selected engine, the default engine
    # actually used at load time is surfaced (so the Web UI shows it, not a dash)
    response = requests.get(f"{endpoint}/v1/models/test_embedding")
    response_data = response.json()
    assert response_data["model_engine"] == "sentence_transformers"

    # test embedding
    url = f"{endpoint}/v1/embeddings"
    payload = {
        "model": "test_embedding",
        "input": "The food was delicious and the waiter...",
    }
    response = requests.post(url, json=payload)
    embedding_res = response.json()

    assert response.status_code == 200, embedding_res
    assert "embedding" in embedding_res["data"][0]
    assert len(embedding_res["data"][0]["embedding"]) == model_spec.dimensions
    assert "model_replica" in embedding_res
    assert embedding_res["model_replica"] is not None
    assert embedding_res["model"] == payload["model"]

    # test multiple
    payload = {
        "model": "test_embedding",
        "input": [
            "The food was delicious and the waiter...",
            "how to implement quick sort in python?",
            "Beijing",
            "sorting algorithms",
        ],
    }
    response = requests.post(url, json=payload)
    embedding_res = response.json()

    assert len(embedding_res["data"]) == 4
    for data in embedding_res["data"]:
        assert len(data["embedding"]) == model_spec.dimensions

    # delete model
    url = f"{endpoint}/v1/models/test_embedding"
    response = requests.delete(url)
    assert response.status_code == 200

    response = requests.get(f"{endpoint}/v1/models")
    response_data = response.json()
    assert len(response_data["data"]) == 0


def _check_invalid_tool_calls(endpoint, model_uid_res):
    import openai

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_exchange_rate",
                "description": "Get the exchange rate between two currencies",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base_currency": {
                            "type": "string",
                            "description": "The currency to convert from",
                        },
                        "target_currency": {
                            "type": "string",
                            "description": "The currency to convert to",
                        },
                    },
                    "required": ["base_currency", "target_currency"],
                },
            },
        }
    ]

    completion = client.chat.completions.create(
        model=model_uid_res,
        messages=[
            {
                "content": "Can you book a flight for me from New York to London?",
                "role": "user",
            }
        ],
        tools=tools,
        max_tokens=200,
        temperature=0.1,
    )
    assert "stop" == completion.choices[0].finish_reason
    assert completion.choices[0].message.content
    assert len(completion.choices[0].message.tool_calls) == 0


@pytest.mark.parametrize(
    "model_format, quantization",
    [("pytorch", None)],
)
@pytest.mark.skip(reason="Cost too many resources.")
def test_restful_api_for_tool_calls(setup, model_format, quantization):
    model_name = "glm4-chat"

    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_tool",
        "model_engine": "transformers",
        "model_name": model_name,
        "model_size_in_billions": 9,
        "model_format": model_format,
        "quantization": quantization,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    assert "model_uid" in response_data, response_data
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_tool"

    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 1

    # tool
    tools = [
        {
            "type": "function",
            "function": {
                "name": "track_a_long_function_name_to_test",
                "description": "追踪指定股票的实时价格",
                "parameters": {
                    "type": "object",
                    "properties": {"symbol": {"description": "需要追踪的股票代码"}},
                    "required": ["symbol"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "text-to-speech",
                "description": "将文本转换为语音",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"description": "需要转换成语音的文本"},
                        "voice": {"description": "要使用的语音类型（男声、女声等）"},
                        "speed": {"description": "语音的速度（快、中等、慢等）"},
                    },
                    "required": ["text"],
                },
            },
        },
    ]
    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {"role": "user", "content": "帮我查询股票10111的价格"},
        ],
        "tools": tools,
        "stop": ["\n"],
    }
    response = requests.post(url, json=payload)
    completion = response.json()

    assert "content" in completion["choices"][0]["message"]
    assert "tool_calls" == completion["choices"][0]["finish_reason"]
    assert (
        "track_a_long_function_name_to_test"
        == completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    arg = json.loads(arguments)
    assert arg == {"symbol": "10111"}

    # Restful client
    from ...client import RESTfulClient

    client = RESTfulClient(endpoint)
    model = client.get_model(model_uid_res)
    messages = [{"role": "user", "content": "帮我查询股票10111的价格"}]
    completion = model.chat(messages, tools=tools)
    assert "content" in completion["choices"][0]["message"]
    assert "tool_calls" == completion["choices"][0]["finish_reason"]
    assert (
        "track_a_long_function_name_to_test"
        == completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    arg = json.loads(arguments)
    assert arg == {"symbol": "10111"}

    # openai client
    import openai

    async def test_stream():
        async_client = openai.AsyncClient(
            api_key="not empty", base_url=f"{endpoint}/v1"
        )
        chunks = []
        async_completion = async_client.chat.completions.create(
            model=model_uid_res,
            messages=[{"role": "user", "content": "帮我查询股票10111的价格"}],
            tools=tools,
            stream=True,
        )
        async for chunk in await async_completion:
            chunks.append(chunk)
        assert len(chunks) == 2
        assert (
            chunks[1].choices[0].delta.tool_calls[0].function.name
            == "track_a_long_function_name_to_test"
        )
        arguments = chunks[1].choices[0].delta.tool_calls[0].function.arguments
        arg = json.loads(arguments)
        assert arg == {"symbol": "10111"}

    asyncio.run(test_stream())

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    completion = client.chat.completions.create(
        model=model_uid_res,
        messages=[{"role": "user", "content": "帮我查询股票10111的价格"}],
        tools=tools,
    )
    assert "tool_calls" == completion.choices[0].finish_reason
    assert (
        "track_a_long_function_name_to_test"
        == completion.choices[0].message.tool_calls[0].function.name
    )
    arguments = completion.choices[0].message.tool_calls[0].function.arguments
    arg = json.loads(arguments)
    assert arg == {"symbol": "10111"}

    assistant_message = completion.choices[0].message.model_dump()
    messages = [
        {"role": "user", "content": "帮我查询股票10111的价格"},
        assistant_message,
        {
            "role": "tool",
            "tool_call_id": assistant_message["tool_calls"][0]["id"],
            "name": assistant_message["tool_calls"][0]["function"]["name"],
            "content": str({"symbol": "10111", "price": 12345}),
        },
    ]

    # When kwargs is {}, the glm4-chat does not observe the output tool calls,
    # so the test will fail.
    for kwargs in [{"tools": tools}, {}]:
        completion = client.chat.completions.create(
            model=model_uid_res, messages=messages, **kwargs
        )
        assert completion.choices
        assert completion.choices[0].finish_reason == "stop"
        if kwargs:
            assert "10111" in completion.choices[0].message.content
            assert "12345" in completion.choices[0].message.content

    _check_invalid_tool_calls(endpoint, model_uid_res)


@pytest.mark.parametrize(
    "model_format, quantization",
    [("pytorch", None)],
)
@pytest.mark.skip(reason="Cost too many resources.")
def test_restful_api_for_llama3_tool_calls(setup, model_format, quantization):
    model_name = "llama-3.1-instruct"

    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_tool",
        "model_engine": "transformers",
        "model_name": model_name,
        "model_size_in_billions": 8,
        "model_format": model_format,
        "quantization": quantization,
        "download_hub": "huggingface",
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    assert "model_uid" in response_data, response_data
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_tool"

    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 1

    # tool
    tools = [
        {
            "type": "function",
            "function": {
                "name": "track_a_long_function_name_to_test",
                "description": "追踪指定股票的实时价格",
                "parameters": {
                    "type": "object",
                    "properties": {"symbol": {"description": "需要追踪的股票代码"}},
                    "required": ["symbol"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "text-to-speech",
                "description": "将文本转换为语音",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"description": "需要转换成语音的文本"},
                        "voice": {"description": "要使用的语音类型（男声、女声等）"},
                        "speed": {"description": "语音的速度（快、中等、慢等）"},
                    },
                    "required": ["text"],
                },
            },
        },
    ]
    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {"role": "user", "content": "帮我查询股票10111的价格"},
        ],
        "tools": tools,
    }
    response = requests.post(url, json=payload)
    completion = response.json()

    assert "content" in completion["choices"][0]["message"]
    assert "tool_calls" == completion["choices"][0]["finish_reason"]
    assert (
        "track_a_long_function_name_to_test"
        == completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    arg = json.loads(arguments)
    assert arg == {"symbol": "10111"}


@pytest.mark.parametrize(
    "model_format, quantization", [("ggufv2", "Q4_K_S"), ("pytorch", None)]
)
@pytest.mark.skip(reason="Cost too many resources.")
def test_restful_api_for_gorilla_openfunctions_tool_calls(
    setup, model_format, quantization
):
    model_name = "gorilla-openfunctions-v1"

    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_tool",
        "model_name": model_name,
        "model_size_in_billions": 7,
        "model_format": model_format,
        "quantization": quantization,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_tool"

    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 1

    # tool
    tools = [
        {
            "type": "function",
            "function": {
                "name": "uber_ride",
                "description": "Find suitable ride for customers given the location, "
                "type of ride, and the amount of time the customer is "
                "willing to wait as parameters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "loc": {
                            "type": "int",
                            "description": "Location of the starting place of the Uber ride",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["plus", "comfort", "black"],
                            "description": "Types of Uber ride user is ordering",
                        },
                        "time": {
                            "type": "int",
                            "description": "The amount of time in minutes the customer is willing to wait",
                        },
                    },
                },
            },
        }
    ]
    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "user",
                "content": 'Call me an Uber ride type "Plus" in Berkeley at zipcode 94704 in 10 minutes',
            },
        ],
        "tools": tools,
        "stop": ["\n"],
        "max_tokens": 200,
        "temperature": 0,
    }
    response = requests.post(url, json=payload)
    completion = response.json()

    assert "content" in completion["choices"][0]["message"]
    assert "tool_calls" == completion["choices"][0]["finish_reason"]
    assert (
        "uber_ride"
        == completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    arg = json.loads(arguments)
    assert arg == {"loc": 94704, "time": 10, "type": "plus"}

    _check_invalid_tool_calls(endpoint, model_uid_res)


@pytest.mark.parametrize(
    "model_format, quantization",
    [
        ("pytorch", None),
        ("ggufv2", "Q4_K_M"),
    ],
)
@pytest.mark.skip(reason="Cost too many resources.")
def test_restful_api_for_qwen_tool_calls(setup, model_format, quantization):
    model_name = "qwen1.5-chat"

    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_tool",
        "model_name": model_name,
        "model_engine": "transformers",
        "model_size_in_billions": 7,
        "model_format": model_format,
        "quantization": quantization,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_tool"

    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 1

    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "user",
                "content": "谁是周杰伦？",
            },
        ],
        "tools": [],
        "max_tokens": 2048,
        "temperature": 0,
    }
    response = requests.post(url, json=payload)
    completion = response.json()
    assert "stop" == completion["choices"][0]["finish_reason"]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "google_search",
                "description": "谷歌搜索是一个通用搜索引擎，搜索周杰伦。",
                "parameters": {},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "image_gen",
                "description": "文生图是一个AI绘画（图像生成）服务，画个周杰伦。",
            },
        },
    ]

    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "user",
                "content": "谁是周杰伦？",
            },
        ],
        "tools": tools,
        "max_tokens": 2048,
        "temperature": 0,
    }
    response = requests.post(url, json=payload)
    completion = response.json()
    assert "content" in completion["choices"][0]["message"]
    assert "tool_calls" == completion["choices"][0]["finish_reason"]
    assert (
        "google_search"
        == completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    assert json.loads(arguments)
    assert completion["usage"]
    assert completion["usage"]["prompt_tokens"] != -1

    # tool
    tools = [
        {
            "type": "function",
            "function": {
                "name": "google_search",
                "description": "谷歌搜索是一个通用搜索引擎，可用于访问互联网、查询百科知识、了解时事新闻等。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "search_query": {
                            "type": "string",
                            "description": "搜索关键词或短语",
                        },
                    },
                    "required": ["search_query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "image_gen",
                "description": "文生图是一个AI绘画（图像生成）服务，输入文本描述，返回根据文本作画得到的图片的URL。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "英文关键词，描述了希望图像具有什么内容",
                        },
                    },
                    "required": ["prompt"],
                },
            },
        },
    ]
    url = f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "user",
                "content": "谁是周杰伦？",
            },
        ],
        "tools": tools,
        "max_tokens": 2048,
        "temperature": 0,
    }
    response = requests.post(url, json=payload)
    completion = response.json()

    assert "content" in completion["choices"][0]["message"]
    assert "tool_calls" == completion["choices"][0]["finish_reason"]
    assert (
        "google_search"
        == completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    arg = json.loads(arguments)
    assert arg == {"search_query": "周杰伦"}

    # Check tool message.
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "user",
                "content": "谁是周杰伦？",
            },
            completion["choices"][0]["message"],
            {
                "role": "tool",
                "content": "Jay Chou is a Taiwanese singer, songwriter, record producer, rapper, actor, television personality, and businessman.",
            },
        ],
        "tools": tools,
        "max_tokens": 2048,
        "temperature": 0,
    }
    response = requests.post(url, json=payload)
    completion2 = response.json()
    assert "stop" == completion2["choices"][0]["finish_reason"]
    assert "周杰伦" in completion2["choices"][0]["message"]["content"]
    # The content varies between gguf and torch model.
    # assert "歌" in completion2["choices"][0]["message"]["content"]

    # Check continue tool call.
    payload = {
        "model": model_uid_res,
        "messages": [
            {
                "role": "user",
                "content": "谁是周杰伦？",
            },
            completion["choices"][0]["message"],
            {
                "role": "tool",
                "content": "Jay Chou is a Taiwanese singer, songwriter, record producer, rapper, actor, television personality, and businessman.",
            },
            completion2["choices"][0]["message"],
            {"role": "user", "content": "画一个他的卡通形象出来"},
        ],
        "tools": tools,
        "max_tokens": 2048,
        "temperature": 0,
    }
    response = requests.post(url, json=payload)
    completion3 = response.json()
    assert "tool_calls" == completion3["choices"][0]["finish_reason"]
    assert (
        "image_gen"
        == completion3["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    )
    arguments = completion3["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]
    arg = json.loads(arguments)
    assert "Jay Chou" in arg["prompt"]

    # Qwen 1.5 4B can't pass the false tool call check.
    # _check_invalid_tool_calls(endpoint, model_uid_res)


@pytest.mark.platform_slow
def test_restful_api_with_request_limits(setup):
    model_name = "gte-base"

    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # test embedding
    # launch
    payload = {
        "model_uid": "test_embedding",
        "model_name": model_name,
        "model_type": "embedding",
        "request_limits": 0,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_embedding"

    # test embedding
    url = f"{endpoint}/v1/embeddings"
    payload = {
        "model": "test_embedding",
        "input": "The food was delicious and the waiter...",
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 429
    assert "Rate limit reached" in response.json()["detail"]

    # delete model
    url = f"{endpoint}/v1/models/test_embedding"
    response = requests.delete(url)
    assert response.status_code == 200

    # test llm
    url = f"{endpoint}/v1/models"
    payload = {
        "model_uid": "test_restful_api",
        "model_engine": "llama.cpp",
        "model_name": "qwen1.5-chat",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
        "request_limits": 0,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_restful_api"

    # generate
    url = f"{endpoint}/v1/completions"
    payload = {
        "model": model_uid_res,
        "prompt": "Once upon a time, there was a very old computer.",
    }
    response = requests.post(url, json=payload)
    assert response.status_code == 429
    assert "Rate limit reached" in response.json()["detail"]


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.platform == "win32", reason="Window CI hangs after run this case."
)
@pytest.mark.platform_slow
async def test_openai(setup):
    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_restful_api",
        "model_engine": "llama.cpp",
        "model_name": "qwen1.5-chat",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
        "n_ctx": 128,
        "n_parallel": 1,
        "use_mmap": True,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_restful_api"

    # chat
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi what can I help you?"},
        {"role": "user", "content": "What is the capital of France?"},
    ]

    result = []
    if version.parse(openai.__version__) < version.parse("1.0"):
        openai.api_key = ""
        openai.api_base = f"{endpoint}/v1"
        openai_chat_completion = openai.ChatCompletion.acreate
        stream_chunk_type_name = "OpenAIObject"
        response_type_name = "OpenAIObject"
    else:
        client = openai.AsyncClient(api_key="not empty", base_url=f"{endpoint}/v1")
        openai_chat_completion = client.chat.completions.create
        stream_chunk_type_name = "ChatCompletionChunk"
        response_type_name = "ChatCompletion"
    async for chunk in await openai_chat_completion(
        messages=messages, stream=True, model=model_uid_res, max_tokens=None
    ):
        if not hasattr(chunk, "choices") or len(chunk.choices) == 0:
            continue
        result.append(chunk)
    assert result
    assert type(result[0]).__name__ == stream_chunk_type_name

    result = await openai_chat_completion(
        messages=messages, stream=False, model=model_uid_res
    )

    assert result
    assert type(result).__name__ == response_type_name


@pytest.mark.platform_slow
def test_lang_chain(setup):
    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    # list
    response = requests.get(url)
    response_data = response.json()
    assert len(response_data["data"]) == 0

    # launch
    payload = {
        "model_uid": "test_restful_api",
        "model_engine": "llama.cpp",
        "model_name": "qwen1.5-chat",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_restful_api"

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_core.prompts import (
        ChatPromptTemplate,
        HumanMessagePromptTemplate,
        SystemMessagePromptTemplate,
    )
    from langchain_openai import ChatOpenAI

    inference_server_url = f"{endpoint}/v1"

    chat = ChatOpenAI(
        model=model_uid_res,
        openai_api_key="EMPTY",
        openai_api_base=inference_server_url,
        max_tokens=5,
        temperature=0,
    )

    messages = [
        SystemMessage(
            content="You are a helpful assistant that translates English to Italian."
        ),
        HumanMessage(
            content="Translate the following sentence from English to Italian: I love programming."
        ),
    ]
    r = chat.invoke(messages)
    assert type(r) == AIMessage
    assert r.content

    template = "You are a helpful assistant that translates {input_language} to {output_language}."
    system_message_prompt = SystemMessagePromptTemplate.from_template(template)
    human_template = "{text}"
    human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

    chat_prompt = ChatPromptTemplate.from_messages(
        [system_message_prompt, human_message_prompt]
    )

    # get a chat completion from the formatted messages
    r = chat.invoke(
        chat_prompt.format_prompt(
            input_language="English",
            output_language="Italian",
            text="I love programming.",
        ).to_messages()
    )
    assert type(r) == AIMessage
    assert r.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            {
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": False,
            },
            False,
        ),
        (
            {
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"enable_thinking": True},
            },
            True,
        ),
    ],
)
async def test_chat_completion_enable_thinking_injected(monkeypatch, payload, expected):
    from ...api.restful_api import RESTfulAPI

    # This test exercises request-body handling, not auth; advanced auth
    # defaults to on, so disable it to keep the dummy request unauthenticated.
    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")

    api = RESTfulAPI("localhost", "localhost", 9997)
    mock_supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)

    model = AsyncMock()
    model.uid = b"test-rep0"
    model.chat = AsyncMock(return_value="{}")
    mock_supervisor.get_model = AsyncMock(return_value=model)
    mock_supervisor.describe_model = AsyncMock(return_value={"model_family": "qwen3"})
    mock_supervisor.resolve_token_router_runtime = AsyncMock(return_value=None)

    response = await api.create_chat_completion(_DummyRequest(payload))
    assert response.status_code == 200

    called_args, called_kwargs = model.chat.call_args
    chat_kwargs = called_args[1]["chat_template_kwargs"]
    assert chat_kwargs["enable_thinking"] is expected
    assert chat_kwargs["thinking"] is expected

    raw_chat_kwargs = called_kwargs["raw_params"]["chat_template_kwargs"]
    assert raw_chat_kwargs["enable_thinking"] is expected
    assert raw_chat_kwargs["thinking"] is expected


def _build_mock_chat_api(monkeypatch, desc):
    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")

    api = RESTfulAPI("localhost", "localhost", 9997)
    mock_supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)

    model = AsyncMock()
    model.uid = b"test-rep0"
    model.chat = AsyncMock(return_value="{}")
    model.preflight_multimodal_request = AsyncMock(
        return_value={
            "mode": "adaptive",
            "limits": None,
            "input_tokens": 16,
            "max_model_len": 4096,
            "effective_max_tokens": 512,
        }
    )
    mock_supervisor.get_model = AsyncMock(return_value=model)
    mock_supervisor.get_chat_model = AsyncMock(return_value=(model, False))
    from ...model.llm import BUILTIN_LLM_FAMILIES

    desc = dict(desc)
    family = next(
        (
            f
            for f in BUILTIN_LLM_FAMILIES
            if f.model_name == desc.get("model_family", desc.get("model_name"))
        ),
        None,
    )
    if family is not None:
        desc["reasoning_effort"] = family.to_description()["reasoning_effort"]
    mock_supervisor.describe_model = AsyncMock(return_value=desc)
    mock_supervisor.resolve_token_router_runtime = AsyncMock(return_value=None)
    return api, model


async def _create_chat_completion_with_mock_model(monkeypatch, payload, desc):
    api, model = _build_mock_chat_api(monkeypatch, desc)
    response = await api.create_chat_completion(_DummyRequest(payload))
    return model, response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "desc, is_vllm, expected_n",
    [
        ({"model_family": "qwen3", "model_engine": "vLLM"}, True, 2),
        ({"model_family": "qwen3", "model_engine": "llama.cpp"}, False, 2),
    ],
)
async def test_chat_completion_forwards_multiple_choices_to_supported_backends(
    monkeypatch, desc, is_vllm, expected_n
):
    api, model = _build_mock_chat_api(monkeypatch, desc)
    model.is_vllm_backend = AsyncMock(return_value=is_vllm)

    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "n": expected_n,
            }
        )
    )

    assert response.status_code == 200
    assert model.chat.call_args.args[1]["n"] == expected_n


@pytest.mark.asyncio
async def test_chat_completion_rejects_multiple_choices_on_unsupported_backend(
    monkeypatch,
):
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": "qwen3", "model_engine": "transformers"}
    )
    model.is_vllm_backend = AsyncMock(return_value=False)

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "n": 2,
                }
            )
        )

    assert exc.value.status_code == 400
    assert "n > 1" in exc.value.detail
    model.chat.assert_not_called()


def _build_mock_completion_api(monkeypatch, desc, is_vllm):
    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    api = RESTfulAPI("localhost", "localhost", 9997)
    supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    model = AsyncMock()
    model.uid = b"test-rep0"
    model.generate = AsyncMock(return_value=b"{}")
    model.is_vllm_backend = AsyncMock(return_value=is_vllm)
    model.is_transformers_batching_enabled = AsyncMock(return_value=False)
    supervisor.get_model = AsyncMock(return_value=model)
    supervisor.get_chat_model = AsyncMock(return_value=(model, False))
    supervisor.describe_model = AsyncMock(return_value=desc)
    return api, model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "desc, is_vllm",
    [
        ({"model_engine": "vLLM"}, True),
        ({"model_engine": "llama.cpp"}, False),
    ],
)
async def test_completion_forwards_multiple_choices_to_supported_backends(
    monkeypatch, desc, is_vllm
):
    api, model = _build_mock_completion_api(monkeypatch, desc, is_vllm)

    response = await api.create_completion(
        _DummyRequest({"model": "test", "prompt": "hi", "n": 2})
    )

    assert response.status_code == 200
    assert model.generate.call_args.args[1]["n"] == 2


@pytest.mark.asyncio
async def test_completion_rejects_multiple_choices_on_unsupported_backend(monkeypatch):
    api, model = _build_mock_completion_api(
        monkeypatch, {"model_engine": "transformers"}, False
    )

    with pytest.raises(HTTPException) as exc:
        await api.create_completion(
            _DummyRequest({"model": "test", "prompt": "hi", "n": 2})
        )

    assert exc.value.status_code == 400
    assert "n > 1" in exc.value.detail
    model.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_vllm", [True, False])
async def test_completion_rejects_multiple_choices_with_stream(monkeypatch, is_vllm):
    api, model = _build_mock_completion_api(
        monkeypatch, {"model_engine": "vLLM" if is_vllm else "llama.cpp"}, is_vllm
    )
    with pytest.raises(HTTPException, match="streaming") as exc:
        await api.create_completion(
            _DummyRequest({"model": "test", "prompt": "hi", "n": 2, "stream": True})
        )
    assert exc.value.status_code == 400
    model.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["stream", "tools"])
async def test_chat_rejects_multiple_choices_with_stream_or_tools(monkeypatch, field):
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": "qwen3", "model_engine": "vLLM"}
    )
    model.is_vllm_backend = AsyncMock(return_value=True)
    payload = {"model": "test", "messages": [{"role": "user", "content": "hi"}], "n": 2}
    payload[field] = (
        True if field == "stream" else [{"type": "function", "function": {"name": "f"}}]
    )
    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_DummyRequest(payload))
    assert exc.value.status_code == 400
    assert ("streaming" if field == "stream" else "tools") in exc.value.detail
    model.chat.assert_not_called()


def test_single_choice_allows_stream_and_tools():
    from ...api.restful_api import RESTfulAPI

    kwargs = {}
    RESTfulAPI._apply_multiple_choice_count(
        kwargs, 1, "vLLM", True, stream=True, tools=True
    )
    assert "n" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"reasoning_effort": None}])
async def test_qwen38_without_reasoning_effort_does_not_add_template_kwargs(
    monkeypatch, extra
):
    model, response = await _create_chat_completion_with_mock_model(
        monkeypatch,
        {"model": "test", "messages": [{"role": "user", "content": "hi"}], **extra},
        {"model_name": "qwen3.8", "model_family": "qwen3.8"},
    )

    assert response.status_code == 200
    called_args, called_kwargs = model.chat.call_args
    assert "chat_template_kwargs" not in called_args[1]
    assert "chat_template_kwargs" not in called_kwargs["raw_params"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen3.8", "qwen3.8-max"])
async def test_qwen38_top_level_reasoning_effort_injected(monkeypatch, model_name):
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low",
    }

    model, response = await _create_chat_completion_with_mock_model(
        monkeypatch, payload, {"model_name": model_name, "model_family": model_name}
    )

    assert response.status_code == 200
    called_args, called_kwargs = model.chat.call_args
    chat_kwargs = called_args[1]["chat_template_kwargs"]
    assert chat_kwargs["reasoning_effort"] == "low"
    raw_params = called_kwargs["raw_params"]
    assert "reasoning_effort" not in raw_params
    assert raw_params["chat_template_kwargs"]["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_qwen38_reasoning_effort_preserves_enable_thinking(monkeypatch):
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": False,
        "reasoning_effort": "medium",
    }

    model, response = await _create_chat_completion_with_mock_model(
        monkeypatch, payload, {"model_name": "qwen3.8", "model_family": "qwen3.8"}
    )

    assert response.status_code == 200
    called_args, called_kwargs = model.chat.call_args
    chat_kwargs = called_args[1]["chat_template_kwargs"]
    assert chat_kwargs == {
        "enable_thinking": False,
        "thinking": False,
        "reasoning_effort": "medium",
    }
    assert called_kwargs["raw_params"]["chat_template_kwargs"] == chat_kwargs


@pytest.mark.asyncio
async def test_undeclared_reasoning_effort_rejected(monkeypatch):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "high",
                }
            )
        )
    assert exc.value.status_code == 501
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen3.8", "qwen3.8-max"])
@pytest.mark.parametrize("effort", ["off", "high", "banana"])
async def test_qwen38_invalid_top_level_reasoning_effort_raises_400(
    monkeypatch, model_name, effort
):
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": effort,
    }
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_name": model_name, "model_family": model_name}
    )

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_DummyRequest(payload))

    assert exc.value.status_code == 400
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen3.8", "qwen3.8-max"])
@pytest.mark.parametrize("effort", ["banana", None])
async def test_qwen38_invalid_template_reasoning_effort_raises_400(
    monkeypatch, model_name, effort
):
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_name": model_name, "model_family": model_name}
    )

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_DummyRequest(payload))

    assert exc.value.status_code == 400
    assert "chat_template_kwargs.reasoning_effort" in exc.value.detail
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen3.8", "qwen3.8-max"])
async def test_qwen38_conflicting_reasoning_effort_raises_400(monkeypatch, model_name):
    payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "xhigh",
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_name": model_name, "model_family": model_name}
    )

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_DummyRequest(payload))

    assert exc.value.status_code == 400
    assert "Conflicting reasoning_effort" in exc.value.detail
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_preflights_strict_system_order(monkeypatch, stream):
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": "custom-chat", "strict_system_first": True}
    )
    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": stream,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "system", "content": "instructions"},
                    ],
                }
            )
        )
    assert exc.value.status_code == 400
    assert "first message" in exc.value.detail
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_preserves_custom_template_roles(monkeypatch, stream):
    from jinja2 import Environment

    from ...model.llm.llm_family import is_strict_system_first_template

    source = (
        "{% for message in messages %}"
        "{% if message.role == 'system' and not loop.first %}"
        "{{ raise_exception('System message must be at the beginning.') }}"
        "{% endif %}{{ message.role }}:{{ message.content }}{% endfor %}"
    )
    strict_system_first = is_strict_system_first_template(source)
    assert strict_system_first
    api, model = _build_mock_chat_api(
        monkeypatch,
        {"model_family": "custom-chat", "strict_system_first": strict_system_first},
    )
    rendered = []

    async def chat(messages, *_args, **_kwargs):
        rendered.append(Environment().from_string(source).render(messages=messages))
        if stream:

            async def chunks():
                yield "{}"

            return chunks()
        return "{}"

    model.chat.side_effect = chat
    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "stream": stream,
                "messages": [{"role": "developer", "content": "hi"}],
            }
        )
    )
    assert response.status_code == 200
    if stream:
        assert await anext(response.body_iterator) == "{}"
        await response.body_iterator.aclose()
    assert rendered == ["developer:hi"]


@pytest.mark.asyncio
async def test_chat_completion_preflights_multimodal_limit(monkeypatch):
    from fastapi import HTTPException

    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    api = RESTfulAPI("localhost", "localhost", 9997)
    mock_supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.resolve_token_router_runtime = AsyncMock(return_value=None)
    model = AsyncMock()
    model.uid = b"test-rep0"
    mock_supervisor.get_model = AsyncMock(return_value=model)
    mock_supervisor.get_chat_model = AsyncMock(return_value=(model, False))
    mock_supervisor.describe_model = AsyncMock(
        return_value={"model_family": "qwen3.8", "limit_mm_per_prompt": {"image": 1}}
    )
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request = AsyncMock(
        return_value={
            "mode": "explicit_limit",
            "limits": {"image": 2},
            "input_tokens": None,
            "max_model_len": 4096,
            "effective_max_tokens": None,
        }
    )
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    payload = {
        "model": "test",
        "stream": True,
        "messages": [
            {"role": "user", "content": [image]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [image, image]},
        ],
    }

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(_DummyRequest(payload))
    assert exc.value.status_code == 400
    assert (
        exc.value.detail
        == "At most 2 image(s) may be provided in one prompt; received 3."
    )
    model.chat.assert_not_called()

    # A retained-weight reload can change the limit after the description was
    # cached. Preflight must use the live limit rather than reject this request.
    model.preflight_multimodal_request.return_value["limits"] = {"image": 3}
    model.chat.return_value = "{}"
    payload["stream"] = False
    response = await api.create_chat_completion(_DummyRequest(payload))
    assert response.status_code == 200
    model.chat.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_applies_multimodal_token_budget_before_stream(
    monkeypatch, stream
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = {
        "mode": "adaptive",
        "limits": None,
        "input_tokens": 30,
        "max_model_len": 32,
        "effective_max_tokens": 2,
    }
    if stream:

        async def chunks():
            yield "{}"

        model.chat.return_value = chunks()
    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "stream": stream,
                "max_tokens": 8,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": "unused"}],
                    }
                ],
            }
        )
    )

    assert response.status_code == 200
    if stream:
        assert await anext(response.body_iterator) == "{}"
        await response.body_iterator.aclose()
    args, call_kwargs = model.chat.call_args
    assert args[1]["max_tokens"] == 2
    assert call_kwargs["raw_params"]["max_tokens"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_preflight_omits_tools_disabled_by_none(
    monkeypatch, stream
):
    from ...model.llm.vllm import core as vllm_core

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend._context_length = 512
    backend._explicit_limit_mm_per_prompt = None
    backend.model_family = SimpleNamespace(
        model_ability=["vision"], has_architecture=lambda *architectures: False
    )
    backend.lora_requests = []
    rendered_configs = []

    async def prepare_inputs(messages, config):
        rendered_configs.append(dict(config))
        prompt = "with disabled tools" if config.get("tools") else "without tools"
        return (
            {"prompt": prompt, "multi_modal_data": {"image": [object()]}},
            [],
            {},
            config,
        )

    async def gen_tokens_prompt(tokenizer, prompt, config):
        count = 1230 if prompt["prompt"] == "with disabled tools" else 100
        return {
            "prompt_token_ids": list(range(count)),
            "multi_modal_data": prompt["multi_modal_data"],
        }

    async def count_prompt_tokens(engine_prompt, lora=None):
        return len(engine_prompt["prompt_token_ids"])

    backend._prepare_chat_inputs = prepare_inputs
    backend._get_tokenizer = AsyncMock(return_value=object())
    backend._gen_tokens_prompt = gen_tokens_prompt
    backend._count_prompt_tokens = count_prompt_tokens
    model.preflight_multimodal_request.side_effect = (
        backend.async_preflight_multimodal_request
    )
    if stream:

        async def chunks():
            yield "{}"

        model.chat.return_value = chunks()

    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "stream": stream,
                "max_tokens": 128,
                "tool_choice": "none",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "large_unused_tool",
                            "description": "unused " * 1000,
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": "unused"}],
                    }
                ],
            }
        )
    )

    assert response.status_code == 200
    if stream:
        assert await anext(response.body_iterator) == "{}"
        await response.body_iterator.aclose()
    assert rendered_configs
    assert "tool_choice" not in rendered_configs[0]
    assert "tools" not in rendered_configs[0]
    model.chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_completion_preflight_with_required_tool_choice(monkeypatch):
    from unittest.mock import Mock

    from ...model.llm.vllm import core as vllm_core

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend._context_length = 512
    backend._explicit_limit_mm_per_prompt = None
    backend.model_family = SimpleNamespace(
        model_ability=["vision"], has_architecture=lambda *architectures: False
    )
    backend.lora_requests = []
    forced = Mock(side_effect=AssertionError("OpenAI requests render tools natively"))
    monkeypatch.setattr(vllm_core, "prepare_forced_tools", forced)
    rendered = []

    async def prepare_inputs(messages, config):
        tools = list(config.pop("tools", []))
        rendered.append((messages, tools, dict(config)))
        return (
            {"prompt": "rendered", "multi_modal_data": {"image": [object()]}},
            tools,
            {},
            config,
        )

    backend._prepare_chat_inputs = prepare_inputs
    backend._get_tokenizer = AsyncMock(return_value=object())
    backend._gen_tokens_prompt = AsyncMock(
        return_value={
            "prompt_token_ids": list(range(100)),
            "multi_modal_data": {"image": [object()]},
        }
    )
    backend._count_prompt_tokens = AsyncMock(return_value=100)
    model.preflight_multimodal_request.side_effect = (
        backend.async_preflight_multimodal_request
    )
    tool = {
        "type": "function",
        "function": {
            "name": "describe_image",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "max_tokens": 128,
                "tool_choice": "required",
                "tools": [tool],
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": "unused"}],
                    }
                ],
            }
        )
    )

    assert response.status_code == 200
    forced.assert_not_called()
    assert len(rendered) == 1
    messages, tools, config = rendered[0]
    assert tools == [tool]
    assert messages[0]["role"] == "user"
    assert "tool_choice" not in config
    # The handler materializes the tools iterator, so generation still sees them
    # after preflight consumed its own copy.
    chat_config = model.chat.await_args.args[1]
    assert chat_config["tools"] == [tool]
    assert chat_config["max_tokens"] == 128


def _bind_vllm_chat(model, backend):
    """Encode vLLM results as the model actor would for the REST handler."""

    async def chat(messages, config, *, request_id, **kwargs):
        result = await backend.async_chat(messages, config, request_id=request_id)
        if not config.get("stream"):
            return json.dumps(result)

        async def encoded():
            async for item in result:
                yield json.dumps(item)

        return encoded()

    model.chat.side_effect = chat


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time"}}]
)
@pytest.mark.parametrize(
    "arguments, valid",
    [
        pytest.param({"city": "Paris", "units": "C"}, True, id="reordered"),
        pytest.param({}, False, id="missing-required"),
        pytest.param({"city": 7}, False, id="wrong-type"),
        pytest.param({"city": "Paris", "extra": True}, False, id="extra"),
    ],
)
async def test_deepseek_v41_openai_forces_tool_choice(
    monkeypatch, stream, choice, arguments, valid
):
    from jsonschema import Draft202012Validator

    from ...model.llm.vllm import core as vllm_core

    family = "DeepSeek-V4.1-Flash"
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": family})
    model.is_vllm_backend.return_value = True
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend.model_uid = "deepseek"
    backend.model_family = SimpleNamespace(model_name=family, reasoning_effort=None)
    backend.reasoning_parser = None
    monkeypatch.setattr(vllm_core, "StructuredOutputsParams", object)

    async def preflight(config, **kwargs):
        try:
            return backend.prepare_reasoning_request(config)
        except ValueError as exc:
            return {"error": {"status": 400, "message": str(exc)}}

    model.prepare_reasoning_request.side_effect = preflight

    async def prepare(messages, config):
        assert messages[0]["role"] == "system"
        assert not config["chat_template_kwargs"]["enable_thinking"]
        assert not config.get("tools")
        return {"prompt": "rendered"}, [], config["chat_template_kwargs"], config

    backend._prepare_chat_inputs = prepare
    name = "weather" if choice == "required" else "time"

    async def generate(prompt, config, tools, request_id=None):
        assert config["_require_structured_output"]
        assert not config.get("_anthropic_request")
        assert not config["stream"]
        assert not tools
        schema = config["response_format"]["json_schema"]["schema"]
        validator = Draft202012Validator(schema)
        calls = [{"name": name, "arguments": arguments}]
        assert not validator.is_valid([])
        assert not validator.is_valid([{"name": "undeclared", "arguments": arguments}])
        assert validator.is_valid([{"name": "weather", "arguments": arguments}]) == (
            choice == "required"
        )
        validator.validate(calls)
        return {
            "id": "completion",
            "created": 1,
            "model": "deepseek",
            "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22},
            "choices": [
                {"index": 0, "text": json.dumps(calls), "finish_reason": "stop"}
            ],
        }

    backend.async_generate = AsyncMock(side_effect=generate)
    method = vllm_core.VLLMMultiModel.async_chat.__wrapped__
    backend.async_chat = lambda *args, **kwargs: method(backend, *args, **kwargs)

    _bind_vllm_chat(model, backend)
    request = _DummyRequest(
        {
            "model": "deepseek",
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "stream": stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
            "enable_thinking": False,
            "tool_choice": choice,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "strict": True,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "units": {"type": "string"},
                                "city": {"type": "string"},
                            },
                            "required": ["city"],
                            "additionalProperties": False,
                        },
                    },
                }
                for tool_name in ("weather", "time")
            ],
        }
    )
    request.is_disconnected = AsyncMock(return_value=False)
    error = "Generated tool arguments failed strict schema validation."
    if not stream and not valid:
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == 500
        assert exc.value.detail == error
        backend.async_generate.assert_awaited_once()
        return

    response = await api.create_chat_completion(request)
    assert response.status_code == 200
    if stream:
        frames = [item async for item in response.body_iterator]
        if not valid:
            assert len(frames) == 1
            assert json.loads(frames[0]["data"]) == {"error": error}
            backend.async_generate.assert_awaited_once()
            return
        assert frames[-1] == "[DONE]"
        result = json.loads(frames[0])
        assert json.loads(frames[1])["usage"]["total_tokens"] == 22
    else:
        result = json.loads(response.body)
    answer = result["choices"][0]
    assert answer["finish_reason"] == "tool_calls"
    message = answer["delta" if stream else "message"]
    assert not message["content"]
    assert message["tool_calls"][0]["function"]["name"] == name
    returned_arguments = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert list(returned_arguments.items()) == list(arguments.items())
    backend.async_generate.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("launch_thinking", [False, True], ids=["off", "on"])
@pytest.mark.parametrize(
    "requested,runtime",
    [
        (None, "ready"),
        (False, "ready"),
        (True, "ready"),
        (True, "hidden"),
        (True, "no-tags"),
        (True, "no-plugin"),
    ],
)
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("named", [False, True], ids=["required", "named"])
async def test_deepseek_v41_forced_tools_thinking(
    monkeypatch, stream, launch_thinking, requested, runtime, endpoint, named
):
    from ...model.llm.core import chat_context_var
    from ...model.llm.reasoning_parser import ReasoningParser
    from ...model.llm.vllm import core as vllm_core

    family = "DeepSeek-V4.1-Flash"
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": family, "model_engine": "vLLM"}
    )
    model.is_vllm_backend.return_value = True
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend.model_uid = "deepseek"
    backend.model_family = SimpleNamespace(
        model_name=family, reasoning_effort=None, model_ability=["chat", "hybrid"]
    )
    # The parser a vLLM launch builds, with thinking on or off by default.
    backend.reasoning_parser = (
        None
        if runtime == "no-tags"
        else ReasoningParser(
            runtime != "hidden", "<think>", "</think>", enable_thinking=launch_thinking
        )
    )
    backend._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser=None if runtime == "no-plugin" else "xinference_auto",
                enable_in_reasoning=False,
            )
        )
    )
    monkeypatch.setattr(vllm_core, "StructuredOutputsParams", object)
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", version.parse("0.11.0"))

    async def preflight(config, **kwargs):
        try:
            return backend.prepare_reasoning_request(config)
        except NotImplementedError as exc:
            return {"error": {"status": 501, "message": str(exc)}}

    model.prepare_reasoning_request.side_effect = preflight

    async def prepare(messages, config):
        # Like the real input preparation, select the per-request parser mode.
        context = backend._get_chat_template_kwargs_from_generate_config(
            config, backend.reasoning_parser
        )
        chat_context_var.set(context or {})
        return {"prompt": "rendered"}, [], context, config

    backend._prepare_chat_inputs = prepare
    name = "time" if named else "weather"
    arguments = {"city": "Paris"}

    async def generate(prompt, config, tools, request_id=None):
        # Explicit thinking must leave the grammar off until the end marker.
        enabled = bool(requested)
        assert config["chat_template_kwargs"]["enable_thinking"] is enabled
        assert bool(config.get("_structured_reasoning")) is enabled
        assert prompt["prompt"].endswith("<think>\n") is enabled
        assert not tools and not config["stream"]
        schema = config["response_format"]["json_schema"]["schema"]
        assert schema["type"] == "array" and schema["minItems"] == 1
        allowed = {v["properties"]["name"]["const"] for v in schema["items"]["oneOf"]}
        assert allowed == ({"time"} if named else {"weather", "time"})
        calls = [{"name": name, "arguments": arguments}]
        text = ("plan</think>" if requested else "") + json.dumps(calls)
        return {
            "id": "completion",
            "created": 1,
            "model": "deepseek",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        }

    backend.async_generate = AsyncMock(side_effect=generate)
    method = vllm_core.VLLMMultiModel.async_chat.__wrapped__

    async def chat(messages, config, **kwargs):
        result = await method(backend, messages, config, request_id="r")
        if not stream:
            return json.dumps(result)

        async def encoded():
            async for item in result:
                yield json.dumps(item)

        return encoded()

    model.chat.side_effect = chat
    parameters = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    definitions = [
        {"name": tool, "parameters": parameters} for tool in ("weather", "time")
    ]
    query = f"Check the {name} in Paris."
    if endpoint == "chat":
        payload = {
            "messages": [{"role": "user", "content": query}],
            "tools": [{"type": "function", "function": f} for f in definitions],
        }
        if requested is not None:
            if launch_thinking:
                payload["enable_thinking"] = requested
            else:
                payload["chat_template_kwargs"] = {
                    "thinking": requested,
                    "enable_thinking": requested,
                }
    else:
        payload = {
            "input": query,
            "tools": [{"type": "function", **f} for f in definitions],
        }
        if requested is not None:
            payload["extra_body"] = {"enable_thinking": requested}
    tool_choice = "required"
    if named:
        tool_choice = (
            {"type": "function", "function": {"name": "time"}}
            if endpoint == "chat"
            else {"type": "function", "name": "time"}
        )
    request = _DummyRequest(
        {
            "model": "deepseek",
            "stream": stream,
            "tool_choice": tool_choice,
            **payload,
        }
    )
    request.is_disconnected = AsyncMock(return_value=False)
    request.receive = asyncio.Event().wait
    create = api.create_chat_completion if endpoint == "chat" else api.create_response

    if runtime in {"no-tags", "no-plugin"}:
        if endpoint == "chat":
            with pytest.raises(HTTPException, match="reasoning boundary") as exc:
                await create(request)
            assert exc.value.status_code == 501
        else:
            response = await create(request)
            assert response.status_code == 501
            message = json.loads(response.body)["error"]["message"]
            assert "reasoning boundary" in message
        model.chat.assert_not_awaited()
        return

    response = await create(request)
    assert response.status_code == 200
    show_reasoning = requested and runtime != "hidden"
    if endpoint == "chat":
        if stream:
            frames = [item async for item in response.body_iterator]
            assert frames[-1] == "[DONE]"
            choice = json.loads(frames[0])["choices"][0]
        else:
            choice = json.loads(response.body)["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        message = choice["delta" if stream else "message"]
        assert not message["content"]
        if show_reasoning:
            assert message["reasoning_content"].strip() == "plan"
        else:
            assert not message.get("reasoning_content")
        function = message["tool_calls"][0]["function"]
    else:
        if stream:
            events = [item async for item in response.body_iterator]
            done = next(
                json.loads(event["data"])
                for event in events
                if event.get("event") == "response.completed"
            )
            output = done["response"]["output"]
        else:
            output = json.loads(response.body)["output"]
        if show_reasoning:
            reasoning, function = output
            assert reasoning["type"] == "reasoning"
            assert reasoning["content"][0]["text"].strip() == "plan"
        else:
            (function,) = output
        assert function["type"] == "function_call"
    assert function["name"] == name
    assert json.loads(function["arguments"]) == arguments
    backend.async_generate.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("named", [False, True], ids=["required", "named"])
@pytest.mark.parametrize("history", [False, True], ids=["single-turn", "multi-turn"])
@pytest.mark.parametrize(
    "runtime", ["ready", "hidden", "no-parser", "early-constraints"]
)
@pytest.mark.parametrize("family", ["glm-5.3", "glm-5.4"])
async def test_glm5_forced_tool_choice(
    monkeypatch, stream, named, history, runtime, family, tmp_path
):
    from ...model.llm.vllm import core as vllm_core

    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": family, "model_engine": "vLLM"}
    )
    model.is_vllm_backend.return_value = True
    backend = object.__new__(
        vllm_core.VLLMMultiModel if family == "glm-5.4" else vllm_core.VLLMChatModel
    )
    if family == "glm-5.4":
        backend.model_path = str(tmp_path)
        media = SimpleNamespace(
            process_vision_info=lambda *a, **kw: (None, None, {}),
            process_audio_info=None,
            process_mm_info=None,
        )
        monkeypatch.setitem(sys.modules, "qwen_omni_utils", media)
    backend.model_uid = family
    backend.model_family = next(
        f for f in vllm_core.BUILTIN_LLM_FAMILIES if f.model_name == family
    )
    backend.prepare_parse_reasoning_content(runtime != "hidden")
    backend._get_tokenizer = AsyncMock(return_value=None)
    backend._structured_outputs_config = lambda: SimpleNamespace(
        reasoning_parser=None if runtime == "no-parser" else "xinference_auto",
        enable_in_reasoning=runtime == "early-constraints",
    )
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", version.parse("0.34.0"))
    monkeypatch.setattr(vllm_core, "StructuredOutputsParams", object)

    async def preflight(config, **kwargs):
        try:
            return backend.prepare_reasoning_request(config)
        except NotImplementedError as exc:
            return {"error": {"status": 501, "message": str(exc)}}

    model.prepare_reasoning_request.side_effect = preflight

    async def generate(prompt, config, tools, request_id=None):
        if isinstance(prompt, dict):
            prompt = prompt["prompt"]
        assert not tools and not config["stream"]
        if history:
            assert "<|assistant|><think></think>Berlin." in prompt
        assert prompt.endswith("<|assistant|><think>")
        assert "save_plan" in prompt and "get_weather" not in prompt
        assert config["_structured_reasoning"] and config["_require_structured_output"]
        assert config["chat_template_kwargs"]["enable_thinking"] is True
        schema = backend._sanitize_generate_config(config.copy())["guided_json"]
        assert schema["minItems"] == 1
        (variant,) = schema["items"]["oneOf"]
        assert variant["properties"]["name"] == {"const": "save_plan"}
        calls = [{"name": "save_plan", "arguments": {"goal": "Check Berlin weather"}}]
        return {
            "id": "completion",
            "created": 1,
            "model": family,
            "choices": [
                {
                    "index": 0,
                    "text": "plan</think>" + json.dumps(calls),
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    backend.async_generate = AsyncMock(side_effect=generate)

    _bind_vllm_chat(model, backend)
    # The weather question suggests the wrong tool, or a plain text reply
    # when the only declared function is unrelated to the question.
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": {key: {"type": "string"}},
                    "required": [key],
                },
            },
        }
        for name, key in (("get_weather", "city"), ("save_plan", "goal"))
    ]
    messages = [{"role": "user", "content": "How warm is it in Berlin?"}]
    if history:
        messages = [
            {"role": "user", "content": "Which city should we visit?"},
            {"role": "assistant", "content": "Berlin."},
            *messages,
        ]
    request = _DummyRequest(
        {
            "model": family,
            "messages": messages,
            "tools": tools if named else tools[1:],
            "tool_choice": (
                {"type": "function", "function": {"name": "save_plan"}}
                if named
                else "required"
            ),
            "stream": stream,
        }
    )
    # Multimodal preprocessing yields while the disconnect listener is active.
    request.receive = asyncio.Event().wait
    request.is_disconnected = AsyncMock(return_value=False)
    if runtime in {"no-parser", "early-constraints"}:
        with pytest.raises(HTTPException, match="reasoning boundary") as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == 501
        model.chat.assert_not_awaited()
        return

    response = await api.create_chat_completion(request)
    assert response.status_code == 200
    if stream:
        frames = [item async for item in response.body_iterator]
        assert frames[-1] == "[DONE]"
        choice = json.loads(frames[0])["choices"][0]
    else:
        choice = json.loads(response.body)["choices"][0]
    model.prepare_reasoning_request.assert_awaited_once()
    backend.async_generate.assert_awaited_once()
    assert choice["finish_reason"] == "tool_calls"
    message = choice["delta" if stream else "message"]
    assert not message["content"]
    if runtime == "hidden":
        assert "reasoning_content" not in message
    else:
        assert message["reasoning_content"].strip() == "plan"
    (call,) = message["tool_calls"]
    assert call["id"] and call["type"] == "function"
    assert call["function"]["name"] == "save_plan"
    assert json.loads(call["function"]["arguments"]) == {"goal": "Check Berlin weather"}


_GUIDED_KEYS = (
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "guided_json_object",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "guided",
    [
        None,
        {"guided_json": {"type": "object"}},
        {"guided_regex": ".*"},
        {"guided_choice": ["yes", "no"]},
        {"guided_grammar": 'root ::= "a"'},
        {"guided_json_object": True},
    ],
    ids=["control", "json", "regex", "choice", "grammar", "object"],
)
async def test_deepseek_v41_forced_tools_reject_guided_constraints(
    monkeypatch, stream, guided
):
    from ...model.llm.vllm import core as vllm_core

    family = "DeepSeek-V4.1-Flash"
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": family})
    model.is_vllm_backend.return_value = True
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend.model_uid = "deepseek"
    backend.model_family = SimpleNamespace(model_name=family, reasoning_effort=None)
    backend.reasoning_parser = None
    monkeypatch.setattr(vllm_core, "StructuredOutputsParams", object)
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", version.parse("0.11.0"))

    async def preflight(config, **kwargs):
        try:
            return backend.prepare_reasoning_request(config)
        except ValueError as exc:
            return {"error": {"status": 400, "message": str(exc)}}

    model.prepare_reasoning_request.side_effect = preflight

    async def prepare(messages, config):
        return {"prompt": "rendered"}, [], config["chat_template_kwargs"], config

    backend._prepare_chat_inputs = prepare
    sampling = []

    async def generate(prompt, config, tools, request_id=None):
        # Run the real sampling sanitization to see which constraint reaches vLLM.
        sampling.append(vllm_core.VLLMModel._sanitize_generate_config(dict(config)))
        calls = [{"name": "time", "arguments": {}}]
        return {
            "id": "completion",
            "created": 1,
            "model": "deepseek",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [
                {"index": 0, "text": json.dumps(calls), "finish_reason": "stop"}
            ],
        }

    backend.async_generate = AsyncMock(side_effect=generate)
    method = vllm_core.VLLMMultiModel.async_chat.__wrapped__
    backend.async_chat = lambda *args, **kwargs: method(backend, *args, **kwargs)

    async def chat(messages, config, *, request_id, **kwargs):
        result = await backend.async_chat(messages, config, request_id=request_id)
        if not stream:
            return json.dumps(result)

        async def encoded():
            async for item in result:
                yield json.dumps(item)

        return encoded()

    model.chat.side_effect = chat
    request = _DummyRequest(
        {
            "model": "deepseek",
            "messages": [{"role": "user", "content": "What time is it?"}],
            "stream": stream,
            "enable_thinking": False,
            "tool_choice": {"type": "function", "function": {"name": "time"}},
            "tools": [{"type": "function", "function": {"name": "time"}}],
            **(guided or {}),
        }
    )
    request.is_disconnected = AsyncMock(return_value=False)
    if guided:
        (key,) = guided
        with pytest.raises(HTTPException, match=f"cannot be combined with {key}") as e:
            await api.create_chat_completion(request)
        assert e.value.status_code == 400
        model.chat.assert_not_awaited()
        return

    response = await api.create_chat_completion(request)
    assert response.status_code == 200
    if stream:
        frames = [item async for item in response.body_iterator]
        answer = json.loads(frames[0])["choices"][0]
    else:
        answer = json.loads(response.body)["choices"][0]
    assert answer["finish_reason"] == "tool_calls"
    (sanitized,) = sampling
    schema = sanitized["guided_json"]
    assert schema["type"] == "array"
    assert schema["items"]["oneOf"][0]["properties"]["name"] == {"const": "time"}
    assert not any(sanitized.get(key) for key in _GUIDED_KEYS[1:])


@pytest.mark.parametrize("guided", [{"guided_json": {}}, {"guided_regex": ".*"}])
def test_deepseek_v41_forced_tool_chat_rejects_guided_constraints(guided):
    from ...model.llm.vllm.core import VLLMMultiModel

    backend = object.__new__(VLLMMultiModel)
    backend.model_family = SimpleNamespace(
        model_name="DeepSeek-V4.1-Flash-1017", reasoning_effort=None
    )
    backend.reasoning_parser = None
    config = {
        "tool_choice": "required",
        "tools": [{"type": "function", "function": {"name": "time"}}],
        **guided,
    }
    # Actors called without the API preflight reject before generation too.
    with pytest.raises(ValueError, match="cannot be combined with"):
        backend._prepare_openai_forced_tool_config(config)


@pytest.mark.asyncio
async def test_deepseek_v41_forced_tools_accept_retained_actor_preflight(
    monkeypatch,
):
    from ...model.llm.core import LLM
    from ...model.llm.vllm.core import VLLMMultiModel

    family = "DeepSeek-V4.1-Flash"
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": family})
    model.is_vllm_backend.return_value = True
    retained = object.__new__(VLLMMultiModel)
    retained.model_family = SimpleNamespace(model_name=family, reasoning_effort=None)
    retained.reasoning_parser = None

    async def preflight(config, **kwargs):
        # A model actor from before this change runs only the base preflight,
        # which leaves chat_template_kwargs unset without explicit template kwargs.
        prepared = LLM.prepare_reasoning_request(retained, config)
        assert "chat_template_kwargs" not in prepared
        return prepared

    model.prepare_reasoning_request.side_effect = preflight
    model.chat.return_value = json.dumps(
        {
            "id": "completion",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek",
            "choices": [],
        }
    )
    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "deepseek",
                "messages": [{"role": "user", "content": "What time is it?"}],
                "tool_choice": "required",
                "tools": [{"type": "function", "function": {"name": "time"}}],
            }
        )
    )

    assert response.status_code == 200
    model.prepare_reasoning_request.assert_awaited_once()
    model.chat.assert_awaited_once()
    assert model.chat.await_args.args[1]["tool_choice"] == "required"


async def _build_mock_pd_chat_api(monkeypatch, engine, family):
    from ..pd_model import PDModelActor

    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": family, "model_engine": engine}
    )
    pd_model = PDModelActor("pd", model_engine=engine)
    pd_model.address = "localhost:1234"
    model.is_vllm_backend.side_effect = pd_model.is_vllm_backend
    model.prepare_reasoning_request.side_effect = pd_model.prepare_reasoning_request
    model.chat.side_effect = pd_model.chat
    prefill = Mock(
        spec_set=["uid", "chat"],
        uid=b"prefill",
        chat=AsyncMock(
            return_value={"_pd_kv_transfer_params": {"do_remote_prefill": True}}
        ),
    )
    decode = Mock(
        spec_set=["uid", "chat", "prepare_reasoning_request"],
        uid=b"decode",
        chat=AsyncMock(return_value=b'{"choices":[]}'),
        prepare_reasoning_request=AsyncMock(),
    )
    await pd_model.add_prefill_actor("prefill", prefill)
    await pd_model.add_decode_actor("decode", decode)
    return api, model, prefill, decode


def _mock_decoder_reasoning_preflight(decode, backend, family):
    backend.model_family = SimpleNamespace(model_name=family, reasoning_effort=None)
    backend.reasoning_parser = SimpleNamespace(reasoning_end_tag="</think>")

    def prepare(config):
        try:
            return backend.prepare_reasoning_request(config)
        except (ValueError, NotImplementedError) as exc:
            return {
                "error": {
                    "status": 501 if isinstance(exc, NotImplementedError) else 400,
                    "message": str(exc),
                }
            }

    decode.prepare_reasoning_request.side_effect = prepare


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["SGLang", "vLLM"])
@pytest.mark.parametrize(
    "family",
    [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-1017",
        "DeepSeek-V4.1-Flash-1214",
        "glm-5.3",
    ],
)
@pytest.mark.parametrize(
    "choice",
    ["required", {"type": "function", "function": {"name": "time"}}],
    ids=["required", "named"],
)
async def test_pd_openai_forced_tool_routing(monkeypatch, engine, family, choice):
    from ...model.llm.vllm.core import VLLMMultiModel

    api, model, prefill, decode = await _build_mock_pd_chat_api(
        monkeypatch, engine, family
    )
    if engine == "vLLM":
        _mock_decoder_reasoning_preflight(
            decode, object.__new__(VLLMMultiModel), family
        )

    request = _DummyRequest(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "What time is it?"}],
            "enable_thinking": False,
            "tool_choice": choice,
            "tools": [{"type": "function", "function": {"name": "time"}}],
        }
    )
    request.receive = asyncio.Event().wait

    if engine == "vLLM":
        with pytest.raises(HTTPException, match="not supported for P/D") as error:
            await api.create_chat_completion(request)
        assert error.value.status_code == 501
        decode.prepare_reasoning_request.assert_awaited_once()
        prefill.chat.assert_not_awaited()
        decode.chat.assert_not_awaited()
    else:
        response = await api.create_chat_completion(request)
        assert response.status_code == 200
        model.prepare_reasoning_request.assert_not_awaited()
        for replica in (prefill, decode):
            replica.chat.assert_awaited_once()
            assert replica.chat.await_args.args[1]["tool_choice"] == choice


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("engine", ["SGLang", "vLLM"])
@pytest.mark.parametrize(
    "family",
    [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-1017",
        "DeepSeek-V4.1-Flash-1214",
        "glm-5.3",
    ],
)
@pytest.mark.parametrize(
    "choice",
    ["required", {"type": "function", "name": "time"}, "auto"],
    ids=["required", "named", "auto"],
)
async def test_pd_responses_forced_tool_routing(
    monkeypatch, stream, engine, family, choice
):
    from ...model.llm.vllm.core import VLLMMultiModel

    api, model, prefill, decode = await _build_mock_pd_chat_api(
        monkeypatch, engine, family
    )
    _mock_decoder_reasoning_preflight(decode, object.__new__(VLLMMultiModel), family)
    if stream:

        async def chunks():
            return
            yield

        decode.chat.return_value = chunks()
        router_chat = model.chat.side_effect

        async def chat(*args, **kwargs):
            result = await router_chat(*args, **kwargs)
            # No actor pool exists to destroy the generator on collection.
            result._gc_destroy = False
            return result

        model.chat.side_effect = chat
    request = _DummyRequest(
        {
            "model": "test",
            "input": "What time is it?",
            "stream": stream,
            "tool_choice": choice,
            "tools": [{"type": "function", "name": "time", "parameters": {}}],
        }
    )
    request.receive = asyncio.Event().wait

    response = await api.create_response(request)

    if engine == "vLLM" and choice != "auto":
        assert response.status_code == 501
        error = json.loads(response.body)["error"]
        assert "not supported for P/D" in error["message"]
        decode.prepare_reasoning_request.assert_awaited_once()
        prefill.chat.assert_not_awaited()
        decode.chat.assert_not_awaited()
        return

    assert response.status_code == 200
    decode.prepare_reasoning_request.assert_not_awaited()
    expected = choice
    if isinstance(choice, dict):
        expected = {"type": "function", "function": {"name": "time"}}
    for replica in (prefill, decode):
        replica.chat.assert_awaited_once()
        assert replica.chat.await_args.args[1]["tool_choice"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice",
    ["required", {"type": "function", "function": {"name": "time"}}],
    ids=["required", "named"],
)
async def test_seed_oss_pd_zero_budget_preserves_forced_tool_routing(
    monkeypatch, choice
):
    from ...model.llm.vllm.core import VLLMMultiModel

    api, _, prefill, decode = await _build_mock_pd_chat_api(
        monkeypatch, "vLLM", "seed-oss"
    )
    _mock_decoder_reasoning_preflight(
        decode, object.__new__(VLLMMultiModel), "seed-oss"
    )
    request = _DummyRequest(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "What time is it?"}],
            "thinking_budget": 0,
            "tool_choice": choice,
            "tools": [{"type": "function", "function": {"name": "time"}}],
        }
    )
    request.receive = asyncio.Event().wait

    response = await api.create_chat_completion(request)
    assert response.status_code == 200
    decode.prepare_reasoning_request.assert_awaited_once()
    for replica in (prefill, decode):
        replica.chat.assert_awaited_once()
        config = replica.chat.await_args.args[1]
        assert config["chat_template_kwargs"]["thinking_budget"] == 0
        assert config["tool_choice"] == choice


@pytest.mark.asyncio
async def test_qwen3_sglang_pd_preserves_decoder_reasoning_error(monkeypatch):
    from ...model.llm.sglang.core import SGLANGChatModel

    api, _, prefill, decode = await _build_mock_pd_chat_api(
        monkeypatch, "SGLang", "qwen3"
    )
    _mock_decoder_reasoning_preflight(decode, object.__new__(SGLANGChatModel), "qwen3")
    with pytest.raises(
        HTTPException, match="incompatible with manual thinking"
    ) as error:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "What time is it?"}],
                    "thinking_budget": 10,
                    "tool_choice": "required",
                    "tools": [{"type": "function", "function": {"name": "time"}}],
                }
            )
        )

    assert error.value.status_code == 400
    decode.prepare_reasoning_request.assert_awaited_once()
    prefill.chat.assert_not_awaited()
    decode.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_request",
    [
        {"tool_choice": "required"},
        {
            "tool_choice": {"type": "function", "function": {"name": "missing"}},
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "describe_image",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
    ],
    ids=["required-without-tools", "named-choice-not-declared"],
)
async def test_chat_completion_preflight_rejects_unmatched_forced_tool_choice(
    monkeypatch, tool_request
):
    from fastapi import HTTPException

    from ...model.llm.vllm import core as vllm_core

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend._context_length = 512
    backend._explicit_limit_mm_per_prompt = None
    backend.model_family = SimpleNamespace(
        model_ability=["vision"], has_architecture=lambda *architectures: False
    )
    backend.lora_requests = []
    backend._prepare_chat_inputs = AsyncMock(
        side_effect=AssertionError("Invalid tool choices must not be rendered")
    )
    model.preflight_multimodal_request.side_effect = (
        backend.async_preflight_multimodal_request
    )

    with pytest.raises(HTTPException) as error:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "max_tokens": 128,
                    **tool_request,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": "unused"}],
                        }
                    ],
                }
            )
        )

    assert error.value.status_code == 400
    backend._prepare_chat_inputs.assert_not_awaited()
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_pd_chat_completion_uses_conservative_default_multimodal_limit(
    monkeypatch, stream
):
    from ..pd_model import PDModelActor

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    decode = SimpleNamespace(
        preflight_multimodal_request=AsyncMock(
            return_value={
                "mode": "adaptive",
                "limits": None,
                "input_tokens": 10,
                "max_model_len": 4096,
                "effective_max_tokens": 1024,
            }
        ),
        get_explicit_limit_mm_per_prompt=AsyncMock(return_value=None),
    )
    pd_model = PDModelActor("pd")
    pd_model._decode_replicas = {"decode": decode}
    model.preflight_multimodal_request.side_effect = (
        pd_model.preflight_multimodal_request
    )
    image = {"type": "image", "image": "unused"}

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": stream,
                    "messages": [{"role": "user", "content": [image, image, image]}],
                }
            )
        )

    assert exc.value.status_code == 400
    assert "At most 2 image(s)" in exc.value.detail
    model.chat.assert_not_awaited()
    decode.preflight_multimodal_request.assert_awaited_once()
    decode.get_explicit_limit_mm_per_prompt.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_rejects_multimodal_context_before_stream(
    monkeypatch, stream
):
    from ...model.llm.context_length import ContextLengthExceeded

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.side_effect = ContextLengthExceeded(
        "Multimodal input uses 32 tokens, leaving no output capacity within "
        "max_model_len=32"
    )

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": stream,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": "unused"}],
                        }
                    ],
                }
            )
        )

    assert exc.value.status_code == 400
    assert exc.value.detail == "Request exceeds the model's configured context length."
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_rejects_actor_wrapped_vllm_context_before_stream(
    monkeypatch, stream
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.side_effect = RuntimeError(
        "[address=10.0.0.1:12345, pid=6789] The decoder prompt "
        "(length 5000) is longer than the maximum model length of 4096."
    )

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": stream,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": "unused"}],
                        }
                    ],
                }
            )
        )

    assert exc.value.status_code == 400
    assert exc.value.detail == "Request exceeds the model's configured context length."
    assert "address" not in exc.value.detail
    assert "pid" not in exc.value.detail
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_completion_rejects_structured_context_before_stream(
    monkeypatch, stream, caplog
):
    caplog.set_level(logging.INFO, logger="xinference.api.restful_api")
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = {
        "_xinference_error": {
            "version": 1,
            "operation": "multimodal_preflight",
            "kind": "context_length_exceeded",
            "message": "worker-private context",
            "input_tokens": 5000,
            "max_model_len": 4096,
            "stage": "base_prompt_budget",
            "diagnostic_code": "BASE_PROMPT_EXHAUSTS_CONTEXT",
        }
    }

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": stream,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": "unused"}],
                        }
                    ],
                }
            )
        )

    assert exc.value.status_code == 400
    assert exc.value.detail == "Request exceeds the model's configured context length."
    assert "worker-private" not in exc.value.detail
    assert "stage=base_prompt_budget" in caplog.text
    assert "diagnostic_code=BASE_PROMPT_EXHAUSTS_CONTEXT" in caplog.text
    assert "input_tokens=5000" in caplog.text
    assert "max_model_len=4096" in caplog.text
    assert "worker-private" not in caplog.text
    model.chat.assert_not_awaited()


def test_structured_preflight_diagnostic_log_sanitizes_untrusted_fields(caplog):
    from ...api.restful_api import RESTfulAPI

    caplog.set_level(logging.WARNING, logger="xinference.api.restful_api")
    with pytest.raises(HTTPException) as exc:
        RESTfulAPI._handle_structured_preflight_error(
            {
                "version": 1,
                "operation": "bad\nprivate-operation",
                "kind": "invalid_multimodal_input",
                "stage": "bad\nprivate-stage",
                "diagnostic_code": "bad\nprivate-code",
                "engine_error_type": "Bad\nPrivateError",
                "input_tokens": "263012",
                "max_model_len": True,
                "message": "private prompt and base64 data",
            }
        )

    assert exc.value.status_code == 400
    assert "operation=unknown" in caplog.text
    assert "stage=unknown" in caplog.text
    assert "diagnostic_code=unknown" in caplog.text
    assert "engine_error_type=unknown" in caplog.text
    assert "input_tokens=None" in caplog.text
    assert "max_model_len=None" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.asyncio
async def test_chat_completion_rejects_structured_invalid_multimodal_input(
    monkeypatch,
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = {
        "_xinference_error": {
            "version": 1,
            "operation": "multimodal_preflight",
            "kind": "invalid_multimodal_input",
            "message": "worker-private validation detail",
        }
    }

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": True,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": "unused"}],
                        }
                    ],
                }
            )
        )

    assert exc.value.status_code == 400
    assert exc.value.detail == "Invalid multimodal input or processing parameters."
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_completion_structured_preflight_unavailable_fails_closed(
    monkeypatch,
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = {
        "_xinference_error": {
            "version": 1,
            "operation": "multimodal_preflight",
            "kind": "preflight_unavailable",
            "message": "worker-private failure",
        }
    }
    image = {"type": "image_url", "image_url": {"url": "unused"}}

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": [image, image, image]}],
                }
            )
        )

    assert exc.value.status_code == 503
    assert exc.value.detail == (
        "Multimodal request preflight is temporarily unavailable."
    )
    assert "worker-private" not in exc.value.detail
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_completion_structured_unsupported_uses_compat_limit(monkeypatch):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = {
        "_xinference_error": {
            "version": 1,
            "operation": "multimodal_preflight",
            "kind": "unsupported",
            "message": "worker-private capability detail",
        }
    }
    image = {"type": "image_url", "image_url": {"url": "unused"}}

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": [image, image, image]}],
                }
            )
        )

    assert exc.value.status_code == 400
    assert "At most 2 image(s)" in exc.value.detail
    assert "worker-private" not in exc.value.detail
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_completion_stream_sanitizes_worker_error(monkeypatch):
    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    api = RESTfulAPI("localhost", "localhost", 9997)
    mock_supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.resolve_token_router_runtime = AsyncMock(return_value=None)
    model = AsyncMock()
    model.uid = b"test-rep0"

    async def stream_error():
        yield "ignored"
        raise RuntimeError("[address=10.0.0.1:12345, pid=6789] invalid request")

    model.chat = AsyncMock(return_value=stream_error())
    mock_supervisor.get_model = AsyncMock(return_value=model)
    mock_supervisor.describe_model = AsyncMock(return_value={"model_family": "qwen3.8"})

    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    result = response.body_iterator
    assert await anext(result) == "ignored"
    error = await anext(result)
    assert error["data"] == json.dumps({"error": api._chat_completion_error_detail()})
    assert "address" not in error["data"]
    assert "pid" not in error["data"]
    await result.aclose()


@pytest.mark.asyncio
async def test_chat_completion_does_not_apply_strict_role_validation_to_other_models(
    monkeypatch,
):
    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    api = RESTfulAPI("localhost", "localhost", 9997)
    mock_supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.resolve_token_router_runtime = AsyncMock(return_value=None)
    model = AsyncMock()
    model.uid = b"test-rep0"
    model.chat = AsyncMock(return_value="{}")
    mock_supervisor.get_model = AsyncMock(return_value=model)
    mock_supervisor.describe_model = AsyncMock(return_value={"model_family": "other"})

    response = await api.create_chat_completion(
        _DummyRequest(
            {"model": "test", "messages": [{"role": "developer", "content": "hi"}]}
        )
    )
    assert response.status_code == 200
    model.chat.assert_called_once()


@pytest.mark.asyncio
async def test_chat_completion_sanitizes_worker_error(monkeypatch):
    from fastapi import HTTPException

    from ...api.restful_api import RESTfulAPI

    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    api = RESTfulAPI("localhost", "localhost", 9997)
    mock_supervisor = AsyncMock()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.resolve_token_router_runtime = AsyncMock(return_value=None)
    model = AsyncMock()
    model.uid = b"test-rep0"
    model.chat = AsyncMock(
        side_effect=RuntimeError("[address=10.0.0.1:12345, pid=6789] invalid request")
    )
    mock_supervisor.get_model = AsyncMock(return_value=model)
    mock_supervisor.describe_model = AsyncMock(return_value={"model_family": "qwen3.8"})

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {"model": "test", "messages": [{"role": "user", "content": "hi"}]}
            )
        )
    assert exc.value.status_code == 500
    assert exc.value.detail == api._chat_completion_error_detail()
    assert "address" not in exc.value.detail
    assert "pid" not in exc.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("context_error", [False, True])
async def test_chat_completion_limit_errors_do_not_expose_worker_metadata(
    monkeypatch, stream, context_error
):
    from ...model.llm.context_length import ContextLengthExceeded

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    model.is_vllm_backend = AsyncMock(return_value=False)
    error_cls = ContextLengthExceeded if context_error else RuntimeError
    reason = "Context length exceeded" if context_error else "Rate limit reached"
    model.chat.side_effect = error_cls(f"[address=10.0.0.1:12345, pid=6789] {reason}")
    api._report_error_event = AsyncMock()
    request = _DummyRequest(
        {
            "model": "test",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    if stream:
        response = await api.create_chat_completion(request)
        body = response.body_iterator
        error = await anext(body)
        assert json.loads(error["data"]) == {
            "error": (
                "Request exceeds the model's configured context length."
                if context_error
                else "Rate limit reached"
            )
        }
        assert "address" not in error["data"]
        assert "pid" not in error["data"]
        await body.aclose()
    else:
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == (400 if context_error else 429)
        assert exc.value.detail == (
            "Request exceeds the model's configured context length."
            if context_error
            else "Rate limit reached"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,during_iteration", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "reason,detail,status",
    [
        (
            "The decoder prompt (length 5000) is longer than the maximum model length of 4096.",
            "Request exceeds the model's configured context length.",
            400,
        ),
        (
            "The decoder prompt (length 4096) plus the number of requested output tokens (at least 1) is longer than the maximum model length of 4096.",
            "Request exceeds the model's configured context length.",
            400,
        ),
        (
            "This model's maximum context length is 4096 tokens. However, your prompt contains at least 4097 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.",
            "Request exceeds the model's configured context length.",
            400,
        ),
        ("Invalid base64 data URI", "Invalid media data URI.", 400),
        ("Invalid base64 data URI for video_url", "Invalid media data URI.", 400),
        (
            "This vLLM V1 version does not support cache_salt",
            "The model backend does not support cache_salt for this request.",
            400,
        ),
        (
            "cache_salt on legacy vLLM requires Xavier",
            "The model backend does not support cache_salt for this request.",
            400,
        ),
        (
            "cache_salt is not supported by this model engine",
            "The model backend does not support cache_salt for this request.",
            400,
        ),
        (
            "Unknown validation failure with secret-token",
            "The chat completion request failed. Check the server logs for details.",
            500,
        ),
    ],
)
async def test_chat_completion_worker_validation_errors(
    monkeypatch, stream, during_iteration, reason, detail, status
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=False)
    error = ValueError(f"[address=10.0.0.1:12345, pid=6789] {reason}")
    api._report_error_event = AsyncMock()

    async def broken_stream():
        yield "first"
        raise error

    if during_iteration:
        model.chat.return_value = broken_stream()
    else:
        model.chat.side_effect = error
    request = _DummyRequest(
        {
            "model": "test",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    if stream:
        response = await api.create_chat_completion(request)
        assert response.status_code == 200
        body = response.body_iterator
        if during_iteration:
            assert await anext(body) == "first"
        assert json.loads((await anext(body))["data"]) == {"error": detail}
        await body.aclose()
    else:
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == status
        assert exc.value.detail == detail
    api._report_error_event.assert_any_await("test", str(error))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,during_iteration", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "reason,context_error",
    [
        ("Unknown validation failure with secret-token", False),
        (
            "The decoder prompt (length 5000) is longer than the maximum model length of 4096.",
            True,
        ),
        # vLLM >= 0.32 rejects overlong prompts in its renderer.
        (
            "This model's maximum context length is 4096 tokens. However, your prompt contains at least 4097 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. (parameter=input_tokens, value=4097)",
            True,
        ),
    ],
)
async def test_chat_completion_native_vllm_validation_error(
    monkeypatch, stream, during_iteration, reason, context_error
):
    # vLLM >= 0.31 uses its own Exception subclass instead of ValueError.
    # Keep this API regression independent of the optional GPU engine install.
    validation_type = type(
        "VLLMValidationError", (Exception,), {"__module__": "vllm.exceptions"}
    )
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    error = validation_type(f"[address=10.0.0.1:12345, pid=6789] {reason}")
    api._report_error_event = AsyncMock()
    detail = (
        "Request exceeds the model's configured context length."
        if context_error
        else api._chat_completion_error_detail()
    )

    async def broken_stream():
        yield "first"
        raise error

    if during_iteration:
        model.chat.return_value = broken_stream()
    else:
        model.chat.side_effect = error
    request = _DummyRequest(
        {
            "model": "test",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    if stream:
        response = await api.create_chat_completion(request)
        assert response.status_code == 200
        body = response.body_iterator
        if during_iteration:
            assert await anext(body) == "first"
        assert json.loads((await anext(body))["data"]) == {"error": detail}
        await body.aclose()
    else:
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == (400 if context_error else 500)
        assert exc.value.detail == detail
    api._report_error_event.assert_any_await("test", str(error))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vllm_backend,list_content", [(False, True), (True, False), (True, True)]
)
async def test_chat_completion_skips_unneeded_multimodal_rpc(
    monkeypatch, vllm_backend, list_content
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=vllm_backend)
    content = [{"type": "text", "text": "hi"}] if list_content else "hi"
    response = await api.create_chat_completion(
        _DummyRequest(
            {"model": "test", "messages": [{"role": "user", "content": content}]}
        )
    )
    assert response.status_code == 200
    model.preflight_multimodal_request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits", [None, [], {"image": -1}, {"image": "0"}, {"image": False}]
)
async def test_chat_completion_ignores_unavailable_or_invalid_multimodal_limits(
    monkeypatch, limits
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = {
        "mode": "explicit_limit",
        "limits": limits,
        "input_tokens": None,
        "max_model_len": 4096,
        "effective_max_tokens": None,
    }
    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": "unused"}]}
                ],
            }
        )
    )
    assert response.status_code == 200
    model.chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_completion_multimodal_rpc_failure_fails_closed(monkeypatch):
    import xoscar as xo

    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.side_effect = xo.ServerClosed(
        "private worker address"
    )
    image = {"type": "image_url", "image_url": {"url": "unused"}}
    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": [image, image, image]}],
                }
            )
        )
    assert exc.value.status_code == 503
    assert exc.value.detail == (
        "Multimodal request preflight is temporarily unavailable."
    )
    assert "private worker address" not in exc.value.detail
    model.preflight_multimodal_request.assert_awaited_once()
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_completion_invalid_preflight_response_fails_closed(monkeypatch):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "other"})
    model.is_vllm_backend = AsyncMock(return_value=True)
    model.preflight_multimodal_request.return_value = b"not-json"

    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "stream": True,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": "unused"}],
                        }
                    ],
                }
            )
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Multimodal request preflight failed."
    model.chat.assert_not_awaited()


@pytest.mark.parametrize("item_type", ["image", "video", "audio"])
@pytest.mark.parametrize("url_part", [False, True])
def test_count_multimodal_items_handles_url_and_direct_parts(item_type, url_part):
    from ...api.restful_api import RESTfulAPI

    key = f"{item_type}_url" if url_part else item_type
    part = {"type": key, key: "unused"}
    messages = [
        {"role": "user", "content": [part, {"type": "text", "text": "hi"}, None]},
        {"role": "assistant", "content": "text"},
        {"role": "user", "content": [part]},
    ]
    assert RESTfulAPI._count_multimodal_items(messages, item_type) == 2


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(None, id="missing"),
        pytest.param([], id="invalid-model-config"),
        pytest.param({}, id="unset-limit"),
        pytest.param({"limit_mm_per_prompt": None}, id="none-limit"),
        pytest.param({"limit_mm_per_prompt": []}, id="invalid-limit"),
    ],
)
def test_multimodal_limit_getters_without_config(config):
    from ...core.model import ModelActor
    from ...model.llm.vllm.core import VLLMModel

    backend = object.__new__(VLLMModel)
    backend._model_config = config
    assert VLLMModel.get_limit_mm_per_prompt(backend) is None
    assert ModelActor.get_limit_mm_per_prompt(SimpleNamespace(_model=backend)) is None
    assert ModelActor.get_limit_mm_per_prompt(SimpleNamespace(_model=object())) is None


@pytest.mark.platform_slow
def test_launch_model_async(setup):
    endpoint, _ = setup
    url = f"{endpoint}/v1/models?wait_ready=false"

    payload = {
        "model_uid": "test_qwen_15",
        "model_engine": "llama.cpp",
        "model_name": "qwen1.5-chat",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
        "n_ctx": 128,
        "n_parallel": 1,
        "use_mmap": True,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_qwen_15"

    status_url = f"{endpoint}/v1/models/instances?model_uid=test_qwen_15"
    progress_url = f"{endpoint}/v1/models/test_qwen_15/progress"
    while True:
        response = requests.get(status_url)
        response_data = response.json()
        assert len(response_data) == 1
        res = response_data[0]
        progress = requests.get(progress_url).json()
        assert progress["progress"] is not None
        if res["status"] == "READY":
            assert progress["progress"] == 1.0
            break
        time.sleep(2)

    # delete again
    url = f"{endpoint}/v1/models/test_qwen_15"
    requests.delete(url)

    response = requests.get(status_url)
    assert len(response.json()) == 0


@pytest.mark.platform_slow
def test_cancel_launch_model(setup):
    endpoint, _ = setup
    url = f"{endpoint}/v1/models?wait_ready=false"

    payload = {
        "model_uid": "test_qwen_25",
        "model_engine": "llama.cpp",
        "model_name": "qwen2.5-instruct",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
        "n_ctx": 128,
        "n_parallel": 1,
        "use_mmap": True,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_qwen_25"

    status_url = f"{endpoint}/v1/models/instances?model_uid=test_qwen_25"
    cancel_url = f"{endpoint}/v1/models/test_qwen_25/cancel"

    cancel_called = False

    while True:
        response = requests.get(status_url)
        response_data = response.json()[0]

        if response_data["status"] == "CREATING":
            if not cancel_called:
                requests.post(cancel_url)
                cancel_called = True
            continue
        else:
            assert response_data["status"] == "ERROR"
            break


@pytest.mark.platform_slow
def test_events(setup):
    endpoint, _ = setup
    url = f"{endpoint}/v1/models"

    payload = {
        "model_uid": "test_qwen_25",
        "model_engine": "llama.cpp",
        "model_name": "qwen2.5-instruct",
        "model_size_in_billions": "0_5",
        "quantization": "q4_0",
        "n_ctx": 128,
        "n_parallel": 1,
        "use_mmap": True,
    }

    response = requests.post(url, json=payload)
    response_data = response.json()
    model_uid_res = response_data["model_uid"]
    assert model_uid_res == "test_qwen_25"

    events_url = f"{endpoint}/v1/models/test_qwen_25/events"
    response = requests.get(events_url)
    response_data = response.json()
    # [{'event_type': 'INFO', 'event_ts': 1705896156, 'event_content': 'Launch model'}]
    assert len(response_data) == 1
    assert "Launch" in response_data[0]["event_content"]

    # delete again
    url = f"{endpoint}/v1/models/test_qwen_25"
    response = requests.delete(url)
    response.raise_for_status()

    response = requests.get(events_url)
    response_data = response.json()
    # [{'event_type': 'INFO', 'event_ts': 1705896215, 'event_content': 'Launch model'},
    #  {'event_type': 'INFO', 'event_ts': 1705896215, 'event_content': 'Terminate model'}]
    assert len(response_data) == 2
    assert "Terminate" in response_data[1]["event_content"]


@pytest.mark.platform_slow
def test_launch_model_by_version(setup):
    endpoint, supervisor_addr = setup
    url = f"{endpoint}/v1/models/instance"

    model_version = "qwen1.5-chat--0_5B--ggufv2--q4_0"

    payload = {
        "model_uid": "test_qwen15",
        "model_engine": "llama.cpp",
        "model_type": "LLM",
        "model_version": model_version,
    }
    response = requests.post(url, json=payload)
    assert response.json()["model_uid"] == "test_qwen15"

    url_version = f"{endpoint}/v1/models/LLM/qwen1.5-chat/versions"
    response = requests.get(url_version)
    versions = response.json()

    has_version = False
    for info in versions:
        if info["model_version"] == model_version:
            has_version = True
            assert info["cache_status"] is True
            assert info["model_file_location"] is not None
            assert isinstance(info["model_file_location"], dict)
            assert supervisor_addr in info["model_file_location"]
            assert os.path.exists(info["model_file_location"][supervisor_addr])
            break
    assert has_version is True

    # delete again
    url = f"{endpoint}/v1/models/test_qwen15"
    requests.delete(url)


def test_builtin_families(setup):
    endpoint, supervisor_addr = setup
    url = f"{endpoint}/v1/models/families"

    response = requests.get(url)
    families = response.json()
    test_abilities = [
        "generate",
        "chat",
        "vision",
        "reasoning",
        "tools",
        "audio",
        "omni",
        "hybrid",
    ]
    assert all(ability in families for ability in test_abilities)
    assert "qwen3" in families["hybrid"]


@pytest.fixture
def anthropic_setup():
    """Setup for Anthropic format conversion tests"""

    # Create a mock handler with the conversion method
    class MockHandler:
        def _convert_openai_to_anthropic(
            self, openai_response: dict, model: str
        ) -> dict:
            from ...api.restful_api import RESTfulAPI

            # Create a temporary RESTfulAPI instance to access the method
            app = RESTfulAPI("test_supervisor_address", "test_host", 12345)
            return app._convert_openai_to_anthropic(openai_response, model)

    # Sample OpenAI responses for testing
    sample_openai_response_with_tools = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Beijing"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
                "index": 0,
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }

    sample_openai_response_without_tools = {
        "choices": [
            {
                "message": {
                    "content": "Hello, how can I help you?",
                    "tool_calls": [],
                },
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }

    return (
        MockHandler(),
        sample_openai_response_with_tools,
        sample_openai_response_without_tools,
    )


def test_normalize_anthropic_messages_top_level_string():
    """Top-level `system` string becomes a leading system message."""
    from ...api.restful_api import RESTfulAPI

    result = RESTfulAPI._normalize_anthropic_messages(
        "Be concise.", [{"role": "user", "content": "Hi"}]
    )
    assert result == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
    ]


def test_normalize_anthropic_messages_strips_billing_header():
    """Claude Code's per-request billing header block is dropped."""
    from ...api.restful_api import RESTfulAPI

    result = RESTfulAPI._normalize_anthropic_messages(
        [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.160"},
            {"type": "text", "text": "You are Claude Code."},
        ],
        [{"role": "user", "content": "Hi"}],
    )
    assert result[0] == {"role": "system", "content": "You are Claude Code."}
    assert result[1] == {"role": "user", "content": "Hi"}


def test_normalize_anthropic_messages_inline_system_merged():
    """Inline `role: system` messages are merged with the top-level prompt and
    removed from the message list (Claude Code >= 2.1.154 compatibility)."""
    from ...api.restful_api import RESTfulAPI

    result = RESTfulAPI._normalize_anthropic_messages(
        "Top.",
        [
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Inline."},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "A."},
                    {"type": "text", "text": "B."},
                ],
            },
        ],
    )
    assert result == [
        {"role": "system", "content": "Top.\nInline.\nA.\nB."},
        {"role": "user", "content": "Hi"},
    ]


def test_normalize_anthropic_messages_no_system_unchanged():
    """Requests without any system content are passed through unchanged."""
    from ...api.restful_api import RESTfulAPI

    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Yo"},
    ]
    assert RESTfulAPI._normalize_anthropic_messages(None, messages) == messages


def test_convert_openai_to_anthropic_with_tools(anthropic_setup):
    """Test conversion of OpenAI response with tool calls to Anthropic format"""
    handler, sample_openai_response_with_tools, _ = anthropic_setup
    result = handler._convert_openai_to_anthropic(
        sample_openai_response_with_tools, "test-model"
    )

    # Verify basic structure
    assert result["type"] == "message"
    assert result["role"] == "assistant"
    assert result["model"] == "test-model"
    assert result["stop_reason"] == "tool_use"

    # Verify content blocks
    assert len(result["content"]) == 1
    content_block = result["content"][0]
    assert content_block["type"] == "tool_use"
    assert content_block["name"] == "get_weather"
    assert content_block["input"] == {"city": "Beijing"}
    assert "id" in content_block
    assert content_block["cache_control"] == {"type": "ephemeral"}

    # Verify usage stats
    assert result["usage"]["input_tokens"] == 50
    assert result["usage"]["output_tokens"] == 20


def test_convert_openai_to_anthropic_without_tools(anthropic_setup):
    """Test conversion of OpenAI response without tool calls to Anthropic format"""
    handler, _, sample_openai_response_without_tools = anthropic_setup
    result = handler._convert_openai_to_anthropic(
        sample_openai_response_without_tools, "test-model"
    )

    # Verify basic structure
    assert result["type"] == "message"
    assert result["role"] == "assistant"
    assert result["model"] == "test-model"
    assert result["stop_reason"] == "stop"

    # Verify content blocks
    assert len(result["content"]) == 1
    content_block = result["content"][0]
    assert content_block["type"] == "text"
    assert content_block["text"] == "Hello, how can I help you?"

    # Verify usage stats
    assert result["usage"]["input_tokens"] == 10
    assert result["usage"]["output_tokens"] == 10


def test_convert_openai_to_anthropic_mixed_content(anthropic_setup):
    """Test conversion of OpenAI response with both text and tool calls"""
    handler, _, _ = anthropic_setup
    openai_response = {
        "choices": [
            {
                "message": {
                    "content": "I'll help you check the weather.",
                    "tool_calls": [
                        {
                            "id": "call_456",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Shanghai"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
                "index": 0,
            }
        ],
        "usage": {"prompt_tokens": 60, "completion_tokens": 30, "total_tokens": 90},
    }

    result = handler._convert_openai_to_anthropic(openai_response, "test-model")

    # Verify basic structure
    assert result["type"] == "message"
    assert result["role"] == "assistant"
    assert result["model"] == "test-model"
    assert result["stop_reason"] == "tool_use"

    # Verify content blocks (should have both text and tool_use)
    assert len(result["content"]) == 2

    # First block should be text
    text_block = result["content"][0]
    assert text_block["type"] == "text"
    assert text_block["text"] == "I'll help you check the weather."

    # Second block should be tool_use
    tool_block = result["content"][1]
    assert tool_block["type"] == "tool_use"
    assert tool_block["name"] == "get_weather"
    assert tool_block["input"] == {"city": "Shanghai"}


def test_convert_openai_to_anthropic_multiple_tools(anthropic_setup):
    """Test conversion of OpenAI response with multiple tool calls"""
    handler, _, _ = anthropic_setup
    openai_response = {
        "choices": [
            {
                "message": {
                    "content": "I'll help you with both tasks.",
                    "tool_calls": [
                        {
                            "id": "call_789",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Beijing"}',
                            },
                        },
                        {
                            "id": "call_790",
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": '{"timezone": "UTC"}',
                            },
                        },
                    ],
                },
                "finish_reason": "tool_calls",
                "index": 0,
            }
        ],
        "usage": {
            "prompt_tokens": 80,
            "completion_tokens": 40,
            "total_tokens": 120,
        },
    }

    result = handler._convert_openai_to_anthropic(openai_response, "test-model")

    # Verify content blocks
    assert len(result["content"]) == 3  # 1 text + 2 tool_use blocks

    # Check tool blocks
    tool_blocks = [block for block in result["content"] if block["type"] == "tool_use"]
    assert len(tool_blocks) == 2

    # Verify first tool
    assert tool_blocks[0]["name"] == "get_weather"
    assert tool_blocks[0]["input"] == {"city": "Beijing"}

    # Verify second tool
    assert tool_blocks[1]["name"] == "get_time"
    assert tool_blocks[1]["input"] == {"timezone": "UTC"}


def test_convert_openai_to_anthropic_empty_response(anthropic_setup):
    """Test conversion of empty OpenAI response"""
    handler, _, _ = anthropic_setup
    empty_response = {"choices": []}
    result = handler._convert_openai_to_anthropic(empty_response, "test-model")

    # Should still have basic structure
    assert result["type"] == "message"
    assert result["role"] == "assistant"
    assert result["model"] == "test-model"
    assert result["stop_reason"] == "stop"
    assert result["content"] == []


def test_convert_openai_to_anthropic_invalid_tool_arguments(anthropic_setup):
    """Test handling of invalid tool arguments JSON"""
    handler, _, _ = anthropic_setup
    openai_response = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_invalid",
                            "type": "function",
                            "function": {
                                "name": "test_tool",
                                "arguments": "invalid json {",
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
                "index": 0,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }

    # Should not raise exception, should handle gracefully
    result = handler._convert_openai_to_anthropic(openai_response, "test-model")

    # Verify structure is maintained even with invalid JSON
    assert result["type"] == "message"
    assert len(result["content"]) == 1
    tool_block = result["content"][0]
    assert tool_block["type"] == "tool_use"
    assert tool_block["name"] == "test_tool"
    # Invalid JSON should result in empty dict
    assert tool_block["input"] == {}


def test_anthropic_tools_response_format(anthropic_setup):
    """Test that the response format matches Anthropic API specification"""
    handler, sample_openai_response_with_tools, _ = anthropic_setup
    result = handler._convert_openai_to_anthropic(
        sample_openai_response_with_tools, "test-model"
    )

    # Verify required fields according to Anthropic API spec
    required_fields = [
        "id",
        "type",
        "role",
        "content",
        "model",
        "stop_reason",
        "usage",
    ]
    for field in required_fields:
        assert field in result

    # Verify field types
    assert isinstance(result["id"], str)
    assert result["type"] == "message"
    assert result["role"] == "assistant"
    assert isinstance(result["content"], list)
    assert isinstance(result["model"], str)
    assert result["stop_reason"] in ["stop", "tool_use"]
    assert isinstance(result["usage"], dict)

    # Verify usage structure
    usage_fields = [
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ]
    for field in usage_fields:
        assert field in result["usage"]


@pytest.fixture
def anthropic_api():
    """Create RESTfulAPI instance for testing"""
    from ...api.restful_api import RESTfulAPI

    return RESTfulAPI("localhost", "localhost", 9997)


@pytest.fixture
def mock_supervisor():
    """Mock supervisor reference"""
    supervisor = AsyncMock()
    return supervisor


@pytest.fixture
def sample_models():
    """Sample models data for testing"""
    return {
        "model1": {
            "model_name": "claude-3-sonnet",
            "model_type": "LLM",
            "context_length": 8192,
            "model_format": "pytorch",
            "model_size_in_billions": 7,
            "quantization": "none",
        },
        "model2": {
            "model_name": "claude-3-haiku",
            "model_type": "LLM",
            "context_length": 4096,
            "model_format": "pytorch",
            "model_size_in_billions": 3,
            "quantization": "none",
        },
    }


@pytest.mark.asyncio
async def test_anthropic_list_models(anthropic_api, mock_supervisor, sample_models):
    """Test anthropic_list_models endpoint"""
    # Mock the supervisor
    anthropic_api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.list_models = AsyncMock(return_value=sample_models)

    # Call the method
    response = await anthropic_api.anthropic_list_models()

    # Verify response
    assert response.status_code == 200
    data = json.loads(response.body.decode())

    # Anthropic's List Models response is a page object.
    assert data["has_more"] is False
    assert data["first_id"] == "model1"
    assert data["last_id"] == "model2"
    models = data["data"]
    assert len(models) == 2
    assert models[0]["id"] == "model1"
    assert models[0]["object"] == "model"
    assert models[0]["display_name"] == "claude-3-sonnet"
    assert models[0]["type"] == "model"
    assert models[0]["created_at"] == "1970-01-01T00:00:00Z"
    assert models[0]["lifecycle"] == "active"
    assert models[0]["max_tokens"] == 8192


@pytest.mark.asyncio
async def test_anthropic_list_models_empty(anthropic_api, mock_supervisor):
    anthropic_api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.list_models = AsyncMock(return_value={})

    response = await anthropic_api.anthropic_list_models()

    assert json.loads(response.body.decode()) == {
        "data": [],
        "first_id": None,
        "last_id": None,
        "has_more": False,
    }


@pytest.mark.asyncio
async def test_anthropic_get_model_found(anthropic_api, mock_supervisor, sample_models):
    """Test anthropic_get_model endpoint when model exists"""
    # Mock the supervisor
    anthropic_api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.list_models = AsyncMock(return_value=sample_models)

    # Call the method
    response = await anthropic_api.anthropic_get_model("model1")

    # Verify response
    assert response.status_code == 200
    data = json.loads(response.body.decode())

    assert data["id"] == "model1"
    assert data["object"] == "model"
    assert data["display_name"] == "claude-3-sonnet"
    assert data["type"] == "model"
    assert data["created_at"] == "1970-01-01T00:00:00Z"
    assert data["lifecycle"] == "active"
    assert data["max_tokens"] == 8192
    assert data["model_name"] == "claude-3-sonnet"


@pytest.mark.asyncio
async def test_anthropic_models_format_compatibility(
    anthropic_api, mock_supervisor, sample_models
):
    """Test that Anthropic models endpoint format is compatible with Anthropic API"""
    # Mock the supervisor
    anthropic_api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.list_models = AsyncMock(return_value=sample_models)

    # Test list models
    response = await anthropic_api.anthropic_list_models()
    data = json.loads(response.body.decode())

    # Verify Anthropic format
    for model in data["data"]:
        # Required fields for Anthropic models API
        assert "id" in model
        assert "object" in model
        assert model["object"] == "model"
        assert "created" in model
        assert "display_name" in model
        assert "type" in model
        assert "max_tokens" in model

        # Verify types
        assert model["type"] == "model"
        assert isinstance(model["id"], str)
        assert isinstance(model["created"], int)
        assert isinstance(model["created_at"], str)
        assert isinstance(model["display_name"], str)
        assert isinstance(model["type"], str)
        assert isinstance(model["max_tokens"], int)


@pytest.mark.asyncio
async def test_anthropic_models_include_original_fields(
    anthropic_api, mock_supervisor, sample_models
):
    """Test that original model fields are preserved in Anthropic response"""
    # Mock the supervisor
    anthropic_api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    mock_supervisor.list_models = AsyncMock(return_value=sample_models)

    # Test get model
    response = await anthropic_api.anthropic_get_model("model1")
    data = json.loads(response.body.decode())

    # Verify original fields are preserved
    assert data["model_name"] == "claude-3-sonnet"
    assert data["model_type"] == "LLM"
    assert data["context_length"] == 8192
    assert data["model_format"] == "pytorch"
    assert data["model_size_in_billions"] == 7
    assert data["quantization"] == "none"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "name,effort,expected",
    [
        ("glm-5.3", "high", "high"),
        # OpenAI clients send "medium" by default; it resolves through the
        # declared alias instead of failing with HTTP 400.
        ("glm-5.3", "medium", "high"),
        ("DeepSeek-V4.1-Flash-1017", "high", 75),
        ("DeepSeek-V4.1-Flash-1017", "medium", 62),
        ("DeepSeek-V4.1-Flash", "medium", 62),
        ("DeepSeek-V4.1-Flash-1017", 37, 37),
    ],
)
async def test_native_effort_forwarded_before_stream(
    monkeypatch, stream, name, effort, expected
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": name})
    response = await api.create_chat_completion(
        _DummyRequest(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": effort,
                "stream": stream,
            }
        )
    )
    assert response.status_code == 200
    if stream:
        # Validation happens before the response body starts generation.
        model.chat.assert_not_called()
    else:
        config = model.chat.call_args.args[1]
        assert config["chat_template_kwargs"]["reasoning_effort"] == expected
        assert "reasoning_effort" not in config


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "family,controls,runtime,error",
    [
        ("DeepSeek-V4.1-Flash", {"thinking": True}, "ready", None),
        ("DeepSeek-V4.1-Flash-1017", {"reasoning_effort": "high"}, "ready", None),
        ("DeepSeek-V4.1-Flash-1214", {"reasoning_effort": "high"}, "ready", None),
        (
            "DeepSeek-V4.1-Flash",
            {"enable_thinking": False, "reasoning_effort": "high"},
            "ready",
            None,
        ),
        ("DeepSeek-V4.1-Flash", {}, "ready", None),
        ("DeepSeek-V4.1-Flash", {"reasoning_effort": "none"}, "ready", None),
        ("DeepSeek-V4.1-Flash", {"reasoning_effort": "high"}, "thinking-off", None),
        ("DeepSeek-V4.1-Flash", {"enable_thinking": True}, "no-tags", None),
        ("DeepSeek-V4.1-Flash", {"enable_thinking": True}, "no-plugin", None),
        (
            "DeepSeek-V4.1-Flash",
            {"enable_thinking": True},
            "no-schema",
            "requires a schema object",
        ),
        (
            "DeepSeek-V4.1-Flash",
            {"enable_thinking": True},
            "guided-conflict",
            "cannot use other guided constraints",
        ),
        ("qwen4-35b-a3b", {"reasoning_effort": "none"}, "no-plugin", None),
        ("Hy-MT2-30B-A3B", {"reasoning_effort": "no_think"}, "no-tags", None),
        ("gpt-oss", {"reasoning_effort": "medium"}, "no-plugin", None),
        ("qwen2.5-instruct", {"enable_thinking": True}, "no-tags", None),
    ],
)
async def test_json_schema_thinking_preflight(
    monkeypatch, stream, family, controls, runtime, error
):
    from ...model.llm import BUILTIN_LLM_FAMILIES
    from ...model.llm.reasoning_parser import ReasoningParser
    from ...model.llm.utils import ChatModelMixin
    from ...model.llm.vllm import core as vllm_core

    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": family, "model_engine": "vLLM"}
    )
    model.is_vllm_backend.return_value = True
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend.model_family = next(
        (spec for spec in BUILTIN_LLM_FAMILIES if spec.model_name == family),
        SimpleNamespace(model_name=family, reasoning_effort=None),
    )
    backend.reasoning_parser = (
        None
        if runtime == "no-tags"
        else ReasoningParser(
            reasoning_start_tag="<think>",
            reasoning_end_tag="</think>",
            enable_thinking=runtime != "thinking-off",
        )
    )
    backend._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser=None if runtime == "no-plugin" else "xinference_auto"
            ),
        )
    )
    monkeypatch.setattr(vllm_core, "StructuredOutputsParams", object)

    async def preflight(config, **kwargs):
        try:
            return backend.prepare_reasoning_request(config)
        except ValueError as exc:
            return {"error": {"status": 400, "message": str(exc)}}

    model.prepare_reasoning_request.side_effect = preflight
    schema = {"name": "answer", "strict": True}
    if runtime != "no-schema":
        schema["schema"] = {"type": "object"}
    request = _DummyRequest(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
            "response_format": {"type": "json_schema", "json_schema": schema},
            "chat_template_kwargs": controls,
            **({"guided_regex": "x"} if runtime == "guided-conflict" else {}),
        }
    )
    if error is not None:
        with pytest.raises(HTTPException, match=error) as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == 400
        model.chat.assert_not_called()
        return

    response = await api.create_chat_completion(request)
    assert response.status_code == 200
    explicit_thinking = (
        family.startswith("DeepSeek")
        and (
            controls.get("enable_thinking") is True
            or controls.get("thinking") is True
            or controls.get("reasoning_effort") == "high"
        )
        and controls.get("enable_thinking") is not False
    )
    if explicit_thinking:
        model.prepare_reasoning_request.assert_awaited_once()
    else:
        model.prepare_reasoning_request.assert_not_called()
    if stream:
        model.chat.assert_not_called()
    else:
        config = dict(model.chat.call_args.args[1])
        context = (
            ChatModelMixin._get_chat_template_kwargs_from_generate_config(config) or {}
        )
        if family == "qwen4-35b-a3b":
            assert context["reasoning_effort"] == "off"
        if family == "Hy-MT2-30B-A3B":
            assert context["reasoning_effort"] == "no_think"
        backend._prepare_openai_json_thinking(config, anthropic=False)
        assert bool(config.get("_structured_reasoning")) == (
            explicit_thinking and runtime == "ready"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "endpoint,variant",
    [
        ("chat", "missing-schema"),
        ("chat", "guided-conflict"),
        ("responses", "thinking-toggle"),
        ("responses", "reasoning-effort"),
    ],
)
async def test_deepseek_json_thinking_returns_specific_request_error(
    monkeypatch, stream, endpoint, variant
):
    from inspect import unwrap

    from ...model.llm import BUILTIN_LLM_FAMILIES
    from ...model.llm.reasoning_parser import ReasoningParser
    from ...model.llm.vllm import core as vllm_core
    from ..model import ModelActor

    family = "DeepSeek-V4.1-Flash"
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": family, "model_engine": "vLLM"}
    )
    model.is_vllm_backend.return_value = True
    monkeypatch.setattr(vllm_core, "StructuredOutputsParams", object)
    backend = object.__new__(vllm_core.VLLMMultiModel)
    backend.model_family = next(
        spec for spec in BUILTIN_LLM_FAMILIES if spec.model_name == family
    )
    backend.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    backend._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="xinference_auto"
            )
        )
    )
    backend._context_length = 4096
    backend._prepare_chat_inputs = AsyncMock()

    async def call_backend(method, *args):
        return await method(*args)

    actor = SimpleNamespace(
        _model=backend,
        _require_ready=lambda: None,
        _call_wrapper_json=call_backend,
        _safe_model_operation_error=ModelActor._safe_model_operation_error,
    )

    async def preflight(messages, config, **kwargs):
        return await unwrap(ModelActor.preflight_multimodal_request)(
            actor, messages, config
        )

    async def chat(messages, config, **kwargs):
        return await unwrap(vllm_core.VLLMMultiModel.async_chat)(
            backend, messages, config
        )

    model.preflight_multimodal_request.side_effect = preflight
    model.chat.side_effect = chat
    missing = "JSON Schema with thinking requires a schema object"
    if endpoint == "chat":
        config = {
            "model": "test",
            "stream": stream,
            "enable_thinking": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/a.png"},
                        }
                    ],
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True},
            },
        }
        detail = missing
        if variant == "guided-conflict":
            config["response_format"]["json_schema"]["schema"] = {"type": "object"}
            config["guided_regex"] = "yes|no"
            detail = "JSON Schema with thinking cannot use other guided constraints"
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(_DummyRequest(config))
        assert exc.value.status_code == 400
        assert exc.value.detail == detail
        model.preflight_multimodal_request.assert_awaited_once()
        model.chat.assert_not_awaited()
    else:
        controls = (
            {"enable_thinking": True}
            if variant == "thinking-toggle"
            else {"reasoning": {"effort": "high"}}
        )
        response = await api.create_response(
            _DummyRequest(
                {
                    "model": "test",
                    "input": "hi",
                    "stream": stream,
                    "text": {"format": {"type": "json_schema", "name": "answer"}},
                    **controls,
                }
            )
        )
        assert response.status_code == 400
        assert json.loads(response.body)["error"]["message"] == missing
    backend._prepare_chat_inputs.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_glm_invalid_effort_fails_before_stream(monkeypatch, stream):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "glm-5.3"})
    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "xhigh",
                    "stream": stream,
                }
            )
        )
    assert exc.value.status_code == 400
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("unsupported", [False, True])
async def test_openai_budget_preflight_before_stream(monkeypatch, stream, unsupported):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    from ...model.llm.reasoning_controls import normalize_reasoning_controls

    def prepare(config):
        if unsupported:
            return {"error": {"status": 501, "message": "Thinking budgets unavailable"}}
        result = normalize_reasoning_controls(config, None)
        result["thinking_token_budget"] = 10
        return result

    model.prepare_reasoning_request = AsyncMock(side_effect=prepare)
    request = _DummyRequest(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking_budget": 10,
            "max_tokens": 100,
            "stream": stream,
        }
    )
    if unsupported:
        with pytest.raises(HTTPException) as exc:
            await api.create_chat_completion(request)
        assert exc.value.status_code == 501
        model.chat.assert_not_called()
    else:
        response = await api.create_chat_completion(request)
        assert response.status_code == 200
        config = model.prepare_reasoning_request.call_args.args[0]
        assert config["chat_template_kwargs"]["thinking_budget"] == 10
        if not stream:
            assert model.chat.call_args.args[1]["thinking_token_budget"] == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [[], b"invalid-json", {"error": {"status": 200}}])
async def test_malformed_budget_preflight_fails_before_generation(
    monkeypatch, prepared
):
    api, model = _build_mock_chat_api(monkeypatch, {"model_family": "qwen3"})
    model.prepare_reasoning_request = AsyncMock(return_value=prepared)
    with pytest.raises(HTTPException) as exc:
        await api.create_chat_completion(
            _DummyRequest(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking_budget": 10,
                    "max_tokens": 100,
                    "stream": True,
                }
            )
        )
    assert exc.value.status_code == 503
    model.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
@pytest.mark.parametrize(
    "name,choice,error",
    [
        ("time", "required", "forced tool_choice"),
        (
            "time",
            {"type": "function", "function": {"name": "time"}},
            "forced tool_choice",
        ),
        ("commentary", "auto", "reserves tool name"),
    ],
)
async def test_muse_tool_preflight(monkeypatch, stream, engine, name, choice, error):
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": "Muse-Spark-Open", "model_engine": engine}
    )
    model.is_vllm_backend.return_value = engine == "vLLM"
    request = _DummyRequest(
        {
            "model": "muse",
            "messages": [{"role": "user", "content": "What time is it?"}],
            "stream": stream,
            "tool_choice": choice,
            "tools": [{"type": "function", "function": {"name": name}}],
        }
    )
    with pytest.raises(HTTPException, match=error) as exc:
        await api.create_chat_completion(request)
    assert exc.value.status_code == 400
    model.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
async def test_muse_response_format_preflight(monkeypatch, stream, engine):
    api, model = _build_mock_chat_api(
        monkeypatch, {"model_family": "Muse-Spark-Open", "model_engine": engine}
    )
    model.is_vllm_backend.return_value = engine == "vLLM"
    request = _DummyRequest(
        {
            "model": "muse",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": stream,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "missing_schema"},
            },
        }
    )
    with pytest.raises(HTTPException, match="JSON schema object") as exc:
        await api.create_chat_completion(request)
    assert exc.value.status_code == 400
    model.chat.assert_not_awaited()
