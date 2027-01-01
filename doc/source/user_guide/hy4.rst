.. _hy4_usage:

Deploy and use Tencent Hy4
==========================

Launch Hy4 with vLLM
--------------------

Use vLLM 0.35.0 or later. Both the BF16 and FP8 checkpoints use the model
name ``Hy4``. This example requests eight GPUs on one worker. Size the
deployment for the weights, context length and concurrent requests. Eight
GPUs alone do not guarantee enough memory for the 774B model.

.. code-block:: bash

   xinference launch --model-name Hy4 --model-uid hy4-chat \
     --model-engine vLLM --size-in-billions 774 --n-gpu 8 \
     --model-format fp8 --quantization fp8

Xinference downloads the checkpoint on first use. To use a local checkpoint,
append ``--model-path /data/models/Hy4-FP8`` with a path readable by the
worker. For BF16, use ``--model-format pytorch --quantization none`` and
the corresponding BF16 checkpoint.

Chat and reasoning
------------------

Run the following Python examples in order. Adjust the endpoint and supply
an Authorization header if your deployment requires authentication.

.. code-block:: python

   import json
   import requests

   url = "http://localhost:9997/v1/chat/completions"

   def chat(content, *, thinking=True, stream=False, **options):
       body = {
           "model": "hy4-chat",
           "messages": [{"role": "user", "content": content}],
           "chat_template_kwargs": {"enable_thinking": thinking},
           "stream": stream,
           **options,
       }
       response = requests.post(url, json=body, stream=stream, timeout=300)
       response.raise_for_status()
       return response

   answer = chat("What is 17 times 29?").json()["choices"][0]["message"]
   print(answer.get("reasoning_content"))
   print(answer["content"])

   with chat("List three colors.", thinking=False, stream=True) as response:
       for line in response.iter_lines():
           if not line.startswith(b"data:"):
               continue
           data = line[5:].strip()
           if data == b"[DONE]":
               break
           for choice in json.loads(data)["choices"]:
               print(choice["delta"].get("content") or "", end="", flush=True)

Thinking is enabled by default. In a thinking stream, read
``delta.reasoning_content`` separately from ``delta.content``.

Tools and structured output
---------------------------

.. code-block:: python

   weather = {
       "type": "function",
       "function": {
           "name": "weather",
           "parameters": {
               "type": "object",
               "properties": {"city": {"type": "string"}},
               "required": ["city"],
           },
       },
   }
   result = chat(
       "Check the weather in Paris.",
       thinking=False,
       tools=[weather],
       tool_choice="required",
       parallel_tool_calls=False,
   ).json()
   for call in result["choices"][0]["message"].get("tool_calls") or []:
       print(call["function"]["name"], json.loads(call["function"]["arguments"]))

   result = chat(
       'Return a JSON object with the key "city" for the capital of France.',
       thinking=False,
       response_format={"type": "json_object"},
   ).json()
   print(json.loads(result["choices"][0]["message"]["content"]))

Use ``tool_choice="auto"`` to let Hy4 decide whether to call a tool.
To select a specific function, pass
``tool_choice={"type": "function", "function": {"name": "weather"}}``.
Validate names and arguments before executing calls in your application.
For forced tool calls on vLLM, SGLang and Transformers, omit
``response_format`` or use ``{"type": "text"}``. A forced choice requires a
matching tool declaration and cannot be combined with ``json_object`` or
``json_schema`` output.

For OpenAI ``response_format`` requests using ``json_object`` or ``json_schema``,
vLLM and SGLang inherit the model's thinking setting. With thinking enabled,
the engine must support applying the JSON constraint after reasoning ends.
If the runtime lacks this support, set
``chat_template_kwargs={"enable_thinking": False}`` to constrain the answer
from the first token. If a raw assistant prefill already opens a
``<think:opensource>`` block, vLLM, SGLang and Transformers wait for its
closing tag before applying JSON or forced tool constraints, even when
thinking is disabled for new turns. Close the block in the prefill or
remove it to start constrained decoding immediately.

Request structured JSON separately. With automatic tool selection, the
Hy4 vLLM, SGLang and Transformers adapters remove tool definitions before
rendering the prompt and disable tool parsing for JSON output. This also
applies to native JSON constraints on vLLM and SGLang.

When streaming automatic tool calls, Xinference sends each Hy4 XML call
after its closing tag has been validated. Malformed calls are returned as
text so they cannot corrupt the arguments of a later call.

Image input
-----------

.. code-block:: python

   import base64
   from pathlib import Path

   image = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
   answer = chat([
       {"type": "text", "text": "Describe this image."},
       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}},
   ]).json()
   print(answer["choices"][0]["message"]["content"])

Other inference engines
-----------------------

* **Transformers** requires a build providing ``HYV4VLForConditionalGeneration``
  and ``HYV4VLProcessor``. The model environment requests Transformers 5.27.1+
  and XGrammar 0.2.3+ for constrained decoding. Leave ``device`` at ``auto``
  for automatic placement across visible GPUs. An explicit device such as
  ``cpu`` or ``cuda`` places the entire model on that device.
* **SGLang** must register ``HYV4VLForConditionalGeneration``. Creating the
  managed environment requires GitHub access for the pinned source build.
  For offline deployment, preinstall a compatible build.
* **llama.cpp** uses xllamacpp 2026.12.13499+ with ``ggufv2`` weights
  (``Q4_K_M`` or ``IQ2``). For images, use the matching
  ``mmproj-HY4-VL-BF16.gguf`` projector.
