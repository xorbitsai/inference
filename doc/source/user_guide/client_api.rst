.. _user_guide_client_api:

==========
Client API
==========

Complete Client API Reference: :ref:`reference_index`

Loaded context length
=====================

``client.get_model_runtime_info(model_uid)`` and its asynchronous equivalent call the Xinference-specific ``GET /v1/models/{model_uid}/runtime`` endpoint. ``runtime_context_length`` is the loaded adapter's total input-plus-output limit in tokens, or ``null`` if unknown. ``replicas`` lists each ``replica_uid`` and its limit. The model-wide value is the minimum only when every active replica reports a value. Queries follow the serving generation after reload; the model details panel fetches this information on entry and after a reload.

The registered ``context_length`` and OpenAI/Anthropic model, generation, and streaming response formats remain unchanged. vLLM, Transformers, MLX, and TRT-LLM report their adapter limit; SGLang queries its runtime. llama.cpp reads its resolved per-slot ``n_ctx`` from the loaded server's ``/props`` endpoint, rather than dividing the launch-time total capacity. Older runtimes without a query interface report ``null``. The limit does not guarantee available memory.

Engine caches and profiling
===========================

Use a synchronous or asynchronous LLM handle. The default target is every active replica. Select a ``replica_id`` or a P/D ``role`` (``prefill`` or ``decode``). Check ``success`` and ``replicas`` even on HTTP 200. A failure on one replica does not undo successful operations on others.

.. code-block:: python

    from xinference.client import Client

    model = Client("http://localhost:9997").get_model("my-llm")
    caps = model.get_engine_capabilities()
    print(caps["replicas"])
    flushed = model.flush_cache(scope="all" if caps["shared_flush"] else "local")
    if not flushed["success"]:
        raise RuntimeError(flushed)

    started = model.start_profile()
    try:
        if started["success"]:
            model.chat([{"role": "user", "content": "What is a cache?"}])
        else:
            print(started["replicas"])
    finally:
        for row in started["replicas"]:
            if row.get("requires_stop"):
                print(model.stop_profile(replica_id=row["replica_id"]))

Send selectors as query parameters for GET and JSON fields for POST. With authentication enabled, GET requires ``models:list`` and POST requires ``models:write``.

.. code-block:: text

    GET  /v1/models/{model_uid}/engine_capabilities
    POST /v1/models/{model_uid}/flush_cache
    POST /v1/models/{model_uid}/start_profile
    POST /v1/models/{model_uid}/stop_profile

Flush while idle. The default clears local prefix caches. vLLM also accepts ``cache_type`` values ``mm`` and ``encoder`` when available. Xavier can restore shared prefixes after a local reset. To include native single-pool Xavier storage, use ``scope="all"`` without replica or role filters. Check ``shared_cache``. Distributed history, P/D transfers, external stores and leased pages cannot be cleared this way.

Check ``profiling`` and ``profile_options`` before starting. Configure the vLLM profiler at launch. SGLang and TRT-LLM write traces under the worker’s ``XINFERENCE_HOME/profiles``. The optional ``output_dir`` is a directory name. Use ``activities`` to select ``CPU`` or ``GPU`` and ``num_steps`` to limit iterations where supported.

.. code-block:: python

    vllm_options = {
        "profiler_config": {
            "profiler": "torch",
            "torch_profiler_dir": "/tmp/vllm-traces",
        }
    }
    # client.launch_model(..., model_engine="vLLM", **vllm_options)

Stop each replica that returned ``requires_stop=true``. TRT-LLM 1.2.1 uses the local PyExecutor when environment-based profiling is off. MPI replicas require native engine support. Profiling affects latency. For SGLang releases that require an admin key, set ``admin_api_key`` at launch.

SGLang records CPU operators and GPU kernels by default. Xinference disables Python stack capture and tensor shape recording to limit memory use while other replicas export their traces.

Replica management
==================

The synchronous and asynchronous clients accept ``replica_config`` in
``launch_model`` and expose ``add_model_replica`` and
``terminate_model_replica`` for running models. See :ref:`launch` for the
request structure, placement rules, and examples.

To utilize the Client API, initiate the xinference server using the command below:

.. code-block::

    >>> xinference
    2023-10-17 16:32:21,700 xinference   24584 INFO     Xinference successfully started. Endpoint: http://127.0.0.1:9997
    2023-10-17 16:32:21,700 xinference.core.supervisor 24584 INFO     Worker 127.0.0.1:62590 has been added successfully
    2023-10-17 16:32:21,701 xinference.deploy.worker 24584 INFO     Xinference worker successfully started.

Based on the log above, the endpoint is `http://127.0.0.1:9997`. Users can connect to the xinference server through this endpoint using the Client.

Models are categorized into LLM, embedding, image, etc. We plan to introduce more model types in the future.

For image and video generation, use a positive integer for ``n`` (default ``1``). For speech synthesis, use a finite positive number for ``speed`` (default ``1.0``). Zero and negative values return HTTP 400.

LLM
~~~

To list the available built-in LLM models:

.. code-block::

    >>> xinference registrations -t LLM

    Type    Name                     Language      Ability                        Is-built-in
    ------  -----------------------  ------------  -----------------------------  -------------
    LLM     baichuan                 ['en', 'zh']  ['embed', 'generate']          True
    LLM     baichuan-2               ['en', 'zh']  ['embed', 'generate']          True
    LLM     baichuan-2-chat          ['en', 'zh']  ['embed', 'generate', 'chat']  True
    ...

To initialize an LLM and chat:

Xinference Client
=================

.. code-block::

    from xinference.client import Client

    client = Client("http://localhost:9997")
    # The chatglm2 model has the capabilities of "chat" and "embed".
    model_uid = client.launch_model(model_name="glm4-chat",
                                    model_engine="llama.cpp",
                                    model_format="ggufv2",
                                    model_size_in_billions=9,
                                    quantization="Q4_K")
    model = client.get_model(model_uid)

    messages = [{"role": "user", "content": "What is the largest animal?"}]
    # If the model has "generate" capability, then you can call the
    # model.generate API.
    model.chat(
        messages,
        generate_config={"max_tokens": 1024}
    )

On HTTP failures, synchronous and asynchronous ``chat`` (before streaming begins), ``list_models``, ``get_model``, and ``describe_model`` raise ``xinference.client.restful.XinferenceAPIError``, a ``RuntimeError`` subclass. Read ``status_code``, ``code``, and ``headers.get("Retry-After")`` to handle throttling.

OpenAI Client
=============

Openai client request with the same function as before, excluding launch model. 
More details refer to: https://platform.openai.com/docs/api-reference/chat?lang=python

.. code-block::

    import openai

    # Assume that the model is already launched.
    # The api_key can't be empty, any string is OK.
    client = openai.Client(api_key="not empty", base_url="http://localhost:9997/v1")
    client.chat.completions.create(
        model=model_uid,
        messages=[
            {
                "content": "What is the largest animal?",
                "role": "user",
            }
        ],
        max_tokens=1024
    )

Inline PDF attachments
======================

For vision-capable models, Chat Completions accepts Base64 PDF data in a user message's ``file.file_data``. Xinference renders up to 20 PDF pages per request as images, subject to the model's image limits. Install ``xinference[image]`` to enable PDF rendering.

.. code-block:: python

    import base64
    from pathlib import Path

    pdf = base64.b64encode(Path("report.pdf").read_bytes()).decode("ascii")
    client.chat.completions.create(
        model=model_uid,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "report.pdf",
                        "file_data": f"data:application/pdf;base64,{pdf}",
                    },
                },
                {"type": "text", "text": "Summarize this report."},
            ],
        }],
    )

Agent cache lifecycle
=====================

Supported Xavier adapters for vLLM ordinary and hybrid models, SGLang, TRT-LLM and MLX advertise ``supports_agent_cache_lifecycle: true``. Ordinary vLLM replicas require vLLM >= 0.34, enabled prefix caching and the snapshot connector; both tensor and pipeline parallelism are supported. Attach ``cache_session={"id": "run-1", "revision": 0}`` to chat requests through the OpenAI client's ``extra_body`` or the Xinference client's ``generate_config``. Session IDs are scoped to the request credential. Cache isolation still uses ``cache_salt``.

A single vLLM replica can use ``enable_xavier=True`` and ``xavier_gpu_cache_bytes=0`` for lifecycle-aware resident prefixes. Ordinary models require vLLM >= ``0.34.0``; recurrent-hybrid models require vLLM >= ``0.32.0``. TP>1 or PP>1 on these paths requires vLLM >= ``0.34.0``.

Send ``id``, an integer ``revision``, and ``phase`` (``waiting``, ``active`` or ``finished``) to ``POST /v1/models/{model_uid}/cache_sessions``. Chat marks the session active. Older revisions and phase changes at the same revision are rejected. Increase the revision after chat before sending ``waiting``. Repeating the same revision and phase refreshes the 300-second TTL. Xagent sends phase changes automatically; waits longer than five minutes require explicit refreshes.

Waiting prefixes receive a soft retention preference: vLLM reorders free GPU blocks, including ordinary TP/PP replicas; supported storage adapters refresh shared CPU prefixes, and LMCache can prefetch a bounded prefix from disk. Finished or expired sessions lose this preference without deleting shared pages. Blocks remain allocatable; active requests and transfer leases keep ownership. Ordinary vLLM tracking is bounded to 4096 block references per replica and verifies their cache hashes before changing eviction order. Storage failures fall back to prefill. P/D lifecycle hints are not supported.

On a ``waiting`` update, omit ``expected_wait_ms`` or send ``null`` to keep the usual preference throughout the wait. Chat requests ignore this field. With an estimate (an integer from 0 to 299000 ms), the preference starts 500 ms before the expected return and ends 1 second after it, even if the tool takes longer. Increase the revision to change the estimate. vLLM refreshes on request admission and can miss this window. Only single-pool LMCache stores that retain prefetched pages can prefetch on a timer. Busy stores skip the attempt without retrying.

For a measured return window, send ``wait_window_ms`` with ``expected_wait_ms`` on a ``waiting`` update. The two integer offsets from now (0 to 300000 ms) must bracket the estimate. They override the fixed retention window. The end must be later than the start. LMCache schedules prefetch for the start and skips it if the worker wakes after the window closes.

The registry holds at most 4096 sessions per model and 1024 per credential scope. Requests without credentials share one anonymous scope. Lifecycle IDs are independent of ``cache_salt``; use distinct session IDs for independent workflows, including workflows with different salts.

Cache hit token counts
======================

With vLLM, SGLang, and MLX, completion and chat completion responses expose the engine's reused prompt-token count in ``usage.prompt_tokens_details.cached_tokens`` when available. This count includes native prefix-cache reuse and Xavier cache reuse reported by the engine; it is part of ``prompt_tokens``, not an additional token count.

With P/D disaggregation, this count includes KV transferred from the prefill engine, even when that KV was computed for the current request; it does not separately measure historical prefix-cache hits on the prefill engine.

For streaming requests, set ``stream_options={"include_usage": True}`` to receive the final usage chunk with ``choices=[]``. The Responses API exposes the same count as ``usage.input_tokens_details.cached_tokens``. If the engine does not report cache hits, completion and chat completion responses omit ``prompt_tokens_details``; the Responses API defaults the count to zero.

Chat replica affinity
=====================

For a model with ordinary chat replicas, send the same optional ``routing_key`` for each request in a session. Xinference uses in-flight request counts and available cache information to select a replica. The last replica for the same model, credential and key breaks ties. With ``priority_hint: -1`` and no explicit ``priority``, requests prefer the least loaded replica, even without a routing key. With multiple Xavier replicas, Xinference can route concurrent requests with a long shared text prefix to the same replica without a key. This does not create session affinity. Other requests without a key use round-robin routing. The key must be a non-blank string of at most 128 characters and does not control cache isolation.

Set ``routing_key`` in ``extra_body`` with the OpenAI client or in ``generate_config`` with the Xinference client. The response from ``GET /v1/models/{model_uid}`` includes ``supports_chat_session_affinity: true`` for models that support this feature.

With multiple Xavier replicas, requests without a key and new ``routing_key`` sessions can share load probes. During a burst, Xinference can keep different long prefixes on the replicas already processing them when this preserves the allocation across similarly loaded replicas. For an isolated arrival, one request can follow a producer from 50 ms to 1 second after reservation, subject to capacity. Existing sessions keep their affinity. Requests never wait for another response. The engine verifies token reuse. Single replicas and separate prefill and decode deployments keep their usual behavior.

Xinference retains at most 4096 routing keys per model in a least-recently-used table shared across credentials. High key churn from one credential can evict another credential's affinity; this affects replica preference only.

With vLLM, affinity uses a positive integer ``max_num_seqs`` multiplied by the number of data-parallel ranks served by the replica as an advisory capacity. External load balancing serves one rank; hybrid load balancing counts local ranks. Invalid values disable this engine-specific capacity check. If every replica is busy, Xinference uses the preferred replica's normal admission behavior. The load counts requests, including pending reservations, so requests with ``n > 1`` may consume more sequence slots than counted.

For text prompts using the vLLM Xavier hybrid GPU or tiered connector, Xinference can match resident GPU prefixes using the prompt tokens and ``cache_salt``. Xavier compares shared text at 8, 16 and 32 KiB. With a resident match and recent timings for all candidates, routing estimates time to first token from queueing and uncached prefill work. Otherwise it uses load and available cache information. Other adapters use load and affinity when cache information is unavailable. An explicit nonzero ``priority`` preserves session affinity until the preferred replica is unavailable or full.

OpenAI Client Tool Calls
========================

With ``stream=True``, concatenate ``delta.tool_calls[].function.arguments`` fragments by tool-call index. Wait for ``finish_reason="tool_calls"`` and validate the assembled JSON before executing any tool. With ``finish_reason="length"``, a call can have an ID and a name but incomplete arguments. Do not execute calls from that response.

.. code-block::

    import openai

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

    # Assume that the model is already launched.
    # The api_key can't be empty, any string is OK.
    client = openai.Client(api_key="not empty", base_url="http://localhost:9997/v1")
    client.chat.completions.create(
        model="chatglm3",
        messages=[{"role": "user", "content": "Call me an Uber ride type 'Plus' in Berkeley at zipcode 94704 in 10 minutes"}],
        tools=tools,
    )

Output:

.. code-block::

    ChatCompletion(id='chatcmpl-ad2f383f-31c7-47d9-87b7-3abe928e629c', choices=[Choice(finish_reason='tool_calls', index=0, message=ChatCompletionMessage(content="```python\ntool_call(loc=94704, type='plus', time=10)\n```", role='assistant', function_call=None, tool_calls=[ChatCompletionMessageToolCall(id='call_ad2f383f-31c7-47d9-87b7-3abe928e629c', function=Function(arguments='{"loc": 94704, "type": "plus", "time": 10}', name='uber_ride'), type='function')]))], created=1704687803, model='chatglm3', object='chat.completion', system_fingerprint=None, usage=CompletionUsage(completion_tokens=-1, prompt_tokens=-1, total_tokens=-1))

.. _openai_responses_client:

OpenAI Client Responses API
===========================

    Responses API's access address is: /v1/responses

The Responses API is stateless in Xinference. Responses are not stored, so
``previous_response_id`` and ``conversation`` are rejected: send the whole
conversation in ``input`` on every request. Text and image input, function and
custom tools, reasoning, structured output and streaming are supported. Hosted
tools such as ``web_search`` are ignored.

.. code-block::

    import openai

    client = openai.Client(api_key="not empty", base_url="http://localhost:9997/v1")
    response = client.responses.create(
        model="qwen3",
        instructions="You are a helpful assistant.",
        input="What is the largest animal?",
    )
    print(response.output_text)

Codex CLI calls custom providers through this API. Add Xinference as a provider
in ``~/.codex/config.toml``:

.. code-block:: toml

    model = "qwen3"
    model_provider = "xinference"

    [model_providers.xinference]
    name = "Xinference"
    base_url = "http://localhost:9997/v1"
    wire_api = "responses"

.. _anthropic_client:

Anthropic Client
================

See :ref:`anthropic_api` for Claude Code setup, Python SDK examples, and
supported features and limitations.

Embedding
~~~~~~~~~

To list the available built-in embedding models:

.. code-block::

    >>> xinference registrations -t embedding

    Type       Name                     Language      Dimensions  Is-built-in
    ---------  -----------------------  ----------  ------------  -------------
    embedding  bge-base-en              ['en']               768  True
    embedding  bge-base-en-v1.5         ['en']               768  True
    embedding  bge-base-zh              ['zh']               768  True
    ...

To launch an embedding model and embed text:

Xinference Client
=================

.. code-block::

    from xinference.client import Client

    client = Client("http://localhost:9997")
    # The bge-small-en-v1.5 is an embedding model, so the `model_type` needs to be specified.
    model_uid = client.launch_model(model_name="bge-small-en-v1.5", model_type="embedding")
    model = client.get_model(model_uid)

    input_text = "What is the capital of China?"
    model.create_embedding(input_text)

Output:

.. code-block::

    {'object': 'list',
     'model': 'da2a511c-6ccc-11ee-ad07-22c9969c1611-1-0',
     'data': [{'index': 0,
     'object': 'embedding',
     'embedding': [-0.014207549393177032,
        -0.01832585781812668,
        0.010556723922491074,
        ...
        -0.021243810653686523,
        -0.03009396605193615,
        0.05420297756791115]}],
     'usage': {'prompt_tokens': 37, 'total_tokens': 37}}

OpenAI Client
=============

Openai client request with the same function as before, excluding launch model. 
More details refer to: https://platform.openai.com/docs/api-reference/embeddings?lang=python

.. code-block::

    import openai

    # Assume that the model is already launched.
    # The api_key can't be empty, any string is OK.
    client = openai.Client(api_key="not empty", base_url="http://localhost:9997/v1")
    client.embeddings.create(model=model_uid, input=["What is the capital of China?"])

Output:

.. code-block::

    CreateEmbeddingResponse(data=[Embedding(embedding=[-0.014207549393177032, -0.01832585781812668, 0.010556723922491074, ..., -0.021243810653686523, -0.03009396605193615, 0.05420297756791115], index=0, object='embedding')], model='bge-small-en-v1.5-1-0', object='list', usage=Usage(prompt_tokens=37, total_tokens=37))

Image
~~~~~

To list the available built-in image models:

.. code-block::

    >>> xinference registrations -t image

    Type    Name                          Family            Is-built-in
    ------  ----------------------------  ----------------  -------------
    image   sd-turbo                      stable_diffusion  True
    image   sdxl-turbo                    stable_diffusion  True
    image   stable-diffusion-v1.5         stable_diffusion  True
    image   stable-diffusion-xl-base-1.0  stable_diffusion  True

To initiate an image model and generate an image using a text prompt:

Xinference Client
=================

.. code-block::

    from xinference.client import Client

    client = Client("http://localhost:9997")
    # The stable-diffusion-v1.5 is an image model, so the `model_type` needs to be specified.
    # Additional kwargs can be passed to AutoPipelineForText2Image.from_pretrained here.
    model_uid = client.launch_model(model_name="stable-diffusion-v1.5", model_type="image")
    model = client.get_model(model_uid)

    input_text = "an apple"
    model.text_to_image(input_text)

Output:

.. code-block::

    {'created': 1697536913,
     'data': [{'url': '/home/admin/.xinference/image/605d2f545ac74142b8031455af31ee33.jpg',
     'b64_json': None}]}

OpenAI Client
=============

Openai client request with the same function as before, excluding launch model. 
More details refer to: https://platform.openai.com/docs/api-reference/images/create?lang=python

.. code-block::

    import openai

    # Assume that the model is already launched.
    # The api_key can't be empty, any string is OK.
    client = openai.Client(api_key="not empty", base_url="http://localhost:9997/v1")
    client.images.generate(model=model_uid, prompt="an apple")


Output:

.. code-block::

    ImagesResponse(created=1704445354, data=[Image(b64_json=None, revised_prompt=None, url='/home/admin/.xinference/image/605d2f545ac74142b8031455af31ee33.jpg')])


Audio
~~~~~

To list the available built-in audio models:

.. code-block::

    >>> xinference registrations -t audio

    Type    Name               Family    Multilingual    Is-built-in
    ------  -----------------  --------  --------------  -------------
    audio   whisper-base       whisper   True            True
    audio   whisper-base.en    whisper   False           True
    audio   whisper-large-v3   whisper   True            True
    audio   whisper-medium     whisper   True            True
    audio   whisper-medium.en  whisper   False           True
    audio   whisper-tiny       whisper   True            True
    audio   whisper-tiny.en    whisper   False           True
    audio   speech_campplus_sv_zh-cn_16k-common                    campplus  False  True
    audio   speech_campplus_sv_zh_en_16k-common_advanced           campplus  True   True


To initiate an audio model and get text from an audio:

Xinference Client
=================

.. code-block::

    from xinference.client import Client

    client = Client("http://localhost:9997")
    model_uid = client.launch_model(model_name="whisper-large-v3", model_type="audio")
    model = client.get_model(model_uid)

    input_text = "an apple"
    with open("audio.mp3", "rb") as audio_file:
        model.transcriptions(audio_file.read())

Output:

.. code-block::

    {
      "text": "Imagine the wildest idea that you've ever had, and you're curious about how it might scale to something that's a 100, a 1,000 times bigger. This is a place where you can get to do that."
    }


OpenAI Client
=============

Openai client request with the same function as before.
More details refer to: https://platform.openai.com/docs/api-reference/audio/createTranscription

.. code-block::

    import openai

    # Assume that the model is already launched.
    # The api_key can't be empty, any string is OK.
    client = openai.Client(api_key="not empty", base_url="http://localhost:9997/v1")
    with open("audio.mp3", "rb") as audio_file:
        completion = client.audio.transcriptions.create(model=model_uid, file=audio_file)

Output:

.. code-block::

    Translation(text=' This list lists the airlines in Hong Kong.')


Speaker Embeddings
==================

Speaker-embedding audio models extract a fixed-length representation of speaker
identity. Xinference provides two built-in CAMPPlus models:
``speech_campplus_sv_zh-cn_16k-common`` and
``speech_campplus_sv_zh_en_16k-common_advanced``. Both return a 192-dimensional
vector through the ``speaker_embedding`` ability.

Launch a model and call it with the Xinference client:

.. code-block:: python

    from xinference.client import Client

    client = Client("http://localhost:9997")
    model_uid = client.launch_model(
        model_name="speech_campplus_sv_zh-cn_16k-common",
        model_type="audio",
    )
    model = client.get_model(model_uid)

    with open("speaker.wav", "rb") as audio_file:
        result = model.create_embedding(audio_file.read())

    print(result["dimensions"])
    embedding = result["embedding"]

The equivalent HTTP request uploads the model UID and audio file as multipart
form fields:

.. code-block:: bash

    curl -X POST 'http://localhost:9997/v1/audio/embeddings' \
      -H 'accept: application/json' \
      -F 'model=<MODEL_UID>' \
      -F 'file=@speaker.wav'

The response contains one vector rather than the list-shaped response returned
by the text Embeddings API:

.. code-block:: json

    {
      "object": "embedding",
      "model": "<MODEL_UID>",
      "dimensions": 192,
      "embedding": [0.0123, -0.0456, 0.0789]
    }

Compare vectors with cosine similarity for speaker verification or speaker
identification. See :ref:`audio` for Web UI usage, input processing details,
and the complete Speaker Embedding API example.


Rerank
~~~~~~
To launch a rerank model and compute the similarity scores:

.. code-block::

    from xinference.client import Client

    client = Client("http://localhost:9997")
    model_uid = client.launch_model(model_name="bge-reranker-base", model_type="rerank")
    model = client.get_model(model_uid)

    query = "A man is eating pasta."
    corpus = [
        "A man is eating food.",
        "A man is eating a piece of bread.",
        "The girl is carrying a baby.",
        "A man is riding a horse.",
        "A woman is playing violin."
    ]
    print(model.rerank(corpus, query))

Output:

.. code-block::

    {'id': '480dca92-8910-11ee-b76a-c2c8e4cad3f5', 'results': [{'index': 0, 'relevance_score': 0.9999247789382935,
     'document': 'A man is eating food.'}, {'index': 1, 'relevance_score': 0.2564932405948639,
     'document': 'A man is eating a piece of bread.'}, {'index': 3, 'relevance_score': 3.955026841140352e-05,
     'document': 'A man is riding a horse.'}, {'index': 2, 'relevance_score': 3.742107219295576e-05,
     'document': 'The girl is carrying a baby.'}, {'index': 4, 'relevance_score': 3.739788007806055e-05,
     'document': 'A woman is playing violin.'}]}


Request priority
================

All LLM engines (vLLM, SGLang, Transformers, MLX, MLX-VLM, llama.cpp, and TensorRT-LLM) support an integer ``priority`` from ``-10000`` to ``10000`` on ``/v1/chat/completions`` and ``/v1/completions``, including streaming requests. The default is ``0``; lower values have higher priority. Priority applies within a model replica; it does not select a replica or bypass request limits.

vLLM and SGLang use native priority scheduling. Enable it at model launch with ``scheduling_policy="priority"`` for vLLM (0.6.3 or later), or ``enable_priority_scheduling=True`` for a SGLang version that supports priority scheduling. Xinference converts SGLang priorities to its configured ordering, so lower values always mean higher priority in the Xinference API, regardless of ``schedule_low_priority_values_first``.

TRT-LLM versions exposing a native ``priority`` parameter use native scheduling for ordinary and P/D replicas. Xinference defaults ``scheduler_config.waiting_queue_policy`` to ``"priority"`` and converts the integer scale linearly: ``-10000`` maps to ``1.0``, ``0`` to ``0.5``, and ``10000`` to ``0.0``. Older versions, including 1.2.1, reject an explicitly supplied ``priority`` with HTTP 400 for non-streaming requests, even when it is ``0``. Omit the field to keep using those versions; no shared-queue fallback is applied to TRT-LLM.

Other engines use a per-replica priority queue before engine submission. Active requests are bounded by the engine's configured batch or parallel capacity; serial paths run one request at a time. Waiting requests run in priority order, with FIFO for equal priorities. This queue does not preempt running requests. Non-batching Transformers models now run one request at a time even when priority is omitted. Waiting requests count toward ``request_limits``; a full limit also rejects later requests with higher priority.

Xinference now checks client-supplied ``request_id`` values for all engines, including requests without ``priority``. IDs must be unique among active requests on a replica. After an abort, the ID is blocked for 30 seconds by default; use a fresh ID for retries, or configure ``block_duration`` in the abort request.

Image requests under ``/v1/images`` (generations, variations, inpainting, edits, OCR and document analysis), the ``/sdapi/v1`` image routes, and video, world and mesh generation also return HTTP 409 when the ``request_id`` conflicts, as chat and completion requests do. If the earlier request is still running, retry with a fresh ID or after it finishes; after an abort, retry with a fresh ID or once the ``block_duration`` block expires. A streaming image edit that a replica rejects after the SSE response has started keeps its HTTP 200 status; the stream ends with an ``error`` event whose ``type`` is ``request_id_conflict`` and whose ``error`` holds the conflict message.

The abort request body is optional, and so is ``block_duration`` in it: without either, the ID is blocked for the default 30 seconds. A body must be a JSON object, and ``block_duration``, when present, must be a number of seconds; otherwise the abort returns HTTP 400 and the request keeps running. Aborting the request id of an active Web UI generation task returns HTTP 409 instead of reaching the engine: the task owns that waiter, so cancel the task through ``POST /v1/generation-tasks/{task_id}/cancel``.

With the Xinference Python client, pass ``generate_config={"priority": -10}`` to ``model.chat()`` or ``model.generate()``. With the OpenAI Python client, use ``extra_body``:

.. code-block:: python

    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:9997/v1", api_key="your-api-key")
    response = client.chat.completions.create(
        model="your-model-uid",
        messages=[{"role": "user", "content": "Hello"}],
        extra_body={"priority": -10},
    )

Clients may send ``priority_hint: -1`` in chat requests when the running model description advertises ``supports_chat_priority``. The selected replica applies the hint through native scheduling or the Xinference priority queue. In prefill/decode deployments, both stages must support priority. An explicit ``priority`` takes precedence. Only ``/v1/chat/completions`` uses this hint. Values other than the integer ``-1`` are ignored. Anthropic Messages and OpenAI Responses ignore the hint.

Invalid priority types or values outside ``[-10000, 10000]`` return HTTP 422; strings, booleans, and fractional numbers are not converted to integers. Nonzero priorities require native priority scheduling to be enabled for vLLM, SGLang, and TRT-LLM versions with a native priority API; otherwise non-streaming requests fail with HTTP 400. For streaming requests, engine configuration and version checks happen after HTTP 200 is sent, so these errors appear in the SSE stream.


Chat completion errors
======================

For ``/v1/chat/completions``, unexpected worker failures return a generic error message. Server logs and error events retain the original diagnostics.

Before streaming starts, system-message ordering errors on strict templates and detected vLLM multimodal per-prompt limit violations return HTTP 400. If live limit lookup is unavailable, validation is deferred to the worker.

``/v1/chat/completions`` and ``/v1/completions`` return HTTP 400 when the request body is not valid JSON, or is valid JSON but not an object, such as ``[]`` or ``null``. This check runs before a model is looked up or streaming starts. A JSON object that fails request-schema validation returns HTTP 422.

For non-streaming requests, recognized context-length violations and known media or cache-salt validation errors return HTTP 400; rate-limit errors return HTTP 429. Messages describe the failure without exposing worker details. Unrecognized worker failures return HTTP 500.

After a streaming response starts, its HTTP status remains 200. Failures are sent in an SSE ``error`` payload. Recognized context-length and rate-limit failures retain distinct safe messages; unexpected failures use the generic message.
