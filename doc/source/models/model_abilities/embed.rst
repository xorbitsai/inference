.. _embed:

=====================
Embeddings
=====================


Learn how to create text embeddings in Xinference.


Introduction
============

Text embeddings are used to quantify how related different pieces of text are. They can be used in various applications including
search, clustering, recommendations, anomaly detection, diversity measurement, and classification.

An embedding is a vector of floating point numbers. The proximity between two vectors serves as an indicator of their similarity. 
Less distance implies a higher correlation, while a larger distance indicates reduced correlation.

Embedding models in Xinference can be invoked through the Embeddings API to create embeddings. 
The Embeddings API mimics OpenAI's `create embeddings API <https://platform.openai.com/docs/api-reference/embeddings/create>`_.

.. list-table:: 
   :widths: 25 50
   :header-rows: 1

   * - API ENDPOINT
     - OpenAI-compatible ENDPOINT

   * - Embeddings API
     - /v1/embeddings


Supported models
-------------------

You can examine all the :ref:`builtin embedding models in Xinference <models_embedding_index>`.

Embedding engines
-------------------

When launching an embedding model, you can pick the serving engine with the
``model_engine`` parameter (``--model-engine`` on the command line):

* ``sentence_transformers``: the default engine when the matched model spec
  is not GGUF.
* ``vllm``: high-throughput serving for supported model families — currently
  models whose names start with ``bge``, ``gte``, ``text2vec``, ``m3e``,
  ``Qwen3``, ``WeMM``, or ``bce`` (e.g. ``bce-embedding-base_v1``).
* ``flag``: FlagEmbedding-based engine; also supports hybrid (sparse+dense)
  output, see the FAQ below.
* ``llama.cpp``: serve GGUF-format embedding models; selected by default
  when the matched model spec is GGUF.

For models that support ``dimensions`` with the ``sentence_transformers``
engine, send a positive integer up to the model's native embedding dimension.
Invalid values return HTTP 400 for that request.

Qwen3-VL-Embedding uses the official Sentence Transformers modules. Use
Sentence Transformers 6.3 and Transformers 5.13.1 or compatible newer
versions. A local model directory must contain the updated snapshot's
``modules.json``.

Truncating input
-------------------

The Embeddings API accepts an optional ``truncate_prompt_tokens`` parameter
to cap the token length of each input before encoding:

* unset / ``null``: no truncation.
* a positive integer ``N``: truncate each input to at most ``N`` tokens.
* ``-1``: truncate to the model's own maximum input length.

When vLLM or llama.cpp rejects an embedding input for exceeding its context
limit, the API returns HTTP 400 for that request. If synchronous vLLM leaves
work queued after a rejection, the existing engine error response applies.
Engines can still truncate inputs according to their own defaults.

.. code-block:: bash

    curl -X 'POST' \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/embeddings' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": "A very long document ...",
        "truncate_prompt_tokens": 512
      }'


Multimodal WeMM-Embedding input
-------------------------------

The WeMM-Embedding family accepts text, image, video, visual-document, and
interleaved multimodal input. Audio is not supported. Supported engines are
``sentence_transformers`` (default) and ``vllm``.

A flat input dictionary can contain any ordered combination of ``text``,
``image``, and ``video``. For precise interleaving, pass a ``role``/``content``
message. ``image_url`` and ``video_url`` content items are also accepted.
Local media paths refer to files on the Xinference server.

.. code-block:: bash

    xinference launch \
      --model-name WeMM-Embedding-2B \
      --model-type embedding \
      --model-engine sentence_transformers

    curl -X POST \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/embeddings' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": {
          "role": "user",
          "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            {"type": "text", "text": "Find content related to this image."},
            {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
          ]
        },
        "dimensions": 256
      }'

``dimensions`` selects one of the model's Matryoshka dimensions. By default,
Xinference truncates the vector and applies L2 normalization again.


Quickstart
============

We can try Embeddings API out either via cURL, OpenAI Client, or Xinference's python client:

.. tabs::

  .. code-tab:: bash cURL

    curl -X 'POST' \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/embeddings' \
      -H 'accept: application/json' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": "What is the capital of China?"
      }'

  .. code-tab:: python OpenAI Python Client

    import openai

    client = openai.Client(
      api_key="cannot be empty", 
      base_url="http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1"
    )
    client.embeddings.create(
      model=model_uid, 
      input=["What is the capital of China?"]
    )

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")
    input = "What is the capital of China?"
    model.create_embedding(input)

  .. code-tab:: json output

    {
      "object": "list",
      "model": "<MODEL_UID>",
      "data": [{
        "index": 0,
        "object": "embedding",
        "embedding": [
          -0.014207549393177032, 
          -0.01832585781812668, 
          ...
          -0.03009396605193615,
          0.05420297756791115]
      }],
      "usage": {
        "prompt_tokens": 37,
        "total_tokens": 37
      }
    }


FAQ
========

Does the LLM in Xinference support Embeddings API?
------------------------------------------------------------

No. Xinference doesn't provide embed API for LLMs due to considerations of performance.


Does Embeddings API provides integration method for LangChain?
-----------------------------------------------------------------------------------

Yes, you can refer to the related sections in LangChain's respective official Xinference documentation.
Here is the link: `Text Embedding Models: Xinference <https://reference.langchain.com/python/langchain-community/embeddings/xinference/XinferenceEmbeddings>`_ 


Does Embeddings API support hrbrid model?
-----------------------------------------------------------------------------------

Yes, you can use ``flag`` as the engine to deploy the model and call Embeddings API by setting the extra parameter ``return_parse=True`` which will return sparse vectors.
