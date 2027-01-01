.. _models_builtin_jina-embeddings-v5.1-omni-small:

===============================
jina-embeddings-v5.1-omni-small
===============================

- **Model Name:** jina-embeddings-v5.1-omni-small
- **Languages:** multilingual
- **Abilities:** embed, embed_vision, embed_video, embed_audio

Specifications
^^^^^^^^^^^^^^

- **Dimensions:** 1024
- **Max Tokens:** 32768
- **Model ID:** jinaai/jina-embeddings-v5.1-omni-small
- **Model Hubs**: `Hugging Face <https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-small>`__, `ModelScope <https://modelscope.cn/models/jinaai/jina-embeddings-v5.1-omni-small>`__

Execute the following command to launch the model::

   xinference launch --model-name jina-embeddings-v5.1-omni-small --model-type embedding \
     --model-engine sentence_transformers --model-uid jina-omni \
     --download_hub modelscope

Multimodal embeddings
^^^^^^^^^^^^^^^^^^^^^

Both engines run the model repository's custom code. Choose ModelScope
(``master``) or Hugging Face (``main``) with ``--download_hub``.

The default task is ``retrieval``. Other tasks are ``text-matching``,
``classification`` and ``clustering``. With Sentence Transformers, set
``task`` per request. With vLLM, select one task per instance at launch
using ``hf_overrides.task``.

.. code-block:: bash

   xinference launch --model-name jina-embeddings-v5.1-omni-small --model-type embedding \
     --model-engine vllm --model-uid jina-omni-vllm --download_hub modelscope \
     --hf_overrides '{"task":"retrieval"}'

For retrieval, send ``task="query"`` or ``task="document"`` to
``POST /v1/embeddings``. Xinference adds the corresponding prefix.
The other tasks use the document prefix.

Combine ``text``, ``image``, ``video`` and ``audio`` in one object for a
single vector. Video contributes frames only. Supply the soundtrack
separately as ``audio``. A list returns one vector per item in input order.

.. code-block:: json

   {
     "model": "jina-omni",
     "task": "document",
     "input": [
       "A bird singing",
       {"image": "https://example.com/bird.jpg", "text": "A robin"},
       {"video": "https://example.com/bird.mp4", "audio": "https://example.com/bird.wav"}
     ],
     "dimensions": 256
   }

This example returns three vectors. By default, Xinference applies L2
normalization after truncating each vector to ``dimensions``. Set
``normalize_embeddings=false`` to keep the first ``dimensions`` values of
the model's full embedding unchanged. Use the same dimensions for queries
and documents.
