.. _models_builtin_omnievie-4b:

===========
OmniEVIE-4B
===========

- **Model Name:** OmniEVIE-4B
- **Languages:** multilingual
- **Abilities:** embed, embed_vision, embed_video

Specifications
^^^^^^^^^^^^^^

- **Dimensions:** 2048
- **Max Tokens:** 262144
- **Model ID:** tencent/OmniEVIE-4B
- **Model Hubs**: `Hugging Face <https://huggingface.co/tencent/OmniEVIE-4B>`__, `ModelScope <https://modelscope.cn/models/tencent-community/OmniEVIE-4B>`__

Execute the following command to launch the model::

   xinference launch --model-name OmniEVIE-4B --model-type embedding \
     --model-engine sentence_transformers --model-uid omnievie-full \
     --download_hub modelscope

Multi-vector retrieval
^^^^^^^^^^^^^^^^^^^^^^

Both engines use the BF16 checkpoint from ModelScope (``master``) or
Hugging Face (``main``). The default ``sentence_transformers`` engine uses
``MultiVectorEncoder`` and supports only ``mode="full"``.

Send text, an image (including a scanned page), a video or a list of video
frames to ``POST /v1/embeddings``. A query can combine an image and text.
The server encodes each item separately to avoid padding effects. Each
``data[i].embedding`` is a float matrix in input order with one row per
token or cluster. Row counts can differ within a batch.

.. code-block:: json

   {
     "model": "omnievie-full",
     "input_type": "query",
     "input": {
       "image": "https://modelscope.cn/models/tencent-community/OmniEVIE-4B/resolve/master/assets/mmeb_leaderboard.png",
       "text": "Which model ranks first?"
     },
     "target_modality": "image"
   }

Use ``input_type="query"`` or ``input_type="document"`` (default).
For queries, set ``target_modality`` to ``text``, ``image`` (default) or
``video``. Use ``video`` for text-to-video retrieval. To override the query
instruction, pass ``prompt``.

In full mode, choose ``dimensions`` or ``truncate_dim`` from 64, 128, 256,
512, 1024 and 2048 (default). Prefix-MRL renormalizes each truncated row.
Use the same width for queries and documents when scoring with MaxSim.

.. code-block:: python

   import torch
   from sentence_transformers.util import maxsim
   from xinference.client import Client

   client = Client("http://localhost:9997")
   model = client.get_model("omnievie-full")
   texts = ["Paris is the capital of France.", "Tokyo is the capital of Japan."]
   question = "What is the capital of France?"
   q = model.create_embedding(
       question, input_type="query", target_modality="text", dimensions=128
   )["data"][0]
   docs = model.create_embedding(texts, dimensions=128)["data"]
   candidates = [torch.tensor(d["embedding"]) for d in docs]
   print(maxsim(torch.tensor(q["embedding"]), candidates))

Compressed retrieval
^^^^^^^^^^^^^^^^^^^^

Xinference bundles Tencent's official `omnievie <https://github.com/Tencent/OmniEVIE>`__
implementation for the ``transformers`` engine. No separate installation from
GitHub is needed. Use a CUDA GPU with BF16 support, PyTorch 2.6 or later,
Transformers 5.13.1, scikit-learn 1.5 or later and a compatible FlashAttention 2
build (2.7 or later). Install ``ffmpeg`` and ``ffprobe`` for video files.
Set ``protocol`` to ``deploy`` (default) or ``mmeb`` for video sampling.

.. code-block:: bash

   xinference launch --model-name OmniEVIE-4B --model-type embedding \
     --model-engine transformers --model-uid omnievie-native \
     --download_hub modelscope

This engine also supports ``mode="full"``. Its default ``mode="compressed"``
uses ST-HAC to produce up to 128 floating-point vectors of 64 dimensions
per document. QueryGate supplies one ``weights`` entry per query token.
Only ``ThreeStageIndex.add`` quantizes document vectors to INT8.

The native encoder keeps the first 32768 tokens of compressed text documents
and the first 512 characters of query text by default. Send ``max_chars=null``
to keep the entire query.

With the default ``deploy`` protocol, the ``transformers`` engine selects up to
16 frames across the entire video file before decoding them for a query.
This limit does not apply to pre-sampled frames. The engine processes video
documents one 60-second segment at a time.

.. code-block:: python

   import torch
   from xinference.thirdparty.omnievie import ThreeStageIndex
   from xinference.client import Client

   model = Client("http://localhost:9997").get_model("omnievie-native")
   texts = ["Paris is the capital of France.", "Tokyo is the capital of Japan."]
   question = "What is the capital of France?"
   index = ThreeStageIndex()
   for item in model.create_embedding(texts)["data"]:
       index.add(str(item["index"]), torch.tensor(item["embedding"]), "text")
   q = model.create_embedding(
       question, input_type="query", target_modality="text"
   )["data"][0]
   print(index.search(torch.tensor(q["embedding"]), weights=torch.tensor(q["weights"])))
