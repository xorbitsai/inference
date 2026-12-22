.. _models_builtin_openembed-2b:

============
OpenEmbed-2B
============

- **Model Name:** OpenEmbed-2B
- **Languages:** en
- **Abilities:** embed

Specifications
^^^^^^^^^^^^^^

- **Dimensions:** 2048
- **Max Tokens:** 262144
- **Model ID:** UCSC-VLAA/OpenEmbed-2B
- **Model Hubs**: `Hugging Face <https://huggingface.co/UCSC-VLAA/OpenEmbed-2B>`__, `ModelScope <https://modelscope.cn/models/UCSC-VLAA/OpenEmbed-2B>`__

Execute the following command to launch the model::

   xinference launch --model-name OpenEmbed-2B --model-type embedding --model-engine sentence_transformers

Multimodal embeddings
^^^^^^^^^^^^^^^^^^^^^

Use ``--model-engine`` to select ``sentence_transformers`` (default) or ``vllm``.
Both engines embed text, images, and combined text and images through
``POST /v1/embeddings``. Send a list to embed multiple inputs in one request.

This request body embeds one input of each type.

.. code-block:: json

   {
     "model": "<MODEL_UID>",
     "input": [
       "A text document",
       {"image": "https://example.com/page.png"},
       {"text": "A page caption", "image": "https://example.com/page.png"}
     ]
   }

Both engines return the L2-normalized vector of the final ``<embedding>`` token.
The vLLM pooling engine defaults to ``max_model_len=16384``. Override this limit
with ``--max_model_len`` at launch.
