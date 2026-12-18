.. _models_builtin_wemm-embedding-omni-9b:

======================
WeMM-Embedding-Omni-9B
======================

- **Model Name:** WeMM-Embedding-Omni-9B
- **Languages:** multilingual
- **Abilities:** embed

Specifications
^^^^^^^^^^^^^^

- **Dimensions:** 4096
- **Max Tokens:** 32768
- **Model ID:** tencent/WeMM-Embedding-Omni-9B
- **Model Hubs**: `Hugging Face <https://huggingface.co/tencent/WeMM-Embedding-Omni-9B>`__

Execute the following command to launch the model::

   xinference launch --model-name WeMM-Embedding-Omni-9B --model-type embedding --model-engine sentence_transformers --model-format pytorch --quantization none

- **FP8:** `Hugging Face <https://huggingface.co/tencent/WeMM-Embedding-Omni-9B-FP8>`__
- **GGUF:** `Hugging Face <https://huggingface.co/tencent/WeMM-Embedding-Omni-9B-GGUF>`__

See :ref:`wemm_embedding_omni` for FP8 and GGUF setup, audio and video inputs, and Matryoshka dimensions.
