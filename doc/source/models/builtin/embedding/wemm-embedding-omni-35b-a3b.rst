.. _models_builtin_wemm-embedding-omni-35b-a3b:

===========================
WeMM-Embedding-Omni-35B-A3B
===========================

- **Model Name:** WeMM-Embedding-Omni-35B-A3B
- **Languages:** multilingual
- **Abilities:** embed

Specifications
^^^^^^^^^^^^^^

- **Dimensions:** 2048
- **Max Tokens:** 32768
- **Model ID:** tencent/WeMM-Embedding-Omni-35B-A3B
- **Model Hubs**: `Hugging Face <https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B>`__

Execute the following command to launch the model::

   xinference launch --model-name WeMM-Embedding-Omni-35B-A3B --model-type embedding --model-engine sentence_transformers --model-format pytorch --quantization none

- **FP8:** `Hugging Face <https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-FP8>`__
- **GGUF:** `Hugging Face <https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-GGUF>`__

See :ref:`wemm_embedding_omni` for FP8 and GGUF setup, audio and video inputs, and Matryoshka dimensions.
