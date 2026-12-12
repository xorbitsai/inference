.. _models_builtin_confucius4-r2t2:

===============
Confucius4-R2T2
===============

- **Model Name:** Confucius4-R2T2
- **Model Family:** confucius4_r2t2
- **Abilities:** ['audio2text', 'audio2text_streaming_only']
- **Multilingual:** True

Specifications
^^^^^^^^^^^^^^

- **Model ID:** netease-youdao/Confucius4-R2T2

.. note::

   Requires Linux with an NVIDIA CUDA GPU (uses the ``vLLM`` engine).

Execute the following command to launch the model::

   xinference launch --model-name Confucius4-R2T2 --model-type audio --model-engine vLLM