.. _models_llm_minicpm-o-4.5:

========================================
MiniCPM-o-4.5
========================================

- **Context Length:** 40960
- **Model Name:** MiniCPM-o-4.5
- **Languages:** en, zh
- **Abilities:** full_duplex, audio, vision, omni
- **Description:** Full-duplex speech and visual interaction on a continuous audio clock. Use the realtime WebSocket endpoint.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 9 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 9
- **Quantizations:** none
- **Engines**: vLLM-Omni, Transformers, SGLang-Omni
- **Model ID:** openbmb/MiniCPM-o-4_5
- **Model Hubs**:  `Hugging Face <https://huggingface.co/openbmb/MiniCPM-o-4_5>`__

See :ref:`full_duplex` for worker setup and the realtime protocol.

.. code-block:: bash

   xinference launch --model-engine vLLM-Omni --model-name MiniCPM-o-4.5 --size-in-billions 9 --model-format pytorch --quantization none --enable-virtual-env
   xinference launch --model-engine Transformers --model-name MiniCPM-o-4.5 --size-in-billions 9 --model-format pytorch --quantization none --enable-virtual-env
   xinference launch --model-engine SGLang-Omni --model-name MiniCPM-o-4.5 --size-in-billions 9 --model-format pytorch --quantization none --enable-virtual-env

Model Spec 2 (gptq, 9 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** gptq
- **Model Size (in billions):** 9
- **Quantizations:** Int4
- **Engines**: SGLang-Omni
- **Model ID:** openbmb/MiniCPM-o-4_5-GPTQ
- **Model Hubs**:  `Hugging Face <https://huggingface.co/openbmb/MiniCPM-o-4_5-GPTQ>`__

See :ref:`full_duplex` for worker setup and the realtime protocol.

.. code-block:: bash

   xinference launch --model-engine SGLang-Omni --model-name MiniCPM-o-4.5 --size-in-billions 9 --model-format gptq --quantization Int4 --enable-virtual-env
