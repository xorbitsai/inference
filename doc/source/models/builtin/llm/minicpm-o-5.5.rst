.. _models_llm_minicpm-o-5.5:

========================================
MiniCPM-o-5.5
========================================

- **Context Length:** 262144
- **Model Name:** MiniCPM-o-5.5
- **Languages:** en, zh
- **Abilities:** full_duplex, audio, vision, omni
- **Description:** Native full-duplex audio and visual interaction with optional client-side function calls. Use the realtime WebSocket endpoint.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 35
- **Quantizations:** none
- **Engines**: vLLM-Omni, SGLang-Omni
- **Model ID:** openbmb/MiniCPM-o-5_5
- **Model Hubs**:  `Hugging Face <https://huggingface.co/openbmb/MiniCPM-o-5_5>`__, `ModelScope <https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5>`__

See :ref:`full_duplex` for worker setup and the realtime protocol.

.. code-block:: bash

   xinference launch --model-engine vLLM-Omni --model-name MiniCPM-o-5.5 --size-in-billions 35 --model-format pytorch --quantization none --enable-virtual-env --n-gpu 2
   xinference launch --model-engine SGLang-Omni --model-name MiniCPM-o-5.5 --size-in-billions 35 --model-format pytorch --quantization none --enable-virtual-env --n-gpu 2
