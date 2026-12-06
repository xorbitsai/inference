.. _models_llm_minicpm5-15b-a2.5b:

========================================
MiniCPM5-15B-A2.5B
========================================

- **Context Length:** 524288
- **Model Name:** MiniCPM5-15B-A2.5B
- **Languages:** en, zh
- **Abilities:** chat, reasoning, hybrid, tools
- **Description:** MiniCPM5-15B-A2.5B is a text mixture-of-experts model with 15 billion total parameters and 2.5 billion active parameters per token. It supports configurable thinking and XML-style tool calls. The bundled vLLM and SGLang virtualenv recipes require online installation. Use Transformers with the bundled offline package mirror.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 15 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 15
- **Quantizations:** none
- **Engines**: vLLM, Transformers, SGLang
- **Model ID:** openbmb/MiniCPM5-15B-A2.5B
- **Model Hubs**:  `Hugging Face <https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B>`__, `ModelScope <https://modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name MiniCPM5-15B-A2.5B --size-in-billions 15 --model-format pytorch --quantization ${quantization}
