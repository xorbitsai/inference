.. _models_llm_deepseek-v4.1-flash-1214:

========================================
DeepSeek-V4.1-Flash-1214
========================================

- **Context Length:** 1048576
- **Model Name:** DeepSeek-V4.1-Flash-1214
- **Languages:** en, zh
- **Abilities:** chat, vision, reasoning, hybrid, tools
- **Description:** DeepSeek-V4.1-Flash-1214 is a 552B multimodal mixture-of-experts model. It accepts text and images and supports parallel tool calls and configurable reasoning effort.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (fp8, 552 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp8
- **Model Size (in billions):** 552
- **Quantizations:** fp8
- **Engines**: vLLM, SGLang
- **Model ID:** deepseek-ai/DeepSeek-V4.1-Flash-1214
- **Model Hubs**:  `Hugging Face <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214>`__, `ModelScope <https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name DeepSeek-V4.1-Flash-1214 --size-in-billions 552 --model-format fp8 --quantization ${quantization}
