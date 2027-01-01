.. _models_llm_hy4:

========================================
Hy4
========================================

- **Context Length:** 1048576
- **Model Name:** Hy4
- **Languages:** en, zh
- **Abilities:** chat, vision, tools, reasoning, hybrid
- **Description:** Tencent Hy4 is a multimodal mixture-of-experts model with 774B total and 49B active parameters.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 774 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 774
- **Quantizations:** none
- **Engines**: vLLM, Transformers, SGLang
- **Model ID:** tencent/Hy4
- **Model Hubs**:  `Hugging Face <https://huggingface.co/tencent/Hy4>`__, `ModelScope <https://modelscope.cn/models/Tencent-Hunyuan/Hy4>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Hy4 --size-in-billions 774 --model-format pytorch --quantization ${quantization}


Model Spec 2 (fp8, 774 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp8
- **Model Size (in billions):** 774
- **Quantizations:** fp8
- **Engines**: vLLM, Transformers, SGLang
- **Model ID:** tencent/Hy4-FP8
- **Model Hubs**:  `Hugging Face <https://huggingface.co/tencent/Hy4-FP8>`__, `ModelScope <https://modelscope.cn/models/Tencent-Hunyuan/Hy4-FP8>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Hy4 --size-in-billions 774 --model-format fp8 --quantization ${quantization}


Model Spec 3 (ggufv2, 774 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** ggufv2
- **Model Size (in billions):** 774
- **Quantizations:** Q4_K_M
- **Engines**: llama.cpp
- **Model ID:** AngelSlim/Hy4-GGUF
- **Model Hubs**:  `Hugging Face <https://huggingface.co/AngelSlim/Hy4-GGUF>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Hy4 --size-in-billions 774 --model-format ggufv2 --quantization ${quantization}


Model Spec 4 (ggufv2, 774 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** ggufv2
- **Model Size (in billions):** 774
- **Quantizations:** IQ2
- **Engines**: llama.cpp
- **Model ID:** AngelSlim/Hy4-GGUF
- **Model Hubs**:  `Hugging Face <https://huggingface.co/AngelSlim/Hy4-GGUF>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Hy4 --size-in-billions 774 --model-format ggufv2 --quantization ${quantization}
