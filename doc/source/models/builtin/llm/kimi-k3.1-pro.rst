.. _models_llm_kimi-k3.1-pro:

========================================
Kimi-K3.1-Pro
========================================

- **Context Length:** 1048576
- **Model Name:** Kimi-K3.1-Pro
- **Languages:** en, zh
- **Abilities:** chat, vision, reasoning, tools
- **Description:** Kimi K3.1 Pro is a multimodal mixture-of-experts model post-trained from Kimi K3 with a one-million-token context window.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 2779_93 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 2779_93
- **Quantizations:** none
- **Engines**: vLLM, SGLang
- **Model ID:** moonshotai/Kimi-K3.1-Pro
- **Model Hubs**:  `Hugging Face <https://huggingface.co/moonshotai/Kimi-K3.1-Pro>`__, `ModelScope <https://modelscope.cn/models/moonshotai/Kimi-K3.1-Pro>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Kimi-K3.1-Pro --size-in-billions 2779_93 --model-format pytorch --quantization ${quantization}
