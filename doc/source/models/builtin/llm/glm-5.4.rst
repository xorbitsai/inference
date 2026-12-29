.. _models_llm_glm-5.4:

========================================
glm-5.4
========================================

- **Context Length:** 1048576
- **Model Name:** glm-5.4
- **Languages:** en, zh
- **Abilities:** chat, vision, tools, reasoning
- **Description:** GLM-5.4 is a multimodal Loop Transformer for reasoning, coding and agentic tasks.

Runtime requirements
^^^^^^^^^^^^^^^^^^^^

In Xinference, vLLM supports text only. For image input, use SGLang or Transformers (BF16).

The model virtual environment installs a pinned development build from
`vLLM PR 77220 <https://github.com/vllm-project/vllm/pull/77220>`__,
`SGLang PR 60922 <https://github.com/sgl-project/sglang/pull/60922>`__ or
`Transformers PR 52355 <https://github.com/huggingface/transformers/pull/52355>`__.
Transformers supports BF16 only. Install Git and allow access to GitHub.
Building vLLM also requires a CUDA toolchain.

On workers with limited RAM, set ``MAX_JOBS=2`` and ``NVCC_THREADS=1`` before
starting the worker to limit parallel compilation of vLLM. Set ``CUDA_HOME``
to the CUDA toolkit directory and add ``$CUDA_HOME/bin`` to ``PATH``.

If the worker already runs a compatible build such as
``vllm/vllm-openai:glm54`` or ``lmsysorg/sglang:glm-5.4``, install
``qwen-omni-utils`` and ``audioread`` for vLLM or ``qwen-vl-utils!=0.0.9`` for SGLang and pass
``--disable-virtual-env`` to ``xinference launch``. Xinference checks for
``GlmLoopForConditionalGeneration`` in the engine registry. See the
`vLLM recipe <https://recipes.vllm.ai/zai-org/GLM-5.4>`__ and
`SGLang recipe <https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.4>`__
for hardware and installation instructions.

Choose ``pytorch`` with ``none`` for BF16, or ``fp8`` with ``FP8`` or ``MXFP8``
for the corresponding quantized checkpoint.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 754 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 754
- **Quantizations:** none
- **Engines**: vLLM, Transformers, SGLang
- **Model ID:** zai-org/GLM-5.4-BF16
- **Model Hubs**:  `Hugging Face <https://huggingface.co/zai-org/GLM-5.4-BF16>`__, `ModelScope <https://modelscope.cn/models/ZhipuAI/GLM-5.4-BF16>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name glm-5.4 --size-in-billions 754 --model-format pytorch --quantization ${quantization}


Model Spec 2 (fp8, 754 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp8
- **Model Size (in billions):** 754
- **Quantizations:** FP8
- **Engines**: vLLM, SGLang
- **Model ID:** zai-org/GLM-5.4-FP8
- **Model Hubs**:  `Hugging Face <https://huggingface.co/zai-org/GLM-5.4-FP8>`__, `ModelScope <https://modelscope.cn/models/ZhipuAI/GLM-5.4-FP8>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name glm-5.4 --size-in-billions 754 --model-format fp8 --quantization ${quantization}


Model Spec 3 (fp8, 754 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp8
- **Model Size (in billions):** 754
- **Quantizations:** MXFP8
- **Engines**: vLLM, SGLang
- **Model ID:** zai-org/GLM-5.4
- **Model Hubs**:  `Hugging Face <https://huggingface.co/zai-org/GLM-5.4>`__, `ModelScope <https://modelscope.cn/models/ZhipuAI/GLM-5.4>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name glm-5.4 --size-in-billions 754 --model-format fp8 --quantization ${quantization}

