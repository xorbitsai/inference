.. _models_llm_muse-spark-open:

========================================
Muse-Spark-Open
========================================

- **Context Length:** 1048576
- **Model Name:** Muse-Spark-Open
- **Languages:** en
- **Abilities:** chat, vision, reasoning, tools
- **Description:** Meta Muse Spark Open is a multimodal mixture-of-experts model with 816B total and 42B active parameters.


Runtime requirements
^^^^^^^^^^^^^^^^^^^^

Use Python 3.11 or later with vLLM >= 0.33.0 or SGLang >= 0.5.23.
For gated Hugging Face downloads, request access to the checkpoint and authenticate on the worker.
Check the `deployment recipes <https://huggingface.co/blog/meta-muse-spark-open>`__ for GPU memory and parallelism requirements before downloading.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 816 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 816
- **Quantizations:** none
- **Engines**: vLLM, SGLang
- **Model ID:** meta-models/Muse-Spark-Open-816B-A42B
- **Model Hubs**:  `Hugging Face <https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B>`__, `ModelScope <https://modelscope.cn/models/meta-models/Muse-Spark-Open-816B-A42B>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Muse-Spark-Open --size-in-billions 816 --model-format pytorch --quantization ${quantization}


Model Spec 2 (fp4, 816 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp4
- **Model Size (in billions):** 816
- **Quantizations:** FP4
- **Engines**: vLLM, SGLang
- **Model ID:** meta-models/Muse-Spark-Open-816B-A42B-NVFP4
- **Model Hubs**:  `Hugging Face <https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4>`__, `ModelScope <https://modelscope.cn/models/meta-models/Muse-Spark-Open-816B-A42B-NVFP4>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name Muse-Spark-Open --size-in-billions 816 --model-format fp4 --quantization ${quantization}
