.. _models_builtin_cohere-transcribe-2.0-nano:

==========================
cohere-transcribe-2.0-nano
==========================

- **Model Name:** cohere-transcribe-2.0-nano
- **Model Family:** cohere_asr_v2
- **Abilities:** ['audio2text']
- **Multilingual:** True

Specifications
^^^^^^^^^^^^^^

- **transformers model ID:** CohereLabs/cohere-transcribe-2.0-nano
- **vLLM model ID:** CohereLabs/cohere-transcribe-2.0-nano-vllm

.. note::

   Use ``--model-engine vLLM`` on Linux with an NVIDIA GPU and ``vllm[audio]==0.36.0``. For word timestamps, Xinference aligns the vLLM transcript on CPU using the same weights and the Transformers processor from the selected hub.

Execute the following command to launch the model::

   xinference launch --model-name cohere-transcribe-2.0-nano --model-type audio --model-engine transformers

Available engines
^^^^^^^^^^^^^^^^^

* ``transformers``
* ``vLLM``