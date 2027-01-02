.. _models_builtin_zonos3-small:

============
ZONOS3-Small
============

- **Model Name:** ZONOS3-Small
- **Model Family:** zonos3_small
- **Abilities:** ['text2audio', 'text2audio_zero_shot', 'text2audio_voice_cloning', 'text2audio_voice_design', 'audio2text']
- **Multilingual:** True

Specifications
^^^^^^^^^^^^^^

- **transformers (none) model ID:** Zyphra/ZONOS3-Small
- **PyTorch (q8) model ID:** Zyphra/ZONOS3-Small
- **PyTorch (nvfp4) model ID:** Zyphra/ZONOS3-Small
- **PyTorch (bf16) model ID:** Zyphra/ZONOS3-Small
- **SGLang-Omni (none) model ID:** Zyphra/ZONOS3-Small
- **GGML (q4_0) model ID:** Zyphra/ZONOS3-Small
- **GGML (q8_0) model ID:** Zyphra/ZONOS3-Small

Execute the following command to launch the model::

   xinference launch --model-name ZONOS3-Small --model-type audio --model-engine transformers

Available engines
^^^^^^^^^^^^^^^^^

* ``transformers``
* ``PyTorch``
* ``SGLang-Omni``
* ``GGML``

Available quantizations by engine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``transformers``: ``none``
* ``PyTorch``: ``q8``, ``nvfp4``, ``bf16``
* ``SGLang-Omni``: ``none``
* ``GGML``: ``q4_0``, ``q8_0``
