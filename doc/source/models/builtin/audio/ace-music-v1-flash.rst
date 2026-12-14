.. _models_builtin_ace-music-v1-flash:

==================
ACE-Music-V1-Flash
==================

- **Model Name:** ACE-Music-V1-Flash
- **Model Family:** ace_music_v1_flash
- **Abilities:** ['text2music']
- **Multilingual:** True

Specifications
^^^^^^^^^^^^^^

- **PyTorch (bf16) model ID:** ACE-Music/ACE-Music-V1-Flash
- **vLLM (bf16) model ID:** ACE-Music/ACE-Music-V1-Flash
- **vLLM (fp8) model ID:** ACE-Music/ACE-Music-V1-Flash
- **vLLM (int8) model ID:** ACE-Music/ACE-Music-V1-Flash
- **vLLM (int4) model ID:** ACE-Music/ACE-Music-V1-Flash
- **vLLM (mxfp8) model ID:** ACE-Music/ACE-Music-V1-Flash

Execute the following command to launch the model::

   xinference launch --model-name ACE-Music-V1-Flash --model-type audio --model-engine PyTorch

Available engines
^^^^^^^^^^^^^^^^^

* ``PyTorch``
* ``vLLM``

Available quantizations by engine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``PyTorch``: ``bf16``
* ``vLLM``: ``bf16``, ``fp8``, ``int8``, ``int4``, ``mxfp8``