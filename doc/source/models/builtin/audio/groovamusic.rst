.. _models_builtin_groovamusic:

===========
GroovaMusic
===========

- **Model Name:** GroovaMusic
- **Model Family:** groovamusic
- **Abilities:** ['text2music']
- **Multilingual:** True

Specifications
^^^^^^^^^^^^^^

- **PyTorch model ID:** inclusionAI/GroovaMusic
- **SGLang model ID:** inclusionAI/GroovaMusic

.. note::

   For non-commercial academic research only. See :ref:`GroovaMusic license and usage <groovamusic_speech>`.

Execute the following command to launch the model::

   xinference launch --model-name GroovaMusic --model-type audio --model-engine PyTorch

Available engines
^^^^^^^^^^^^^^^^^

* ``PyTorch``
* ``SGLang``