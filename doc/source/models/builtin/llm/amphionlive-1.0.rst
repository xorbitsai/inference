.. _models_llm_amphionlive-1.0:

========================================
AmphionLive-1.0
========================================

- **Context Length:** 40960
- **Model Name:** AmphionLive-1.0
- **Languages:** en, zh
- **Abilities:** full_duplex, audio
- **Description:** Full-duplex voice interaction with typed input and asynchronous tool calls in delegation mode. Requires the AmphionLive MLX runtime.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (mlx, 1_7 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** mlx
- **Model Size (in billions):** 1_7
- **Quantizations:** 4bit
- **Engines**: MLX
- **Model ID:** AmphionLive/AmphionLive-1.0-1.7B-MLX-4bit
- **Model Hubs**:  `Hugging Face <https://huggingface.co/AmphionLive/AmphionLive-1.0-1.7B-MLX-4bit>`__

See :ref:`full_duplex` for worker setup and the realtime protocol.

.. code-block:: bash

   xinference launch --model-engine MLX --model-name AmphionLive-1.0 --size-in-billions 1_7 --model-format mlx --quantization 4bit --disable-virtual-env

Model Spec 2 (mlx, 4 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** mlx
- **Model Size (in billions):** 4
- **Quantizations:** 4bit
- **Engines**: MLX
- **Model ID:** AmphionLive/AmphionLive-1.0-4B-MLX-4bit
- **Model Hubs**:  `Hugging Face <https://huggingface.co/AmphionLive/AmphionLive-1.0-4B-MLX-4bit>`__

See :ref:`full_duplex` for worker setup and the realtime protocol.

.. code-block:: bash

   xinference launch --model-engine MLX --model-name AmphionLive-1.0 --size-in-billions 4 --model-format mlx --quantization 4bit --disable-virtual-env

Model Spec 3 (mlx, 9 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** mlx
- **Model Size (in billions):** 9
- **Quantizations:** 4bit
- **Engines**: MLX
- **Model ID:** AmphionLive/AmphionLive-1.0-9B-MLX-4bit
- **Model Hubs**:  `Hugging Face <https://huggingface.co/AmphionLive/AmphionLive-1.0-9B-MLX-4bit>`__

See :ref:`full_duplex` for worker setup and the realtime protocol.

.. code-block:: bash

   xinference launch --model-engine MLX --model-name AmphionLive-1.0 --size-in-billions 9 --model-format mlx --quantization 4bit --disable-virtual-env
