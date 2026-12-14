.. _decision_models:

Decision Models (Experimental)
==============================

.. versionadded:: v5.0.0

Decision models answer several named questions about the same input through ``/v1/systemone``. They accept text or structured JSON and optionally one PNG, JPEG, or WebP image as a Base64 data URL. They return yes/no probabilities, choices with option probabilities, or scores over ordered levels.

Built-in Decision models
------------------------

.. list-table::
   :header-rows: 1

   * - Model
     - Size
     - Engine
   * - :ref:`clef-flash <models_decision_clef-flash>`
     - 9B
     - vLLM, SGLang, Transformers, llama.cpp, MLX
   * - :ref:`clef-omni <models_decision_clef-omni>`
     - 30B-A3B
     - vLLM, Transformers
   * - :ref:`d3 <models_decision_d3>`
     - 27B
     - vLLM, MLX, Transformers
   * - :ref:`d3-flash <models_decision_d3-flash>`
     - 9B
     - vLLM, MLX, Transformers
   * - :ref:`d3-mini <models_decision_d3-mini>`
     - 4B
     - vLLM, MLX, Transformers
   * - :ref:`d3-nano <models_decision_d3-nano>`
     - 2B
     - vLLM, MLX, Transformers
   * - :ref:`d3-lite <models_decision_d3-lite>`
     - 0.8B
     - vLLM, MLX, Transformers
   * - :ref:`d3-edge <models_decision_d3-edge>`
     - 0.6B
     - vLLM, MLX, Transformers

For CPU inference, select Transformers, ``pytorch``, ``none``, and CPU in the Web UI. Enable the model virtual environment to install the required packages. Start with ``d3-edge`` if memory is limited.

For GPU inference on Linux, Clef Omni and the D3 family support vLLM 0.34.x with one GPU per replica.

D3 on Apple Silicon uses ``mlx-decision`` 1.4.0 or newer and Python 3.12 or newer. Select MLX with ``pytorch`` and ``none`` to load the original BF16 checkpoint. Xinference installs ``mlx-decision`` in the model's virtual environment when it is enabled.

Launch the model
----------------

.. code-block:: console

   xinference launch --model-type decision --model-name d3-edge --model-engine Transformers --n-gpu none --enable-virtual-env
   xinference launch --model-type decision --model-name d3-edge --model-engine vLLM
   xinference launch --model-type decision --model-name d3-edge --model-engine MLX --model-format pytorch --quantization none
   xinference launch --model-type decision --model-name clef-omni --model-engine vLLM

Clef Flash supports the following engines. Xinference can install their dependencies in the model's virtual environment.

.. list-table::
   :header-rows: 1

   * - Engine
     - Checkpoint
     - Runtime
   * - vLLM
     - BF16
     - vLLM 0.34.0 or newer on Linux with one GPU
   * - SGLang
     - BF16
     - SGLang 0.5.23 or newer on Linux with one GPU
   * - Transformers
     - BF16 weights
     - Transformers 5.17.0 and PyTorch 2.11 or newer
   * - llama.cpp
     - Q4_K_M GGUF
     - xllamacpp 2026.11.12815 or newer
   * - MLX
     - 8-bit MLX
     - mlx-vlm 0.8.1 or newer on Apple Silicon

For SGLang, the static GPU memory fraction for weights and caches defaults to 0.88. Set ``--mem_fraction_static`` at launch to tune this budget.

The GGUF vision projector is required for images. The built-in GGUF registration downloads it with the weights. For a local GGUF path, place the projector next to the weights.

Choose quantization
-------------------

In the Web UI, select the model engine, model format, and quantization in the Decision launch dialog. The choices come from the model registration. Clef Flash offers Q4_K_M with llama.cpp and 8bit with MLX.

On vLLM, D3 27B offers the prequantized ``fp8`` checkpoint. Its weights are about 31.9 GB and one GPU must also have room for the runtime. D3 Flash, Mini, Nano, Lite, and Edge offer ``fp8-online``, which loads the original checkpoint and quantizes the language model's linear layers during startup. The vision encoder and decision readout keep their checkpoint precision.

.. code-block:: console

   xinference launch --model-type decision --model-name d3 --model-engine vLLM --quantization fp8
   xinference launch --model-type decision --model-name d3-edge --model-engine vLLM --quantization fp8-online

Ask a decision question
-----------------------

.. code-block:: bash

   curl http://127.0.0.1:9997/v1/systemone \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "d3-edge",
       "state": "I was charged twice for this order.",
       "questions": {
         "team": {
           "type": "choice",
           "instructions": "Which team should handle the ticket?",
           "criteria": {"billing": "Payments and refunds", "shipping": "Delivery issues"}
         },
         "refund": {
           "type": "noul",
           "instructions": "Did the customer explicitly ask for a refund?"
         }
       }
     }'

For the Python client, use ``client.get_model("d3-edge").decide(state, questions)``. The API returns an ``answers`` object keyed by question name and includes token usage. Each engine's confidence values reflect its decision implementation.

Transformers dynamically batches text requests for D3 and Clef Flash. Set ``batch_size`` to limit requests per batch and ``batch_interval`` to control the wait for the next request in seconds. Set ``batch_size=1`` to disable cross-request batching. Image requests run individually.

Xinference forwards concurrent requests to vLLM and SGLang for native scheduling. MLX, llama.cpp and Clef Omni on Transformers process one request per replica at a time. Replica policy extensions can inspect engine load and move waiting requests to an idle replica.

A running vLLM language model that advertises the ``decision`` ability can also answer text-only questions through ``/v1/systemone``. Use the running model's UID in the request.
