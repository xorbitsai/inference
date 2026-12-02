.. _decision_models:

Decision Models (Experimental)
==============================

.. versionadded:: v5.0.0

A decision model answers several named questions about the same input. Clef Flash accepts a string, a JSON object or array, and one optional PNG, JPEG, or WebP image as a base64 data URL. It returns a yes/no probability, a choice with option probabilities, or a score over ordered levels.

Launch the model
----------------

.. code-block:: console

   xinference launch --model-type decision --model-name clef-flash --model-engine vLLM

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
     - Transformers 5.10.2 and PyTorch 2.11 or newer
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
       "model": "clef-flash",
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

For the Python client, use ``client.get_model("clef-flash").decide(state, questions)``. The API returns an ``answers`` object keyed by question name and includes token usage. Each engine's confidence values reflect its decision implementation.
