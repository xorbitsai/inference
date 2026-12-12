.. _wemm_embedding_omni:

===================
WeMM-Embedding-Omni
===================

BF16 and FP8 use Sentence Transformers with ``transformers==5.11.0`` and
``sentence-transformers==5.7.0``. The dense FP8 checkpoints require a CUDA GPU
with FP8 matrix multiplication. The 35B-A3B FP8 checkpoint stores FP8 weights
and uses BF16 computation. Both 35B-A3B Sentence Transformers formats require
CUDA builds of ``flash-linear-attention==0.5.2`` and ``causal-conv1d==1.7.0``.

.. code-block:: bash

   xinference launch --model-name WeMM-Embedding-Omni-5B --model-type embedding \
     --model-engine sentence_transformers --model-format pytorch --quantization none
   xinference launch --model-name WeMM-Embedding-Omni-5B --model-type embedding \
     --model-engine sentence_transformers --model-format fp8 --quantization fp8

GGUF uses Tencent's Python media frontend and its persistent llama.cpp worker.
Install FFmpeg and build the official worker on the Xinference worker host.
Set ``XINFERENCE_WEMM_GGUF_SOURCE`` to the trusted source checkout and
``XINFERENCE_WEMM_GGUF_RUNNER`` to the built executable before starting Xinference.
The build below enables CUDA.

.. code-block:: bash

   git clone https://github.com/Tencent/WeMM-Embedding.git
   git -C WeMM-Embedding checkout 845ddf6d95b3f0fbe8d6af1b572a25fb037d8a11
   git clone https://github.com/ggml-org/llama.cpp.git
   git -C llama.cpp checkout "$(cat WeMM-Embedding/runtime/gguf/llama.cpp.rev)"
   cmake -S WeMM-Embedding/runtime/gguf -B WeMM-Embedding/build/gguf \
     -DLLAMA_CPP_SOURCE="$PWD/llama.cpp" -DGGML_CUDA=ON
   cmake --build WeMM-Embedding/build/gguf --target wemm-gguf-embed -j
   export XINFERENCE_WEMM_GGUF_SOURCE="$PWD/WeMM-Embedding"
   export XINFERENCE_WEMM_GGUF_RUNNER="$PWD/WeMM-Embedding/build/gguf/bin/wemm-gguf-embed"

GGUF supports ``Q6_K`` (default), ``Q4_K_M``, and ``Q8_0``. Xinference downloads
the selected language GGUF and the shared BF16 vision and audio weights.

.. code-block:: bash

   xinference launch --model-name WeMM-Embedding-Omni-5B --model-type embedding \
     --model-engine wemm_gguf --model-format ggufv2 --quantization Q6_K \
     --n-gpu 1 --device cuda --gpu_layers 999

``--device cuda`` places the media frontend on the GPU. ``--gpu_layers``
independently sets how many language model layers the llama.cpp worker
offloads to the GPU. The default is ``0``, which keeps the language model
on the CPU. The example uses ``999`` to offload all layers.

For CPU-only inference, build with ``-DGGML_CUDA=OFF``. Replace
``--n-gpu 1 --device cuda --gpu_layers 999`` with
``--n-gpu none --device cpu --gpu_layers 0``.

Send inputs to ``POST /v1/embeddings``. Use a list for a batch. The response
preserves input order. Set ``use_audio_in_video`` to ``true`` and pass the original
video container to encode frames and soundtrack together.

.. code-block:: json

   {
     "model": "WeMM-Embedding-Omni-5B",
     "dimensions": 256,
     "input": [
       "A text document",
       {"image": "https://example.com/page.png"},
       {"text": "A page caption", "image": "https://example.com/page.png"},
       {"audio": "https://example.com/speech.wav"},
       {"video": ["https://example.com/frame-1.png", "https://example.com/frame-2.png"]},
       {"video": "https://example.com/clip.mp4", "use_audio_in_video": true}
     ]
   }

Media inputs accept HTTP(S) URLs and base64 data URLs. Server-local paths
require ``XINFERENCE_MEDIA_ALLOW_LOCAL_PATH=true``.

The WeMM-Embedding-Omni virtual environment installs PyAV 16.0.1,
which provides wheels for CPython 3.10 through 3.14.

All engines pool the final ``<embedding>`` token and L2-normalize the output.
Leave ``dimensions`` unset for the native size. All models support 64, 128, 256,
512, and 1024 dimensions. The 3B and 35B-A3B also support 2048, the 5B
supports 2560, and the 9B supports 2048 and 4096.
