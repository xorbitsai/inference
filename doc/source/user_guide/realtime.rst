.. _realtime_sessions:

Realtime model sessions
=======================

Use ``WS /v1/models/{model_uid}/realtime`` for continuous media input. When authentication is enabled, send ``Authorization: Bearer <API_KEY>``; model permissions and the ``models:read`` scope apply. This is a Xinference protocol, not the OpenAI Realtime API.

The configured ``XINFERENCE_ALLOWED_IPS`` allowlist also applies before WebSocket upgrade.

For segmental transcription on PyTorch, launch ``Fun-ASR-Nano-2512`` or ``Fun-ASR-MLT-Nano-2512`` with ``realtime=True``. Both reuse the loaded ASR and FSMN VAD weights without vLLM. The model environment needs FunASR with ``DynamicStreamingVAD``.

.. code-block:: python

   from xinference.client import Client

   client = Client("http://localhost:9997", api_key="<API_KEY>")
   uid = client.launch_model(
       model_name="Fun-ASR-Nano-2512",
       model_type="audio",
       model_engine="PyTorch",
       realtime=True,
   )

For MLT-Nano, omit ``--model-engine``. This command uses the worker's FunASR installation. Set ``language`` to ``auto`` in the session to transcribe without a language hint.

.. code-block:: bash

   xinference launch --model-type audio --model-name Fun-ASR-MLT-Nano-2512 \
     --disable-virtual-env --realtime true

Send the configuration below, wait for ``session.started``, then send binary mono 16 kHz PCM16 little-endian audio without a WAV header. Send ``input.end`` to flush accepted audio, or ``session.cancel`` to cancel. Results use increasing ``seq`` values; replace cumulative ``sentences`` and mutable ``partial`` snapshots instead of appending them. Success requires one final output and ``session.closed`` with reason ``completed``.

.. code-block:: json

   {
     "event": "session.start",
     "protocol_version": 1,
     "task": "audio.transcription",
     "input": {
       "audio": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
     },
     "parameters": {"language": "auto", "hotwords": []}
   }

Only connection initialization uses Actor routing. Media and results use an authenticated persistent connection to the model process. Configure ``XINFERENCE_REALTIME_BIND_HOST`` and ``XINFERENCE_REALTIME_ADVERTISE_HOST`` when the Worker address is unsuitable. Keep internal ports on a trusted private network or encrypted tunnel; this endpoint does not provide TLS itself. The Web UI uses the same origin by default. Set ``XINFERENCE_REALTIME_ALLOWED_ORIGINS`` to restrict browsers to an explicit list of origins.

To test voice interaction, open **Running Models**, select a full-duplex model and click **Start voice chat**. Use HTTPS or localhost. Speak while the model replies. The panel shows sent and received audio durations and enables text input and explicit interruption only when supported. End the call to release the microphone.

The limits and locking below apply to Nano and VibeVoice. The Qwen3 engines use the separate defaults described later.

Defaults are one realtime session per replica, 64 KiB input frames, 2 MiB output messages, eight-element input and output queues, 60 seconds of media inactivity, and 30 minutes per session. File requests and realtime sessions share request-limit accounting and inference locking. Cancellation retains capacity until an already running native operation finishes; safe unloading can therefore exceed the drain timeout. Real-GPU latency, accuracy and capacity still require deployment validation.

.. code-block:: bash

   export XINFERENCE_REALTIME_MAX_SESSIONS=1

Run the repository probe with a mono PCM16 WAV, using ``XINFERENCE_API_KEY`` from the environment. A 30–60 second speech recording must produce nonempty text before the last audio frame and ``input.end``. The probe cannot independently prove zero media RPC or resource cleanup; run the runtime integration tests as well.

.. code-block:: bash

   python benchmark/realtime_ws_probe.py \
     --url "ws://localhost:9997/v1/models/<MODEL_UID>/realtime" \
     --audio ./samples/zh_60s.wav \
     --language auto --chunk-ms 100 --require-interim \
     --report ./reports/nano_realtime.json

VibeVoice streaming ASR
-----------------------

Launch ``VibeVoice-ASR-Streaming-1.5B`` or ``VibeVoice-ASR-Streaming-7B`` with
``PyTorch``. Both models use the WebSocket protocol above and enable streaming
at launch. File uploads to ``/v1/audio/transcriptions`` are unsupported.
Xinference bundles the PyTorch inference code for Microsoft's
`VibeVoice streaming ASR <https://github.com/microsoft/VibeVoice/blob/main/docs/vibevoice-asr-streaming.md>`_.
The model virtual environment installs Transformers 4.57.6, Accelerate and SoXR.
For offline use, cache the model weights and prepare the dependency wheels in advance.

.. code-block:: python

   uid = client.launch_model(
       model_name="VibeVoice-ASR-Streaming-1.5B",
       model_type="audio",
       model_engine="PyTorch",
       download_hub="modelscope",
       enable_virtual_env=True,
   )

When ``xinference-local`` listens on ``0.0.0.0`` in a single container, add the
following ``envs`` argument to ``launch_model`` so the gateway can reach the
replica. For a separate worker, use an internal address reachable from the
gateway.

.. code-block:: python

   envs={
       "XINFERENCE_REALTIME_BIND_HOST": "127.0.0.1",
       "XINFERENCE_REALTIME_ADVERTISE_HOST": "127.0.0.1",
   }

Use ``"parameters": {"language": "auto", "hotwords": ["Microsoft", "VibeVoice"]}``
in ``session.start``. The model detects the language automatically even when
``language`` contains a language code. The adapter passes the hotwords to the
model as comma-separated ``context_info``.

Each session continuously resamples the 16 kHz input to 24 kHz. The first
decode requires a full chunk plus lookahead as defined in
``preprocessor_config.json``. The current checkpoints need about 3.47 seconds
of audio for that window. Shorter recordings may only return text after
``input.end``.

Display the ``sentences`` texts followed by ``partial`` without inserting spaces.
The time ranges describe audio chunks, so they can split words or speaker
turns. After ``input.end``, use the final ``text`` for the complete transcript,
including the model's speaker labels.

Nano launch options
-------------------

With ``realtime=True``, set ``realtime_options`` at model launch, not in session ``parameters``. In the Web UI, add an engine parameter named ``realtime_options`` with the JSON value below; the UI submits it as an object. REST/Python clients should send an object; JSON object strings are accepted for compatibility with older Web UIs. Unknown fields, non-object JSON and invalid value types are rejected.

.. code-block:: json

   {"optimize":true,"first_partial_ms":960,"partial_interval_ms":1500,"max_segment_ms":6000}

Optimization is disabled by default. This is a candidate configuration, not a latency guarantee. Removing ``realtime_options`` restores defaults; setting only ``optimize=false`` does not reset explicitly configured timing or segment limits.


Qwen3 audio with native batching
--------------------------------

Query ``GET /v1/models/{model_uid}/audio/capabilities`` before enabling voice controls. It reports the loaded adapter’s streaming and VAD support, supported TTS formats, sample rates and voice IDs. Unsupported adapters return an empty object. ``formats`` and ``sample_rates`` describe streaming output; ``file_formats`` lists non-streaming output formats.

Use Linux with CUDA and Python 3.11–3.13. In the model environment, install ``vllm[audio]==0.32.0`` and ``silero-vad[onnx-cpu]`` for ASR; TTS additionally requires ``vllm-omni==0.32.0``. Engine-specific virtualenv packages are included in the built-in model specs.

Launch Qwen3-ASR with ``vLLM``. Each connection owns a Silero VAD state and utterance buffer; English is the default session language. Use the WebSocket protocol above with ``language=en``. Partial results re-decode utterance snapshots; this is segmental transcription, not incremental acoustic encoding. Both 0.6B and 1.7B models are supported.

.. code-block:: python

   asr_uid = client.launch_model(
       model_name="Qwen3-ASR-0.6B", model_type="audio",
       model_engine="vLLM", max_num_seqs=16,
       realtime_options={"partial_interval_ms": 1000, "silence_ms": 512,
                         "min_speech_ms": 160, "max_segment_ms": 6000},
   )

ASR defaults to 16 concurrent sessions per replica. ``XINFERENCE_REALTIME_MAX_SESSIONS`` overrides admission capacity; ``max_num_seqs`` configures native engine scheduling. Concurrent file and WebSocket decodes enter the same AsyncLLM scheduler without a Python inference lock. Cancelling one session aborts only its request and retains its slot until abort settles. Measure throughput, latency and accuracy on the target GPU before choosing production limits.

For ASR, ``max_num_seqs`` must be 1–128 (default 16); ``language=auto`` enables automatic detection. Native engine construction currently blocks the model Actor loop during loading; RPCs to that replica resume after initialization.

Launch Qwen3-TTS CustomVoice with ``vLLM`` for native AsyncOmni batching and streaming. Both 0.6B and 1.7B CustomVoice models are supported; Base and VoiceDesign are excluded. Streaming requires ``stream=true`` and ``response_format=pcm`` and returns mono 24 kHz PCM16 little-endian chunks. The default speaker is ``ryan`` and the default language is English. Close the response to cancel generation.

.. code-block:: python

   tts_uid = client.launch_model(
       model_name="Qwen3-TTS-12Hz-0.6B-CustomVoice", model_type="audio",
       model_engine="vLLM", max_num_seqs=16,
   )

.. code-block:: bash

   curl --no-buffer http://localhost:9997/v1/audio/speech \
     -H "Authorization: Bearer $XINFERENCE_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model":"<TTS_UID>","input":"Hello. How can I help?","voice":"ryan","response_format":"pcm","stream":true}' \
     --output speech.pcm


Confucius4-R2T2 streaming ASR
-----------------------------

Both models use the official stable-prefix decoder. GGUF uses ``LlamaNative`` in ``stream_llama`` mode. Launch either model and connect to the WebSocket above. Streaming is enabled by default. Each replica accepts two independent sessions by default and runs one native decode at a time.

.. code-block:: python

   uid = client.launch_model(
       model_name="Confucius4-R2T2", model_type="audio",
       model_engine="vLLM", download_hub="modelscope",
   )

.. code-block:: python

   uid = client.launch_model(
       model_name="Confucius4-R2T2-GGUF", model_type="audio",
       model_engine="llama.cpp", model_format="ggufv2",
       quantization="Q4_K_M", multimodal_projector="Q8_0",
       download_hub="modelscope",
   )

Choose ``modelscope`` (revision ``master``) or ``huggingface`` (revision ``main``). For GGUF, ``quantization`` accepts ``f16``, ``Q8_0`` or ``Q4_K_M``. Set ``multimodal_projector`` to ``f16``, ``Q8_0`` or the full projector filename. Both default to ``f16``. Xinference caches each quantization separately and downloads the processor, tokenizer and configuration from the standard model repository unless you supply a local ``processor_path``.

Xinference includes the R2T2 Python code. Both engines use ``qwen-asr==0.0.6``, ``transformers==4.57.6`` and a compatible PyTorch build. Only the vLLM engine requires ``vllm==0.14.0``.

For GGUF, add the directory containing a compatible ``qwen3asr_native`` extension to the worker’s ``PYTHONPATH`` before startup. Keep ``native/`` and ``bin/`` together. To build from source, run the following commands from the Xinference repository root with the model’s Python interpreter, a C++17 compiler and the matching CUDA toolkit.

.. code-block:: bash

   python -m pip install cmake==3.31.10 pybind11==3.0.1
   git init build-r2t2/llama.cpp
   git -C build-r2t2/llama.cpp fetch --depth=1 https://github.com/ggml-org/llama.cpp.git \
     ad6c66839af3c5646fba8c6c2e2087a1e4e38948
   git -C build-r2t2/llama.cpp checkout --detach FETCH_HEAD
   cmake -S xinference/thirdparty/confucius4_r2t2 -B build-r2t2 \
     -DLLAMA_CPP_DIR="$PWD/build-r2t2/llama.cpp" \
     -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
     -DPython_EXECUTABLE="$(command -v python)" \
     -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
   cmake --build build-r2t2 --target qwen3asr_native -j 4
   export PYTHONPATH="$PWD/build-r2t2/native${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'from qwen3asr_native import Qwen3ASRNative'

On NVIDIA GB10 with CUDA 13, add ``-DCMAKE_CUDA_ARCHITECTURES=121-real -DGGML_CUDA_NCCL=OFF`` to the CMake configuration command. For a CPU build, use ``-DGGML_CUDA=OFF`` and launch with ``use_gpu=False``. Rebuild for each Python ABI and target platform.

Set ``parameters`` in ``session.start`` to override the model’s ``realtime_options``. Use ``auto`` for language detection, ``zh``, ``en`` or a supported language name. The decoder combines ``hotwords`` and ``context`` into a prompt.

.. code-block:: json

   {
     "language": "auto",
     "hotwords": ["Xinference", "Youdao"],
     "context": "Speech recognition with Xinference",
     "chunk_size_ms": 160,
     "unfixed_token_num": 1
   }

Set ``chunk_size_ms`` to 80–2000 ms (default 160) or use ``chunk_size_sec``. The first chunk includes 160 ms of extra audio. Keep ``unfixed_token_num=1`` for quality or set it to ``0`` for lower latency.

Each ``output`` contains the cumulative confirmed fragments in ``data.sentences`` and only the tentative suffix in ``data.partial``. Replace the previous snapshot on each update. Send ``input.end`` to flush the remaining audio and read the complete ``data.text`` once when ``data.is_final`` is true.

.. _full_duplex:

Native full-duplex inference
----------------------------

Look for ``full_duplex`` in ``GET /v1/models/families``. Each session lasts up to 30 minutes by default. The model listens while speaking. Ordinary chat models with ``stream=True`` only stream output.

For full-duplex-only models, use ``/v1/models/{model_uid}/realtime``. Both completion endpoints return HTTP 400. If ``capabilities.tools`` is true, use the SDK or WebSocket API to return tool results. The voice chat panel closes these sessions before microphone capture. On SGLang-Omni, ``input.rejected`` with reason ``audio_timeout`` means the text was dropped while waiting for audio processing. The session stays open.

Linux GPU deployment
~~~~~~~~~~~~~~~~~~~~

Use Python 3.12 and a CUDA worker. Choose one engine per replica. Xinference starts the native scheduler and shares it across sessions. Scale with replicas. Sharding a session across workers and disaggregated prefill/decode are unsupported.

SGLang-Omni and vLLM-Omni use the native session capacity by default. Set ``max_sessions`` per replica at launch. SGLang-Omni sizes its pipeline for that count. vLLM-Omni requires a compatible preset. For example, ``replica=2, max_sessions=8`` allows up to 16 sessions if both GPUs sustain the load and no lower request or worker limit applies. New calls skip full replicas. Each call stays on its original replica.

MiniCPM-o 5.5
^^^^^^^^^^^^^

Use two GPUs on the same CUDA worker for the 35B-A3B BF16 model (for example, two H100 80 GB GPUs). Both engines split the Thinker across both GPUs and accept audio, images, video frames and interruptions.

vLLM-Omni supports up to eight sessions with this preset. It accepts tools at session start. SGLang-Omni defaults to two sessions and supports ``input.text`` and ``session.update`` in chat mode. For tools, launch SGLang-Omni with ``sampling={"duplex_protocol": "fc"}`` instead. Neither tool mode accepts typed input. The fixed SGLang-Omni TP2 profile requires ``mps="off"`` and rejects ``stage_gpus``, ``cuda_ipc_pool_size_mb`` and ``stage_kv_cache_bytes``.

.. code-block:: python

   uid = client.launch_model(
       model_name="MiniCPM-o-5.5", model_engine="vLLM-Omni",
       model_format="pytorch", model_size_in_billions=35,
       n_gpu=2, enable_virtual_env=True,
   )

For W4A16 on the same two GPUs, set ``quantization="Int4"`` and choose ``model_format="gptq"`` (GPTQ), ``model_format="awq"`` (AWQ) or ``model_format="pytorch"`` (RTN). Only the routed experts are quantized. For legacy vision weights, vLLM-Omni needs about 4 GB of temporary disk space per replica until the model stops.

The original RTN tokenizer lacks 24 duplex tokens. Xinference loads the processor and configuration from the official GPTQ repository on the same hub, keeping the RTN weights. Download-only mode also caches these files for offline use. When using ``model_path``, set ``processor_path`` to a local copy of that processor and configuration. Include ``fc_protocol.py`` for vLLM-Omni tool calls.

This GPTQ configuration ran a voice session on two RTX 3090 Ti GPUs with a 512 MiB Thinker KV cache. Test concurrency and call duration on your hardware.

.. code-block:: python

   uid = client.launch_model(
       model_name="MiniCPM-o-5.5", model_engine="vLLM-Omni",
       model_format="gptq", model_size_in_billions=35, quantization="Int4",
       n_gpu=2, enable_virtual_env=True, max_sessions=2,
       stage_overrides={
           "0": {
               "max_model_len": 8192, "max_num_batched_tokens": 4096,
               "kv_cache_memory_bytes": 536870912,
           },
       },
   )

Declare up to 16 functions with ``session_tools``. Validate each call and return ``tool.result`` with its ``call_id``. Keep streaming audio so the model can read the result on a later unit.

.. code-block:: python

   clock = {
       "name": "get_time",
       "description": "Get the current UTC time.",
       "parameters": {"type": "object", "properties": {}},
   }
   with client.get_model(uid).connect(session_tools=[clock]) as ws:
       print(json.loads(ws.recv())["capabilities"]["tool_names"])

MiniCPM-o 4.5 / AmphionLive
^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **vLLM-Omni** + **MiniCPM-o-4.5** — audio, text, images, video, ``response.interrupt``.
* **SGLang-Omni** + **MiniCPM-o-4.5** — audio, images, video, ``response.interrupt``.
* **SGLang-Omni** + **AmphionLive-1.0** — audio, text, voice interruption. Set ``mode="delegation"`` and ``language="zh"`` at launch for Chinese tool calls.

Both engines accept instructions only at session start. Read ``session.started.capabilities`` before sending controls. Consume output concurrently. Text, audio, tool calls and ``unit_done`` receipts can arrive separately. Stop playback on ``response.interrupted``, ``yielded=true`` or ``playback="stop"``.

With ``input_clock="audio"`` and ``text_trigger="audio_or_input_end"``, queued text takes effect on the next audio unit or at ``input.end``. If text is the first input, send ``initial_text_silence_ms`` of silent PCM before it (2000 ms for AmphionLive).

For MiniCPM-o on vLLM-Omni, set ``replica=1, n_gpu=2`` to run the Thinker on GPU 0 and share GPU 1 between the Talker and Code2Wav. With ``n_gpu=3`` each stage has its own GPU. The preset admits up to 16 sessions. Measure how many maintain real-time audio on your hardware.

On vLLM-Omni, use ``stage_overrides`` to limit context, batch size and KV memory on the Thinker (``"0"``) or Talker (``"1"``). Smaller batches can reduce peak memory during warmup. These limits apply to every session on the replica.

.. warning::

   This example shares a 1.25 GiB KV pool across all calls and disables CUDA graphs on the Thinker. On two RTX 3090 Ti GPUs, 16 simultaneous audio calls passed a 15-second probe but timed out in a 60-second probe. Test the target call duration before choosing a session limit.

.. code-block:: python

   from xinference.client import Client

   client = Client("http://127.0.0.1:9997")
   stage_overrides = {
       "0": {
           "max_model_len": 8192, "max_num_batched_tokens": 1024,
           "max_num_seqs": 16, "kv_cache_memory_bytes": 1342177280,
           "enforce_eager": True,
       },
   }
   uid = client.launch_model(
       model_name="MiniCPM-o-4.5", model_engine="vLLM-Omni",
       model_format="pytorch", model_size_in_billions=9, quantization="none",
       enable_virtual_env=True, replica=1, n_gpu=2, max_sessions=16,
       stage_overrides=stage_overrides,
   )

OpenBMB MiniCPM-o 4.5 and GPTQ lack native tool tokens. With a compatible fine-tune such as Realtime-Venus-Omni, check ``session.started.capabilities.tool_names``. SGLang-Omni can emit ``delegate`` with a ``task`` string. Validate the task in your application and return ``tool.result`` with the original ``call_id`` while streaming audio. The vLLM-Omni preset has no tools. Neither engine accepts custom function declarations for this model.

.. code-block:: json

   {"tool_calls": [{"name": "delegate", "arguments": {"task": "Check the UTC time"}, "call_id": "c1"}]}

.. code-block:: json

   {"event": "tool.result", "call_id": "c1", "result": "12:00 UTC"}

For MiniCPM-o on SGLang-Omni, pass ``n_gpu=2`` and ``stage_gpus={"perception": 1, "talker": 1}`` to place perception and the talker on the second GPU visible to the replica. Other stages stay on the first GPU. Optional ``speech={"dtype": "float16"}`` and ``mps="off"`` settings control speech precision and CUDA MPS.

For MiniCPM-o on SGLang-Omni, set ``sampling={"force_listen_count": 1}`` at launch to require only one second of listening at the start of a call. The engine defaults to three seconds. The model still decides when to reply.

Set ``cuda_ipc_pool_size_mb`` to limit the CUDA IPC buffer pool size in MiB per sending stage.

For SGLang-Omni, ``stage_kv_cache_bytes={"thinker": 3221225472}`` sets a shared 3 GiB Thinker KV pool instead of reserving a full context per session. You can also set a byte limit for ``talker``. A smaller pool limits the total active context. Test long calls before increasing concurrency.

For a single GPU, SGLang-Omni also supports the official MiniCPM-o 4.5 GPTQ checkpoint. Only the language model uses 4-bit weights. The speech and vision modules keep their original weights.

.. code-block:: python

   uid = client.launch_model(
       model_name="MiniCPM-o-4.5", model_engine="SGLang-Omni",
       model_format="gptq", model_size_in_billions=9, quantization="Int4",
       enable_virtual_env=True, n_gpu=1, mps="off",
       speech={"dtype": "float16", "enable_chunk_cuda_graph": False},
       cuda_ipc_pool_size_mb=128,
   )

For AmphionLive, export the matching 1.7B, 4B or 9B bundle on the worker. Include ``serena_en_ref_16k.wav`` in the voices directory. The Thinker weights alone are insufficient.

.. code-block:: bash

   git clone https://github.com/sgl-project/sglang-omni.git
   git -C sglang-omni checkout a75eaf948027a14a34fbf9a7766bf1a8d9d06a48
   git clone https://github.com/AmphionTeam/AmphionLive.git
   python -m pip install ./sglang-omni
   python sglang-omni/scripts/export_amphionlive.py \
       --thinker AmphionLive/AmphionLive-1.0-9B \
       --voices-dir "$PWD/AmphionLive/model_serving/voices" \
       --output /srv/amphionlive-9b --copy-assets
   python sglang-omni/scripts/export_amphionlive.py --verify --output /srv/amphionlive-9b

.. code-block:: python

   uid = client.launch_model(
       model_name="AmphionLive-1.0", model_engine="SGLang-Omni",
       model_format="pytorch", model_size_in_billions=9, quantization="none",
       model_path="/srv/amphionlive-9b", enable_virtual_env=True,
       mode="delegation", language="zh",
   )

Increase ``max_sessions`` only after measuring latency under load. Keep ``--concurrency`` within the configured capacity. The probe expects a spoken question in a 16 kHz mono PCM16 WAV file and checks for audio before input ends.

.. code-block:: bash

   python benchmark/full_duplex_probe.py --model "<model_uid>" --observe \
       --wav microphone.wav --seconds 30 --concurrency 8 --report run.json

Use two idle GPUs on one worker for ``--compare-gpus``. The probe launches and removes a temporary 9B replica for each engine in sequence, using the same unquantized weights and recording. After warmup it reports P50 and P95 times to first audio and unit receipt, plus the percentage of receipts taking longer than one audio unit. To test ``delegate``, record a request for the current UTC time.

.. code-block:: bash

   python benchmark/full_duplex_probe.py --compare-gpus 0 1 --observe \
       --wav microphone.wav --seconds 30 --levels 1 4 8 16 \
       --sglang-thinker-kv-mib 3072 --report engines.json \
       --vllm-stage-overrides '{"0":{"max_model_len":8192,"max_num_batched_tokens":1024,"max_num_seqs":16,"kv_cache_memory_bytes":1342177280,"enforce_eager":true}}'

   python benchmark/full_duplex_probe.py --model "<delegate_capable_uid>" \
       --delegate-clock --wav utc-question.wav --seconds 20

MLX and Transformers
~~~~~~~~~~~~~~~~~~~~

On Apple Silicon, install the upstream MLX engine in the worker environment. AmphionLive processes 80 ms units and returns 48 kHz audio. Use ``talker_backend="none"`` for text output only. On CUDA, MiniCPM-o processes one second of audio with the latest still image and video frame and returns 24 kHz audio.

.. code-block:: bash

   git clone https://github.com/AmphionTeam/AmphionLive.git
   git -C AmphionLive checkout 81cb554eac734f47f0b5236f49af46a12a375551
   export PYTHONPATH="$PWD/AmphionLive/mac:${PYTHONPATH}"
   python -m pip install mlx mlx-lm transformers scipy soundfile librosa silero-vad==6.2.1 onnxruntime
   xinference-local

.. code-block:: python

   import os
   import sys
   from xinference.client import Client

   client = Client("http://127.0.0.1:9997", api_key=os.getenv("XINFERENCE_API_KEY"))
   if sys.platform == "darwin":
       uid = client.launch_model(
           model_name="AmphionLive-1.0", model_engine="MLX", model_format="mlx",
           model_size_in_billions="1_7", quantization="4bit", enable_virtual_env=False,
       )
   else:
       uid = client.launch_model(
           model_name="MiniCPM-o-4.5", model_engine="Transformers", model_format="pytorch",
           model_size_in_billions=9, quantization="none", enable_virtual_env=True,
       )
   print(uid)

The Python client sends the following start event on ``connect(instructions="Keep answers brief.")``. Wait for ``session.started`` and read ``capabilities``. Keep sending binary mono PCM16 at 16 kHz, including silence, while reading output concurrently. The probe uses silence unless you supply ``--wav``.

.. code-block:: json

   {
     "event": "session.start",
     "protocol_version": 1,
     "task": "full_duplex",
     "input": {"audio": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}},
     "parameters": {"instructions": "Keep answers brief."}
   }

.. code-block:: bash

   python benchmark/full_duplex_probe.py --model "<model_uid>" --seconds 20
   python benchmark/full_duplex_probe.py --model "<minicpm_uid>" --seconds 30 \
       --image still.jpg --frames ./frames --wav microphone.wav

Queue text and instruction updates before the next audio unit. The model chooses when to respond. For an immediate stop, send ``response.interrupt`` before the correction. Clear playback on ``response.interrupted`` or ``yielded=true``. The server discards queued input, pending calls and stale output, retains model history and applies the native interruption on the next unit.

.. code-block:: python

   import json

   with client.get_model(uid).connect() as ws:
       started = json.loads(ws.recv())
       assert started["event"] == "session.started"
       caps = started["capabilities"]
       silence = bytes(32 * caps["unit_ms"])
       for _ in range(caps.get("initial_text_silence_ms", 0) // caps["unit_ms"]):
           ws.send(silence)
           assert json.loads(ws.recv())["event"] == "output"
       ws.send(json.dumps({"event": "input.text", "text": "Count to twenty."}))
       interrupted = False
       for _ in range(20000 // caps["unit_ms"]):
           ws.send(silence)
           data = json.loads(ws.recv())["data"]
           print(data["text"], end="", flush=True)
           if data["text"] and not interrupted:
               ws.send(json.dumps({"event": "response.interrupt"}))
               assert json.loads(ws.recv())["data"]["type"] == "response.interrupted"
               ws.send(json.dumps({"event": "session.update", "instructions": "Reply in French."}))
               ws.send(json.dumps({"event": "input.text", "text": "Name a planet."}))
               interrupted = True
       ws.send(json.dumps({"event": "input.end"}))
       for message in ws:
           print(json.loads(message))

MiniCPM-o accepts ``input.image`` and ``input.video`` with a base64 JPEG or PNG in ``data`` (one frame per message, 64 KiB including JSON, up to 2,073,600 pixels). Each ``output.data`` of type ``inference.step`` carries a text delta in ``text`` and optional base64 PCM16 in ``audio``. Use ``output_audio_rate`` for playback. Send ``input.end`` after the last reply to flush a partial unit, or ``session.cancel`` to abort.

For AmphionLive, set ``mode`` to ``delegation`` for native tools or ``qa`` for conversation. Set ``language`` to ``en`` or ``zh`` at session start. Optional ``barge_in_ms`` forces a yield after sustained overlapping speech (0 disables this override). Validate each ``tool_calls`` entry against your allowlist. Run tools asynchronously on the client and return each ``call_id`` once. Audio continues during execution.

.. code-block:: json

   {"event": "tool.result", "call_id": "<call_id>", "result": "The task is complete."}

.. code-block:: python

   clock = {
       "name": "get_time",
       "description": "Get the current UTC time.",
       "parameters": {"type": "object", "properties": {}},
   }
   with client.get_model(uid).connect(mode="delegation", session_tools=[clock]) as ws:
       print(json.loads(ws.recv())["capabilities"]["tools"])

.. code-block:: bash

   python benchmark/full_duplex_probe.py --model "<amphionlive_uid>" --clock
