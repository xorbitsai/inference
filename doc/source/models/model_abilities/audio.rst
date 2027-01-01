.. _audio:

=====
Audio
=====

Learn how to turn audio into text, synthesize speech, generate music, or extract
speaker embeddings with Xinference.


Introduction
==================


The Audio API provides four methods for interacting with audio:


* The transcriptions endpoint transcribes audio into the input language.
* The translations endpoint translates audio into English.
* The speech endpoint generates audio from the input text.
* The embeddings endpoint extracts a speaker embedding from an audio file.


.. list-table:: 
   :widths: 25  50
   :header-rows: 1

   * - API ENDPOINT
     - OpenAI-compatible ENDPOINT

   * - Transcription API
     - /v1/audio/transcriptions

   * - Translation API
     - /v1/audio/translations

   * - Speech API
     - /v1/audio/speech

   * - Speaker Embedding API
     - /v1/audio/embeddings


Invalid and silent audio
------------------------

* FunASR transcription models return HTTP 200 with an empty transcription when
  no speech is detected. An empty audio upload is invalid and returns HTTP 400.
* MegaTTS3 voice cloning requires decodable reference audio with samples and
  detectable sound. Empty, undecodable, or effectively silent ``prompt_speech``
  input, and empty ``prompt_latent`` input, return HTTP 400 before inference.
* The transcription and translation APIs also accept the ``text``, ``srt`` and
  ``vtt`` response formats, and return plain text or subtitles for them.
  Subtitles need segment timestamps. If the model doesn't return any, the
  request fails with HTTP 400.
* Whisper on Transformers and MLX accepts ``json`` and ``verbose_json``.
  For ``verbose_json``, omit ``timestamp_granularities[]`` for segment timestamps
  or send it once with ``segment`` or ``word``. Unsupported formats and invalid
  ``verbose_json`` timestamp options return HTTP 400 before inference.


Supported models
-------------------

The audio API is supported with the following models in Xinference:

Audio to text
~~~~~~~~~~~~~

* :ref:`whisper-tiny <models_builtin_whisper-tiny>`
* :ref:`whisper-tiny.en <models_builtin_whisper-tiny.en>`
* :ref:`whisper-base <models_builtin_whisper-base>`
* :ref:`whisper-base.en <models_builtin_whisper-base.en>`
* :ref:`whisper-medium <models_builtin_whisper-medium>`
* :ref:`whisper-medium.en <models_builtin_whisper-medium.en>`
* :ref:`whisper-large-v3 <models_builtin_whisper-large-v3>`
* :ref:`whisper-large-v3-turbo <models_builtin_whisper-large-v3-turbo>`
* :ref:`Belle-whisper-large-v3-zh <models_builtin_belle-whisper-large-v3-zh>`
* :ref:`SenseVoiceSmall <models_builtin_sensevoicesmall>`
* :ref:`Paraformer-zh <models_builtin_paraformer-zh>`
* :ref:`MOSS-Transcribe-Diarize <models_builtin_moss-transcribe-diarize>`
* :ref:`FireRedASR2-AED <models_builtin_fireredasr2-aed>`
* :ref:`FireRedASR2-LLM <models_builtin_fireredasr2-llm>`

FireRedASR2-AED and FireRedASR2-LLM run independently and transcribe Chinese,
English, and code-switched speech through ``/v1/audio/transcriptions``.
Both models support the ``json`` response format.
Both models use the FFmpeg executable bundled in the ``imageio-ffmpeg`` wheel.
Xinference installs it in the model virtual environment. If you disable the
virtual environment, install the platform wheel in the model's Python
environment. LLM requires Python 3.11 or later.
Xinference converts uploads to 16 kHz mono PCM. Submit audio of at least 25 ms,
up to 60 seconds per request for AED or 40 seconds for LLM. Split longer
recordings before upload.
Both models are available on Hugging Face and ModelScope. To use ModelScope,
set ``XINFERENCE_MODEL_SRC=modelscope`` when starting Xinference.

For live speaker-attributed transcription, use
:ref:`VibeVoice-ASR-Streaming-1.5B <models_builtin_vibevoice-asr-streaming-1.5b>`
or :ref:`VibeVoice-ASR-Streaming-7B <models_builtin_vibevoice-asr-streaming-7b>`
with the :ref:`realtime WebSocket API <realtime_sessions>`.

Audio engines
~~~~~~~~~~~~~

Audio models with multiple implementations use one model name and select the
runtime with ``--model-engine``:

* The Whisper models listed above use ``transformers`` by default and also
  support ``MLX`` on Mac computers with Apple silicon.
* ``F5-TTS`` and ``Kokoro-82M`` use ``PyTorch`` by default and also support
  ``MLX`` on Mac computers with Apple silicon.
* ``SenseVoiceSmall`` and ``Fun-ASR-Nano-2512`` use ``PyTorch`` by default and
  also support ``MLX`` on Mac computers with Apple silicon.
* ``Qwen3-ASR-0.6B`` and ``Qwen3-ASR-1.7B`` use ``transformers`` by default. On
  Linux with NVIDIA GPUs, they can use ``vLLM`` for faster transcriptions; on
  Mac computers with Apple silicon, they can use ``MLX``.
* The Qwen3-TTS models, ``MeloTTS-English``, ``MeloTTS-English-v3``, and
  ``VoxCPM2`` use ``PyTorch`` by default and also support ``MLX`` on Mac
  computers with Apple silicon.
* ``Audio8-TTS-Realistic-0.6b`` uses ``transformers`` on CPU or CUDA by default.
  Linux with NVIDIA GPUs also supports ``SGLang-Omni``.
* :ref:`ZONOS3-Mini <models_builtin_zonos3-mini>`

  * `MLX (zonos3-mlx-server) <https://github.com/Zyphra/ZONOS3-Mini/tree/main/servers/mlx>`_
  * `GGML (zonos3-server) <https://github.com/Zyphra/ZONOS3-Mini/tree/main/servers/ggml>`_

For example:

.. code-block:: bash

    xinference launch --model-name whisper-large-v3 --model-type audio --model-engine MLX
    xinference launch --model-name F5-TTS --model-type audio --model-engine MLX
    xinference launch --model-name Qwen3-ASR-1.7B --model-type audio --model-engine vLLM
    xinference launch --model-name Qwen3-TTS-12Hz-0.6B-Base --model-type audio --model-engine MLX

The former ``*-mlx`` model names remain accepted as launch compatibility
aliases. Registration, cache, version, and virtual-environment lookups use the
canonical model name. New integrations should use that name with
``--model-engine MLX``. The Web UI presents the available engines in the launch
dialog.


Text to audio (TTS)
~~~~~~~~~~~~~~~~~~~~~

**Models supporting zero-shot** (direct synthesis without reference audio):

* :ref:`ChatTTS <models_builtin_chattts>`
* :ref:`CosyVoice-300M-SFT <models_builtin_cosyvoice-300m-sft>`
* :ref:`CosyVoice-300M-Instruct <models_builtin_cosyvoice-300m-instruct>`
* MeloTTS series
* :ref:`Kokoro-82M <models_builtin_kokoro-82m>`
* :ref:`MegaTTS3 <models_builtin_megatts3>`
* :ref:`Audio8-TTS-Realistic-0.6b <models_builtin_audio8-tts-realistic-0.6b>`
* :ref:`ZONOS3-Mini <models_builtin_zonos3-mini>`

**Models supporting voice design** (natural-language voice description):

* :ref:`Breeze-TTS-2 <models_builtin_breeze-tts-2>`
* :ref:`FireRedTTS3-Instruct <models_builtin_fireredtts3-instruct>`
* :ref:`Qwen3-TTS-12Hz-1.7B-VoiceDesign <models_builtin_qwen3-tts-12hz-1.7b-voicedesign>`

Music generation
~~~~~~~~~~~~~~~~

* :ref:`ACE-Music-V1-Flash <models_builtin_ace-music-v1-flash>` (Linux with NVIDIA CUDA)
* :ref:`ACE-Step1.5 <models_builtin_ace-step1.5>`
* :ref:`GroovaMusic <models_builtin_groovamusic>` (non-commercial academic research only)
* :ref:`MiniMax-Music3 <models_builtin_minimax-music3>` (NVIDIA CUDA only)
* :ref:`YuE2-3B <models_builtin_yue2-3b>` (NVIDIA CUDA with BF16 support only)

Speaker embeddings
~~~~~~~~~~~~~~~~~~

* :ref:`speech_campplus_sv_zh-cn_16k-common <models_builtin_speech_campplus_sv_zh-cn_16k-common>`
* :ref:`speech_campplus_sv_zh_en_16k-common_advanced <models_builtin_speech_campplus_sv_zh_en_16k-common_advanced>`

**Models supporting voice cloning** (requires reference audio):

* :ref:`Audio8-TTS-Realistic-0.6b <models_builtin_audio8-tts-realistic-0.6b>`
* :ref:`ZONOS3-Mini <models_builtin_zonos3-mini>`
* :ref:`Breeze-TTS-2 <models_builtin_breeze-tts-2>`
* :ref:`CosyVoice-300M <models_builtin_cosyvoice-300m>`
* :ref:`CosyVoice 2.0 <models_builtin_cosyvoice2-0.5b>`
* :ref:`FishSpeech-1.5 <models_builtin_fishspeech-1.5>`
* :ref:`F5-TTS <models_builtin_f5-tts>`
* :ref:`FireRedTTS3-Base <models_builtin_fireredtts3-base>` and
  :ref:`FireRedTTS3-Instruct <models_builtin_fireredtts3-instruct>`
* :ref:`IndexTTS2 <models_builtin_indextts2>`
* :ref:`IndexTTS-2.5 <models_builtin_indextts-2.5>`

**Models supporting emotion control**:

* :ref:`IndexTTS2 <models_builtin_indextts2>`
* :ref:`IndexTTS-2.5 <models_builtin_indextts-2.5>`

Quickstart
===================

Speaker Embeddings
--------------------

The Speaker Embedding API accepts one audio file and returns one speaker
embedding. The built-in CAMPPlus models return a 192-dimensional vector. The
endpoint is intentionally stateless: applications can store the returned vectors
and use cosine similarity for speaker verification or 1:N speaker identification.
The request uses ``multipart/form-data``: ``model`` is the UID of a running
speaker-embedding model and ``file`` is the audio sample. Unlike the general
``/v1/embeddings`` endpoint, this endpoint returns one embedding object rather
than a list of text embeddings.

.. tabs::

  .. tab:: Web UI

    Open **Running Models**, select a running CAMPPlus model, and upload a clear
    speech sample in the **Speaker Embedding** panel. Select **Extract embedding**
    to inspect the vector and copy it from the results panel.

  .. code-tab:: bash cURL

    curl -X POST \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/embeddings' \
      -H 'accept: application/json' \
      -F 'model=<MODEL_UID>' \
      -F 'file=@speaker.wav'

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")
    model = client.get_model("<MODEL_UID>")

    with open("speaker.wav", "rb") as audio_file:
        result = model.create_embedding(audio_file.read())

    embedding = result["embedding"]

  .. code-tab:: json output

    {
      "object": "embedding",
      "model": "<MODEL_UID>",
      "dimensions": 192,
      "embedding": [0.0123, -0.0456, 0.0789]
    }

ModelScope decodes the input, converts multi-channel audio to one channel, and
resamples it to the model's 16 kHz sample rate. The returned vector preserves
the model output. Use cosine similarity when comparing two vectors; choose a
verification or identification threshold using representative audio from your
own application.

Transcription
--------------------

The Transcription API mimics OpenAI's `create transcriptions API <https://platform.openai.com/docs/api-reference/audio/createTranscription>`_.
We can try Transcription API out either via cURL, OpenAI Client, or Xinference's python client:

.. tabs::

  .. code-tab:: bash cURL

    curl -X 'POST' \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/transcriptions' \
      -H 'accept: application/json' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "file": "<audio bytes>",
      }'


  .. code-tab:: python OpenAI Python Client

    import openai

    client = openai.Client(
        api_key="cannot be empty", 
        base_url="http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1"
    )
    with open("speech.mp3", "rb") as audio_file:
        client.audio.transcriptions.create(
            model=<MODEL_UID>,
            file=audio_file,
        )

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")
    with open("speech.mp3", "rb") as audio_file:
        model.transcriptions(audio=audio_file.read())


  .. code-tab:: json output

    {
      "text": "Imagine the wildest idea that you've ever had, and you're curious about how it might scale to something that's a 100, a 1,000 times bigger. This is a place where you can get to do that."
    }

Speaker diarization with MOSS-Transcribe-Diarize
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MOSS-Transcribe-Diarize defaults to ``transformers``. Linux workers with NVIDIA
GPUs can also launch it with ``--model-engine vLLM`` or
``--model-engine SGLang-Omni``. Use an isolated model virtual environment for
the engine dependencies. SGLang-Omni 0.2.0 targets CUDA 13 and Python 3.11–3.12.
The bundled vLLM 0.34.0 configuration uses CUDA 13 wheels and requires Python
3.11 or later. Transformers and vLLM use FFmpeg to decode uploaded audio.
On Linux ARM64, installing SGLang-Omni from PyPI requires OpenFst 1.8.3
development files to build its pinned Pynini dependency.

All three engines use the same transcription response. The default
``response_format=json`` returns the transcript in ``text``. Use
``response_format=diarized_json`` for speaker-labeled ``segments``. Each
segment includes ``id``, ``type``, ``start`` and ``end`` in seconds,
``text``, and an anonymous ``speaker`` label such as ``S01``.

.. code-block:: bash

   curl http://localhost:9997/v1/audio/transcriptions \
     -F model=MOSS-Transcribe-Diarize \
     -F file=@meeting.mp3 \
     -F response_format=diarized_json

Translation
--------------------

The Translation API mimics OpenAI's `create translations API <https://platform.openai.com/docs/api-reference/audio/createTranslation>`_.
We can try Translation API out either via cURL, OpenAI Client, or Xinference's python client:

.. tabs::

  .. code-tab:: bash cURL

    curl -X 'POST' \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/translations' \
      -H 'accept: application/json' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "file": "<audio bytes>",
      }'


  .. code-tab:: python OpenAI Python Client

    import openai

    client = openai.Client(
        api_key="cannot be empty",
        base_url="http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1"
    )
    with open("speech.mp3", "rb") as audio_file:
        client.audio.translations.create(
            model=<MODEL_UID>,
            file=audio_file,
        )

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")
    with open("speech.mp3", "rb") as audio_file:
        model.translations(audio=audio_file.read())


  .. code-tab:: json output

    {
      "text": "Hello, my name is Wolfgang and I come from Germany. Where are you heading today?"
    }

A model that cannot translate, such as an English-only Whisper model (``*.en``)
or a speech recognition model without a translation task, rejects the request
with HTTP 400 and a ``detail`` message. Use the Transcription API with these
models.


Speech
--------------------

.. _audio_speech:

The Speech API mimics OpenAI's `create speech API <https://platform.openai.com/docs/api-reference/audio/createSpeech>`_.
We can try Speech API out either via cURL, OpenAI Client, or Xinference's python client:

Speech API use non-stream by default as

1. The stream output of ChatTTS is not as good as the non-stream output, please refer to: https://github.com/2noise/ChatTTS/pull/564
2. The stream requires ffmpeg<7: https://pytorch.org/audio/stable/installation.html#optional-dependencies

.. tabs::

  .. code-tab:: bash cURL

    curl -X 'POST' \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/speech' \
      -H 'accept: application/json' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": "<The text to generate audio for>",
        "voice": "echo",
        "stream": True,
      }'


  .. code-tab:: python OpenAI Python Client

    import openai

    client = openai.Client(
        api_key="cannot be empty",
        base_url="http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1"
    )
    client.audio.speech.create(
        model=<MODEL_UID>,
        input=<The text to generate audio for>,
        voice="echo",
    )

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")
    model.speech(
        input=<The text to generate audio for>,
        voice="echo",
        stream: True,
    )


  .. code-tab:: output

    The output will be an audio binary.


Audio8-TTS Usage
~~~~~~~~~~~~~~~~

``Audio8-TTS-Realistic-0.6b`` synthesizes 44.1 kHz speech in 23 languages,
with or without a reference voice. For cloning, provide reference audio bytes
in ``prompt_speech`` and the exact transcript in ``prompt_text`` together.
The model infers language from the text. Leave ``voice`` empty and keep
``speed=1.0`` and ``stream=False``.

Launch with a model virtual environment to isolate the required Transformers
4.x stack. The default ``transformers`` engine requires
``transformers>=4.57.0,<5``; CPU inference uses FP32 and CUDA defaults to BF16.
The ``SGLang-Omni`` engine requires Linux, an NVIDIA CUDA GPU, and the pinned
upstream Omni revision, SGLang 0.5.8, PyTorch 2.9.1 with CUDA 12.8, and
Transformers 4.57.1 declared in the model specification. Its bundled Audio8
adapter uses TP=1.
The engine configuration selects CUDA wheels from the official PyTorch index so that
ARM64 installations do not fall back to CPU-only PyTorch.
On NVIDIA GB10 (SM 12.1), the pinned prebuilt SGLang kernel stack can fail
during synthesis with ``RMSNorm failed with error code no kernel image is
available for execution on the device``. Use the ``transformers`` engine on
this hardware; reaching ``READY`` alone does not establish inference support.
See the `upstream deployment guide
<https://github.com/Edge0-AI/Audio8_TTS/blob/master/guides/deployment.md>`_
for CUDA system requirements and ``AUDIO8_TTS_*`` runtime settings.

.. code-block:: bash

    xinference launch --model-name Audio8-TTS-Realistic-0.6b --model-type audio --model-engine transformers --enable-virtual-env
    # Linux with NVIDIA CUDA:
    xinference launch --model-name Audio8-TTS-Realistic-0.6b --model-type audio --model-engine SGLang-Omni --enable-virtual-env

Both engines accept ``max_new_tokens`` (default 1024), ``temperature`` (0.8),
``top_p`` (0.95), ``top_k`` (50), and ``do_sample`` (true). Use
``do_sample=False`` for greedy decoding. Only the ``transformers`` engine
accepts ``seed``. Xinference currently returns complete audio for both engines;
Omni SSE streaming is not exposed. Realistic has no official ONNX export.

``top_k`` must be a positive integer for either engine. MP3, WAV, FLAC,
OGG/Vorbis and 16-bit little-endian PCM output use SoundFile, including on Linux ARM64,
without requiring TorchCodec. Other formats use the TorchAudio encoder and
require a compatible TorchCodec installation with TorchAudio 2.9 or newer.

Custom Audio8 models and explicit ``model_path`` values require
``XINFERENCE_TRUST_REMOTE_CODE=1`` on the worker before startup for either
engine, because these loaders execute Python code from the model snapshot.
Enable this only for model sources you trust. The registered built-in model
uses the normal built-in trust policy when downloaded through Xinference.

.. code-block:: python

    from pathlib import Path
    from xinference.client import Client

    model = Client("http://localhost:9997").get_model("<MODEL_UID>")
    audio = model.speech(
        input="Welcome to Audio8 TTS.",
        voice="",
        response_format="wav",
        max_new_tokens=1024,
    )
    Path("audio8.wav").write_bytes(audio)

    cloned_audio = model.speech(
        input="This sentence uses the reference voice.",
        voice="",
        response_format="wav",
        prompt_speech=Path("reference.wav").read_bytes(),
        prompt_text="The exact transcript of the reference recording.",
    )
    Path("audio8-clone.wav").write_bytes(cloned_audio)


.. _breeze_tts_2_speech:

Breeze-TTS-2 Usage
~~~~~~~~~~~~~~~~~~

``Breeze-TTS-2`` supports English and Chinese voice design, voice cloning,
voice direction, and native streaming. It requires Linux and an NVIDIA CUDA
GPU. The model weights and self-hosted outputs are licensed for research and
non-commercial use only; review the upstream
`BreezeBlue model license <https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE>`_
before launching the model.

For voice design, omit ``prompt_speech`` and pass a natural-language voice
description in ``instruct``. For voice cloning, pass reference audio bytes in
``prompt_speech`` and their exact transcript in ``prompt_text``. Voice direction
combines all three fields: ``prompt_speech``, ``prompt_text``, and ``instruct``.
``cfg_scale`` defaults to 1; the upstream project recommends 4 when stronger
instruction following is needed. ``seed`` defaults to 42. The model does not
support the OpenAI ``speed`` or preset ``voice`` controls.

``instruct``, ``prompt_text``, ``cfg_scale``, and ``seed`` use the existing
Speech API ``kwargs`` channel; raw REST requests encode ``kwargs`` as a JSON
string. ``prompt_speech`` is sent as a multipart file. The Xinference sync and
async clients handle both forms through their ``speech`` method.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")
    model = client.get_model("<MODEL_UID>")

    # Voice design
    designed_voice = model.speech(
        input="Welcome aboard. Your journey begins now.",
        voice="",
        response_format="wav",
        instruct="A warm, thoughtful young woman with a calm delivery.",
        cfg_scale=4,
        seed=42,
    )

    # Voice cloning or voice direction
    with open("reference.wav", "rb") as reference_file:
        reference_audio = reference_file.read()
    directed_voice = model.speech(
        input="We need to discuss what happened last night.",
        voice="",
        response_format="wav",
        prompt_speech=reference_audio,
        prompt_text="This is the exact transcript of the reference audio.",
        instruct="Speak slowly with a restrained, serious tone.",
        cfg_scale=4,
        seed=42,
    )

Set ``stream=True`` to receive encoded audio chunks from the model's native
streaming runtime. CUDA Graph acceleration can be enabled at launch with
``--fast_all true`` or with the individual ``fast_text_encoder``,
``fast_backbone_prefill``, ``fast_backbone_decode``, ``fast_depth_decoder``,
and ``fast_codec`` model options. These modes increase startup work and GPU
memory use.


.. _ace_music_v1_flash_speech:

ACE-Music-V1-Flash Usage
~~~~~~~~~~~~~~~~~~~~~~~~

Run ``ACE-Music-V1-Flash`` on Linux with Python 3.12 or later and an NVIDIA
CUDA GPU. The PyTorch engine uses Transformers with BF16 weights for the
language model. The vLLM engine runs the same Looped Transformer with
optional DSpark speculative decoding. Both use PyTorch for the DiT and audio
decoder. Choose one launch command.

.. tabs::

  .. code-tab:: bash PyTorch

    xinference launch --model-name ACE-Music-V1-Flash --model-type audio \
      --model-engine PyTorch --model-uid ace-music --enable-virtual-env \
      --quantization bf16 --download_hub modelscope

  .. code-tab:: bash vLLM

    xinference launch --model-name ACE-Music-V1-Flash --model-type audio \
      --model-engine vLLM --model-uid ace-music --enable-virtual-env \
      --quantization bf16 --download_hub modelscope --use_drafter true

The examples use `ModelScope <https://modelscope.cn/models/acemusic/ACE-Music-V1-Flash>`__
at ``master``. Use ``--download_hub huggingface`` for
`Hugging Face <https://huggingface.co/ACE-Music/ACE-Music-V1-Flash>`__ at ``main``.
Xinference downloads the selected language model and shares the DiT and
decoder across precisions. With vLLM, ``fp8``, ``int8``, ``int4`` and ``mxfp8``
depend on GPU and kernel support. Omit ``--use_drafter true`` to skip DSpark.
Use ``--low_vram true`` to reduce GPU memory use. With ``--staged true``, audio
rendering waits for the language model to finish, delaying the first audio.

Put lyrics in ``input`` and the required music description in ``instruct``.
These map to ``lyrics`` and ``caption`` and can total up to 4096 characters.
For an instrumental, send an empty string or ``[Instrumental]`` in ``input``.
Omit ``duration`` to let the model choose the length. Use ``max_duration``
to cap it in seconds, up to 600. REST requests encode model options as a
JSON string in ``kwargs``. Both Python clients accept keyword arguments.

.. tabs::

  .. code-tab:: bash cURL

    curl --fail-with-body http://127.0.0.1:9997/v1/audio/speech \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "ace-music",
        "input": "[Verse]\nThe last train leaves at dawn\n[Chorus]\nWe sing the whole way home",
        "response_format": "wav",
        "kwargs": "{\"instruct\": \"Acoustic pop, warm alto voice and brushed drums\", \"seed\": 7, \"duration\": 30}"
      }' --output song.wav

  .. code-tab:: python Xinference Python Client

    from contextlib import closing
    from xinference.client import Client

    model = Client("http://127.0.0.1:9997").get_model("ace-music")
    stream = model.speech(
        input="", instruct="Piano trio, mellow jazz waltz",
        bpm=96, timesignature=3, duration=60, seed=7,
        sampling={"music": {"temperature": 0.9, "top_k": 80}},
        response_format="pcm", stream=True,
    )
    with closing(stream), open("trio.pcm", "wb") as output:
        for chunk in stream:
            output.write(chunk)

The model generates an ABC score by default. Pass ``abc=False`` to skip it
or pass ABC notation in ``score``, including a ``K:`` header and at least
one complete bar. Use ``bpm``, ``keyscale`` and
``timesignature`` to guide the arrangement. Top-level ``temperature``, ``top_k``
and ``top_p`` in ``kwargs`` control music tokens. To tune each stage separately,
use ``plan``, ``abc`` and ``music`` under ``sampling``. The Flash DiT accepts
``steps`` and ``sampler`` and requires ``cfg_scale=1.0``. See the
`ACE-Music generation options <https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/API.md#make-a-song>`__
for details.

Choose ``wav``, ``flac``, ``mp3`` or ``pcm`` for 48 kHz stereo output. With
``stream=True``, consume the chunks in order as a single audio stream.
PCM contains interleaved signed 16-bit little-endian samples. Play the Python
example with ``ffplay -f s16le -ar 48000 -ch_layout stereo trio.pcm``. In the
Web UI, select PCM and enable streaming for live playback.


.. _ace_step1_5_speech:

ACE-Step1.5 Usage
~~~~~~~~~~~~~~~~~

The built-in registration uses the PyTorch engine and requires Python 3.11 or
3.12. It downloads the complete ACE-Step 1.5 checkpoint bundle from
`Hugging Face <https://huggingface.co/ACE-Step/Ace-Step1.5>`_ or
`ModelScope <https://modelscope.cn/models/ACE-Step/Ace-Step1.5>`_. The bundle
contains the default ``acestep-v15-turbo`` DiT, ``vae``,
``Qwen3-Embedding-0.6B``, and ``acestep-5Hz-lm-1.7B``. Xinference uses the
official `ACE-Step 1.5 Python API <https://github.com/ace-step/ACE-Step-1.5>`_
in a per-model virtual environment. ACE-Step is available under the
`MIT license <https://github.com/ace-step/ACE-Step-1.5/blob/main/LICENSE>`_.

This integration supports the bundled DiT, LM, and VAE checkpoints. Standalone
checkpoint combinations cannot currently be selected through ``config_path``
or ``lm_model_path``. ACE-Step supports CUDA, ROCm, Apple Silicon, Intel XPU,
and CPU; accelerator availability and performance depend on the system
PyTorch build.

``ACE-Step1.5`` reuses the Speech endpoint for text-to-music generation. Put
lyrics in ``input`` and the required music description in ``instruct`` inside
the existing ``kwargs`` field. Use ``[Instrumental]`` as the lyrics when
generating an instrumental track.

``duration`` defaults to 60 seconds. It accepts ``-1`` for model-selected
duration or a value from 10 through 600 seconds. ``seed=-1`` selects a random
seed; non-negative integers provide reproducible generation. Supported output
formats are ``aac``, ``flac``, ``mp3``, ``ogg``, ``opus``, ``wav``, and
``wav32``.
Generation is non-streaming, ``speed`` must be ``1.0``, and ``voice`` must be
``default``, an empty string, or null.

Launch the default DiT-only configuration, where ``thinking`` is false::

   xinference launch --model-name ACE-Step1.5 --model-type audio --model-engine PyTorch

To enable LM planning, metadata completion, and audio-code reasoning, load the
bundled 1.7B LM::

   xinference launch --model-name ACE-Step1.5 --model-type audio \
     --model-engine PyTorch --lm_model_path acestep-5Hz-lm-1.7B

This enables ``thinking=true`` and the related ``use_cot_*`` options. The LM
uses its PyTorch backend by default. ``offload_to_cpu``,
``offload_dit_to_cpu``, ``quantization``, and ``compile_model`` can be supplied
as launch options for supported hardware. ``lm_backend`` accepts ``pt``,
``vllm``, or ``mlx``; ``vllm`` requires CUDA for native execution, while
``mlx`` targets Apple Silicon. Other ACE-Step controls, including ``bpm``,
``keyscale``, ``timesignature``, ``inference_steps``, ``guidance_scale``,
``shift``, ``infer_method``, and ``timesteps``, can be supplied through the
same ``kwargs`` channel.

When the LM is loaded, ``thinking=false`` disables audio-code reasoning by
default. An explicitly enabled ``use_cot_caption``, ``use_cot_language``, or
``use_cot_metas`` still uses the LM for that planning step. MP3, AAC, and Opus
output require a working FFmpeg installation. OGG output is generated as WAV
and then encoded as OGG/Vorbis with libsndfile.

Raw REST requests encode ``kwargs`` as a JSON string. The Xinference sync and
async clients accept these names through their existing ``**kwargs`` argument.

.. tabs::

  .. code-tab:: bash cURL

    curl 'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/speech' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": "[Verse]\nMorning light across the city\n[Chorus]\nSing it back to me",
        "voice": "default",
        "response_format": "wav",
        "speed": 1.0,
        "stream": false,
        "kwargs": "{\"instruct\": \"Warm acoustic pop with intimate vocals\", \"seed\": 7, \"duration\": 60}"
      }' \
      --output ace-step.wav

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")
    model = client.get_model("<MODEL_UID>")
    wav = model.speech(
        input="[Verse]\nMorning light\n[Chorus]\nSing again",
        instruct="Warm acoustic pop with intimate vocals",
        voice="default",
        response_format="wav",
        seed=7,
        duration=60,
    )
    with open("ace-step.wav", "wb") as output:
        output.write(wav)


.. _groovamusic_speech:

GroovaMusic Usage
~~~~~~~~~~~~~~~~~

.. warning::

   The `GroovaMusic Academic Research License <https://github.com/inclusionAI/GroovaMusic/blob/main/LICENSE.txt>`__
   permits only non-commercial academic research. Run these examples in an
   isolated environment. Production deployment and services that generate
   music or audio for others are prohibited.

Run Producer on Linux with an NVIDIA CUDA GPU. Choose native PyTorch or
SGLang. SGLang requires FlashAttention 2 compatible with PyTorch and CUDA.
On first launch, the worker downloads the weights from
`Hugging Face <https://huggingface.co/inclusionAI/GroovaMusic>`__ at ``main``
and caches a verified version of the official inference code from
``codeload.github.com``.

.. tabs::

  .. code-tab:: bash PyTorch

    xinference launch --model-name GroovaMusic --model-type audio \
      --model-engine PyTorch --model-uid groova --enable-virtual-env \
      --download_hub huggingface

  .. code-tab:: bash SGLang

    xinference launch --model-name GroovaMusic --model-type audio \
      --model-engine SGLang --model-uid groova --enable-virtual-env \
      --download_hub huggingface

The ARM64 test on an NVIDIA GB10 used PyTorch ``2.11.0+cu130``, SGLang
``0.5.13.post1``, Transformers ``5.8.1``, ``sglang-kernel==0.4.3`` and
``flash-attn==2.8.3.post1``. Choose a FlashAttention 2 wheel that matches the
worker's CPU and GPU architectures, Python ABI, PyTorch and CUDA. To use
a local wheel, append ``--virtual-env-find-link /root/.xinference/wheels`` to
the SGLang command. Replace the example path with an absolute directory
readable by the worker. The default allowed directory is ``${XINFERENCE_HOME}/wheels``.

With virtual environments enabled, GroovaMusic SGLang installs the
FlashAttention 2 wheel through Find Links. The offline package mirror does not
include this wheel. Configure the worker-local directory for both online and
offline launches, or install a compatible wheel in the model virtual
environment beforehand.

Put lyrics in ``input`` and describe the music in ``instruct``. Producer receives
these as ``lyrics`` and ``style_prompt``. Put section tags on separate lines.
Set ``cot`` to ``true`` to plan an internal ABC score before synthesis.
Planning is off by default.

In REST requests, pass ``instruct`` and ``cot`` at the top level or encode
them in the ``kwargs`` JSON string as shown below. Supply each option only once.

.. tabs::

  .. code-tab:: bash cURL

    curl --fail-with-body http://127.0.0.1:9997/v1/audio/speech \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "groova",
        "input": "[intro]\n[verse]\n纸船绕过青石桥\n[chorus]\n把一河星光寄到明早\n[outro]",
        "response_format": "wav",
        "kwargs": "{\"instruct\": \"轻快的中文民谣，女声，指弹吉他和手鼓\", \"cot\": true}"
      }' --output river.wav

  .. code-tab:: python Xinference Python Client

    from contextlib import closing
    from xinference.client import Client

    model = Client("http://127.0.0.1:9997").get_model("groova")
    stream = model.speech(
        input="[verse]\nWe chalk a map across the quay\n[chorus]\nThe tide redraws a road to sea",
        instruct="English folk duet with mandolin and gentle drums",
        cot=False, stream=True, response_format="wav",
    )
    with closing(stream), open("tide.wav", "wb") as output:
        for chunk in stream:
            output.write(chunk)

The REST endpoint defaults to ``wav`` and also accepts ``flac``, ``mp3`` and
``pcm``. All formats preserve 48 kHz stereo. PCM uses interleaved signed
16-bit little-endian samples. With ``stream=true``, Producer decodes audio
as it generates the song. Write the chunks in order to a single file.


.. _minimax_music3_speech:

MiniMax-Music3 Usage
~~~~~~~~~~~~~~~~~~~~

``MiniMax-Music3`` reuses the Speech endpoint for text-to-music generation.
Put the lyrics in ``input`` and the required music description in
``instruct`` inside the existing ``kwargs`` field. Preserve line breaks and
put tags such as ``[Verse]`` and ``[Chorus]`` on their own lines.

``duration`` is the maximum generated length in seconds. Its range is 0.04
through 360 and its default is 60. Xinference passes it directly to the
Diffusers pipeline as ``audio_duration``. The model may emit an end-of-audio
token and finish before the limit.
Supported output formats are ``flac``, ``mp3``, ``ogg``, and ``wav``; WAV is
the default. Generation requires ``stream=false``, ``speed=1.0``, and
``voice`` set to ``default``, an empty string, or null.
Inference requires NVIDIA CUDA. Sampling steps and classifier-free guidance
remain at the Diffusers defaults and are not request parameters.

Xinference preserves the Diffusers pipeline's native 44.1 kHz stereo samples.
It wraps them in an IEEE-float WAV container without resampling or integer PCM
quantization. FLAC, MP3, and OGG responses are encoded from those samples
with libsndfile.

``instruct``, ``seed``, and ``duration`` are model options passed through the
existing ``kwargs`` channel rather than additional Speech API parameters. Raw
REST requests encode ``kwargs`` as a JSON string. The Xinference sync and async
clients accept these names through their existing ``**kwargs`` argument.

.. tabs::

  .. code-tab:: bash cURL

    curl 'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/speech' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": "[Verse]\nMorning light filtering through the pine\n[Chorus]\nSoftly the world begins to breathe",
        "voice": "default",
        "response_format": "wav",
        "speed": 1.0,
        "stream": false,
        "kwargs": "{\"instruct\": \"Warm acoustic pop with intimate female vocals, fingerpicked guitar, soft piano, and a wide final chorus.\", \"seed\": 7, \"duration\": 60}"
      }' \
      --output music3.wav

  .. code-tab:: python OpenAI Python Client

    import json

    from openai import OpenAI

    client = OpenAI(
        api_key="cannot be empty",
        base_url="http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1",
    )
    response = client.audio.speech.create(
        model="<MODEL_UID>",
        input="[Verse]\nMorning light\n[Chorus]\nSing again",
        voice="default",
        response_format="wav",
        extra_body={
            "kwargs": json.dumps({
                "instruct": "Warm acoustic pop with intimate vocals and soft piano.",
                "seed": 7,
                "duration": 60,
            })
        },
    )
    response.write_to_file("music3.wav")

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")
    model = client.get_model("<MODEL_UID>")
    wav = model.speech(
        input="[Verse]\nMorning light\n[Chorus]\nSing again",
        instruct="Warm acoustic pop with intimate vocals and soft piano.",
        voice="default",
        response_format="wav",
        seed=7,
        duration=60,
    )
    with open("music3.wav", "wb") as output:
        output.write(wav)


ChatTTS Usage
~~~~~~~~~~~~~

Basic usage, refer to :ref:`audio speech usage <audio_speech>`.

Fixed tone color. We can use fixed tone color provided by
https://github.com/6drf21e/ChatTTS_Speaker,
Download the `evaluation_result.csv <https://github.com/6drf21e/ChatTTS_Speaker/blob/main/evaluation_results.csv>`_ ,
take ``seed_2155`` as example, we get the ``emb_data`` of it.

.. code-block:: python

    import pandas as pd

    df = pd.read_csv("evaluation_results.csv")
    emb_data_2155 = df[df['seed_id'] == 'seed_2155'].iloc[0]["emb_data"]


Use the fixed tone color of ``seed_2155`` to generate speech.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")
    resp_bytes = model.speech(
        voice=emb_data_2155,
        input=<The text to generate audio for>
    )


CosyVoice Usage
~~~~~~~~~~~~~~~

CosyVoice has two versions: CosyVoice 1.0 and CosyVoice 2.0. CosyVoice 1.0 has three different models:

- **CosyVoice-300M-SFT**: Choose this model if you just want to convert text to audio. There are pretrained voices available: ['中文女', '中文男', '日语男', '粤语女', '英文女', '英文男', '韩语女']
- **CosyVoice-300M**: Choose this model if you want to clone voice or convert text to audio in different languages. The ``prompt_speech`` is always required and should be a WAV file. For optimal performance, use a sample rate of 16,000 Hz.
- **CosyVoice-300M-Instruct**: Choose this model If you need precise control over the tone and pitch.

Basic usage, launch model ``CosyVoice-300M-SFT``.

.. tabs::

  .. code-tab:: bash cURL

    curl -X 'POST' \
      'http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1/audio/speech' \
      -H 'accept: application/json' \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "<MODEL_UID>",
        "input": "<The text to generate audio for>",
        # ['中文女', '中文男', '日语男', '粤语女', '英文女', '英文男', '韩语女']
        "voice": "中文女"
      }'

  .. code-tab:: python OpenAI Python Client

    import openai

    client = openai.Client(
        api_key="cannot be empty",
        base_url="http://<XINFERENCE_HOST>:<XINFERENCE_PORT>/v1"
    )
    response = client.audio.speech.create(
        model=<MODEL_UID>,
        input=<The text to generate audio for>,
        # ['中文女', '中文男', '日语男', '粤语女', '英文女', '英文男', '韩语女']
        voice="中文女",
    )
    response.stream_to_file('1.mp3')

  .. code-tab:: python Xinference Python Client

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")
    speech_bytes = model.speech(
        input=<The text to generate audio for>,
        # ['中文女', '中文男', '日语男', '粤语女', '英文女', '英文男', '韩语女']
        voice="中文女"
    )
    with open('1.mp3', 'wb') as f:
        f.write(speech_bytes)


Clone voice, launch model ``CosyVoice-300M``.

.. code-block::

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")

    zero_shot_prompt_text = ("<the words in the text exactly match "
                             "the audio file of the zero-shot prompt>")
    # The words said in the audio file should be identical
    # to zero_shot_prompt_text.
    #
    # The audio input file must be in WAV format.
    # For optimal performance, use a 16,000 Hz sample rate.
    #
    # Files with different sample rates will be resampled to 16,000 Hz,
    # which may increase processing time.
    with open(zero_shot_prompt_file, "rb") as f:
        zero_shot_prompt = f.read()

    speech_bytes = model.speech(
        "<The text to generate audio for>",
        prompt_text=zero_shot_prompt_text,
        prompt_speech=zero_shot_prompt,
    )


Cross lingual usage, launch model ``CosyVoice-300M``.

.. code-block::

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")

    # The audio input file must be in WAV format.
    # For optimal performance, use a 16,000 Hz sample rate.
    #
    # Files with different sample rates will be resampled to 16,000 Hz,
    # which may increase processing time.
    with open(cross_lingual_prompt_file, "rb") as f:
        cross_lingual_prompt = f.read()

    speech_bytes = model.speech(
        "<The text to generate audio for>",  # text could be another language
        prompt_speech=cross_lingual_prompt,
    )

Instruction based, launch model ``CosyVoice-300M-Instruct``.

.. code-block::

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")

    response = model.speech(
        "在面对挑战时，他展现了非凡的<strong>勇气</strong>与<strong>智慧</strong>。",
        voice="中文男",
        instruct_text="Theo 'Crimson', is a fiery, passionate rebel leader. "
        "Fights with fervor for justice, but struggles with impulsiveness.",
    )

CosyVoice 2.0 only has one model, it provides all the capabilities of the three CosyVoice models. The usage is the same as CosyVoice.

CosyVoice 2.0 stream usage, launch model ``CosyVoice2-0.5B``.

.. code-block::

    # Launch model
    from xinference.client import Client

    model_uid = client.launch_model(
        model_name=model_name,
        model_type="audio",
        download_hub="modelscope",
    )

    endpoint = "http://127.0.0.1:9997"
    input_string = "你好，我是通义生成式语音大模型，请问有什么可以帮您的吗？"

    # Stream request by openai client
    import openai
    import tempfile

    openai_client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    # ['中文女', '中文男', '日语男', '粤语女', '英文女', '英文男', '韩语女']
    response = openai_client.audio.speech.with_streaming_response.create(
        model=model_uid, input=input_string, voice="英文女"
    )
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as f:
        response.stream_to_file(f.name)
        assert os.stat(f.name).st_size > 0

    # Stream request by xinference client
    response = model.speech(input_string, stream=True)
    assert inspect.isgenerator(response)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as f:
        for chunk in response:
            f.write(chunk)


More instructions and examples, could be found at https://fun-audio-llm.github.io/ .


FishSpeech Usage
~~~~~~~~~~~~~~~~

Basic usage, refer to :ref:`audio speech usage <audio_speech>`.

Clone voice, launch model ``FishSpeech-1.5``. Please use `prompt_speech` instead of `reference_audio`
and `prompt_text` instead of `reference_text` to clone voice from the reference audio for the FishSpeech model.
This arguments is aligned to voice cloning of CosyVoice.

.. code-block::

    from xinference.client import Client

    client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")

    model = client.get_model("<MODEL_UID>")

    # The reference audio file is the voice file
    # the words said in the file should be identical to reference_text
    with open(reference_audio_file, "rb") as f:
        reference_audio = f.read()
    reference_text = ""  # text in the audio

    speech_bytes = model.speech(
        "<The text to generate audio for>",
        prompt_speech=reference_audio,
        prompt_text=reference_text
    )



Paraformer Usage
~~~~~~~~~~~~~~~~

+-------------------------------------------------------+-----+------+------------+---------+---------+
| model                                                 | vad | punc | timestamp  | speaker | hotword |
+=======================================================+=====+======+============+=========+=========+
| :ref:`models_builtin_paraformer-zh`                   | yes | yes  | no         | no      | no      |
+-------------------------------------------------------+-----+------+------------+---------+---------+
| :ref:`models_builtin_paraformer-zh-hotword`           | yes | yes  | no         | no      | yes     |
+-------------------------------------------------------+-----+------+------------+---------+---------+
| :ref:`models_builtin_paraformer-zh-spk`               | yes | yes  | yes        | yes     | no      |
+-------------------------------------------------------+-----+------+------------+---------+---------+
| :ref:`models_builtin_paraformer-zh-long`              | yes | yes  | yes        | yes     | no      |
+-------------------------------------------------------+-----+------+------------+---------+---------+
| :ref:`models_builtin_seaco-paraformer-zh` (recommend) | yes | yes  | yes        | yes     | yes     |
+-------------------------------------------------------+-----+------+------------+---------+---------+

1. **VAD & Punctuation Usage**

   All Paraformer models support VAD and punctuation.

2. **Timestamp & Speaker Usage**

   Only the following models support `timestamp` and `speaker`:
   
   - `paraformer-zh-spk`
   - `paraformer-zh-long`
   - `seaco-paraformer-zh`

   Among them, only `paraformer-zh-spk` enables **speaker info by default**.

   If you need speaker info when using `paraformer-zh-long` or `seaco-paraformer-zh`:

   - In Web UI: add an extra parameter with key ``spk_model`` and value ``cam++``
   - In command line: add the option ``--spk_model cam++``

   Example:

   .. code-block:: python

      from xinference.client import Client
      client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")
      model = client.get_model("seaco-paraformer-zh")
      with open("asr_example.wav", "rb") as audio_file:
          audio = audio_file.read()
          model.transcriptions(audio, response_format="verbose_json")

3. **Hotword Usage**

   Only the following models support `hotword`:
   
   - `paraformer-zh-hotword`
   - `seaco-paraformer-zh`

   Example:

   .. code-block:: python

      from xinference.client import Client
      client = Client("http://<XINFERENCE_HOST>:<XINFERENCE_PORT>")
      model = client.get_model("seaco-paraformer-zh")
      with open("asr_example.wav", "rb") as audio_file:
          audio = audio_file.read()
          model.transcriptions(audio, hotword="小艾 魔搭")



SenseVoiceSmall Offline Usage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now SenseVoiceSmall use a small vad model ``fsmn-vad``, it will be downloaded thus network required.

For offline environment, you can download the vad model in advance.

Download from `huggingface <https://huggingface.co/funasr/fsmn-vad>`_ or `modelscope <https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/files>`_.
Assume downloaded to ``/path/to/fsmn-vad``.

Then when launching SenseVoiceSmall with Web UI, you can add an additional parameter with key ``vad_model`` and value ``/path/to/fsmn-vad`` which is the downloaded path.
When launching with command line, you can add an option ``--vad_model /path/to/fsmn-vad``.


Kokoro Usage
~~~~~~~~~~~~

The Kokoro model supports multiple languages, but the default language is English.
If you want to use other languages, such as Chinese, you need to install additional dependency packages
and add an additional parameter when starting the model.

1. pip install misaki[zh]

2. Initialize the model with the parameter lang_code='z',
   For all available ``lang_code`` options,
   please refer to `kokoro source code <https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py#L22>`_.
   If the model is started through the web UI, an additional
   parameter needs to be added, with the key as ``lang_code`` and the value as ``z``.
   If the model is started through the xinference client, the parameters are passed via the launch_model interface:

   .. code-block::

       model_uid = client.launch_model(
           model_name="Kokoro-82M",
           model_type="audio",
           compile=False,
           download_hub="huggingface",
           lang_code="z",
       )

3. When inferring, the voice must start with 'z', for example: ``zf_xiaoyi``.
   The currently supported voices are: https://huggingface.co/hexgrad/Kokoro-82M/tree/main/voices. For example:

   .. code-block::

       input_string = "重新启动即可更新"
       response = model.speech(input_string, voice="zf_xiaoyi")


IndexTTS2 Usage
~~~~~~~~~~~~

The IndexTTS2 model supports emotion control, you can use this feature by specifying some additional parameters.
Here are several examples of how to use IndexTTS2:

1. Synthesize new speech with a single reference audio file (voice cloning):

   .. code-block::

        from xinference.client import Client
        client = Client("http://0.0.0.0:6735")
        model = client.get_model("IndexTTS2")

        with open("../mp3_test_voice.mp3", "rb") as f:
            test_prompt_speech = f.read()

        response = model.speech(
            input="Translate for me, what is a surprise!",
            prompt_speech=test_prompt_speech,
        )

2. Using a separate, emotional reference audio file to condition the speech synthesis:

   .. code-block::

        from xinference.client import Client
        client = Client("http://0.0.0.0:6735")
        model = client.get_model("IndexTTS2")

        with open("../mp3_test_voice.mp3", "rb") as f:
            test_prompt_speech = f.read()

        with open("example/emo_sad.wav", "rb") as f:
            emo_prompt_speech = f.read()

        response = model.speech(
            input="It's such a shame the singer didn't make it to the finals.",
            prompt_speech=test_prompt_speech,
            emo_audio_prompt=emo_prompt_speech
        )

3. When an emotional reference audio file is specified, you can optionally set
   the ``emo_alpha`` to adjust how much it affects the output.
   Valid range is ``0.0 - 1.0`` , and the default value is ``1.0`` (100%):

   .. code-block::

        from xinference.client import Client
        client = Client("http://0.0.0.0:6735")
        model = client.get_model("IndexTTS2")

        with open("../mp3_test_voice.mp3", "rb") as f:
            test_prompt_speech = f.read()

        with open("example/emo_sad.wav", "rb") as f:
            emo_prompt_speech = f.read()

        response = model.speech(
            input="It's such a shame the singer didn't make it to the finals.",
            prompt_speech=test_prompt_speech,
            emo_audio_prompt=emo_prompt_speech,
            emo_alpha=0.9
        )

4. It's also possible to omit the emotional reference audio and instead provide
   an 8-float list specifying the intensity of each emotion, in the following order:
   ``[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`` .
   You can additionally use the ``use_random`` parameter to introduce stochasticity
   during inference; the default is ``False`` , and setting it to ``True`` enables
   randomness:

   .. code-block::

        from xinference.client import Client
        client = Client("http://0.0.0.0:6735")
        model = client.get_model("IndexTTS2")

        with open("../mp3_test_voice.mp3", "rb") as f:
            test_prompt_speech = f.read()

        response = model.speech(
            input="Wow, I'm so lucky!",
            prompt_speech=test_prompt_speech,
            emo_vector=[0, 0, 0, 0, 0, 0, 0.45, 0],
            use_random=False
        )

5. Alternatively, you can enable ``use_emo_text`` to guide the emotions based on
   your provided ``text`` script. Your text script will then automatically
   be converted into emotion vectors.
   It's recommended to use ``emo_alpha`` around 0.6 (or lower) when using the text
   emotion modes, for more natural sounding speech.
   You can introduce randomness with ``use_random`` (default: ``False``;
   ``True`` enables randomness):

   .. code-block::

        from xinference.client import Client
        client = Client("http://0.0.0.0:6735")
        model = client.get_model("IndexTTS2")

        with open("../mp3_test_voice.mp3", "rb") as f:
            test_prompt_speech = f.read()

        response = model.speech(
            input="Quick, hide! He's coming! He's coming to get us!",
            prompt_speech=test_prompt_speech,
            emo_alpha=0.6,
            use_emo_text=True,
            use_random=False
        )

6. It's also possible to directly provide a specific text emotion description
   via the ``emo_text`` parameter. Your emotion text will then automatically be
   converted into emotion vectors. This gives you separate control of the text
   script and the text emotion description:

   .. code-block::

        from xinference.client import Client
        client = Client("http://0.0.0.0:6735")
        model = client.get_model("IndexTTS2")

        with open("../mp3_test_voice.mp3", "rb") as f:
            test_prompt_speech = f.read()

        response = model.speech(
            input="Quick, hide! He's coming! He's coming to get us!",
            prompt_speech=test_prompt_speech,
            emo_alpha=0.6,
            use_emo_text=True,
            emo_text="You scared the hell out of me! Are you a ghost?",
            use_random=False
        )

IndexTTS-2.5 Usage
~~~~~~~~~~~~~~~~~~

``IndexTTS-2.5`` adds Japanese, Spanish, and Arabic, as well as pronunciation
and speaking-speed control. A reference audio file and a language are used for
each request. Supported language values are ``ZH``, ``EN``, ``JA``, ``ES``, and
``AR``:

.. code-block:: python

    from xinference.client import Client

    client = Client("http://0.0.0.0:6735")
    model = client.get_model("IndexTTS-2.5")

    with open("prompt.wav", "rb") as f:
        prompt_speech = f.read()

    response = model.speech(
        input="Hello, this is a voice cloning demo.",
        prompt_speech=prompt_speech,
        language="EN",
        speed=1.2,
    )

The standard ``speed`` parameter uses OpenAI semantics: values above ``1.0``
speed up speech. The supported range is ``0.5`` to ``2.0``. You can instead
pass the upstream ``duration_factor`` option with the same supported range,
where values above ``1.0`` slow speech down. Pronunciation can be controlled
with ``<word|reading>`` notation, for example
``他在银<行|XING2>里<行|HANG2>走了半天。``.

Use Python 3.11 for IndexTTS-2.5. A GPU is strongly recommended.
Enable ``use_bf16`` at launch to reduce GPU memory use. Text-based
emotion guidance additionally requires ``use_qwen_emo=True``.

dots.tts.edit V1.1
~~~~~~~~~~~~~~~~~~

``dots.tts.edit-v1.1`` uses the upstream ``dots-studio/dots.tts.edit``
checkpoint from Hugging Face (``main``) or ModelScope (``master``). It supports
English and Mandarin speech at 48 kHz through the PyTorch engine. Python
3.11--3.12 is required. The inference runtime is bundled in
``xinference/thirdparty/dots_tts`` with its upstream license and source revision.
The model virtual environment installs its third-party dependencies; no
upstream Python package or GitHub source archive is needed at launch.

Launch the model with the Python client:

.. code-block:: python

    from xinference.client import Client

    client = Client("http://localhost:9997")
    uid = client.launch_model(
        model_name="dots.tts.edit-v1.1",
        model_type="audio",
        model_engine="PyTorch",
        download_hub="modelscope",  # Or "huggingface".
    )
    model = client.get_model(uid)

CUDA uses ``precision="bfloat16"`` by default. Set ``optimize=True`` at launch
to enable the upstream ``torch.compile`` acceleration. Initial compilation
can take several minutes; ``warmup_on_optimize=False`` defers warmup.
CPU inference uses ``precision="float32"`` and requires CUDA to be hidden
from the model worker. MPS is not supported by the upstream runtime.
Other launch options are ``max_generate_length``, ``max_sequence_length``
and ``vocoder_merge_steps``.

For voice cloning, pass reference audio and optionally its exact transcript.
Without a transcript, the model uses speaker-embedding conditioning only.
Without reference audio, it samples a random voice; this is mainly useful
with a single-speaker fine-tuned checkpoint.

.. code-block:: python

    from pathlib import Path

    reference = Path("reference.wav").read_bytes()
    audio = model.speech(
        "Hello, welcome to Xinference.",
        prompt_speech=reference,
        prompt_text="The exact words spoken in the reference audio.",
        response_format="wav",
        num_steps=10,
        guidance_scale=1.2,
        seed=42,
    )
    Path("speech.wav").write_bytes(audio)

TTS supports ``stream=True``. Use ``response_format="pcm"`` for incremental
48 kHz mono, signed 16-bit little-endian samples. Streaming MP3, WAV, FLAC
and OGG use the shared audio encoder and require a compatible
TorchAudio/TorchCodec encoding backend. Non-streaming output supports the
same formats through SoundFile.

For speech editing, set ``task="edit"``, upload the source through
``prompt_speech``, and put the tagged instruction in ``input``:

.. code-block:: python

    edited = model.speech(
        'Hello <sub targ="small">brave</sub> world.',
        task="edit",
        prompt_speech=reference,
        response_format="wav",
        use_xvector="auto",
    )
    Path("edited.wav").write_bytes(edited)

The upstream runtime derives source and target transcripts from the tags.
``source_text`` (or ``prompt_text``) and ``target_text`` override them.
``instruction`` and ``instruct`` are aliases for an explicit editing
instruction and also select editing mode. ``template_name="edit"`` selects
the same mode. Upload reference audio with ``prompt_speech``. The HTTP API
rejects ``source_audio_path`` and ``prompt_audio_path``; worker-local paths
are available only to trusted callers using the model directly in process.

Supported edit tags include ``<del>``, ``<ins>``, ``<sub targ="replacement">``,
``<emo>``, ``<pitch>``, ``<rate>``, ``<enhance>``, ``<bg>``, ``<pause/>`` and
``<spk_transfer/>``. Free-form style descriptions use the ``desc`` attribute,
for example ``<emo desc="quiet, warm delivery">hello</emo>``. Editing is
non-streaming. ``use_xvector`` accepts booleans or ``"auto"`` for editing;
TTS accepts booleans. Automatic editing guidance follows the upstream rules
for the operations present in the instruction.

Both modes accept ``num_steps``, ``ode_method``, ``guidance_scale``,
``speaker_scale``, ``seed``, ``profile_inference`` and ``log_profile_calls``.
TTS additionally accepts ``language``, ``normalize_text`` and the upstream
TTS ``template_name`` values. Named voices are ignored; ``speed`` must be
``1.0``. Use editing tags for localized rate, pitch and emotion control.

SGLang-Omni and the MLX community port currently document other dots.tts
checkpoints rather than edit V1.1. The experimental audio.cpp Edit path
requires a separate native binary and converted GGUF weights. These paths
are not registered as engines for this checkpoint in Xinference.
See the `upstream model card <https://huggingface.co/dots-studio/dots.tts.edit>`_
and `runtime examples <https://github.com/studio-dots-ai/dots.tts>`_ for
the full instruction syntax.

IndexTTS2 Offline Usage
~~~~~~~~~~~~~~~~~~~~~~~~

IndexTTS2 requires several small models that are downloaded automatically during initialization.
For offline environments, you can download these models to a single directory and specify the directory path.

**Easy Setup Method**

The simplest way to set up offline usage is to Use the `hf download` command to download the small model in advance:

.. code-block:: bash

    # Create your local models directory
    mkdir -p /path/to/small_models

    # Download models from Hugging Face
    hf download facebook/w2v-bert-2.0 --local-dir /path/to/small_models/w2v-bert-2.0
    hf download funasr/campplus --local-dir /path/to/small_models/campplus
    hf download nvidia/bigvgan_v2_22khz_80band_256x --local-dir /path/to/small_models/bigvgan
    hf download amphion/MaskGCT --local-dir /path/to/small_models/MaskGCT

The final directory structure should look like this:

.. code-block:: text

    /path/to/small_models/
    ├── w2v-bert-2.0/                 # Feature extraction model
    ├── campplus/                     # Speaker recognition model
    ├── bigvgan/                      # Vocoder model
    └── MaskGCT/                      # Semantic codec model

**Required Models**

The small models are automatically mapped as follows:

1. **w2v-bert-2.0** (``models--facebook--w2v-bert-2.0``) - Feature extraction model
2. **campplus** (``models--funasr--campplus``) - Speaker recognition model
3. **bigvgan** (``models--nvidia--bigvgan_v2_22khz_80band_256x``) - Vocoder model
4. **semantic_codec** (``models--amphion--MaskGCT``) - Semantic encoding/decoding model

**Launching IndexTTS2 with Offline Models**

When launching IndexTTS2 with Web UI, you can add an additional parameter:
- ``small_models_dir`` - Path to directory containing all small models

When launching with command line, you can add the option:

.. code-block:: bash

    xinference launch --model-name IndexTTS2 --model-type audio \
        --small_models_dir /path/to/small_models

When launching with Python client:

.. code-block:: python

    model_uid = client.launch_model(
        model_name="IndexTTS2",
        model_type="audio",
        small_models_dir="/path/to/small_models"
    )
