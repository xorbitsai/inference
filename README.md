# ![Xinference](assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference) is an open-source distributed inference platform.**

Deploy and run models on heterogeneous hardware, from a local machine to a distributed cluster. Xinference includes 400+ built-in models for language, vision, embeddings, reranking, image, audio, video, decision models (experimental), 3D generation (experimental), and world generation (experimental). Register your own models, including traditional ML models through the Flexible type. Manage deployments in the Web UI and use models through OpenAI-compatible APIs, the Python SDK, or the CLI.

[Quick start](#quick-start) · [Key features](#key-features) · [Comparison](#how-xinference-compares) · [Self-hosting](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Documentation](https://inference.readthedocs.io/en/latest/) · [Model catalog](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Releases](https://github.com/xorbitsai/inference/releases) · [Enterprise and hosted services](#enterprise-and-hosted-services)

[![GitHub release](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![PyPI version](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Docker tag](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Python versions](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![Python CI](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Apache 2.0 license](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Contributors](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Docker pulls](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Discord community](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Telegram community](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Follow Xinference on X](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Languages** · **English** · [日本語](./READMES/README_ja_JP.md) · [한국어](./READMES/README_ko.md) · [Deutsch](./READMES/README_de.md) · [Français](./READMES/README_fr.md) · [Español](./READMES/README_es.md) · [Italiano](./READMES/README_it.md) · [Português](./READMES/README_pt_BR.md) · [العربية](./READMES/README_ar.md) · [Türkçe](./READMES/README_tr.md) · [繁體中文](./READMES/README_zh_TW.md) · [简体中文](./READMES/README_zh_CN.md)

## Quick start

**New in Xinference 5.0.** The one-command installer and Docker Compose with the AI Assistant start Xagent alongside Xinference and automatically launch a dedicated Qwen3.5 0.8B (Q4_K_M) model. [What's new in 5.0](https://inference.readthedocs.io/en/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Start the server

The pip example below starts Xinference as a standalone server. For Docker deployments, see [Docker Compose with the AI Assistant](https://inference.readthedocs.io/en/latest/getting_started/installation.html#installation-docker-compose).

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

Open [http://127.0.0.1:9997](http://127.0.0.1:9997). On a fresh instance, use the setup token printed in the server log to create an administrator account, then sign in. [First-run setup](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Launch a chat model

In **Launch Model**, search for `qwen3.5` and open its launch form. Click **Recommend configuration** to fill in settings for your hardware. Review the recommendation and click **Deploy**.

Xinference downloads the model and installs any needed engine dependencies on the first launch.

![Full Qwen3.5 launch form with the recommended configuration applied](assets/guide-launch-recommend-auto.webp)

### 3. Make your first request

Open the deployed model in **Running Models** to try a prompt in the Web UI. The first instance uses `qwen3.5` as its Model UID. If your instance shows a different UID, use that value for `model` below. Create a key under **API Key Management** to call the API.

```bash
export XINFERENCE_API_KEY="<your-api-key>"
curl --fail-with-body http://127.0.0.1:9997/v1/chat/completions \
  -H "Authorization: Bearer $XINFERENCE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5",
    "messages": [{"role": "user", "content": "Translate this sentence into Spanish: The model is ready."}],
    "enable_thinking": false,
    "max_tokens": 96
  }'
```

![The qwen3.5 chat playground showing a completed response](assets/guide-chat-en.webp)

## Key features

| Area | What Xinference supports |
| --- | --- |
| Model catalog | 400+ built-in models across language, vision, embeddings, reranking, images, audio, video, decision models (experimental), 3D generation (experimental), and world generation (experimental). Register your own models, including Flexible models for traditional ML. [Model catalog](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Engines and hardware | Choose vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX, or [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata) for supported LLMs. Hardware support varies by engine and includes CPU, GPUs, Apple Silicon, and supported MLU configurations. Strata can offload some Qwen4-35B-A3B expert weights to system RAM. [Backends](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [MLU support](https://github.com/xorbitsai/inference/pull/3693) |
| Distributed serving | Run on one machine, add workers and replicas, or run a large model across workers with a supported engine. Compatible deployments support heterogeneous prefill/decode separation. [Distributed inference](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D separation](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| APIs and tools | OpenAI- and Anthropic-compatible endpoints, with streaming and tool calling where supported. Deploy and manage models through the Web UI, CLI, or Python SDK. [Client guide](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Tool calling](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Performance and operations | Benchmark running chat models in the Web UI. Supported deployments can share prefix caches with Xavier, change selected runtime settings, and reload replicas one at a time. [Performance tests](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Runtime configuration](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Languages | Use the Web UI in English, Simplified Chinese, Traditional Chinese, Japanese, or Korean. The README is available in eleven languages. |

## How Xinference compares

| Capability | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Standalone (no Kubernetes)** | ![Supported][compare-supported] | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![Supported][compare-supported] |
| **Multi-node inference** | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Supported][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Partial or via integration][compare-partial] | ![Partial or via integration][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Partial or via integration][compare-partial] | ![Partial or via integration][compare-partial] |
| **CUDA ↔ Metal prefill/decode** | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![No documented support][compare-undocumented] | ![No documented support][compare-undocumented] |
| **Mixed engines under one model ID** | ![Supported][compare-supported] | ![Partial or via integration][compare-partial] | ![Partial or via integration][compare-partial] | ![Partial or via integration][compare-partial] |
| **Rolling reconfiguration with GPU weight reuse** | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![No documented support][compare-undocumented] | ![No documented support][compare-undocumented] |
| Model catalog | ![Supported][compare-supported] 400+ | ![Supported][compare-supported] | ![Partial or via integration][compare-partial] | ![Partial or via integration][compare-partial] |
| Model deployment Web UI | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Partial or via integration][compare-partial] | ![No documented support][compare-undocumented] |
| Embeddings and reranking | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Supported][compare-supported] | ![Supported][compare-supported] |
| Image and video generation | ![Supported][compare-supported] | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![Supported][compare-supported] |
| Speech recognition and synthesis | ![Supported][compare-supported] | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![Partial or via integration][compare-partial] |
| Decision APIs (choice / yes-no / score) | ![Supported][compare-supported] | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![Supported][compare-supported] |
| Image-to-3D mesh generation | ![Supported][compare-supported] | ![Supported][compare-supported] | ![No documented support][compare-undocumented] | ![No documented support][compare-undocumented] |

![][compare-supported] Supported · ![][compare-partial] Partial or via integration · ![][compare-undocumented] No documented support

<details>
<summary>Scope and sources</summary>

Based on documented features in the open-source releases. Engine and hardware support varies by model. CUDA ↔ Metal prefill/decode requires a compatible model and engine pair. The decision and 3D rows cover built-in serving APIs. Xinference decision and 3D models and Dynamo v1.7.0 decision APIs are experimental.

Xinference can serve replicas with different engines concurrently under one model ID. LocalAI uses an ordered failover chain under one model name and sends requests to the first available target. KServe and Dynamo can route across separate deployments. GPU weight reuse applies to supported vLLM and SGLang configurations.

- **Xinference** · [Model catalog](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Backends](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Distributed inference](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Cross-engine P/D on CUDA and Metal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Replica engine overrides](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Rolling reconfiguration](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Decision guide](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [3D guide](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Model and deployment features](https://localai.io/docs/features/index.html) · [Backends and hardware](https://localai.io/docs/reference/index.print.html) · [Distributed mode](https://localai.io/docs/features/distributed-mode/) · [Model aliases and failover](https://localai.io/docs/features/model-failover/index.html) · [Decisions API](https://localai.io/docs/api/decisions/) · [3D generation](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Deployment and hardware](https://kserve.github.io/website/docs/intro) · [Built-in generative runtimes](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Kubeflow model catalog](https://www.kubeflow.org/docs/components/hub/installation/) · [Kubeflow Web UI](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Canary deployments](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Serving runtimes](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Deployment, hardware, and engines](https://docs.dynamo.nvidia.com/dynamo) · [Deployment recipes](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Image, video, and speech generation](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embedding and reranking support](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Multi-deployment routing](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [Decision APIs (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: assets/compare-supported.svg
[compare-partial]: assets/compare-partial.svg
[compare-undocumented]: assets/compare-undocumented.svg

## Recent updates

[Read the v5.1.0 release notes](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Built-in models added in the last two releases (v5.0 and v5.1)</summary>

- Built-in support for [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro): [#6531](https://github.com/xorbitsai/inference/pull/6531)
- Built-in support for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214): [#6499](https://github.com/xorbitsai/inference/pull/6499)
- Built-in support for [MinerU2.5 Pro 2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B): [#6493](https://github.com/xorbitsai/inference/pull/6493)
- Built-in support for [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash): [#6483](https://github.com/xorbitsai/inference/pull/6483)
- Built-in support for [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B): [#6468](https://github.com/xorbitsai/inference/pull/6468)
- Built-in support for [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B): [#6446](https://github.com/xorbitsai/inference/pull/6446)
- Built-in support for Confucius4-R2T2 series ([Safetensors](https://huggingface.co/netease-youdao/Confucius4-R2T2), [GGUF](https://huggingface.co/netease-youdao/Confucius4-R2T2-GGUF)): [#6437](https://github.com/xorbitsai/inference/pull/6437)
- Built-in support for VibeVoice-ASR-Streaming series ([1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B), [7B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B)): [#6435](https://github.com/xorbitsai/inference/pull/6435)
- Built-in support for WeMM-Embedding-Omni series ([0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B), [3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B), [5B](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B), [9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B), [35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)): [#6432](https://github.com/xorbitsai/inference/pull/6432)
- Built-in support for [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev): [#6429](https://github.com/xorbitsai/inference/pull/6429)
- Built-in support for Cohere Transcribe 2 series ([2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)): [#6411](https://github.com/xorbitsai/inference/pull/6411)
- Built-in support for ZooWork Instinct Reranker series ([0.8B](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b), [2B](https://huggingface.co/srpone/zoowork-instinct-reranker-2b), [4B](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)): [#6373](https://github.com/xorbitsai/inference/pull/6373)
- Built-in support for Tencent Yuanbao Reranker v1.5 series ([0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B), [2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)): [#6372](https://github.com/xorbitsai/inference/pull/6372)
- Built-in support for Ovis Embedding series ([Omni 3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B), [VL 2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B), [VL 9B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B)): [#6371](https://github.com/xorbitsai/inference/pull/6371)
- Built-in support for Nemotron 3.5 Rerank series ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4)): [#6369](https://github.com/xorbitsai/inference/pull/6369)
- Built-in support for OpenEmbed series ([0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B), [2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B), [4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B), [9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B)): [#6362](https://github.com/xorbitsai/inference/pull/6362)
- Built-in support for [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B): [#6344](https://github.com/xorbitsai/inference/pull/6344)
- Built-in support for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): [#6323](https://github.com/xorbitsai/inference/pull/6323)
- Built-in support for [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8): [#6306](https://github.com/xorbitsai/inference/pull/6306)
- Built-in support for [Pixal3D](https://huggingface.co/TencentARC/Pixal3D): [#6288](https://github.com/xorbitsai/inference/pull/6288)
- Built-in support for [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer): [#6284](https://github.com/xorbitsai/inference/pull/6284)
- Built-in support for [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B): [#6269](https://github.com/xorbitsai/inference/pull/6269)
- Built-in support for D3 series ([D3](https://huggingface.co/vllm-sr/d3), [Edge](https://huggingface.co/vllm-sr/d3-edge), [Flash](https://huggingface.co/vllm-sr/d3-flash), [Lite](https://huggingface.co/vllm-sr/d3-lite), [Mini](https://huggingface.co/vllm-sr/d3-mini), [Nano](https://huggingface.co/vllm-sr/d3-nano)): [#6262](https://github.com/xorbitsai/inference/pull/6262)
- Built-in support for [Clef Omni](https://huggingface.co/Cloudflare/clef-omni): [#6262](https://github.com/xorbitsai/inference/pull/6262)
- Built-in support for OCRia series ([OCRia-1](https://huggingface.co/llamaindex/OCRia-1), [OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)): [#6250](https://github.com/xorbitsai/inference/pull/6250)
- Built-in support for [Clef Flash](https://huggingface.co/Cloudflare/clef-flash): [#6246](https://github.com/xorbitsai/inference/pull/6246)
- Built-in support for [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1): [#6229](https://github.com/xorbitsai/inference/pull/6229)
- Built-in support for [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize): [#6221](https://github.com/xorbitsai/inference/pull/6221)
- Built-in support for FireRedASR2 series ([AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED), [LLM](https://huggingface.co/FireRedTeam/FireRedASR2-LLM)): [#6219](https://github.com/xorbitsai/inference/pull/6219)
- Built-in support for [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design): [#6218](https://github.com/xorbitsai/inference/pull/6218)
- Built-in support for LightOnOCR-3 series ([0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B), [1B](https://huggingface.co/lightonai/LightOnOCR-3-1B), [4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)): [#6212](https://github.com/xorbitsai/inference/pull/6212)
- Built-in support for Hy-MT3 series ([1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B), [7B](https://huggingface.co/tencent/Hy-MT3-7B), [30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)): [#6211](https://github.com/xorbitsai/inference/pull/6211)
- Built-in support for Phai-M1 series ([Dev](https://huggingface.co/PhaiModelLab/Phai-M1), [Distilled](https://huggingface.co/PhaiModelLab/Phai-M1)): [#6210](https://github.com/xorbitsai/inference/pull/6210)
- Built-in support for SenseNova-U1.6-8B-MoT series ([Base](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [Native](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native), [GGUF](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)): [#6209](https://github.com/xorbitsai/inference/pull/6209)
- Built-in support for LTX-2.5 series ([Distilled](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), [Dev](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)): [#6202](https://github.com/xorbitsai/inference/pull/6202)
- Built-in support for [Oruk-Fourier-2B](https://huggingface.co/oruk/oruk-fourier-2b): [#6177](https://github.com/xorbitsai/inference/pull/6177)
- Built-in support for Nemotron 3.5 Embed series ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4), [8B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4)): [#6148](https://github.com/xorbitsai/inference/pull/6148), [#6368](https://github.com/xorbitsai/inference/pull/6368)

</details>

## Model performance tests

Open **Performance Tests**, pick a running chat model, and set the concurrency levels you want to test. Compare throughput, time to first token, and time per output token before choosing a serving configuration. [Benchmark guide](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Web UI benchmark charts comparing throughput and latency at different concurrency levels](assets/guide-benchmark-en.webp)

*Example from a local Qwen3.5-0.8B run. Performance depends on the hardware, engine, and workload.*

## Using Xinference

| If you want to… | Start here |
| --- | --- |
| Install on Linux, macOS, or Windows | [One-command installer](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Installation guide](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Run in a container or on Kubernetes | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Register your own model | [Custom models](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Connect an application | [OpenAI-compatible APIs](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Apps and frameworks** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise and hosted services

### Xinference Enterprise

Xinference Enterprise adds active/standby high availability, centralized security and access governance, and integrated observability to the open-source inference platform. Deploy it in your own cloud or data center.

Enterprise includes the SaaS edition as a delivery option for larger deployments.

| Capability | Open source | **Enterprise** |
| --- | :---: | :---: |
| **Active/standby control plane and automatic failover** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **Centralized roles and page/API permissions** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **Enterprise SSO and account binding** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **Inference tracing and usage analytics console** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **Autoscaling with GPU pools and replica bounds** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **Multiple database backends** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **OpenAI-compatible Batch / Files APIs** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| **Fine-tuning jobs and checkpoint resume** | ![Not included][compare-undocumented] | ![Included][compare-supported] |
| Multi-engine, heterogeneous and distributed serving | ![Included][compare-supported] | ![Included][compare-supported] |
| Web UI / CLI / OpenAI-compatible APIs | ![Included][compare-supported] | ![Included][compare-supported] |
| Accounts / API keys / OIDC login | ![Included][compare-supported] | ![Included][compare-supported] |
| Metrics / logs / audit / OpenTelemetry export | ![Included][compare-supported] | ![Included][compare-supported] |
| Online manual replica scaling | ![Included][compare-supported] | ![Included][compare-supported] |

![Included][compare-supported] Included · ![Not included][compare-undocumented] Not included

<details>
<summary>Scope and deployment requirements</summary>

Comparison covers built-in edition features. Model, engine, and hardware availability depends on the deployment.

Autoscaling is available for supported embedding, reranking, image, video, and audio model/engine combinations. Configure GPU resources, replica bounds, and scaling thresholds. The current policy uses automatic placement and one GPU per replica.

High availability uses active/standby candidates with database-backed leader election and fencing. Supported running models on healthy Workers can remain loaded during takeover. Enable it with a shared database and a load balancer or virtual IP; it does not replay requests or recover a failed Worker.

Enterprise security and access governance combines centrally managed roles, page/API permissions and SSO account bindings. Monitoring and tracing connection credentials are encrypted and access is permission-checked.

Integrated observability adds an inference trace browser and dashboards for request latency, errors and reported token usage. Configure the supported monitoring and tracing integrations to enable these views.

Fine-tuning requires a separately configured training environment on selected Workers. Supported training methods and hardware depend on the deployment. Enterprise extensions require a commercial license.

</details>

[Compare Community and Enterprise](https://inference.readthedocs.io/en/latest/enterprise.html) · [Enterprise overview](https://xinference.co/enterprise.html)

**Business enquiries** · [Enterprise enquiry form](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Hosted inference services

Use the Xinference Model API for LLMs, embeddings, OCR/document parsing, and video generation without operating inference infrastructure. The following services have different operators and hosting locations.

| Service | Operator | Hosting location |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Operated by the Xinference team. | Australia |
| [Tuas AI](https://tuas.ai) | Operated and managed by Tuas AI, powered by Xinference. | Singapore |

Xinference Cloud also offers managed dedicated deployments. Contact the Xinference team to discuss a dedicated deployment and its hosting location.

## Getting involved

| Platform | What it's for |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Report bugs and request features. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Ask questions and discuss Xinference with other users. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Chat with the Xinference community. |
| [X](https://x.com/Xinference_ai) | Follow project news and releases. |

## Citation

If you use Xinference in your research, please cite [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/).

```bibtex
@inproceedings{lu2024xinference,
    title = "Xinference: Making Large Model Serving Easy",
    author = "Lu, Weizheng and Xiong, Lingfeng and Zhang, Feng and Qin, Xuye and Chen, Yueguo",
    booktitle = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.emnlp-demo.30",
    pages = "291--300",
}
```

## Contributors

Thank you to everyone who helps build Xinference. Open your first pull request to add a model, improve the docs, or fix a bug. [Read the contribution guide](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html).

[![Xinference contributor avatar wall](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
