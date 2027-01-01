# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference（Xorbits Inference）是一个开源分布式推理平台。**

从本地单机到分布式集群，Xinference 在异构硬件上部署和运行模型。内置 400 多个模型，覆盖语言、视觉、文本嵌入（Embedding）、重排（Rerank）、图像、音频、视频、决策模型（Decision，实验性）、3D 生成（实验性）和世界模型（实验性）。也可以注册自己的模型，包括通过 Flexible 类型运行传统机器学习模型。通过 Web UI 管理部署，使用 OpenAI 兼容接口、Python SDK 或命令行调用模型。

[快速开始](#快速开始) · [主要功能](#主要功能) · [选型对比](#选型对比) · [自托管安装](https://inference.readthedocs.io/zh-cn/latest/getting_started/installation.html) · [文档](https://inference.readthedocs.io/zh-cn/latest/) · [模型目录](https://inference.readthedocs.io/zh-cn/latest/models/builtin/index.html) · [发布记录](https://github.com/xorbitsai/inference/releases) · [企业版与托管服务](#企业版与托管服务)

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
[![微信社群](https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1-%E5%8A%A0%E5%85%A5%E7%A4%BE%E7%BE%A4-07C160?logo=wechat&logoColor=white&style=flat-square)](https://xinference.cn/images/WeCom.jpg)
[![知乎](https://img.shields.io/badge/%E7%9F%A5%E4%B9%8E-%E6%9C%AA%E6%9D%A5%E9%80%9F%E5%BA%A6-0084FF?logo=zhihu&logoColor=white&style=flat-square)](https://www.zhihu.com/org/xorbits)

**阅读语言** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · **简体中文**

## 快速开始

**Xinference 5.0 新增 AI 助手。** 一键安装和带 AI 助手的 Docker Compose 部署会随 Xinference 启动 Xagent，并自动加载专用的 Qwen3.5 0.8B（Q4_K_M）模型。 [查看 5.0 新功能](https://inference.readthedocs.io/zh-cn/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. 启动服务

以下 pip 示例仅启动 Xinference。

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

打开 [http://127.0.0.1:9997](http://127.0.0.1:9997)。首次使用时，从服务启动日志中取出 Setup Token，创建管理员账号并登录。 [首次启动配置](https://inference.readthedocs.io/zh-cn/latest/user_guide/auth_system.html#initial-admin-account)

### 2. 启动聊天模型

在 **Launch Model（启动模型）** 搜索 `qwen3.5` 并打开启动面板。点击 **Recommend configuration（推荐配置）**，Xinference 会根据当前硬件填好配置。确认后点击 **Deploy（部署）**。

首次部署时，Xinference 会下载模型，并按需安装所选引擎的依赖。

![应用推荐配置后的完整 Qwen3.5 启动面板](../assets/guide-launch-recommend-auto.webp)

### 3. 发出第一条请求

在 **Running Models（运行中的模型）** 打开刚部署的模型，就可以在网页里对话。首次部署时，Xinference 会用 `qwen3.5` 作为 Model UID。如果页面显示了其他 UID，把下面请求里的 `model` 换成页面显示的值。在 **API Key Management（API Key 管理）** 创建 API Key 后，就能从终端发送请求。

```bash
export XINFERENCE_API_KEY="<你的 API Key>"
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

![qwen3.5 在 Web UI 中返回了第一条回复](../assets/guide-chat-en.webp)

## 主要功能

| 类别 | Xinference 支持的能力 |
| --- | --- |
| 模型目录 | 内置 400 多个模型，覆盖语言、视觉、文本嵌入、重排、图像、音频、视频、决策模型（Decision，实验性）、3D 生成（实验性）和世界模型（实验性）。也可以注册自己的模型，包括用于传统机器学习的 Flexible 模型。 [内置模型](https://inference.readthedocs.io/zh-cn/latest/models/builtin/index.html) |
| 推理引擎与硬件 | 大语言模型可按支持情况选择 vLLM、SGLang、TRT-LLM、Transformers、llama.cpp、MLX 或 [Strata](https://inference.readthedocs.io/zh-cn/latest/user_guide/backends.html#strata)。不同引擎支持的硬件各有范围，覆盖 CPU、GPU、Apple Silicon 和部分寒武纪 MLU 配置。 Strata 可将 Qwen4-35B-A3B 的部分专家权重放到系统内存中，降低显存需求。 [推理后端](https://inference.readthedocs.io/zh-cn/latest/user_guide/backends.html) · [MLU 支持](https://github.com/xorbitsai/inference/pull/3693) |
| 分布式推理 | 支持单机运行、增加 Worker 和模型副本，也可以让支持的大模型跨 Worker 运行。符合条件的部署可进行异构 Prefill/Decode 分离。 [分布式推理](https://inference.readthedocs.io/zh-cn/latest/user_guide/distributed_inference.html) · [P/D 分离](https://inference.readthedocs.io/zh-cn/latest/user_guide/pd_separation.html) |
| 接口与工具 | 提供兼容 OpenAI 和 Anthropic 的接口，支持的模型可使用流式输出和工具调用。可以通过 Web UI、CLI 或 Python SDK 部署和管理模型。 [客户端指南](https://inference.readthedocs.io/zh-cn/latest/user_guide/client_api.html) · [工具调用](https://inference.readthedocs.io/zh-cn/latest/models/model_abilities/tools.html) |
| 性能与运维 | 可以在 Web UI 中对运行中的聊天模型做压测。符合条件的部署支持 Xavier 前缀缓存共享、运行时参数调整和逐副本重载。 [性能测试](https://inference.readthedocs.io/zh-cn/latest/user_guide/benchmarks.html) · [运行时配置](https://inference.readthedocs.io/zh-cn/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| 多语言 | Web UI 支持英语、简体中文、繁体中文、日语和韩语，README 提供十一种语言版本。 |

## 选型对比

| 能力 | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **单机启动（无需 Kubernetes）** | ![支持][compare-supported] | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![支持][compare-supported] |
| **多节点推理** | ![支持][compare-supported] | ![支持][compare-supported] | ![支持][compare-supported] | ![支持][compare-supported] |
| **CPU / GPU / Apple Metal** | ![支持][compare-supported] | ![支持][compare-supported] | ![部分支持或需集成][compare-partial] | ![部分支持或需集成][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![支持][compare-supported] | ![支持][compare-supported] | ![部分支持或需集成][compare-partial] | ![部分支持或需集成][compare-partial] |
| **CUDA ↔ Metal 异构 P/D** | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![官方文档未列出支持][compare-undocumented] | ![官方文档未列出支持][compare-undocumented] |
| **同一模型 ID 混用不同引擎的副本** | ![支持][compare-supported] | ![部分支持或需集成][compare-partial] | ![部分支持或需集成][compare-partial] | ![部分支持或需集成][compare-partial] |
| **复用 GPU 权重逐副本更新配置** | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![官方文档未列出支持][compare-undocumented] | ![官方文档未列出支持][compare-undocumented] |
| 模型目录 | ![支持][compare-supported] 400+ | ![支持][compare-supported] | ![部分支持或需集成][compare-partial] | ![部分支持或需集成][compare-partial] |
| 模型部署 Web UI | ![支持][compare-supported] | ![支持][compare-supported] | ![部分支持或需集成][compare-partial] | ![官方文档未列出支持][compare-undocumented] |
| 向量嵌入与重排 | ![支持][compare-supported] | ![支持][compare-supported] | ![支持][compare-supported] | ![支持][compare-supported] |
| 图像与视频生成 | ![支持][compare-supported] | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![支持][compare-supported] |
| 语音识别与合成 | ![支持][compare-supported] | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![部分支持或需集成][compare-partial] |
| 决策 API（选择／是否／评分） | ![支持][compare-supported] | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![支持][compare-supported] |
| 图生 3D 网格 | ![支持][compare-supported] | ![支持][compare-supported] | ![官方文档未列出支持][compare-undocumented] | ![官方文档未列出支持][compare-undocumented] |

![][compare-supported] 支持 · ![][compare-partial] 部分支持或需集成 · ![][compare-undocumented] 官方文档未列出支持

<details>
<summary>对比口径与来源</summary>

按开源版本的官方文档对比。具体引擎和硬件支持取决于模型。CUDA ↔ Metal 异构 P/D 需要兼容的模型和引擎组合。决策与 3D 两行按内置服务接口比较。Xinference 的决策模型、3D 模型及 Dynamo v1.7.0 的决策 API 均为实验性功能。

Xinference 支持不同引擎的副本在同一模型 ID 下同时提供服务。LocalAI 在同一模型名下配置有序的故障转移链，将请求发给第一个可用目标。KServe 和 Dynamo 可以在多个独立部署间路由。GPU 权重复用适用于受支持的 vLLM 和 SGLang 配置。

- **Xinference** · [模型目录](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [推理后端](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [分布式部署](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [CUDA 与 Metal 跨引擎 P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [新增副本指定引擎](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [逐副本更新配置](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [决策模型指南](https://inference.readthedocs.io/zh-cn/latest/models/model_abilities/decision.html) · [3D 模型指南](https://inference.readthedocs.io/zh-cn/latest/models/model_abilities/3d.html)
- **LocalAI** · [模型与部署能力](https://localai.io/docs/features/index.html) · [引擎与硬件](https://localai.io/docs/reference/index.print.html) · [分布式部署](https://localai.io/docs/features/distributed-mode/) · [模型别名与故障转移](https://localai.io/docs/features/model-failover/index.html) · [决策 API](https://localai.io/docs/api/decisions/) · [3D 生成](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [部署与硬件](https://kserve.github.io/website/docs/intro) · [内置生成式运行时](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Kubeflow 模型目录](https://www.kubeflow.org/docs/components/hub/installation/) · [Kubeflow Web UI](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [灰度发布](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [服务运行时](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [部署、硬件与引擎](https://docs.dynamo.nvidia.com/dynamo) · [部署配方](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [图像、视频与语音合成](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [嵌入与重排支持](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [多部署路由](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [决策 API（v1.7.0）](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## 近期更新

[查看 v5.1.0 发布说明](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>最近两个版本新增的内置模型（v5.0、v5.1）</summary>

- 内置支持 [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro): [#6531](https://github.com/xorbitsai/inference/pull/6531)
- 内置支持 [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214): [#6499](https://github.com/xorbitsai/inference/pull/6499)
- 内置支持 [MinerU2.5 Pro 2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B): [#6493](https://github.com/xorbitsai/inference/pull/6493)
- 内置支持 [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash): [#6483](https://github.com/xorbitsai/inference/pull/6483)
- 内置支持 [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B): [#6468](https://github.com/xorbitsai/inference/pull/6468)
- 内置支持 [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B): [#6446](https://github.com/xorbitsai/inference/pull/6446)
- 内置支持 Confucius4-R2T2 系列（[Safetensors](https://huggingface.co/netease-youdao/Confucius4-R2T2)、[GGUF](https://huggingface.co/netease-youdao/Confucius4-R2T2-GGUF)）: [#6437](https://github.com/xorbitsai/inference/pull/6437)
- 内置支持 VibeVoice-ASR-Streaming 系列（[1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B)、[7B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B)）: [#6435](https://github.com/xorbitsai/inference/pull/6435)
- 内置支持 WeMM-Embedding-Omni 系列（[0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B)、[3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B)、[5B](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B)、[9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B)、[35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)）: [#6432](https://github.com/xorbitsai/inference/pull/6432)
- 内置支持 [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev): [#6429](https://github.com/xorbitsai/inference/pull/6429)
- 内置支持 Cohere Transcribe 2 系列（[2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)、[2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)）: [#6411](https://github.com/xorbitsai/inference/pull/6411)
- 内置支持 ZooWork Instinct Reranker 系列（[0.8B](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b)、[2B](https://huggingface.co/srpone/zoowork-instinct-reranker-2b)、[4B](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)）: [#6373](https://github.com/xorbitsai/inference/pull/6373)
- 内置支持 Tencent Yuanbao Reranker v1.5 系列（[0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B)、[2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)）: [#6372](https://github.com/xorbitsai/inference/pull/6372)
- 内置支持 Ovis Embedding 系列（[Omni 3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B)、[VL 2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B)、[VL 9B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B)）: [#6371](https://github.com/xorbitsai/inference/pull/6371)
- 内置支持 Nemotron 3.5 Rerank 系列（[1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)、[1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4)、[8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4)）: [#6369](https://github.com/xorbitsai/inference/pull/6369)
- 内置支持 OpenEmbed 系列（[0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B)、[2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B)、[4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B)、[9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B)）: [#6362](https://github.com/xorbitsai/inference/pull/6362)
- 内置支持 [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B): [#6344](https://github.com/xorbitsai/inference/pull/6344)
- 内置支持 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): [#6323](https://github.com/xorbitsai/inference/pull/6323)
- 内置支持 [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8): [#6306](https://github.com/xorbitsai/inference/pull/6306)
- 内置支持 [Pixal3D](https://huggingface.co/TencentARC/Pixal3D): [#6288](https://github.com/xorbitsai/inference/pull/6288)
- 内置支持 [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer): [#6284](https://github.com/xorbitsai/inference/pull/6284)
- 内置支持 [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B): [#6269](https://github.com/xorbitsai/inference/pull/6269)
- 内置支持 D3 系列（[D3](https://huggingface.co/vllm-sr/d3)、[Edge](https://huggingface.co/vllm-sr/d3-edge)、[Flash](https://huggingface.co/vllm-sr/d3-flash)、[Lite](https://huggingface.co/vllm-sr/d3-lite)、[Mini](https://huggingface.co/vllm-sr/d3-mini)、[Nano](https://huggingface.co/vllm-sr/d3-nano)）: [#6262](https://github.com/xorbitsai/inference/pull/6262)
- 内置支持 [Clef Omni](https://huggingface.co/Cloudflare/clef-omni): [#6262](https://github.com/xorbitsai/inference/pull/6262)
- 内置支持 OCRia 系列（[OCRia-1](https://huggingface.co/llamaindex/OCRia-1)、[OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)）: [#6250](https://github.com/xorbitsai/inference/pull/6250)
- 内置支持 [Clef Flash](https://huggingface.co/Cloudflare/clef-flash): [#6246](https://github.com/xorbitsai/inference/pull/6246)
- 内置支持 [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1): [#6229](https://github.com/xorbitsai/inference/pull/6229)
- 内置支持 [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize): [#6221](https://github.com/xorbitsai/inference/pull/6221)
- 内置支持 FireRedASR2 系列（[AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED)、[LLM](https://huggingface.co/FireRedTeam/FireRedASR2-LLM)）: [#6219](https://github.com/xorbitsai/inference/pull/6219)
- 内置支持 [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design): [#6218](https://github.com/xorbitsai/inference/pull/6218)
- 内置支持 LightOnOCR-3 系列（[0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B)、[1B](https://huggingface.co/lightonai/LightOnOCR-3-1B)、[4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)）: [#6212](https://github.com/xorbitsai/inference/pull/6212)
- 内置支持 Hy-MT3 系列（[1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B)、[7B](https://huggingface.co/tencent/Hy-MT3-7B)、[30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)）: [#6211](https://github.com/xorbitsai/inference/pull/6211)
- 内置支持 Phai-M1 系列（[Dev](https://huggingface.co/PhaiModelLab/Phai-M1)、[Distilled](https://huggingface.co/PhaiModelLab/Phai-M1)）: [#6210](https://github.com/xorbitsai/inference/pull/6210)
- 内置支持 SenseNova-U1.6-8B-MoT 系列（[Base](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)、[Native](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native)、[GGUF](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)）: [#6209](https://github.com/xorbitsai/inference/pull/6209)
- 内置支持 LTX-2.5 系列（[Distilled](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)、[Dev](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)）: [#6202](https://github.com/xorbitsai/inference/pull/6202)
- 内置支持 [Oruk-Fourier-2B](https://huggingface.co/oruk/oruk-fourier-2b): [#6177](https://github.com/xorbitsai/inference/pull/6177)
- 内置支持 Nemotron 3.5 Embed 系列（[1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16)、[1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4)、[8B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16)、[8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4)）: [#6148](https://github.com/xorbitsai/inference/pull/6148), [#6368](https://github.com/xorbitsai/inference/pull/6368)

</details>

## 模型性能测试

在 **Performance Tests（性能测试）** 中选择一个运行中的聊天模型，设定想测试的并发数。对比吞吐、首 Token 延迟和每个输出 Token 的耗时，再决定怎么配服务。 [压测指南](https://inference.readthedocs.io/zh-cn/latest/user_guide/benchmarks.html)

![Web UI 的压测结果，展示不同并发下的吞吐和延迟](../assets/guide-benchmark-en.webp)

*图中数据来自本地 Qwen3.5-0.8B 的一次运行，实际表现取决于硬件、引擎和负载。*

## 使用 Xinference

| 你想做什么 | 从这里开始 |
| --- | --- |
| 在 Linux、macOS 或 Windows 上安装 | [一键安装](https://inference.readthedocs.io/zh-cn/latest/getting_started/installation.html#one-line-install) · [安装指南](https://inference.readthedocs.io/zh-cn/latest/getting_started/installation.html) |
| 部署到容器或 Kubernetes | [Docker](https://inference.readthedocs.io/zh-cn/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/zh-cn/latest/getting_started/using_kubernetes.html) |
| 注册自己的模型 | [自定义模型](https://inference.readthedocs.io/zh-cn/latest/models/custom.html) |
| 接入应用 | [OpenAI 兼容接口](https://inference.readthedocs.io/zh-cn/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**应用与开发框架** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.cn/zh-CN/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## 企业版与托管服务

### Xinference 企业版

Xinference 企业版面向生产环境，重点提供主备高可用、安全与权限治理、统一可观测能力，可部署在自有云或数据中心。

企业版包含 SaaS 版本，可作为较大规模部署的交付形态。

| 能力 | 开源版 | **企业版** |
| --- | :---: | :---: |
| **控制平面主备高可用与自动接管** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **角色与页面／API 权限统一管理** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **企业单点登录（SSO）与账号绑定** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **推理追踪与用量分析控制台** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **自动扩缩容（GPU 池／副本上下限）** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **多种数据库后端支持** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **兼容 OpenAI 的 Batch／Files API** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **微调任务与断点续训** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| 多引擎／异构硬件／分布式推理 | ![包含][compare-supported] | ![包含][compare-supported] |
| Web UI／CLI／OpenAI 兼容 API | ![包含][compare-supported] | ![包含][compare-supported] |
| 账号／API Key／OIDC 登录 | ![包含][compare-supported] | ![包含][compare-supported] |
| 指标／日志／审计／OpenTelemetry 导出 | ![包含][compare-supported] | ![包含][compare-supported] |
| 在线手动增减副本 | ![包含][compare-supported] | ![包含][compare-supported] |

![包含][compare-supported] 包含 · ![未包含][compare-undocumented] 未包含

<details>
<summary>对比口径与部署条件</summary>

按各版本内置能力对比。模型、引擎和硬件的适用范围取决于部署配置。

自动扩缩容适用于受支持的文本嵌入、重排、图像、视频和音频模型／引擎组合。需配置 GPU 资源、副本上下限和扩缩容阈值。当前策略使用自动调度，每个副本使用一张 GPU。

高可用采用主备候选节点，通过数据库租约选主并隔离失效控制者。接管时，健康 Worker 上受支持的模型进程可保持加载。需主动启用并配置共享数据库及负载均衡器或虚拟 IP；不会重放请求或恢复已故障的 Worker。

企业安全与权限治理包括集中管理的角色、页面／API 授权和 SSO 账号绑定。监控与追踪连接凭据加密保存，访问受权限控制。

统一可观测能力提供推理请求追踪界面，以及请求耗时、错误和模型返回的 Token 用量分析。需要配置受支持的监控与追踪集成。

微调需要在选定 Worker 上单独配置训练环境。支持的训练方法和硬件取决于部署。企业扩展需要商业许可证。

</details>

[查看开源版与企业版完整对比](https://inference.readthedocs.io/zh-cn/latest/enterprise.html) · [企业版官网](https://xinference.cn)

**商务咨询** · [企业版咨询表单](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [企业微信（扫码联系）](https://xinference.cn/images/WeCom.jpg)

### 托管推理服务

Xinference Model API 支持大语言模型、Embedding、OCR／文档解析和视频生成，无需自行部署和运维推理基础设施。以下服务的运营方和托管地区不同。

| 服务 | 运营方 | 托管地区 |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | 由 Xinference 团队自行运营。 | 澳大利亚 |
| [Tuas AI](https://tuas.ai) | 由 Tuas AI 运营和管理，powered by Xinference。 | 新加坡 |

Xinference Cloud 还提供托管的专属部署。请联系 Xinference 团队，讨论专属部署方案及其托管地区。

## 参与其中

| 平台 | 用途 |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | 报告问题、提交功能建议。 |
| [Discord](https://discord.gg/Xw9tszSkr5) | 提问并和其他 Xinference 用户交流。 |
| [微信社群](https://xinference.cn/images/WeCom.jpg) | 扫码添加微信小助手，加入社群。 |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | 加入群组，与其他 Xinference 用户交流。 |
| [X](https://x.com/Xinference_ai) | 关注项目动态和版本发布。 |
| [知乎](https://www.zhihu.com/org/xorbits) | 查看团队分享和项目进展。 |

## 引用

如果在研究中使用 Xinference，欢迎引用 [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)。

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

## 贡献者

感谢每一位参与建设 Xinference 的贡献者。欢迎添加模型、完善文档或修复一个 Bug，提交你的第一个 PR。 [查看贡献指南](https://inference.readthedocs.io/zh-cn/latest/development/contributing_codebase.html)。

[![Xinference 贡献者头像墙](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
