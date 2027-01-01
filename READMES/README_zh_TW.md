# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference（Xorbits Inference）是開放原始碼的分散式推論平台。**

從本機到分散式叢集，都能在異質硬體上部署和執行模型。Xinference 內建 400 多個模型，涵蓋語言、視覺、嵌入、重排序、影像、音訊、影片、決策模型（Decision，實驗性）、3D 生成（實驗性）與世界生成（實驗性）。也可註冊自己的模型，並透過 Flexible 類型執行傳統機器學習模型。使用 Web UI 管理部署，並透過相容 OpenAI 的 API、Python SDK 或 CLI 呼叫模型。

[快速入門](#快速入門) · [主要功能](#主要功能) · [平台比較](#平台比較) · [自行託管](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [文件](https://inference.readthedocs.io/en/latest/) · [模型目錄](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [版本紀錄](https://github.com/xorbitsai/inference/releases) · [企業版與託管服務](#企業版與託管服務)

[![GitHub 發行版本](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![PyPI 版本](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Docker 標籤](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Python 版本](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![Python CI](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Apache 2.0 授權](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![GitHub 星星數](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![GitHub Fork 數](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![貢獻者](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Docker 下載次數](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Discord 社群](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Telegram 社群](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![在 X 追蹤 Xinference](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**閱讀語言** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · **繁體中文** · [简体中文](./README_zh_CN.md)

## 快速入門

**Xinference 5.0 新增 AI 助理。** 一鍵安裝和搭配 AI 助理的 Docker Compose 部署會隨 Xinference 啟動 Xagent，並自動載入專用的 Qwen3.5 0.8B（Q4_K_M）模型。 [查看 5.0 新功能](https://inference.readthedocs.io/zh-tw/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. 啟動服務

下列 pip 範例只會啟動 Xinference。

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

開啟 [http://127.0.0.1:9997](http://127.0.0.1:9997)。首次使用時，以伺服器日誌中的設定權杖建立管理員帳號，再登入。 [初次設定](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. 部署聊天模型

在 **Launch Model（啟動模型）** 中搜尋 `qwen3.5` 並開啟部署表單。點選 **Recommend configuration（推薦配置）**，讓 Xinference 依據硬體填入建議設定。確認後點選 **Deploy（部署）**。

首次部署時，Xinference 會下載模型，並視需要安裝所選引擎的相依套件。

![套用建議設定後的完整 Qwen3.5 部署表單](../assets/guide-launch-recommend-auto.webp)

### 3. 送出第一個請求

在 **Running Models（執行中的模型）** 開啟已部署的模型，即可在 Web UI 試用。首個執行個體以 `qwen3.5` 作為模型 UID。若畫面顯示其他 UID，請將下方請求中的 `model` 換成該值。在 **API Key Management（API 金鑰管理）** 建立金鑰後，即可呼叫 API。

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

![Qwen3.5 聊天介面與完整回覆](../assets/guide-chat-en.webp)

## 主要功能

| 類別 | Xinference 支援的功能 |
| --- | --- |
| 模型目錄 | 內建 400 多個模型，涵蓋語言、視覺、嵌入、重排序、影像、音訊、影片、決策模型（Decision，實驗性）、3D 生成（實驗性）與世界生成（實驗性）。支援註冊自訂模型，包括透過 Flexible 類型執行的傳統機器學習模型。 [模型目錄](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| 引擎與硬體 | 大型語言模型可依支援情況使用 vLLM、SGLang、TRT-LLM、Transformers、llama.cpp、MLX 或 [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata)。CPU、GPU、Apple Silicon 與部分 MLU 組態的支援範圍依引擎而異。 Strata 可將 Qwen4-35B-A3B 的部分專家權重放到系統記憶體中，降低顯示記憶體需求。 [推論後端](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [MLU 支援](https://github.com/xorbitsai/inference/pull/3693) |
| 分散式推論 | 可從單機開始，加入 Worker 和模型副本，或讓大型模型透過支援的引擎跨 Worker 執行。相容的部署可在異質硬體上分離 Prefill 和 Decode。 [分散式推論](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D 分離](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| API 與工具 | 提供相容 OpenAI 和 Anthropic 的端點，依模型支援串流和工具呼叫。透過 Web UI、CLI 或 Python SDK 部署和管理模型。 [用戶端指南](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [工具呼叫](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| 效能與維運 | 在 Web UI 測試執行中聊天模型的效能。相容的部署可透過 Xavier 共用前綴快取、調整部分執行階段設定，並逐一重新載入副本。 [效能測試](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [執行階段設定](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| 多語言 | Web UI 支援英語、簡體中文、繁體中文、日語和韓語。README 提供十一種語言版本。 |

## 平台比較

| 功能 | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **單機啟動（無須 Kubernetes）** | ![支援][compare-supported] | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![支援][compare-supported] |
| **多節點推論** | ![支援][compare-supported] | ![支援][compare-supported] | ![支援][compare-supported] | ![支援][compare-supported] |
| **CPU / GPU / Apple Metal** | ![支援][compare-supported] | ![支援][compare-supported] | ![部分支援或需要整合][compare-partial] | ![部分支援或需要整合][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![支援][compare-supported] | ![支援][compare-supported] | ![部分支援或需要整合][compare-partial] | ![部分支援或需要整合][compare-partial] |
| **CUDA ↔ Metal 異質 P/D** | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![官方文件未列出支援][compare-undocumented] | ![官方文件未列出支援][compare-undocumented] |
| **同一模型 ID 混用不同引擎的副本** | ![支援][compare-supported] | ![部分支援或需要整合][compare-partial] | ![部分支援或需要整合][compare-partial] | ![部分支援或需要整合][compare-partial] |
| **重複使用 GPU 權重並逐一更新副本設定** | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![官方文件未列出支援][compare-undocumented] | ![官方文件未列出支援][compare-undocumented] |
| 模型目錄 | ![支援][compare-supported] 400+ | ![支援][compare-supported] | ![部分支援或需要整合][compare-partial] | ![部分支援或需要整合][compare-partial] |
| 模型部署 Web UI | ![支援][compare-supported] | ![支援][compare-supported] | ![部分支援或需要整合][compare-partial] | ![官方文件未列出支援][compare-undocumented] |
| 嵌入與重排序 | ![支援][compare-supported] | ![支援][compare-supported] | ![支援][compare-supported] | ![支援][compare-supported] |
| 影像與影片生成 | ![支援][compare-supported] | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![支援][compare-supported] |
| 語音辨識與合成 | ![支援][compare-supported] | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![部分支援或需要整合][compare-partial] |
| 決策 API（選擇／是否／評分） | ![支援][compare-supported] | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![支援][compare-supported] |
| 影像轉 3D 網格 | ![支援][compare-supported] | ![支援][compare-supported] | ![官方文件未列出支援][compare-undocumented] | ![官方文件未列出支援][compare-undocumented] |

![][compare-supported] 支援 · ![][compare-partial] 部分支援或需要整合 · ![][compare-undocumented] 官方文件未列出支援

<details>
<summary>比較範圍與來源</summary>

以開放原始碼版本的官方文件為準。引擎與硬體支援情況依模型而異。CUDA ↔ Metal 異質 P/D 需要相容的模型與引擎組合。決策與 3D 兩列依內建服務介面比較。Xinference 的決策模型、3D 模型及 Dynamo v1.7.0 的決策 API 均為實驗性功能。

Xinference 支援不同引擎的副本在同一模型 ID 下同時提供服務。LocalAI 在同一模型名稱下設定有順序的容錯移轉鏈，將請求送往第一個可用的目標。KServe 和 Dynamo 可在獨立部署之間路由。GPU 權重重複使用適用於支援的 vLLM 和 SGLang 組態。

- **Xinference** · [模型目錄](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [推論後端](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [分散式推論](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [CUDA 與 Metal 跨引擎 P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [為副本指定引擎](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [逐一更新副本設定](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [決策模型指南](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [3D 模型指南](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [模型與部署功能](https://localai.io/docs/features/index.html) · [引擎與硬體](https://localai.io/docs/reference/index.print.html) · [分散式模式](https://localai.io/docs/features/distributed-mode/) · [別名與容錯移轉](https://localai.io/docs/features/model-failover/index.html) · [決策 API](https://localai.io/docs/api/decisions/) · [3D 生成](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [部署與硬體](https://kserve.github.io/website/docs/intro) · [內建生成式執行環境](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Kubeflow 模型目錄](https://www.kubeflow.org/docs/components/hub/installation/) · [Kubeflow Web UI](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [漸進式部署](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [服務執行環境](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [部署、硬體與引擎](https://docs.dynamo.nvidia.com/dynamo) · [部署範例](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [影像、影片與語音生成](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [嵌入與重排序](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [跨部署路由](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [決策 API（v1.7.0）](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## 近期更新

[閱讀 v5.1.0 版本說明](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>最近兩個版本新增的內建模型（v5.0、v5.1）</summary>

- [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [#6531](https://github.com/xorbitsai/inference/pull/6531)
- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [#6499](https://github.com/xorbitsai/inference/pull/6499)
- [MinerU2.5 Pro 2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) · [#6493](https://github.com/xorbitsai/inference/pull/6493)
- [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) · [#6483](https://github.com/xorbitsai/inference/pull/6483)
- [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B) · [#6468](https://github.com/xorbitsai/inference/pull/6468)
- [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) · [#6446](https://github.com/xorbitsai/inference/pull/6446)
- Confucius4-R2T2（[Safetensors](https://huggingface.co/netease-youdao/Confucius4-R2T2)、[GGUF](https://huggingface.co/netease-youdao/Confucius4-R2T2-GGUF)） · [#6437](https://github.com/xorbitsai/inference/pull/6437)
- VibeVoice-ASR-Streaming（[1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B)、[7B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B)） · [#6435](https://github.com/xorbitsai/inference/pull/6435)
- WeMM-Embedding-Omni（[0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B)、[3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B)、[5B](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B)、[9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B)、[35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)） · [#6432](https://github.com/xorbitsai/inference/pull/6432)
- [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) · [#6429](https://github.com/xorbitsai/inference/pull/6429)
- Cohere Transcribe 2（[2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)、[2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)） · [#6411](https://github.com/xorbitsai/inference/pull/6411)
- ZooWork Instinct Reranker（[0.8B](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b)、[2B](https://huggingface.co/srpone/zoowork-instinct-reranker-2b)、[4B](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)） · [#6373](https://github.com/xorbitsai/inference/pull/6373)
- Tencent Yuanbao Reranker v1.5（[0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B)、[2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)） · [#6372](https://github.com/xorbitsai/inference/pull/6372)
- Ovis Embedding（[Omni 3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B)、[VL 2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B)、[VL 9B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B)） · [#6371](https://github.com/xorbitsai/inference/pull/6371)
- Nemotron 3.5 Rerank（[1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)、[1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4)、[8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4)） · [#6369](https://github.com/xorbitsai/inference/pull/6369)
- OpenEmbed（[0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B)、[2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B)、[4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B)、[9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B)） · [#6362](https://github.com/xorbitsai/inference/pull/6362)
- [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) · [#6344](https://github.com/xorbitsai/inference/pull/6344)
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [#6323](https://github.com/xorbitsai/inference/pull/6323)
- [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) · [#6306](https://github.com/xorbitsai/inference/pull/6306)
- [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) · [#6288](https://github.com/xorbitsai/inference/pull/6288)
- [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer) · [#6284](https://github.com/xorbitsai/inference/pull/6284)
- [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) · [#6269](https://github.com/xorbitsai/inference/pull/6269)
- D3（[D3](https://huggingface.co/vllm-sr/d3)、[Edge](https://huggingface.co/vllm-sr/d3-edge)、[Flash](https://huggingface.co/vllm-sr/d3-flash)、[Lite](https://huggingface.co/vllm-sr/d3-lite)、[Mini](https://huggingface.co/vllm-sr/d3-mini)、[Nano](https://huggingface.co/vllm-sr/d3-nano)） · [#6262](https://github.com/xorbitsai/inference/pull/6262)
- [Clef Omni](https://huggingface.co/Cloudflare/clef-omni) · [#6262](https://github.com/xorbitsai/inference/pull/6262)
- OCRia（[OCRia-1](https://huggingface.co/llamaindex/OCRia-1)、[OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)） · [#6250](https://github.com/xorbitsai/inference/pull/6250)
- [Clef Flash](https://huggingface.co/Cloudflare/clef-flash) · [#6246](https://github.com/xorbitsai/inference/pull/6246)
- [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) · [#6229](https://github.com/xorbitsai/inference/pull/6229)
- [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) · [#6221](https://github.com/xorbitsai/inference/pull/6221)
- FireRedASR2（[AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED)、[LLM](https://huggingface.co/FireRedTeam/FireRedASR2-LLM)） · [#6219](https://github.com/xorbitsai/inference/pull/6219)
- [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) · [#6218](https://github.com/xorbitsai/inference/pull/6218)
- LightOnOCR-3（[0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B)、[1B](https://huggingface.co/lightonai/LightOnOCR-3-1B)、[4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)） · [#6212](https://github.com/xorbitsai/inference/pull/6212)
- Hy-MT3（[1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B)、[7B](https://huggingface.co/tencent/Hy-MT3-7B)、[30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)） · [#6211](https://github.com/xorbitsai/inference/pull/6211)
- Phai-M1（[Dev](https://huggingface.co/PhaiModelLab/Phai-M1)、[Distilled](https://huggingface.co/PhaiModelLab/Phai-M1)） · [#6210](https://github.com/xorbitsai/inference/pull/6210)
- SenseNova-U1.6-8B-MoT（[Base](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)、[Native](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native)、[GGUF](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)） · [#6209](https://github.com/xorbitsai/inference/pull/6209)
- LTX-2.5（[Distilled](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)、[Dev](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)） · [#6202](https://github.com/xorbitsai/inference/pull/6202)
- [Oruk-Fourier-2B](https://huggingface.co/oruk/oruk-fourier-2b) · [#6177](https://github.com/xorbitsai/inference/pull/6177)
- Nemotron 3.5 Embed（[1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16)、[1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4)、[8B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16)、[8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4)） · [#6148](https://github.com/xorbitsai/inference/pull/6148), [#6368](https://github.com/xorbitsai/inference/pull/6368)

</details>

## 模型效能測試

開啟 **Performance Tests（效能測試）**，選擇執行中的聊天模型，設定要測試的並行程度。比較吞吐量、首 Token 延遲與每個輸出 Token 的耗時，再選擇服務組態。 [效能測試指南](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![比較不同並行程度的吞吐量與延遲圖表](../assets/guide-benchmark-en.webp)

*圖中資料來自本機執行 Qwen3.5-0.8B 的一次測試。實際效能取決於硬體、引擎與負載。*

## 使用 Xinference

| 你想做什麼 | 從這裡開始 |
| --- | --- |
| 在 Linux、macOS 或 Windows 上安裝 | [單一指令安裝](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [安裝指南](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| 在容器或 Kubernetes 中執行 | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| 註冊自己的模型 | [自訂模型](https://inference.readthedocs.io/en/latest/models/custom.html) |
| 串接應用程式 | [相容 OpenAI 的 API](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**應用程式與開發框架** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## 企業版與託管服務

### Xinference Enterprise

Xinference 企業版面向正式營運環境，重點提供主備高可用性、安全與權限治理、統一可觀測能力，可部署於自有雲端或資料中心。

企業版包含 SaaS 版本，可作為較大規模部署的交付形態。

| 能力 | 開源版 | **企業版** |
| --- | :---: | :---: |
| **控制平面主備高可用性與自動接管** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **角色與頁面／API 權限統一管理** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **企業單一登入（SSO）與帳號綁定** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **推論追蹤與用量分析主控台** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **自動擴縮容（GPU 池／副本上下限）** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **多種資料庫後端支援** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **相容 OpenAI 的 Batch／Files API** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| **微調工作與檢查點續訓** | ![未包含][compare-undocumented] | ![包含][compare-supported] |
| 多引擎／異質硬體／分散式推論 | ![包含][compare-supported] | ![包含][compare-supported] |
| Web UI／CLI／OpenAI 相容 API | ![包含][compare-supported] | ![包含][compare-supported] |
| 帳號／API Key／OIDC 登入 | ![包含][compare-supported] | ![包含][compare-supported] |
| 指標／日誌／稽核／OpenTelemetry 匯出 | ![包含][compare-supported] | ![包含][compare-supported] |
| 線上手動增減副本 | ![包含][compare-supported] | ![包含][compare-supported] |

![包含][compare-supported] 包含 · ![未包含][compare-undocumented] 未包含

<details>
<summary>比較範圍與部署條件</summary>

依各版本內建能力比較。模型、引擎與硬體的適用範圍取決於部署設定。

自動擴縮容適用於受支援的嵌入、重排序、影像、影片及音訊模型／引擎組合。須設定 GPU 資源、副本上下限及擴縮容閾值。目前策略使用自動排程，每個副本使用一張 GPU。

高可用性採用主備候選節點，透過資料庫租約選主並隔離失效控制者。接管時，健康 Worker 上受支援的模型程序可維持載入狀態。須主動啟用，並設定共用資料庫及負載平衡器或虛擬 IP；不會重播請求或復原故障的 Worker。

企業安全與權限治理包括集中管理的角色、頁面／API 授權及 SSO 帳號綁定。監控與追蹤連線憑證加密儲存，存取受權限控制。

統一可觀測能力提供推論請求追蹤介面，以及請求耗時、錯誤與模型回報的 Token 用量分析。須設定受支援的監控與追蹤整合。

微調需要在選定的 Worker 上另行設定訓練環境。支援的訓練方法與硬體取決於部署。企業擴充功能需要商業授權。

</details>

[查看開源版與企業版完整比較](https://inference.readthedocs.io/zh-tw/latest/enterprise.html) · [企業版總覽](https://xinference.co/enterprise.html)

**商務洽詢** · [企業版諮詢表單](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### 託管推論服務

Xinference Model API 支援大型語言模型、Embedding、OCR／文件解析和影片生成，無需自行部署與維運推理基礎設施。以下服務的營運方與託管地區各不相同。

| 服務 | 營運方 | 託管地區 |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | 由 Xinference 團隊自行營運。 | 澳洲 |
| [Tuas AI](https://tuas.ai) | 由 Tuas AI 營運與管理，powered by Xinference。 | 新加坡 |

Xinference Cloud 也提供託管的專屬部署。請聯絡 Xinference 團隊，討論專屬部署方案及其託管地區。

## 參與專案

| 平台 | 用途 |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | 回報問題並提出功能建議。 |
| [Discord](https://discord.gg/Xw9tszSkr5) | 提問並和其他使用者交流。 |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | 加入 Xinference 社群討論。 |
| [X](https://x.com/Xinference_ai) | 追蹤專案消息與版本發布。 |

## 引用

若在研究中使用 Xinference，請引用 [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

## 貢獻者

感謝每位參與 Xinference 開發的人。歡迎提交第一個 Pull Request，新增模型、改進文件或修正問題。 [貢獻指南](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Xinference 貢獻者頭像牆](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
