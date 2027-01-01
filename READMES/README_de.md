# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference) ist eine quelloffene Plattform für verteilte Inferenz.**

Modelle lassen sich auf heterogener Hardware bereitstellen und ausführen, vom einzelnen Rechner bis zum verteilten Cluster. Xinference enthält über 400 integrierte Modelle für Sprache, Bildverständnis, Embeddings, Reranking, Bild, Audio, Video, Entscheidungsmodelle (experimentell), 3D-Generierung (experimentell) und Weltgenerierung (experimentell). Registrieren Sie eigene Modelle, auch für klassisches maschinelles Lernen über den Typ Flexible. Verwalten Sie Bereitstellungen in der Weboberfläche und greifen Sie über OpenAI-kompatible APIs, das Python-SDK oder die CLI auf Modelle zu.

[Schnellstart](#schnellstart) · [Funktionen](#funktionen) · [Plattformvergleich](#plattformvergleich) · [Selbst hosten](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Dokumentation](https://inference.readthedocs.io/en/latest/) · [Modellkatalog](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Releases](https://github.com/xorbitsai/inference/releases) · [Enterprise und gehostete Dienste](#enterprise-und-gehostete-dienste)

[![GitHub-Release](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![PyPI-Version](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Docker-Tag](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Python-Versionen](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![Python-CI](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Apache-2.0-Lizenz](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![GitHub-Sterne](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![GitHub-Forks](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Mitwirkende](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Docker-Downloads](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Discord-Community](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Telegram-Community](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Xinference auf X folgen](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Sprachen** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · **Deutsch** · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## Schnellstart

**Neu in Xinference 5.0.** Das Installationsskript und Docker Compose mit KI-Assistent starten Xagent zusammen mit Xinference und laden automatisch ein eigenes Modell für den Assistenten, Qwen3.5 0.8B (Q4_K_M). [Neuerungen in 5.0](https://inference.readthedocs.io/de/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Server starten

Das folgende pip-Beispiel startet Xinference als eigenständigen Server.

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

Öffnen Sie [http://127.0.0.1:9997](http://127.0.0.1:9997). Bei einer neuen Instanz erstellen Sie mit dem Setup-Token aus dem Serverprotokoll ein Administratorkonto und melden sich an. [Ersteinrichtung](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Chatmodell bereitstellen

Suchen Sie unter **Launch Model** nach `qwen3.5` und öffnen Sie das Bereitstellungsformular. Klicken Sie auf **Recommend configuration**, um Einstellungen für Ihre Hardware zu erhalten. Prüfen Sie den Vorschlag und klicken Sie auf **Deploy**.

Beim ersten Start lädt Xinference das Modell herunter und installiert die benötigten Abhängigkeiten der Engine.

![Vollständiges Bereitstellungsformular für Qwen3.5 nach Übernahme der empfohlenen Konfiguration](../assets/guide-launch-recommend-auto.webp)

### 3. Erste Anfrage senden

Öffnen Sie das Modell unter **Running Models**, um eine Anfrage in der Weboberfläche zu testen. Die erste Instanz verwendet `qwen3.5` als Modell-UID. Falls eine andere UID angezeigt wird, tragen Sie diese unten unter `model` ein. Erstellen Sie unter **API Key Management** einen Schlüssel für den API-Aufruf.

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

![Chatoberfläche mit einer fertigen Antwort von Qwen3.5](../assets/guide-chat-en.webp)

## Funktionen

| Bereich | Funktionsumfang von Xinference |
| --- | --- |
| Modellkatalog | Über 400 integrierte Modelle für Sprache, Bildverständnis, Embeddings, Reranking, Bild, Audio, Video, Entscheidungsmodelle (experimentell), 3D-Generierung (experimentell) und Weltgenerierung (experimentell). Registrieren Sie eigene Modelle, auch für klassisches ML über den Typ Flexible. [Modellkatalog](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Engines und Hardware | Je nach LLM können Sie vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX oder [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata) wählen. Unterstützung für CPUs, GPUs, Apple Silicon und ausgewählte MLU-Konfigurationen hängt von der Engine ab. Strata kann einen Teil der Expertengewichte von Qwen4-35B-A3B in den Arbeitsspeicher auslagern. [Inferenz-Backends](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [MLU-Unterstützung](https://github.com/xorbitsai/inference/pull/3693) |
| Verteilte Inferenz | Nutzen Sie einen einzelnen Rechner, fügen Sie Worker und Replikate hinzu oder verteilen Sie ein großes Modell mit einer geeigneten Engine über mehrere Worker. Kompatible Bereitstellungen trennen Prefill und Decode auf heterogener Hardware. [Verteilte Inferenz](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D-Trennung](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| APIs und Werkzeuge | OpenAI- und Anthropic-kompatible Endpunkte mit Streaming und Tool-Aufrufen, soweit unterstützt. Stellen Sie Modelle über Weboberfläche, CLI oder Python-SDK bereit und verwalten Sie sie dort. [Client-Dokumentation](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Tool-Aufrufe](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Leistung und Betrieb | Testen Sie laufende Chatmodelle in der Weboberfläche. Bei unterstützten Konfigurationen können Replikate über Xavier Präfix-Caches teilen, ausgewählte Laufzeitparameter ändern und einzeln neu geladen werden. [Leistungstests](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Laufzeitkonfiguration](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Sprachen | Die Weboberfläche ist auf Englisch, vereinfachtem Chinesisch, traditionellem Chinesisch, Japanisch und Koreanisch verfügbar. Das README gibt es in elf Sprachen. |

## Plattformvergleich

| Funktion | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Einzelbetrieb ohne Kubernetes** | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Unterstützt][compare-supported] |
| **Inferenz über mehrere Knoten** | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Teilweise oder per Integration][compare-partial] | ![Teilweise oder per Integration][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Teilweise oder per Integration][compare-partial] | ![Teilweise oder per Integration][compare-partial] |
| **Prefill und Decode über CUDA und Metal** | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Keine dokumentierte Unterstützung][compare-undocumented] |
| **Unterschiedliche Engines unter derselben Modell-ID** | ![Unterstützt][compare-supported] | ![Teilweise oder per Integration][compare-partial] | ![Teilweise oder per Integration][compare-partial] | ![Teilweise oder per Integration][compare-partial] |
| **Schrittweise Neukonfiguration mit Wiederverwendung der GPU-Gewichte** | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Keine dokumentierte Unterstützung][compare-undocumented] |
| Modellkatalog | ![Unterstützt][compare-supported] 400+ | ![Unterstützt][compare-supported] | ![Teilweise oder per Integration][compare-partial] | ![Teilweise oder per Integration][compare-partial] |
| Modellbereitstellung per Weboberfläche | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Teilweise oder per Integration][compare-partial] | ![Keine dokumentierte Unterstützung][compare-undocumented] |
| Embeddings und Reranking | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] |
| Bild- und Videogenerierung | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Unterstützt][compare-supported] |
| Spracherkennung und Sprachsynthese | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Teilweise oder per Integration][compare-partial] |
| Entscheidungs-APIs (Auswahl / Ja-Nein / Bewertung) | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Unterstützt][compare-supported] |
| 3D-Mesh aus einem Bild | ![Unterstützt][compare-supported] | ![Unterstützt][compare-supported] | ![Keine dokumentierte Unterstützung][compare-undocumented] | ![Keine dokumentierte Unterstützung][compare-undocumented] |

![][compare-supported] Unterstützt · ![][compare-partial] Teilweise oder per Integration · ![][compare-undocumented] Keine dokumentierte Unterstützung

<details>
<summary>Umfang und Quellen</summary>

Der Vergleich stützt sich auf die dokumentierten Funktionen der Open-Source-Releases. Die Unterstützung von Engines und Hardware variiert je nach Modell. Prefill und Decode über CUDA und Metal setzen ein kompatibles Modell und ein geeignetes Engine-Paar voraus. Die Zeilen zu Entscheidungen und 3D beziehen sich auf integrierte Serving-APIs. Die Entscheidungs- und 3D-Modelle von Xinference sowie die Entscheidungs-APIs von Dynamo v1.7.0 sind experimentell.

Xinference kann Replikate mit verschiedenen Engines gleichzeitig unter derselben Modell-ID betreiben. LocalAI verwendet unter einem Modellnamen eine geordnete Ausweichkette und leitet Anfragen an das erste verfügbare Ziel weiter. KServe und Dynamo können Anfragen über getrennte Bereitstellungen verteilen. Die Wiederverwendung von GPU-Gewichten gilt für kompatible vLLM- und SGLang-Konfigurationen.

- **Xinference** · [Modellkatalog](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Backends](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Verteilte Inferenz](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D über CUDA und Metal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Engine-Wahl für Replikate](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Schrittweise Neukonfiguration](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Anleitung zu Entscheidungsmodellen](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [3D-Anleitung](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Modelle und Bereitstellung](https://localai.io/docs/features/index.html) · [Engines und Hardware](https://localai.io/docs/reference/index.print.html) · [Verteilter Betrieb](https://localai.io/docs/features/distributed-mode/) · [Aliasse und Ausweichmodelle](https://localai.io/docs/features/model-failover/index.html) · [Entscheidungs-API](https://localai.io/docs/api/decisions/) · [3D-Generierung](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Bereitstellung und Hardware](https://kserve.github.io/website/docs/intro) · [Integrierte generative Laufzeiten](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Kubeflow-Modellkatalog](https://www.kubeflow.org/docs/components/hub/installation/) · [Kubeflow-Weboberfläche](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Canary-Bereitstellungen](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Serving-Laufzeiten](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Bereitstellung, Hardware und Engines](https://docs.dynamo.nvidia.com/dynamo) · [Bereitstellungsvorlagen](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Bild-, Video- und Sprachgenerierung](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embeddings und Reranking](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Routing über Bereitstellungen](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [Entscheidungs-APIs (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## Neuerungen

[Versionshinweise zu v5.1.0](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Neue integrierte Modelle der letzten beiden Releases (v5.0 und v5.1)</summary>

- [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [#6531](https://github.com/xorbitsai/inference/pull/6531)
- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [#6499](https://github.com/xorbitsai/inference/pull/6499)
- [MinerU2.5 Pro 2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) · [#6493](https://github.com/xorbitsai/inference/pull/6493)
- [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) · [#6483](https://github.com/xorbitsai/inference/pull/6483)
- [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B) · [#6468](https://github.com/xorbitsai/inference/pull/6468)
- [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) · [#6446](https://github.com/xorbitsai/inference/pull/6446)
- Confucius4-R2T2 ([Safetensors](https://huggingface.co/netease-youdao/Confucius4-R2T2), [GGUF](https://huggingface.co/netease-youdao/Confucius4-R2T2-GGUF)) · [#6437](https://github.com/xorbitsai/inference/pull/6437)
- VibeVoice-ASR-Streaming ([1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B), [7B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B)) · [#6435](https://github.com/xorbitsai/inference/pull/6435)
- WeMM-Embedding-Omni ([0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B), [3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B), [5B](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B), [9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B), [35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)) · [#6432](https://github.com/xorbitsai/inference/pull/6432)
- [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) · [#6429](https://github.com/xorbitsai/inference/pull/6429)
- Cohere Transcribe 2 ([2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)) · [#6411](https://github.com/xorbitsai/inference/pull/6411)
- ZooWork Instinct Reranker ([0.8B](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b), [2B](https://huggingface.co/srpone/zoowork-instinct-reranker-2b), [4B](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)) · [#6373](https://github.com/xorbitsai/inference/pull/6373)
- Tencent Yuanbao Reranker v1.5 ([0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B), [2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)) · [#6372](https://github.com/xorbitsai/inference/pull/6372)
- Ovis Embedding ([Omni 3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B), [VL 2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B), [VL 9B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B)) · [#6371](https://github.com/xorbitsai/inference/pull/6371)
- Nemotron 3.5 Rerank ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4)) · [#6369](https://github.com/xorbitsai/inference/pull/6369)
- OpenEmbed ([0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B), [2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B), [4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B), [9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B)) · [#6362](https://github.com/xorbitsai/inference/pull/6362)
- [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) · [#6344](https://github.com/xorbitsai/inference/pull/6344)
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [#6323](https://github.com/xorbitsai/inference/pull/6323)
- [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) · [#6306](https://github.com/xorbitsai/inference/pull/6306)
- [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) · [#6288](https://github.com/xorbitsai/inference/pull/6288)
- [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer) · [#6284](https://github.com/xorbitsai/inference/pull/6284)
- [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) · [#6269](https://github.com/xorbitsai/inference/pull/6269)
- D3 ([D3](https://huggingface.co/vllm-sr/d3), [Edge](https://huggingface.co/vllm-sr/d3-edge), [Flash](https://huggingface.co/vllm-sr/d3-flash), [Lite](https://huggingface.co/vllm-sr/d3-lite), [Mini](https://huggingface.co/vllm-sr/d3-mini), [Nano](https://huggingface.co/vllm-sr/d3-nano)) · [#6262](https://github.com/xorbitsai/inference/pull/6262)
- [Clef Omni](https://huggingface.co/Cloudflare/clef-omni) · [#6262](https://github.com/xorbitsai/inference/pull/6262)
- OCRia ([OCRia-1](https://huggingface.co/llamaindex/OCRia-1), [OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)) · [#6250](https://github.com/xorbitsai/inference/pull/6250)
- [Clef Flash](https://huggingface.co/Cloudflare/clef-flash) · [#6246](https://github.com/xorbitsai/inference/pull/6246)
- [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) · [#6229](https://github.com/xorbitsai/inference/pull/6229)
- [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) · [#6221](https://github.com/xorbitsai/inference/pull/6221)
- FireRedASR2 ([AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED), [LLM](https://huggingface.co/FireRedTeam/FireRedASR2-LLM)) · [#6219](https://github.com/xorbitsai/inference/pull/6219)
- [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) · [#6218](https://github.com/xorbitsai/inference/pull/6218)
- LightOnOCR-3 ([0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B), [1B](https://huggingface.co/lightonai/LightOnOCR-3-1B), [4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)) · [#6212](https://github.com/xorbitsai/inference/pull/6212)
- Hy-MT3 ([1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B), [7B](https://huggingface.co/tencent/Hy-MT3-7B), [30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)) · [#6211](https://github.com/xorbitsai/inference/pull/6211)
- Phai-M1 ([Dev](https://huggingface.co/PhaiModelLab/Phai-M1), [Distilled](https://huggingface.co/PhaiModelLab/Phai-M1)) · [#6210](https://github.com/xorbitsai/inference/pull/6210)
- SenseNova-U1.6-8B-MoT ([Base](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [Native](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native), [GGUF](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)) · [#6209](https://github.com/xorbitsai/inference/pull/6209)
- LTX-2.5 ([Distilled](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), [Dev](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)) · [#6202](https://github.com/xorbitsai/inference/pull/6202)
- [Oruk-Fourier-2B](https://huggingface.co/oruk/oruk-fourier-2b) · [#6177](https://github.com/xorbitsai/inference/pull/6177)
- Nemotron 3.5 Embed ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4), [8B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4)) · [#6148](https://github.com/xorbitsai/inference/pull/6148), [#6368](https://github.com/xorbitsai/inference/pull/6368)

</details>

## Leistungstests

Öffnen Sie **Performance Tests**, wählen Sie ein laufendes Chatmodell und legen Sie fest, wie viele Anfragen gleichzeitig getestet werden sollen. Vergleichen Sie Durchsatz, Zeit bis zum ersten Token und Zeit je Ausgabetoken. [Anleitung zu Leistungstests](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Durchsatz und Latenz bei unterschiedlich vielen gleichzeitigen Anfragen](../assets/guide-benchmark-en.webp)

*Beispiel eines lokalen Laufs mit Qwen3.5-0.8B. Die Leistung hängt von Hardware, Engine und Auslastung ab.*

## Xinference verwenden

| Vorhaben | Einstieg |
| --- | --- |
| Unter Linux, macOS oder Windows installieren | [Installation mit einem Befehl](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Installationsanleitung](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Im Container oder auf Kubernetes ausführen | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Ein eigenes Modell registrieren | [Benutzerdefinierte Modelle](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Eine Anwendung anbinden | [OpenAI-kompatible APIs](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Anwendungen und Frameworks** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise und gehostete Dienste

### Xinference Enterprise

Xinference Enterprise ergänzt die Open-Source-Inferenzplattform um Active/Standby-Hochverfügbarkeit, zentrale Sicherheits- und Zugriffsverwaltung sowie integrierte Observability. Die Bereitstellung erfolgt in Ihrer eigenen Cloud oder Ihrem Rechenzentrum.

Enterprise umfasst die SaaS-Edition als Bereitstellungsoption für größere Installationen.

| Funktion | Open Source | **Enterprise** |
| --- | :---: | :---: |
| **Active/Standby-Steuerungsebene mit automatischem Failover** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **Zentrale Rollen und Seiten-/API-Berechtigungen** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **Unternehmens-SSO und Kontoverknüpfung** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **Konsole für Inferenz-Traces und Nutzungsanalysen** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **Autoscaling mit GPU-Pools und Replikagrenzen** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **Unterstützung mehrerer Datenbank-Backends** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **OpenAI-kompatible Batch-/Files-APIs** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| **Fine-Tuning-Jobs und Checkpoint-Fortsetzung** | ![Nicht enthalten][compare-undocumented] | ![Enthalten][compare-supported] |
| Mehrere Engines, heterogene Hardware und verteilte Inferenz | ![Enthalten][compare-supported] | ![Enthalten][compare-supported] |
| Web UI / CLI / OpenAI-kompatible APIs | ![Enthalten][compare-supported] | ![Enthalten][compare-supported] |
| Konten / API-Schlüssel / OIDC-Anmeldung | ![Enthalten][compare-supported] | ![Enthalten][compare-supported] |
| Metriken / Logs / Audit / OpenTelemetry-Export | ![Enthalten][compare-supported] | ![Enthalten][compare-supported] |
| Manuelle Replikaskalierung im laufenden Betrieb | ![Enthalten][compare-supported] | ![Enthalten][compare-supported] |

![Enthalten][compare-supported] Enthalten · ![Nicht enthalten][compare-undocumented] Nicht enthalten

<details>
<summary>Vergleichsumfang und Bereitstellungsbedingungen</summary>

Verglichen werden die integrierten Funktionen der Editionen. Verfügbare Modelle, Engines und Hardware hängen von der Bereitstellung ab.

Autoscaling ist für unterstützte Modell-/Engine-Kombinationen für Embeddings, Reranking, Bild, Video und Audio verfügbar. Konfigurieren Sie GPU-Ressourcen, Replikagrenzen und Skalierungsschwellen. Die aktuelle Richtlinie nutzt automatische Platzierung und eine GPU pro Replikat.

Hochverfügbarkeit nutzt Active/Standby-Kandidaten mit datenbankgestützter Leader-Wahl und Fencing. Unterstützte laufende Modelle auf intakten Workern können während der Übernahme geladen bleiben. Aktivieren Sie die Funktion mit einer gemeinsamen Datenbank und einem Load Balancer oder einer virtuellen IP. Anfragen werden nicht wiederholt und ausgefallene Worker nicht wiederhergestellt.

Die Enterprise-Sicherheits- und Zugriffsverwaltung kombiniert zentral verwaltete Rollen, Seiten-/API-Berechtigungen und SSO-Kontoverknüpfungen. Zugangsdaten für Monitoring- und Tracing-Verbindungen werden verschlüsselt gespeichert; Zugriffe werden auf Berechtigungen geprüft.

Integrierte Observability ergänzt einen Inferenz-Trace-Browser und Dashboards für Anfragelatenz, Fehler und gemeldeten Tokenverbrauch. Konfigurieren Sie die unterstützten Monitoring- und Tracing-Integrationen, um diese Ansichten zu nutzen.

Fine-Tuning erfordert eine separat konfigurierte Trainingsumgebung auf ausgewählten Workern. Unterstützte Trainingsmethoden und Hardware hängen von der Bereitstellung ab. Enterprise-Erweiterungen erfordern eine kommerzielle Lizenz.

</details>

[Community und Enterprise im Detail](https://inference.readthedocs.io/de/latest/enterprise.html) · [Enterprise-Übersicht](https://xinference.co/enterprise.html)

**Geschäftliche Anfragen** · [Enterprise-Anfrageformular](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Gehostete Inferenzdienste

Nutzen Sie die Xinference Model API für LLMs, Embeddings, OCR/Dokumentenanalyse und Videogenerierung, ohne eigene Inferenzinfrastruktur zu betreiben. Die folgenden Dienste haben unterschiedliche Betreiber und Hosting-Standorte.

| Dienst | Betreiber | Hosting-Standort |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Vom Xinference-Team betrieben. | Australien |
| [Tuas AI](https://tuas.ai) | Von Tuas AI betrieben und verwaltet, powered by Xinference. | Singapur |

Xinference Cloud bietet auch verwaltete dedizierte Bereitstellungen. Besprechen Sie eine dedizierte Bereitstellung und deren Hosting-Standort mit dem Xinference-Team.

## Mitmachen

| Plattform | Zweck |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Fehler melden und Funktionen vorschlagen. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Fragen stellen und sich mit anderen Nutzern austauschen. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Mit der Xinference-Community chatten. |
| [X](https://x.com/Xinference_ai) | Neuigkeiten und Releases verfolgen. |

## Zitieren

Wenn Sie Xinference für Ihre Forschung verwenden, zitieren Sie bitte [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

## Mitwirkende

Vielen Dank an alle, die zu Xinference beitragen. Öffnen Sie Ihren ersten Pull Request, um ein Modell hinzuzufügen, die Dokumentation zu verbessern oder einen Fehler zu beheben. [Leitfaden für Beiträge](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Avatare der Mitwirkenden an Xinference](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
