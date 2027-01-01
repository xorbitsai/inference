# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference) è una piattaforma open source per l’inferenza distribuita.**

Distribuisci ed esegui modelli su hardware eterogeneo, da una macchina locale a un cluster distribuito. Xinference include più di 400 modelli integrati per linguaggio, visione, embedding, reranking, immagini, audio, video, modelli decisionali (sperimentali), generazione 3D (sperimentale) e generazione di mondi (sperimentale). Registra modelli personalizzati, anche di machine learning tradizionale tramite il tipo Flexible. Gestisci le distribuzioni dall’interfaccia web e usa i modelli tramite API compatibili con OpenAI, SDK Python o CLI.

[Avvio rapido](#avvio-rapido) · [Funzionalità principali](#funzionalità-principali) · [Confronto tra piattaforme](#confronto-tra-piattaforme) · [Self-hosting](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Documentazione](https://inference.readthedocs.io/en/latest/) · [Catalogo dei modelli](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Versioni](https://github.com/xorbitsai/inference/releases) · [Enterprise e servizi ospitati](#enterprise-e-servizi-ospitati)

[![Versione GitHub](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![Versione PyPI](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Tag Docker](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Versioni di Python](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![CI Python](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Licenza Apache 2.0](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![Stelle GitHub](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![Fork GitHub](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Collaboratori](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Download Docker](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Comunità Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Comunità Telegram](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Segui Xinference su X](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Lingue** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · **Italiano** · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## Avvio rapido

**Novità di Xinference 5.0.** Il programma di installazione a comando singolo e Docker Compose con l’assistente IA avviano Xagent insieme a Xinference e caricano automaticamente un modello Qwen3.5 0.8B (Q4_K_M) dedicato all’assistente. [Novità della versione 5.0](https://inference.readthedocs.io/it/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Avviare il server

Il seguente esempio con pip avvia Xinference come server autonomo.

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

Apri [http://127.0.0.1:9997](http://127.0.0.1:9997). Su una nuova istanza, usa il token di configurazione mostrato nei log del server per creare un account amministratore. Poi accedi. [Configurazione iniziale](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Distribuire un modello di chat

In **Launch Model**, cerca `qwen3.5` e apri il modulo di distribuzione. Seleziona **Recommend configuration** per ottenere impostazioni adatte al tuo hardware. Controllale e fai clic su **Deploy**.

Al primo avvio, Xinference scarica il modello e installa le dipendenze necessarie per il motore.

![Modulo di distribuzione completo di Qwen3.5 con la configurazione consigliata](../assets/guide-launch-recommend-auto.webp)

### 3. Inviare la prima richiesta

Apri il modello distribuito in **Running Models** per provarlo nell’interfaccia web. La prima istanza usa `qwen3.5` come UID del modello. Se l’istanza mostra un UID diverso, usalo nel campo `model` della richiesta. Crea una chiave in **API Key Management** per chiamare l’API.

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

![Interfaccia di chat di Qwen3.5 con una risposta completa](../assets/guide-chat-en.webp)

## Funzionalità principali

| Area | Funzionalità di Xinference |
| --- | --- |
| Catalogo dei modelli | Più di 400 modelli integrati per linguaggio, visione, embedding, reranking, immagini, audio, video, modelli decisionali (sperimentali), generazione 3D (sperimentale) e generazione di mondi (sperimentale). Registra modelli personalizzati, anche di machine learning tradizionale tramite il tipo Flexible. [Catalogo dei modelli](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Motori e hardware | A seconda del modello, scegli vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX o [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata). Il supporto per CPU, GPU, Apple Silicon e alcune configurazioni MLU dipende dal motore. Strata può trasferire parte dei pesi degli esperti di Qwen4-35B-A3B nella RAM di sistema. [Backend di inferenza](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Supporto MLU](https://github.com/xorbitsai/inference/pull/3693) |
| Inferenza distribuita | Usa una sola macchina, aggiungi worker e repliche oppure esegui un modello di grandi dimensioni su più worker con un motore compatibile. Le configurazioni compatibili separano prefill e decodifica su hardware eterogeneo. [Inferenza distribuita](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Separazione P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| API e strumenti | Endpoint compatibili con OpenAI e Anthropic, con streaming e chiamate a strumenti dove supportati. Distribuisci e gestisci i modelli tramite interfaccia web, CLI o SDK Python. [Guida al client](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Chiamate a strumenti](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Prestazioni e gestione | Esegui benchmark dei modelli di chat attivi nell’interfaccia web. Le configurazioni compatibili consentono di condividere la cache dei prefissi con Xavier, modificare alcuni parametri in esecuzione e ricaricare le repliche una alla volta. [Test delle prestazioni](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Configurazione in esecuzione](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Lingue | L’interfaccia web è disponibile in inglese, cinese semplificato, cinese tradizionale, giapponese e coreano. Il README è disponibile in undici lingue. |

## Confronto tra piattaforme

| Funzionalità | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Esecuzione autonoma senza Kubernetes** | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Supportato][compare-supported] |
| **Inferenza su più nodi** | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supportato][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Parziale o tramite integrazione][compare-partial] | ![Parziale o tramite integrazione][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Parziale o tramite integrazione][compare-partial] | ![Parziale o tramite integrazione][compare-partial] |
| **Prefill e decodifica tra CUDA e Metal** | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Supporto non documentato][compare-undocumented] | ![Supporto non documentato][compare-undocumented] |
| **Motori diversi per lo stesso ID modello** | ![Supportato][compare-supported] | ![Parziale o tramite integrazione][compare-partial] | ![Parziale o tramite integrazione][compare-partial] | ![Parziale o tramite integrazione][compare-partial] |
| **Riconfigurazione progressiva con riutilizzo dei pesi in GPU** | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Supporto non documentato][compare-undocumented] | ![Supporto non documentato][compare-undocumented] |
| Catalogo dei modelli | ![Supportato][compare-supported] 400+ | ![Supportato][compare-supported] | ![Parziale o tramite integrazione][compare-partial] | ![Parziale o tramite integrazione][compare-partial] |
| Distribuzione dei modelli tramite interfaccia web | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Parziale o tramite integrazione][compare-partial] | ![Supporto non documentato][compare-undocumented] |
| Embedding e reranking | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supportato][compare-supported] |
| Generazione di immagini e video | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Supportato][compare-supported] |
| Riconoscimento e sintesi vocale | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Parziale o tramite integrazione][compare-partial] |
| API decisionali (scelta / sì-no / punteggio) | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Supportato][compare-supported] |
| Generazione di mesh 3D da un’immagine | ![Supportato][compare-supported] | ![Supportato][compare-supported] | ![Supporto non documentato][compare-undocumented] | ![Supporto non documentato][compare-undocumented] |

![][compare-supported] Supportato · ![][compare-partial] Parziale o tramite integrazione · ![][compare-undocumented] Supporto non documentato

<details>
<summary>Ambito e fonti</summary>

Il confronto si basa sulle funzionalità documentate delle versioni open source. I motori e l’hardware supportati variano in base al modello. Prefill e decodifica tra CUDA e Metal richiedono un modello e una coppia di motori compatibili. Le righe relative a decisioni e 3D confrontano le API di inferenza integrate. I modelli decisionali e 3D di Xinference e le API decisionali di Dynamo v1.7.0 sono sperimentali.

Xinference può servire in parallelo repliche con motori diversi sotto lo stesso ID modello. LocalAI usa una catena di failover ordinata sotto un unico nome di modello e invia le richieste alla prima destinazione disponibile. KServe e Dynamo possono instradare richieste tra distribuzioni distinte. Il riutilizzo dei pesi in GPU si applica alle configurazioni vLLM e SGLang supportate.

- **Xinference** · [Catalogo](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Backend](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Inferenza distribuita](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D tra CUDA e Metal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Scelta del motore per le repliche](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Riconfigurazione progressiva](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Guida ai modelli decisionali](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [Guida alla generazione 3D](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Modelli e distribuzione](https://localai.io/docs/features/index.html) · [Motori e hardware](https://localai.io/docs/reference/index.print.html) · [Modalità distribuita](https://localai.io/docs/features/distributed-mode/) · [Alias e failover](https://localai.io/docs/features/model-failover/index.html) · [API decisionali](https://localai.io/docs/api/decisions/) · [Generazione 3D](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Distribuzione e hardware](https://kserve.github.io/website/docs/intro) · [Runtime generativi integrati](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Catalogo di Kubeflow](https://www.kubeflow.org/docs/components/hub/installation/) · [Interfaccia web di Kubeflow](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Distribuzioni canary](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Runtime di inferenza](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Distribuzione, hardware e motori](https://docs.dynamo.nvidia.com/dynamo) · [Ricette di distribuzione](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Generazione di immagini, video e voce](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embedding e reranking](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Instradamento tra distribuzioni](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [API decisionali (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## Novità

[Note della versione v5.1.0](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Modelli integrati nelle ultime due versioni (v5.0 e v5.1)</summary>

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

## Test delle prestazioni

Apri **Performance Tests**, seleziona un modello di chat attivo e imposta i livelli di concorrenza da provare. Confronta throughput, tempo al primo token e tempo per token generato prima di scegliere una configurazione. [Guida ai benchmark](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Grafici di throughput e latenza a diversi livelli di concorrenza](../assets/guide-benchmark-en.webp)

*Esempio di esecuzione locale con Qwen3.5-0.8B. Le prestazioni dipendono da hardware, motore e carico di lavoro.*

## Usare Xinference

| Obiettivo | Da dove iniziare |
| --- | --- |
| Installare su Linux, macOS o Windows | [Installazione con un comando](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Guida all’installazione](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Eseguire in un container o su Kubernetes | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Registrare un modello personalizzato | [Modelli personalizzati](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Collegare un’applicazione | [API compatibili con OpenAI](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Applicazioni e framework** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise e servizi ospitati

### Xinference Enterprise

Xinference Enterprise aggiunge alta disponibilità attivo/standby, gestione centralizzata di sicurezza e accessi e osservabilità integrata alla piattaforma di inferenza open source. Può essere distribuito nel proprio cloud o data center.

Enterprise include l’edizione SaaS come modalità di fornitura per installazioni di maggiori dimensioni.

| Funzionalità | Open source | **Enterprise** |
| --- | :---: | :---: |
| **Piano di controllo attivo/standby e failover automatico** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **Gestione centralizzata di ruoli e permessi di pagina/API** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **SSO aziendale e associazione degli account** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **Console di tracce di inferenza e analisi dell’utilizzo** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **Scalabilità automatica con pool GPU e limiti delle repliche** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **Supporto per più backend di database** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **API Batch / Files compatibili con OpenAI** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| **Fine-tuning e ripresa dai checkpoint** | ![Non incluso][compare-undocumented] | ![Incluso][compare-supported] |
| Più motori, hardware eterogeneo e inferenza distribuita | ![Incluso][compare-supported] | ![Incluso][compare-supported] |
| Web UI / CLI / API compatibili con OpenAI | ![Incluso][compare-supported] | ![Incluso][compare-supported] |
| Account / chiavi API / accesso OIDC | ![Incluso][compare-supported] | ![Incluso][compare-supported] |
| Metriche / log / audit / esportazione OpenTelemetry | ![Incluso][compare-supported] | ![Incluso][compare-supported] |
| Scalabilità manuale delle repliche online | ![Incluso][compare-supported] | ![Incluso][compare-supported] |

![Incluso][compare-supported] Incluso · ![Non incluso][compare-undocumented] Non incluso

<details>
<summary>Ambito e requisiti di distribuzione</summary>

Il confronto riguarda le funzioni integrate nelle edizioni. Modelli, motori e hardware disponibili dipendono dalla distribuzione.

La scalabilità automatica è disponibile per le combinazioni supportate di modelli e motori per embedding, reranking, immagini, video e audio. Configura risorse GPU, limiti delle repliche e soglie di scalabilità. La politica attuale usa il posizionamento automatico e una GPU per replica.

L’alta disponibilità usa candidati attivo/standby con elezione del leader e isolamento coordinati dal database. I modelli supportati sui Worker funzionanti possono rimanere caricati durante il subentro. Attivala con un database condiviso e un bilanciatore di carico o un IP virtuale. Non ripete richieste e non ripristina un Worker guasto.

La gestione di sicurezza e accessi Enterprise combina ruoli centralizzati, permessi di pagina/API e associazioni di account SSO. Le credenziali delle connessioni di monitoraggio e tracciamento sono cifrate e l’accesso è soggetto a verifica dei permessi.

L’osservabilità integrata aggiunge un visualizzatore di tracce di inferenza e dashboard per latenza, errori e utilizzo dei token riportato. Configura le integrazioni di monitoraggio e tracciamento supportate per abilitare queste viste.

Il fine-tuning richiede un ambiente di addestramento configurato separatamente sui Worker selezionati. Metodi e hardware supportati dipendono dalla distribuzione. Le estensioni Enterprise richiedono una licenza commerciale.

</details>

[Confronto completo tra Community ed Enterprise](https://inference.readthedocs.io/it/latest/enterprise.html) · [Panoramica di Enterprise](https://xinference.co/enterprise.html)

**Contatti commerciali** · [Modulo di contatto Enterprise](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Servizi di inferenza ospitati

Usa la Model API di Xinference per LLM, embedding, OCR e analisi dei documenti e generazione video, senza gestire l’infrastruttura di inferenza. I seguenti servizi hanno operatori e sedi di hosting diversi.

| Servizio | Operatore | Sede di hosting |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Gestito dal team Xinference. | Australia |
| [Tuas AI](https://tuas.ai) | Operato e gestito da Tuas AI, powered by Xinference. | Singapore |

Xinference Cloud offre anche distribuzioni dedicate gestite. Contatta il team Xinference per concordare una distribuzione dedicata e la relativa sede di hosting.

## Partecipare al progetto

| Piattaforma | Utilizzo |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Segnalare problemi e proporre funzionalità. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Fare domande e confrontarsi con altri utenti. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Chattare con la comunità Xinference. |
| [X](https://x.com/Xinference_ai) | Seguire notizie e nuove versioni. |

## Citazione

Se usi Xinference nella tua ricerca, cita [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

## Collaboratori

Grazie a chi contribuisce a Xinference. Apri la tua prima pull request per aggiungere un modello, migliorare la documentazione o correggere un bug. [Guida ai contributi](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Mosaico degli avatar di chi contribuisce a Xinference](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
