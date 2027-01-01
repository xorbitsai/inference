# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference) est une plateforme open source d’inférence distribuée.**

Déployez et exécutez des modèles sur du matériel hétérogène, d’une machine locale à un cluster distribué. Xinference intègre plus de 400 modèles pour le langage, la vision, les embeddings, le reclassement, les images, l’audio, la vidéo, les modèles de décision (expérimentaux), la génération 3D (expérimentale) et la génération de mondes (expérimentale). Enregistrez vos propres modèles, y compris des modèles de ML classique avec le type Flexible. Gérez les déploiements dans l’interface Web et utilisez les modèles via les API compatibles OpenAI, le SDK Python ou la CLI.

[Démarrage rapide](#démarrage-rapide) · [Fonctionnalités](#fonctionnalités) · [Comparaison des plateformes](#comparaison-des-plateformes) · [Auto-hébergement](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Documentation](https://inference.readthedocs.io/en/latest/) · [Catalogue de modèles](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Versions](https://github.com/xorbitsai/inference/releases) · [Enterprise et services hébergés](#enterprise-et-services-hébergés)

[![Version GitHub](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![Version PyPI](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Tag Docker](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Versions de Python](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![CI Python](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Licence Apache 2.0](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![Étoiles GitHub](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![Forks GitHub](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Contributeurs](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Téléchargements Docker](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Communauté Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Communauté Telegram](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Suivre Xinference sur X](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Langues** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · **Français** · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## Démarrage rapide

**Nouveauté de Xinference 5.0.** Le programme d’installation en une commande et Docker Compose avec l’assistant IA démarrent Xagent avec Xinference et chargent automatiquement un modèle Qwen3.5 0.8B (Q4_K_M) dédié à l’assistant. [Nouveautés de la version 5.0](https://inference.readthedocs.io/fr/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Démarrer le serveur

L’exemple pip ci-dessous démarre Xinference en tant que serveur autonome.

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

Ouvrez [http://127.0.0.1:9997](http://127.0.0.1:9997). Sur une nouvelle instance, utilisez le jeton de configuration affiché dans les journaux du serveur pour créer un compte administrateur, puis connectez-vous. [Configuration initiale](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Déployer un modèle de chat

Dans **Launch Model**, recherchez `qwen3.5` et ouvrez son formulaire de déploiement. Cliquez sur **Recommend configuration** pour obtenir une configuration adaptée à votre matériel. Vérifiez-la, puis cliquez sur **Deploy**.

Au premier lancement, Xinference télécharge le modèle et installe les dépendances nécessaires au moteur.

![Formulaire complet de Qwen3.5 après application de la configuration recommandée](../assets/guide-launch-recommend-auto.webp)

### 3. Envoyer une première requête

Ouvrez le modèle dans **Running Models** pour tester une requête dans l’interface Web. La première instance utilise `qwen3.5` comme UID de modèle. Si votre instance affiche un autre UID, indiquez-le dans le champ `model` ci-dessous. Créez une clé dans **API Key Management** pour appeler l’API.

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

![Interface de chat de Qwen3.5 avec une réponse complète](../assets/guide-chat-en.webp)

## Fonctionnalités

| Domaine | Fonctionnalités de Xinference |
| --- | --- |
| Catalogue de modèles | Plus de 400 modèles intégrés couvrent le langage, la vision, les embeddings, le reclassement, les images, l’audio, la vidéo, les modèles de décision (expérimentaux), la génération 3D (expérimentale) et la génération de mondes (expérimentale). Enregistrez vos propres modèles, y compris des modèles de ML classique via le type Flexible. [Catalogue de modèles](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Moteurs et matériel | Selon le LLM, choisissez vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX ou [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata). La prise en charge des CPU, GPU, Apple Silicon et de certaines configurations MLU varie selon le moteur. Strata peut décharger une partie des poids des experts de Qwen4-35B-A3B vers la RAM système. [Moteurs d’inférence](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Prise en charge des MLU](https://github.com/xorbitsai/inference/pull/3693) |
| Inférence distribuée | Exécutez les modèles sur une machine, ajoutez des workers et des répliques ou répartissez un grand modèle entre plusieurs workers avec un moteur compatible. Les déploiements compatibles séparent le préremplissage et le décodage sur du matériel hétérogène. [Inférence distribuée](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Séparation P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| API et outils | Les points de terminaison sont compatibles avec OpenAI et Anthropic. Le streaming et l’appel d’outils dépendent du modèle. Déployez et gérez les modèles via l’interface Web, la CLI ou le SDK Python. [Guide client](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Appel d’outils](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Performances et exploitation | Testez les modèles de chat en service dans l’interface Web. Les déploiements compatibles permettent de partager les caches de préfixes avec Xavier, d’ajuster certains paramètres et de recharger les répliques une par une. [Tests de performance](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Configuration à chaud](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Langues | L’interface Web est disponible en anglais, chinois simplifié, chinois traditionnel, japonais et coréen. Le README est disponible en onze langues. |

## Comparaison des plateformes

| Fonctionnalité | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Exécution autonome sans Kubernetes** | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Pris en charge][compare-supported] |
| **Inférence multinœud** | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Partiel ou via une intégration][compare-partial] | ![Partiel ou via une intégration][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Partiel ou via une intégration][compare-partial] | ![Partiel ou via une intégration][compare-partial] |
| **Préremplissage/décodage entre CUDA et Metal** | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Prise en charge non documentée][compare-undocumented] | ![Prise en charge non documentée][compare-undocumented] |
| **Plusieurs moteurs sous un même ID de modèle** | ![Pris en charge][compare-supported] | ![Partiel ou via une intégration][compare-partial] | ![Partiel ou via une intégration][compare-partial] | ![Partiel ou via une intégration][compare-partial] |
| **Reconfiguration progressive avec réutilisation des poids en GPU** | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Prise en charge non documentée][compare-undocumented] | ![Prise en charge non documentée][compare-undocumented] |
| Catalogue de modèles | ![Pris en charge][compare-supported] 400+ | ![Pris en charge][compare-supported] | ![Partiel ou via une intégration][compare-partial] | ![Partiel ou via une intégration][compare-partial] |
| Déploiement de modèles via l’interface Web | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Partiel ou via une intégration][compare-partial] | ![Prise en charge non documentée][compare-undocumented] |
| Embeddings et reclassement | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] |
| Génération d’images et de vidéos | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Pris en charge][compare-supported] |
| Reconnaissance et synthèse vocales | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Partiel ou via une intégration][compare-partial] |
| API de décision (choix / oui-non / score) | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Pris en charge][compare-supported] |
| Maillage 3D à partir d’une image | ![Pris en charge][compare-supported] | ![Pris en charge][compare-supported] | ![Prise en charge non documentée][compare-undocumented] | ![Prise en charge non documentée][compare-undocumented] |

![][compare-supported] Pris en charge · ![][compare-partial] Partiel ou via une intégration · ![][compare-undocumented] Prise en charge non documentée

<details>
<summary>Périmètre et sources</summary>

La comparaison s’appuie sur les fonctionnalités documentées des versions open source. Les moteurs et le matériel pris en charge varient selon le modèle. La séparation CUDA ↔ Metal requiert un modèle et une paire de moteurs compatibles. Les lignes décision et 3D comparent les API de service intégrées. Les modèles de décision et 3D de Xinference et les API de décision de Dynamo v1.7.0 sont expérimentaux.

Xinference peut servir en parallèle des répliques utilisant différents moteurs sous un même ID de modèle. LocalAI utilise une chaîne de basculement ordonnée sous un même nom de modèle et transmet les requêtes à la première cible disponible. KServe et Dynamo peuvent acheminer les requêtes entre plusieurs déploiements. La réutilisation des poids en GPU s’applique aux configurations vLLM et SGLang compatibles.

- **Xinference** · [Catalogue](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Moteurs](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Inférence distribuée](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D entre moteurs CUDA et Metal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Choix du moteur des répliques](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Reconfiguration progressive](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Guide des modèles de décision](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [Guide de génération 3D](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Modèles et déploiement](https://localai.io/docs/features/index.html) · [Moteurs et matériel](https://localai.io/docs/reference/index.print.html) · [Mode distribué](https://localai.io/docs/features/distributed-mode/) · [Alias et basculement](https://localai.io/docs/features/model-failover/index.html) · [API de décision](https://localai.io/docs/api/decisions/) · [Génération 3D](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Déploiement et matériel](https://kserve.github.io/website/docs/intro) · [Moteurs génératifs intégrés](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Catalogue Kubeflow](https://www.kubeflow.org/docs/components/hub/installation/) · [Interface Web Kubeflow](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Déploiements canary](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Environnements d’inférence](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Déploiement, matériel et moteurs](https://docs.dynamo.nvidia.com/dynamo) · [Recettes de déploiement](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Génération d’images, de vidéos et de voix](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embeddings et reclassement](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Routage entre déploiements](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [API de décision (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## Nouveautés

[Notes de version v5.1.0](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Modèles intégrés lors des deux dernières versions (v5.0 et v5.1)</summary>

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

## Tests de performance

Dans **Performance Tests**, choisissez un modèle de chat en service et les niveaux de concurrence à tester. Comparez le débit, le délai jusqu’au premier token et le temps par token généré avant de choisir une configuration. [Guide des tests de performance](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Graphiques de débit et de latence à plusieurs niveaux de concurrence](../assets/guide-benchmark-en.webp)

*Exemple obtenu avec Qwen3.5-0.8B en local. Les résultats dépendent du matériel, du moteur et de la charge.*

## Utiliser Xinference

| Objectif | Par où commencer |
| --- | --- |
| Installer sur Linux, macOS ou Windows | [Installation en une commande](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Guide d’installation](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Exécuter dans un conteneur ou sur Kubernetes | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Enregistrer un modèle personnalisé | [Modèles personnalisés](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Connecter une application | [API compatibles OpenAI](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Applications et frameworks** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise et services hébergés

### Xinference Enterprise

Xinference Enterprise ajoute la haute disponibilité actif/secours, une gestion centralisée de la sécurité et des accès, et une observabilité intégrée à la plateforme d’inférence open source. Déployez-la dans votre propre cloud ou centre de données.

Enterprise inclut l’édition SaaS comme option de livraison pour les déploiements de grande taille.

| Fonctionnalité | Open source | **Enterprise** |
| --- | :---: | :---: |
| **Plan de contrôle actif/secours et basculement automatique** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **Gestion centralisée des rôles et autorisations de page/API** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **SSO d’entreprise et association de comptes** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **Console de traces d’inférence et d’analyse de l’utilisation** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **Mise à l’échelle automatique avec pools GPU et limites de répliques** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **Prise en charge de plusieurs bases de données** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **API Batch / Files compatibles avec OpenAI** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| **Affinage et reprise depuis un point de contrôle** | ![Non inclus][compare-undocumented] | ![Inclus][compare-supported] |
| Plusieurs moteurs, matériel hétérogène et inférence distribuée | ![Inclus][compare-supported] | ![Inclus][compare-supported] |
| Web UI / CLI / API compatibles avec OpenAI | ![Inclus][compare-supported] | ![Inclus][compare-supported] |
| Comptes / clés API / connexion OIDC | ![Inclus][compare-supported] | ![Inclus][compare-supported] |
| Métriques / journaux / audit / export OpenTelemetry | ![Inclus][compare-supported] | ![Inclus][compare-supported] |
| Ajustement manuel des répliques en ligne | ![Inclus][compare-supported] | ![Inclus][compare-supported] |

![Inclus][compare-supported] Inclus · ![Non inclus][compare-undocumented] Non inclus

<details>
<summary>Périmètre et conditions de déploiement</summary>

La comparaison porte sur les fonctions intégrées aux éditions. Les modèles, moteurs et matériels disponibles dépendent du déploiement.

La mise à l’échelle automatique est disponible pour les combinaisons modèle/moteur compatibles en embeddings, reclassement, image, vidéo et audio. Configurez les ressources GPU, les limites de répliques et les seuils de mise à l’échelle. La politique actuelle utilise un placement automatique et un GPU par réplique.

La haute disponibilité utilise des candidats actif/secours avec élection du leader et isolation des anciens contrôleurs coordonnées par la base de données. Les modèles compatibles sur les Workers sains peuvent rester chargés pendant la reprise. Activez-la avec une base de données partagée et un répartiteur de charge ou une IP virtuelle. Elle ne rejoue pas les requêtes et ne rétablit pas un Worker défaillant.

La gestion de la sécurité et des accès Enterprise combine des rôles centralisés, des autorisations de page/API et des associations de comptes SSO. Les identifiants des connexions de supervision et de traçage sont chiffrés, et leur accès est soumis à une vérification des autorisations.

L’observabilité intégrée ajoute un navigateur de traces d’inférence et des tableaux de bord de latence, d’erreurs et d’utilisation déclarée des tokens. Configurez les intégrations de supervision et de traçage compatibles pour activer ces vues.

L’affinage nécessite un environnement d’entraînement configuré séparément sur les Workers sélectionnés. Les méthodes et le matériel pris en charge dépendent du déploiement. Les extensions Enterprise nécessitent une licence commerciale.

</details>

[Comparatif détaillé Community et Enterprise](https://inference.readthedocs.io/fr/latest/enterprise.html) · [Présentation de l’offre Enterprise](https://xinference.co/enterprise.html)

**Contact commercial** · [Formulaire de contact Enterprise](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Services d’inférence hébergés

La Model API de Xinference permet d’utiliser des LLM, des embeddings, l’OCR et l’analyse de documents, ainsi que la génération vidéo, sans exploiter d’infrastructure d’inférence. Les services suivants ont des opérateurs et des lieux d’hébergement distincts.

| Service | Opérateur | Lieu d’hébergement |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Exploité par l’équipe Xinference. | Australie |
| [Tuas AI](https://tuas.ai) | Exploité et géré par Tuas AI, powered by Xinference. | Singapour |

Xinference Cloud propose aussi des déploiements dédiés gérés. Contactez l’équipe Xinference pour discuter d’un déploiement dédié et de son lieu d’hébergement.

## Participer au projet

| Plateforme | Usage |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Signaler des problèmes et proposer des fonctionnalités. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Poser des questions et échanger avec d’autres utilisateurs. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Discuter avec la communauté Xinference. |
| [X](https://x.com/Xinference_ai) | Suivre l’actualité et les nouvelles versions. |

## Citation

Si vous utilisez Xinference dans vos travaux de recherche, veuillez citer [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

## Contributeurs

Merci à toutes les personnes qui contribuent à Xinference. Ouvrez votre première pull request pour ajouter un modèle, améliorer la documentation ou corriger un problème. [Guide de contribution](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Mosaïque des avatars des contributeurs de Xinference](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
