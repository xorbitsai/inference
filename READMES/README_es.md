# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference) es una plataforma de inferencia distribuida de código abierto.**

Despliega y ejecuta modelos en hardware heterogéneo, desde un equipo local hasta un clúster distribuido. Xinference incluye más de 400 modelos integrados de lenguaje, visión, embeddings, reranking, imagen, audio, vídeo, modelos de decisión (experimentales), generación 3D (experimental) y generación de mundos (experimental). Registra tus propios modelos, incluidos los de aprendizaje automático clásico mediante el tipo Flexible. Gestiona los despliegues en la interfaz web y usa los modelos con las API compatibles con OpenAI, el SDK de Python o la CLI.

[Inicio rápido](#inicio-rápido) · [Funciones principales](#funciones-principales) · [Comparación de plataformas](#comparación-de-plataformas) · [Autoalojamiento](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Documentación](https://inference.readthedocs.io/en/latest/) · [Catálogo de modelos](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Versiones](https://github.com/xorbitsai/inference/releases) · [Enterprise y servicios alojados](#enterprise-y-servicios-alojados)

[![Versión de GitHub](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![Versión de PyPI](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Etiqueta de Docker](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Versiones de Python](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![CI de Python](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Licencia Apache 2.0](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![Estrellas de GitHub](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![Forks de GitHub](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Colaboradores](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Descargas de Docker](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Comunidad en Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Comunidad en Telegram](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Sigue a Xinference en X](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Idiomas** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · **Español** · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## Inicio rápido

**Novedades de Xinference 5.0.** El instalador de un solo comando y Docker Compose con el asistente de IA inician Xagent junto con Xinference y cargan automáticamente un modelo Qwen3.5 0.8B (Q4_K_M) dedicado al asistente. [Novedades de la versión 5.0](https://inference.readthedocs.io/es/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Iniciar el servidor

El siguiente ejemplo con pip inicia Xinference como servidor independiente.

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

Abre [http://127.0.0.1:9997](http://127.0.0.1:9997). En una instancia nueva, usa el token de configuración que aparece en el registro del servidor para crear una cuenta de administrador. Luego inicia sesión. [Configuración inicial](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Desplegar un modelo de chat

En **Launch Model**, busca `qwen3.5` y abre el formulario de despliegue. Haz clic en **Recommend configuration** para obtener una configuración para tu hardware. Revísala y pulsa **Deploy**.

En el primer inicio del modelo, Xinference lo descarga e instala las dependencias necesarias para el motor.

![Formulario completo de Qwen3.5 con la configuración recomendada aplicada](../assets/guide-launch-recommend-auto.webp)

### 3. Enviar la primera solicitud

Abre el modelo en **Running Models** para probarlo en la interfaz web. La primera instancia usa `qwen3.5` como UID del modelo. Si aparece otro UID, úsalo en el campo `model` de la solicitud. Crea una clave en **API Key Management** para llamar a la API.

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

![Interfaz de chat de Qwen3.5 con una respuesta completa](../assets/guide-chat-en.webp)

## Funciones principales

| Área | Compatibilidad de Xinference |
| --- | --- |
| Catálogo de modelos | Más de 400 modelos integrados de lenguaje, visión, embeddings, reranking, imagen, audio, vídeo, modelos de decisión (experimentales), generación 3D (experimental) y generación de mundos (experimental). Registra tus propios modelos, incluidos los de aprendizaje automático clásico mediante el tipo Flexible. [Catálogo de modelos](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Motores y hardware | Según el LLM, elige vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX o [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata). La compatibilidad con CPU, GPU, Apple Silicon y algunas configuraciones MLU depende del motor. Strata puede descargar parte de los pesos de los expertos de Qwen4-35B-A3B a la RAM del sistema. [Motores de inferencia](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Compatibilidad con MLU](https://github.com/xorbitsai/inference/pull/3693) |
| Inferencia distribuida | Ejecuta los modelos en un equipo, añade workers y réplicas, o ejecuta un modelo grande en varios workers con un motor compatible. Los despliegues compatibles permiten separar el prefill y la decodificación en hardware heterogéneo. [Inferencia distribuida](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Separación P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| API y herramientas | Endpoints compatibles con OpenAI y Anthropic, con streaming y llamadas a herramientas según el modelo. Despliega y gestiona los modelos desde la interfaz web, la CLI o el SDK de Python. [Guía del cliente](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Llamadas a herramientas](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Rendimiento y operaciones | Mide el rendimiento de los modelos de chat activos desde la interfaz web. Los despliegues compatibles pueden compartir la caché de prefijos con Xavier, cambiar determinados ajustes en ejecución y recargar las réplicas de una en una. [Pruebas de rendimiento](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Configuración en ejecución](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Idiomas | La interfaz web está disponible en inglés, chino simplificado, chino tradicional, japonés y coreano. El README está disponible en once idiomas. |

## Comparación de plataformas

| Función | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Ejecución local sin Kubernetes** | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Compatible][compare-supported] |
| **Inferencia en varios nodos** | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Compatible][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Parcial o mediante integración][compare-partial] | ![Parcial o mediante integración][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Parcial o mediante integración][compare-partial] | ![Parcial o mediante integración][compare-partial] |
| **Prefill y decodificación entre CUDA y Metal** | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Sin compatibilidad documentada][compare-undocumented] | ![Sin compatibilidad documentada][compare-undocumented] |
| **Distintos motores bajo un mismo ID de modelo** | ![Compatible][compare-supported] | ![Parcial o mediante integración][compare-partial] | ![Parcial o mediante integración][compare-partial] | ![Parcial o mediante integración][compare-partial] |
| **Reconfiguración gradual con reutilización de pesos en la GPU** | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Sin compatibilidad documentada][compare-undocumented] | ![Sin compatibilidad documentada][compare-undocumented] |
| Catálogo de modelos | ![Compatible][compare-supported] 400+ | ![Compatible][compare-supported] | ![Parcial o mediante integración][compare-partial] | ![Parcial o mediante integración][compare-partial] |
| Despliegue de modelos desde la interfaz web | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Parcial o mediante integración][compare-partial] | ![Sin compatibilidad documentada][compare-undocumented] |
| Embeddings y reranking | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Compatible][compare-supported] |
| Generación de imágenes y vídeo | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Compatible][compare-supported] |
| Reconocimiento y síntesis de voz | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Parcial o mediante integración][compare-partial] |
| API de decisión (opciones / sí-no / puntuación) | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Compatible][compare-supported] |
| Generación de mallas 3D desde una imagen | ![Compatible][compare-supported] | ![Compatible][compare-supported] | ![Sin compatibilidad documentada][compare-undocumented] | ![Sin compatibilidad documentada][compare-undocumented] |

![][compare-supported] Compatible · ![][compare-partial] Parcial o mediante integración · ![][compare-undocumented] Sin compatibilidad documentada

<details>
<summary>Alcance y fuentes</summary>

La comparación se basa en las funciones documentadas de las versiones de código abierto. Los motores y el hardware compatibles dependen del modelo. El prefill y la decodificación entre CUDA y Metal requieren un modelo y un par de motores compatibles. Las filas de decisión y 3D comparan las API de inferencia integradas. Los modelos de decisión y 3D de Xinference y las API de decisión de Dynamo v1.7.0 son experimentales.

Xinference puede servir en paralelo réplicas con distintos motores bajo un mismo ID de modelo. LocalAI usa una cadena de conmutación por error ordenada bajo un mismo nombre de modelo y envía las solicitudes al primer destino disponible. KServe y Dynamo pueden dirigir solicitudes entre despliegues separados. La reutilización de pesos en la GPU se aplica a las configuraciones compatibles de vLLM y SGLang.

- **Xinference** · [Catálogo de modelos](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Motores](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Inferencia distribuida](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Separación P/D entre CUDA y Metal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Motores de las réplicas](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Reconfiguración gradual](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Guía de modelos de decisión](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [Guía de generación 3D](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Modelos y despliegue](https://localai.io/docs/features/index.html) · [Motores y hardware](https://localai.io/docs/reference/index.print.html) · [Modo distribuido](https://localai.io/docs/features/distributed-mode/) · [Alias y conmutación por error](https://localai.io/docs/features/model-failover/index.html) · [API de decisiones](https://localai.io/docs/api/decisions/) · [Generación 3D](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Despliegue y hardware](https://kserve.github.io/website/docs/intro) · [Motores generativos integrados](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Catálogo de Kubeflow](https://www.kubeflow.org/docs/components/hub/installation/) · [Interfaz web de Kubeflow](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Despliegues canary](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Runtimes de inferencia](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Despliegue, hardware y motores](https://docs.dynamo.nvidia.com/dynamo) · [Recetas de despliegue](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Generación de imágenes, vídeo y voz](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embeddings y reranking](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Enrutamiento entre despliegues](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [API de decisión (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## Novedades

[Notas de la versión v5.1.0](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Modelos integrados en las dos últimas versiones (v5.0 y v5.1)</summary>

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

## Pruebas de rendimiento

En **Performance Tests**, elige un modelo de chat en ejecución y define los niveles de concurrencia que quieres probar. Compara el rendimiento, el tiempo hasta el primer token y el tiempo por token de salida antes de elegir la configuración. [Guía de pruebas de rendimiento](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Gráficos de rendimiento y latencia a distintos niveles de concurrencia](../assets/guide-benchmark-en.webp)

*Ejemplo de una ejecución local de Qwen3.5-0.8B. Los resultados dependen del hardware, el motor y la carga.*

## Usar Xinference

| Objetivo | Por dónde empezar |
| --- | --- |
| Instalar en Linux, macOS o Windows | [Instalación con un comando](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Guía de instalación](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Ejecutar en un contenedor o en Kubernetes | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Registrar un modelo propio | [Modelos personalizados](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Conectar una aplicación | [API compatibles con OpenAI](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Aplicaciones y frameworks** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise y servicios alojados

### Xinference Enterprise

Xinference Enterprise añade alta disponibilidad activa/en espera, gestión centralizada de seguridad y acceso, y observabilidad integrada a la plataforma de inferencia de código abierto. Se puede desplegar en su propia nube o centro de datos.

Enterprise incluye la edición SaaS como opción de entrega para despliegues de mayor escala.

| Función | Código abierto | **Enterprise** |
| --- | :---: | :---: |
| **Plano de control activo/en espera y conmutación automática** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **Gestión centralizada de roles y permisos de página/API** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **SSO empresarial y vinculación de cuentas** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **Consola de trazas de inferencia y análisis de uso** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **Escalado automático con grupos GPU y límites de réplicas** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **Compatibilidad con múltiples bases de datos** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **API Batch / Files compatibles con OpenAI** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| **Ajuste fino y reanudación desde puntos de control** | ![No incluido][compare-undocumented] | ![Incluido][compare-supported] |
| Múltiples motores, hardware heterogéneo e inferencia distribuida | ![Incluido][compare-supported] | ![Incluido][compare-supported] |
| Web UI / CLI / API compatibles con OpenAI | ![Incluido][compare-supported] | ![Incluido][compare-supported] |
| Cuentas / claves API / inicio de sesión OIDC | ![Incluido][compare-supported] | ![Incluido][compare-supported] |
| Métricas / registros / auditoría / exportación OpenTelemetry | ![Incluido][compare-supported] | ![Incluido][compare-supported] |
| Escalado manual de réplicas en línea | ![Incluido][compare-supported] | ![Incluido][compare-supported] |

![Incluido][compare-supported] Incluido · ![No incluido][compare-undocumented] No incluido

<details>
<summary>Alcance y requisitos de despliegue</summary>

Se comparan las funciones integradas en cada edición. Los modelos, motores y hardware disponibles dependen del despliegue.

El escalado automático está disponible para combinaciones compatibles de modelos y motores de embeddings, reclasificación, imagen, vídeo y audio. Configure recursos GPU, límites de réplicas y umbrales de escalado. La política actual utiliza asignación automática y una GPU por réplica.

La alta disponibilidad utiliza candidatos activos/en espera con elección de líder y aislamiento coordinados por la base de datos. Los modelos compatibles en Workers sanos pueden permanecer cargados durante el relevo. Actívela con una base de datos compartida y un balanceador de carga o una IP virtual. No repite solicitudes ni recupera un Worker averiado.

La gestión de seguridad y acceso de Enterprise combina roles centralizados, permisos de página/API y vinculación de cuentas SSO. Las credenciales de conexión de monitorización y trazas se almacenan cifradas y el acceso requiere comprobación de permisos.

La observabilidad integrada añade un visor de trazas de inferencia y paneles de latencia, errores y uso de tokens reportado. Configure las integraciones de monitorización y trazas compatibles para habilitar estas vistas.

El ajuste fino requiere un entorno de entrenamiento configurado por separado en los Workers seleccionados. Los métodos y el hardware compatibles dependen del despliegue. Las extensiones Enterprise requieren una licencia comercial.

</details>

[Comparación completa de Community y Enterprise](https://inference.readthedocs.io/es/latest/enterprise.html) · [Información sobre Enterprise](https://xinference.co/enterprise.html)

**Consultas comerciales** · [Formulario de consulta Enterprise](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Servicios de inferencia alojados

Utilice la Model API de Xinference para LLM, embeddings, OCR y análisis de documentos, y generación de vídeo sin operar infraestructura de inferencia. Los siguientes servicios tienen distintos operadores y ubicaciones de alojamiento.

| Servicio | Operador | Ubicación del alojamiento |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Operado por el equipo de Xinference. | Australia |
| [Tuas AI](https://tuas.ai) | Operado y gestionado por Tuas AI, powered by Xinference. | Singapur |

Xinference Cloud también ofrece despliegues dedicados gestionados. Contacte con el equipo de Xinference para acordar un despliegue dedicado y su ubicación de alojamiento.

## Participar en el proyecto

| Plataforma | Para qué sirve |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Comunicar errores y proponer funciones. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Hacer preguntas y conversar con otros usuarios. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Chatear con la comunidad de Xinference. |
| [X](https://x.com/Xinference_ai) | Seguir las novedades y las publicaciones del proyecto. |

## Cita

Si usas Xinference en tu investigación, cita [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

## Colaboradores

Gracias a quienes contribuyen a Xinference. Abre tu primera pull request para añadir un modelo, mejorar la documentación o corregir un error. [Guía de contribución](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Mosaico de avatares de quienes contribuyen a Xinference](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
