# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference) é uma plataforma de inferência distribuída de código aberto.**

Implante e execute modelos em hardware heterogêneo, de uma máquina local a um cluster distribuído. O Xinference inclui mais de 400 modelos integrados para linguagem, visão, embeddings, reranking, imagens, áudio, vídeo, modelos de decisão (experimentais), geração 3D (experimental) e geração de mundos (experimental). Cadastre seus próprios modelos, incluindo modelos de aprendizado de máquina tradicional por meio do tipo Flexible. Gerencie as implantações na interface web e use os modelos via APIs compatíveis com a OpenAI, SDK Python ou CLI.

[Início rápido](#início-rápido) · [Principais recursos](#principais-recursos) · [Comparação de plataformas](#comparação-de-plataformas) · [Hospedagem própria](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Documentação](https://inference.readthedocs.io/en/latest/) · [Catálogo de modelos](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Versões](https://github.com/xorbitsai/inference/releases) · [Enterprise e serviços hospedados](#enterprise-e-serviços-hospedados)

[![Versão no GitHub](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![Versão no PyPI](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Tag do Docker](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Versões do Python](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![CI do Python](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Licença Apache 2.0](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![Estrelas no GitHub](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![Forks no GitHub](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Colaboradores](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Downloads do Docker](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Comunidade no Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Comunidade no Telegram](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Siga o Xinference no X](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Idiomas** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · **Português** · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## Início rápido

**Novidade no Xinference 5.0.** O instalador em um único comando e o Docker Compose com o assistente de IA iniciam o Xagent junto com o Xinference e carregam automaticamente um modelo Qwen3.5 0.8B (Q4_K_M) dedicado ao assistente. [Novidades da versão 5.0](https://inference.readthedocs.io/pt-br/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Inicie o servidor

O exemplo com pip abaixo inicia o Xinference como servidor independente.

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

Abra [http://127.0.0.1:9997](http://127.0.0.1:9997). Em uma nova instância, use o token de configuração exibido no log do servidor para criar uma conta de administrador. Em seguida, faça login. [Configuração inicial](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Implante um modelo de chat

Em **Launch Model**, pesquise por `qwen3.5` e abra o formulário de implantação. Clique em **Recommend configuration** para preencher as opções de acordo com o seu hardware. Revise a recomendação e clique em **Deploy**.

Na primeira execução, o Xinference baixa o modelo e instala as dependências necessárias do motor de inferência.

![Formulário completo do Qwen3.5 com a configuração recomendada aplicada](../assets/guide-launch-recommend-auto.webp)

### 3. Envie a primeira requisição

Abra o modelo em **Running Models** para testar um prompt na interface web. A primeira instância usa `qwen3.5` como UID do modelo. Se a sua instância mostrar outro UID, use esse valor no campo `model` abaixo. Crie uma chave em **API Key Management** para chamar a API.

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

![Interface de chat do Qwen3.5 com uma resposta completa](../assets/guide-chat-en.webp)

## Principais recursos

| Área | Recursos do Xinference |
| --- | --- |
| Catálogo de modelos | Mais de 400 modelos integrados para linguagem, visão, embeddings, reranking, imagens, áudio, vídeo, modelos de decisão (experimentais), geração 3D (experimental) e geração de mundos (experimental). Cadastre modelos próprios, incluindo modelos de ML tradicional por meio do tipo Flexible. [Catálogo de modelos](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Motores e hardware | Para LLMs compatíveis, escolha vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX ou [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata). O suporte a CPUs, GPUs, Apple Silicon e determinadas configurações MLU varia conforme o motor. O Strata pode transferir parte dos pesos dos especialistas do Qwen4-35B-A3B para a RAM do sistema. [Backends de inferência](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Suporte a MLU](https://github.com/xorbitsai/inference/pull/3693) |
| Inferência distribuída | Execute em uma máquina, adicione workers e réplicas ou execute um modelo grande em vários workers com um motor compatível. Implantações compatíveis permitem separar prefill e decodificação em hardware heterogêneo. [Inferência distribuída](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Separação P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| APIs e ferramentas | Endpoints compatíveis com OpenAI e Anthropic, com streaming e chamadas de ferramentas quando disponíveis. Implante e gerencie modelos pela interface web, CLI ou SDK Python. [Guia do cliente](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Chamadas de ferramentas](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Desempenho e operação | Teste modelos de chat em execução pela interface web. Implantações compatíveis podem compartilhar cache de prefixos com o Xavier, ajustar parâmetros em tempo de execução e recarregar réplicas uma por vez. [Testes de desempenho](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Configuração em tempo de execução](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Idiomas | A interface web está disponível em inglês, chinês simplificado, chinês tradicional, japonês e coreano. O README está disponível em onze idiomas. |

## Comparação de plataformas

| Recurso | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Execução local sem Kubernetes** | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Compatível][compare-supported] |
| **Inferência em vários nós** | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Compatível][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Parcial ou via integração][compare-partial] | ![Parcial ou via integração][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Parcial ou via integração][compare-partial] | ![Parcial ou via integração][compare-partial] |
| **Prefill e decodificação entre CUDA e Metal** | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Suporte não documentado][compare-undocumented] | ![Suporte não documentado][compare-undocumented] |
| **Motores diferentes sob o mesmo ID de modelo** | ![Compatível][compare-supported] | ![Parcial ou via integração][compare-partial] | ![Parcial ou via integração][compare-partial] | ![Parcial ou via integração][compare-partial] |
| **Reconfiguração gradual com reaproveitamento de pesos na GPU** | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Suporte não documentado][compare-undocumented] | ![Suporte não documentado][compare-undocumented] |
| Catálogo de modelos | ![Compatível][compare-supported] 400+ | ![Compatível][compare-supported] | ![Parcial ou via integração][compare-partial] | ![Parcial ou via integração][compare-partial] |
| Implantação de modelos pela interface web | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Parcial ou via integração][compare-partial] | ![Suporte não documentado][compare-undocumented] |
| Embeddings e reranking | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Compatível][compare-supported] |
| Geração de imagens e vídeos | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Compatível][compare-supported] |
| Reconhecimento e síntese de voz | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Parcial ou via integração][compare-partial] |
| APIs de decisão (escolha / sim-não / pontuação) | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Compatível][compare-supported] |
| Geração de malhas 3D a partir de imagem | ![Compatível][compare-supported] | ![Compatível][compare-supported] | ![Suporte não documentado][compare-undocumented] | ![Suporte não documentado][compare-undocumented] |

![][compare-supported] Compatível · ![][compare-partial] Parcial ou via integração · ![][compare-undocumented] Suporte não documentado

<details>
<summary>Escopo e fontes</summary>

A comparação considera os recursos documentados das versões de código aberto. A compatibilidade com motores e hardware varia de acordo com o modelo. A separação entre CUDA e Metal requer um modelo e um par de motores compatíveis. As linhas de decisão e 3D comparam as APIs de inferência integradas. Os modelos de decisão e 3D do Xinference e as APIs de decisão do Dynamo v1.7.0 são experimentais.

O Xinference pode atender requisições com réplicas de motores diferentes em paralelo sob o mesmo ID de modelo. O LocalAI usa uma cadeia ordenada de failover sob um único nome de modelo e envia as requisições ao primeiro destino disponível. KServe e Dynamo podem encaminhar requisições entre implantações separadas. O reaproveitamento dos pesos na GPU se aplica a configurações compatíveis de vLLM e SGLang.

- **Xinference** · [Catálogo de modelos](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Backends](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Inferência distribuída](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [Separação P/D entre CUDA e Metal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Motor por réplica](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Reconfiguração gradual](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Guia de modelos de decisão](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [Guia de geração 3D](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Modelos e implantação](https://localai.io/docs/features/index.html) · [Backends e hardware](https://localai.io/docs/reference/index.print.html) · [Modo distribuído](https://localai.io/docs/features/distributed-mode/) · [Aliases e failover](https://localai.io/docs/features/model-failover/index.html) · [API de decisões](https://localai.io/docs/api/decisions/) · [Geração 3D](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Implantação e hardware](https://kserve.github.io/website/docs/intro) · [Runtimes generativos integrados](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Catálogo do Kubeflow](https://www.kubeflow.org/docs/components/hub/installation/) · [Interface web do Kubeflow](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Implantações canário](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Runtimes de inferência](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Implantação, hardware e motores](https://docs.dynamo.nvidia.com/dynamo) · [Receitas de implantação](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Geração de imagens, vídeos e voz](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embeddings e reranking](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Roteamento entre implantações](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [APIs de decisão (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## Novidades

[Notas da versão v5.1.0](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Modelos integrados nas duas últimas versões (v5.0 e v5.1)</summary>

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

## Testes de desempenho

Em **Performance Tests**, selecione um modelo de chat em execução e defina os níveis de concorrência para o teste. Compare a vazão, o tempo até o primeiro token e o tempo por token gerado antes de escolher a configuração. [Guia de testes de desempenho](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Gráficos de vazão e latência em diferentes níveis de concorrência](../assets/guide-benchmark-en.webp)

*Exemplo de uma execução local do Qwen3.5-0.8B. O desempenho depende do hardware, do motor e da carga.*

## Como usar o Xinference

| Objetivo | Por onde começar |
| --- | --- |
| Instalar no Linux, macOS ou Windows | [Instalação com um comando](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Guia de instalação](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Executar em um contêiner ou no Kubernetes | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Cadastrar um modelo próprio | [Modelos personalizados](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Conectar uma aplicação | [APIs compatíveis com a OpenAI](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Aplicações e frameworks** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise e serviços hospedados

### Xinference Enterprise

Xinference Enterprise adiciona alta disponibilidade ativo/em espera, gestão centralizada de segurança e acesso e observabilidade integrada à plataforma de inferência de código aberto. Implante em sua própria nuvem ou data center.

Enterprise inclui a edição SaaS como opção de entrega para implantações de maior escala.

| Recurso | Código aberto | **Enterprise** |
| --- | :---: | :---: |
| **Plano de controle ativo/em espera e failover automático** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **Gestão centralizada de papéis e permissões de página/API** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **SSO empresarial e vinculação de contas** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **Console de rastreamento de inferência e análise de uso** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **Escalonamento automático com pools GPU e limites de réplicas** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **Suporte a vários bancos de dados** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **APIs Batch / Files compatíveis com OpenAI** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| **Ajuste fino e retomada de checkpoints** | ![Não incluído][compare-undocumented] | ![Incluído][compare-supported] |
| Vários mecanismos, hardware heterogêneo e inferência distribuída | ![Incluído][compare-supported] | ![Incluído][compare-supported] |
| Web UI / CLI / APIs compatíveis com OpenAI | ![Incluído][compare-supported] | ![Incluído][compare-supported] |
| Contas / chaves API / login OIDC | ![Incluído][compare-supported] | ![Incluído][compare-supported] |
| Métricas / logs / auditoria / exportação OpenTelemetry | ![Incluído][compare-supported] | ![Incluído][compare-supported] |
| Escalonamento manual de réplicas online | ![Incluído][compare-supported] | ![Incluído][compare-supported] |

![Incluído][compare-supported] Incluído · ![Não incluído][compare-undocumented] Não incluído

<details>
<summary>Escopo e requisitos de implantação</summary>

A comparação abrange os recursos integrados às edições. Os modelos, mecanismos e hardware disponíveis dependem da implantação.

O escalonamento automático está disponível para combinações compatíveis de modelos e mecanismos de embeddings, reranqueamento, imagem, vídeo e áudio. Configure recursos GPU, limites de réplicas e limiares de escalonamento. A política atual usa posicionamento automático e uma GPU por réplica.

A alta disponibilidade usa candidatos ativo/em espera com eleição de líder e isolamento coordenados pelo banco de dados. Modelos compatíveis em Workers saudáveis podem permanecer carregados durante a transferência. Ative com um banco de dados compartilhado e um balanceador de carga ou IP virtual. Não repete solicitações nem recupera um Worker com falha.

A gestão de segurança e acesso Enterprise combina papéis centralizados, permissões de página/API e vinculação de contas SSO. As credenciais de conexão de monitoramento e rastreamento são armazenadas com criptografia, e o acesso exige verificação de permissões.

A observabilidade integrada adiciona um visualizador de rastreamento de inferência e painéis de latência, erros e uso de tokens informado. Configure as integrações de monitoramento e rastreamento compatíveis para habilitar essas visualizações.

O ajuste fino requer um ambiente de treinamento configurado separadamente nos Workers selecionados. Os métodos e o hardware compatíveis dependem da implantação. As extensões Enterprise exigem licença comercial.

</details>

[Comparação completa de Community e Enterprise](https://inference.readthedocs.io/pt-br/latest/enterprise.html) · [Visão geral do Enterprise](https://xinference.co/enterprise.html)

**Contato comercial** · [Formulário de contato Enterprise](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Serviços de inferência hospedados

Use a Model API do Xinference para LLMs, embeddings, OCR/análise de documentos e geração de vídeo sem operar infraestrutura de inferência. Os serviços a seguir têm operadores e locais de hospedagem distintos.

| Serviço | Operador | Local de hospedagem |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Operado pela equipe Xinference. | Austrália |
| [Tuas AI](https://tuas.ai) | Operado e gerenciado pela Tuas AI, powered by Xinference. | Singapura |

Xinference Cloud também oferece implantações dedicadas gerenciadas. Entre em contato com a equipe Xinference para discutir uma implantação dedicada e seu local de hospedagem.

## Participe do projeto

| Plataforma | Para que serve |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Relatar problemas e sugerir recursos. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Fazer perguntas e trocar ideias com outros usuários. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Conversar com a comunidade do Xinference. |
| [X](https://x.com/Xinference_ai) | Acompanhar notícias e lançamentos. |

## Citação

Se você usar o Xinference na sua pesquisa, cite [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

Agradecemos a todas as pessoas que contribuem para o Xinference. Abra seu primeiro pull request para adicionar um modelo, melhorar a documentação ou corrigir um problema. [Guia de contribuição](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Mosaico de avatares dos colaboradores do Xinference](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
