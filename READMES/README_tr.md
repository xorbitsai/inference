# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference (Xorbits Inference), açık kaynaklı dağıtık bir çıkarım platformudur.**

Modelleri yerel bir makineden dağıtık bir kümeye kadar heterojen donanımda dağıtın ve çalıştırın. Xinference, 400+ yerleşik model içerir: dil, görü, embedding, yeniden sıralama, görüntü, ses, video, karar modelleri (deneysel), 3D üretim (deneysel) ve dünya üretimi (deneysel). Flexible türü üzerinden geleneksel makine öğrenmesi modelleri dahil kendi modellerinizi kaydedin. Dağıtımları Web UI üzerinden yönetin; modellere OpenAI uyumlu API'ler, Python SDK veya CLI ile erişin.

[Hızlı başlangıç](#hızlı-başlangıç) · [Temel özellikler](#temel-özellikler) · [Karşılaştırma](#xinference-nasıl-karşılaştırılır) · [Kendi sunucunuzda barındırma](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [Dokümantasyon](https://inference.readthedocs.io/en/latest/) · [Model kataloğu](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Sürümler](https://github.com/xorbitsai/inference/releases) · [Kurumsal ve barındırılan hizmetler](#kurumsal-ve-barındırılan-hizmetler)

[![GitHub sürümü](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![PyPI sürümü](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Docker etiketi](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Python sürümleri](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![Python CI](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Apache 2.0 lisansı](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![GitHub yıldızları](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![GitHub fork sayısı](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![Katkıda bulunanlar](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Docker çekimleri](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Discord topluluğu](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Telegram topluluğu](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![Xinference'ı X'te takip edin](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**Diller** · [English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · **Türkçe** · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## Hızlı başlangıç

**Xinference 5.0 ile gelen yenilik.** Tek komutluk yükleyici ve AI Assistant içeren Docker Compose, Xinference ile birlikte Xagent'ı başlatır ve ayrılmış bir Qwen3.5 0.8B (Q4_K_M) modelini otomatik olarak yükler. [5.0'daki yenilikler](https://inference.readthedocs.io/en/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. Sunucuyu başlatın

Aşağıdaki pip örneği Xinference'ı bağımsız bir sunucu olarak başlatır. Docker dağıtımları için [AI Assistant içeren Docker Compose](https://inference.readthedocs.io/en/latest/getting_started/installation.html#installation-docker-compose) sayfasına bakın.

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

[http://127.0.0.1:9997](http://127.0.0.1:9997) adresini açın. Yeni bir örnekte, yönetici hesabı oluşturmak için sunucu günlüğünde yazdırılan kurulum jetonunu kullanın, ardından oturum açın. [İlk çalıştırma kurulumu](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. Bir sohbet modeli başlatın

**Launch Model** içinde `qwen3.5` arayın ve başlatma formunu açın. Donanımınıza uygun ayarları doldurmak için **Recommend configuration** düğmesine tıklayın. Öneriyi gözden geçirin ve **Deploy** düğmesine tıklayın.

Xinference, ilk başlatmada modeli indirir ve gereken motor bağımlılıklarını kurar.

![Önerilen yapılandırma uygulanmış tam Qwen3.5 başlatma formu](../assets/guide-launch-recommend-auto.webp)

### 3. İlk isteğinizi gönderin

Web UI'da bir istem denemek için dağıtılan modeli **Running Models** altında açın. İlk örnek, Model UID olarak `qwen3.5` kullanır. Örneğiniz farklı bir UID gösteriyorsa aşağıdaki `model` için o değeri kullanın. API'yi çağırmak için **API Key Management** altında bir anahtar oluşturun.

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

![Tamamlanmış bir yanıt gösteren qwen3.5 sohbet deneme alanı](../assets/guide-chat-en.webp)

## Temel özellikler

| Alan | Xinference'ın destekledikleri |
| --- | --- |
| Model kataloğu | 400+ yerleşik model; dil, görü, embedding, yeniden sıralama, görüntü, ses, video, karar modelleri (deneysel), 3D üretim (deneysel) ve dünya üretimi (deneysel). Geleneksel makine öğrenmesi için Flexible modeller dahil kendi modellerinizi kaydedin. [Model kataloğu](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| Motorlar ve donanım | Desteklenen LLM'ler için vLLM, SGLang, TRT-LLM, Transformers, llama.cpp, MLX veya [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata) seçin. Donanım desteği motora göre değişir; CPU, GPU, Apple Silicon ve desteklenen MLU yapılandırmalarını kapsar. Strata, bazı Qwen4-35B-A3B uzman ağırlıklarını sistem RAM'ine aktarabilir. [Arka uçlar](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [MLU desteği](https://github.com/xorbitsai/inference/pull/3693) |
| Dağıtık sunum | Tek bir makinede çalıştırın, worker ve replika ekleyin veya desteklenen bir motorla büyük bir modeli worker'lar arasında çalıştırın. Uyumlu dağıtımlar heterojen prefill/decode ayrımını destekler. [Dağıtık çıkarım](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D ayrımı](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| API'ler ve araçlar | Desteklendiği yerlerde akış ve araç çağırma ile OpenAI ve Anthropic uyumlu uç noktalar. Modelleri Web UI, CLI veya Python SDK üzerinden dağıtın ve yönetin. [İstemci kılavuzu](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [Araç çağırma](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| Performans ve işletim | Çalışan sohbet modellerinin performansını Web UI'da ölçün. Desteklenen dağıtımlar Xavier ile prefix cache paylaşabilir, seçili çalışma zamanı ayarlarını değiştirebilir ve replikaları tek tek yeniden yükleyebilir. [Performans testleri](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [Çalışma zamanı yapılandırması](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| Diller | Web UI'ı İngilizce, Basitleştirilmiş Çince, Geleneksel Çince, Japonca veya Korece kullanın. README on bir dilde sunulur. |

## Xinference nasıl karşılaştırılır

| Yetenek | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **Bağımsız (Kubernetes yok)** | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Destekleniyor][compare-supported] |
| **Çok düğümlü çıkarım** | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] |
| **CPU / GPU / Apple Metal** | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Kısmi veya entegrasyon yoluyla][compare-partial] | ![Kısmi veya entegrasyon yoluyla][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Kısmi veya entegrasyon yoluyla][compare-partial] | ![Kısmi veya entegrasyon yoluyla][compare-partial] |
| **CUDA ↔ Metal prefill/decode** | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Belgelenmiş destek yok][compare-undocumented] | ![Belgelenmiş destek yok][compare-undocumented] |
| **Tek model kimliği altında karışık motorlar** | ![Destekleniyor][compare-supported] | ![Kısmi veya entegrasyon yoluyla][compare-partial] | ![Kısmi veya entegrasyon yoluyla][compare-partial] | ![Kısmi veya entegrasyon yoluyla][compare-partial] |
| **GPU ağırlıklarını yeniden kullanarak kademeli yeniden yapılandırma** | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Belgelenmiş destek yok][compare-undocumented] | ![Belgelenmiş destek yok][compare-undocumented] |
| Model kataloğu | ![Destekleniyor][compare-supported] 400+ | ![Destekleniyor][compare-supported] | ![Kısmi veya entegrasyon yoluyla][compare-partial] | ![Kısmi veya entegrasyon yoluyla][compare-partial] |
| Model dağıtımı Web UI | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Kısmi veya entegrasyon yoluyla][compare-partial] | ![Belgelenmiş destek yok][compare-undocumented] |
| Embedding ve yeniden sıralama | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] |
| Görüntü ve video üretimi | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Destekleniyor][compare-supported] |
| Konuşma tanıma ve sentez | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Kısmi veya entegrasyon yoluyla][compare-partial] |
| Karar API'leri (seçim / evet-hayır / puan) | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Destekleniyor][compare-supported] |
| Görüntüden 3D mesh üretimi | ![Destekleniyor][compare-supported] | ![Destekleniyor][compare-supported] | ![Belgelenmiş destek yok][compare-undocumented] | ![Belgelenmiş destek yok][compare-undocumented] |

![][compare-supported] Destekleniyor · ![][compare-partial] Kısmi veya entegrasyon yoluyla · ![][compare-undocumented] Belgelenmiş destek yok

<details>
<summary>Kapsam ve kaynaklar</summary>

Açık kaynak sürümlerde belgelenmiş özelliklere dayanır. Motor ve donanım desteği modele göre değişir. CUDA ↔ Metal prefill/decode, uyumlu bir model ve motor çifti gerektirir. Karar ve 3D satırları yerleşik sunum API'lerini kapsar. Xinference karar ve 3D modelleri ile Dynamo v1.7.0 karar API'leri deneyseldir.

Xinference, farklı motorlara sahip replikaları tek bir model kimliği altında eşzamanlı sunabilir. LocalAI, tek bir model adı altında sıralı bir yük devretme zinciri kullanır ve istekleri ilk kullanılabilir hedefe gönderir. KServe ve Dynamo, ayrı dağıtımlar arasında yönlendirme yapabilir. GPU ağırlıklarının yeniden kullanımı, desteklenen vLLM ve SGLang yapılandırmaları için geçerlidir.

- **Xinference** · [Model kataloğu](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [Arka uçlar](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [Dağıtık çıkarım](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [CUDA ve Metal üzerinde motorlar arası P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [Replika motor geçersiz kılmaları](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [Kademeli yeniden yapılandırma](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [Karar kılavuzu](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [3D kılavuzu](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [Model ve dağıtım özellikleri](https://localai.io/docs/features/index.html) · [Arka uçlar ve donanım](https://localai.io/docs/reference/index.print.html) · [Dağıtık kip](https://localai.io/docs/features/distributed-mode/) · [Model takma adları ve yük devretme](https://localai.io/docs/features/model-failover/index.html) · [Karar API'si](https://localai.io/docs/api/decisions/) · [3D üretim](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [Dağıtım ve donanım](https://kserve.github.io/website/docs/intro) · [Yerleşik üretken çalışma zamanları](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Kubeflow model kataloğu](https://www.kubeflow.org/docs/components/hub/installation/) · [Kubeflow Web UI](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [Canary dağıtımları](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [Sunum çalışma zamanları](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [Dağıtım, donanım ve motorlar](https://docs.dynamo.nvidia.com/dynamo) · [Dağıtım tarifleri](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [Görüntü, video ve konuşma üretimi](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [Embedding ve yeniden sıralama desteği](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [Çoklu dağıtım yönlendirmesi](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [Karar API'leri (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## Son güncellemeler

[v5.1.0 sürüm notlarını okuyun](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>Son iki sürümde eklenen yerleşik modeller (v5.0 ve v5.1)</summary>

- [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) için yerleşik destek: [#6531](https://github.com/xorbitsai/inference/pull/6531)
- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) için yerleşik destek: [#6499](https://github.com/xorbitsai/inference/pull/6499)
- [MinerU2.5 Pro 2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) için yerleşik destek: [#6493](https://github.com/xorbitsai/inference/pull/6493)
- [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) için yerleşik destek: [#6483](https://github.com/xorbitsai/inference/pull/6483)
- [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B) için yerleşik destek: [#6468](https://github.com/xorbitsai/inference/pull/6468)
- [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) için yerleşik destek: [#6446](https://github.com/xorbitsai/inference/pull/6446)
- Confucius4-R2T2 serisi için yerleşik destek ([Safetensors](https://huggingface.co/netease-youdao/Confucius4-R2T2), [GGUF](https://huggingface.co/netease-youdao/Confucius4-R2T2-GGUF)): [#6437](https://github.com/xorbitsai/inference/pull/6437)
- VibeVoice-ASR-Streaming serisi için yerleşik destek ([1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B), [7B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B)): [#6435](https://github.com/xorbitsai/inference/pull/6435)
- WeMM-Embedding-Omni serisi için yerleşik destek ([0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B), [3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B), [5B](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B), [9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B), [35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)): [#6432](https://github.com/xorbitsai/inference/pull/6432)
- [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) için yerleşik destek: [#6429](https://github.com/xorbitsai/inference/pull/6429)
- Cohere Transcribe 2 serisi için yerleşik destek ([2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)): [#6411](https://github.com/xorbitsai/inference/pull/6411)
- ZooWork Instinct Reranker serisi için yerleşik destek ([0.8B](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b), [2B](https://huggingface.co/srpone/zoowork-instinct-reranker-2b), [4B](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)): [#6373](https://github.com/xorbitsai/inference/pull/6373)
- Tencent Yuanbao Reranker v1.5 serisi için yerleşik destek ([0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B), [2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)): [#6372](https://github.com/xorbitsai/inference/pull/6372)
- Ovis Embedding serisi için yerleşik destek ([Omni 3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B), [VL 2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B), [VL 9B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B)): [#6371](https://github.com/xorbitsai/inference/pull/6371)
- Nemotron 3.5 Rerank serisi için yerleşik destek ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4)): [#6369](https://github.com/xorbitsai/inference/pull/6369)
- OpenEmbed serisi için yerleşik destek ([0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B), [2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B), [4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B), [9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B)): [#6362](https://github.com/xorbitsai/inference/pull/6362)
- [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) için yerleşik destek: [#6344](https://github.com/xorbitsai/inference/pull/6344)
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) için yerleşik destek: [#6323](https://github.com/xorbitsai/inference/pull/6323)
- [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) için yerleşik destek: [#6306](https://github.com/xorbitsai/inference/pull/6306)
- [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) için yerleşik destek: [#6288](https://github.com/xorbitsai/inference/pull/6288)
- [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer) için yerleşik destek: [#6284](https://github.com/xorbitsai/inference/pull/6284)
- [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) için yerleşik destek: [#6269](https://github.com/xorbitsai/inference/pull/6269)
- D3 serisi için yerleşik destek ([D3](https://huggingface.co/vllm-sr/d3), [Edge](https://huggingface.co/vllm-sr/d3-edge), [Flash](https://huggingface.co/vllm-sr/d3-flash), [Lite](https://huggingface.co/vllm-sr/d3-lite), [Mini](https://huggingface.co/vllm-sr/d3-mini), [Nano](https://huggingface.co/vllm-sr/d3-nano)): [#6262](https://github.com/xorbitsai/inference/pull/6262)
- [Clef Omni](https://huggingface.co/Cloudflare/clef-omni) için yerleşik destek: [#6262](https://github.com/xorbitsai/inference/pull/6262)
- OCRia serisi için yerleşik destek ([OCRia-1](https://huggingface.co/llamaindex/OCRia-1), [OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)): [#6250](https://github.com/xorbitsai/inference/pull/6250)
- [Clef Flash](https://huggingface.co/Cloudflare/clef-flash) için yerleşik destek: [#6246](https://github.com/xorbitsai/inference/pull/6246)
- [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) için yerleşik destek: [#6229](https://github.com/xorbitsai/inference/pull/6229)
- [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) için yerleşik destek: [#6221](https://github.com/xorbitsai/inference/pull/6221)
- FireRedASR2 serisi için yerleşik destek ([AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED), [LLM](https://huggingface.co/FireRedTeam/FireRedASR2-LLM)): [#6219](https://github.com/xorbitsai/inference/pull/6219)
- [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) için yerleşik destek: [#6218](https://github.com/xorbitsai/inference/pull/6218)
- LightOnOCR-3 serisi için yerleşik destek ([0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B), [1B](https://huggingface.co/lightonai/LightOnOCR-3-1B), [4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)): [#6212](https://github.com/xorbitsai/inference/pull/6212)
- Hy-MT3 serisi için yerleşik destek ([1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B), [7B](https://huggingface.co/tencent/Hy-MT3-7B), [30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)): [#6211](https://github.com/xorbitsai/inference/pull/6211)
- Phai-M1 serisi için yerleşik destek ([Dev](https://huggingface.co/PhaiModelLab/Phai-M1), [Distilled](https://huggingface.co/PhaiModelLab/Phai-M1)): [#6210](https://github.com/xorbitsai/inference/pull/6210)
- SenseNova-U1.6-8B-MoT serisi için yerleşik destek ([Base](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [Native](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native), [GGUF](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)): [#6209](https://github.com/xorbitsai/inference/pull/6209)
- LTX-2.5 serisi için yerleşik destek ([Distilled](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), [Dev](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)): [#6202](https://github.com/xorbitsai/inference/pull/6202)
- [Oruk-Fourier-2B](https://huggingface.co/oruk/oruk-fourier-2b) için yerleşik destek: [#6177](https://github.com/xorbitsai/inference/pull/6177)
- Nemotron 3.5 Embed serisi için yerleşik destek ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4), [8B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4)): [#6148](https://github.com/xorbitsai/inference/pull/6148), [#6368](https://github.com/xorbitsai/inference/pull/6368)

</details>

## Model performans testleri

**Performance Tests** bölümünü açın, çalışan bir sohbet modeli seçin ve test etmek istediğiniz eşzamanlılık düzeylerini ayarlayın. Bir sunum yapılandırması seçmeden önce iş hacmini, ilk jetona kadar geçen süreyi ve çıktı jetonu başına süreyi karşılaştırın. [Performans testi kılavuzu](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![Farklı eşzamanlılık düzeylerinde iş hacmi ve gecikmeyi karşılaştıran Web UI performans testi grafikleri](../assets/guide-benchmark-en.webp)

*Yerel bir Qwen3.5-0.8B çalıştırmasından örnek. Performans donanıma, motora ve iş yüküne bağlıdır.*

## Xinference kullanımı

| Şunu yapmak istiyorsanız… | Buradan başlayın |
| --- | --- |
| Linux, macOS veya Windows'a kurmak | [Tek komutluk yükleyici](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [Kurulum kılavuzu](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| Bir konteynerde veya Kubernetes üzerinde çalıştırmak | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| Kendi modelinizi kaydetmek | [Özel modeller](https://inference.readthedocs.io/en/latest/models/custom.html) |
| Bir uygulamayı bağlamak | [OpenAI uyumlu API'ler](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**Uygulamalar ve çerçeveler** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Kurumsal ve barındırılan hizmetler

### Xinference Enterprise

Xinference Enterprise, açık kaynak çıkarım platformuna etkin/yedek yüksek erişilebilirlik, merkezi güvenlik ve erişim yönetişimi ile tümleşik gözlemlenebilirlik ekler. Kendi bulutunuzda veya veri merkezinizde dağıtın.

Enterprise, daha büyük dağıtımlar için bir teslim seçeneği olarak SaaS sürümünü içerir.

| Yetenek | Açık kaynak | **Enterprise** |
| --- | :---: | :---: |
| **Etkin/yedek kontrol düzlemi ve otomatik yük devretme** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **Merkezi roller ve sayfa/API izinleri** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **Kurumsal SSO ve hesap bağlama** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **Çıkarım izleme ve kullanım analitiği konsolu** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **GPU havuzları ve replika sınırlarıyla otomatik ölçekleme** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **Birden fazla veritabanı arka ucu** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **OpenAI uyumlu Batch / Files API'leri** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| **İnce ayar işleri ve checkpoint'ten devam** | ![Dahil değil][compare-undocumented] | ![Dahil][compare-supported] |
| Çok motorlu, heterojen ve dağıtık sunum | ![Dahil][compare-supported] | ![Dahil][compare-supported] |
| Web UI / CLI / OpenAI uyumlu API'ler | ![Dahil][compare-supported] | ![Dahil][compare-supported] |
| Hesaplar / API anahtarları / OIDC ile oturum açma | ![Dahil][compare-supported] | ![Dahil][compare-supported] |
| Metrikler / günlükler / denetim / OpenTelemetry dışa aktarma | ![Dahil][compare-supported] | ![Dahil][compare-supported] |
| Çevrimiçi elle replika ölçekleme | ![Dahil][compare-supported] | ![Dahil][compare-supported] |

![Dahil][compare-supported] Dahil · ![Dahil değil][compare-undocumented] Dahil değil

<details>
<summary>Kapsam ve dağıtım gereksinimleri</summary>

Karşılaştırma, sürümlere yerleşik özellikleri kapsar. Model, motor ve donanım kullanılabilirliği dağıtıma bağlıdır.

Otomatik ölçekleme; desteklenen embedding, yeniden sıralama, görüntü, video ve ses modeli/motor kombinasyonları için kullanılabilir. GPU kaynaklarını, replika sınırlarını ve ölçekleme eşiklerini yapılandırın. Geçerli politika otomatik yerleşim ve replika başına bir GPU kullanır.

Yüksek erişilebilirlik, veritabanı destekli lider seçimi ve fencing ile etkin/yedek adaylar kullanır. Sağlıklı Worker'lar üzerindeki desteklenen çalışan modeller, devralma sırasında yüklü kalabilir. Bunu paylaşılan bir veritabanı ve bir yük dengeleyici veya sanal IP ile etkinleştirin; istekleri yeniden oynatmaz ve başarısız bir Worker'ı kurtarmaz.

Enterprise güvenlik ve erişim yönetişimi; merkezi yönetilen roller, sayfa/API izinleri ve SSO hesap bağlamalarını birleştirir. İzleme ve tracing bağlantı kimlik bilgileri şifrelenir ve erişim izin denetiminden geçer.

Tümleşik gözlemlenebilirlik; bir çıkarım iz tarayıcısı ile istek gecikmesi, hatalar ve bildirilen jeton kullanımı için panolar ekler. Bu görünümleri açmak için desteklenen izleme ve tracing entegrasyonlarını yapılandırın.

İnce ayar, seçili Worker'larda ayrı yapılandırılmış bir eğitim ortamı gerektirir. Desteklenen eğitim yöntemleri ve donanım dağıtıma bağlıdır. Enterprise uzantıları ticari lisans gerektirir.

</details>

[Community ve Enterprise karşılaştırması](https://inference.readthedocs.io/en/latest/enterprise.html) · [Enterprise genel bakış](https://xinference.co/enterprise.html)

**İş talepleri** · [Enterprise talep formu](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### Barındırılan çıkarım hizmetleri

Çıkarım altyapısı işletmeden LLM'ler, embedding'ler, OCR/belge ayrıştırma ve video üretimi için Xinference Model API'yi kullanın. Aşağıdaki hizmetlerin işletmecileri ve barındırma konumları farklıdır.

| Hizmet | İşletmeci | Barındırma konumu |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Xinference ekibi tarafından işletilir. | Avustralya |
| [Tuas AI](https://tuas.ai) | Tuas AI tarafından işletilir ve yönetilir; Xinference ile güçlendirilmiştir. | Singapur |

Xinference Cloud ayrıca yönetilen ayrılmış dağıtımlar sunar. Ayrılmış bir dağıtımı ve barındırma konumunu görüşmek için Xinference ekibiyle iletişime geçin.

## Katkıda bulunmak

| Platform | Ne işe yarar |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | Hata bildirin ve özellik isteyin. |
| [Discord](https://discord.gg/Xw9tszSkr5) | Soru sorun ve Xinference'ı diğer kullanıcılarla tartışın. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Xinference topluluğuyla sohbet edin. |
| [X](https://x.com/Xinference_ai) | Proje haberlerini ve sürümleri takip edin. |

## Atıf

Xinference'ı araştırmanızda kullanıyorsanız lütfen [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/) kaynağına atıf yapın.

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

## Katkıda bulunanlar

Xinference'ı geliştirmeye yardım eden herkese teşekkürler. Bir model eklemek, dokümantasyonu iyileştirmek veya bir hatayı düzeltmek için ilk pull request'inizi açın. [Katkı kılavuzunu okuyun](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html).

[![Xinference katkıda bulunanların avatar duvarı](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
