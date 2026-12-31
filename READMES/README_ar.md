# ![Xinference](../assets/xinference-banner-platform-types.webp)

<div dir="rtl" lang="ar">

**إن Xinference (أو Xorbits Inference) منصة مفتوحة المصدر للاستدلال (inference) الموزَّع.**

انشر النماذج وشغّلها على عتاد متنوع، من جهاز محلي واحد حتى عنقود (cluster) موزَّع. يضم Xinference أكثر من 400 نموذج مدمج للغة والرؤية والتضمينات (embeddings) وإعادة الترتيب (reranking) والصور والصوت والفيديو ونماذج القرار (تجريبية) والتوليد ثلاثي الأبعاد (تجريبي) وتوليد العوالم (تجريبي). يمكنك تسجيل نماذجك الخاصة، ومنها نماذج تعلم الآلة التقليدية عبر النوع Flexible. أدِر عمليات النشر من واجهة الويب (Web UI)، واستخدم النماذج عبر واجهات برمجية متوافقة مع OpenAI، أو عبر Python SDK، أو سطر الأوامر (CLI).

[البدء السريع](#البدء-السريع) · [الميزات الرئيسية](#الميزات-الرئيسية) · [المقارنة](#مقارنة-xinference-بغيره) · [الاستضافة الذاتية](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [التوثيق](https://inference.readthedocs.io/en/latest/) · [فهرس النماذج](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [الإصدارات](https://github.com/xorbitsai/inference/releases) · [الخدمات المؤسسية والمستضافة](#الخدمات-المؤسسية-والمستضافة)

</div>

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

<div dir="rtl" lang="ar">

**اللغات** · <span dir="ltr">[English](../README.md) · [日本語](./README_ja_JP.md) · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · **العربية** · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)</span>

## البدء السريع

**جديد في Xinference 5.0:** يشغّل المثبِّت ذو الأمر الواحد، وكذلك Docker Compose مع المساعد الذكي (AI Assistant)، أداةَ Xagent إلى جانب Xinference، ويُطلقان تلقائيًا نموذج Qwen3.5 0.8B (بتكميم Q4_K_M) مخصصًا له. [ما الجديد في الإصدار 5.0](https://inference.readthedocs.io/en/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. شغّل الخادم

يشغّل مثال pip أدناه Xinference خادمًا مستقلًا. لعمليات النشر عبر Docker، راجع [Docker Compose مع المساعد الذكي](https://inference.readthedocs.io/en/latest/getting_started/installation.html#installation-docker-compose).

</div>

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

<div dir="rtl" lang="ar">

افتح [http://127.0.0.1:9997](http://127.0.0.1:9997). في التثبيت الجديد، استخدم رمز الإعداد (setup token) المطبوع في سجل الخادم لإنشاء حساب مدير، ثم سجّل الدخول. [إعداد التشغيل الأول](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. أطلق نموذج محادثة

في صفحة **Launch Model**، ابحث عن `qwen3.5` وافتح استمارة الإطلاق الخاصة به. انقر **Recommend configuration** لملء الإعدادات المناسبة لعتادك، ثم راجع التوصية وانقر **Deploy**.

ينزّل Xinference النموذج ويثبّت ما يحتاجه المحرك من التبعيات عند الإطلاق الأول.

![نموذج إطلاق Qwen3.5 كاملًا بعد تطبيق الإعدادات الموصى بها](../assets/guide-launch-recommend-auto.webp)

### 3. أرسل طلبك الأول

افتح النموذج المنشور في **Running Models** لتجربة موجِّه (prompt) في واجهة الويب. يستخدم المثيل الأول `qwen3.5` معرّفًا للنموذج (Model UID). إذا ظهر لديك معرّف مختلف، فاستخدمه قيمةً لـ `model` أدناه. أنشئ مفتاحًا من **API Key Management** لاستدعاء الواجهة البرمجية (API).

</div>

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

<div dir="rtl" lang="ar">

![ساحة تجربة المحادثة مع qwen3.5 وفيها رد مكتمل](../assets/guide-chat-en.webp)

## الميزات الرئيسية

| المجال | ما يدعمه Xinference |
| --- | --- |
| فهرس النماذج | أكثر من 400 نموذج مدمج للغة والرؤية والتضمينات وإعادة الترتيب والصور والصوت والفيديو ونماذج القرار (تجريبية) والتوليد ثلاثي الأبعاد (تجريبي) وتوليد العوالم (تجريبي). سجّل نماذجك الخاصة، ومنها نماذج Flexible لتعلم الآلة التقليدي. [فهرس النماذج](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| المحركات والعتاد | اختر vLLM أو SGLang أو TRT-LLM أو Transformers أو llama.cpp أو MLX أو [Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata) للنماذج اللغوية الكبيرة (LLM) المدعومة. يختلف دعم العتاد بحسب المحرك، ويشمل المعالج المركزي (CPU) ووحدات معالجة الرسوميات (GPU) وApple Silicon وإعدادات MLU المدعومة. يستطيع Strata نقل بعض أوزان الخبراء (expert weights) في Qwen4-35B-A3B إلى ذاكرة النظام (RAM). [المحركات الخلفية](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [دعم MLU](https://github.com/xorbitsai/inference/pull/3693) |
| الخدمة الموزَّعة | شغّل على جهاز واحد، أو أضف عُمّالًا (workers) ونسخًا متماثلة (replicas)، أو شغّل نموذجًا كبيرًا موزَّعًا على عدة عُمّال بمحرك مدعوم. تدعم عمليات النشر المتوافقة فصل مرحلتَي التعبئة المسبقة وفك الترميز (prefill/decode) على عتاد غير متجانس. [الاستدلال الموزَّع](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [فصل P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| الواجهات البرمجية والأدوات | نقاط نهاية متوافقة مع OpenAI وAnthropic، مع البث (streaming) واستدعاء الأدوات (tool calling) حيث يكونان مدعومين. انشر النماذج وأدِرها عبر واجهة الويب أو سطر الأوامر أو Python SDK. [دليل العميل](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [استدعاء الأدوات](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| الأداء والتشغيل | اختبر أداء نماذج المحادثة العاملة من واجهة الويب. تستطيع عمليات النشر المدعومة مشاركة ذاكرة التخزين المؤقت للبادئات (prefix cache) عبر Xavier، وتغيير بعض إعدادات وقت التشغيل، وإعادة تحميل النسخ المتماثلة واحدة تلو الأخرى. [اختبارات الأداء](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [إعدادات وقت التشغيل](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| اللغات | تتوفر واجهة الويب بالإنجليزية والصينية المبسطة والصينية التقليدية واليابانية والكورية. ويتوفر ملف README بإحدى عشرة لغة. |

## مقارنة Xinference بغيره

| القدرة | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **تشغيل مستقل (دون Kubernetes)** | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![مدعوم][compare-supported] |
| **استدلال على عدة عُقد** | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] |
| **CPU / GPU / Apple Metal** | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![جزئي أو عبر تكامل][compare-partial] | ![جزئي أو عبر تكامل][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![جزئي أو عبر تكامل][compare-partial] | ![جزئي أو عبر تكامل][compare-partial] |
| **التعبئة المسبقة وفك الترميز بين CUDA وMetal** | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![لا دعم موثَّق][compare-undocumented] | ![لا دعم موثَّق][compare-undocumented] |
| **محركات مختلطة تحت معرّف نموذج واحد** | ![مدعوم][compare-supported] | ![جزئي أو عبر تكامل][compare-partial] | ![جزئي أو عبر تكامل][compare-partial] | ![جزئي أو عبر تكامل][compare-partial] |
| **إعادة ضبط متدرجة مع إعادة استخدام الأوزان في GPU** | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![لا دعم موثَّق][compare-undocumented] | ![لا دعم موثَّق][compare-undocumented] |
| فهرس النماذج | ![مدعوم][compare-supported] 400+ | ![مدعوم][compare-supported] | ![جزئي أو عبر تكامل][compare-partial] | ![جزئي أو عبر تكامل][compare-partial] |
| واجهة ويب لنشر النماذج | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![جزئي أو عبر تكامل][compare-partial] | ![لا دعم موثَّق][compare-undocumented] |
| التضمينات وإعادة الترتيب | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] |
| توليد الصور والفيديو | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![مدعوم][compare-supported] |
| التعرف على الكلام وتوليده | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![جزئي أو عبر تكامل][compare-partial] |
| واجهات القرار البرمجية (اختيار / نعم-لا / درجة) | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![مدعوم][compare-supported] |
| توليد مجسّم ثلاثي الأبعاد من صورة | ![مدعوم][compare-supported] | ![مدعوم][compare-supported] | ![لا دعم موثَّق][compare-undocumented] | ![لا دعم موثَّق][compare-undocumented] |

![][compare-supported] مدعوم · ![][compare-partial] جزئي أو عبر تكامل · ![][compare-undocumented] لا دعم موثَّق

<details>
<summary>النطاق والمصادر</summary>

تستند المقارنة إلى الميزات الموثَّقة في الإصدارات مفتوحة المصدر. يختلف دعم المحركات والعتاد بحسب النموذج. يتطلب فصل التعبئة المسبقة وفك الترميز بين CUDA وMetal زوجًا متوافقًا من النموذج والمحرك. يغطي صفّا القرار والتوليد ثلاثي الأبعاد واجهات الخدمة المدمجة. نماذج القرار والتوليد ثلاثي الأبعاد في Xinference، وواجهات القرار في Dynamo v1.7.0، تجريبية.

يستطيع Xinference تقديم نسخ متماثلة بمحركات مختلفة في الوقت نفسه تحت معرّف نموذج واحد. يستخدم LocalAI سلسلة تحويل احتياطي (failover) مرتبة تحت اسم نموذج واحد، ويرسل الطلبات إلى أول هدف متاح. يستطيع KServe وDynamo التوجيه بين عمليات نشر منفصلة. تنطبق إعادة استخدام الأوزان في GPU على إعدادات vLLM وSGLang المدعومة.

- **Xinference** · [فهرس النماذج](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [المحركات الخلفية](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [الاستدلال الموزَّع](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [فصل P/D بين المحركات على CUDA وMetal](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [تخصيص محرك لكل نسخة متماثلة](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [إعادة الضبط المتدرجة](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [دليل القرار](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [دليل التوليد ثلاثي الأبعاد](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [ميزات النماذج والنشر](https://localai.io/docs/features/index.html) · [المحركات الخلفية والعتاد](https://localai.io/docs/reference/index.print.html) · [الوضع الموزَّع](https://localai.io/docs/features/distributed-mode/) · [الأسماء البديلة للنماذج والتحويل الاحتياطي](https://localai.io/docs/features/model-failover/index.html) · [واجهة القرارات](https://localai.io/docs/api/decisions/) · [التوليد ثلاثي الأبعاد](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [النشر والعتاد](https://kserve.github.io/website/docs/intro) · [بيئات التشغيل التوليدية المدمجة](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [فهرس نماذج Kubeflow](https://www.kubeflow.org/docs/components/hub/installation/) · [واجهة ويب Kubeflow](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [عمليات النشر التجريبية (canary)](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [بيئات تشغيل الخدمة](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [النشر والعتاد والمحركات](https://docs.dynamo.nvidia.com/dynamo) · [وصفات النشر](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [توليد الصور والفيديو والكلام](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [دعم التضمينات وإعادة الترتيب](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [التوجيه بين عدة عمليات نشر](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [واجهات القرار (v1.7.0)](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## آخر التحديثات

[اقرأ ملاحظات الإصدار v5.1.0](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>النماذج المدمجة المضافة في آخر إصدارين (v5.0 وv5.1)</summary>

- دعم مدمج لـ [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro): [#6531](https://github.com/xorbitsai/inference/pull/6531)
- دعم مدمج لـ [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214): [#6499](https://github.com/xorbitsai/inference/pull/6499)
- دعم مدمج لـ [MinerU2.5 Pro 2605](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B): [#6493](https://github.com/xorbitsai/inference/pull/6493)
- دعم مدمج لـ [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash): [#6483](https://github.com/xorbitsai/inference/pull/6483)
- دعم مدمج لـ [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B): [#6468](https://github.com/xorbitsai/inference/pull/6468)
- دعم مدمج لـ [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B): [#6446](https://github.com/xorbitsai/inference/pull/6446)
- دعم مدمج لسلسلة Confucius4-R2T2 ([Safetensors](https://huggingface.co/netease-youdao/Confucius4-R2T2), [GGUF](https://huggingface.co/netease-youdao/Confucius4-R2T2-GGUF)): [#6437](https://github.com/xorbitsai/inference/pull/6437)
- دعم مدمج لسلسلة VibeVoice-ASR-Streaming ([1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B), [7B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B)): [#6435](https://github.com/xorbitsai/inference/pull/6435)
- دعم مدمج لسلسلة WeMM-Embedding-Omni ([0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B), [3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-3B), [5B](https://huggingface.co/tencent/WeMM-Embedding-Omni-5B), [9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-9B), [35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)): [#6432](https://github.com/xorbitsai/inference/pull/6432)
- دعم مدمج لـ [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev): [#6429](https://github.com/xorbitsai/inference/pull/6429)
- دعم مدمج لسلسلة Cohere Transcribe 2 ([2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)): [#6411](https://github.com/xorbitsai/inference/pull/6411)
- دعم مدمج لسلسلة ZooWork Instinct Reranker ([0.8B](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b), [2B](https://huggingface.co/srpone/zoowork-instinct-reranker-2b), [4B](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)): [#6373](https://github.com/xorbitsai/inference/pull/6373)
- دعم مدمج لسلسلة Tencent Yuanbao Reranker v1.5 ([0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B), [2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)): [#6372](https://github.com/xorbitsai/inference/pull/6372)
- دعم مدمج لسلسلة Ovis Embedding ([Omni 3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B), [VL 2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B), [VL 9B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B)): [#6371](https://github.com/xorbitsai/inference/pull/6371)
- دعم مدمج لسلسلة Nemotron 3.5 Rerank ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4)): [#6369](https://github.com/xorbitsai/inference/pull/6369)
- دعم مدمج لسلسلة OpenEmbed ([0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B), [2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B), [4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B), [9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B)): [#6362](https://github.com/xorbitsai/inference/pull/6362)
- دعم مدمج لـ [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B): [#6344](https://github.com/xorbitsai/inference/pull/6344)
- دعم مدمج لـ [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): [#6323](https://github.com/xorbitsai/inference/pull/6323)
- دعم مدمج لـ [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8): [#6306](https://github.com/xorbitsai/inference/pull/6306)
- دعم مدمج لـ [Pixal3D](https://huggingface.co/TencentARC/Pixal3D): [#6288](https://github.com/xorbitsai/inference/pull/6288)
- دعم مدمج لـ [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer): [#6284](https://github.com/xorbitsai/inference/pull/6284)
- دعم مدمج لـ [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B): [#6269](https://github.com/xorbitsai/inference/pull/6269)
- دعم مدمج لسلسلة D3 ([D3](https://huggingface.co/vllm-sr/d3), [Edge](https://huggingface.co/vllm-sr/d3-edge), [Flash](https://huggingface.co/vllm-sr/d3-flash), [Lite](https://huggingface.co/vllm-sr/d3-lite), [Mini](https://huggingface.co/vllm-sr/d3-mini), [Nano](https://huggingface.co/vllm-sr/d3-nano)): [#6262](https://github.com/xorbitsai/inference/pull/6262)
- دعم مدمج لـ [Clef Omni](https://huggingface.co/Cloudflare/clef-omni): [#6262](https://github.com/xorbitsai/inference/pull/6262)
- دعم مدمج لسلسلة OCRia ([OCRia-1](https://huggingface.co/llamaindex/OCRia-1), [OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)): [#6250](https://github.com/xorbitsai/inference/pull/6250)
- دعم مدمج لـ [Clef Flash](https://huggingface.co/Cloudflare/clef-flash): [#6246](https://github.com/xorbitsai/inference/pull/6246)
- دعم مدمج لـ [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1): [#6229](https://github.com/xorbitsai/inference/pull/6229)
- دعم مدمج لـ [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize): [#6221](https://github.com/xorbitsai/inference/pull/6221)
- دعم مدمج لسلسلة FireRedASR2 ([AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED), [LLM](https://huggingface.co/FireRedTeam/FireRedASR2-LLM)): [#6219](https://github.com/xorbitsai/inference/pull/6219)
- دعم مدمج لـ [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design): [#6218](https://github.com/xorbitsai/inference/pull/6218)
- دعم مدمج لسلسلة LightOnOCR-3 ([0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B), [1B](https://huggingface.co/lightonai/LightOnOCR-3-1B), [4B](https://huggingface.co/lightonai/LightOnOCR-3-4B)): [#6212](https://github.com/xorbitsai/inference/pull/6212)
- دعم مدمج لسلسلة Hy-MT3 ([1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B), [7B](https://huggingface.co/tencent/Hy-MT3-7B), [30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)): [#6211](https://github.com/xorbitsai/inference/pull/6211)
- دعم مدمج لسلسلة Phai-M1 ([Dev](https://huggingface.co/PhaiModelLab/Phai-M1), [Distilled](https://huggingface.co/PhaiModelLab/Phai-M1)): [#6210](https://github.com/xorbitsai/inference/pull/6210)
- دعم مدمج لسلسلة SenseNova-U1.6-8B-MoT ([Base](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [Native](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native), [GGUF](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF)): [#6209](https://github.com/xorbitsai/inference/pull/6209)
- دعم مدمج لسلسلة LTX-2.5 ([Distilled](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), [Dev](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)): [#6202](https://github.com/xorbitsai/inference/pull/6202)
- دعم مدمج لـ [Oruk-Fourier-2B](https://huggingface.co/oruk/oruk-fourier-2b): [#6177](https://github.com/xorbitsai/inference/pull/6177)
- دعم مدمج لسلسلة Nemotron 3.5 Embed ([1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16), [1B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4), [8B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16), [8B NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4)): [#6148](https://github.com/xorbitsai/inference/pull/6148), [#6368](https://github.com/xorbitsai/inference/pull/6368)

</details>

## اختبارات أداء النماذج

افتح **Performance Tests**، واختر نموذج محادثة قيد التشغيل، وحدد مستويات التزامن (concurrency) التي تريد اختبارها. قارن الإنتاجية (throughput)، وزمن ظهور أول رمز (time to first token)، والزمن لكل رمز ناتج (time per output token)، قبل اختيار إعدادات الخدمة. [دليل اختبار الأداء](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![مخططات اختبار الأداء في واجهة الويب تقارن الإنتاجية وزمن الاستجابة عند مستويات تزامن مختلفة](../assets/guide-benchmark-en.webp)

*مثال من تشغيل محلي للنموذج Qwen3.5-0.8B. يعتمد الأداء على العتاد والمحرك وحِمل العمل.*

## استخدام Xinference

| إذا أردت أن… | فابدأ من هنا |
| --- | --- |
| تثبّته على Linux أو macOS أو Windows | [المثبِّت ذو الأمر الواحد](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [دليل التثبيت](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| تشغّله في حاوية أو على Kubernetes | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| تسجّل نموذجك الخاص | [النماذج المخصصة](https://inference.readthedocs.io/en/latest/models/custom.html) |
| تربطه بتطبيق | [واجهات برمجية متوافقة مع OpenAI](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**التطبيقات وأطر العمل** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## الخدمات المؤسسية والمستضافة

### Xinference Enterprise

يضيف Xinference Enterprise إلى منصة الاستدلال مفتوحة المصدر توافرًا عاليًا بنمط نشط/احتياطي (active/standby)، وحوكمة مركزية للأمان والوصول، ومراقبة متكاملة (observability). انشره في سحابتك الخاصة أو في مركز بياناتك.

تشمل نسخة Enterprise إصدار SaaS خيارًا للتسليم في عمليات النشر الأكبر.

| القدرة | مفتوح المصدر | **Enterprise** |
| --- | :---: | :---: |
| **مستوى تحكم نشط/احتياطي مع تحويل احتياطي تلقائي** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **أدوار مركزية وصلاحيات على الصفحات والواجهات البرمجية** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **تسجيل دخول موحد مؤسسي (SSO) وربط الحسابات** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **تتبّع الاستدلال ولوحة تحليلات الاستخدام** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **توسّع تلقائي مع مجمّعات GPU وحدود للنسخ المتماثلة** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **قواعد بيانات خلفية متعددة** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **واجهات Batch / Files متوافقة مع OpenAI** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| **مهام الضبط الدقيق (fine-tuning) واستئنافها من نقاط الحفظ** | ![غير مضمَّن][compare-undocumented] | ![مضمَّن][compare-supported] |
| خدمة موزَّعة متعددة المحركات على عتاد غير متجانس | ![مضمَّن][compare-supported] | ![مضمَّن][compare-supported] |
| واجهة الويب / سطر الأوامر / واجهات برمجية متوافقة مع OpenAI | ![مضمَّن][compare-supported] | ![مضمَّن][compare-supported] |
| الحسابات / مفاتيح API / تسجيل الدخول عبر OIDC | ![مضمَّن][compare-supported] | ![مضمَّن][compare-supported] |
| المقاييس / السجلات / التدقيق / التصدير عبر OpenTelemetry | ![مضمَّن][compare-supported] | ![مضمَّن][compare-supported] |
| تغيير عدد النسخ المتماثلة يدويًا أثناء التشغيل | ![مضمَّن][compare-supported] | ![مضمَّن][compare-supported] |

![مضمَّن][compare-supported] مضمَّن · ![غير مضمَّن][compare-undocumented] غير مضمَّن

<details>
<summary>النطاق ومتطلبات النشر</summary>

تغطي المقارنة الميزات المدمجة في كل إصدار. يعتمد توفر النماذج والمحركات والعتاد على عملية النشر.

يتوفر التوسّع التلقائي لتركيبات النماذج والمحركات المدعومة في التضمينات وإعادة الترتيب والصور والفيديو والصوت. اضبط موارد GPU وحدود النسخ المتماثلة وعتبات التوسّع. تعتمد السياسة الحالية على التوزيع التلقائي ووحدة GPU واحدة لكل نسخة متماثلة.

يعتمد التوافر العالي على مرشحين بنمط نشط/احتياطي، مع انتخاب القائد (leader election) والعزل (fencing) عبر قاعدة البيانات. يمكن أن تبقى النماذج المدعومة العاملة على العُمّال السليمين محمَّلة أثناء الانتقال. فعِّله بقاعدة بيانات مشتركة وموازن أحمال أو عنوان IP افتراضي؛ وهو لا يعيد تشغيل الطلبات ولا يستعيد عاملًا (Worker) معطلًا.

تجمع حوكمة الأمان والوصول المؤسسية بين أدوار مُدارة مركزيًا، وصلاحيات على الصفحات والواجهات البرمجية، وربط الحسابات عبر SSO. تُشفَّر بيانات اعتماد الاتصال بأدوات المراقبة والتتبع، ويُتحقق من الصلاحيات عند الوصول إليها.

تضيف المراقبة المتكاملة متصفحًا لتتبعات الاستدلال، ولوحات لزمن استجابة الطلبات والأخطاء واستهلاك الرموز (tokens) المُبلَّغ عنه. اضبط تكاملات المراقبة والتتبع المدعومة لتفعيل هذه العروض.

يتطلب الضبط الدقيق بيئة تدريب مُعدّة على حدة على عُمّال محددين. تعتمد طرق التدريب والعتاد المدعومة على عملية النشر. تتطلب امتدادات Enterprise ترخيصًا تجاريًا.

</details>

[مقارنة إصدار المجتمع وEnterprise](https://inference.readthedocs.io/en/latest/enterprise.html) · [نظرة عامة على Enterprise](https://xinference.co/enterprise.html)

**الاستفسارات التجارية** · [نموذج الاستفسار المؤسسي](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### خدمات الاستدلال المستضافة

استخدم Xinference Model API للنماذج اللغوية الكبيرة والتضمينات والتعرف الضوئي على الحروف (OCR) وتحليل المستندات وتوليد الفيديو، دون أن تدير بنية الاستدلال بنفسك. تختلف الجهات المشغِّلة ومواقع الاستضافة بين الخدمات التالية.

| الخدمة | الجهة المشغِّلة | موقع الاستضافة |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | يشغّلها فريق Xinference. | أستراليا |
| [Tuas AI](https://tuas.ai) | تشغّلها وتديرها Tuas AI، وتعمل بـ Xinference. | سنغافورة |

تقدّم Xinference Cloud أيضًا عمليات نشر مخصصة مُدارة. تواصل مع فريق Xinference لمناقشة نشر مخصص وموقع استضافته.

## المشاركة

| المنصة | الغرض منها |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | الإبلاغ عن الأخطاء وطلب الميزات. |
| [Discord](https://discord.gg/Xw9tszSkr5) | طرح الأسئلة ومناقشة Xinference مع المستخدمين الآخرين. |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | الدردشة مع مجتمع Xinference. |
| [X](https://x.com/Xinference_ai) | متابعة أخبار المشروع وإصداراته. |

## الاستشهاد

إذا استخدمت Xinference في بحثك، فيُرجى الاستشهاد بالورقة [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/).

</div>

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

<div dir="rtl" lang="ar">

## المساهمون

شكرًا لكل من يساعد في بناء Xinference. افتح طلب الدمج (pull request) الأول لك لإضافة نموذج، أو تحسين التوثيق، أو إصلاح خطأ. [اقرأ دليل المساهمة](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html).

[![جدار صور المساهمين في Xinference](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)

</div>
