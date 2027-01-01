# ![Xinference](../assets/xinference-banner-platform-types.webp)

**Xinference（Xorbits Inference）は、オープンソースの分散推論プラットフォームです。**

ローカルマシンから分散クラスターまで、異なる種類のハードウェアにモデルをデプロイして実行できます。言語、視覚、埋め込み、リランキング、画像、音声、動画、意思決定モデル（実験的機能）、3D 生成（実験的機能）、ワールド生成（実験的機能）向けに 400 以上の組み込みモデルを提供します。独自モデルの登録も可能で、Flexible タイプでは従来型の機械学習モデルも扱えます。Web UI でデプロイを管理し、OpenAI 互換 API、Python SDK、CLI からモデルを利用できます。

[クイックスタート](#クイックスタート) · [主な機能](#主な機能) · [プラットフォーム比較](#プラットフォーム比較) · [セルフホスティング](https://inference.readthedocs.io/en/latest/getting_started/installation.html) · [ドキュメント](https://inference.readthedocs.io/en/latest/) · [モデルカタログ](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [リリース](https://github.com/xorbitsai/inference/releases) · [Enterprise とホスト型サービス](#enterprise-とホスト型サービス)

[![GitHub リリース](https://img.shields.io/github/v/release/xorbitsai/inference?logo=github&label=release&style=flat-square)](https://github.com/xorbitsai/inference/releases)
[![PyPI バージョン](https://img.shields.io/pypi/v/xinference?logo=pypi&style=flat-square)](https://pypi.org/project/xinference/)
[![Docker タグ](https://img.shields.io/docker/v/xprobe/xinference?sort=semver&logo=docker&label=docker%20tag&style=flat-square)](https://hub.docker.com/r/xprobe/xinference/tags)
[![Python バージョン](https://img.shields.io/pypi/pyversions/xinference?logo=python&style=flat-square)](https://pypi.org/project/xinference/)
[![Python CI](https://img.shields.io/github/actions/workflow/status/xorbitsai/inference/python.yaml?branch=main&label=CI&style=flat-square)](https://github.com/xorbitsai/inference/actions/workflows/python.yaml)

[![Apache 2.0 ライセンス](https://img.shields.io/github/license/xorbitsai/inference?label=license&style=flat-square)](https://github.com/xorbitsai/inference/blob/main/LICENSE)
[![GitHub スター](https://img.shields.io/github/stars/xorbitsai/inference?logo=github&label=stars&style=flat-square)](https://github.com/xorbitsai/inference/stargazers)
[![GitHub フォーク](https://img.shields.io/github/forks/xorbitsai/inference?logo=github&label=forks&style=flat-square)](https://github.com/xorbitsai/inference/forks)
[![コントリビューター](https://img.shields.io/github/contributors/xorbitsai/inference?style=flat-square)](https://github.com/xorbitsai/inference/graphs/contributors)
[![Docker プル数](https://img.shields.io/docker/pulls/xprobe/xinference?logo=docker&label=docker%20pulls&style=flat-square)](https://hub.docker.com/r/xprobe/xinference)
[![Discord コミュニティ](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white&style=flat-square)](https://discord.gg/Xw9tszSkr5)
[![Telegram コミュニティ](https://img.shields.io/badge/Telegram-join-26A5E4?logo=telegram&logoColor=white&style=flat-square)](https://t.me/+nCNpwmySwk9iYmI1)
[![X で Xinference をフォロー](https://img.shields.io/badge/X-follow-171717?logo=x&logoColor=white&style=flat-square)](https://x.com/Xinference_ai)

**言語** · [English](../README.md) · **日本語** · [한국어](./README_ko.md) · [Deutsch](./README_de.md) · [Français](./README_fr.md) · [Español](./README_es.md) · [Italiano](./README_it.md) · [Português](./README_pt_BR.md) · [العربية](./README_ar.md) · [Türkçe](./README_tr.md) · [繁體中文](./README_zh_TW.md) · [简体中文](./README_zh_CN.md)

## クイックスタート

**Xinference 5.0 で AI アシスタントが追加されました。** ワンコマンドインストーラーと AI アシスタント付きの Docker Compose は、Xinference とともに Xagent を起動し、専用の Qwen3.5 0.8B（Q4_K_M）モデルを自動で読み込みます。 [5.0 の新機能](https://inference.readthedocs.io/ja/latest/getting_started/release_notes.html#release-5-0-overview)

### 1. サーバーを起動する

以下の pip の例では Xinference のみを起動します。

```bash
pip install xinference
xinference-local --host 127.0.0.1
```

[http://127.0.0.1:9997](http://127.0.0.1:9997) を開きます。初回はサーバーログに表示されるセットアップトークンで管理者アカウントを作成し、ログインしてください。 [初回セットアップ](https://inference.readthedocs.io/en/latest/user_guide/auth_system.html#initial-admin-account)

### 2. チャットモデルをデプロイする

**Launch Model** で `qwen3.5` を検索し、デプロイ画面を開きます。**Recommend configuration** をクリックすると、ハードウェアに応じた設定が入力されます。内容を確認して **Deploy** をクリックします。

初回起動時に、Xinference がモデルをダウンロードし、エンジンに必要な依存関係をインストールします。

![推奨設定を適用した Qwen3.5 のデプロイ画面全体](../assets/guide-launch-recommend-auto.webp)

### 3. 最初のリクエストを送る

**Running Models** でデプロイしたモデルを開き、Web UI でプロンプトを試します。最初のインスタンスのモデル UID は `qwen3.5` です。別の UID が表示される場合は、下の `model` にその値を指定します。API を呼び出すには **API Key Management** でキーを作成します。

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

![Qwen3.5 の応答が表示されたチャット画面](../assets/guide-chat-en.webp)

## 主な機能

| 分野 | Xinference でできること |
| --- | --- |
| モデルカタログ | 言語、視覚、埋め込み、リランキング、画像、音声、動画、意思決定モデル（実験的機能）、3D 生成（実験的機能）、ワールド生成（実験的機能）向けに 400 以上の組み込みモデルを提供します。Flexible タイプの従来型機械学習モデルを含め、独自モデルも登録できます。 [モデルカタログ](https://inference.readthedocs.io/en/latest/models/builtin/index.html) |
| エンジンとハードウェア | 対応する LLM では vLLM、SGLang、TRT-LLM、Transformers、llama.cpp、MLX、[Strata](https://inference.readthedocs.io/en/latest/user_guide/backends.html#strata) を選択できます。CPU、GPU、Apple Silicon、一部の MLU 構成への対応はエンジンによって異なります。 Strata は Qwen4-35B-A3B の一部のエキスパート重みをシステム RAM にオフロードできます。 [推論バックエンド](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [MLU 対応](https://github.com/xorbitsai/inference/pull/3693) |
| 分散推論 | 単一マシンで実行し、ワーカーやレプリカを追加できます。対応エンジンでは大型モデルを複数のワーカーで実行でき、対応構成では異なるハードウェアに Prefill と Decode を分離できます。 [分散推論](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [P/D 分離](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html) |
| API とツール | OpenAI および Anthropic 互換のエンドポイントを提供し、対応モデルではストリーミングやツール呼び出しを利用できます。Web UI、CLI、Python SDK でデプロイと管理が可能です。 [クライアントガイド](https://inference.readthedocs.io/en/latest/user_guide/client_api.html) · [ツール呼び出し](https://inference.readthedocs.io/en/latest/models/model_abilities/tools.html) |
| 性能と運用 | Web UI で稼働中のチャットモデルの性能を測定できます。対応構成では Xavier によるプレフィックスキャッシュの共有、一部の実行時設定の変更、レプリカの順次再読み込みが可能です。 [性能テスト](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html) · [実行時設定](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-without-reloading-weights) |
| 多言語対応 | Web UI は英語、簡体字中国語、繁体字中国語、日本語、韓国語に対応しています。README は 11 言語で提供しています。 |

## プラットフォーム比較

| 機能 | **Xinference** | LocalAI | KServe | NVIDIA Dynamo |
| --- | :---: | :---: | :---: | :---: |
| **単体起動（Kubernetes 不要）** | ![対応][compare-supported] | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![対応][compare-supported] |
| **マルチノード推論** | ![対応][compare-supported] | ![対応][compare-supported] | ![対応][compare-supported] | ![対応][compare-supported] |
| **CPU / GPU / Apple Metal** | ![対応][compare-supported] | ![対応][compare-supported] | ![一部対応または追加連携が必要][compare-partial] | ![一部対応または追加連携が必要][compare-partial] |
| **llama.cpp / vLLM / SGLang** | ![対応][compare-supported] | ![対応][compare-supported] | ![一部対応または追加連携が必要][compare-partial] | ![一部対応または追加連携が必要][compare-partial] |
| **CUDA と Metal をまたぐ Prefill/Decode** | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![公式文書に対応の記載なし][compare-undocumented] | ![公式文書に対応の記載なし][compare-undocumented] |
| **同一モデル ID に異なるエンジンのレプリカを混在** | ![対応][compare-supported] | ![一部対応または追加連携が必要][compare-partial] | ![一部対応または追加連携が必要][compare-partial] | ![一部対応または追加連携が必要][compare-partial] |
| **GPU 上の重みを再利用したレプリカの順次再設定** | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![公式文書に対応の記載なし][compare-undocumented] | ![公式文書に対応の記載なし][compare-undocumented] |
| モデルカタログ | ![対応][compare-supported] 400+ | ![対応][compare-supported] | ![一部対応または追加連携が必要][compare-partial] | ![一部対応または追加連携が必要][compare-partial] |
| Web UI からモデルをデプロイ | ![対応][compare-supported] | ![対応][compare-supported] | ![一部対応または追加連携が必要][compare-partial] | ![公式文書に対応の記載なし][compare-undocumented] |
| 埋め込みとリランキング | ![対応][compare-supported] | ![対応][compare-supported] | ![対応][compare-supported] | ![対応][compare-supported] |
| 画像・動画生成 | ![対応][compare-supported] | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![対応][compare-supported] |
| 音声認識と音声合成 | ![対応][compare-supported] | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![一部対応または追加連携が必要][compare-partial] |
| 意思決定 API（選択／はい・いいえ／スコア） | ![対応][compare-supported] | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![対応][compare-supported] |
| 画像からの 3D メッシュ生成 | ![対応][compare-supported] | ![対応][compare-supported] | ![公式文書に対応の記載なし][compare-undocumented] | ![公式文書に対応の記載なし][compare-undocumented] |

![][compare-supported] 対応 · ![][compare-partial] 一部対応または追加連携が必要 · ![][compare-undocumented] 公式文書に対応の記載なし

<details>
<summary>比較の範囲と出典</summary>

オープンソース版の公式文書に記載された機能を比較しています。エンジンとハードウェアの対応はモデルによって異なります。CUDA と Metal 間の P/D 分離には、対応するモデルとエンジンの組み合わせが必要です。意思決定と 3D の行は組み込みの推論 API を比較しています。Xinference の意思決定・3D モデルと Dynamo v1.7.0 の意思決定 API は実験的機能です。

Xinference では、同一モデル ID の下で異なるエンジンのレプリカを同時に稼働させることができます。LocalAI では、単一のモデル名に優先順位付きのフェイルオーバーチェーンを設定し、最初に利用できる宛先へリクエストを送ります。KServe と Dynamo は別々のデプロイ間でリクエストをルーティングできます。GPU 上の重みの再利用は対応する vLLM と SGLang の構成が対象です。

- **Xinference** · [モデルカタログ](https://inference.readthedocs.io/en/latest/models/builtin/index.html) · [バックエンド](https://inference.readthedocs.io/en/latest/user_guide/backends.html) · [分散推論](https://inference.readthedocs.io/en/latest/user_guide/distributed_inference.html) · [CUDA と Metal 間のクロスエンジン P/D](https://inference.readthedocs.io/en/latest/user_guide/pd_separation.html#nvidia-and-mlx-cross-engine-p-d) · [レプリカのエンジン指定](https://inference.readthedocs.io/en/latest/user_guide/launch.html#replica) · [順次再設定](https://inference.readthedocs.io/en/latest/user_guide/launch.html#reconfigure-and-upgrade-running-models) · [意思決定モデルガイド](https://inference.readthedocs.io/en/latest/models/model_abilities/decision.html) · [3D 生成ガイド](https://inference.readthedocs.io/en/latest/models/model_abilities/3d.html)
- **LocalAI** · [モデルとデプロイ](https://localai.io/docs/features/index.html) · [エンジンとハードウェア](https://localai.io/docs/reference/index.print.html) · [分散モード](https://localai.io/docs/features/distributed-mode/) · [エイリアスとフェイルオーバー](https://localai.io/docs/features/model-failover/index.html) · [意思決定 API](https://localai.io/docs/api/decisions/) · [3D 生成](https://localai.io/docs/models/capabilities/vision/3d-generation/)
- **KServe** · [デプロイとハードウェア](https://kserve.github.io/website/docs/intro) · [組み込みの生成ランタイム](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) · [Kubeflow モデルカタログ](https://www.kubeflow.org/docs/components/hub/installation/) · [Kubeflow Web UI](https://www.kubeflow.org/docs/ecosystem/kserve/webapp/) · [カナリアデプロイ](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout-observability) · [推論ランタイム](https://kserve.github.io/website/docs/concepts/resources/servingruntime)
- **NVIDIA Dynamo** · [デプロイ、ハードウェア、エンジン](https://docs.dynamo.nvidia.com/dynamo) · [デプロイレシピ](https://docs.dynamo.nvidia.com/dynamo/recipes/browse) · [画像・動画・音声生成](https://docs.dynamo.nvidia.com/dynamo/diffusion/overview) · [埋め込みとリランキング](https://docs.dynamo.nvidia.com/dynamo/reference/releases/v1-6-0) · [デプロイ間のルーティング](https://docs.dynamo.nvidia.com/dynamo/reference/components/global-router-configuration) · [意思決定 API（v1.7.0）](https://docs.dynamo.nvidia.com/dynamo/v1.7.0/reference/api/decisions)

</details>

[compare-supported]: ../assets/compare-supported.svg
[compare-partial]: ../assets/compare-partial.svg
[compare-undocumented]: ../assets/compare-undocumented.svg

## 最近の更新

[v5.1.0 リリースノート](https://github.com/xorbitsai/inference/releases/tag/v5.1.0)

<details>
<summary>直近 2 リリース（v5.0、v5.1）で追加された組み込みモデル</summary>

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

## モデルの性能テスト

**Performance Tests** を開き、稼働中のチャットモデルとテストする同時実行数を選びます。スループット、最初のトークンまでの時間、出力トークンあたりの時間を比較して、配信構成を選択できます。 [性能テストガイド](https://inference.readthedocs.io/en/latest/user_guide/benchmarks.html)

![同時実行数ごとのスループットとレイテンシーのグラフ](../assets/guide-benchmark-en.webp)

*Qwen3.5-0.8B をローカルで実行した例です。性能はハードウェア、エンジン、ワークロードによって異なります。*

## Xinference の使い方

| やりたいこと | 参照先 |
| --- | --- |
| Linux、macOS、Windows にインストール | [1 コマンドでインストール](https://inference.readthedocs.io/en/latest/getting_started/installation.html#one-line-install) · [インストールガイド](https://inference.readthedocs.io/en/latest/getting_started/installation.html) |
| コンテナーまたは Kubernetes で実行 | [Docker](https://inference.readthedocs.io/en/latest/getting_started/using_docker_image.html) · [Kubernetes](https://inference.readthedocs.io/en/latest/getting_started/using_kubernetes.html) |
| 独自モデルを登録 | [カスタムモデル](https://inference.readthedocs.io/en/latest/models/custom.html) |
| アプリケーションを接続 | [OpenAI 互換 API](https://inference.readthedocs.io/en/latest/user_guide/client_api.html#openai-client) · [Xagent](https://github.com/xorbitsai/xagent) · [Dify](https://marketplace.dify.ai/plugin/langgenius/xinference) |

**アプリとフレームワーク** · [LangChain](https://reference.langchain.com/python/langchain-community/llms/xinference/Xinference) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/integrations/llm/xinference_local_deployment/) · [FastGPT](https://doc.fastgpt.io/en/self-host/custom-models/xinference) · [RAGFlow](https://github.com/infiniflow/ragflow) · [MaxKB](https://github.com/1Panel-dev/MaxKB) · [Chatbox](https://chatboxai.app/)

## Enterprise とホスト型サービス

### Xinference Enterprise

Xinference Enterprise は、オープンソースの推論プラットフォームにアクティブ／スタンバイ構成の高可用性、集中型のセキュリティ管理とアクセス制御、統合された可観測性を追加します。自社のクラウドやデータセンターに導入できます。

Enterprise には SaaS 版も含まれ、大規模な導入時の提供形態として選択できます。

| 機能 | オープンソース版 | **Enterprise** |
| --- | :---: | :---: |
| **制御系のアクティブ／スタンバイ構成と自動フェイルオーバー** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **ロールとページ／API 権限の集中管理** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **企業向け SSO とアカウントの紐付け** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **推論トレースと使用量分析コンソール** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **オートスケーリング（GPU プール／レプリカ数の上下限）** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **複数のデータベースバックエンド** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **OpenAI 互換 Batch／Files API** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| **学習ジョブとチェックポイントからの再開** | ![含まれない][compare-undocumented] | ![含まれる][compare-supported] |
| 複数エンジン／異種ハードウェア／分散推論 | ![含まれる][compare-supported] | ![含まれる][compare-supported] |
| Web UI／CLI／OpenAI 互換 API | ![含まれる][compare-supported] | ![含まれる][compare-supported] |
| アカウント／API キー／OIDC ログイン | ![含まれる][compare-supported] | ![含まれる][compare-supported] |
| メトリクス／ログ／監査／OpenTelemetry エクスポート | ![含まれる][compare-supported] | ![含まれる][compare-supported] |
| オンラインでの手動レプリカ増減 | ![含まれる][compare-supported] | ![含まれる][compare-supported] |

![含まれる][compare-supported] 含まれる · ![含まれない][compare-undocumented] 含まれない

<details>
<summary>比較範囲と導入条件</summary>

各エディションの組み込み機能を比較しています。対応するモデル、エンジン、ハードウェアは構成によって異なります。

オートスケーリングは、対応する埋め込み、再ランキング、画像、動画、音声のモデルとエンジンの組み合わせで利用できます。GPU リソース、レプリカ数の上下限、スケーリングのしきい値を設定します。現在のポリシーは自動配置を使用し、各レプリカに GPU を 1 基割り当てます。

高可用性はアクティブ／スタンバイの候補ノードを使い、データベースによるリーダー選出とフェンシングを行います。引き継ぎ時も、正常な Worker 上の対応済みモデルは読み込み状態を維持できます。共有データベースとロードバランサーまたは仮想 IP を用意して有効化します。リクエストの再実行や故障した Worker の復旧は行いません。

Enterprise のセキュリティ管理とアクセス制御は、ロール、ページ／API 権限、SSO アカウントの紐付けを集中管理します。監視・トレース接続の認証情報は暗号化して保存され、アクセス時に権限が確認されます。

統合された可観測性では、推論トレースの閲覧と、リクエスト遅延、エラー、報告されたトークン使用量のダッシュボードを提供します。利用するには、対応する監視・トレース連携を設定します。

ファインチューニングには、選択した Worker 上に別途設定した学習環境が必要です。対応する学習方法とハードウェアは構成によって異なります。Enterprise 拡張には商用ライセンスが必要です。

</details>

[Community と Enterprise の詳細比較](https://inference.readthedocs.io/ja/latest/enterprise.html) · [Enterprise の概要](https://xinference.co/enterprise.html)

**法人のお問い合わせ** · [Enterprise のお問い合わせフォーム](https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform) · [info@xinference.co](mailto:info@xinference.co?subject=%5BGitHub%5DBusiness%20License%20Inquiry)

### ホスト型推論サービス

Xinference Model API では、推論基盤を運用せずに、LLM、埋め込み、OCR／文書解析、動画生成を利用できます。以下のサービスは運営主体とホスティング地域が異なります。

| サービス | 運営者 | ホスティング地域 |
| --- | --- | --- |
| [Xinference Model API](https://cloud.xinference.co/en/hosted-models) | Xinference チームが直接運営。 | オーストラリア |
| [Tuas AI](https://tuas.ai) | Tuas AI が運営・管理し、Xinference が技術基盤を提供します（powered by Xinference）。 | シンガポール |

Xinference Cloud はマネージド専用環境も提供します。専用環境とそのホスティング地域については Xinference チームにお問い合わせください。

## プロジェクトへの参加

| プラットフォーム | 用途 |
| --- | --- |
| [GitHub Issues](https://github.com/xorbitsai/inference/issues) | 不具合を報告し、機能を提案する。 |
| [Discord](https://discord.gg/Xw9tszSkr5) | 質問や他のユーザーとの情報交換を行う。 |
| [Telegram](https://t.me/+nCNpwmySwk9iYmI1) | Xinference コミュニティで交流する。 |
| [X](https://x.com/Xinference_ai) | プロジェクトのニュースやリリースを確認する。 |

## 引用

研究で Xinference を使用する際は、次の論文を引用してください。 [Xinference: Making Large Model Serving Easy](https://aclanthology.org/2024.emnlp-demo.30/)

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

## コントリビューター

Xinference に貢献してくださる皆さんに感謝します。モデルの追加、ドキュメントの改善、不具合の修正など、最初のプルリクエストをお待ちしています。 [コントリビューションガイド](https://inference.readthedocs.io/en/latest/development/contributing_codebase.html)

[![Xinference コントリビューターのアバター一覧](https://contrib.rocks/image?repo=xorbitsai/inference)](https://github.com/xorbitsai/inference/graphs/contributors)
