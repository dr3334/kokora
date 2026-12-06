# ModelScope：MNN 模型资源与 Titan_1 选型

核对日期：2026-12-04。**要找能直接用 MNN 跑的新增语音识别模型，优先看社区预转换的 Qwen3-ASR，而不是把官方多模态模型当成流式 ASR。** Titan_1 当前测试路径可用 **164,496 KiB（160.64 MiB）**。核查了公开配置和文件清单，没有下载权重或部署新模型。

## 语音识别成品

| ModelScope 仓库 | 发布与适用场景 | 文件体积与限制 |
|---|---|---|
| [huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN](https://modelscope.cn/models/huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN) | 社区预转换，专用多语 ASR。导出者也是 [MNN Qwen3-ASR 支持 PR](https://github.com/alibaba/MNN/pull/4478) 的作者；[3.6.2 已包含导出和运行时支持](https://github.com/alibaba/MNN/discussions/5068)。走 `llm_demo` 音频输入，不是 `sherpa-mnn` 三件套；已公开的是文件转写用法，不能沿用 Zipformer 的实时流式 runner。 | 仓库 **1.235 GiB**，含 `audio.mnn`、`llm.mnn` 及外置权重和 BF16 embedding，远超当前空间。INT8 是导出标签，不是全图 INT8 算术。 |
| [MNN/sherpa-mnn-streaming-zipformer-bilingual-zh-en-2023-02-20](https://modelscope.cn/models/MNN/sherpa-mnn-streaming-zipformer-bilingual-zh-en-2023-02-20) | MNN 官方成品；中英、流式。不是本项目的 `2023-02-16 small`。 | 模型三件套和词表 **281.65 MiB**；[权重抽查](../../experiments/zipformer-titan1-mixed/mnn/modelscope-official.md)已确认同时含有 W8 和 FP32。 |
| [MNN/sherpa-mnn-streaming-zipformer-en-2023-02-21](https://modelscope.cn/models/MNN/sherpa-mnn-streaming-zipformer-en-2023-02-21) | MNN 官方成品；[配置](https://modelscope.cn/api/v1/models/MNN/sherpa-mnn-streaming-zipformer-en-2023-02-21/repo?Revision=master&FilePath=config.json)明确是仅英语的流式 Zipformer，无外置语言模型。 | [三件 .mnn 和词表](https://modelscope.cn/api/v1/models/MNN/sherpa-mnn-streaming-zipformer-en-2023-02-21/repo/files?Revision=master&Recursive=True)为 **296,184,224 B（282.46 MiB）**。文件未标 INT8，不推断实际权重精度；对中英混合需求无替换价值。 |

按 [ModelScope 官方 SDK](https://github.com/modelscope/modelscope/blob/v1.31.0/modelscope/hub/api.py#L809-L845)的公开组织枚举流程核查了 [MNN 命名空间](https://modelscope.cn/organization/MNN)的 **235 个模型**；按专用 ASR 查到的官方仓库是上表两款，和 [MNN 官方 ASR 集合](https://huggingface.co/collections/taobao-mnn/asr)一致。Qwen3-ASR 成品不在该组织名下；不要把“官方组织没有第三个 ASR”误读为“ModelScope 没有第三个预转换 ASR”。

## 为什么 02-16 small 和 02-20 官方 MNN 差近五倍

下表只算模型三件套与词表，不含运行库、程序或压缩包。small 来自[同机实验的部署清单](../../experiments/zipformer-titan1-mixed/run-02-w8a8/summary.json)，02-20 来自 [ModelScope 文件清单与内容抽查](../../experiments/zipformer-titan1-mixed/mnn/modelscope-official.md)。

| 发布物 | Encoder（MiB） | Decoder（MiB） | Joiner（MiB） | 含词表合计（MiB） |
|---|---:|---:|---:|---:|
| 02-16 small，MNN FP32 | 84.68 | 13.28 | 12.24 | 110.25 |
| 02-16 small，MNN encoder W8 | 31.58 | 13.28 | 12.24 | 57.16 |
| 02-20 ModelScope `.int8.mnn` | 256.77 | 12.58 | 12.24 | 281.65 |

从本地 small FP32 ONNX 的 `graph.initializer` 中按张量形状数出 **26,128,338 个 FP32 元素**（encoder 19,451,236、decoder 3,468,800、joiner 3,208,302）；这是导出权重的统计口径，不把 `Constant` 节点算成训练参数。[small 的 32 帧导出配置](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t/blob/main/exp/32/export-for-onnx.sh)的 encoder 为 **10 层、宽 256**，[02-20 上游配置](https://huggingface.co/csukuangfj/k2fsa-zipformer-chinese-english-mixed)为 **15 层、宽 384**。即使在 Sherpa 的同一 FP32 ONNX 口径，[small 的 encoder 约 85 MiB，02-20 约 315 MiB](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)。

因此先有不同 checkpoint 的 encoder 体量差距，再叠加导出精度：small MNN 把编码器的 185 个带权卷积或转换后的矩阵乘存成 W8，而 02-20 官方包的 encoder 和 joiner 已抽查到 FP32 权重。不能用 `.int8.mnn` 文件名推算整图字节数或真机算术。small W8 的 **62.09 MiB** 是含程序与运行库的 Android 整包；**57.16 MiB** 才是与官方 281.65 MiB 同口径的模型文件。

## 其它原生 MNN 资源分开看

| 模型 | 用途与体积 |
|---|---|
| [Supertonic TTS](https://modelscope.cn/models/MNN/supertonic-tts-mnn) | **文本转语音**，不是语音识别。公开 [`mnn_models/int8/` 文件清单](https://modelscope.cn/api/v1/models/MNN/supertonic-tts-mnn/repo/files?Revision=master&Recursive=True)里四个模型文件合计 **64.53 MiB**，另需配置、音色和运行库。作为端侧 TTS 候选比下载整个集合合理。 |
| [LFM3-Audio-2B-MNN](https://modelscope.cn/models/MNN/LFM3-Audio-2B-MNN) 和 [LFM3-Omni-2B-MNN](https://modelscope.cn/models/MNN/LFM3-Omni-2B-MNN) | 面向音频/多模态对话的 MNN-LLM 包，不是轻量流式 ASR runner 的替代。公开文件合计约 **1.40 GiB / 1.59 GiB**；Omni 包还含视觉编码器。见 [MNN 转换方模型卡](https://huggingface.co/taobao-mnn/LFM3-Omni-2B-MNN)。 |
| [MNN-Pocket-0.3B-MNN](https://modelscope.cn/models/MNN/MNN-Pocket-0.3B-MNN) | 面向手机的中英**文本**指令模型，不接收 WAV；适合作为转写后的文本处理候选，仓库约 **166.11 MiB**。 |

## Titan_1 上先做什么

若必须保留 **原生 MNN + 小体积 + 中英流式**，先保留已实测的 [02-16 small MNN](../../experiments/zipformer-titan1-alt/README.md)；官方另外两个 Zipformer 都放不进当前目录，社区 Qwen3-ASR 则是不同的运行入口和存储等级。若更在意有一个新版中英实时模型来比较、可放宽 MNN 后端要求，见 [社区成品、X-ASR 和其他格式对照](modelscope-asr-alternatives.md)。
