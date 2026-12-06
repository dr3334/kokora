# ModelScope：MNN 语音识别权重与流式备选

核对日期：2026-12-04。**MNN 官方组织之外，确认有可下载的 Qwen3-ASR 原生 MNN 包。** 它适合有充足存储的设备做多语录音转写，不适合作为 Titan_1 的轻量流式 Zipformer 替换。MNN 官方 Zipformer 包另见[上次核查](../../experiments/zipformer-titan1-mixed/mnn/modelscope-official.md)。

## 原生 MNN：Qwen3-ASR-0.6B INT8

[huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN](https://modelscope.cn/models/huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN) 是社区预导出，由同一位 MNN Qwen3-ASR 支持贡献者在 [MNN #4568](https://github.com/alibaba/MNN/issues/4568) 中提供链接；底模为 [Qwen 官方 Qwen3-ASR-0.6B](https://www.modelscope.cn/models/Qwen/Qwen3-ASR-0.6B)。[ModelScope 文件 API](https://modelscope.cn/api/v1/models/huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN/repo/files?Revision=master&Recursive=True) 返回 **13 个文件，1,325,870,714 B（1.235 GiB）**。主要文件：

| 文件 | 字节 |
|---|---:|
| `audio.mnn` / `audio.mnn.weight` | 2,988,144 / 373,185,600 |
| `llm.mnn` / `llm.mnn.weight` | 505,912 / 633,809,314 |
| `embeddings_bf16.bin` | 311,164,928 |
| `tokenizer.txt` | 3,194,205 |

[导出配置](https://modelscope.cn/api/v1/models/huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN/repo?Revision=master&FilePath=export_args.json)记录 `quant_bit=8`、`lm_quant_bit=8`、分块 64、独立 16 位 embedding；另有 BF16 embedding 文件，不能把整个包或真机算术称作全 INT8。公开枚举该作者的 6 个模型，只有这一项 ASR；同作者 `…-INT4-MNN` 与 `…-W4A16-MNN` 精确仓库名返回 404。作者发布的 INT4 项是 **Qwen3-VL-Embedding**，不是 ASR。

**运行入口是 [MNN 3.6.2 的 `llm_demo`](https://github.com/alibaba/MNN/blob/3.6.2/docs/transformers/llm.md#第三步运行时配置与推理-inference)，不是 `sherpa-mnn`。** 构建要启用 `MNN_BUILD_LLM` 与 `MNN_BUILD_LLM_OMNI`；输入模型目录的 `config.json` 及含 `<audio>…</audio>` 的 prompt。[官方 MNN 合入 PR](https://github.com/alibaba/MNN/pull/4478) 中作者报告 Linux 文件音频端到端跑通，并说明流式需在 demo 基础上另做；本次未证实此预导出包有开箱即用的麦克风增量流式。Qwen 底模支持中文、英文、粤语等多语，[该包的 `llm_config.json`](https://modelscope.cn/api/v1/models/huangzhengxiang/Qwen3-ASR-0.6B-INT8-MNN/repo?Revision=master&FilePath=llm_config.json)默认识别语言为 Chinese。模型体积远超 Titan_1 上次记录的 **160.59 MiB** 可用空间，且不是同源 Zipformer。

## 想保留中英真流式：X-ASR 480 ms INT8（非 MNN）

k2-fsa 的 [X-ASR 2026-06-05 官方发布与运行说明](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html#streaming-models) 提供 **中英流式 Zipformer Transducer、480 ms 模型分块、内置标点**。使用 `sherpa-onnx` / ONNX Runtime；核心文件是 `encoder.int8.onnx`、`decoder.onnx`、`joiner.int8.onnx` 和 `tokens.txt`。[ModelScope 第三方镜像文件 API](https://modelscope.cn/api/v1/models/adaada88/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8/repo/files?Revision=master&Recursive=True)记录压缩包 **133,895,136 B（127.69 MiB）**，与[官方 GitHub 发布资产](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2)的 HTTP 文件长度一致。按官方解压清单，三个 ONNX 文件约 **162 MiB**，还没算运行库：不能按 127.69 MiB 判断可装入当前 Titan_1。它可作为新中英流式产品模型对照；不能用于同权重比较 MNN 和 ONNX Runtime。

## 其他搜索命中的格式

在本次公开检索范围内，除上面的 Qwen3-ASR 外，未核实可直接运行的 SenseVoice、Paraformer、Whisper 或更新流式 Zipformer 的 ModelScope `.mnn` 权重。[iic/SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall) 的仓库实际主权重是 `model.pt`；[Paraformer 小模型](https://modelscope.cn/models/crazyant/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8358-onnx) 是 `model_quant.onnx`；[Whisper tiny](https://modelscope.cn/models/onnx-community/whisper-tiny) 是 ONNX；[社区 MNN Voice Assistant](https://github.com/mohuanmo/MNNVoiceAssistant#模型获取与转换) 的说明也要求自行从 ONNX 转换。MNN 支持某模型代码、模型仓库可下载，和仓库已提供匹配 runtime 的 `.mnn`，是三件不同的事。

本次只核对公开文件清单、模型配置及发布说明；未下载整件权重，没有部署或测速。
