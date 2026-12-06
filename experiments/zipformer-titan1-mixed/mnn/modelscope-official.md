# MNN 官方 Zipformer 权重：02-20 有预转换包，02-16 small 未发现

核对日期：2026-12-04。**保留现有 02-16 small 同源 MNN 对照。** 下述 02-20 是另一个中英模型，文件命名中的 `.int8` 也不代表三个子图的权重均为 INT8。

## ModelScope 发布了什么

模型在 [ModelScope 的 MNN 官方组织仓库](https://modelscope.cn/models/MNN/sherpa-mnn-streaming-zipformer-bilingual-zh-en-2023-02-20)。[仓库文件 API](https://modelscope.cn/api/v1/models/MNN/sherpa-mnn-streaming-zipformer-bilingual-zh-en-2023-02-20/repo/files?Revision=master&Recursive=True) 显示三个 MNN 文件均为 Git LFS；三件套和词表同属提交 `9e3734fd0e96f0e314dd3a7af6bb840d8c13565e`（2025-04-27）。

| 文件 | 字节 | MiB |
|---|---:|---:|
| `encoder-epoch-99-avg-1.int8.mnn` | 269,246,668 | 256.77 |
| `decoder-epoch-99-avg-1.int8.mnn` | 13,191,808 | 12.58 |
| `joiner-epoch-99-avg-1.int8.mnn` | 12,835,824 | 12.24 |
| `tokens.txt` | 56,317 | 0.054 |
| **合计** | **295,330,617** | **281.65** |

仓库其余是 `.gitattributes`、`README.md` 和 `configuration.json`，没有另一个 FP32/FP16 变体或测试 WAV。[原始模型卡](https://modelscope.cn/api/v1/models/MNN/sherpa-mnn-streaming-zipformer-bilingual-zh-en-2023-02-20/repo?Revision=master&FilePath=README.md)写道：“当前模型的贡献者未提供更加详细的模型介绍。”卡片只标记 Apache 2.0、框架 `other`、任务 `auto-speech-recognition` 并提供下载示例，没有量化参数、激活精度或准确率。当前 Titan_1 的 `/data/local/tmp` 可用 **164,448 KiB（160.59 MiB）**；光模型加词表就相差约 121.06 MiB，另需留运行库和预留空间。

## 文件内容与教程不同

[MNN 官方 sherpa-mnn README](https://github.com/alibaba/MNN/blob/master/apps/frameworks/sherpa-mnn/README.md#模型转换)演示将 **02-20 的 FP32 ONNX** 三件套逐一用 `--weightQuantBits=8 --weightQuantBlock=64` 转换，并推荐以 `MNN_LOW_MEMORY=ON` 构建；这是教程配置，并非仓库每个发布文件的精度声明。

直接对上述 ModelScope 文件发出有上限的 HTTP Range 请求，只在 CDN 返回 **206** 且 `Content-Range` 相符时读取局部数据；按 [MNN FlatBuffer schema](https://github.com/alibaba/MNN/blob/3.6.2/schema/default/CaffeOp.fbs) 检查 `Net.oplists → Convolution2D.weight / quanParameter`：

| 子图 | 实际文件证据（操作序号从 0 算起） |
|---|---|
| Encoder | 首三个卷积 `572` / `577` / `582`（序号 50/55/59）及末端 `encoder_out__matmul_converted`（8860，384×512）均直接存 FP32，没有 `quanParameter`。只抽查这些层，未统计全部 encoder。 |
| Decoder | `decoder_out__matmul_converted`（163，512×512）是 IDST W8：`type=1`、`aMaxOrBits=8`、`readType=4096`、8,192 个 FP32 量化参数，与非对称 64 通道分块一致；`8__group__0`（11）等小卷积也是 W8。 |
| Joiner | 唯一的 Conv2D `logit__matmul_converted`（7）包含 **3,202,048 个 FP32 权重**（512×6,254），没有 `quanParameter`。 |

这是**权重存储**取证，不能推出 CPU 实际启用了 INT8 算术。没有下载整件权重或部署。

## 官方目录有没有 02-16 small？

依 [ModelScope SDK 的组织模型枚举](https://github.com/modelscope/modelscope/blob/v1.31.0/modelscope/hub/api.py)调用只读 `PUT /api/v1/models`（`Path=MNN`，5 页，每页 50）。API 返回 **235 个唯一模型**，名称含 `sherpa`、`zipformer`、`asr` 或 `2023-02-16` 的只有 02-20 中英和 02-21 英语；[MNN 官方 Hugging Face ASR 集合](https://huggingface.co/collections/taobao-mnn/asr)也只列这两项。[Sherpa 官方 ONNX 模型清单](https://github.com/k2-fsa/sherpa/blob/master/docs/source/onnx/pretrained_models/online-transducer/zipformer-transducer-models.rst)为 02-16 small 和 02-20 分列不同源 checkpoint。要和此前同一批 WAV 的结果公平比较，应继续用 02-16 small 原始 ONNX 转成 MNN，而不是用这个官方 02-20 包替代。
