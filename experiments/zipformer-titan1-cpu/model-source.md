# Titan_1 CPU 实验的 Zipformer 权重来源

2026-12-04 准备：使用 k2-fsa 发布的 `sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16` **顶层** ONNX、词表和验证音频；不选 `64/`、`96/` 或 `-mobile` 变体。权重已就绪，存于 `D:\kokora\models\zipformer-small-bilingual-zh-en-2023-02-16`。

## 下载来源

- **实际来源：[k2-fsa 的 GitHub 发布归档](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16.tar.bz2)**，完整下载 458,187,351 B。只抽取下表七个文件，来源一致。归档、默认 chunk 32 及两种精度的配置由 [sherpa-onnx 官方模型文档](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16) 列明。
- **ModelScope 未核实到同型号的公开镜像。** 实测 `pkufool`、`csukuangfj`、`k2-fsa`、`sherpa-onnx`、`ZhaoChaoqun` 名下同名仓库的顶层词表直链均返回 404，而 [pkufool 的 2023-02-20 词表](https://www.modelscope.cn/models/pkufool/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/master/tokens.txt) 返回 200。也通过 ModelScope API 实际检查了 `k2-fsa/sherpa-onnx-models`、`k2-fsa/sherpa-models`、`csukuangfj/sherpa-doc-files`、`ZhaoChaoqun/sherpa-onnx-asr-models` 与 `pkufool/zipformer-small-streaming` 的文件列表，未发现目标归档或对应顶层 encoder。`2023-02-20` 是另一双语 checkpoint，不能充当同模型基线。
- **备用来源：[官方文档所指的发布者 Hugging Face 源仓](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t/tree/e2382758de9a0219b4efe682b95af30b399db3b8)**。修订 `e2382758de9a0219b4efe682b95af30b399db3b8`，模型位于 `exp/32/`、词表在 `data/lang_char_bpe/tokens.txt`、样本为 `test_wavs/0.wav`。七个文件均独立验证可下载，字节数与 GitHub 归档对应文件一致。本次实验目录只采用 GitHub 归档。

## 交付文件与静态核验

| 文件 | 字节 | 用法 |
| --- | ---: | --- |
| `encoder-epoch-99-avg-1.onnx` | 88,476,270 | FP32 对照 |
| `encoder-epoch-99-avg-1.int8.onnx` | 42,980,793 | 混合 INT8 对照 |
| `decoder-epoch-99-avg-1.onnx` | 13,877,276 | 两组共用 FP32 |
| `joiner-epoch-99-avg-1.onnx` | 12,833,675 | FP32 对照 |
| `joiner-epoch-99-avg-1.int8.onnx` | 3,228,485 | 混合 INT8 对照 |
| `tokens.txt` | 56,317 | 两组共用；6,257 项，ID 连续 `0…6256` |
| `test_wavs/0.wav` | 321,744 | 同包中英混说样本；单声道 PCM16、16,000 Hz、160,850 帧，10.053125 s |

归档解出的五张 ONNX 已全部通过本地 `onnx.checker.check_model`（ONNX 1.20.1）。两份 encoder 的元数据均为 `model_type=zipformer`、`version=1`、`T=39`、`decode_chunk_len=32`，各 36 输入 / 36 输出。INT8 encoder 图有 117 个 `DynamicQuantizeLinear` 与 122 个 `MatMulInteger`，INT8 joiner 各 1 个；表中的“混合 INT8”始终保留 FP32 decoder。静态核验确认了输入资产；识别与计时证据由 Android 真机实验记录。
