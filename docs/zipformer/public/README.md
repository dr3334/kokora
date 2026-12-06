# Zipformer 中英流式 ASR：模型结构与源码导读

`2023-02-16 small` 是 k2-fsa 发布的初代 Zipformer 中英流式 **RNN-T** 模型。理解它最直接的办法是跟着**一块音频**跑一遍：看新特征如何和上一块的缓存一起进入 encoder，再看 decoder 和 joiner 怎么决定当前帧是否发出 token。本文记录的是顶层 **32 帧步长**版本，不是同归档的 64/96 帧变体，也不是 MNN 官方发布的 `2023-02-20` 权重。

**首版听写 APK 推荐 `02-16 small / MNN CPU FP32`。** 在目标真机的 Demo 库路径上，快喂 RTF 为 **0.06984**；同批 36 条规范化转写与 ONNX FP32 基线一致，又不依赖 MTK NPU 驱动。若安装包体积成为硬约束，优先复测 **ncnn 原配置**；若目标是继续提速，先验证 **MNN Arm82 FP16** 的长流转写，再考虑替换默认版。[各版本与选型](#titan_1-实测版本与选型)

## 从音频到文字

```text
16 kHz 单声道 PCM → 80 维 log-Mel Fbank
                        ↓
             x[1,39,80] + 上一块的 35 个状态
                        ↓
                 Zipformer encoder
                 ↙               ↘
     encoder_out[1,8,512]        新状态 → 下一块
                 ↓ 逐帧
         joiner ← decoder（最近两个 token）
                 ↓
         6,254 类 logits → blank 或发出 token → 文本
```

这里的 Zipformer 指**声学编码器**。它把声学序列交给 RNN-T；预测网络（代码中的 decoder）消费 token，不处理音频。Joiner 融合当前编码帧和 decoder 向量；在本文的 greedy 路径中，只在发出有效 token 后更新 decoder 的上下文。换成 CTC 时不再走这套 predictor/joiner 接口。

| 组件 | 这版模型的输入输出 | 读图时看什么 |
| --- | --- | --- |
| Encoder | `x [N,39,80]` + 35 个缓存 → `encoder_out [N,8,512]` + 35 个新缓存 | 5 个堆栈，每栈 2 层，内部宽度 256；注意力投影宽度 192，卷积核 31。内部宽度 256 不等于输出给 joiner 的 512。ONNX 将输出时间维标为符号维，单流实测每块 8 帧。 |
| Decoder / predictor | `y [N,2]`（ONNX INT64）→ `decoder_out [N,512]` | 两个 token 的预测上下文；它是 stateless predictor，跨块需要保留的是解码历史，不是另一个 RNN 隐状态。 |
| Joiner | `encoder_out [N,512]` 与 `decoder_out [N,512]` → `logit [N,6254]` | 每次看一个编码帧；FP32 ONNX 图是 Add → Tanh → Gemm。沿用同包词表：共 6,257 个条目，末尾 `#0/#1/#2` 不在 6,254 个输出类别内。 |

[Zipformer 论文（ICLR 2024）](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c1bb0e3b062f0a443f2cc8a4ec4bb30d-Abstract-Conference.html)可用来理解多帧率堆栈、共享注意力和卷积模块的设计动机；上表的维度与层数来自这套发布 ONNX 的实际接口，不从论文配置或 Zipformer2 的导出脚本推断。

## 39 帧窗口、32 帧步长和 35 个缓存

Fbank 每 10 ms 产生一个特征帧。第 `i` 次送入 `[32i, 32i+39)`，下一次向前推进 32 帧，所以相邻窗口重叠 7 帧。**320 ms 是推进量，不是首字延迟。** 新流从零状态开始；后续把 `new_cached_*` 逐项回接给下一块。不要把每段录音拆成互不相干的 39 帧片段，也不要把每个句段的端点都当成新流清缓存。

单流时，每栈有以下 7 个缓存，共 5 × 7 = 35；第一维的 `2` 是栈内层数。注意力历史长度 `L` 随栈分别为 `64,32,16,8,32`。

| 缓存 | 单流形状 | 原 ONNX 类型与用途 |
| --- | --- | --- |
| `cached_len_*` | `[2,1]` | INT64，累计内部帧数，不截断为 `L` |
| `cached_avg_*` | `[2,1,256]` | FP32，历史汇总 |
| `cached_key_*` | `[2,L,1,192]` | FP32，注意力 Key |
| `cached_val_*`、`cached_val2_*` | 各 `[2,L,1,96]` | FP32，两路注意力 Value |
| `cached_conv1_*`、`cached_conv2_*` | 各 `[2,1,256,30]` | FP32，两处因果卷积需要的左侧状态 |

Encoder 总计是 **36 入／36 出**。检查转换正确性时，至少让新后端自己回接状态跑多块，逐项核对 shape、dtype、长度计数和转写。只跑第一块会漏掉状态顺序或类型错误。比如本次转 MNN 后长度和 token ID 端口是 INT32，不能沿用 ONNX 的指针类型。

## 源码按这个顺序读

| 顺序 | 可直接打开的源码 | 重点 |
| --- | --- | --- |
| 1. 先跑通上层调用 | [Sherpa-ONNX C API 示例（v2.0.3）](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/c-api-examples/streaming-zipformer-c-api.c) | 看 recognizer/stream 的生命周期：喂音频、检查就绪、解码、取结果，EOF 后继续解完。示例默认路径是 `02-20`，复现本文要把三件套和词表一起换成 `02-16 small`。 |
| 2. 跟踪分块与状态 | [`online-recognizer-transducer-impl.h`（v2.0.3）](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/online-recognizer-transducer-impl.h#L285) | 从 `IsReady` 和 `DecodeStreams` 看窗口如何就绪、为何按步长推进、旧状态在哪取出和写回。区分新流初始化与端点 reset。 |
| 3. 看模型边界 | [`online-zipformer-transducer-model.cc`（v2.0.3）](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/online-zipformer-transducer-model.cc#L359) | 从 `GetEncoderInitStates` 看七类缓存怎么分配，再搜 `RunEncoder`、`RunDecoder`、`RunJoiner`。移植时先保持这几个入口的语义。 |
| 4. 看 token 如何生成 | [`online-transducer-greedy-search-decoder.cc`（v2.0.3）](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/online-transducer-greedy-search-decoder.cc#L104) | 看每个 encoder 输出帧如何调用 joiner、如何处理 blank，以及有效 token 发出后何时重跑 decoder。 |
| 5. 再下钻 PyTorch 网络 | [Icefall 初代流式 `zipformer.py`](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/pruned_transducer_stateless7_streaming/zipformer.py) | 搜 `streaming_forward`，跟踪下采样堆栈、注意力和卷积状态。这个公开实现用来读结构，具体部署参数以发布权重的 metadata 为准。 |

### 用模型文件核对接口

从 [Sherpa 官方型号页](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16) 下载归档，进入解压后的顶层目录。安装 `onnx` 后，下面只读图的元数据和端口数，不执行推理：

```python
import onnx

model = onnx.load("encoder-epoch-99-avg-1.onnx", load_external_data=False)
meta = {p.key: p.value for p in model.metadata_props}
print("model_type / version:", meta["model_type"], meta["version"])
print("window / shift:", meta["T"], meta["decode_chunk_len"])
print("inputs / outputs:", len(model.graph.input), len(model.graph.output))
# zipformer / 1, 39 / 32, 36 / 36
```

## Android 部署复盘

- **MNN CPU FP32**：从同一 FP32 ONNX 三件套转换，encoder、decoder、joiner 均跑 ARM64 CPU。MNN 的设备基准复用已有 Demo 库，未用新 APK 的麦克风界面做延迟测量。
- **MTK MDLA 5.0**：定形 encoder 的浮点核心经 TFLite 和 `ncc-tflite` 编为 `.dla`，每块提交一次。NPU 执行 63 个 Conv 与 152 个非常量 MatMul/Gemm，覆盖原图这两类算子的 **98.92% 逻辑 MAC**；另外 10 个位置投影已离线折叠。长度状态等 95 个节点、Fbank、decoder、joiner、搜索仍在 CPU。FP32 端口版本使用 `--relax-fp32`，这允许内部用 FP16，不代表 NPU 全 FP32。[联发科编译器文档](https://developer.mediatek.com/ai/64254ccbf55b040d6989a99a.html)
- **普通 APK 与原生基准不同**：已在 MT6897 的 Android shell 进程执行，不等于第三方 APK 能直接调 Neuron Runtime。需先验证目标固件上的 APK 接入，随后再测真实麦克风首字、端点延迟和功耗。[联发科 Android 工作流](https://developer.mediatek.com/ai/6423c916c612745b3a4baa2d.html)

同一台 MT6897 Android 16 设备，同一批 36 条 WAV（248.816 秒），Sherpa-ONNX/ORT 单线程交错测试。RTF 越低越快；RSS 是进程峰值，不包含全部驱动内存。WER/CER 是这批的结果，不是论文整套测试集成绩。

| 路径 | RTF | 峰值 RSS | 英文 WER clean / other | 普通话 CER |
| --- | ---: | ---: | ---: | ---: |
| ORT CPU FP32 | 0.06966 | 230.4 MiB | 14.42% / 25.24% | 3.57% |
| ORT CPU 混合 INT8 | 0.04182 | 178.5 MiB | 15.38% / 28.16% | 4.76% |
| MTK MDLA，FP32 端口 | 0.06522 | 152.1 MiB | 14.42% / 25.24% | 3.57% |

MTK 比同轮 ORT CPU FP32 少用 **6.4%** 的处理时间、少占 **78.3 MiB** 峰值 RSS，36 条原始转写完全一致。混合 INT8 更快，但上述错误率升高。

## Titan_1 实测版本与选型

各轮复用同一批 36 条 WAV 快喂，RTF 不是麦克风首字延迟。下表标明测试入口；不同进程、运行时或轮次的 RTF/RSS 不用来计算 APK 的相对收益。表中体积若有注明，只算模型及词表，不是 APK 大小。

| 版本 | 真机 RTF ↓ | 选型建议 |
| --- | ---: | --- |
| **MNN CPU FP32** | **0.06984**（Demo 库） | **首版 APK 默认**。110.25 MiB，36 条短句与 ONNX FP32 基线规范化后相同。 |
| MNN encoder W8 权重 | 0.05219（Demo 库） | **体积备选**。只压 encoder 权重，模型与词表 57.16 MiB；同轮英语 other WER 从 25.24% 升到 26.21%。W8 不等于 INT8 算术。 |
| MNN encoder Arm82 FP16 算术 | 0.04170（原生低精度同轮） | **优先研究的 CPU 提速候选**。36/36 条短句与本后端 FP32 相同，但两条长流分别有 4、11 处转写编辑，暂不替换默认版。 |
| MNN encoder W8A8 动态 INT8 | **0.03499**（同一原生低精度轮） | **已测速度最快，暂不交付**。仅 27/36 条短句相同，两条长流分别有 5、18 处转写编辑。适用的 encoder 算子实测走 ARM I8MM；decoder 和 joiner 保持 FP32。 |
| ncnn 原配置 | 0.07084（ncnn 低精度对照轮） | **包体优先的首选复测对象**。50.57 MiB，FP16 存权重、FP32 算术；36 条短句与 ORT FP32 规范化后一致。同轮局部改成 FP16 算术仍保住转写，但 RTF 为 0.07287／0.07534，没有提速。 |
| ORT CPU FP32 | 0.06966（ORT／MDLA 同轮） | **正确性参照**。用于核对转换后的缓存、逐条转写和 WER/CER。 |
| ORT CPU 混合 INT8 | 0.04182（ORT／MDLA 同轮） | **ORT 速度备选**。encoder 和 joiner 量化、decoder FP32；英语 WER 和普通话 CER 都比同轮 FP32 高。 |
| MTK MDLA FP32 端口 | 0.06522（ORT／MDLA 同轮） | **NPU 路线首选**。保留同轮所有转写、减少进程内存；等普通 APK 能实际执行 DLA 后再考虑交付。 |
| MTK MDLA FP16 端口 | 0.06434（独立轮） | **端口优化实验**。转写相同，但跨块张量误差更大；目前看不到足以替换 FP32 端口的端到端收益。 |

原 Demo 的 **`2023-02-20`** 是另一个模型，不参与同一权重的精度对照。它在同一 Demo 库的 RTF 是 **0.14365**，模型加词表 **281.66 MiB**；这一小批样本里英语 WER 更低，但普通话 CER 更高。

换默认版之前，先在实际 APK 内做同条件回归：逐条比较中英文短句和长流转写，并测麦克风首字、端点延迟和持续功耗。短句汇总 WER/CER 持平，不能替代长流检查；NPU 版本还要确认 APK 在目标固件上确实调用了 MDLA。

本目录发布源码导读与实验摘要。模型权重和可运行的上游代码从文中相应链接获取。
