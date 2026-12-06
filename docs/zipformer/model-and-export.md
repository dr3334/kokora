# Zipformer：部署时真正要保留的接口

## 编码器结构与流式运行

Zipformer 是 ASR **编码器架构**，可配 Transducer（RNN-T）或 CTC。论文第 3 节的例子从 100 Hz 声学特征做卷积降采样，再让多个编码器堆栈在不同帧率下工作；中间层用更低的帧率减少计算。块内共享注意力权重，并使用 BiasNorm、SwooshL/R。论文的层数、帧率、推理速度是对应实验配置，不是每个部署权重的固定值。来源：[ICLR 原文](references/zipformer-iclr-2024.pdf)（§3.1–3.4）、[Icefall Zipformer2 实现](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/zipformer.py)。

常用小型中英 **流式 Transducer** 的链路：

1. 麦克风或 WAV → 单声道 PCM；本调研所选包使用 16 kHz、80 维滤波器组特征。音频送入流的粒度与 encoder 每轮模型窗口不是一回事；由运行时凑齐特征。
2. Encoder 每轮接收一块特征和上一轮状态，输出编码帧及新状态。模型元数据里的 `T` 是送入的模型窗口，`decode_chunk_len` 是下一轮推进量（特征帧）；有窗口重叠时两者不相等。不能把跨 chunk cache 当成可选输入，也不能每轮都清零。
3. Decoder/predictor 消费最近的非 blank token 上下文；joiner 融合当前编码帧与 decoder 输出产生词表 logits，搜索逻辑判定 blank/发射 token，并用同包 `tokens.txt` 拼文本。检测端点时按运行时规则重置；文件 EOF 走 `InputFinished` 与余量解码流程。流式 CTC 通常只需一个带缓存的模型图和词表，没有 RNN-T predictor/joiner 的逐 token 往返，但准确率和语种须用目标数据独立验证。

来源：[sherpa-onnx C API：流式 ASR 模型](https://k2-fsa.github.io/sherpa/onnx/c-api/html/online_asr.html)、[v2.0.3 Zipformer Transducer 运行为何读取模型 metadata](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/online-zipformer-transducer-model.cc)、[流式 Zipformer CTC 模型目录](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-ctc/zipformer-ctc-models.html)。

## 先用官方导出物；需要换形状再回到 checkpoint

- **初代与 Zipformer2 不是同一个状态 ABI。** 早期 Zipformer 的 sherpa 运行时有按堆栈组织的长度、平均、Key、Value/Value2 和两个卷积状态。Icefall 的 Zipformer2 流式导出还处理嵌入左填充与 `processed_lens` 等状态。先从目标 ONNX 读 `model_type`、端口名称/顺序/形状/类型和元数据，对照对应版本代码；不可从教程的 batch、chunk 或缓存数量反推目标模型。来源：[早期运行时](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/online-zipformer-transducer-model.cc) · [Zipformer2 导出](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/export-onnx-streaming.py)。
- **要重新导出**：从模型包或作者仓库确认训练 recipe、checkpoint、模型参数与词表。例如小型中英模型用 [发布者的原始模型](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t)，不是随便拿现代 Zipformer2 的 LibriSpeech 参数。对 Zipformer2 参考 [Icefall 导出指南](https://k2-fsa.github.io/icefall/model-export/export-onnx.html)与 [流式脚本](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/export-onnx-streaming.py)：该脚本支持 `--dynamic-batch 0` 固定 batch=1、`--use-int32-inputs 1` 在适用处导出 INT32，另有 RKNN 专用分支；不能把这些参数直接套到初代 recipe。
- **CPU INT8 ≠ 整图 INT8，更不是 NPU 输入格式。** 例如上面的 Zipformer2 脚本对 encoder/joiner 的 MatMul 做 ORT 动态量化，且可对 decoder 的 MatMul/Gather 量化；其余节点不因此变成整型。小型中英 CPU 官方示例甚至直接搭配 FP32 decoder。面向特定 NPU 时从同一浮点参考图构建静态子图，量化格式及校准按目标编译器来。来源：[Icefall 量化代码](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/export-onnx-streaming.py) · [ORT 量化文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)。

## 算子排查的顺序

先用 ONNX/Netron 读取候选文件：记录 opset、算子及计数、动态维和 dtype，单列 encoder 的状态端口；再用 Android CPU profile 和目标编译日志判断哪一段真正值得移植。重点查 attention 的 MatMul/Softmax/掩码、Depthwise Conv、归一化/激活分解，以及 cache 路径上的 Slice/Gather/Concat/Transpose/Cast。**这是排查清单，不是对选定 ONNX 的实际算子统计。** 若图中存在由常量位置生成的 Sin/Cos，优先确认能否静态折叠；只有发现输入相关的三角函数、且它确实卡住主要分区，才考虑查表或多项式，不沿用 Kokoro Snake 的近似。参考 [Icefall 模型](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/zipformer.py)、[训练模块到推理模块的转换](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/scaling_converter.py)。

