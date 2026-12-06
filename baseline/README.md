# Kokoro CPU 语义基线

## 需求 spec
用 ModelScope 发布的真实 FP32 Kokoro 权重、真实音色和可复算的音素 ID，保留模型完整波形供 Android CPU 与 NPU 混合执行比较。此处固定句是比较夹具，不把前端音素化、下载及初始化计入推理。

## 技术路线 spec
源：[ModelScope Kokoro-82M-v1.0-ONNX](https://modelscope.cn/models/onnx-community/Kokoro-82M-v1.0-ONNX)。FP32 模型、声音与 tokenizer 文件修订为 342bdb72ac003fa6ea7de2526a2bcece78cd6575；模型卡来自 6874c86e40d508f7527fa512b263b054a6b81aa8。每个文件的版本、字节数和下载链接见 ../models/kokoro-v1.0/sources.json。根目录执行：

~~~powershell
uv venv --python 3.12 baseline/.venv
uv pip install --python baseline/.venv/Scripts/python.exe numpy==2.2.6 onnx==1.19.1 onnxruntime==1.23.2
baseline/.venv/Scripts/python tools/model_fetch.py
baseline/.venv/Scripts/python tools/model_baseline.py
~~~

- 固定句 Hello world.，手工音素 həlˈoʊ wˈɜɹld.（14 个）；按原 tokenizer 查词表，加首尾的 0。按模型卡取 af_heart.bin 第 14 行（从 0 起），而不是第 16 行。
- 实际公开接口：input_ids INT64[1,L]，style FP32[1,256]，speed FP32[1] → waveform FP32[1,S]。此夹具 L=16、speed=1.0。时长预测由 sigmoid、sum、除以 speed、round、clip 产生，时长和决定 S；同 L 不是同 S 的保证。
- 用未改动的动态 ONNX、CPUExecutionProvider、4 个线程运行三次并比较；另建只增加 graph outputs 的探针，读取时长及真实边界，不用探针时间作基线。

## 实验记录与切分选择
- ONNX 正式 checker 通过。IR9 / opset20；2,463 个节点、554 个 initializer。完整算子计数与 Sin 名称见 graph.json。编码器含 12 次共享 ALBERT 注意力计算，后接文本和时长预测的 LSTM 以及 F0/噪声条件；解码器负责风格调制的卷积、上采样和时频合成。图上共 102 个 MatMul、88 个 Conv、6 个 LSTM、6 个 ConvTranspose、51 个 Sin；其中 48 个 Sin 位于生成器的残差块。
- 用 producer/consumer 边而不是节点排列表顺序切分。完整 encoder→decoder 只有三条计算值边，本句为 FP32[1,512,65] + 两个 FP32[1,130]，共 **134,160 字节**（另有共享 style）。但时长展开用 Range / CumSum，整段不能仅靠固定 token 数静态化。固定 L 的 ALBERT 前段没有此依赖。
- 声码器末级共享输入 FP32[1,128,7801]，合并 resblocks.3/4/5 与 conv_post 后的输出 FP32[1,22,7801]。若逐 Sin 或逐卷积退出设备，每次都要传大激活；一次提交连续大段更值得试。原图 STFT 窗长度 20；iSTFT 尾部使用 ConvTranspose、NonZero、ScatterND，不强行并入同一分区。
- 参考输出 39,000 个样本（24,000 Hz，1.625 s）；peak 0.385432，RMS 0.066541，三次逐值相同。原始参考、实测中间尺寸、各 token 时长及本机运行时间在 fixture/reference.json。手机延迟要在同机测量，不引用桌面数字作为速度收益。
- fixture/{input_ids,style,speed,waveform}.npy 均保留 ONNX 原布局；reference.wav 为单声道 PCM16，reference.pcm 是相同的小端无头采样。对比数值请用未量化 waveform.npy。
