# ncc-tflite：把 Zipformer v1 编码器的动态浮点核心交给 MDLA 5.0

这三种模型都保留原始 36 入 / 36 出和同样的 sherpa-onnx 模型元数据，服务单流 `N=1`。CPU 端 decoder、joiner、搜索和 Fbank 均不在此转换中。缓存和跨块测试输入见 [真实语音夹具](../cache/README.md)。

## 分区归属与证据

| 候选 | 编译进入 MDLA | 逻辑边界 / chunk | 编译执行顺序 | 证据 |
|---|---|---:|---|---|
| Stem，FP32 物理 I/O | 3 Conv、3 组激活与 1 FC；22,998,656 个原图主算子 MAC（13.65%） | 28,864 B，1 入 / 1 出 | 1 个 eDPA，1 个 MDLA | [原图节点和保留算子](stem/partition.json) · [编译日志](stem/compile.log) |
| 浮点核心，FP32 物理 I/O | 定形图的 1,427 个浮点节点进入 TFLite；一个 MDLA 大分区包含 63 Conv + 92 Gemm + 60 MatMul 的等价实现 | 2,212,376 B，51 入 / 31 出 | 51 个 eDPA 入，1 个 MDLA，4 个 eDPA 出 | [逐节点与端口](float-core/partition.json) · [编译日志](float-core/compile.log) |
| 同一核心，FP16 物理 I/O | 与上一行同一数学子图；真实外部 ONNX API 仍然 FP32 | 1,106,188 B，51 入 / 31 出 | 30 个 eDPA 入，1 个 MDLA，4 个 eDPA 出 | [逐节点与端口](float-core-fp16io/partition.json) · [编译日志](float-core-fp16io/compile.log) |

P50、平均时延和 WER/CER 由 Android 实验记录；表中 eDPA/MDLA 是编译器 execution order。逻辑字节是传给 Neuron Runtime 的端口大小，不是芯片内部 DMA 字节。浮点核心的等价原 Conv / MatMul 计算中，166,653,120 MAC/块（原 168,479,936 的 **98.92%**）进入 MDLA；其余 1,826,816 MAC/块来自 10 个 `/linear_pos*/MatMul` 的位置投影，固定窗口后离线常量折叠，CPU 不再执行。这个比例不是总 FLOPs 或实测时延占比，也不计改写 CumSum 引入的工作。

- **定形与 CPU 残留：** 原图 4,046 节点，固定 batch=1 和窗长 39 后用 ORT basic optimizer 折叠形状索引、位置与相对注意力位置常量，剩 1,522 节点；92 个 MatMul + bias 在 ORT 定形图中记作 Gemm。两个核心版本除半精度适配 Cast 外，保留同样的 **95 个 CPU 节点**：Gather 10、Unsqueeze 30、Add 20、Concat 5（均处理 INT64 长度族），另有 Cast 20（INT64→FLOAT32）、Reciprocal 10（FLOAT32）。这些动态操作只消费 `cached_len`，其 5 个 INT64 输出直接回接，避免把绝对长度状态改成 FP16。FP16 物理 I/O 版再有 51 个入端 Cast 和 31 个出端 Cast；浮点状态按规则经过半精度往返。
- **INT64 编译反证：** [最小 `[2,1]` Add→Cast 编译日志](compile-int64-probe.log)明确拒绝 INT64 ADD 输入/输出和 INT64 CAST 入口；eDPA 也不支持 INT64→FP16。10 个 Reciprocal 为与长流精确累计长度同侧执行而保留在 CPU，不是断言该算子不支持。
- **在 MDLA 上等价改写：** Conv 转成 TFLite NHWC、常数矩阵以 FC 表达、注意力二输入用 BatchMatMul、倒方根用 RSQRT。10 次固定索引 GatherElements 经对真实索引逐元素核对，改成切片与 reshape 的相对位移；10 次 axis=0 CumSum 用固定下三角矩阵乘法计算前缀和。不设查表的三角函数近似。四个上采样 Expand 曾用乘常量 1 表达，MDLA [拒绝这四处互补维度广播](float-core/compile-expand-mul-failed.log)，最终用沿单例轴重复 Concat 表达。
- **验证边界：** 编译时 `--relax-fp32`，FP32 物理 I/O 不代表 MDLA 内部全 FP32。两核心用 32 块真实 WAV Fbank，在主机 LiteRT 上回接各自的浮点缓存，`encoder_out` 对 ORT FP32 的跨块最大绝对误差：FP32 物理 I/O **1.35e−5**，FP16 物理 I/O **0.03828**；后者的最大相对 L2 **0.00710**，而单块喂参考缓存时为 **0.000721**。此差显示边界半精度可能逐块积累。这些不包括 MDLA 设备内部舍入，最终以 Android 多块张量与完整 ASR 对照为准。[FP32 物理 I/O 主机验证](float-core/real-fixture-litert.json) · [FP16 物理 I/O 主机验证](float-core-fp16io/real-fixture-litert.json)。

## 复现

项目根目录 PowerShell，使用既有的 `encoder/.venv`、WSL NP7 7.0.8 的 ncc-tflite 7.3.15：

```powershell
$dir = 'experiments/zipformer-titan1-npu/conversion'
$py = './encoder/.venv/Scripts/python.exe'
& $py "$dir/build_stem.py"
& $py "$dir/static_inspect.py"
& $py "$dir/build_core.py" float-core
& $py "$dir/build_core.py" float-core-fp16io --half-io
& $py "$dir/validate_fixture.py" float-core float-core-fp16io

$env:WSL_UTF8 = '1'
$p = "/mnt/d/kokora/$dir"
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$p/stem/stem.tflite" "$p/stem/zipformer-stem.dla" --relax-fp32
foreach ($name in 'float-core','float-core-fp16io') {
    wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$p/$name/$name.tflite" "$p/$name/$name.dla" --relax-fp32
    if ($LASTEXITCODE) { throw "compile failed: $name" }
}
```

部署器每种候选只需要自己的 `encoder-neuron.onnx` 和一个 `*.dla`。`static.onnx` 是主机 ORT 中间图，不推送。FP32 版的 `input*.f32`、`expected*.f32` 是随机 Fbank-like 夹具而非真实录音；真实录音采用独立的 `cache/encoder-fp32.npz`，由完整原生路径验证。
