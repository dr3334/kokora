# Titan_1：把流式 Zipformer 编码器放进一个 MDLA 分区

设备：Titan_1 / MT6897 / Android 16 API 36，sherpa-onnx 2.0.3 / Android ORT 1.28.2，NeuroPilot 7 / ncc-tflite MDLA 5.0。使用前次的 [小型中英 2023-02-16 模型](../zipformer-titan1-cpu/model-source.md)和 [36 条带人工参考的 WAV](../zipformer-titan1-cpu/fixtures/SOURCES.md)。

**保留 FP32 端口大分区作为 NPU 基线。** 它在真机上保留了 CPU FP32 的全部 36 条转写、降低约 78 MiB 峰值 RSS，端到端耗时比 CPU FP32 少 6.4%。若只看速度且可接受本批的识别退化，CPU 混合 INT8 仍最快。

## 跨块状态与实际分区

- **每块看 39 帧，前进 32 帧（320 ms），回接 35 个状态。** 单流是 5 个 encoder 栈，各 2 层；每栈有 length、avg、key、val、val2、conv1、conv2。原 ABI 每向 cache 1,091,664 B，含 5 个 INT64 张量共 80 B。原始模型状态加特征/输出合计 2,212,192 B/块。做过零缓存负例：同一块特征但清零历史，31/31 个非首块的编码输出都改变；新流清零重放首块，主机 FP32 输出相同。[状态表、首尾块及 reset 合同](cache/README.md)
- **原图 4,046 节点、31 类。** 原 63 个 Conv 和 162 个 MatMul 中，10 个位置投影 MatMul 在 N=1 定形后折叠成常量；其余 63 个 Conv 与 152 个非恒定 MatMul/Gemm **全部进入同一个 MDLA 分区**。按原图统计的 Conv/MatMul 逻辑 MAC，**166.65M/168.48M 每块（98.92%）**执行在该分区，余量是折叠掉的 1.83M，不是 CPU 矩阵运算。这不是全图 FLOPs 或芯片利用率。两个大分区都是每块调用一次 DLA，eDPA 在同一次调用里做端口转换/搬运。
- **留 CPU 的部分明确可数。** 大分区之外有 95 个固定图 encoder 节点：INT64 的 Gather 10 / Unsqueeze 30 / Add 20 / Concat 5，另有 INT64→FP32 Cast 20 和 FP32 Reciprocal 10。长度子图不改 INT64，倒数依原精度计算；半精度端口版本另外有 51 个输入 Cast 和 31 个输出 Cast。Fbank、FP32 decoder、FP32 joiner、greedy 搜索都还在 CPU（单独的 INT8 joiner 消融明确另列）。
- **编译负例。** 直接用 Expand→MUL 的广播没有执行计划：4 处 MUL 维度不兼容；固定尺寸后用重复 Concat 等价展开，编译通过。独立 INT64 Add / Cast 探针在目标编译器上被拒。动态长流状态不能靠改为半精度长度计数绕过这条限制。此版原图没有 Sin，不移植 Kokoro 的正弦近似。[转换和复现](conversion/README.md) · [广播负例](conversion/float-core/compile-expand-mul-failed.log) · [INT64 负例](conversion/compile-int64-probe.log)

| 候选 | 实际提交 | 逻辑边界 / 块 | 编译落点与原始节点清单 |
| --- | --- | ---: | --- |
| 输入 stem | 1 个 DLA；只做 3 个 Conv、激活和投影，约 13.65% 原 Conv/MatMul MAC | 28,864 B | [MDLA 日志](conversion/stem/compile.log) · [清单](conversion/stem/partition.json) |
| 大分区，FP32 端口 | 1 个 DLA，51 入 / 31 出；FP32 边界，MDLA 内部 relaxed FP16 | 2,212,376 B | [MDLA 日志](conversion/float-core/compile.log) · [清单](conversion/float-core/partition.json) |
| 大分区，FP16 端口 | 1 个 DLA，51 入 / 31 出；在 ORT 图内做 Cast，原 36 入 / 36 出 ABI 不变 | 1,106,188 B | [MDLA 日志](conversion/float-core-fp16io/compile.log) · [清单](conversion/float-core-fp16io/partition.json) |

两份大分区的执行计划均含一个 MDLA 主计算步骤；FP16 端口把 eDPA 的转换步骤从 55 减到 34。逻辑字节数来自真机重复调用记录，不能当作实际 DMA 流量。

## 实机检查

**端口与运行。** 先用 [双入双出探针](probe/README.md)验明端口顺序：不注册自定义节点时 ORT 拒绝加载；注册后，Neuron 同步执行 1 次、128 个 FP32 元素逐字节一致。再换入真正的 encoder，保留输入、输出、元数据和原 Sherpa 识别流程。每次 DLA 报错都会终止该 run，没有隐藏的 CPU 回退。

**连续块数值。** 取上次中英样本，设备跑 32 块，第 0、7、31 块保存全部 36 个输出并对照主机 FP32。两个大分区的结果均有限，保存的长度缓存全相等；大分区 FP32 端口的 encoder 输出相对 L2 三点为 **0.095% / 0.325% / 0.343%**，FP16 端口为 **0.095% / 0.341% / 0.445%**。这是包含累计状态误差的真机结果，不是把 CPU cache 逐块重新灌入。[FP32 端口逐张量](cache/android-float-core/summary.json) · [FP16 端口逐张量](cache/android-float-core-fp16io/summary.json)

**对照条件。** 同一 Android 设备和 36 条 WAV（248.816 s），固定 CPU 7 和 1 线程、100 ms 喂流、每条新 stream、greedy；每种条件 2 个进程、各热身 2 条、跑全批两遍，共 144 条计时。大分区 FP32 端口与 CPU FP32、混合 INT8 同轮交错（FP32→INT8→NPU→NPU→INT8→FP32，电池 27–28°C），与上一轮 CPU 精度口径一致但数据重新采集。FP16 端口独立两进程并引用该组 CPU 对照；结果页保留运行顺序与温度。端到端快喂时间不含 ADB、读 WAV、模型初始化；RSS/PSS 是 Android 进程指标，不包括驱动所有分配，也不是显存。WER/CER 按上一轮参考文本口径，每句重复不重复计分。

## 同批 WAV 的速度、内存和准确率

| 路径（decoder 始终在 CPU FP32） | 平均 / 条 | p50 / p95 | 计算 RTF ↓ | 进程峰值 RSS ↓ | clean WER | other WER | AISHELL CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 481.4 ms | 368.1 / 1,166.3 ms | 0.06966 | 230.4 MiB | 14.42% | 25.24% | 3.57% |
| CPU 混合 INT8（encoder + joiner） | 289.1 ms | 219.1 / 699.1 ms | **0.04182** | 178.5 MiB | 15.38% | 28.16% | 4.76% |
| MDLA 大分区 FP32 端口 + CPU FP32 joiner | 450.8 ms | 339.2 / 1,082.4 ms | 0.06522 | **152.1 MiB** | 14.42% | 25.24% | 3.57% |
| MDLA 大分区 FP16 端口 + CPU FP32 joiner | 444.7 ms | 341.0 / 1,003.6 ms | 0.06434 | 153.2 MiB | 14.42% | 25.24% | 3.57% |

两种 NPU 大分区各自 **36/36 条原始转写与 CPU FP32 完全一致**。错误数（参考单位）分别为 clean **30/208 词**、other **78/309 词**、AISHELL **6/168 字**；CPU 混合 INT8 则为 32/208、87/309、8/168。这是小样本上的质量结果。

**大分区加速了 encoder，但整个 ASR 并没有同幅加速。** 同一轮，FP32 encoder 的平均 ORT 时间从 **16.56** 降至 **10.77 ms/块**；DLA 同步调用占 **10.20 ms/块**（含后端内部搬运）。FP32 joiner 的 CPU 时间却从 **4.28** 上升到 **7.93 ms/块**，调用数始终是每块 8 次。本轮只能确认时间变化，未归因于具体 CPU 频率或带宽。最终 RTF 只降低 **6.4%**，峰值 RSS 降低 **78.3 MiB**；结束 PSS 从 **180.7 MiB** 降至 **83.7–84.0 MiB**。进程内 recognizer 初始化均值从 **1,121 ms** 降至 **97 ms**，但 NPU 首块还需约 **60–69 ms** 懒加载 DLA，两者不等于首字延迟。

**FP16 端口不作为默认。** 它把逻辑流量减半、DLA 平均时间从 10.20 降到 9.02 ms/块，但整批 RTF 只再降约 1.4%，并且闭环张量误差较大。Stem 小分区是边界对照：单独一轮 RTF **0.06991** 对当轮 CPU FP32 **0.07138**，约 2.1% 改善，未获得稳定的 p95 改善；同样 36/36 条文本一致。

- [大分区同轮原始数据及逐条 CSV](float-core-matrix/) · [汇总 JSON](float-core-matrix/summary.json)
- [FP16 端口原始数据及逐条 CSV](fp16io-pair/) · [汇总 JSON](fp16io-pair/summary.json)
- [Stem 小分区及当轮对照](stem-matrix/) · [汇总 JSON](stem-matrix/summary.json)

### CPU INT8 joiner 消融：单阶段变快，整批没变快

保持同一个 FP32 端口 MDLA encoder，只替换 CPU joiner。另测两进程（28–29°C）得到 **RTF 0.06590、峰值 RSS 142.7 MiB**；clean WER **15.87%**、other WER **27.51%**、AISHELL CER **4.76%**，15/36 条原始转写不再与 FP32 一致。CPU joiner 从 7.93 降至 3.40 ms/块，但该次 DLA 同步调用从 10.20 升至 12.84 ms/块，整体未变快。两组不在同一交错轮里，不能说换 joiner 导致 DLA 变慢；这个变体不作为默认。[消融原始数据及逐条 CSV](npu-int8-joiner-pair/) · [汇总 JSON](npu-int8-joiner-pair/summary.json)

## 复测

在项目根目录的 PowerShell 执行。先准备上一轮 [CPU 实验](../zipformer-titan1-cpu/README.md)的运行库与模型、WAV；若它们还未推送到当前手机，先执行上一轮的 `measure.py --action prepare` 和 `--action models`。NPU 候选由 [转换步骤](conversion/README.md)生成，现有 TFLite、DLA 和模型不必重复编译。真机只使用上一轮目录下的独立 `npu/` 子目录。

```powershell
$e = 'experiments/zipformer-titan1-npu'
$py = './.venv/Scripts/python.exe'
$serial = '<adb devices -l 中 Titan_1 的序列号>'
& "$e/build.ps1"
foreach ($step in 'deploy','smoke','matrix') {
  & $py -X utf8 "$e/run.py" --serial $serial --candidate float-core --out "$e/retest-core" --action $step
  if ($LASTEXITCODE -ne 0) { throw "$step failed" }
}
& $py -X utf8 "$e/compare.py" "$e/retest-core"
```

候选诊断：`--candidate float-core-fp16io` 用半精度物理端口；`--action candidate --cpu-joiner-int8` 用同一 MDLA encoder，只替换 CPU 端 joiner 文件。两进程诊断可用 `compare.py <结果目录> --cpu-from <完整矩阵目录>` 引用同组 CPU 原始数据。真机闭环张量验证入口是 `check_cache.py --serial <序列号> --candidate float-core`；默认不覆盖已有真机数值证据。ADB 桥接只在这个独立基准进程用 `LD_PRELOAD`，为固定版本 ORT 的 encoder session 注册实验节点，不改变 sherpa-onnx 的原始包、设备设置或其他进程。
