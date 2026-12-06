# Titan_1：MNN 原生 W8 权重与动态 INT8 计算

**原生 W8 转换成功，Titan_1 确认跑到了 INT8 矩阵乘，但全编码器动态 W8A8 未过保精度门槛。** 同份 W8 编码器从 Normal 切到 Low 后，36 条评分音频的计算 RTF 从 **0.05162** 降到 **0.03499**（约少 32%），峰值 RSS 从 **291.4** 降到 **239.7 MiB**。识别输出降为 27/36 条与 FP32 一致，两条长流也分别出现 5 和 18 处归一化转写差异。保留原部署。

## 原生模型与实机指令

[转换日志](build/convert.log) · [185 层权重清单](build/weight-inventory.json) · [ARM INT8 真机证据](profile/README.md) · [运行日志与采样](../../run-02-w8a8/)

原生编码器 `encoder.mnn` 大小 **33,117,664 B（31.58 MiB）**，是 MNN FlatBuffer 内的 IDST W8 权重，可直接由 MNN 读，不需要 SafeTensors、外置权重或改成另一模型。完整设备包 **62.09 MiB**，包含原 FP32 decoder 和 joiner。

在独立的 Android `simpleperf` 采集中，Normal 的 26,284 个 `libMNN.so` 可解码用户态样本未命中所检查的 INT8 指令；Low 的 16,420 个样本有 **1,101 个实际落到 ARM I8MM 的 `smmla`**，涉及 52 个指令地址。两个进程用同一份发布库和完全相同的 W8 权重。这个结果证明 INT8 计算在执行，但采样数不用于估计 INT8 算量比例。

## 同一轮 Titan_1 结果

| MNN 路径 | 36 条一致 | 长流编辑数 | RTF ↓ | 峰值 RSS (MiB) | clean WER / other WER / AISHELL CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 控制 | 36/36 | 0 / 0 | 0.05598 | 404.5 | 14.42% / 25.24% / 3.57% |
| 编码器 Arm82 FP16 | 36/36 | 4 / 11 | 0.04170 | 278.6 | 14.42% / 25.24% / 3.57% |
| 编码器 W8，`Memory_Normal` | 31/36 | 4 / 6 | 0.05162 | 291.4 | 14.42% / 26.21% / 3.57% |
| 编码器 W8A8，`Memory_Low` | 27/36 | 5 / 18 | **0.03499** | **239.7** | 13.94% / 26.86% / 3.57% |
| 仅 6 个 FFN 投影 W8，`Memory_Normal` | 35/36 | 0 / 0 | 0.05457 | 397.4 | 14.42% / 25.24% / 3.57% |
| 仅 6 个 FFN 投影 W8，`Memory_Low` | 35/36 | 0 / 0 | 0.05388 | 394.5 | 14.90% / 25.24% / 3.57% |

长流编辑数是相对 MNN FP32 的差异，不是人工参考 WER/CER。速度与质量用的都是相同 36 条短句，两条长流另外验证跨块回接；RSS 包含长流。[完整数字与分母](../../run-02-w8a8/summary.json) · [逐 WAV 转写和差异](../../run-02-w8a8/paired.csv)

只量化中段六个 FFN 投影仍能采到 INT8：[23 次 `smmla` 命中](profile/six/summary.json)。它保住了两条长流，但仍有一条短句变化，且 Normal → Low 的 RTF 降幅只有约 1.3%。这轮每档一个计时进程（27–29°C），小差异不作为稳定加速依据。全编码器 Low 的 RTF 比同轮 Arm82 FP16 低约 16%，代价是明显更多的输出差异。

## 需求 spec

用 `2023-02-16 small` 的原始 FP32 ONNX encoder 生成 MNN 原生 `.mnn` 权重并验证真实执行精度。保留 decoder、joiner 和词表，不换成 ModelScope `2023-02-20`。36 条评分 WAV、两条长流以及速度和内存都在 Titan_1 验证；电脑只转换、交叉编译和读设备记录。只在短句逐条及长流转写、步数都满足[既有保精度门槛](../../plan.md)时考虑替换部署。

## 技术路线 spec

- 使用 MNN 3.6.2 转换器从 FP32 ONNX 输出原生 FlatBuffer，`weightQuantBits=8`、`weightQuantBlock=64`。检查 185 个携带权重的 Conv2D（含转成 Conv2D 的 MatMul）为 IDST W8，未写入静态 INT8 激活比例。
- 完全相同的模型文件、runner 和发布版 `libMNN.so` 对跑。只有 encoder 独立的 runtime 在 `Memory_Normal` / `Memory_Low` 之间切换，高精度模式及原缓存接口不变；`Memory_Low` 让适用算子尝试动态激活量化，并不要求整个流式图都使用 INT8。
- 性能沿用 CPU 7 / 单线程的 36 WAV 快喂口径；另起进程采 CPU 指令样本，Normal 是负对照，样本不混入测速。运行时强证据以实际命中的 INT8 指令为准，不用转换后缀或配置名代替。

## 复测

从项目根目录运行，复用[现有的真机语料](../../README.md)。`run-03-w8a8` 是新的采集目录，避免覆写既有数据。

```powershell
$py = './.venv/Scripts/python.exe'
$e = 'experiments/zipformer-titan1-mixed'
$serial = '<Titan_1 的 adb 序列号>'
$run = @('--serial', $serial, '--out', "$e/run-03-w8a8")
& "$e/mnn/w8a8/build.ps1"
if ($LASTEXITCODE -ne 0) { throw '转换或编译失败' }
& $py -X utf8 "$e/run_trial.py" @run prepare
if ($LASTEXITCODE -ne 0) { throw '设备语料准备失败' }
foreach ($mode in 'normal','low') {
    & $py -X utf8 "$e/run_trial.py" @run run --name "mnn-w8-$mode" --package "$e/mnn/w8a8/package" --encoder-memory $mode --simpleperf
    if ($LASTEXITCODE -ne 0) { throw "mnn-w8-$mode 失败" }
}
& $py -X utf8 "$e/run_trial.py" @run run --name mnn-reference --package 'experiments/zipformer-titan1-alt/mnn/package'
if ($LASTEXITCODE -ne 0) { throw 'mnn-reference 失败' }
& $py -X utf8 "$e/run_trial.py" @run run --name mnn-encoder-fp16 --package "$e/mnn/encoder-fp16/package"
if ($LASTEXITCODE -ne 0) { throw 'mnn-encoder-fp16 失败' }
& "$e/mnn/w8a8/package_selective.ps1"
& $py -X utf8 "$e/run_trial.py" @run run --name mnn-six-w8-normal --package "$e/mnn/w8a8/selected-six/package" --encoder-memory normal
if ($LASTEXITCODE -ne 0) { throw 'mnn-six-w8-normal 失败' }
& $py -X utf8 "$e/run_trial.py" @run run --name mnn-six-w8-low --package "$e/mnn/w8a8/selected-six/package" --encoder-memory low --simpleperf
if ($LASTEXITCODE -ne 0) { throw 'mnn-six-w8-low 失败' }
& $py -X utf8 "$e/audit.py" "$e/run-03-w8a8"
```

逐指令复核见[采样工具用法](profile/README.md)；选六层的录制可单独传给相同的审计工具，并保存到独立目录。
