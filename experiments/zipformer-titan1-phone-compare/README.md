# Titan_1：用 Qwen-ASR Demo 的 Sherpa 比较两版 Zipformer

**同一个 Demo 后端，small FP32 比手机里的 02-20 处理快 2.06 倍，small W8 快 2.75 倍。** 在这一小批语料上，02-20 的英语 WER 更低，small 的普通话 CER 更低。速度优先且需要保住现有转写的部署，仍首选 small FP32；W8 是更快的取舍，不等同于原精度。

## 实机结果

| 模型（含词表） | RTF ↓ | p50 / p95（ms） | 峰值 RSS（MiB） | 英语 clean WER | 英语 other WER | 普通话 CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Demo `02-20`（281.66 MiB） | 0.14365 | 754.45 / 2,288.76 | 1,018.6 | 11.54% (24/208) | 19.09% (59/309) | 8.33% (14/168) |
| `02-16 small` FP32（110.25 MiB） | 0.06984 | 366.85 / 1,105.56 | 496.7 | 14.42% (30/208) | 25.24% (78/309) | 3.57% (6/168) |
| `02-16 small` encoder W8（57.16 MiB） | **0.05219** | **272.38 / 828.82** | **338.6** | 13.94% (29/208) | 26.21% (81/309) | 3.57% (6/168) |

每档 72 条计时，对照了同一 36 条 WAV（原始音频共 248.816 s）。两轮 RTF 分别为 `02-20` **0.13943 / 0.14788**、small FP32 **0.06947 / 0.07022**、small W8 **0.05205 / 0.05234**，三档顺序稳定。三种模型对每条 WAV 的解码步数都一致；`02-20` 与 small FP32 在规范化后只有 **11/36** 条全文一致。模型初始化分别约 **1.87–2.00 s**、**0.85–0.86 s**、**0.58–0.59 s**，单列不混入 RTF。

[汇总和各批元数据](run-01/summary.json) · [逐条转写、错误与两轮用时](run-01/paired.csv) · [原始设备输出、JNI 日志和释放记录](run-01/)

## 需求 spec

比较手机 Demo 里的中英流式 Zipformer **2023-02-20** 与之前下载、转换成 MNN 的 **2023-02-16 small**。测速、内存和转写全部来自同一台 Android 真机。保留原 APK、模型和配置；不同 checkpoint 的结果不是同模型量化收益。

## 技术路线 spec

- 原位读取 Demo 在手机上的三件 `2023-02-20` 模型与词表，不重复下载或替换。另一边临时暂存原 small 的 FP32 MNN 和只压 encoder 权重的 W8 MNN，decoder/joiner 沿用原文件。
- 用 `app_process` 调用已安装 Demo APK 的原 `OnlineRecognizer` Java 类与**同一份** `libsherpa-mnn-jni.so` / `libMNN.so`，只换模型输入。缓存和 greedy 解码由原 Demo 的 Sherpa 实现负责；不走 UI、麦克风或额外界面逻辑。格式标注 `.int8.mnn` 或 W8，不代表整图以 INT8 计算。
- Titan_1 / MT6897：CPU 7、1 线程、16 kHz PCM，每次喂 100 ms，禁端点、greedy、尾补 300 ms。用[之前的 36 条评分 WAV](../zipformer-titan1-cpu/fixtures/SOURCES.md)，每档两个独立进程，顺序为 `02-20 → small FP32 → small W8 → small W8 → small FP32 → 02-20`。每进程热身两条，每次测 36 条。先做三档中英混读烟测。
- 快喂 RTF 只计从建流到文本返回，不含 WAV 读取、模型初始化、ADB 与 UI，不能当成麦克风首字延迟。p50/p95 来自每档 72 个时长；进程峰值 RSS 包含 Java 运行时，和旧独立 CLI 的绝对 RSS 不直接混比。每条参考转写只计一次 WER/CER，另核实每档两轮输出一致。

## 复测

从项目根运行，手机需有 Qwen3-ASR Demo、已有的 02-20 模型目录与 CPU 实验 WAV。每次部署使用新临时目录，结束时只撤掉本次暂存文件。

```powershell
$exp = 'experiments/zipformer-titan1-phone-compare'
$py = './.venv/Scripts/python.exe'
$serial = '<Titan_1 adb 序列号>'
& $py -X utf8 "$exp/capture_apk_libs.py" --serial $serial
if ($LASTEXITCODE -ne 0) { throw '读取 Demo ARM64 库失败' }
& "$exp/build.ps1"
& $py -X utf8 "$exp/measure.py" --serial $serial --out "$exp/run-02"
if ($LASTEXITCODE -ne 0) { throw '设备测速失败' }
& $py -X utf8 "$exp/summarize.py" "$exp/run-02"
```
