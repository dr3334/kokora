# Titan_1：同源 Zipformer 的 ncnn 与 MNN CPU 版

模型锁定为 **2023-02-16 small 中英流式 transducer**，默认每块推进 32 帧。ncnn 使用 [k2-fsa 发布的同源模型](https://k2-fsa.github.io/sherpa/ncnn/pretrained_models/zipformer-transucer-models.html)；MNN 使用 [上一轮官方 FP32 ONNX 三张图](../zipformer-titan1-cpu/model-source.md)做转换。没有用官方 MNN 教程的 2023-02-20 权重替换测试模型，也没有把 INT8 ONNX 拿去转换。目标是比较部署实现，不是比较两个不同训练模型。

## 实验设计

- [同一批语料](../zipformer-titan1-cpu/fixtures/SOURCES.md)：LibriSpeech clean、other、AISHELL-1 test 各 12 条，共 36 条约 248.816 秒；另用同一个 10.053125 秒中英混读 WAV 做通路检查，不计入准确率。
- Titan_1 / MT6897、Android 16 API 36、arm64；固定 CPU 7、1 线程、greedy；每个 WAV 新建流、每次喂 100 ms、关闭端点切分、最后补 300 ms 的零 PCM 后 flush。快喂以设备内单调时钟计时，不等真实播放；不计 ADB、文件读取、建模型或日志写盘。RTF 用整个批次的处理秒数除以实际原始音频秒数，补零不计进分母。
- 每档两个进程，各热身两条并将 36 条 WAV 跑两遍。每档 144 条设备计时，统计 mean/p50/p95；峰值 RSS 取两进程的最大值，PSS 是进程结束前的样本。模型初始化单独记录。WER/CER 复用同一份参考与规范化函数，每条评分一次。
- 设备存储不足以同时常驻两套额外模型。ADB 部署到各自的临时路径，每次只暂存一个后端。部署器核对文件大小，测完只撤掉本次传入的手机临时副本；本地可部署文件与现有 CPU/NPU 实验保留。

## Titan_1 实测结果

**两版均可用，取舍不同。** ncnn 约少 58 MiB 进程峰值 RSS，模型也更小，但本轮热推理比 ORT FP32 慢约 4.5%。MNN FP32 在本批转写不变的情况下把平均处理时长缩短 18.8%，但峰值 RSS 增至 389.5 MiB。CPU 混合 INT8 仍最快，代价是三个小样本子集的错误率都上升。

[ncnn 构建与模型来源](ncnn/README.md) · [MNN 转换与缓存验证](mnn/README.md) · [逐 WAV 转写和耗时](run-01/per-wav.csv) · [汇总 JSON](run-01/summary.json) · [原始 Android 日志](run-01/)

| Android CPU 路径 | 均值 / 条 | p50 / p95 | 计算 RTF ↓ | 峰值 RSS | 模型初始化均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ORT FP32 | 481.9 ms | 366.3 / 1,126.2 ms | 0.06973 | 230.5 MiB | 1,147.8 ms |
| ORT 混合 INT8 | 292.3 ms | 220.3 / 702.1 ms | **0.04229** | 178.4 MiB | 1,192.7 ms |
| ncnn，FP32 计算 | 503.8 ms | 381.6 / 1,189.6 ms | 0.07289 | **172.6 MiB** | **139.7 ms** |
| MNN FP32 | 391.3 ms | 296.3 / 925.1 ms | 0.05662 | 389.5 MiB | 224.1 ms |

初始化是程序内建模型/会话的时间，没清系统文件缓存，也不是首个词的延迟。结束时 PSS 两进程范围：ORT FP32 180.58–180.64、混合 INT8 131.49、ncnn 139.36–139.53、MNN 357.99–358.12 MiB。对照中电池温度为 27–29°C；各进程 RTF 和配置见汇总。

| 评分组 | 参考单位 | ORT FP32 | ORT 混合 INT8 | ncnn | MNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean WER | 208 词 | 14.42%（30） | 15.38%（32） | 14.42%（30） | 14.42%（30） |
| LibriSpeech test-other WER | 309 词 | 25.24%（78） | 28.16%（87） | 25.24%（78） | 25.24%（78） |
| AISHELL-1 test CER | 168 字 | 3.57%（6） | 4.76%（8） | 3.57%（6） | 3.57%（6） |

- **ncnn：**官方模型包的 `.bin` 含 FP16 权重存储；手机运行关闭 Vulkan 和低精度计算，按 **FP32 运算**计，不能称为完全等同的 FP32 权重。24/36 条与 ORT FP32 的原字符串不同，但区别都只是首部空格，去掉首尾空格后 36/36 一致。部署包 **54.84 MiB**（含模型和原生可执行文件）。
- **MNN：**3.6.2，未做权重量化，CPU 高精度模式。模型转换后整数 ID、长度缓存为 INT32；32 块真实闭环里，长度缓存与原 INT64 ONNX 参考逐值相等，编码器最坏相对 L2 为 **5.68e−6**。手机上 36/36 条原始转写与 ORT FP32 一致。部署包 **115.18 MiB**（含模型、原生程序和运行库）。
- 两版均在手机完成同一个中英混读烟测，音频 160,850 个采样，各解码 32 块。36 条评分 WAV 的解码块数四种路径逐条一致。结果只覆盖这批配对语料，不外推到论文全量测试。

## 复测命令

先准备 [既有 CPU 实验](../zipformer-titan1-cpu/README.md)的 arm64 benchmark、原模型、语料及音频清单。按各后端的本地构建说明准备其 `package`，然后从项目根目录运行：

```powershell
$py = './.venv/Scripts/python.exe'
$e = 'experiments/zipformer-titan1-alt'
$serial = '<Titan_1 的 adb 序列号>'
foreach ($step in 'before','ncnn','mnn','after') {
    & $py -X utf8 "$e/run.py" --serial $serial --out "$e/run-02" --action $step
    if ($LASTEXITCODE -ne 0) { throw "$step failed" }
}
& $py -X utf8 "$e/compare.py" "$e/run-02"
```

轮次为 CPU FP32 → CPU 混合 INT8 → ncnn → MNN → CPU 混合 INT8 → CPU FP32。后端各自先烟测再采两个正式进程；部署、CPU 语料及硬件设置和各次温度都记录在结果目录。
