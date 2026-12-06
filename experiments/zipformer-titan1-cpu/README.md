# Titan_1：小型中英 Zipformer CPU，FP32 对照混合 INT8

2026-12-04，`2023-02-16 small` 两版均在 Titan_1 跑通。**混合 INT8 端到端计算快 1.68×，峰值 RSS 从 230.8 降至 178.7 MiB；但三个带标签子集的点估计都变差，test-other 的 WER 上升最多（+2.91 个百分点）。** 后续 NPU 对照保留 FP32 作准确率参考、混合 INT8 作 CPU 速度参考；不把二者当作等精度。

[逐 WAV 转写、错误数、延迟](run-01/per-wav.csv) · [机器可读汇总](run-01/summary.json) · [原始真机日志](run-01/) · [模型来源](model-source.md) · [语料来源](fixtures/SOURCES.md) · [ONNX 端口和算子统计](onnx-graphs.json)

## 需求 spec

在连接的 Titan_1 上运行指定的顶层小型中英模型；纯 FP32 与混合 INT8 用同一批 WAV、同样的流式处理和分组参考文本。给出可追溯的英文 WER、中文 CER、端到端速度、内存和模型体积，单列论文口径。覆盖带缓存的多块输入、中英混读通路和尾块输出，不换用其他双语权重。

## 技术路线 spec

1. **固定模型与样本。** ModelScope 未核实到同名同版镜像；实际从 [k2-fsa 官方 GitHub 同名归档](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16.tar.bz2)提取顶层文件。混合 INT8 只用 INT8 encoder 和 joiner，decoder、词表与 FP32 相同。先用随包 10.053125 秒中英混读 WAV 验通路，两版产生相同的非空转写、各解码 32 块。此 WAV 无人工参考，不算入 WER/CER。
2. **固定真机条件。** Titan_1（系统属性 `Titan 1`）、MT6897、Android 16/API 36、arm64；sherpa-onnx 2.0.3 Android 原生 C API，provider=CPU，单线程，`taskset 80` 绑定 CPU 7；greedy search。未锁频，四个正式块前后读到的电池温度均为 28.0 ℃（不是 SoC 结温）。未装 APK，未使用 NPU。
3. **交错计时。** 同一批 36 条 PCM16/单声道/16 kHz，共 248.8163125 秒；LibriSpeech clean、other、AISHELL-1 test 各 12 条。顺序为 FP32 → INT8 → INT8 → FP32。每块是新进程，预读 WAV，然后创建一个 recognizer；热身两条，完整跑同一批 WAV 两遍。每档共 144 次设备内计时，准确率对同一条只计一次；每档四遍的该句转写都一致。
4. **固定计时、评分口径。** 快喂每次 100 ms PCM，不等待实际播放；每个 WAV 一条新 stream，禁用中途端点切分，按[上游 C 示例](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/c-api-examples/streaming-zipformer-c-api.c)补 300 ms 零值后结束并解码剩余帧。热计时含特征生成、编码、搜索及最终结果读取，不含 ADB、磁盘读、模型初始化或日志输出。RTF = 总热处理秒 / 原始 WAV 总秒（不把补零计入音频时长）。错误率按分组累计编辑距离 / 累计参考单位数。英文做 NFKC、统一大小写、忽略普通标点、保留词内撇号；中文按字计，去空白和标点。另做 3 条 100 ms 节拍回放，用来观察首个 partial 与 EOF 后出 final 的时间，不作为真实麦克风端点测试。

## 真机结果

| 指标 | FP32 | 混合 INT8 | 变化 |
| --- | ---: | ---: | ---: |
| 热态端到端均值 / 条 | 492.5 ms | 293.4 ms | −40.4% |
| 热态端到端 p50 / p95 | 374.0 / 1,169.6 ms | 223.5 / 713.6 ms | −40.2% / −39.0% |
| 计算 RTF（越低越好） | 0.07125 | 0.04245 | **1.68× 加速** |
| `DecodeOnlineStream` 平均 / 块（含编码和 RNN-T 解码） | 22.24 ms | 13.11 ms | −41.1% |
| 进程峰值 RSS（取各档两进程的最大值） | 230.8 MiB | 178.7 MiB | −22.6% |
| 结束时进程 PSS（两块范围） | 180.6–180.7 MiB | 131.4–131.7 MiB | 约 −49 MiB |
| 进程内模型初始化（两块平均） | 1,202.2 ms | 1,215.2 ms | 未见加载加速 |
| 三张 ONNX 总体积（不计词表） | 109.85 MiB | 57.30 MiB | −47.8% |

每轮 RTF：FP32 **0.06947、0.07303**；混合 INT8 **0.04234、0.04256**。进程初始化计时没有清系统页缓存，不能当作闪存冷读；PSS 是结束时采样，不是峰值。

| 分组（各 12 条） | 参考单位 | FP32 | 混合 INT8 | INT8 − FP32 |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean · WER | 208 词 | 14.42%（30） | 15.38%（32） | +0.96 pp |
| LibriSpeech test-other · WER | 309 词 | 25.24%（78） | 28.16%（87） | **+2.91 pp** |
| 英文两 split 等权平均 WER | — | 19.83% | 21.77% | +1.94 pp |
| AISHELL-1 test · CER | 168 字 | 3.57%（6） | 4.76%（8） | +1.19 pp |

括号为编辑操作数。两档有 17/36 条原始文本不同；例如 AISHELL-1 的 `BAC009S0912W0373`，FP32 正确输出“拥有”，INT8 输出“雍勇”（新增 2 字错误）。小样本可观察回归，不足以估计完整测试集的误差。

3 条按节拍播放的诊断里，首个非空 partial 从 WAV 起点算，FP32 为 **835 / 1,135 / 1,134 ms**，INT8 为 **829 / 1,130 / 1,129 ms**（clean / other / AISHELL）。INT8 大幅降低计算耗时，但这三条的实际首字仅提前约 5–6 ms。固定分块下，等音频到齐的时间仍然存在。三条的 EOF 到 final 为 FP32 **21–33 ms**、INT8 **15–26 ms**；这里禁用了端点检测，不能用作说话结束到自动断句的指标。

## 与 ICLR 2024 论文怎么对照

[论文原文](../../docs/zipformer/references/zipformer-iclr-2024.pdf) 表 2–4 和图 3 的小模型各用相应的论文配置；与这次下载的 `2023-02-16 small` 双语流式导出不是同一权重或实验设置。

| 论文指标 | 论文中的参考 | 这次记录的对应量 |
| --- | --- | --- |
| 表 2：LibriSpeech WER、参数和 30 s encoder 运算量 | Zipformer-S：test-clean **2.42%**、test-other **5.73%**，**23.3M 参数、40.8 GFLOPs**（DeepSpeed） | 同名 split 小样本 WER 见上表；这版 FP32 三图共 **26.13M 个 FLOAT initializer 元素**，其中 encoder **19.45M**。这是导出张量的元素个数，不等同于训练参数。 |
| 表 3：AISHELL-1 CER | Zipformer-S：dev **4.40%**、test **4.67%** | test 小样本 **3.57% / 4.76%**。样本有限，不能据此判断优于论文模型。 |
| 表 4：WenetSpeech CER | Zipformer-S：Test Net **8.60%**、Test Meeting **13.97%** | 未跑 WenetSpeech。 |
| 图 3：平均延迟、峰值内存与平均英文 WER | V100、30 条 30 s 音频一批、只测 encoder，配英文两 split 平均 WER | Titan_1 单流端到端均值、进程 RSS/PSS、两 split 的平均 WER。Android RSS 不等于 V100 显存，两者的绝对速度也不能直接比较。 |

按实际 encoder 执行形状，`T=39` 特征帧、每块推进 32 帧，30 s（100 Hz）约计 94 块。仅计 Conv、MatMul 与 MatMulInteger，两版都约 **15.837 GMAC / 30 s**，其中混合 INT8 约 **11.536 GMAC** 落在 `MatMulInteger`。该统计不含 Softmax、量化、数据搬运和 decoder/joiner，也不是论文 DeepSpeed 全部 FLOPs；它说明量化主要改变算术类型，而非减少这部分数学工作量。形状在主机抓取，主机没有参与性能测速。

## 复测

在项目根目录执行。模型与 WAV 使用随本地实验保存的文件；输出换新目录以保留原数据。设备端工作区为 `/data/local/tmp/kokora-zipformer-titan1-cpu`，约 194 MiB。

```powershell
./experiments/zipformer-titan1-cpu/build.ps1
$py = './.venv/Scripts/python.exe'
$exp = 'experiments/zipformer-titan1-cpu'
$serial = '<adb devices -l 中 Titan_1 的序列号>'
foreach ($step in 'prepare','models','smoke','fast','paced') {
  & $py -X utf8 "$exp/measure.py" --serial $serial --out run-02 --action $step
  if ($LASTEXITCODE -ne 0) { throw "$step failed" }
}
& $py -X utf8 "$exp/summarize.py" "$exp/run-02"
& $py -X utf8 "$exp/inspect_onnx.py"
```
