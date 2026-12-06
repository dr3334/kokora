# Kokoro / MT6897：5 秒以内每段一次 NPU，长句自动切分

在 Titan_1（ro.hardware=mt8792，平台 mt6897）上，默认 **smart** 模式使用 WSL NeuroPilot 7 编译的四个 MDLA 5.0 归档。模型自己预测时长：不超过 5 秒整段运行；超过上限才按标点、词或合法音素边界拆分。每个最终段只调一次 NPU，生成的 24 kHz 波形按顺序完整拼接。

## 直接合成与试听

当前设备已部署。在仓库根目录运行；新设备或部署目录被清除时加 `--install`。输入是 **Kokoro 音素**，不是自然语言原文。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 hybrid/synthesize.py --output hello.wav
~~~

合成长句并导出每个小段：

~~~powershell
$ph = (Get-Content -Raw -Encoding utf8 vocoder/bucket200-fold-fp16io/long/fixture.json | ConvertFrom-Json).phonemes
.\.venv\Scripts\python.exe -X utf8 hybrid/synthesize.py --phonemes "$ph $ph" --output long.wav --segments-dir parts
~~~

[短句实机 WAV](segmentation/evidence/demo/001.wav) · [长句实机 WAV（6.350 秒）](segmentation/evidence/demo/002.wav) · [分段音素与时长清单](segmentation/evidence/parts/utterance-002/segments.json)。多条独立句子可重复给 `--phonemes`、指定输出目录，在同一进程复用模型。`--speed` 调语速，`--voice` 指定兼容的音色 BIN。需要**保留整句上下文**时可选 `--mode bucket`：在模型 token 上限以内、预测时长超过 5 秒时走原图 CPU，不改变断句。

## 为什么默认不是全 INT8

完整 ONNX 的官方 q8 和本地宽覆盖 W8A8 均有浮点岛。另将 **65 帧 NPU 生成器**编成严格 INT8：同句整段 p50 从 **482.4 降到 299.0 ms**；但四条留出语音全部削波。只量化 12 个音色 FC，未见男声 SNR 为 34.70 dB，低于 35 dB 接受线。再从两个 6 层子集中按开发集选出一个，接到发布版 PCM 归档：6 句中仍有 2 句低于门槛，整段 p50 为 479.3 ms，对照为 472.5 ms。因此四档保持高精度。[量化实验与同句试听](quant/README.md) · [发布 ABI 上 6 句的结果](quant/generator/split6/result.json)。

## 已投入默认路径的优化

| 改动 | 真机证据 |
|---|---|
| 输入端：CPU 上按帧并行执行原 STFT，NEON 整理实部/虚部 | 65 帧对照，STFT p50 **34.57 → 15.77 ms**；同一个频谱生成器的整段 p50 **471.96 → 453.48 ms**，39,000 点逐位一致。[实测](cpuopt/README.md) |
| 输出端：65 帧档将原图另外 45 个节点的波形重建并入生成器，NPU 直接返回 PCM | 分区由 973 扩至 **1,018 个原图节点**；边界输入＋输出 **1,676,140 → 1,145,652 B**，仍为 1 run。两轮计时一轮略快、一轮接近持平；其余三档保留原切口。[四档 ABBA](waveopt/README.md) |
| 长句：先按真实时长判断，超限父句只跑时长预测，不生成再丢弃 | 200 帧整句 1 run；201 帧拆为 147＋106 帧，2 runs；551 个音素符号拆成 7 段、7 runs，额外 3 次仅 CPU 时长探测。[逐例清单](segmentation/evidence/checks.json) |

### 最终部署与原图 CPU：同批端到端对照

| 输入 | 原图 CPU p50 | smart p50 | 加速 | NPU runs |
|---|---:|---:|---:|---:|
| d=26，0.650 s | 365.9 ms | 233.1 ms | 1.57× | 1 |
| d=65，1.625 s | 996.5 ms | 465.8 ms | 2.14× | 1 |
| d=92，2.300 s | 1,455.8 ms | 839.1 ms | 1.73× | 1 |
| d=146，3.650 s | 2,401.2 ms | 1,328.0 ms | 1.81× | 1 |
| 同一长音素串，CPU 整句 / smart 两段 | 3,847.2 ms | 1,958.4 ms | 1.96× | 2 |

前四句输出与原图等长，波形 SNR 分别为 **42.00 / 42.90 / 42.17 / 41.77 dB**。最后一行比较同一输入的合成耗时：CPU 原句 5.650 秒，分段后因上下文、停顿改变为 6.350 秒，不做逐点 SNR。所有行均为同设备、同一发布二进制的 CPU→smart→smart→CPU，每条件 6 个热样本；不含初始化、文本转音素或 ADB。[原始时序、p95、实时率](experiments/smart-cpu-abba/summary.json) · [一键复测](segmentation/benchmark.py)。

[Android 构建与部署](hybrid/README.md) · [分段算法与复测](segmentation/README.md) · [路线图](docs/roadmap.md) · [需求 spec](docs/requirements.md) · [技术路线 spec](docs/technical-route.md) · [ModelScope 来源与算子清单](baseline/README.md) · [WSL 编译记录](vocoder/README.md)

[按 Git 标签查看阶段提交、取舍和真机证据](docs/version-history.md)

[公开仓库的复现范围与第三方依赖](PUBLIC_RELEASE.md)
