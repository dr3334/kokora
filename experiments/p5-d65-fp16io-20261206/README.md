# P5｜同一个 65 帧 PCM 生成器：只换物理端口精度

## 需求 spec

在 Titan 1 / MT6897 上分开回答两件事：物理端口改成 FP16 后，当前生成器是否提速且保真；计算改成 INT8 后，已有速度收益是否值得音质代价。相同的 D=65、输入、音色、语速、上下游、一次 NPU 调用和公开 FP32 PCM。热计时用相同二进制、ORT、CPU 绑核和线程，预热后交错。默认采用线：逐句保持样点数与有限值、对原始手机 FP32 波形 SNR ≥35 dB、原参考没有削波时不新增削波；完整推理 p50 改善 ≥5%，p95 不回退。候选仅在隔离目录运行。

## 技术路线 spec

- [prepare.py](prepare.py) 基于原发布 `waveopt/release65/wave.tflite` 的 2,143 个算子，加入四个输入 FP16→FP32 Cast 和一个 PCM 输出 FP32→FP16 Cast。已有权重、生成器、掩码、有效长度和 iSTFT 无改动。使用同一个 NeuroPilot 7.0.8 ncc-tflite、`--arch=mdla5.0 --relax-fp32` 编译。两份图的核心都不是“强制全 FP32”或“逐指令已证实全 FP16”的对照。
- 同脚本基于原 smart 或强制 D65 的 bucket 图，在 D65 分支把四进一出的 Neuron 结点改用已有的 `NeuronRun4Fp16`，在 CPU 侧 Pad 之后加输入 Cast，在 PCM 裁切之后转回 FP32。其他分支和公开接口不变。强制 D65 的 bucket 图用于六条质量留出，避免 d=31 被智能调度分给 D32；smart 单独用它自己的 d65 实际工作负载。两条 “Hello world.” 的 token 序列不同，不能互用音质参考。
- 五个物理端口：声学特征 `[1,512,130]`、STFT 幅相 `[1,22,7801]`、音色 `[1,128]`、掩码/校正 `[1,9103]`、PCM `[1,1,7800,5]`。宽度各从 4 B 变 2 B。输入从 989,652 B 降至 494,826 B，输出从 156,000 B 降至 78,000 B；总量从 1,145,652 B 降至 572,826 B；这些是逻辑缓冲字节，不是物理总线计数。
- [候选 NCC 计划](compile.log) 与原发布计划的图层均是单个 MDLA 5.0 step；末尾 `TargetExecutionOrder` 显示由 4 个 eDPA + 1 个 MDLA 变为 3 个 eDPA + 1 个 MDLA；估计 DRAM 仍为 64M。编译计划尚不能代替真机 ABI 和计时检查。

## 复现与证据

在项目根目录 PowerShell 中重建与核对（只写本实验目录）：

~~~powershell
$exp = "experiments/p5-d65-fp16io-20261206"
$py = ".\encoder\.venv\Scripts\python.exe"
& $py -X utf8 "$exp/prepare.py" tflite
& $py -X utf8 "$exp/prepare.py" bucket
& $py -X utf8 "$exp/prepare.py" smart
wsl -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/kokora && bash device/compile_dla.sh experiments/p5-d65-fp16io-20261206/wave-fp16io.tflite experiments/p5-d65-fp16io-20261206/generator_65.dla --relax-fp32 > experiments/p5-d65-fp16io-20261206/compile.log 2>&1'
& $py -X utf8 "$exp/host_check.py"
~~~

已通过两份 ONNX checker 和 ncc-tflite 编译。[主机数值检查](host-check.json) 使用 LiteRT / XNNPACK 的同一组保存的四份生成器输入；以 FP32 端口分支为参考，FP16 端口的 SNR 为 51.76–68.70 dB，样点数一致，全有限且无削波。这验证了端口转换的主机数值影响；发布判据用手机未裁剪波形。

有独占设备计时窗口时用隔离脚本。它只使用新建的 Android 临时目录；活动的部署保持原样。默认每组 32 个热样本（ABBA–BAAB 每批 2 次预热、8 次有效，CPU 4 线程、`taskset f0`）；逐次 JSONL、实际 f32 波形、统计和临时路径均保存到新结果目录。六句原始 CPU 参考来自既有同一台手机的 `quant/generator/split6/cpu`。

~~~powershell
& $py -X utf8 "$exp/compare.py" --serial 0123456789ABCDEF --dest "$exp/device-bucket" --graph bucket
~~~

如另跑发布 smart 的代表 d65，用 `--graph smart` 和另一个结果目录。smart 路线只测代表句；六句质量结论来自强制 D65 的 bucket 路线。

## 判断 INT8 时用它自己的高精度对照

| 同轮实验 | 端到端热 p50 / p95 (ms) | p50 声学帧/s；RTF | 手机原 FP32 波形口径 |
|---|---|---|---|
| 旧频谱 ABI：严格 W8A8 D65 | 482.41/490.35 → 298.98/308.88 | 134.74→217.41；0.297→0.184 | 四句 −9.70 至 −6.10 dB，全部削波 |
| 旧频谱 ABI：12 个音色 FC W8A8 D65 | 488.50/505.40 → 467.10/503.81 | 133.06→139.16；0.301→0.287 | 最差 34.70 dB，未见音色不过线 |
| 发布 PCM ABI：6 个音色 FC W8A8 D65 | 472.53/510.86 → 479.26/505.52 | 137.56→135.63；0.291→0.295 | 六句有两句未过线（34.86 和 29.99 dB） |

三轮都为 39,000 样点 / 1.625 s 的计时语音，比较的是各轮自己的高精度分支；整图 CPU q8 与这些 NPU 结果也不混算。RTF = 热耗时 / 1.625 s，声学帧/s = 65 / 热耗时（秒）。详见 [INT8 真机与限制](../../quant/generator/README.md)。

## 本轮真机结论

强制 D65 PCM：FP32 ABI → FP16 ABI，p50 481.14 → 479.20 ms，各 32 次；六音色 40.53–45.30 dB，0 削波。质量通过但未达到 5% 性能线，保留为实验。相同 D65 TFLite 的 --keep-fp32 对照因目标不支持多项 Float32 操作而无法生成有效执行计划。

[总报告](../../docs/p0-p5-results.md)
