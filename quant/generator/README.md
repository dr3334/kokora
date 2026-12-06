# MT6897：生成器全 INT8 可以跑，但不能替换现有默认

把容量 65 的 Kokoro 生成器（原 ONNX 中 973 个节点）做成了真正的全整数 DLA。端侧整句 p50 从 **482.4 降至 299.0 ms**，但 4 个留出句子的原始波形 SNR 均为负值，且都发生 PCM 削波。**保留原高精度生成器为默认**。噪声支路 12 个音色 FC 的频谱输出候选在一轮测试中 p50 快 4.4%，但未见男声损失约 6.2 dB。进一步只量化其中 6 层、对齐现行 PCM 输出 ABI 后，未取得中位延迟收益，新的未见女声只有 29.99 dB。两种方案均仅保留为研究归档。

这是生成器分区实验：严格版分区内没有浮点计算；原始量化对照保留 CPU 声学前端和 iSTFT。最后一轮 PCM 对照则在两组内同样融合 iSTFT，匹配现行发布接口。全部速度和下表波形均来自完整的手机端推理，包括分区边界，而不是桌面 ORT 或孤立 DLA。

## 验收和数据

**需求 spec：** 使用真实语音输入和多个音色校准；严格检查激活、权重、偏置、端口、编译计划；把实际 NPU 输出送回原尾部。质量比较保持样本逐点对齐、原始幅度及相同手机 CPU 参考。仅当速度和质量均合宜时才改变部署默认。

**技术路线 spec：** corpus.py 从原动态 ONNX 抽取三路真实输入，按已验证的 65 桶增加掩码。8 句校准（train）、3 句消融选择（dev）、4 句最终留出（test）按句子划分，不复用文本。校准含 af_heart、af_bella、am_michael；am_adam 只用于最终留出。每个样本保留音素、语速、音色和真实持续帧数，见 corpus/manifest.json。音色来自与原权重相同的固定 ModelScope 修订。校准不是用随机张量。

## 为什么严格 INT8 得到了一个坏模型

1. 在原 TFLite 上用 LiteRT 原生 Calibrator 读取 8 组输入的实际范围。禁止浮点时转换器明确拒绝 DIV；允许回退时产出 auto.tflite。审计发现其中有 46 个浮点 DIV、91 个 INT8→FP32 转换；NCC 拒绝该文件，该混合模型在桌面 LiteRT 上的三个 dev 波形 SNR 为 −8.4 至 −5.8 dB。不能把它报告成全整数。
2. **先做不改变模型含义的变换：**将 44 处除以标准差改成乘以倒数平方根，另 2 处除以常量改乘其倒数。变换后的 FP32 三个 dev 语音 SNR 为 52.12、51.84、49.64 dB（相对于原 ONNX，基本同变换前）。重新校准后，禁止浮点的转换器生成了 reciprocal-strict.tflite。
3. 文件审计见 reciprocal-strict.audit.json：**2,542 个算子输出全部 INT8**；48 个 FC、51 个 Conv、2 个转置卷积均为输入/权重/输出 INT8、偏置 INT32，权重数据 19,619,840 B。形状和索引保留 INT32；INT8→INT8 的 QUANTIZE 用于重定标。DLA 为 21,845,367 B（原 40,828,791 B，缩小 46.5%）。NCC 最终列出 3 个 eDPA 步骤和 1 个 MDLA 步骤、估算 DRAM 33M。
4. 真机严格版用专门的 NeuronRun4Int8：在模型边界做带 scale/zero-point 的 QuantizeLinear/DequantizeLinear；四个物理输入和一个物理输出均为 INT8。应用只 run 一次，逻辑传输 419,035 B（高精度 1,676,140 B）。带来的加速是真实的，失真也是真实的。
5. 在独立 dev0 输入的同名内部节点比较浮点与严格 INT8。前两路卷积 SNR 为 27.7/34.4 dB，两路方差统计之一降至 15.8 dB，随后的倒数平方根只剩 4.4/0.3 dB；早期残差支路下一次卷积只有 13.8/7.8 dB。见 propagation.json。小方差的粗粒度量化经过倒数会放大误差；这说明应保留归一化精度，但不是把所有误差都归咎于这一处。

## 比较哪些层值得量化

**需求 spec：** 同一份真权重、同一桶、同一音色输入，比较把全部 affine 量化、只量化某个残差块、只量化音色 FC 的差异；对候选直接检查整数核，不把仅压缩静态权重当作 A8W8。

**技术路线 spec：** mixed.py 读取校准范围，在选中层的输入做 Q、随后执行真实 A8/W8 核、以 I32 累加尺度存偏置、输出 I8 后再 DQ。卷积权重按输出通道定标；最终选中的 noise FC 权重按张量定标，兼容此 NP7。其余层沿用浮点 TFLite，以 --relax-fp32 编译；DLA 内部这些层的每条指令精度未独立观测。每种模型的 audit.json 以端点类型和算子签名统计，quantized_weights.json 给出具体层。

三条 dev 语音：把 101 个 affine 都量化但保留非线性浮点，SNR 仍只有 5.3–8.3 dB；只量化三组前级残差卷积为 22.0–24.0 dB，三组后级为 16.0–17.6 dB。单组中，resblocks.2 的 6 个较大卷积为 31.5–33.7 dB，选入板测以量化体积收益；noise_res 分支 12 个音色 FC 为 43.1–45.3 dB，作为保真候选。其他分组的中间结果放在各目录 dev.lite.json，无需重新校准。

### 手机完整推理：快了多少，质量代价是什么

固定首个留出句 Hello world.、d=65、39,000 样本；taskset f0、4 个 ORT CPU 线程、每批预热 2 次、测 4 次。每个条件计入 8 个样本，按正序和反序安排以减轻时间漂移。p50/p95 是热推理，不含下载和会话初始化。两次实验各有自己的高精度对照，勿跨轮直接计算收益。

| 端侧模型 | 同轮 p50 / p95 (ms) | DLA 字节 | 四条手机波形 SNR 范围 |
|---|---:|---:|---:|
| 严格 INT8 组的高精度对照 | 482.4 / 490.3 | 40,828,791 | 高精度参考范围见下 |
| 全整数生成器 | **299.0 / 308.9** | **21,845,367** | **−9.70 至 −6.10 dB** |
| 混合组的高精度对照 | 488.5 / 505.4 | 40,828,791 | 40.92 至 43.37 dB |
| 仅 noise_res 的 12 个音色 FC（fc_noise） | 467.1 / 503.8 | 40,277,215 | 34.70 至 42.17 dB |
| 仅 resblocks.2 的 6 个卷积（r2） | 481.4 / 487.5 | 36,533,083 | 30.16 至 35.00 dB |

严格版 NPU p50 为 166.1 ms，相同批次原版 350.5 ms。三个浮点边界混合条件均为 1 次调用、1,676,140 B。fc_noise 的 DLA 只缩小 1.35%，尾延迟接近原版；r2 把 DLA 缩小约 10.5%，但中位延迟只改善约 1.4%。正式默认不作变更。

| 留出语音 | 语音样本数 | 高精度 | fc_noise | r2 | 严格 INT8 |
|---|---:|---:|---:|---:|---:|
| Hello world. / af_heart | 39,000 | 43.37 | 42.17 | 30.69 | −6.10 |
| Blue sky. / am_adam（未见音色） | 30,600 | 40.92 | 34.70 | 32.10 | −9.70 |
| It's ready. / af_bella | 33,000 | 43.04 | 41.23 | 35.00 | −6.81 |
| Hi. / am_michael | 18,600 | 41.14 | 40.77 | 30.16 | −9.23 |

单位为 dB，对照是**未改动原 ONNX 在同一手机上的整句波形**。时长、对齐、有限值均正确；严格版峰值达到 1.43–3.81，PCM16 转换各句分别裁掉 28/636/18/16 个样本，SNR 在裁剪前统计。试听见 audio/test0-{cpu,base,strict,r2,fc_noise}.wav 及对应 test1/2/3；相同 24 kHz、无逐文件归一化。没有听测 MOS 或多机型速度结论。

## 6 层收尾：发布版 PCM 接口下仍不值得切换

**需求 spec：** 将 noise_res.0 与 noise_res.1 的音色 FC 各自作为一个 6 层组。预先冻结发布门槛：6 条音频都有限、样本数正确、SNR ≥35 dB；对相同 PCM 65 档，完整端到端 p50 至少改善 3%，且 p95 不倒退。

**技术路线 spec：** 沿用原 8 条 train 的固定标定结果；仅按 3 条 dev 上的最低 SNR 选组。前级 noise_res.0 三句 50.94 / 47.20 / 47.02 dB，后级 noise_res.1 为 45.67 / 45.35 / 46.12 dB，冻结前级作为唯一真机候选（split6/selection.md 和 selection.json）。不使用旧 test 结果重选层。除原四句外，补入完全没有用于校准或选择的 af_nicole 和 am_fenrir，各配一条新语句。把相同 iSTFT 尾部融合进候选，使用与 waveopt/release65/wave.dla 完全相同的 PCM 图、4 个 FP32 输入口和 FP32[1,1,7800,5] 输出口。审计为 6 个 A8/W8 FC，其余 42 FC、52 Conv 和 2 ConvTranspose 保留浮点 TFLite，见 fc_noise0_pcm/audit.json。

**实验结果：** Android 同机 4 线程、taskset f0；对 Hello world. 执行 ABBA–BAAB，每批预热 2 次、测 4 次，每条件 16 个热样本。以下均为真实 ORT 整句，均只有一次 NPU 调用、156,000 B DLA 输出。高精度 p50/p95 为 **472.53/510.86 ms**，候选为 **479.26/505.52 ms**。归档从 41,000,087 B 减到 40,629,451 B，仅小 0.90%，p50 反而慢 1.42%。

| 真实验收句 / 音色 | 样本数 | 发布 PCM SNR (dB) | 6 层 PCM SNR (dB) |
|---|---:|---:|---:|
| Hello world. / af_heart | 39,000 | 42.90 | 42.81 |
| Blue sky. / am_adam | 30,600 | 40.72 | **34.86** |
| It's ready. / af_bella | 33,000 | 42.75 | 42.93 |
| Hi. / am_michael | 18,600 | 40.98 | 40.50 |
| **新** Take care. / af_nicole | 33,600 | 45.38 | **29.99** |
| **新** Is that so? / am_fenrir | 24,600 | 40.80 | 39.15 |

判定：6 句时长和有限值正确，也通过 p95 门槛；但 2 句低于 35 dB，且 p50 未得益。**不发布，不再按留出样本调层。** 可试听差异最大的同机输出：[当前 PCM](split6/base/new0.wav)、[6 层候选](split6/candidate/new0.wav)、[原 CPU](split6/cpu/new0.wav)。原始计时、门槛判定和每句浮点输出见 split6/result.json、split6/*.jsonl 及其子目录。

复现这轮对照（同上文环境）：

~~~powershell
$py="encoder/.venv/Scripts/python.exe"; $q="quant/generator"
& $py "$q/fetch_voices.py"
& $py "$q/mixed.py" fc_noise0 fc_noise1
& $py "$q/evaluate.py" fc_noise0 fc_noise1
& $py -X utf8 "$q/split6/fresh.py"
& $py waveopt/build.py 65 "$q/fc_noise0/model.tflite" "$q/fc_noise0_pcm/wave.tflite"
$b="/mnt/d/kokora/quant/generator/fc_noise0_pcm"
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$b/wave.tflite" "$b/wave.dla" --relax-fp32
& $py "$q/split6/board_compare.py"
~~~

最后一步仅在有独占计时窗口时执行；使用新的临时目录并保持发布档不变。

## 使用已有候选与复现

fc_noise/model.dla 和 r2/model.dla 与当前 65 桶的四个 FP32 端口、形状、掩码布局一致；只在独立评估目录替换该档。全整数 reciprocal-strict.dla 不与原 FP32 桥兼容，需使用 strict_bridge.py 和专门的 runner。这里没有修改现有部署。

原始证据：phone/result.json（混合整句）、phone/strict_whole/result.json（严格版整句）、各候选 test.device.json（孤立 NPU 切口接回原 iSTFT）、phone/ 各批次 JSONL、compile.log 或相邻编译日志。NCC 计划证明分区落在 NPU，整数精度另外由实际 FlatBuffer 的全部运算端点及真机 INT8 ABI 验证。

重建使用原有 encoder/.venv（锁定依赖在 ../../encoder/requirements.txt）、../../vocoder/bucket-fold/late.tflite 和固定版本源模型。所有命令在项目根目录 PowerShell 执行：

~~~powershell
$py="encoder/.venv/Scripts/python.exe"; $q="quant/generator"
& $py "$q/fetch_voices.py"
& $py -X utf8 "$q/corpus.py"
& $py "$q/calibrate.py"                         # 原图 strict 的失败及允许回退的结果
& $py "$q/reciprocal.py"
& $py "$q/calibrate.py" --reciprocal            # 严格全整数模型
& $py "$q/mixed.py" reciprocal-strict r2 fc_noise
& $py "$q/probe.py"
& $py "$q/evaluate.py" --split test base reciprocal-strict r2 fc_noise
$base="/mnt/d/kokora/quant/generator"
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$base/reciprocal-strict.tflite" "$base/reciprocal-strict.dla" --relax-fp32
foreach ($id in "fc_noise","r2") { wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$base/$id/model.tflite" "$base/$id/model.dla" --relax-fp32 }
~~~

在有独占计时窗口的 MT6897 上复测，board.py --prepare 创建独立的 Android mktemp 目录，并在 phone/remote.txt 记录路径。需约 1.3 GB 可用手机临时空间；输入、输出和设备日志在本目录留存。已有线上模型与 runtime 均不替换。

~~~powershell
& $py "$q/board.py" --prepare --segment reciprocal-strict r2 fc_noise --whole base r2 fc_noise --runs 4
& $py "$q/strict_bridge.py"
& "$q/build_int8_runner.ps1"
& $py "$q/strict_board.py"
& $py "$q/evaluate.py" --split test --device reciprocal-strict r2 fc_noise
& $py "$q/audio_samples.py"
~~~

口径来源：LiteRT 2.4.1 的 CalibrationWrapper 通过逐样本 FeedTensor 获取真实张量范围，严格转换将 allow_float 设为 False；类型参数依 [TensorFlow 校准器上游实现](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/python/optimize/calibrator.py)。校准器原生对象借用输入 FlatBuffer，脚本在整个校准过程中持有原始 bytes。

