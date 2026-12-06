# Kokoro 完整推理图：先验证 8 位覆盖，再用消融决定哪些部分保留浮点

**92.36 MB 的上游 q8 是本实验最小的可懂语音候选。它是动态量化混合图，不是纯 INT8。** 本地按 ORT 支持列表作最大范围静态量化后，留出语音的识别错词为 8/8；即使保留生成器的逐点运算为浮点，仍错 6/8。把静态量化收缩到生成器内学习型残差块的线性层后，错词降至 0/8，且三句逐音素时长均与 FP32 相同。以下比较都是从真实音素、音色、语速到最终波形，不是孤立的卷积。

## 每一步的需求与技术路线

| 步骤 | 需求 spec | 技术路线 spec |
|---|---|---|
| 上游参考 | 使用同一修订、支持动态音长、可从实际输入合成波形的 q8 | `fetch.py` 按 ModelScope 文件目录核对版本及字节数，下载 `onnx/model_quantized.onnx`。图输入仍是 int64 的音素 ID、FP32 音色与 speed，输出为 FP32 音频。 |
| 全图静态量化 | 先对整个 ONNX 请求 W8A8，审计真实算子/张量，不把 QDQ 数量当整数覆盖率 | ORT 1.23.2，两套静态算子注册表的并集，S8 激活与 S8 权重；支持时按输出通道量化权重，MinMax 校准。用模型图和 CPU EP 单次实际执行 profile 双重核对，见各模型 `results/<模型>/audit.json` 与 `kernels.json`。 |
| 灵敏度实验 | 当宽覆盖语音退化，用同一份校准数据控制变量寻找恢复途径 | 先在独立开发句屏蔽整个生成器或只量化生成器，再测试有针对性的浮点保留。按开发结果选出宽图、覆盖较多的混精和质量导向混精，仅此后进行留出测试。 |
| 留出检验 | 区分语义、时间和音色/频谱；产生可复听的 WAV | 无提示 SenseVoiceSmall Q8，本机 WSL CPU + VAD，每条 WAV 单独识别，不喂预期文本。统计去大小写/标点后的词编辑距离、原始预测时长、40 带 log-mel MAE 与同长波形 SNR。每条转录、WAV 及指标在 `results/`，汇总在 `summary.json`。 |

### 数据

`data.py` 固化 6 个不同英语校准句、1 个开发句、3 个留出句，所有组句文本、人工音素序列和 speed 值都不重合；音色均为 af_heart，按不含首尾零的音素数选择该音色的 style 行。校准 speed 0.85–1.35，记录了 1,833 个激活范围（`ranges.json`）。留出为 “Hello world.”（1.0）、“Good morning.”（1.1）与 “Please call me back.”（0.95），共 8 个词。此样本足以排除明显退化的配置，不支持跨语言、多音色或长期使用的准确率结论。

## 哪些地方确实使用了整数

- **上游 `official_q8.onnx`**：文件 92,361,116 B（FP32 文件 325,532,232 B）。initializer 有 23,317,181 B INT8、54,666,537 B UINT8、12,932,532 B FLOAT32。原图有 148 个 MatMulInteger、87 个 ConvInteger、6 个 DynamicQuantizeLSTM。桌面 CPU 实际执行图中 87 个 ConvInteger 接收 UINT8 并输出 INT32；109 个 MatMulIntegerToFloat 立即返回浮点；其余包括 39 个 DynamicQuantizeMatMul、6 个 DynamicQuantizeLSTM。51 个 Sin、STFT、6 个 ConvTranspose、注意力中的普通浮点矩阵乘等仍是浮点。8 位乘法使用较宽整型累加是正常实现，和这些**实际浮点岛**不同。不能把它仅称为权重量化，也不能称作端到端静态 INT8。
- **本地 `wide.onnx`**：从原始 2,463 节点选中注册表内 1,823 个节点；没有 LSTM 静态量化核等价覆盖。产物 117,781,014 B；initializer 中 INT8 占 70,386,955 B，FP32 仍占 43,744,780 B。文件有 1,789 个 Q 与 2,285 个 DQ。经 ORT CPU EP 优化实际执行了 43 个 QLinearConv、52 个 QLinearMatMul、78 个 QLinearMul、39 个 QLinearAdd 等；不少激活被 ORT 等价重编码为 UINT8，量化权重仍可为 INT8，卷积 bias 可为 INT32。另有 45 个浮点 Conv、73 个浮点 Gemm、6 个浮点 LSTM、51 个浮点 Sin、浮点 STFT 等；这一次 profile 记录到 1,463 个 Q、2,655 个 DQ。部分一维归一化参数不支持默认 per-channel 轴，量化器已记录日志。这里的“宽”仅指此 ORT 路径的算子注册表范围，不是数学上最大的整数实现。
- **本地 `gen_linear.onnx`**：完整合成图仍接受同一输入，保留只针对 `generator/{resblocks.*,noise_res.*}` 下学习型线性算子的静态量化；桌面 CPU profile 有 24 个 QLinearConv。文件 276,596,988 B，INT8 initializer 16,542,865 B、FP32 initializer 258,658,628 B。是高浮点占比的混精回退，不是“全模型 INT8”。

## 失真来自哪里

开发句为 “What is your name?”，速度 1.02。下表对同一原始 FP32 语音。mel MAE 用 24 kHz、25 ms Hann 窗、10 ms hop、40 个 40 Hz–10 kHz 三角 mel 滤波器；先按总时长线性对齐，再以 FP32 峰值以下 65 dB 截底。不单独归一化音量，故可同时捕获频谱和整体响度偏差。

| 开发句配置 | mel MAE (dB) | RMS / FP32 |
|---|---:|---:|
| 上游动态 q8 | 1.02 | 0.975 |
| 全图宽静态 `wide` | 11.58 | 1.785 |
| 只量化生成器，按宽策略 `wide_gen` | 10.76 | 2.161 |
| 全图宽策略但生成器完全浮点 `wide_nogen` | 3.42 | 1.031 |
| 仅豁免生成器激励源和 iSTFT 块 `wide_noosc` | 11.80 | 3.004 |
| 全图只量化 Conv、ConvTranspose、MatMul、Gemm `heavy` | 4.80 | 1.051 |
| 生成器内仅保留学习型线性层量化，其余子系统宽量化 `wide_safe` | 3.65 | 1.017 |
| 仅量化生成器学习型残差线性层 `gen_linear` | 1.08 | 0.983 |

宽量化只应用于生成器也足以重现大部分频谱偏差；只把激励源与 iSTFT 改回浮点未能修复。学习型残差块内的线性层单独 8 位化影响较小。生成器以外的宽量化也有明显独立损失，因此没有把问题归咎于某一个 Sin。

## 三句留出结果

| 模型 | 文件 MB（十进制） | 时长改变的句数 | mel MAE 范围 (dB) | 识别词编辑数 / 参考词数 |
|---|---:|---:|---:|---:|
| FP32 | 325.53 | — | 0 | 0/8 |
| 上游动态 q8 | 92.36 | 0/3 | 1.00–1.01 | 0/8 |
| 本地宽静态 | 117.78 | 2/3 | 9.83–11.63 | 8/8 |
| 本地宽混精 `wide_safe` | 133.11 | 2/3 | 3.55–3.72 | 6/8 |
| 本地保质量混精 `gen_linear` | 276.60 | 0/3 | 0.95–1.07 | 0/8 |

宽静态两句各偏一个 600 样点（25 ms）的声学帧，另一句长度未变但被识别成 “Okay.”。上游 q8 和 `gen_linear` 的三个完整 token 时长序列均与 FP32 逐项相同。上游 q8 的同长原始波形 SNR 只有 −2.91 至 −2.46 dB，静态局部混精为 14.17–16.61 dB，两者均达不到项目 35 dB 波形门槛。正确识别不等于声线、相位或主观音质无损。样本文件为 `results/{fp32,official_q8,wide,wide_safe,gen_linear}/test_*.wav`。

## Android 实测：最小模型反而更慢

Titan_1 / MT6897，Android arm64 ORT 1.24.3，CPU EP，4 线程，`taskset f0`。同一台机器、同一个 CLI，独立模型目录，按 FP32→上游 q8→局部混精→局部混精→上游 q8→FP32 运行；每组 2 次预热 + 5 次计时，每个模型 10 个整句 Run，不计加载或 ADB。电池温度 26–27°C。下表是 **“Hello world.” 单句**；三组均为 39,000 个样点、NPU 调用数 0，手机生成的三个 WAV 在同一 ASR 上均正确。

| 模型 | p50 / p95 (ms) | 相对 FP32 p50 | 对手机 FP32 波形 SNR |
|---|---:|---:|---:|
| FP32 | 960.94 / 1,043.08 | 1.00× | 基准 |
| 上游动态 q8 | 1,474.28 / 1,549.93 | 0.65× | −2.39 dB |
| 本地 `gen_linear` | 526.85 / 550.78 | **1.82×** | 14.95 dB |

上游 q8 节省分发空间，但在这台手机的 CPU 路径上更慢。局部混精加速明显，可作为允许波形差异时的 CPU 后备实验；不满足当前默认质量门槛。原始计时、设备返回的音频、指标和转录在 `android/`。

## 复现

在仓库根目录 PowerShell 中使用 `baseline/.venv` 的 Python（numpy 2.2.6、onnx 1.19.1、onnxruntime 1.23.2）。需要已下载的 FP32、af_heart、tokenizer；ASR 使用独立已安装的 WSL 环境，见 `asr.sh`。

```powershell
$p='baseline/.venv/Scripts/python.exe'
& $p quant/whole/fetch.py
& $p quant/whole/static.py calibrate
foreach ($m in 'wide','wide_gen','wide_nogen','wide_noosc','heavy','wide_safe','gen_linear') {
  & $p quant/whole/static.py $m
}
& $p quant/whole/run.py fp32
& $p quant/whole/run.py official_q8
foreach ($m in 'wide_gen','wide_nogen','wide_noosc','heavy') { & $p quant/whole/run.py $m dev_name }
foreach ($m in 'wide','wide_safe','gen_linear') { & $p quant/whole/run.py $m }
wsl -d Ubuntu-22.04 -- bash quant/whole/asr.sh fp32 official_q8 wide wide_safe gen_linear
& $p quant/whole/summarize.py
& $p quant/whole/audit.py fp32 official_q8 wide wide_safe gen_linear
```

连接项目已部署的 MT6897 后，`android.py prepare` 读取已安装运行时位置、创建独立临时目录，拷贝三个 CPU 模型和实际 fixture；`android.py bench` 运行上述对照；`android_audio.py` 转录设备返回的音频。不会覆盖 app 的运行模型。

上游出处、精确修订和直链在 `official_source.json`。ORT 桌面 profile 只用于证明该运行时真正执行了什么，不等同于 MT6897 NPU 整数算子覆盖。上述 ONNX 未替代默认混合部署。
