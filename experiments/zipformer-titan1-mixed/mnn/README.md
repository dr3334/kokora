# Titan_1：Zipformer 的 MNN CPU 混合精度

**保留 MNN FP32 基线。** Encoder ARM82 半精度计算把 36 条短句的 RTF 从 0.05162 降到 0.03871、将含长流的峰值 RSS 从 404.4 MiB 降到 278.5 MiB，但两条长流分别产生 4、11 个归一化编辑，未通过转写保真门槛。四个只压缩权重的版本均未加快短句，且至少改变了一条短句。请从[总报告](../README.md)比较其他后端。

## 需求与技术路线

从[本地官方 2023-02-16 small FP32](../../zipformer-titan1-cpu/model-source.md) 转换，仅改变 MNN encoder 的权重存储或运行精度。维持原 WAV、流式窗口 39/步长 32、RNNT greedy 和同一词表。Decoder、joiner 使用同一份 FP32 MNN 模型和高精度设置。验收比较 36 条独立 WAV 与 [MNN FP32](../../zipformer-titan1-alt/mnn/README.md)、再用两条约 93/102 秒录音检查状态持续回接。

| 包 | Encoder 权重存储（185 个 Conv2D，含转换为 Conv2D 的 MatMul） | CPU 配置 | Encoder / 整包 MiB |
| --- | --- | --- | ---: |
| MNN FP32 | 185 FP32 | High，Normal | 84.68 / 115.18 |
| [全 encoder W8](w8-encoder/package/) | 185 W8；请求每 64 输入通道一块，43 个层回到逐输出通道 | High，Normal | 31.58 / 62.09 |
| [半精度权重](half-weights/package/) | 185 FP16（`--fp16`） | High，Normal | 42.82 / 73.32 |
| [FFN W8](w8-ffn/package/) | 30 W8、155 FP32。只选 FFN1/2/3 各自的 10 个输入投影，权重形状均为 256×768 | High，Normal | 68.51 / 99.02 |
| [中央 FFN W8](w8-mid-ffn/package/) | 6 W8、179 FP32。只保留上述三个 FFN 家族中间序号 4、5 的输入投影 | High，Normal | 81.44 / 111.95 |
| [Encoder FP16 计算](encoder-fp16/package/) | 同一份半精度权重模型 | Encoder Low；decoder/joiner High，Normal | 42.82 / 73.33 |

**精度口径。** [FlatBuffer 逐层清单](weight-inventory.json) 直接读取实际部署模型，检查了 bit 数和两份逐层掩码，五份独立 encoder 图的 Conv2D 都没有静态激活量化标志。常数权重 W8 是 IDST 文件编码；原模型激活没有做校准量化。默认 `Memory_Normal` 的 W8 仍走浮点卷积分支：[MNN 3.6.2 的 ConvolutionFloatFactory](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/cpu/compute/ConvolutionFloatFactory.cpp) 仅在构建包含 `MNN_LOW_MEMORY` 且选择 `Memory_Low` 的相应分支才为这个权重形式走动态 A8。这里没有启用该设置，也没有把 W8 结果称为 INT8 算术。半精度权重包同理：权重在文件里为 FP16，并未为 encoder 打开运行时半精度。

**ARM82 执行与跨块 ABI。** 仅最后一个包创建单独的 encoder runtime，指定 `Precision_Low`。SDK [静态证据](sources/android-arm64-symbols.txt) 有 Arm82 路径和 NEON `.8h` 浮点指令。Titan_1 通过 `HWCAP_ASIMDHP` 检查，且 [首块审计](../run-01/mnn-encoder-fp16-fp16-probe.log) 的 1,285 个执行回调中，1,150 个有至少一个物理 FP16 输出，含 60 个 FFN 卷积。该数来自 [Arm82Backend](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/arm82/Arm82Backend.cpp) 为半精度分配设置的 `buffer.device=1`，不是算量比例；没有标志的算子不能从这份探针确认精度。对外 ABI 仍然是 30 个逻辑 FP32 浮点状态和 5 个 INT32 长度状态。实际 runner 每块按原端口名取值，检查每个输出的 `VARP` 形状和逻辑 dtype，再把 `new_cached_*` 的值原样写回下一块对应的 `cached_*` 输入。两条长流都通过这组检查；逻辑边界类型不代表 encoder 内部以 FP32 存储或计算。

## 验证

**主机：** 同一个 32 块真实 Fbank 夹具中，各版本独立回接自身 35 个状态，对照原 ORT FP32 张量；形状和有限值检查通过，5 个整数长度计数每一步都和参照相等。37 条端到端 WAV = 同一 36 条带标签音频 + 官方中英混读；比较对象为 Titan_1 ORT FP32 字符串。x86 主机不验证 ARM82 运行时。

| 存储候选 | Encoder 输出最大相对 L2 | 与 ORT FP32 文本完全相同 |
| --- | ---: | ---: |
| [全 encoder W8](w8-encoder/logs/) | 0.135773 | 32/37 |
| [半精度权重](half-weights/logs/) | 0.019403 | 36/37 |
| [FFN W8](w8-ffn/logs/) | 0.010456 | 35/37 |
| [中央 FFN W8](w8-mid-ffn/logs/) | 0.008162 | 36/37 |

**Titan_1：** 36 条同批短句指标取自 [run-01 原始记录](../run-01/summary.json)；长流列为与 MNN FP32 的归一化编辑数，RSS/PSS 包含两条长流。清晰/困难为 LibriSpeech WER（分母 208/309 词），普通话为 AISHELL-1 CER（分母 168 字）。

| 版本 | 短句与 FP32 完全一致 | 长流 1/2 编辑数 | WER 清晰 / 困难 | CER | RTF | RSS / PSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNN FP32 | 36/36 | 0 / 0 | 14.42% / 25.24% | 3.57% | 0.05162 | 404.4 / 373.2 |
| 全 encoder W8 | 31/36 | 4 / 6 | 14.42% / 26.21% | 3.57% | 0.05504 | 291.2 / 260.1 |
| 半精度权重 | 35/36 | 4 / 0 | 14.42% / 25.24% | 2.98% | 0.05677 | 315.4 / 284.2 |
| FFN W8 | 34/36 | 2 / 0 | 14.42% / 25.57% | 3.57% | 0.05309 | 370.1 / 338.9 |
| 中央 FFN W8 | 35/36 | 0 / 0 | 14.42% / 25.24% | 3.57% | 0.05309 | 397.0 / 366.2 |
| Encoder FP16 计算 | 36/36 | 4 / 11 | 14.42% / 25.24% | 3.57% | 0.03871 | 278.5 / 247.5 |

## 官方模型和 Arm 优化的关系

- **官方成品是另一版 checkpoint。** [ModelScope 官方模型文件核查](modelscope-official.md)记录了 `2023-02-20` 的三件 `.int8.mnn` 和词表。抽查实际 FlatBuffer 时，decoder 输出投影是 W8，joiner 输出投影却是 FP32；文件名不能用来判断整图权重精度或运行时内核。这套模型适合做独立的官方方案对照，不能替代当前 `2023-02-16 small` 的同模型精度/速度对照。
- **KleidiAI、ARMv8.2 FP16 与动态 INT8 是不同选项。** [MNN 3.6.2 的 CMake 配置](https://github.com/alibaba/MNN/blob/3.6.2/CMakeLists.txt#L247-L256)默认开启 `MNN_ARM82`，KleidiAI 编译和默认运行开关为关闭。[本轮使用的官方 Android 发布构建](https://github.com/alibaba/MNN/blob/3.6.2/.github/workflows/mnn_release.yml#L101-L134)调用的 [打包脚本](https://github.com/alibaba/MNN/blob/3.6.2/package_scripts/android/build.sh#L21)显式启用 `MNN_LOW_MEMORY`，没有打开 KleidiAI；本轮 W8 runner 仍选 `Memory_Normal`。实机已确认的 FP16 路径是 ARMv8.2 半精度后端。
- **同模型动态 W8A8 已复测。** Titan_1 的 [Arm 特性](../run-01/arm-cpu-features.txt)有 `asimddp` 和 `i8mm`，没有报告 `sme`/`sme2`。[3.6.2 卷积分派](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/cpu/compute/ConvolutionFloatFactory.cpp#L32-L145)里的 KleidiAI 动态权重量化专用分支要求权重可用 INT4 表示；不能把 KleidiAI 当作当前 W8 模型的通用开关。[后续真正的 W8A8 实机对照](w8a8/README.md)用同一份权重切换 `Memory_Low`，采到了 ARM I8MM 的 `smmla`。全 encoder 加速明显，但未保住逐条转写；六层混精同样未通过短句门槛。

## 复测

在仓库根 PowerShell 中执行，转换环境为现有 WSL Ubuntu-22.04 的 MNN 3.6.2，工具复用保存的基线生成物（[原构建入口](../../zipformer-titan1-alt/mnn/build.ps1)）；四份 `logs/convert-encoder.log` 保存实际转换输出。半精度计算 runner 用同一 SDK 和 NDK 28.1.13356709 编译，改动只在 runtime 选择和可选首块审计，保留了原端口绑定和解码。

```powershell
$mnn = 'experiments/zipformer-titan1-mixed/mnn'
foreach ($v in 'w8-encoder','half-weights','w8-ffn','w8-mid-ffn') {
    & "$mnn/convert.ps1" $v
    foreach ($stage in 'encoder','asr') {
        wsl -d Ubuntu-22.04 -- /home/local/kokoro-backends/.venv/bin/python "/mnt/d/kokora/$mnn/qualify.py" $v --stage $stage
    }
}
& ./.venv/Scripts/python.exe "$mnn/weight_inventory.py"
& "$mnn/build_encoder_fp16.ps1"
```

将 `package/` 作为部署根，沿用总实验的设备脚本。只审计首块时可对同一个 encoder FP16 包运行：

```sh
LD_LIBRARY_PATH=./lib MNN_ENCODER_FP16_AUDIT=1 taskset 80 ./recognize model single-wav.list 1 1 0
```

审计写 stderr，不混入 JSONL。正式计时不设置该变量；状态 dtype 及形状检查仍启用。
