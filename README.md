# Kokoro 中文语音合成：Titan 1 NP7

**从这里开始 → [五天实操课：把「好。」从 ONNX 送到 MDLA](tutorial/README.md)**。从一句话的 64 帧算起，亲自看手机的 MDLA / MVPU 驱动、拆 ONNX、读编译计划，再拿真机 CPU 波形验收。还没拿到 SDK？先运行 `uv run --python 3.11 python -X utf8 tutorial/lesson.py`，用 486 次公开请求复算优化效果。

| 想做什么 | 入口 |
|---|---|
| **从头复现最终 Turbo+** | [turbo.ps1](turbo.ps1)：14 个通用档 + 10 个等长档、共享权重、100 个普通话音色、5 组真机对照 |
| 先试四档基线 | [quickstart.ps1](quickstart.ps1)：原来的独立快速入口，不是 Turbo+ 的前置步骤 |
| 查看分区、精度与性能记录 | [Turbo+ 代码索引](experiments/kokoro-v1.1-zh/fast/README.md) · [原始对照结果](experiments/kokoro-v1.1-zh/fast/turbo/final/checks.json) |

## 一键复现 Turbo+

按下方安装表配置，连上 Titan 1。在仓库根目录执行，替换为自己的 SDK 路径。建议工作盘留 16 GB、WSL 所在盘留 6 GB、手机留 1.5 GB。

```powershell
$sdk = 'D:\np7\neuropilot-sdk-basic-7.0.8-build20240807'
.\turbo.ps1 -NeuronSdk $sdk -Voice zf_094 -Text '请坐，我给你倒杯水。'
# 以后只换句子，复用已验证的手机部署：
.\turbo.ps1 -Mode Speak -Text '这是我自己编译的模型。'
```

已有本仓库导出的 v1.1-zh FP32 ONNX 时，给第一条构建命令加 `-Onnx 'D:\models\model.onnx'`。完整构建默认在 `.repro/lab` 生成 `verified.json`、WAV 和 `experiments/kokoro-v1.1-zh/fast/turbo/build/release2`。如需分天运行、续编、用多个设备或更换工作区，见[教程](tutorial/README.md)。厂商 SDK 和模型二进制不随 Git 分发。

## 新机工具安装与四档快速开始

### 1. 准备电脑和手机

这条路线在 **Windows 11 + PowerShell 7 + WSL Ubuntu 22.04**、**Titan 1（MT6897、arm64-v8a）** 上验证。电脑和手机都留出可用存储；以下四档路线建议电脑预留至少 **5 GB**，手机建议预留 **1 GB**。模型会自动下载，厂商 SDK 不随仓库分发。

| 需要什么 | 怎么准备 |
|---|---|
| **Git、PowerShell 7 和 uv** | 在 Windows 终端执行下面三行。[PowerShell 7 安装说明](https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows) · [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)。uv 会管理脚本用的 Python 3.11。 |
| **WSL Ubuntu 22.04** | 没装时在管理员 PowerShell 执行 `wsl --install -d Ubuntu-22.04`。按提示重启并打开一次 Ubuntu，完成初始化。[微软安装说明](https://learn.microsoft.com/windows/wsl/install) |
| **ADB 和 Android NDK** | 在 [Android Studio 的 SDK Manager](https://developer.android.com/studio/projects/install-ndk) 安装 **Android SDK Platform-Tools**，再勾选 **Show Package Details → NDK (Side by side) → 28.1.13356709**。ADB 未加入 PATH 时，在当前 PowerShell 运行 `$env:Path += ";$env:LOCALAPPDATA\Android\Sdk\platform-tools"`（默认安装路径）。 |
| **MediaTek NeuroPilot 7 SDK** | 从 [MediaTek NeuroPilot 入口](https://neuropilot.mediatek.com/) 或设备供应方取得授权 SDK。本项目实测为 **7.0.8、目标 MDLA 5.0**。解压后，选包含 `neuron_sdk` 文件夹的那一层；应能看到 `neuron_sdk/host/bin/ncc-tflite` 和 `neuron_sdk/mt6897/include`。 |

```powershell
winget install --id Git.Git -e
winget install --id Microsoft.PowerShell -e
winget install --id astral-sh.uv -e
```

**接手机：** 打开开发者选项和 USB 调试，连线后在手机上点「允许」。新开一个 **PowerShell 7** 窗口，执行：

```powershell
adb devices
adb shell "getprop ro.product.model; getprop ro.board.platform; getprop ro.product.cpu.abi; ls -l /vendor/lib64/libneuron_runtime.7.so"
```

`adb devices` 里这台设备应显示 `device`，不是 `unauthorized`。第二条应看到 `Titan 1`、`mt6897`、`arm64-v8a` 和 `libneuron_runtime.7.so`。**同芯片但不同固件不一定能用这条原生 NP7 路线**；缺少厂商 Runtime 时，重下载模型也解决不了。

### 2. 复制一条命令，生成第一份 WAV

```powershell
git clone https://github.com/dr3334/kokora.git
cd kokora
.\quickstart.ps1 -NeuronSdk 'D:\np7\neuropilot-sdk-basic-7.0.8-build20240807'
```

**只需把最后一行的路径换成你的 SDK 解压目录。** 脚本会从 ModelScope 下载官方 **v1.1-zh 权重和两份中文音色**，也会下载供转换用的 v1.0 ONNX 图；合成实际用的是 v1.1 中文权重。随后它会编译 **32 / 65 / 128 / 200** 四档、生成 Android 原生程序，推到手机的临时目录合成。不会替换其他部署，也不会调整音量。Android ORT 1.24.3 的 AAR 会自动从 Maven Central 下载。

看到「**完成。试听文件**」后，在电脑上打开提示的 `speech.wav`。输出在 `experiments/kokoro-v1.1-zh/.quickstart/speech-.../`；相邻的 `result.json` 会列出实际调用的 DLA 档位和 `npu_runs`。默认试听句实测得到 **3.750 秒 WAV**，命中 `generator_200.dla` 一次。这是 **ADB 真机合成、电脑上试听 WAV** 的入口，不是安装 APK。首次要下载和编译，请等它执行完，不要中途拔线。

### 3. 换成自己的中文，不用重新编译

```powershell
.\quickstart.ps1 -Mode Speak -Text '你好，今天是个好天气。'
.\quickstart.ps1 -Mode Speak -Text '列车即将进站，请站在安全线以内。' -Voice zm_010
```

默认是女声 `zf_094`，也可用男声 `zm_010`。快速入口接收普通话文本；暂不接收夹英文的文本，混读复现见[实验报告](experiments/kokoro-v1.1-zh/README.md)。每次合成会重新暂存设备文件并生成新的结果目录，不重编模型。

**常见卡点：**

- **只想下载模型，还没有 SDK：** 执行 `.\quickstart.ps1 -Mode Download`。这一步不用连手机，不会编译或运行 NPU。
- **ADB 显示 `unauthorized` 或有多台设备：** 解锁手机接受调试授权；多台设备时给命令加 `-Serial '<adb devices 第一列的序列号>'`。
- **找不到 SDK、NDK 或 Ubuntu：** 检查 `-NeuronSdk` 是否指向包含 `neuron_sdk` 的目录。NDK 或 Ubuntu 在非默认位置时，加 `-Ndk '<NDK 根目录>'` 或 `-WslDistro '<wsl -l -q 显示的名字>'`。
- **Android ORT 下载失败：** 从 [Maven Central](https://central.sonatype.com/artifact/com.microsoft.onnxruntime/onnxruntime-android/1.24.3) 取得 1.24.3 的 Android AAR，然后在完整命令后加 `-OrtAar '<AAR 的完整路径>'`。
- **编译失败：** 看终端打印的构建目录中 `raw/compile-32.log`、`compile-65.log` 等日志；只要没生成 WAV，就不要把编译成功当成上板成功。

## v1.0 旧实验入口

原 v1.0 的 **smart** 路线使用四个 MDLA 5.0 归档：5 秒以内单段运行，超时按标点、词或音素边界拆分。下面两条是针对**已有 v1.0 制品和设备部署**的旧入口，不是新用户安装步骤。新用户请回到上面的快速开始。输入是 **Kokoro 音素**，不是自然语言原文。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 hybrid/synthesize.py --output hello.wav
~~~

合成长句并导出每个小段：

~~~powershell
$ph = (Get-Content -Raw -Encoding utf8 vocoder/bucket200-fold-fp16io/long/fixture.json | ConvertFrom-Json).phonemes
.\.venv\Scripts\python.exe -X utf8 hybrid/synthesize.py --phonemes "$ph $ph" --output long.wav --segments-dir parts
~~~

[分段音素与时长清单](segmentation/evidence/parts/utterance-002/segments.json)。旧实机 WAV 不随 Git 分发。多条独立句子可重复给 `--phonemes`、指定输出目录，在同一进程复用模型。`--speed` 调语速，`--voice` 指定兼容的音色 BIN。需要**保留整句上下文**时可选 `--mode bucket`：在模型 token 上限以内、预测时长超过 5 秒时走原图 CPU，不改变断句。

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

[Android 构建与部署](hybrid/README.md) · [分段算法与复测](segmentation/README.md) · [路线图](docs/roadmap.md) · [ModelScope 来源与算子清单](baseline/README.md) · [WSL 编译记录](vocoder/README.md)

[按 Git 标签查看阶段提交、取舍和真机证据](docs/version-history.md)

[公开仓库的复现范围与第三方依赖](PUBLIC_RELEASE.md)
