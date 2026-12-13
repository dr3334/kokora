# 五天把「好。」从 ONNX 送到联发科 NPU

先做一个预测：手机念一句「好。」，编译器为它准备了 **65 帧**的程序。最后应该收到 39,000 个采样点吗？

答案是 **38,400**。在本课指定的音色和语速下，模型只要 64 帧。第 65 帧是空座位，不能读出来。五天里我们一直用这句话，走完**读模型 → 查硬件 → 切图 → 编译 → 真机验收**。能解释这个差额，也就知道为什么「编译成功」还不能算做完。

| 天 | 今天只解决一个问题 | 交卷时拿出什么 |
|---|---|---|
| [1](#day1) | 文本怎么变成声音？ | 一张输入输出表、一笔帧数账 |
| [2](#day2) | 手机里有什么，谁能执行什么？ | 你的驱动、运行库与平台记录 |
| [3](#day3) | 为什么不把整个 ONNX 直接扔给 NPU？ | 自己生成的 ONNX、时长网格与切口 |
| [4](#day4) | 怎么把动态模型变成 24 个可运行的计划？ | TFLite、DLA、共享权重和编译日志 |
| [5](#day5) | 它真的跑对、跑快了吗？ | 真机 CPU 对照、分段验证、自己的 WAV |

每天预留 **60–90 分钟学习**。第 4 天另留出编译时间，下载和编译可以无人值守。没有 SDK 或没有同款手机，也能做第 1、3 天，重算第 5 天的公开计时，并在自己的安卓设备上做只读探测。真机复现需要下列环境。

## 开课前：只准备一次

1. 按[根目录安装表](https://github.com/dr3334/kokora#新机工具安装与四档快速开始)装好 Git、PowerShell 7、uv、ADB、NDK 28.1.13356709、WSL Ubuntu 22.04。**这套课不需要先跑四档 quickstart。**
2. 从 [MediaTek](https://neuropilot.mediatek.com/) 或设备供应方取得授权的 NeuroPilot SDK 7.0.8。手机为 Titan 1，`ro.board.platform=mt6897`，有 NP7 运行库。无需 root。建议 Windows 工作盘空出 16 GB、WSL 所在盘 6 GB、手机 1.5 GB 以上。
3. 以下均在 **Windows PowerShell 7** 输入，一次粘一块。路径中的 `D:\np7\…` 换成自己的。若已经在仓库里，不要重复克隆。

```powershell
git clone https://github.com/dr3334/kokora.git
cd kokora
uv --version
wsl -d Ubuntu-22.04 --exec bash -lc "python3 --version && g++ --version"
```

缺 g++ 时，进入 Ubuntu 终端执行 `sudo apt update && sudo apt install g++ python3`。下列变量在每次新开 PowerShell 后、仓库根目录中重新设置：

```powershell
$sdk = 'D:\np7\neuropilot-sdk-basic-7.0.8-build20240807'
$lab = '.repro/lab'
$z = "$lab/experiments/kokoro-v1.1-zh"
$b = "$z/fast/turbo/build"
$py = '.repro/.tools/export/Scripts/python.exe'
```

<details>
<summary><b>只想一键跑完：</b>先接真机，点这里。和下面分天路线二选一。</summary>

```powershell
.\turbo.ps1 -NeuronSdk $sdk -Voice zf_094 -Text '请坐，我给你倒杯水。'
```

默认跑 Prepare → Compile → Finish → Install（含 Verify）→ Speak。最后一行给出 WAV 的完整路径。若已经有[本仓库导出的 v1.1-zh 单文件 ONNX](../experiments/kokoro-v1.1-zh/export/transplant.py)，加 `-Onnx 'D:\models\model.onnx'`，跳过下载权重与移植，仍需音色、前端和工具。**不要传 v1.0、sherpa INT8 或任意同名文件**，切口依赖具体的张量和节点。

完整路线用 100 个普通话音色。网络慢可在首次构建时加 `-Six`，只打包 6 个标准音色，不减少 24 档。多台手机时加 `-Serial 'adb devices 显示的序列号'`。改变 SDK 安装位置用 `-NeuronSdk`，改变 NDK、发行版或 AAR 用 `-Ndk`、`-WslDistro`、`-OrtAar`。

</details>

<a id="day1"></a>
## 第 1 天 · 给每个数字找到单位

在根目录运行。只用 Python 标准库，读仓库中的真机记录，不下载模型、不在电脑上测速。

```powershell
uv run --python 3.11 python -X utf8 tutorial/lesson.py
uv run --python 3.11 python -X utf8 tutorial/lesson.py 30 31 40 41 64 66 98 150
```

看第一屏的第二行：`好。 zf_094 1.35  d=64 → generator_65.dla → 38400 samples → 1.600 s`。把它拆成三步：

1. **前端**把字转成发音符号。这里是 `ㄏㄠ3.`，词表把它换成 `88, 108, 169, 4`。送入原 ONNX 时首尾各补一个 0。音色提供 256 个数的风格向量，语速另给一个数。
2. **时长模型**预测各个符号要拖多久。加起来才是实际帧数 `d`，不能靠汉字个数猜。音色、语速、标点都可能改变它。
3. **解码与波形重建**把每帧还原成 600 个采样点。每秒 24,000 点，所以每帧 25 毫秒。`64 × 600 ÷ 24000 = 1.600 秒`。这是音频播放时长，不是手机计算耗时。

```mermaid
flowchart LR
  A[中文] --> B[前端: 音素与编号]
  B --> C[手机 CPU: 预测时长和特征]
  C --> D{本段能装下吗}
  D -->|太长| E[找边界并重新预测]
  E --> C
  D -->|能| F[选一个 DLA]
  F --> G[手机 NPU: 解码到频谱]
  G --> H[手机 CPU: 重建有效波形]
  H --> I[24 kHz WAV]
```

**动手算。** [标准样本](../experiments/kokoro-v1.1-zh/titan-cases.json)里 `d128` 的「你好。」实际是 98 帧。文件夹名字沿用四档时代的容量；Turbo+ 会选多大？音频多长？

<details><summary>核对答案</summary>

通用档 100，空 2 帧。有效音频 58,800 点、2.45 秒。`d128` 不是帧数，不代表当前仍运行 128 档。

</details>

<a id="day2"></a>
## 第 2 天 · 分清 MDLA、MVPU 和真正执行的程序

把 NPU 想成一个车间。**MDLA** 是针对深度学习运算的加速单元；**MVPU** 是 MediaTek Vision Processing Unit，可编程的视觉处理单元。不同平台搭配不同。它们不是前后两道必经工序，更不是「MDLA 负责声音，MVPU 负责画面」这种固定分工。参见 [MediaTek NPU 架构概览](https://www.mediatek.com/technology/ai)和 [NeuroPilot](https://neuropilot.mediatek.com/)。

手机打开 USB 调试、连线、点允许。先手工查，再让脚本汇总。脚本只读，不改频率、不改温控。

```powershell
adb devices
adb shell "getprop ro.product.model; getprop ro.soc.model; getprop ro.hardware; getprop ro.board.platform"
adb shell "readlink /sys/devices/platform/mdla/driver; readlink /sys/devices/platform/mvpu/driver"
adb shell "ls /vendor/lib64/libneuron_runtime.7.so /vendor/lib64/libmvpu_runtime.so"
uv run --python 3.11 python -X utf8 tutorial/probe.py
```

| 看到什么 | 能下什么结论 | 不能据此推断 |
|---|---|---|
| 实测 Titan 1：SoC 为 `MT8792`，hardware 为 `mt8792`，board 为 `mt6897` | 三个属性用途不同。此处 SDK 目标取板级平台 | 不能把型号字符串直接拼成架构参数 |
| 驱动链接结尾 `mtk_mdla`、`mtk_mvpu` | 内核向当前用户暴露了相应设备及驱动绑定 | 有几个核心、核心负载、这句话跑在哪 |
| 两个库显示 `readable` | 调试环境能读到运行库 | 模型一定能加载、两个单元一定并行 |
| 第 4 天日志有 `MDLA_5_0` | 编译器给出了 MDLA 目标和执行计划 | 手机实际跑通，或者用了多少个核 |
| 第 5 天记录有具体归档、正的 `run_ms`、正确波形 | 当前程序提交并完成了对应 Neuron 任务 | 逐核利用率，或 MVPU 同时参与 |

输出 `null` 表示没读到，可能是路径不同或权限受限。**不据此判硬件不存在。** 芯片规格看该平台正式资料；要证明逐核利用率，还需要能区分执行单元的厂商跟踪或性能计数器。普通 ADB 这几行做不到。

**今天的题。** 同时看到了 MDLA 和 MVPU 驱动，就把编译命令的 `--num-mdla` 写成 2，对吗？不对。一个 MDLA 驱动加一个 MVPU 驱动，不等于两个 MDLA。下面的双 MDLA 配置来自本仓库在这个目标平台上验证的配方。


<a id="day3"></a>
## 第 3 天 · 打开真正要转换的图

**二选一**，不是两条都跑。没有模型就用 A。工作区默认是 `.repro/lab`，不读旧手机的模型，不把原实验里的 DLA 当输入。

```powershell
# A：取固定版本的官方权重和音色，从头生成
.\turbo.ps1 -Mode Prepare

# B：已经有本项目导出的 FP32 ONNX 时，改用这一条
# .\turbo.ps1 -Mode Prepare -Onnx 'D:\models\model.onnx'
```

A 先从 ModelScope 取 [Kokoro-82M-v1.1-zh](https://modelscope.cn/models/hexgrad/Kokoro-82M-v1.1-zh)。仓库[用 v1.0 ONNX 当结构模板](../experiments/kokoro-v1.1-zh/export/transplant.py)，把 v1.1-zh 参数映射进去，不是给旧模型换名字。可以查看 `$z/export/weight-map.json`：548 个 checkpoint 张量中用了 546 个，未用的是两项 BERT pooler 参数；替换的 ONNX 初始化器是 475 个。拼接、转置等映射让两边数量不必相等。B 自带成品图，不会生成这份映射表。

```powershell
& $py tutorial/graph.py "$z/export/model.onnx"
Get-Content "$z/fixtures/buckets/d65/fixture.json" -Raw
(Get-Content "$z/fixtures/duration-grid.json" -Raw | ConvertFrom-Json).measurements |
    Where-Object name -eq zh_tiny | Format-Table speed,d
```

**读图只盯三个地方：**

- **入口。** `input_ids` 是 1 行、长度可变的整数；`style` 是 `[1,256]` 浮点数；`speed` 是单个浮点数。出口 `waveform` 的长度也未知。实测原图顶层共 2,463 个节点、49 类算子，其中 Conv 88、MatMul 102、Sin 51。算子出现次数不是耗时占比。
- **时长出口。** [select_buckets.py](../experiments/kokoro-v1.1-zh/fixtures/select_buckets.py) 只截到 `/encoder/Gather_output_0`，先算实际长度，避免反复跑完整声码器。试找「好。」语速 1.00 和 1.35 两行：86 帧和 64 帧。电脑此时在确定形状，不测推理速度。
- **计算分界。** 时长、分句和可变长逻辑灵活，先留在 CPU。把计算密集、能固定形状的一大段连续解码图交给 NPU。早期切口在解码器后段，后来的切口向前推到 `/decoder/decoder/Concat_output_0`。首路输入变为 `[1,514,D]`，包括 512 路特征及另外两路。终点仍是输出频谱的 `conv_post/Conv`。[沿依赖回溯](../experiments/kokoro-v1.1-zh/fast/turbo/check_selector.py)得到原图 973 → 1,155 个节点。这里数的是**原图依赖**，不是硬件指令数。

**为什么不是逐个搬算子？** 假设 NPU 算一小层省 1 ms，但来回要 2 ms，整句反而更慢。连续子图只在边界交换数据。先减少往返，再检查整句的耗时、音质和首音延迟，不能只追覆盖率。

**过关。** 查看 `Get-Content "$lab/prepared.json"`，并回答：把语速从 1.35 改成 1.00 后，还是 65 档吗？答案：86 帧要进 100 档。试用 `& $py tutorial/lesson.py 86`。

<a id="day4"></a>
## 第 4 天 · 把动态长度变成手机能运行的计划

```powershell
Test-Path "$sdk/neuron_sdk/host/bin/ncc-tflite"
Test-Path "$sdk/neuron_sdk/host/bin/extract-shared"
.\turbo.ps1 -Mode Compile -NeuronSdk $sdk
```

编译期间读下面三步。最终要得到的是 **CPU 图 + NPU 计划 + 运行程序**，不是一个能放进任意 ONNX 播放器的文件。

### ① 固定长度，但不能把补零读出声

通用档容量为 `32 48 65 80 100 116 128 144 160 176 192 200 216 240`。找能容纳本段的最小档，补位并用掩码标记无效区，输出只重建实际长度。普通模式每段上限 200 帧（5 秒）；`-Narrate` 才用 216、240 档，先按已有标点切，再把每段上限扩到 6 秒。超限不是截断，而是按边界拆开、重新预测。

另有 31 到 40 帧的十个**等长专档**。长度恰好相等时，不用补位，相关掩码全为 1，[dense.py](../experiments/kokoro-v1.1-zh/fast/turbo/dense.py) 才能删去冗余计算。**31 → full_31、32 → full_32、41 → generator_48、30 → generator_32。** 不能拿 31 档装 30 帧。两个 32 档用途不同，14 + 10 = 24。

### ② 把计算改写成编译器能处理的形状

[decoder.py](../experiments/kokoro-v1.1-zh/fast/turbo/decoder.py) 生成固定容量的 TFLite 子图。它是中间格式，不是把整个 ONNX 改个后缀。三个例子：

| 难处 | 这里怎么做 | 为什么还要验 |
|---|---|---|
| Snake 激活里反复算正弦 | [rewrite.py](../experiments/kokoro-v1.1-zh/fast/turbo/rewrite.py) 识别后面只取平方的特定结构，把相位折回短区间，令 `t` 为折回值的平方，用三次多项式近似 | 不是全局替换 Sin，也不是所有地方都查表。误差会累积，要逐段比波形 |
| 跨 CPU/NPU 边界搬运大量数据 | 解码器频谱接口统一用 FP16；CPU 侧处理 20 点频谱变换、重叠相加与 `2/3` 增益校正 | 不能把频谱当 PCM；未对齐增益时，听起来响不代表准 |
| 24 个计划重复存相同参数 | [share.py](../experiments/kokoro-v1.1-zh/fast/turbo/share.py) 用 `extract-shared` 抽出一份 `weights.bin` | 共享权重和提取后的 DLA 必须来自同一批，不可混用 |

### ③ 编译并读懂证据

[真正的编译脚本](../device/compile_dla.sh) 调用 `ncc-tflite`。`--arch=mdla5.0` 选架构；`--num-mdla=2 --gno=SMP` 请求该目标的双 MDLA 配置；`--l1-size-kb=3072` 设置编译器工作区参数，`--opt-bw` 启用带宽优化。它们是编译配置，不是现场读到的硬件负载。[Neuron SDK 工作流](https://genio.mediatek.com/doc/iot-aihub/ai_hub/ai-workflow/neuron-sdk.html)可帮助理解编译器与运行库的分工，不要照搬其他板卡参数。

```powershell
& $py tutorial/probe.py --offline --plan "$b/spectra-bw/generator_65.log"
(Get-ChildItem "$b/plus/*.dla").Count
Get-Item "$b/plus/weights.bin"
```

本次 D65 看到目标 `MDLA_5_0`，执行顺序中有 6 条 `EDPA_1_0` 和 1 条 `MDLA_5_0`，没有 MVPU 条目。**六条记录不是六个核心，EDPA 也不是 MVPU 的别名。** 没有 MVPU 条目，只能说这份计划没有显示它，不能拿来否定整机有 MVPU。

**过关。** 计数必须为 24，`weights.bin` 非空。若编译被中断，确认旧进程已经停下，再对同一个 `-Run` 重跑 Compile；不要边编译边启动第二个相同任务，也不要把别的模型文件塞进来。


<a id="day5"></a>
## 第 5 天 · 上真机，先对答案，再谈加速

接好手机。先关闭其他重负载应用，等温度回落。以下命令会新建部署目录。输出文件名请选择尚不存在的 WAV。

```powershell
adb devices
adb shell df -h /data
.\turbo.ps1 -Mode Finish -NeuronSdk $sdk
Get-Content "$b/release2/manifest.json" -Raw
.\turbo.ps1 -Mode Install
& $py tutorial/probe.py --report "$lab/verified.json" --plan "$b/spectra-bw/generator_65.log"
.\turbo.ps1 -Mode Speak -Text '你好，这是我自己转换的语音模型。' -Voice zf_094 -Output 我的第一句.wav
```

在资源管理器双击「我的第一句.wav」。平时换词只需再跑 Speak。长文可给 Speak 加 `-Narrate`。试读「雨停了，空气很清新。下班以后，我们到河边走走吧。」：`zm_010` 下，整句时长探针是 214 帧，但朗读模式先按标点切成 4 段，合计 8.5 秒。上下文和停顿变化后，各段时长之和不必等于整句预测。

**Finish 为什么还要手机？** 电脑用 NDK 编出 arm64 程序。手机的 ONNX Runtime 1.24.3 先把前半段按目标机器预打包；随后电脑把 ALBERT 重复的 12 层改成循环，去掉无用权重区间，重排线性层权重。手机还会用相同的模型、分段逻辑和增益生成五组纯 CPU 参考，要求 `npu_runs=0`。这一步不靠已有录音。最终包在 `$b/release2`，其中 `stream` 是执行程序，`turbo/ready.onnx` 和 `turbo/narrate.onnx` 是两种前半段，`turbo/tail.onnx` 负责分派和重建，另有共享权重、24 个 DLA、ORT 库和音色。

**Install 怎么知道不是偷偷回落到 CPU？** 新建手机暂存目录，核对包和传输字节数。先用 D65 冒烟，再对五组输入各请求两次，核对每次的片段边界、实际帧数、选中的归档与正耗时；取每组输出的浮点波形与纯 CPU 逐段比较，并核对 PCM 字节。成功后有 `verified.json` 和五个可试听的 WAV。安装过后只复测用 `.\turbo.ps1 -Mode Verify`。

| 样本名 | 实际帧数 | 应走的计划 | 采样点 |
|---|---:|---|---:|
| d32：谢谢。 | 31 | full_31 | 18,600 |
| d65：好。 | 64 | generator_65 | 38,400 |
| d128：你好。 | 98 | generator_100 | 58,800 |
| d200：请坐，我给你倒杯水。 | 150 | generator_160 | 90,000 |
| long：三句话 | 146 + 160 + 189 | generator_160、generator_160、generator_192 | 297,000 |

音色和语速取自 [titan-cases.json](../experiments/kokoro-v1.1-zh/titan-cases.json)。**Speak 默认语速 1.0**，直接输入「好。」与指定 1.35 的 d65 不是同一次实验。要听标准样本请打开 `.repro/lab/d65.wav`。

### 学会自己判分

```powershell
$r = Get-Content "$lab/verified.json" -Raw | ConvertFrom-Json
$r.d65.requests[1].parts | Format-Table frames,archive,run_ms
$r.long.quality.parts | Format-Table frames,snr_db
$r.long.quality | Select-Object samples,npu_pcm_full_scale_samples,passes
```

- **形状和路由。** d65 只有一次有效的 generator_65 调用，长度 38,400。不能用补齐后的 39,000 点，不接受丢掉最后一段。
- **音质。** 对齐后用 `10 × log10(参考能量 / 误差能量)` 算信噪比。每段至少 35 dB，误差恰好为零则直接通过；拒绝非有限值、越界或满幅 PCM。还要试听停顿、咬字和尾音，数值相似不保证多音字念对了。
- **速度。** `first_ms` 关心等多久能听到，`last_ms` 关心多久全部生成，`run_ms` 只看某段任务。`RTF = 合成耗时 / 音频时长`，越小越好。短短两次请求用来验通路，不拿来宣布提速。

**用原始记录复算一次。** 运行 `& $py tutorial/lesson.py`。脚本读[公开的真机日志](../experiments/kokoro-v1.1-zh/fast/turbo/final/paired)，9 个输入 × 3 个版本 × 6 组 × 3 次 = 486 次请求。每组首轮单独看，后两轮共 12 个热样本取中位数。例如「好。」的四档和 Turbo+ 分别是 432.19 和 201.13 ms，约 2.15 倍；优化版 RTF 约 `0.20113 / 1.600 = 0.126`。

九个输入分别求四档/Turbo+，再取中位数得到 **2.544×**。最短「谢谢。」是 **1.994×**，并非每句都超过两倍。这里比较的是同一设备上的两个混合版本，不是 CPU 对 NPU，也不包括电脑分词、USB 和播放器。这组[历史实验](../experiments/kokoro-v1.1-zh/fast/turbo/final/checks.json)与刚才自己跑的验收分开看。


### 这次从头构建的实测答案

2026-12-14，在 Titan 1 上重新生成参考，未加载旧 DLA。用缓存的官方模型和音色从权重开始构建，另用导出的 ONNX 和六音色模式在新环境验证了 Prepare。编译分批执行，合并、部署及波形验收均用新产物。

- 24 个未共享 DLA 共 2,618,701,139 字节，提取后 **192,535,363 字节**（含共享权重 107,013,120 字节）。连同 CPU 图、运行库和 100 个音色，包内载荷合计 **388,954,463 字节**，不含清单自身。
- 原生选择器检查 1–240 帧。五组真机输入共覆盖 5 个不同计划；逐段最低 SNR **45.24 dB**，所有输出无满幅采样。这里不把 240 次路由检查当成实机执行了每个计划。[本次五组原始记录](titan-verified.json) · [历史 24 档覆盖](../experiments/kokoro-v1.1-zh/fast/turbo/final/installed/results.json)
- 现在就能查看这次记录：`uv run --python 3.11 python -X utf8 tutorial/probe.py --offline --report tutorial/titan-verified.json`。自己复现时把文件名换成 `.repro/lab/verified.json`。

### 卡住时先定位哪一段坏了

| 现象 | 下一步 |
|---|---|
| 找不到 uv、adb、WSL 或 SDK | 对照开课前的安装表。`wsl -l -q` 查看实际发行版名；SDK 目录下应直接有 `neuron_sdk` |
| 下载中断、校验失败、张量名对不上 | 不跳过校验。确认网络、模型版本、单文件 FP32 导出。Prepare 没跑完时换 `-Run retry1` 重试，后续每一步都加同一个参数，把 `$lab` 换成 `.repro/retry1` 后重设 `$z`、`$b` |
| 编译失败 | 先读 `$b/spectra-bw/generator_数字.log` 或 `$b/full/generator_数字.log` 末尾。确认 WSL 可执行 SDK 工具、磁盘和内存足够；只接续同一批源码、模型和 SDK |
| AAR 拉不下来 | 手动取得 [onnxruntime-android 1.24.3](https://central.sonatype.com/artifact/com.microsoft.onnxruntime/onnxruntime-android/1.24.3)，给 Finish 加 `-OrtAar 'D:\deps\onnxruntime-android-1.24.3.aar'` |
| `unauthorized`、设备不符、温度过高 | 接受 USB 授权、选对设备、等手机降温。不要绕过平台检查或改温控 |
| 能编译但设备不出声 | 先查 Install 的 D65 冒烟，再看 `verified.json`。重启或换设备导致暂存目录消失时重新 Install；不要把其他批次的 DLA 单独替换进去 |

**毕业题。** 如果现在多了 48 帧的精确计划，47 帧可以用它吗？不可以：它没有处理空位的掩码。47 帧仍要用通用 48 档。用同一段输入做一次改动、一组对照，先比较正确性再讨论收益。这就是下一轮优化的起点。
