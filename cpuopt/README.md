# 剩余 CPU 热点：保留 STFT 的相位，用四路并行和 NEON 加速

[真机默认混合路径的热 profile](observed/android-mixed-profile.json) 中，d=65 的生成器在 NPU 耗时 331.12 ms；整句 467.74 ms。剩余最大的单个 CPU 节点是前向 STFT（**34.397 ms**）；最大的单个声学 decoder Conv 是 3.857 ms。分析按最后一次 model_run 的事件统计，不把嵌套 If 容器和其中的子节点重复相加。

## 需求 spec

1. 优先实际试验能否让最热的频域节点进入 MDLA，而不以“编译成功”替代语音正确。
2. 若 NPU 精度不能保留相位，用原 STFT 算术加速 ARM 侧处理。保持同一输入、同一 FFT 窗口、帧序与输出布局；在设备上同原混合整图波形逐字节比较，同时核对 bin 级实/虚输出。
3. 新接口可放在任意合法声学长度的 smart 分支内，保持默认图的原有 NPU 调用次数。按同一 affinity、线程数、输入与模型测量热时延；profiling 与正式计时分开。

## 技术路线 spec

| 决策 | 方法与证据 |
|---|---|
| 探测 NPU | 只对 d=65，把原本 20 点、hop 5 的有窗 DFT 写成 22 行实/虚投影。将相邻五个输入样本打包为通道，形成 1×4、stride 1 卷积；实际向原混合图添一次 Neuron 调用并生成波形。 |
| 保留相位 | 将原 ONNX 的 STFT 本身及原窗口/步长/长度常量封装成小图。沿输出帧均分，线程之间各读自己的连续输入窗口，相邻条带交叠 15 个源样本；每个输出帧只算一次。嵌套 ORT session 复用，内部一线程，复用外层 ORT 的最多四个执行线程，不创建独立的并行线程池。 |
| NEON 输出 | 每次从四个帧的复数结果用 `vld2q_f32` 解交错，再做 4×4 转置，直接写入 `[1,11,frames]` 两个输出；替掉外层 Transpose→两个 Gather。原始幅度、相位和后续 ORT 计算不变。 |
| 动态与边界 | 单帧、非四倍数、跨 256 帧条带阈值、直到 24,001 帧均测试；不满一个 hop 的源尾部仍按原 STFT 规则忽略。[12 种长度的逐值对照](observed/cut-equality.jsonl)。 |

## 实验记录

**新增 NPU STFT 不采用。** [执行计划](observed/stft.compile.log) 表明 DFT 主体确实在 MDLA：1 eDPA 输入步骤、1 MDLA Conv2D。加入生成器后[整句确实运行两次 NPU](observed/npu-stft.jsonl)，但 39,000 个样本全部非有限。用实际模型的激励单独检查，[85,811 个复数点](observed/npu-complex.json)的相对 L2 仅 0.0300%，原始 ORT 没有实部、虚部同时为零的点，而 DLA 产生 3 个；原图按 `atan(im/re)` 计算相位，双零在该路径产生 NaN。保留这个反例，不发到默认模型。

**CPU 候选保留原始频域算术。** [候选热 profile](observed/android-parallel-profile.json) 中，STFT+解交错+转置一共 **15.391 ms**；基线仅 STFT 已需 34.397 ms。[真机整句](observed/final-smoke.jsonl)输出 39,000 个样本，逐位等于原始单生成器混合路径，仍为 1 次 NPU 调用。这是节点归因；整句收益以关掉 profiling 的 ABBA 为准。

## 接入

图侧使用 [rewrite.py](rewrite.py) 的 `rewrite_parallel_stft(model)`。它递归查找惟一 STFT，校验形状相关常量、转置与 Gather 轴，解析外层作用域捕获，保留待替换的实部和虚部张量名。整数长度与窗口数据写进同一个 ONNX，不依赖固定夹具或额外模型文件。只改处理中的模型对象；原 ONNX 可以继续独立运行。

ARM64 客户端包含 [parallel_stft.h](parallel_stft.h)，创建 ORT session 前注册自定义域：

```cpp
kokora_cpu::StftOp stft(env);
Ort::CustomOpDomain cpu("org.kokora.cpu");
cpu.Add(&stft);
opts.Add(cpu);
```

`env`、`stft` 和 `cpu` 应长于使用它们的外层 session。此头文件直接使用 AArch64 NEON 与 ORT C++ API；不要求安装额外 FFT 库，也不把窗口内系数硬编码成理想三角函数。

构建独立设备算例：

```powershell
encoder/.venv/Scripts/python.exe cpuopt/build_models.py
.venv/Scripts/python.exe cpuopt/build_cuts.py
.\cpuopt\build.ps1
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh /mnt/d/kokora/cpuopt/build/npu65/stft.tflite /mnt/d/kokora/cpuopt/build/npu65/stft.dla --relax-fp32
```

编译的 `npu65` 仅用于重现固定长度负例。生产 smart 可单独导入 `rewrite.py`，无需构建 NPU 负例。实验使用单独的设备临时目录，原目录中的 so 和生成器 DLA 只读复用。

## 同机交错实测：建议在 smart 使用并行 STFT

d=65、24 kHz、1.625 秒，CPU affinity `f0`、4 个 ORT 线程。原始→并行→并行→原始，每个进程预热 2 次、测 4 次，关闭 profiling。两个条件使用同一 Android 可执行文件、ORT 和生成器 DLA。[原始时序、输出与汇总](observed/abba/summary.json)。

| 比较（每条件） | 原始 STFT | 条带并行 + NEON | 变化 |
|---|---:|---:|---:|
| 切口 p50，10 次 | 34.57 ms | 15.77 ms | **2.19×** |
| 整句 p50，8 次 | 471.96 ms | 453.48 ms | **少 18.48 ms（3.92%）** |
| 整句 p95，8 次 | 488.66 ms | 472.51 ms | 少 16.15 ms |
| 每句总时长扣除 Neuron 同步调用后取 p50 | 125.13 ms | 103.25 ms | 少 21.87 ms |

整句的 39,000 个输出样本逐位一致，NPU 每句仍调用一次；新方法利用现有四个执行线程，并不是把 STFT 移到 NPU。此处比较对象是已有单生成器混合路径，不是纯 CPU。该结果验证 d=65 一句，不能把 3.92% 外推为各长度的整句收益。

先运行上节三个构建命令（不需 NPU 负例），确认原部署目录仍含 `generator_65.dla` 与 `libonnxruntime.so`，然后重新测试：

```powershell
.\cpuopt\stage.ps1
$r=(Get-Content cpuopt/build/remote.txt).Trim()
.venv/Scripts/python.exe cpuopt/benchmark.py --serial 0123456789ABCDEF --remote $r --dest cpuopt/build/new-abba
```

独立切口的 [ABBA 样本](observed/abba/cut-abba.jsonl) 采用 7,801 帧；包含合成测试波形的 STFT/实虚布局转换，不包含整句推理。整句测量使用从音素、音色与语速开始的真实输入。
