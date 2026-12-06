# MT6897：在 ORT 进程内复用 Neuron DLA

`neuron_session.h/.cpp` 提供按前端索引传入内存的同步接口。一个固定形状的 DLA 构造一个 session；在同一个线程上重复调用 `run`。成功返回时，调用方的输出内存已经可读。设备验证范围：Titan_1、MT6897、Android API 36，使用 adb shell 的原生 arm64 进程。普通 APK 的 vendor 库访问权限须另行确认。

## 需求 spec 与技术路线 spec

| 阶段 | 需求 spec（怎么验收） | 技术路线 spec |
|---|---|---|
| 编译 | 能对明确定义的 TFLite 生成设备可加载的 DLA；能区分模型主计算和格式转换落点 | 在 WSL 使用 Neuron SDK **host** 版 `ncc-tflite 7.3.15`，目标 `mdla5.0`；保留 execution plan 和 memory summary。默认 I/O 转换保留，浮点 relaxed 编译需要调用方显式选择 |
| 进程内执行 | DLA 只加载一次，多次传不同缓冲区可得到不同的正确结果；拒绝尺寸不符的端口 | `NeuronRuntimeV2_create`（1 个 worker）→ 查询端口数量与 runtime 要求的字节数（与原张量核对） → 绑定普通内存 `IOBuffer(fd=-1)` → 同步 `NeuronRuntimeV2_run` → 析构释放。没有 CPU 后备分支 |
| 分区验证 | 同一输入逐元素比对真机输出和 ORT 中间张量；分别报告加载与热运行耗时 | 固定真实权重、形状、输入、dtype 与端口顺序。计时不包括文件 I/O，包含同步提交、运行和对普通内存的输入/输出转换。分区延时不替代端到端延时 |

## 构建和调用

从项目根目录运行：

```powershell
.\device\build.ps1
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh /mnt/d/kokora/device/test/fc64.tflite /mnt/d/kokora/device/observed/fc64.dla
```

编译真实 FP32 I/O 的 TFLite 时，可在脚本结尾追加 `--relax-fp32`。将标准输出和标准错误一起保存为编译记录。WSL 脚本使用 `NEURON_SDK_HOST`，默认从 `/mnt/d/np7/neuropilot-sdk-basic-7.0.8-build20240807/neuron_sdk/host` 读取 x86 编译器和配套动态库。Android 客户端使用同一 SDK 的 `mt6897/include`、NDK 28.1.13356709、C++17、`-ldl`。无需推送厂商 so，使用目标设备自己的 `/vendor/lib64/libneuron_runtime.7.so`。

```cpp
#include "neuron_session.h"
kokora::NeuronSession section("encoder.dla");
// input / output 是调用方拥有的 float32 数组，其形状和顺序要与候选图一致。
section.run({{input, input_bytes}}, {{output, output_bytes}});
```

在手机上用独立进程核验最小算例：

```powershell
$serial = '0123456789ABCDEF'
$d = (adb -s $serial shell mktemp -d /data/local/tmp/kokora-npu.XXXXXX).Trim()
if ($d -notmatch '^/data/local/tmp/kokora-npu\.[A-Za-z0-9]+$') { throw '不能建立设备工作目录' }
adb -s $serial push device/bin/smoke device/bin/dla_run device/observed/fc64.dla "$d/"
adb -s $serial shell "cd $d && chmod 700 smoke dla_run && LD_LIBRARY_PATH=. ./smoke fc64.dla"
```

对真实分区则用 `./dla_run MODEL.dla WARMUP RUNS input0.bin [...] output0.bin [...]`。输入/输出文件为无文件头的原始字节，按前端端口索引排列；shape 和 dtype 以候选图约定为准。runner 拒绝输入字节数不一致的测试，所有重复共用相同 session，最后一次结果写回文件。在同进程链接 ORT 时，把 ORT so 放在可执行文件旁并使用 `LD_LIBRARY_PATH=.`；不需要把 vendor 目录排在系统库之前。

## 实验记录

- **INT8 FC64 工具链验收**：[小模型](test/fc64.tflite)系既有 Astra FC64 确定性算例（`D:\Astra_npu\experiments\fc-ioctl-smoke\make_cases.py`），本次重新编译。编译图只有一个 `MDLA_5_0/FULLY_CONNECTED` 步骤。一个 session 依次跑三组不同输入，用独立的整数公式比对，**192/192** 个输出一致；少一字节的输入按预期拒绝。[真机结果](observed/fc64.run.log) · [编译计划](observed/fc64.compile.log)。通用 runner 对同算例的输出也逐字节等于已有 64 B 参考。
- **PL-BERT L=16，初版**：`encoder/artifacts/albert_l16.dla`，输入 float32 [1,16,128]，输出 float32 [1,16,512]。同一测试输入预热 2 次，计时 12 次；加载 **40.17 ms**，热运行 **p50 13.28 ms / p95 14.01 ms**。8192 个元素全部有限；相对 ORT，RMSE 0.17949、相对 RMSE **17.13%**、cosine **0.98547**、最大绝对误差 1.88481。落在设备上不等于数值通过，此版误差需要在候选决策中保留。[逐次时间](observed/albert_l16.run.log) · [张量指标](observed/albert_l16.metrics.json) · [设备输出](observed/albert_l16.device.f32)。
- 用 `baseline/.venv/Scripts/python.exe device/compare_f32.py device/observed/albert_l16.device.f32 encoder/artifacts/reference.f32 device/observed/albert_l16.run.log` 重算该次比较。脚本拒绝非有限值或不等长输出。相对 RMSE = RMSE / 参考 RMS；时间按样本分位数、线性插值计算。
- **PL-BERT 精度选项复测**：同输入改用 `--opt-accuracy --prefer-large-acc=1`，8192 元素的 MAE、RMSE、最大误差、cosine 均与初版相同。[单次结果](observed/albert_l16.accurate.json)。额外导出了 1,032,192 B 的 [真机中间层轨迹](observed/albert_l16.trace.f32) 供定位；精度复测的单次时间不用于性能比较。
- **声码器后段 late-fold**：对应 `vocoder/late-fold/late.dla`，输入 [1,128,7801]，输出 [1,22,7801]，以原始 float32 张量对照。171,622 个输出全部有限，相对 RMSE **0.04022%**、cosine **0.999999934**、最大绝对误差 0.03824。在主进程基准未运行的窗口，独立 session 预热 2 次，测 9 次；加载 37.13 ms，热运行 **p50 173.22 ms / p95 180.31 ms**。该时间含约 4.68 MB 的逻辑端口对应的处理，但不含上下游。[逐次时间](observed/late_fold.run.log) · [张量指标](observed/late_fold.metrics.json) · [设备输出](observed/late_fold.device.f32)。
- **PL-BERT L=16，修复 LayerNorm 中间平方越界后**：`encoder/artifacts/albert_stable_l16.dla` 替换初版。与相同的 ORT 参考相比，相对 RMSE 从 **17.13% 降至 0.75005%**，cosine 从 0.985475 升至 **0.999976**，最大绝对误差由 1.88481 降为 0.03709；通过本分区 3% / 0.9995 的双重门槛。预热 2、实测 12，加载 36.28 ms，孤立分区 p50 **8.55 ms**、p95 9.65 ms。[逐次时间](observed/albert_stable_l16.run.log) · [张量指标](observed/albert_stable_l16.metrics.json) · [设备输出](observed/albert_stable_l16.device.f32)。两候选在不同时段测得，性能决策应采用后续整句交错对照。
- **独立长度 L=14（Good morning.）**：重新编译相同修复的 encoder，输入 [1,14,128]、输出 [1,14,512]。单次确认 7,168 个真机值全部有限，相对 RMSE **0.76435%**、cosine **0.999973**；通过同一误差门槛。单次运行不作速度结论。[张量指标](observed/albert_stable_l14.check.json) · [设备输出](observed/albert_stable_l14.device.f32)。
- **融合生成器 fused-fold**：`vocoder/fused-fold/late.dla` 以 float32 [1,512,130]、[1,22,7801]、[1,128] 三个动态取值的固定形状端口输入，输出 [1,22,7801]；编译计划为三个 EDPA 输入步骤、一个 MDLA 主体。171,622 个输出全部有限，相对 RMSE **0.05958%**、cosine **0.999999831**、最大绝对误差 0.06214。独立 session 加载 68.93 ms，预热 2 次、记录 9 次，p50 **342.53 ms**、p95 363.93 ms。它比 late-fold 替换更多原图计算：不能用两个孤立分区的耗时判断哪个整句更快。[逐次时间](observed/fused_fold.run.log) · [张量指标](observed/fused_fold.metrics.json) · [设备输出](observed/fused_fold.device.f32)。
