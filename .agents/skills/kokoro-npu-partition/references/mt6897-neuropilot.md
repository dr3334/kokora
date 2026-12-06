# MT6897：从 FP32 ONNX 到发布的单次 NPU 分区

以下路径链接到项目的源文件和原始记录。复现前在项目根目录运行命令；旧实验的绝对路径、设备序列号和结果目录不作为新实验输入。

## 1. 先确认工具链，再确定切口

- **模型**：ModelScope `onnx-community/Kokoro-82M-v1.0-ONNX`，权重、词表和 `af_heart` 固定修订 `342bdb72ac003fa6ea7de2526a2bcece78cd6575`。公开输入为 INT64 `input_ids[1,L]`、FP32 `style[1,256]`、`speed[1]`，输出 FP32 `waveform[1,S]`。首尾补 0；选音色行用内容音素数，不计这两个 0。原图 IR9 / opset20 / 2,463 个节点。[来源清单](../../../../models/kokoro-v1.0/sources.json) · [夹具、下载和 ORT 对照](../../../../baseline/README.md)
- **设备**：Titan_1 / F8，`ro.board.platform=mt6897`，`ro.hardware=mt8792`，Android arm64。WSL Ubuntu 22.04 使用 NP7 SDK 包 7.0.8 的 **host** 编译器 `ncc-tflite 7.3.15`；目标 **MDLA 5.0**。用 [compile_dla.sh](../../../../device/compile_dla.sh) 保存 execution plan 和 memory summary；用板载 `/vendor/lib64/libneuron_runtime.7.so` 加载，设备不需要另装厂商 so。先用 [FC64 的三组输入与端口校验](../../../../device/README.md) 验工具链，再对真实模型子图验数值。NDK 与 Android ORT 的构建依赖见 [hybrid/build.ps1](../../../../hybrid/build.ps1)；不要把 host SDK 版本、编译器版本和设备 runtime 版本混为一谈。
- **切口如何选中**：[Android CPU profile 和整句消融](../../../../experiments/README.md) 指向生成器残差卷积。早期 270 节点末段需要约 4.68 MB 逻辑 I/O 且固定音色；连续 973 节点方案把上采样、六组残差块、两路噪声支路和动态音色 FC 放进一个 DLA。固定句同轮 p50 为 CPU **951.0 ms**、末段 **756.1 ms**、连续生成器 **471.3 ms**。再加可用的 ALBERT DLA 虽到 **441.9 ms**，却变成两次调用，整句 SNR **21.84 dB**，未纳入默认。按 [vocoder README](../../../../vocoder/README.md) 与 [编译记录](../../../../vocoder/fused-fold/compile.log) 重建，而不是按节点列表位置机械切图。

## 2. 让不兼容的算子留在同一个归档

- **Snake 中的 48 个 Sin**：原生 `SIN` 与使用 `FLOOR` 的缩周期都被 NP7 拒绝。因该处只消费平方，折叠到 `[0,π/2]` 后近似 `|sin|`，再平方。冻结有效域，分别检查越域和真机整句误差；不要把近似外推给激励或相位支路的其他 Sin。此版用折叠＋低阶多项式，**不是查表**。[实现、负例及有效域](../../../../vocoder/README.md#2-让-sin-和-stride6-卷积留在-npu-内)
- **stride=6 卷积**：先按原图补零，再把每组六个相邻时间样本移到通道轴，重排权重后改为 `K=2, stride=1` 的等价卷积。验证相位、边缘和重排顺序，不只看形状。[生成器导出器](../../../../vocoder/build_late.py)
- **频域两端**：输入 STFT 保留原 ORT 核，在 CPU 侧按帧并行，用 NEON 整理实虚部；替换为普通 DFT 卷积的旧实验虽输出有限、等长，波形误差却过大。输出端仅 65 档把 iSTFT/overlap-add 的另外 45 个节点并入，覆盖从 973 增至 **1,018/2,463** 个原图节点。逻辑输入＋输出 **1,676,140 → 1,145,652 B**；发布 ABBA 的 p50 **446.8 → 448.1 ms**，选它是为了少搬数据，不是稳定提速。[输入 STFT 实验](../../../../cpuopt/README.md) · [输出 iSTFT 和四档消融](../../../../waveopt/README.md)
- **精度**：生成器做到了严格 INT8，但四条留出全部削波；在发布 PCM 接口只量化 6 个音色 FC 也有留出低于 35 dB，且 p50 未改善。不要把带 Q/DQ 的整图标作严格整数执行，不要只按单句加速替换高精度档。[量化决策](../../../../quant/README.md)

## 3. 固定 DLA 的形状，保留模型的动态语义

实际帧数为 `d`，选中容量为 `D`。DLA 输入是三路本句张量和宿主生成的时间掩码/归一化比值：`[1,512,2D]`、`[1,22,120D+1]`、`[1,128]`、`[1,140D+3]`。按通道补齐，邻域卷积前清零无效帧；AdaIN 仅统计有效时段。频谱输出 `[1,22,120D+1]`，65 档 PCM 输出 `[1,1,120D,5]`，裁至 `600d` 点。200 档 FP32 大端口的 eDPA Cast＋Relayout 失败后，只改该档物理端口为 FP16，公开 ONNX ABI 不变。[端口与掩码](../../../../vocoder/README.md#3-一个-dla-支持一个时长区间) · [打包定义](../../../../hybrid/package_config.py)

ORT `If` 按真实时长和对齐关系选档。C++ 自定义节点通过 [NeuronSession](../../../../device/neuron_session.cpp) 检查端口字节、绑定缓冲区，同步调用一次 `NeuronRuntimeV2_run`；DLA 首次命中加载，之后在同一 ORT session 复用。逻辑 I/O 字节不等于 DRAM 总线流量；应用调用次数不等于芯片执行步骤数。长句 `smart` 先跑时长探测，超时父句不渲染；子段重选音色行、重新估时，声学样本逐段完整拼接。[分段实现和边界证据](../../../../segmentation/README.md)

## 4. 复建与验收：以 65 档 PCM 为例

| 目标 | 入口与注意点 |
|---|---|
| 重建原谱生成器及四档 | [vocoder/README.md](../../../../vocoder/README.md#重建与验证) 已有完整命令。导出依赖用 [encoder/requirements.txt](../../../../encoder/requirements.txt)，不混装 Android 打包依赖；原导出器的档位目录固定，新试验使用隔离副本或未占用输出。 |
| 产出 PCM 候选 | [waveopt/build.py](../../../../waveopt/build.py) 从已校验的 65 档频谱 TFLite 导出，在独立目录编译并保留日志。编译成功不证明运行或波形通过。 |
| 隔离发布组合和候选 | [hybrid/package_config.py](../../../../hybrid/package_config.py) 的 `SMART_PCM` 指向 `waveopt/release65/wave.dla`，设备名为 `generator_65.dla`；`bucket` 的同名归档返回频谱，不能互换。只换同 ABI 65 档时，复用发布 `smart.onnx`、`kokora`、`libonnxruntime.so` 和其余三档，在独立设备目录换入候选。如果图要变，[segmentation/package.py](../../../../segmentation/package.py) 的 `--dest` 只重定向 ONNX；需要重编客户端时在隔离的项目副本运行 [hybrid/build.ps1](../../../../hybrid/build.ps1)，它固定写 `hybrid/build`。手动暂存匹配的图、客户端和四档，不用会覆盖活动目录和部署状态的 `synthesize.py --install` 做试验。 |
| 验证切口与真实路由 | 65 PCM 档的四个 FP32 输入合计 989,652 B，输出 156,000 B。先用真实中间张量跑设备，再在完整四档 `smart` 上核对实际选档、每段一次 NPU 和 `600d` 样本。短留出默认可能路由到 32 档，测试 65 PCM 精度时用独立强制 65 图；再回到四档图做路由回归。 |
| 核对声音与端到端耗时 | [waveopt/check_holdout.py](../../../../waveopt/check_holdout.py) 读取结果目录已采集的 `phone.jsonl` 和原始 `.f32`，不负责上板或测时。[waveopt/benchmark.py](../../../../waveopt/benchmark.py) 是频谱对 PCM 的交错比较；同 PCM ABI 的候选参考 [Split6 隔离测试](../../../../quant/generator/split6/board_compare.py)，勿原样运行其固定候选路径。[segmentation/benchmark.py](../../../../segmentation/benchmark.py) 对比已安装 `smart` 和原图 CPU，不是自动安装候选的脚本。 |

已具备频谱 TFLite 与授权的编译环境时，可以先只生成候选，不触碰发布归档：

~~~powershell
$trial = "experiments/npu-candidates/pcm65-$(Get-Date -Format yyyyMMdd-HHmmss)-$PID"
if (Test-Path -LiteralPath $trial) { throw "Candidate directory already exists: $trial" }
New-Item -ItemType Directory -Force $trial | Out-Null
encoder/.venv/Scripts/python.exe -X utf8 waveopt/build.py 65 vocoder/bucket-fold/late.tflite "$trial/wave.tflite"
if ($LASTEXITCODE) { throw 'PCM TFLite export failed' }
wsl -d Ubuntu-22.04 --exec bash -lc 'set -eo pipefail; cd /mnt/d/kokora; bash device/compile_dla.sh "$1/wave.tflite" "$1/wave.dla" --relax-fp32 2>&1 | tee "$1/compile.log"' -- "$trial"
if ($LASTEXITCODE) { throw 'NCC compilation failed' }
~~~

上板前明确候选的收益目标（缩短延迟或减少边界字节）和验收条件。对同一手机、输入、线程和绑核交错跑 A/B，保留预热记录但不混入热 p50/p95；用原 CPU 波形校验 SNR，用发布候选做性能对照。Split6 的 3% 改善门槛是该实验预设，不是所有 NPU 改动的固定规则。 `ms` 包含该段实际推理及首次 DLA 建立；`npu_ms` 只计 Neuron 同步 run，不含首次 DLA 加载。需要比较首句 wall-clock 时统一模型读取条件和计时终点。[热/冷计时口径](../../../../experiments/android-three-backends/README.md)

## 5. 现成证据与复测边界

- 发布版对原图 CPU，四句热 p50 加速 **1.57–2.14×**，等长语音 SNR **41.77–42.90 dB**。参考为同一 Android 设备；[原始 ABBA](../../../../experiments/smart-cpu-abba/summary.json) 不与 WSL 结果配对计算加速比。
- 200 帧整句一次 NPU；201 帧与超过 510 个内容符号的用例验证重新估时与拼接，`npu_runs` 和只跑 CPU 的 `duration_only_runs` 分开统计。分段导致韵律或音频长度不同，只比较完整合成耗时与覆盖率。[路由与 PCM 检查](../../../../segmentation/evidence/checks.json)
- 真实双音色中英对话 **15.045 秒**，4 个最终段、4 次 NPU 调用；Titan_1 的模型启动到最后一轮写完为 **6.720 秒**，不包含文本前端和主机 WAV 拼接。[输入、时序与音频](../../../../experiments/android-dialogue-15s/README.md)
