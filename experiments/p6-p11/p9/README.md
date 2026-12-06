# P9｜四档边界与新桶取舍

**结论：静态 padding 确实有可测代价，D96 不替换默认。** 同样 d=66、一次 NPU 提交，D128→D96 整句热 p50 从 789.12 降到 621.50 ms（−21.24%）。但 PCM16 不再逐位一致，未满足无损验收。32/65/128/200 默认配置与已有真机部署均未改。

## 需求 spec

- 以 P0 已验收的 Titan 1、arm64 ORT 1.24.3 离线 smart 图和匹配 CLI 为对照；性能只认本轮 Titan 1 实测，历史音频只用于逐位回归。严禁更改既有部署和 32/65/128/200 默认路由。
- 32/33、65/66、128/129、200/201 帧各 30 个热样本；记录 p50、p95、进程峰值 RSS、温度、动态有效帧、物理端口 shape/dtype、提交次数、逻辑接口字节、音频时长、RTF 和音质。按真实 d 而非 token 数比较。
- 只有测到边界跳变且在同一句、同 d 的 A/B 中确认缩小静态桶的实际收益，才讨论新增档。整句热 p50 改善不足 5% 或 PCM 不逐位等于原发布图，不能代替默认路径；新档体积、加载与内存开销单列。

## 技术路线 spec

1. [bench.py](bench.py) 复用 P0 独立目录的模型、CLI、四 DLA 和边界夹具：新建单独设备目录，仅通过只读链接访问 P0 制品，写入自己的输出。固定 CPU 4–7、4 线程。倒序复测第二轮，每用例两轮各预热 2 次、取 15 次。电池温度为两端读数、峰值是设备进程 `time -v` 的 max RSS，不等同 PSS 或芯片内部内存。
2. 记录逐次设备输出、启动归因、ABI 逻辑字节及 shape。记录正式 `ms`（图执行，不含写盘）和 `npu_ms`（同步调用，含驱动/转换，非纯芯片核时间）。不启用 ORT 算子 profiling；启用原 CLI 的轻量归因以确定真实命中归档。原 FP32 ONNX 只用来生成同句音质对照，不把其单次音质输出当性能条件。
3. 完整 d≤200 的句子比较原 FP32 波形信噪比、饱和值、夹具和 P0 保存结果。d=201 是语义边界：父句只估时，分别记录每段实际 d、但不把分段合成时间或长度与单次 NPU 做线性外推；与原始未分段 CPU 若长度不等，不硬算 SNR。
4. [build_candidate.py](build_candidate.py) 只在基线测完后构建隔离新增档：48 对照原 65 档同样输出 PCM；96 对照 128 档的 FP32 频谱；160 对照 200 档的 FP16 频谱。不变更其他档接口、掩码与裁切。保存真实 TFLite、DLA、ONNX、NCC 日志、编译命令和校验值；由匹配 CLI 在设备上导出候选离线图。
5. [compare_candidate.py](compare_candidate.py) 用边界**同一**输入，先用 d32 建好共有的 ORT 会话并触发库加载，再执行目标档首次命中与同进程复用，30 对交错。将归档创建、端口查询、第一次同步执行与稳态分开；首次命中仍受系统页缓存状况影响，不称为设备重启冷。24 kHz 单声道对听 WAV 从原始 FP32 生成，不归一化。

## 操作

从 `D:\kokora` 运行。下列命令不发布候选；在独占设备测量窗口执行。

```powershell
.venv/Scripts/python.exe -B experiments/p6-p11/p9/bench.py --output experiments/p6-p11/p9/baseline
# 要求基线完成且证据支持后，才选一个容量；此处以 96 为例。
encoder/.venv/Scripts/python.exe -B experiments/p6-p11/p9/build_candidate.py 96 experiments/p6-p11/p9/baseline experiments/p6-p11/p9/d96
.venv/Scripts/python.exe -B experiments/p6-p11/p9/compare_candidate.py 96 experiments/p6-p11/p9/d96 experiments/p6-p11/p9/baseline experiments/p6-p11/p9/compare96
```

## 真机结果：现有四档

Titan 1 在 P0 匹配 CLI 与离线图下完成 **8×30 个正式热样本**。运行 CPU 4–7 四线程，两个时序方向，电池温度 30–33 °C。表中峰值为该条件两次进程的较高 max RSS。

| 实际 d / 物理档 | 整句热 p50 / p95（ms） | Neuron 同步 p50（ms） | 峰值 RSS（MiB） | 音频秒数 / RTF | 相对同机 CPU SNR | 同句试听：smart / 原 CPU |
|---|---:|---:|---:|---:|---:|---|
| 32 / 32 | 230.57 / 244.35 | 169.22 | 443.66 | 0.800 / 0.288 | 42.32 dB | [smart](baseline/smart-d32.wav) / [CPU](baseline/cpu-d32.wav) |
| 33 / 65 | 403.91 / 425.66 | 338.61 | 443.82 | 0.825 / 0.490 | 42.85 dB | [smart](baseline/smart-d33.wav) / [CPU](baseline/cpu-d33.wav) |
| 65 / 65 | 450.56 / 468.61 | 341.62 | 447.12 | 1.625 / 0.277 | 42.90 dB | [smart](baseline/smart-d65.wav) / [CPU](baseline/cpu-d65.wav) |
| 66 / 128 | 784.84 / 821.21 | 675.80 | 447.33 | 1.650 / 0.476 | 42.67 dB | [smart](baseline/smart-d66.wav) / [CPU](baseline/cpu-d66.wav) |
| 128 / 128 | 897.09 / 934.77 | 671.70 | 450.38 | 3.200 / 0.280 | 43.02 dB | [smart](baseline/smart-d128.wav) / [CPU](baseline/cpu-d128.wav) |
| 129 / 200 | 1,275.72 / 1,322.73 | 1,043.95 | 450.71 | 3.225 / 0.396 | 42.79 dB | [smart](baseline/smart-d129.wav) / [CPU](baseline/cpu-d129.wav) |
| 200 / 200 | 1,363.90 / 1,400.43 | 1,051.36 | 462.61 | 5.000 / 0.273 | 42.81 dB | [smart](baseline/smart-d200.wav) / [CPU](baseline/cpu-d200.wav) |
| 父句 201 → 147 + 106 / 200 + 128 | 2,190.59 / 2,217.18 | 1,722.16（两次合计） | 456.16 | 6.325 / 0.346 | 分段与未分段不同长 | [smart](baseline/smart-d201.wav) / [CPU](baseline/cpu-d201.wav) |

八条的 FP32 与 PCM16 都与 P0 已验收输出逐位一致；未发现 `abs(FP32 waveform) > 1`。详细 shape、各条件温度、RTF、质量和原始日志名见 [baseline/summary.json](baseline/summary.json)；输入见 [夹具清单](baseline/fixtures.json)，设备命令见 [commands.jsonl](baseline/commands.jsonl)，原模型、离线图、CLI 和四档 DLA 的 [SHA-256](baseline/checksums.json) 与设备一致。原值与音频都保存在 [baseline](baseline/)。

## 实验判断

**边界跳变和静态桶浪费值得处理，优先只试 D96。** d 从 65 到 66，整句热 p50 从 450.56 到 784.84 ms；而在**同一 D128** 中，从 d66 到 d128，实际有效帧增加约 94%，同步耗时 p50 仍是 675.80、671.70 ms。D200 内 d129 与 d200 的同步 p50 也只差约 7.4 ms。这证明同步推理成本在这些条件下主要随静态档分配，而不随实际有效帧缩小；但不同桶边界亦有不同输出格式或 dtype，不能把跨桶时间差全部归给 padding。d201 的跳变来自分段和两次提交，不是 padding。

用同一 d66 将 D128 缩为 D96，两者的物理 I/O 都是 FP32 频谱、CPU iSTFT 和同样一次提交，是较干净的控制。有效帧不变，静态容量 128→96（小 25%），padding 62→30 帧；收益由下方实测判断。没有业务 d 分布，不能为当前单句新增三个默认归档；D48/D160 未编译、未实测。

### D96 构建与编译（已完成；与真机性能分开）

- 原图还是 973 个生成器节点，保留掩码/音色，调整物理端口为 `[1,512,192]`、`[1,22,11521]`、`[1,128]`、`[1,13443]` → `[1,22,11521]`（FP32 频谱）。同一个 d66 的有效输入仍为 `[1,512,132]` 和 `[1,22,7921]`。端口合计从 D128 的 3,300,028 B 降到 D96 的 2,475,196 B，均由实际运行日志核对；这是逻辑接口量，不是总线流量。
- 本地 TFLite 与原 cut 有效数据相对 L2 为 0.000311。NP7 `ncc-tflite --arch=mdla5.0 ... --relax-fp32` 编出 **40,847,939 B** 归档，比保留四档增加约 38.96 MiB 磁盘成本。计划为四个 eDPA 步骤后一个 MDLA 5.0，不见 NVM；79M 是编译器静态估算，并非设备实测内存。
- [切点与 ABI](d96/bucket96-fold/reference.json) · [NCC 日志](d96/compile.log) · [构建命令](d96/commands.txt) · [SHA-256](d96/checksums.json) · [计算图](d96/smart.onnx) · [TFLite](d96/bucket96-fold/late.tflite) · [DLA](d96/generator_96.dla)。

### D96 同句上板 A/B（已实测，不通过无损验收）

实际执行同一 d=66、同一音色和语速的 30 个交错配对。每个新进程先运行共同的 D32，再测目标档第一次命中与两次后续调用；取末次作为热样本。电池温度 35–36 °C；不能把本表与较凉的四档主表混算加速比。每个条件都是一次提交、39,600 个样点、1.650 秒。

| 指标 | D128 原档 | D96 候选 |
|---|---:|---:|
| 整句热 p50 / p95（ms，n=30） | 789.12 / 820.82 | **621.50 / 646.73** |
| 其中 Neuron 同步 p50 / p95（ms） | 672.75 / 704.19 | 506.67 / 529.17 |
| 档冷、ORT 已建，整句 p50 / p95（ms，n=30） | 832.45 / 857.31 | 665.81 / 685.84 |
| 同一进程中「档冷 − 热」p50 / p95（ms） | 38.79 / 82.86 | 43.72 / 73.54 |
| 首次归档创建 p50 / p95（ms） | 35.92 / 38.91 | 33.86 / 36.37 |
| 进程峰值 RSS（KiB） | 458,856 | 460,348 |
| 热 RTF p50 | 0.478 | 0.377 |
| 相对原 FP32 CPU 的 SNR | 42.67 dB | 40.44 dB |
| 全幅溢出 / PCM16 饱和样点 | 0 / 0 | 0 / 0 |

同句同布局对照证实，把整个档从 128 帧缩到 96 帧主要节省同步调用时间；不能把总收益说成加载变快。D96 额外占用 **40,847,939 B** 归档和 **126,860 B** 离线图空间，本次最高进程 RSS **增加 1,492 KiB**。这些是应用进程/文件测量，不代表专用 NPU 的实际峰值 DRAM。

**音质否决点：** d66 的 PCM16 相对 P0 有 **19,112 / 39,600** 个样点不同，最大偏差 220 个整数计数；原 FP32 也不逐位相等。独立夹具 d92 为 2.300 秒，无削波，相对已保存同机 CPU SNR **43.33 dB**，仍有 **33,088 / 55,200** 个 PCM16 样点不同。未命中新桶的 d65、128、200、201 单次回归，物理路由和 PCM 都与 P0 相同（只作正确性验收）。因此 D96 只保留实测数据和实验归档；性能达到 5% 并不能免除逐位一致要求。

- [30 对详细统计、shape、温度与输出校验](compare96/summary.json) · [设备命令及原始日志](compare96/) · [候选离线图](d96/candidate-optimized.onnx) · [模型校验值](compare96/checksums.json)。
- 同句试听：d66 [原 D128](compare96/baseline.wav) / [D96](compare96/candidate.wav) / [原 CPU](baseline/cpu-d66.wav)；d92 [P0](compare96/p0-d92.wav) / [D96](compare96/holdout-d92.wav)。
