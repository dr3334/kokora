# Kokoro NPU 优化记录

> 本文保存方案阶段的历史依据。现有 P0–P5 编号、代码与 2026-12-06 真机实测见 [增量优化结果](docs/p0-p5-results.md)。

基线设备：Titan 1（MT6897，`ro.hardware=mt8792`，Android API 36） · 证据核查：2026-12-06

**先减少首句等待，再减少每句推理开销。** 当前默认 `smart` 是生成器上 NPU、Transformer 在 CPU；每段最多 5 秒，正常路径每段一次 NPU。以当前 `smart` 为性能对照、同机原始 FP32 ONNX 为音质参考。保留 `bucket` 的超界整句 CPU 路径，以及原有的单次 CLI 用法。

| 优先级 | 优化点 | 现在的状态 |
|---|---|---|
| **P0** | 缩短首句：拆启动阶段、复用会话、比较离线优化图 | ORT 构造是已测的最大启动开销；新方案未实测 |
| **P1** | 常驻推理：按实际帧长调桶，减少 CPU→NPU 输入整理 | 四档和接口字节已核对；新桶、缓冲方案未实测 |
| **P2** | 融合剩余 CPU 热点：先试声学 decoder 末块 | CPU 热点已定位；融合候选未实测 |
| **P3** | Transformer 双分区和 INT8：保留实验，不改默认 | 已实测：现有候选没过整句音质线 |

**执行入口：先做 P0 的分段打点和复用 A/B。不同时改桶、切图或量化。** 每个候选单独记录输入、构建、逐次时延、PCM 校验和采纳结论；保留原部署作为回退。附录给出实际端口、复现命令和日志。

## P0｜首句：先避免重复建会话，再缩短单次构造

**现状（实测）**：d=26 的历史新进程 wall-clock 中位数为 **2.14 s**，其中 ORT 会话构造 **1.55 s**。d=65 单条 ORT trace 中，模型加载约 **276 ms**，会话初始化约 **1,147 ms**；后者不等于单独的图优化开销。现 CLI 已能在同一进程复用 ORT 会话和已命中的 DLA；每句新起 CLI 则不能复用。首档的 runtime 创建和端口查询包含在首句合成里，却不在 `npu_ms` 里。详见附录 C.1。

**怎么改（方案未实测）**

1. **先打点。** 在 [hybrid/kokora.cc](hybrid/kokora.cc) 分别记录请求开始、`Ort::Env`、读音色与准备输入、`Ort::Session` 创建、PCM 可读和输出写完；用现有 ORT profile 将会话阶段分为读取模型与初始化。在 [hybrid/neuron_op.h](hybrid/neuron_op.h) 和 [device/neuron_session.cpp](device/neuron_session.cpp) 分开记录首次命中 DLA 的 `dlopen`/符号解析、`NeuronRuntimeV2_create`、端口查询和首次/重复同步 run。每条带 d、档位、是否首次命中；用单调时钟。同步 run 不是 NPU 纯核时。
2. **先用现有入口验证复用。** 比较「每句新进程」与「同进程 `@jobs.tsv` 多句」；如果实际调用端一直重启 CLI，再让该调用端走可复用会话的路径，保留原单次入口。DLA 仍按需装载。只有首音确有受益、且内存及启动资源可接受，再试后台准备 ORT 或预热最常命中的一档；不在首启加载四档。
3. **若真正的首请求仍受建会话拖累，再验证离线优化。** 用同 MT6897、同 arm64 ORT 版本与自定义算子域生成 `SetOptimizedModelFilePath` 候选。分开比较现状 `ORT_ENABLE_ALL`、原图关闭优化（只用于归因）、离线优化图且不重复优化三个条件。用耗时分段决定先处理图转换/内核初始化，还是模型 I/O。不直接替换发布模型。兼容条件见 [ORT 离线优化文档](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)。

**怎么验证**：d=26、65 各测新进程无预热；同进程再做同档复用与首次换档，分别报告「进程冷」「会话已建但档冷」「常驻热」。每条件每句起步 **30 次**，交错运行，回归计时关闭 profiling。冷启动候选目标为同一冷启动场景下**首 PCM 可消费时间 p50 改善 ≥20%、p95 不回退**；不能拿已预热的请求与真正冷启动比较来声称达标。同图仅改变生命周期时核对 PCM 逐值一致；离线图还需过四档和回退回归。附报峰值/驻留 PSS，预热不能只把成本移到未计时阶段。当前 CLI 无流式播放，`time -p` 是进程到退出，不当作首包或播放时延；设备重启、安装后首用和 APK 首音均未实测。

## P1｜常驻推理：按实际 d 调桶，减少输入整理

**现状（实测／代码核对）**：`smart` 按预测声学帧数 d 选最小可容纳档 D（32/65/128/200），不是按 token 数 L。d=66 会进入 128 档，**容量比 1.94×，不是延迟倍数**。65 档已改为直接返回 PCM，接口总量从 1,676,140 B 降到 1,145,652 B，但未见稳定的额外整句提速。65 档现在最大输入是 STFT 幅相 `[1,22,7801]`；200 档才有显式 FP16 端口转换。当前 Neuron Runtime 用普通 host buffer，接口字节数不等于 DMA 或 DRAM 流量。

**怎么改（方案未实测）**

1. 在 [hybrid/package_config.py](hybrid/package_config.py) 的现有档位上先采集代表输入的 d、命中 D 和档冷/热。只有在实际高频区存在明显 padding 浪费时，才加**一个**实验桶；对照原四档，不根据单个 d=66 样例决定永久档。保留真实有效区掩码、AdaIN 样本计数及裁切逻辑。
2. 另做一次独立 A/B：在 [hybrid/bucket.py](hybrid/bucket.py) 和 [hybrid/neuron_op.h](hybrid/neuron_op.h) 对现有 `Pad →（必要时 Cast）→ NeuronRun → Slice` 分段计时。先测 65 档幅相输入的补零/复制；若确认有开销，再试让 CPU 直接写入符合**已编译 ABI**的连续 padded buffer，必要时以 200 档单独比较合并 Pad/Cast。不要把 PCM 输出改回频谱，也不要把共享 FD 当作第一步；若确需试共享缓冲，先验证 SDK 支持、对齐、生命周期、缓存同步与实际重排。

**怎么验证**：用 d=26/65/92/146 与 **32/33、65/66、128/129、200/201** 附近用例，记录分档、接口 B、CPU 准备时间、同步 run、首次装档、整句热 p50/p95 和 PSS。缓冲路径须逐项核对端口字节、有效区、dtype、样点数和 SNR；单纯移除一份等价复制时优先要求逐值一致。仅在高频输入有足够整句收益、p95 不回退且新增桶的存储/装档/PSS 成本可接受时保留。没有测到稳定收益就维持原四档和缓冲路径。

## P2｜CPU 热点：试将声学 decoder 末块并入生成器

**现状（实测）**：d=65 单条热 trace 里，`/decoder/decoder/decode*` 节点事件合计约 **30.4 ms**，`ParallelStft20` 约 **18.4 ms**。前向 STFT 已用 CPU 条带并行和 NEON 优化；历史独立 NPU DFT 让实虚双零引发 NaN，不能直接采用。ALBERT 和独立 text encoder 都在 CPU，但不是同一子图；duration/prosody 和 alignment 依赖实际时长，不能用固定 L 推出静态帧长。按模块的图边界和负例见附录 A.3。

**怎么改（方案未实测）**：先用 **65 档 PCM** 做一个实验归档，从生成器输入 0 向上追实际 producer/consumer，尝试把最后一个可连续迁移的声学卷积块并入现有 DLA。保留 CPU 激励/STFT、时长预测、分段门和对齐；若末块还有别的 CPU 消费者，先记清新增/保留的边界，不能只删生成器这条边。比较新端口与现有 `[1,512,2D]`，新切法若需要第二次 NPU 提交或明显增大 CPU↔NPU 激活，则不作为默认候选。text encoder、duration/prosody、alignment 继续在 CPU；仅当长句 trace 显示明确热点，分别验证 F0/噪声卷积连续子段或等价的 CPU 区间索引/gather，不逐算子跨设备。

**怎么验证**：同一批实际 d≤65 的句子做现有 65 PCM 与候选 ABBA，包含 d=65、短输入和留出音色。对照 CPU 节省、同步 NPU run 变化、首次装档、接口字节、整句 p50/p95；候选仍须一次提交，实际样点数与时长不变、SNR 达线。先验证 65 档，有稳定收益再评估其他档。不要因为多了几个 MDLA 节点就推广全档。

## P3｜保留实验：Transformer 双分区与 INT8 暂不进入默认

**Transformer 双分区**

- **现状（实测）**：L16 单独上板相对 L2 约 0.75%，参考句时长一致；但对同一整句，加入 Transformer 的双分区把 p50 从 **471.3 降到 441.9 ms**，SNR 却从 **43.43 降到 21.84 dB**，低于发布门槛。
- **怎么改（定位方案未实测）**：重开时用同输入和音色比较 CPU、仅 ALBERT、仅生成器、双分区；逐级对比 ALBERT 输出、逐 token 时长、F0/噪声、STFT 幅相。不能在比较时丢掉候选导致的时长变化；只对同长可对齐样本计算波形 SNR。先定位误差传递，再讨论扩展 L 和真实 padding mask。
- **怎么验证**：单独 DLA 数值通过之后，仍须逐句通过整句音质与时长；端到端热收益必须覆盖第二次提交及首档成本。若保持每段一次提交的默认约束无法满足，就留在实验路径。

**INT8 / 混精**

- **现状（实测）**：65 档全 INT8 的一次整句 p50 **482.4→299.0 ms**，四条留出全削波。发布 PCM 接口的 6-FC 混精候选 6 句有 2 句低于 35 dB、p50 **472.53→479.26 ms**。官方整图 q8 在手机 CPU 的同句也慢于 FP32。维持 32/65/128 档的 FP32 与 200 档的 FP16 **物理 I/O**。
- **怎么改（下一候选未实测）**：保留归一化/倒数平方根、敏感残差和频域相位高精度。仅在找到确切热点后尝试局部线性层，分开校准、开发和留出集，覆盖音色、语速及长度，逐端口确认量化尺度、零点、实际执行核和转换次数。
- **怎么验证**：先看每条留出的原始 FP32 波形、削波和时长；不过即停止，不用单句速度掩盖问题。过了再按整句 p50/p95 验收。用目标 SDK 编译计划区分 MDLA、eDPA 和可能的 NVM/CPU，不以 Q/DQ 节点或文件体积代替实测。

## 共用验收与停止条件

- **热性能**：Titan 1、同输入/音色行/语速/ORT/亲和性/线程数，性能测量关闭 profiling，热 ABBA 每条件每句建议至少 30 个有效样本。对代表档的候选筛选线：**整句热 p50 改善 ≥5%、p95 不回退、无新增应用提交**；同时报告 RTF（推理耗时 / 输出音频时长）、逻辑接口 B 与 PSS。20%/5% 是后续筛选目标，不是实测或上线 SLA。
- **音质和行为**：不分段的同句与 CPU FP32 参考比未裁剪 PCM，逐句 SNR **≥35 dB**、样点数相同、全有限；参考不削波时不新增削波。改文本侧还要核对逐 token 时长。覆盖边界容量、未见音色/语速、200/201、>510 内容符号和 `bucket` 超界 CPU 回退。分段句不硬做整句 SNR：逐段核对音素无丢重、每段 ≤5.000 s、拼接样点等于各段之和，抽听断点和韵律。
- **交付**：候选部署隔离，保留旧 ONNX 与对应 DLA，65 PCM/频谱 ABI 不混用。记录三种明确结果：**可采用 / 不采用（写原因） / 未验证（写依赖）**。本轮仅整理记录，未实施上述变更或重新测性能。

## 附录 A｜当前模型、分区与物理端口

### A.1 实图与调度

[原权重来源清单](models/kokoro-v1.0/sources.json)：ModelScope 的 Kokoro-82M v1.0，模型修订 `342bdb72ac003fa6ea7de2526a2bcece78cd6575`。本次读到原 ONNX 为 IR 9 / opset 20、2,463 节点、554 个 initializer。模型接口：`input_ids INT64[1,L]`、`style FP32[1,256]`、`speed FP32[1]` → `waveform FP32[1,S]`（24 kHz，单声道）。`L` 包含两个首尾标记；`d` 是预测的音素时长之和（40 声学帧/s），`S=600d`。**固定 L 不等于固定 d**。smart 图另向宿主返回 `token_durations`（INT64 向量）。

| 路径 | 实际执行 |
|---|---|
| `encoder` / `encoder-hybrid.onnx` | 可选实验。设备原生 CLI 只在 L=16 选择此图，一次 NPU 调用执行 ALBERT 与末端投影；其余长度走 CPU。L=14 有独立 DLA 和上板记录，未接入该调度。 |
| `both` / `both.onnx` | 可选双分区实验。L=16 选择 ALBERT + 定长生成器候选，生成器还有自己的运行条件；固定基准句实测两次提交。 |
| **`smart` / `smart.onnx`** | 默认。ALBERT、独立 text encoder、duration/prosody、alignment、声学 decoder、激励与前向 STFT 在 CPU；生成器主干上 NPU。65 档在同一 DLA 内重建波形；32、128、200 档返频谱，iSTFT 在 CPU。超限父句先只估时，再按语言边界切分并对子段重新估时，最终每段一次 NPU。 |
| `bucket` / `bucket.onnx` | 四档均返频谱；超过 d=200 且仍在 tokenizer 上限内时保留全句 CPU 路径，不改变断句。它与 `smart` 的 65 档归档不能互换。 |

证据：[原生 CLI 调度](hybrid/kokora.cc) · [Transformer 切图](hybrid/partition.py) · [发布档映射](hybrid/package_config.py) · [智能分段组图](segmentation/package.py) · [200/201 帧及超长输入回归](segmentation/evidence/checks.json)。2026-12-06 核查读取了已生成的四种 ONNX；`smart` 只含四个互斥的生成器自定义节点，没有 ALBERT 自定义节点。

### A.2 声码器归档 ABI

下列是 API 物理端口顺序；内部布局不等于 API 布局。取最小可容纳的 `D≥d`，宿主按通道右补零；有偏置的层会重新产生无效值，所以邻域计算前清掩码，AdaIN 统计只用有效帧。只补零再裁剪的旧负例，波形相对 L2 曾达 39.87%，不能省掉掩码。

| 端口 | 张量名或语义 | 形状（编译容量 D） |
|---|---|---|
| 输入 0 | `/decoder/decoder/decode.3/Div_4_output_0`，声学特征 | `[1,512,2D]` |
| 输入 1 | `/decoder/decoder/generator/Concat_3_output_0`，激励 STFT 幅相 | `[1,22,120D+1]` |
| 输入 2 | `/decoder/Slice_output_0`，解码器音色半向量 | `[1,128]` |
| 输入 3 | `bucket_info`，两项有效区均值校正因子及长度为 `20D`、`120D+1` 的前缀掩码 | `[1,140D+3]` |
| 输出 0 | 频谱：`/decoder/decoder/generator/conv_post/Conv_output_0`；65 PCM 另有物理 ABI | 频谱 `[1,22,120D+1]`；smart 的 D=65 为 `[1,1,7800,5]`，展开后裁到 `600d` 点 |

| smart 容量 D | 物理 I/O | 归档源目录 | 实际 API 输入＋输出 |
|---:|---|---|---:|
| 32 | FP32，频谱 | [vocoder/bucket32-fold](vocoder/bucket32-fold/reference.json) | 825,532 B |
| 65 | FP32，PCM | [waveopt/release65](waveopt/release65/compile.log) | 1,145,652 B |
| 128 | FP32，频谱 | [vocoder/bucket128-fold](vocoder/bucket128-fold/reference.json) | 3,300,028 B |
| 200 | FP16，频谱 | [vocoder/bucket200-fold-fp16io](vocoder/bucket200-fold-fp16io/reference.json) | 2,577,950 B |

如 D=65，四个输入是 `[1,512,130]`、`[1,22,7801]`、`[1,128]`、`[1,9103]`；旧频谱输出 686,488 B，现 PCM 输出 156,000 B，总交换量少 31.6%。65 档增加 45 个原图尾部节点，整体时延两轮未见稳定进一步改善；其他三档全融合实测反而更慢，维持现状。200 档的 FP32 端口候选败在 eDPA 的 Cast+Relayout（`1×1×22×24001`）；使用显式 FP16 物理端口后编译通过，宿主执行 Cast，模型公开 dtype 不变。[65 档波形重建与四档 ABBA](waveopt/README.md) · [200 档 FP32 失败计划](vocoder/bucket200-fold/compile.log)

### A.3 剩余 CPU 模块与已知负例

| 剩余 CPU 模块| 真实图与测量 | 优化判断 |
|---|---|---|
| PL-BERT + text encoder | 两条路径不同；`/encoder/bert*` 节点事件合计约 21.3 ms（按前缀，非全前端）；独立 text encoder 含卷积、`/encoder/text_encoder/lstm/LSTM`。 | 短句不值得为 text encoder 单独新开 DLA。PL-BERT 仅保留定长实验，先查双分区 SNR 下降来自哪个中间张量或时长/相位变化。 |
| Duration / prosody | 原图共有 6 个 LSTM，涉及 text encoder、predictor（含时长）与共享 `/encoder/shared/LSTM`；还有 F0/噪声预测卷积。时长是 sigmoid→sum→除 speed→round/clip。 | 时长与分段门先留 CPU。若长句 F0/noise 成为热点，再尝试固定 d 的连续卷积子段；不按算子逐个提交。保留输入/输出和音色、逐 token 时长、F0/噪声的对照。 |
| Alignment / 长度展开 | `Range`、`CumSum` 等依赖实际 token 时长。原图 encoder→decoder 三条数据边为 `[1,512,d]`、两个 `[1,2d]`，均 FP32；d=65 合计 134,160 B，另有共享 style。 | 不因 L 静态就迁移。若 profile 证实稠密展开是瓶颈，先在 CPU 做索引区间/直接 gather 的等价验证；确认每帧归属、边界 token 和两支展开逐值一致后再谈融合。 |
| 声学 decoder / 前向 STFT | `/decoder/decoder/decode*` 事件合计约 30.4 ms；`ParallelStft20` 约 18.4 ms，为该次最大单个 CPU 节点。 | 下一切口优先试相邻声学卷积与现有生成器融合，但前向 STFT 是另一条 CPU 依赖，需比较新边界和重算成本。已有并行 STFT+NEON 在 d=65 让整句 p50 **471.96→453.48 ms**、波形逐位相同。 |
| 激励 / 剩余 iSTFT | CPU 仍有激励 Sin、相位路径，32/128/200 有 CPU 尾部。将前向 DFT 单独放 NPU 曾使实虚同时为零的点出现，导致原 `atan(im/re)` 产生 NaN，整句 39,000 点均非有限。 | 不上独立 STFT DLA，也不全局替换 Sin。若再试融合，先测双零、相位、静音、短句边界与留出语音；65 档 PCM 保留，其他档有稳定整句收益才更换。 |

节点归因和负例：[原图及边界说明](baseline/README.md) · [CPU STFT 真机优化](cpuopt/README.md) · [PCM 融合](waveopt/README.md)。时长门只在超时父段跳过渲染；复用 ORT 的多个 CLI 请求仍需要同一原生进程，反复从 PowerShell 各起一次 CLI 并不常驻。

## 附录 B｜已核对的迁移步骤与复现命令

### B.1 Transformer 技术路线：固定 L 的 PL-BERT 实验

1. [encoder/build.py](encoder/build.py) 按 ONNX 依赖读取实际 initializer，把 FC 权重转成 `[out,in]`，保持 12 层权重共享、双向注意力和原 tanh-GELU。投影为 128→768、768→512；12 头、每头 64，FFN 2048。只支持导出定长全有效输入；[验证脚本](encoder/validate.py) 检查原图的 bias/mask 全零，不能把别的 L 补零后直接套用。
2. **物理端口**：输入 `/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0`，FP32 `[1,16,128]`（8,192 B）；输出 `/encoder/bert_encoder/Add_output_0`，FP32 `[1,16,512]`（32,768 B）。都是连续小端张量。词嵌入及入口 LayerNorm、投影之后的时长/声学计算不在这个 DLA。
3. **先过数值，再看速度。** 初版第 11 层 FFN 残差中心化后的 −257.95255 平方约 66,539.52，高于 FP16 最大有限值 65,504；局部相对 L2 为 17.13%。保持 epsilon 的实数等价实现：令 `z=(x−mean)/8`，改用 `z/sqrt(mean(z²)+ε/64)` 后再施仿射；Q、K 分别乘 `64^(-1/4)`，GELU 重排乘法以避免先算立方。提高编译精度选项的旧对照没有修正该溢出。[定位记录](encoder/artifacts/overflow_diagnosis.json)
4. **实机结果分层看。** 归档计划为 eDPA 转换 → MDLA 5.0 主体；外部 FP32 不意味着中间算术 FP32。[既有 L16 真机日志](device/observed/albert_stable_l16.metrics.json) 中，输出相对 L2 **0.750%**、余弦 **0.999976**，局部热 p50 **8.55 ms**，参考句 16 个时长值逐值一致。但同轮完整句中，单生成器 **471.3 ms / 43.43 dB**，双分区 **441.9 ms / 21.84 dB**，不满足 35 dB 发布门槛。不能据一条局部通过样例认定 Transformer 可替换默认 CPU 路径。[执行计划](encoder/artifacts/albert_stable_l16.compile.log) · [时长检查](encoder/artifacts/durations.json) · [整句对照](experiments/abba/summary.json)

### B.2 声码器技术路线：融合生成器并保持一次提交

[vocoder/build_late.py](vocoder/build_late.py) 从 `conv_post` 反向按依赖取子图，下移切口会形成大激活。早期只放末级 270 节点，逻辑接口 **4,680,600 B**、热整句 **756.1 ms**；一次融合上采样、六组残差、两路噪声及动态音色 FC 共 973 个原图节点后，定长版 **1,639,728 B / 471.3 ms**，同轮纯 CPU **951.0 ms**。不把 Snake 的每个 Sin 单独切回 CPU：目标编译器拒绝原生 SIN、也拒绝使用 FLOOR 的候选；只对最终用到 `sin²` 的 48 处 Snake 做有界反射和多项式近似。把 K=12、stride=6 的噪声卷积按 6 样本折入通道，重排原权重成为 K=2、stride=1。历史尝试与负例见[生成器记录](vocoder/README.md)。

### B.3 导出、编译、验证与部署

实际环境：WSL Ubuntu 22.04、NeuroPilot 7 SDK 包 `7.0.8-build20240807`、host `ncc-tflite 7.3.15`、`mdla5.0`；Android 构建脚本使用 NDK 28.1.13356709、arm64 ORT 1.24.3 与 SDK 的 `mt6897/include`，运行使用设备 `/vendor/lib64/libneuron_runtime.7.so`。下列命令来自现有脚本；先按[原图夹具](baseline/README.md)和[导出环境](vocoder/README.md)准备依赖。命令在 `D:\kokora` 下执行；L16 对照写到独立目录。生成器命令会重建项目内产物，实验改动请在工作副本中执行；`--install` 只在确认可以更新对应部署时使用。

~~~powershell
# ALBERT 实验：FP32 ONNX -> 固定 L TFLite -> 语义对照 -> DLA
$exp = 'D:/kokora/encoder/local-l16'
$enc = '.\encoder\.venv\Scripts\python.exe'
& $enc -B encoder/build.py --length 16 --out "$exp/albert_stable_l16.tflite"
& $enc -B encoder/validate.py --tflite "$exp/albert_stable_l16.tflite" --dir $exp
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/encoder/compile.sh /mnt/d/kokora/encoder/local-l16/albert_stable_l16
.\device\build.ps1
~~~

在设备独立临时目录推送 `device/bin/dla_run`、新 `albert_stable_l16.dla` 与 `input.f32`，执行 `chmod 700 dla_run` 和 `taskset f0 ./dla_run albert_stable_l16.dla 2 5 input.f32 output.f32`。保留 stdout；拉回输出后用 `device/compare_f32.py` 比原图 `reference.f32`，再用 [check_duration.py](encoder/check_duration.py) 校验时长。该 runner 预热 2 次、计时 5 次；它量的是独立 DLA，不是整句。

**2026-12-06 真机复核：重新导出并编译 L16。** 桌面原句/内部 token 倒序的相对 L2 分别为 **5.07×10⁻⁶ / 6.13×10⁻⁶**；新归档同样为 eDPA → MDLA，Titan 1 的 8,192 个输出全部有限，相对 L2 **0.750%**、余弦 **0.999976**，将新归档输出接回原时长分支时，16 个时长值仍逐值相同。新归档的 5 次独立同步调用 p50 **17.18 ms**（加载 **34.03 ms**）；与旧记录测量时段不同，不作性能回归比较。若要接入 ORT 对照，按 [hybrid/README.md](hybrid/README.md) 用 `partition.py` 生成 `encoder-hybrid.onnx` 或组装 `both`，归档在设备端命名为 `encoder.dla`。

~~~powershell
# 生成器：给出默认 65 档的完整命令；其余三档见 vocoder/README.md
& $enc -B vocoder/build_late.py --scope bucket --sin fold
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh /mnt/d/kokora/vocoder/bucket-fold/late.tflite /mnt/d/kokora/vocoder/bucket-fold/late.dla --relax-fp32
& $enc -B -X utf8 waveopt/build.py 65 vocoder/bucket-fold/late.tflite waveopt/release65/wave.tflite
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh /mnt/d/kokora/waveopt/release65/wave.tflite /mnt/d/kokora/waveopt/release65/wave.dla --relax-fp32

# 四档都齐备后组装；已部署同版本时只需最后一行，不带 --install
$py = '.\.venv\Scripts\python.exe'
& $py -B hybrid/package.py
& $py -B segmentation/package.py
.\hybrid\build.ps1
& $py -B -X utf8 hybrid/synthesize.py --output hello.wav
~~~

首次或显式更新时，在最后一行加 `--install`。入口接受 **Kokoro 音素**，不是原始文本。打包后重测可用 `& $py -B -X utf8 segmentation/benchmark.py --dest experiments/new-smart-cpu-abba`；该脚本复用当前部署，另推原 CPU 模型到临时目录，采集 ABBA 和原始 FP32 音频。

[编译包装](device/compile_dla.sh)固定使用 `--arch=mdla5.0 --show-exec-plan --show-memory-summary`；浮点实验传实际使用的 `--relax-fp32`。配置根由 `NEURON_SDK_HOST` 覆盖，encoder 脚本对应 `NP7_HOST`。部署时，`org.kokora.neuron` 自定义算子校验 shape；首次命中该档才 `dlopen` / `NeuronRuntimeV2_create`，实际查询输入输出数量和字节数，之后用普通内存 `IOBuffer(fd=-1)` 同步运行同一个 session，直接写 ORT 输出。应用没有中间张量文件或 ADB 中转；不据此推断 eDPA 无重排、DMA 零拷贝或芯片流量为表中数值。[运行时封装](device/neuron_session.cpp) · [ORT 自定义算子](hybrid/neuron_op.h) · [MediaTek 编译与设备验证说明](https://developer.mediatek.com/ai/64254ccbf55b040d6989a99a.html)

### B.4 Android profiling 与计时入口

现有可执行的 trace 入口：在含已部署 `kokora`、`smart.onnx`、归档和 ORT so 的 Android 测试目录，准备 `waveopt/inputs/d65` 与 `af_heart.bin`，运行：

~~~sh
KOKORO_PROFILE=1 KOKORA_VOICE=./af_heart.bin LD_LIBRARY_PATH=. \
  taskset f0 ./kokora smart d65 out.f32 1 1 4
~~~

取最后一行 JSON 的 `profile` 文件名后拉回，用 `model_loading_uri`、`session_initialization`、第一次及最后一次 `model_run` 归因。使用隔离测试目录可用软链接复用已部署文件；正式测单句 wall-clock 时用 `time -p`、`1 0 4`，不打开 profiling。ORT 同步调用事件既不是 NPU 纯核时，也不单独量到带宽。[ORT profiling](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html) · [ORT 离线图优化与兼容条件](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)

若以后接 APK，再用 [Android Macrobenchmark](https://developer.android.com/topic/performance/benchmarking/macrobenchmark-overview) 量 app 进程冷，用 [Perfetto ATrace](https://perfetto.dev/docs/data-sources/atrace) 关联各阶段和 CPU 调度；分别记录 UI 首帧、发起 TTS→首个 PCM 可消费、→首音实际播放、→整句完成。现 CLI 在完成合成后写文件，不能把以上 wall-clock 当作首包流式时延。

## 附录 C｜实测数据与日志索引

### C.1 历史首句和 ORT 分段 trace

[历史首句原始日志](experiments/android-three-backends/evidence/smart-cold.jsonl)：每种 d 三次**新进程**，原始 FP32 音频写完（设备 `time -p` 另含进程进入/退出）。非重启冷或清页缓存冷，不含安装、ADB 传输、文本前端或实际播放。各列分别取中位数，不用列间相减推导单项。

| 夹具 | 进程到退出 ms | ORT 构造 `init_ms` | 首轮合成 `ms` | 其中同步 `npu_ms` |
|---|---:|---:|---:|---:|
| d26 | 2,140 | 1,552 | 313 | 188 |
| d65 | 2,350 | 1,535 | 524 | 363 |
| d92 | 2,770 | 1,564 | 900 | 681 |
| d146 | 3,260 | 1,550 | 1,411 | 1,085 |

`init_ms` 计时包 `Ort::Session` 构造，不包含先前创建 `Ort::Env` 的时间；2026-12-06 的 d65 trace 的 `model_loading_uri=276.064 ms`、`session_initialization=1,147.461 ms`，后者不是单独的图优化事件。`npu_ms` 从 session 已创建后才开始，计同步调用；**首档 dlopen/create/端口查询落在首轮合成里，却不在 `npu_ms` 里**。单看这些列不能拆出 DLA 建档、第一次运行、I/O 和格式转换各花多少。

### C.2 热推理和真机复核

[历史发布 ABBA](experiments/smart-cpu-abba/summary.json) 每条件 6 个热样本，CPU 4–7、4 线程，不含启动或 ADB。d=26/65/92/146，CPU→smart 的 p50 分别为 **365.9→233.1 / 996.5→465.8 / 1,455.8→839.1 / 2,401.2→1,328.0 ms**，同句同长 SNR **42.00 / 42.90 / 42.17 / 41.77 dB**。长串分段后为 6.350 s，而 CPU 整句为 5.650 s；对这个用例看漏词、停顿、段边缘及完整性，不做强行对齐的逐样点 SNR。

**2026-12-06 真机复核。** 在已部署的 `smart` 上，用原有 d=26 / d=65 夹具各启动一次进程，每个进程连跑两遍、不预热。首轮分别 **301.383 / 501.471 ms**，同进程第二轮 **227.495 / 440.922 ms**；会话构造 **1,466.974 / 1,454.378 ms**。每轮恰好 1 次 NPU，末次 15,600 / 39,000 个有限样点，与已保存 `smart` 波形逐值相同。这里的两轮是一次冒烟复核，不是 p50/p95，也不能把首轮与第二轮之差全部归为 DLA load。

同日另取 d=65 一条有预热的 ORT trace，取最后一次 `model_run`（446.442 ms），排除嵌套 `If` 容器，避免与内部节点重复计时。以下是节点归因线索，不用单条 trace 代替关闭 profiling 后的延迟对照：

### C.3 源日志与验证边界

- **诊断与音质**：[Transformer 编译计划](encoder/artifacts/albert_stable_l16.compile.log) · [旧 L16 独立真机记录](device/observed/albert_stable_l16.metrics.json) · [单生成器/双分区整句 ABBA](experiments/abba/summary.json) · [量化记录](quant/README.md) · [发布 PCM 混精复测](quant/generator/split6/result.json)。
- **现有默认边界**：[CPU STFT 试验](cpuopt/README.md) · [65 PCM 与四档对照](waveopt/README.md) · [分段回归](segmentation/evidence/checks.json) · [MediaTek 编译与部署指南](https://developer.mediatek.com/ai/64254ccbf55b040d6989a99a.html) · [MediaTek 执行计划说明](https://developer.mediatek.com/ai/642fd80a4054c120c42632ae.html)。
- **已验证范围**：2026-12-06 检查过实际 ONNX、导出/组图/运行时代码、编译计划及历史日志，并在 Titan 1 重新编译与验证 L16、复核两条现有 `smart` 语音和 d65 ORT trace。没有重新构建并验收四档生成器，也没有更换已部署产物。
- **未验证**：P0 启动改造、P1 新档与缓冲、P2 新切口、P3 的下一候选；普通 APK 的 vendor runtime 访问、设备重启/安装后首用、播放延迟、能耗、其他 SoC/SDK 版本。
