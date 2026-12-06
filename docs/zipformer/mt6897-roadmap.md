# Titan_1 / MT6897：Zipformer NPU 验证路线

**先固定小型中英流式 Transducer，再做同机对照。** 第一候选是「每个可解码 chunk 调用一次 MDLA encoder；CPU 保留采样、特征、decoder、joiner 和搜索」。固定形状、大块连续计算值得先试；RNN-T 的 decoder/joiner 则随发射 token 和搜索策略反复调用，过早拆到另一设备可能被提交与拷贝成本抵消。编码器是否占用最多 CPU 时间、能否完整留在 MDLA，均由步骤 2–3 决定。

现有 Kokoro 在 Titan_1 的 Android **原生 shell 进程**验证过 NP7 / `ncc-tflite --arch=mdla5.0` / `libneuron_runtime.7.so`。可复用 [编译脚本](../../device/compile_dla.sh)、[NeuronSession 和设备说明](../../device/README.md)及实验方法；普通 APK 的 vendor 库可见性仍须单独验证。MediaTek 的公开资料说明 `.tflite → .dla → Neuron Runtime` 流程，旧芯片的算子表与其他平台的支持情况不能代替本机编译。来源：[MediaTek Neuron SDK](https://genio.mediatek.com/doc/iot-aihub/ai_hub/ai-workflow/neuron-sdk.html) · [MediaTek 开发指南](https://developer.mediatek.com/ai/6423c916c612745b3a4baa2d.html)。

## 路线图：每一步的验收和做法

| 步骤 | 需求 spec：完成标志 | 技术路线 spec：怎样做 |
|---|---|---|
| 1. 固定 Android CPU 基线 | 同一设备上得到可复现的中英混说、纯中文、纯英文和多 chunk 长音频转写；记录实机时延、内存与文本基准。 | 按 [Android CPU 手册](android-cpu.md)运行小型中英包；固定模型、词表、样本、端点与 greedy。分别测 ORT FP32 与官方混合 INT8；FP32 作准确率参考，较快且过质量线的 CPU 档作性能对照。 |
| 2. 找到值得上板的边界 | 能说清每块输入/输出、缓存生命周期，知道主要 CPU 热点与候选端口流量；确定首个编译对象。 | 先查候选 ONNX 的真实端口与算子；手机按 Fbank、encoder、decoder/joiner/search 分阶段计时。将 CPU 参考里的一串真实 chunk 特征与相邻缓存保存为一套夹具。固定单流 batch=1 和目标模型原有的 chunk/左上下文，避免靠任意缩短窗口改快。 |
| 3. 证明可在 MDLA 执行 | 有指定芯片编译日志、真机可加载的 DLA、至少一段连续 chunk 接续与 ORT 参考相符。 | 从 FP32 encoder 或连通热点生成定形 TFLite，用 `ncc-tflite` 编译，先尝试 FP16 计算；遇到阻塞按实际 `op + shape + dtype` 缩小复现。优先保留一个有价值的大分区。逐 chunk 比对输出和下一块 cache；首块、已有历史、尾块、长流和 reset 后首块都要覆盖。 |
| 4. 同机比较并决定是否采用 | 确认计算确在 MDLA，候选在已冻结的准确率上可接受，并且实际用户延迟比最佳 CPU 对照有可重复改善。 | 复用 session，不为每块重新开进程；做同设备 CPU→NPU→NPU→CPU 交错测量，分别报告冷启动和热态。抓编译执行计划、真机调用时间、边界 I/O 和端到端指标。若提交/复制抵消收益，维持 CPU 基线，保留负结果。 |
| 5. 只有有收益才继续扩大覆盖 | 改进不破坏阶段 4 的准确率、延迟或长流稳定性；CPU 仍可用。 | 依据残留 CPU 热点再考虑把缓存留在设备、合并后端调用或硬件友好 INT8。若中文场景允许换模型，单独比较流式小型 CTC，而不把换模型的差异记为 NPU 加速。 |

## 图改写按代价排序，而不是先写查表

1. **等价改写优先。** 将固定 shape、位置张量和确定为常量的表达式折叠；尽量消掉多余 Cast 与布局往返。只在取值范围和运算语义都可证明时，把 INT64 计数/索引改为 INT32，并重新核对尾块掩码与长流。Icefall 的 [RKNN 专用导出代码](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/export-onnx-streaming.py)确实因后端约束改变了 mask 和 no-op Cast 的导出；这是端口和图改写常见的例子，不是 MT6897 上已知的具体失败。
2. **受阻后考虑等价分解，再考虑近似。** 例如目标图确有论文式 Swoosh 时，它含 softplus，可先检查编译器能否直接处理，或试等价的数值稳定分解；BiasNorm 的均方/开根倒数要先检查 FP16 值域。只有确定某个动态算子阻断主要分区，并确认查表的 Gather / 插值自身能上板，才做近似和留出集误差评估。不要预设这里有与 Kokoro 相同的 Sin。
3. **跨设备字节按实际边界算。** 逻辑字节/块 = ⅀ 跨边界张量的元素数 × dtype 字节数。若 state 每块从 NPU 返回 CPU、再回传，要把两向都记入；若确实在设备上交替缓冲复用，只计实际跨边界张量。这个量不是内部 DMA 实测，不直接从字节推端到端速度。以累计每块提交、执行、拷贝及解码的结果决策。
4. **NNAPI 只作短期探针。** Android 15 已弃用 NNAPI。即使启用 ORT 的 NNAPI EP，图仍可能部分留在 ORT CPU，NNAPI 接手也不涵盖具体芯片单元。不要以 `provider` 名称或 DLA 生成成功作为 NPU 加速证据。优先用项目现有直连 Neuron 工具链对照执行计划和真机计时。来源：[Android 迁移指南](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide) · [ORT NNAPI 分区和 CPU 配置](https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider)。

## 真机计时和准确率：先写口径再跑

- **快喂 WAV**：正式对照用自定义计时，先把 WAV 读到内存；设备单调时钟排除 ADB、磁盘读和模型加载，计入特征、所有 chunk 推理、搜索和 flush。上游 CLI 的 RTF 只用于通路检查，口径见 Android 手册。RTF = 处理墙钟秒数 ÷ 音频秒数，省掉实际播放等待；另记录模型加载时间与热态 p50/p95。
- **按真实节拍喂同一 WAV**：另测语音起点到首个非空 partial、语音终点到 final（包含端点静音策略）、每块处理耗时 p50/p95、是否积压。两种计时分开，实时喂流的墙钟 RTF 不能拿来替代计算 RTF；离线 WAV 测得 RTF < 1 也不能说明首字快。
- **准确率**：用人工参考文本测中文 CER、英文 WER；混语另报一致规范化后的中英混合错误率（汉字作字、英文按词），统一大小写、标点、数字规则。对比同音频的 token、时间戳和 endpoint；用多句连续、静音、尾词与 reset 专门发现状态串扰。调试集与留出集分开，先冻结可接受的质量差与延迟目标。
- **落点**：留存 `--show-exec-plan` 中 MDLA 主计算、纯布局/搬运和可见回退；分别给出 encoder 设备内时间、每块调用次数及端到端时间。单靠节点数或独立 kernel 吞吐不判定通过。

## 实验记录模板

| 字段 | 需记录 |
|---|---|
| 输入 | 设备/Android 版本、模型来源和版本、CPU 线程/搜索/端点、样本分组、chunk 与 cache 端口 |
| 产物 | 导出配置、算子差异、TFLite/DLA 路径、编译器与设备 runtime、编译计划、运行日志 |
| 对照 | CPU FP32 / CPU 混合 INT8 / NPU 候选，原始逐轮采样，热状态与测试顺序 |
| 结果 | 质量、p50/p95、RTF、首字/句末、PSS、逻辑字节/块、落点与复现方法 |

**截至 2026-12-04：** [CPU 基线](../../experiments/zipformer-titan1-cpu/README.md)及[单个 MDLA 大分区真机对照](../../experiments/zipformer-titan1-npu/README.md)已完成。大分区每块提交一次，覆盖原图 98.92% 的 Conv/MatMul MAC；其余位置投影已折叠。FP32 物理端口保留 36/36 条 FP32 转写并降低进程内存，端到端未超过 CPU 混合 INT8。保留两套基线；后续若目标是超过混合 INT8，优先查缓存跨设备成本和 CPU joiner 在混合进程中的耗时变化，不再以扩大节点数为首要目标。

