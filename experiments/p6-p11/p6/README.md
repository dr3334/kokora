# P6｜ORT 叶子算子和 Neuron 调用拆分

## 需求 spec

用生产四档、已验证离线 ONNX 区分 CPU 叶节点、宿主准备、设备提交、同步与输出整理。埋点不得改变 PCM；异步 API 在 ORT 算子内仍需等输出就绪才能返回。

## 技术路线 spec 与已验证结果

- [匹配基线与 SHA-256](../baseline.json) 核对了设备实际读取的图、CLI、ORT so 和四份 DLA。探针重用同一张图；原 CLI 与探针在 d=26、65、146 上逐位一致。开启 profiling 的 d65 异步冒烟也逐位一致。[冒烟校验](smoke.json)
- [原始 ORT trace](d65-probe.json) 只取每例最后一次 `model_run` 内的 `*_kernel_time`。排除 `If/Loop/Scan`、Executor 和重复事件；CPU 工时和 CPU 时段并集分开汇总，Neuron 节点本身不叠加到 CPU。模块按节点名前缀聚合，融合节点留在其可识别模块或其他项。[三档 CPU Top 20、模块及端口](profiles-summary.json)
- ORT 端单列 shape 检查/准备、输出分配；Runtime 端单列输入/输出描述符绑定。默认自定义节点直接写 ORT 输出缓冲区，**内部没有宿主输出 dtype 转换**。d146（D200）在节点之后另测 ORT 的 FP16→FP32 `Cast`（单条 trace **0.310 ms**）。编译器内部 eDPA 重排/转换和 DMA 不可从宿主计时分出。
- 同步路径只看到一次阻塞调用；异步路径单独记录 `enqueue`（d65 trace 0.045 ms）和提交返回后到完成回调（327.876 ms）。后者包括排队、执行、驱动和调度，**不是 NPU 纯核时**。装档、回调、输出分配分别有埋点；没有把嵌套的 pack 计时再加到准备总时长上。
- **设备侧遥测补证：** MT6897 SDK 的 `NeuronRuntimeV2_getProfiledQoSData` 在实际 D65 归档上返回 5 条子命令记录，`execTime` 为 **35 / 65 / 4 / 6 / 341,159 μs**，与 [归档计划](../../../waveopt/release65/compile.log) 中四条短转换加一条主计算的结构一致。该 API 返回供应商 profiled 值，不含明确的子命令目标名，也不与特定 ORT trace 逐请求关联；不能用这组数去减前述等待时间。返回的 bandwidth 均为 0，不推断为无流量。此只读探针未改 QoS 设置。[原始遥测](runtime-qos.json) · [实际命令](commands.jsonl) · [探针构建](../build/qos-compile-command.json)

| d / D | Top CPU 单节点（单条 trace） | CPU 主要模块 | NPU 提交 | 应用边界输入 + 输出 |
|---|---|---|---:|---:|
| 26 / 32 | STFT 8.988 ms | PL-BERT 17.286；decoder 14.618 ms | 1 | 487,524 + 338,008 B |
| 65 / 65 | STFT 21.737 ms | decoder 31.470；PL-BERT 20.744 ms | 1 | 989,652 + 156,000 B |
| 146 / 200 | STFT 40.665 ms | decoder 68.635；PL-BERT 44.808 ms | 1 | 1,521,906 + 1,056,044 B |

**关闭 profiling 的性能 A/B：** d=65、39,000 点 / 1.625 s，CPU 4–7、每条件 n=30、同片段热 ABBA，同句 [同步](d65-0-sync.wav) / [异步](d65-0-async.wav)，逐位一致、无削波。

| 模式 | 整句 p50 / p95 ms | 同步完成边界 p50 / p95 ms | RTF p50 | 峰值 RSS KiB | 电池 |
|---|---:|---:|---:|---:|---:|
| 原同步 API | 447.07 / 466.51 | 338.93 / 358.44 | 0.2751 | 457,852 | 30.0 °C |
| enqueue 后等待回调 | 446.35 / 464.16 | 337.73 / 352.97 | 0.2747 | 458,112 | 30.0 °C |

性能差 **0.16%**，只在诊断路径保留异步探针，不拟替换 Runtime 调用。常驻推理优先检查 CPU 的并行度和 kernel 时间，基准中绑定不是热点。[30 次成绩](submit-summary.json) · [命令](commands.jsonl) · [探针构建](../build/compile-command.json)
