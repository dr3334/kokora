# P7｜大核四线程仍是基线，STFT 调并行度先看整句

## 需求 spec

在同一离线图/四档 DLA 下，只修改 CPU 上的 ORT 调度、线程数、亲和性或内存选项。输出 PCM 必须逐位一致。用 P6 实测热点选择一个 CPU 算子做最小消融，不逐算子迁出。

## 技术路线 spec

- 短句 d26 用顺序和逆序遍历同一组配置，2 个独立进程块各预热 2 次、采集 15 次，总 n=30 / 条件。基线为 `taskset f0`（CPU 4–7）、4 intra-op、1 inter-op、Sequential、Arena 和 Memory Pattern 保持默认。
- MT6897 的 CPU0–3 最高 2.2 GHz，CPU4–6 3.2 GHz，CPU7 3.35 GHz。进程 mask `0f/f0/c0/ff` 分别为小核组、四高频核、两高频核和全核；`pin4` 在 f0 内将三个 ORT worker 显式设为索引 `5;6;7`（ORT 配置用从 1 开始的 CPU 编号），主线程仍由 f0 限制。
- 另对照 Parallel（2 inter-op）、显式 spinning 0/1、关闭 CPU Arena、关闭 Memory Pattern。P6 的最大 CPU 单节点是 `ParallelStft20`，对照原 4 条带与 2 条带；单条带内部和 NEON 整理不改。固定图及输出以同次原基线 FP32 逐位检查。[ORT 线程设置](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

## d26：频繁唤醒和小核 CPU 段明显更慢

每条件 30 次，15,600 点 / 0.650 s，单次 NPU、0 削波，导出的每个 AB/BA block 数值均与基线逐位一致。电池 36–37 °C。物理端口、逻辑接口字节、RTF 和温度详见 [d26-summary.json](d26-summary.json)。

| 条件 | 整句 p50 / p95 ms | NPU 同步 p50 ms | Max RSS KiB |
|---|---:|---:|---:|
| 基线 f0 / 4 intra | 237.17 / 250.65 | 176.47 | 453,360 |
| f0 / 1 intra | 327.16 / 346.68 | 174.15 | 452,768 |
| f0 / 2 intra | 273.10 / 287.86 | 172.91 | 452,748 |
| ff / 8 intra | 273.47 / 287.78 | 175.27 | 453,896 |
| 小核 0f / 4 intra | 427.94 / 442.50 | 176.01 | 453,104 |
| 高核 c0 / 2 intra | 272.81 / 303.58 | 174.23 | 453,252 |
| ff / 4 intra | 240.79 / 249.87 | 175.16 | 453,288 |
| f0 / 显式 worker affinity | 237.08 / 247.31 | 171.94 | 450,000 |
| Parallel / 2 inter-op | 279.02 / 308.84 | 178.74 | 453,204 |
| Spin 显式 0 | 305.88 / 314.95 | 173.84 | 453,372 |
| Spin 显式 1 | 239.43 / 248.03 | 173.94 | 449,384 |
| 关闭 Arena | 250.91 / 258.50 | 175.77 | 449,268 |
| 关闭 Memory Pattern | 240.55 / 247.07 | 175.34 | 453,372 |
| STFT 两条带 | 244.14 / 254.21 | 174.72 | 452,944 |

小核、关闭 spinning 和缩线程均明显拖慢 CPU 段；NPU 同步仍大致 172–179 ms。关闭 Arena 在本次短句峰值少 4,092 KiB，但整句 p50 慢 5.79%，不是有收益的默认替换。显式 worker 亲和性短句 p50 只快约 0.04%，先用代表句复测。没有测电量耗用，不能用时延推算 spinning 能耗。

## d65：代表句复测与 STFT 定向归因

每条件 30 次，39,000 点 / 1.625 s，一次 NPU，37.0 °C，所有正式 block 导出的代表波形逐位一致、0 削波。

| 条件 | 整句 p50 / p95 ms | RTF p50 | Max RSS KiB |
|---|---:|---:|---:|
| 基线 f0 / 4 intra | 470.27 / 495.40 | 0.2894 | 457,636 |
| STFT 两条带 | 476.84 / 506.66 | 0.2934 | 458,096 |
| f0 / 显式 worker affinity | 472.60 / 493.80 | 0.2908 | 457,908 |
| Spin 显式 1 | 470.54 / 488.19 | 0.2896 | 457,936 |

归因样本中 STFT 从原四条带的 **22.972 ms** 到两条带的 **32.958 ms**，PCM 保持同一结果；正式整句也更慢。大核四线程 + 原四条带保留。没有候选达到整句热 p50 ≥5% 的收益线。独立 text encoder 和 duration/prosody 不因本轮结果而迁移；下一个可研究的 CPU 大模块是 decoder，但应另做单切口对照。[d65 正式输出](d65-summary.json) · [两条 trace 的模块对照](stft-profile.json) · [基线试听](d65-0-base.wav) · [两条带试听](d65-0-stft2.wav)

## 复跑

从项目根目录，先用 [build_lab.py](../build_lab.py) 构建，然后 `.venv/Scripts/python.exe -B experiments/p6-p11/lab.py setup` 生成隔离设备目录，再 `.venv/Scripts/python.exe -B experiments/p6-p11/lab.py p7`。保留 [执行命令](commands.jsonl)、逐次 JSONL（各 `*.log` 中 JSON 行）及 AB/BA WAV。正式计时不开 ORT 算子 profiling；归因 trace 与正式时序分开。
