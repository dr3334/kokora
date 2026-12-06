---
name: kokoro-npu-partition
description: Use when a Kokoro task involves partitioning its ONNX graph for Android MT6897 NeuroPilot, rebuilding ncc-tflite or DLA artifacts, changing smart frame buckets, or verifying mixed CPU/NPU results on the device. Not for ordinary text-to-speech usage or WSL CPU inference.
---

# Kokoro：把声码器子图迁到 NPU

在这个项目里，优化单位是**一段真实语音的端到端延迟**。优先把有依赖关系的声码器热点留在同一个 DLA；只迁一个 `Sin`、增加节点数或缩短核内时间，都不足以证明整句更快。

## 从现有路线继续

1. **固定参考。** 从 [基线](../../../baseline/README.md) 找 ModelScope FP32 ONNX 修订和真实夹具。锁定音素、音色、语速；桌面 ORT 查张量和语义，**测速与发布语音对照只用连接的 Android 真机**。
2. **选切口再编译。** 从 Android CPU profile 找热点，按 ONNX 张量的 producer/consumer 关系反向取依赖闭包。先用原图采集切口张量，再导出定形 TFLite、用 WSL NeuroPilot 7 的 `ncc-tflite --arch=mdla5.0` 编译并在设备上加载。分别核对原图节点、内部 MDLA/eDPA 步骤、应用层 `npu_runs` 和逻辑 I/O 字节。
3. **按声学时长路由。** `d` 是预测帧数，不是 token 数；一帧为 600 个 24 kHz 样本。容量 `32/65/128/200` 取最小可容纳档。补零、掩码、AdaIN 分母、卷积边界和裁剪是一份契约。200 档只有 DLA 物理 I/O 是 FP16；发布 `smart` **仅 65 档返回 PCM**，其他三档返回频谱。`smart` 超出 200 帧时按边界拆分，每个最终段调用一次 NPU；`bucket` 则保留超界整句 CPU 回退。
4. **用整句证据作决定。** 将候选图、二进制和 DLA 成对放入独立测试目录，保留发布档。同机比较原 CPU 图、发布方案和候选，保存原始 PCM 与时序；核对等长样本、削波、不同音色留出及每条 ≥35 dB 的波形 SNR。变长拆分后时长可能改变，验收覆盖、路由和完整拼接，不与未分段音频做逐点 SNR。热 p50/p95、初始化、首次 DLA 加载及首句 wall-clock 分开记录。未达到预先定义的质量或收益条件，保留为实验，不替换默认档。

需要重建、复测或追溯取舍时，读 [MT6897 复现与实验依据](references/mt6897-neuropilot.md)。继续实验时，按项目的 [需求 spec](../../../docs/requirements.md) 和 [技术路线 spec](../../../docs/technical-route.md) 记录验收条件、实际接口和结果；路线变化再记到 [路线图](../../../docs/roadmap.md)。
