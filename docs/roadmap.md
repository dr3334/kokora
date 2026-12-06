# 路线图：从原图到按时长选档的一次 NPU 调用

[需求 spec](requirements.md) · [技术路线 spec](technical-route.md) · [当前可用入口](../README.md)

| 顺序 | 已落地的决定 | 促成决定的证据 |
|---|---|---|
| 01 建基线 | ModelScope 原始 FP32 Kokoro-82M v1.0；桌面和 Android 分设对照 | 固定音素、音色与原始 24 kHz PCM；原图 2,463 个节点 |
| 02 确认真机 | MT6897 用 WSL NP7 的 ncc-tflite → 板上 Neuron Runtime | 真实编译计划、FC 输出和真机浮点切口；不用 NP8 清单推断 |
| 03 找热点 | 不逐个外包 Sin/卷积，融合生成器；编码器保持可选 | 同机端到端比较 270 节点、973 节点与双分区方案 |
| 04 泛化到变长 | 四个静态 DLA，按实际 d 动态择一；保留 5 秒以上回原图的 `bucket` 模式 | 掩码纠正简单补零的明显波形误差；最大档以 FP16 边界通过编译 |
| 05 初版交付 | 一条命令合成 WAV；多句复用 ORT 和所选 DLA | 不同文本/语速命中 4 档，5.000 / 5.025 秒实测命中/回退，保留全部样本 |
| 06 量化消融 | 严格 INT8、保护归一化、仅量化残差卷积或 12/6 个音色 FC；维持默认高精度 | [严格版更快但全部削波；6 FC 在发布 PCM 接口上两个音色未过门槛，p50 也未改善](../quant/README.md) |
| 07 再划分边界 | 输入 STFT 用 CPU 并行＋NEON；输出 iSTFT 按档尝试并入原 DLA | [STFT 逐位验证和 ABBA](../cpuopt/README.md) · [四档输入/输出字节和整句延迟](../waveopt/README.md) |
| 08 处理长句 | 新默认 `smart` 将超出 5 秒的候选按语言边界拆分，每个最终段一次 NPU | [200/201 帧和 551 符号真机回归](../segmentation/evidence/checks.json) |

如果继续投入量化，优先研究敏感归一化、残差的量化感知训练或重新标定，再用未见音色验收；不要仅依据单句变快把全 INT8 设为默认。

## P0–P5：先定位首句，再逐项验证

[P0–P5 实测](p0-p5-results.md) · [需求 spec](p0-p5-requirements.md) · [技术路线 spec](p0-p5-technical-route.md)。已验证惰性复用和四档不改，新的 Decoder/Gather/Packed/FP16 均保留为对照，不替换默认。离线优化图可显式启用，适合确实需要新进程的调用；多句仍走同会话入口。

## WSL 双后端对照

WSL2 Ubuntu 22.04（x86_64 CPU）的 MNN 和 sherpa-onnx 统一放在 /home/local/kokoro-backends。该目录的 README.md 有需求 spec、技术路线 spec、复测命令和实验记录。

同一份 FP32 模型的 sherpa-onnx 路线已完成中英文文本到 WAV 验证；MNN 可合成等长波形，但固定输入相对 WSL sherpa-onnx 仅 25.00 dB，继续作为实验后端。后续若要选 MNN，先定位波形误差，再做同输入的性能和多音色对照。此路线不影响 Android NPU 默认部署。

社区 MNN 实测：ModelScope 社区版作为独立候选，WSL 上已输出中英文 WAV；三句热延迟较本地转换 MNN 低 13%–22%，但仍慢于 sherpa-onnx，且与现有参考波形的 SNR 为 5.38–6.16 dB。命令与原始记录见 WSL 管理目录 README.md；不切换默认后端。

## Android 社区 MNN 对照

[Titan_1 同机复测](../experiments/android-mnn-community/README.md)：社区 MNN 3.6.2 CPU 路线接近实时；原 CPU＋NPU 路线在四条等长样本上快 2.53–3.14 倍。MNN 复用模块切换长度时出现过崩溃，热测试以每个长度独立会话隔离；维持 NPU 默认。

[三后端热推理、首句 wall-clock 和 WAV](../experiments/android-three-backends/evidence/RESULTS.md)：Titan_1 常驻推理均以 NPU 最快；冷启动短句则主要受初始化影响，社区 MNN 在 0.650、1.625 和 2.300 秒三条短中句上的首句中位数最短，3.650 秒长句由 NPU 领先。

[15 秒中英双人对话](../experiments/android-dialogue-15s/README.md)：同音素、双音色四轮在 Titan_1 均生成 15.045 秒；NPU 四次调用，启动到最后一轮输出 6.720 秒，sherpa-onnx 10.135 秒，社区 MNN 14.291 秒。
