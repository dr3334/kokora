# Zipformer `02-16 small`：MNN CPU 与 MTK NPU 的 APK 交付区别

核对日期：2026-12-06。第一版听写 APK 继续用 `2023-02-16 small` 的 MNN CPU FP32。Titan_1 的 MDLA 结果来自独立 Android 原生进程；换成普通 APK 后，需重新验证 NPU 接入。

| 路径 | 模型与精度 | 设备和运行时要求 |
| --- | --- | --- |
| MNN CPU FP32 | 同源 FP32 ONNX 转成 encoder/decoder/joiner 三份 `.mnn`，均走 ARM64 CPU | 目标设备需能加载匹配的 MNN/Sherpa JNI 库，不需要 Neuron 驱动。本地用 Demo 的 JNI 在 Titan_1 读 WAV；未集成进新的听写 APK。 |
| MTK MDLA 5.0 | 定形后的 encoder 核心经 TFLite、`ncc-tflite` 编成 `.dla`；测试版端口 FP32，`--relax-fp32` 允许内部使用 FP16 | `.dla` 依赖目标 MDLA 和 Neuron 软件版本。当前原生 runner 由 ORT 自定义节点直调 Neuron Runtime；Fbank、长度状态更新、decoder、joiner 和搜索留在 CPU。 |

**第三方 APK 的关键区别。** [联发科 Android 工作流 §3.1.3.2](https://developer.mediatek.com/ai/6423c916c612745b3a4baa2d.html) 将直调 Neuron Runtime 的 `.dla` 部署列为 vendor 分区路径。[联发科 Genio 技术支持](https://genio-community.mediatek.com/t/mt8371-g520-dla-deployment-on-neuropilot-sdk-platform-folder-availability-c-integration-sample/2796/7) 另给出面向 APK 的 Neuron Adapter API（U-SDK），并示例演示[通过 Adapter 扩展装载已编译 DLA](https://genio-community.mediatek.com/t/how-to-resolve-dla-permission-issues-when-packaging-qwen2-5-llm-into-a-standalone-apk/2160/8)。该示例不能确认 Titan_1 的固件支持同一扩展或能加载本实验多端口 DLA。若要做 NPU APK，先验证普通 APK 进程能在目标固件实际加载并执行该子图，再测端到端收益。

**文件后缀不能代表执行后端或精度。** [MNN 3.6.2 的 `MNN_NEUROPILOT` 构建开关](https://github.com/alibaba/MNN/blob/3.6.2/CMakeLists.txt#L267-L274) 默认关闭，已有 `.mnn` 不会自动走 NPU。[MNN 转换文档](https://github.com/alibaba/MNN/blob/3.6.2/docs/tools/convert.md) 区分权重存储压缩与运行时精度。[联发科编译器文档 §4.1.2](https://developer.mediatek.com/ai/64254ccbf55b040d6989a99a.html) 说明 `--relax-fp32`；FP32 端口保留对外精度约定，并不保证分区内全程 FP32。

**真机证据分开读。** [MTK 同轮实验](../../experiments/zipformer-titan1-npu/README.md) 的 FP32 端口相对同轮 ORT CPU FP32：RTF 0.06966 → 0.06522，峰值进程 RSS 230.4 → 152.1 MiB，36/36 条原始转写相同。[MNN Demo 库实验](../../experiments/zipformer-titan1-phone-compare/README.md) 的 `02-16 small` FP32 RTF 为 0.06984，用的是另一种进程和运行时，不能与 0.06522 相减当成 APK 的收益。两轮都快喂 WAV，未测麦克风首字或功耗；进程 RSS 不覆盖全部驱动内存。
