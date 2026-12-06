# Zipformer 边缘部署调研

资料核对：2026-12-04。Zipformer 在这里用于**语音识别（ASR，音频转文字）**；仓库中的 Kokoro 是语音合成（TTS）。两者可以复用 Android/NeuroPilot 工具链，不能复用模型、张量接口或性能结论。

**Android 听写 APK 的默认模型：`2023-02-16 small` 中英流式 Zipformer，MNN CPU FP32。** 使用[已验证的 FP32 三件套与词表](../../experiments/zipformer-titan1-alt/mnn/package/model/)，输入窗口 39 帧、步长 32 帧。Demo 原有 `02-20` 和 small 的 W8/W8A8 是实验对照，不作为 APK 默认模型。[同后端真机基线](../../experiments/zipformer-titan1-phone-compare/README.md)

**Titan_1 的 CPU 与 NPU 基线已建立。** 小型中英流式 `2023-02-16` 用同批 36 条 WAV 对照：CPU 混合 INT8 速度最快，但错误率上升；一个 MDLA 大分区保留了 FP32 的全部转写，降低峰值内存。[CPU 实验](../../experiments/zipformer-titan1-cpu/README.md) · [NPU 实验](../../experiments/zipformer-titan1-npu/README.md)。同源发布物见 [ONNX 模型说明](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)和 [RKNN 模型说明](https://k2-fsa.github.io/sherpa/onnx/rknn/models.html)。

| 你想做什么 | 从这里开始 |
|---|---|
| 在 Android 上先看到实时文字，或用固定 WAV 跑同机基线 | [Android CPU：APK、ADB 命令和模型文件](android-cpu.md) |
| 用同一个小型中英模型比较 ONNX Runtime、ncnn、MNN | [两套 Android CPU 替代后端：构建与同批真机数据](../../experiments/zipformer-titan1-alt/README.md) |
| 比较手机 Demo 的 02-20 和此前实测的 02-16 small | [同一个 Demo Sherpa/MNN 后端的 Titan_1 实测](../../experiments/zipformer-titan1-phone-compare/README.md) |
| 看 ncnn 和 MNN 降精度能否保住长流转写 | [Titan_1：局部 FP16 算术、INT8 权重与长流对照](../../experiments/zipformer-titan1-mixed/README.md) |
| 查 ModelScope 有哪些可以直接用的 MNN 权重 | [MNN 官方与社区 ASR、其它音频模型及文件体积](modelscope-mnn.md) |
| 在 Raspberry Pi / ARM Linux 或 RK3588 板上运行，比较其他芯片 | [各平台部署：Linux、RKNN、QNN、ncnn](edge-platforms.md) |
| 了解编码器怎么流式运行，准备导出或分析算子 | [模型结构、分块与 ONNX 接口](model-and-export.md) |
| 在这台联发科 Android 手机上做 NPU 实验 | [Titan_1 / MT6897：路线图、双 spec 与实验记录](mt6897-roadmap.md) |
| 离线阅读原论文 | [Zipformer，ICLR 2024（原始 PDF）](references/zipformer-iclr-2024.pdf) · [会议论文页](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c1bb0e3b062f0a443f2cc8a4ec4bb30d-Abstract-Conference.html) |

**NPU 实机进度：** 已在 Titan_1 上编译和运行每块一个 MDLA 的 Zipformer encoder 大分区，decoder 与 joiner 继续走 CPU。见[分区、残留算子与真机对照](../../experiments/zipformer-titan1-npu/README.md)。

