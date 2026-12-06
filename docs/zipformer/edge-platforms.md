# 其他边缘设备：按芯片选择运行时

| 设备 | 选择 | 什么已经有公开证据 |
|---|---|---|
| Android arm64，包括 Titan_1 | [sherpa-onnx / ORT CPU](android-cpu.md) | 官方 APK、原生 CLI 和流式模型；对指定 DLA 的加速见 [MT6897 路线](mt6897-roadmap.md)。 |
| Raspberry Pi / 普通 ARM64 Linux | sherpa-onnx CPU；麦克风用 ALSA | 上游有 `bin/sherpa-onnx` 与 `bin/sherpa-onnx-alsa`。 |
| RK3588 等 Rockchip 板 | 优先 sherpa-onnx + 同 SoC 预编译 RKNN | 有小型中英流式模型和 WAV/麦克风命令；也有 Rockchip 自己的独立 demo。 |
| Snapdragon Android | 按具体 SoC 核对 QNN / HTP | sherpa-onnx 有 SM8850 的固定窗口中文 CTC；不能拿它验证连续中英流式 RNN-T。 |
| Snapdragon X Elite / X2 Elite（Windows） | Qualcomm QAI AppBuilder | 厂商有独立的中英流式 RNN-T 示例，三个子模型都用 QNN context 执行。 |
| iOS / iPadOS | sherpa-onnx Swift/Xcode | 上游有本地实时识别示例；不能据此认定用了 Apple Neural Engine。 |

## ARM64 Linux：同一模型先用 WAV，再接 ALSA

在板上 `uname -m` 确认是 `aarch64`，使用与系统 C 库兼容的构建（下例为 GNU/Linux，非 Android）。固定发布版本，保留 `bin/` 和 `lib/` 一起部署；加载错误先看 `ldd`，不要混入 x86_64 或 Android 的库。来源：[嵌入式 Linux 构建与 ALSA](https://k2-fsa.github.io/sherpa/onnx/install/aarch64-embedded-linux.html)、[v2.0.3 Release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.3)、[CPU 发布包构建脚本](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/.github/workflows/aarch64-linux-gnu-shared.yaml)。

在板端工作目录执行（命令依据上游核对，本地未在板端执行）：

```bash
release=https://github.com/k2-fsa/sherpa-onnx/releases/download
runtime=sherpa-onnx-v2.0.3-linux-aarch64-shared-cpu
model=sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16
curl -fLO "$release/v2.0.3/$runtime.tar.bz2" &&
curl -fLO "$release/asr-models/$model.tar.bz2" &&
tar -xf "$runtime.tar.bz2" &&
tar -xf "$model.tar.bz2"
```

```bash
export LD_LIBRARY_PATH="$PWD/$runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
args=(
  --provider=cpu --num-threads=2 --decoding-method=greedy_search
  "--encoder=$model/encoder-epoch-99-avg-1.int8.onnx"
  "--decoder=$model/decoder-epoch-99-avg-1.onnx"
  "--joiner=$model/joiner-epoch-99-avg-1.int8.onnx"
  "--tokens=$model/tokens.txt"
)
"$runtime/bin/sherpa-onnx" "${args[@]}" "$model/test_wavs/0.wav"
arecord -l
# 3,0 为示意；用实际录音设备的 card,device。
"$runtime/bin/sherpa-onnx-alsa" "${args[@]}" plughw:3,0
```

CPU 基线按相同 checkpoint 对照 FP32 时，只把 encoder/joiner 去掉 `.int8`。在同一选定线程数和搜索配置下对比，不能把上述 Linux 测值当本项目 Android 数据。[模型包官方说明](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)。

## RK3588：从预编译模型建立可检查的 NPU 对照

先在 RK3588 Linux 上确认 BSP 有 RKNPU 驱动和匹配的 `librknnrt.so`。下面用 sherpa-onnx 的 [RKNN 专用发布包](https://k2-fsa.github.io/sherpa/onnx/rknn/install.html)及其[小型中英模型](https://k2-fsa.github.io/sherpa/onnx/rknn/models.html)，不用 CPU 版可执行文件加载 `.rknn`：

```bash
release=https://github.com/k2-fsa/sherpa-onnx/releases/download
runtime=sherpa-onnx-v2.0.3-rknn-linux-aarch64-shared
model=sherpa-onnx-rk3588-streaming-zipformer-small-bilingual-zh-en-2023-02-16
curl -fLO "$release/v2.0.3/$runtime.tar.bz2" &&
curl -fLO "$release/asr-models/$model.tar.bz2" &&
tar -xf "$runtime.tar.bz2" &&
tar -xf "$model.tar.bz2"
```

```bash
export LD_LIBRARY_PATH="$PWD/$runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$runtime/bin/sherpa-onnx" | grep -E 'rknn|not found'
"$runtime/bin/sherpa-onnx" --provider=rknn \
  "--encoder=$model/encoder.rknn" "--decoder=$model/decoder.rknn" \
  "--joiner=$model/joiner.rknn" "--tokens=$model/tokens.txt" \
  "$model/test_wavs/4.wav"
```

如果 BSP 暴露 debugfs 并允许读取，可同步观察 `/sys/kernel/debug/rknpu/load`。上游小模型示例显示 3.5 s 处理约 18 s 的测试音频（约 0.2 RTF，单个示例，没有同条件 CPU 对照），只能说明这一上游示例跑过，不能外推到 Titan_1。运行库版本不匹配可能报 `Invalid RKNN model version` 或崩溃；先核对模型、BSP 和动态链接实际命中的版本，不覆盖系统库。该后端示例中的 `--num-threads` 可选 NPU core mask，不等同于 ORT 的 CPU 线程数。[sherpa-onnx RKNN 运行说明](https://k2-fsa.github.io/sherpa/onnx/rknn/models.html)。

**两套 RKNN 产物不要混用：** Rockchip 自带 [Model Zoo Zipformer demo](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/zipformer)，从指定 ONNX 用 Toolkit2 转三个 `.rknn`，配套自己的 Android/Linux 原生 demo；初试走 `fp`（不打开量化，不能把它叫做 INT8）。如果目标是 **sherpa-onnx**，使用它自己的预编译模型；重新导出时按[官方指引](https://k2-fsa.github.io/sherpa/onnx/rknn/export.html)从匹配的 PyTorch checkpoint 走 Icefall RKNN 路径。相同训练来源，也不代表两套 runtime 的模型端口可互换。

## Snapdragon、iOS 与 ncnn

- **Qualcomm Android：** sherpa-onnx 的 [QNN 模型与执行指南](https://k2-fsa.github.io/sherpa/onnx/qnn/models.html)给出 SM8850 `zipformer-ctc-zh` 的 `model.bin`、`libQnnHtp.so`、`libQnnSystem.so` 和 `--provider=qnn` 调用。5 秒配置是固定窗口的离线 CTC，短音频补齐，超长截断；不是跨块传状态。另有 [Qualcomm AI Hub Zipformer](https://aihub.qualcomm.com/mobile/models/zipformer) 官方模型详情，手机页查询时未列可用 Mobile 芯片；其 [QAI AppBuilder 流式示例](https://github.com/qualcomm/qai-appbuilder/blob/main/samples/models/audio/speech_recognition/zipformer/README.md) 对应 Windows Snapdragon X，不能据此断言同一二进制可用于 Android 或联发科。
- **iOS：** 按 [sherpa-onnx 官方 Swift/Xcode 流式示例](https://k2-fsa.github.io/sherpa/onnx/ios/build-sherpa-onnx-swift.html)打包并在真机验麦克风与模型。CoreML / ANE 是额外的加速验证，不以能运行作为芯片落点证据。
- **ncnn：** 有[同源小型中英流式模型](https://k2-fsa.github.io/sherpa/ncnn/pretrained_models/zipformer-transucer-models.html)和 [Android 构建说明](https://github.com/k2-fsa/sherpa/blob/master/docs/source/ncnn/android/build-sherpa-ncnn.rst)。每个模型部件需要配套 `.param` / `.bin`；Vulkan 路径是 GPU，不是 MediaTek 的 MDLA。若目标是做 ONNX 图分区，先保留 sherpa-onnx 路线；想比较另一套 CPU/GPU 运行时再引入 ncnn。

