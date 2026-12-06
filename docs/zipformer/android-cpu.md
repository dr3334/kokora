# Android：先看到转写，再做可复现的 CPU 基线

资料核对日期：2026-12-04。[Titan_1 CPU 实验](../../experiments/zipformer-titan1-cpu/README.md)已用同版 Android 原生 C API 跑通 FP32 和混合 INT8；测量指令和原始日志见实验页。以下另列官方 APK 体验及从源码构建 CLI 的做法。

## 1. 最短路径：用官方 APK 验证离线麦克风识别

1. 在 Windows 使用 [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools)，在手机启用 USB 调试并确认授权。执行 `adb devices -l`，确认设备状态为 `device`；执行 `adb shell getprop ro.product.cpu.abilist`，确认列表含 `arm64-v8a`。有多台设备时，所有 ADB 命令加 `-s <序列号>`。见 [Android 官方 ADB 文档](https://developer.android.com/tools/adb#Enabling)。
2. 从 [sherpa-onnx 官方流式 APK 索引](https://k2-fsa.github.io/sherpa/onnx/android/apk.html) 下载 [2.0.2 / arm64-v8a / 中英 Zipformer](https://huggingface.co/csukuangfj2/sherpa-onnx-apk/resolve/main/asr/2.0.2/sherpa-onnx-2.0.2-arm64-v8a-asr-bilingual_zh_en-zipformer.apk)（190,560,019 B）。APK 已内置 `2023-02-20` 中英模型，不用另下权重；下载主机可联网，推理时手机可断网。只需普通话、想缩小首包时，可用同索引的 [2.0.2 / arm64-v8a / 中文小 CTC INT8](https://huggingface.co/csukuangfj2/sherpa-onnx-apk/resolve/main/asr/2.0.2/sherpa-onnx-2.0.2-arm64-v8a-asr-zh-int8_small_zipformer_2025_04_01.apk)（34,375,151 B）。[发布方 APK 文件清单](https://huggingface.co/api/models/csukuangfj2/sherpa-onnx-apk/tree/main/asr/2.0.2)
3. 在下载目录运行 `adb install .\sherpa-onnx-2.0.2-arm64-v8a-asr-bilingual_zh_en-zipformer.apk`。若同包名 demo 已装，先确认是否要替换，别直接卸载或清空。打开应用、允许麦克风、断开手机网络，分别读中文、英文及中英混合句，确认说话时出现部分结果、停顿后形成可保留的转写。选择 *streaming speech recognition*，不要误装只用文件模拟流式的 *simulated streaming* APK。[Android 官方说明](https://k2-fsa.github.io/sherpa/onnx/android/index.html) · [录音与解码示例源码](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/android/SherpaOnnx/app/src/main/java/com/k2fsa/sherpa/onnx/MainActivity.kt)

APK 只用于体验麦克风转写。它的 `2023-02-20` 与下面选定的 `2023-02-16 small` 不是同一个模型；FP32、INT8、线程和 NPU 对照一律用同一 `2023-02-16 small` 及同一批音频，不拿 APK 的结果比较。

## 2. 固定中英对照模型

| 场景 | 发布模型 | 怎么用 |
| --- | --- | --- |
| 默认真机基线：中文、英文及混说 | [`small-bilingual-zh-en-2023-02-16`](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16) | 比较同归档的 FP32 与 INT8 encoder/joiner + FP32 decoder。默认用解包后的顶层文件（原版 chunk 配置），不要与 `64/`、`96/` 变体混用。 |
| 官方 APK 对应的另一套双语权重 | [`bilingual-zh-en-2023-02-20`](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20) | 可从 [ModelScope 的 pkufool 发布目录](https://www.modelscope.cn/models/pkufool/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/files) 按文件获取：三份模型、`tokens.txt` 和 `test_wavs/1.wav` 均核到下载响应；对应的 [Hugging Face 发布者文件清单及许可](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tree/98590b7ed6443e77b714204da2757d75e1a642f4)。不要混入 `2023-02-16 small` 的对照。 |
| 普通话、小体积、单图先跑 | [`small-ctc-zh-int8-2025-04-01`](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-ctc/zipformer-ctc-models.html#sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01) | [完整归档](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01.tar.bz2) 约 21.3 MB；用 `--zipformer2-ctc-model=.../model.int8.onnx` 和 `--tokens=.../tokens.txt`，不传 transducer 三件套。它不承担中英方案的准确率验收。 |
| 只需单语且更看重低资源 | [中文 14M / 英文 20M](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/small-online-models.html) | 小 transducer 备选；不要只比较参数数目就推断真机延迟或准确率。 |

`2023-02-16 small` 的混合精度组合是 `encoder-epoch-99-avg-1.int8.onnx`、`decoder-epoch-99-avg-1.onnx`、`joiner-epoch-99-avg-1.int8.onnx`、`tokens.txt`。按 [官方解包清单](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16)，三张 ONNX 合计约 58 MiB；FP32 对照去掉 encoder、joiner 文件名中的 `.int8`，decoder、词表和 `test_wavs/0.wav` 不变。`int8` 后缀只标记该导出文件的量化版本，不说明图中每个算子都是 INT8，更不表示用了 NPU。

### 从官方归档下载基线权重

[sherpa-onnx 官方发布归档](https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/asr-models) 的完整下载约 458 MB，含不同精度及 chunk 变体。手机只需传下文实际用到的文件。分发前按拟分发权重包核对许可。

```powershell
$model = 'sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16'
$archive = "$model.tar.bz2"
curl.exe -fL -o $archive "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$archive"
if ($LASTEXITCODE -ne 0) { throw "Download failed: $archive" }
tar.exe -xf $archive
if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $archive" }
```

## 3. 不装 App：用 ADB 在 Android 上识别固定 WAV

在 Linux / WSL 的可写目录用 Android NDK 交叉构建。`ANDROID_NDK` 指向按 [官方 Android 构建说明](https://k2-fsa.github.io/sherpa/onnx/android/build-sherpa-onnx.html) 安装的 **Linux 主机版** NDK（从 Windows PowerShell 操作 ADB 不影响这一点），并确保有 CMake、make、wget、unzip。[v2.0.3 构建脚本](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/build-android-arm64-v8a.sh) 默认不编 CLI，所以必须打开 `SHERPA_ONNX_ENABLE_BINARY`：

```bash
git clone --depth 1 --branch v2.0.3 https://github.com/k2-fsa/sherpa-onnx.git
cd sherpa-onnx
export ANDROID_NDK=/absolute/path/to/linux/android-ndk
SHERPA_ONNX_ENABLE_BINARY=ON ./build-android-arm64-v8a.sh
```

回到已下载模型的 Windows PowerShell 目录，把 `$ndkOut` 改成 Windows 可访问的构建输出（含 `bin`、`lib`，可以是 WSL 文件路径或先复制到 Windows）。用 Android `.so`，不要把 Linux aarch64 版发到手机。设备若已装 Termux，也可拿 [上游 aarch64 Termux 预编译 CLI](https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-android-aarch64-termux-shared.tar.bz2) 在 Termux 内运行；它由 [Termux CI](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/.github/workflows/termux.yaml) 针对该环境构建，不直接替换下方的 NDK/ADB shell 路线。

```powershell
$ndkOut = 'C:\path\to\sherpa-onnx\build-android-arm64-v8a\install'
$model = 'sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16'
$remote = '/data/local/tmp/kokora-zipformer-cpu'
adb shell "mkdir -p $remote/$model/test_wavs"
adb push "$ndkOut/bin/sherpa-onnx" "$remote/"
adb push "$ndkOut/lib" "$remote/"
adb push "$model/tokens.txt" "$model/decoder-epoch-99-avg-1.onnx" `
    "$model/encoder-epoch-99-avg-1.int8.onnx" "$model/joiner-epoch-99-avg-1.int8.onnx" `
    "$model/encoder-epoch-99-avg-1.onnx" "$model/joiner-epoch-99-avg-1.onnx" "$remote/$model/"
adb push "$model/test_wavs/0.wav" "$remote/$model/test_wavs/"
adb shell "cd $remote && chmod 755 sherpa-onnx && LD_LIBRARY_PATH=./lib ./sherpa-onnx --help"
# 默认先跑纯 FP32；将 $suffix 改为 '.int8' 重跑同一条 adb shell，即得到混合精度对照。
$suffix = ''
adb shell "cd $remote && LD_LIBRARY_PATH=./lib ./sherpa-onnx --provider=cpu --num-threads=1 --decoding-method=greedy_search --tokens=$model/tokens.txt --encoder=$model/encoder-epoch-99-avg-1${suffix}.onnx --decoder=$model/decoder-epoch-99-avg-1.onnx --joiner=$model/joiner-epoch-99-avg-1${suffix}.onnx $model/test_wavs/0.wav"
```

先验收 `--help` 能启动、WAV 有合理的非空混合转写，然后再比较 `--num-threads=1/2/4`。如果 CLI 启动报 `CANNOT LINK EXECUTABLE`，先检查 ABI、`LD_LIBRARY_PATH` 和它实际依赖的 Android `.so`；如果加载模型失败，先检查模型四个路径和文件是否完整。设备 shell 的流程参考了构建脚本末尾的 ADB 示例及 [Android 官方文件传输/命令说明](https://developer.android.com/tools/adb#copyfiles)。

## 4. 集成 App 或做真正的流式测量

- **Kotlin/Java App**：用 [官方 2.0.3 AAR](https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-2.0.3.aar) 或跟随 [示例项目](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/android/SherpaOnnx/app/src/main/java/com/k2fsa/sherpa/onnx/MainActivity.kt)。配置 `OnlineRecognizerConfig`：16 kHz / 80 维滤波器组特征，`OnlineTransducerModelConfig` 三个模型和配套 `tokens`，`provider="cpu"`、`numThreads=1`、`greedy_search`。用 `AudioRecord` 采集单声道 PCM16、归一化至 float PCM；后台线程分块 `acceptWaveform`，在 `isReady` 时循环 `decode`，获取部分结果。持有同一个 stream 跨块保留状态；到句尾按端点策略取结果后 reset，文件输入结束时调用 `inputFinished` 并继续解码就绪块。参见 [Kotlin OnlineRecognizer](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/kotlin-api/OnlineRecognizer.kt) 和 [OnlineStream](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/kotlin-api/OnlineStream.kt)。
- **C/C++ NDK**：从 [同版本 C API 完整示例](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/c-api-examples/streaming-zipformer-c-api.c) 开始；上游示例写的是 `2023-02-20` 路径，做这里的对照时改成 `2023-02-16 small` 三图和同包词表。自己编 native 库时额外设置 `SHERPA_ONNX_ENABLE_C_API=ON`；App 采用 AAR/JNI 时不用再叠一套 C API 库。
- **计时口径**：CLI 报告的 RTF = 计时处理秒数 / 音频秒数；这一版的 WAV 路径在 recognizer 创建后开始计时，包含读 WAV 和喂数据，整段一次送入，不代表麦克风首字或端点延迟。固定 WAV、设备、模型、线程、provider、解码策略；用同一设备记录冷启动时间、单 WAV RTF、进程峰值内存和中文 CER / 英文 WER。若测用户感知延迟，在分块喂入或麦克风路径分别记首个非空部分结果和端点确认的时刻；有标签时以真实说话结束作为端点延迟起点。速度只采用连接的 Android 真机记录。[v2.0.3 CLI 计时源码](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/sherpa-onnx.cc)
