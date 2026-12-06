# Titan_1：Kokoro 三种后端、首句 wall-clock 与试听

[完整数据和 12 条 WAV](evidence/RESULTS.md) · [机器可读汇总](evidence/summary.json)

## 需求 spec

对 Titan_1 上的原 `smart` CPU＋NPU、ModelScope 社区 MNN CPU 和 sherpa-onnx CPU，比较同一批音素、音色和语速下的两类耗时：模型常驻后合成一条语音；新建模型实例到第一条语音文件写完。每种后端导出同一批四条原始音频。

## 技术路线 spec

- 设备为 MT6897、Android arm64-v8a，固定 CPU 4–7、4 个线程，同一份 `af_heart` 音色。复用 [MNN 和 NPU 的有效热样本](../android-mnn-community/evidence/summary.json)，补测 [sherpa-onnx 2.0.3 Android ARM64 C API](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.3)。Sherpa 的 ONNX 是项目 FP32 原图加元数据，与 WSL Sherpa 使用同一产物；社区 MNN 是发布者的独立导出。
- 热推理为常驻模型的音素到原始波形，不含语音前端、初始化和写盘。三种后端每个长度六个热样本；MNN 和 NPU 来自先前同机 ABBA，Sherpa 来自后续独立轮次。
- wall-clock 每句每后端三次新实例、无热身，含模型初始化、首句合成和原始 FP32 单声道 PCM 文件关闭；不计 ADB、文本转音素及之后在主机导出 PCM16 WAV。NPU 用 Android `time -p` 测现有 CLI 单次进程（含很小的进程启动和退出开销）；MNN 和 Sherpa 用程序内单调时钟。MNN 和 Sherpa 模型先接收进 RAM，NPU 从已部署文件加载，不清除系统文件缓存，因此不是从闪存空缓存加载的时间。
- 手机磁盘只存暂时的程序、运行库和验证输出。Sherpa 将收到的模型放在 memfd 中供官方 C API 读取；MNN 将其放在进程内缓冲区。现有 `smart` 不覆盖、不重装。

## 复测

Windows PowerShell，从项目根目录运行（需要现有 Titan_1 部署及 WSL 保存的模型）：

~~~powershell
./experiments/android-mnn-community/build.ps1
./experiments/android-three-backends/build.ps1
$py = './.venv/Scripts/python.exe'
& $py experiments/android-three-backends/measure.py smart
& $py experiments/android-three-backends/measure.py mnn
& $py experiments/android-three-backends/measure.py sherpa
& $py experiments/android-three-backends/assemble.py
~~~

在同一设备上顺序执行。墙钟原始样本、Sherpa 热时序、三路汇总、试听 WAV 和 ZIP 都在 [evidence](evidence/)。
