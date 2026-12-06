# MNN 3.6.2：同源小型中英 Zipformer 的 Android CPU 后端

[部署包](package/) · [ONNX→MNN 转换日志](logs/) · [主机夹具闭环](logs/host-encoder.json) · [主机三图转写验证](logs/host-asr.json)

## 需求 spec

在 Android arm64 使用 MNN CPU 跑本地同一套官方 `sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16` 的 encoder、decoder 和 joiner；保留流式窗口、步长与词表，按同样的采样和贪心策略输出逐 WAV 计时、转写和内存 JSONL。不上 OpenCL/Vulkan，不换成 02-20 或社区量化版。

## 技术路线与证据

- 用 [MNNConvert 3.6.2](https://github.com/alibaba/MNN/releases/tag/3.6.2) 从[同一 FP32 ONNX 三件套](../../zipformer-titan1-cpu/model-source.md)直接转换。参数 `--batch 1 --optimizeLevel 1`，**未设置权重量化、半精权重或权重压缩**。转换后模型权重仍用 FP32；MNN 输入中 decoder token ID 和 `cached_len` 是 int32（MNNConverter 的整数端口表示），而原 ONNX 是 int64。未另行改写 ONNX。完整同源词表有 6,257 项，其中末尾 `#0/#1/#2` 三项在 joiner 的 6,254 logits 之外。
- 使用 sherpa v2.0.3 同版 [kaldi-native-fbank 1.23.1](https://github.com/csukuangfj/kaldi-native-fbank/tree/v1.23.1)，逐 1,600 个 PCM 样本输入，16 kHz / 80 bins / 25 ms 窗、10 ms 步长；最后补 4,800 个零、`InputFinished` 后 drain。Fbank `IsReady` 条件为 `processed + 39 < frames_ready`。每个 WAV 的 35 个缓存全零初始化，按名称和维度回接返回状态；每块推进 32 个 Fbank 帧。CPU MNN runtime 强制 `Precision_High`。
- 跟随 [sherpa-onnx v2.0.3 的 greedy 规则](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.3/sherpa-onnx/csrc/online-transducer-greedy-search-decoder.cc)：decoder 以 `[-1,0]` 起始，joiner 每个返回帧一次 argmax，跳过 blank 和 unk，仅发射 token 时更新 decoder。每个 WAV 启用独立流、不应用端点切分。上层 greedy 循环在此原生 CLI，三张图均由 CPU MNN 推理。
- **32 块真实语音闭环：** 主机 MNN 连续回接自己生成的 35 个状态，与原 ONNX Runtime FP32 比较。5 组 int32 长度缓存每一步都和 INT64 参照逐值相等；全部浮点输出的最坏相对 L2 为 **5.68e−6**。逐缓存形状、非有限值和计数漂移均检查。[逐块记录](logs/host-encoder.json)
- **37 条音频端到端：** 用同一套 Fbank 输入、主机 MNN 三图和独立实现的 greedy，36 条带标签 WAV 与 1 条随包中英混读全部与原 Titan_1 ORT FP32 的转写字符串一致，编码块数逐条一致（共 816 块）。Host probe 另对 ORT 的 4 个 decoder context / joiner logits 检查，decoder 最大相对 L2 **2.49e−7**、joiner **4.73e−7**、4/4 argmax 相同。以上只用于验证转换与缓存语义，速度采用总报告的 Android 数据。[整链记录](logs/host-asr.json)
- Android 包共有 8 文件、**120,774,453 B**；包括三个模型、词表、原生可执行文件和 CPU MNN 所需三个 SO。不是装 APK，主机转换器与特征验证依赖均不推送。

## 复测入口

在项目根目录 PowerShell 执行。转换器使用 WSL 既有 MNN 3.6.2 Python wheel；构建复用项目已有的 [MNN 3.6.2 Android SDK](../../android-mnn-community/README.md)，NDK 28.1.13356709。已保存的设备测试由总实验脚本运行。

```powershell
$mnn = 'experiments/zipformer-titan1-alt/mnn'
& "$mnn/convert.ps1"
& "$mnn/build.ps1"
wsl -d Ubuntu-22.04 -- /home/local/kokoro-backends/.venv/bin/python "/mnt/d/kokora/$mnn/host_encoder.py"
$env:PYTHONPATH = (Resolve-Path 'experiments/zipformer-titan1-npu/cache/.deps').Path
& ./.venv/Scripts/python.exe "$mnn/host_prep.py" --batch
wsl -d Ubuntu-22.04 -- /home/local/kokoro-backends/.venv/bin/python "/mnt/d/kokora/$mnn/host_asr.py"
```

设备工作目录中，`fast.list` 每行是一个 WAV 相对路径，模型目录为 `model/`，预热两条，同一批 WAV 重复两轮：

```sh
LD_LIBRARY_PATH=./lib taskset 80 ./recognize model fast.list 1 2 2
```

`load` 计时覆盖 MNN 三个模块和 token 表初始化。不计 WAV 文件解析和 ADB；`wav` 热态涵盖 Fbank、缓存更新、RNNT decode 和文本组装，包含首块首次实际推理（正式轮前有预热）。`decode_ms` 是就绪块内的处理时间，不含外层 Fbank 喂入和转写拼接。峰值 RSS 与结束 PSS 分别从设备 `getrusage` 和 `smaps_rollup` 读取。
