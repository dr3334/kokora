# Titan_1：约 15 秒中文夹英语的双人对话

[台词](dialogue.json) · [真机原始数据](evidence/summary.json) · [三路 WAV 打包](evidence/dialogue-three-backends.zip)

## 台词

| 角色 | 内容 |
|---|---|
| 小北（zf_xiaobei） | 明天的 demo 准备好了吗？先试一遍。 |
| 云希（zm_yunxi） | 好了。打开 Settings，然后点 Continue。 |
| 小北 | 我听见了。Hello world，中文也很清楚。 |
| 云希 | 那就按 Save。明天见，bye！ |

## 需求 spec

合成约 15 秒的中英夹读对话，要有两个音色和四个完整话轮。比较 Titan_1 的 CPU＋NPU、社区 MNN 和 sherpa-onnx 在相同音素、音色和语速下的整段 wall-clock；保留同输入的三个 WAV、分轮时序和 NPU 调用数。既不截断音频，也不在事后拉伸时间。

## 技术路线 spec

- 在 WSL 用既有 sherpa-onnx 和两份词典将每轮文本拆成 Kokoro 音素，拒绝被跳过的词；核对社区和原模型的音素 ID 一致。从同一份 ModelScope 音色包取 zf_xiaobei、zm_yunxi。Sherpa 模型只修改音色数和音色名元数据，运行图和权重不变。
- 先用 WSL 校准一个共享语速，安卓三路都用该值，不为任一路单独调速度。每轮之间在主机拼接时插入相同的 140 ms 静音；只做 PCM16 编码，不归一化、不添加背景音。每轮另保存原始 FP32 PCM。
- Titan_1 为 MT6897、arm64-v8a，固定 CPU 4–7、4 个线程。NPU 与 Sherpa 各复用一个会话；社区 MNN 由于前轮出现过模块变长崩溃，每轮重建会话。NPU 使用已有部署，没有覆盖模型或系统设置；MNN 和 Sherpa 用 ADB 流送到内存。
- wall-clock 是单次独立试跑从启动模型到四轮原始 PCM 文件写完，不含模型传输、主机 G2P、最后拼接和 WAV 导出。NPU 由 Android time 包住进程，MNN 和 Sherpa 用各自进程内单调时钟，因此 NPU 还含小量进程启动与退出开销。推理合计是四轮计时之和，不等同于四轮预热后的中位数。

## 复现

在项目根目录的 PowerShell 执行（使用既有 WSL 模型、ADB 设备及 NDK）：

~~~powershell
wsl.exe -d Ubuntu-22.04 --exec bash -lc '~/kokoro-backends/.venv/bin/python /mnt/d/kokora/experiments/android-dialogue-15s/prepare.py'
./experiments/android-mnn-community/build.ps1
./experiments/android-three-backends/build.ps1
./.venv/Scripts/python.exe experiments/android-dialogue-15s/run_device.py
~~~

结果目录：[NPU WAV](evidence/dialogue-smart.wav) · [MNN WAV](evidence/dialogue-mnn.wav) · [sherpa-onnx WAV](evidence/dialogue-sherpa.wav)。

## 真机结果

共享语速 1.15173，四轮原始音频分别为 4.100、3.375、4.325、2.825 秒，加三处 140 ms 间隔后都是 15.045 秒、361,080 点，无削波。NPU 的四轮各命中一次生成器，没有额外时长探测。

| 后端 | 四轮模型合计 | 启动到最后一轮输出 |
|---|---:|---:|
| CPU＋NPU | 4.936 秒 | 6.720 秒 |
| sherpa-onnx CPU | 9.030 秒 | 10.135 秒 |
| 社区 MNN CPU | 13.120 秒 | 14.291 秒 |

共同文本前端未跳过词。独立 SenseVoice 回听在三路均识别出 demo 和 Hello world，但将 Settings、Continue、Save 转写错误；这几个英文按钮词应直接试听，不以回听转写当听感评分。[NPU 转写](evidence/smart.asr.txt) · [Sherpa 转写](evidence/sherpa.asr.txt) · [MNN 转写](evidence/mnn.asr.txt)。
