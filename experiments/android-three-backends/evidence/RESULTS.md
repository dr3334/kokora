# Titan_1：三种后端的真机数据与音频

4 个 CPU 线程、CPU 4–7、相同音素与 af_heart；音频为 24 kHz 单声道 PCM16。

## 热推理 p50 / p95（ms）

| 音频时长 | CPU＋NPU | 社区 MNN | sherpa-onnx |
|---|---:|---:|---:|
| 0.650 s | 233 / 253 | 631 / 675 | 446 / 455 |
| 1.625 s | 463 / 474 | 1453 / 1507 | 1143 / 1172 |
| 2.300 s | 861 / 873 | 2176 / 2243 | 1627 / 1647 |
| 3.650 s | 1312 / 1347 | 3566 / 3665 | 2585 / 2625 |

## 启动模型到音频写完：wall-clock 中位数（ms）

| 音频时长 | CPU＋NPU | 社区 MNN | sherpa-onnx |
|---|---:|---:|---:|
| 0.650 s | 2140 | 1061 | 1490 |
| 1.625 s | 2350 | 1964 | 2153 |
| 2.300 s | 2770 | 2597 | 2745 |
| 3.650 s | 3260 | 3856 | 3718 |

## 同句对听

| 音频时长 | CPU＋NPU | 社区 MNN | sherpa-onnx |
|---|---|---|---|
| 0.650 s | [CPU＋NPU WAV](audio/d26-hybrid.wav) | [社区 MNN WAV](audio/d26-mnn.wav) | [sherpa-onnx WAV](audio/d26-sherpa-onnx.wav) |
| 1.625 s | [CPU＋NPU WAV](audio/d65-hybrid.wav) | [社区 MNN WAV](audio/d65-mnn.wav) | [sherpa-onnx WAV](audio/d65-sherpa-onnx.wav) |
| 2.300 s | [CPU＋NPU WAV](audio/d92-hybrid.wav) | [社区 MNN WAV](audio/d92-mnn.wav) | [sherpa-onnx WAV](audio/d92-sherpa-onnx.wav) |
| 3.650 s | [CPU＋NPU WAV](audio/d146-hybrid.wav) | [社区 MNN WAV](audio/d146-mnn.wav) | [sherpa-onnx WAV](audio/d146-sherpa-onnx.wav) |

[下载全部 WAV](titan1-kokoro-wav.zip) · [原始统计](summary.json)
