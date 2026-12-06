# Kokoro v1.1 中文版 · Titan 1 NP7 转换实验

首次使用请看[新机快速开始](../../README.md#新机快速开始)。本页保留实验结果和逐步转换命令，供定位问题和复测。

**官方 v1.1 中文权重已按原 NP7 四档路线转换并上板。** 五条普通话对照的热推理 p50 比同机 CPU 缩短 **51%–59%**；相对同图 CPU 的 SNR 为 **39.95–48.70 dB**，所有样本无削波。建议先听正常语速的[女声短句](titan-zh-01/d200-npu.wav)和[分段长句](titan-zh-01/long-npu.wav)。实验候选可单独使用，没有更换默认模型、部署或路由。

## Titan 1 真机结果

CPU 与 NP7 每个条件各 **12 次热推理**，两个块各取 6 次（每块先预热 2 次），第二块反序。设备电池读数 35–38 °C；四线程固定在 CPU 4–7；计时从已加载会话执行合成到生成 PCM，不计读输入文件、初始化、写盘或播放。峰值 RSS 为两块中较高的进程 max RSS，包含映射及 ORT 分配，不等于 NPU 专用内存。

| 输入 / 音色 | 有效 d → DLA | 音频 | CPU 热 p50/p95 | NP7 热 p50/p95 | NP7 峰值 RSS | NP7 RTF p50 | 同图 CPU SNR |
|---|---|---:|---:|---:|---:|---:|---:|
| 谢谢。 / zm_010，1.50× | 31 → 32 | 0.775 s | 0.565 / 0.706 s | 0.246 / 0.273 s | 443.5 MiB | 0.318 | 48.70 dB |
| 好。 / zf_094，1.35× | 64 → 65 | 1.600 s | 1.099 / 1.190 s | 0.448 / 0.464 s | 447.0 MiB | 0.280 | 45.57 dB |
| 你好。 / zf_094 | 98 → 128 | 2.450 s | 1.739 / 1.828 s | 0.845 / 0.868 s | 451.5 MiB | 0.345 | 39.95 dB |
| 请坐，我给你倒杯水。 / zf_094 | 150 → 200 | 3.750 s | 2.718 / 2.808 s | 1.326 / 1.362 s | 455.5 MiB | 0.354 | 44.86 dB |
| 欢迎来到语音实验…… / zf_094 | 146 / 160 / 189 → 200 / 200 / 200 | 12.375 s | 9.375 / 9.475 s | 4.172 / 4.226 s | 455.9 MiB | 0.337 | 45.14 dB |

- **音质与断句。** 短句各提交一次 NPU；长句一次只估时、三次实际提交，切点与同机 CPU 一致。每段均过 35 dB 门槛，长句三段分别为 44.13 / 45.43 / 45.82 dB；浮点无超幅、PCM16 无满幅饱和。NP7 与 CPU 波形并非逐位相同。SenseVoice 对正常语速短句和长句各回识别一对，去标点后 CPU 与 NP7 均为 0 字错；它检查漏字、错字，不代替自然度试听。
- **.ort mmap 和原切点逐段输出。** 同一长句各做一次新进程兼容性对照：进程入口到本地消费线程读到首个 PCM16 的时间为离线 ONNX 整句交付 **6.210 s**，双开 **2.427 s**；最后一包分别为 **6.212 s** 和 **5.203 s**。故意给缺失的 .ort 文件能回退 ONNX 并继续按段输出。三条路径的 297,000 点 FP32 与实收 PCM16 均逐位一致、切点不变。这是单次兼容性实测，不是稳定的冷启动分位数；端点为 PCM 消费者，未接 P13 AudioTrack 服务测扬声器首音，本轮未改设备音量。
- **中英补充试听。** [「你好，Hello world。」](titan-zh-01/mixed-smoke/mixed-npu.wav) 单次真机命中 D128，122 帧、3.050 s；相对同机 CPU **44.42 dB**、无削波。单列为[冒烟验证](titan-zh-01/mixed-smoke/result.json)，不并入上表。

[逐次结果、CPU RSS、档案和分段](titan-zh-01/results.json) · [真机执行命令](titan-zh-01/commands.jsonl) · [SenseVoice 复核](titan-zh-01/asr/asr.json) · [长句 CPU 对照](titan-zh-01/long-cpu.wav) · [短句 CPU 对照](titan-zh-01/d200-cpu.wav)

## 需求 spec

用 [ModelScope / hexgrad / Kokoro-82M-v1.1-zh](https://modelscope.cn/models/hexgrad/Kokoro-82M-v1.1-zh) 的权重和中文音色，复用之前通过验收的 NP7 四档路线。交付可复现的图和归档、Titan 1 同机 CPU 对照、普通话及长句试听；区分移植差异和 NPU 计算误差。模型、路由和 APK 保持原部署；实验只写入本目录及新建的设备临时目录。

## 技术路线 spec

1. **固定源和前端。** 核对官方 checkpoint、配置与音色，使用 v1.1 词表和对应的 Misaki 中文 G2P。官方音色包按 `内容音素数−1` 取行；给旧 smart CLI 的音色包增加一行前缀，使其按 `内容音素数` 取到完全相同的向量。输入为 `input_ids` INT64 `[1,L]`（含首尾 0）、`style` FP32 `[1,256]`、`speed` FP32 `[1]`；输出为 24 kHz 单声道。参考 `fixtures/` 下的实际音素、音色行、切点和语速。
2. **旧图只复用执行拓扑。** 将官方中文 checkpoint 权重映射到旧版已验证的动态 ONNX 图，按算子适配权重布局；用独立 v1.1 ONNX 验证时长、声学切口和同激励频谱。继承旧实验的确定性激励；旧逆变换的增益比官方默认 Hann 归一化算法高 1.5 倍，因此两条实验图在 DLA/CPU 汇合后乘同一个 FP32 `2/3`。不更改 DLA 或动态切点。NP7/CPU 同图 SNR 不等于对含随机激励的原版波形 SNR。
3. **保持四档和计算边界。** CPU 继续计算文本、时长、对齐、声学前段及激励；低于或等于 200 帧的单段选能容纳实际 d 的最小档。生成器切口接收声学 FP32 `[1,512,2d]`、激励 FP32 `[1,22,120d+1]` 和音色 FP32 `[1,128]`；第四个掩码/尺度张量在静态档为 `[1,140D+3]`。原 NP7 算子路径采用范围折叠后近似 Sin、有效帧掩码、保留 ONNX CPU 分支。
4. **同机 A/B。** Titan 1（MT6897），固定四线程、CPU 4–7，CPU 和 NP7 使用同一 PCM 生成接口、前端、声学参数和 smart 切点。热推理通过进程内重复测量，不含写 WAV；同时核对真实归档、提交、有效帧、峰值进程 RSS、电池温度和实时因子。针对 NP7 浮点/混合精度的同图数值差异，按既有每段 ≥35 dB 且不削波；`.ort` mmap/逐段输出作为交付改动，另须与 NP7 ONNX 整段交付逐位一致。

| 档 | 物理声学输入 | 物理激励输入 | 音色 / 掩码 | DLA 物理输出 |
|---|---|---|---|---|
| 32 | `[1,512,64]` | `[1,22,3841]` | `[1,128]` / `[1,4483]` | FP32 频谱 `[1,22,3841]`；CPU iSTFT |
| 65 | `[1,512,130]` | `[1,22,7801]` | `[1,128]` / `[1,9103]` | FP32 波形 `[1,1,7800,5]`；DLA 内融合 iSTFT |
| 128 | `[1,512,256]` | `[1,22,15361]` | `[1,128]` / `[1,17923]` | FP32 频谱 `[1,22,15361]`；CPU iSTFT |
| 200 | `[1,512,400]` | `[1,22,24001]` | `[1,128]` / `[1,28003]` | FP16 频谱 `[1,22,24001]`；CPU iSTFT |

D200 的四个物理输入都是 FP16；其余三档输入是 FP32。DLA 的物理大小不能用未 padding 的 d 计算。

## 复现

从 `D:\kokora` 执行。先按[权重导出说明](export/README.md)与[夹具说明](fixtures/README.md)准备模型和输入，再构建到新目录。环境使用既有 WSL Ubuntu 22.04 下的 NP7 编译器和项目的 Windows Python 环境。

```powershell
.\encoder\.venv\Scripts\python.exe -B experiments/kokoro-v1.1-zh/build_np7.py --model experiments/kokoro-v1.1-zh/export/model.onnx --abi experiments/kokoro-v1.1-zh/release-abi.json --fixture experiments/kokoro-v1.1-zh/fixtures/buckets/d32/onnx --out experiments/kokoro-v1.1-zh/np7-rebuild
.\encoder\.venv\Scripts\python.exe -B experiments/kokoro-v1.1-zh/match_istft_gain.py experiments/kokoro-v1.1-zh/np7-rebuild experiments/kokoro-v1.1-zh/np7-rebuild-gain
.\.venv\Scripts\python.exe -B experiments/kokoro-v1.1-zh/verify_np7.py --build experiments/kokoro-v1.1-zh/np7-rebuild-gain --cases experiments/kokoro-v1.1-zh/titan-cases.json --out experiments/kokoro-v1.1-zh/titan-new --p12-case long --reps 12
```

[切图 ABI](release-abi.json) · [构建命令](np7-candidate/commands.json) · [图、TFLite、DLA 校验值](np7-candidate/assets.json) · [最终离线 ONNX 和 .ort 校验值](np7-official-gain/offline-assets.json) · [夹具及真机条件](titan-cases.json)

## 过程记录

- [官方 checkpoint](source/sources.json) 修订 `3bb92ed837a15179e8ccae96912cf71b196279ee`，`327247856` B，SHA-256 `b1d8410fa44dfb5c15471fd6c4225ea6b4e9ac7fa03c98e8bea47a9928476e2b`。映射 546 / 548 个权重张量；另两个为未执行的 BERT pooler。留存[映射脚本](export/transplant.py)、[张量映射清单](export/weight-map.json)、[独立导出对照](export/parity-onnx.json)。同激励下，三个中文样本在频谱切口为 128.5–132.7 dB。官方默认 iSTFT 的独立算法对照，电平校正后为 124.86–126.82 dB；这项检查固定了输入频谱，不包含随机激励差异。
- 另以官方 checkpoint 的 [PyTorch KModel](export/parity-torch.json) 核对两句普通话：时长向量完全一致；固定同一 STFT 激励时，校正后的 ONNX 波形与 KModel 为 **97.10 / 100.03 dB**。官方默认随机激励与实验图的确定性激励不同；两者的独立生成样本供试听，不要求逐位一致。[官方默认激励试听“请坐，我给你倒杯水”](export/reference/zh_medium_short-torch-checkpoint-seeded.wav)
- 首次出口夹具“好。”在正常速度测得 d=86，不能用于 D32。保留[拒绝日志](np7/export-32.log)；换成经真实时长预测为 d=31 的男声“谢谢。”（1.50 倍速）再出口，不靠裁断输入骗过切图检查。
- 四个 TFLite 图各切出 973 个生成器节点。[NCC D32](np7-candidate/compile-32.log)、[D65](np7-candidate/compile-65.log)、[D128](np7-candidate/compile-128.log)、[D200](np7-candidate/compile-200.log) 留存原始计划和编译器内存估算。四个计划均执行 MDLA 5.0，另有 eDPA 步骤；最终是否命中以设备调用记录为准。
- [未校正电平的冒烟记录](titan-smoke/results.json) 保留。最终候选用[同一套 DLA](np7-official-gain/assets.json)、两张新拼接图和在 Titan 1 上导出的离线模型；不将冒烟结果混入最终统计。
