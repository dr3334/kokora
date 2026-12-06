# 输出 iSTFT：65 帧档在同一次 Neuron 调用内直接生成 PCM

65 档把原生成器之后的 **45 个 ONNX 节点**并入同一计算区域，从 973/2,463 扩到 1,018/2,463。返回的不是 22 通道频谱，而是可以直接裁到实际段长的波形。**实际收益是更少的数据交换；两轮热计时没有显示稳定的额外加速。** 其他三档也已编译、上机测试；默认保留频谱输出。

## 需求 spec

不增加应用 NPU run；新 DLA 的物理输入、动态音色和掩码保持原约定。每段必须返回精确的 `600d` 个有效样本。按同机原始 FP32 波形比较，不做音量归一或时间校准；四句留出分别验收 35 dB。按实际接口缓冲区记录输入＋输出，不拿它冒充总线计数器。

## 技术路线 spec

[build.py](build.py) 在末个 NHWC 卷积的输出接入 `exp(logmag)` 和相位。NCC 不接受原生 Sin：先用关于奇数倍 π/2 的反射缩小自变量，再用低阶多项式计算有符号的正弦/余弦。发布的 65 档在多项式前把折叠后的输入限制在 ±π/2，避免极端输入导致高次项外推；它是有界近似，不是任意相位下精确的三角函数。

复用源权重的 20 点逆变换基与 overlap-add 包络；把步长 5 的转置卷积、首尾裁切改写成输出 5 通道的普通卷积。先屏蔽补齐的频谱帧再叠加，保留首端原有缩放与边缘行为。输出物理布局为 `[1,1,120×容量,5]`，宿主只需 reshape、按真实时长 slice。其他三档走原 ONNX 波形重建，不来回跨 NPU；[按档打包](../hybrid/guard_vocoder.py)和[发布配置](../hybrid/package_config.py)共用容量定义。

## 真机交错比较

两个条件都使用同样的智能分段、CPU 并行 STFT、4 个 ORT 线程和绑核设置。先做四档全融合探索；再对最终版本（仅 65 档融合，含有界保护）做一轮独立 ABBA。每模式、每输入预热后各取 6 个样本。下表时长是**整段 p50**，并非仅计 NPU。

| 实际帧 / 容量 | 探索：频谱 → 全融合 PCM，ms | 发布复测：全频谱 → 按档选择，ms | 发布边界 B / 输出 SNR |
|---|---:|---:|---:|
| 26 / 32 | 228.5 → 239.2 | 232.4 → 235.5 | 825,532 / 42.00 dB |
| 65 / 65 | 452.7 → 444.6 | 446.8 → 448.1 | **1,145,652 / 42.90 dB** |
| 92 / 128 | 820.5 → 840.4 | 837.5 → 823.2 | 3,300,028 / 42.17 dB |
| 146 / 200 | 1,285.2 → 1,304.8 | 1,269.4 → 1,302.9 | 2,577,950 / 41.77 dB |

65 档输入仍为 989,652 B；输出从 **686,488 B 降为 156,000 B**，少 77.3%，输入输出总计少 31.6%。同档发布复测 p95 为 469.5 → 466.2 ms。其他三档的发布输出与全频谱对照逐值相同。各档均为一次 NPU run。[四档探索时序](abba/summary.json) · [最终按档策略时序](release-abba/summary.json)。

固定调用发布 65 档 DLA，用含不同音色的四条留出对照手机原图：39,000 / 30,600 / 33,000 / 18,600 个样本，对应 SNR **42.90 / 40.72 / 42.75 / 40.98 dB**。[留出核验](release65/heldout.json) · [真机路由与字节数](release65/phone.jsonl) · [WSL 编译计划](release65/compile.log)。

## 重建发布档与复测

在项目根目录的 PowerShell 运行；需要已重建的[原始 65 档 TFLite](../vocoder/README.md)、encoder 虚拟环境、WSL NP7 和授权的 MT6897 设备。

~~~powershell
encoder/.venv/Scripts/python.exe -X utf8 waveopt/build.py 65 vocoder/bucket-fold/late.tflite waveopt/release65/wave.tflite
wsl -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/kokora && bash device/compile_dla.sh waveopt/release65/wave.tflite waveopt/release65/wave.dla --relax-fp32'
.venv/Scripts/python.exe -X utf8 segmentation/package.py
.venv/Scripts/python.exe -X utf8 hybrid/synthesize.py --install --output hello.wav
.venv/Scripts/python.exe -X utf8 waveopt/check_holdout.py waveopt/release65
~~~

最后一条核对已保存的四组真机输出。新一轮设备计时使用 [benchmark.py](benchmark.py)：传入全频谱、候选两个部署目录以及 `--label selected --dest 新结果目录`；候选目录需包含 [inputs](inputs)、af_heart 的 `voice.bin`，两者均使用 `smart.onnx`。全频谱图用 `segmentation/package.py --base hybrid/build/bucket.onnx --dest waveopt/smart-spectral.onnx` 生成，并配四个原频谱 DLA。比较目录应与正在使用的部署隔离。
