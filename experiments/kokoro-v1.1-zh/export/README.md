# Kokoro v1.1-zh｜官方权重与 FP32 基线

`model.onnx` 是**官方 v1.1-zh 权重 + 既有 release ONNX 运算布局**，不是 v1.0 模型改名，也不是社区 ONNX 直接重命名。保留原 Smart/NeuroPilot 切口、CPU STFT/iSTFT、AND/时长控制和无随机激励策略。此处只验证模型和 CPU 数值语义；不做真机测速、不改默认部署。若要匹配官方 Torch 音量，在已合成的 F32 上做统一 `× float32(2/3)`，这不改变 DLA ABI。

## 来源与制品

- [ModelScope 官方仓库镜像](https://modelscope.cn/models/hexgrad/Kokoro-82M-v1.1-zh)、[Hexgrad 官方模型卡](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)；[ModelScope 记录](../source/sources.json)的固定修订 `3bb92ed837a15179e8ccae96912cf71b196279ee`。本地 `kokoro-v1_1-zh.pth` 327,247,856 B，SHA-256 为 `b1d8410fa44dfb5c15471fd6c4225ea6b4e9ac7fa03c98e8bea47a9928476e2b`，与 ModelScope LFS 清单及发布页指纹前缀一致。config 取同修订，词表不复用 v1.0。
- [制品校验值与 ABI](export-provenance.json)：`model.onnx` 325,532,232 B、IR 9、opset 20；数据图另保留一份独立的 [ONNX Community v1.1-zh 镜像](https://modelscope.cn/models/onnx-community/Kokoro-82M-v1.1-zh-ONNX)（修订 `ef182a64cb117e083b862b9d6f09fe229661e31c`）。社区版为原始随机激励及不同 Conv iSTFT 路径，仅作独立验证，不作为 NPU 对拍基线。
- [安全读取脚本](checkpoint_fp32.py)只接受公开检查点中的 FP32 storage 与经允许的容器／tensor 重建对象；[移植脚本](transplant.py)由实际 producer/consumer 和原参数逐一确定映射，[完整权重映射](weight-map.json)保留每项来源。**546/548 个检查点张量**供 ONNX 使用；仅未使用的 ALBERT pooler 权重和偏置不在图中，所有 548 个张量在官方 Torch KModel 中核对为逐值一致。处理了原 FP32 线性权重转置、Conv/TConv weight norm、六个双向 LSTM 的 ONNX gate 排布及 48 个折叠的 Snake `1/alpha` 常量。保留的是既有结构常量（动态形状、Hann、iSTFT 逆基等），不是旧权重。

## 动态边界

| 用途 | 张量名 | 类型与形状 |
|---|---|---|
| token 序列 | `input_ids`（0 为 BOS/EOS，ModelScope v1.1-zh 词表） | INT64 `[1,L]` |
| 音色 | `style` | FP32 `[1,256]` |
| 语速 | `speed` | FP32 `[1]` |
| 模型内 token 时长 | `/encoder/Gather_output_0` | INT64 `[L]` |
| 生成器声学特征 | `/decoder/decoder/decode.3/Div_4_output_0` | FP32 `[1,512,2d]` |
| STFT 幅相 | `/decoder/decoder/generator/Concat_3_output_0` | FP32 `[1,22,120d+1]` |
| 解码器音色半向量 | `/decoder/Slice_output_0` | FP32 `[1,128]` |
| 生成器频谱 logits | `/decoder/decoder/generator/conv_post/Conv_output_0` | FP32 `[1,22,120d+1]` |
| 原始 PCM | `waveform` | FP32 `[1,600d]`，24 kHz |

## 核对结果：同激励时与官方 Torch 高度一致

1. [独立 FP32 ONNX 对拍](parity-onnx.json)涵盖三条真实中文输入（d=98/150/181）。时长逐 token 一致，声学切口约 **129.4 dB**，音色半向量逐位一致；固定为同一个 STFT 幅相输入后，生成器末端频谱 **128.54–132.72 dB**。
2. 既有 release 尾部在中间窗口不做 Torch 默认逐点 Hann overlap-add 归一，20 点 Hann、hop 5 的窗口平方和为 **1.5**。实测原 release PCM 的 RMS 恰为独立默认 iSTFT 数学参考的 **1.499999955–1.499999961×**。统一乘 `2/3` 后三条样本达到 **124.86 / 126.36 / 126.82 dB**，最大绝对差 **3.29×10⁻⁶**，主要出现在前 10 点；这不是声明任意人工边界输入都精确等价。
3. 社区 ONNX 的两个 ConvTranspose 逆基采用不同的约定：实部、符号转换后的虚部分别乘单边频谱权重 `[1,2,…,2,1]` 才与 release 逆基乘 4 一致，最大差 `1.31×10⁻⁸ / 1.49×10⁻⁸`。社区路径还未用默认 `torch.istft` 的窗口归一。即使激励对齐，该社区导出也不能作为官方默认波形参考；脚本保留了这个反例。
4. [原始官方检查点 Torch 验证](parity-torch.json)使用 Kokoro 0.9.4、Torch 2.9.1+cpu、Transformers 4.55.4、`disable_complex=False`。两条中文样本的时长一致；以同一 STFT 幅相进入生成器、并将确定性 ONNX PCM 乘 `2/3` 后，d=98/150 分别为 **100.03 / 97.10 dB**，最大差 **4.17×10⁻⁶ / 8.25×10⁻⁶**。保留自然 Torch 随机激励的两条 WAV（固定记录的 Torch RNG seed）；自然随机与部署确定性激励不是同噪声，不能用逐点 SNR 评价部署质量。

| 夹具 | 独立 Hann iSTFT（ONNX 频谱） | 官方 Torch 自然合成 | 官方 Torch 对齐激励 |
|---|---|---|---|
| zh_short，2.450 s | [WAV](reference/zh_short-independent-hann-istft.wav) | [WAV](reference/zh_short-torch-checkpoint-seeded.wav) | [WAV](reference/zh_short-torch-common-excitation.wav) |
| zh_medium_short，3.750 s | [WAV](reference/zh_medium_short-independent-hann-istft.wav) | [WAV](reference/zh_medium_short-torch-checkpoint-seeded.wav) | [WAV](reference/zh_medium_short-torch-common-excitation.wav) |

## 复现

从 `D:\kokora` 执行。若已有制品，按 [项目报告](../README.md) 选运行方式；下面的移植命令会重新生成本实验目录的 `model.onnx`，不要用来覆盖已部署模型。

~~~powershell
$p = 'experiments/kokoro-v1.1-zh'
.venv/Scripts/python.exe -B "$p/source/fetch.py"
.venv/Scripts/python.exe -B "$p/export/transplant.py"
.venv/Scripts/python.exe -B "$p/export/parity_onnx.py"
.venv/Scripts/python.exe -B "$p/export/prepare_torch_oracle.py"
& "$p/fixtures/.frontend/Scripts/python.exe" -B "$p/export/parity_torch.py"
~~~

独立 ONNX 下载自 [固定修订的 ModelScope API](https://modelscope.cn/api/v1/models/onnx-community/Kokoro-82M-v1.1-zh-ONNX/repo?Revision=ef182a64cb117e083b862b9d6f09fe229661e31c&FilePath=onnx%2Fmodel.onnx)；路径 `modelscope-onnx.onnx`。Torch 验证不使用音素化模块，从已固定的 [夹具](../fixtures/manifest-zh.json) 读真实 token/voice/语速。同激励对照用 NPZ 原始数据重放，对比独立图的训练权重和还原结果，而非核对两份人为缩放的 WAV。
