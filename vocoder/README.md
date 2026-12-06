# Kokoro 生成器：一次 NPU 调用合并 973 个原图节点

用 NP7 的 ncc-tflite 为 MT6897/MDLA 5.0 编译。按预测的声学时长选择最小能容纳的档；一个档对应一次 DLA 调用。CPU 继续计算时长、激励/STFT 幅相和原 iSTFT 尾部。本页给出转换和数值验证方法。手机执行入口见项目根 README。

## 1. 找到值得跨设备的边界

**需求 spec：** 用真实原图和手机热点选择分区，降低整句延迟，不逐算子切换。以同机完整波形、应用层 run 和逻辑边界字节验收。

**技术路线 spec：** 从 conv_post 的输出反向遍历实际依赖，到约定的动态输入止步；保留源 ONNX 的卷积权重、偏置、FC 和各层参数，导出边界 NCT、内部 NHWC 的 TFLite。各候选的 onnx_nodes.json 列明替换的原图节点。

**实验：** 独立 Android CPU 节点 profile（../experiments/android-cpu-profile.json）中，生成器末级 resblocks.3/4/5 合计约 282 ms；noise_res.1 单独约 130 ms。只把 ALBERT 前移会留下这些热点。

| 实图候选 | 保留的依赖 | d=65 的 FP32 输入+输出 | 同轮整句 p50 |
|---|---|---:|---:|
| late-fold：末级 270 节点 | 输入 [1,128,7801]，绑定 af_heart 行 14；19 Conv + 18 Sin | 4,680,600 B | 756.1 ms |
| fused-fold：融合 973 节点 | 51 Conv、2 ConvTranspose、48 个动态音色 FC、48 个 Sin；并入两路 noise_res 及六组 resblocks | 1,639,728 B | 471.3 ms |
| 原始 CPU | 完整原图 | 0 | 951.0 ms |

数值来自 ../experiments/abba/summary.json，每组 10 次热测；融合组整句波形 SNR 43.43 dB。一次应用调用不等于一个编译步骤：静态融合版为 3 个 eDPA 步骤 + 1 个 MDLA 步骤，孤立真机 DLA p50 为 342.53 ms。音色是独立输入：保持另外两路不变，将 af_heart 从行 14 换成行 50，原分区输出改变 20.42%；对应的 TFLite 相对 L2 误差为 0.0453%（fused-fold/style_check.json）。

## 2. 让 Sin 和 stride=6 卷积留在 NPU 内

**需求 spec：** 48 个 Snake 激活不退出设备；保留原始负例，明确近似的有效域和整段误差。

**技术路线 spec：** 检查这些 Sin 的输出只用于平方，因此此处只需 |sin(x)|。先取绝对值，反复执行 min(z, 2k−z) 折叠到 [0,π/2]。令 u=z/π、q=4u(1−u)，用 q(0.775+0.225q) 近似，再保留原图的平方。静态版起始裁剪为 16π；动态桶将实测超出范围的 resblocks.1/Sin_5 扩到 32π。这是有界 Snake 近似，不替换激励和相位支路其余三个 Sin。

**实验：** late-native/compile.log 中，18 个原生 SIN 均被拒绝；late-poly/compile.log 中，用 FLOOR 做周期缩减也被拒绝。折叠版成功编译。静态融合版的 48 处中有一处在默认句超过 16π（最大 64.69）；实际 NPU 结果对原分区相对 L2 为 0.0596%，接回同一 iSTFT 后 SNR 为 43.45 dB。

另一个障碍是 noise_convs.0 的 K=12、stride=6。先按原图补零，把相邻 6 个时间样本无损 reshape 到通道轴；按相同顺序重排权重，得到 K=2、stride=1 的等价卷积，无需 host 干预。左边界 reflection_pad 由抽取第 2 个时间位置并拼回开头实现。

## 3. 一个 DLA 支持一个时长区间

**需求 spec：** 支持 d≤D 的实际语句。不得截断输入、写死音色或改变末端边界。多个容量用于减少空算，不把一次声学推理切成多次 run。d 是各 token 预测时长之和，不是 token 数；该模型产生 600d 个样本（24 kHz）。

**技术路线 spec：** bucket.py 定义物理布局。原图三个输入及一个输出均为 FP32：

1. /decoder/decoder/decode.3/Div_4_output_0：[1,512,2d]。
2. /decoder/decoder/generator/Concat_3_output_0：[1,22,120d+1]，STFT 幅相。
3. /decoder/Slice_output_0：[1,128]，本句解码器音色。
4. 输出 /decoder/decoder/generator/conv_post/Conv_output_0：[1,22,120d+1]。

校验时间关系、声道数和范围，**逐通道**右补零到 2D / 120D+1。DLA 第四口 bucket_info 由宿主生成，长度 140D+3：前两项分别为 20D/(20d) 和 (120D+1)/(120d+1)，随后拼接长度 20D、120D+1 的前缀 0/1 掩码。有偏置的内部层会重新产生无效值，因此每个邻域卷积前都保证无效帧为零，AdaIN 均值和方差掩去填充并用比值校正分母。输出按通道裁回 120d+1。FP16 档仅更改 DLA 的物理精度，不改模型的公开 dtype。

| 容量 D | 目录（包含 late.tflite、late.dla、compile.log） | 物理 I/O | NCC 估算 DRAM | 内部步骤 |
|---:|---|---|---:|---|
| 32 | bucket32-fold | FP32 | 51M | 4 eDPA + 1 MDLA |
| 65 | bucket-fold | FP32 | 65M | 4 eDPA + 1 MDLA |
| 128 | bucket128-fold | FP32 | 91M | 4 eDPA + 1 MDLA |
| 200 | bucket200-fold-fp16io | **FP16** | 117M | 2 eDPA + 1 MDLA |

D=200 对应最多 5.0 s 波形；更长输入走原始动态 CPU。不切分声学时间，以免改变 AdaIN。最初的 FP32 大档 bucket200-fold 因 eDPA Cast + Relayout 不支持 1×1×22×24001 未产出 DLA；显式 FP16 物理 I/O 后原生编译通过。半精度档测试输入是 .f16，原始 FP32 参考始终为 reference.f32。各档 reference.json 列出物理端口顺序和形状；编译器 DRAM 估算不是整机峰值。

**有效时长实验：**
- Hello world.（d65）、Hi.（d51）、Hi. 2× 速（d26）用同一 65 桶，TFLite 接回原始尾部后对同版本 CPU 整句波形的相对 L2 分别为 0.262%、0.248%、0.441%。d51 只补零、裁剪而不掩码的负对照波形误差达 **39.87%**（7.99 dB），正确掩码后为 52.10 dB。原始结果见 bucket-fold/{hello,hi,fast}/*quality.json。
- 用真实中间张量裁出 d=1、2、64、65，以同输入的动态原分区作对照，TFLite 子图相对 L2 均 <0.04%（bucket-fold/edge_checks.json）。这是端点测试，而不是四句语音。
- Hello world. Good morning. 实际 d92，在 128 桶的 TFLite 分区相对 L2 为 0.0333%；手机整句 p50 从 1450.0 ms 降至 875.1 ms，SNR 42.17 dB（../experiments/auto92-abba/summary.json）。5秒档的独立验收句在 bucket200-fold-fp16io/long/：47 tokens、d146、87,600 样本，含原始 CPU 波形与输入。手机端 200 桶以一次调用将整句 p50 从 2258.1 ms 降至 1367.2 ms（1.65×），波形 SNR 41.77 dB，逻辑传输 2,577,950 B，见 ../experiments/auto146-abba/summary.json。
- 原始语义基线用 ORT 1.23.2，TFLite 导出与切口探针用 ORT 1.32.0。隔离近似误差时使用同一版本、同一切口、同一尾部。手机完整 CPU/DLA 比较独立于桌面结果。

## 重建与验证

在项目根目录 PowerShell 执行。先按 ../baseline/README.md 下载权重并生成固定夹具。导出复用 ../encoder/tflite_graph.py 和锁定依赖；../device/compile_dla.sh 使用 WSL NP7 SDK 7.0.8。

~~~powershell
uv venv --python 3.12 encoder/.venv
uv pip install --python encoder/.venv/Scripts/python.exe -r encoder/requirements.txt
$py = "encoder/.venv/Scripts/python.exe"

# 编译输入图，复算短句和负对照
& $py vocoder/build_late.py --scope bucket --sin fold
& $py -X utf8 vocoder/check_bucket.py --case hi
& $py -X utf8 vocoder/check_bucket.py --case fast
& $py -X utf8 vocoder/check_bucket.py --case hi --without-masks
& $py vocoder/check_edges.py

# fixture 只用于验证，不固化声学数据和音色
& $py vocoder/build_late.py --scope bucket --sin fold --capacity 32 --fixture vocoder/bucket-fold/fast
& $py vocoder/build_late.py --scope bucket --sin fold --capacity 128
& $py vocoder/build_late.py --scope bucket --sin fold --capacity 200 --half-io
baseline/.venv/Scripts/python -X utf8 vocoder/long_fixture.py

foreach ($dir in "bucket32-fold","bucket-fold","bucket128-fold","bucket200-fold-fp16io") {
  $base = "/mnt/d/kokora/vocoder/$dir"
  wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$base/late.tflite" "$base/late.dla" --relax-fp32
  if ($LASTEXITCODE -ne 0) { throw "NCC failed for $dir" }
}
~~~

要复现实测采用的 d92 长句切口，加参数 --fixture hybrid/build/long。也可指定任何有 input_ids、style、speed 的 .npy 或无头 .bin 目录；容量必须覆盖该句实际 d。早期对照用 --scope late --sin fold 与 --scope fused --sin fold。check_style.py 测试独立音色端口；check_waveform.py vocoder/fused-fold --raw device/observed/fused_fold.device.f32 将真实 NPU 输出喂给原 iSTFT。手机整句编排、超界回退及计时见 ../hybrid/。

