# P2｜声学 Decoder 末块 + D65 PCM

## 需求 spec

- 真实声学卷积迁移，不单独提交 NPU。只有原本落在 65 档且幅相与声学长度匹配的 d=33…65 走融合候选；32/128/200 档、越界分段及原 CPU 回退保持原路径。
- 按真实音色与帧长处理 AdaIN 和卷积边缘；不把未清零的补帧算入均值/方差和后续卷积。
- Android Titan 1 同句逐样点比较，声长 S=600d，有限、未新增削波、对同机原 FP32 ≥35 dB，整句热 p50 至少改善 5%，p95 不回退，应用每段仍只调用一次 NPU。

## 技术路线 spec

- 切在 /decoder/decoder/Concat_4_output_0，CPU 输出 FP32 [1,1090,d]，来自 decode.2 的 1024 通道、ASR residual 的 64 通道、F0 和噪声各 1 通道。此张量只给 decode.3；该块的输出 [1,512,2d] 只给 generator LeakyRelu；CPU 激励/STFT 独立，不要求中间声学输出。
- 迁移原图 37 个节点：两个动态音色 AdaIN、LeakyReLU、分组 s2 K3 转置卷积、后续 K3 1090→512 和 512→512、K1 残差路径及求和除以 sqrt(2)。D65 三个标准卷积标称合计 356,162,560 MAC；不含其他操作或实现层稀疏/填充。
- 对 1090 组转置卷积，用偶样本 x[i]*w[1]+b 与奇样本 x[i]*w[2]+x[i+1]*w[0]+b 交错，再清除补齐区域；最后一个有效奇样本的 x[i+1] 为零。shortcut 先做无偏置 1×1 卷积再重复最近邻帧。由既有的 20D 掩码每隔 20/10 点得到 d/2d 的有效掩码；AdaIN 沿用 20D/(20d)=D/d。
- 保留公开 4 个输入、1 个输出。实验 65 档四个输入：[1,1090,65] 283,400 B、[1,22,7801] 686,488 B、[1,128] 512 B、[1,9103] 36,412 B；输出 [1,1,7800,5] 156,000 B。合计 1,162,812 B，对比旧 1,145,652 B 增 17,160 B（+1.50%）。不推断物理 DMA 或 DRAM 流量。
- 修改实验 smart ONNX，把原 decode.3 及旧路由移到备用子图，确保融合命中时没有先在 CPU 重算末块。用实际特征和 STFT 形状判定；其余路由使用旧 archive 和代码。原部署不变。

## 复现与结果

从项目根目录运行。产物写入实验目录，不覆盖默认文件：

~~~powershell
$e='experiments/p2-decode3-pcm65-20261206'
$py='.\encoder\.venv\Scripts\python.exe'
& $py -B "$e/build_decoder.py"
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "/mnt/d/kokora/$e/decode3_pcm65.tflite" "/mnt/d/kokora/$e/decode3_pcm65.dla" --relax-fp32
& $py -B "$e/package_decoder.py"
& $py -B -X utf8 "$e/device_inputs.py"
& $py -B "$e/validate_decoder.py"
~~~

- 真模型用目标 ncc 编译为 DLA；计划仍是四个 eDPA 输入转换和单个 MDLA 主体。静态计划 DRAM 约 64M→70M，DLA 41,000,087→47,950,450 B（+16.95%）。TFLite 2,143→2,210 个算子。编译结果见 ncc_plan.txt。
- ONNX 发布形状、分支域和归档配置由 onnx.checker 及归档清单检查。独立 smart.onnx 与 decode3_pcm65.dla 对应；放入 Android 测试目录时 DLA 名应是 generator_65_decode3.dla。
- 桌面 LiteRT 六个真输入 d=26/31/33/51/55/65 的前缀相对 L2 最大 9.40e-7、无效区逐值为零；融合后 PCM 106.60–109.34 dB（对现有 D65 LiteRT）/46.46–52.41 dB（对桌面原 FP32 ONNX），逐条样点数相同、全有限、均无削波。数值及 DLA 物理接口夹具见 desktop.json/buffers。
- 历史 d65 Titan 1 trace 最后一轮 451.622 ms：整个 decode* 31.897 ms，本块事件 8.683 ms（1.92%），包括 conv1 3.940、conv2 1.616、pool 1.135 ms；5% 需约 22.6 ms 净节省。仅末块的主要价值是验证迁移的数值和端口，默认采纳仍以 Android ABBA 为准。

## 本轮真机结论

合成仍为一次 NPU 调用；d65 p50 462.24 → 459.08 ms，对原始同机 FP32 PCM 的 SNR 43.12 dB。实际进入融合档的 3 条留出为 **41.44–43.12 dB**，均零新增削波。 保留为实验，不替换默认。

[总报告](../../docs/p0-p5-results.md)
