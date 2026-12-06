# P8：D65 生成器 INT8 削顶复现与逐级恢复精度

在同一频谱 D65 切口，原严格 INT8 的端到端热 p50 相对浮点下降 35.59%；同机复测重现了 PCM16 削顶。原严格 INT8 在四条历史留出句上逐位复现，此次六句均削顶；最大峰值达 3.81 倍满刻度。扩充标定后六句仍削顶，最大峰值 4.14 倍。6 FC 混合不削顶，但两句低于 35 dB，热 p50 也没有改善。**保持现发布档及路由。**

## Titan 1 复测

同一输入 `Hello world.` / af_heart / 16 token / D65 / 39,000 样本 / 1.625 s。每条件 4 批，每批 2 次预热、8 次记录，交错逆序，共 32 个热样本；同一个原生 CLI、ORT CPU EP、`taskset f0`、4 线程。`ms` 是 ORT 整句调用，不含初始化与文件写出；NPU sync 为同步 Runtime 调用墙钟，含边界开销，不是纯 MDLA kernel 时间。

| 条件 | 整句 p50 / p95 (ms) | NPU sync p50 (ms) | RTF p50 / p95 | 进程 PSS p50 (MiB) | VmHWM max (MiB) |
|---|---:|---:|---:|---:|---:|
| 原图 CPU FP32 | 1085.74 / 1134.75 | 0.00 | 0.668 / 0.698 | 400.41 | 431.56 |
| D65 浮点 NPU | 471.89 / 488.45 | 337.33 | 0.290 / 0.301 | 317.05 | 381.80 |
| 原严格 INT8 | 303.92 / 309.56 | 165.97 | 0.187 / 0.190 | 317.49 | 366.24 |
| 重标定严格 INT8 | 303.00 / 311.45 | 164.32 | 0.186 / 0.192 | 317.46 | 365.96 |
| 6 FC 混合 | 472.52 / 494.94 | 338.15 | 0.291 / 0.305 | 317.16 | 381.21 |

批次前/后读取电池传感器 42 次，范围 **34.0–36.0 °C**；可读的 thermal zone 类型数 62。温度是读到的传感器记录，不用来推断 APU 核温。PSS/HWM 每批进程结束前记录一次，不含其他进程和不可见厂商驱动内存。进程首轮和会话加载单列在 JSON，未计入热分位数。

### 同设备波形与削顶

下表 SNR 是**裁剪前**的 float32 波形相对同手机 CPU FP32；斜线后是按 `round-even(x×32768)` 转为 int16 时越界而必须裁剪的样本个数。WAV 未做音量归一化。

| 语句 / 音色 | D / 样本 | 浮点 SNR / 削顶 | 原严格 INT8 | 重标定严格 INT8 | 6 FC 混合 |
|---|---:|---:|---:|---:|---:|
| Hello world. / af_heart | 65 / 39,000 | 43.37 / 0 | -6.10 / 28 | -6.81 / 56 | 43.14 / 0 |
| Blue sky. / am_adam | 51 / 30,600 | 40.92 / 0 | -9.70 / 636 | -9.49 / 575 | 34.92 / 0 |
| It's ready. / af_bella | 55 / 33,000 | 43.04 / 0 | -6.81 / 18 | -6.79 / 22 | 43.23 / 0 |
| Hi. / am_michael | 31 / 18,600 | 41.14 / 0 | -9.23 / 16 | -8.45 / 5 | 40.62 / 0 |
| Take care. / af_nicole | 56 / 33,600 | 45.77 / 0 | -6.59 / 63 | -7.27 / 50 | 29.99 / 0 |
| Is that so? / am_fenrir | 41 / 24,600 | 40.79 / 0 | -7.20 / 98 | -6.30 / 44 | 39.16 / 0 |

试听同句削顶对照：[CPU 参考](device/titan1-01/cpu/test1.wav) · [原严格 INT8](device/titan1-01/strict/test1.wav) · [重标定严格 INT8](device/titan1-01/strict_recal/test1.wav)。混合最差测试句：[CPU 参考](device/titan1-01/cpu/new0.wav) · [混合](device/titan1-01/mixed/new0.wav)。对应目录同时包含裁剪前 `.f32` 和裁剪后 `.pcm16`，严格版和重标定版的 `spectral/` 另有真实 NPU 端口的 INT8 频谱及反量化值。中间激活 NPZ 来自主机 LiteRT；设备内部激活未取得。

[逐次样本和质量汇总](device/titan1-01/summary.json) · [ADB 原始命令](device/titan1-01/commands.jsonl) · [设备标识](device/titan1-01/identity.txt) · [逐批温度](device/titan1-01/temperature.json) · [临时目录清理](device/titan1-01/cleaned.txt)。

**下一步：** 不把整体 INT8 或更多同分布校准句视为 D65 默认候选。若继续量化，先按残差块保留方差、反平方根与紧随的缩放为浮点，并在一次 NPU 调用内检查整数岛数、Q/DQ 带宽和目标执行计划；在与发布 PCM65 完全相同的接口上重新通过质量和速度门槛后才讨论切换。

## 需求 spec

- 在同一台 Titan 1 / MT6897 上，复现原严格 INT8 生成器，和同一切口的浮点 DLA、扩充标定的严格 INT8、按层组恢复精度的混合候选对照；完整 CPU FP32 另作波形参考。端到端比较不掺入不同波形接口、不同路由或 P0 所优化的加载路径。
- 同一句固定 D65、同机、同 CPU 绑核/线程，每条件至少 30 个热计时样本。记录整句 p50/p95、RTF、NPU 同步耗时、PSS/峰值 RSS、张量形状/字节、原始温度与质量。
- 六条留出句逐样点对齐且全部有限，无 PCM16 削顶，对同手机原始 FP32 波形 SNR 各 ≥35 dB；可讨论候选的进一步发布条件为同接口热 p50 改善 ≥5% 且 p95 不倒退。本轮保持部署默认、设备其他实验目录及 P0–P5 证据不变。

## 技术路线 spec

### 切口与物理端口

使用历史 D65 频谱生成器链路：CPU 运行模型前半、掩码/补齐和后置 iSTFT；生成器由一个 ORT 自定义节点同步调用一个 DLA。输入、输出的主机波形接口相同；不是发布版的 **PCM65 DLA**（其 DLA 中包含 iSTFT）。此处不拿任何频谱版数字和 P0/P5 或现发布 PCM65 计算收益。

| 物理端口（前端索引） | 逻辑形状 | 浮点 / 混合字节 | 严格 INT8 字节 |
|---|---|---:|---:|
| 输入 0：补齐的声学特征 | [1,512,130] | 266,240 | 66,560 |
| 输入 1：激励频谱 | [1,22,7801] | 686,488 | 171,622 |
| 输入 2：生成器风格 | [1,128] | 512 | 128 |
| 输入 3：打包的掩码 | [1,9103] | 36,412 | 9,103 |
| 输出 0：生成器频谱、裁好有效区才送 CPU iSTFT | [1,22,7801] | 686,488 | 171,622 |
| 合计逻辑传输 | 一次 DLA 调用 | 1,676,140 | 419,035 |

浮点与混合的物理端口使用 FP32；严格 INT8 以 ONNX `QuantizeLinear → NeuronRun4Int8 → DequantizeLinear` 传入带符号 INT8，量化参数取自对应 TFLite。两份严格模型的实际 affine 执行签名为 A8/W8、I32 bias、A8 输出，保留 INT32 形状索引；两个 FlatBuffer 的 2,542 个算子输出均为 INT8，含 48 个 FC、51 个 Conv 和 2 个 TransposeConv。原始 FP32 图与各试验图使用同一个不可变的 ONNX external weights 文件；Host 重新加载后用 test0 验证与原夹具逐位一致。

### 逐级恢复与另做标定

1. **严格 INT8 原版。** 重用历史已归档 `reciprocal-strict.tflite/.dla`：原 44 个除标准差的操作改为乘倒数平方根，另 2 个常量除法改乘倒数；随后禁止浮点回退转换。这样复现的是已知失真版本，而不是另一份同名模型。
2. **严格 INT8 + 重标定。** 用旧 8 条训练句加 4 条新训练句，保持 3 个训练音色，使用原真实生成器边界数值、D65 补齐和相同标定算法；新增语音覆盖 D34/53/55/63。输出全整数量化和新目标 DLA，而不是只改 ONNX 端口量化比例。
3. **逐级恢复。** 先保留归一化/非线性等高精度、但量化全部 101 个 affine；再恢复其余非噪声主干和卷积，保留噪声支路 12 个音色 FC 为 A8/W8；最后将 12 个减为前级 `noise_res.0` 的 6 个 FC。浮点组使用目标支持的 `--relax-fp32`，所以“恢复精度”指恢复浮点图/浮点区间，不等于断言 DLA 内部每条指令都是 FP32。
4. **冻结配方再上板。** 两个 noise FC 组都试过旧标定与扩充标定，只比较 dev0–2 的最差波形 SNR。平局比较 TFLite 大小；仍相同保留旧标定。冻结 [noise6_old](host/selected.json) 后才跑手机留出句。`af_nicole`、`am_adam` 和 `am_fenrir` 未参与标定；6 条测试语音是档案留出集，不宣称首次见到这些历史测试结果。

### 主机定位：问题不是单纯标定样本不够

| 恢复/标定层级 | dev0 | dev1 | dev2 | 用途 |
|---|---:|---:|---:|---|
| 浮点 TFLite | 52.12 | 51.84 | 49.65 | 基准 |
| 原严格 INT8 | −1.59 | 3.30 | −2.80 | 负对照，上板 |
| 扩充标定的严格 INT8 | −0.93 | 2.06 | −2.87 | 标定对照，上板 |
| 101 个 affine 整数、非线性浮点 | 5.57 | 8.25 | 5.38 | 主机消融，不报设备性能 |
| 仅两个 noise 组的 12 FC 整数（旧/新相同） | 45.10 | 43.13 | 45.29 | 主机选择，不报设备性能 |
| 仅前级 noise 组的 6 FC 整数（旧/新相同） | **50.94** | **47.20** | **47.02** | 唯一混合候选，上板 |

单位 dB，主机 LiteRT → 同一原 ONNX iSTFT，对原始 CPU 波形，不是设备音质。新训练样本没有改变两个局部 FC 候选的量化张量 qparams；全整数模型虽有 qparams 变化，失真仍未解决。

同一 dev0 的原始激活、去量化值和对应 qparams 见 [NPZ](host/dev0-activations.npz) 与 [激活诊断](host/dev0-activations.json)。严格模型早期两路卷积约 27.7/34.4 dB；随后一路方差均值降至 15.85 dB、两路 `RSQRT` 为 4.74/0.46 dB，后续卷积降至 14.70/7.84 dB。扩充标定后，`RSQRT` 仍仅 4.45/0.42 dB。旧张量沿用 `_SQRT` 名字，改写后实际 op 为 `RSQRT`。探针中两个早期方差统计的 FP32 参考值都没有超出匹配 INT8 量化窗，却有 17/42 个整数输出落到低端码；端点计数不等同于原值溢出。小方差的离散化和误差经反平方根放大，是优先保留整段归一化精度的依据；不能单独归因全部后续 PCM 削顶。

### 编译与可复现证据

NeuroPilot SDK 包 `7.0.8-build20240807`、NCC `7.3.15`、`mdla5.0`；命令使用项目 [compile_dla.sh](../../../device/compile_dla.sh) 已有选项。最终计划（不是日志中间阶段）：

| 归档 | DLA 字节 | 最终目标步骤 | NCC DRAM 估算 |
|---|---:|---|---|
| 浮点 | 40,828,791 | 4×EDPA_1_0 + 1×MDLA_5_0 | 65M |
| 原严格 INT8 | 21,845,367 | 3×EDPA_1_0 + 1×MDLA_5_0 | 33M |
| 重标定严格 INT8 | 21,843,603 | 3×EDPA_1_0 + 1×MDLA_5_0 | 33M |
| 6 FC 混合 | 40,458,172 | 4×EDPA_1_0 + 1×MDLA_5_0 | 64M |

源 [float 编译日志](../../../vocoder/bucket-fold/compile.log)、[strict 编译日志](../../../quant/generator/reciprocal-strict.compile.log)；本轮 [strict_recal 编译日志](static/strict_recal.compile.log)、[mixed 编译日志](static/mixed.compile.log)。计划没有列出 CPU fallback 目标；结合 App 的一次调用统计判断这段的落点，不能把整句或 DLA 中全部步骤称为纯 MDLA。NCC 的 DRAM 估算不是 Android 进程 PSS/峰值 RSS。

从 D:\kokora 根目录 PowerShell 运行：

~~~powershell
$py = 'encoder/.venv/Scripts/python.exe'
$p = 'experiments/p6-p11/p8'
$b = "/mnt/d/kokora/$p"
& $py -X utf8 "$p/host.py" --phase calibrate
& $py -X utf8 "$p/host.py" --phase candidates
& $py -X utf8 "$p/host.py" --phase probe
& "$p/build.ps1"
& $py -X utf8 "$p/package.py"
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$b/models/strict_recal.tflite" "$b/models/strict_recal.dla" --relax-fp32
$rel = (Get-Content -Raw "$p/host/selected.json" | ConvertFrom-Json).relative_model
$dla = $rel -replace '\.tflite$', '.dla'
wsl -d Ubuntu-22.04 -- bash /mnt/d/kokora/device/compile_dla.sh "$b/$rel" "$b/$dla" --relax-fp32
& $py -X utf8 "$p/check_host.py"
& $py -X utf8 "$p/run_titan.py" --preflight-only
# 只在设备独占窗口运行；run-id 使用新的归档名。
& $py -X utf8 "$p/run_titan.py" --serial '<Titan 1 serial>' --run-id '<new-run-id>'
~~~

输入来源 [新增标定与归档训练样本](host/calibration-manifest.json)、[留出句与真实 d 值](static/device-cases.json)；[逐张量 qparams 和内核审计](host/qparams.json)、[主机逐句对比](host/dev.json)、[主机检查及计划摘要](static/verification.json)、[模型/归档/外部权重 SHA-256](static/checksums.json)。PC 图/内核与设备挂接的编译文件一一对应；[真机归档检查](device/titan1-01/artifact-validation.json) 验证 30 个 WAV 的采样参数与原始 PCM 一致，4 份设备频谱是预期长度。目标与工具的具体命令行见 [NCC help](static/ncc-help.log) 和 [版本](static/ncc-version.log)。


