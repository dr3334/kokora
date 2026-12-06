# ncnn：只让所选前端卷积使用 FP16 算术

两版都用 `2023-02-16 small` 顶层同 checkpoint、39 帧窗口/32 帧步长、同词表和同一份权重。以 [上一轮 ncnn FP32 计算版](../../zipformer-titan1-alt/ncnn/README.md) 为控制；上游 `.bin` 权重已含 FP16 存储，**本轮新增的是卷积的 FP16 FMA 算术**，并没有更改权重。

| 可部署目录 | FP16 算术范围 | 包大小 |
| --- | --- | ---: |
| `package/` | 前端三个 `Convolution`：`conv_128`、`conv_129`、`conv_130` | 57,520,273 B |
| `package-conv130/` | 仅前端最后一个 `Convolution`：`conv_130` | 57,519,791 B |

单层版是去掉两次 FP32→FP16→FP32 往返的对照；按原图窗口 `[39,80]` 和三个卷积尺寸静态估算，`conv_130` 占这三层 MAC 的约 76%。这不是设备耗时占比。其余 1D 卷积、Attention、softmax、归一化、35 个输入/输出状态以及 decoder/joiner 的运行精度保持 FP32。

## 真机精度审计与实验

标准输入输出不变：`./recognize MODELDIR WAV_LIST THREADS REPEATS WARMUPS`；CPU-only，默认无精度探针开销。独立 smoke 用第一条 WAV 至少能产出 39 个 Fbank 帧的同一清单：

```sh
ZIPFORMER_FP16_AUDIT=1 ./recognize model smoke.list 1 1 0
```

三层版在 stderr 报告：

```text
precision mix_half_conv_128=16-bit -> 127=32-bit (finite, ASIMDHP)
precision mix_half_conv_129=16-bit -> 133=32-bit (finite, ASIMDHP)
precision mix_half_conv_130=16-bit -> 139=32-bit (finite, ASIMDHP)
```

单层版只出现第三行。正式测速关闭该环境变量。设备必须支持 `asimdhp`；运行器直接拒绝不具备该指令的设备，避免换位/强制 Cast 虚读或悄悄落回 FP32。日志读的是 `extract(..., type=1)` 的原始中间张量；`type=0` 会在导出时自动扩宽，不能据此判定内部 dtype。

聚焦验证链：在固定 [ncnn `c4193aa`](https://github.com/Tencent/ncnn/tree/c4193aadbbb56582aa87b1850dd3d98fb8fd936d)，两版 encoder 打开 `use_fp16_storage` 与 `use_fp16_arithmetic`，未启用 `use_fp16_packed`、BF16、INT8。ncnn `31=3` 层掩码屏蔽其余层的 FP16 storage/arithmetic；目标卷积用 `31=96` 排除 SGEMM/Winograd，选择 direct 半精度累加。该版本 `convert_layout` 在接收层关闭 FP16 storage 时不能指望反向自动扩宽，所以每个目标卷积之后插 `Cast 0=2 1=1`，恢复原 blob 名和 FP32。在 [ARM dispatch](https://github.com/Tencent/ncnn/blob/c4193aadbbb56582aa87b1850dd3d98fb8fd936d/src/layer/arm/convolution_arm.cpp#L375) 中，16-bit 输入、CPU ASIMDHP 与选项条件触发 `forward_fp16sa`；[本机构建符号与 `.8h` FMLA 指令](precision-codegen.txt)和真机 16→32 观测一起把算术路径和存储区别开。

**两种混精都通过精度门槛，但不替换 FP32 默认。** [三层 probe](../run-01/ncnn-fp16-stem-fp16-probe.log)与[单层 probe](../run-01/ncnn-fp16-conv130-fp16-probe.log)均确认了预期 16→32 边界；[真机结果](../run-01/summary.json)显示两个候选的 36/36 条常规 WAV 及两条约 93/102 秒长流的规范化转写都和基线一致。

| ncnn 计算精度 | 36 条常规 WAV p50 | 36 条常规 WAV 整体 RTF | 含长流峰值 RSS |
| --- | ---: | ---: | ---: |
| FP32 基线 | 380.19 ms | 0.07084 | 188,920 KiB |
| 仅 `conv_130` FP16 | 389.25 ms | 0.07287 | 188,968 KiB |
| 三层 stem FP16 | 398.46 ms | 0.07534 | 188,844 KiB |

缩到单层收回一部分时间，但没有快过基线；两版的内存变化都不构成实际收益。

## 复跑构建

隔离目录只读引用上一轮 ncnn 已构建的静态 Android 库。本目录的 `prepare.py` 生成 `.param`、复用其余 6 个资产为 NTFS 硬链接，并从既有 runner 以明确锚点加入 `precision_probe.h` 的配置。未改动上游库、未复制大权重；不要直接编辑候选包内的硬链接权重。

```powershell
$ncnn = 'experiments/zipformer-titan1-mixed/ncnn'
& "$ncnn/build.ps1"            # 三层版
& "$ncnn/build.ps1" -Conv130   # 单层版
```

构建检查逐行验证模型只改所列层、原始输出名称保持不变、权重未改；两版 Android API 29 AArch64 PIE 静态链接同一套 sherpa-ncnn 和 ncnn，只有系统 `.so` 依赖。详见 `test_candidate.py` 及各自 `recognize*-elf.txt`。

## 为什么不全图降精度或宣称已有 INT8

上一轮的 FP16 关闭来自 **本项目构造的 CPU FP32 运行器**；在锁定的 sherpa-ncnn v2.1.15 `ZipformerModel` 里并未找到另一个固定关闭。直接全局打开并不能把跨块状态和敏感层排除在外。原图还包含 `SherpaMetaData`、10 个 `PoolingModuleNoProj`、10 个 `TensorAsStrided`、35 个 `Stack`、4 个 `SimpleUpsample`。其中 [历史池化实现](https://github.com/k2-fsa/sherpa-ncnn/blob/v2.1.15/sherpa-ncnn/csrc/poolingmodulenoproj.cc)按 `float*` 读取平均量，维护累计 `len` 与滚动 `avg`；不把它或其回环张量直接改成半精度。

[官方 ncnn 模型手册](https://k2-fsa.github.io/sherpa/ncnn/pretrained_models/zipformer-transucer-models.html)与[固定修订的模型目录](https://huggingface.co/csukuangfj/sherpa-ncnn-streaming-zipformer-small-bilingual-zh-en-2023-02-16/tree/5fb2fb06fe78a776dbda78226c42d435359064f7)未给此 checkpoint 默认 32 步长的真实 INT8 `.param/.bin`。后续可用 [sherpa-ncnn `generate-int8-scale-table`](https://github.com/k2-fsa/sherpa-ncnn/blob/v2.1.15/sherpa-ncnn/csrc/generate-int8-scale-table.cc)用独立代表语音带真实缓存校准，只保留目标 `Convolution` 或 `InnerProduct` 的有效权重、激活 scales，再用 [`ncnn2int8`](https://github.com/Tencent/ncnn/blob/c4193aadbbb56582aa87b1850dd3d98fb8fd936d/tools/quantize/ncnn2int8.cpp)生成并核验 INT8 路径。工具的通用 custom param writer 保留参数而不执行 custom 层；因此得先核对生成物的各自定义参数、metadata 和同一流式结果。**本轮没有跑校准也没有生成 INT8 模型。**
