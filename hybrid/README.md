# Android 混合执行

## 默认入口与构建

默认命令、实测数据和音频见[项目首页](../README.md)。部署包只需要一个含 CPU 回退的 ONNX、四份不同容量的 DLA、一个二进制和一份 arm64 ORT 动态库。编译器仅在 WSL 使用；执行发生在 Android。

重新组装现有 DLA（PowerShell，项目根目录）：

~~~powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r hybrid/requirements.txt
.venv/Scripts/python hybrid/package.py
.venv/Scripts/python segmentation/package.py
./hybrid/build.ps1
.venv/Scripts/python -m unittest discover -s hybrid/tests -v
.venv/Scripts/python -m unittest discover -s segmentation/tests -v
.venv/Scripts/python -X utf8 hybrid/synthesize.py --install --output kokoro.wav
~~~

build.ps1 默认使用本机 Android NDK 28.1.13356709、NP7 MT6897 头文件和 Gradle 缓存中的 onnxruntime-android 1.24.3 AAR；可用 -Ndk、-Sdk、-OrtAar 指定位置。模型与 DLA 的重建见 [baseline](../baseline/README.md)、[原生成器](../vocoder/README.md) 和 [65 档 PCM 归档](../waveopt/README.md)。安装过程不修改系统库、CPU 频率或驱动。

默认 `smart` 使用独立部署目录：每段按模型实际时长择档；65 档在 DLA 内合成 PCM，另外三档返回频谱并在 CPU 上做逆变换。分段或导出边界见[使用例和复现](../segmentation/README.md)。显式 `--mode bucket --install` 保留原先不改韵律的策略：超出 5 秒但在 tokenizer 长度限制内时原句回 CPU。两个模式不能互换 65 档 DLA，其物理输出形状不同。

## 单次 Run 与多句复用

[package_config.py](package_config.py) 映射容量到已验证的归档。[package.py](package.py) 检查模型切口和物理形状，生成 bucket.onnx。[guard_vocoder.py](guard_vocoder.py) 把未改动的节点保存在 CPU 分支；[bucket.py](bucket.py) 产生有效区判断、最小档选择、补零和裁剪。每次 ORT Run 最多跨一次生成器分区。[neuron_op.h](neuron_op.h) 将 DLA 直接写入 ORT 输出缓冲区；不保证硬件内部零拷贝。

独立设备进程的语法：在部署目录运行 LD_LIBRARY_PATH=. taskset f0 ./kokora bucket INPUT_DIR OUT.f32 1 0 4。INPUT_DIR 中的 input_ids.bin、style.bin、speed.bin 分别为小端 int64[1,L]、float32[1,256]、float32[1]。多句用 @jobs.tsv 代替输入目录，以 - 代替输出文件；每行是输入目录、TAB、输出路径（LF 行尾）。一个进程顺序运行所有句子，默认路线只构造一次 ORT session；各个 DLA 在首次使用后驻留。JSON 中 iteration<0 是预热，ms 是该次完整模型推理，npu_ms 是同步 runtime 调用耗时，首次 DLA 加载在该句 ms 内。

### 启动、装档与数据准备打点

运行设备 CLI 时加 `KOKORA_TIMING=1`。原有 JSON 字段不变；增加 `env_ms`、`main_to_session_ms`，以及每轮的输入读取、音色读取、PCM 可读与写盘计时。每个 Neuron 事件带 archive、是否新建、库加载/符号解析、建档、端口查询、绑定与同步执行时间。不同阶段可嵌套，不做分位数列间相减。只需要 ORT 节点归因时，单独设置原有 `KOKORO_PROFILE=1`；实际延迟回归不打开 ORT profiling。既无流式首包也无音频播放，`main_to_pcm_ms` 从进入 CLI `main` 开始。

一个 CLI 进程惰性共享 Neuron Runtime API、以归档名复用 DLA 实例。已启用的内核复用端口描述符，默认直接绑定 ORT 的输入/输出内存；这是同步 CPU 缓冲区接口，不是硬件零拷贝。smart 的 `KOKORA_VOICE` 显式共用银行在一次多句清单中只读取一次；未指定此变量仍按输入目录各读各的音色。

### 针对同设备减少新进程首句等待

想减少每次新起原生 CLI 的首句等待，可让 **同一台待部署设备、同一 ORT 动态库和同一 DLA/自定义算子版本** 先生成离线优化图，再按显式路径加载。用下文构建的候选二进制，在一个含原 `smart.onnx`、合适 DLA、输入和音色的隔离设备目录运行：

```sh
LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin KOKORA_EXPORT_ORT=./smart-optimized.onnx \
  taskset f0 ./kokora smart d65 export.f32 1 0 4
LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin KOKORA_USE_ORT=./smart-optimized.onnx \
  taskset f0 ./kokora smart d65 out.f32 1 0 4
```

第一条生成新文件，不覆盖已有文件；第二条加载它并关闭重复图优化。只支持 smart，两种变量不能同时使用；不设置时加载原图。计时只比较第二条与原来每次构图的调用，首条是部署准备。更换 ORT、CPU/执行提供者、自定义算子、DLA 对应图或原模型时重新用对应条件导出。用 [ORT 离线优化兼容条件](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html#onlineoffline-mode) 评估新部署，不将这份优化图视为通用 ONNX。

### 生成单变量实验图

不覆盖已发布图或设备目录。在项目根目录执行，`-Out`、`--dest` 用于隔离产物：

~~~powershell
$py = '.venv/Scripts/python.exe'
./hybrid/build.ps1 -Out ./hybrid/build/candidate
& $py segmentation/package.py --gather-alignment --dest ./hybrid/build/smart-gather.onnx
& $py segmentation/package.py --packed-io --dest ./hybrid/build/smart-packed.onnx
~~~

两项可独立使用；也可对 `hybrid/package.py` 使用相同开关及 `--dest` 生成不分段的 bucket 候选。Gather 替换两支稠密展开；packed I/O 用候选 CLI 的自定义算子直写可复用的静态形状输入缓冲，FP32 满档直接借用连续输入，200 档合并 FP16 转换与补齐。两者都不改 DLA 文件、出入端口顺序或四档分流。仅 packed 图要求新 CLI。用 [benchmark_variants.py](benchmark_variants.py) 在已部署的隔离目录交错对照；不向当前发布目录执行 `--install`。

## 可选对照

~~~powershell
$py = ".venv/Scripts/python.exe"
$src = "models/kokoro-v1.0/onnx/model.onnx"
& $py hybrid/partition.py $src hybrid/build/encoder-hybrid.onnx
& $py hybrid/guard_vocoder.py $src vocoder/fused-fold hybrid/build/vocoder.onnx --dynamic-style
& $py hybrid/guard_vocoder.py hybrid/build/encoder-hybrid.onnx vocoder/fused-fold hybrid/build/both.onnx --dynamic-style
& $py hybrid/guard_vocoder.py $src vocoder/late-fold hybrid/build/late.onnx
~~~

vocoder 是定长 65 帧单 run 对照，both 再加 L16 编码器；不满足条件则执行该段 CPU 版本。late 只是早期实验，绑定了固定音色和声学长度。它们都不是默认的四档路线。

## 复测热延迟

[benchmark.py](benchmark.py) 参数为 ADB 设备目录、主机结果目录、--fixture 输入目录、--modes 与 --runs；同机运行正序与反序，每组先预热两次。两模式目录内同时放原始 cpu.onnx 和 bucket 部署文件。用 prepare.py 可把基线 NPY 转为上述三个 BIN。原始 JSONL、波形和汇总均保存在结果目录；[完整实测与实验取舍](../experiments/README.md)。
