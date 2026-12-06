# Zipformer ncnn：独立 Android arm64 CPU 运行包

`package/recognize` 是单个 Android arm64-v8a PIE 可执行文件，`package/model/` 是同名双语小模型的三对 `.param/.bin` 与词表。包共 **57,508,288 B（54.84 MiB）**，无 APK、无需要另部署的 `.so`。`runtime/recognize-elf.txt` 列出系统依赖；没有 Vulkan 或外置 NCNN/ORT 依赖。

## 运行接口

在包含 `recognize`、`model/` 和测试路径的 Android 工作目录运行：

```sh
chmod 755 ./recognize
./recognize model wav.list 1 1 1
```

参数顺序是 `MODELDIR WAV_LIST THREADS REPEATS WARMUPS`。模型目录支持绝对与相对路径；WAV 列表每行一个路径，相对路径以执行目录为基准。沿用原测 `wav/<basename>.wav` 的路径与单声道 PCM16、16 kHz 样本。输出是 `load`、`warmup`、`wav`、`memory` JSONL。复用一个 recognizer，每条 WAV/每次重复新建 stream；每次喂 1,600 个样本，greedy、关闭端点检测，EOF 追加 4,800 个零样本、`InputFinished`、drain。WAV 载入与输出不进入推理计时，`decode_ms` 只累计 `DecodeStream`，`ms` 从创建 stream 到获取最终转写。与现有 ORT fast 基线使用同一音频、线程和喂法。

## 模型来源与精度

- **发布物**：[csukuangfj/sherpa-ncnn-streaming-zipformer-small-bilingual-zh-en-2023-02-16](https://huggingface.co/csukuangfj/sherpa-ncnn-streaming-zipformer-small-bilingual-zh-en-2023-02-16/tree/5fb2fb06fe78a776dbda78226c42d435359064f7)，固定提交 `5fb2fb06fe78a776dbda78226c42d435359064f7`，只取顶层。与 [现有 ORT 路线](../../zipformer-titan1-cpu/model-source.md) 是同名 `2023-02-16 small` checkpoint/export 家族；ncnn 的导出脚本以 `k2fsa-zipformer-bilingual-zh-en-t`、epoch 99/avg 1、chunk 32 写出三图。本机核对两版 `tokens.txt` 逐字节相同。
- **默认步长**：本机 `encoder` 的 `SherpaMetaData` 行包含 `0=2`（Zipformer）、`1=32`（步长）、`3=7`（重叠）、`15=1`（格式版本）。[sherpa-ncnn 实现](https://github.com/k2-fsa/sherpa-ncnn/blob/v2.1.15/sherpa-ncnn/csrc/zipformer-model.h#L46-L59) 以 39 帧为窗口、推进 32 帧。运行器加载后也拒绝非 32/39 的模型。
- **性能行应命名为 `ncnn CPU FP32 计算（上游发布权重含 FP16 存储）`。** 本机 decoder/joiner `.bin` 的首个权重标志为 `0x01306B47`，[ncnn loader](https://github.com/Tencent/ncnn/blob/c4193aadbbb56582aa87b1850dd3d98fb8fd936d/src/modelbin.cpp#L115-L148) 按半精度权重读取并扩为浮点张量。运行器明确关闭 Vulkan、FP16 packing/storage/arithmetic、BF16 storage 和 INT8 inference，未修改发布权重。运行 FP32 不等于恢复发布时舍掉的 FP32 权重位；与 ORT 全 FP32 的准确率差异评估据此解释。
- **前端**：两条基线使用相同 80-bin Fbank 参数；ncnn v2.1.15 钉的是 [kaldi-native-fbank 1.21.5](https://github.com/k2-fsa/sherpa-ncnn/blob/v2.1.15/cmake/kaldi-native-fbank.cmake)，ORT 基线的 sherpa-onnx v2.0.3 是 1.23.1。没有假设两个编译结果逐帧 bitwise 一致。

## 构建与主机验收

Windows PowerShell，在仓库根目录使用已安装的 Android SDK CMake/Ninja 3.31.6 与 NDK 28.1.13356709：

```powershell
$ncnn = 'experiments/zipformer-titan1-alt/ncnn'
& "$ncnn/build.ps1"
uv pip install --no-deps --only-binary ':all:' --target "$ncnn/runtime/host-python" 'sherpa-ncnn==2.1.15'
$env:PYTHONPATH = (Resolve-Path "$ncnn/runtime/host-python").Path
.\.venv\Scripts\python.exe -B -X utf8 "$ncnn/check_host_model.py" "$ncnn/package/model" 'models/zipformer-small-bilingual-zh-en-2023-02-16/test_wavs/0.wav'
```

构建从 [sherpa-ncnn v2.1.15](https://github.com/k2-fsa/sherpa-ncnn/releases/tag/v2.1.15) 源码静态链接官方识别器及其固定的 [ncnn c4193aa](https://github.com/k2-fsa/sherpa-ncnn/blob/v2.1.15/cmake/ncnn.cmake)，关闭 Vulkan、JNI 与音频设备工具，保留 OpenMP；没有从 APK 提取任何文件。Windows 宿主用同版官方 Python wheel 跑这套权重，160,850 个样本的混合短句在两个独立 stream 里都用 **32 个编码步骤**、给出相同转写，见 `host-model-check.json`。同一 WAV 的 [Titan_1 smoke](../run-01/ncnn-smoke.jsonl) 也通过 `verify_smoke.py`，包含相同的步数和转写。基准数据由上层实验目录汇总。
