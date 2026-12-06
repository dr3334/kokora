# P0：Titan 1 离线 ORT 优化图

本目录的 `smart-optimized.onnx` 由 Titan 1 上的 ORT 1.24.3（arm64 CPU EP + Kokoro 自定义算子）对现发布 smart 图序列化。`kokora` 为本轮验收的 arm64 原生 CLI。这是对同设备、同 ORT/DLA 的加载优化；它不是新通用权重，也不替换活动部署。

## 已部署的隔离样例

在 PowerShell 运行以下命令，合成 d65 并把原始单声道 float32 拉回本机。设备路径若被清理，按 [hybrid/README.md](../../hybrid/README.md#针对同设备减少新进程首句等待) 重新生成或把同版制品推到隔离目录。

```powershell
$device='/data/local/tmp/kokora.p0p5.V3IhLD/offline'
adb shell "cd $device && LD_LIBRARY_PATH=. KOKORA_VOICE=../af_heart.bin KOKORA_USE_ORT=./smart-verified.onnx taskset f0 ./native smart ../d65 listen.f32 1 0 4"
adb pull "$device/listen.f32" .
```

部署时使用同一 smart 的四份 DLA（D65 PCM，不是频谱版）、同 arm64 ORT so、原始 smart 夹具和音色。复制本目录的图时把 `KOKORA_USE_ORT` 设置为 `./smart-optimized.onnx`。保持原 `smart.onnx` 作为回退；取消变量就回到原图。SDK、ORT、NPU 归档或原模型更新后重新导出并验证，不用旧优化图覆盖新模型。

[cold-abba.json](cold-abba.json) 是两条夹具各条件 30 次冷进程对照；[route-and-pcm.json](route-and-pcm.json) 汇总最终二进制的 13 条逐位回归。
