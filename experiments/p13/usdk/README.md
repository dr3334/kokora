# Titan 1｜普通 APK 能否走 MediaTek uSDK？

**能走公开 Adapter：在普通 APK 内成功编译、保存、恢复和执行一个 FP32 ADD 图。现有 Kokoro D65 尚未在 APK 内直跑。** 公开库的 Neuron 版本是 NP8/NP9，现有 D65 是 NP7 构建，不能把兼容的 ADD 缓存结果当成 Kokoro 推理或播放结果。

## 真机结果

Titan 1，MT6897，Android API 36。独立测试 APK `org.kokora.usdkprobe` 正常安装并启动，运行 UID 为 **10240**。APK manifest 只声明两份公共 native 库，不申请权限，不用 shell UID、root、系统签名、自备厂商 so 或 linker namespace 改动。APK 用临时测试密钥签名；`debuggable` 只为实验产物读取保留，运行的 Adapter 调用来自普通 APK 自身进程。

| 同一 APK 的验证点 | 结果 |
|---|---|
| `dlopen(libneuronusdk_adapter.mtk.so)` | 成功，`dladdr` 来源为 `/system_ext/lib64/libneuronusdk_adapter.mtk.so`，`Neuron_getVersion=8.2.26`；恢复/执行入口已解析。 |
| `dlopen(libneuronusdk_adapter.9.mtk.so)` | 成功，`dladdr` 来源为 `/system_ext/lib64/libneuronusdk_adapter.9.mtk.so`，`Neuron_getVersion=9.2.0`；恢复/执行入口已解析。此分支没有实际执行图。 |
| NP8 Adapter 自产缓存 → 恢复 → 执行 | 设备上先编译 FP32 ADD，再保存 **2,870 B** 缓存，释放原模型及编译对象。用同进程同 Adapter 从该数据恢复并计算，输出 **[5, 5, 5, 5]**，全部与预期一致。未测 ADD 的具体硬件落点；不能用该结果证明它在 MDLA 执行。 |
| 已有 NP7 Kokoro D65 | 未跨版本提交；因此没有 D65 的 APK 直出 PCM、与 RuntimeV2 的逐位对照、扬声器播放或速度数据。 |

[原始 probe 日志](evidence/probe.log) · [设备公开库清单](evidence/device.txt) · [安装](evidence/install.log) · [启动](evidence/activity.log) · [卸载并核查](evidence/uninstall.log) · [真机命令](evidence/commands.txt)。

## 为什么 D65 暂未验证、下一步是什么

- 现有 [D65 生成器](../../../waveopt/release65/compile.log) 是原 NP7 ncc-tflite 流程生成的 MDLA 5.0 DLA；现场可用宿主 ncc 为 **7.3.15**。没有在检查的本地工具目录中找到匹配这两份公开库的 NP8/NP9 MT6897 编译器；[已找到的工具](evidence/offline-tooling.txt)全属现有 NP7 SDK。没有尝试跨 major 的二进制，也没有下载或修改系统。
- [MediaTek 工具链 §4.2.1.5.2](https://developer.mediatek.com/ai/64254ccbf55b040d6989a99a.html) 对 `NeuronModel_restoreFromCompiledNetwork` 定义的是 **Adapter 生成且版本匹配的缓存**。对于 ncc-tflite 的 DLA，[Google LiteRT 的 MediaTek dispatch](https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/mediatek/dispatch/litert_dispatch_invocation_context.cc)另有已发布的单扩展节点封装方案，并对带版本信息的图检查 major 一致。这里遵循匹配版本策略，而不是推断旧 DLA 一定无法被任何新 SDK 执行。
- 要替换先前的 ADB worker，下一步需取得**支持 MT6897 且与板上公开 Adapter 同 major 的编译工具/厂商兼容产物**。优先用已在普通 APK 跑通的 NP8（8.2.26）目标配置。只重建隔离的 D65；保留四份真实 float32 边界输入（266,240／686,488／512／36,412 B），按对应版本的 DLA 扩展封装或官方 Adapter 缓存恢复，校验已生成的 39,000 个 float32 PCM 样点。先对拍同档原 RuntimeV2 和音频，再接 APK 的 AudioTrack；保留现有 P13 worker 作为对照。

## 复现

从 `D:\kokora` 运行 `\.venv\Scripts\python.exe -B experiments/p13/usdk/build.py`；[AndroidManifest](AndroidManifest.xml)、[JNI probe](probe.cc)、[实际 APK 构建命令](build/build-commands.json) 均在本目录。APK 仅在本次实验额外安装并已卸载；没有替换之前的 P13 APK 或设备部署。
