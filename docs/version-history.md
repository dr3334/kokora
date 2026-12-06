# Git 里怎么找 Kokoro 的阶段版本

本仓库首次初始化前，`D:\kokora` 没有 `.git`。下列提交在首次导入时，根据原始讨论（私人聊天，未公开）、后续对话和现存文件划分。提交时间是本次归档时间；这份历史不复原当时已被共享代码覆盖的逐步快照，也不使用虚构的原提交时间或作者。

| Git 标签 | 阶段与判断 | 证据入口 |
|---|---|---|
| `kokoro-p0-p5` | v1.0 现有基线、NP7 四档和首轮优化。离线 ORT 图降低首句延迟；局部热路径候选未达到默认替换线。 | [P0–P5 实测和取舍](p0-p5-results.md) |
| `kokoro-p6-p11` | Profiling、CPU 调度、量化、桶边界、冷启动、流式首包。保留包括未通过验收的候选证据。 | [P6–P11 报告](../experiments/p6-p11/REPORT.md) |
| `kokoro-p12` | .ort mmap 和原切点逐段 PCM 两个独立开关，四组同机比对和 ONNX 回退。 | [P12 实验](../experiments/p12/README.md) |
| `kokoro-p13` | 实验性常驻 Service、NP7 worker 和 AudioTrack；初期播放时钟试验与非静音正式复测分开。 | [P13 实验](../experiments/p13/README.md) |
| `kokoro-p13-np7-audible` | Titan 1 在 5/15 非静音条件下四组各 32 次；核对首音呈现、断流、内存和 PCM。 | [非静音正式报告](../experiments/p13/titan1-audible-formal-01/REPORT.md) |
| `kokoro-v1.1-zh-source` | 固定 ModelScope 官方权重修订；保留 FP32 权重映射、独立对照和新版中文夹具。 | [权重导出](../experiments/kokoro-v1.1-zh/export/README.md) · [中文夹具](../experiments/kokoro-v1.1-zh/fixtures/README.md) |
| `kokoro-v1.1-zh-np7` | 官方中文权重与前端核对；重建 NP7 四档，验证每档真机路由、音质、mmap 和逐段输出。 | [中文模型转换和试听](../experiments/kokoro-v1.1-zh/README.md) |

Zipformer/ASR 旁支资料另作归档提交，不算 Kokoro 主线的优化阶段。

```powershell
git log --oneline --decorate --all
git show kokoro-p13-np7-audible
git diff --stat kokoro-p12 kokoro-p13
```

Git 跟踪源码、脚本、配置、报告、文本日志和校验清单。模型权重、ONNX/.ort/TFLite/DLA、原始 PCM/WAV 和缓存等制品保留在本机，不随 Git checkout 分发。报告中指向这些本地制品的链接需在原实验目录使用，或执行报告中的下载、构建与真机复测步骤重新生成。
