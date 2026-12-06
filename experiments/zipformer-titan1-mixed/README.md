# Titan_1：ncnn 与 MNN 的低精度实测

同一 2023-02-16 small 中英流式模型，沿用[上一轮 ncnn / MNN 原精度包](../zipformer-titan1-alt/README.md)。量化只用于独立实验包，未替换原部署。

**两边都先保留原配置。** ncnn 两种局部 FP16 算术都保住了转写，但没跑得更快。MNN 真正启用编码器 FP16 后，短句 RTF 从 **0.05162 降到 0.03871**，峰值 RSS 从 **404.4 降到 278.5 MiB**，但两条长流都改变了转写。MNN 的三档 INT8 权重压缩也都未通过一致性门槛。另见[后续原生 W8A8 真机试验](mnn/w8a8/README.md)：切换 `Memory_Low` 确认了 INT8 算术，保精度门槛仍未达到。

## Titan_1 实测

| Android CPU 方案 | 短句与 FP32 一致 | 长流编辑数 ↓ | RTF ↓ | p50 / p95（ms） | 峰值 RSS（MiB） | 模型（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ncnn 原配置 · FP32 算术 | 36/36 | 0 / 0 | 0.07084 | 380.2 / 1,097.4 | 184.5 | 50.57 |
| ncnn · 仅 `conv_130` FP16 算术 | **36/36** | **0 / 0** | 0.07287 | 389.2 / 1,132.9 | 184.5 | 50.58 |
| ncnn · 前端三层 FP16 算术 | **36/36** | **0 / 0** | 0.07534 | 398.5 / 1,148.8 | 184.4 | 50.58 |
| MNN 原配置 · FP32 | 36/36 | 0 / 0 | 0.05162 | 278.0 / 798.7 | 404.4 | 110.25 |
| MNN · encoder INT8 权重 | 31/36 | 4 / 6 | 0.05504 | 288.4 / 855.3 | 291.2 | 57.16 |
| MNN · 30 个 FFN 输入投影 INT8 权重 | 34/36 | 2 / 0 | 0.05309 | 286.7 / 816.5 | 370.1 | 94.09 |
| MNN · 中段 6 个 FFN 输入投影 INT8 权重 | 35/36 | 0 / 0 | 0.05309 | 286.1 / 819.0 | 397.0 | 107.02 |
| MNN · encoder FP16 权重、FP32 计算 | 35/36 | 4 / 0 | 0.05677 | 301.1 / 885.6 | 315.4 | 68.39 |
| MNN · encoder FP16 权重 + Arm82 FP16 路径 | 36/36 | 4 / 11 | **0.03871** | 207.4 / 595.1 | **278.5** | 68.39 |

长流编辑数以各自原后端转写为参考，英文按词、中文按字。它衡量输出变化，不等同于人工参考 WER/CER。所有方案的两条长流解码步数都一致（290、318）。模型大小含词表，不含运行库和程序；整包大小、PSS、加载耗时及逐条输出见[汇总 JSON](run-01/summary.json)与[逐条对照 CSV](run-01/paired.csv)。

| Android CPU 方案 | LibriSpeech clean WER | LibriSpeech other WER | AISHELL-1 CER |
| --- | ---: | ---: | ---: |
| 两套原配置、两套 ncnn FP16、MNN 6 投影 W8、MNN encoder Arm82 | 14.42% (30/208) | 25.24% (78/309) | 3.57% (6/168) |
| MNN encoder W8 | 14.42% (30/208) | 26.21% (81/309) | 3.57% (6/168) |
| MNN 30 投影 W8 | 14.42% (30/208) | 25.57% (79/309) | 3.57% (6/168) |
| MNN encoder FP16 权重 | 14.42% (30/208) | 25.24% (78/309) | 2.98% (5/168) |

- **敏感点：**6 个 FFN 投影改 W8 后，一句的 `I SAY` 变成 `ICE AS`，但总体 WER 没变，单看 WER 会漏掉这条差异。该实验只把变化范围缩到这 6 个投影，不能确认是哪一个。MNN Arm82 在两条拼接长流上与基线不一致，但对人工参考的编辑数其实从 70 / 61 变为 66 / 53；现有长流验证的是输出稳定性，不足以给两种精度的真实长语音准确率排序。
- **部署选择：**ncnn 仅 `conv_130` 的版本是风险最小的 FP16 对照，不必替换当前更快的 FP32 算术配置。MNN Arm82 是值得继续定位的提速候选；要替换基线，先找出长流差异来自哪些编码器路径，再做针对性的 FP32 保留和回归。当前用例不放宽门槛，也不动 decoder / joiner。

## 怎么判断「保精度」

- **短句：**原来的 36 条评分 WAV 逐句规范化后必须与上一轮 ORT FP32 一致。另列每个 split 的 WER/CER；总体错误数未增加不代表逐句一致。
- **长流：**把旧语料中的不重复句段拼成两条 **92.794 s / 101.742 s** 的中英长流，200 ms 静音相隔、禁端点、新建一条连续流编码到底。与各自未降精度的该后端比较规范化转写和解码步数。长流只是缓存压力测试，不是额外独立语料。[拼接清单](fixtures/stress.json)
- **性能：**Titan_1 / MT6897 / Android ARM64，锁进程 CPU 7、1 线程、100 ms PCM 喂入、greedy、尾补 300 ms 零；预读同一批 WAV，预热两条。RTF 与 p50/p95 只统计 36 条原评分 WAV，不混入长流；RSS/PSS 包含长流阶段的进程内存。每档一次独立进程，电池温度 28–30 °C；采用本轮重跑的原配置对照，时序只作探索。

## 精度含义

- **ncnn：**上一轮模型文件本来就含 FP16 权重存储。此次只有替换过的前端卷积使用 ARM FP16 向量乘加，每个替换层输出回到 FP32，后续编码器和状态、decoder、joiner 保持原精度。本轮未做 ncnn INT8 校准。[实现与构建](ncnn/README.md) · [单层探针](run-01/ncnn-fp16-conv130-fp16-probe.log) · [三层探针](run-01/ncnn-fp16-stem-fp16-probe.log)
- **MNN：**`W8` 是 INT8 权重存储；`FP16 权重、FP32 计算` 是半精度存储。这两类都使用 `Precision_High + Memory_Normal`，未使用 INT8 激活算术。Arm82 版使用同一 FP16 权重模型、仅 encoder 改 `Precision_Low`；首块回调记录 **1,285 个算子执行，1,150 个带 Arm82 半精度输出，其中有 60 个 FFN Convolution**。这是物理半精度缓冲证据，不是 FP16 FLOP 占比。decoder / joiner 保持高精度；每块对外回接仍是 30 个逻辑 FP32 缓存和 5 个 INT32 长度缓存。[转换与实现](mnn/README.md) · [Arm82 首块探针](run-01/mnn-encoder-fp16-fp16-probe.log) · [MNN 权重压缩与动态激活量化](https://github.com/alibaba/MNN/blob/master/docs/tools/compress.md)

## 复测

从项目根目录运行。手机需要先有[原 CPU 实验的 36 条 WAV、清单和烟测 WAV](../zipformer-titan1-cpu/README.md)；复测只向现有基准目录添加长流清单及 WAV，各包用独立临时目录。审计探针不计入性能。

```powershell
$py = './.venv/Scripts/python.exe'
$e = 'experiments/zipformer-titan1-mixed'
$alt = 'experiments/zipformer-titan1-alt'
$serial = '<Titan_1 的 adb 序列号>'
$r = @('--serial', $serial, '--out', "$e/run-02")
& $py -X utf8 "$e/run_trial.py" @r prepare
if ($LASTEXITCODE -ne 0) { throw '准备语料失败' }
$cases = @(
    @{ Name = 'ncnn-reference'; Path = "$alt/ncnn/package" }
    @{ Name = 'mnn-reference'; Path = "$alt/mnn/package" }
    @{ Name = 'ncnn-fp16-stem'; Path = "$e/ncnn/package"; Audit = @('--fp16-audit') }
    @{ Name = 'ncnn-fp16-conv130'; Path = "$e/ncnn/package-conv130"; Audit = @('--fp16-audit', '--audit-layers', '130') }
    @{ Name = 'mnn-w8-encoder'; Path = "$e/mnn/w8-encoder/package" }
    @{ Name = 'mnn-w8-ffn'; Path = "$e/mnn/w8-ffn/package" }
    @{ Name = 'mnn-w8-mid-ffn'; Path = "$e/mnn/w8-mid-ffn/package" }
    @{ Name = 'mnn-fp16-storage'; Path = "$e/mnn/half-weights/package" }
    @{ Name = 'mnn-encoder-fp16'; Path = "$e/mnn/encoder-fp16/package"; Audit = @('--mnn-fp16-audit') }
)
foreach ($case in $cases) {
    $auditArgs = @($case.Audit | Where-Object { $_ })
    & $py -X utf8 "$e/run_trial.py" @r run --name $case.Name --package $case.Path @auditArgs
    if ($LASTEXITCODE -ne 0) { throw "$($case.Name) 失败" }
}
& $py -X utf8 "$e/audit.py" "$e/run-02"
```

[需求与技术路线](plan.md) · [实机元数据、命令和 JSONL 日志](run-01/)
