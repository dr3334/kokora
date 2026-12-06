# Titan_1：社区 Kokoro MNN 与现有 NPU 路线

## 需求 spec

- 在 Titan_1（MT6897、Android arm64-v8a）上实际加载 ModelScope 社区版，而不是从 WSL CPU 的成绩外推。
- 对相同四条音素输入、相同 af_heart 音色与语速比较 MNN CPU 和现有 `smart` CPU＋NPU 路线。各用四个 CPU 线程，固定在核 4–7；输出有效并记录实际样本数、p50、p95 和实时率。
- 不改原 NPU 部署，也不在空间不足的手机上保存一份新的模型权重。

## 技术路线 spec

[ModelScope 社区模型](https://modelscope.cn/models/baibaibai000/kokoro-multi-lang-v1_0-MNN/files) 修订 `7772a149f5e8e616d249719c2011f6e4786bfd5c`。使用 [MNN 3.6.2 Android ARM64 发布库](https://github.com/alibaba/MNN/releases/tag/3.6.2) 和 NDK 28.1.13356709 构建原生 CLI；使用 CPU 后端，模型接口保留发布版本全部输出，只取 `audio`。

在 Windows PowerShell 中从项目根目录运行（需要现有 `smart` 部署和 WSL 模型保存位置）：

~~~powershell
./experiments/android-mnn-community/build.ps1
$model = '\\wsl.localhost\Ubuntu-22.04\home\dr\kokoro-backends\models\community-kokoro-v1.0-MNN\model.mnn'
./.venv/Scripts/python.exe experiments/android-mnn-community/benchmark.py --model $model
~~~

Windows ADB 的 shell 标准输入是文本模式，直接传二进制会在 `0x1a` 截断。主机用 Base64 传输，设备边解码边把模型读入 MNN 进程内存，模型不落盘。测试文件进入独立的临时目录，结束后清理；推理计时不含 ADB、初始化、文本转音素或波形写盘。

## 实验记录

顺序为 `smart → MNN → MNN → smart`，每个组合预热两次、测三次，共每句每后端六个热样本。MNN 初版复用一个模块跨长度时，在一次复测中从 d26 切到 d65 出现退出码 139；定长热基准改为每条输入新开一个 MNN Module 和 CPU runtime，预热后重复同一输入。这套数据不能作为混合长度连续运行的稳定性证明。

查看 [原始汇总](evidence/summary.json)；同目录保留逐次 JSONL 和两路原始 FP32 波形。

| 音频时长 | 社区 MNN CPU p50 / p95 | CPU＋NPU p50 / p95 | NPU 加速 |
|---|---:|---:|---:|
| 0.650 s | 631 / 675 ms | 233 / 253 ms | 2.71× |
| 1.625 s | 1,453 / 1,507 ms | 463 / 474 ms | 3.14× |
| 2.300 s | 2,176 / 2,243 ms | 861 / 873 ms | 2.53× |
| 3.650 s | 3,566 / 3,665 ms | 1,312 / 1,347 ms | 2.72× |

四条均等长、无削波。社区 MNN 热 p50 是音频时长的 0.89–0.98 倍；两条样本的 p95 超过实时。NPU 路线每条一次 NPU 调用，维持 Android 默认。
