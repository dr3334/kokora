# PL-BERT：用一次 DLA 调用执行 12 层 ALBERT

从真实 FP32 ONNX 的 embedding 层归一化之后切入，将末端投影的输出交回 ONNX。只替换中间这段；词嵌入、时长预测、声码器等仍由原图负责。主候选是 `artifacts/albert_stable_l16.dla`；另有独立的 L=14 实验。输入长度包括首尾标记，必须等于对应 DLA 的编译长度，不能补零。

## 需求 spec

1. 接口：输入 `/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0`，float32 [1,16,128]；输出 `/encoder/bert_encoder/Add_output_0`，float32 [1,16,512]。均为行主序小端，分别为 8,192 与 32,768 字节。
2. 保留真实权重、共享方式、双向非因果注意力和原始 GELU 定义；合法张量不能由固定录音或 fixture 查表替代。
3. 桌面 TFLite 对原始 ONNX，在真实音素及内部顺序翻转两组输入的相对 L2 均 < 2×10⁻⁵。真机输出应全有限；单句进入混合波形验证的局部门槛为相对 L2 ≤ 0.03，余弦 ≥ 0.9995。最终速度、音长和音质由下游整句对照决定。

## 技术路线 spec

| 步骤 | 实施与检查 |
|---|---|
| 提取 | 从 ONNX 的 MatMul、Add 和 LayerNormalization 输入引用真实 initializer；FC 权重转置成 [out,in]，12 次使用相同权重张量。左右投影分别为 128→768、768→512。 |
| 固化形状 | 每层 12 头、头维 64、前馈维 2048；形状相关节点写为固定 Reshape/Transpose。原始注意力偏置由 token 张量的**形状**构造；参考图同时读出 mask 并验证全零，导出图省去加零。新的长度需要独立编译，不沿用本 DLA。 |
| 重建数学 | Q、K 分别乘 64⁻¹ᐟ⁴，再做注意力；LayerNorm 使用中心化方差、原 ε 约 10⁻¹²；tanh-GELU 调整等价乘法括号，避免先在 FP16 计算三次幂。 |
| 编译及验证 | 用 host ncc-tflite 7.3.15 的 `--arch=mdla5.0 --relax-fp32` 编译。独立从原始 ONNX 向前追溯切口依赖，以 CPU ORT 取中间张量对照，再将同一输入送真机。 |

## 复现

在仓库根目录的 PowerShell 中执行；Python 仅用于导出和对照，Android 不依赖 Python 或 TensorFlow。

```powershell
uv venv --python 3.11 encoder/.venv
uv pip install --python encoder/.venv/Scripts/python.exe -r encoder/requirements.txt
encoder/.venv/Scripts/python.exe encoder/build.py --out encoder/artifacts/albert_stable_l16.tflite
encoder/.venv/Scripts/python.exe encoder/validate.py
wsl -d Ubuntu-22.04 -- bash encoder/compile.sh
```

SDK 默认取本机 NP7，其他安装位置可设置 WSL 环境变量 `NP7_HOST` 指向 `neuron_sdk/host`。输入固定样例由 `baseline` 生成。`build.py --layers` 仅供定位中间层误差，生产产物使用默认 12 层。

## 实验记录：L=16，af_heart，speed=1

- `artifacts/host_equivalence.json`：原句相对 L2 5.07×10⁻⁶、最大绝对误差 2.39×10⁻⁵；内部 token 顺序颠倒的输入相对 L2 6.13×10⁻⁶。第二例是针对图连线和权重的数值测试，不是音质评测。
- `artifacts/albert_stable_l16.compile.log`：核心 Graph[0] 只有一个 MDLA_5_0 step，最终硬件目标次序为 EDPA_1_0→MDLA_5_0；EDPA 的 8 KiB 输入、4 KiB 输出与 FP32→FP16 输入转换匹配。编译器估算 MDLA 临时缓冲 216 KiB、静态参数约 11 MiB。未在图中插入设备到 CPU 的逐层回退。
- 正式 DLA 12,543,465 字节，TFLite 24,093,552 字节。含左右投影、所有共享层和注意力双矩阵乘，共 1,069,547,520 个乘加（按矩阵形状计算，不含归一化、激活或数据转换）。
- 对设备返回的全部 8,192 个特征，原图对照相对 L2 0.00750046、最大绝对误差 0.03709、余弦 0.99997610。将两组特征分别送入相同的原始时长预测子图，16 个音素时长逐值一致（`artifacts/durations.json`）。设备独立进程 2 次预热、12 次实测的调用中位数 8.548 ms、P95 9.646 ms；不代表整句耗时。见 `../device/observed/albert_stable_l16.metrics.json`。
- 真机输入与原图参考分别是 `artifacts/input.f32`、`artifacts/reference.f32`；整句使用时由实际 ORT 张量传参，不读取固定参考。

### 为什么首版不能部署

未缩放的 LayerNorm 在桌面 FP32 通过，上板后相对 L2 为 0.17135。切换 `--opt-accuracy --prefer-large-acc=1` 对这项误差无改善。逐层记录显示，第 10 层输出偏差 0.00577，第 11 层突升至 0.22407；BOS 的单行偏差达到 1.229。原始 ONNX 中该层 FFN 残差中心化后，BOS 的通道 504 值为 −257.95255；它的平方 66,539.52 超出 FP16 最大有限值 65,504，实际输入恰有一个元素跨界。

改为 `z = (x−mean)/8` 后计算 `z / sqrt(mean(z²)+ε/64)`；缩放为精确的二次幂，实数域表达式不变。设备误差降至 0.00750，时长也与基线一致。首版及 trace 是失败证据，不应替代文件名含 `stable` 的部署产物。

`inspect_overflow.py` 从保存的真机逐层输出与原始 ONNX 重算上述定位，见 `artifacts/overflow_diagnosis.json`。

### 不同长度的第二句

`second_sentence.py` 根据同一 tokenizer 生成 “Good morning.”（音素 `ɡʊd mˈɔɹnɪŋ.`，两端加零，L=14）。复现流程：

```powershell
encoder/.venv/Scripts/python.exe -X utf8 encoder/second_sentence.py
encoder/.venv/Scripts/python.exe encoder/build.py --length 14 --out encoder/second/albert_stable_l14.tflite
encoder/.venv/Scripts/python.exe encoder/validate.py --tokens encoder/second/input_ids.npy --tflite encoder/second/albert_stable_l14.tflite --dir encoder/second
wsl -d Ubuntu-22.04 -- bash encoder/compile.sh /mnt/d/kokora/encoder/second/albert_stable_l14
```

L=14 桌面 TFLite 对 ONNX 的相对 L2 为 5.05×10⁻⁶；真机对 ONNX 为 0.00764347，余弦 0.99997295，最大绝对误差 0.03975。把设备输出送入原时长分支，14 个音素时长逐值一致。证据在 `second/durations.json`、`../device/observed/albert_stable_l14.check.json`。这是独立 DLA 的硬件与时长验证，Android 主 CLI 的 encoder 调度目前仍只选择 L16。

```powershell
encoder/.venv/Scripts/python.exe encoder/check_duration.py encoder/second encoder/second/reference.f32 device/observed/albert_stable_l14.device.f32 encoder/second/durations.json
```
