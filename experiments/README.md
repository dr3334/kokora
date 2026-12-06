# 实验记录：选择单次生成器调用

本文表格是第一阶段 `--mode bucket` 的不分段基线。第二阶段发布的是 `smart`：见[整图和生成器 INT8 / 混精](../quant/README.md)、[输入 STFT / NEON](../cpuopt/README.md)、[输出 iSTFT 融合及最终 ABBA](../waveopt/README.md)、[长句分段与真机边界](../segmentation/README.md)。不同轮次不拼接计算加速比。

**第二阶段整机验收：**[发布 smart 与原图 CPU 的同轮 ABBA](smart-cpu-abba/summary.json)另测四个独立短句和一条需要分段的长串。短句整句加速 1.57–2.14×。长串 p50 3,847.2 → 1,958.4 ms，完整输出分别为 135,600 和 152,400 点；逐点波形比较只用于不分段的四句。重跑命令：`.venv/Scripts/python.exe -X utf8 segmentation/benchmark.py --dest experiments/new-smart-cpu-abba`，使用已安装的 smart 图和同一个 Android 可执行文件。

实验日期为北京时间 2026-11-30 至 2026-12-01。设备 ADB 产品 Titan_1 / F8，ro.board.platform=mt6897、ro.hardware=mt8792。WSL Ubuntu 22.04，NP7 SDK 包 7.0.8，Android arm64 ORT 1.24.3；CPU 基线与混合路径都是原权重、同一句、同一输出采样率。桌面结果只作语义参考。

## 结果与计时口径

[最终汇总 JSON](final.json) 关联各档的原始日志。A/B 顺序 CPU→混合→混合→CPU，每个进程预热 2 句、测 4 句；每条件总计 8 次，p95 为样本分位数。绑核为 taskset f0，ORT 4 个 intra-op 线程、顺序执行；没有改频率或锁温度。计时包含 ORT 图的 CPU 部分、DLA 运行、CPU↔NPU 边界与输出张量，但不包含加载、WAV 序列化、文本前端或 ADB。两种条件各写一次完整末次浮点输出，对齐采样点后比较。

| 用例 | d / 选中容量 | 混合 p50 / p95 | 同组 CPU p50 | 边界字节总和 | 原始数据 |
|---|---:|---:|---:|---:|---|
| Hi.，speed=2 | 26 / 32 | 240.1 / 245.9 ms | 378.2 ms | 825,532 | [32 档](final26-abba/summary.json) |
| Hello world. | 65 / 65 | 474.0 / 490.5 ms | 1,023.1 ms | 1,676,140 | [65 档](final65-abba/summary.json) |
| Hello world. Good morning. | 92 / 128 | 878.2 / 906.7 ms | 1,505.5 ms | 3,300,028 | [128 档](final92-abba/summary.json) |
| Hello world. Good morning. How could I know?，speed=0.85 | 146 / 200 | 1,367.2 / 1,396.4 ms | 2,258.1 ms | 2,577,950 | [200 档](auto146-abba/summary.json) |

字节是 Neuron Runtime API 的实际缓冲区大小之和，包含 padding 和有效区参数，不是测得的 DRAM 总线流量。200 档更长但接口字节少于 128 档，因为其端口是 FP16。每句只有一次应用层 NPU run；运行时内部仍有 eDPA 布局/类型转换以及 MDLA 步骤。973/2463（39.5%）是获分区的原 ONNX 节点占比，不是 MAC 覆盖率或芯片内部指令融合率。

## 改路线的四条证据

1. **按热点融合比盲目多上 NPU 有效。** [独立 CPU profile](android-cpu-profile.json) 显示生成器卷积是主热点。[固定形状同轮比较](abba/summary.json)：CPU 951.0 ms；末级 270 节点 756.1 ms；连续 973 节点 471.3 ms；另加 ALBERT 441.9 ms。前两个 NPU 方案都是一次调用，差别是边界切在哪里。双分区的误差在波形上放大（SNR 21.84 dB 对 43.43 dB），不作默认。
2. **原生编译失败不必退回 CPU。** 原生 SIN 与使用 FLOOR 的 Snake 替换都被该目标编译器拒绝；有界折叠的基础算子组合成功。另一个尝试把 20 点 STFT 改为实数 DFT 卷积，桌面固定句虽然返回 39,000 点且均有限，波形相对 L2 却为 0.3915，未进入硬件方案。[该实验](dft20.py)；[生成器编译记录](../vocoder/README.md)。
3. **短句要缩小档位。** d=26 用 65 档 [403.4 ms，比同轮 CPU 391.5 ms 慢](bucket26-abba/summary.json)，因此保留 32 档而非用最大图包办。只做 padding 而不掩码则会改变 AdaIN/卷积边界；另一个 Hi. 用例的浮点负对照相对波形误差达 39.87%，正确掩码为 0.248%。这些短样本不能推导所有语料、语速或温度下的加速。
4. **5 秒可用，超界不截。** [阈值夹具生成脚本](make_boundary_fixtures.py) 对同一真实长句仅改变语速。d=200 输出 120,000 点，1 run，相对原图 L2=0.00724；d=201 输出 120,600 点，0 run，波形与设备原 CPU 图逐值相同。[边界与波形验收](final.json)。

[驻留进程日志](resident.jsonl) 记录 5 个任务在一次初始化中依次命中 65→128→32→65→65 档；[公开 CLI 验证](public-cli.log) 是最终部署包的两句 WAV。SNR 只度量相对同机 CPU 的波形差异，本轮没有主观听测或能耗测试。
