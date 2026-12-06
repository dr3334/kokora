# Titan_1 Zipformer NPU experiment plan

## 需求 spec

同一小型 2023-02-16 双语 checkpoint、36 条既有 WAV、同一 Android 自有进程。固定 100 ms 喂流、greedy、CPU 单核；decoder、joiner、前端留 CPU。交付实际执行的 MDLA 连通区、图上留 CPU 的算子、真机速度与 RSS/PSS、各 split WER/CER；候选失败也必须保留原始证据。

## 技术路线 spec

- [x] 从真实 FP32 图取单流 N=1 布局，采集连续块与状态；[逐端口、首尾及清零负对照](cache/README.md)。
- [x] 定形、常量折叠和等价改写，找到单一大分区；[三版执行计划、替换节点、残留和拒绝日志](conversion/README.md)。
- [x] 复用 sherpa-onnx C API 与 NeuronSession。只给混合 encoder 会话注册实验域，NPU 错误不回退；[实机端口探针](probe/README.md)。
- [x] 原图 FP32、CPU 混合 INT8、候选做同 WAV 对照；[实机三路同轮、时序、转写和内存](float-core-matrix/summary.json)。
- [x] 保留 FP32 端口大分区作 NPU 基线，FP16 端口和 INT8 joiner 作实验对照；[结果与复测](README.md)。
