# Neuron 自定义节点：真机端口顺序验收

2026-12-04 在 Titan_1 上用两个输入、两个输出的 64 维全连接探针验证运行路径。第一个输出为输入原值，第二个为另一组输入的相反数，以便发现端口绑定颠倒。使用 Android 原生程序和实际发布的 ORT / Neuron runtime。

- 未注册域时，原生 ORT 拒绝加载：`kokora:NeuronPartition(-1) is not a registered function/op`。
- 注册后，`encoder_check completed 1 chunk(s)`；运行一次 DLA，输入与输出各 512 B；与本地预期相比，**128 个 FP32 值逐字节一致**。原始端口输出位于 [device/](device/)。
- [编译日志](compile.log)中有 1 个 MDLA_5_0 计算步骤、2 个全连接和输入格式转换，没有该探针的 CPU 计算备份。

本次正向的桥接器日志：

```jsonl
{"stage":"encoder","calls":1,"ms":30.722385}
{"archive":"probe.dla","calls":1,"bytes_in":512,"bytes_out":512,"dla_load_ms":29.603077,"ms":0.993307}
```

探针只验证 ABI、结果和真机落点。上面的单次时间含首轮初始化，不作模型性能指标。
