# 用 Titan_1 的实际采样确认 MNN ARM INT8 指令路径

**`Memory_Low` 在 Titan_1 真机命中 ARM I8MM 的 `smmla`：1,101 个用户态采样，分布于 52 条指令。** `Memory_Normal` 未命中所检查的 INT8 点积或矩阵指令。同一个 W8 encoder 文件、同一份设备 `libMNN.so`、同样的 36 条 WAV、单线程绑 CPU 7，只切换 encoder 的内存档位。采样独立进行，速度对比用无采样结果。

| Encoder 内存档 | 全部样本 | 用户态 `task-clock` | 在 `libMNN.so` 精确解码 | INT8 指令命中 | 不同指令地址 | 采样丢失 |
|---|---:|---:|---:|---:|---:|---:|
| `Memory_Normal` | 29,045 | 28,344 | 26,284 | 0 | 0 | 0 |
| `Memory_Low` | 19,266 | 18,650 | 16,420 | 1,101，均为 `smmla` | 52 | 0 |

两次录制的 `libMNN.so` 样本均匹配 GNU Build ID `6e61d72ea07469ac0c50ec9ddb4e705974f06315`，地址和解码拒绝数为 0。Low 最多命中的位置为设备 PC `0x735f63e528`（117 次）：映射从 `0x735f430000` 开始，`pgoff=0`，因此 ELF vaddr 为 `0x20e528`，指令字为 `4e88a4b4`（`smmla v20.4s, v5.16b, v8.16b`）。

[逐命中 CSV](hits.csv) · [统计 JSON](summary.json) · Normal [原始采样](../../../run-02-w8a8/mnn-w8-normal.perf.data) / [录制日志](../../../run-02-w8a8/mnn-w8-normal-profile.log) · Low [原始采样](../../../run-02-w8a8/mnn-w8-low.perf.data) / [录制日志](../../../run-02-w8a8/mnn-w8-low-profile.log)

## 如何读证据

1. NDK 的 [Simpleperf ReportLib](https://android.googlesource.com/platform/system/extras/+/refs/heads/main/simpleperf/doc/scripts_reference.md#simpleperf_report_lib.py) 从 `perf.data` 读用户态 `task-clock` 的叶 PC、映射起止和偏移；仅接收 `libMNN.so` 的 GNU Build ID 与本地 ELF 一致的样本。
2. 计算文件偏移 `PC − mmap.start + mmap.pgoff`，再以可执行 ELF `PT_LOAD` 的 `p_vaddr + file_offset − p_offset` 转回图内地址。与 ReportLib 的 `vaddr_in_file` 不一致、无唯一映射或不是 4 字节对齐时排除。
3. 用 NDK `llvm-objdump -d --mattr=+dotprod,+i8mm` 匹配该地址的**精确指令**。单列 `sdot`/`udot`（点积）及 `smmla`/`ummla`/`usmmla`（矩阵乘加），并识别其他带符号/无符号混合点积。不把最近指令、调用栈返回地址或 ELF 中未命中的指令算作动态证据。

`hits.csv` 每一行保留设备 IP、计时、映射和解码字；`summary.json` 保留两档的事件数、映射/身份拒绝数及逐指令计数。时钟采样的命中证明运行中的用户态 PC 落在这些指令位置，不等于退休指令数或全图 INT8 算量；没有命中也不等于从未执行。

## 主机复核

在项目根用现有 Windows NDK r28 与 Python，读取两份设备原始数据和同一 ELF：

```powershell
$root = 'experiments/zipformer-titan1-mixed'
$prof = "$root/mnn/w8a8/profile"
& ./.venv/Scripts/python.exe -B "$prof/audit.py" --lib "$prof/../package/lib/libMNN.so" --out "$prof" `
    "$root/run-02-w8a8/mnn-w8-normal.perf.data" "$root/run-02-w8a8/mnn-w8-low.perf.data"
```

采集使用 `simpleperf record -e task-clock -f 2000 -o <档位>.perf.data -- taskset 80 ./recognize …`（事件可加 `:u`）；无需栈展开。录制结果须保留 raw 文件和 stderr 中的采到/丢失计数。

验证其他录制时可将一个或多个 `.perf.data` 作为位置参数，并用独立的 `--out` 保留原对照结果。路径/解码测试：在本目录执行 `python -B -m unittest -v`。
