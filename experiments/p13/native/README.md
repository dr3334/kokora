# P13 原生 worker：逐段交付 PCM

此程序用 Titan 1 现有的 ADB 原生环境访问 Neuron Runtime，通过 loopback 将夹具音频交付普通 APK。它不更改 APK、runtime 的系统库可见性或设备部署，不提供文本输入、任意文件或网络模型接口。

## 合同与使用

~~~text
p13-worker PORT TOKEN OFFLINE_ONNX FORMAT_ORT VOICE_BIN SHORT_DIR LONG_DIR [REQUEST_LIMIT]
~~~

在带原四档 DLA 和 ORT so 的独立实验目录，使用 `LD_LIBRARY_PATH=.`。端口 0 让系统选择；只有 **127.0.0.1** 可接入。stdout 唯一控制行为 `READY <port>`，此时未加载音色或 Session。用新随机 ASCII token；一冷一热的正式采样传最后参数 `2`，处理两次有效请求后结束。

每次连接发送一行 UTF-8 `TOKEN short\n` 或 `TOKEN long\n`。worker 按段返回 u32 **网络字节序字节数**与 little-endian 24 kHz 单声道 PCM16；帧最多 240,000 B，必为偶数。完成时返回 u32 0、u32 JSON 长度及 UTF-8 trailer。成功为 `ok:true`；错误为 `ok:false` 或关闭连接，部分波形不是成功。未验证的请求不计数、不触发加载；请求行长度至多 255 个前缀字节，限 5 秒收到换行；若半帧传输出错只关闭，不把 JSON 混入 PCM。

## P12 路径与计时口径

[worker 源码](p13_worker.cc) 复用 [P12 smart 回调](../../p12/build/smart_stream.h)、原 CPU/Neuron 自定义算子和四档 ABI。首个合法请求建立 ORT Session，后续由同一线程顺序复用，已装载 DLA 常驻到退出。保留 P12 `.ort` 映射及预打包；只在映射或 Session 构造失败后回退匹配的离线 ONNX，不吞推理错误。用 `-` 明确请求原离线 ONNX（`fallback:false`）；传一个不存在的 `.ort` 用于验证回退（`fallback:true`）。

- `session_ms` 是冷请求的映射和 Session 构造合计，常驻请求固定 0。
- `native_first_segment_ms` 从合法请求进入到首段 F32 就绪；`generation_ms` 包含 smart 渲染及穿插的 PCM 转换和套接字发送；`request_ms` 截止生成 trailer。它们不替代客户端首 PCM 和播放器端时间。
- `peak_rss_kib` 为 worker 生命周期内最大 RSS，`pss_kib` 为请求末尾快照。

## 构建与核对

`./experiments/p13/native/build.ps1` 交叉编译 arm64 Android，记录[实际编译命令](build/build-command.json)。复用 P12 已生成的头文件，无需重编 DLA 或重导计算图。

[wire_test.cc](wire_test.cc) 验证夹具限制、超长请求、大小端及 PCM 取整、非法浮点和尾部帧。主机测试不替代 Titan 1 上的 `.ort` 路径、回退、逐位 PCM 与应用端播放验证；这些由 P13 设备实验记录。
