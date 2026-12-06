# P13｜Titan 1：常驻端侧合成与 AudioTrack 播放

## 需求 spec

让 P12 已验证的 `.ort` mmap（保留预打包）和原切点逐段 PCM 进入实验性的 Android 常驻 TTS Service 请求链路。短句 d26（0.650 s）和长句原切点 127+127（6.350 s）各比较新 Service/冷 worker 和已绑定 Service/常驻 worker，每组至少 30 个正式样本。测消费端真实 `AudioTrack` 的首末呈现、断流、峰值内存，逐次对照实际写入的 PCM16 与独立 P0。保留 ONNX 回退、旧部署和四档。

## 技术路线 spec

- **App 层**：`kokoro.p13` 是仅实验用、不同包名的普通 APK。[私有绑定 Service](app/src/kokoro/p13/TtsService.java) 串行接受请求并管理一个请求一个 `AudioTrack`，用本地回环向单独 worker 获取段 PCM。没有注册为系统 TTS 引擎，不设置默认语音或媒体路由；真机测试 Activity 只在实验时可见。
- **推理层**：普通 APK [命名空间探针](app/build/vendor-namespace-probe.log) 未能加载厂商 Neuron so。实验沿用 P12 已验证的、由 ADB 启动的独立 [native worker](native/README.md)，不向 APK 授予厂商库访问、不改 SELinux。worker 只监听 `127.0.0.1` 的临时端口，使用每对请求独立的短期 token，只能选择两条固定夹具。首个合法请求才建 ORT 会话；第二次用同一会话和已加载 DLA。优先 P10 归档 `.ort` mmap，Session 构造失败回退匹配的优化 ONNX，保留原切点和发布归档。
- **计时**：冷请求从开始绑定新的 Service 起算（新 test APK 进程已启动，native worker 新进程只在监听、模型未加载）；常驻从同一绑定上发起第二次请求起算，不计 ADB 启动、Activity 打开或文件页缓存冷。两组都测实际音频呈现。24 kHz 单声道 PCM16，使用 `MODE_STREAM` 和真实扬声器路由；首帧、首个超过 1% 满刻度的数字样点和末帧依据 [AudioTimestamp](https://developer.android.com/reference/android/media/AudioTimestamp) 的近邻时间戳推定。播放头只用来确认排空，不冒充呈现时钟；没有麦克风/声学回录。
- **断流**：在写入及等待期间观察 [AudioTrack.getUnderrunCount](https://developer.android.com/reference/android/media/AudioTrack#getUnderrunCount())，保留事件关联的已写帧、播放头帧和段进度。内容不足和所有帧耗尽后的尾部计数分别报告。记录每次设备音量、路由、温度、App/worker 的独立进程 VmHWM 和 PSS；不能把两进程的各自最高 RSS 当成同一时刻的系统总峰值。
- **语音一致性**：服务归档实际成功写入 AudioTrack 的字节并与 APK 的 P0 参考逐字节比较。实机脚本先独立用匹配 P0 CLI 重新生成两条参考，以确认 APK 的参考确实来自相同源。数字逐位一致针对 AudioTrack 输入，不能说明系统混音、重采样或 DAC 输出位级相等。
- **试次**：每轮按奇偶交替短/长顺序；每个长度每轮一对：一次新会话，一次同进程常驻。回退与权限探针另列，不计入性能矩阵。正式未达标或路由静音时明确区分已验证的呈现时序与可听声音。

## 复跑

在项目根目录：

~~~powershell
.\experiments\p13\native\build.ps1
.\.venv\Scripts\python.exe -B experiments/p13/app/build.py
adb install -t experiments/p13/app/build/p13-test.apk
.\.venv\Scripts\python.exe -B experiments/p13/run.py --serial '<Titan 1>' --dest experiments/p13/new-titan1-run
~~~

已存在同名实验 APK 时不覆盖身份未知的应用。独占设备测量，测试过程中保留原有扬声器音量；`--temporary-media-volume` 只在获准时使用并在结束时恢复，`--allow-muted` 明确只测硬件呈现时序，`--smoke` 只做少量兼容性/回退探针。在任何情况下均不改默认 TTS 和四档路由。

## 实测

**常驻请求把两条夹具的 AudioTrack 起音呈现都提前了约 0.60 秒。** Titan 1 仍走内置扬声器路由，但设备媒体音量一直是 **0**。这是实际的 AudioTrack 播放路径、播放时钟与排空测量，不是可听首音或扬声器声学回录。没有为实验擅自更改音量。

共 64 组独立冷启动（每组新 App 进程和新 worker），每组处理一次冷请求和一次常驻请求，总计 **128 次正式播放，四组各 32 次**。每组 32/32 都有有效的首末呈现与 1% 起音锚点。温度为 33–35 °C（电池）。

| 夹具 / 生命周期 | 第一帧呈现 p50 / p95（ms） | 数字起音呈现 p50 / p95（ms） | 到末帧呈现 p50 / p95（ms） | 播放中断流试次 | App / worker 峰值 RSS（KiB） |
|---|---:|---:|---:|---:|---:|
| 短句 0.650 s / 冷启动 | 1,021.08 / 1,073.02 | 1,243.38 / 1,295.30 | 1,672.99 / 1,728.80 | 0/32 | 208,232 / 454,228 |
| 短句 / 常驻 | **422.96 / 431.89** | **645.25 / 654.17** | **1,074.75 / 1,089.25** | 0/32 | 208,232 / 454,228 |
| 长句 6.350 s / 冷启动 | 1,803.57 / 1,834.24 | 2,097.62 / 2,128.28 | 8,156.03 / 8,186.79 | 0/32 | 207,904 / 466,020 |
| 长句 / 常驻 | **1,201.61 / 1,221.41** | **1,495.67 / 1,515.47** | **7,554.15 / 7,573.88** | 0/32 | 207,904 / 466,020 |

- **省下的是冷路径，不是播放时间。** 首次 worker Session 构造 p50 短句 **523.41 ms**、长句 **527.59 ms**；常驻为 **0 ms**，每对请求均只建一次 Session。调用方收到首个段 PCM 与 AudioTrack 第一帧呈现之间，按请求配对计算，四组 p50 仍相差约 **156–163 ms**。短/长句的 1% 音频数字起音固定在第 5,335/7,057 帧，相对第一帧约再晚 222/294 ms。
- **播放中与排空后分开计数。** 内容最终写入前 **0/128** 次欠载；128 次都读到完整的播放头帧数，每次有 1 次最终写入后的尾部计数，出现在观察到排空前约 0–11.81 ms。它不计为段间断流；原始计数和帧位置仍保留，不以静音跑分声称无可听杂音。
- **实际写入的 PCM 均与 P0 逐位一致。** 每次用 `AudioTrack.write()` 已接收的 PCM16 字节逐次验证，短句 15,600 帧 / 一次 D32，长句 152,400 帧 / 两次 D128（原 127＋127）。没有把系统混音输出当作逐位对照。冷与常驻共用同一进程的 VmHWM，常驻行包含该进程冷加载时可能达到的峰值；表中 App 与 worker 峰值分别统计，不相加当同步峰值。
- **ONNX 回退另验。** 故意不给 `.ort`，用同一 AudioTrack 链路跑短句一冷一热：实际后端为 ONNX，常驻仍复用会话，两个 PCM 完全相同；不计入正式 mmap 对照。不改系统 TTS、不替换活动部署、不改四档路由。

[四组统计](titan1-muted-01/summary.json) · [128 次逐次记录](titan1-muted-01/samples.json) · [执行命令](titan1-muted-01/commands.jsonl) · [校验值与制品清单](titan1-muted-01/manifest.json) · [短句 PCM 试听](titan1-muted-01/short_resident.wav) · [长句 PCM 试听](titan1-muted-01/long_resident.wav) · [ONNX 回退原始数据](titan1-smoke-02/fallback.json)

现有 NP7 路线另有 [5/15 音量的扬声器正式复测](titan1-audible-formal-01/REPORT.md)：短句和长句各测冷启动、常驻 32 次。该矩阵单独归档，不并入上面的静音统计，也不并入 [非静音试播](AUDIBLE_SPOT.md)。[普通 APK 的 uSDK 补验证](USDK_AND_AUDIBLE.md) 是独立实验，不作为这条 NP7 路线的部署前提。如需声学首音，使用外部录音或声学回环作为独立时间基准。
