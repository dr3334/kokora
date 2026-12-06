# Titan 1｜普通 APK 的 uSDK 验证和非静音试播

## uSDK 是 APK 的公共入口，不是私有 Runtime 的开关

P13 上次探测的是私有 `/vendor/lib64/libneuron_runtime.7.so`，它在普通 APK 命名空间里不可用。在另一个普通实验 APK 中按系统公共库声明加载，Titan 1 实际提供 `libneuronusdk_adapter.mtk.so` **8.2.26** 和 `libneuronusdk_adapter.9.mtk.so` **9.2.0**。APK 在 uSDK 8 上编译了一个 FP32 ADD，保存 2,870 B 的 Adapter 缓存，释放原对象后重新载入和执行，得到预期的 **[5, 5, 5, 5]**。APK UID 为 10240；没有修改系统库权限。[真机输出](usdk/evidence/probe.log) · [MediaTek 开发文档](https://developer.mediatek.com/ai/64254ccbf55b040d6989a99a.html) · [Android 公共库声明](https://developer.android.com/guide/topics/manifest/uses-native-library-element)

**现有 Kokoro D65 尚未走 APK 内的 uSDK。** 它用 NP7 编译；这台机的公共 Adapter 是 NP8/NP9，现有本地工具没有找到匹配的 NP8/NP9 离线编译器。没有做跨主版本盲试。下一步先使用匹配 Titan 1 的 NP8 工具重编 D65，在 APK 内核对相同夹具的 39,000 点 PCM，再决定是否以 uSDK 替换 P13 的独立 worker。

## 外放已试，仍走已经验证的 P13 路径

Titan 1 内置扬声器、媒体音量 **5/15**，未静音；没有更改音量。短句、长句均各跑一次冷启动和常驻，另有一冷一热的短句 ONNX 回退。六次 PCM 均与 P0 逐位一致，播放中未观察到欠载，均排空至预期帧数。这一组是外放试播，**不是 uSDK 跑 Kokoro 的证据**，也不并入 P13 的 128 次静音呈现统计。[试播明细](AUDIBLE_SPOT.md) · [长句 WAV](titan1-audible-spot-01/long_resident.wav)

两个实验 APK 均已清理，默认部署和四档路由未修改。
