# 公开仓库与本地实验的区别

公开版保留 Kokoro 的分阶段提交、实验脚本、报告和文本证据。私人聊天链接和日志里的本机用户目录已移除或替换；Git 提交 ID 因此与本地原始归档不同，按同名阶段标签定位。

模型权重、ONNX/.ort/TFLite/DLA、厂商 SDK、录音与 WAV 不随 Git 分发。按各实验的来源及构建说明从合规渠道另行准备。脱敏的日志记录原始环境和命令形状，需按自己的安装路径调整，不能照抄本机用户名。

Zipformer／ASR 旁支的几份上游源码与头文件快照保留在原实验目录，不随此公开仓库分发。复现这些旁支时，按各实验说明准备对应版本的上游依赖：[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)、[MNN](https://github.com/alibaba/MNN)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)。这些项目各自使用其上游许可证；本仓库未在公开时额外为本项目授予开源许可。

Turbo+ 从官方源重建，入口见[五天教程](tutorial/README.md)。公开记录限于可核对的测量和质量数据，私有设备目录、应用打包工程和 SDK 资料不在发布范围。
