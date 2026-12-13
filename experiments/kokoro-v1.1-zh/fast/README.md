# v1.1-zh · Turbo+ 实验入口

[五天教程与全部命令](../../../tutorial/README.md) · [可执行构建顺序](../../../tutorial/reproduce.py) · [Android 推理程序](stream.cc)

| 想找哪一步 | 从这里读 |
|---|---|
| CPU 预测时长、前后段拆分 | [slim/build.py](slim/build.py) → [slim/split.py](slim/split.py) → [slim/loop.py](slim/loop.py) |
| 迁移连续解码图、改写 Snake 和掩码 | [decoder.py](turbo/decoder.py) · [rewrite.py](turbo/rewrite.py) · [dense.py](turbo/dense.py) |
| 编译、共享权重、选档 | [配方](turbo/compile.py) · [提取](turbo/share.py) · [分派](turbo/plans.h) · [双端校验](turbo/check_selector.py) |
| 组包、真机回放、验收 | [install.py](turbo/install.py) · [speak.py](speak.py) · [历史数据核验](turbo/test_host.py) |

公开数据保留[分组对照](turbo/final/paired/results.json)、[音色筛选](turbo/casting/review.json)、[归档覆盖](turbo/final/installed/results.json)与对应的[总表](turbo/final/checks.json)。从仓库根运行 `python -m unittest discover -s experiments/kokoro-v1.1-zh/fast/turbo -p test_host.py` 核对历史记录。新构建不把这些记录当作本次设备的运行结果；请看工作区的 `verified.json`。
