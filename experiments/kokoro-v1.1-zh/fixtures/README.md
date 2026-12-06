# Kokoro v1.1-zh 中文输入夹具

## 需求 spec

独立使用同一 ModelScope 修订的 v1.1-zh 配置词表、官方音色和 v1.1 Mandarin 前端，不拿 v1.0 词表或音色补位。为同一句保留原文、音素、token、实际送入图的样式行及可重放的 ONNX / smart 输入。四个静态桶由真实模型的时长分支确定，不能用文本或音素长度推测。

## 技术路线 spec

- [ModelScope 配置与权重目录](../source/) 使用 `hexgrad/Kokoro-82M-v1.1-zh` 修订 `3bb92ed837a15179e8ccae96912cf71b196279ee`。女声 `zf_094`、男声 `zm_010` 都从该修订的 ModelScope API 取得，文件字节与发布 SHA-256 匹配；见[来源记录](voices/sources.json)。
- [词表差异](vocab-diff.json)：v1.0 115 个到 v1.1-zh 171 个，图 embedding 尺寸 178。共享符号的 ID 未变，v1.1 新增 `/`、注音和扩展音节符号、数字声调；v1.0 的声调箭头等符号被移除。音素不在新表中即失败，不按 KModel 通常的行为静默丢字符。
- [官方 KPipeline](https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py) 在 v1.1-zh Mandarin 采用 `misaki.zh.ZHG2P(version="1.1")`；纯中文提前走同一 G2P 分支，能检查第三声变调（例如「你好」为 `ㄋㄧ2ㄏㄠ3.`）。中英采用[官方示例](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh/blob/main/samples/make_zh.py)的 English callback 方式，逐段记录原英文与实际音素，并拒绝跳过任一英文词。
- 官方 `.pt` 是 float32 `[510,1,256]`，`L` 个有效音素选零基 `L-1` 行；ONNX 传 `[0, *content, 0]` `int64[1,L+2]`、`style FP32[1,256]`、`speed FP32[1]`。保持现有 smart 用 `spoken` 索引：`voices/*.smart.bin` 是 511×256 的完整兼容 bank，原始 510 行整体后移一行，前置第 0 行是首行的副本。分段时现有 smart 继续按各段真实有效音素数取行；**以此避免把原厂未移位 bank 直接给现有 smart 而偏一行**。
- `cases/<名称>/onnx/` 有等价 `.bin` / `.npy`；`cases/<名称>/smart/` 有**不含 BOS/EOS** 的 `input_ids.bin`、`cuts.bin`、`speed.bin`、完整兼容 `voice.bin`。切点标记按字符而非字节，沿用英文防断规则，额外保护中文声母、韵母、声调及词分隔符，保留原始音素序列。
- [完整 13 项夹具清单](manifest.json) · [纯中文声学时长网格](duration-grid.json) · [中英混合声学时长网格](duration-grid-mixed.json) · [四档投入编译的数据](bucket-manifest.json) · [完整 G2P 原始日志](prepare-final.log) · [原生输入字节验收](fixture-validation.json)。时长从 `export/model.onnx` 的 `/encoder/Gather_output_0` 提取，**ORT CPU 主机实测**，不是 Titan 延迟或音质验收。

## 四档固定夹具

| 容量 | 内容 | 音色 | 语速 | 实际 d | 预计整段时长 |
|---:|---|---|---:|---:|---:|
| 32 | 谢谢。 | zm_010 | 1.50 | 31 | 0.775 s |
| 65 | 好。 | zf_094 | 1.35 | 64 | 1.600 s |
| 128 | 你好。 | zf_094 | 1.0 | 98 | 2.450 s |
| 200 | 请坐，我给你倒杯水。 | zf_094 | 1.0 | 150 | 3.750 s |

普通语速、纯中文多种文本的实测 d 从 46 到 336；`zh_long` 原句 d=265，可以带入 smart 做超 200 分段回归。每个桶的源音素、语速、实际时长向量及两个输入目录均写入各自 `fixture.json`。这些已提交给部署编译用的桶保持固定。

## 普通语速的混合补充夹具

| 夹具 | 原文 | 音色 | 主机 d / 路由 |
|---|---|---|---:|
| `mixed_short` | 你好，Hello world。 | zf_094 | 122 / 128 |
| `mixed_medium` | 早上好，Good morning。下次再见。 | zf_094 | 179 / 200 |
| `mixed_medium_male` | 请说 Thank you，然后再说 See you soon。 | zm_010 | 157 / 200 |
| `mixed_long` | 欢迎参加语音测试。请先听 Hello world，再听 Good morning，最后说 Thank you。 | zf_094 | 329 / 需分段 |

9 项纯中文和 4 项混合均由正式 quiet KPipeline 运行验证；纯中文结果与提前发出的直接 `misaki.zh.ZHG2P(version='1.1')` 输入逐位一致。夹具校验共复核 **13 个正常素材 + 4 个固定桶**的 `.npy`/`.bin`、token、声调/词分隔切点及完整 bank；两份 `.pt` 经 `torch.load(..., weights_only=True)` 的张量均与独立存储解包逐位一致。

## 复现

从 `D:\kokora` 运行，先确保同修订的 `source/config.json` 和文件目录元数据已落盘：

~~~powershell
$base = 'experiments/kokoro-v1.1-zh/fixtures'
.\.venv\Scripts\python.exe -X utf8 -B "$base/fetch_voices.py"
uv venv "$base/.frontend" --python "encoder/.venv/Scripts/python.exe"
uv pip install --python "$base/.frontend/Scripts/python.exe" "misaki[zh]==0.9.4" "numpy==2.2.6"
& "$base/.frontend/Scripts/python.exe" -X utf8 -B "$base/prepare.py" --zh-only
.\encoder\.venv\Scripts\python.exe -X utf8 -B "$base/select_buckets.py" --manifest "$base/manifest-zh.json"
~~~

完整中英 KPipeline 使用 [实跑版本](versions.json)。以下只依赖本实验放在 `fixtures/` 的 [官方 PyTorch CPU wheel](https://download.pytorch.org/whl/cpu/torch-2.9.1%2Bcpu-cp311-cp311-win_amd64.whl) 和 [spaCy 英文小模型](https://huggingface.co/spacy/en_core_web_sm/tree/8fb6f81)（本地文件名按 wheel 内元数据版本更正）。单独的 `PYTHONPATH` 覆盖兼容层，不需要改共用导出环境：

~~~powershell
$python = "$base/.frontend/Scripts/python.exe"
uv pip install --python $python "misaki[zh,en]==0.9.4" "kokoro==0.9.4" "spacy==3.7.5" "transformers==4.55.4" "$base/torch-2.9.1+cpu-cp311-cp311-win_amd64.whl" "$base/en_core_web_sm-3.7.1-py3-none-any.whl"
uv pip install --python $python --target "$base/.numpy126" "numpy==1.26.4" "click==8.1.8" "typer==0.12.5"
$env:PYTHONPATH = (Resolve-Path "$base/.numpy126").Path
& $python -X utf8 -B "$base/prepare.py"
.\encoder\.venv\Scripts\python.exe -X utf8 -B "$base/select_buckets.py" --mixed-only
~~~

[初次加载失败](prepare.log) 是 spaCy/Thinc 与 NumPy 2.x 的二进制 ABI 不匹配；[后续失败](prepare-success.log) 是新版 Typer 不再安装 spaCy 3.7.5 需要的 `click`。最终固定兼容版本后全量通过。本目录不包含设备执行或实机时序；混合语音是否保真由实机测试另验。
