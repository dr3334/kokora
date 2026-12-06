# Zipformer CPU 测试音频来源

这 36 条带参考文本的公开测试音频约 **248.816 秒**。同一组 WAV 和同一份参考用于 Titan_1 的 FP32 / 混合 INT8 对照；这是分散选取的小样本，用于观察两个版本的差异，不是论文完整测试集结果。

| `refs.tsv` 分组 | 原测试集 / 指标 | 条数 / 说话人 | 音频时长 |
| --- | --- | ---: | ---: |
| `librispeech-test-clean` | LibriSpeech test-clean / WER | 12 / 12 | 80.735 s |
| `librispeech-test-other` | LibriSpeech test-other / WER | 12 / 12 | 110.965 s |
| `aishell1-test` | AISHELL-1 test / CER | 12 / 12 | 57.116 s |

## 抽样和转换

每个测试 split 按 Hugging Face Dataset Viewer 的行顺序等距分成 12 段，固定选各段中点：设 `N` 为 split 上游条数，第 `i` 个样本选择行号 `floor((2*i+1)*N/24)`，其中 `i=0..11`，行号从 0 开始。三个 split 的 `N` 分别是 2,620、2,939、7,176；选择独立于识别输出。用 [Dataset Viewer `/rows` API](https://huggingface.co/docs/dataset-viewer/rows) 读取原录音和同一行的参考文本，不使用模型生成参考。

- **英语：** [OpenSLR SLR12 / LibriSpeech](https://openslr.org/12)，CC BY 4.0；数据源 Vassil Panayotov 等、LibriVox 有声书。下载源为 [OpenSLR 的 Hugging Face 仓库](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1)，`clean/test`、`other/test`。
- **普通话：** [OpenSLR SLR33 / AISHELL-1](https://openslr.org/33)，Apache 2.0；来源北京希尔贝壳科技有限公司。取 [UltraEval-Audio 公共镜像](https://huggingface.co/datasets/TwinkStart/AISHELL-1/tree/2a509ef3a7a88d3234205eaeecba39fdd9d50518) `default/test`；12 条参考已逐 ID 与 [AISHELL 发布的原始 v0.8 转写](https://huggingface.co/datasets/AISHELL/AISHELL-1/blob/8515aae/data_aishell/transcript/aishell_transcript_v0.8.txt) 核对（忽略空格后全部一致）。
- 原始音频均已是 16 kHz 单声道。将 LibriSpeech FLAC 解码为 PCM16 WAV；AISHELL WAV 按同一 PCM16 格式写出。未重采样、剪辑、调响度或拼接。保存的参考保持原文字与空格（除行首尾空白）；评分器在计算 WER/CER 时再统一规范化。

[refs.tsv](refs.tsv) 每行依次为文件名、分组、上游参考文本；[source-rows.json](source-rows.json) 记录全部源 ID、说话人、行号、数据修订与精确时长。所有 36 个 WAV 已按 TSV 查验存在且均为 16 kHz、单声道、16-bit PCM。这一批没有带参考的自然中英混读，也没有 WenetSpeech Test Net / Test Meeting；不据此给混读或 WenetSpeech 的误差率。

