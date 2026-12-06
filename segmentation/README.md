# Smart 分段：让长句进入 NPU，完整保留每段语音

`--mode smart` 按模型预测的**声学时长**决定是否分段：不超过 5 秒就整句合成，超过才在合适的音素边界拆分。每个最终段调用一次生成器 NPU；输出 WAV 按原顺序拼接每段的完整波形，保持 24 kHz 单声道，不插入停顿，也不删除模型生成的停顿。

## 直接导出长句与边界

在仓库根目录运行下例。输入是音素串；将两份相同短语放在**同一个** `--phonemes` 参数中才能验证长句分段。重复传 `--phonemes` 表示独立的不同句子。

```powershell
$ph = (Get-Content -Encoding utf8 -Raw vocoder/bucket200-fold-fp16io/long/fixture.json | ConvertFrom-Json).phonemes
.venv/Scripts/python.exe -X utf8 hybrid/synthesize.py --mode smart --phonemes "$ph $ph" --output speech.wav --segments-dir speech-parts
```

`speech-parts/utterance-001/segments.json` 记录每段音素、左闭右开的字符区间 `[begin,end)`、声学帧数及对应的 `001.wav` 等分段文件。区间按输入音素串的 Unicode 码点计数，不是 UTF-8 字节偏移。`duration_only_runs` 是只预测时长、未启动生成器的次数；`npu_runs` 是实际生成器调用次数。

## 需求 spec

- 保留输入顺序，分段区间无遗漏、无重叠。不按字符数估算是否命中 5 秒：短串也可能因降速而超时。
- 对可合成的合法输入，每个最终段的实际预测帧数 `d` 为 1～200，输出精确为 `600d` 个样本；超过 510 个内容符号不送入有 512 token 限制的编码器。
- 拼接后的样本数等于所有原始分段样本数之和，最终 PCM 与分段 PCM 顺序拼接逐样本相同，包括所有低能量样本。清单保留 `head_trim` 和 `tail_trim`，两者恒为 0，以便旧消费者继续读取。
- 声学分段与“不分段整句”是两种韵律条件，不能要求波形相等。分开验证输入覆盖、生成器路由、拼接一致性和内容可辨识度。

## 技术路线 spec

1. **先预测，再决定是否渲染。** [gate.py](gate.py) 只让预测时长所需的前缀在 ONNX `If` 前执行。各 token 的时长为正且总计不超过 200 帧，才进入声学解码、STFT 和生成器分支；否则返回真实的逐 token 时长与空波形，不为随后会拆分的父句合成一遍声音。
2. **用真实时长找合法切口。** [smart.h](smart.h) 根据父句的逐 token 时长平衡子段，切点打分倾向句末、分句、词边界，再到合法的音素边界。[phoneme_breaks.py](../hybrid/phoneme_breaks.py) 标记数字区间对应的原字符位置，不在重音前缀和它修饰的音素之间、或元音和长度标记/组合符之间断开。超过内容 token 或音色行上限时先按符号边界拆开，再预测子段。
3. **每个子段重新估时。** 子段重新添加 BOS/EOS，以实际发音符号数量选择原音色库行，并用同一语速计算时长。内部段界新出现的首尾空格不作为发音符号送模，但它们仍归属于清单中的原始区间。分段后上下文和 BOS/EOS 改变，不能按父句预测机械切割波形；单个音素加 BOS/EOS 仍超过 200 帧时明确报错。
4. **完整拼接。** [native runner](../hybrid/kokora.cc) 按段顺序输出原有 float32 样本；宿主对组合输出和每个导出段使用同一 PCM 编码。[verify.py](verify.py) 核对覆盖、每段帧数、总样本数、NPU 调用数及整份 PCM，不允许用静音阈值放宽相等条件。

## 为什么取消接缝裁静音

以 “Hello world. Good morning. How could I know?” 重复两次为例，固定两段已经合成的波形，各为 76,200 个样本，只改变拼接方法：

| 拼接方法 | 合成后样本数 | 同一识别器、忽略标点的对照 |
|---|---:|---|
| 旧策略：缩短低能量接缝 | 151,560 | [15/16 词](evidence/asr.txt)，第一处 “How **could** I know” 漏了 could |
| 完整按序拼接 | 152,400 | [16/16 词](evidence/no-trim-asr.txt)，与[不分段对照](evidence/unsplit-asr.txt)词序一致 |

两种拼接相差 840 个样本，即 35 ms；[未裁剪 WAV](evidence/no-trim.wav) 是两个原始分段 PCM 的逐样本拼接。这个 ASR 对照只说明该例对停顿处理敏感，并不能判定被剪掉的样本中含有某个词。既然缩短接缝没有改善这个样例，默认直接保留模型输出。

最终部署包从原始音素重新生成了[6.350 秒的 WAV](evidence/demo/002.wav)：实际两段各 127 帧（3.175 秒），完整拼接 152,400 点；[最终独立识别结果](evidence/release-asr.txt)保留两次完整短语。原本预测为 5.025 秒的边界例拆分后是 147 和 106 帧，合计变为 6.325 秒：增加的 BOS/EOS 和上下文改变了节奏。要复现原句时长，应选 `--mode bucket` 而非截取或加速播放分段波形。

## 构建与回归

已有基础桶图和归档时，重新组装 smart 图并构建 Android runner；换机或更新二进制后，在合成命令中加 `--install`。其他模型依赖见[部署说明](../hybrid/README.md)。

```powershell
.venv/Scripts/python.exe -X utf8 segmentation/package.py
.\hybrid\build.ps1
.venv/Scripts/python.exe -X utf8 -m unittest discover -s segmentation/tests -v
```

端到端回归覆盖短句、重复长句、**200/201 帧边界**以及 **551 个内容符号**的输入。边界样例使用上例的 `$ph`，原验收音色 af_heart，语速分别为 0.63957 和 0.63494；它们预测的**父句**时长为 200 和 201 帧。检查看前者是否只有一段，后者是否先触发时长探测再拆分；不把分段后的总帧数当作父句时长。超词表长度样例是用空格连接同一 `$ph` 12 次，核对所有原始符号均由清单覆盖。将这些合成结果按 [verify.py](verify.py) 中的案例名导出至 `segmentation/evidence/` 后运行：

```powershell
.venv/Scripts/python.exe -X utf8 segmentation/verify.py
```

[设备逐例回归汇总](evidence/checks.json) 记录每例的实际段长、时长探测次数、NPU 调用数和总样本数。[一键设备回归](regress.py)（`.venv/Scripts/python.exe -X utf8 segmentation/regress.py --install`）会用当前部署重生成上述 WAV、清单和核验结果。
