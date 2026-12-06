"""Send Mandarin text to the NP7 worker, playing each PCM block on Titan 1."""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
import threading
import unicodedata

from build_player import APK, HERE, ROOT, SOURCES, build

sys.path.insert(0, str(ROOT / "hybrid"))
from synthesize import make_inputs

APP = "kokoro.listen"
EXPS = ROOT / "experiments"
VOICE = EXPS / "android-dialogue-15s/build/turn-00/voice.bin"
LEXICON = (Path(r"\\wsl.localhost\Ubuntu-22.04\home") / Path.home().name / "kokoro-backends"
           / "models/community-kokoro-v1.0-MNN/lexicon-zh.txt")
MODELS = {
    "p13-worker": EXPS / "p13/native/build/p13-worker",
    "libonnxruntime.so": ROOT / "hybrid/build/jni/arm64-v8a/libonnxruntime.so",
    "verified.ort": EXPS / "p6-p11/p10/smart-lab.ort",
    "verified.onnx": EXPS / "p0-ort-offline-20261206/smart-optimized.onnx",
    "generator_32.dla": ROOT / "vocoder/bucket32-fold/late.dla",
    "generator_65.dla": ROOT / "waveopt/release65/wave.dla",
    "generator_128.dla": ROOT / "vocoder/bucket128-fold/late.dla",
    "generator_200.dla": ROOT / "vocoder/bucket200-fold-fp16io/late.dla",
    "voice.bin": VOICE,
}
PUNCTUATION = str.maketrans({"。": ".", "、": ",", "「": "", "」": "", "『": "", "』": "",
                            "《": "", "》": "", "〈": "", "〉": "", "“": "", "”": "",
                            "\"": "", "‘": "", "’": ""})


def phonemize(message, lexicon):
    """Longest dictionary match within each Chinese span; punctuation keeps legal cuts."""
    normalized = unicodedata.normalize("NFKC", message).translate(PUNCTUATION).strip()
    if not 1 <= len(normalized) <= 300:
        raise ValueError("请输入 1–300 个字符的普通话文本。")
    words = {}
    with lexicon.open(encoding="utf-8-sig") as glossary:
        for line in glossary:
            parts = line.split()
            if len(parts) > 1:
                words.setdefault(parts[0], "".join(parts[1:]))
    if not words:
        raise ValueError(f"普通话词典为空：{lexicon}")
    max_word = max(map(len, words))
    symbols, matched = [], False
    i = 0
    while i < len(normalized):
        char = normalized[i]
        if char.isspace() or char in ",.;:!?—()":
            symbols.append(" " if char.isspace() else char)
            i += 1
            continue
        j = min(i + max_word, len(normalized))
        while j > i and normalized[i:j] not in words:
            j -= 1
        if j == i:
            raise ValueError(f"词典没有「{char}」的读音；请先将数字、英文或生僻字改为常用中文。")
        symbols.append(words[normalized[i:j]])
        matched = True
        i = j
    if not matched:
        raise ValueError("请输入含有汉字的文本。")
    return "".join(symbols)


def play(serial, inputs):
    env_adb = os.environ.get("ADB", "adb")
    adb = [env_adb] + (["-s", serial] if serial else [])
    token = secrets.token_hex(16)

    def call(*args, timeout=30, check=True):
        p = subprocess.run([*adb, *map(str, args)], text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        result = p.stdout.replace(token, "<token>").strip()
        if check and p.returncode:
            raise RuntimeError(result or f"adb {args[0]} 失败（{p.returncode}）")
        return result

    def cleanup(*args):
        try:
            return call(*args, timeout=10, check=False)
        except (subprocess.SubprocessError, OSError) as err:
            print(f"清理试听资源时 adb 未响应：{err}", file=sys.stderr)
            return ""

    model, board = call("shell", "getprop ro.product.model; getprop ro.board.platform").splitlines()
    if board != "mt6897":
        raise RuntimeError(f"要连接 Titan 1 / MT6897；当前连接的是 {model} / {board}。")
    if "package:" in call("shell", f"pm path {APP}", check=False):
        raise RuntimeError(f"设备上已有 {APP}；为避免覆盖，试听已停止。")
    for path in MODELS.values():
        if not path.is_file():
            raise FileNotFoundError(f"缺少已验证的模型或运行文件：{path}")
    if not APK.is_file() or any(s.stat().st_mtime > APK.stat().st_mtime for s in SOURCES):
        print("正在本机编译独立播放器……", flush=True)
        build()
    remote = call("shell", "mktemp -d /data/local/tmp/kokoro.listen.XXXXXX")
    if not re.fullmatch(r"/data/local/tmp/kokoro\.listen\.[A-Za-z0-9]+", remote):
        raise RuntimeError(f"设备未返回有效的试听临时目录：{remote}")
    installed = False
    worker = None
    try:
        print(f"连接到 {model}，正在复制试听模型和播放器；此阶段还没开始生成。", flush=True)
        for name, path in MODELS.items():
            call("push", "-q", path, f"{remote}/{name}", timeout=180)
        call("shell", f"chmod 700 {remote}/p13-worker && mkdir {remote}/input")
        for name in ("input_ids.bin", "cuts.bin", "speed.bin"):
            call("push", "-q", inputs / name, f"{remote}/input/{name}")
        call("install", APK, timeout=60)
        installed = True
        args = [f"{remote}/p13-worker", "0", token, "verified.onnx", "verified.ort",
                "voice.bin", "input", "input", "1"]
        launch = (f"cd {remote} && echo $$ > worker.pid && "
                  f"exec /system/bin/timeout 240 env LD_LIBRARY_PATH=. taskset f0 {shlex.join(args)}")
        with tempfile.TemporaryFile() as stderr:
            worker = subprocess.Popen([*adb, "shell", "-T", launch], stdout=subprocess.PIPE,
                                      stderr=stderr, text=True, encoding="utf-8", errors="replace")
            ready = queue.SimpleQueue()
            threading.Thread(target=lambda: ready.put(worker.stdout.readline()), daemon=True).start()
            try:
                line = ready.get(timeout=10)
            except queue.Empty:
                line = ""
            if not (port := re.fullmatch(r"READY ([1-9][0-9]*)\s*", line)):
                stderr.seek(0)
                message = stderr.read().decode(errors="replace").replace(token, "<token>")
                raise RuntimeError("NP7 工作进程未就绪：" + (message or line.strip() or "未收到 READY"))
            print("开始请求生成。设备会在第一段就绪后播放，不等全文生成完。", flush=True)
            log = call("shell", "am", "instrument", "-w", "-r", "-e", "port", port[1],
                       "-e", "token", token, APP + "/.Listen", timeout=210)
            record = re.search(r"^INSTRUMENTATION_RESULT: listen_result=(\{[^\r\n]*\})", log, re.M)
            if record is None or "INSTRUMENTATION_CODE: -1" not in log.splitlines():
                stderr.seek(0)
                native = stderr.read().decode(errors="replace").replace(token, "<token>").strip()
                raise RuntimeError("\n".join(filter(None, (log or "播放器未返回结果", native))))
            metrics = json.loads(record[1])
            worker.wait(timeout=5)
            return metrics
    finally:
        if worker is not None:
            if worker.poll() is None:
                # Terminate only the timeout process launched in this exact scratch directory.
                cleanup("shell", f'if test -f {remote}/worker.pid; then '
                        f'pid=$(cat {remote}/worker.pid); '
                        f'if [ "$(readlink /proc/$pid/cwd)" = "{remote}" ]; then kill "$pid"; fi; fi')
                worker.terminate()
                worker.wait(timeout=5)
            worker.stdout.close()
        if installed and cleanup("uninstall", APP) != "Success":
            print(f"未能清理试听 APK，可在设备重新连上后运行 adb uninstall {APP}。", file=sys.stderr)
        cleanup("shell", f"rm -r -- {remote}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", help="要试听的普通话文本；留空时在终端输入")
    p.add_argument("--serial", help="adb 连接了多台设备时指定 Titan 1 序列号")
    p.add_argument("--lexicon", type=Path, default=LEXICON, help="已安装的普通话 lexicon-zh.txt")
    p.add_argument("--preview", action="store_true", help="只检查音素和分段输入，不连接设备")
    args = p.parse_args()
    sample = (HERE / "demo.txt").read_text(encoding="utf-8").strip()
    try:
        message = (args.text if args.text is not None else
                   input("粘贴一行普通话后回车（直接回车试听内置约 200 字样稿）：\n")).strip() or sample
        phonemes = phonemize(message, args.lexicon)
        with tempfile.TemporaryDirectory(prefix="kokoro-listen-") as tmp:
            inputs = Path(tmp) / "input"
            make_inputs(phonemes, VOICE, 1.0, inputs, smart=True)
            if args.preview:
                han = sum("\u4e00" <= char <= "\u9fff" for char in message)
                print(f"前端检查通过：{han} 个汉字、{len(phonemes)} 个音素符号。")
                return
            stats = play(args.serial, inputs)
        print(f"播放完成：{stats['audio_seconds']:.2f} 秒音频，{stats['segments']} 段，"
              f"播放中欠载 {stats['underruns']} 次；模型路径 {stats['backend']}。")
        if stats["onset_ms"] is not None:
            print(f"设备端从请求到首音约 {stats['onset_ms']:.0f} ms（AudioTrack 估算，不含传文件）。")
        if stats["muted"]:
            print("设备当前媒体音量为零或已静音；脚本没有修改音量。")
    except (RuntimeError, OSError, ValueError, EOFError, subprocess.SubprocessError) as err:
        p.exit(1, f"试听未完成：{err}\n")
    except KeyboardInterrupt:
        p.exit(130, "\n已取消试听。\n")


if __name__ == "__main__":
    main()
