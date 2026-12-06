"""Render verified Titan measurements for the P8 report."""
import argparse
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
TAGS = {"cpu": "原图 CPU FP32", "float": "D65 浮点 NPU", "strict": "原严格 INT8",
        "strict_recal": "重标定严格 INT8", "mixed": "6 FC 混合"}

def thermal_record(d):
    groups = {}
    for p in sorted((d / "thermal").glob("*.log")):
        s = p.read_text(encoding="utf-8")
        m = re.search(r"^\s*temperature:\s*(-?\d+)\s*$", s, flags=re.M)
        zones = []
        for row in s.splitlines():
            match = re.fullmatch(r"(thermal_zone\d+) (.+) (-?\d+)", row)
            if match:
                z, t, v = match.groups()
                zones.append([z, t, int(v)])
        groups[p.stem] = {"battery_deci_c": int(m[1]) if m else None, "thermal_zones_raw": zones}
    return groups

def render(d):
    r = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    c = r["conditions"]
    assert set(c) == set(TAGS) and all(c[t]["hot_ms"]["n"] == 32 for t in TAGS)
    rel = d.relative_to(H).as_posix()
    temps = thermal_record(d)
    (d / "temperature.json").write_text(json.dumps(temps, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    bt = [m["battery_deci_c"] / 10 for m in temps.values() if m["battery_deci_c"] is not None]
    mix = c["mixed"]; base = c["float"]; strict = c["strict"]; rec = c["strict_recal"]
    gain = lambda a: 100 * (1 - a["hot_ms"]["p50"] / base["hot_ms"]["p50"])
    claims = {
        "strict_reproduced_clipping": any(x["pcm16_clamped"] > 0 for x in strict["quality_vs_same_phone_cpu"].values()),
        "strict_recal_clips": any(x["pcm16_clamped"] > 0 for x in rec["quality_vs_same_phone_cpu"].values()),
        "mixed_release_gates_pass": all(r["gates"][k] for k in
            ("mixed_six_snr_ge35_db", "mixed_zero_pcm16_clipping", "mixed_gain_ge5_pct", "mixed_p95_no_regression")),
    }
    (d / "claims.json").write_text(json.dumps(claims, indent=2) + "\n", encoding="utf-8")
    answer = (f"在同一频谱 D65 切口，原严格 INT8 的端到端热 p50 相对浮点{'下降' if gain(strict)>=0 else '上升'} {abs(gain(strict)):.2f}%；"
              f"同机复测{'重现' if claims['strict_reproduced_clipping'] else '未重现'}了 PCM16 削顶。"
              f"重标定严格 INT8 {'仍有' if claims['strict_recal_clips'] else '没有'} PCM16 削顶；"
              f"6 FC 混合的热 p50 相对浮点{'下降' if gain(mix)>=0 else '上升'} {abs(gain(mix)):.2f}%，"
              f"{'达到' if claims['mixed_release_gates_pass'] else '未达到'}本轮门槛。保持现发布档及路由。")
    out = [answer, "", "## Titan 1 复测", "",
           "同一输入 `Hello world.` / af_heart / 16 token / D65 / 39,000 样本 / 1.625 s。"
           "每条件 4 批，每批 2 次预热、8 次记录，交错逆序，共 32 个热样本；"
           "同一个原生 CLI、ORT CPU EP、`taskset f0`、4 线程。`ms` 是 ORT 整句调用，不含初始化与文件写出；"
           "NPU sync 为同步 Runtime 调用墙钟，含边界开销，不是纯 MDLA kernel 时间。",
           "", "| 条件 | 整句 p50 / p95 (ms) | NPU sync p50 (ms) | RTF p50 / p95 | 进程 PSS p50 (MiB) | VmHWM max (MiB) |",
           "|---|---:|---:|---:|---:|---:|"]
    def val(m, key):
        return f"{m[key] / 1024:.2f}" if key in m else "未读取"
    for t, label in TAGS.items():
        k = c[t]
        out.append(f"| {label} | {k['hot_ms']['p50']:.2f} / {k['hot_ms']['p95']:.2f} | "
            f"{k['npu_sync_ms']['p50']:.2f} | {k['rtf']['p50']:.3f} / {k['rtf']['p95']:.3f} | "
            f"{val(k['process_memory_kib']['pss_kib'], 'p50')} | {val(k['process_memory_kib']['vmhwm_kib'], 'max')} |")
    thermal = (f"批次前/后读取电池传感器 {len(bt)} 次，范围 **{min(bt):.1f}–{max(bt):.1f} °C**"
               if bt else "ADB 没返回可解析电池温度")
    zones = {z[1] for m in temps.values() for z in m["thermal_zones_raw"]}
    thermal += f"；可读的 thermal zone 类型数 {len(zones)}。"
    out += ["", f"{thermal} 温度是读到的传感器记录，不用来推断 APU 核温。PSS/HWM 每批进程结束前记录一次，"
            "不含其他进程和不可见厂商驱动内存。进程首轮和会话加载单列在 JSON，未计入热分位数。",
            "", "### 同设备波形与削顶", "",
            "下表 SNR 是**裁剪前**的 float32 波形相对同手机 CPU FP32；斜线后是按"
            "`round-even(x×32768)` 转为 int16 时越界而必须裁剪的样本个数。WAV 未做音量归一化。",
            "", "| 语句 / 音色 | D / 样本 | 浮点 SNR / 削顶 | 原严格 INT8 | 重标定严格 INT8 | 6 FC 混合 |",
            "|---|---:|---:|---:|---:|---:|"]
    for cid, v in base["quality_vs_same_phone_cpu"].items():
        pair = []
        for t in ("float", "strict", "strict_recal", "mixed"):
            w = c[t]["quality_vs_same_phone_cpu"][cid]
            pair.append(f"{w['snr_db']:.2f} / {w['pcm16_clamped']}")
        out.append(f"| {v['text']} / {v['voice']} | {v['d']} / {v['samples']:,} | " + " | ".join(pair) + " |")
    worst = min(mix["quality_vs_same_phone_cpu"], key=lambda k: mix["quality_vs_same_phone_cpu"][k]["snr_db"])
    clip = max(strict["quality_vs_same_phone_cpu"], key=lambda k: strict["quality_vs_same_phone_cpu"][k]["pcm16_clamped"])
    out += ["", f"试听同句削顶对照：[CPU 参考]({rel}/cpu/{clip}.wav) · [原严格 INT8]({rel}/strict/{clip}.wav) · "
            f"[重标定严格 INT8]({rel}/strict_recal/{clip}.wav)。混合最差测试句：[CPU 参考]({rel}/cpu/{worst}.wav) · "
            f"[混合]({rel}/mixed/{worst}.wav)。对应目录同时包含裁剪前 `.f32` 和裁剪后 `.pcm16`，"
            "严格版和重标定版的 `spectral/` 另有真实 NPU 端口的 INT8 频谱及反量化值。"
            "中间激活 NPZ 来自主机 LiteRT；设备内部激活未取得。",
            "", f"[逐次样本和质量汇总]({rel}/summary.json) · [ADB 原始命令]({rel}/commands.jsonl) · "
            f"[设备标识]({rel}/identity.txt) · [逐批温度]({rel}/temperature.json) · [临时目录清理]({rel}/cleaned.txt)。",
            "", "**下一步：** 不把整体 INT8 或更多同分布校准句视为 D65 默认候选。若继续量化，"
            "先按残差块保留方差、反平方根与紧随的缩放为浮点，并在一次 NPU 调用内检查整数岛数、"
            "Q/DQ 带宽和目标执行计划；在与发布 PCM65 完全相同的接口上重新通过质量和速度门槛后才讨论切换。",
            ""]
    return "\n".join(out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result_dir", type=Path)
    a = p.parse_args()
    path = a.result_dir.resolve()
    if not path.is_relative_to(H / "device"):
        raise ValueError(path)
    result = render(path)
    (H / "TITAN_RESULTS.md").write_text(result, encoding="utf-8")
    print(result)

