"""Rebuild the comparable Titan tables from the kept logs, not any PC clocks."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from measure import CASES, FIXED, LEAD, READ, LENGTH, timing, dump
from samples import STUDIO

HERE=Path(__file__).resolve().parent
GROUPS=("paired","voices","fresh","long","readings")
ARMS={"base":"四档","current":"五档","turbo":"Turbo"}
LABELS={"d32":"谢谢 1.50","d65":"好 1.35","d128":"你好","d200":"倒水","long":"欢迎",
        LENGTH:"800 原文",FIXED:"800 纠音",LEAD:"800 首小句",READ:"800 按标点",STUDIO:"800 按标点校音"}
KINDS={"d200":"倒水","long":"欢迎","tea":"茶","rain":"雨",
       "ok":"好","home":"回家","night":"早点睡","bridge":"小桥"}


def label(name):
    if name in LABELS:
        voice=(CASES[name]["voice"] if name in CASES else "zf_001")
        return f"{voice} · {LABELS[name]}"
    voice,kind=name.split("-")
    return f"{voice} · {KINDS[kind]}"


def both(q,n=1):
    return f"{q['p50']:.{n}f} / {q['p95']:.{n}f}"


def minimum(q):
    return min(p["snr_db"] for p in q["parts"] if p["snr_db"] is not None)


def verify(folder,name,key,stats,q):
    blocks=[]
    for i in range(stats["cold_n"]):
        lines=(folder/f"{name}-{key}-{i}.log").read_text().strip().splitlines()
        rows=[json.loads(x) for x in lines if x.startswith("{")]
        assert len(rows)>=2 and [r["i"] for r in rows]==list(range(len(rows)))
        for row in rows:
            row["temp"]=sorted(int(lines[j])/10 for j in (0,-1))
            assert row["samples"]==q["samples"]
            assert [r["frames"] for r in row["parts"]]==[p["frames"] for p in q["parts"]]
        blocks.append(rows)
    all_rows=sum(blocks,[])
    if timing(all_rows)!=stats:
        raise ValueError(f"Measurement summary no longer matches logs: {name}, {key}")
    assert q["passes"] or (name==LENGTH and key=="base")
    return blocks


def ratios(block):
    return {"session_ms":block[0]["session_ms"],"main_first_ms":block[0]["main_first_ms"],
            "first_ms":median(x["first_ms"] for x in block[1:]),
            "last_ms":median(x["last_ms"] for x in block[1:])}


def thermals(root,*,paced=False):
    table=[]
    for group in GROUPS:
        path=root/group/"thermal.jsonl"
        if not path.exists():
            continue
        rows=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        def span(key):
            numbers=[r[key] for r in rows]
            return f"{min(numbers):.1f}–{max(numbers):.1f}"
        temps=Counter(r["phase"] for r in rows)
        table.append(f"| [{group}]({group}/thermal.jsonl) | {temps['after']} | {temps['cooling']} | "
                     f"{span('cpu_c')} | {span('npu_c')} | {span('skin_c')} | {max(r['status'] for r in rows)} | "
                     f"{max(r['service'] for r in rows)} | "
                     f"{len(list(path.parent.glob('*.overlap*.log')))} |")
    if not table:
        return []
    return ["## 派发和散热记录","",
            ("每个请求前及进程结束后取样，热请求在进程内等待准入。" if paced else "在每个进程前后、长进程约每 10 秒取样。")+
            "Android thermalservice 记录包括等待和重叠轮。HAL 取实时 CPU、NPU、SOC 和 SKIN，"
            "不把历史缓存当实时值；最高状态分别列 HAL 和系统。离散采样不代表运行中峰值。"
            "芯片 ≥82°C、SKIN ≥44°C、HAL 状态 ≥2 或系统 ≥3 时暂停；恢复需 <76°C、<42°C 且状态回落。"
            "系统状态为 2 时仅在全部 HAL 状态为 0 且满足恢复温度时派发。不改系统温控。","",
            "| 组 | 完成进程 | 等温采样 | CPU °C | NPU °C | SKIN °C | HAL | 系统 | 重叠排除 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",*table,""]


def overview(root,report,edition):
    rows=json.loads((root/"paired/results.json").read_text(encoding="utf-8"))
    assert set(rows)==set(report["paired"])
    selected=[v for group in report.values() for v in group.values()]
    requests=sum(x["requests"] for x in selected)
    parts=sum(x["segments"]*x["requests"] for x in selected)
    worst=min(v["min_snr_db"] for v in selected)
    scope=f"共 {len(report)} 组，" if len(report)>1 else "同一批交错对照中，"
    notes=["## 同一输入的加速比","",
           f"{scope}{edition} 共 {requests} 次合成、{parts} 次分段提交。"
           f"每条均按同机 CPU 的分段和样点校验；最低分段 SNR {worst:.2f} dB。"
           "复用相同输入的请求检验重复性，不当作独立文本。","",
           f"下表仅统计 paired 组。先对每条求‘对照的分位数 ÷ {edition} 的同一分位数’，再对各条倍率取中位数。"
           "固定音频长度时，热末包和热 RTF 的倍率相同。","",
           "| 对照 | 指标 | p50 中位倍率 | p50 范围 | p50 ≥2× | p95 中位倍率 | p95 ≥2× |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for key in ("base","current"):
        for row in rows.values():
            a,b=row["quality"][key],row["quality"]["turbo"]
            assert a["passes"] and b["passes"] and a["samples"]==b["samples"]
        for metric,title in [("session_ms","加载"),("main_first_ms","冷首包"),
                             ("first_ms","热首包"),("last_ms","热末包 / RTF")]:
            def side(q):
                return [r["summary"][key][metric][q]/r["summary"]["turbo"][metric][q] for r in rows.values()]
            def hits(values):
                return f"{sum(x>=2 for x in values)}/{len(values)}"
            m,t=side("p50"),side("p95")
            digits=3 if abs(min(m)-2)<0.01 else 2
            notes.append(f"| {ARMS[key]} | {title} | {median(m):.2f}× | {min(m):.{digits}f}–{max(m):.2f}× | "
                         f"{hits(m)} | {median(t):.2f}× | {hits(t)} |")
    return notes+[""]


def build(root,corrected_only=False,*,paired_only=False):
    arms={**ARMS,"turbo":"Turbo+" if paired_only or corrected_only else "Turbo"}
    details=["# 终验 · Titan 1 / Turbo+ 24 档 · 486 次交错请求" if paired_only else "# 原始测量索引 · Titan 1", "",
        "同一行内的两数为 p50 / p95。时间单位 ms，RSS 为进程峰值 MiB，温度为系统报告的电池读数。"
        "每组 n 写作冷进程数 + 热请求数。p95 为本批样本分位数，不宜外推长期尾延迟。若只有一次观测，两列为同一个值。",
        "", "‘加载’包含会话准备和共享权重；‘就绪’另含从 main 入口开始的准备。首档加载有重叠，不能直接相加。"
        "冷首包、冷末包从 main 开始；热首包、热末包从请求开始。RTF 分别用相应末包时间除以原音频时长。"
        "SNR 列为整条 / 最低分段。‘×’表示未过精度线，该版时间只用于诊断。", ""]
    report={}
    for group in (("paired",) if paired_only else GROUPS):
        if corrected_only and group=="long":
            continue
        folder=root/group
        records=json.loads((folder/"results.json").read_text(encoding="utf-8"))
        if paired_only:
            cases={"d32","d65","d128","d200","long","zf_001-d200","zf_001-long","zm_010-d200","zm_010-long"}
            if set(records)!=cases:
                raise ValueError("Incomplete three-arm comparison")
        if corrected_only and group=="readings":
            assert set(records)=={FIXED,LEAD,READ,STUDIO}
        table=["| 输入 | 版本 | n | 加载 | 就绪 | 首档加载 | 冷首包 | 冷末包 | 冷 RTF | RSS | °C |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        hot=["| 输入 | 版本 | 原音频 s | 热首包 | 热末包 | 热 RTF | NP7 同步 | SNR dB | 段数 |",
             "|---|---|---|---|---|---|---|---|---|"]
        report[group]={}
        for name,row in records.items():
            blocks={}
            if paired_only and set(row["summary"])!=set(ARMS):
                raise ValueError(f"Missing control for {name}")
            for arm,s in row["summary"].items():
                q=row["quality"][arm]
                blocks[arm]=verify(folder,name,arm,s,q)
                if paired_only and (len(blocks[arm])!=6 or any(len(b)!=3 for b in blocks[arm])):
                    raise ValueError(f"Expected six blocks of three requests: {name}/{arm}")
                tag=arms[arm]+("" if q["passes"] else " ×")
                prefix=f"| [{label(name)}]({group}/{name}-{arm}-0.log) | {tag} |"
                fields=" | ".join(both(s[k]) for k in ("session_ms","ready_ms","first_dla_ms","main_first_ms","main_last_ms"))
                lo,hi=s["temp_c"]
                table.append(f"{prefix} {s['cold_n']} + {s['hot_n']} | {fields} | {both(s['cold_rtf'],4)} | "
                             f"{s['peak_rss_kib']/1024:.1f} | {lo:.1f}–{hi:.1f} |")
                hot.append(f"{prefix} {q['audio_s']:.3f} | {both(s['first_ms'])} | {both(s['last_ms'])} | "
                           f"{both(s['rtf'],4)} | {both(s['npu_ms'])} | {q['snr_db']:.2f} / "
                           f"{minimum(q):.2f} | {len(q['parts'])} |")
            runs=sum(blocks["turbo"],[])
            summary={"requests":len(runs),"segments":len(runs[0]["parts"]),
                     "min_snr_db":minimum(row["quality"]["turbo"]),
                     "peak":row["quality"]["turbo"]["npu_peak"],
                     "archives":Counter(p["archive"] for p in runs[0]["parts"]),"pairs":{}}
            for key in blocks:
                if key=="turbo": continue
                per=[]
                for left,right in zip(blocks[key],blocks["turbo"],strict=True):
                    x,y=ratios(left),ratios(right)
                    per.append({k:x[k]/y[k] for k in x})
                summary["pairs"][key]={"valid":row["quality"][key]["passes"],
                    "block_speedup":per,"above_2x":{k:sum(t[k]>=2 for t in per) for k in per[0]}}
            report[group][name]=summary
        details+=["## "+group, "",f"[汇总及逐段误差]({group}/results.json) · [设备]({group}/device.log) · "
                  f"[逐次命令]({group}/commands.jsonl)。输入链接指向该版本的第一个进程。","",*table,"",*hot,""]
    index=details.index("## paired")
    details[index:index]=overview(root,report,arms["turbo"])
    details+=thermals(root,paced=paired_only)
    details+=["## 两倍目标的重复性","",
        "各进程先取其热请求中位数，再与同一交错轮的四档进程相除。表中为达 2× 的轮数 / 总轮数。"
        "与正文的整体 p50 比率口径不同，便于看出临界值波动。", "",
        "| 输入 | 加载 | 冷首包 | 热首包 | 热末包 |","|---|---:|---:|---:|---:|"]
    for name,item in report["paired"].items():
        record=item["pairs"]["base"]
        assert record["valid"]
        n=len(record["block_speedup"])
        details+=["| "+label(name)+" | "+" | ".join(f"{x}/{n}" for x in record["above_2x"].values())+" |"]
    dump(root/"audit.json",report)
    (root/"DATA.md").write_text("\n".join(details)+"\n",encoding="utf-8")
    print(sum(r["requests"] for g in report.values() for r in g.values()),arms["turbo"],"requests")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,nargs="?",default=HERE/"titan")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--corrected-only",action="store_true",help="Use the four corrected books, not the obsolete pronunciation")
    mode.add_argument("--paired-only",action="store_true",help="Audit the final 9 inputs × 3 arms × 6 blocks × 3 requests")
    a=p.parse_args()
    build(a.root,a.corrected_only,paired_only=a.paired_only)
