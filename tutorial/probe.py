"""Read device properties, the compiler plan and the measured route as separate evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

def plan(raw):
    # Output redirected by wsl.exe can start with a UTF-16 warning, followed by UTF-8.
    s = raw.decode("utf-8",errors="replace")
    targets = sorted(set(re.findall(r"\bTarget:\s*([A-Z][A-Z0-9_]+)",s)))
    _,sep,rest = s.partition("TargetExecutionOrder:")
    order = re.findall(r"(?m)^[\s├└─│]*([A-Z][A-Z0-9]*_\d+_\d+)\s*$",rest)
    if not sep or not targets or not order:
        raise ValueError("Missing Target or TargetExecutionOrder. Supply a completed --show-exec-plan log.")
    return {"compiler_targets":targets, "plan_entries":dict(Counter(order))}

def probe(shell):
    result = {}
    for key in ("ro.product.model","ro.soc.model","ro.hardware","ro.board.platform","ro.product.cpu.abi"):
        result[key] = shell("getprop "+key) or None
    for unit in ("mdla","mvpu"):
        result[unit+"_driver"] = shell(f"readlink /sys/devices/platform/{unit}/driver") or None
    for lib in ("libneuron_runtime.7.so","libmvpu_runtime.so"):
        result[lib] = shell(f"test -r /vendor/lib64/{lib} && echo readable") or None
    return result

def hardware(serial):
    adb = ["adb", "-s", serial] if serial else ["adb"]
    subprocess.run([*adb,"get-state"],check=True,stdout=subprocess.PIPE)
    def shell(cmd):
        r = subprocess.run([*adb,"shell",cmd],capture_output=True,encoding="utf-8")
        if r.returncode and not r.stderr.strip().startswith(("readlink:", "test:")) and r.stderr.strip():
            raise RuntimeError(r.stderr.strip())
        return r.stdout.strip() if not r.returncode else None
    return probe(shell)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial")
    p.add_argument("--offline",action="store_true",help="Read log files only; do not contact adb")
    p.add_argument("--plan",type=Path)
    p.add_argument("--report",type=Path,help="verified.json from turbo.ps1")
    a=p.parse_args()
    result={}
    if not a.offline:
        result["device"]=hardware(a.serial)
    if a.plan:
        result["compiler"]=plan(a.plan.read_bytes())
    if a.report:
        entries=json.loads(a.report.read_text(encoding="utf-8"))
        result["observed"]={k:dict(parts=[(part["frames"],part["archive"],part["run_ms"])
                                          for part in v["requests"][-1]["parts"]],
                                    snr_db=v["quality"]["snr_db"],passed=v["quality"]["passes"])
                            for k,v in entries.items()}
    if not result:
        p.error("Supply --plan or --report with --offline")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
