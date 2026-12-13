"""Titan batch admission: observe the device; never alter its thermal policy."""
from datetime import datetime,timezone
import json
import math
import re
import time


def parse(raw):
    total=re.search(r"Thermal Status:\s*(\d+)",raw)
    # Titan's cached values can remain unchanged for tens of minutes after
    # cooling. Do not mix those events with current HAL samples.
    _,sep,current=raw.partition("Current temperatures from HAL:")
    sensors={"CPU":[],"SKIN":[],"NPU":[],"SOC":[]}
    for line in current.partition("Current cooling devices")[0].splitlines():
        m=re.search(r"Temperature\{mValue=([^,]+),.*?mName=(CPU|SKIN|NPU|SOC),\s*mStatus=(\d+)",line)
        if m:
            value=float(m[1])
            if math.isfinite(value):
                sensors[m[2]].append((value,int(m[3])))
    if not total or not sep or not all(sensors.values()):
        raise RuntimeError("Expected live Titan HAL CPU, SKIN, NPU, SOC and service status; no job started")
    values={name.lower()+"_c":max(t for t,_ in items) for name,items in sensors.items()}
    return dict(**values,service=int(total[1]),status=max(s for group in sensors.values() for _,s in group))


def sample(device,stem,phase):
    row=parse(device.shell("dumpsys thermalservice")[0])
    with (device.out/"thermal.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                job=stem,phase=phase,**row))+"\n")
    return row


def ready(row,*,cooling=False):
    # Conservative lab thresholds for comparable timings on this board,
    # including hysteresis after a pause. Not hardware throttle settings.
    if row["service"]>=3 or (row["service"]==2 and row["status"]!=0):
        return False
    cooling=cooling or row["service"]==2
    return (row["status"]<2 and max(row[k] for k in ("cpu_c","npu_c","soc_c"))<(76 if cooling else 82)
            and row["skin_c"]<(42 if cooling else 44))


def admit(device,stem):
    row=sample(device,stem,"before")
    if ready(row):
        return
    print("Cooling before",stem,row,flush=True)
    while True:
        # On Titan, brief bursts cool faster than
        # sustained jobs. Keep full hysteresis even on the shorter recheck.
        if row["status"]>=3 or row["skin_c"]>=50 or row["service"]>=3:
            time.sleep(20)
        else:
            time.sleep(7 if row["status"]>=2 or row["skin_c"]>=45 else 4)
        row=sample(device,stem,"cooling")
        if ready(row,cooling=True):
            return
