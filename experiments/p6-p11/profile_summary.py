"""Attribute host work using ORT node spans inside one model_run, never parent If/Executor."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

def union_us(spans):
    total=0; end=None
    for a,b in sorted(spans):
        if end is None or a>end:
            total+=b-a
            end=b
        elif b>end:
            total+=b-end
            end=b
    return total

def phase(name,op):
    if op=="ParallelStft20": return "cpu_stft"
    if "kokora_bucket_" in name:
        if op=="Cast" and ("/result" in name or "/sliced" in name): return "output_conversion"
        if op in ("Pad","Cast","Concat") and "/sliced" not in name: return "input_bucket_or_masks"
        return "bucket_dispatch_crop"
    if "/encoder/bert" in name: return "plbert"
    if "/encoder/text_encoder" in name: return "text_encoder"
    if "/encoder/predictor" in name or "/encoder/shared" in name: return "duration_prosody"
    if re.search(r"/encoder/(F0|N[._/])",name): return "f0_noise"
    if "/encoder/" in name: return "encoder_other_alignment"
    if "/decoder/decoder/decode" in name: return "acoustic_decoder"
    if "/generator/istft" in name: return "cpu_istft"
    if "/decoder/" in name: return "excitation_decoder_other"
    return "other_or_fused"

def summarize(e, run_index=-1):
    run=[x for x in e if x.get("name")=="model_run"][run_index]
    start=run["ts"]; stop=start+run["dur"]
    nodes=[]
    seen=set()
    for x in e:
        if x.get("cat")!="Node" or not start<=x.get("ts",-1)<stop or not x["name"].endswith("_kernel_time"):
            continue
        op=x.get("args",{}).get("op_name","")
        if op in ("If","Loop","Scan"): continue
        identity=(x.get("pid"),x.get("tid"),x["name"],x["ts"],x["dur"])
        if identity in seen: continue
        seen.add(identity)
        nodes.append((x,op))
    calls=[(x,op) for x,op in nodes if op.startswith("NeuronRun")]
    cpu=[(x,op) for x,op in nodes if not op.startswith("NeuronRun")]
    nd=Counter(); modules=Counter(); kinds=Counter(); extras=[]
    for x,op in cpu:
        name=x["name"].removesuffix("_kernel_time")
        nd[(name,op)]+=x["dur"]
        group=phase(name,op)
        if group in ("output_conversion","input_bucket_or_masks"):
            extras.append(dict(group=group,name=name,op=op,us=x["dur"]))
        modules[group]+=x["dur"]
        kinds[op]+=x["dur"]
    return dict(model_run_us=run["dur"],cpu_node_work_us=sum(nd.values()),
        cpu_node_wall_union_us=union_us((x["ts"],x["ts"]+x["dur"]) for x,_ in cpu),
        neuron_count=len(calls),
        neuron_spans=[dict(us=x["dur"],name=x["name"],op=op,args=x.get("args",{})) for x,op in calls],
        cpu_top20=[dict(name=name,op=op,us=us) for (name,op),us in nd.most_common(20)],
        cpu_op_type_top20=dict(kinds.most_common(20)),
        boundary_node_spans=extras,modules_work_us=dict(modules.most_common()),
        session_spans_us={x["name"]:x["dur"] for x in e if x.get("name","").startswith("model_loading_") or x.get("name")=="session_initialization"})

def main():
    out=Path(sys.argv[1])
    result={}
    for p in sorted(out.glob("*-probe.json"))+sorted(out.glob("*-reference.json"))+sorted(out.glob("*-async.json")):
        result[p.stem]=summarize(json.loads(p.read_text()))
        for line in p.with_suffix(".log").read_text().splitlines():
            if line.startswith("{"):
                rec=json.loads(line)
                if rec.get("iteration")==0:
                    assert rec["npu_runs"]==result[p.stem]["neuron_count"], p
                    result[p.stem]["cli"]=rec
    assert result
    (out/"profiles-summary.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
