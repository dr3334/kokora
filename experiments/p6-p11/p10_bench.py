"""Cold ORT format / weight loading tests plus local IPC from the same device."""
import json
import re
import shlex

from lab import HERE, DEP, GRAPH, adb, device, parse, timing, finish, quality, dump, sha, profile, suite
from profile_summary import summarize


def export(lab):
    command=lab.command("d65","format-export.f32",timing_on=True,
                        env=dict(KLAB_ORT_EXPORT="1",KOKORA_EXPORT_ORT="./smart-lab.ort"))
    command=[v for v in command if not str(v).startswith("KOKORA_USE_ORT=")]
    rc=lab.run("format-export",command,expect=False,timeout=120)
    if rc.returncode:
        return dict(returncode=rc.returncode,error=rc.stderr.strip(),format="not exported")
    path=lab.pull("smart-lab.ort")
    with path.open("rb") as f: identifier=f.read(8)[4:8].decode("ascii",errors="replace")
    return dict(returncode=0,format="ORT",flatbuffer_identifier=identifier,size=path.stat().st_size,sha256=sha(path))


def cold(lab,case,graph_configs):
    vals={k:[] for k in graph_configs}; rss={k:[] for k in vals}; temps={k:[] for k in vals}
    waves={}; walls={k:[] for k in vals}
    for batch in range(6):
        for label in (list(vals) if batch%2==0 else list(vals)[::-1]):
            graph,env=graph_configs[label]
            tag=f"{case}-{label}-cold"
            command=lab.command(case,tag+".f32",timing_on=True,env=env,graph=graph)
            loop=f"set -e; for i in 1 2 3 4 5; do {shlex.join(command)}; done"
            p=lab.run(tag+f"-{batch}",f"( {loop} )",expect=False,timeout=100)
            if p.returncode: raise RuntimeError(p.stdout+p.stderr)
            _,init,it,mem,temp=parse(p)
            if len(it)!=5 or len(init)!=5 or len(mem)!=5: raise ValueError(tag)
            vals[label].extend([{**x,**y} for x,y in zip(it,init)])
            rss[label].extend(mem)
            walls[label].extend(1000*float(x) for x in re.findall(r"Real time \(s\):\s*([\d.]+)",p.stderr+p.stdout))
            temps[label].append(temp)
            print(case,label,batch,round(timing([x["init_ms"] for x in init])["p50"],1),temp,flush=True)
    for label in vals: waves[label]=lab.pull(f"{case}-{label}-cold.f32")
    ref=waves["onnx"]
    results={label:dict(finish(rows,rss[label],temps[label]),audio=quality(waves[label],ref),
                        graph=graph_configs[label][0],options=graph_configs[label][1],
                        process_wall_ms=timing(walls[label]))
             for label,rows in vals.items()}
    dump(lab.out/f"{case}-cold-summary.json",results)
    return results


def run(lab):
    format_info=export(lab)
    dump(lab.out/"format.json",format_info)
    cfgs={"onnx":(GRAPH,{})}
    if format_info["returncode"]==0:
        probes={
            "ort_path":("smart-lab.ort",{}),
            "ort_mmap":("smart-lab.ort",dict(KLAB_MMAP_ORT="1")),
            "ort_no_prepack":("smart-lab.ort",dict(KLAB_MMAP_ORT="1",KLAB_NO_PREPACK="1"))
        }
        trace,baseline,_=profile(lab,"d65","probe-onnx")
        references={"d65":baseline}
        format_info["onnx_session_spans_us"]=summarize(json.loads(trace.read_text()))["session_spans_us"]
        for k,(g,c) in probes.items():
            try:
                trace,wav,_=profile(lab,"d65","probe-"+k,c,graph=g)
            except RuntimeError as e:
                format_info[k]={"status":"failed","reason":str(e)}
                continue
            q=quality(wav,baseline)
            format_info[k]={"status":"compatible" if q["exact"] else "not bit exact","audio":q,
                            "session_spans_us":summarize(json.loads(trace.read_text()))["session_spans_us"]}
            if q["exact"]:
                # The four production archive ABIs must all still dispatch.
                for name in ("d26", "d65", "d92", "d146", "boundaries/smart-edge201"):
                    suffix=name.rsplit('/',1)[-1]
                    if name not in references:
                        tag=f"onnx-{suffix}-ref"
                        lab.run(tag,lab.command(name,tag+".f32"))
                        references[name]=lab.pull(tag+".f32")
                    tag=f"{k}-{suffix}-alt"
                    measured=lab.run(tag,lab.command(name,tag+".f32",env=c,graph=g))
                    _,_,trials,_,_=parse(measured)
                    alt=lab.pull(tag+".f32")
                    audio=quality(alt,references[name])
                    audio["npu_runs"]=trials[0]["npu_runs"]
                    audio["segments"]=trials[0]["segments"]
                    format_info[k].setdefault("routes",{})[name]=audio
                if all(v["exact"] for v in format_info[k]["routes"].values()): cfgs[k]=(g,c)
                else: format_info[k]["status"]="failed bit-exact route gate"
        dump(lab.out/"format.json",format_info)
    result=cold(lab,"d26",cfgs)
    selected=[k for k in result if k!="onnx" and result[k]["audio"]["exact"]]
    choice=min(selected,key=lambda k:result[k]["main_to_pcm_ms"]["p50"]) if selected else None
    choose={"onnx":cfgs["onnx"]}
    if choice: choose[choice]=cfgs[choice]
    cold(lab,"d65",choose)
    if choice:
        selected_cfgs={k:dict(graph=v[0],env=v[1]) for k,v in choose.items()}
        dump(lab.out/"d65-hot-format.json",suite(lab,"d65",selected_cfgs))
    probe=HERE/"build/ipc_probe"
    if probe.is_file():
        adb("push","-q",probe,f"{lab.remote}/ipc_probe")
        device(f"chmod 700 {lab.remote}/ipc_probe")
        for case in ("d26","d65"):
            ipc_cmd=lab.command(case,f"{case}-ipc.f32",30,2,timing_on=True)
            offset=ipc_cmd.index("./lab")
            ipc_cmd[offset:]=["./ipc_probe","./lab",f"{DEP}/{case}",f"{case}-ipc.f32","30","2","4","local-pipe"]
            p=lab.run(case+"-ipc",ipc_cmd)
            rows,_,it,mem,temp=parse(p)
            hwm=next(r["child_hwm_kib"] for r in rows if "child_hwm_kib" in r)
            if len(it)!=30 or any(r["ipc_pcm_bytes"]!=r["samples"]*4 for r in it):
                raise ValueError("IPC reply did not include full PCM")
            waveform=lab.pull(case+"-ipc.f32")
            dump(lab.out/(case+"-ipc-summary.json"),dict(finish(it,mem,temp),child_peak_rss_kib=hwm,
                 audio=quality(waveform,lab.out/(case+"-onnx-cold.f32"))))
