"""Validate transport/segmentation; summarize measured stages and write WAV artifacts."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import wave
import numpy as np

def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("{")]

def pcm(y):
    if not np.isfinite(y).all(): raise ValueError("Non-finite model waveform")
    return np.rint(np.clip(y,-1,1)*32767).astype("<i2").tobytes()

def percentiles(x):
    p50,p95=np.percentile(x,[50,95])
    return {"p50":float(p50),"p95":float(p95)}

def peaks(y,parts):
    seams=[]
    cut=0
    for left in parts[:-1]:
        cut+=600*left["frames"]
        a=y[max(0,cut-240):cut].astype(np.float64)
        b=y[cut:cut+240].astype(np.float64)
        seams.append({"input_end":left["end"],"sample":cut,"abs_step":float(abs(float(y[cut])-y[cut-1])),
                      "rms_10ms_before":float(np.sqrt(np.mean(a*a))),
                      "rms_10ms_after":float(np.sqrt(np.mean(b*b)))})
    return {"finite":bool(np.isfinite(y).all()),"abs_peak":float(np.max(np.abs(y))),
            "samples_abs_gt1":int(np.sum(np.abs(y)>1)),"seams":seams}

def wave_out(path,buf):
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,24000,0,"NONE","not compressed"))
        f.writeframes(buf)

def deadline_headroom(row):
    """Ideal playback (not AudioTrack) starts exactly at the first complete sample."""
    played_ms=0
    lead=[]
    for j,part in enumerate(row["parts"]):
        if j:
            lead.append(row["first_pcm16_read_ms"]+played_ms-part["sent_ms"])
        played_ms+=25*part["frames"]
    return min(lead) if lead else None

def temp(path):
    r=re.search(r"temperature:\s*(\d+)",path.read_text(encoding="utf-8"))
    if not r: raise ValueError(f"Missing battery temperature: {path}")
    return int(r[1])/10

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    dest=a.dest
    src=(dest/"p0-reference.f32").read_bytes()
    base=[row for row in read_log(dest/"p0-reference.jsonl") if "segments" in row][-1]
    fixtures=json.loads((dest/"fixture.json").read_text(encoding="utf-8"))
    ids=np.fromfile(dest/"fixture/input_ids.bin","<i8")
    ybase=np.frombuffer(src,"<f4")
    results={}
    for mode in ("batch","stream","short"):
        logs=sorted(dest.glob(f"[0-9]-{mode}.jsonl"))
        if not logs: raise ValueError(f"No results for {mode}")
        rows=[]
        repr_audio=None
        temps=[]
        for log in logs:
            rows.extend(r for r in read_log(log) if r.get("iteration",-1)>=0)
            stem=log.stem
            raw=(dest/f"{stem}.f32").read_bytes()
            y=np.frombuffer(raw,"<f4")
            data=(dest/f"{stem}.pcm16").read_bytes()
            if data!=pcm(y): raise ValueError(f"Transport data differed from float conversion: {mode}")
            if mode!="short" and raw!=src: raise ValueError(f"{mode} not bit equal to P0 output")
            if repr_audio is not None and data!=repr_audio: raise ValueError(f"Repeated block PCM mismatch: {mode}")
            repr_audio=data
            temps.append([temp(dest/f"{stem}.temp-before.txt"),temp(dest/f"{stem}.temp-after.txt")])
        if not a.smoke and len(rows)<30: raise ValueError(f"Too few runs: {mode}")
        parts=[{k:v for k,v in part.items() if k not in ("ready_ms","sent_ms")} for part in rows[0]["parts"]]
        for row in rows:
            if row["peak_rss_kb"]<=0 or row["pss_kb"]<=0: raise ValueError("Missing process memory")
            ready=row["first_model_segment_ms"]
            first=row["first_pcm16_read_ms"]
            end=row["last_pcm16_read_ms"]
            if not 0<ready<=first<=end or row["samples"]!=len(y):
                raise ValueError(f"Broken timing/shape: {mode} {row}")
            if mode=="batch" and first<row["producer_render_done_ms"]:
                raise ValueError("Batched PCM arrived before synthesis completed")
            if [{k:v for k,v in part.items() if k not in ("ready_ms","sent_ms")} for part in row["parts"]]!=parts:
                raise ValueError("Shape/route changed across repetitions")
        if parts[0]["begin"]!=0 or parts[-1]["end"]!=len(ids) or any(
            left["end"]!=right["begin"] for left,right in zip(parts,parts[1:])):
            raise ValueError(f"Phonemes missing/reordered: {mode}")
        if mode!="short" and [(p["begin"],p["end"],p["frames"]) for p in parts]!=[
            (p["begin"],p["end"],p["frames"]) for p in base["segments"]]:
            raise ValueError(f"{mode} did not preserve P0 segmentation")
        for part in parts:
            d=part["frames"]
            D=int(re.search(r"_(\d+).dla$",part["archive"])[1])
            if D!=next(c for c in (32,65,128,200) if d<=c): raise ValueError("Route mismatch")
            a0,a1=part["begin"],part["end"]
            seg=ids[a0:a1]
            lead=(a0>0)
            trail=(a1<len(ids))
            while lead and len(seg) and seg[0]==16: seg=seg[1:]
            while trail and len(seg) and seg[-1]==16: seg=seg[:-1]
            L=(len(seg) or a1-a0)+2
            part.update({"phonemes":fixtures["phonemes"][a0:a1],"tokens_shape":[1,L],
                        "frame_count":d,"capacity":D,"valid_stft_shape":[1,22,120*d+1],
                        "valid_waveform_shape":[1,600*d],
                        "archive_input_shapes":[[1,512,2*D],[1,22,120*D+1],[1,128],[1,140*D+3]],
                        "archive_output_shape":[1,1,7800,5] if D==65 else [1,22,120*D+1],
                        "archive_dtype":"FP16" if D==200 else "FP32"})
        wave_out(dest/f"{mode}.wav",repr_audio)
        leads=[value for row in rows if (value:=deadline_headroom(row)) is not None]
        abi_size=lambda part:2 if part["archive_dtype"]=="FP16" else 4
        abi_in=sum(abi_size(part)*sum(int(np.prod(shape)) for shape in part["archive_input_shapes"]) for part in parts)
        abi_out=sum(abi_size(part)*int(np.prod(part["archive_output_shape"])) for part in parts)
        if any((abi_in,abi_out)!=(row["input_bytes"],row["output_bytes"]) for row in rows):
            raise ValueError("Reported archive byte counts do not match the compiled ABI")
        results[mode]={
            "n":len(rows),"parts":parts,"samples":len(y),"audio_s":len(y)/24000.0,
            "battery_C_before_after_per_block":temps,"max_process_hwm_kib":max(r["peak_rss_kb"] for r in rows),
            "max_post_request_pss_kib":max(r["pss_kb"] for r in rows),
            "ms":{key:percentiles([row[key] for row in rows]) for key in (
                "first_model_segment_ms","first_pcm16_read_ms","producer_render_done_ms","last_pcm16_read_ms",
                "encode_ms","pipe_write_ms","npu_ms")},
            "sample_RTF":percentiles([r["last_pcm16_read_ms"]/(1000*len(y)/24000.0) for r in rows]),
            "first_delivery_after_first_segment_ms":percentiles([
                r["first_pcm16_read_ms"]-r["first_model_segment_ms"] for r in rows]),
            "npu_runs":rows[0]["npu_runs"],"duration_only_runs":rows[0]["duration_only_runs"],
            "interface_bytes_in":rows[0]["input_bytes"],"interface_bytes_out":rows[0]["output_bytes"],
            "bitwise_f32_vs_p0":raw==src,"bitwise_pcm16_vs_p0":repr_audio==pcm(ybase),
            "quality":peaks(y,parts),
            "first_pcm_before_render_finished":sum(r["first_pcm16_read_ms"]<r["producer_render_done_ms"] for r in rows),
            "ideal_playback_min_full_segment_headroom_ms":min(leads) if leads else None
        }
    if results["short"]["parts"][0]["frames"]>=results["batch"]["parts"][0]["frames"]:
        raise ValueError("No shorter first segment on this fixture")
    (dest/"summary.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:{"n":v["n"],"first":v["ms"]["first_pcm16_read_ms"],
                       "complete":v["ms"]["last_pcm16_read_ms"]} for k,v in results.items()},indent=2))

if __name__=="__main__":
    main()
