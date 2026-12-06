"""Exercise identical bucket bytes on complete utterances with different durations."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
import bucket
from check_waveform import summarize

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"vocoder/bucket-fold"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case", default="hi", choices=["hi","fast","hello"])
    p.add_argument("--device",type=Path,help="actual NPU output; untrimmed NCT")
    p.add_argument("--without-masks",action="store_true",help="negative control: plain fixed graph with padded tensors")
    args=p.parse_args()
    if args.without_masks and args.device: p.error("negative control requires desktop TFLite")
    ddir=DIR/args.case;ddir.mkdir(exist_ok=True)
    phon,speed={"hi":("hˈaɪ.",1.),"fast":("hˈaɪ.",2.),"hello":("həlˈoʊ wˈɜɹld.",1.)}[args.case]
    meta=json.loads((DIR/"reference.json").read_text())
    model=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    bank=np.fromfile(ROOT/"models/kokoro-v1.0/voices/af_heart.bin",dtype="<f4").reshape(-1,1,256)
    vocab=json.loads((ROOT/"models/kokoro-v1.0/tokenizer.json").read_text())["model"]["vocab"]
    feed={"input_ids":np.array([[0,*[vocab[c] for c in phon],0]],np.int64),
          "speed":np.array([speed],np.float32),"style":bank[len(phon)]}
    vi={v.name:v for v in model.graph.value_info}
    names=meta["inputs"]+[meta["output"]]
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    tail=onnx.utils.Extractor(model).extract_model([names[-1]],["waveform"])
    for k in names: model.graph.output.append(vi[k])
    sess=ort.InferenceSession(model.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    a,s,style,gold,refwave=sess.run(names+["waveform"],feed)
    valid=s.shape[2];duration=a.shape[2]//2
    runtime=bucket.pack(a,s,style)
    for i,t in enumerate(runtime):
        t.astype("<f4").tofile(ddir/f"input{i}.f32")
    for k,v in feed.items(): np.save(ddir/k,v)
    gold.astype("<f4").tofile(ddir/"reference.f32")
    np.save(ddir/"waveform",refwave)
    if args.device:
        output=np.fromfile(args.device,dtype="<f4").reshape(meta["shape_out"])
        stage="device"
    else:
        candidate=DIR.parent/"fused-fold" if args.without_masks else DIR
        if args.without_masks: runtime=runtime[:3]
        lite=Interpreter(model_path=str(candidate/"late.tflite"),num_threads=4)
        lite.allocate_tensors()
        for t,v in zip(lite.get_input_details(),runtime,strict=True): lite.set_tensor(t["index"],v)
        lite.invoke();output=lite.get_tensor(lite.get_output_details()[0]["index"])
        stage="unmasked" if args.without_masks else "lite"
    out=output[:,:,:valid].copy()
    t=ort.InferenceSession(tail.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    wave=t.run(None,{names[-1]:out})[0]
    report={"phonemes":phon,"speed":speed,"duration":duration,"valid_t":valid,
            "input_shapes":[list(x.shape) for x in [a,s,style]],"shape_out":list(gold.shape),
            "wave_samples":refwave.size,"subgraph":summarize(out,gold),"waveform":summarize(wave,refwave)}
    (ddir/(stage+"_quality.json")).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(report)
    if not args.without_masks: assert report["waveform"]["relative_l2"]<0.04 and wave.shape==refwave.shape

if __name__=="__main__": main()
