"""Gate the complete acoustic tail on actual, per-token Kokoro durations."""
from pathlib import Path
import onnx
from onnx import helper as h, TensorProto as T
DUR="/encoder/Gather_output_0"

def duration_gate(model,duration=DUR):
    g=model.graph
    if [i.name for i in g.output]!=["waveform"]:raise ValueError("Expected original waveform interface")
    need={duration}; before=[]
    for n in reversed(g.node):
        if need.intersection(n.output):
            need.update(n.input);before.append(n)
    keep=set(id(n) for n in before)
    tail=[n for n in g.node if id(n) not in keep]
    rendered='smart/rendered'
    for n in tail:
        for i,s in enumerate(n.output):
            if s=="waveform":n.output[i]=rendered
    # Only the duration path stays eager; STFT, decoding and the DLA are in the true branch.
    vals={s for n in tail for s in n.output}
    tailinfo=[v for v in g.value_info if v.name in vals]
    keptinfo=[v for v in g.value_info if v.name not in vals]
    shape=[1,None]
    yes=h.make_graph(tail,"render_in_budget",[],[h.make_tensor_value_info(rendered,T.FLOAT,shape)],value_info=tailinfo)
    empty=h.make_node("Constant",[],["smart/no_audio"],value=h.make_tensor("empty",T.FLOAT,[1,0],[]))
    no=h.make_graph([empty],"durations_only",[],[h.make_tensor_value_info("smart/no_audio",T.FLOAT,[1,0])])
    g.initializer.append(h.make_tensor("smart/max_d",T.INT64,[],[200]))
    g.initializer.append(h.make_tensor("smart/zero",T.INT64,[],[0]))
    guard=[h.make_node("ReduceSum",[duration],["smart/sum"],keepdims=0),
           h.make_node("LessOrEqual",["smart/sum","smart/max_d"],["smart/sum_ok"]),
           h.make_node("ReduceMin",[duration],["smart/min"],keepdims=0),
           h.make_node("Greater",["smart/min","smart/zero"],["smart/positive"]),
           h.make_node("ReduceMax",[duration],["smart/max"],keepdims=0),
           h.make_node("LessOrEqual",["smart/max","smart/max_d"],["smart/token_ok"]),
           h.make_node("And",["smart/positive","smart/token_ok"],["smart/valid"]),
           h.make_node("And",["smart/valid","smart/sum_ok"],["smart/fits"]),
           h.make_node("If",["smart/fits"],["waveform"],name="render_or_split",then_branch=yes,else_branch=no),
           h.make_node("Identity",[duration],["token_durations"])]
    ordered=before[::-1]+guard
    del g.node[:];g.node.extend(ordered)
    del g.value_info[:];g.value_info.extend(keptinfo)
    g.output.append(h.make_tensor_value_info("token_durations",T.INT64,[None]))
    onnx.checker.check_model(model)
    return model

if __name__=="__main__":
    import argparse
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=root/"hybrid/build/bucket.onnx")
    ap.add_argument("--dest",type=Path,default=root/"hybrid/build/smart.onnx")
    args=ap.parse_args();onnx.save(duration_gate(onnx.load(args.source)),args.dest)
