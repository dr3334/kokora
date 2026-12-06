"""Inspect propagation along the *same* named boundaries in paired TFLite graphs."""
from mixed import *
from ai_edge_litert.interpreter import Interpreter
from evaluate import quality,SHAPES
# Outputs named by the fixed exporter; include matched paths across the first 2
# AdaIN statistics and both residual stages. Names/indexes saved for inspection.
indices=[12,254,255,257,267,270,274,275,329,331,661,715,810,1399,1492,1837,2079]
def values(filename,case):
    m=read(HERE/filename);g=m.subgraphs[0]
    if filename=="reciprocal.tflite":names=[g.tensors[g.operators[k].outputs[0]].name for k in indices]
    else:names=[n.encode() for n in json.loads((HERE/"probe_names.json").read_text())]
    nt={v.name:i for i,v in enumerate(g.tensors)}
    g.outputs=[nt[n] for n in names]
    if filename=="reciprocal.tflite":(HERE/"probe_names.json").write_text(json.dumps([n.decode() for n in names],indent=2))
    b=flatbuffers.Builder(1024);b.Finish(m.Pack(b),file_identifier=b"TFL3")
    lite=Interpreter(model_content=bytes(b.Output()),num_threads=4);lite.allocate_tensors()
    for i,d in enumerate(lite.get_input_details()):
        v=np.fromfile(HERE/"corpus"/case/f"in{i}.f32","<f4").reshape(SHAPES[i])
        if d["dtype"]==np.int8:
            sc,z=d["quantization"];v=np.rint(v/sc+z).clip(-128,127).astype("i1")
        lite.set_tensor(d["index"],v)
    lite.invoke();out={}
    for d in lite.get_output_details():
        x=lite.get_tensor(d["index"])
        if x.dtype==np.int8:
            sc,z=d["quantization"];x=(x.astype(np.float32)-z)*sc
        out[d["name"]]=x
    return out
f=values("reciprocal.tflite","dev0");q=values("reciprocal-strict.tflite","dev0")
tab={k:quality(q[k],v) for k,v in f.items()}
(HERE/"propagation.json").write_text(json.dumps(tab,indent=2))
print({k:round(v["snr_db"],1) for k,v in tab.items()})
