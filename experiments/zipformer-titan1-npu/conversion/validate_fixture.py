"""Score the fixed model on the 32 real-WAV feature/cache blocks produced by cache/capture.py."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx, onnxruntime as ort
from onnx import helper, TensorProto
from ai_edge_litert.interpreter import Interpreter

ROOT=Path(__file__).resolve().parent
FIXTURE=ROOT.parent/'cache'/'encoder-fp32.npz'

def validate(candidate):
    spec=json.loads((candidate/'partition.json').read_text())
    names=list(spec['inputs'])
    outputs=list(spec['outputs'])
    rt=Interpreter(model_path=str(candidate/(spec['archive'][:-4]+'.tflite')),num_threads=1)
    rt.allocate_tensors()
    m=onnx.load(ROOT/'static.onnx')
    graph_inputs={x.name for x in m.graph.input}
    extra=[n for n in names if n not in graph_inputs]
    # Only the FP32 length-counter bridge values need recomputing per block; ONNX
    # Runtime prunes the unused encoder through graph extraction.
    static_defs={v.name:v for v in m.graph.input}
    defs={v.name:v for v in m.graph.initializer}
    producers={o:n for n in m.graph.node for o in n.output}
    need=set()
    def expand(v):
        if v in need:return
        need.add(v)
        if v in producers:
            for i in producers[v].input:
                if i:expand(i)
    for o in extra:expand(o)
    body=[n for n in m.graph.node if any(o in need for o in n.output)]
    inputs=[i for i in static_defs if i in need]
    assert all(i.startswith('cached_len_') for i in inputs)
    bridge=helper.make_model(helper.make_graph(body,'length_cpu',[static_defs[v] for v in inputs],
        [helper.make_tensor_value_info(o,TensorProto.FLOAT,spec['inputs'][o][1]) for o in extra],
        initializer=[defs[v] for v in defs if v in need]),opset_imports=list(m.opset_import),ir_version=m.ir_version)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    cpu=ort.InferenceSession(bridge.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    fixture=np.load(FIXTURE,allow_pickle=False)
    # Decompress each npz member once.
    cases={v:fixture[v] for v in fixture.files}
    def call(public, lengths):
        slots=dict(public)
        slots.update(zip(extra,cpu.run(None,lengths)))
        for n,d in zip(names,rt.get_input_details()):
            rt.set_tensor(d['index'],slots[n].astype(d['dtype'],copy=False))
        rt.invoke()
        return {n:rt.get_tensor(d['index']).astype(np.float32,copy=False) for n,d in zip(outputs,rt.get_output_details())}

    def mse_rels(candidate,ref):
        if not np.isfinite(candidate).all(): raise ValueError('LiteRT tensor contains NaN/Inf')
        delta=candidate-ref
        return dict(max_abs=float(np.max(np.abs(delta))),
                    relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(ref),1e-9)))

    rows=[]
    chunks=len(cases['in__x']); recurrent={}
    for i in range(chunks):
        public={v:cases['in__'+v][i] for v in names if v in graph_inputs}
        lengths={v:cases['in__'+v][i] for v in inputs}
        single=call(public,lengths)
        continuous=call(public|recurrent,lengths)
        recurrent={v.removeprefix('new_'):x for v,x in continuous.items() if v.startswith('new_cached_')}
        check={kind:{v:mse_rels(x,cases['out__'+v][i]) for v,x in values.items()}
                    for kind,values in [('independent',single),('recurrent',continuous)]}
        rows.append(check)
    test0=call({v:cases['in__'+v][0] for v in names if v in graph_inputs},
               {v:cases['in__'+v][0] for v in inputs})
    assert all(test0[v].shape==cases['out__'+v][0].shape for v in outputs)
    summary={}
    for kind in ['independent','recurrent']:
        for suffix,pick in (('encoder_out',lambda v:v=='encoder_out'),('all_float_ports',lambda v:True)):
            values=[entry for row in rows for v,entry in row[kind].items() if pick(v)]
            summary[f'{kind}_{suffix}']={key:max(x[key] for x in values) for key in ('max_abs','relative_l2')}
    payload={'input':'../cache/encoder-fp32.npz','chunks':chunks,'summary':summary,'rows':rows}
    (candidate/'real-fixture-litert.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(candidate.name,json.dumps(summary))
    # Host translation check only. Physical MDLA FP16 compute and ASR quality
    # have independent verification on the connected Android device.
    limit=0.02 if spec['physical_dtype']=='float16' else 0.0001
    assert summary['recurrent_all_float_ports']['relative_l2'] < limit, summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name',nargs='+');a=ap.parse_args()
    for n in a.name:validate(ROOT/n)
