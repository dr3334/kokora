from pathlib import Path
import json
import onnx
import numpy as np
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=ROOT/'models/zipformer-small-bilingual-zh-en-2023-02-16'
FIXTURE=ROOT/'experiments/zipformer-titan1-npu/cache/encoder-fp32.npz'
OUT=HERE/'build'

def main():
    OUT.mkdir(exist_ok=True)
    ports={}
    cpp=['// Generated from the pinned local Zipformer ONNX.','struct Port { const char* name; std::vector<int> dims; bool integer; };']
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    for part in ('encoder','decoder','joiner'):
        p=SOURCE/(part+'-epoch-99-avg-1.onnx')
        m=onnx.load(p); mrun=ort.InferenceSession(str(p),opts,providers=['CPUExecutionProvider'])
        md={x.key:x.value for x in m.metadata_props}
        if part=='encoder':assert md['T']=='39' and md['decode_chunk_len']=='32'
        if part=='decoder':assert md['context_size']=='2' and md['vocab_size']=='6254'
        def port(p):
            return {'name':p.name,'shape':[i if isinstance(i,int) else 1 for i in p.shape],
                    'type':'int32' if p.type=='tensor(int64)' else 'float32'}
        ins=[port(x) for x in mrun.get_inputs()]
        if part=='encoder':
            with np.load(FIXTURE,allow_pickle=False) as f:
                vals=[f['out__'+v.name][0] for v in mrun.get_outputs()]
        else:
            args={v['name']:np.zeros(v['shape'],dtype=np.int64 if v['type']=='int32' else np.float32) for v in ins}
            vals=mrun.run(None,args)
        outs=[{'name':v.name,'type':'int32' if a.dtype==np.int64 else 'float32',
               'shape':list(a.shape)} for v,a in zip(mrun.get_outputs(),vals)]
        ports[part]={'input':ins,'output':outs,'source_metadata':md}
        for side,ps in [('input',ins),('output',outs)]:
            cpp.append(f'const std::vector<Port> {part}_{side}{{')
            for r in ps:
                dims=','.join(str(i) for i in r['shape'])
                cpp.append(f'    {{ "{r["name"]}", {{ {dims} }}, {str(r["type"]=="int32").lower()} }},')
            cpp.append('};')
    (OUT/'ports.json').write_text(json.dumps(ports,indent=2)+'\n')
    (OUT/'ports.hpp').write_text('\n'.join(cpp)+'\n')
if __name__=='__main__':main()
