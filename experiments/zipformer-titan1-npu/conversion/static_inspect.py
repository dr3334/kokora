import collections,json,tempfile
from pathlib import Path
import numpy as np,onnx,onnxruntime as ort
from onnx import helper,numpy_helper
from build_stem import MODEL
HERE=Path(__file__).resolve().parent
DTYPES={'tensor(float)':np.float32,'tensor(int64)':np.int64}
def specialize(path):
  m=onnx.load(MODEL)
  for inp in m.graph.input:
    for v in inp.type.tensor_type.shape.dim:
      if v.dim_param=='N': v.dim_value=1
  # Preserve exporter symbolic shapes. In output dimensions, names for generated
  # length axes are not the same dynamic batch symbol.
  opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
  opt.optimized_model_filepath=str(path)
  opt.log_severity_level=3
  ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
  return onnx.load(path)

def shapes_and_dtypes(path, model):
  with tempfile.TemporaryDirectory() as td:
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.enable_profiling=True;opt.profile_file_prefix=str(Path(td)/'case');opt.log_severity_level=3
    sess=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
    dtypes={np.dtype(v):k for k,v in DTYPES.items()}
    feeds={v.name:np.zeros(v.shape,dtype=DTYPES[v.type]) for v in sess.get_inputs()}
    vals=sess.run(None,feeds)
    profile=Path(sess.end_profiling())
    raw=json.loads(profile.read_text())
  initializers={v.name:numpy_helper.to_array(v) for v in model.graph.initializer}
  dtypes={np.dtype('float32'):'float',np.dtype('int64'):'int64',np.dtype('int32'):'int32',np.dtype('bool'):'bool'}
  shapes={k:(dtypes.get(v.dtype,str(v.dtype)),list(v.shape)) for k,v in (initializers|feeds).items()}
  names={n.name:n for n in model.graph.node}
  for e in raw:
    if e.get('cat')!='Node':continue
    key=e['name'].removesuffix('_kernel_time')
    n=names[key]
    for name, detail in zip(n.output,e['args']['output_type_shape']):
      if detail:shapes[name]=next(iter(detail.items()))
  return initializers,shapes

def main():
  p=HERE/'static.onnx'; m=specialize(p); w, s=shapes_and_dtypes(p,m)
  rows = {}
  for n in m.graph.node:
    attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
    rows.setdefault(n.op_type,[]).append((n,attrs))
  for op,ns in sorted(rows.items()):
    ct=collections.Counter((tuple(s.get(i)[0] if i in s else i for i in n.input),tuple(s.get(o)[0] if o in s else o for o in n.output)) for n,a in ns)
    print(op,len(ns),ct.most_common(5))
    for n,a in ns[:3]:
      print(' ',n.name,n.domain,[(i,s.get(i),w[i].tolist() if i in w and w[i].size<8 else None) for i in n.input],[(i,s.get(i)) for i in n.output],a)
  target={n.name:{'op':n.op_type,'inputs':{i:s.get(i) for i in n.input},'outputs':{i:s.get(i) for i in n.output}} for n in m.graph.node}
  (HERE/'specialized-operators.json').write_text(json.dumps(target,indent=2)+'\n')
  print('Total missing:',sum(i not in s for n in m.graph.node for i in [*n.input,*n.output] if i))
if __name__=='__main__':main()
