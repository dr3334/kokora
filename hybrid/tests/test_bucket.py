"""Exercise the actual ONNX padding, mask metadata, range test and dtype adapter."""
import unittest
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bucket import bucket_branch

class BucketTests(unittest.TestCase):
    def session(self,cap,probe,half=False):
        weights=[]
        def c(n,a):
            weights.append(nh.from_array(a,n))
            return n
        top,cond,branch=bucket_branch(['a','b','s'],c,capacity=cap,half=half)
        ins=[h.make_tensor_value_info(k,T.FLOAT,shape) for k,shape in
             [('a',[1,512,None]),('b',[1,22,None]),('s',[1,128])]]
        if probe=='guard':
            nodes=top;outs=[h.make_tensor_value_info(cond,T.BOOL,[])]
        else:
            kernel=next(n for n in branch.node if n.domain)
            nodes=top+list(branch.node)[:list(branch.node).index(kernel)]
            ty=T.FLOAT16 if half else T.FLOAT
            outs=[h.make_tensor_value_info(name,ty,shape) for name,shape in
                  zip(kernel.input,[[1,512,cap*2],[1,22,cap*120+1],[1,128],[1,cap*140+3]])]
        graph=h.make_graph(nodes,'bucket_test',ins,outs,weights)
        m=h.make_model(graph,opset_imports=[h.make_opsetid('',20)],ir_version=10)
        o=ort.SessionOptions();o.log_severity_level=3;o.intra_op_num_threads=1
        return ort.InferenceSession(m.SerializeToString(),o,providers=['CPUExecutionProvider'])

    def feed(self,a,b):
        return dict(a=np.ones((1,512,a),np.float32),b=np.ones((1,22,b),np.float32),
                    s=np.arange(128,dtype=np.float32).reshape(1,128))

    def test_shape_and_alignment_gate(self):
        session=self.session(4,'guard')
        for a,b,ok in [(2,121,True),(8,481,True),(10,601,False),(3,121,False),(4,240,False)]:
            self.assertEqual(bool(session.run(None,self.feed(a,b))[0]),ok)

    def test_padding_metadata_and_f16_ports(self):
        for half in (False,True):
            a,b,s,meta=self.session(4,'ports',half).run(None,self.feed(4,241))
            self.assertTrue((a[:,:,:4]==1).all() and (a[:,:,4:]==0).all())
            self.assertTrue((b[:,:,:241]==1).all() and (b[:,:,241:]==0).all())
            self.assertEqual(s.dtype,np.float16 if half else np.float32)
            expected=np.r_[2,481/241,np.ones(40),np.zeros(40),np.ones(241),np.zeros(240)]
            np.testing.assert_allclose(meta[0],expected,rtol=.001)
