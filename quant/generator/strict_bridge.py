"""Build a true INT8 ONNX input/output bridge around the strict DLA; no tensor type spoofing."""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from ai_edge_litert.interpreter import Interpreter
from mixed import HERE
P=HERE/"phone"
m=onnx.load(P/"bucket.onnx")
lite=Interpreter(model_path=str(HERE/"reciprocal-strict.tflite"))
def visit(g):
    for n in list(g.node):
        for a in n.attribute:
            if a.type==onnx.AttributeProto.GRAPH:visit(a.g)
    new=[]
    for n in g.node:
        if n.op_type!="NeuronRun4":new.append(n);continue
        n.op_type="NeuronRun4Int8"
        for a in n.attribute:
            if a.name=="archive":a.s=b"strict.dla"
        for i,detail in enumerate(lite.get_input_details()):
            sc,z=detail["quantization"];base="strict_input"+str(i)
            g.initializer.extend([nh.from_array(np.float32(sc),base+"_scale"),nh.from_array(np.int8(z),base+"_zero")])
            new.append(h.make_node("QuantizeLinear",[n.input[i],base+"_scale",base+"_zero"],[base]))
            n.input[i]=base
        old=n.output[0];n.output[0]="strict_result8";new.append(n)
        sc,z=lite.get_output_details()[0]["quantization"]
        g.initializer.extend([nh.from_array(np.float32(sc),"strict_out_scale"),nh.from_array(np.int8(z),"strict_out_zero")])
        new.append(h.make_node("DequantizeLinear",["strict_result8","strict_out_scale","strict_out_zero"],[old]))
    del g.node[:];g.node.extend(new)
visit(m.graph);onnx.checker.check_model(m);onnx.save(m,P/"strict.onnx")
