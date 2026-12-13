"""Lower only the squared generator Snake and its preceding AdaIN, not STFT/iSTFT."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from archives import compile_dla, FLAGS, source_for, FAST

B = s.BuiltinOperator
D = s.TensorType


class Rewrite:
    def __init__(self, data):
        self.model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(data))
        self.graph, = self.model.subgraphs
        self.ops = self.graph.operators
        self.src = {int(x): i for i, o in enumerate(self.ops) for x in o.outputs}
        self.users = defaultdict(list)
        for i, o in enumerate(self.ops):
            for t in set(o.inputs):
                self.users[t].append(i)
        self.insert = defaultdict(list)
        self.skip = set()
        self.constants = {}
        self.codes = {c.builtinCode: i for i, c in enumerate(self.model.operatorCodes)}

    def kind(self, i):
        return self.model.operatorCodes[self.ops[i].opcodeIndex].builtinCode

    def tensor(self, shape, dtype=D.FLOAT32, value=None):
        g = self.graph
        index = len(g.tensors)
        t = s.TensorT()
        t.name = f"turbo_{index}".encode()
        t.type = dtype
        t.shape = np.asarray(shape, np.int32)
        t.hasRank = True
        if value is not None:
            b = s.BufferT()
            b.data = np.frombuffer(value.tobytes(), np.uint8)
            t.buffer = len(self.model.buffers)
            self.model.buffers.append(b)
        g.tensors.append(t)
        return index

    def const(self, val):
        x = np.asarray(val, dtype=np.float32)
        key = x.shape, x.tobytes()
        if key not in self.constants:
            self.constants[key] = self.tensor(x.shape, value=x)
        return self.constants[key]

    def value(self, i):
        t = self.graph.tensors[i]
        assert t.buffer and t.type == D.FLOAT32
        return np.frombuffer(self.model.buffers[t.buffer].data, "<f4").reshape(t.shape)

    def integer(self,values):
        x = np.asarray(values, dtype=np.int32)
        return self.tensor(x.shape, dtype=D.INT32, value=x)

    def separate(self,cap):
        # The original [ratio0,ratio1,mid...,high...] port produced two
        # spurious high-axis entries on MT6897. Expose the four exact views
        # as separate DLA ports, bypassing Slice and Reshape altogether.
        g=self.graph
        info=g.inputs[3]
        dtype=g.tensors[info].type
        if dtype==D.FLOAT16:
            cast,=self.users[info]
            assert self.kind(cast)==B.CAST
            self.skip.add(cast)
            info=self.ops[cast].outputs[0]
        ports={}
        for i in self.users[info]:
            op=self.ops[i]
            assert self.kind(i)==B.SLICE
            begin=np.frombuffer(self.model.buffers[g.tensors[op.inputs[1]].buffer].data,"<i4")
            j,=self.users[op.outputs[0]]
            assert self.kind(j)==B.RESHAPE
            value=self.ops[j].outputs[0]
            shape=g.tensors[value].shape
            if dtype==D.FLOAT16:
                port=self.tensor(shape,D.FLOAT16)
                self.emit(i,"CAST",[port],shape,dest=value)
            else:
                port=value
            ports[int(begin[-1])]=port
            self.skip.update([i,j])
        assert sorted(ports)==[0,1,2,2+20*cap]
        ids=[ports[k] for k in sorted(ports)]
        assert [int(np.prod(g.tensors[t].shape)) for t in ids]==[1,1,20*cap,120*cap+1]
        g.inputs=np.array([*g.inputs[:3],*ids],np.int32)

    def emit(self, i, name, args, shape, *, dest=None, dtype=D.FLOAT32):
        code = getattr(B, name)
        if code not in self.codes:
            c = s.OperatorCodeT()
            c.builtinCode = c.deprecatedBuiltinCode = code
            self.codes[code] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(c)
        op = s.OperatorT()
        op.opcodeIndex = self.codes[code]
        op.inputs = np.array(args, np.int32)
        op.outputs = np.array([self.tensor(shape, dtype) if dest is None else dest], np.int32)
        opt = {"MEAN":"Reducer","BATCH_MATMUL":"BatchMatMul"}.get(name,name.title())+"Options"
        op.builtinOptionsType = getattr(s.BuiltinOptions, opt)
        op.builtinOptions = getattr(s, opt+"T")()
        if name == "CAST":
            op.builtinOptions.inDataType = self.graph.tensors[args[0]].type
            op.builtinOptions.outDataType = dtype
        elif name == "MEAN":
            op.builtinOptions.keepDims = True
        self.insert[i].append(op)
        return op.outputs[0]

    def tiled(self):
        count=0
        for i,op in enumerate(self.ops):
            if self.kind(i)!=B.MEAN:
                continue
            x,axis=op.inputs
            b,h,w,c=map(int,self.graph.tensors[x].shape)
            if c!=128:
                continue
            assert b==h==1 and w%120==1
            width=211 if w==19201 else 128
            height=(w+width-1)//width
            pad=height*width-w
            if pad:
                pads=self.integer([[0,0],[0,0],[0,pad],[0,0]])
                x=self.emit(i,"PAD",[x,pads],[1,1,w+pad,c])
            shape=[1,height,width,c]
            x=self.emit(i,"RESHAPE",[x,self.integer(shape)],shape)
            x=self.emit(i,"MEAN",[x,axis],[1,height,1,c])
            dest=op.outputs[0]
            x=self.emit(i,"MEAN",[x,self.integer([1])],[1,1,1,c],dest=None if pad else dest)
            if pad:
                self.emit(i,"MUL",[x,self.const((w+pad)/w)],[1,1,1,c],dest=dest)
            self.skip.add(i)
            count+=1
        assert count==44

    def rescale(self,scale,ratio,term):
        """Compute Snake in phase units; compensate in the following convolution."""
        channel=self.const(ratio)
        act=self.ops[scale].inputs[1]
        offset=self.src[act]
        mul=self.src[self.ops[offset].inputs[0]]
        gamma=self.ops[mul].inputs[0]
        beta=self.ops[offset].inputs[1]
        assert self.kind(mul)==B.MUL and self.kind(offset)==B.ADD
        for i,j,value in [(mul,0,gamma),(offset,1,beta)]:
            assert tuple(self.graph.tensors[value].shape)==ratio.shape
            self.ops[i].inputs=self.ops[i].inputs.copy()
            self.ops[i].inputs[j]=self.emit(i,"MUL",[value,channel],ratio.shape)
        k,=self.users[term]
        add,=self.users[self.ops[k].outputs[0]]
        mask,=self.users[self.ops[add].outputs[0]]
        conv,=self.users[self.ops[mask].outputs[0]]
        assert self.users[act]==[scale,add]
        assert [self.kind(i) for i in (k,add,mask,conv)]==[B.MUL,B.ADD,B.MUL,B.CONV_2D]
        weight=self.ops[conv].inputs[1]
        assert self.users[weight]==[conv]
        kernel=self.value(weight)/ratio
        assert np.isfinite(kernel).all() and np.max(abs(kernel))<65504.
        self.model.buffers[self.graph.tensors[weight].buffer].data=np.frombuffer(kernel.tobytes(),np.uint8)
        self.skip.add(scale)
        return act

    def snake(self, degree, completed=False, phase_units=False):
        # Original exporter emits ABS, clamp, reflection pairs, corrected parabola.
        # The only consumer is a square. Combine phase normalization into the
        # *constant* channel scale; do not change the separate reciprocal alpha.
        count = 0
        for i, op in enumerate(self.ops):
            if self.kind(i) != B.ABS:
                continue
            j = i+2
            assert self.kind(i+1) == B.MINIMUM
            while self.kind(j) == B.SUB:
                assert self.kind(j+1) == B.MINIMUM
                j += 2
            assert j-i in (12, 14)
            assert [self.kind(j+k) for k in range(7)] == [B.MUL, B.MUL, B.SUB, B.MUL, B.MUL, B.ADD, B.MUL]
            j += 7
            y = self.ops[j-1].outputs[0]
            square, = self.users[y]
            assert self.kind(square) == B.MUL and list(self.ops[square].inputs) == [y,y]
            for k in range(i,j-1):
                assert all(i <= u < j for u in self.users[self.ops[k].outputs[0]])
            a = op.inputs[0]
            scale = self.src[a]
            assert self.kind(scale) == B.MUL and self.users[a] == [i]
            w = self.ops[scale].inputs[0]
            assert b'alpha' in self.graph.tensors[w].name
            ratio=self.value(w)/np.float32(np.pi)
            if phase_units:
                assert completed
                a=self.rescale(scale,ratio,self.ops[square].outputs[0])
            else:
                self.ops[scale].inputs = self.ops[scale].inputs.copy()
                self.ops[scale].inputs[0] = self.const(ratio)
            shape = self.graph.tensors[a].shape
            # FP16 has spacing 1 in [1024,2048). Round to the nearest
            # period with an explicit half cast; it must not be folded away.
            def e(name,*args,**kwargs):
                return self.emit(i, name, args, shape, **kwargs)
            c = self.const
            offset = c(1536.)
            biased = e("ADD", a, offset)
            rounded = e("CAST", e("CAST", biased, dtype=D.FLOAT16))
            f = e("ADD", a, e("SUB", offset, rounded))
            t = e("MUL",f,f)
            if completed:
                # Minimax cubic in t. Complete the square, choose the shift
                # and offset on the binary16 lattice, and absorb the leading
                # coefficient into the original channel-wise reciprocal.
                shift=e("SUB",t,c(.5078125))
                z=e("ADD",e("MUL",shift,shift),c(.065673828125))
                term=self.ops[square].outputs[0]
                k,=self.users[term]
                mul=self.ops[k]
                assert self.kind(k)==B.MUL and mul.inputs[1]==term
                gain=self.value(mul.inputs[0])*30.29524231
                mul.inputs=np.array([c(gain*ratio if phase_units else gain),term],np.int32)
            else:
                # Least squares on x=0..0.5, step .0001, sin(pi*x)^2 in t=x^2.
                coefs = {3:[9.81375615,-30.95855308,30.94012691],
                         4:[9.86724489,-32.37037381,41.42584284,-23.2969356]}[degree]
                z = c(coefs[-1])
                for coeff in reversed(coefs[:-1]):
                    z = e("ADD",e("MUL",t,z),c(coeff))
            e("MUL",t,z,dest=self.ops[square].outputs[0])
            self.skip.update(range(i,j))
            self.skip.add(square)
            count += 1
        assert count == 48

    def adain(self):
        # ((x-mean) / std) * gamma -> (x-mean) * (gamma / std).
        # Move division onto 1x1x1xC. Only transform the exact normalization pattern.
        count = 0
        for i, op in enumerate(self.ops):
            if self.kind(i) != B.DIV:
                continue
            x, std = op.inputs
            if std not in self.src or self.kind(self.src[std]) != B.SQRT:
                continue
            div = op.outputs[0]
            if len(self.users[div]) != 1:
                continue
            j, = self.users[div]
            mul = self.ops[j]
            assert self.kind(j) == B.MUL and div == mul.inputs[1]
            gamma = mul.inputs[0]
            shape = self.graph.tensors[std].shape
            assert list(self.graph.tensors[gamma].shape) == list(shape)
            assert list(shape[:3]) == [1,1,1]
            ratio = self.emit(j,"DIV",[gamma,std],shape)
            mul.inputs = np.array([x,ratio], np.int32)
            self.skip.add(i)
            count += 1
        # Two more normalizations feed three branches each; leave them shared.
        assert count == 42, count

    def pack(self):
        ops = []
        for i, op in enumerate(self.ops):
            ops.extend(self.insert[i])
            if i not in self.skip:
                ops.append(op)
        self.graph.operators = ops
        b = flatbuffers.Builder(128*1024)
        b.Finish(self.model.Pack(b),file_identifier=b"TFL3")
        return b.Output()


def make(cap, args, out):
    stem = out/f"generator_{cap}"
    dst = stem.with_suffix(".dla")
    if dst.exists():
        raise FileExistsError(dst)
    inputs = FAST/"build/smp" if cap in (32,65,128,160,200) else HERE/"build/narrow"
    inputs.mkdir(exist_ok=True,parents=True)
    src = source_for(cap, inputs)
    if args.degree or args.adain or args.tiled or args.ports:
        model = Rewrite(src.read_bytes())
        if args.degree:
            model.snake(args.degree)
        if args.adain:
            model.adain()
        if args.tiled:
            model.tiled()
        if args.ports:
            model.separate(cap)
        src = stem.with_suffix(".tflite")
        src.write_bytes(model.pack())
    flags = [f for f in FLAGS if (cap != 200 and not args.no_l1) or not f.startswith("--l1-")]
    if args.single:
        flags = ["--relax-fp32"]
    stem.with_suffix(".json").write_text(json.dumps(dict(cap=cap, source=str(src), flags=flags,
        degree=args.degree, adain=args.adain,tiled=args.tiled,ports=args.ports), indent=2)+"\n")
    compile_dla(src,dst,flags)
    print(dst,dst.stat().st_size,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("caps",type=int,nargs="+")
    p.add_argument("--degree",type=int,choices=[3,4])
    p.add_argument("--adain",action="store_true")
    p.add_argument("--single",action="store_true")
    p.add_argument("--no-l1",action="store_true")
    p.add_argument("--tiled",action="store_true")
    p.add_argument("--ports",action="store_true")
    args=p.parse_args()
    out=(HERE/"build"/args.folder).resolve()
    if out.parent!=HERE/"build" or not all(1 <= n <= 200 for n in args.caps):
        p.error("Use a fresh experiment name and capacities 1..200")
    out.mkdir(exist_ok=True,parents=True)
    for cap in args.caps:
        make(cap,args,out)
