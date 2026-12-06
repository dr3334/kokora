"""Small fixed-shape float32 TFLite writer (no TensorFlow training dependency)."""
import flatbuffers
import numpy as np
import tflite as t


class Graph:
    def __init__(self):
        self.b = flatbuffers.Builder(128 * 1024)
        self.tensors, self.buffers, self.ops, self.codes = [], [], [], {}
        self.cache = {}
        self.buffers.append(self.table('Buffer'))

    def table(self, kind, **fields):
        getattr(t, kind + 'Start')(self.b)
        for k, v in fields.items():
            getattr(t, kind + 'Add' + k)(self.b, v)
        return getattr(t, kind + 'End')(self.b)

    def ints(self, xs):
        return self.b.CreateNumpyVector(np.array(xs, dtype=np.int32))

    def offsets(self, items):
        self.b.StartVector(4, len(items), 4)
        for x in reversed(items):
            self.b.PrependUOffsetTRelative(x)
        return self.b.EndVector()

    def tensor(self, name, shape, data=None):
        buf, typ = 0, t.TensorType.FLOAT32
        if data is not None:
            typ = {np.dtype('float32'): t.TensorType.FLOAT32,
                   np.dtype('int32'): t.TensorType.INT32}[data.dtype]
            buf = len(self.buffers)
            self.buffers.append(self.table('Buffer', Data=self.b.CreateByteVector(data.tobytes())))
        self.tensors.append(self.table('Tensor', Shape=self.ints(shape), Type=typ,
                                       Buffer=buf, Name=self.b.CreateString(name), HasRank=True))
        return len(self.tensors) - 1

    def const(self, name, data, dtype=np.float32):
        if name not in self.cache:
            a = np.asarray(data, dtype=dtype)
            self.cache[name] = self.tensor(name, a.shape, a)
        return self.cache[name]

    def int_const(self, xs):
        return self.const('ints' + str(tuple(xs)), xs, np.int32)

    def op(self, op, args, shape, opt=None, version=1, name=None, **options):
        code = getattr(t.BuiltinOperator, op)
        idx = self.codes.setdefault((code, version), len(self.codes))
        out = self.tensor(name or f'{len(self.ops)}_{op}', shape)
        fields = dict(OpcodeIndex=idx, Inputs=self.ints(args), Outputs=self.ints([out]))
        if opt:
            fields['BuiltinOptionsType'] = getattr(t.BuiltinOptions, opt + 'Options')
            fields['BuiltinOptions'] = self.table(opt + 'Options', **options)
        self.ops.append(self.table('Operator', **fields))
        return out

    def finish(self, inp, out):
        # Accept a single index or an ordered list of boundary tensors.
        if isinstance(inp, int):
            inp = [inp]
        if isinstance(out, int):
            out = [out]
        codes = [self.table('OperatorCode', DeprecatedBuiltinCode=min(c, 127), BuiltinCode=c, Version=v)
                 for c, v in self.codes]
        sub = self.table('SubGraph', Tensors=self.offsets(self.tensors),
                         Operators=self.offsets(self.ops), Inputs=self.ints(inp),
                         Outputs=self.ints(out), Name=self.b.CreateString('inference'))
        model = self.table('Model', Version=3, OperatorCodes=self.offsets(codes),
                           Subgraphs=self.offsets([sub]), Buffers=self.offsets(self.buffers))
        self.b.Finish(model, file_identifier=b'TFL3')
        return bytes(self.b.Output())
