"""Reproduce the ncc probe for the residual INT64 cached_len Add → Cast."""
from pathlib import Path
import numpy as np
import tflite as t
from build_stem import Graph

HERE=Path(__file__).resolve().parent
class Int64Graph(Graph):
    dtype = t.TensorType.INT64
    def tensor(self,name,shape,data=None):
        if self.dtype==t.TensorType.FLOAT32:
            return super().tensor(name,shape,data)
        assert data is None
        self.tensors.append(self.table('Tensor',Shape=self.ints(shape),Type=self.dtype,
                                       Buffer=0,Name=self.b.CreateString(name),HasRank=True))
        return len(self.tensors)-1

def main():
    g=Int64Graph()
    shape=[2,1]
    elapsed=g.tensor('cached_len',shape)
    advance=g.tensor('advance_by',shape)
    count=g.op('ADD',[elapsed,advance],shape,'Add',version=4)
    g.dtype=t.TensorType.FLOAT32
    public=g.op('CAST',[count],shape,'Cast',InDataType=t.TensorType.INT64,OutDataType=t.TensorType.FLOAT32)
    (HERE/'int64-len-probe.tflite').write_bytes(g.finish([elapsed,advance],[count,public]))

if __name__=='__main__':main()
