"""Pack original ONNX tensors for one fixed-capacity DLA with masked variable time."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layout:
    capacity: int = 65

    def __post_init__(self):
        if self.capacity < 1: raise ValueError("capacity must be positive")

    @property
    def mid(self): return self.capacity*20

    @property
    def high(self): return self.capacity*120+1

    @property
    def info(self): return 2+self.mid+self.high


def pack(acoustic, spectrum, style, capacity=65):
    layout=Layout(capacity); mid,high=layout.mid,layout.high
    if acoustic.ndim!=3 or acoustic.shape[:2]!=(1,512) or acoustic.shape[2]%2:
        raise ValueError("Need [1,512,2d]")
    d = acoustic.shape[2]//2
    if not 1 <= d <= capacity or spectrum.shape != (1,22,120*d+1) or style.shape != (1,128):
        raise ValueError("Inconsistent or out-of-bucket decoder tensors")
    if any(a.dtype!=np.float32 for a in (acoustic,spectrum,style)):
        raise ValueError("FP32 required")
    a = np.zeros((1,512,2*capacity),np.float32);a[:,:,:2*d]=acoustic
    s = np.zeros((1,22,high),np.float32);s[:,:,:120*d+1]=spectrum
    info = np.zeros((1,layout.info),np.float32)
    info[0,:2] = [mid/(20*d),high/(120*d+1)]
    info[0,2:2+20*d]=1
    info[0,2+mid:2+mid+120*d+1]=1
    return [a,s,style,info]
