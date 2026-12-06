"""Read only FP32 storages from the pinned official torch ZIP checkpoint."""
import collections
import io
import pickle
from pathlib import Path
import zipfile
import numpy as np

class FP32Decoder(pickle.Unpickler):
    _storage = object()
    def __init__(self, archive, prefix):
        super().__init__(io.BytesIO(archive.read(f"{prefix}/data.pkl")))
        self.archive, self.prefix = archive,prefix
    def find_class(self, module, name):
        allowed={("torch","FloatStorage"):self._storage,
                 ("torch._utils","_rebuild_tensor_v2"):self.tensor,
                 ("collections","OrderedDict"):collections.OrderedDict}
        try:return allowed[module,name]
        except KeyError: raise pickle.UnpicklingError(f"Unsupported checkpoint object {module}:{name}") from None
    def persistent_load(self, identifier):
        kind, storage, key, location, elements=identifier
        if kind!="storage" or storage is not self._storage or not key.isdecimal() or location not in ("cpu","cuda:0"):
            raise pickle.UnpicklingError(f"Unsupported storage {identifier}")
        data=self.archive.read(f"{self.prefix}/data/{key}")
        if len(data)!=elements*4:
            raise pickle.UnpicklingError(f"Storage length mismatch {key}")
        return data
    @staticmethod
    def tensor(data, offset, size, stride, _autograd, _hooks, _metadata=None):
        return np.ndarray(size,dtype="<f4",buffer=data,offset=offset*4,strides=tuple(x*4 for x in stride))

def load_checkpoint(file):
    with zipfile.ZipFile(file) as z:
        prefix=next(n.split("/")[0] for n in z.namelist() if n.endswith("/data.pkl"))
        if z.read(f"{prefix}/byteorder")!=b"little":
            raise ValueError("Unsupported checkpoint byte order")
        model=FP32Decoder(z,prefix).load()
    state={}
    for module, params in model.items():
        for key,value in params.items():
            name=module+"."+key.removeprefix("module.")
            if name in state or not isinstance(value,np.ndarray):
                raise ValueError(f"Unexpected checkpoint key {name}")
            state[name]=value
    return state
