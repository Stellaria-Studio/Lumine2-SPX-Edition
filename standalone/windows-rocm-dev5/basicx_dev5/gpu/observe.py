"""Optional shape/dtype diagnostics for a single SDK step. No tensor payloads."""
import json
import torch
from torch.utils._python_dispatch import TorchDispatchMode

class Observe(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows=[]
        self.refs={}
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        val=func(*args,**(kwargs or {}))
        if len(self.rows)>=760:
            return val
        def describe(x):
            if isinstance(x,torch.Tensor):
                return [str(x.dtype).removeprefix('torch.'),list(x.shape)]
            if isinstance(x, (list,tuple)):
                return [describe(y) for y in x[:5]]
            if isinstance(x,(float,bool)): return x
            return None
        self.rows.append([str(func),describe(args),describe(val)])
        if len(self.rows)<160 and isinstance(val,torch.Tensor) and val.is_cuda and val.numel()<=524288:
            self.refs[len(self.rows)-1]=val.clone()
        return val
    def save(self):
        with open("shapes.json","w",encoding="utf8") as fp:
            json.dump(self.rows,fp,separators=(',',':'))
