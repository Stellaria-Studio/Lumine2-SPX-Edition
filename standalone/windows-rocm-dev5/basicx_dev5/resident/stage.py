"""Bounded, synchronous pinned upload for contiguous weights during graph creation."""

import time
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Stage(TorchDispatchMode):
    def __init__(self, audit=False):
        super().__init__()
        self.audit = audit
        self.slab = None
        self.count = self.nbytes = self.copy_ns = self.checked = 0

    @staticmethod
    def handles(func, args, kwargs):
        if func is not torch.ops.aten.to.dtype_layout or len(args) != 1 or not kwargs:
            return False
        (x,) = args
        return (
            x.device.type == 'cpu'
            and x.dtype in (torch.int32, torch.bfloat16)
            and kwargs == dict(dtype=x.dtype, layout=torch.strided, device=torch.device('cuda:0'))
            and x.is_contiguous()
            and x.nbytes >= (1 << 20)
            and not x.is_neg()
            and not x.is_conj()
            and not torch.is_grad_enabled()
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.handles(func, args, kwargs):
            return func(*args, **(kwargs or {}))
        start = time.perf_counter_ns()
        x = args[0]
        if self.slab is None:
            self.slab = torch.empty(32 << 20, dtype=torch.uint8, device='cpu', pin_memory=True)
        src = x.view(-1)
        y = torch.empty(x.shape, device=kwargs['device'], dtype=x.dtype)
        dst = y.view(-1)
        buf = self.slab.view(x.dtype)
        limit = buf.numel()
        for offset in range(0, src.numel(), limit):
            part = src[offset : offset + limit]
            chunk = buf[: part.numel()]
            chunk.copy_(part)
            dst[offset : offset + limit].copy_(chunk, non_blocking=False)
        self.copy_ns += time.perf_counter_ns() - start
        self.count += 1
        self.nbytes += x.nbytes
        if self.audit:
            if not torch.equal(x.view(torch.int16), y.cpu().view(torch.int16)):
                raise ValueError('Bitwise mismatch after upload')
            self.checked += 1
        return y
