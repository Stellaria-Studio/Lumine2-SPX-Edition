"""Caller-owned single-stream dispatch for the independent decoder."""
import ctypes as C
import os
from pathlib import Path
import torch
from hashlib import file_digest

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

class Kernels:
    def __init__(self,sha):
        base=Path(__file__).resolve().parents[2]/'results/dev5-gpu'
        path=next((f for f in base.glob('owned*/owned.dll') if digest(f)==sha),None)
        if path is None:
            raise ValueError('Wrong standalone HIP module')
        self.library=C.CDLL(str(path))
        self.units=int(os.environ.get('BX_GPU_UNITS','3'))
        self.direct=int(os.environ.get('SPX_DIRECT','0'))
        self.layout=None
        self.roc_shape=None
        self.shuffled={}
        self.shuffled_bytes=0
        self.reorders=self.reorder_peak=self.reorder_io=0
        self.projections=self.trim_bytes=self.stage_bytes=0
        self.api=self.library.spx_owned_submit
        self.api.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_uint),C.c_float,
                           *([C.c_void_p]*5),C.c_uint64,C.c_uint64]
        self.api.restype=C.c_int

    def submit(self,op,shape,out,a,b=None,c=None,d=None,scale=1.,wp=0,sp=0):
        tensors=[a,b,c,d,out]
        assert all(t is None or (t.is_cuda and t.is_contiguous()) for t in tensors)
        status=self.api(torch.cuda.current_stream().cuda_stream,op,(C.c_uint*8)(*shape),float(scale),
                        *(None if t is None else t.data_ptr() for t in tensors),wp,sp)
        if status:
            raise RuntimeError(f'HIP submit {op} returned {status} for {shape}')
        return out

    def pack_activation(self,x):
        assert x.dtype==torch.bfloat16 and x.ndim==2 and x.shape[1]%16==0
        m,k=x.shape
        tile=torch.empty((((m+15)//16)*16,k),device=x.device,dtype=torch.float16)
        self.stage_bytes+=x.nbytes
        return self.submit(13,(m,k),tile,x.contiguous())

    def direct_projection(self,x,w,bias=None,packed=None):
        n,k=w.shape
        m=x.shape[0]
        assert m>=16 and x.shape==(m,k) and x.dtype==torch.bfloat16 and n%16==0
        assert bias is None or (bias.dtype==torch.bfloat16 and bias.shape==(n,))
        op={'INT3':1,'NF3_32':2,'NF3_64':2,'NVFP4':3,'MXFP4':3}[w.codec]
        if packed is None: packed=self.pack_activation(x)
        assert packed.shape==(((m+15)//16)*16,k) and packed.dtype==torch.float16
        out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
        # Logical traffic of old FP32 temporary write + read. Vision also
        # performed an in-place FP32 bias pass. Account for packing separately.
        self.trim_bytes+=m*n*(8 if bias is None else 16)
        self.projections+=1
        words=w.words
        layout=0
        if self.layout is not None:
            layout=self.layout
        elif self.direct&256 and op==3:
            layout=3
        elif self.direct&256 and op==2 and w.group==64:
            layout=1
        elif self.direct&64 and op==1 and k%64==0:
            if self.direct&256 and (n,k) in ((4096,12288),(4304,1152),(4096,4096)):layout=1
            elif (n,k)==(4096,12288) or (n,k)==(4304,1152): layout=4
            elif (n,k) in ((12288,4096),(8192,4096),(3456,1152)): layout=1
        roc=self.roc_shape or 0
        if layout and self.roc_shape is None and self.direct&16384:
            if op==1:
                if (n,k)==(12288,4096):roc=1 if self.direct&1024 else 0
                elif (n,k)==(3456,1152):roc=4 if self.direct&1024 else 2
                else:roc=3
            elif op==2:roc=5 if self.direct&1024 or k==1152 else 0
            elif w.group==16:roc=5 if k==4304 else (1 if self.direct&3072 else 0)
            elif w.group==32:roc=5 if self.direct&3072 else 0
        if layout:
            words=self.submit(18,(n,k,op,int(bool(roc))),torch.empty((n,k//8),device=x.device,dtype=torch.int32),
                              w.words,wp=w.words.nbytes//n)
            self.reorders+=1
            self.reorder_peak=max(self.reorder_peak,words.nbytes)
            self.reorder_io+=w.words.nbytes+words.nbytes
        scales=w.scales
        pre=bool(layout and (self.direct&1024 or (op==3 and self.direct&2048)))
        if pre:
            # The graph owns a fixed set of immutable SPX matrices. Keep a
            # reference to the source to prevent recycling the storage key.
            key=(scales.data_ptr(),n,k,w.group,op,w.outer)
            if key not in self.shuffled:
                tile=torch.empty((n//16,k//w.group,16),device=x.device,dtype=torch.float32)
                self.submit(20,(n,k,op,w.group),tile,scales,scale=w.outer,sp=scales.nbytes//n)
                self.shuffled[key]=(scales,tile)
                self.shuffled_bytes+=tile.nbytes
            scales=self.shuffled[key][1]
        return self.submit(14,(m,n,k,w.group,op,layout,int(pre),roc),out,packed,words,scales,bias,scale=w.outer,
                           wp=words.nbytes//n,sp=w.scales.nbytes//n)

    def vision_rotate(self,x,cos,sin):
        m=x.shape[0]
        assert x.shape==(m,3456) and cos.shape==sin.shape==(m,72)
        assert x.dtype==torch.bfloat16 and cos.dtype==sin.dtype==torch.float32
        out=x.new_empty((3,m,16,80))
        return self.submit(21,x.shape,out,x,cos,sin).unbind(0)

    def projection(self,x,w,lookup=False):
        n,k=w.shape
        op=0 if lookup else {'INT3':1,'NF3_32':2,'NF3_64':2,'NVFP4':3,'MXFP4':3,'MXFP4_W3':4}[w.codec]
        if lookup:
            assert w.codec=='NVFP4' and w.group==16
            m=x.numel()
            a=x.to(torch.int32).contiguous()
        else:
            assert x.shape[-1]==k
            m=x.numel()//k
            if self.direct&8192 and op in (1,2,3) and m in (1,6,8) and k%1024==0 and x.dtype==torch.bfloat16:
                return self.submit(22,(m,n,k,w.group,op),x.new_empty((m,n)),x.contiguous(),
                                   w.words,w.scales,scale=w.outer,wp=w.words.nbytes//n,sp=w.scales.nbytes//n)
            if op==4:
                assert k%128==0 and w.layout=='mxfp4-lanes-v1'
                a=self.submit(5,(m,k),torch.empty((m,k//32,9),dtype=torch.float32,device='cuda'),x.float().contiguous())
            else:
                a=x.half().contiguous()
        out=torch.empty((m,k if lookup else n),device='cuda',dtype=torch.bfloat16 if op==4 else torch.float32)
        scratch=None
        if self.units&64 and op==1 and m>=48 and (n,k) in ((12288,4096),(4096,12288)):
            scratch=torch.empty((((m+15)//16)*16,k),device='cuda',dtype=torch.float16)
        return self.submit(op,(m,n,k,w.group,int(op==4),int(op==4)),out,a,w.words,w.scales,scratch,scale=w.outer,
                           wp=w.words.nbytes//n,sp=w.scales.nbytes//n)

    def rms(self,x,w):
        assert x.dtype==w.dtype==torch.bfloat16 and x.ndim==2 and x.shape[1]==4096
        assert w.shape==(4096,)
        return self.submit(15,x.shape,torch.empty_like(x),x,w)

    def qkv(self,x,beta,decay):
        m=x.shape[0]
        assert x.shape==(m,8192) and beta.shape==decay.shape==(m,32)
        assert x.dtype==beta.dtype==torch.bfloat16 and decay.dtype==torch.float32
        qk=torch.empty((2,m,16,128),device=x.device,dtype=torch.float32)
        vb=torch.empty((m,32,130),device=x.device,dtype=torch.float32)
        self.submit(16,x.shape,qk,x,beta,decay,vb)
        return qk[0],qk[1],vb

    def gated(self,x,w,g):
        assert x.shape==g.shape and x.shape[-1]==128 and x.numel()%4096==0
        assert x.dtype==g.dtype==torch.float32 and w.shape==(128,) and w.dtype==torch.bfloat16
        shape=(x.numel()//4096,4096)
        return self.submit(17,shape,torch.empty(shape,device=x.device,dtype=torch.bfloat16),x,w,g)

    def delta(self,q,k,v,previous):
        m=q.shape[0]
        assert q.shape==k.shape==(m,16,128) and v.shape==(m,32,130)
        assert previous.numel()==32*128*128
        assert all(t.dtype==torch.float32 for t in (q,k,v,previous))
        out=torch.empty((32*128*(128+m),),dtype=torch.float32,device='cuda')
        self.submit(6,(m,1,16,32,128,128),out,q,k,v,previous,128**-.5)
        return out[:m*4096].view(-1,128),out[m*4096:].view_as(previous)

    def attention(self,q,k,v,bank,table):
        cap=bank[0].numel()*2//1024
        m=q.numel()//4096
        assert m in (1,6,8) and q.numel()==m*4096 and k.numel()==v.numel()==m*1024 and table.numel()==m+cap//32
        assert all(t.dtype==torch.float32 for t in (q,k,v))
        assert table.dtype==torch.int32 and all(t.dtype==torch.int32 for t in bank)
        for x,dst in zip((k,v),bank):
            self.submit(7,(m,4,256,0,cap,1,32,2),dst,x,table)
        parts=torch.empty(m*16*((cap+255)//256)*258,dtype=torch.float32,device='cuda')
        shape=(m,16,256,4,cap,1,32,34)
        self.submit(8,shape,parts,q,bank[0],bank[1],table,1./16)
        return self.submit(10,(m,16,256,0,cap,1,32,0),torch.empty_like(q),parts)
