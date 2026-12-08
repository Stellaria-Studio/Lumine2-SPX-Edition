# SPDX-License-Identifier: AGPL-3.0-only
"""Experimental standalone MP 3.5a action replay for one image on SM120a."""
import argparse, ctypes as C, hashlib, importlib.util, json, sys, time
from functools import lru_cache
from pathlib import Path
process_started=time.perf_counter()
arg=argparse.ArgumentParser()
arg.add_argument('--model',type=Path,required=True)
arg.add_argument('--manifest-sha256',required=True)
arg.add_argument('--kernels',type=Path,required=True)
arg.add_argument('--image',type=Path,required=True)
arg.add_argument('--prompt-file',type=Path,required=True)
arg.add_argument('--output',type=Path,required=True)
arg.add_argument('--repeat',type=int,choices=range(1,11),default=3)
args=arg.parse_args()
model=args.model.resolve(strict=True)
kernels=args.kernels.resolve(strict=True)
if not args.output.is_absolute():
 args.output=Path.cwd()/args.output
args.output.mkdir(parents=True, exist_ok=False)
kernel_entries={
 'spx_gated_delta_short.cubin','spx_visual_nvfp4_emulate.cubin','vision_e4m3.cubin',
 'spx_packed_linear_row.cubin','spx_packed_linear_batch4.cubin','spx_unpack_3bit_panel.cubin',
 'spx_unpack_fp4_panel.cubin','spx_nv4_pack32.cubin',
}
def verified_kernel(name):
 if name not in kernel_entries:
  raise ValueError('Unsupported operator filename')
 path=kernels/name
 if path.is_symlink() or not path.is_file() or path.resolve().parent!=kernels:
  raise ValueError(f'Invalid operator path: {name}')
 image=path.read_bytes()
 if kernel_record.get(name)!=hashlib.sha256(image).hexdigest():
  raise ValueError(f'Operator digest mismatch: {name}')
 return image
with (kernels/'kernel-build.json').open(encoding='utf-8') as f:
 build=json.load(f)
if build.get('schema')!='stellaria.spx-community-kernel-build.v1' or build.get('target')!='cuda.sm120a':
 raise ValueError('Invalid operator build inventory')
kernel_record=build['cubin_sha256']
if set(kernel_record)!=kernel_entries or {p.name for p in kernels.iterdir()}!=kernel_entries|{'kernel-build.json'}:
 raise ValueError('Operator inventory mismatch')

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

import torch,torch.nn.functional as F
from tokenizers import Tokenizer
from PIL import Image
from torchvision.transforms import InterpolationMode as IM
from torchvision.transforms import functional as VF
from torchvision.transforms.v2 import functional as V2
import sash
from sash.kernels.sm120_fmha import sm120_fmha_fp8_paged_prefill
from sash.protocol.action_grammar import build_from_tokenizer
from sash.protocol.action_validation import parse_output
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as torch_chunk_gated_delta_rule
from frame_input import make_frame_input
from weights import Weights
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
assert torch.cuda.get_device_capability()==(12,0)
torch.empty(1,device='cuda')
enc=torch.float8_e4m3fn
lut=torch.tensor([0,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.],device='cuda')
tiny=torch.tensor([0.,1.,2.,4.,-0.,-1.,-2.,-4.],device='cuda')

V,U,P=C.c_uint64,C.c_uint32,C.c_void_p
class View(C.Structure):_fields_=[('ptr',V),('words',V)]
api=C.WinDLL('nvcuda.dll')
def drv(n,t,*a):
 f=getattr(api,n);f.argtypes=t;f.restype=C.c_int
 rc=f(*a)
 if rc:raise RuntimeError((n,rc))

gdnmod,gdnfun=P(),P()
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(gdnmod),verified_kernel('spx_gated_delta_short.cubin'))
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(gdnfun),gdnmod,b'spx_gated_delta_short')
def norm(a):
 return (a*torch.rsqrt((a*a).sum(dim=-1,keepdim=True)+1e-6)).float().contiguous()
def short_gdn(q,k,v,g,beta,initial_state,output_final_state,use_qk_l2norm_in_kernel=True):
 assert q.shape==k.shape==v.shape and q.ndim==4 and q.shape[0]==1 and q.shape[-1]==128
 assert q.is_cuda and k.is_cuda and v.is_cuda and beta.dtype==v.dtype==torch.bfloat16
 assert initial_state.is_cuda and initial_state.dtype==torch.float32 and initial_state.is_contiguous()
 _,n,h,_=q.shape
 assert initial_state.shape==(1,h,128,128) and beta.shape==g.shape==(1,n,h) and 1<=n<=4
 aq=(norm(q) if use_qk_l2norm_in_kernel else q.float().contiguous())*(128**-.5)
 ak=norm(k) if use_qk_l2norm_in_kernel else k.float().contiguous()
 dv=g.float().exp().contiguous()
 bv=beta.contiguous(); vv=v.contiguous()
 out=torch.empty_like(vv); nxt=torch.empty_like(initial_state)
 vals=[P(a.data_ptr()) for a in (aq,ak,vv,dv,bv,initial_state,out,nxt)]+[C.c_int(h),C.c_int(n)]
 args=(P*len(vals))(*(C.addressof(x) for x in vals))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],gdnfun,4,h,1,128,1,1,0,
     P(torch.cuda.current_stream().cuda_stream),args,None)
 return out,nxt if output_final_state else None

vm,vf=P(),P()
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(vm),verified_kernel('spx_visual_nvfp4_emulate.cubin'))
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(vf),vm,b'spx_visual_nvfp4_emulate')
def visual_nv4(x):
 assert x.is_cuda and x.ndim==2 and x.dtype==torch.bfloat16 and x.shape[1]%16==0
 x=x.contiguous()
 y=torch.empty_like(x)
 n=x.numel()
 vals=[P(x.data_ptr()),P(y.data_ptr()),C.c_int(n)]
 argv=(P*3)(*(C.addressof(v) for v in vals))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],vf,(n+255)//256,1,1,256,1,1,0,
      P(torch.cuda.current_stream().cuda_stream),argv,None)
 return y

packed_store=Weights(model,args.manifest_sha256)
manifest=packed_store.tensors
@lru_cache(maxsize=None)
def packed(name):
 meta,raw=packed_store.read(name)
 out={}
 for n,v in raw.items():
  typ=torch.bfloat16 if meta['parts'][n]['dtype']=='BF16' else torch.int32
  out[n]=torch.frombuffer(bytearray(v),dtype=typ).reshape(meta['parts'][n]['shape']).cuda()
 return out,manifest[name]
def load(name,rows=None):
 d,m=packed(name)
 if rows is None: return d,m
 assert m['encoding'] != 'MXFP4_W3',m['encoding']
 i=torch.tensor(rows,dtype=torch.long,device='cuda')
 return {k:t.index_select(0,i) for k,t in d.items()},m

def launch(path,ep,args,result,dims):
 key=(path,ep)
 if key not in mods:
  mod,func=P(),P()
  drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(mod),verified_kernel(path.name))
  drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(func),mod,ep.encode())
  mods[key]=(mod,func)
 fun=mods[key][1]
 def view(t):return View(t.data_ptr(),t.numel()*t.element_size()//4) if t is not None else View()
 count=result.numel()*result.element_size()//4
 params=[*map(view,args),view(result),U(count),*(U(k) for k in dims),C.c_float(1.)]
 argv=(P*len(params))(*(C.cast(C.byref(v),P) for v in params))
 stream=P(torch.cuda.current_stream().cuda_stream)
 drv('cuLaunchKernel',[P,U,U,U,U,U,U,U,P,C.POINTER(P),P],fun,(count+127)//128,1,1,128,1,1,0,stream,argv,None)
def dequant(d,m):
 n,k=m['shape'];group=m['group_size'];f=torch.arange(k,device='cuda')
 buf=d['words'].to(torch.int64)&0xffffffff
 if m['encoding']=='MXFP4':
  ix=(buf[:,f//8]>>(f%8*4))&15
  s=d['scales'].view(torch.uint8)[:,f//group].to(torch.int32)
  scale=(s<<23).view(torch.float32)
  value=lut[ix]
 else:
  coords=f*3
  ex=torch.cat([buf,torch.zeros(n,1,device='cuda',dtype=buf.dtype)],1)
  ix=((ex[:,coords//32]>>(coords%32))|(ex[:,coords//32+1]<<(32-coords%32)))&7
  if m['encoding']=='INT3':value=((ix^4)-4).float()
  elif m['encoding'].startswith('NF3'):
   vals=torch.tensor([.117,.351,.625,1.,-.117,-.351,-.625,-1.],device='cuda')
   value=vals[ix]
  else:raise ValueError(m)
  scale=d['scales'].view(torch.float16).float()[:,f//group]
 return value*scale
def merge_order(x,h,w):
 return x.reshape(h//2,2,w//2,2,*x.shape[2:]).transpose(1,2).reshape(h*w,*x.shape[2:])
def attn(x,co,si,arm):
 n=x.shape[0];pg=32;np=(n+pg-1)//pg
 y=torch.empty((n+2*np*pg)*16*128,device='cuda',dtype=torch.uint8)
 fn=kernels/'vision_e4m3.cubin'
 launch(fn,'spx_visual_qkv_rope_e4m3',[x,co,si,None],y,[n,16,72,128,pg,0,0,0])
 q,k,v=y.view(enc).split([n*2048,np*pg*2048,np*pg*2048])
 q=q.view(n,16,128);k=k.view(np,16,pg,128);v=v.view(np,16,pg,128)
 o=torch.empty_like(q,dtype=torch.bfloat16)
 sm120_fmha_fp8_paged_prefill(q,k,v,o,torch.arange(np,device='cuda',dtype=torch.int32)[None,:],torch.tensor([n],device='cuda',dtype=torch.int32),torch.tensor([0,n],device='cuda',dtype=torch.int32),is_causal=False,sm_scale=72**-.5,max_seqlen_q=n)
 return o[:,:,:72].reshape(n,1152).contiguous()
def geo(H,W):
 d='cuda'
 fy,fx=torch.linspace(0,47,H,device=d),torch.linspace(0,47,W,device=d)
 iy,ix=fy.int(),fx.int()
 vy,vx=fy-iy,fx-ix
 cy,cx=(iy+1).clamp_max(47),(ix+1).clamp_max(47)
 ids=torch.stack([j[:,None]*48+i[None,:] for j,i in [(iy,ix),(iy,cx),(cy,ix),(cy,cx)]])
 wr=torch.stack([j[:,None]*i[None,:] for j,i in [(1-vy,1-vx),(1-vy,vx),(vy,1-vx),(vy,vx)]])
 ps=(posw[ids.long()]*wr[...,None]).sum(0).bfloat16()
 coords=torch.stack(torch.meshgrid(torch.arange(H,device=d),torch.arange(W,device=d),indexing='ij'),dim=-1)
 fr=(1/(10000**(torch.arange(0,36,2,dtype=torch.float32)/36))).cuda()
 out={}
 for freq in ('f32','b16'):
  ff=fr if freq=='f32' else fr.bfloat16()
  freqv=(coords[...,None]*ff).flatten(-2)
  emb=merge_order(torch.cat((freqv,freqv),dim=-1),H,W)
  for ct in ('f32','b16'):
   fun=lambda v:(v.float().contiguous() if ct=='f32' else v.bfloat16().float().contiguous())
   out[(freq,ct)]=(fun(emb.cos()),fun(emb.sin()))
 return merge_order(ps,H,W),out
def qweight(stem):
 d,m=load(stem+'.weight')
 w=dequant(d,m)
 bias=load(stem+'.bias')[0]['weight']
 if m['encoding']=='MXFP4':
  pad=(-w.size(1))%64
  return (F.pad(w.bfloat16(),(0,pad)) if pad else w.bfloat16(),None,bias,m['encoding'],pad)
 assert m['encoding'] in ('INT3','NF3_64','NF3_32'),m['encoding']
 w=(w*32).clamp(-448,448).to(enc)
 return w,None,bias,m['encoding'],0


layers=[]
for lay in range(27):
 stem=f'model.visual.blocks.{lay}.'
 projections=[qweight(stem+a) for a in ['attn.qkv','attn.proj','mlp.linear_fc1','mlp.linear_fc2']]
 norms=[[load(stem+f'norm{i}.{kind}')[0]['weight'] for kind in ('weight','bias')] for i in (1,2)]
 layers.append((projections,norms))


patchw=load('model.visual.patch_embed.proj.weight')[0]['weight'].reshape(1152,1536)
patchb=load('model.visual.patch_embed.proj.bias')[0]['weight']
posw=load('model.visual.pos_embed.weight')[0]['weight']
nweight=load('model.visual.merger.norm.weight')[0]['weight']
nbias=load('model.visual.merger.norm.bias')[0]['weight']
one=torch.tensor(1.,device='cuda')
mode='both'
mw=[qweight(f'model.visual.merger.linear_fc{i}') for i in (1,2)]
nv_act=visual_nv4
def apply(x,w):
 z,g,b,encoding,pad=w
 if pad:x=F.pad(x,(0,pad))
 if encoding=='MXFP4':
  if mode=='qkv_only': return F.linear(x,z,b)
  return F.linear(nv_act(x),z,None)+b
 qa=x.float().clamp(-448,448).to(enc)
 raw=torch._scaled_mm(qa,z.t(),one,one,out_dtype=torch.float32,use_fast_accum=False)/32
 if mode=='prebias': return (raw+b).bfloat16()
 return raw.bfloat16()+b
def merge(x):
 h=F.layer_norm(x,[1152],nweight,nbias,1e-6).reshape(-1,4608)
 return apply(F.gelu(apply(h,mw[0]),approximate='none'),mw[1])
def true_vision(ts):
 pic=Image.open(ts).convert('RGB').resize((1280,720),Image.Resampling.BICUBIC)
 raw=V2.resize(VF.pil_to_tensor(pic)[None],[704,1280],interpolation=IM.BICUBIC,antialias=True)[0].cuda()
 norm=((raw.float()-127.5)/127.5).bfloat16().permute(1,2,0)
 patch=merge_order(norm.reshape(44,16,80,16,3).permute(0,2,4,1,3).unsqueeze(3).expand(44,80,3,2,16,16).reshape(44,80,1536),44,80)
 pos,v=geo(44,80)
 co,si=v['f32','f32']
 h=F.linear(patch,patchw,patchb)+pos
 for (qkv,o,up,down),(n1,n2) in layers:
  h=h+apply(attn(apply(F.layer_norm(h,[1152],*n1,1e-6),qkv),co,si,0),o)
  h=h+apply(F.gelu(apply(F.layer_norm(h,[1152],*n2,1e-6),up),approximate='tanh'),down)
 return merge(h)
def deq_lang(d,m):
 kind=m['encoding'];group=m.get('group_size')
 if kind=='BF16':return d['weight']
 n,k=m['shape']
 if kind in ('INT3','MXFP4','NF3_32','NF3_64'):return dequant(d,m).bfloat16()
 if kind=='NVFP4':
  col=torch.arange(k,device='cuda')
  idx=(d['words'].to(torch.int64)[:,col//8]>>(col%8*4))&15
  scales=d['scales'].view(enc).float()[:, col//16]
  return (lut[idx]*scales*m['tensor_scale']).bfloat16()
 if kind=='MXFP4_W3':
  assert m['physical_layout']=='mxfp4-lanes-v1' and group==32 and n%8==0 and k%128==0
  result=torch.empty((n,k),device='cuda',dtype=torch.bfloat16)
  flat=d['words'].flatten().view(n//8,k//64,8,2,3)
  scales=d['scales'].flatten().view(n//8,k//128,8)
  a=torch.arange(8,device='cuda')*3
  for off in range(0,n//8,32):
   w=flat[off:off+32].to(torch.int64)&0xffffffff
   pair=(w[...,0]|(w[...,1]<<32)),(w[...,1]>>16)|(w[...,2]<<16)
   lane=torch.stack([*( (bits[...,None,None]>>torch.stack((a,a+24))).reshape(*bits.shape,2,8) for bits in pair)],dim=-3)&7
   lane=lane.permute(0,1,2,5,3,4,6).reshape(-1,k//64,8,64)
   sc=(scales[off:off+32].view(torch.uint8).view(-1,k//128,8,4).to(torch.int32)<<23).view(torch.float32)
   sc=sc.permute(0,2,1,3).reshape(-1,8,k//64,2).transpose(1,2)
   x=(tiny[lane]*sc.repeat_interleave(32,-1)).transpose(1,2).reshape(-1,k)
   result[off*8:off*8+x.shape[0]]=x
  return result
 raise ValueError(kind)
def weight(name,rows=None):
 d,m=load(name,rows)
 if rows:m=dict(m,shape=[len(rows),*m['shape'][1:]])
 return deq_lang(d,m)
def rms(x,w,offset=1):
 v=x.float()
 y=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1.e-6)
 return (y*(w.float()+offset)).to(x.dtype) if offset else (y.to(x.dtype)*w)
stm='model.language_model.'
def block(x,pos,i,state=None):
 stem=stm+f'layers.{i}.'
 get=lambda s:weight(stem+s)
 lin=lambda v,s:plin(v,stem+s+'.weight')
 n=len(x)
 z=rms(x,get('input_layernorm.weight'))
 if i%4!=3:
  a='linear_attn.'
  u=lin(z,a+'in_proj_qkv').T.contiguous()
  prior,st=(None,None) if state is None else state
  hist=torch.cat((prior,u),-1) if prior is not None else F.pad(u,(3,0))
  conv=F.silu(F.conv1d(hist[None],get(a+'conv1d.weight'),groups=8192)[0].T)
  q,k,v=conv.split([2048,2048,4096],-1)
  q,k=[j.reshape(1,n,16,128).repeat_interleave(2,dim=2) for j in (q,k)]
  v=v.reshape(1,n,32,128)
  b=lin(z,a+'in_proj_b').sigmoid().unsqueeze(0)
  g=-get(a+'A_log').float().exp()*F.softplus(lin(z,a+'in_proj_a').float()+get(a+'dt_bias'))
  rec=short_gdn if state is not None and n<=4 else torch_chunk_gated_delta_rule
  val,st=rec(q,k,v,g[None],b,initial_state=st,output_final_state=True,use_qk_l2norm_in_kernel=True)
  val=rms(val.reshape(n,32,128),get(a+'norm.weight'),0)
  gate=F.silu(lin(z,a+'in_proj_z').float()).reshape(n,32,128)
  y=lin((val*gate).bfloat16().reshape(n,4096),a+'out_proj')
  nxt=(hist[:,-3:].contiguous(),st)
 else:
  a='self_attn.'
  q,gate=lin(z,a+'q_proj').reshape(n,16,512).split(256,-1)
  k=lin(z,a+'k_proj').reshape(n,4,256)
  v=lin(z,a+'v_proj').reshape(n,4,256).transpose(0,1).contiguous()
  f=1.e7**(-torch.arange(0,64,2,device='cuda').float()/64)
  freq=pos[0,:,None]*f
  for d,last in ((1,33),(2,30)):
   sl=slice(d,last,3);freq[:,sl]=pos[d,:,None]*f[sl]
  angles=torch.cat([freq,freq],dim=-1)[:,None]
  co,si=angles.cos().bfloat16(),angles.sin().bfloat16()
  def rotary(t):
   aa,bb,tail=t.split([32,32,192],dim=-1)
   return torch.cat((torch.cat((aa,bb),-1)*co+torch.cat((-bb,aa),-1)*si,tail),-1).transpose(0,1).contiguous()
  q=rotary(rms(q,get(a+'q_norm.weight')))
  k=rotary(rms(k,get(a+'k_norm.weight')))
  if state is None:
   t=F.scaled_dot_product_attention(q[None],k[None].repeat_interleave(4,dim=1),v[None].repeat_interleave(4,dim=1),is_causal=True)
   # Reserve only the actual request plus remaining decode, not the whole advertised context.
   kb=k.new_empty((k.shape[0],n+65,k.shape[2]))
   vb=v.new_empty((v.shape[0],n+65,v.shape[2]))
   kb[:,:n].copy_(k);vb[:,:n].copy_(v)
   used=n
  else:
   kb,vb,start=state
   used=start+n
   if used>kb.size(1): raise ValueError("KV capacity reached")
   kb[:,start:used].copy_(k)
   vb[:,start:used].copy_(v)
   mask=None if n==1 else torch.arange(used,device='cuda')[None,:]<=torch.arange(start,used,device='cuda')[:,None]
   t=F.scaled_dot_product_attention(q[None],kb[None,:,:used].repeat_interleave(4,dim=1),vb[None,:,:used].repeat_interleave(4,dim=1),attn_mask=mask)
  y=lin((t[0].transpose(0,1)*gate.sigmoid()).reshape(n,4096),a+'o_proj')
  nxt=(kb,vb,used)
 x=x+y
 a=rms(x,get('post_attention_layernorm.weight'))
 return x+lin(F.silu(lin(a,'mlp.gate_proj'))*lin(a,'mlp.up_proj'),'mlp.down_proj'),nxt
mods={}
mod,func=P(),P()
image=verified_kernel('spx_packed_linear_row.cubin')
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(mod),image)
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(func),mod,b'spx_packed_linear_row')
def native(x,d,m):
 n,k=m['shape']
 mode={'INT3':0,'NF3_32':1,'NF3_64':1,'MXFP4':2,'NVFP4':3}[m['encoding']]
 target=torch.empty(n,device=x.device,dtype=torch.bfloat16)
 a,b=d['words'],d['scales']
 assert a.shape[0]==b.shape[0]==n and a.ndim==2 and b.ndim==2
 vals=[P(t.data_ptr()) for t in (a,b,x,target)]
 vals += [C.c_int(v) for v in (n,k,a.shape[1],b.shape[1]*4,m['group_size'],mode)]
 vals += [C.c_float(m.get('tensor_scale',1))]
 args=(P*len(vals))(*(C.addressof(t) for t in vals))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],func,(n+3)//4,1,1,128,1,1,0,
     P(torch.cuda.current_stream().cuda_stream),args,None)
 return target

batch_mod,batch_func=P(),P()
image=verified_kernel('spx_packed_linear_batch4.cubin')
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(batch_mod),image)
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(batch_func),batch_mod,b'spx_packed_linear_batch4')
def batch_native(x,d,m):
 n,k=m['shape']
 mode={'INT3':0,'NF3_32':1,'NF3_64':1,'MXFP4':2,'NVFP4':3}[m['encoding']]
 target=torch.empty((len(x),n),device=x.device,dtype=torch.bfloat16)
 a,b=d['words'],d['scales']
 assert a.shape[0]==b.shape[0]==n and a.ndim==2 and b.ndim==2
 vals=[P(t.data_ptr()) for t in (a,b,x,target)]
 vals += [C.c_int(v) for v in (n,k,a.shape[1],b.shape[1]*4,m['group_size'],mode)]
 vals += [C.c_float(m.get('tensor_scale',1)),C.c_int(len(x))]
 args=(P*len(vals))(*(C.addressof(t) for t in vals))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],batch_func,(n+3)//4,1,1,128,1,1,0,
     P(torch.cuda.current_stream().cuda_stream),args,None)
 return target

panelmod,panelfun=P(),P()
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(panelmod),verified_kernel('spx_unpack_3bit_panel.cubin'))
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(panelfun),panelmod,b'spx_unpack_3bit_panel')
def stage3(d,m):
 n,k=m['shape']; a,b=d['words'],d['scales']
 y=torch.empty((n,k),device=a.device,dtype=torch.bfloat16)
 v=[P(t.data_ptr()) for t in (a,b,y)]+[C.c_int(i) for i in (n,k,a.shape[1],2*b.shape[1],m['group_size'],int(m['encoding']!='INT3'))]
 par=(P*len(v))(*(C.addressof(t) for t in v))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],panelfun,(k+255)//256,n,1,128,1,1,0,P(torch.cuda.current_stream().cuda_stream),par,None)
 return y
panel4mod,panel4fun=P(),P()
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(panel4mod),verified_kernel('spx_unpack_fp4_panel.cubin'))
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(panel4fun),panel4mod,b'spx_unpack_fp4_panel')
def stage4(d,m):
 n,k=m['shape']; a,b=d['words'],d['scales']
 y=torch.empty((n,k),device=a.device,dtype=torch.bfloat16)
 v=[P(t.data_ptr()) for t in (a,b,y)]+[C.c_int(i) for i in (n,k,a.shape[1],4*b.shape[1],m['group_size'],int(m['encoding']=='NVFP4'))]+[C.c_float(m.get('tensor_scale',1.0))]
 par=(P*len(v))(*(C.addressof(t) for t in v))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],panel4fun,(k+255)//256,n,1,128,1,1,0,P(torch.cuda.current_stream().cuda_stream),par,None)
 return y
def blocked(sc):
 r,k=sc.shape
 rr=(r+127)//128;kk=(k+3)//4
 x=F.pad(sc.view(torch.uint8),(0,kk*4-k,0,rr*128-r))
 return x.reshape(rr,4,32,kk,4).permute(0,3,2,1,4).contiguous().view(-1).view(torch.float8_e4m3fn)
def fp4_bits(x):
 a=x.abs()
 idx=sum(((a>t) if j%2==0 else (a>=t)).to(torch.uint8) for j,t in enumerate((.25,.75,1.25,1.75,2.5,3.5,5.)))
 idx|=(torch.signbit(x).to(torch.uint8)<<3)
 return (idx[:,0::2]|(idx[:,1::2]<<4)).contiguous().view(torch.float4_e2m1fn_x2)
def a_pack(x):
 g=x.float().reshape(len(x),-1,32)
 sf=torch.exp2((g.abs().amax(-1)/6).clamp_min(2.**-9).log2().ceil()).clamp_max(256)
 return fp4_bits((g/sf[...,None]).flatten(1)),blocked(sf.repeat_interleave(2,-1).to(torch.float8_e4m3fn)),sf
def pack_weight(d,m):
 n,k=m['shape'];w=deq_lang(d,m)
 raw=d['scales'].view(torch.uint8).reshape(n//8,k//128,8,4)
 e=raw.permute(0,2,1,3).reshape(n,k//32).int()
 power=int(e.max())-8
 scale=torch.exp2((e-power).float()); nv=scale.to(torch.float8_e4m3fn)
 effective=torch.ldexp(torch.ones((),dtype=torch.float32,device='cuda'),torch.tensor(power-127,device='cuda',dtype=torch.int32))
 kbits=fp4_bits((w.float().reshape(n,-1,32)/torch.exp2((e-127).float())[...,None]).flatten(1))
 return kbits,blocked(nv.repeat_interleave(2,-1).contiguous()),float(effective),[int(e.min()),int(e.max())]
nvmod,nvfunc=P(),P()
drv('cuModuleLoadData',[C.POINTER(P),C.c_char_p],C.byref(nvmod),verified_kernel('spx_nv4_pack32.cubin'))
drv('cuModuleGetFunction',[C.POINTER(P),P,C.c_char_p],C.byref(nvfunc),nvmod,b'spx_nv4_pack32')
def a_native(x):
 r,k=x.shape
 y=torch.empty((r,k//2),dtype=torch.uint8,device=x.device)
 sc=torch.zeros((((r+127)//128)*128*((k//16+3)//4)*4,),dtype=torch.uint8,device=x.device)
 vals=[P(x.data_ptr()),P(y.data_ptr()),P(sc.data_ptr()),C.c_int(r),C.c_int(r),C.c_int(k)]
 args=(P*6)(*(C.addressof(v) for v in vals))
 drv('cuLaunchKernel',[P,*([U]*7),P,C.POINTER(P),P],nvfunc,(r*(k//32)+3)//4,1,1,128,1,1,0,
     P(torch.cuda.current_stream().cuda_stream),args,None)
 return y.view(torch.float4_e2m1fn_x2),sc.view(torch.float8_e4m3fn)
def fwd(x,w):
 a,sa=a_native(x)
 b,sb,gain,_=w
 return (torch._scaled_mm(a,b.t(),sa,sb,out_dtype=torch.bfloat16,use_fast_accum=False)*gain)

@lru_cache(maxsize=None)
def w3_cublas_resident(name):
 d,m=packed.__wrapped__(name)
 return pack_weight(d,m)

def plin(v,name):
 if len(v)>=64 and manifest[name]['encoding'] in ('MXFP4','NVFP4'):
  d,m=load(name)
  return F.linear(v,stage4(d,m))
 if len(v)>=64 and manifest[name]['encoding'] in ('INT3','NF3_32','NF3_64'):
  d,m=load(name)
  return F.linear(v,stage3(d,m))
 if manifest[name]['encoding']=='MXFP4_W3':
  return fwd(v.contiguous(),w3_cublas_resident(name))
 if 2<=len(v)<=4 and manifest[name]['encoding'] in ('INT3','NF3_32','NF3_64','MXFP4','NVFP4'):
  d,m=load(name)
  return batch_native(v.contiguous(),d,m)
 if v.shape[0]==1 and manifest[name]['encoding'] in ('INT3','NF3_32','NF3_64','MXFP4','NVFP4'):
  d,m=load(name)
  return native(v.contiguous(),d,m)[None]
 return F.linear(v,weight(name))

import numpy as np
def finish_table(grammar, eos, budget):
 table=grammar.transitions
 terminal=int(grammar.token_to_column[eos])
 assert terminal>=0
 allowed=table>=0
 good=np.zeros((budget+1,table.shape[0]),dtype=np.bool_)
 for allowance in range(1,budget+1):
  good[allowance]=allowed[:,terminal] | (allowed & good[allowance-1,np.maximum(table,0)]).any(axis=1)
 return good,terminal
ready=None
remaining=[65]
def score_in_state(x,grammar,state):
 if state==grammar.initial_state:
  ids=[248077] # same action-only opening policy as the SDK
 else:
  global ready
  if ready is None: ready=finish_table(grammar,248046,65)
  available,eos=ready
  edges=grammar.transitions[state]
  choices=(edges>=0)&available[remaining[0]-1,np.maximum(edges,0)]
  choices[eos]=edges[eos]>=0
  ids=grammar.token_ids[choices].tolist()
 if not ids: raise RuntimeError('empty grammar state')
 x=rms(x[-1:],weight(stm+'norm.weight'))
 d,m=load('lm_head.weight',ids)
 m=dict(m,shape=[len(ids),m['shape'][1]])
 return ids[int(native(x,d,m).float().argmax())]


token=Tokenizer.from_file(str(model/'tokenizer.json'))
class Wrap:
 backend_tokenizer=token
 all_special_ids=[i for i,a in token.get_added_tokens_decoder().items() if a.special]
 def encode(self,s,add_special_tokens=False):return token.encode(s,add_special_tokens=add_special_tokens).ids
grammar=build_from_tokenizer(Wrap(),vocab_size=248320)

@torch.inference_mode()
def run(repetition):
 speculation=True
 remaining[0]=65
 c=args.output
 c.mkdir(parents=True,exist_ok=True)
 t=time.perf_counter()
 state=grammar.initial_state
 request=make_frame_input(token,system='',prompt=args.prompt_file.read_text(encoding='utf-8-sig').rstrip(),patch_rows=44,patch_columns=80,max_tokens=131072,output_reserve=65)
 ids=torch.tensor(request.token_ids,device='cuda')
 pos=torch.tensor(request.position_ids,device='cuda')
 ia=ids.eq(248056)
 base=torch.cuda.memory_allocated()
 torch.cuda.reset_peak_memory_stats()
 vision_started=time.perf_counter()
 vi=true_vision(args.image)
 torch.cuda.synchronize()
 vis_ms=(time.perf_counter()-vision_started)*1000
 x=torch.empty((ids.numel(),4096),dtype=torch.bfloat16,device='cuda')
 assert vi.shape==x[ia].shape
 u,inv=torch.unique(ids[~ia],sorted=True,return_inverse=True)
 x[~ia]=weight(stm+'embed_tokens.weight',u.tolist())[inv]
 x[ia]=vi
 torch.cuda.synchronize()
 embed_ms=(time.perf_counter()-t)*1000-vis_ms
 states=[]
 for i in range(32):
  x,layer_cache=block(x,pos,i);states.append(layer_cache)
 pick=score_in_state(x,grammar,state)
 torch.cuda.synchronize()
 prefill=(time.perf_counter()-t)*1000
 nextpos=int(pos[:,-1].max())+1
 ids_out=[]
 ms=[]
 records=[]
 forward_count=0
 eos_token=248046
 def advance(tokens, old_states, offset):
  nonlocal forward_count
  forward_count+=1
  z=weight(stm+'embed_tokens.weight',tokens)
  pp=torch.arange(offset,offset+len(tokens),device='cuda',dtype=pos.dtype).repeat(3,1)
  fresh=[]
  for layer in range(32):
   z,after=block(z,pp,layer,old_states[layer])
   fresh.append(after)
  return z,fresh
 def allowed(st, tok, budget):
  if tok==eos_token or budget<1: return False
  ci=int(grammar.token_to_column[tok])
  if ci<0:return False
  nxt=int(grammar.transitions[st,ci])
  return nxt>=0 and bool(ready[0][budget-1,nxt])
 while len(ids_out)<65:
  if pick==eos_token:
   ids_out.append(pick)
   break
  step=time.perf_counter()
  plan=[pick]
  st=grammar.next_state(state,pick)
  if st<0: raise RuntimeError('illegal known token')
  states_after_token=[st]
  # Fixed, safe, no fixture input: use repetition of known token only if DFA can still terminate.
  if speculation and ready is not None and ids_out and ids_out[-1]==pick:
   while len(plan)<4 and allowed(st,pick,65-len(ids_out)-len(plan)):
    plan.append(pick)
    st=grammar.next_state(st,pick)
    states_after_token.append(st)
  hidden,candidate=advance(plan,states,nextpos)
  accepted=len(plan)
  for j in range(len(plan)-1):
   remaining[0]=65-len(ids_out)-j-1
   target=score_in_state(hidden[j:j+1],grammar,states_after_token[j])
   if target!=plan[j+1]:
    accepted=j+1
    break
  if accepted!=len(plan):
   hidden,candidate=advance(plan[:accepted],states,nextpos)
  remaining[0]=65-len(ids_out)-accepted
  if remaining[0]<1:raise RuntimeError('grammar exhausted without EOS')
  state=states_after_token[accepted-1]
  pick=score_in_state(hidden[-1:],grammar,state)
  nextpos+=accepted
  ids_out.extend(plan[:accepted])
  states=candidate
  del candidate
  torch.cuda.synchronize()
  ms.append((time.perf_counter()-step)*1000)
  records.append((len(plan),accepted))
 raw_own=token.decode(ids_out,skip_special_tokens=False)
 try:
  parse_output(raw_own.removesuffix("<|im_end|>"))
  valid=True
 except ValueError:
  valid=False
 obj={'valid_action':valid,'mode': 'standalone one-frame action replay; actions are not executed','prompt_tokens':ids.numel(),'greedy_tokens':ids_out,'greedy_decoded':token.decode(ids_out,skip_special_tokens=False),'cold_prefill_and_vision_ms':prefill,'cached_decode_ms':ms,'torch_baseline_bytes':base,'torch_peak_bytes':torch.cuda.max_memory_allocated()}
 obj.update(vision_ms=vis_ms,input_and_embedding_ms=embed_ms,process_setup_ms=process_setup_ms)
 obj.update(batch_attempts=records,forward_count=forward_count,speculation=speculation)
 obj.update(repetition=repetition,wall_ms=(time.perf_counter()-t)*1000,resident_after_bytes=torch.cuda.memory_allocated(),allocator_peak_reserved_bytes=torch.cuda.max_memory_reserved())
 (c/f'replay-{repetition:02}.json').write_text(json.dumps(obj,indent=2,ensure_ascii=True),encoding='utf-8')
 print(json.dumps(obj),flush=True)
process_setup_ms=(time.perf_counter()-process_started)*1000
for i in range(args.repeat):run(i)