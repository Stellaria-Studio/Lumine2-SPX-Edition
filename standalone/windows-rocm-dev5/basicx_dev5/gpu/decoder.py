"""Experimental Qwen3.5 single-sequence replay over application-owned tensors.

Owning the workspaces is important. We finish the SDK's calls before handing
off, take independent recurrent and KV snapshots, and only read public
PyTorch model parameters for the duration of the enclosing session.
"""
from dataclasses import replace
import torch
import torch.nn.functional as F
from spx_weights import SPXWeights
from owned_ops import Kernels

LANG='model.language_model.'
BF=torch.bfloat16

def norm(x,w):
    a=x.float()
    z=a*torch.rsqrt(a.square().mean(-1,keepdim=True)+1e-6)
    return (z*(1+w.float())).to(BF)

def unit(x):
    # SDK normalizes in model dtype, before packing FP32 delta arguments.
    return (x*torch.rsqrt(x.square().sum(-1,keepdim=True)+1e-6)).float()

def rotate(x,cos,sin):
    # All three positions advance equally after the image.
    a,b=x[...,:32],x[...,32:64]
    r=torch.cat((-b,a),dim=-1)
    return torch.cat((x[...,:64]*cos+r*sin,x[...,64:]),dim=-1)

def weights_of(graph,pack):
    values=dict(graph.model.named_parameters())
    buffers=dict(graph.model.named_buffers())
    weights={}
    for name,meta in SPXWeights(pack).metadata.items():
        if not name.startswith((LANG,'lm_head.')):continue
        if meta.codec=='BF16':
            w=values.get(name,buffers.get(name))
            if w is None or tuple(w.shape)!=meta.shape or w.dtype!=BF or not w.is_cuda:
                raise RuntimeError(f'BF16 layout mismatch {name}')
            weights[name]=w
        else:
            stem=name.removesuffix('.weight')
            w,s=buffers[stem+'.words'],buffers[stem+'.scales']
            if not (w.is_cuda and s.is_cuda and w.dtype==s.dtype==torch.int32 and
                    w.nbytes+s.nbytes==meta.nbytes and w.shape[0]==s.shape[0]==meta.shape[0]):
                raise RuntimeError(f'Packed layout mismatch {name}')
            weights[name]=replace(meta,words=w,scales=s)
    return weights

class Decoder:
    def __init__(self,graph,pack,digest):
        self.kernel=Kernels(digest)
        self.silu=None
        if self.kernel.direct&128:
            self.silu=F.silu(torch.arange(65536,dtype=torch.int32,device='cuda').short().view(BF))
        self.w=weights_of(graph,pack)
        self.kernel_graph=None
        self.stream=torch.cuda.Stream()
        self.h=torch.empty((1,4096),device='cuda',dtype=BF)
        self.conv={}
        self.rec={}
        self.kv=[]
        self.tables=[]
        self.head_norm=False
        for bank in graph.banks:
            self.kv.append([torch.empty_like(k) for k in bank.roots])
            self.tables.append(torch.empty(1+bank.addressing.table.numel(),dtype=torch.int32,device='cuda'))
        self.pos=torch.zeros(1,dtype=torch.long,device='cuda')
        self.cursor=torch.zeros(1,dtype=torch.long,device='cuda')
        self.generated=torch.zeros(64,dtype=torch.long,device='cuda')
        inv=graph.language.rotary_emb.inv_freq.float()
        theta=torch.arange(4096,device='cuda').float()[:,None]*inv[None,:]
        row=torch.cat((theta,theta),-1)
        self.cos,self.sin=row.cos().to(BF),row.sin().to(BF)
        self.lookahead=False
        self.tail=None
        self.tail_stats=None
        self.reset_state(graph)

    def reset_state(self,graph):
        snapshot=graph.checkpoint()
        assert len(snapshot[3])==32 and len(graph.banks)==8
        for i,state in enumerate(snapshot[3]):
            conv,rec=state.conv_states,state.recurrent_states
            if conv is None: continue
            if i not in self.conv:
                self.conv[i]=conv.contiguous().clone()
                self.rec[i]=rec.contiguous().clone()
            else:
                self.conv[i].copy_(conv)
                self.rec[i].copy_(rec)
        for bank,kv,t in zip(graph.banks,self.kv,self.tables):
            assert bank.length==graph.position and bank.length+56<=4096
            for d,s in zip(kv,bank.roots): d.copy_(s)
            t[1:].copy_(bank.addressing.table)
            t[:1].fill_(graph.position)
        self.pos.fill_(graph.rope_position)
        self.cursor.zero_()

    def restore(self,graph,h):
        self.reset_state(graph)
        if h is None:
            self.h.zero_()
            # The first warm-up step reads the token at cursor zero.
            self.generated[:1].zero_()
        else:
            self.h.copy_(h.reshape(1,4096))

    def linear(self,x,stem,packed=None):
        w=self.w[stem+'.weight']
        if isinstance(w,torch.Tensor):
            if x.shape[0] in (6,8):
                return torch.cat([F.linear(row,w) for row in x.split(1)])
            return F.linear(x,w)
        if x.shape[0]>=64 and w.codec!='MXFP4_W3' and self.kernel.direct & (1 if '.mlp.' in stem else 2):
            return self.kernel.direct_projection(x,w,packed=packed)
        return self.kernel.projection(x,w).to(BF)

    def shared_input(self,x):
        if self.kernel.direct&514==514 and x.shape[0]>=64:
            return self.kernel.pack_activation(x)
        return None

    def rms(self,x,w):
        if self.kernel.direct&8 and (x.shape[0] in (1,6,8) or x.shape[0]>=16):
            return self.kernel.rms(x,w)
        return norm(x,w)

    def mlp(self,x,s):
        if x.shape[0]>=64 and self.kernel.direct&1:
            packed=self.kernel.pack_activation(x)
            gate=self.kernel.direct_projection(x,self.w[s+'gate_proj.weight'],packed=packed)
            up=self.kernel.direct_projection(x,self.w[s+'up_proj.weight'],packed=packed)
            down=self.w[s+'down_proj.weight']
            if self.silu is not None and down.codec!='MXFP4_W3':
                m,k=gate.shape
                packed=torch.empty((((m+15)//16)*16,k),dtype=torch.float16,device=x.device)
                self.kernel.submit(19,(m,k),packed,gate,up,self.silu)
                self.kernel.stage_bytes+=gate.nbytes
                return self.kernel.direct_projection(gate,down,packed=packed)
            gate=F.silu(gate)
        else:
            gate=F.silu(self.linear(x,s+'gate_proj'))
            up=self.linear(x,s+'up_proj')
        return self.linear(gate*up,s+'down_proj')

    def gdn(self,x,i,s,initial=None,commit=True):
        w=self.w
        m=x.shape[0]
        packed=self.shared_input(x)
        qkv=self.linear(x,s+'in_proj_qkv',packed)
        z=self.linear(x,s+'in_proj_z',packed).view(-1,128)
        a=self.linear(x,s+'in_proj_a')
        b=self.linear(x,s+'in_proj_b')
        conv=self.conv[i]
        previous=self.rec[i] if initial is None else initial[1]
        source=conv if initial is None else initial[0]
        weight=w[s+'conv1d.weight']
        if self.kernel.units&128:
            filtered=self.kernel.submit(12,(m,8192),torch.empty_like(qkv),qkv,source,weight,self.silu)
            if commit:
                last=qkv[-4:] if m>=4 else torch.cat([source[0,:,m:].T,qkv],dim=0)
                conv[0].copy_(last.T)
        else:
            new=torch.cat([source[0,:,1:].T,qkv],dim=0)
            if commit:conv[0].copy_(new[-4:].T)
            coeff=weight[:,0]
            filtered=torch.zeros((m,8192),device='cuda',dtype=torch.float32)
            for j in range(4):
                filtered.addcmul_(new[j:j+m].float(),coeff[:,j].float())
        if self.silu is None or not self.kernel.units&128:
            filtered=F.silu(filtered.to(BF))
        beta=b.sigmoid()
        decay=-w[s+'A_log'].float().exp()*F.softplus(a.float()+w[s+'dt_bias'])
        if self.kernel.direct&16:
            q,k,vb=self.kernel.qkv(filtered,beta,decay)
        else:
            q,k,v=filtered.split([2048,2048,4096],dim=-1)
            q=unit(q.view(m,16,128))
            k=unit(k.view(m,16,128))
            vb=torch.cat([v.view(m,32,128).float(),beta.float().unsqueeze(-1),decay.unsqueeze(-1)],-1)
        out,state=self.kernel.delta(q,k,vb,previous)
        if commit:self.rec[i].copy_(state)
        if self.kernel.direct&32:
            y=self.kernel.gated(out,w[s+'norm.weight'],F.silu(z.float()))
            return self.linear(y,s+'out_proj')
        y=out.to(BF).float()
        y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)
        y=y.to(BF)*w[s+'norm.weight']
        y=(y*F.silu(z.float())).to(BF)
        return self.linear(y.view(m,4096),s+'out_proj')

    def attention(self,x,i,s,cos,sin):
        q,gate=self.linear(x,s+'q_proj').view(16,512).chunk(2,-1)
        k=self.linear(x,s+'k_proj').view(4,256)
        v=self.linear(x,s+'v_proj').view(4,256)
        q=rotate(norm(q,self.w[s+'q_norm.weight']),cos,sin)
        k=rotate(norm(k,self.w[s+'k_norm.weight']),cos,sin)
        a=self.kernel.attention(q.float(),k.float(),v.float(),self.kv[i],self.tables[i])
        self.tables[i][:1].add_(1)
        a=a.to(BF)*gate.sigmoid()
        return self.linear(a.view(1,4096),s+'o_proj')

    def head(self):
        h=norm(self.h,self.w[LANG+'norm.weight']) if self.head_norm else self.h
        logits=self.kernel.projection(h,self.w['lm_head.weight'])
        return logits.to(BF).argmax(-1)

    def step(self):
        if self.lookahead:
            token=self.generated.index_select(0,self.cursor)
        else:
            token=self.head()
            self.generated.index_copy_(0,self.cursor,token)
        self.cursor.add_(1)
        x=self.kernel.projection(token,self.w[LANG+'embed_tokens.weight'],True).to(BF)
        cos=self.cos.index_select(0,self.pos)
        sin=self.sin.index_select(0,self.pos)
        self.pos.add_(1)
        for i in range(32):
            base=LANG+f'layers.{i}.'
            residual=self.rms(x,self.w[base+'input_layernorm.weight'])
            if i%4==3:
                x=x+self.attention(residual,i//4,base+'self_attn.',cos,sin)
            else:
                x=x+self.gdn(residual,i,base+'linear_attn.')
            residual=self.rms(x,self.w[base+'post_attention_layernorm.weight'])
            mlp=base+'mlp.'
            gate=F.silu(self.linear(residual,mlp+'gate_proj'))
            up=self.linear(residual,mlp+'up_proj')
            x=x+self.linear(gate*up,mlp+'down_proj')
        self.h.copy_(x if self.head_norm else self.rms(x,self.w[LANG+'norm.weight']))
        if self.lookahead:
            self.generated.index_copy_(0,self.cursor,self.head())

    def diagnose(self,graph,h,record):
        self.restore(graph,h)
        normed=self.h.float().square().mean().sqrt()
        raw=self.head()
        self.head_norm=True
        scaled=self.head()
        self.head_norm=False
        record('head',raw=raw.item(),scaled=scaled.item(),rms=normed.item())
        initial=graph.position
        self.step()
        nxt=self.head()
        torch.cuda.synchronize()
        record('step',first=int(self.generated[0]),next=nxt.item(),pos=initial)
        from observe import Observe
        with Observe() as observer:
            token,stats=graph.greedy(h,1,hops=0)
        observer.save()
        check=graph.checkpoint()[3]
        vals=[]
        def compare(a,b):
            a,b=a.float(),b.float()
            return torch.stack(((a!=b).float().sum(),(a-b).norm()/b.norm().clamp_min(1e-9), (a-b).abs().max()))
        for i in self.conv:
            vals.append(compare(self.conv[i],check[i].conv_states))
            vals.append(compare(self.rec[i],check[i].recurrent_states))
        for i,bank in enumerate(graph.banks):
            slot=bank.addressing.table[initial//32].item()*32+initial%32
            for mine,ref in zip(self.kv[i],bank.roots):
                vals.append(compare(mine.view(BF).view(-1,1024)[slot],ref.view(BF).view(-1,1024)[slot]))
        record('compare',sdk=token[0].tolist(),stats=torch.stack(vals).tolist())

    def warm(self,graph,h,do_capture):
        parent=torch.cuda.current_stream()
        self.stream.wait_stream(parent)
        with torch.cuda.stream(self.stream):
            self.restore(graph,h)
            self.step()
            self.step()
            self.stream.synchronize()
            if do_capture:
                self.restore(graph,h)
                self.stream.synchronize()
                captured=torch.cuda.CUDAGraph()
                with torch.cuda.graph(captured,stream=self.stream):
                    self.step()
                self.kernel_graph=captured
        parent.wait_stream(self.stream)

    def predict(self,graph,h,stop,mode,separator=None,wheel=None):
        capture='graph' in mode
        if capture and not self.kernel_graph:
            self.warm(graph,h,True)
        if graph is not None:
            self.restore(graph,h)
        output=[]
        self.tail_stats=None
        if self.lookahead:
            # The prefill already produced h for the first token. Finish
            # on the first EOS without a redundant pass over the model.
            self.generated[:1].copy_(self.head())
            read=0
            group=1 if 'single' in mode else 4
            while read<56:
                n=min(56-read,group if read else 1)
                if read:
                    for _ in range(n):
                        self.kernel_graph.replay()
                ids=self.generated[read:read+n].tolist()
                read+=n
                if stop in ids:
                    output.extend(ids[:ids.index(stop)+1])
                    break
                output.extend(ids)
                if separator is None or self.tail_stats is not None:continue
                if wheel is None:
                    match=ids[-1]==separator
                    proposal=[separator]*5
                else:
                    space,negative,zero=wheel
                    match=ids[-1]==space and sum(i in (space,negative) for i in output)==2
                    proposal=[zero]+[separator]*6
                if read+len(proposal)+1<=56 and (match or 'reject' in mode):
                    from suffix import Suffix
                    if self.tail is None or self.tail.proposal!=proposal:
                        if self.tail is not None:self.tail.close()
                        self.tail=Suffix(self,proposal)
                    extra,self.tail_stats=self.tail.verify(stop,'check' in mode)
                    if extra:
                        output.extend(extra)
                        return output,read+len(extra)
            return output,read
        # Data on the stream decide the next input, including across replay
        # boundaries. Read only a small group of proposed output IDs each time.
        group=1 if 'single' in mode else 4
        for begin in range(0,56,group):
            for _ in range(group):
                if capture:
                    self.kernel_graph.replay()
                else:
                    self.step()
            ids=self.generated[begin:begin+group].tolist()
            if stop in ids:
                output.extend(ids[:ids.index(stop)+1])
                break
            output.extend(ids)
        return output,begin+group
