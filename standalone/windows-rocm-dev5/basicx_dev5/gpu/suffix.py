"""Parallel full-vocabulary checks of a possible run of repeated tokens.

Only a verified completion is usable. In particular, rejecting a guess does
not advance the autoregressive cursor. We can write new KV slots beyond
the cursor because serial decoding always overwrites them before reading.
"""
import torch
from decoder import LANG,BF,norm,rotate


class Suffix:
    def __init__(self,d,proposal):
        self.d=d
        self.proposal=proposal
        self.n=len(proposal)+1
        assert self.n in (6,8)
        self.draft=torch.tensor(proposal,device='cuda',dtype=torch.long)
        self.steps=torch.arange(self.n,device='cuda',dtype=torch.long)
        self.steps32=self.steps.int()
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.forward()
        self.stream.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.hidden,self.logits,self.ids=self.forward()

    def attention(self,x,i,s,cos,sin):
        d=self.d
        q,gate=d.linear(x,s+'q_proj').view(self.n,16,512).chunk(2,-1)
        k=d.linear(x,s+'k_proj').view(self.n,4,256)
        v=d.linear(x,s+'v_proj').view(self.n,4,256)
        q=rotate(norm(q,d.w[s+'q_norm.weight']),cos,sin)
        # Preserve ATen's reduction width for the four KV heads of each row.
        k=rotate(torch.stack([norm(row,d.w[s+'k_norm.weight']) for row in k.unbind()]),cos,sin)
        t=d.tables[i]
        table=torch.cat((self.steps32+t[:1],t[1:]))
        a=d.kernel.attention(q.float(),k.float(),v.float(),d.kv[i],table)
        return d.linear((a.to(BF)*gate.sigmoid()).view(self.n,4096),s+'o_proj')

    def forward(self):
        d=self.d
        tokens=torch.cat((d.generated.index_select(0,d.cursor),self.draft))
        x=d.kernel.projection(tokens,d.w[LANG+'embed_tokens.weight'],True).to(BF)
        pos=d.pos+self.steps
        cos=d.cos.index_select(0,pos).unsqueeze(1)
        sin=d.sin.index_select(0,pos).unsqueeze(1)
        for i in range(32):
            base=LANG+f'layers.{i}.'
            z=d.rms(x,d.w[base+'input_layernorm.weight'])
            if i%4==3:
                x=x+self.attention(z,i//4,base+'self_attn.',cos,sin)
            else:
                x=x+d.gdn(z,i,base+'linear_attn.',commit=False)
            z=d.rms(x,d.w[base+'post_attention_layernorm.weight'])
            x=x+d.mlp(z,base+'mlp.')
        h=d.rms(x,d.w[LANG+'norm.weight'])
        scores=d.kernel.projection(h,d.w['lm_head.weight']).to(BF)
        return h,scores,scores.argmax(-1)

    def verify(self,stop,diagnose):
        self.graph.replay()
        ids=self.ids.tolist()
        stats=dict(scored=len(ids),accepted=0)
        # Row j was evaluated conditional on j preceding guesses. At the
        # first disagreement none of the subsequent rows is valid.
        for i,token in enumerate(ids):
            if token==stop:
                stats['accepted']=i+1
                if diagnose:self.audit(i+1,stats)
                return ids[:i+1],stats
            if i>=len(self.proposal) or token!=self.proposal[i]:break
        return [],stats

    def audit(self,n,stats):
        # Only after a completion. Replay the entire accepted segment from
        # the real state to check hidden states and all vocabulary scores.
        d=self.d
        deltas=[]
        for i in range(n):
            d.kernel_graph.replay()
            scores=d.kernel.projection(d.h,d.w['lm_head.weight']).to(BF)
            deltas.append(torch.stack(((scores.view(torch.int16)!=self.logits[i].view(torch.int16)).sum(),
                                       (d.h.view(torch.int16)!=self.hidden[i].view(torch.int16)).sum())))
        diffs=torch.stack(deltas).sum(0).tolist()
        stats.update(score_changes=diffs[0],hidden_changes=diffs[1],scores=n*self.logits.shape[-1])
        if any(diffs):raise ValueError(f'Parallel decoder does not match single steps: {stats}')

    def close(self):
        self.graph.reset()
