"""One fixed instruction and one fixed grid. New pixels are encoded on every replay."""
import torch
import torch.nn.functional as F
from decoder import LANG,BF,norm,rotate,Decoder


class Frame:
    def __init__(self,graph,pack,digest,batch,vision=True,pad80=False):
        self.decode=d=Decoder(graph,pack,digest)
        d.lookahead=True
        self.prefix=graph.position
        self.layout=layout=graph.prepare_observation_layout(batch)
        self.rows=m=batch.input_ids.numel()
        self.length=self.prefix+m
        if self.length+56>4096 or self.prefix%32 or m<4:
            raise ValueError('This replay requires a page-aligned prefix and a complete suffix')
        self.rope=graph.rope_position+layout.rope_span
        self.input=d.kernel.projection(batch.input_ids,d.w[LANG+'embed_tokens.weight'],True).to(BF)
        self.vision=None
        if vision:
            from vision_owned import OwnedVision
            self.vision=OwnedVision(graph,pack,digest,batch.image_grid_thw,pad80=pad80)
        cos,sin=graph.language.rotary_emb(self.input,layout.positions+graph.rope_position)
        self.cos=cos.view(m,1,64)
        self.sin=sin.view(m,1,64)
        self.starts={i:(c.clone(),d.rec[i].clone()) for i,c in d.conv.items()}
        self.slots=[]
        prefix=torch.arange(self.prefix,self.length,device='cuda',dtype=torch.int32)
        for tab in d.tables:
            self.slots.append(torch.cat((prefix,tab[1:])))
        self.graph=None
        self.joined=bool(vision and d.kernel.direct&32768)
        self.timestamps=None
        self.stream=torch.cuda.Stream()

    def attention(self,x,i,s):
        d=self.decode
        table=self.slots[i]
        dst=d.kv[i]
        cap=dst[0].numel()*2//1024
        m=self.rows
        packed=d.shared_input(x)
        k=rotate(norm(d.linear(x,s+'k_proj',packed).view(m,4,256),d.w[s+'k_norm.weight']),self.cos,self.sin)
        v=d.linear(x,s+'v_proj',packed)
        for t,root in zip((k,v),dst):
            d.kernel.submit(7,(m,4,256,0,cap,1,32,2),root,t.float(),table)
        last=i==7
        if last:
            x=x[-1:]
        q,gate=d.linear(x,s+'q_proj',None if last else packed).view(-1,16,512).chunk(2,-1)
        q=norm(q,d.w[s+'q_norm.weight'])
        if last:
            q=rotate(q,self.cos[-1:],self.sin[-1:])
            end=((self.length+255)//256)*256
            parts=torch.empty(16*(end//256)*258,device='cuda',dtype=torch.float32)
            d.kernel.submit(8,(1,16,256,4,end,1,32,34),parts,q.float(),dst[0],dst[1],table[m-1:],1./16)
            a=d.kernel.submit(10,(1,16,256,4,end,1,32,0),torch.empty_like(q,dtype=torch.float32),parts)
        else:
            q=rotate(q,self.cos,self.sin).float()
            # The physical map is shared with stores. Retain its full capacity in case
            # a short logical prefix spans high physical pages.
            a=d.kernel.submit(9,(m,16,256,4,cap,1,32,34),torch.empty_like(q),q,dst[0],dst[1],table,1./16)
        return d.linear((a.to(BF)*gate.sigmoid()).view(-1,4096),s+'o_proj')

    def forward(self):
        d=self.decode
        if self.joined:
            visual=self.vision._forward(self.vision.pixels)
            self.input.index_copy_(0,self.layout.image_rows,visual)
        x=self.input
        for i in range(32):
            base=LANG+f'layers.{i}.'
            z=d.rms(x,d.w[base+'input_layernorm.weight'])
            if i%4==3:
                y=self.attention(z,i//4,base+'self_attn.')
                x=(x[-1:] if i==31 else x)+y
            else:
                x=x+d.gdn(z,i,base+'linear_attn.',self.starts[i])
            z=d.rms(x,d.w[base+'post_attention_layernorm.weight'])
            mlp=base+'mlp.'
            x=x+d.mlp(z,mlp)
        d.h.copy_(d.rms(x,d.w[LANG+'norm.weight']))
        for tab in d.tables:
            tab[:1].fill_(self.length)
        d.pos.fill_(self.rope)
        d.cursor.zero_()

    def run(self,graph,batch,capture=True,profile=False):
        d=self.decode
        if capture and d.kernel_graph is None:
            d.warm(graph,None,True)
        if profile:
            if self.timestamps is None:
                self.timestamps=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            self.timestamps[0].record()
        if self.joined:
            self.vision._stage(batch.pixel_values)
        elif self.vision is not None:
            visual=self.vision(batch.pixel_values) if capture else self.vision.eager(batch.pixel_values)
            self.input.index_copy_(0,self.layout.image_rows,visual)
        else:
            x,_=graph.embed(batch)
            self.input.copy_(x.view_as(self.input))
        if profile:
            self.timestamps[1].record()
        if not capture:
            self.forward()
            return
        if self.graph is None:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self.forward()
            self.stream.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=self.stream):
                self.forward()
        self.graph.replay()
        if profile:
            self.timestamps[2].record()

    def profile(self):
        if self.timestamps is None: return None
        a,b,c=self.timestamps
        if self.joined:return dict(joined=round(a.elapsed_time(c),3))
        return dict(vision=round(a.elapsed_time(b),3),language=round(b.elapsed_time(c),3))

    def direct_stats(self):
        # Each graph is executed once eagerly and once during construction.
        kernels={'text':self.decode.kernel,'vision':self.vision.kernel}
        return {k:dict(projections=v.projections//2,fp32_io_avoided=v.trim_bytes//2,
                       tiled_input=v.stage_bytes//2,reorders=v.reorders//2,
                       largest_reorder=v.reorder_peak,extra_reorder_io=v.reorder_io//2,
                       cached_scale_bytes=v.shuffled_bytes)
                for k,v in kernels.items()}

    def compare(self,graph,h):
        assert graph.position==self.length and graph.rope_position==self.rope
        d=self.decode
        states=graph.checkpoint()[3]
        errors=[]
        def add(a,b):
            a,b=a.float().reshape(-1),b.float().reshape(-1)
            errors.append(torch.stack(((a!=b).float().sum(),(a-b).norm()/b.norm().clamp_min(1e-12),(a-b).abs().max())))
        add(d.h,h)
        for i in d.conv:
            add(d.conv[i],states[i].conv_states)
            add(d.rec[i],states[i].recurrent_states)
        for i,bank in enumerate(graph.banks):
            slots=self.slots[i]
            rows=slots[:self.rows].long()
            def gather(x,tab):
                loc=tab[rows//32].long()*32+rows%32
                return x.view(BF).view(-1,1024).index_select(0,loc)
            for mine,ref in zip(d.kv[i],bank.roots):
                add(gather(mine,slots[self.rows:]),gather(ref,bank.addressing.table))
        return torch.stack(errors).tolist()

    def close(self):
        torch.cuda.current_stream().synchronize()
        if self.graph is not None:
            self.graph.reset()
        if self.vision is not None:
            self.vision.close()
        if self.decode.kernel_graph is not None:
            self.decode.kernel_graph.reset()
        if self.decode.tail is not None:
            self.decode.tail.close()
            self.decode.tail=None
