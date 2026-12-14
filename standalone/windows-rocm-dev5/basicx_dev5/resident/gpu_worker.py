"""One dev5 session per submitted objective, fresh vision state for every frame."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
import io
import json
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "spx_b2"))
import fast_runtime as rt

WORKER_START = perf_counter()
sys.stdout = sys.stderr
sys.path[:0] = [str(rt.PLATFORM / "model"), str(HERE), str(HERE.parent / "gpu")]
import torch
import lumine2_product.developer as dev
from PIL import Image
from transformers import AutoProcessor
from transformers.image_utils import SizeDict
from transformers.image_processing_utils import BatchFeature
from torchvision.transforms.v2 import functional as tvF
from stage import Stage
import causal
from prefill import Frame


def send(**values):
    print(json.dumps(values, allow_nan=False), file=sys.__stdout__, flush=True)


def frames(stream):
    while header := stream.read(4):
        size, = struct.unpack("<I", header)
        data = stream.read(size)
        if len(data) != size:
            raise EOFError("Incomplete observation")
        yield data


class Compact:
    def __init__(self,ex,proc):
        self.proc=proc
        self.fixed={k:t.cuda() for k,t in ex.items() if k!='pixel_values'}
        self.nbytes=sum(t.nbytes for t in ex.values())
        assert ex.image_grid_thw.tolist()==[[1,44,80]] and ex.pixel_values.shape==(3520,1536)
        q=self.proc.image_processor
        assert (q.patch_size,q.temporal_patch_size,q.merge_size)==(16,2,2)
        self.cpu=torch.empty((1,3,704,1280),dtype=torch.uint8,pin_memory=True)
        self.gpu=torch.empty_like(self.cpu,device='cuda')
        ramp=torch.arange(256,dtype=torch.uint8).view(1,1,16,16).repeat(1,3,1,1)
        lut=q.rescale_and_normalize(ramp,q.do_rescale,q.rescale_factor,q.do_normalize,q.image_mean,q.image_std)
        assert torch.equal(lut[0,0],lut[0,1]) and torch.equal(lut[0,1],lut[0,2])
        self.lut=lut[0,0].flatten().cuda()
        self.packed=torch.empty((3520,1536),device='cuda',dtype=torch.float32)
    def input(self,jpeg):
        q=self.proc.image_processor
        with Image.open(io.BytesIO(jpeg)) as im:
            rgb=tvF.pil_to_tensor(im.convert('RGB'))[None]
        self.cpu.copy_(q.resize(image=rgb,size=SizeDict(height=704,width=1280),resample=q.resample))
        self.gpu.copy_(self.cpu,non_blocking=True)
        data=torch.index_select(self.lut,0,self.gpu.view(-1).int())
        blocks=data.view(1,3,22,2,16,40,2,16).permute(0,2,5,3,6,1,4,7).unsqueeze(6)
        self.packed.view(1,22,40,2,2,3,2,16,16).copy_(blocks)
        return BatchFeature(data=dict(self.fixed,pixel_values=self.packed))

@contextmanager
def conv_for(rows,extra=False,compare=False):
    F=torch.nn.functional
    orig_t,orig_f=torch.conv1d,F.conv1d
    hits=[0,0,None]
    def conv(input,weight,bias=None,stride=1,padding=0,dilation=1,groups=1):
        seq=lambda x:[x] if type(x) is int else x
        args=(input,weight,bias,seq(stride),seq(padding),seq(dilation),groups)
        if hits[2] is None: hits[2]=[list(input.shape),list(args[4])]
        length=input.shape[-1]
        supported=causal.supported(torch.ops.aten.conv1d.default,args,None,prefill_rows=rows)
        if extra and length==rows+4:
            supported=causal.supported(torch.ops.aten.conv1d.default,args,None,prefill_rows=length)
        if supported:
            hits[0]+=1
            value=causal.depthwise4(input,weight,args[4][0])
            if compare:
                reference=orig_f(input,weight,bias,stride,padding,dilation,groups)
                if not torch.equal(value,reference):
                    hits[1]+=int((value!=reference).sum().item())
                    return reference
            return value
        return orig_f(input,weight,bias,stride,padding,dilation,groups)
    try:
        torch.conv1d=F.conv1d=conv
        yield hits
    finally:
        torch.conv1d,F.conv1d=orig_t,orig_f


def main():
    stream = sys.stdin.buffer
    objective = json.loads(stream.readline())
    if not torch.version.hip:
        raise RuntimeError("Expected a HIP build of PyTorch")
    torch.cuda.init()
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx1101":
        raise RuntimeError(f"Provided HIP code targets gfx1101, found {arch}")
    if rt.digest(rt.OWNED_DLL) != rt.OWNED:
        raise ValueError("Unexpected graph kernels")
    with torch.inference_mode(), ExitStack() as scope:
        adapter = rt.DLL
        if rt.digest(adapter) != rt.TRUSTED:
            raise ValueError("Mixed HIP module changed")
        owner = dev.RegisteredSession(str(rt.SESSION), [str(adapter)], rt.TRUSTED, "hip.0", 7680 << 20)
        scope.callback(owner.close)
        pack = scope.enter_context(dev.PackedSPXModel(str(rt.MODEL)))
        core = scope.enter_context(dev.OperatorLibrary(None, owner=owner))
        if not core.registered or not owner.registered_session:
            raise RuntimeError("Unregistered dev5 operator library")
        with Stage():
            graph = dev.LumineResidentReplay(core, rt.MODEL, 4096, w3_i8_tile=16,
                                             vision_chunk=4096, kv_storage="bf16")
        scope.callback(graph.close_device_decoder)
        proc = AutoProcessor.from_pretrained(scope.enter_context(pack.semantic_directory()),
                                             local_files_only=True, trust_remote_code=False)
        template = rt.SYSTEM.read_text(encoding="utf8")
        system = template.rsplit("**Current objective**", 1)[0] + "**Current objective**\n" + objective
        messages = [{"role":"system","content":[{"type":"text","text":system}]},
                    {"role":"user","content":[{"type":"image"}]}]
        prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        stop_id = proc.tokenizer.convert_tokens_to_ids("<|action_end|>")
        separator = proc.tokenizer.convert_tokens_to_ids("<|action_sep|>")
        parts = [proc.tokenizer.encode(s, add_special_tokens=False) for s in (" ", " -", "0")]
        wheel = tuple(p[0] for p in parts) if all(parts) and len(parts[0]) == len(parts[2]) == 1 else None
        # Build only the fixed shape before requesting a real observation.
        # Nothing is decoded from the placeholder. Each replay stages fresh pixels.
        ex = proc(text=prompt, images=Image.new("RGB", (1280,720)), return_tensors="pt")
        compact = Compact(ex, proc)
        rows = ex.input_ids.shape[1]
        visual = int(ex.image_grid_thw.prod()) // proc.image_processor.merge_size**2
        marker = int((ex.mm_token_type_ids[0]!=0).nonzero()[0].item()) - 1
        offset = marker // 32 * 32
        with conv_for(offset):
            graph.text_prefix(compact.fixed["input_ids"][:, :offset], offset)
        prefix = graph.checkpoint()
        torch.cuda.synchronize()
        graph.restore(prefix)
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            compact.fixed[key] = compact.fixed[key][:, offset:].contiguous()
        compact.packed.zero_()
        layout = BatchFeature(data=dict(compact.fixed, pixel_values=compact.packed))
        del ex
        frame = Frame(graph, pack, rt.OWNED, layout, vision=True, pad80=True)
        scope.callback(frame.close)
        # Exercise first-use driver work on dummy pixels before accepting an observation.
        # The next Frame.forward overwrites the vision rows and resets the cursor,
        # recurrent state and KV positions from the immutable task prefix.
        frame.run(graph, layout, capture=True)
        frame.decode.generated[:1].zero_()
        frame.decode.kernel_graph.replay()
        if wheel is not None:
            from suffix import Suffix
            frame.decode.tail = Suffix(frame.decode, [wheel[2]] + [separator]*6)
            frame.decode.tail.graph.replay()
        torch.cuda.synchronize()
        send(kind="ready", engine=rt.ENGINE, adapter=torch.cuda.get_device_name(0),
             tensors=graph.placement["tensors"], kv=list(graph.target_kv_identity()),
             ready_ms=round((perf_counter()-WORKER_START)*1000, 2))
        for index, data in enumerate(frames(stream)):
            start = perf_counter()
            batch = compact.input(data)
            frame.run(graph, batch, capture=True)
            ids, _ = frame.decode.predict(None, None, stop_id, "graphsinglepframetailwheel", separator, wheel)
            action = proc.tokenizer.decode(ids, skip_special_tokens=False)
            send(kind="result", index=index, action=action, image_tokens=visual, prefix=offset,
                 rows=rows, tokens=len(ids), ended=bool(ids and ids[-1] == stop_id),
                 committed=len(ids), model_ms=round((perf_counter()-start)*1000, 3),
                 reserved_mib=round(torch.cuda.memory_reserved()/2**20, 1))


if __name__ == "__main__":
    main()
