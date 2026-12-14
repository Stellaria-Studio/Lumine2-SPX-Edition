"""Single-image MP3.5b2 visual encoder for locally owned HIP graph capture.

The caller keeps the public model and pack alive. No calls through the
registered provider occur inside the capture. A replay result aliases the
graph output until the next replay; clone it if it has to outlive that.
"""
from dataclasses import replace
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision
from transformers.vision_utils import get_vision_bilinear_indices_and_weights, get_vision_position_ids
from spx_weights import SPXWeights


def _grid_shape(grid):
    if tuple(grid.shape) != (1, 3):
        raise ValueError("Expected a single image grid")
    t, h, w = grid[0].tolist()
    if t != 1 or min(h, w) < 2 or h % 2 or w % 2:
        raise ValueError("Expected a single frame with even patch dimensions")
    return h, w


def _packed(visual, pack):
    # Use the public PyTorch buffers. Their lifetime is the enclosing model
    # session, independent of any single registered provider invocation.
    buffers = dict(visual.named_buffers())
    matrices = {}
    for name, meta in SPXWeights(pack).metadata.items():
        if not name.startswith("model.visual.") or meta.codec == "BF16":
            continue
        stem = name.removeprefix("model.visual.").removesuffix(".weight")
        words = buffers[stem + ".words"]
        scales = buffers[stem + ".scales"]
        if (meta.layout != "dense.le.row" or words.nbytes + scales.nbytes != meta.nbytes
                or any(t.dtype != torch.int32 or not t.is_cuda or not t.is_contiguous()
                       or t.shape[0] != meta.shape[0] for t in (words, scales))):
            raise ValueError(f"Unexpected packed layout for {name}")
        matrices[stem] = replace(meta, words=words, scales=scales)
    if len(matrices) != 4 * len(visual.blocks) + 2:
        raise ValueError("Expected four packed projections per block and two in the merger")
    return matrices


def _error(reference, value):
    if reference.shape != value.shape or reference.dtype != value.dtype:
        raise ValueError(f"Vision output mismatch {reference.shape}/{reference.dtype}, "
                         f"{value.shape}/{value.dtype}")
    ref = reference.float()
    diff = value.float() - ref
    return dict(changed=int((reference != value).sum().item()),
                finite=bool(torch.isfinite(diff).all().item()),
                max_abs=float(diff.abs().max().item()),
                rel_l2=float((diff.norm() / ref.norm().clamp_min(1e-20)).item()))


class OwnedVision:
    """One fixed grid per instance. Use the same stream for successive invocations."""

    @torch.inference_mode()
    def __init__(self, graph, pack, digest, grid, *, bias_fp32=True, pad80=False):
        from owned_ops import Kernels

        self.kernel = Kernels(digest)
        self.visual = visual = graph.model.model.visual
        self.matrices = _packed(visual, pack)
        self.h, self.w = _grid_shape(grid)
        self.bias_fp32 = bias_fp32
        self.pad80 = pad80
        self.rows = self.h * self.w
        cfg = visual.config
        if (cfg.patch_size, cfg.temporal_patch_size, cfg.spatial_merge_size) != (16, 2, 2):
            raise ValueError("Unsupported patch layout")
        self.hidden = cfg.hidden_size
        self.heads = cfg.num_heads
        patch = visual.patch_embed.proj.weight
        if not patch.is_cuda or patch.dtype != torch.bfloat16:
            raise ValueError("Expected resident BF16 visual parameters")
        self.pixels = torch.empty((self.rows, patch[0].numel()), device=patch.device, dtype=patch.dtype)
        self._precompute(grid.to(patch.device))
        if self.kernel.direct&4096:
            self.cos=self.cos.float().contiguous()
            self.sin=self.sin.float().contiguous()
        self.captured = None
        self.output = None
        self.stream = torch.cuda.Stream(device=patch.device)

    def _precompute(self, grid):
        # Transformers uses grid.tolist() in these helpers. The grid is static,
        # so the interpolation, permutation and RoPE are computed only once.
        v = self.visual
        indices, weights = get_vision_bilinear_indices_and_weights(
            grid, num_grid_per_side=v.num_grid_per_side, spatial_merge_size=v.spatial_merge_size)
        positions = get_vision_position_ids(grid, v.spatial_merge_size)
        self.pos = (v.pos_embed(indices) * weights[..., None]).sum(0).to(self.pixels.dtype)
        freq = v.rotary_pos_emb(positions).reshape(self.rows, -1)
        angles = torch.cat((freq, freq), dim=-1)
        self.cos, self.sin = angles.cos(), angles.sin()

    def _linear(self, x, stem, module):
        if self.bias_fp32 and getattr(self.kernel,'direct',0)&4:
            return self.kernel.direct_projection(x,self.matrices[stem],module.bias)
        y = self.kernel.projection(x, self.matrices[stem])
        if self.bias_fp32:
            return y.add_(module.bias).to(x.dtype)
        return y.to(x.dtype) + module.bias

    def _forward(self, pixels):
        v = self.visual
        # Each row is already a full, non-overlapping temporal patch. The
        # reference dispatches BF16 linear here, even with a Conv3d weight.
        patch = v.patch_embed.proj
        x = F.linear(pixels, patch.weight.flatten(1), patch.bias) + self.pos
        for i, block in enumerate(v.blocks):
            stem = f"blocks.{i}."
            attn, mlp = block.attn, block.mlp
            qkv = self._linear(block.norm1(x), stem + "attn.qkv", attn.qkv)
            if self.pad80 and self.kernel.direct&4096:
                q,k,value=self.kernel.vision_rotate(qkv,self.cos,self.sin)
            else:
                q, k, value = qkv.view(self.rows, 3, self.heads, -1).unbind(1)
                q, k = apply_rotary_pos_emb_vision(q, k, self.cos, self.sin)
                if self.pad80:
                    assert q.shape[-1] == 72
                    q, k, value = (F.pad(a, (0, 8)) for a in (q, k, value))
            # A single image needs no host-side sequence split.
            q, k, value = (a.transpose(0, 1).unsqueeze(0) for a in (q, k, value))
            y = F.scaled_dot_product_attention(q, k, value, dropout_p=0.0, is_causal=False,
                                               scale=attn.scaling)
            y = y[..., :self.hidden // self.heads].transpose(1, 2).contiguous().view(self.rows, self.hidden)
            x = x + self._linear(y, stem + "attn.proj", attn.proj)
            y = self._linear(block.norm2(x), stem + "mlp.linear_fc1", mlp.linear_fc1)
            x = x + self._linear(mlp.act_fn(y), stem + "mlp.linear_fc2", mlp.linear_fc2)
        merge = v.merger
        x = merge.norm(x).view(self.rows // 4, 4 * self.hidden)
        x = self._linear(x, "merger.linear_fc1", merge.linear_fc1)
        return self._linear(merge.act_fn(x), "merger.linear_fc2", merge.linear_fc2)

    def _stage(self, pixels):
        if pixels.device != self.pixels.device or pixels.shape != self.pixels.shape:
            raise ValueError("Vision input grid or device changed")
        self.pixels.copy_(pixels)

    @torch.inference_mode()
    def eager(self, pixels):
        self._stage(pixels)
        return self._forward(self.pixels)

    @torch.inference_mode()
    def __call__(self, pixels):
        self._stage(pixels)
        if self.captured is None:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self._forward(self.pixels)
            self.stream.synchronize()
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=self.stream):
                self.output = self._forward(self.pixels)
            self.captured = capture
        self.captured.replay()
        return self.output

    @torch.inference_mode()
    def compare(self, graph, pixels, grid, *, capture=True):
        """Offline diagnostics. No activation or image bytes leave the device."""
        if _grid_shape(grid) != (self.h, self.w):
            raise ValueError("Use a separate OwnedVision instance for each grid")
        ref = graph.encode_vision(pixels, grid)
        if isinstance(ref, (list, tuple)) and len(ref) == 1:
            ref = ref[0]
        ref = ref.reshape(self.rows // 4, -1)
        eager = self.eager(pixels)
        result = dict(eager=_error(ref, eager))
        if capture:
            replay = self(pixels)
            result.update(replay=_error(ref, replay), graph_vs_eager=_error(eager, replay))
        return result

    def close(self):
        if self.captured is not None:
            torch.cuda.current_stream().synchronize()
            self.captured.reset()
            self.output = self.captured = None
