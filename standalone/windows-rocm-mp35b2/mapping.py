"""MP3.5b2 to llama.cpp b13056 (Qwen3.5 + Qwen3VL). Shapes here use NumPy order."""

import numpy as np


def plan(tensors: dict, vision: bool = False) -> dict[str, tuple[str, ...]]:
    """Map GGUF names to source names in concatenation order. Validate the full side."""
    result = {}

    def add(target, shape, *sources):
        for name in sources:
            if tuple(tensors[name]["shape"]) != shape:
                raise ValueError(f"Unexpected shape for {name}: expected {shape}")
        result[target] = sources

    if vision:
        for i in range(27):
            for dst, src, shape in (
                ("attn_qkv", "attn.qkv", (3456, 1152)),
                ("attn_out", "attn.proj", (1152, 1152)),
                ("ffn_up", "mlp.linear_fc1", (4304, 1152)),
                ("ffn_down", "mlp.linear_fc2", (1152, 4304)),
                ("ln1", "norm1", (1152,)), ("ln2", "norm2", (1152,)),
            ):
                for part in ("weight", "bias"):
                    add(f"v.blk.{i}.{dst}.{part}", shape if part == "weight" else shape[:1],
                        f"model.visual.blocks.{i}.{src}.{part}")
        for dst, src, shape in (
            ("mm.0", "linear_fc1", (4608, 4608)), ("mm.2", "linear_fc2", (4096, 4608)),
            ("v.post_ln", "norm", (1152,)),
        ):
            for part in ("weight", "bias"):
                add(f"{dst}.{part}", shape if part == "weight" else shape[:1],
                    f"model.visual.merger.{src}.{part}")
        add("v.position_embd.weight", (2304, 1152), "model.visual.pos_embed.weight")
        add("v.patch_embd.bias", (1152,), "model.visual.patch_embed.proj.bias")
        for suffix in ("", ".1"):
            add("v.patch_embd.weight" + suffix, (1152, 3, 2, 16, 16), "model.visual.patch_embed.proj.weight")
    else:
        add("token_embd.weight", (248320, 4096), "model.language_model.embed_tokens.weight")
        add("output_norm.weight", (4096,), "model.language_model.norm.weight")
        add("output.weight", (248320, 4096), "lm_head.weight")
        for i in range(33):
            dst = f"blk.{i}."
            src = f"model.language_model.layers.{i}." if i < 32 else "mtp.layers.0."
            add(dst + "attn_norm.weight", (4096,), src + "input_layernorm.weight")
            add(dst + "post_attention_norm.weight", (4096,), src + "post_attention_layernorm.weight")
            for proj in ("gate", "up", "down"):
                shape = (4096, 12288) if proj == "down" else (12288, 4096)
                add(dst + f"ffn_{proj}.weight", shape, src + f"mlp.{proj}_proj.weight")
            if i == 32 or i % 4 == 3:
                for key, proj, rows in (("q", "q", 8192), ("k", "k", 1024), ("v", "v", 1024), ("output", "o", 4096)):
                    add(dst + f"attn_{key}.weight", (rows, 4096), src + f"self_attn.{proj}_proj.weight")
                for key in ("q", "k"):
                    add(dst + f"attn_{key}_norm.weight", (256,), src + f"self_attn.{key}_norm.weight")
            else:
                # Unlike a merged Q4 template, QKV and Z can have different codecs.
                # The b13056 loader supports this split independently of beta/alpha.
                src += "linear_attn."
                add(dst + "attn_qkv.weight", (8192, 4096), src + "in_proj_qkv.weight")
                add(dst + "attn_gate.weight", (4096, 4096), src + "in_proj_z.weight")
                add(dst + "ssm_out.weight", (4096, 4096), src + "out_proj.weight")
                add(dst + "ssm_beta_alpha.weight", (32, 4096), src + "in_proj_b.weight", src + "in_proj_a.weight")
                add(dst + "ssm_conv1d.weight", (8192, 1, 4), src + "conv1d.weight")
                add(dst + "ssm_a", (32,), src + "A_log")
                add(dst + "ssm_dt.bias", (32,), src + "dt_bias")
                add(dst + "ssm_norm.weight", (128,), src + "norm.weight")
        add("blk.32.nextn.eh_proj.weight", (4096, 8192), "mtp.fc.weight")
        for dst, src in (("enorm", "pre_fc_norm_embedding"), ("hnorm", "pre_fc_norm_hidden"), ("shared_head_norm", "norm")):
            add(f"blk.32.nextn.{dst}.weight", (4096,), f"mtp.{src}.weight")

    expected = {k for k in tensors if k.startswith("model.visual.") == vision}
    used = {name for sources in result.values() for name in sources}
    if used != expected:
        raise ValueError(f"Unexpected source inventory: {sorted(used ^ expected)}")
    return result


# HF groups V heads by K head. ggml tiles the 16 K heads twice via broadcast.
_HEADS = np.arange(32).reshape(16, 2).T.reshape(-1)
_V = np.arange(4096).reshape(32, 128)[_HEADS].reshape(-1)
_QKV = np.r_[np.arange(4096), 4096 + _V]


def dense(target: str, arrays: list[np.ndarray]) -> np.ndarray:
    """Transform CPU-decoded tensors to contiguous FP32 before GGUF type conversion."""
    if target.endswith(".ssm_beta_alpha.weight"):
        beta, alpha = arrays
        data = np.concatenate((beta[_HEADS], alpha[_HEADS]))
    else:
        data, = arrays
        if target.startswith("v.patch_embd.weight"):
            data = data[:, :, int(target.endswith(".1"))]
        elif target.endswith(".ssm_conv1d.weight"):
            data = data[_QKV, 0, :]
        elif target.endswith(".ssm_a"):
            # Reduce vector-libm variation before rounding the 32 rates to FP32.
            data = -np.exp(data[_HEADS].astype(np.float64))
        elif target.endswith(".ssm_dt.bias"):
            data = data[_HEADS]
        elif target.startswith("blk.") and target.endswith(".attn_qkv.weight"):
            data = data[_QKV]
        elif target.endswith(".attn_gate.weight"):
            data = data[_V]
        elif target.endswith(".ssm_out.weight"):
            data = data[:, _V]
        elif target.endswith("norm.weight") and not target.endswith(".ssm_norm.weight"):
            data = data + np.float32(1)
    return np.ascontiguousarray(data, dtype=np.float32)


def packed(target: str, meta: dict, parts: dict) -> dict:
    """Permute entire 128-wide heads without decoding, rounding or requantizing."""
    if not target.startswith("blk.") or not target.endswith(
            (".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight")):
        return parts
    rows, cols = meta["shape"]
    qkv = target.endswith(".attn_qkv.weight")
    if (rows, cols) != (8192 if qkv else 4096, 4096) or meta.get("physical_layout"):
        raise ValueError(f"Expected canonical GDN packing: {target}")
    result = {}
    for key in ("words", "scales"):
        raw = np.frombuffer(parts[key], np.uint8).reshape(rows, -1)
        if target.endswith(".ssm_out.weight"):
            # A 128-column head contains integer numbers of both codes and scales.
            raw = raw.reshape(rows, 32, -1)[:, _HEADS, :]
        else:
            raw = raw[_QKV if qkv else _V]
        result[key] = raw.tobytes(order="C")
    return result


def _signed(levels):
    positive = np.asarray(levels, np.float32)
    return np.r_[positive, -positive]


_FP4 = _signed([0, .5, 1, 1.5, 2, 3, 4, 6])
_W3 = _signed([0, 1, 2, 4])
_NF3 = _signed([.117, .351, .625, 1])
_INT3 = np.array([0, 1, 2, 3, -4, -3, -2, -1], np.float32)
_UE8M0 = (np.arange(256, dtype=np.uint32) << 23).view(np.float32)
_E4M3 = _signed([i / 512 if i < 8 else (1 + (i % 8) / 8) * 2 ** (i // 8 - 7)
                 for i in range(127)] + [np.nan])


def _codes3(data):
    """Eight consecutive little-endian codes per three bytes, including word crossings."""
    groups = data.reshape(*data.shape[:-1], -1, 3).astype(np.uint32)
    bits = groups[..., 0] | (groups[..., 1] << 8) | (groups[..., 2] << 16)
    return ((bits[..., None] >> (np.arange(8, dtype=np.uint32) * 3)) & 7).astype(np.uint8)


def _w3(words, scales, lo, hi, cols):
    tiles = slice(lo // 8, (hi + 7) // 8)
    # Each 8x64 tile interleaves two groups of 32 in runs of eight codes.
    raw = words.reshape(-1, cols // 64, 8, 4, 6)[tiles]
    codes = _codes3(raw).transpose(0, 2, 1, 4, 3, 5).reshape(-1, cols)
    scale = scales.reshape(-1, cols // 128, 8, 4)[tiles].transpose(0, 2, 1, 3).reshape(-1, cols // 32)
    rows = slice(lo % 8, lo % 8 + hi - lo)
    return _W3[codes[rows]], _UE8M0[scale[rows]]


def unpack(meta: dict, parts: dict, start=0, stop=None) -> np.ndarray:
    """Decode a half-open row range to FP32. Small non-matrices keep their HF shape."""
    kind, shape = meta["encoding"], tuple(meta["shape"])
    if len(shape) == 2:
        stop = shape[0] if stop is None else stop
        if not 0 <= start <= stop <= shape[0]:
            raise ValueError(f"Row range {start}:{stop} outside {shape}")
    if kind == "BF16":
        raw = np.frombuffer(parts.get("weight", parts.get("data")), "<u2").reshape(shape)
        if len(shape) == 2:
            raw = raw[start:stop]
        return (raw.astype(np.uint32) << 16).view(np.float32)

    rows, cols = shape
    group = meta["group_size"]
    words = np.frombuffer(parts["words"], np.uint8).reshape(rows, -1)
    scales = np.frombuffer(parts["scales"], np.uint8).reshape(rows, -1)
    if kind == "MXFP4_W3" and (meta.get("physical_layout") != "mxfp4-lanes-v1"
                              or group != 32 or rows % 8 or cols % 128):
        raise ValueError("Unsupported W3 tile layout")
    out = np.empty((stop - start, cols), np.float32)
    # Bound temporary allocations even for the vocabulary matrices.
    step = max(1, (1 << 20) // cols)
    for lo in range(start, stop, step):
        hi = min(lo + step, stop)
        dst = out[lo - start:hi - start]
        if kind == "MXFP4_W3":
            dst[:], scale = _w3(words, scales, lo, hi, cols)
        elif kind in ("INT3", "NF3_32", "NF3_64"):
            lut = _INT3 if kind == "INT3" else _NF3
            dst[:] = lut[_codes3(words[lo:hi]).reshape(dst.shape)]
            scale = scales[lo:hi].view("<f2")[:, :cols // group].astype(np.float32)
        elif kind in ("MXFP4", "NVFP4"):
            dst[:, 0::2] = _FP4[words[lo:hi] & 15]
            dst[:, 1::2] = _FP4[words[lo:hi] >> 4]
            # NVFP4 vision FC2 has 269 real scale bytes in each 272-byte row.
            lut = _UE8M0 if kind == "MXFP4" else _E4M3
            scale = lut[scales[lo:hi, :cols // group]]
        else:
            raise ValueError(f"Unsupported SPX encoding: {kind}")
        dst.reshape(hi - lo, cols // group, group)[:] *= scale[..., None]
        if kind == "NVFP4":
            dst *= np.float32(meta["tensor_scale"])
    return out
