"""Convert the pinned MP3.5b2 SPX to compact Windows HIP weights and BF16 vision."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from container_b2 import B2
import mapping
import repack

F32, BF16 = 0, 30
LANGUAGE, VISION = "language.b2pack", "vision.gguf"
# Validated output of the pinned model and template pair. Fail closed on drift.
EXPECTED = {
    LANGUAGE: "db3050f33ef457477b4e2aa46e9d835d3a46c34386c55887597917d0d9e499df",
    VISION: "ae3c84d459fd77f07d265c2e47ebc5f92c32eb18ca7869318cb86f6997f4c4c4",
}
PAYLOAD_SHA = "34b3bea688fcc3beb557f81772d91822becf425f7c0693beb7a6f69e01a6486b"
NAMES = ["Lumine2-Q4_K_M.gguf", "mmproj-Lumine2.gguf"]
LENGTHS = [10966176, 19456]
PREFIX_HASH = ["5fd35d9b6e90f0eba34dcb1cbc424abb41c419ffff34b1e1e186ca60c4ad341b",
               "cc03f8eb1d606b4c97ee3fd60a9dc1079745f86134cf971ef6f456315993f54a"]


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def string(data):
    return struct.pack("<Q", len(data)) + data


def metadata(templates, vision):
    # Read only the metadata prefix, never a single byte of the template's weights.
    with (templates / NAMES[vision]).open("rb") as f:
        raw = f.read(LENGTHS[vision])
    checksum = sha256(raw).hexdigest()
    if checksum != PREFIX_HASH[vision]:
        raise ValueError(f"Unexpected metadata SHA-256 for {NAMES[vision]}")
    buf = io.BytesIO(raw)

    def read(fmt):
        return struct.unpack("<" + fmt, buf.read(struct.calcsize("<" + fmt)))

    def text():
        size, = read('Q')
        return buf.read(size)

    def skip(t, n=1):
        if t == 8:
            for _ in range(n):
                size, = read('Q')
                buf.seek(size, 1)
        elif t == 9:
            subtype, size = read('IQ')
            skip(subtype, size)
        else:
            buf.seek(n * [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t], 1)

    magic, version, nn, nk = read("4sIQQ")
    if magic != b"GGUF" or version != 3:
        raise ValueError("Expected GGUF v3")
    kv = {}
    for _ in range(nk):
        key = text().decode()
        start = buf.tell()
        skip(read('I')[0])
        if key.startswith(("tokenizer.", "qwen35.", "clip.")) or key == "general.architecture":
            kv[key] = raw[start:buf.tell()]
    kv["general.name"] = struct.pack("<I", 8) + string(b"Lumine2-SPX-MP3.5b2")
    kv["spx.source"] = struct.pack("<I", 8) + string(b"0B01-MP3.5b2")
    shapes = {}
    for _ in range(nn):
        name = text().decode()
        rank, = read('I')
        shape = read('Q' * rank)[::-1]
        dtype, _offset = read('IQ')
        shapes[name] = (shape, dtype)
    if (buf.tell() + 31) // 32 * 32 != len(raw):
        raise ValueError("Metadata length mismatch")
    return kv, shapes, checksum


def check_vocab(b2, kv):
    model = json.loads(b2.asset("tokenizer.json"))
    tokens = dict(model["model"]["vocab"])
    for t in model['added_tokens']:
        tokens[t['content']] = t['id']
    raw = io.BytesIO(kv["tokenizer.ggml.tokens"])
    t, s, n = struct.unpack("<IIQ", raw.read(16))
    if (t, s, n) != (9, 8, 248320):
        raise ValueError("Unexpected vocabulary")
    vocab = []
    for i in range(n):
        length, = struct.unpack("<Q", raw.read(8))
        vocab.append(raw.read(length).decode())
    bad = [(i, tok, vocab[i]) for tok, i in tokens.items() if vocab[i] != tok]
    if bad or len(tokens) != 248082:
        raise ValueError(f"Token inventory mismatch ({len(tokens)} tokens, {len(bad)} incorrect IDs)")
    return {"matched": len(tokens), "capacity": n, "unused": n - len(tokens)}


def bf16(x):
    b = x.view('<u4')
    return ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype('<u2')


def layout(b2, templates, vision):
    kv, shapes, checksum = metadata(templates, vision)
    vocab = None
    if not vision:
        vocab = check_vocab(b2, kv)
        for i in range(32):
            if i % 4 == 3:
                continue
            shape, _ = shapes.pop(f"blk.{i}.attn_qkv_gate.weight")
            if shape != (12288, 4096):
                raise ValueError("Unexpected fused QKV shape")
            shapes[f"blk.{i}.attn_qkv.weight"] = ((8192, 4096), None)
            shapes[f"blk.{i}.attn_gate.weight"] = ((4096, 4096), None)
    plan = mapping.plan(b2.tensors, vision)
    if shapes.keys() != plan.keys():
        raise ValueError(shapes.keys() ^ plan.keys())
    prefix = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(plan), len(kv)))
    for key, value in kv.items():
        prefix += string(key.encode()) + value
    offset, entries = 0, {}
    for name, sources in plan.items():
        shape, kind = shapes[name]
        meta = b2.tensors[sources[0]]
        if not vision and name != "token_embd.weight" and meta["encoding"] != "BF16":
            if list(shape) != meta["shape"] or len(sources) != 1:
                raise ValueError(f"Unexpected matrix layout: {name}")
            kind, size, _ = repack.storage(meta)
        else:
            if not vision:
                kind = BF16 if name == "token_embd.weight" else F32
            size = math.prod(shape) * {F32: 4, BF16: 2}[kind]
        prefix += string(name.encode()) + struct.pack(
            "<I" + "Q" * len(shape) + "IQ", len(shape), *shape[::-1], kind, offset)
        entries[name] = dict(sources=sources, shape=shape, kind=kind, offset=offset,
                             size=size, encoding=meta["encoding"])
        offset += (size + 31) & ~31
    prefix += bytes(-len(prefix) % 32)
    return prefix, entries, dict(template_header_sha256=checksum, vocab=vocab, data_offset=len(prefix))


def payload(stream, b2, name, entry):
    shape, kind = entry["shape"], entry["kind"]
    sources = entry["sources"]
    meta, parts = b2.read(sources[0])
    if kind in repack.BLOCK_BYTES:
        repack.write_packed(stream, meta, mapping.packed(name, meta, parts))
    elif name == "token_embd.weight":
        for i in range(0, shape[0], 512):
            x = mapping.unpack(meta, parts, i, min(i + 512, shape[0]))
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite values in {name}")
            stream.write(bf16(x))
    else:
        arrays = [mapping.unpack(meta, parts)] + [mapping.unpack(*b2.read(k)) for k in sources[1:]]
        arr = mapping.dense(name, arrays)
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"Bad dense tensor {name}: expected {shape}, got {arr.shape}")
        stream.write(bf16(arr) if kind == BF16 else arr.astype("<f4", copy=False))


def write_graph(path, b2, prefix, entries):
    with path.open("xb") as stream:
        stream.write(prefix)
        for i, (name, entry) in enumerate(entries.items()):
            if i % 40 == 0:
                print(path.name, i, name, flush=True)
            start = len(prefix) + entry["offset"]
            if stream.tell() != start:
                raise ValueError(f"Bad offset for {name}")
            payload(stream, b2, name, entry)
            if stream.tell() != start + entry["size"]:
                raise ValueError(f"Bad payload size for {name}")
            stream.write(bytes(-stream.tell() % 32))
        stream.truncate()


def convert(spx: Path, templates: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    b2 = B2(spx)
    result = dict(model_sha256=b2.sha256, manifest_sha256=b2.manifest_sha256, files={},
                  encodings=dict(Counter(m["encoding"] for m in b2.tensors.values())), graphs={})
    # Check both template hashes and the source inventory before writing any weights.
    layouts = {LANGUAGE: layout(b2, templates, False), VISION: layout(b2, templates, True)}
    with TemporaryDirectory(dir=output) as staging:
        for file, (prefix, entries, meta) in layouts.items():
            path = Path(staging) / file
            write_graph(path, b2, prefix, entries)
            if file == LANGUAGE:
                checksum, stats = repack.verify_language(path, prefix, entries)
                if stats["payload_sha256"] != PAYLOAD_SHA:
                    raise ValueError("Compact language payload SHA-256 mismatch")
                result["compact"] = stats
            else:
                checksum = digest(path)
            if checksum != EXPECTED[file]:
                raise ValueError(f"Unexpected SHA-256 for {file}: {checksum}")
            result["files"][file] = checksum
            result["graphs"][file] = dict(meta, entries=entries, bytes=path.stat().st_size)
            print(file, path.stat().st_size, checksum, flush=True)
        manifest = Path(staging) / "conversion.json"
        manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for name in (LANGUAGE, VISION, manifest.name):
            (Path(staging) / name).rename(output / name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spx", type=Path, required=True, help="Pinned MP3.5b2 .spx file")
    parser.add_argument("--templates", type=Path, required=True, help="Directory containing " + " and ".join(NAMES))
    parser.add_argument("--output", type=Path, required=True, help="New or empty destination directory")
    args = parser.parse_args()
    convert(args.spx, args.templates, args.output)


if __name__ == "__main__":
    main()
