"""Compact storage for the private b13056 HIP dispatcher, in codec ID order."""

from collections import Counter
from hashlib import sha256
import math
import struct

# The ggml type determines allocation only. Never run a stock ggml kernel on it.
Q3_K, Q4_0, Q5_0 = 11, 2, 6
BLOCK_BYTES = {Q3_K: 110, Q4_0: 144, Q5_0: 176}  # bytes per 256 values
# Encoding -> private codec ID, group size, storage type.
LAYOUT = {
    "MXFP4_W3": (0, 32, Q3_K),
    "INT3": (1, 64, Q3_K),
    "NF3_32": (2, 32, Q4_0),
    "NF3_64": (3, 64, Q3_K),
    "MXFP4": (4, 32, Q4_0),
    "NVFP4": (5, 16, Q5_0),
}
HEADER = struct.Struct("<7If32x")
MAGIC = 0x32425853


def storage(meta):
    """Compute a packed matrix's allocation and header before reading weights."""
    encoding = meta["encoding"]
    if encoding not in LAYOUT:
        raise ValueError(f"Unsupported packed codec: {encoding}")
    codec, group, kind = LAYOUT[encoding]
    n, k = meta["shape"]
    scale = meta["tensor_scale"]
    if (n <= 0 or k <= 0 or n % 8 or k % 256 or group != meta["group_size"]
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError(f"Invalid packed matrix: {encoding} {n}x{k}")
    count = n * k
    words = count * (3 if codec < 4 else 4) // 8
    scales = count // group * (2 if 1 <= codec <= 3 else 1)
    size = count // 256 * BLOCK_BYTES[kind]
    if HEADER.size + words + scales > size:
        raise ValueError(f"Packed matrix does not fit allocation: {encoding} {n}x{k}")
    header = HEADER.pack(MAGIC, codec, n, k, group, words, scales, scale)
    return kind, size, header


def write_packed(stream, meta, parts):
    """Write the native codes and scales directly into a fresh compact file."""
    _, size, header = storage(meta)
    words, scales = parts["words"], parts["scales"]
    if (len(words), len(scales)) != HEADER.unpack(header)[5:7]:
        raise ValueError(f"Unexpected payload lengths for {meta['encoding']}")
    stream.write(header)
    stream.write(words)
    stream.write(scales)
    stream.seek(size - HEADER.size - len(words) - len(scales), 1)


def verify_language(path, prefix, entries):
    """Reread all bytes, including alignment and unused allocation space."""
    total, payload = sha256(), sha256()
    verified = 0
    with path.open("rb") as stream:
        if stream.read(len(prefix)) != prefix:
            raise ValueError("Language directory mismatch")
        total.update(prefix)
        for name, entry in entries.items():
            if stream.tell() != len(prefix) + entry["offset"]:
                raise ValueError(f"Unexpected output offset for {name}")
            size = used = entry["size"]
            if entry["kind"] in BLOCK_BYTES:
                header = stream.read(HEADER.size)
                magic, codec, n, k, group, words, scales, scale = HEADER.unpack(header)
                kind, expected, raw = storage(dict(encoding=entry["encoding"], shape=entry["shape"],
                                                   group_size=group, tensor_scale=scale))
                if header != raw or entry["kind"] != kind or size != expected:
                    raise ValueError(f"Invalid B2 header in {name}")
                used = HEADER.size + words + scales
                stream.seek(-HEADER.size, 1)
            verified += used
            for start in range(0, used, 4 << 20):
                count = min(4 << 20, used - start)
                data = stream.read(count)
                if len(data) != count:
                    raise ValueError(f"Short payload in {name}")
                total.update(data)
                payload.update(data)
            remaining = ((size + 31) & ~31) - used
            for start in range(0, remaining, 4 << 20):
                count = min(4 << 20, remaining - start)
                pad = stream.read(count)
                if pad != bytes(count):
                    raise ValueError(f"Invalid padding in {name}")
                total.update(pad)
        if stream.read(1):
            raise ValueError("Unexpected trailing language data")
    return total.hexdigest(), dict(
        payload_sha256=payload.hexdigest(), verified_bytes=verified, verified_tensors=len(entries),
        storage_counts=dict(Counter(e["kind"] for e in entries.values())),
    )
