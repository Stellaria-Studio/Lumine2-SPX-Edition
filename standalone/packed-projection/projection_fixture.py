# SPDX-License-Identifier: AGPL-3.0-or-later
"""Portable, CPU-only fixtures for the published SM89 CUDA projection smokes."""
import hashlib
import json
import math
import stat
import struct

from community_tools import layout

SCHEMA = "stellaria.mp35a-projection-smoke-fixture.v1"
TOLERANCE = 1e-5
ROWS, COLUMNS = 3, 18
OUTPUT = "expected-fp32.bin"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def reference(kind):
    width, bits, pos, neg, format_ = {
        "w3": (64, 3, 1, 5, "w3"), "fp4": (48, 4, 2, 10, "mxfp4"),
    }[kind]
    desc = layout(format_, ROWS, COLUMNS, width)
    acts = bytearray()
    for r in range(ROWS):
        for off in range(0, width, 32):
            lanes = [(r+2)*(i % 7-2) if off+i < width else 0 for i in range(32)]
            acts.extend(struct.pack("<f32b", 0.25, *lanes))
    weights = bytearray()
    for c in range(COLUMNS):
        word = sum((neg if c % 2 else pos) << bits*k for k in range(width))
        weights.extend(word.to_bytes(desc["bytes"]["weight"] // COLUMNS, "little"))
    scales = bytes([127]) * desc["bytes"]["scale"]
    expected = {"w3": (26., 39., 52.), "fp4": (18.5, 27.75, 37.)}[kind]
    outputs = [(-v if c % 2 else v) for v in expected for c in range(COLUMNS)]
    files = {"activations.bin": bytes(acts), "weights.bin": bytes(weights), "weight-scales.bin": scales,
             OUTPUT: struct.pack(f"<{len(outputs)}f", *outputs)}
    manifest = {
        "schema": SCHEMA, "format": kind, "layout": desc,
        "activation_layout": "per row, per 32 K: f32 scale, 32 i8 lanes",
        "weight_layout": f"per output column, packed {bits}-bit LSB-first codes",
        "weight_scale_layout": "per output column, E8M0 bytes, four per word, K block 32",
        "output_layout": "row-major little-endian f32",
        "expected_output": [outputs[r*COLUMNS:(r+1)*COLUMNS] for r in range(ROWS)],
        "absolute_tolerance": TOLERANCE,
        "files": {name: {"bytes": len(data), "sha256": sha(data)} for name, data in files.items()},
        "gpu_validation": False,
    }
    return manifest, files


def read_exact(path, size):
    st = path.lstat()
    if (not stat.S_ISREG(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400 or st.st_size != size):
        raise ValueError(f"not a regular file of exactly {size} bytes: {path.name}")
    with path.open("rb") as f:
        data = f.read(size+1)
    if len(data) != size:
        raise ValueError(f"size mismatch: {path.name}")
    return data


def generate(kind, path):
    manifest, files = reference(kind)
    path.mkdir()  # Never overwrite an existing directory.
    for name, data in files.items():
        with (path / name).open("xb") as f:
            f.write(data)
    with (path / "fixture.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def compare_output(result, expected):
    observed, target = struct.iter_unpack("<f", result), struct.iter_unpack("<f", expected)
    n = 0
    max_error = 0.0
    for n, ((x,), (y,)) in enumerate(zip(observed, target), 1):
        if not math.isfinite(x) or abs(x-y) > TOLERANCE:
            raise ValueError(f"numeric output mismatch at zero-based index {n-1}: got {x}, expected {y}")
        max_error = max(max_error, abs(x-y))
    return {"values": n, "max_absolute_error": max_error, "absolute_tolerance": TOLERANCE}


def cpu_projection(kind, files, desc):
    # A deliberately narrow implementation of the two known ±1 smoke
    # codewords. This is not a generic W3/FP4 decoder.
    width, rows, cols = desc["width"], desc["rows"], desc["columns"]
    bits, signs = (3, {1: 1, 5: -1}) if kind == "w3" else (4, {2: 1, 10: -1})
    weight_pitch = desc["bytes"]["weight"] // cols
    scale_pitch = desc["bytes"]["scale"] // cols
    groups = (width+31)//32
    out = []
    for r in range(rows):
        for c in range(cols):
            packed = int.from_bytes(files["weights.bin"][c*weight_pitch:(c+1)*weight_pitch], "little")
            acc = 0.
            for g in range(groups):
                block = (r*groups+g)*36
                a_scale, *lanes = struct.unpack_from("<f32b", files["activations.bin"], block)
                w_scale = 2.0 ** (files["weight-scales.bin"][c*scale_pitch+g]-127)
                for i, a in enumerate(lanes):
                    k = g*32+i
                    if k < width:
                        code = (packed >> (bits*k)) & ((1 << bits)-1)
                        acc += a*a_scale*signs[code]*w_scale
                    elif a:
                        raise ValueError("activation tail lanes must be zero")
            out.append(acc)
    return struct.pack(f"<{len(out)}f", *out)


def verify(kind, path, candidate=None):
    expected, files = reference(kind)
    if {p.name for p in path.iterdir()} != files.keys() | {"fixture.json"}:
        raise ValueError("fixture files must match the exact inventory")
    # The fixture manifest and fixed expected outputs are independently
    # regenerated; a changed payload cannot validate by editing its digest.
    manifest_path = path / "fixture.json"
    st = manifest_path.lstat()
    if st.st_size > 65536:
        raise ValueError("fixture manifest too large")
    if json.loads(read_exact(manifest_path, st.st_size)) != expected:
        raise ValueError("fixture metadata differs from canonical smoke")
    observed = {}
    for name, data in files.items():
        observed[name] = read_exact(path / name, len(data))
        if observed[name] != data:
            raise ValueError(f"fixture packing must match bit-for-bit: {name}")
    numeric = compare_output(cpu_projection(kind, observed, expected["layout"]), files[OUTPUT])
    return {"format": kind, "packing_bit_exact": True, "cpu_numeric_check": numeric,
            "candidate_numeric_check": (None if candidate is None else
                 compare_output(read_exact(candidate, len(files[OUTPUT])), files[OUTPUT])),
            "gpu_validation": False, "rocm_validation": False}
