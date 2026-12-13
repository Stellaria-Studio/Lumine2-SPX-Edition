"""Audit B2 GPU vectors against selected CPU-decoded SPX rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from container_b2 import B2
from mapping import packed, plan, unpack


def bf16(values):
    """Round finite binary32 to bfloat16, ties to even, then promote exactly to binary64."""
    values = np.asarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite operand")
    u = values.view("<u4")
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view("<f4")
    if not np.isfinite(rounded).all():
        raise ValueError("Overflow rounding to BF16")
    return rounded.astype(np.float64)


def sampled_rows(n):
    # Include row-tile and head boundaries, the middle split and both ends.
    return sorted([0, 1, 7, 8, 127, 128, n // 2 - 1, n // 2, n - 9, n - 8, n - 2, n - 1,
                   *(i * n // 5 for i in range(1, 5))])


def selected_weights(model, name, target, rows):
    meta, parts = model.read(name)
    parts = packed(target, meta, parts)
    return bf16(np.stack([unpack(meta, parts, i, i + 1)[0] for i in rows]))


def compare(path, shape, indices, weights):
    n, k = shape
    if path.stat().st_size != 4 * (n + k):
        raise ValueError(f"Expected {n+k} little-endian FP32 values")
    raw = path.read_bytes()
    values = np.frombuffer(raw, "<f4")
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        i = int(bad[0])
        position = f"input[{i}]" if i < k else f"output[{i-k}]"
        raise ValueError(f"Non-finite {position}")
    products = bf16(values[:k]) * weights
    cpu = products.sum(axis=1, dtype=np.float64)
    gpu = values[k:][indices].astype(np.float64)
    error = np.abs(cpu - gpu)
    limit = 5e-5 + 5e-5 * np.abs(products).sum(axis=1, dtype=np.float64)
    ratio = error / limit
    if not np.isfinite(ratio).all():
        raise ValueError("Non-finite comparison")

    def detail(i):
        return dict(row=indices[i], cpu=float(cpu[i]), gpu=float(gpu[i]), abs_error=float(error[i]),
                    limit=float(limit[i]), ratio=float(ratio[i]))

    return dict(file=path.name, sha256=sha256(raw).hexdigest(), rows=indices, points=len(indices),
                max_abs=float(error.max()), worst=detail(ratio.argmax()),
                failures=[detail(i) for i in np.flatnonzero(ratio > 1)])


def summary(entries):
    worst = max(entries, key=lambda e: e["worst"]["ratio"], default=None)
    return dict(samples=len(entries), points=sum(e["points"] for e in entries),
                max_abs=max((e["max_abs"] for e in entries), default=None),
                max_ratio=worst["worst"]["ratio"] if worst else None,
                worst={"file": worst["file"], **worst["worst"]} if worst else None,
                failed_points=sum(len(e["failures"]) for e in entries))


def audit(folder, model):
    tensors = model.tensors
    matrices = {target: src[0] for target, src in plan(tensors).items()
                if len(src) == 1 and target != "token_embd.weight" and not target.startswith("blk.32.")
                and tensors[src[0]]["encoding"] != "BF16"}
    layers = {int(t.split(".")[1]) for t in matrices if t.startswith("blk.")}
    if layers != set(range(32)) or len(matrices) != 201 or "output.weight" not in matrices:
        raise ValueError("Expected 200 packed main-layer matrices plus the LM head")

    # b13056 qwen35.cpp crops to the requested last logit after layer 31
    # attention. The last FFN and the LM head therefore use GEMV even on prefill.
    last_only = {"output.weight", "blk.31.ffn_gate.weight",
                 "blk.31.ffn_up.weight", "blk.31.ffn_down.weight"}
    settings = folder / "settings.json"
    extended = settings.is_file() and json.loads(settings.read_text(encoding="utf8"))["environment"].get("SPX_B2_AUDIT_EXTENDED") == "1"
    modes = ("gemv", "gemm", "end", "tail") if extended else ("gemv", "gemm")
    if extended and json.loads(settings.read_text(encoding="utf8"))["environment"].get("SPX_B2_CAPTURE_ROWS")=="887":
        modes = ("gemv", "gemm", "image_end", "end")
    entries, missing, errors = [], [], []
    for target, name in matrices.items():
        meta = tensors[name]
        paths = {}
        for mode in modes:
            path = folder / f"{target}.{mode}.bin"
            if path.is_file():
                paths[mode] = path
            elif target not in last_only or mode == "gemv":
                missing.append(path.name)
        if not paths:
            continue
        indices = sampled_rows(meta["shape"][0])
        try:
            weights = selected_weights(model, name, target, indices)
        except (OSError, ValueError) as e:
            errors.append(dict(matrix=target, error=str(e)))
            continue
        for mode, path in paths.items():
            try:
                record = compare(path, meta["shape"], indices, weights)
                entries.append(dict(matrix=target, encoding=meta["encoding"], mode=mode, **record))
            except (OSError, ValueError) as e:
                errors.append(dict(file=path.name, error=str(e)))

    totals = summary(entries)
    encodings = sorted({tensors[name]["encoding"] for name in matrices.values()})
    by_mode = {mode: summary([e for e in entries if e["mode"] == mode]) for mode in modes}
    by_codec = {codec: summary([e for e in entries if e["encoding"] == codec]) for codec in encodings}
    return dict(passed=not (missing or errors or totals["failed_points"]),
                container_sha256=model.sha256, manifest_sha256=model.manifest_sha256,
                scope="32 layers and LM head, 16 rows per capture, modes: " + ", ".join(modes),
                precision="BF16 input and weights (nearest even), FP64 products and sum",
                tolerance="5e-5 + 5e-5 * sum(abs(x*w))",
                expected_minimum={mode:len(matrices)-(0 if mode=="gemv" else len(last_only)) for mode in modes},
                gemv_only_for_last_logit=sorted(last_only),
                overall=totals, by_mode=by_mode, by_encoding=by_codec,
                missing=missing, errors=errors, samples=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing *.weight.gem[vm].bin")
    parser.add_argument("--spx", type=Path, required=True, help="Pinned MP3.5b2 file")
    args = parser.parse_args()
    folder = args.folder
    if not folder.is_dir():
        parser.error(f"Capture directory does not exist: {folder}")
    try:
        report = audit(folder, B2(args.spx))
    except (OSError, ValueError, KeyError) as e:
        report = dict(passed=False, errors=[{"error": str(e)}])
    output = folder / "audit.json"
    with output.open("x", encoding="utf-8") as dst:
        json.dump(report, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(output, "PASS" if report["passed"] else "FAIL", report.get("overall", report["errors"]))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
