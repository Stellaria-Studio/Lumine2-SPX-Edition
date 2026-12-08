# SPDX-License-Identifier: AGPL-3.0-only
"""Assemble the public SM120a runtime using a strict source and binary list."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from build_kernels import PROGRAMS, ROOT, digest

BASE = ROOT.parent.parent


def assemble(out, kernels):
    kernels = kernels.resolve(strict=True)
    index_path = kernels / "kernel-build.json"
    if index_path.is_symlink():
        raise ValueError("operator build inventory may not be a link")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    expected = {name + ".cubin" for name in PROGRAMS}
    if index.get("schema") != "stellaria.spx-community-kernel-build.v1" or index.get("target") != "cuda.sm120a":
        raise ValueError("expected a verified SM120a build")
    if {p.name for p in kernels.iterdir()} != expected | {"kernel-build.json"}:
        raise ValueError("unexpected or missing files in the build")
    if set(index.get("cubin_sha256", {})) != expected or set(index.get("source_sha256", {})) != expected:
        raise ValueError("unexpected or missing operator digest")
    files = [BASE / "LICENSE", ROOT.parent / "README.md", ROOT.parent / "frame_input.py",
             ROOT.parent / "weights.py", ROOT.parent / "stage_weights.py",
             ROOT.parent / "compare_e2e.py", ROOT.parent / "tensor_to_raw.py"]
    files += [ROOT / n for n in ("README.md", "requirements.txt", "run.py",
                                 "build_kernels.py", "package_runtime.py")]
    files += [source for source, _ in PROGRAMS.values()]
    items = {p.relative_to(BASE).as_posix(): p for p in files}
    dist = "sm120a/runtime/kernels/"
    items[dist + index_path.name] = index_path
    for name, (source, _) in PROGRAMS.items():
        fname = name + ".cubin"
        binpath = kernels / fname
        if binpath.is_symlink() or not binpath.is_file():
            raise ValueError(f"invalid compiled operator: {fname}")
        if digest(binpath) != index["cubin_sha256"][fname] or digest(source) != index["source_sha256"][fname]:
            raise ValueError(f"operator build changed: {fname}")
        items[dist + fname] = binpath
    for p in items.values():
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"invalid package input: {p.name}")
    with out.open("xb") as dst, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for key, path in sorted(items.items()):
            item = zipfile.ZipInfo(key, date_time=(1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.create_system = 3
            item.external_attr = (0o100644 << 16)
            archive.writestr(item, path.read_bytes())
    return hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--kernels", type=Path, required=True)
    a = p.parse_args()
    try:
        print(assemble(a.output, a.kernels), a.output)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"{exc}\n")
