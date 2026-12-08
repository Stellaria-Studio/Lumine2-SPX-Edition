# SPDX-License-Identifier: AGPL-3.0-only
"""Compile the explicit standalone operator allowlist without BasicX."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTAL = ROOT.parent.parent / "experimental"
PROGRAMS = {
    "spx_gated_delta_short": (EXPERIMENTAL / "gated-delta-short-sm120a/operator.cu", False),
    "spx_visual_nvfp4_emulate": (EXPERIMENTAL / "vision-nv4-round-sm120a/operator.cu", False),
    "vision_e4m3": (ROOT / "operators/vision_e4m3.cu", False),
    "spx_packed_linear_row": (EXPERIMENTAL / "packed-row-sm120a/operator.cu", True),
    "spx_packed_linear_batch4": (EXPERIMENTAL / "packed-batch4-sm120a/operator.cu", True),
    "spx_unpack_3bit_panel": (EXPERIMENTAL / "packed-3bit-prefill-sm120a/operator.cu", True),
    "spx_unpack_fp4_panel": (EXPERIMENTAL / "packed-fp4-prefill-sm120a/operator.cu", False),
    "spx_nv4_pack32": (ROOT / "operators/nvfp4_pack32.cu", False),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output, nvcc="nvcc", dump="cuobjdump"):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    nvcc = shutil.which(nvcc)
    dump = shutil.which(dump)
    if not nvcc or not dump:
        raise ValueError("CUDA Toolkit nvcc and cuobjdump must be available")
    version = subprocess.check_output([nvcc, "--version"], text=True)
    if "release 13.1," not in version:
        raise ValueError("this build is qualified with CUDA Toolkit 13.1")
    bins, sources = {}, {}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".spx-build-") as tmp:
        work = Path(tmp)
        for name, (source, fmad) in sorted(PROGRAMS.items()):
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"invalid source: {source}")
            prog = work / f"{name}.cubin"
            subprocess.run([nvcc, "-O3", f"--fmad={'true' if fmad else 'false'}",
                            "-arch=sm_120a", "--cubin", str(source), "-o", str(prog)],
                           check=True)
            listing = subprocess.check_output([dump, "--list-elf", str(prog)], text=True)
            if "sm_120a" not in listing or "sm_120." in listing:
                raise RuntimeError(f"wrong CUDA ELF target: {prog.name}")
            bins[prog.name], sources[prog.name] = digest(prog), digest(source)
        (work / "kernel-build.json").write_text(
            json.dumps(dict(schema="stellaria.spx-community-kernel-build.v1",
                            target="cuda.sm120a", toolkit=version.strip(),
                            cubin_sha256=bins, source_sha256=sources),
                       indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--nvcc", default="nvcc")
    p.add_argument("--cuobjdump", default="cuobjdump")
    a = p.parse_args()
    try:
        print(build(a.output, a.nvcc, a.cuobjdump))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        p.exit(1, f"{e}\n")
