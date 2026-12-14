"""Recompile the reviewed sources from an x64 Visual Studio developer prompt."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SDK = ROOT / "upstream/BasicX-SDK-0B01-dev5/files/BasicX-SDK-0B01-dev5"
NIGHTLY = ROOT / "results/dev5-gpu/nightly103/env/Lib/site-packages/_rocm_sdk_devel"


def build(name, source, devel, out):
    compiler = devel / "lib/llvm/bin/clang++.exe"
    if not compiler.is_file():
        raise FileNotFoundError(compiler)
    target = out / name
    target.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ROCM_PATH=str(devel), HIP_PATH=str(devel), HIP_PLATFORM="amd",
               HIP_DEVICE_LIB_PATH=str(devel / "lib/llvm/amdgcn/bitcode"),
               TMP=str(target), TEMP=str(target), PATH=str(devel/"bin")+";"+os.environ["PATH"])
    obj = target / (name+".obj")
    dll = target / (name+".dll")
    warnings = ["-Wall","-Wextra"] if name=="profile" else ["-Wno-unused-result"]
    subprocess.run([compiler, "-std=c++17", "-O2", *warnings, "-D_CRT_SECURE_NO_WARNINGS",
                    "-D__HIP_PLATFORM_AMD__", "-x", "hip", "--rocm-path="+str(devel),
                    "--offload-arch=gfx1101", "-I"+str(SDK/"include"), "-I"+str(devel/"include"),
                    "-I"+str(SDK/"examples"), "-c", ROOT/"basicx_dev5/gpu"/source, "-o", obj],
                   cwd=target, env=env, check=True)
    subprocess.run([compiler, "-shared", "-Xlinker", "/Brepro", "-fuse-ld=lld", obj,
                    devel/"lib/amdhip64.lib", "-o", dll], cwd=target, env=env, check=True)
    with dll.open("rb") as stream:
        print(file_digest(stream,"sha256").hexdigest(), dll, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stable-devel", type=Path, required=True,
                        help="Path to the ROCm 10.2 _rocm_sdk_devel directory")
    parser.add_argument("--output", type=Path, default=ROOT/"results/rebuild")
    args = parser.parse_args()
    build("profile","profile.cu",NIGHTLY,args.output.resolve())
    build("owned","owned18.hip",args.stable_devel.resolve(),args.output.resolve())
