"""Build an isolated b13056 HIP worker without modifying the llama.cpp checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
COMMIT = "d7e1e799b8d5c0c510b6656e079df62fe4f889ac"
# The 2,228 files actually consumed from the release, with CRLF normalized.
INPUTS = ("CMakeLists.txt", "LICENSE", "cmake", "ggml", "include", "licenses", "src",
          "tools/mtmd", "vendor")
TREE_SHA256 = "09430f7fb9d3204ceb2179448e3866db6db2481611978ba659c030e1ceb6b907"
HOST_TARGET = """
if (SPX_B2_HOST)
    add_executable(prefix_host prefix_host.cpp)
    target_compile_features(prefix_host PRIVATE cxx_std_17)
    target_compile_definitions(prefix_host PRIVATE NOMINMAX)
    target_compile_options(prefix_host PRIVATE /utf-8)
    target_link_libraries(prefix_host PRIVATE llama ggml mtmd vendor::nlohmann)
endif()
"""


def dispatcher(source):
    def edit(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise ValueError(f"Missing or ambiguous b13056 patch anchor: {before}")
        source = source.replace(before, after)

    # Fusion runs before compute_forward. It must never interpret B2 as Q3/Q4/Q5.
    edit('static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");',
         'static const bool disabled = true; // B2 weights require the unfused dispatcher.')
    forward = "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {\n"
    edit(forward, '#include "b2.cuh"\n\n' + forward + """    if (ggml_cuda_b2(ctx, dst)) {
        if (b2stream::enabled()) b2stream::pace(ctx, int(dst->src[1]->ne[1]));
        return true;
    }
    b2stream::Staged staged;
    if (b2stream::enabled()) dst = staged.prepare(ctx, dst);
""")
    alloc = "static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer("
    edit(alloc, '#include "vision_stream.cuh"\n\n' + alloc)
    edit("    ggml_cuda_set_device(buft_ctx->device);\n\n    void * dev_ptr;", """    ggml_cuda_set_device(buft_ctx->device);
    if (size == b2stream::allocation && buft_ctx->device == 0 && b2stream::enabled())
        return b2stream::allocate(buft);

    void * dev_ptr;""")
    # A single scratch slot relies on ordered submission without graph replay.
    edit("    if (graph->is_enabled()) {", "    if (!b2stream::enabled() && graph->is_enabled()) {")
    edit("    if (!enable_graph_optimization) {", "    if (b2stream::enabled() || !enable_graph_optimization) {")
    # Explicit async copies can bypass the buffer callbacks. Route mapped
    # tensors through ggml's checked fallback after earlier work has retired.
    for op in ("set", "get"):
        for suffix in ("", "_2d"):
            fn = f"ggml_backend_cuda_{op}_tensor{suffix}_async"
            start = source.index("static void " + fn + "(")
            body = source[start:source.index("\n}", start)]
            anchor = "    CUDA_CHECK(cudaMemcpy"
            if body.count(anchor) != 1:
                raise ValueError(fn)
            args = ", n_copies, stride_tensor, stride_data" if suffix else ""
            fallback = f"""    if (b2stream::is_mapped(buf)) {{
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_backend_tensor_{op}{suffix}(tensor, data, offset, size{args});
        return;
    }}
"""
            edit(body, body.replace(anchor, fallback + anchor))
    return source


def prepare(source, out):
    source = source.resolve(strict=True)
    if out.is_relative_to(source) or out.is_relative_to(HERE):
        raise ValueError("Choose a new build directory outside the source trees")
    out.mkdir(parents=True, exist_ok=False)
    root = out / "llama.cpp"
    root.mkdir()
    for name in INPUTS:
        src, dst = source / name, root / name
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)

    # Check the copy used by the build, including unmodified supporting kernels.
    tree = hashlib.sha256()
    for name in sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()):
        data = (root / name).read_bytes().replace(b"\r\n", b"\n")
        tree.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    if tree.hexdigest() != TREE_SHA256:
        raise ValueError(f"Expected clean llama.cpp b13056 ({COMMIT}), got tree {tree.hexdigest()}")

    cuda = root / "ggml/src/ggml-cuda"
    target = cuda / "ggml-cuda.cu"
    patched = dispatcher(target.read_text(encoding="utf-8"))
    target.write_text(patched, encoding="utf-8", newline="\n")
    for name in ("b2.cuh", "b2_wmma.cuh", "vision_stream.cuh"):
        shutil.copyfile(HERE / name, cuda / name)
    shutil.copyfile(HERE / "prefix_host.cpp", root / "prefix_host.cpp")
    with (root / "CMakeLists.txt").open("a", encoding="utf-8", newline="\n") as cmake:
        cmake.write(HOST_TARGET)
    print(f"Prepared {root} from llama.cpp {COMMIT}", flush=True)
    return root


def build(args, root, out):
    sdk = args.rocm.resolve(strict=True)
    llvm = sdk / "lib/llvm"
    for item in (llvm / "bin/clang++.exe", llvm / "bin/clang.exe", sdk / "lib/cmake/hip",
                 sdk / "lib/cmake/hipblas", sdk / "lib/cmake/rocblas"):
        if not item.exists():
            raise FileNotFoundError(item)
    for tool in ("cl", "cmake", "ninja"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool}. Use an x64 Visual Studio Developer Command Prompt.")
    env = dict(os.environ, VSLANG="1033", ROCM_PATH=str(sdk), HIP_PATH=str(sdk), HIP_PLATFORM="amd",
               HIP_DEVICE_LIB_PATH=str(llvm / "amdgcn/bitcode"), PATH=str(sdk / "bin") + os.pathsep + os.environ["PATH"])
    common = ["cmake", "-G", "Ninja", "-S", str(root), "-DCMAKE_BUILD_TYPE=Release",
              "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF",
              "-DGGML_CCACHE=OFF", "-DGGML_OPENMP=OFF", "-DLLAMA_BUILD_TESTS=OFF",
              "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_SERVER=OFF",
              "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_COMMON=OFF",
              "-DLLAMA_BUILD_NUMBER=13056", f"-DLLAMA_BUILD_COMMIT={COMMIT[:9]}"]
    # Compile the worker and runtime together with MSVC. Only the HIP module
    # needs ROCm clang, which ggml-hip uses as a C++ compiler on Windows.
    host, hip = out / "host", out / "hip"
    subprocess.run(common + ["-B", host, "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl",
                   "-DGGML_CPU=ON", "-DGGML_HIP=OFF", "-DLLAMA_BUILD_MTMD=ON", "-DSPX_B2_HOST=ON"],
                   env=env, check=True)
    subprocess.run(common + ["-B", hip, "-DGGML_CPU=OFF", "-DGGML_HIP=ON", "-DAMDGPU_TARGETS=gfx1101",
                   f"-DCMAKE_PREFIX_PATH={sdk}", f"-DCMAKE_C_COMPILER={llvm / 'bin/clang.exe'}",
                   f"-DCMAKE_CXX_COMPILER={llvm / 'bin/clang++.exe'}",
                   "-DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types"], env=env, check=True)
    if args.configure_only:
        return
    for directory, target in ((host, "prefix_host"), (hip, "ggml-hip")):
        subprocess.run(["cmake", "--build", directory, "--target", target, "--parallel", str(args.jobs)],
                       env=env, check=True)
    runtime = out / "bin"
    runtime.mkdir()
    for name in ("prefix_host.exe", "llama.dll", "mtmd.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll"):
        shutil.copyfile(host / "bin" / name, runtime / name)
    shutil.copyfile(hip / "bin/ggml-hip.dll", runtime / "ggml-hip.dll")
    print(f"Built {runtime}. See BUILD.md for ROCm runtime setup.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Clean extracted llama.cpp b13056 source")
    parser.add_argument("--out", type=Path, required=True, help="New directory outside both source trees")
    parser.add_argument("--rocm", type=Path, help="ROCm development tree containing lib/llvm and lib/cmake")
    parser.add_argument("--jobs", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Verify inputs and patch the copy only")
    mode.add_argument("--configure-only", action="store_true", help="Stop after CMake configuration")
    args = parser.parse_args()
    if not args.prepare_only and (os.name != "nt" or not args.rocm or args.jobs < 1):
        parser.error("Build on Windows with --rocm DIR and a positive --jobs count")
    out = args.out.resolve()
    root = prepare(args.source, out)
    if not args.prepare_only:
        build(args, root, out)


if __name__ == "__main__":
    main()
