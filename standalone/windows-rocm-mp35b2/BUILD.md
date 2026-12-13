# Building the Windows ROCm replay worker

This is a standalone experiment for one **AMD Radeon RX 7800M** on Windows
x64. The worker checks the exact adapter name at `ROCm0`. The HIP build targets
`gfx1101` and uses RDNA 3 wave32 BF16 WMMA intrinsics. Other adapters, multiple
active GPUs and other llama.cpp revisions have no validation here.

Use a separate build directory and a dedicated DLL directory. The SPX packed
matrices use ggml quantization types only to reserve storage. **Never load
`language.b2pack` in an ordinary llama.cpp build** or substitute a stock
`ggml-hip.dll`. A result from such a run could look plausible while using
incorrect weights.

## Prerequisites

- Windows x64, an AVX2-capable CPU and an AMD driver compatible with the
  locally installed ROCm 10.2.0 SDK.
- Visual Studio 2022 C++ Build Tools with a Windows SDK, CMake and Ninja.
  Use an **x64 Native Tools Command Prompt** where `cl`, `cmake`, `ninja` and
  `python` are on `PATH`. The build script needs Python 3.10+ with the standard
  library only.
- A complete Windows ROCm development tree, including `lib/llvm/bin/clang++.exe`,
  `lib/llvm/amdgcn/bitcode` and CMake packages for HIP, hipBLAS and rocBLAS.
  Keep the corresponding runtime and BLAS libraries, including hipBLASLt
  and kernel data for `gfx1101`, installed as a matching set. A driver alone
  lacks the compiler and device libraries.
- A clean [llama.cpp b13056 source archive](https://github.com/ggml-org/llama.cpp/archive/d7e1e799b8d5c0c510b6656e079df62fe4f889ac.zip)
  or checkout at [`d7e1e799b8d5c0c510b6656e079df62fe4f889ac`](https://github.com/ggml-org/llama.cpp/tree/d7e1e799b8d5c0c510b6656e079df62fe4f889ac).
  Extract it first. Use a short parent path for Windows path limits.
  The worker uses the release's `llama_batch_ext`, `mtmd` and vendored
  `nlohmann/json.hpp`. No separate JSON package, server or BasicX SDK is
  required.

## Build

Run from the directory containing this file. Set `LLAMA_SRC` to the extracted
folder with the top-level `CMakeLists.txt`, `B2_OUT` to a **new** short path
outside both checkouts and `ROCM_DEV` to the development tree (for example,
the `_rocm_sdk_devel` directory of a populated SDK). These are local paths.

```bat
python -B build.py --source "%LLAMA_SRC%" --out "%B2_OUT%" --rocm "%ROCM_DEV%" --jobs 4
```

The script verifies a digest of all 2,228 input files in the copied build
subset after normalizing CRLF. It patches only `%B2_OUT%\llama.cpp`.
The build has two Release configurations with the same pinned headers and
dynamic backend ABI.

1. MSVC builds the worker, the CPU backend, ggml, llama and mtmd together
   under `host`. OpenMP and optional server and UI targets are disabled.
2. ROCm Clang builds the HIP module under `hip`. Only its `ggml-hip.dll` joins
   the MSVC runtime. The module intercepts B2 matrix multiplication before
   standard dispatch and turns off fusion to keep these matrices out of
   regular quantized kernels.

The script stages `prefix_host.exe`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`,
`llama.dll`, `mtmd.dll` and `ggml-hip.dll` in `%B2_OUT%\bin`. No weights or AMD
redistributables are included. The HIP template compilation can be lengthy.
Reduce `--jobs` on memory-constrained hosts.

For a source-only check on any platform, supply `--prepare-only` and omit
`--rocm`. To inspect the generated build commands on Windows, supply
`--configure-only` with `--rocm`. Neither option stages a runnable directory.
After configuration the following commands check the host and the changed
HIP translation unit separately, without building all HIP templates.

```bat
cmake --build "%B2_OUT%\host" --target prefix_host --parallel 2
set "ROCM_PATH=%ROCM_DEV%"
set "HIP_PATH=%ROCM_DEV%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%ROCM_DEV%\lib\llvm\amdgcn\bitcode"
set "PATH=%ROCM_DEV%\bin;%PATH%"
ninja -C "%B2_OUT%\hip" -j 2 ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/ggml-cuda.cu.obj
```

## Local runtime

Keep AMD's runtime and kernel data together. For a split SDK set `ROCM_CORE`
and `ROCM_LIBS` to the matching `_rocm_sdk_core` and `_rocm_sdk_libraries`
directories. If one populated SDK tree contains both sets of libraries and
the required device data, both variables can point to that tree. In a new
command prompt, use the following local setup. The three application-local
DLL copies avoid accidentally resolving a different HIP runtime from
System32. Use only the trusted SDK from this build.

```bat
set "ROCM_PATH=%ROCM_CORE%"
set "HIP_PATH=%ROCM_CORE%"
set "PATH=%ROCM_CORE%\bin;%ROCM_LIBS%\bin;%PATH%"
copy /b "%ROCM_CORE%\bin\amdhip64_7.dll" "%B2_OUT%\bin\"
copy /b "%ROCM_CORE%\bin\amd_comgr.dll" "%B2_OUT%\bin\"
copy /b "%ROCM_CORE%\bin\rocm_kpack.dll" "%B2_OUT%\bin\"
```

Point [replay.py](replay.py) at `--runtime "%B2_OUT%\bin"` and the model
directory from [convert.py](convert.py). Use short ASCII paths for the native
worker's file arguments. Keep this directory free of other backend plugins.
The Python runner checks the converted files and B2 markers, supplies the
environment and validates dispatch logs. Compile and link checks alone
cannot qualify the device, numerical results or timing.

The worker holds one immutable model and accepts serial, single-image
requests over local pipes. It keeps a reusable text prefix of at most
1,024 tokens including the vision start, and discards the previous image
and decoded state. The joint batch contains 880 image rows and seven text
rows. It decodes at most 56 tokens. Unsupported layouts and kernel assertions
can terminate the process.

The same binary supports optional `--stream-vision`. This path is specific
to the 334-tensor projection from the pinned conversion. It maps a
921,686,656-byte page-locked host buffer, reserves 190,894,720 device bytes
for frequently used tensors and reuses 9,916,416 bytes of staging space
on one HIP stream. Expect 96 transfers totaling 730,791,936 bytes per frame.
The stream path disables graph replay and concurrent graph optimization.
This trades host memory and transfer time for lower dedicated GPU memory.
The standalone worker computes its prefix on the first request. The separate
priming step in the historical streaming benchmark is absent.

## Source comparison and verification scope

The earlier local HIP study also carried opt-in experiments in
`gated-delta-net-mma.cu` (GDN dispatch), `gated_delta_net.cu` (timers) and
`mmq.cu` (Q6 threshold). Its source tree contained a separate mtmd image
cache experiment in `tools/mtmd/mtmd.cpp`. The B2 experiment used the
standard b13056 mtmd interface and enabled none of those options. This build
keeps the release versions of all four files. The patch is confined to
`ggml/src/ggml-cuda/ggml-cuda.cu`, the three local headers, the host source
and an additional top-level CMake target. The generated dispatcher, written
with LF line endings, has SHA-256
`9e3376efa73b249ed0388ef1edcee68c3ac3efd322d5e8c8ad54a45efb40d04a`.

See [BENCHMARKS.md](BENCHMARKS.md) for the incremental link, GPU replay,
CPU checks and remaining verification scope. External llama.cpp
source and its [MIT license](https://github.com/ggml-org/llama.cpp/blob/d7e1e799b8d5c0c510b6656e079df62fe4f889ac/LICENSE)
remain in the private build tree. The SDK, models and their licenses are
obtained separately.
