# Build the MP3.5b2 replay worker on Windows ROCm

[English](BUILD.md) · [简体中文](BUILD.zh-CN.md)

The worker requires `ROCm0` to report `AMD Radeon RX 7800M`. Its `gfx1101`
kernels use RDNA 3 wave32 BF16 WMMA intrinsics. Testing covers only this GPU
running alone with llama.cpp b13056.

**Never load `language.b2pack` with stock llama.cpp or a stock
`ggml-hip.dll`.** SPX uses ggml quantization types only to reserve storage.
Standard kernels can misread the weights and produce plausible output.

## 1. Prepare the toolchain

- Use Windows x64, an AVX2 CPU and a driver compatible with ROCm 10.2.0.
- Install Visual Studio 2022 C++ Build Tools, Windows SDK, CMake, Ninja
  and Python 3.10+. [build.py](build.py) uses only the standard library.
- Install the full Windows ROCm SDK. Check for `lib/llvm/bin/clang++.exe`,
  `lib/llvm/amdgcn/bitcode` and CMake packages for HIP, hipBLAS and rocBLAS.
  Match the runtime, BLAS libraries, hipBLASLt and `gfx1101` kernel data
  to the SDK. The driver alone lacks the compiler and device libraries.
- Extract the [b13056 archive](https://github.com/ggml-org/llama.cpp/archive/d7e1e799b8d5c0c510b6656e079df62fe4f889ac.zip)
  or use a clean checkout of [`d7e1e799b8d5c0c510b6656e079df62fe4f889ac`](https://github.com/ggml-org/llama.cpp/tree/d7e1e799b8d5c0c510b6656e079df62fe4f889ac).
  It supplies `llama_batch_ext`, `mtmd` and `nlohmann/json.hpp`.
  No separate JSON package, server or BasicX SDK is required.

## 2. Build the worker and HIP module

In this directory, open an **x64 Native Tools Command Prompt** with `cl`,
`cmake`, `ninja` and `python` on `PATH`. Set these variables to short paths
to avoid Windows path limits.

| Variable | Directory |
|---|---|
| `LLAMA_SRC` | Clean llama.cpp root containing the top-level `CMakeLists.txt` |
| `B2_OUT` | A path that does **not yet exist**, outside both source trees |
| `ROCM_DEV` | ROCm development tree, typically `_rocm_sdk_devel` |

```bat
python -B build.py --source "%LLAMA_SRC%" --out "%B2_OUT%" --rocm "%ROCM_DEV%" --jobs 4
```

Compiling HIP templates can take time. Lower `--jobs` if memory is tight.
The script verifies a digest of 2,228 copied files with CRLF normalized
and patches only `%B2_OUT%\llama.cpp`. Both Release builds share the same
headers and dynamic backend ABI.

| Build | Compiler | Files copied to `%B2_OUT%\bin` |
|---|---|---|
| `host` | MSVC | `prefix_host.exe`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `llama.dll`, `mtmd.dll` |
| `hip` | ROCm Clang | `ggml-hip.dll` |

The build disables OpenMP, server and UI targets. The HIP module disables
fusion and intercepts B2 matrix multiplication before standard dispatch
to keep packed weights out of ordinary quantized kernels. The build includes
no weights or AMD runtime files.

### Optional build checks

Each check needs a new `B2_OUT`. Neither stages a runnable worker.

- `--prepare-only` without `--rocm` verifies and patches the copy on any platform.
- `--configure-only` with `--rocm` generates Windows build commands. To check
  the host link and compile only the changed HIP translation unit, run
  these commands next.

```bat
cmake --build "%B2_OUT%\host" --target prefix_host --parallel 2
set "ROCM_PATH=%ROCM_DEV%"
set "HIP_PATH=%ROCM_DEV%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%ROCM_DEV%\lib\llvm\amdgcn\bitcode"
set "PATH=%ROCM_DEV%\bin;%PATH%"
ninja -C "%B2_OUT%\hip" -j 2 ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/ggml-cuda.cu.obj
```

## 3. Set up the runtime

In a new command prompt, **set `B2_OUT` again** to the completed build
and use the same trusted SDK. Point `ROCM_CORE` to `_rocm_sdk_core` and
`ROCM_LIBS` to `_rocm_sdk_libraries`. For a unified SDK, both can point to
the root containing the libraries and device data. Keep kernel data in place.

Copy these DLLs beside the worker so Windows loads them before any HIP
runtime in `System32`. Keep `bin` free of other backend plugins.

```bat
set "ROCM_PATH=%ROCM_CORE%"
set "HIP_PATH=%ROCM_CORE%"
set "PATH=%ROCM_CORE%\bin;%ROCM_LIBS%\bin;%PATH%"
copy /b "%ROCM_CORE%\bin\amdhip64_7.dll" "%B2_OUT%\bin\"
copy /b "%ROCM_CORE%\bin\amd_comgr.dll" "%B2_OUT%\bin\"
copy /b "%ROCM_CORE%\bin\rocm_kpack.dll" "%B2_OUT%\bin\"
```

Follow the [README](README.md) in the same window. Pass [replay.py](replay.py)
`--runtime "%B2_OUT%\bin"` and the [convert.py](convert.py) output as
`--model`. Use short ASCII paths. The runner checks model files and B2
markers, sets the environment and verifies dispatch logs.

## Request and memory limits

One process serves one fixed model over local pipes, one image at a time.
It caches up to 1,024 prefix tokens including the vision start and discards
prior images and decoded state. Joint prefill combines 880 image rows and
seven text rows. Decoding produces at most 56 tokens. Unsupported layouts
or failed kernel assertions can stop the worker.

Use `--stream-vision` with the same build and the pinned 334-tensor vision
projector. It trades host memory and transfer time for lower GPU memory use.
One HIP stream reuses the staging buffer with graph replay and concurrent
graph optimization disabled.

| Resource | Bytes |
|---|---:|
| Mapped, page-locked host buffer | 921,686,656 |
| Frequently used tensors on the GPU | 190,894,720 |
| GPU staging buffer | 9,916,416 |
| 96 matrix transfers per frame | 730,791,936 |

The earlier streaming benchmark primed the prefix separately. This worker
includes that work in the first request.

## Verify the source and results

The patch updates `ggml/src/ggml-cuda/ggml-cuda.cu` and adds three headers,
the worker source and a top-level CMake target. With LF line endings,
the generated dispatcher should have SHA-256
`9e3376efa73b249ed0388ef1edcee68c3ac3efd322d5e8c8ad54a45efb40d04a`.

The earlier B2 run used the standard b13056 mtmd API with four experiments
disabled. This build keeps the release versions of `gated-delta-net-mma.cu`
(GDN dispatch), `gated_delta_net.cu` (timers), `mmq.cu` (Q6 threshold)
and `tools/mtmd/mtmd.cpp` (image cache).

Compilation and linking alone cannot establish GPU support, accuracy or speed.
[Benchmarks](BENCHMARKS.md) document the incremental link, GPU replays and
CPU checks. A full HIP build without cached objects remains unverified.

The copied llama.cpp sources and [MIT license](https://github.com/ggml-org/llama.cpp/blob/d7e1e799b8d5c0c510b6656e079df62fe4f889ac/LICENSE)
stay in the local build tree. Obtain the SDK, models and their licenses separately.
