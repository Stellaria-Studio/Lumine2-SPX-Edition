# 在 Windows ROCm 上构建 MP3.5b2 回放程序

[English](BUILD.md) · [简体中文](BUILD.zh-CN.md)

程序启动时会检查 `ROCm0` 报告的设备名是否为 `AMD Radeon RX 7800M`。HIP 内核面向 `gfx1101`，使用 RDNA 3 的 wave32 BF16 WMMA 内建指令。目前只验证了这款显卡搭配 llama.cpp b13056 的单卡配置。

**切勿用原版 llama.cpp 或通用 `ggml-hip.dll` 加载 `language.b2pack`。** SPX 只借用 ggml 量化类型来分配存储空间。通用内核会误读打包权重，输出仍可能看似合理。

## 1. 准备工具链

- 使用 Windows x64、支持 AVX2 的 CPU 和兼容 ROCm 10.2.0 的驱动。
- 安装 Visual Studio 2022 C++ 生成工具、Windows SDK、CMake、Ninja 和 Python 3.10 或更高版本。[build.py](build.py) 只用 Python 标准库。
- 安装完整的 Windows ROCm SDK。确认包含 `lib/llvm/bin/clang++.exe`、`lib/llvm/amdgcn/bitcode` 以及 HIP、hipBLAS 和 rocBLAS 的 CMake 包。运行库、BLAS 库、hipBLASLt 及 `gfx1101` 内核数据须与 SDK 配套。只装驱动会缺少编译器和设备库。
- 解压 [b13056 源码包](https://github.com/ggml-org/llama.cpp/archive/d7e1e799b8d5c0c510b6656e079df62fe4f889ac.zip)，或检出提交 [`d7e1e799b8d5c0c510b6656e079df62fe4f889ac`](https://github.com/ggml-org/llama.cpp/tree/d7e1e799b8d5c0c510b6656e079df62fe4f889ac) 并保持源码干净。该版本提供 `llama_batch_ext`、`mtmd` 和 `nlohmann/json.hpp`，无需另装 JSON 包、服务器或 BasicX SDK。

## 2. 构建回放程序和 HIP 模块

在本目录打开 Visual Studio 的 **x64 Native Tools Command Prompt**，确认 `PATH` 中能找到 `cl`、`cmake`、`ninja` 和 `python`。设置下列环境变量时，尽量选用短路径以免超出 Windows 的路径长度限制。

| 变量 | 目录 |
|---|---|
| `LLAMA_SRC` | 干净的 llama.cpp 源码根目录，包含顶层 `CMakeLists.txt` |
| `B2_OUT` | 两个源码目录以外的新路径，**不要提前创建目录** |
| `ROCM_DEV` | ROCm 开发目录，通常为 `_rocm_sdk_devel` |

```bat
python -B build.py --source "%LLAMA_SRC%" --out "%B2_OUT%" --rocm "%ROCM_DEV%" --jobs 4
```

HIP 模板编译较慢，内存紧张时可调低 `--jobs`。脚本复制 2,228 个文件后，将 CRLF 按 LF 处理并校验摘要，只修改 `%B2_OUT%\llama.cpp` 下的副本。两套 Release 构建使用相同的头文件和动态后端 ABI。

| 构建目录 | 编译器 | 复制到 `%B2_OUT%\bin` 的文件 |
|---|---|---|
| `host` | MSVC | `prefix_host.exe`、`ggml.dll`、`ggml-base.dll`、`ggml-cpu.dll`、`llama.dll`、`mtmd.dll` |
| `hip` | ROCm Clang | `ggml-hip.dll` |

构建时禁用 OpenMP、服务器和界面目标。HIP 模块禁用算子融合，在常规分派前接管 B2 矩阵乘法，避免通用量化内核读取打包权重。构建产物不含权重或 AMD 运行库。

### 可选的构建检查

每次检查都要指定新的 `B2_OUT`。两种检查均不会生成可直接运行的程序目录。

- 在任意平台上，加 `--prepare-only` 并省略 `--rocm`，只校验源码并给副本打补丁。
- 在 Windows 上，加 `--configure-only` 并保留 `--rocm`，即可查看 CMake 生成的构建命令。配置完成后，运行以下命令即可链接主程序，并只编译改动过的 HIP 源文件。

```bat
cmake --build "%B2_OUT%\host" --target prefix_host --parallel 2
set "ROCM_PATH=%ROCM_DEV%"
set "HIP_PATH=%ROCM_DEV%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%ROCM_DEV%\lib\llvm\amdgcn\bitcode"
set "PATH=%ROCM_DEV%\bin;%PATH%"
ninja -C "%B2_OUT%\hip" -j 2 ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/ggml-cuda.cu.obj
```

## 3. 配置运行环境

新开命令提示符窗口，**重新设置 `B2_OUT`**，指向刚完成构建的目录。沿用构建时的可信 SDK。将 `ROCM_CORE` 指向 `_rocm_sdk_core` 目录，将 `ROCM_LIBS` 指向 `_rocm_sdk_libraries` 目录。如果同一套 SDK 目录包含全部运行库和设备数据，两个变量可指向同一根目录。保留内核数据的原始位置。

把以下三个 DLL 复制到推理程序所在目录，确保 Windows 优先加载它们，避免从 `System32` 加载其他版本的 HIP 运行库。`bin` 目录里不要混入其他后端插件。

```bat
set "ROCM_PATH=%ROCM_CORE%"
set "HIP_PATH=%ROCM_CORE%"
set "PATH=%ROCM_CORE%\bin;%ROCM_LIBS%\bin;%PATH%"
copy /b "%ROCM_CORE%\bin\amdhip64_7.dll" "%B2_OUT%\bin\"
copy /b "%ROCM_CORE%\bin\amd_comgr.dll" "%B2_OUT%\bin\"
copy /b "%ROCM_CORE%\bin\rocm_kpack.dll" "%B2_OUT%\bin\"
```

在同一窗口按[回放说明](README.zh-CN.md)转换模型并回放。运行 [replay.py](replay.py) 时，传入 `--runtime "%B2_OUT%\bin"`，并用 `--model` 指定 [convert.py](convert.py) 的输出目录。给原生程序传参时，请用只含 ASCII 字符的短路径。脚本会检查模型文件和 B2 标记、设置环境变量并核验分派日志。

## 请求限制和内存占用

每个推理进程固定加载一个模型，通过本地管道逐张处理图像。可缓存的文本前缀最多为 1,024 个 token，包括视觉起始标记。每次请求都会丢弃上一张图和此前的解码状态。合批预填充将 880 行图像向量和 7 行文本后缀放进同一批次，随后最多解码 56 个 token。遇到不支持的数据布局或内核断言失败时，进程可能终止。

无需重新编译即可启用 `--stream-vision`。该选项仅适用于指定模型转换出的视觉投影模块，其中包含 334 个张量。流式传输可降低显存占用，但会增加主机内存占用和传输时间。单条 HIP 流复用同一块暂存区，并禁用计算图回放和并发图优化。

| 用途 | 字节数 |
|---|---:|
| 映射到 GPU 的页锁定主机内存 | 921,686,656 |
| 常驻显存的高频张量 | 190,894,720 |
| GPU 暂存区 | 9,916,416 |
| 每帧传输 96 个矩阵的总量 | 730,791,936 |

早期流式测试在首次请求前计算文本前缀。本程序将这一步计入首次请求。

## 核对源码和验证范围

补丁修改 `ggml/src/ggml-cuda/ggml-cuda.cu`，并添加三个本地头文件、回放程序源码和一个顶层 CMake 目标。生成的分派器源码采用 LF 换行，预期 SHA-256 为
`9e3376efa73b249ed0388ef1edcee68c3ac3efd322d5e8c8ad54a45efb40d04a`。

早期 B2 测试使用标准 b13056 mtmd 接口，未启用四项本地实验。本次构建保留这四个文件的上游版本，分别为 `gated-delta-net-mma.cu`（GDN 分派）、`gated_delta_net.cu`（计时）、`mmq.cu`（Q6 阈值）和 `tools/mtmd/mtmd.cpp`（图像缓存）。

仅通过编译和链接无法确认 GPU 兼容性、数值精度或速度。[基准测试](BENCHMARKS.zh-CN.md) 记录了增量链接、GPU 回放和 CPU 抽检结果。尚未验证从零编译全部 HIP 目标文件的流程。

复制的 llama.cpp 源码及其 [MIT 许可证](https://github.com/ggml-org/llama.cpp/blob/d7e1e799b8d5c0c510b6656e079df62fe4f889ac/LICENSE) 保留在本地构建目录。SDK、模型和相应许可需另行获取。
