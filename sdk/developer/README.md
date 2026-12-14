# BasicX SDK · 0B01-dev5

[整模型开发与接口说明](MODEL.md) · Windows x64 使用 CPython 3.13，Linux x86-64 使用 CPython 3.12。两者可用同一份公开 CPU 或 GPU 示例接入原始 MP3.5b1 和 MP3.5b2。整模型进程只运行明确授权的本地模块。macOS 提供算子及计算图工具。

开发验收包。包含闭源执行组件、公开 C 接口、模型读取器、开发命令、示例和原有 0B01 Inference / Live 集成文件。模型、驱动和外部编译器另备。请完整解压到用户可执行的目录，在根目录运行。开发注册只影响本机的开发测试。

## 用原始 SPX 开始

准备 Python 3.10+、CMake 3.20+、C 编译器和原始 MP3.5b2.spx。Reader 无需 PyTorch、GGUF 或预先转换权重。Linux x86-64 推荐 Ubuntu 22.04 或兼容环境，需 Landlock、libcrypto.so.3、libseccomp.so.2 和非 root 账号。macOS 使用 Apple Silicon，需系统提供 sandbox-exec。首次校验会完整读取权重。

```sh
model=/path/to/MP3.5b2.spx
python3 bin/basicx model inspect "$model" --verify > inventory.json
cmake -S examples -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
idx=$(python3 -c 'import json; ts=json.load(open("inventory.json"))["tensors"]; print(min((t for t in ts if t["codec"]=="INT3" and t["group"]==64 and t["layout"]=="dense.le.row"),key=lambda t:t["bytes"])["index"])')
build/reader "$model" "$idx"
module=build/libhost.so
if [ "$(uname)" = Darwin ]; then module=build/libhost.dylib; fi
python3 bin/basicx backend register "$module" --developer --name lab
python3 bin/basicx backend validate lab
python3 bin/basicx backend evaluate lab --model "$model" --index "$idx" --profile baseline
python3 bin/basicx backend evaluate lab --model "$model" --index "$idx" --profile candidate --candidate host.int3.grouped
python3 bin/basicx backend evaluate lab --model "$model" --index "$idx" --batch 4 --trials 5 --profile hybrid
python3 bin/basicx backend report lab > result.json
```

Linux 还可直接运行 `python3 examples/qualify.py "$model"`。脚本在临时目录编译正确实现与故意反号的对照，校验模型、三个配置、错误拒绝、报告回读、模块替换失效和 CPU 隔离。它按权重描述选取示例，编号随文件变化。

Windows x64 请用带 C++ 工具链的 Developer PowerShell。保留临时盘至少一份模型的可用空间。AppContainer 只获得暂存副本的读取和执行权限，模型缓存的 ACL 保持原样。

```powershell
cmake -S examples -B build -A x64
cmake --build build --config Release
$model = "D:\Models\MP3.5b2.spx"
$info = python bin/basicx model inspect $model | ConvertFrom-Json
$idx = ($info.tensors | Where-Object { $_.codec -eq 'INT3' -and $_.group -eq 64 } | Sort-Object bytes | Select-Object -First 1).index
build\Release\reader.exe $model $idx
python bin/basicx backend register build\Release\host.dll --developer --name lab
python bin/basicx backend evaluate lab --model $model --index $idx
python bin/basicx backend report lab
```

## 从一个算子扩展到一种新设备

对照 `include/BasicX/BasicXBackendExtension.h` 和 `examples/int3.h`。模块只实现需要的枚举函数。C++ 用 extern "C" 导出，按索引从零枚举。宿主传入 ABI 版本和结构大小。填好一项返回 1，结束返回 0。UTF-8 错误消息须限长，标识符使用不含空格的可打印 ASCII。跨 ABI 禁止抛异常。

| 导出函数 | 实现者和责任 |
| --- | --- |
| basicx_describe_device_v2 | 设备维护者声明 API、架构、驱动、ordinal、波宽、内存、队列和物理能力 |
| basicx_describe_adapter_v2 | 适配器按宿主请求创建流、分配、复制、等待、释放和退役。可声明 importBuffer，当前示例走受控上传 |
| basicx_describe_realization_v2 | 算子作者声明语义、实现 ID、逐输入输出格式、形状、资源和 Provider V1 回调 |

已有 host 设备可直接提供实现。复用其他适配器时用 `--adapter /path/to/adapter.so` 一并注册，设备描述和适配器可组合在该文件内。两者的 deviceKey 必须一致。每个实现用不同 ID。不要注册重复设备。connected 只代表宿主能找到连接，质量和性能需另测。请求的工作域为 Backend 常量，不能套用 Framework 枚举。

External、Provider 和 StSL 共享上述 ABI。库包装器用 BASICX_EXTENSION_PROVIDER。StSL 实现用 BASICX_EXTENSION_STSL，传入编译器生成的原始 code、executionContractJson、target、nativeEntry 和 targetPackDigest 及相关身份。宿主按官方 StSL ExecutionContract 校验工件、线程组和共享内存。当前仍需要适配器提供执行回调。SDK 没有附带 StSL 编译器。

## HIP / CUDA 设备示例

```sh
hipcc -x hip -std=c++17 -shared -fPIC --offload-arch=gfx1100 -O3 -Iinclude examples/device.cu -o hip.so
python3 bin/basicx backend register ./hip.so --name amd --developer --gpu
python3 bin/basicx backend evaluate amd --device hip.0 --model "$model" --index "$idx" --batch 4
# CUDA 可另行构建，按设备替换架构
nvcc -arch=sm_89 -std=c++17 -shared -Xcompiler=-fPIC -O3 -Iinclude examples/device.cu -o cuda.so
```

两种并行宽度共享同一语义和适配器。HIP 路径为接口示例，尚未在 ROCm 编译或实机验收。Linux 的 --gpu 需要可用的 Bubblewrap、用户命名空间、驱动、系统可解析的依赖以及计算设备权限。它显式授予隔离进程访问可用计算设备的权限。受限容器可能仅支持 CPU。Windows AppContainer 在本次环境中未能获得 CUDA 设备。切勿绕过隔离直接加载未知 DLL。


### 仅用于自己审查过的本地设备模块

Windows 的默认 AppContainer 可能无法访问 CUDA。以下命令仅适合你自行编译并核对过的代码。用 x64 Developer PowerShell 构建，按设备选择架构。先核对文件来源，再把审查过的 SHA‑256 传给注册命令。

```powershell
nvcc -O3 -shared -arch=sm_120 -Iinclude examples/device.cu -o device.dll
$sha = (Get-FileHash .\device.dll -Algorithm SHA256).Hash
python bin/basicx backend register device.dll --name gpu --developer --gpu --local-gpu-sha256 $sha
python bin/basicx backend evaluate gpu --model $model --index $idx --batch 4 --profile candidate --candidate cuda.0.int3.128 --repeat 4
```

这个选项会让专用开发进程以当前用户权限运行，模块能访问该用户的数据。摘要只固定版本，不能说明代码可信。若同时提供 adapter，按模块、adapter 顺序分别传两次摘要。默认隔离失败时不会自动改用此模式。任一文件更新后须重新注册。不要用管理员账号加载插件。

## 不用下载模型也能开始

先按上述命令编译 examples。下列命令使用 Linux 路径。Windows 用 python 和 build/Release/views.dll，macOS 用 build/libviews.dylib。仅需 SDK、Python 和编译工具。

```sh
python3 bin/basicx backend requirements
python3 examples/graph.py graph.json
python3 bin/basicx run --profile baseline --graph graph.json
python3 bin/basicx backend register build/libviews.so --name views --developer
python3 bin/basicx backend evaluate views --graph graph.json --sessions 2 --repeat 16 --trials 11
python3 examples/verify_graph.py build/libviews.so
```

requirements 给出可声明的无状态语义及接口上限。某个设备是否可执行取决于实际模块、形状和资源。示例计算 (1+2)/(4×1)，两条独立分支共享一个除法后继。baseline 不加载外部代码。hybrid 默认与完整 StSL CPU 路线对照，按实测收益决定采用或留在基线。candidate 可指定按节点顺序以 + 连接的实现 ID 以复现一次诊断。示例包含错误输出、形状不匹配、通用跨步与连续实现。

### 为自己的实现准备输入

1. 在 BasicXBackendExtension.h 的 V2 枚举中声明输入和输出、物理存储类型、编码、布局、对齐和资源上界。实现 ID 最多 63 个可打印 ASCII 字符，保留 stsl. 前缀及 + 分隔符。参见 views.c。
2. 按 BasicXBackendCall.h 同时导出 basicx_query_v3 和 basicx_execute_v3。查询时 invocation 为空，仅检查约束。rank=0 可在声明中表示动态秩。查询返回 0 可拒绝当前形状。执行按顺序借用输入与输出。workspace 独立于输出，由宿主管理，最大对齐为 256。所有指针和句柄仅在本次调用及对应完成事件内有效。禁止保留或自行释放。失败和取消后也要排空工作。
3. 可选 basicx_resource_v3 将分配令牌映射为地址、设备缓冲或图像句柄。原生资源用 byteOffset、byteLength、allocationBytes、access 和 aliasGroup 声明范围。重叠写入、未授权副作用以及缺少搬运路径的跨设备依赖会被拒绝。插件内存分配和队列由同一适配器负责。
4. 以 graph.py 为例，按拓扑顺序填写 nodes。每个节点指定 semantic、可选 parameters、inputs、outputs。dependencies 引用前序下标，按顺序在显式输入之后追加前序输出。最后一项是唯一终点，expected 为每个终点输出的独立参考字节。图文件限 16 MiB、128 节点，最多 256 个组合。每次默认工作集 256 MiB。
5. 内联张量提供 shape、dtype（BasicXExternalTensorDataType）、codec、可选 layout、strides（字节）、bits、group、scale。输入 hex 用小写小端字节。默认 dense.le.row。INT4 等打包值使用存储容器的形状和步幅并明确 bits。模型字段输入使用 {"tensor":索引,"field":字段序号}，通过 --model 指定 SPX。F32 默认最大绝对误差 1e-3、相对 L2 1e-4，其余类型按字节精确比较，包含填充。不可用这些诊断代替模型能力评估。

### 用真实压缩权重组合外部实现和原生实现

```sh
python3 examples/weight_graph.py "$model" weighted.json
python3 bin/basicx backend evaluate lab --model "$model" --graph weighted.json --profile candidate --candidate host.int3.grouped+stsl.cpu.add --repeat 4
```

该示例把原始权重字和比例字直接映射到输入，独立 Reader 只读取参考列。--index 是固定输入的单层诊断，标量参考不授予速度资格。p50_ms 和 p95_ms 包含整次任务、资源、等待及比较，不含进程启动。--sessions 在同一 RuntimeCore 重发请求，cached_plan 表示复用了通过资格检查的方案，cached_rejections 表示已有负反馈。backend report 只回读开发记录，不跨进程恢复执行权限。

integration/ 保留 0B01 Inference、Live 和服务客户端，按各自文档连接服务。开发图不向正式模型进程加载模块，不包含旧版 Metal 专用投影探针。开发图的性能不能作为整模型推理成绩。保留许可证和 SDK-BINARY-NOTICE.md。
