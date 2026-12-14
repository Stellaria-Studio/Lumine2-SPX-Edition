# Run an original SPX model with your own backend

Windows x64 and Linux x86-64 share the BasicX device adapter, operator contracts, model commands and resident inference graph. Load an original Lumine 2 SPX MP3.5b1 or MP3.5b2 archive including its tokenizer and processor. You do not need a game client, running server, converted weights or BasicX sources. macOS includes operator and graph tools only.

Windows 和 Linux 使用同一套后端接口。整模型示例支持原始 MP3.5b1 和 MP3.5b2。开发者可以从同一份 CPU 或 GPU 示例开始，替换注册的操作。模型加载、分词、视觉前端、会话、KV 页、GDN 状态和生成由闭源运行组件管理。参考代码用于移植和验证，性能不代表产品。旧版应用不会加载开发者模块。

**Review before loading.** Model execution runs native code with your account privileges in a separate process without a sandbox. Use an isolated non-administrator account. Inspect the source, build it yourself, verify the resulting binary and record its SHA-256. Do not trust an author's digest alone. Native code can access inputs, weights and state. Neither registration nor execution grants production eligibility. GPU registration with `--local-gpu-sha256` also runs with your account privileges.

## Windows x64

Use standard x64 CPython 3.13, a virtual environment, x64 Developer PowerShell for Visual Studio 2022 and a compatible Torch / Torchvision pair. The tested pair was 2.9.1+cu130 / 0.24.1+cu130. Install the framework for your device before the other dependencies. For the CUDA example install the CUDA Toolkit with nvcc. Start at the root of the extracted ZIP.

```powershell
python -m pip install -r model-requirements.txt
$model = 'C:\models\MP3.5b2.spx'
python bin/basicx model inspect "$model" --verify > inventory.json
cl /nologo /utf-8 /std:c++17 /O2 /arch:AVX2 /openmp /EHsc /MT /LD /Iinclude examples\portable.cpp /Fe:portable.dll
Get-FileHash .\portable.dll -Algorithm SHA256
python bin/basicx backend register .\portable.dll --developer --name portable
$reviewed = 'replace_with_reviewed_sha256'
$env:OMP_NUM_THREADS = '8'
python bin/basicx model run "$model" --backend portable --device host --trust-sha256 $reviewed --budget-mib 10240 --prompt "What is 1 + 1?" --steps 2
```

Omit /arch:AVX2 on hosts without AVX2/F16C. CPU registration uses AppContainer. For a CUDA port, replace sm_120 with your target and supply your own image. Keep the DLL and your SDK directory intact. Use a new digest after every rebuild.

```powershell
nvcc -std=c++17 -O2 -arch=sm_120 --shared -Iinclude examples\portable_device.cu -o gpu.dll
Get-FileHash .\gpu.dll -Algorithm SHA256
$reviewed = 'replace_with_reviewed_sha256'
python bin/basicx backend register .\gpu.dll --developer --gpu --name gpu --local-gpu-sha256 $reviewed
python bin/basicx model run "$model" --backend gpu --device cuda.0 --trust-sha256 $reviewed --budget-mib 7680 --prompt "Move forward" --image frame.png --steps 2
```

## Linux x86-64

Use CPython 3.12 with a matching Torch and Torchvision build. Tested with Torch 2.12.1 and Torchvision 0.27.1. Use a ROCm build for AMD development. The reader needs libcrypto.so.3. Host registration requires Landlock and libseccomp.so.2. Extract with unzip to preserve executable bits.

```sh
python -m pip install -r model-requirements.txt
model=/absolute/path/to/MP3.5b2.spx
python bin/basicx model inspect "$model" --verify > inventory.json
g++ -std=c++17 -march=native -O3 -fno-strict-aliasing -fopenmp -shared -fPIC -Iinclude examples/portable.cpp -o portable.so
python bin/basicx backend register ./portable.so --developer --name portable
sha256sum portable.so
export REVIEWED=your_reviewed_sha256
export OMP_NUM_THREADS=6
python bin/basicx model run "$model" --backend portable --device host --trust-sha256 "$REVIEWED" --budget-mib 10240 --prompt "What is 1 + 1?" --steps 2
```

Compile one device variant for your GPU. The HIP port is provided as source and has not been qualified on AMD hardware. For HIP change the device argument to hip.0 and use the matching target and runtime.

```sh
nvcc -std=c++17 -arch=sm_89 -O2 -Xcompiler=-fPIC -shared -Iinclude examples/portable_device.cu -o gpu.so
# AMD alternative
# hipcc -x hip -std=c++17 -O2 -fPIC -shared --offload-arch=gfx1100 -Iinclude examples/portable_device.cu -o gpu.so
sha256sum gpu.so
export REVIEWED=your_reviewed_gpu_sha256
python bin/basicx backend register ./gpu.so --gpu --developer --name gpu --local-gpu-sha256 "$REVIEWED"
python bin/basicx model run "$model" --backend gpu --device cuda.0 --trust-sha256 "$REVIEWED" --budget-mib 7680 --prompt "Move forward" --image frame.png --steps 2
```

The scalar CPU fixture can take minutes per request. Keep the process alive until it prints a JSON receipt. Use the original archive, not an extracted tensor directory. The default context is 2048 rows. Explicit capacities must be multiples of 32. Size memory for packed weights, BF16 KV, activations and framework overhead. The working-set budget is not a process RSS limit. The host CPU fixture does not provide realtime control.

## Implementing a device

1. Start with the public headers, `examples/device_adapter.cuh` for driver callbacks, `examples/portable_contract.h` for shared validation and `examples/portable.cpp` or `examples/portable_device.cu` for the complete reference implementations. The standalone INT3 diagnostic alone cannot run the model. You may supply an operator library and an adapter separately with `--adapter`. Use unique IDs. Provide one compatible implementation for each call during qualification. A declaration alone cannot select an ambiguous or unqualified route.
2. Register V2 device, adapter and realizations. For ROCm use API `hip`, domain `BASICX_BACKEND_EXTERNAL`, ordinal 0 and a unique device key such as `hip.0`. For CUDA use API `cuda` and domain `BASICX_BACKEND_CUDA`. Set bit 0 of sharingFlags only if the adapter shares framework device addresses and streams. Select the visible device before startup. The framework and adapter must agree on device and driver. No opaque image handles in this profile.
3. Supply V3 query and execute. The host owns inputs and one destination. They are contiguous shared-address views on the selected device. The adapter owns requested workspace and queue resources. Use invocation.nativeStream even when it is the default stream. The provider must set its current device on the calling thread, finish access in waitCompletion even on failure, and honor cancellation. Release only adapter-owned resources. Device-local state stays with its session. Never cache raw addresses across requests.
4. Register the reviewed library and run the same command above with your own device and digest. Repeat the SHA argument in registration order for a separate adapter. When GPU sandboxing is unavailable, `--local-gpu-sha256` at registration explicitly authorizes trusted account-level execution as well.

```sh
python bin/basicx backend register ./my_backend.so --gpu --developer --name amd --local-gpu-sha256 "$REVIEWED"
python bin/basicx model run "$model" --device hip.0 --backend amd --budget-mib 10240 \
  --trust-sha256 "$REVIEWED" --prompt "Move forward" --image frame.png --steps 2
```

## Public view contract

Use four read views and one destination, rank 1, four-byte alignment, dense.le.row. I32 denotes packed 32-bit storage, F32 denotes floats. Unused views are one F32 word. The callback parameters are JSON with dimensions (eight unsigned integers, tail zero), scalar and effects. Query must return the matching effects. Only the owning session can issue a state operation. Check all extents, strides and layouts before accepting. The reference source gives exact shapes, code tables and page indexing for this profile. The names identify SPX operations and operand formats. They do not require a particular vendor instruction.

| Semantic | Contract |
| --- | --- |
| embedding.scaled_fp4_lookup | Token indices, E2M1 data and packed block scales. Dimensions give rows, vocabulary, width and group size. Output FP32. |
| matrix.int3_linear_mma_f16, matrix.nf3_linear_mma_f16, matrix.scaled_fp4_linear_mma_f16 | Packed half activation pairs, weight words and scales. Rows, outputs, reduction width, optional group. INT3 groups of 64. NF3 groups of 32 or 64. FP4 groups of 16 or 32. Apply the supplied outer scale for NVFP4. |
| quant.activation_blocks_i8_f32 | Each 32-element block produces a float scale followed by eight words of signed byte codes. |
| matrix.mxfp4_w3_linear_mmq_i8_tile16 | The preceding activation blocks and packed W3 lane data. Dimensions 4 and 5 (zero-based) select lane ordering and BF16 pair output. |
| ssm.gated_delta_chunk | Q, K, concatenated V/beta/log-decay rows, previous FP32 state. Steps, batch, key heads, value heads, key width, value width. Write output then successor state. |
| state.pack_paged_kv_wide | Write the indicated BF16 page rows only. Preserve all other rows. Positions precede the physical page table. |
| attention.paged_grouped_wide, attention.paged_partition_wave32_quad, attention.paged_partition_wave32_verify4 | FP32 query, packed K and V, positions and page table. Rows, query heads, width, KV heads, capacity, batch, page size and storage. Read through each inclusive causal position. |
| attention.merge_paged_wide | Stable maximum, denominator and weighted vector merge of 256-token partitions. |

Dense BF16 matmul, normalization, visual patches, rotary transforms, SDPA, convolution and pointwise operations use the same PyTorch device. Vision and text share packed projections. A device port needs those framework operations on its target as well as the registered regions. This profile uses eager single-sequence inference and BF16 paged KV. No automatic CPU emulation for an absent registration. This developer profile accepts MP3.5b1 and MP3.5b2. The W3 operation advertises distinct FP32 and packed BF16 destinations. A missing destination type is a missing implementation.

An incomplete worker returns a nonzero exit status and diagnostics. The receipt includes actual implementation counts, the first observed contract per semantic, model root, generated text, KV lengths and committed count. A missing implementation stops execution. Later requirements can depend on your input. Use the table and run both prompts. A successful call proves execution, not quality or speed. Check numerical error against an independent reference and evaluate task quality separately. Do not require token equality.

Powered by BasicX, Stellaria Studio. Public examples and headers use Apache-2.0. The runtime is binary-only under SCL-TP-1.0.
