# Standalone SPX packed projections

These CUDA components implement two SPX 3 packed projections used in the Lumine 2 MP 3.5a work.

- `w3-indexed` reads W3 codewords in canonical or lane order and supports a retained output index.
- `scaled-fp4-tile16` reads MXFP4 or NVFP4 weights and supports a partially filled K block.

Each component contains its StSL source, sealed SM89 PTX, parameter ABI, CMake build and a CUDA Driver test. Supply block-scaled INT8 activations and the original packed weights. The projection forms integer MMA operands in registers, accumulates in FP32 after applying block scales and writes FP32 or BF16 output. The selected component runs without a BasicX Runtime installation. Model loading, tokenization and session management belong to the caller.

Use the matching StSL SDK and its standard library to reproduce the shader. Add `-DBUILD_CUDA_SMOKE=ON` to compile the test when a CUDA toolkit and an SM89 device are available.

```sh
cmake -S w3-indexed -B build-w3 \
  -DSTSLC=/path/to/sdk/bin/stslc \
  -DSTSL_STDLIB=/path/to/sdk/share/stsl/stdlib \
  -DBUILD_CUDA_SMOKE=ON
cmake --build build-w3
ctest --test-dir build-w3 --output-on-failure
```

The RTX 4090 builds reproduced each sealed PTX byte for byte. Independent CUDA Driver tests verified 54 outputs for each component, including a partial input block for scaled FP4. The job identifiers were `dd356295-79f6-43e2-8c5f-de8d60b1a2c6` and `b8cc2068-306b-446b-a6be-92339ec3f81a`.

The component source is available under AGPL-3.0-or-later. The repository's SCL-TP notice applies to the separately distributed Stellaria SDK binaries. [AGPL license](LICENSE) · [SDK binary notice](../../SDK-BINARY-NOTICE.md)

For downstream integration, use the [SM89 community projection preview](community/README.md).
It includes a caller-owned CUDA Driver wrapper and deterministic source pack
builder with a file allowlist. It does not add a BasicX Runtime dependency.

MP 3.5a is the mixed-precision preset used for this Lumine 2 technical
preview. It is not a required model format or a promise that future SPX
models will use the same precision mix.

## Offline integration tools

These commands run on Python 3.10+ with only the standard library. They
do not download a model, load CUDA kernels, or start the SDK:

```sh
python community_pack.py inspect
python community_pack.py doctor
python community_pack.py verify --archive spx-mp35a-sm89-community.zip --expect-sha256 TRUSTED_RELEASE_SHA256
python community_pack.py check-rebuild w3-indexed build-w3/operator.ptx
python community_pack.py layout mxfp4 64 1152 4304
python -m unittest -v test_community_tools
```

* `inspect` emits the verified inventory, architecture and ABI entry names as
  JSON. `doctor` checks host tooling and optionally reads NVIDIA device metadata.
  It cannot establish driver-module compatibility, speed, or numeric correctness.
  Compute capability 12.0 identifies a family, not successful loading of an
  architecture-specific SM120a module. This archive still targets SM89 only.
* `check-rebuild` checks exact bytes of a PTX you have already produced with the
  component CMake / StSL instructions. A match is not a CUDA execution test.
* `layout` prints the same canonical shape restrictions and sizes as the C wrapper.
  `pack-fixture input.json output.bin WIDTH` generates a small interop test
  operand from a rectangular JSON matrix (one float list per activation row).
  It writes a little-endian FP32 scale and 32 signed INT8 values per block, with
  zero-filled tail lanes. This is a synthetic fixture helper, not the SDK
  activation path, not a checkpoint repacker, and not a numerical parity claim.

See [caller-owned integration](community/README.md#caller-owned-integration)
and the component ABI for buffer meanings. None of the commands grants
support for ROCm, llama.cpp, SASH, full-model execution, or Blackwell.

### Portable projection smoke

For a complete CPU-only integration fixture, including activations, packed
weights, scales, layout, expected FP32 results and per-file SHA-256:

```sh
python community_pack.py projection-fixture generate w3 fixture-w3
python community_pack.py projection-fixture verify w3 fixture-w3
python community_pack.py projection-fixture generate fp4 fixture-fp4
python community_pack.py projection-fixture verify fp4 fixture-fp4 --candidate-output my-result.bin
```

The fixtures are translated from the two published CUDA smokes, but this tool
does **not** use CUDA, HIP/ROCm, or model weights. Verification requires exact
packing bytes and independently checks all 54 CPU reference outputs. An
optional external result file must contain exactly 54 finite, row-major,
little-endian FP32 values, within absolute tolerance `1e-5`. Accepting such a
result proves only fixture numeric agreement, not how it was produced. Keep
the external result file outside the fixture directory.
