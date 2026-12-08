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
