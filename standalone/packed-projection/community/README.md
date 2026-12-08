# SPX MP 3.5a community projection preview (SM89)

This source-inclusive pack lets a CUDA application call two **frozen projection
operators** on a verified SM89 GPU (RTX 4090). It contains the previously
published StSL source, sealed PTX, reflection ABI, smoke tests, and a thin,
optional CUDA Driver wrapper. It does **not** contain BasicX Runtime, the model,
a checkpoint loader, a graph executor, a production activation packer, tuned
runtime policies, or end-to-end inference. It is not a drop-in loader for
llama.cpp, SASH, or another engine. **SM120/SM120a is not included or certified**;
do not reuse the SM89 result as evidence for a Blackwell execution path.

## Verify and build

From the top of the unpacked archive (or `standalone/packed-projection` in Git):

```sh
python3 community_pack.py verify
cmake -S community -B build/community
cmake --build build/community
```

The command verifies the pack's byte identities, not authorship or licensing.
Obtain the archive from a trusted release and compare its published SHA-256.
Check an archive before extracting it with
`python3 community_pack.py verify --archive /path/to/spx-mp35a-sm89-community.zip`.
The verifier rejects duplicate, unexpected, or non-regular members.
A packager can reproduce the archive with
`python3 community_pack.py build /path/to/spx-mp35a-sm89-community.zip`.
CUDA Driver headers/libraries are needed to build the wrapper. Local host-only
argument tests can run without CUDA: configure with `-DSPX_COMMUNITY_HOST_TESTS=ON`,
build, and run `ctest --test-dir build/community --output-on-failure`. These
tests mock the driver; they are not a GPU qualification. See [the original
component guide](../README.md) for source rebuild and on-device smoke tests.
Running the sealed PTX does not require the StSL compiler.

## Caller-owned integration

1. Use a current CUDA context on an SM89 device. Load the selected sealed
   `operator.ptx` into a `CUmodule` yourself.
2. Call `spx_mp35a_required_words` to obtain the exact input/output buffer
   sizes for the shape, then allocate those buffers in the chosen context. The
   query does not touch CUDA and is checked against the same rules as launch.
   Call
   `spx_mp35a_launch` from
   [spx_mp35a_projection.h](spx_mp35a_projection.h). It checks the supported
   domain, prepares the reflected launch parameters and enqueues the
   projection on your stream without synchronizing. Device ownership,
   valid pointers, actual allocation sizes and lifetime are caller
   responsibilities. Check the return value and eventual stream completion.
3. The wrapper supports canonical row-based weights, no retained indices,
   dense row-major FP32 output, and 32-wide activation scaling. It does
   not expose the frozen kernel's alternate lane layouts or paired BF16
   stores. Use the unmodified [reflection ABI](../w3-indexed/abi.json) for
   any independently verified integration extensions.

All buffer extents are in 32-bit words; use the following layout. Let (M)
be activation rows, (N) output columns, (K) the input width and
(G=ceil(K/32)).

| Tensor | Canonical storage |
| --- | --- |
| Activations | `M*G*9` words. Each contiguous 32-input block uses FP32 scale bits in the first word, followed by eight words of four signed INT8 lanes each (lowest-index lane in least significant byte). Zero-fill lanes past K. |
| W3 weights | `N*G*3` words. Consecutive 3-bit codewords within each row, least significant bits first. W3 requires K divisible by 32. Keep W3 codewords as packed data. |
| FP4 weights | `N*ceil(K/8)` words. Eight native FP4 codewords per word, lowest-index code in least significant nibble. This wrapper requires K divisible by 16. |
| Weight scales | `N*ceil(K/(4*S))` words, where S is the scale block width. Each word stores four scale bytes, lowest-index scale first. W3 and MXFP4 use S=32 and exponent scale bytes. NVFP4 uses S=16 and finite E4M3 scale bytes. Set the argument `weight_multiplier` to the model's factor for NVFP4, or 1 for W3/MXFP4; it only affects S=16. |
| Output | `M*N` words of contiguous FP32. It must not overlap any input. |

The exact packing example for the published numerical smokes lives in
[packed_projection_smoke.c](../w3-indexed/packed_projection_smoke.c). Those
smokes use small artificial data; do not use their input constructors as an
MP 3.5a checkpoint reader or a production quantizer.

## License boundary

Stellaria-authored source in this pack, including corresponding source for
the sealed kernels, is provided under
[AGPL-3.0-or-later](../LICENSE). Alternatively, a separate written Stellaria
Commercial License (SCL) may be obtained from Stellaria Studio. This archive
does not grant that commercial license. The BasicX SDK's SCL-TP terms cover
its separately distributed binaries and do not apply to this pack. The
repository's Apache-licensed adapter and vendored components retain their
own terms and are not bundled here.
