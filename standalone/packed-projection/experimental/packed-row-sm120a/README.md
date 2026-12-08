# Experimental small-batch packed projection

This SM120a reference reads row-major INT3, NF3 group-32/group-64,
MXFP4, or NVFP4 directly. It never pre-expands the matrix.
It is not the SDK batch-GEMM or decode executor.

```sh
nvcc -cubin -arch=sm_120a -O3 operator.cu -o operator.cubin
```

Launch `spx_packed_linear_row` on the caller's CUDA stream with block
(128,1,1), grid (ceil(N/4),1,1), and zero dynamic shared memory.
The first four parameters are device pointers to packed weight words,
scales, one BF16 activation of length K, and BF16 output of length N.
The remaining arguments are signed 32-bit N, K, weight row stride in
32-bit words, scale row stride in bytes, quantization group size, codec,
and a float outer scale. The caller verifies all lengths and non-aliasing.

| Codec | Encoding | Group | Scale |
| --- | --- | --- | --- |
| 0 | INT3, signed codes | 64 | FP16 |
| 1 | NF3 | 32 or 64 | FP16 |
| 2 | MXFP4 | 32 | UE8M0 |
| 3 | NVFP4 | 16 | UE4M3 |

For codec 0/1, row stride must contain at least ceil(3*K/32) words and
2*ceil(K/group) scale bytes. For 2/3 use ceil(K/8) words and ceil(K/group)
scale bytes. Keep the real stride from the tensor metadata; scale rows may
be padded. Supply outer scale 1 for codecs 0–2, and the positive finite
tensor scale for codec 3. Only finite scales and activations are supported.
This is a single-row operation with FP32 accumulation and BF16 output.
