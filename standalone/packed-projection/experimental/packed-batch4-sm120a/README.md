# SM120a short-batch packed projection (experimental)

The independent `spx_packed_linear_batch4` entry reads the same packed
row-major weights as the sibling single-row experimental operator and shares
their decoding across two to four activations. It supports INT3, NF3-32,
NF3-64, MXFP4, and NVFP4. This is not the W3 lane format.

Build with CUDA Toolkit 13.1:

    nvcc -O3 -arch=sm_120a --cubin operator.cu -o operator.cubin

Use grid `((n+3)/4, 1, 1)` with integer division and block `(128,1,1)`.
Arguments in order: device pointers to words, scales, BF16 input
`[batch, k]`, and BF16 output `[batch, n]`; signed 32-bit values for
output dimension `n`, input dimension `k`, words and scale bytes per weight
row, quantization group size, and codec ID; FP32 outer scale; signed 32-bit
batch size (2–4). Codec IDs are 0=INT3, 1=NF3, 2=MXFP4, 3=NVFP4. The same
scale conventions and nonaliasing requirements as the single-row operator
apply. Callers must reject malformed layouts before launching. Reduction
and rounding match the sibling operator per activation.
