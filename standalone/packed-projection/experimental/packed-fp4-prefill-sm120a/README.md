# SM120a temporary row-major FP4 panel (experimental)

Decodes one MXFP4 or NVFP4 projection to a temporary BF16 panel suitable
for batched GEMM. This does not implement a native FP4 Tensor Core GEMM
or the W3 lane layout, and must not persist expanded weights.

    nvcc -O3 --fmad=false -arch=sm_120a --cubin operator.cu -o operator.cubin

Launch spx_unpack_fp4_panel with grid (ceil(cols/256), rows, 1) and block
(128,1,1). Arguments are CUDA pointers to packed uint32 words, uint8 group
scales, and the BF16 output [rows, cols], then signed int32 rows, cols,
words per row, scale bytes per row, group size, and NVFP4 selector (0=MXFP4,
1=NVFP4), and FP32 outer scale. The caller validates sizes and forbids
buffer aliasing. Use E8M0 group scales for MXFP4 and E4M3 for NVFP4.
