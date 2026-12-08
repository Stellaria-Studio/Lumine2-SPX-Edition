# SM120a temporary INT3/NF3 panel (experimental)

This operator decodes one row-major projection into BF16 for a batched GEMM.
The output is scratch and must not become a persistent expanded model cache.
It is not a native INT3 Tensor Core matmul. Supported formats are signed INT3
and NF3 with FP16 group scales.

    nvcc -O3 -arch=sm_120a --cubin operator.cu -o operator.cubin

Launch spx_unpack_3bit_panel with grid (ceil(cols/256), rows, 1) and
block (128, 1, 1). Inputs are uint32 packed words and FP16 scales. Output is
contiguous BF16 [rows, cols]. Integer arguments follow in this order: rows,
cols, words per row, scales per row (in FP16 elements), group size, and
NF3 flag (0=INT3, 1=NF3). The caller validates group size, shape, and byte
length before launch; device buffers must not alias.
