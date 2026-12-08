# SM120a vision activation rounding (experimental)

This independent operator emulates block-scaled NVFP4 activation rounding.
It emits BF16 for an interoperable reference GEMM, not a packed NVFP4
allocation or an FP4 Tensor Core launch. The 16-value block shares one rounded
E4M3 scale, and values use round-to-nearest-even E2M1 thresholds.

    nvcc -O3 --fmad=false -arch=sm_120a --cubin operator.cu -o operator.cubin

Launch spx_visual_nvfp4_emulate with grid (ceil(elements/256), 1, 1) and
block (256, 1, 1). Arguments are contiguous BF16 input and output device
buffers and the signed 32-bit element count. Row lengths must be divisible
by 16 so group scales never cross a row boundary. Buffers must not alias.
