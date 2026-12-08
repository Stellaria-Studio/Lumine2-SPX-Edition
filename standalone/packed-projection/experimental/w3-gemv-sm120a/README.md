# Experimental W3 single-row projection

This is a reproducible SM120a reference operator, not the SDK projection or an
end-to-end MP 3.5a runner. It directly reads the released model's
`mxfp4-lanes-v1` W3 weights. The kernel does not require a BasicX Runtime.

Build in a CUDA 13.1 developer terminal with an available host compiler:

```sh
nvcc -cubin -arch=sm_120a -O3 operator.cu -o operator.cubin
cuobjdump --dump-elf-symbols operator.cubin
python smoke.py operator.cubin
```

Launch entry `spx_w3_gemv_bf16` with block x=128 and grid x=ceil(N/4),
remaining dimensions 1, zero dynamic shared memory and the caller's CUDA stream.
The parameters are the packed 32-bit weight words, packed 32-bit scale words,
an input K-element BF16 row, an output N-element BF16 row, then positive signed
32-bit N and K. N must be divisible by 8 and K by 128. The packed part sizes are
3*N*K/8 and N*K/32 bytes respectively. The W3 tensor must declare
`group_size=32`, `scale_encoding=UE8M0`, and tensor scale 1. Pointers must
refer to non-overlapping allocations in the current CUDA context and remain
valid until completion. This kernel covers BF16 activations, not the SDK's
activation-packing, batched-prefill or speculative-decode path.
