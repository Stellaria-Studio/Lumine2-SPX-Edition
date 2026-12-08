// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Bounded panel staging: no persistent expanded weight cache.
extern "C" __global__ void spx_unpack_3bit_panel(
    const uint32_t* __restrict__ codes, const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ panel,
    int rows, int cols, int words_per_row, int scales_per_row,
    int group_size, int nf3)
{
    int row = blockIdx.y;
    int first = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (row >= rows || first >= cols) return;
    const uint32_t* packed = codes + size_t(row) * words_per_row;
    const __half* gain = scales + size_t(row) * scales_per_row;
    const float nf[4] = {.117f, .351f, .625f, 1.f};
    __nv_bfloat16 values[2];
    #pragma unroll
    for (int j=0; j<2; ++j) {
        int col=first+j;
        if (col>=cols) break;
        int bit=3*col, word=bit>>5, shift=bit&31;
        uint32_t code=packed[word]>>shift;
        if (shift>29 && word+1<words_per_row) code |= packed[word+1]<<(32-shift);
        code &= 7u;
        float x = nf3 ? ((code&4u) ? -nf[code&3u] : nf[code&3u]) : float(int(code^4u)-4);
        values[j]=__float2bfloat16_rn(x*__half2float(gain[col/group_size]));
    }
    __nv_bfloat16* out=panel+size_t(row)*cols+first;
    if (cols%2==0) *reinterpret_cast<__nv_bfloat162*>(out)=__halves2bfloat162(values[0],values[1]);
    else {
        out[0]=values[0];
        if (first+1<cols) out[1]=values[1];
    }
}
