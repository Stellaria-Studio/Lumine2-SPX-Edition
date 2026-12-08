// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// Independent Blackwell NVFP4 input layout: one warp per (row, 32 values).
extern "C" __global__ void spx_nv4_pack32(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ packed,
    uint8_t* __restrict__ factors, int live_rows, int padded_rows, int k)
{
    int l=threadIdx.x&31;
    int work=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int groups=k/32, row=work/groups, group=work%groups;
    if(row>=padded_rows)return;
    float v=row<live_rows ? __bfloat162float(x[size_t(row)*k+32*group+l]):0.f;
    float abs_v=fabsf(v), high=abs_v;
    for(int d=16;d>0;d>>=1)high=fmaxf(high,__shfl_xor_sync(0xffffffff,high,d));
    float wanted=fmaxf(high*(1.0f/6.0f),0.001953125f);
    int exponent=ilogbf(wanted);
    float s=ldexpf(1.0f,exponent);
    if(s<wanted)s*=2.0f;
    s=fminf(s,256.0f);
    float t=abs_v/s;
    unsigned q=(t>.25f)+(t>=.75f)+(t>1.25f)+(t>=1.75f)+(t>2.5f)+(t>=3.5f)+(t>5.0f);
    q|=(__float_as_uint(v)>>28)&8;
    unsigned hi=__shfl_xor_sync(0xffffffff,q,1);
    if(!(l&1)) packed[size_t(row)*(k/2)+16*group+l/2]=(uint8_t)(q|(hi<<4));
    if(l==0) {
        int blockcols=(groups*2+3)/4;
        int sg=group*2;
        int off=((row/128*blockcols + sg/4)*32 + row%32)*16 + (row%128)/32*4 + sg%4;
        uint8_t bits=__nv_fp8_e4m3(s).__x;
        factors[off]=bits;factors[off+1]=bits;
    }
}
