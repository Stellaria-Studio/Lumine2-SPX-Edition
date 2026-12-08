// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

extern "C" __global__ void spx_visual_nvfp4_emulate(
    const __nv_bfloat16* __restrict__ act, __nv_bfloat16* __restrict__ result,
    int elements)
{
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    float x=idx<elements ? __bfloat162float(act[idx]) : 0.f;
    float a=fabsf(x);
    float m=a;
    #pragma unroll
    for (int delta=8;delta>0;delta>>=1)
        m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,delta,16));
    float scale = float(__nv_fp8_e4m3(fminf(fmaxf(m/6.0f,0.001953125f),448.0f)));
    float q=a/scale;
    unsigned i=(q>.25f)+(q>=.75f)+(q>1.25f)+(q>=1.75f)+(q>2.5f)+(q>=3.5f)+(q>5.0f);
    const float vals[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    if (idx<elements) result[idx]=__float2bfloat16_rn(copysignf(vals[i]*scale,x));
}
