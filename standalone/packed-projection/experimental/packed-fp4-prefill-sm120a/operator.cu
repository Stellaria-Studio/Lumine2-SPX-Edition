// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
extern "C" __global__ void spx_unpack_fp4_panel(
    const uint32_t* __restrict__ codes, const unsigned char* __restrict__ gains,
    __nv_bfloat16* __restrict__ out, int rows, int cols, int words_per_row,
    int scales_per_row, int group_size, int use_nvfp4, float outer)
{
    int row=blockIdx.y;
    int col=(blockIdx.x*blockDim.x+threadIdx.x)*2;
    if (row>=rows || col>=cols) return;
    const uint32_t* words=codes+size_t(row)*words_per_row;
    const unsigned char* scales=gains+size_t(row)*scales_per_row;
    __nv_bfloat16* dst=out+size_t(row)*cols+col;
    const float e2m1[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    __nv_bfloat16 y[2];
    #pragma unroll
    for(int j=0;j<2;++j){
        if(col+j>=cols)break;
        int c=col+j;
        unsigned code=(words[c>>3]>>(4*(c&7)))&15u;
        unsigned scale_byte=scales[c/group_size];
        float scale;
        if(use_nvfp4){
            __nv_fp8_e4m3 fp;
            fp.__x=scale_byte;
            scale=float(fp);
        } else scale=__uint_as_float(scale_byte<<23);
        float weight=copysignf(e2m1[code&7u],code&8u ? -1.f:1.f);
        y[j]=__float2bfloat16_rn(weight*scale*outer);
    }
    if(cols%2==0) *reinterpret_cast<__nv_bfloat162*>(dst)=__halves2bfloat162(y[0],y[1]);
    else {
        dst[0]=y[0];
        if(col+1<cols)dst[1]=y[1];
    }
}
