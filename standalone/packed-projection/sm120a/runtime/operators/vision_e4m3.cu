// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_runtime.h>
#include <stdint.h>
struct View { uint32_t* ptr; uint64_t words; };
#define ABI View a,View b,View c,View d,View y,uint32_t count,uint32_t rows,uint32_t heads,uint32_t dim,uint32_t padded,uint32_t page,uint32_t p5,uint32_t p6,uint32_t p7,float eps
__device__ uint32_t pair(float lo,float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi));
    return r;
}
__device__ float bf(const uint32_t* a,uint32_t i) {
    return __uint_as_float(((a[i/2]>>(16*(i&1)))&65535)<<16);
}
__device__ float bf_rne(float f) {
    uint32_t bits=__float_as_uint(f);
    return __uint_as_float((bits&0x7fffffff)>0x7f800000 ? (bits&0xffff0000)|0x00400000 : (bits+0x7fff+((bits>>16)&1))&0xffff0000);
}
__device__ float lane(const uint32_t* q,const float* cs,const float* sn,uint32_t kind,uint32_t row,uint32_t offset,uint32_t feat,uint32_t dim) {
    if(feat>=dim)return 0.0f;
    float v=bf(q,offset+feat);
    if(kind==2)return v;
    uint32_t half=dim/2;
    float r=feat<half ? -bf(q,offset+feat+half) : bf(q,offset+feat-half);
    return bf_rne(__fadd_rn(__fmul_rn(v,cs[row*dim+feat]),__fmul_rn(r,sn[row*dim+feat])));
}
extern "C" __global__ void spx_visual_qkv_rope_e4m3(ABI) {
    uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const uint32_t hw=padded/4,qw=rows*heads*hw,pw=((rows+page-1)/page)*heads*page*hw;
    uint32_t kind=0,head,row,f;
    if(i<qw) {
      f=(i%hw)*4; row=i/(heads*hw); head=(i/hw)%heads;
    } else {
      uint32_t offset=i-qw,inside=offset%pw;
      f=(inside%hw)*4; kind=1+offset/pw; row=(inside/(heads*page*hw))*page+(inside/hw)%page;
      head=(inside/(page*hw))%heads;
    }
    if(row>=rows||f>=dim){y.ptr[i]=0;return;}
    uint32_t offset=((row*3+kind)*heads+head)*dim;
    const float *cs=reinterpret_cast<const float*>(b.ptr),*sn=reinterpret_cast<const float*>(c.ptr);
    const float l0=lane(a.ptr,cs,sn,kind,row,offset,f,dim),l1=lane(a.ptr,cs,sn,kind,row,offset,f+1,dim),
        l2=lane(a.ptr,cs,sn,kind,row,offset,f+2,dim),l3=lane(a.ptr,cs,sn,kind,row,offset,f+3,dim);
    y.ptr[i]=pair(l0,l1)|(pair(l2,l3)<<16);
}
