// SPDX-License-Identifier: Apache-2.0
// Standalone launcher for caller-owned PyTorch tensors on the caller's current
// HIP stream. No BasicX invocation, registry callbacks or borrowed device views.
#include "portable_device.cu"
#include <rocwmma/rocwmma.hpp>
namespace {
#include "delta.hpp"
#include "gemv.hpp"
}
#define BX_MIXED 1
#include "../perf/projection.hpp"
namespace {
#include "w3exact_kernel.hpp"
#include "prefill_tile.hpp"
#include "int3tile_kernel.hpp"
#include "attention_prefill.hpp"
#include "attention_decode.hpp"
#include "morefast_panel.hpp"
#include "i3fast_owned.hpp"
#include "direct.hpp"
#include "finish.hpp"
#include "verify_rows.hpp"

// One pass for Q/K rotation and padding of all three vision heads.
// Every output has the same strides as F.pad on the original BSHD tensors.
__global__ void vision_rotate_pad(const uint16_t* src,const float* co,const float* si,
                                  uint16_t* out,unsigned rows){
    const unsigned r=blockIdx.x, j=threadIdx.x+256*blockIdx.y;
    const unsigned h=j/80, col=j%80, i=r*72+col;
    const unsigned offset=r*1280+j, page=rows*1280;
    if(col>=72){
        out[offset]=out[page+offset]=out[page*2+offset]=0;
        return;
    }
    const unsigned a=r*3456+h*72+col;
    const unsigned b=col<36?a+36:a-36;
    #pragma unroll
    for(unsigned p=0;p<2;p++){
        float x=fromBF(src[p*1152+a]), y=fromBF(src[p*1152+b]);
        // On gfx1101 even __fmul_rn followed by + can contract to v_fmac.
        // The reference stores both FP32 products before the addition.
        float left=x*co[i],right=(col<36?-y:y)*si[i];
        asm("" : "+v"(left),"+v"(right));
        float z=left+right;
        out[p*page+offset]=toBF(z);
    }
    out[page*2+offset]=src[a+2304];
}

// One thread per channel and time. Consume BF16 directly, preserving the
// original four FP32 multiply-adds. No padded input or FP32 sequence buffer.
__global__ void causal_four(OwnedViews v) {
    const unsigned col=blockIdx.x*128+threadIdx.x;
    const unsigned t=blockIdx.y, pitch=8192;
    const auto *x=(const uint16_t*)v.a;
    const auto *prev=(const uint16_t*)v.b+col*4;
    const auto *w=(const uint16_t*)v.c+col*4;
    float y=0;
    #pragma unroll
    for (int j=0;j<4;++j) {
        int pos=int(t)+j-3;
        auto a=pos<0 ? prev[pos+4] : x[pos*pitch+col];
        y=fmaf(fromBF(a),fromBF(w[j]),y);
    }
    const uint16_t z=toBF(y);
    ((uint16_t*)v.out)[t*pitch+col]=v.d?((const uint16_t*)v.d)[z]:z;
}

// For a BF16 input, the entire reference SiLU is a 128 KiB table.
// Multiply, round to BF16, convert to FP16, and put the activation in the
// final WMMA tile without saving the two intermediate model-size buffers.
__global__ void direct_swiglu(const uint16_t *gate,const uint16_t *up,const uint16_t *table,
                             _Float16 *dst,unsigned k){
    const unsigned r=blockIdx.y, j=blockIdx.x*128+threadIdx.x;
    if(j>=k/8) return;
    using B8=uint16_t __attribute__((ext_vector_type(8)));
    using H8=_Float16 __attribute__((ext_vector_type(8)));
    const unsigned src=r*(k/8)+j;
    const B8 g=((const B8*)gate)[src], u=((const B8*)up)[src];
    H8 a;
    #pragma unroll
    for(int i=0;i<8;++i)a[i]=(_Float16)round_model(fromBF(table[g[i]])*fromBF(u[i]));
    const unsigned target=(r/16*(k/16)+j/2)*32+(r%16)*2+j%2;
    ((H8*)dst)[target]=a;
}
}
extern "C" __declspec(dllexport) int spx_owned_submit(
    hipStream_t s, int op, const unsigned* dims, float scale,
    const void* a, const void* b, const void* c, const void* d,
    void* out, uint64_t wp, uint64_t sp) {
    if (!a || !out || !dims || op<0 || op>22) return -1;
    OwnedViews v{};
    for (int i=0; i<8; ++i) v.p.d[i]=dims[i];
    v.p.scale=scale;
    v.a=(const float*)a; v.b=(const float*)b; v.c=(const float*)c; v.d=(const float*)d;
    v.out=(float*)out; v.weightPitch=wp; v.scalePitch=sp;
    const unsigned m=dims[0],n=dims[1];
    static const int units=[]() {
        const char *e=std::getenv("BX_GPU_UNITS");
        return e ? std::atoi(e) : 3;
    }();
    if (!m || !n) return -2;
    if (op>=1 && op<=3 && launch_gemv_fast(v,s,op)) {}
    else if (op>=1 && op<=3 && (launch_verifier<6>(v,s,op) || launch_verifier<8>(v,s,op))) {}
    else if (op==1 && (units&64) && d && launch_i3fast(v,s,const_cast<void*>(d))) {}
    else if (op==1 && m>=48 && (units&16) && launch_i3_panel<3,2,2,1>(v,s)) {}
    else if (op==1 && eligible(v,op)) { if (!fast(v,s,false,nullptr)) return -3; }
    else if ((op==2 || op==3) && (units&64) && launch_morefast(v,s,op)) {}
    else if ((op==2 || op==3) && (units&8) && launch_prefill_tile(v,s,op)) {}
    else if ((op==2 || op==3) && eligible_more(v,op)) { if (!run_ext(v,s,false,nullptr,op)) return -4; }
    else if (op==4 && m==1 && launch_w3_exact_tile<1,8,2>(v,s)) {}
    else if (op==4 && (m==6 || m==8 || m>=16) && launch_w3_exact_tile<8,8,2>(v,s)) {}
    else if (op<=4) project<<<dim3(op ? n:m,op ? (m+3)/4:1),128,0,s>>>(v,op);
    else if (op==5) quantize<<<(m*n/32+127)/128,128,0,s>>>(v);
    else if (op==6) { if (!launch_delta_fast(v,s)) return -5; }
    else if (op==7) storeKV<<<m,128,0,s>>>(v);
    else if (op==8 && launch_attention_decode(v,s)) {}
    else if (op==9 && (units&32) && launch_attention_fast(v,s)) {}
    else if (op==12) {
        if (!b || !c || n!=8192) return -6;
        causal_four<<<dim3(64,m),128,0,s>>>(v);
    }
    else if (op==13) {
        if (n%16) return -7;
        direct_pack<<<dim3((n+1023)/1024,m),128,0,s>>>((const uint16_t*)a,(_Float16*)out,m,n);
    }
    else if (op==14) {
        if (!direct_project(v,s)) return -8;
    }
    else if (op==18) {
        if(m%16 || n%16 || wp<n*3/8) return -10;
        dim3 grid((n+63)/64,m/16);
        if(dims[2]==3){
            if(wp<n/2 || wp%4)return -10;
            if(dims[3])nibble_reorder<true,true><<<grid,128,0,s>>>((const unsigned char*)a,(unsigned*)out,m,n,wp);
            else nibble_reorder<true><<<grid,128,0,s>>>((const unsigned char*)a,(unsigned*)out,m,n,wp);
        }
        else if(dims[3])nibble_reorder<false,true><<<grid,128,0,s>>>((const unsigned char*)a,(unsigned*)out,m,n,wp);
        else nibble_reorder<false><<<grid,128,0,s>>>((const unsigned char*)a,(unsigned*)out,m,n,wp);
    }
    else if(op==19){
        if (!b || !c || n%16) return -11;
        direct_swiglu<<<dim3((n+1023)/1024,m),128,0,s>>>((const uint16_t*)a,(const uint16_t*)b,
                          (const uint16_t*)c,(_Float16*)out,n);
    }
    else if (op==20) {
        if(!shuffle_scales(v,s))return -12;
    }
    else if (op==21) {
        if(!b || !c || n!=3456)return -13;
        vision_rotate_pad<<<dim3(m,5),256,0,s>>>((const uint16_t*)a,v.b,v.c,(uint16_t*)out,m);
    }
    else if (op==22) {
        if(!b || !c || ((uintptr_t)a&15) ||
           !(launch_verifier<1,true>(v,s,dims[4]) ||
             launch_verifier<6,true>(v,s,dims[4]) ||
             launch_verifier<8,true>(v,s,dims[4])))return -14;
    }
    else if (op>=15) {
        if (!finish_ops(v,s,op)) return -9;
    }
    else attention<<<dim3(m*n,(op==8 || op==11) ? (dims[4]+255)/256:1),128,0,s>>>(v,op);
    return int(hipGetLastError());
}
