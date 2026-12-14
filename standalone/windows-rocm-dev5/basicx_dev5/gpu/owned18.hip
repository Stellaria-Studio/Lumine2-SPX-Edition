// SPDX-License-Identifier: Apache-2.0
#define spx_owned_submit spx_baseline_submit
#include "owned.hip"
#undef spx_owned_submit
namespace {
#include "variants.hpp"
}
extern "C" __declspec(dllexport) int spx_owned_submit(
    hipStream_t s, int op, const unsigned* dims, float scale,
    const void* a,const void* b,const void* c,const void* d,
    void* out,uint64_t wp,uint64_t sp) {
    static const int mask=[](){const char* e=std::getenv("SPX_VARIANTS");return e?std::atoi(e):0;}();
    if(!dims || !a || !out)return -1;
    OwnedViews v{};
    for(int i=0;i<8;i++)v.p.d[i]=dims[i];
    v.p.scale=scale;
    v.a=(const float*)a;v.b=(const float*)b;v.c=(const float*)c;v.d=(const float*)d;
    v.out=(float*)out;v.weightPitch=wp;v.scalePitch=sp;
    const unsigned m=dims[0],n=dims[1];
    if(op==5 && (mask&1) && m>=16 && n%32==0)
        quantize_wave<<<(m*n+255)/256,256,0,s>>>(v);
    else if(op==4 && (mask&2) && m>=16 && n%8==0 && dims[2]%1024==0 && dims[3]==32)
        w3_packed_tile<8,8,2><<<dim3(n/8,(m+7)/8),128,0,s>>>(v);
    else if(op==9 && (mask&12) && n==16 && dims[2]==256 && dims[3]==4 && dims[4]%32==0){
        if(mask&8)attention_online<4,2><<<m,128,0,s>>>(v);
        else attention_online<4,1><<<m,128,0,s>>>(v);
    }else if(op==6 && (mask&16) && m>=16 && dims[4]==128 && dims[5]==128)
        delta_half<16><<<dim3(dims[3],8),32,0,s>>>(v);
    else return spx_baseline_submit(s,op,dims,scale,a,b,c,d,out,wp,sp);
    return int(hipGetLastError());
}
