// SPDX-License-Identifier: Apache-2.0
// All operands live on the calling graph's stream. Keep WMMA reductions in
// FP32 and fuse the optional vision bias and only the final BF16 conversion.
// A gate and its up projection may read the same packed activation.
__global__ void direct_pack(const uint16_t *src, _Float16 *dst, unsigned m, unsigned k) {
    const unsigned r=blockIdx.y, j=blockIdx.x*128+threadIdx.x;
    if(j>=k/8) return;
    using B8=unsigned short __attribute__((ext_vector_type(8)));
    using H8=_Float16 __attribute__((ext_vector_type(8)));
    const B8 b=((const B8*)src)[size_t(r)*(k/8)+j];
    H8 a;
    #pragma unroll
    for(int i=0;i<8;i++) a[i]=(_Float16)fromBF(b[i]);
    const unsigned t=(r/16*(k/16)+j/2)*32+(r%16)*2+j%2;
    ((H8*)dst)[t]=a;
}

#include "nibbles.hpp"
// Convert immutable scales once, in the order the WMMA lanes read them.
// Preserve the mixed provider's group-specific float scale, including
// the outer scale for e4m3. Padded source pitches are in bytes.
template<int Op,int G>
__global__ void direct_scales(OwnedViews v) {
    const unsigned cols=v.p.d[1]/G;
    const unsigned lane=threadIdx.x&15, g=blockIdx.x*16+threadIdx.x/16;
    if (g>=cols) return;
    const unsigned char *s=(const unsigned char*)v.a+size_t(blockIdx.y*16+lane)*v.scalePitch;
    float f;
    if constexpr(Op==1) f=float(((const _Float16*)s)[g]);
    else f=morefast_scale<Op,G>(s,g,v.p.scale);
    ((float*)v.out)[(blockIdx.y*cols+g)*16+lane]=f;
}
static bool shuffle_scales(OwnedViews v,Stream s) {
    const auto *d=v.p.d;
    const unsigned n=d[0],k=d[1],op=d[2],g=d[3];
    if(n%16 || !g || k%g || v.scalePitch<(k/g)*(op==3?1:2))return false;
    dim3 grid((k/g+15)/16,n/16);
    if(op==1 && g==64)direct_scales<1,64><<<grid,256,0,s>>>(v);
    else if(op==2 && g==64)direct_scales<2,64><<<grid,256,0,s>>>(v);
    else if(op==3 && g==16)direct_scales<3,16><<<grid,256,0,s>>>(v);
    else if(op==3 && g==32)direct_scales<3,32><<<grid,256,0,s>>>(v);
    else return false;
    return true;
}
// rocWMMA 2.2.2, using the gfx11 register ABI directly to preserve the
// application-specific low-bit packing and the order of per-group reductions.
__device__ __forceinline__ F32x8 spx_rocwmma(F16x16 a,F16x16 b,F32x8 acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    using W=rocwmma::detail::amdgcn_wmma<rocwmma::float16_t,rocwmma::float16_t,float,16,16,16>;
    auto x=W::exec(__builtin_bit_cast(W::ARegsT,a),__builtin_bit_cast(W::BRegsT,b),
                   __builtin_bit_cast(W::CRegsT,acc));
    return __builtin_bit_cast(F32x8,x);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,acc);
#endif
}
template<int Op,int G,int R,int C,int Waves,bool Nibbles=false,bool Pre=false,bool Roc=false>
__global__ void direct_panel(OwnedViews v) {
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x&15, odd=(threadIdx.x>>4)&1;
    const unsigned col=(blockIdx.x*Waves+threadIdx.x/32)*16*C+lane;
    if(col>=n) return;
    const unsigned tile=blockIdx.y*R*16;
    const _Float16 *a[R];
    const unsigned char *w[C], *s[C];
    #pragma unroll
    for(int r=0;r<R;r++){
        unsigned row=min(m-1,tile+16*r+lane);
        a[r]=(const _Float16*)v.a+((row/16)*k+(row%16))*16;
    }
    #pragma unroll
    for(int c=0;c<C;c++){
        const unsigned id=col+16*c<n?col+16*c:col;
        w[c]=(const unsigned char*)v.b+size_t(id)*v.weightPitch;
        if constexpr(Nibbles)
            w[c]=(const unsigned char*)((const unsigned*)v.b+(size_t(id/16)*(k/8))*16+lane*(Roc?2:1));
        if constexpr(Pre) s[c]=(const unsigned char*)((const float*)v.c+(id/16)*(k/G)*16+lane);
        else s[c]=(const unsigned char*)v.c+size_t(id)*v.scalePitch;
    }
    F32x8 sum[R][C]{};
    for(unsigned g=0;g<k/G;g++){
        F32x8 dots[R][C]{};
        auto step=[&](auto j) {
            F16x16 x[R];
            const unsigned off=g*G+j.value*16;
            #pragma unroll
            for(int r=0;r<R;r++)
                __builtin_memcpy(&x[r],__builtin_assume_aligned(a[r]+off*16,16),32);
            #pragma unroll
            for(int c=0;c<C;c++){
                F16x16 b;
                if constexpr (Nibbles)
                    b=nibble_decode<Op,Roc>((const unsigned*)w[c]+(off/8)*16);
                else if constexpr (Op==1)
                    b=i3_codes<j.value,1>((const unsigned*)w[c]+6*g);
                else
                    b=morefast_unpack<Op>(w[c]+off/16*(Op==3?8:6));
                #pragma unroll
                for(int r=0;r<R;r++)
                    dots[r][c]=Roc?spx_rocwmma(x[r],b,dots[r][c]):
                        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[r],b,dots[r][c]);
            }
        };
        step(std::integral_constant<int,0>{});
        if constexpr(G>=32) step(std::integral_constant<int,1>{});
        if constexpr(G==64){
            step(std::integral_constant<int,2>{});
            step(std::integral_constant<int,3>{});
        }
        #pragma unroll
        for(int c=0;c<C;c++){
            float f;
            if constexpr(Pre) f=((const float*)s[c])[g*16];
            else if constexpr(Op==1) f=float(((const _Float16*)s[c])[g]);
            else f=morefast_scale<Op,G>(s[c],g,v.p.scale);
            #pragma unroll
            for(int r=0;r<R;r++) sum[r][c]+=dots[r][c]*f;
        }
    }
    #pragma unroll
    for(int c=0;c<C;c++){
        const unsigned ch=col+16*c;
        if(ch<n){
            const float bias=v.d?fromBF(((const uint16_t*)v.d)[ch]):0.f;
            #pragma unroll
            for(int r=0;r<R;r++){
                #pragma unroll
                for(int j=0;j<8;j++){
                    const unsigned row=tile+r*16+2*j+odd;
                    if(row<m) ((uint16_t*)v.out)[size_t(row)*n+ch]=toBF(sum[r][c][j]+bias);
                }
            }
        }
    }
}

template<int Op,int G,int R=3,int C=2,int Waves=2,bool Nibbles=false>
static void direct_launch(OwnedViews v,Stream stream) {
    dim3 grid((v.p.d[1]+16*C*Waves-1)/(16*C*Waves),(v.p.d[0]+16*R-1)/(16*R));
    if constexpr(Nibbles) {
        if(v.p.d[6]) {
            direct_panel<Op,G,R,C,Waves,true,true><<<grid,32*Waves,0,stream>>>(v);
            return;
        }
    }
    direct_panel<Op,G,R,C,Waves,Nibbles><<<grid,32*Waves,0,stream>>>(v);
}

template<int Op,int G,int R,int C,int W>
static void roc_tile(OwnedViews v,Stream s) {
    dim3 grid((v.p.d[1]+16*C*W-1)/(16*C*W),(v.p.d[0]+16*R-1)/(16*R));
    if(v.p.d[6]) direct_panel<Op,G,R,C,W,true,true,true><<<grid,32*W,0,s>>>(v);
    else direct_panel<Op,G,R,C,W,true,false,true><<<grid,32*W,0,s>>>(v);
}
template<int Op,int G>
static bool roc_shape(OwnedViews v,Stream s) {
    switch(v.p.d[7]) {
        case 1:roc_tile<Op,G,3,2,2>(v,s);break;
        case 2:roc_tile<Op,G,2,3,2>(v,s);break;
        case 3:roc_tile<Op,G,5,1,4>(v,s);break;
        case 4:roc_tile<Op,G,4,1,4>(v,s);break;
        case 5:roc_tile<Op,G,6,1,2>(v,s);break;
        default:return false;
    }
    return true;
}
static bool direct_project(OwnedViews v,Stream stream) {
    const auto *d=v.p.d;
    const int op=d[4];
    if(!d[0] || !d[1] || !d[2] || d[1]%16 || d[2]%16 ||
        !v.b || !v.c || (uintptr_t(v.a)&15) || (uintptr_t(v.c)&1) ||
        ((uintptr_t(v.b)|v.weightPitch)&3)) return false;
    if(d[7]){
        if(!d[5] || v.weightPitch<d[2]/2 || (uintptr_t(v.b)&7))return false;
        if(op==1 && d[3]==64 && d[2]%64==0)return roc_shape<1,64>(v,stream);
        if(op==2 && d[3]==64 && d[2]%64==0)return roc_shape<2,64>(v,stream);
        if(op==3 && d[3]==16)return roc_shape<3,16>(v,stream);
        if(op==3 && d[3]==32 && d[2]%32==0)return roc_shape<3,32>(v,stream);
        return false;
    }
    if(d[5] && (op==1 || op==2) && d[2]%64==0 && v.weightPitch>=d[2]/2) {
        if(op==1 && d[5]==1) direct_launch<1,64,3,2,2,true>(v,stream);
        else if(op==1 && d[5]==2) direct_launch<1,64,2,3,2,true>(v,stream);
        else if(op==1 && d[5]==3) direct_launch<1,64,4,2,2,true>(v,stream);
        else if(op==1 && d[5]==4) direct_launch<1,64,2,2,2,true>(v,stream);
        else if(op==2 && d[3]==64) direct_launch<2,64,3,2,2,true>(v,stream);
        else return false;
    }
    else if(d[5] && op==3 && eligible_more(v,3)){
        if(d[3]==16 && d[5]==1) direct_launch<3,16,3,2,2,true>(v,stream);
        else if(d[3]==16 && d[5]==2) direct_launch<3,16,2,3,2,true>(v,stream);
        else if(d[3]==16 && d[5]==3) direct_launch<3,16,5,1,4,true>(v,stream);
        else if(d[3]==16 && d[5]==4) direct_launch<3,16,2,2,2,true>(v,stream);
        else if(d[3]==32 && d[5]==1) direct_launch<3,32,3,2,2,true>(v,stream);
        else if(d[3]==32 && d[5]==2) direct_launch<3,32,2,3,2,true>(v,stream);
        else if(d[3]==32 && d[5]==3) direct_launch<3,32,5,1,4,true>(v,stream);
        else if(d[3]==32 && d[5]==4) direct_launch<3,32,2,2,2,true>(v,stream);
        else return false;
    }
    else if(op==1 && eligible(v,1)) direct_launch<1,64>(v,stream);
    else if(op==2 && eligible_more(v,2) && d[3]==64) direct_launch<2,64>(v,stream);
    else if(op==2 && eligible_more(v,2) && d[3]==32) direct_launch<2,32>(v,stream);
    else if(op==3 && eligible_more(v,3) && d[3]==16) direct_launch<3,16>(v,stream);
    else if(op==3 && eligible_more(v,3) && d[3]==32) direct_launch<3,32>(v,stream);
    else return false;
    return true;
}
