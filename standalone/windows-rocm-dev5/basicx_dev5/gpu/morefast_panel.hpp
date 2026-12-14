// SPDX-License-Identifier: Apache-2.0
// gfx1101 wave32. Include in the mixed adapter's anonymous namespace.
// Convert only the K fragment being consumed, keeping the baseline's exact
// NF3 and FP4 levels and original group order. No scratch tensor or split-K.
using MoreWords = unsigned __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned morefast_fp4_bytes(unsigned nibbles) {
    const unsigned idx = nibbles & 0x07070707u;
    unsigned hi = __builtin_amdgcn_perm(0x4a484644u,0x42403c00u,idx);
    // Never introduce -0 into WMMA: fp_levels() maps both zero codes to +0.
    return hi | ((hi + 0x7f7f7f7fu) & (nibbles << 4) & 0x80808080u);
}

template<int Op>
__device__ __forceinline__ F16x16 morefast_unpack(const unsigned char *src) {
    MoreWords dst;
    if constexpr (Op == 3) {
        unsigned raw[2];
        __builtin_memcpy(raw,__builtin_assume_aligned(src,4),8);
        #pragma unroll
        for (int i=0;i<2;i++) {
            unsigned a = morefast_fp4_bytes(raw[i]);
            unsigned b = morefast_fp4_bytes(raw[i] >> 4);
            // Each byte holds one half's high byte. Interleave even and
            // odd codes, then interleave each high byte with a zero byte.
            unsigned x = __builtin_amdgcn_perm(b,a,0x05010400u);
            unsigned y = __builtin_amdgcn_perm(b,a,0x07030602u);
            dst[4*i]   = __builtin_amdgcn_perm(x,0,0x05000400u);
            dst[4*i+1] = __builtin_amdgcn_perm(x,0,0x07000600u);
            dst[4*i+2] = __builtin_amdgcn_perm(y,0,0x05000400u);
            dst[4*i+3] = __builtin_amdgcn_perm(y,0,0x07000600u);
        }
    } else {
        unsigned long long bits=0;
        __builtin_memcpy(&bits,src,6);
        #pragma unroll
        for (int i=0;i<4;i++) {
            unsigned x = (bits >> (12*i)) & 4095;
            unsigned pair = (x | x << 10) & 0x003f003fu;
            unsigned idx = (pair | pair << 5) & 0x07070707u;
            unsigned hi = __builtin_amdgcn_perm(0xe3e0ddd7u,0x63605d57u,idx);
            unsigned lo = __builtin_amdgcn_perm(0xd0e27c50u,0xd0e27c50u,idx);
            dst[2*i]   = __builtin_amdgcn_perm(hi,lo,0x05010400u);
            dst[2*i+1] = __builtin_amdgcn_perm(hi,lo,0x07030602u);
        }
    }
    return __builtin_bit_cast(F16x16,dst);
}

template<int Op,int G>
__device__ __forceinline__ float morefast_scale(const unsigned char *s,unsigned g,float outer) {
    if constexpr (Op == 2) {
        return float(((const _Float16*)s)[g])*.001f;
    } else if constexpr (G == 16) {
        // Exact e4m3 to float conversion for the SDK's scale convention.
        unsigned x=s[g];
        float scale=x<8 ? float(x)*(1.f/512.f) : __uint_as_float((120u<<23)+(x<<20));
        return scale * outer * .5f;
    } else {
        // ldexp(1,x-127)*0.5, including both subnormals and overflow.
        unsigned x=s[g];
        unsigned word = x<2 ? (0x00200000u << x) : (x==255 ? 0x7f800000u : ((x-1)<<23));
        return __uint_as_float(word);
    }
}

// R * C fragments per wave. Neighboring output columns reuse the same
// activation fragment and all R row fragments reuse each set of codes.
template<int Op,int G,int R,int C,int Waves,bool Transpose>
__global__ void morefast_panel(OwnedViews v) {
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x&15, odd=(threadIdx.x>>4)&1;
    const unsigned xgroup=Transpose ? blockIdx.y : blockIdx.x;
    const unsigned ygroup=Transpose ? blockIdx.x : blockIdx.y;
    const unsigned col=(xgroup*Waves + threadIdx.x/32)*16*C + lane;
    if (col>=n) return;
    const unsigned tile=ygroup*16*R;
    const _Float16 *a[R];
    const unsigned char *w[C], *s[C];
    #pragma unroll
    for (int r=0;r<R;r++)
        a[r]=(const _Float16*)v.a+size_t(min(m-1,tile+r*16+lane))*k;
    #pragma unroll
    for (int c=0;c<C;c++) {
        // Vision matrices can have a final 16-column fragment. A whole
        // wave computes it, suppressing stores for the missing fragment.
        const unsigned channel=col+16*c<n ? col+16*c : col;
        w[c]=(const unsigned char*)v.b+size_t(channel)*v.weightPitch;
        s[c]=(const unsigned char*)v.c+size_t(channel)*v.scalePitch;
    }
    F32x8 sum[R][C]{};
    for (unsigned g=0;g<k/G;g++) {
        F32x8 dots[R][C]{};
        #pragma unroll
        for (unsigned j=0;j<G;j+=16) {
            F16x16 x[R];
            const unsigned off=g*G+j;
            #pragma unroll
            for (int r=0;r<R;r++)
                __builtin_memcpy(&x[r],__builtin_assume_aligned(a[r]+off,16),32);
            #pragma unroll
            for (int c=0;c<C;c++) {
                const F16x16 b=morefast_unpack<Op>(w[c]+(off/16)*(Op==3 ? 8 : 6));
                #pragma unroll
                for (int r=0;r<R;r++)
                    dots[r][c]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[r],b,dots[r][c]);
            }
        }
        #pragma unroll
        for (int c=0;c<C;c++) {
            const float scale=morefast_scale<Op,G>(s[c],g,v.p.scale);
            #pragma unroll
            for (int r=0;r<R;r++) sum[r][c]+=dots[r][c]*scale;
        }
    }
    #pragma unroll
    for (int r=0;r<R;r++) {
        #pragma unroll
        for (int j=0;j<8;j++) {
            unsigned row=tile+16*r+2*j+odd;
            if (row<m) {
                #pragma unroll
                for (int c=0;c<C;c++)
                    if (col+16*c<n) v.out[size_t(row)*n+col+16*c]=sum[r][c][j];
            }
        }
    }
}

template<int R,int C,int Waves,bool Transpose=false>
static bool morefast_config(OwnedViews v,Stream s,int op) {
    const auto *d=v.p.d;
    if ((op!=2 && op!=3) || !eligible_more(v,op) || !d[1] ||
        (uintptr_t(v.a)&15) || (uintptr_t(v.c)&1) ||
        (op==3 && ((uintptr_t(v.b)|v.weightPitch)&3))) return false;
    dim3 grid((d[1]+16*C*Waves-1)/(16*C*Waves),(d[0]+16*R-1)/(16*R));
    if constexpr (Transpose) grid=dim3(grid.y,grid.x);
    if (op==2 && d[3]==32) morefast_panel<2,32,R,C,Waves,Transpose><<<grid,32*Waves,0,s>>>(v);
    else if (op==2) morefast_panel<2,64,R,C,Waves,Transpose><<<grid,32*Waves,0,s>>>(v);
    else if (d[3]==16) morefast_panel<3,16,R,C,Waves,Transpose><<<grid,32*Waves,0,s>>>(v);
    else morefast_panel<3,32,R,C,Waves,Transpose><<<grid,32*Waves,0,s>>>(v);
    return true;
}

// Only for large prefill matrices. The caller owns launch-error handling.
static bool launch_morefast(OwnedViews v,Stream s,int op) {
    const auto *d=v.p.d;
    if (d[0]<64 || (op==2 && d[3]==32)) return false;
    if (op==2 || (op==3 && d[2]!=4096)) return morefast_config<3,2,2>(v,s,op);
    if (op==3) return morefast_config<5,1,4>(v,s,op);
    return false;
}
