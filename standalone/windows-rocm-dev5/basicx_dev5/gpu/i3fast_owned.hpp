// SPDX-License-Identifier: Apache-2.0
// Include after int3tile_kernel.hpp. Only for caller-owned FP16 activations
// and original SPX INT3 weights. Two waves per block, 48x32 outputs per wave.
__global__ void i3_owned_pack(const _Float16 *src, _Float16 *dst, unsigned m, unsigned k) {
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=m*(k/8)) return;
    const unsigned row=id/(k/8), j=id%(k/8);
    const unsigned target=(row/16*k/16+j/2)*32+(row%16)*2+j%2;
    using Vec=unsigned __attribute__((ext_vector_type(4)));
    ((Vec*)dst)[target]=((const Vec*)src)[id];
}

__global__ void i3_owned_wmma(OwnedViews v) {
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x&15, parity=(threadIdx.x>>4)&1;
    const unsigned col=blockIdx.x*64+(threadIdx.x/32)*32+lane;
    const unsigned tile=blockIdx.y*48;
    const _Float16 *a[3], *sc[2];
    const unsigned *w[2];
    #pragma unroll
    for (int i=0; i<3; ++i) {
        // Repeat the last real row for the partial wave, never read padding.
        unsigned row=min(m-1,tile+16*i+lane);
        a[i]=(const _Float16*)v.a+(row/16*16*k + row%16*16);
    }
    #pragma unroll
    for (int c=0; c<2; ++c) {
        w[c]=(const unsigned*)((const char*)v.b+size_t(col+16*c)*v.weightPitch);
        sc[c]=(const _Float16*)((const char*)v.c+size_t(col+16*c)*v.scalePitch);
    }

    F32x8 sum[3][2]{};
    for (unsigned g=0; g<k/64; ++g) {
        F32x8 dot[3][2]{};
        auto step=[&](auto j) {
            F16x16 x[3];
            #pragma unroll
            for (int i=0; i<3; ++i)
                __builtin_memcpy(&x[i],a[i]+(64*g+16*j.value)*16,sizeof(F16x16));
            #pragma unroll
            for (int c=0; c<2; ++c) {
                F16x16 b=i3_codes<j.value,1>(w[c]+6*g);
                #pragma unroll
                for (int i=0; i<3; ++i)
                    dot[i][c]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[i],b,dot[i][c]);
            }
        };
        step(std::integral_constant<int,0>{}); step(std::integral_constant<int,1>{});
        step(std::integral_constant<int,2>{}); step(std::integral_constant<int,3>{});
        #pragma unroll
        for (int c=0; c<2; ++c) {
            const float scale=float(sc[c][g]);
            #pragma unroll
            for (int i=0; i<3; ++i) sum[i][c]+=dot[i][c]*scale;
        }
    }
    #pragma unroll
    for (int i=0; i<3; ++i) {
        #pragma unroll
        for (int j=0; j<8; ++j) {
            const unsigned t=tile+i*16+2*j+parity;
            if (t<m) {
                #pragma unroll
                for (int c=0;c<2;c++) v.out[size_t(t)*n+col+16*c]=sum[i][c][j];
            }
        }
    }
}

// Call for op 1 only. Reserve ceil(m/16)*16*k FP16 slots, 16-byte aligned,
// disjoint from all inputs and outputs, valid through completion on stream.
// False means no launch. The caller retains its final hipGetLastError check.
static bool launch_i3fast(OwnedViews v, Stream stream, void *scratch) {
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    if (!scratch || m<48 || !eligible(v,1) ||
        !((n==12288 && k==4096) || (n==4096 && k==12288)) ||
        ((uintptr_t(v.a)|uintptr_t(scratch))&15) ||
        ((uintptr_t(v.b)|uintptr_t(v.c))&3)) return false;
    i3_owned_pack<<<(m*(k/8)+127)/128,128,0,stream>>>(
        (const _Float16*)v.a,(_Float16*)scratch,m,k);
    v.a=(const float*)scratch;
    i3_owned_wmma<<<dim3(n/64,(m+47)/48),64,0,stream>>>(v);
    return true;
}
