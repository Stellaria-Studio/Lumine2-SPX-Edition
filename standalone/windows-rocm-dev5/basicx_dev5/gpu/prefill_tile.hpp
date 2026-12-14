// SPDX-License-Identifier: Apache-2.0
// Include in the same namespace as mixed.hpp. gfx1101 wave32.
// Decode four values at once with byte lookup tables. All entries are
// *unscaled* binary16 values used by the original mixed WMMA kernels.
// INT3: [0, 1, 2, 3, -4, -3, -2, -1], NF3: +/-[117, 351, 625, 1000],
// FP4: +/-[0, 1, 2, 3, 4, 6, 8, 12]. Group scales remain in float.
template<int Op>
__device__ __forceinline__ F16x16 prefill_codes(const unsigned char *src) {
    using U32x8 = unsigned __attribute__((ext_vector_type(8)));
    U32x8 result;
    unsigned long long packed = 0;
    __builtin_memcpy(&packed, src, Op == 3 ? 8 : 6);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned raw = unsigned(packed >> ((Op == 3 ? 16 : 12) * i));
        constexpr unsigned bits = Op == 3 ? 4 : 3;
        unsigned idx = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++)
            idx |= ((raw >> (bits*j)) & (Op == 3 ? 15u : 7u)) << (8*j);
        unsigned lo = 0, hi;
        if constexpr (Op == 2) {
            lo = __builtin_amdgcn_perm(0xd0e27c50u, 0xd0e27c50u, idx);
            hi = __builtin_amdgcn_perm(0xe3e0ddd7u, 0x63605d57u, idx);
        } else if constexpr (Op == 1) {
            hi = __builtin_amdgcn_perm(0xbcc0c2c4u, 0x42403c00u, idx);
        } else {
            hi = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, idx & 0x07070707u);
            // fp_levels restores signed zero through integer 0. Keep +0:
            // negative zero can change the RDNA WMMA rounding of an entire dot.
            hi |= (hi + 0x7f7f7f7fu) & (idx << 4) & 0x80808080u;
        }
        result[2*i] = __builtin_amdgcn_perm(hi, lo, 0x05010400);
        result[2*i+1] = __builtin_amdgcn_perm(hi, lo, 0x07030602);
    }
    return __builtin_bit_cast(F16x16, result);
}

template<int Op, int G>
__device__ __forceinline__ float prefill_scale(const unsigned char *sc, unsigned g, float outer) {
    if constexpr (Op == 1) return float(((const _Float16*)sc)[g]);
    else return rescale<Op, G>(sc, g, outer);
}

// Four 16x16 WMMA accumulators per wave, one unpack per 64 activation rows.
// Keep the same K iteration, group scale and accumulation order as mixed.
template<int Op, int G>
__global__ void prefill_tile64(OwnedViews v) {
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x & 15, odd=(threadIdx.x >> 4) & 1;
    const unsigned col=blockIdx.x*64+(threadIdx.x/32)*16+lane, tile=blockIdx.y*64;
    if (col >= n) return;
    const auto *w=(const unsigned char*)v.b+size_t(col)*v.weightPitch;
    const auto *sc=(const unsigned char*)v.c+size_t(col)*v.scalePitch;
    const auto *a=(const _Float16*)v.a;
    F32x8 sum[4]{};
    for (unsigned g=0; g<k/G; ++g) {
        F32x8 dots[4]{};
        #pragma unroll
        for (unsigned j=0; j<G; j+=16) {
            const unsigned off=g*G+j;
            const F16x16 b=prefill_codes<Op>(w+off/16*(Op==3?8:6));
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const size_t row=min(m-1, tile+16*i+lane);
                F16x16 x;
                __builtin_memcpy(&x, a+row*k+off, sizeof(x));
                dots[i]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x,b,dots[i]);
            }
        }
        float scale=prefill_scale<Op,G>(sc,g,v.p.scale);
        #pragma unroll
        for (int i=0; i<4; ++i) sum[i]+=dots[i]*scale;
    }
    #pragma unroll
    for (int i=0; i<4; ++i) {
        #pragma unroll
        for (int j=0; j<8; ++j) {
            unsigned r=tile+i*16+2*j+odd;
            if (r<m) v.out[size_t(r)*n+col]=sum[i][j];
        }
    }
}

static bool launch_prefill_tile(OwnedViews v, Stream s, int op) {
    if (v.p.d[0]<64 || !(eligible(v,op) || eligible_more(v,op))) return false;
    const dim3 grid((v.p.d[1]+63)/64,(v.p.d[0]+63)/64);
    if (op==1) prefill_tile64<1,64><<<grid,128,0,s>>>(v);
    else if (op==2 && v.p.d[3]==32) prefill_tile64<2,32><<<grid,128,0,s>>>(v);
    else if (op==2) prefill_tile64<2,64><<<grid,128,0,s>>>(v);
    else if (op==3 && v.p.d[3]==16) prefill_tile64<3,16><<<grid,128,0,s>>>(v);
    else if (op==3) prefill_tile64<3,32><<<grid,128,0,s>>>(v);
    else return false;
    return true; // The owning adapter checks hipGetLastError().
}
