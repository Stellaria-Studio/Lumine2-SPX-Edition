// SPDX-License-Identifier: Apache-2.0
// Include after the mixed kernels inside their anonymous namespace.
// gfx1101, wave32. No workspace, no new quantization and no split-K.
using I3Words = unsigned __attribute__((ext_vector_type(8)));


// Unsigned code ^ 4 equals the signed code plus 4. In [1024,2047],
// binary16 spacing is exactly one. Add exponent and sign correction
// together, then subtract 1028 in packed FP16 (two codes per lane).
template<bool Biased>
__device__ __forceinline__ F16x16 i3_unpack_quad(unsigned a, unsigned b) {
    I3Words halves;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const unsigned x = ((i<2 ? a : b) >> (12*(i&1))) & 4095;
        const unsigned dup = x | (x << 13);
        halves[2*i]   = (dup & 0x00070007u) ^ (Biased ? 0x64006400u : 0x64046404u);
        halves[2*i+1] = ((dup >> 6) & 0x00070007u) ^ (Biased ? 0x64006400u : 0x64046404u);
    }
    return __builtin_bit_cast(F16x16, halves) - _Float16(1028);
}

// 64 codes form six naturally aligned words. A pair of 16-wide K slices
// occupies three words. Every load stays within the row, even at the end.
template<int J,int Flavor>
__device__ __forceinline__ F16x16 i3_codes(const unsigned *p) {
    constexpr int i = (J/2)*3;
    if constexpr (Flavor==2) {
        return __builtin_convertvector(unpack((const unsigned char*)p+6*J),F16x16);
    } else {
        // Shift signed codes into [0,7] once for each 32-bit packed word.
        // All six xor operations are shared by consecutive K fragments.
        constexpr bool bias=Flavor==1;
        unsigned lo=p[i]^(bias?0x24924924u:0);
        unsigned mid=p[i+1]^(bias?0x49249249u:0);
        unsigned hi=p[i+2]^(bias?0x92492492u:0);
        if constexpr (J%2==0)
            return i3_unpack_quad<bias>(lo, (lo>>24)|(mid<<8));
        else
            return i3_unpack_quad<bias>((mid>>16)|(hi<<16), hi>>8);
    }
}

// A wave updates a (16*R) x (16*C) output tile in original group order.
// The activation vectors are reused across C output fragments. The weights
// are unpacked once for R row fragments. A complete wave handles the tail.
template<int R, int C, int Waves, int Flavor, bool Transpose>
__global__ void i3_panel(OwnedViews v) {
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x&15, parity=(threadIdx.x>>4)&1;
    const unsigned group_x=Transpose?blockIdx.y:blockIdx.x;
    const unsigned group_y=Transpose?blockIdx.x:blockIdx.y;
    const unsigned col=(group_x*Waves+threadIdx.x/32)*16*C+lane;
    if (col>=n) return; // n divisible by 16*C
    const unsigned tile=group_y*16*R;
    const _Float16 *a[R], *sc[C];
    const unsigned *w[C];
    #pragma unroll
    for (int i=0; i<R; i++)
        a[i]=(const _Float16*)v.a+size_t(min(m-1, tile+16*i+lane))*k;
    #pragma unroll
    for (int i=0; i<C; i++) {
        w[i]=(const unsigned*)((const char*)v.b+size_t(col+16*i)*v.weightPitch);
        sc[i]=(const _Float16*)((const char*)v.c+size_t(col+16*i)*v.scalePitch);
    }

    F32x8 sum[R][C]{};
    for (unsigned g=0; g<k/64; ++g) {
        F32x8 dot[R][C]{};
        auto step = [&](auto j) {
            F16x16 x[R];
            #pragma unroll
            for (int i=0; i<R; ++i)
                __builtin_memcpy(&x[i], a[i]+64*g+16*j.value, sizeof(F16x16));
            #pragma unroll
            for (int c=0; c<C; ++c) {
                F16x16 b=i3_codes<j.value,Flavor>(w[c]+6*g);
                #pragma unroll
                for (int i=0; i<R; ++i)
                    dot[i][c]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[i],b,dot[i][c]);
            }
        };
        step(std::integral_constant<int,0>{}); step(std::integral_constant<int,1>{});
        step(std::integral_constant<int,2>{}); step(std::integral_constant<int,3>{});
        #pragma unroll
        for (int c=0; c<C; ++c) {
            float scale=float(sc[c][g]);
            #pragma unroll
            for (int i=0; i<R; ++i) sum[i][c]+=dot[i][c]*scale;
        }
    }
    #pragma unroll
    for (int i=0;i<R;i++) {
        #pragma unroll
        for (int j=0;j<8;j++) {
            unsigned t=tile+i*16+2*j+parity;
            if (t<m) {
                #pragma unroll
                for (int c=0; c<C; c++) v.out[size_t(t)*n+col+16*c]=sum[i][c][j];
            }
        }
    }
}

template<int R, int C, int Waves=4, int Flavor=0, bool Transpose=false>
static bool launch_i3_panel(OwnedViews v, Stream stream) {
    if (!eligible(v,1) || v.p.d[1]%(C*16) ||
        ((uintptr_t(v.b)|uintptr_t(v.c)|uintptr_t(v.a)) & 3)) return false;
    dim3 grid((v.p.d[1]+16*C*Waves-1)/(16*C*Waves), (v.p.d[0]+16*R-1)/(16*R));
    if constexpr (Transpose) grid=dim3(grid.y,grid.x);
    i3_panel<R,C,Waves,Flavor,Transpose><<<grid,32*Waves,0,stream>>>(v);
    return true;
}
