// SPDX-License-Identifier: Apache-2.0
// FP32 W3 projection using the SDK's per-thread product order, interleaved W3
// layout and reduction tree. Every input follows its original FP32 rounding.
// No retained addresses, external workspace or new scales.
__device__ __forceinline__ float w3_exact_level(unsigned code) {
    // +/-{0,1,2,4}, including signed zero from the SDK level table.
    unsigned mag=code&3, sign=(code&4)<<29;
    return __uint_as_float(sign | ((mag ? 126u+mag : 0u)<<23));
}

__device__ __forceinline__ void w3_exact_store(OwnedViews v,unsigned idx,float x) {
    if (v.p.d[5]) ((uint16_t*)v.out)[idx]=toBF(x);
    else v.out[idx]=x;
}

template<int R, int C, int Split, bool Expanded=false>
__global__ void w3_exact_tile(OwnedViews v) {
    static_assert(Split==0 || Split==2 || Split==5);
    constexpr int active=32>>Split, partial=4*active;
    __shared__ float tree[R*C][partial];
    const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
    const unsigned lane=threadIdx.x%32, wave=threadIdx.x/32;
    // Low positions in each wave own adjacent original thread IDs. Split high
    // bits stay in the wave so its first reductions perform strides 64,32,...
    const unsigned id=(lane/active)*(4*active)+wave*active+(lane%active);
    const unsigned first_m=blockIdx.y*R, first_n=blockIdx.x*C;
    const unsigned row_base=min(m-1,first_m);
    const unsigned lane_n=first_n%8;
    const auto *w=(const uint8_t*)v.b + (first_n/8)*(k/64)*192;
    const auto *sc=(const uint8_t*)v.c + (first_n/8)*(k/128)*32;
    float accum[R][C]{};
    for (unsigned j=id*8; j<k; j+=1024) {
        unsigned codes[C];
        float factor[C];
        #pragma unroll
        for (int c=0;c<C;c++) {
            const unsigned ix=j/128*32+(lane_n+c)*4+(j/32)%4;
            factor[c]=ldexpf(1.0f,int(sc[ix])-127);
            const unsigned offset=j/64*192+(lane_n+c)*24+((j/8%4)*2+j/32%2)*3;
            codes[c]=unsigned(w[offset])|(unsigned(w[offset+1])<<8)|(unsigned(w[offset+2])<<16);
        }
        unsigned digits[R][2];
        float scale[R];
        if constexpr (!Expanded) {
            #pragma unroll
            for (int r=0;r<R;r++) {
                unsigned row=min(m-1,row_base+r);
                const float *q=v.a+(row*(k/32)+j/32)*9;
                scale[r]=q[0];
                __builtin_memcpy(digits[r],q+1+(j%32)/4,8);
            }
        }
        #pragma unroll
        for (int i=0;i<8;i++) {
            float weights[C];
            #pragma unroll
            for (int c=0;c<C;c++)
                weights[c]=factor[c]*w3_exact_level(codes[c]>>(3*i));
            #pragma unroll
            for (int r=0;r<R;r++) {
                float a;
                if constexpr (Expanded)
                    a=v.a[min(m-1,row_base+r)*k+j+i];
                else {
                    int x=(int8_t)(digits[r][i/4]>>(8*(i%4)));
                    a=scale[r]*float(x);
                }
                #pragma unroll
                for (int c=0;c<C;c++) accum[r][c]=fmaf(weights[c],a,accum[r][c]);
            }
        }
    }

    // Parallelize the final reductions over outputs. One barrier suffices.
    #pragma unroll
    for (int r=0;r<R;r++) {
        #pragma unroll
        for (int c=0;c<C;c++) {
            float x=accum[r][c];
            #pragma unroll
            for (int s=16;s>=active;s/=2) x+=__shfl_down(x,s,32);
            if (lane<active) tree[r*C+c][wave*active+lane]=x;
        }
    }
    __syncthreads();
    if constexpr (partial==128) {
        #pragma unroll
        for (int group=0;group<R*C/4;group++) {
            unsigned pos=group*4+wave;
            float x=(tree[pos][lane]+tree[pos][lane+64])+
                    (tree[pos][lane+32]+tree[pos][lane+96]);
            #pragma unroll
            for (int s=16;s;s/=2) x+=__shfl_down(x,s,32);
            if (!lane && first_m+pos/C<m)
                w3_exact_store(v,(first_m+pos/C)*n+first_n+pos%C,x);
        }
    } else if constexpr (partial==32) {
        #pragma unroll
        for (int group=0;group<R*C/4;group++) {
            unsigned pos=group*4+wave;
            float x=tree[pos][lane];
            #pragma unroll
            for (int s=16;s;s/=2) x+=__shfl_down(x,s,32);
            if (!lane && first_m+pos/C<m)
                w3_exact_store(v,(first_m+pos/C)*n+first_n+pos%C,x);
        }
    } else {
        unsigned pos=threadIdx.x;
        if (pos<R*C && first_m+pos/C<m) {
            float x=(tree[pos][0]+tree[pos][2])+(tree[pos][1]+tree[pos][3]);
            w3_exact_store(v,(first_m+pos/C)*n+first_n+pos%C,x);
        }
    }
}

template<int R, int C, int Split, bool Expanded=false>
static bool launch_w3_exact_tile(OwnedViews v, Stream stream) {
    const auto *d=v.p.d;
    if (!d[0] || !d[1] || d[1]%8 || !d[2] || d[2]%1024 ||
        d[3]!=32 || d[4]!=1 || d[5]>1) return false;
    w3_exact_tile<R,C,Split,Expanded><<<dim3(d[1]/C,(d[0]+R-1)/R),128,0,stream>>>(v);
    return true;
}
