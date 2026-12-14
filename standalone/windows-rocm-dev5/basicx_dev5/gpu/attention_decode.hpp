// SPDX-License-Identifier: Apache-2.0
// gfx1101 op 8, one block per (query row,head,256-position partition).
// The partial metadata and unnormalized values are consumed unchanged by
// the standard op 10. No separate score tensor or host synchronization.
__device__ __forceinline__ float decode_dot(const float (&q)[8], const uint16_t *k) {
    // Match sumBlock's 128-way tree using four reference lanes per lane.
    float x[4];
    #pragma unroll
    for (int i=0;i<4;i++)
        x[i]=fmaf(q[i],fromBF(k[i*32]),q[i+4]*fromBF(k[i*32+128]));
    float score=(x[0]+x[2])+(x[1]+x[3]);
    #pragma unroll
    for (int d=16;d;d>>=1) score+=__shfl_xor(score,d,32);
    return score;
}

template<unsigned Waves, unsigned Unroll>
__global__ void attention_decode_partition(OwnedViews v) {
    static_assert(Waves==2 || Waves==4 || Waves==8);
    static_assert(Unroll==4 || Unroll==8 || Unroll==16);
    __shared__ float scores[128]; // same 512 bytes/group as the SDK
    constexpr unsigned dim=32*Waves, cols=256/dim;
    const unsigned i=threadIdx.x, lane=i&31, wave=i/32;
    const unsigned m=v.p.d[0],h=blockIdx.x%16, seg=blockIdx.y, cap=v.p.d[4];
    const auto *table=reinterpret_cast<const unsigned *>(v.d);
    const unsigned parts=(cap+255)/256;
    const unsigned begin=seg*256, end=min(begin+256,min(cap,table[blockIdx.x/16]+1));
    const auto *keys=reinterpret_cast<const uint16_t *>(v.b);
    const auto *values=reinterpret_cast<const uint16_t *>(v.c);
    auto *dest=v.out+(blockIdx.x*parts+seg)*258;
    float q[8], acc[cols]={}, peak=__uint_as_float(0xff800000u), sum=0;
    #pragma unroll
    for (int d=0;d<8;d++) q[d]=v.a[blockIdx.x*256+lane+d*32];
    for (unsigned start=begin;start<end;start+=128) {
        const unsigned stop=min(start+128,end);
        if (start!=begin) __syncthreads();
        // Compute independent QK scores in parallel. Each wave owns a
        // different logical position. Keep the BF16 layout and page order.
        for (unsigned a=start;a<stop;a+=32) {
            unsigned page=table[m+a/32];
            if (page>=cap/32) return; // uniform for the entire block
            unsigned first=(page*128+h/4)*256;
            unsigned len=min(32u,stop-a);
            #pragma unroll 2
            for (unsigned p=wave;p<len;p+=Waves) {
                float dot=decode_dot(q,keys+first+p*1024+lane);
                if (!lane) scores[a-start+p]=v.p.scale*dot;
            }
        }
        __syncthreads();
        // All lanes traverse identical scores in increasing token order.
        // Hold peak, denominator and each output component in registers.
        for (unsigned a=start;a<stop;a+=32) {
            unsigned page=table[m+a/32];
            unsigned first=(page*128+h/4)*256;
            unsigned len=min(32u,stop-a);
            #pragma unroll Unroll
            for (unsigned p=0;p<len;p++) {
                float score=scores[a-start+p];
                float top=fmaxf(peak,score);
                float left=expf(peak-top),right=expf(score-top);
                #pragma unroll
                for(unsigned c=0;c<cols;c++)
                    acc[c]=fmaf(acc[c],left,right*fromBF(values[first+p*1024+i+c*dim]));
                sum=fmaf(sum,left,right);
                peak=top;
            }
        }
    }
    // Even empty partitions must overwrite all 258 outputs.
    if (!i) {dest[0]=peak; dest[1]=sum;}
    #pragma unroll
    for(unsigned c=0;c<cols;c++) dest[2+i+c*dim]=acc[c];
}

// Dispatch only for op 8. Caller checks errors and owns all buffers.
static bool launch_attention_decode(OwnedViews v,hipStream_t stream) {
    const unsigned *d=v.p.d;
    if ((d[0]!=1 && d[0]!=6 && d[0]!=8) || d[1]!=16 || d[2]!=256 || d[3]!=4 || !d[4] ||
        d[4]%32 || d[4]>131072 || d[5]!=1 || d[6]!=32 || d[7]!=34) return false;
    attention_decode_partition<4,8><<<dim3(16*d[0],(d[4]+255)/256),128,0,stream>>>(v);
    return true;
}
