// SPDX-License-Identifier: Apache-2.0
// An optional temporary layout for three-bit matrices. Store eight 3-bit
// indices in a 32-bit word, arranged for two parallel four-byte LUT reads.
// The source weight and scales always stay in their original SPX format.
template<bool Four,bool Paired=false>
__global__ void nibble_reorder(const unsigned char* __restrict__ src,
        unsigned* __restrict__ dst,unsigned n,unsigned k,unsigned pitch) {
    // Read 64 consecutive source codes per row, transpose via a padded LDS tile.
    __shared__ unsigned tile[16][17];
    unsigned i=threadIdx.x, r=i>>3, g=i&7;
    unsigned row=blockIdx.y*16+r, base=blockIdx.x*8;
    unsigned word=0;
    if(base+g<k/8){
        constexpr int bits=Four?4:3, mask=Four?15:7;
        auto s=src+size_t(row)*pitch+(base+g)*bits;
        unsigned u;
        if constexpr(Four) u=*(const unsigned*)s;
        else u=unsigned(s[0])|(unsigned(s[1])<<8)|(unsigned(s[2])<<16);
        #pragma unroll
        for(int j=0;j<4;j++){
            word|=((u>>(bits*j))&mask)<<(8*j);
            word|=((u>>(bits*(j+4)))&mask)<<(8*j+4);
        }
    }
    tile[r][g]=word;
    __syncthreads();
    const unsigned j=i>>4, col=i&15;
    if constexpr(Paired){
        if(!(j&1) && base+j<k/8){
            using Pair=unsigned __attribute__((ext_vector_type(2)));
            ((Pair*)dst)[(size_t(blockIdx.y)*(k/16)+(base+j)/2)*16+col]=Pair{tile[col][j],tile[col][j+1]};
        }
    }else if(base+j<k/8)
        dst[((size_t(blockIdx.y)*(k/8)+base+j)*16)+col]=tile[col][j];
}

template<int Op,bool Paired=false>
__device__ __forceinline__ F16x16 nibble_decode(const unsigned *p) {
    I3Words result;
    using Pair=unsigned __attribute__((ext_vector_type(2)));
    Pair pair;
    if constexpr(Paired) pair=*(const Pair*)p;
    #pragma unroll
    for(int j=0;j<2;j++){
        unsigned word=Paired?pair[j]:p[j*16];
        #pragma unroll
        for(int half=0;half<2;half++){
            unsigned codes=(word>>(4*half))&0x07070707u;
            unsigned hi,lo;
            if constexpr(Op==1){
                // binary16 high bytes for 0,1,2,3,-4,-3,-2,-1
                hi=__builtin_amdgcn_perm(0xbcc0c2c4u,0x42403c00u,codes);
                lo=0;
            } else if constexpr(Op==3){
                hi=morefast_fp4_bytes(word>>(half*4));
                lo=0;
            } else {
                hi=__builtin_amdgcn_perm(0xe3e0ddd7u,0x63605d57u,codes);
                lo=__builtin_amdgcn_perm(0xd0e27c50u,0xd0e27c50u,codes);
            }
            result[4*j+2*half]=__builtin_amdgcn_perm(hi,lo,0x05010400u);
            result[4*j+2*half+1]=__builtin_amdgcn_perm(hi,lo,0x07030602u);
        }
    }
    return __builtin_bit_cast(F16x16,result);
}
