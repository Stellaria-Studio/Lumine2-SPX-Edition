// SPDX-License-Identifier: Apache-2.0
// Score a block of independent inputs against one weight stream. Each column uses
// exactly the coefficient rounding and four partial sums of gemv_wave32.
template<unsigned Op, unsigned Group,int Rows,bool Model=false>
__global__ void verify_rows(OwnedViews v) {
    const unsigned lane=threadIdx.x&31;
    const unsigned col=blockIdx.x*4+threadIdx.x/32;
    const unsigned n=v.p.d[1],k=v.p.d[2];
    if(col>=n) return;
    const auto *w=(const unsigned*)((const uint8_t*)v.b+col*v.weightPitch);
    const auto *sc=(const uint8_t*)v.c+col*v.scalePitch;
    const auto *input=(const _Float16*)v.a;
    float partial[Rows][4]={};
    for(unsigned base=0;base<k;base+=1024){
        #pragma unroll
        for(unsigned part=0;part<4;part++){
            const unsigned j=base+part*256+lane*8;
            unsigned bits;
            if constexpr(Op==3) bits=w[j/8];
            else{
                const unsigned pos=j/8*3;
                const unsigned lo=w[pos>>2],hi=__shfl_down(lo,1,32);
                bits=(uint64_t(lo)|(uint64_t(hi)<<32))>>((pos&3)*8);
            }
            float f;
            if constexpr(Op!=3) f=float(((const _Float16*)sc)[j/Group]);
            else if constexpr(Group==16) {
                const unsigned x=sc[j/Group], e=x>>3;
                f=ldexpf(float((x&7)+(e?8:0)),int(e?e:1)-10)*v.p.scale;
            } else f=ldexpf(1.f,int(sc[j/Group])-127);
            float weights[8];
            #pragma unroll
            for(int i=0;i<8;++i){
                weights[i]=level(Op,bits&(Op==3?15:7))*f;
                bits>>=(Op==3?4:3);
            }
            #pragma unroll
            for(int r=0;r<Rows;r++){
                _Float16 a[8];
                __builtin_memcpy(a,__builtin_assume_aligned(input+r*k+j,16),sizeof(a));
                #pragma unroll
                for(int i=0;i<8;++i){
                    // Keep the reference BF16 -> half -> FP32 rounding even for
                    // subnormals. Only the standalone model path takes BF16.
                    float val=Model?float((_Float16)fromBF(__builtin_bit_cast(uint16_t,a[i]))):float(a[i]);
                    partial[r][part]+=weights[i]*val;
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;r++){
        float sum=(partial[r][0]+partial[r][2])+(partial[r][1]+partial[r][3]);
        #pragma unroll
        for(int j=16;j;j>>=1)sum+=__shfl_down(sum,j,32);
        if(!lane){
            if constexpr(Model)((uint16_t*)v.out)[size_t(r)*n+col]=toBF(sum);
            else v.out[size_t(r)*n+col]=sum;
        }
    }
}

template<int Rows,bool Model=false>
static bool launch_verifier(OwnedViews v,Stream s,int op) {
    const unsigned n=v.p.d[1],k=v.p.d[2],g=v.p.d[3];
    if(v.p.d[0]!=Rows || !k || k%1024 || v.weightPitch < size_t(k/8)*(op==3?4:3)) return false;
    unsigned grid=(n+3)/4;
    if(op==1)verify_rows<1,64,Rows,Model><<<grid,128,0,s>>>(v);
    else if(op==2 && g==64)verify_rows<2,64,Rows,Model><<<grid,128,0,s>>>(v);
    else if(op==2 && g==32)verify_rows<2,32,Rows,Model><<<grid,128,0,s>>>(v);
    else if(op==3 && g==16)verify_rows<3,16,Rows,Model><<<grid,128,0,s>>>(v);
    else if(op==3 && g==32)verify_rows<3,32,Rows,Model><<<grid,128,0,s>>>(v);
    else return false;
    return true;
}
