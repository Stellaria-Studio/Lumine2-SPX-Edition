// SPDX-License-Identifier: Apache-2.0
// Reduce the same four-component stripes as ATen/ROCm, with no intermediate
// FP32 square tensor. The width depends on the number of independent rows.
__device__ __forceinline__ float round_model(float v) { return fromBF(toBF(v)); }

// gfx1101's approximate f32 rsq differs by an ulp on some rows. Round
// the reciprocal square root once for the whole wave, as in the reference.
__device__ __forceinline__ float row_factor(float t) {
    float s=0;
    if(!(threadIdx.x&31)) s=(float)(1.0/sqrt((double)t));
    return __shfl(s,0,32);
}

template<int N, int Width, bool Unit=false>
__device__ __forceinline__ float square_total(const uint16_t *x,unsigned i) {
    using B4=uint16_t __attribute__((ext_vector_type(4)));
    const B4 *p=(const B4*)x;
    float acc[4]={};
    #pragma unroll
    for(unsigned t=0;t<N/4;t+=Width){
        auto pack=p[t+i];
        #pragma unroll
        for(unsigned j=0;j<4;j++){
            float v=fromBF(pack[j]);
            float sq=__fmul_rn(v,v);
            acc[j]+=Unit?round_model(sq):sq;
        }
    }
    float y=((acc[0]+acc[1])+acc[2])+acc[3];
    if constexpr(Width>32){
        __shared__ float scratch[Width];
        scratch[i]=y;
        __syncthreads();
        #pragma unroll
        for(unsigned j=Width/2;j>=32;j/=2) {
            if(i<j) scratch[i]+=scratch[i+j];
            __syncthreads();
        }
        y=scratch[i%32];
    }
    #pragma unroll
    for(int offset=1;offset<32;offset*=2) y+=__shfl_xor(y,offset,32);
    return y;
}

template<int N,int Width>
__global__ void direct_rms(const uint16_t *x,const uint16_t *w,uint16_t *out,unsigned rows) {
    const unsigned i=threadIdx.x%Width;
    const unsigned r=blockIdx.x*(blockDim.x/Width)+threadIdx.x/Width;
    if(r>=rows)return;
    x+=size_t(r)*N;
    out+=size_t(r)*N;
    float sum=square_total<N,Width>(x,i);
    float factor=row_factor(sum*(1.f/N)+1.e-6f);
    using B4=uint16_t __attribute__((ext_vector_type(4)));
    #pragma unroll
    for(unsigned j=i;j<N/4;j+=Width){
        B4 b=((const B4*)x)[j],a=((const B4*)w)[j],t;
        #pragma unroll
        for(int c=0;c<4;c++)
            t[c]=toBF((fromBF(b[c])*factor)*(1.f+fromBF(a[c])));
        ((B4*)out)[j]=t;
    }
}

// x is a compact [time,8192] post-SiLU buffer. Values are packed separately
// into the final FP32 V,beta,decay rows in the same launch.
__global__ void direct_qkv(unsigned m,const uint16_t *x,const uint16_t *beta,
                           const float *decay,float *qk,float *vb) {
    const unsigned i=threadIdx.x%32;
    const unsigned row=blockIdx.x*4+threadIdx.x/32,t=row/32,h=row%32;
    const uint16_t *a=x+size_t(t)*8192+h*128;
    const auto sum=square_total<128,32,true>(a,i);
    float f=round_model(row_factor(round_model(round_model(sum)+1.e-6f)));
    float *dst=qk+((h/16*m+t)*16+h%16)*128;
    float *z=vb+row*130;
    #pragma unroll
    for(int b=0;b<4;b++){
        const unsigned j=4*i+b;
        dst[j]=round_model(fromBF(a[j])*f);
        z[j]=fromBF(a[j+4096]);
    }
    if(!i){ z[128]=fromBF(beta[row]); z[129]=decay[row]; }
}

// The gated norm rounds to BF16 twice before applying the FP32 gate.
__global__ void direct_gated(const float *x,const uint16_t *w,const float *gate,uint16_t *out) {
    const unsigned i=threadIdx.x%32;
    const unsigned row=blockIdx.x*4+threadIdx.x/32;
    const unsigned off=row*128+i*4;
    float v[4],sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        v[j]=round_model(x[off+j]);
        sum+=__fmul_rn(v[j],v[j]);
    }
    #pragma unroll
    for(int step=1;step<32;step*=2) sum+=__shfl_xor(sum,step,32);
    const float f=row_factor(sum*(1.f/128)+1.e-6f);
    #pragma unroll
    for(int j=0;j<4;j++){
        float y=round_model(round_model(v[j]*f)*fromBF(w[4*i+j]));
        out[off+j]=toBF(y*gate[off+j]);
    }
}

static bool finish_ops(OwnedViews v,Stream stream,int op){
    unsigned m=v.p.d[0],n=v.p.d[1];
    auto x=(const uint16_t*)v.a,w=(const uint16_t*)v.b;
    auto y=(uint16_t*)v.out;
    if(op==15 && n==4096 && (m==1 || m==6 || m==8))
        direct_rms<4096,512><<<m,512,0,stream>>>(x,w,y,m);
    else if(op==15 && n==4096 && m>=16)
        direct_rms<4096,32><<<(m+3)/4,128,0,stream>>>(x,w,y,m);
    else if(op==16 && n==8192 && v.d)
        direct_qkv<<<m*8,128,0,stream>>>(m,x,w,v.c,v.out,const_cast<float*>(v.d));
    else if(op==17 && n==4096)
        direct_gated<<<m*8,128,0,stream>>>(v.a,w,v.c,y);
    else return false;
    return true;
}
