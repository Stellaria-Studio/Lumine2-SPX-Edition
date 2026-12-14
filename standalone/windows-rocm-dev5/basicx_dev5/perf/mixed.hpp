// SPDX-License-Identifier: Apache-2.0
// Only ops 2 (NF3) and 3 (E2M1) use this code; never apply INT3 signs to NF3.
static bool eligible_more(const OwnedViews &v,int op) {
  const auto *d=v.p.d;
  if (d[0]<16 || d[1]%16 || !d[2] || !d[3] || d[2]%d[3]) return false;
  if (op==2 && (d[3]==32 || d[3]==64))
    return v.weightPitch>=3*d[2]/8 && v.scalePitch>=d[2]/d[3]*2 && !(v.scalePitch%2);
  if (op==3 && (d[3]==16 || d[3]==32))
    return v.weightPitch>=d[2]/2 && v.scalePitch>=d[2]/d[3];
  return false;
}

// NF3: the reference decimals map to exact, small integers in a half register.
// One rounding of the restored FP32 scale replaces per-weight float products.
__device__ __forceinline__ F16x16 nf_levels(const unsigned char *p) {
  S8x16 bits=unpack(p);
  F16x16 w;
  #pragma unroll
  for (int i=0;i<16;i++) {
    int index=bits[i]&3;
    int code=index==0?117:index==1?351:index==2?625:1000;
    w[i]=bits[i]<0?-code:code;
  }
  return w;
}

__device__ __forceinline__ S8x16 fp_levels(const unsigned char *p) {
  S8x16 w;
  #pragma unroll
  for (int i=0;i<16;i++) {
    int nib=(p[i/2]>>(4*(i%2)))&15;
    int a=nib&7;
    int code=a<4?a:(a<6?4+2*(a-4):8+4*(a-6));
    w[i]=(nib&8)?-code:code;
  }
  return w;
}

template<int Op,int Group>
__device__ __forceinline__ float rescale(const unsigned char *p,unsigned g,float outer) {
  if constexpr (Op==2) {
    return float(((const _Float16*)p)[g])*.001f;
  } else if constexpr (Group==16) {
    // Match the SDK scale byte and outer tensor scale. Restore the factor of two.
    unsigned x=p[g],e=x>>3;
    return ldexpf(float((x&7)+(e?8:0)),int(e?e:1)-10)*outer*.5f;
  } else {
    return ldexpf(1.f,int(p[g])-127)*.5f;
  }
}

template<int Group>
__global__ void short_pack(const _Float16 *a,signed char *q,float *s,unsigned count) {
  unsigned i=blockIdx.x*128+threadIdx.x;
  if (i>=count) return;
  float x=a[i], top=fabsf(x);
  #pragma unroll
  for (int mask=Group/2;mask;mask/=2) top=fmaxf(top,__shfl_xor(top,mask,Group));
  float scale=top/127.f;
  if (i%Group==0) s[i/Group]=scale;
  q[i]=scale?static_cast<signed char>(nearbyintf(x/scale)):0;
}

template<int Op,int Group,bool I8>
__global__ void grouped_gemm(OwnedViews v,const signed char *packed,const float *aScale) {
  static_assert(Op==3 || !I8);
  const unsigned m=v.p.d[0],n=v.p.d[1],k=v.p.d[2];
  const unsigned lane=threadIdx.x&15, odd=(threadIdx.x>>4)&1;
  const unsigned col=blockIdx.x*64+(threadIdx.x/32)*16+lane;
  if (col>=n) return;
  const unsigned tile=blockIdx.y*16, row=min(m-1,tile+lane);
  const auto *wb=(const unsigned char*)v.b+size_t(col)*v.weightPitch;
  const auto *sb=(const unsigned char*)v.c+size_t(col)*v.scalePitch;
  F32x8 sum{};
  for (unsigned g=0;g<k/Group;g++) {
    F32x8 f{};
    I32x8 c{};
    #pragma unroll
    for (int j=0;j<Group;j+=16) {
      const auto offset=g*Group+j;
      const size_t at=size_t(row)*k+offset;
      if constexpr (I8) {
        I32x4 a,b=__builtin_bit_cast(I32x4,fp_levels(wb+offset/2));
        __builtin_memcpy(&a,packed+at,16);
        c=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,c,false);
      } else {
        F16x16 a,b;
        __builtin_memcpy(&a,(const _Float16*)v.a+at,32);
        if constexpr (Op==2) b=nf_levels(wb+3*offset/8);
        else b=__builtin_convertvector(fp_levels(wb+offset/2),F16x16);
        f=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,f);
      }
    }
    const float mul=rescale<Op,Group>(sb,g,v.p.scale);
    if constexpr (I8) {
      const float s=aScale[row*(k/Group)+g];
      #pragma unroll
      for(int i=0;i<8;i++) sum[i]+=float(c[i])*(mul*__shfl(s,2*i+odd,32));
    } else sum+=f*mul;
  }
  #pragma unroll
  for(int i=0;i<8;i++) {
    unsigned dst=tile+2*i+odd;
    if (dst<m) v.out[size_t(dst)*n+col]=sum[i];
  }
}

template<int Op,int Group,bool I8>
static bool group_launch(OwnedViews v,Stream s,signed char *q) {
  const unsigned m=v.p.d[0],n=v.p.d[1],k=v.p.d[2];
  float *sc=nullptr;
  if constexpr (I8) {
    sc=(float*)(q+size_t(m)*k);
    short_pack<Group><<<(m*k+127)/128,128,0,s>>>((const _Float16*)v.a,q,sc,m*k);
    if (hipGetLastError()) return false;
  }
  grouped_gemm<Op,Group,I8><<<dim3((n+63)/64,(m+15)/16),128,0,s>>>(v,q,sc);
  return !hipGetLastError();
}

static bool run_ext(OwnedViews v,Stream s,bool i8,signed char *q,int op) {
  if (op==1) return fast(v,s,i8,q);
  if (op==2) return !i8 && (v.p.d[3]==64 ? group_launch<2,64,false>(v,s,q)
                                           : group_launch<2,32,false>(v,s,q));
  if (i8) return v.p.d[3]==16?group_launch<3,16,true>(v,s,q):group_launch<3,32,true>(v,s,q);
  return v.p.d[3]==16?group_launch<3,16,false>(v,s,q):group_launch<3,32,false>(v,s,q);
}
