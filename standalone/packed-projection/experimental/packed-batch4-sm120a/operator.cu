// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ inline float e2(unsigned x) {
  const float v[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
  return (x & 8) ? -v[x&7] : v[x&7];
}
__device__ inline float nf(unsigned x) {
  const float v[] = {.117f,.351f,.625f,1.f};
  return (x & 4) ? -v[x&3] : v[x&3];
}
__device__ inline float e4(unsigned x) {
  unsigned ex=(x>>3)&15, man=x&7;
  float y=ex?ldexpf(1.f+float(man)*.125f,int(ex)-7):float(man)*0.001953125f;
  return x&128 ? -y : y;
}
// Codec: 0=INT3, 1=NF3, 2=MXFP4, 3=NVFP4.
extern "C" __global__ void spx_packed_linear_batch4(
  const uint32_t* __restrict__ words, const void* __restrict__ scales,
  const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
  int n,int k,int nwords,int scale_bytes,int group,int codec,float outer,int batch)
{
  const int lane=threadIdx.x&31, row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (row>=n || batch<2 || batch>4) return;
  const uint32_t* const row_words=words+size_t(row)*nwords;
  const unsigned char* const row_scales=(const unsigned char*)scales+size_t(row)*scale_bytes;
  float s[4]={};
  for (int col=lane;col<k;col+=32) {
    float w;
    if (codec<2) {
      const int bit=3*col, i=bit>>5, shift=bit&31;
      unsigned code=row_words[i]>>shift;
      if (shift>29 && i+1<nwords) code|=row_words[i+1]<<(32-shift);
      code&=7u;
      const float a=__half2float(reinterpret_cast<const __half*>(row_scales)[col/group]);
      w=(codec==0?float(int(code^4u)-4):nf(code))*a;
    } else {
      unsigned code=(row_words[col>>3]>>(4*(col&7)))&15u;
      unsigned z=row_scales[col/group];
      float a=codec==2?__uint_as_float(z<<23):e4(z);
      w=e2(code)*a*outer;
    }
    w=__bfloat162float(__float2bfloat16_rn(w));
    for(int m=0;m<4;++m) if(m<batch) s[m]=fmaf(w,__bfloat162float(x[size_t(m)*k+col]),s[m]);
  }
  for(int m=0;m<4;++m) if(m<batch){ for(int delta=16;delta>0;delta>>=1) s[m]+=__shfl_down_sync(0xffffffffu,s[m],delta); if(lane==0) y[size_t(m)*n+row]=__float2bfloat16_rn(s[m]); }

}
