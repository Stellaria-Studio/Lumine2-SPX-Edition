// SPDX-License-Identifier: Apache-2.0
// gfx1101 wave32 only. No raw addresses or tensor data retained between calls.
#include <cstring>
#include <cmath>
#include <vector>
namespace {
using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using S8x16 = signed char __attribute__((ext_vector_type(16)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using I32x8 = int __attribute__((ext_vector_type(8)));

static bool eligible(const OwnedViews &v, int op) {
  unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
  return op==1 && m>=16 && n%16==0 && k && k%64==0 &&
         v.weightPitch >= k*3/8 && v.weightPitch%4==0 &&
         v.scalePitch >= k/32 && v.scalePitch%2==0;
}
// 16 consecutive values occupy exactly six bytes. The sign bit is bit two.
__device__ __forceinline__ S8x16 unpack(const unsigned char *p) {
  unsigned short u[3];
  __builtin_memcpy(u,p,6);
  unsigned lo=u[0] | (unsigned(u[1])<<16);
  unsigned hi=(unsigned(u[1])>>8) | (unsigned(u[2])<<8);
  S8x16 r;
  #pragma unroll
  for (int i=0;i<8;++i) {
    r[i]   =int(((lo>>(3*i))&7)^4)-4;
    r[8+i] =int(((hi>>(3*i))&7)^4)-4;
  }
  return r;
}

// Scale each activation row independently for each aligned group of 64.
// One whole wave reads 64 FP16 values, with explicit zero-block handling.
__global__ void pack_a(const _Float16 *x, signed char *q, float *sc, unsigned groups) {
  unsigned b=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  if (b>=groups) return;
  unsigned lane=threadIdx.x&31, pos=b*64+2*lane;
  float a=float(x[pos]), c=float(x[pos+1]);
  float top=fmaxf(fabsf(a),fabsf(c));
  #pragma unroll
  for (int i=16;i;i>>=1) top=fmaxf(top,__shfl_xor(top,i,32));
  float s=top/127.f;
  if (!lane) sc[b]=s;
  q[pos]=s ? static_cast<signed char>(nearbyintf(a/s)) : 0;
  q[pos+1]=s ? static_cast<signed char>(nearbyintf(c/s)) : 0;
}

// 4 independent waves per workgroup. Each wave covers 32 rows x 16 outputs.
// A/B use the duplicate lane layout of gfx11. D has eight interleaved rows.
template<bool Int8>
__global__ void gemm3(OwnedViews v, const signed char *q, const float *sa) {
  const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
  const unsigned lane=threadIdx.x&15, halfWave=(threadIdx.x>>4)&1;
  const unsigned col=blockIdx.x*64+(threadIdx.x/32)*16+lane;
  if (col>=n) return; // n is a multiple of 16, so always wave-uniform
  const unsigned tile=blockIdx.y*32, tail=m-1;
  const unsigned r0=min(tail,tile+lane), r1=min(tail,tile+16+lane);
  const auto *wb=(const unsigned char*)v.b+size_t(col)*v.weightPitch;
  const auto *sw=(const _Float16*)((const unsigned char*)v.c+size_t(col)*v.scalePitch);
  const auto *x=(const _Float16*)v.a;
  F32x8 sum0{},sum1{};
  for (unsigned g=0;g<k/64;g++) {
    F32x8 f0{},f1{};
    I32x8 c0{},c1{};
    #pragma unroll
    for (unsigned j=0;j<4;j++) {
      S8x16 w=unpack(wb+g*24+j*6);
      size_t off0=size_t(r0)*k+64*g+16*j, off1=size_t(r1)*k+64*g+16*j;
      if constexpr (Int8) {
        I32x4 a0,a1,b=__builtin_bit_cast(I32x4,w);
        __builtin_memcpy(&a0,q+off0,16);
        __builtin_memcpy(&a1,q+off1,16);
        c0=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a0,true,b,c0,false);
        c1=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a1,true,b,c1,false);
      } else {
        F16x16 a0,a1,b=__builtin_convertvector(w,F16x16);
        __builtin_memcpy(&a0,x+off0,32);
        __builtin_memcpy(&a1,x+off1,32);
        f0=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b,f0);
        f1=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b,f1);
      }
    }
    const float ws=float(sw[g]);
    if constexpr (Int8) {
      // Apply W and A scales once per group. Integer sum is bounded by 64*4*127.
      const float as0=sa[r0*(k/64)+g], as1=sa[r1*(k/64)+g];
      #pragma unroll
      for (int i=0;i<8;i++) {
        int ix=2*i+halfWave;
        sum0[i]+=float(c0[i])*(ws*__shfl(as0,ix,32));
        sum1[i]+=float(c1[i])*(ws*__shfl(as1,ix,32));
      }
    } else {
      sum0+=f0*ws;
      sum1+=f1*ws;
    }
  }
  #pragma unroll
  for (int i=0;i<8;i++) {
    unsigned row=tile+2*i+halfWave;
    if (row<m) v.out[size_t(row)*n+col]=sum0[i];
    if (row+16<m) v.out[size_t(row+16)*n+col]=sum1[i];
  }
}

static bool fast(OwnedViews v, Stream s, bool i8, signed char *scratch) {
  const unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
  dim3 grid((n+63)/64,(m+31)/32);
  if (i8) {
    unsigned groups=m*(k/64);
    float *sc=(float*)(scratch+size_t(m)*k);
    pack_a<<<(groups+3)/4,128,0,s>>>((const _Float16*)v.a,scratch,sc,groups);
    if (hipGetLastError()) return false;
    gemm3<true><<<grid,128,0,s>>>(v,scratch,sc);
  } else {
    gemm3<false><<<grid,128,0,s>>>(v,nullptr,nullptr);
  }
  return !hipGetLastError();
}

#ifdef BX_MIXED
#include "mixed.hpp"
#endif
// Only the shadow route reads both destinations. Return aggregate diagnostics
// to the host and keep the public sample's tensor as the actual network output.
struct Errors { float energy, sq, abs, peak; };
__global__ void error_tiles(const float *ref, const float *trial, unsigned length, Errors *out) {
  unsigned i=blockIdx.x*4096+threadIdx.x;
  float base=0, err=0, mx=0, peak=0;
  for (unsigned t=i;t<min(length,(blockIdx.x+1)*4096);t+=128) {
    float a=ref[t],d=trial[t]-a;
    base+=a*a; err+=d*d;
    mx=fmaxf(mx,fabsf(d)); peak=fmaxf(peak,fabsf(a));
  }
  #pragma unroll
  for (int n=16;n;n>>=1) {
    base+=__shfl_down(base,n,32);
    err+=__shfl_down(err,n,32);
    mx=fmaxf(mx,__shfl_down(mx,n,32));
    peak=fmaxf(peak,__shfl_down(peak,n,32));
  }
  if (!(threadIdx.x&31)) out[blockIdx.x*4+threadIdx.x/32]={base,err,mx,peak};
}

struct Temp {
  void *ptr=nullptr;
  Temp() = default;
  Temp(const Temp&)=delete;
  bool get(size_t n) {return !hipMalloc(&ptr,n);}
  ~Temp() {if (ptr) (void)hipFree(ptr);}
};
struct Times {
  Event a{},b{};
  bool before(Stream s) {return !hipEventCreate(&a)&&!hipEventCreate(&b)&&!hipEventRecord(a,s);}
  bool after(Stream s,float &ms) {
    return !hipEventRecord(b,s)&&!hipEventSynchronize(b)&&!hipEventElapsedTime(&ms,a,b);
  }
  ~Times() {
    if (a) (void)hipEventDestroy(a);
    if (b) (void)hipEventDestroy(b);
  }
};

static bool compare(OwnedViews v, Stream s, bool i8, signed char *scratch,
                    float *dst, Errors *stats, float original, int op) {
  const float *ref=v.out; v.out=dst;
  const unsigned length=v.p.d[0]*v.p.d[1], blocks=(length+4095)/4096;
  Times tm;
  float ms=0;
  if (!tm.before(s)) return false;
#ifdef BX_MIXED
  if (!run_ext(v,s,i8,scratch,op)) return false;
#else
  if (op!=1 || !fast(v,s,i8,scratch)) return false;
#endif
  if (!tm.after(s,ms)) return false;
  error_tiles<<<blocks,128,0,s>>>(ref,dst,length,stats);
  std::vector<Errors> host(blocks*4);
  if (hipGetLastError() || hipMemcpyAsync(host.data(),stats,host.size()*sizeof(Errors),
                                         hipMemcpyDeviceToHost,s) || hipStreamSynchronize(s)) return false;
  double base=0,err=0;
  float mx=0,peak=0;
  for (const auto &t:host) {
    base+=t.energy; err+=t.sq;
    mx=fmaxf(mx,t.abs); peak=fmaxf(peak,t.peak);
  }
  if (!std::isfinite(base) || !std::isfinite(err)) return false;
  fprintf(stderr,"BXERR,%d,%u,%u,%u,%.9g,%.9g,%.13g,%.13g,%.10g,%.10g\n",
          i8?2:1,v.p.d[0],v.p.d[1],v.p.d[2],original,ms,base,err,mx,peak);
  return true;
}

static int dispatch(OwnedViews v, Stream stream, int op) {
  const char *mode=std::getenv("BX_PERF_MODE");
  if (!mode) return 0;
#ifdef BX_MIXED
  bool shadow=!strcmp(mode,"codes");
  if (!shadow && strcmp(mode,"mixed")) return 0;
  if (op==1) return fast(v,stream,false,nullptr)?1:-1;
  if (!shadow) return run_ext(v,stream,false,nullptr,op)?4:-1;
#else
  if (!strcmp(mode,"half")) return fast(v,stream,false,nullptr)?1:-1;
  bool shadow=!strcmp(mode,"shadow");
  if (!shadow && strcmp(mode,"int8")) return 0;
#endif
  unsigned m=v.p.d[0], n=v.p.d[1], k=v.p.d[2];
  size_t act=size_t(m)*k;
  Temp buf;
  if (op!=2 && !buf.get(act+act/(op==1?64:v.p.d[3])*sizeof(float))) return -1;
  auto scratch=(signed char*)buf.ptr;
  if (!shadow) {
    bool ok=fast(v,stream,true,scratch);
    return ok&&!hipStreamSynchronize(stream)?2:-1;
  }
  size_t values=size_t(m)*n, blocks=(values+4095)/4096;
  Temp test,errors;
  if (!test.get(values*sizeof(float)) || !errors.get(blocks*4*sizeof(Errors))) return -1;
  Times tm;
  float original=0;
  if (!tm.before(stream)) return -1;
  project<<<dim3(n,(m+3)/4),width,0,stream>>>(v,op);
  if (hipGetLastError() || !tm.after(stream,original)) return -1;
  for (int i=0;i<(op==2?1:2);i++) {
    if (!compare(v,stream,i==1,scratch,(float*)test.ptr,(Errors*)errors.ptr,original,op)) return -1;
  }
  return op==1?3:5;
}
} // namespace
