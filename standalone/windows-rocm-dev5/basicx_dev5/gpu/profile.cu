// SPDX-License-Identifier: Apache-2.0
// Device reference for the same public V3 contracts as portable.cpp.
// Compile with nvcc or hipcc. No runtime-private headers or host weight copies.
#include "device_adapter.cuh"
namespace {
constexpr unsigned sampleDomain = BX_SAMPLE_DOMAIN;
constexpr char sampleDevice[] = KEY;
int fence(void *, uint64_t stream, uint64_t event, char *, uint32_t) {
  return !event && !GPU(SetDevice)(0) && drain(nullptr, stream);
}
} // namespace
#include "portable_contract.h"

namespace {
constexpr int width = 128;
struct OwnedViews {
  Params p;
  const float *a, *b, *c, *d;
  float *out;
  uint64_t weightPitch, scalePitch;
};
__device__ float sumBlock(float x) {
  __shared__ float tmp[width];
  int i = threadIdx.x;
  tmp[i] = x;
  for (int stride = width / 2; stride; stride >>= 1) {
    __syncthreads();
    if (i < stride)
      tmp[i] += tmp[i + stride];
  }
  __syncthreads();
  float total = tmp[0];
  __syncthreads();
  return total;
}
__device__ uint16_t toBF(float x) {
  unsigned u = __float_as_uint(x);
  return (u + 32767 + ((u >> 16) & 1)) >> 16;
}
__device__ float fromBF(uint16_t x) {
  return __uint_as_float(unsigned(x) << 16);
}
__device__ float level(unsigned op, unsigned code) {
  constexpr float nf[] = {.117f, .351f, .625f, 1}, w3[] = {0, 1, 2, 4};
  constexpr float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  if (op == 1)
    return float(int(code ^ 4) - 4);
  if (op == 2 || op == 4)
    return (code & 4 ? -1.f : 1.f) * (op == 2 ? nf[code & 3] : w3[code & 3]);
  return (code & 8 ? -1.f : 1.f) * e2m1[code & 7];
}
// One workgroup per output channel, with a small tile of activation rows.
// Read eight adjacent codes once and reuse across the tile.
__global__ void project(OwnedViews v, unsigned op) {
  unsigned m = v.p.d[0], n = v.p.d[1], k = v.p.d[2],
           group = op == 1 ? 64 : v.p.d[3];
  unsigned r = blockIdx.x, t = blockIdx.y * 4;
  unsigned row = op ? r : ((const unsigned *)v.a)[r];
  unsigned rows = op ? min(4u, m - t) : 1;
  auto w = (const uint8_t *)v.b, sc = (const uint8_t *)v.c;
  if (row >= n) {
    for (unsigned i = threadIdx.x; i < k; i += width)
      v.out[r * k + i] = 0;
    return;
  }
  bool three = op == 1 || op == 2 || op == 4;
  float acc[4] = {};
  for (unsigned j = threadIdx.x * 8; j < k; j += width * 8) {
    auto sx = sc + row * v.scalePitch;
    float factor;
    if (op == 1 || op == 2)
      factor = __half2float(((const __half *)sx)[j / group]);
    else if (op == 4 && v.p.d[4]) {
      uint64_t idx =
          ((row / 8 * (k / 128) + j / 128) * 8 + row % 8) * 4 + j % 128 / 32;
      factor = ldexpf(1.f, int(sc[idx]) - 127);
    } else if (group == 16) {
      unsigned x = sx[j / group], e = x >> 3;
      factor =
          ldexpf(float((x & 7) + (e ? 8 : 0)), int(e ? e : 1) - 10) * v.p.scale;
    } else
      factor = ldexpf(1.f, int(sx[j / group]) - 127);
    uint64_t lane = (row / 8 * (k / 64) + j / 64) * 8 + row % 8;
    auto src = op == 4 && v.p.d[4]
                   ? w + 3 * (lane * 8 + (j % 32 / 8) * 2 + j % 64 / 32)
                   : w + row * v.weightPitch + j / 8 * (three ? 3 : 4);
    unsigned codes = src[0] | (src[1] << 8) | (src[2] << 16);
    if (!three)
      codes |= unsigned(src[3]) << 24;
    for (unsigned l = 0; l < 8; l++) {
      float weight = level(op, codes & (three ? 7 : 15)) * factor;
      codes >>= three ? 3 : 4;
      if (!op)
        v.out[r * k + j + l] = weight;
      else
        for (unsigned u = 0; u < rows; u++) {
          size_t i = size_t(t + u) * k + j + l;
          auto a = v.a;
          float x;
          if (op == 4) {
            auto q = a + (i / 32) * 9;
            x = q[0] * ((const int8_t *)(q + 1))[i % 32];
          } else
            x = __half2float(((const __half *)a)[i]);
          acc[u] += weight * x;
        }
    }
  }
  if (op)
    for (unsigned u = 0; u < rows; u++) {
      float total = sumBlock(acc[u]);
      if (!threadIdx.x) {
        unsigned i = (t + u) * n + r;
        if (op == 4 && v.p.d[5])
          ((uint16_t *)v.out)[i] = toBF(total);
        else
          v.out[i] = total;
      }
    }
}
__global__ void quantize(OwnedViews v) {
  unsigned i = blockIdx.x * width + threadIdx.x;
  if (i >= v.p.d[0] * v.p.d[1] / 32)
    return;
  auto a = v.a + 32 * i;
  float peak = 0;
  for (unsigned j = 0; j < 32; j++)
    peak = fmaxf(peak, fabsf(a[j]));
  auto o = v.out + 9 * i;
  o[0] = peak / 127;
  for (unsigned j = 0; j < 32; j++)
    ((int8_t *)(o + 1))[j] = peak ? int8_t(nearbyintf(a[j] / o[0])) : 0;
}
// One lane owns a column of recurrent state. The previous state is immutable.
__global__ void delta(OwnedViews v) {
  unsigned m = v.p.d[0], k = v.p.d[2], heads = v.p.d[3], key = v.p.d[4],
           val = v.p.d[5];
  unsigned h = blockIdx.x, j = blockIdx.y * width + threadIdx.x;
  if (j >= val)
    return;
  size_t off = size_t(h) * key * val + j;
  auto state = v.out + m * heads * val + off;
  for (unsigned i = 0; i < key; i++)
    state[i * val] = v.d[off + i * val];
  for (unsigned t = 0; t < m; t++) {
    unsigned r = t * heads + h, u = t * k + h / (heads / k);
    auto value = v.c + r * (val + 2), q = v.a + u * key, kk = v.b + u * key;
    float decay = expf(value[val + 1]), pred = 0, out = 0;
    for (unsigned i = 0; i < key; i++) {
      state[i * val] *= decay;
      pred += kk[i] * state[i * val];
    }
    float residual = value[val] * (value[j] - pred);
    for (unsigned i = 0; i < key; i++) {
      state[i * val] += kk[i] * residual;
      out += q[i] * state[i * val] * v.p.scale;
    }
    v.out[r * val + j] = out;
  }
}
// SPDX-License-Identifier: Apache-2.0
// Insert after the reference delta in portable_device.cu, targeting gfx1101.
// One wave owns 32 consecutive columns. Keep their FP32 state in registers
// across timesteps. Broadcast the Q/K rows without changing dot-product order.
// A fresh lane read in each pass prevents hoisting all 128 key broadcasts
// across the residual calculation, which would spill the register tile.
__device__ __forceinline__ float delta_read(float x, int i) {
  float y;
  asm volatile("v_readlane_b32 %0, %1, %2" : "=s"(y) : "v"(x), "s"(i));
  return y;
}
__global__ void delta_registers_128(OwnedViews v) {
  const unsigned lane = threadIdx.x, h = blockIdx.x, j = blockIdx.y * 32 + lane;
  const unsigned steps = v.p.d[0], keys = v.p.d[2], heads = v.p.d[3];
  if (!steps) return;
  const unsigned group = h / (heads / keys);
  const size_t off = size_t(h) * 128 * 128 + j;
  float s[128];
#pragma unroll
  for (int i = 0; i < 128; ++i)
    s[i] = v.d[off + i * 128];

  for (unsigned t = 0; t < steps; ++t) {
    const size_t r = size_t(t) * heads + h;
    const size_t u = (size_t(t) * keys + group) * 128 + lane;
    const float *value = v.c + r * 130;
    const float decay = expf(value[129]);
    float k[4], q[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      k[b] = v.b[u + b * 32];
      q[b] = v.a[u + b * 32];
    }
    float pred = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; ++i) {
      s[i] *= decay;
      pred = fmaf(delta_read(k[i / 32], i % 32), s[i], pred);
    }
    const float residual = value[128] * (value[j] - pred);
    float y = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; ++i) {
      s[i] = fmaf(delta_read(k[i / 32], i % 32), residual, s[i]);
      y = fmaf(delta_read(q[i / 32], i % 32) * s[i], v.p.scale, y);
    }
    v.out[r * 128 + j] = y;
  }
  float *dst = v.out + size_t(steps) * heads * 128 + off;
#pragma unroll
  for (int i = 0; i < 128; ++i)
    dst[i * 128] = s[i];
}

// False means no launch. The normal V3 finish callback checks launch errors.
static bool launch_delta_fast(OwnedViews v, hipStream_t stream) {
  const auto *d = v.p.d;
  if (!d[0] || d[1] != 1 || !d[2] || !d[3] || d[3] % d[2] ||
      d[4] != 128 || d[5] != 128)
    return false;
  delta_registers_128<<<dim3(d[3], 4), 32, 0, stream>>>(v);
  return true;
}

// SPDX-License-Identifier: Apache-2.0
// Insert in the dev5 device adapter's anonymous namespace after level().
// gfx1101, wave32. One wave computes one result, with four waves per block.
// Lane l keeps the original project() threads l, l+32, l+64, l+96 in
// registers. This preserves both their FMA order and sumBlock's reduction
// tree without a workgroup barrier or a shared-memory reduction buffer.
template<unsigned Op, unsigned Group>
__global__ void gemv_wave32(OwnedViews v) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned col = blockIdx.x * 4 + (threadIdx.x >> 5);
  const unsigned n = v.p.d[1], k = v.p.d[2];
  if (col >= n) return;  // uniform within the wave
  const auto *act = (const _Float16 *)v.a + size_t(blockIdx.y) * k;
  const auto *w = (const unsigned *)((const uint8_t *)v.b + col * v.weightPitch);
  const auto *sc = (const uint8_t *)v.c + col * v.scalePitch;
  float partial[4] = {};
  for (unsigned base = 0; base < k; base += 1024) {
    #pragma unroll
    for (unsigned part = 0; part < 4; ++part) {
      const unsigned j = base + part * 256 + lane * 8;
      unsigned bits;
      if constexpr (Op == 3) {
        bits = w[j / 8];
      } else {
        // Four lanes consume three aligned words. Their byte offsets within
        // each word are 0, 3, 2, 1. Only lanes 1 and 2 need the next word,
        // already loaded by the next lane. Never overread the last triplet.
        const unsigned byte = j / 8 * 3;
        const unsigned lo = w[byte >> 2];
        const unsigned hi = __shfl_down(lo, 1, 32);
        bits = (uint64_t(lo) | (uint64_t(hi) << 32)) >> ((byte & 3) * 8);
      }
      float factor;
      if constexpr (Op != 3) {
        factor = float(((const _Float16 *)sc)[j / Group]);
      } else if constexpr (Group == 16) {
        const unsigned x = sc[j / Group], e = x >> 3;
        factor = ldexpf(float((x & 7) + (e ? 8 : 0)), int(e ? e : 1) - 10) * v.p.scale;
      } else {
        factor = ldexpf(1.f, int(sc[j / Group]) - 127);
      }
      _Float16 a[8];
      __builtin_memcpy(a, __builtin_assume_aligned(act + j, 16), sizeof(a));
      constexpr unsigned step = Op == 3 ? 4 : 3;
      #pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        float weight = level(Op, bits & ((1u << step) - 1)) * factor;
        partial[part] += weight * float(a[i]);
        bits >>= step;
      }
    }
  }
  float sum = (partial[0] + partial[2]) + (partial[1] + partial[3]);
  #pragma unroll
  for (unsigned stride = 16; stride; stride >>= 1)
    sum += __shfl_down(sum, stride, 32);
  if (!lane) v.out[size_t(blockIdx.y) * n + col] = sum;
}

static bool launch_gemv_fast(OwnedViews v, hipStream_t stream, int op) {
  const unsigned m = v.p.d[0], n = v.p.d[1], k = v.p.d[2];
  const unsigned group = op == 1 ? 64 : v.p.d[3];
  // The 1024-column tile covers every measured MP3.5b2 decode shape.
  // Leave all partial tiles and other layouts to the SDK reference.
  if (op < 1 || op > 3 || !m || m > 4 || !n || !k || k % 1024 ||
      (uintptr_t(v.a) & 15) || (uintptr_t(v.b) & 3) || (v.weightPitch & 3) ||
      v.weightPitch < size_t(k / 8) * (op == 3 ? 4 : 3)) return false;
  if (op == 3) {
    if ((group != 16 && group != 32) || v.scalePitch < k / group) return false;
  } else {
    if ((group != 32 && group != 64) || (uintptr_t(v.c) & 1) ||
        (v.scalePitch & 1) || v.scalePitch < 2 * (k / group)) return false;
  }
  const dim3 grid((n - 1) / 4 + 1, m);
  if (op == 1)
    gemv_wave32<1,64><<<grid,128,0,stream>>>(v);
  else if (op == 2 && group == 32)
    gemv_wave32<2,32><<<grid,128,0,stream>>>(v);
  else if (op == 2)
    gemv_wave32<2,64><<<grid,128,0,stream>>>(v);
  else if (group == 16)
    gemv_wave32<3,16><<<grid,128,0,stream>>>(v);
  else
    gemv_wave32<3,32><<<grid,128,0,stream>>>(v);
  // The adapter's Measure::finish owns the launch status. Never consume
  // its error here and accidentally dispatch the reference a second time.
  return true;
}

__global__ void storeKV(OwnedViews v) {
  unsigned m = v.p.d[0], stride = v.p.d[1] * v.p.d[2], cap = v.p.d[4];
  auto table = (const unsigned *)v.b;
  unsigned row = blockIdx.x, pos = table[row];
  if (pos >= cap || table[m + pos / 32] >= cap / 32)
    return;
  unsigned slot = table[m + pos / 32] * 32 + pos % 32;
  for (unsigned i = threadIdx.x; i < stride; i += width)
    ((uint16_t *)v.out)[slot * stride + i] = toBF(v.a[row * stride + i]);
}
// The contract checks head width 256 and page length 32.
__global__ void attention(OwnedViews v, unsigned op) {
  unsigned m = v.p.d[0], n = v.p.d[1], kv = v.p.d[3], cap = v.p.d[4];
  unsigned row = blockIdx.x, t = row / n, h = row % n, i = threadIdx.x;
  unsigned parts = (cap + 255) / 256, seg = blockIdx.y;
  auto table = (const unsigned *)v.d;
  float peak = __uint_as_float(0xff800000u), sum = 0, a = 0, b = 0;
  bool partial = op == 8 || op == 11;
  unsigned begin = partial ? seg * 256 : 0;
  unsigned end = op == 10 ? parts : min(cap, table[t] + 1);
  if (partial)
    end = min(end, begin + 256);
  for (unsigned pos = begin; pos < end; pos++) {
    float score, denom = 1, left, right;
    if (op == 10) {
      auto src = v.a + (row * parts + pos) * 258;
      if (src[1] == 0)
        continue;
      score = src[0];
      denom = src[1];
      left = src[2 + i];
      right = src[2 + i + width];
    } else {
      unsigned page = table[m + pos / 32];
      if (page >= cap / 32)
        return;
      size_t base = ((page * 32 + pos % 32) * kv + h / (n / kv)) * 256 + i;
      auto keys = (const uint16_t *)v.b + base,
           values = (const uint16_t *)v.c + base;
      auto q = v.a + row * 256 + i;
      score = v.p.scale *
              sumBlock(q[0] * fromBF(keys[0]) + q[width] * fromBF(keys[width]));
      left = fromBF(values[0]);
      right = fromBF(values[width]);
    }
    float top = fmaxf(peak, score), l = expf(peak - top), r = expf(score - top);
    a = a * l + r * left;
    b = b * l + r * right;
    sum = sum * l + r * denom;
    peak = top;
  }
  if (partial) {
    auto out = v.out + (row * parts + seg) * 258;
    if (!i) {
      out[0] = peak;
      out[1] = sum;
    }
    out[2 + i] = a;
    out[2 + i + width] = b;
  } else {
    v.out[row * 256 + i] = a / sum;
    v.out[row * 256 + i + width] = b / sum;
  }
}
} // namespace

#define BX_MIXED 1
// SPDX-License-Identifier: Apache-2.0
// Diagnostic only. Do not log activations, addresses, model content or the prompt.
#include <chrono>
#include <cstdlib>
namespace {
using Wall = std::chrono::system_clock;
using Mono = std::chrono::steady_clock;
static long long utc_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
      Wall::now().time_since_epoch()).count();
}
struct Measure {
  bool enabled;
  Stream stream;
  Event a{}, b{};
  long long start;
  Mono::time_point origin;
  explicit Measure(Stream s) : enabled(std::getenv("BX_PERF_TRACE") != nullptr), stream(s) {}
  bool begin() {
    if (!enabled) return true;
    origin = Mono::now();
    start = utc_us();
    return !hipEventCreate(&a) && !hipEventCreate(&b) && !hipEventRecord(a,stream);
  }
  int finish(const OwnedViews &v, int op, int route) {
    if (hipGetLastError()) return 0;
    if (!enabled) return 1;
    float ms = 0;
    if (hipEventRecord(b,stream) || hipEventSynchronize(b) || hipEventElapsedTime(&ms,a,b)) return 0;
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(Mono::now()-origin).count();
    fprintf(stderr, "BXOP,%lld,%lld,%d,%d,%u,%u,%u,%u,%u,%u,%.7f\n",
            start,(long long)elapsed,op,route,v.p.d[0],v.p.d[1],v.p.d[2],v.p.d[3],
            v.p.d[4],v.p.d[5],ms);
    return 1;
  }
  ~Measure() {
    if (a) (void)hipEventDestroy(a);
    if (b) (void)hipEventDestroy(b);
  }
};
} // namespace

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

namespace {
// SPDX-License-Identifier: Apache-2.0
// Quantized activations and W3 codes both use integer matrix instructions.
// The two input scales are applied only after an exact group of 32 products.
__device__ __forceinline__ I32x4 w3_fragment(const uint8_t* weights, size_t base) {
    S8x16 vals;
    #pragma unroll
    for (int part=0;part<2;part++) {
        const uint8_t* data=weights+3*(base+part*2);
        unsigned word=data[0]|(unsigned(data[1])<<8)|(unsigned(data[2])<<16);
        #pragma unroll
        for (int i=0;i<8;i++) {
            int code=(word>>(3*i)) & 7;
            int mag=code&3;
            int x=mag==3 ? 4 : mag;
            vals[8*part+i]=(code&4) ? -x : x;
        }
    }
    return __builtin_bit_cast(I32x4,vals);
}
__global__ void spx_w3_mma(OwnedViews v) {
    const unsigned m=v.p.d[0],n=v.p.d[1],k=v.p.d[2];
    const unsigned lane=threadIdx.x&15, halfWave=(threadIdx.x>>4)&1;
    const unsigned col=blockIdx.x*64+(threadIdx.x/32)*16+lane;
    if (col>=n) return;
    const unsigned tile=blockIdx.y*16,row=min(m-1,tile+lane);
    auto src=v.a+size_t(row)*(k/32)*9;
    const uint8_t* w=(const uint8_t*)v.b;
    const uint8_t* sc=(const uint8_t*)v.c;
    F32x8 acc{};
    for (unsigned g=0;g<k/32;g++) {
        auto q=src+g*9;
        size_t ix=((size_t(col)/8*(k/128)+g/4)*8+col%8)*4+g%4;
        float scale=ldexpf(1.0f,int(sc[ix])-127);
        I32x8 sums{};
        const size_t base=((size_t(col)/8*(k/64)+g/2)*8+col%8)*8+g%2;
        #pragma unroll
        for (unsigned i=0;i<2;i++) {
            I32x4 a;
            __builtin_memcpy(&a,q+1+i*4,16);
            I32x4 b=w3_fragment(w,base+4*i);
            sums=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,sums,false);
        }
        #pragma unroll
        for (int i=0;i<8;i++) acc[i]+=float(sums[i])*(scale*__shfl(q[0],2*i+halfWave,32));
    }
    #pragma unroll
    for (int i=0;i<8;i++) {
        unsigned dst=tile+i*2+halfWave;
        if (dst<m) ((uint16_t*)v.out)[size_t(dst)*n+col]=toBF(acc[i]);
    }
}

static bool launch_w3_fast(OwnedViews v,hipStream_t stream) {
    auto d=v.p.d;
    if (d[0]<16 || d[1]%16 || !d[2] || d[2]%128 || d[3]!=32 || d[4]!=1 || d[5]!=1) return false;
    spx_w3_mma<<<dim3((d[1]+63)/64,(d[0]+15)/16),128,0,stream>>>(v);
    return true;
}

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

// SPDX-License-Identifier: Apache-2.0
// gfx1101 op 9, 256 dimensions, 16 Q heads grouped onto 4 K/V heads.
// This adapter takes the same OwnedViews as the upstream paged attention
// kernel, including the device-resident logical-position and page tables.
// No workspace, host copies, atomics or workgroup barriers.
template<int Heads>
__global__ void attention_prefill_wave(OwnedViews v) {
  static_assert(Heads == 1 || Heads == 2 || Heads == 4);
  constexpr unsigned waves = 4;
  const unsigned lane = threadIdx.x & 31;
  const unsigned h = ((blockIdx.x * waves) + (threadIdx.x >> 5)) * Heads;
  const unsigned t = h / 16, m = v.p.d[0], cap = v.p.d[4];
  const auto *table = reinterpret_cast<const unsigned *>(v.d);
  const unsigned end = min(cap, table[t] + 1);
  float q[Heads][8], acc[Heads][8] = {};
  float peak[Heads], sum[Heads] = {};
  #pragma unroll
  for (int r = 0; r < Heads; ++r) {
    peak[r] = __uint_as_float(0xff800000u);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      q[r][i] = v.a[(h+r)*256 + i*32 + lane];
  }

  // Page numbers need not be contiguous. Every head in this wave uses
  // the same KV head and causal limit, including at the final partial page.
  for (unsigned base = 0; base < end; base += 32) {
    const unsigned page = table[m + base/32];
    if (page >= cap/32) return;
    const unsigned stop = min(32u, end - base);
    const unsigned first = (page * 32 * 4 + (h % 16)/4) * 256 + lane;
    #pragma unroll 1
    for (unsigned p = 0; p < stop; ++p) {
      unsigned j = first + p*1024;
      float k[8], value[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        k[i] = fromBF(reinterpret_cast<const uint16_t *>(v.b)[j+i*32]);
        value[i] = fromBF(reinterpret_cast<const uint16_t *>(v.c)[j+i*32]);
      }

      // Reproduce the 128-thread reference dot product. Each lane owns
      // reference lanes l, l+32, l+64, l+96, preserving the reduction tree.
      float scores[Heads];
      #pragma unroll
      for (int r = 0; r < Heads; ++r) {
        float x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          x[i] = fmaf(q[r][i], k[i], q[r][i+4] * k[i+4]);
        scores[r] = (x[0] + x[2]) + (x[1] + x[3]);
      }
      #pragma unroll
      for (int stride = 16; stride; stride >>= 1) {
        #pragma unroll
        for (int r = 0; r < Heads; ++r)
          scores[r] += __shfl_xor(scores[r], stride, 32);
      }
      #pragma unroll
      for (int r = 0; r < Heads; ++r) {
        // Pin the same rounding points as the SDK kernel. Without these,
        // clang can fold score - top into an FMA or fuse the other product
        // of acc*l + right*value when vectorizing multiple heads.
        float score = v.p.scale * scores[r];
        asm("" : "+v"(score)); // force a rounded score, no emitted instruction
        const float top = fmaxf(peak[r], score);
        const float l = expf(peak[r] - top), right = expf(score - top);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[r][i] = fmaf(acc[r][i], l, right * value[i]);
        peak[r] = top;
        sum[r] = fmaf(sum[r], l, right);
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < Heads; ++r) {
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      v.out[(h+r)*256 + i*32 + lane] = acc[r][i] / sum[r];
  }
}

// Call only for op 9. Both the owned caller and SDK finish retain their
// normal error checks and stream ownership. No device state is retained.
static bool launch_attention_fast(OwnedViews v, hipStream_t stream) {
  const auto *d = v.p.d;
  if (!d[0] || d[0] > d[4] || d[1] != 16 || d[2] != 256 || d[3] != 4 ||
      d[4] % 32 || d[4] > 131072 || d[5] != 1 || d[6] != 32 || d[7] != 34)
    return false;
  attention_prefill_wave<4><<<d[0],128,0,stream>>>(v);
  return true;
}

}
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <set>
namespace {
static int select_gpu_path(OwnedViews v, hipStream_t stream, int op) {
    static const int features=[](){
        const char* p=std::getenv("BX_GPU_UNITS");
        return p ? std::atoi(p) : 0;
    }();
    if (op==6 && (features&1) && launch_delta_fast(v,stream)) return 6;
    if (op>=1 && op<=3 && (features&2) && launch_gemv_fast(v,stream,op)) return 7;
    if (op==4 && (features&4) && launch_w3_fast(v,stream)) return 8;
    if ((op==2 || op==3) && (features&8) && launch_prefill_tile(v,stream,op)) return 9;
    if (op==1 && (features&16) && v.p.d[0]>=48 && launch_i3_panel<3,2,2,1>(v,stream)) return 10;
    if (op==9 && (features&32) && launch_attention_fast(v,stream)) return 11;
    return 0;
}

// Diagnostic mode only. Check the first use of each shape against the SDK reference.
// No device addresses, activations or weights leave the owning invocation.
__global__ void metrics(const void* a,const void* b,size_t n,bool bf,Errors* out) {
    float energy=0,sq=0,peak=0,ab=0;
    for (size_t i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=gridDim.x*blockDim.x) {
        float x=bf ? fromBF(((const uint16_t*)a)[i]) : ((const float*)a)[i];
        float y=bf ? fromBF(((const uint16_t*)b)[i]) : ((const float*)b)[i];
        float d=x-y;
        energy+=x*x;sq+=d*d;peak=fmaxf(peak,fabsf(x));ab=fmaxf(ab,fabsf(d));
    }
    for(int j=16;j;j/=2) {
        energy+=__shfl_down(energy,j,32);sq+=__shfl_down(sq,j,32);
        peak=fmaxf(peak,__shfl_down(peak,j,32));ab=fmaxf(ab,__shfl_down(ab,j,32));
    }
    if (!(threadIdx.x&31)) out[(blockIdx.x*blockDim.x+threadIdx.x)/32]={energy,sq,ab,peak};
}
static bool verify_gpu(OwnedViews v, hipStream_t stream, int op) {
    static const bool checking=std::getenv("BX_GPU_COMPARE")!=nullptr;
    if (!checking) return true;
    auto d=v.p.d;
    static thread_local std::set<std::array<unsigned,7>> seen;
    if(!seen.insert({unsigned(op),d[0],d[1],d[2],d[3],d[4],d[5]}).second) return true;
    size_t elems=op==6?size_t(d[0]+d[4])*d[3]*d[5]:size_t(d[0])*d[1];
    if (op==9) elems*=d[2];
    bool bf=op==4 && d[5];
    Temp ref,diff;
    if(!ref.get(elems*(bf?2:4)) || !diff.get(256*4*sizeof(Errors))) return false;
    const void* trial=v.out;
    v.out=(float*)ref.ptr;
    if (op==6) delta<<<dim3(d[3],(d[5]+width-1)/width),width,0,stream>>>(v);
    else if (op==9) attention<<<d[0]*d[1],128,0,stream>>>(v,9);
    else if (op==1 && d[0]>=48 && eligible(v,op)) {
        if (!fast(v,stream,false,nullptr)) return false;
    }
    else if ((op==2 || op==3) && eligible_more(v,op)) {
        if (!run_ext(v,stream,false,nullptr,op)) return false;
    }
    else project<<<dim3(d[1],(d[0]+3)/4),width,0,stream>>>(v,op);
    if(hipGetLastError()) return false;
    metrics<<<256,128,0,stream>>>(ref.ptr,trial,elems,bf,(Errors*)diff.ptr);
    std::array<Errors,1024> sampled;
    if(hipGetLastError() || hipMemcpyAsync(sampled.data(),diff.ptr,sizeof(sampled),hipMemcpyDeviceToHost,stream) ||
        hipStreamSynchronize(stream)) return false;
    double energy=0,err=0,ab=0,peak=0;
    for(auto &s:sampled) {
        energy+=s.energy;err+=s.sq;peak=fmax(peak,s.peak);ab=fmax(ab,s.abs);
    }
    if (!std::isfinite(energy) || !std::isfinite(err)) return false;
    fprintf(stderr,"BXNUM,%d,%u,%u,%u,%u,%u,%u,%llu,%.9g,%.9g,%.9g\n",op,d[0],d[1],d[2],d[3],d[4],d[5],
        (unsigned long long)elems,sqrt(err/fmax(energy,1.e-30)),ab,peak);
    return true;
}
} // namespace

API int basicx_execute_v3(void *, const BasicXCallV3 *call, uint64_t *done,
                          char *, uint32_t) {
  if (!call || !call->invocation || !done || GPU(SetDevice)(0))
    return 0;
  OwnedViews v{};
  if (!v.p.load(call->parameters))
    return 0;
  int op = indexOf(call->semantic);
  const auto *x = call->views;
  unsigned m = v.p.d[0], n = v.p.d[1];
  v.a = (const float *)x[0].tensor.data;
  v.b = (const float *)x[1].tensor.data;
  v.c = (const float *)x[2].tensor.data;
  v.d = (const float *)x[3].tensor.data;
  v.out = (float *)x[4].tensor.data;
  v.weightPitch = x[1].tensor.extentBytes / n;
  v.scalePitch = x[2].tensor.extentBytes / n;
  Stream stream = (Stream)call->invocation->nativeStream;
  *done = 0;
  if (op < 0)
    return 0;
  Measure timer(stream);
  if (!timer.begin()) return 0;
  int route = select_gpu_path(v,stream,op);
  if (route && (hipGetLastError() || !verify_gpu(v,stream,op))) return 0;
  if (!route && (eligible(v, op) || eligible_more(v,op))) route = dispatch(v, stream, op);
  if (route < 0) return 0;
  if (route) { /* dispatched above */ }
  else if (op <= 4)
    project<<<dim3(op ? n : m, op ? (m + 3) / 4 : 1), width, 0, stream>>>(v,
                                                                          op);
  else if (op == 5)
    quantize<<<(m * n / 32 + width - 1) / width, width, 0, stream>>>(v);
  else if (op == 6)
    delta<<<dim3(v.p.d[3], (v.p.d[5] + width - 1) / width), width, 0, stream>>>(
        v);
  else if (op == 7)
    storeKV<<<m, width, 0, stream>>>(v);
  else
    attention<<<dim3(m * n, op == 8 || op == 11 ? (v.p.d[4] + 255) / 256 : 1),
                width, 0, stream>>>(v, op);
  return timer.finish(v,op,route);
}
