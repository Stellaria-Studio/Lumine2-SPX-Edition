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
  if (op <= 4)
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
  return GPU(GetLastError)() == 0;
}
