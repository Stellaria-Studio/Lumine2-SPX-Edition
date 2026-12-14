// SPDX-License-Identifier: Apache-2.0
// Portable CPU conformance example. Uses only public views and scalar codecs.
#include <BasicX/BasicXBackendCall.h>
#include <BasicX/SPXReference.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __F16C__
#include <immintrin.h>
#endif
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
struct Op {
  const char *name;
  unsigned mask, effects;
};
constexpr Op ops[] = {
    {"embedding.scaled_fp4_lookup", 7, 0},
    {"matrix.int3_linear_mma_f16", 7, 0},
    {"matrix.nf3_linear_mma_f16", 7, 0},
    {"matrix.scaled_fp4_linear_mma_f16", 7, 0},
    {"matrix.mxfp4_w3_linear_mmq_i8_tile16", 23, 0},
    {"quant.activation_blocks_i8_f32", 16, 0},
    {"ssm.gated_delta_chunk", 0, 2},
    {"state.pack_paged_kv_wide", 18, 2},
    {"attention.paged_partition_wave32_quad", 14, 1},
    {"attention.paged_grouped_wide", 14, 1},
    {"attention.merge_paged_wide", 0, 0},
    {"attention.paged_partition_wave32_verify4", 14, 1},
};
int fence(void *, uint64_t queue, uint64_t event, char *, uint32_t) {
  return !queue && !event;
}
float fp16(uint16_t w) {
  return (w >> 15 ? -1 : 1) * basicx_spx_minifloat(w & 32767, 10, 15);
}
uint16_t bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return (u + 32767 + ((u >> 16) & 1)) >> 16;
}
float unpack(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float x;
  memcpy(&x, &u, 4);
  return x;
}
struct Params {
  unsigned d[8]{};
  float scale = 0;
  bool load(const char *text) {
    const char *s = strstr(text, "\"scalar\":");
    auto p = strchr(text, '[');
    if (!p || !s)
      return false;
    scale = strtof(s + 9, nullptr);
    for (auto &v : d) {
      char *end = nullptr;
      v = strtoul(p + 1, &end, 10);
      if (!end || end == p + 1 || (*end != ',' && *end != ']'))
        return false;
      p = end;
    }
    return *p == ']' && std::isfinite(scale);
  }
};
int indexOf(const char *name) {
  for (unsigned i = 0; i < sizeof(ops) / sizeof(*ops); ++i)
    if (!strcmp(ops[i].name, name))
      return int(i);
  return -1;
}
} // namespace
API int basicx_describe_realization_v2(uint32_t i, BasicXRealizationV2 *r) {
  if (i >= sizeof(ops) / sizeof(*ops) || !r || r->abiVersion != 2 ||
      r->structBytes < sizeof(*r))
    return 0;
  snprintf(r->identifier, sizeof(r->identifier), "portable.%u", i);
  strcpy(r->deviceKey, "host");
  strcpy(r->semantic, ops[i].name);
  strcpy(r->arithmetic, "F32");
  strcpy(r->accumulator, "F32");
  r->inputCount = 4;
  r->outputCount = 1;
  r->workingSetBytes = 2ull << 30;
  for (unsigned j = 0; j < 5; ++j) {
    auto &v = r->operands[j];
    bool packed = (ops[i].mask >> j) & 1;
    v.dataType = packed ? 4 : 0;
    v.alignment = 4;
    v.rank = 1;
    strcpy(v.codec, packed ? "I32" : "F32");
    strcpy(v.layout, "dense.le.row");
  }
  r->execution.abiVersion = 1;
  r->execution.structBytes = sizeof(r->execution);
  r->execution.waitCompletion = fence;
  return 1;
}
API int basicx_query_v3(void *, const BasicXCallV3 *c,
                        BasicXRequirementsV3 *q) {
  Params params;
  int op = indexOf(c->semantic);
  if (op < 0 || !params.load(c->parameters) || c->inputCount != 4 ||
      c->outputCount != 1)
    return 0;
  // This fixture supports only the documented dense, single-cohort profile.
  auto d = params.d;
  const uint64_t m = d[0], n = d[1], k = d[2], g = d[3], cap = d[4];
  if (!m || !n || m > 131072 || n > 1048576 || k > 65536 || m * n > 0x3fffffff)
    return 0;
  for (int i = 0; i < 5; i++) {
    const auto &t = c->views[i].tensor;
    if (t.domain || t.rank != 1 || t.byteStrides[0] != 4 || t.shape[0] <= 0 ||
        uint64_t(t.shape[0]) * 4 != t.extentBytes ||
        t.extentBytes > (2ull << 30))
      return 0;
  }
  auto words = [&](int i) -> uint64_t {
    return c->views[i].tensor.extentBytes / 4;
  };
  if (op <= 4) {
    if (!k || k % 8)
      return 0;
    const bool fp4 = op == 0 || op == 3;
    if ((fp4 && g != 16 && g != 32) || (op == 2 && g != 32 && g != 64) ||
        (op == 4 && (g != 32 || k % 128 || n % 8)))
      return 0;
    const uint64_t block = op == 1 ? 64 : g;
    const auto groupBytes = fp4 || op == 4 ? 1 : 2;
    if (words(1) % n || words(2) % n || words(1) * 32 < n * k * (fp4 ? 4 : 3) ||
        words(2) * 4 < n * ((k + block - 1) / block) * groupBytes)
      return 0;
    if (words(0) != (op == 0 ? m : op == 4 ? m * k / 32 * 9 : m * k / 2))
      return 0;
    if (words(4) != (op == 0 ? m * k : op == 4 && d[5] ? m * n / 2 : m * n))
      return 0;
  } else if (op == 5) {
    if (n % 32 || words(0) != m * n || words(4) != m * n / 32 * 9)
      return 0;
  } else if (op == 6) {
    if (!k || !g || g > 256 || g % k || !cap || cap > 1024 || !d[5] ||
        d[5] > 1024 || n != 1)
      return 0;
    if (words(0) != m * n * k * cap || words(1) != words(0) ||
        words(2) != m * n * g * (d[5] + 2) || words(3) != n * g * cap * d[5] ||
        words(4) != words(3) + m * n * g * d[5])
      return 0;
  } else {
    if (!cap || cap > 131072 || cap % 32 || d[5] != 1 || d[6] != 32 ||
        k != 256 || n > 256 || m > cap)
      return 0;
    uint64_t parts = (cap + 255) / 256, partial = m * n * parts * (k + 2);
    if (op == 7) {
      if (d[7] != 2 || words(0) != m * n * k || words(1) != m + cap / 32 ||
          words(4) != cap * n * k / 2)
        return 0;
    } else if (op == 10) {
      if (words(0) != partial || words(4) != m * n * k)
        return 0;
    } else if (!g || n % g || d[7] != 34 || words(0) != m * n * k ||
               words(1) != cap * g * k / 2 || words(2) != words(1) ||
               words(3) != m + cap / 32 ||
               words(4) != (op == 9 ? m * n * k : partial))
      return 0;
  }

  q->effects = ops[op].effects;
  return 1;
}
API int basicx_execute_v3(void *, const BasicXCallV3 *c, uint64_t *done, char *,
                          uint32_t) {
  Params p;
  if (!p.load(c->parameters))
    return 0;
  auto v = c->views;
  const int op = indexOf(c->semantic);
  const unsigned m = p.d[0], n = p.d[1], k = p.d[2];
  auto a = (const float *)v[0].tensor.data, b = (const float *)v[1].tensor.data;
  auto y = (const float *)v[2].tensor.data, z = (const float *)v[3].tensor.data;
  auto o = (float *)v[4].tensor.data;
  *done = 0;
  if (op <= 4 && op >= 0) {
    unsigned group = op == 1 ? 64 : p.d[3];
    uint64_t wp = v[1].tensor.extentBytes / n, sp = v[2].tensor.extentBytes / n;
    const uint8_t *w = (const uint8_t *)b, *sc = (const uint8_t *)y;
// Decode one packed block at a time. Reuse it across a small row tile.
// No dense copy of a weight matrix is created.
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < (op ? n : m); r++) {
      auto row = op ? r : ((const int32_t *)a)[r];
      if (row < 0 || row >= n) {
        std::fill(o + r * k, o + (r + 1) * k, 0.f);
        continue;
      }
      const bool three = op == 1 || op == 2 || op == 4;
      for (unsigned t = 0; t < (op ? m : 1); t += 16) {
        unsigned tile = op ? std::min(16u, m - t) : 1u;
        float acc[16] = {};
        for (unsigned start = 0; start < k; start += group) {
          unsigned end = std::min(k, start + group);
          const uint8_t *sx = sc + row * sp;
          float factor;
          if (op == 1 || op == 2) {
            uint16_t h;
            memcpy(&h, sx + 2 * (start / group), 2);
            factor = fp16(h);
          } else if (op == 4 && p.d[4]) {
            uint64_t scale =
                ((row / 8 * (k / 128) + start / 128) * 8 + row % 8) * 4 +
                start % 128 / 32;
            factor = ldexpf(1.f, (int)sc[scale] - 127);
          } else if (group == 16)
            factor = basicx_spx_minifloat(sx[start / group], 3, 7) * p.scale;
          else
            factor = ldexpf(1.f, (int)sx[start / group] - 127);
          for (unsigned j = start; j < end; j += 8) {
            uint64_t lane = (row / 8 * (k / 64) + j / 64) * 8 + row % 8;
            const uint8_t *src =
                op == 4 && p.d[4]
                    ? w + 3 * (lane * 8 + (j % 32 / 8) * 2 + j % 64 / 32)
                    : w + row * wp + j / 8 * (three ? 3 : 4);
            uint32_t bytes = 0;
            memcpy(&bytes, src, three ? 3 : 4);
            float weight[8];
            for (unsigned l = 0; l < 8; l++) {
              unsigned code = bytes & (three ? 7 : 15);
              bytes >>= three ? 3 : 4;
              constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
              constexpr float nf[] = {.117f, .351f, .625f, 1},
                              w3[] = {0, 1, 2, 4};
              float x = three ? (op == 1 ? float(int(code ^ 4) - 4)
                                         : ((code & 4) ? -1.f : 1.f) *
                                               (op == 4 ? w3 : nf)[code & 3])
                              : ((code & 8) ? -1.f : 1.f) * levels[code & 7];
              weight[l] = x * factor;
            }
            if (!op)
              std::copy(weight, weight + 8, o + r * k + j);
            else
              for (unsigned u = 0; u < tile; u++) {
                auto base = uint64_t(t + u) * k + j;
                for (unsigned l = 0; l < 8; l++) {
                  float x;
                  if (op == 4) {
                    auto q = a + (base / 32) * 9;
                    x = q[0] * ((const int8_t *)(q + 1))[base % 32 + l];
                  } else {
#ifdef __F16C__
                    x = _cvtsh_ss(((const uint16_t *)a)[base + l]);
#else
                    x = fp16(((const uint16_t *)a)[base + l]);
#endif
                  }
                  acc[u] += x * weight[l];
                }
              }
          }
        }
        if (op)
          for (unsigned u = 0; u < tile; u++) {
            if (op == 4 && p.d[5])
              ((uint16_t *)o)[(t + u) * n + r] = bf16(acc[u]);
            else
              o[(t + u) * n + r] = acc[u];
          }
      }
    }
    return 1;
  }
  if (op == 5) {
    for (unsigned i = 0; i < m * n / 32; i++) {
      float peak = 0;
      for (unsigned j = 0; j < 32; j++)
        peak = std::max(peak, std::abs(a[32 * i + j]));
      o[9 * i] = peak / 127;
      for (unsigned j = 0; j < 32; j++)
        ((int8_t *)(o + 9 * i + 1))[j] =
            peak ? int8_t(nearbyintf(a[32 * i + j] / o[9 * i])) : 0;
    }
    return 1;
  }
  if (op == 6) {
    const unsigned heads = p.d[3], key = p.d[4], val = p.d[5];
    const size_t state_size = size_t(heads) * key * val;
    float *next = o + m * n * heads * val;
    memcpy(next, z, state_size * n * sizeof(float));
#pragma omp parallel for
    for (int h = 0; h < int(n * heads); h++) {
      float *state = next + size_t(h) * key * val;
      std::vector<float> tmp(val);
      for (unsigned t = 0; t < m; t++) {
        size_t r = ((h / heads) * m + t) * heads + h % heads;
        size_t u = ((h / heads) * m + t) * k + (h % heads) / (heads / k);
        const float *value = y + r * (val + 2), *q = a + u * key,
                    *kk = b + u * key;
        float decay = expf(value[val + 1]), beta = value[val];
        std::fill(tmp.begin(), tmp.end(), 0.f);
        for (unsigned i = 0; i < key; i++)
          for (unsigned j = 0; j < val; j++) {
            state[i * val + j] *= decay;
            tmp[j] += kk[i] * state[i * val + j];
          }
        for (unsigned j = 0; j < val; j++)
          tmp[j] = beta * (value[j] - tmp[j]);
        auto out = o + r * val;
        std::fill(out, out + val, 0.f);
        for (unsigned i = 0; i < key; i++)
          for (unsigned j = 0; j < val; j++) {
            state[i * val + j] += kk[i] * tmp[j];
            out[j] += q[i] * state[i * val + j] * p.scale;
          }
      }
    }
    return 1;
  }
  unsigned kv = p.d[3], cap = p.d[4], page = p.d[6], parts = (cap + 255) / 256;
  auto table = (const uint32_t *)(op == 7 ? b : z);
  auto physical = [&](unsigned t) {
    return uint64_t(table[m + t / page]) * page + t % page;
  };
  if (op == 7) {
    for (unsigned t = 0; t < m; t++) {
      if (table[t] >= cap || physical(table[t]) >= cap)
        return 0;
      auto out = (uint16_t *)o + physical(table[t]) * n * k;
      for (unsigned j = 0; j < n * k; j++)
        out[j] = bf16(a[t * n * k + j]);
    }
    return 1;
  }
  if (op < 8 || op > 11)
    return 0;
  if (op != 10) {
    for (unsigned t = 0; t < m; t++)
      if (table[t] >= cap)
        return 0;
    for (unsigned t = 0; t < cap; t += page)
      if (table[m + t / page] >= cap / page)
        return 0;
  }
#pragma omp parallel for
  for (int row = 0; row < int(m * n); row++) {
    unsigned h = row % n, t = row / n;
    float peak = -INFINITY, sum = 0;
    std::vector<float> acc(k);
    if (op == 10) {
      for (unsigned segment = 0; segment < parts; segment++) {
        auto src = a + (row * parts + segment) * (k + 2);
        if (src[1] == 0)
          continue;
        float top = std::max(peak, src[0]), l = expf(peak - top),
              r = expf(src[0] - top);
        for (unsigned j = 0; j < k; j++)
          acc[j] = acc[j] * l + r * src[2 + j];
        sum = sum * l + r * src[1];
        peak = top;
      }
    } else
      for (unsigned segment = 0; segment < parts; segment++) {
        for (unsigned pos = segment * 256;
             pos < std::min(table[t] + 1, segment * 256 + 256); pos++) {
          auto base = (physical(pos) * kv + h / (n / kv)) * k;
          float dot = 0;
          for (unsigned j = 0; j < k; j++)
            dot += a[row * k + j] * unpack(((const uint16_t *)b)[base + j]);
          dot *= p.scale;
          float top = std::max(peak, dot), l = expf(peak - top),
                r = expf(dot - top);
          for (unsigned j = 0; j < k; j++)
            acc[j] = acc[j] * l + r * unpack(((const uint16_t *)y)[base + j]);
          sum = sum * l + r;
          peak = top;
        }
        if (op != 9) {
          auto out = o + (row * parts + segment) * (k + 2);
          out[0] = peak;
          out[1] = sum;
          std::copy(acc.begin(), acc.end(), out + 2);
          std::fill(acc.begin(), acc.end(), 0.f);
          peak = -INFINITY;
          sum = 0;
        }
      }
    if (op == 9 || op == 10)
      for (unsigned j = 0; j < k; j++)
        o[row * k + j] = acc[j] / sum;
  }
  return 1;
}
