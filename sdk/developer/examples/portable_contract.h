// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <BasicX/BasicXBackendCall.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    // Bias and FP32 consumers use the same contraction with a float destination.
    {"matrix.mxfp4_w3_linear_mmq_i8_tile16", 7, 0},
};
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
  strcpy(r->deviceKey, sampleDevice);
  if (sampleDomain) {
    r->threadgroup[0] = 128;
    r->threadgroup[1] = r->threadgroup[2] = 1;
    r->sharedBytesPerGroup = 128 * sizeof(float);
  }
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
    if (t.domain != sampleDomain || t.rank != 1 || t.byteStrides[0] != 4 ||
        t.shape[0] <= 0 || uint64_t(t.shape[0]) * 4 != t.extentBytes ||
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
  q->sharedBytesPerGroup = sampleDomain ? 128 * sizeof(float) : 0;
  return 1;
}
