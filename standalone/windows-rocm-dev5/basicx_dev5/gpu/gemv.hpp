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
