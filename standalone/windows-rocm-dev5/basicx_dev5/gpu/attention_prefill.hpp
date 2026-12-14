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
