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
