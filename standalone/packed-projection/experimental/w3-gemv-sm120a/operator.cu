/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void spx_w3_gemv_bf16(
    const uint32_t* __restrict__ words, const uint32_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ activation, __nv_bfloat16* __restrict__ out,
    int rows, int cols)
{
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int group = 0; group < cols / 64; ++group) {
        const uint32_t* const tile = words + (size_t(row / 8) * (cols / 64) + group) * 48;
        const int pair_lane = (row % 8) * 4 + ((lane >> 3) & 3);
        const uint32_t* const triplet = tile + (pair_lane / 2) * 3;
        // A lane owns two coefficients 32 columns apart. The two groups share a 48-bit lane.
        const uint64_t pair = (pair_lane & 1)
            ? (uint64_t(triplet[1] >> 16) | (uint64_t(triplet[2]) << 16))
            : (uint64_t(triplet[0]) | (uint64_t(triplet[1]) << 32));
        const uint32_t packed = scales[(size_t(row / 8) * (cols / 128) + group / 2) * 8 + row % 8];
        const int shift = (group & 1) * 16;
        const float s0 = __uint_as_float(((packed >> shift) & 255u) << 23);
        const float s1 = __uint_as_float(((packed >> (shift + 8)) & 255u) << 23);
        const int c0 = int((pair >> (3 * (lane & 7))) & 7u);
        const int c1 = int((pair >> (3 * (lane & 7) + 24)) & 7u);
        const float v0 = (c0 & 3) ? float(1u << ((c0 & 3)-1)) : 0.f;
        const float v1 = (c1 & 3) ? float(1u << ((c1 & 3)-1)) : 0.f;
        const float x0 = __bfloat162float(activation[group * 64 + lane]);
        const float x1 = __bfloat162float(activation[group * 64 + 32 + lane]);
        sum = fmaf((c0 & 4 ? -v0 : v0) * s0, x0, sum);
        sum = fmaf((c1 & 4 ? -v1 : v1) * s1, x1, sum);
    }
    for (int delta = 16; delta != 0; delta >>= 1) sum += __shfl_down_sync(mask, sum, delta);
    if (lane == 0) out[row] = __float2bfloat16_rn(sum);
}
