// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>
#include <stdint.h>

// One CTA owns a 128x32 slice of a recurrent head. Four warps split
// the reduction across the key axis while adjacent lanes own adjacent values.
extern "C" __global__ void spx_gated_delta_short(
    const float* __restrict__ q, const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const float* __restrict__ decay,
    const __nv_bfloat16* __restrict__ beta, const float* __restrict__ previous,
    __nv_bfloat16* __restrict__ out, float* __restrict__ next,
    int heads, int steps)
{
    if (blockDim.x != 128 || steps < 1 || steps > 4 || blockIdx.x >= 4 || blockIdx.y >= heads) return;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int head = blockIdx.y, col = 32 * blockIdx.x + lane;
    const int offset = head * 128 * 128 + warp * 32 * 128 + col;
    __shared__ float partial[4][32];
    __shared__ float query[128], key[128], correction[32];
    float memory[32];
    #pragma unroll
    for (int i=0; i<32; ++i) memory[i] = previous[offset+i*128];

    for (int t=0; t<steps; ++t) {
        int input = (t * heads + head) * 128;
        float d = decay[t * heads + head];
        query[threadIdx.x] = q[input + threadIdx.x];
        key[threadIdx.x] = k[input + threadIdx.x];
        __syncthreads();
        float prediction=0;
        #pragma unroll
        for (int i=0; i<32; ++i) {
            memory[i] *= d;
            prediction += memory[i] * key[warp*32+i];
        }
        partial[warp][lane] = prediction;
        __syncthreads();
        if (warp==0) {
            const float p = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
            correction[lane] = (__bfloat162float(v[input+col]) - p) * __bfloat162float(beta[t*heads+head]);
        }
        __syncthreads();
        const float update = correction[lane];
        float value=0;
        #pragma unroll
        for (int i=0; i<32; ++i) {
            memory[i] += key[warp*32+i] * update;
            value += memory[i] * query[warp*32+i];
        }
        partial[warp][lane] = value;
        __syncthreads();
        if (warp==0) {
            value = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
            out[input+col] = __float2bfloat16_rn(value);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<32; ++i) next[offset+i*128] = memory[i];
}
