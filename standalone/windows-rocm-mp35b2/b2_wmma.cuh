#pragma once
// Included inside namespace spxb2. RDNA 3 wave32, W[N,K], X[M,K], Y[M,ld] = X W^T.
// Each thread prefetches four W and two X vectors while computing the preceding tile.
namespace rdna3 {
using Eight = short __attribute__((ext_vector_type(8)));
using Frag = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Frag fragment(const Eight *p) {
    return __builtin_shufflevector(p[0], p[1], 0, 1, 2, 3, 4, 5, 6, 7,
                                  8, 9, 10, 11, 12, 13, 14, 15);
}

// Host dispatch requires complete 128-column W tiles and pads X to 64 rows.
// Four adjacent lanes transfer one aligned, contiguous 64-byte row segment.
__device__ __forceinline__ void fetch(Eight (&next)[6], const Eight *w, const Eight *x,
                                      unsigned wi, unsigned xi, unsigned step) {
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) next[r] = w[wi + r * step];
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) next[4+r] = x[xi + r * step];
}

static __global__ void __launch_bounds__(128) gemm(
        const Eight *__restrict__ w, const Eight *__restrict__ x, float *__restrict__ out,
        unsigned m, unsigned k, unsigned ld) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Each LDS row has four data vectors and one padding vector for bank rotation.
    __shared__ Eight tile[128 + 64][5];
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wx = (wave % 2) * 64;
    const int wy = (wave / 2) * 32;
    const int frag_lane = lane % 16;
    const unsigned stride = k / 8, step = 32 * stride;
    const unsigned offs = threadIdx.x / 4 * stride + threadIdx.x % 4;
    const unsigned wi = blockIdx.x * 128 * stride + offs;
    const unsigned xi = blockIdx.y * 64 * stride + offs;
    Acc acc[2][4]{};
    Eight next[6];
    fetch(next, w, x, wi, xi, step);
    #pragma unroll 1
    for (unsigned j = 0; j < stride; j += 4) {
        // All four waves must finish reading the old tile before its reuse.
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 6; ++r)
            tile[r * 32 + threadIdx.x / 4][threadIdx.x % 4] = next[r];
        __syncthreads();
        if (j + 4 < stride) fetch(next, w, x, wi + j + 4, xi + j + 4, step);

        // Wave tile = 32 rows by 64 columns. RDNA 3 repeats both input fragments
        // in the upper 16 lanes; even and odd result rows go to separate halves.
        #pragma unroll
        for (int h = 0; h < 4; h += 2) {
            Frag a0 = fragment(tile[128 + wy + frag_lane] + h);
            Frag a1 = fragment(tile[144 + wy + frag_lane] + h);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                Frag b = fragment(tile[wx + c * 16 + frag_lane] + h);
                acc[0][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, acc[0][c]);
                acc[1][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, acc[1][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned row = blockIdx.y * 64 + wy + r * 16 + 2 * i + lane / 16;
            if (row >= m) continue;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                unsigned col = blockIdx.x * 128 + wx + c * 16 + frag_lane;
                out[row * ld + col] = acc[r][c][i];
            }
        }
    }
#endif
}
} // namespace rdna3

static void wmma_project(const nv_bfloat16 *w, const nv_bfloat16 *x, float *out,
                         int n, int m, int k, int ld, cudaStream_t stream) {
    static_assert(sizeof(nv_bfloat16) == 2 && sizeof(rdna3::Eight) == 16);
    GGML_ASSERT(n > 0 && n % 128 == 0 && m >= 16 && m <= 65472 && k > 0 && k % 32 == 0 && ld >= n);
    GGML_ASSERT(size_t(m)*ld <= UINT32_MAX && size_t(n)*(k/8) <= UINT32_MAX);
    GGML_ASSERT(size_t((m+63)/64)*64*(k/8) <= UINT32_MAX);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16 == 0);
    dim3 grid(n / 128, (m + 63) / 64);
    rdna3::gemm<<<grid, 128, 0, stream>>>(reinterpret_cast<const rdna3::Eight *>(w),
                                         reinterpret_cast<const rdna3::Eight *>(x),
                                         out, m, k, ld);
    CUDA_CHECK(cudaGetLastError());
}
