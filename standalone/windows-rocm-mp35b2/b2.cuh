// Included only in the private b13056 HIP backend. Q3_K, Q4_0 and Q5_0
// describe allocation sizes, never the encoding of a matrix in this model.
#include <unordered_map>
#include <cstdio>
#include <cmath>
namespace spxb2 {
enum Codec : unsigned { W3, INT3, NF32, NF64, MX4, NV4 };
struct Header {
    unsigned magic, codec, rows, width, group, words, scales;
    float tensor_scale;
};
static_assert(sizeof(Header) == 32);
struct Matrix {
    Header h;
    const uint32_t *w;
    const uint8_t *s;
};

// Eight adjacent weights share a scale. For 3-bit codes read a 24-bit window
// with aligned word loads. A final window ends at bit 31 and never overreads.
__device__ __forceinline__ unsigned read24(const unsigned *p, unsigned group8) {
    unsigned byte = group8*3u, shift = (byte & 3u)*8u;
    unsigned first = byte / 4, last = (byte+2) / 4;
    return unsigned((uint64_t(p[first]) | (uint64_t(p[last]) << 32)) >> shift);
}

struct alignas(16) Pack8 { nv_bfloat16 v[8]; };
template<unsigned C>
__device__ __forceinline__ Pack8 unpack8(Matrix a, unsigned i) {
    unsigned bits;
    float scale;
    if constexpr (C == W3) {
        unsigned row = i / (a.h.width / 8), col = i % (a.h.width / 8);
        unsigned w = ((row/8 * (a.h.width/64) + col/8)*8 + row%8)*6 + (col/2 % 2)*3;
        unsigned s = ((row/8 * (a.h.width/128) + col/16)*8 + row%8)*4 + (col/4 % 4);
        bits = read24(a.w+w, 2*(col%2) + (col/4%2));
        scale = __uint_as_float(unsigned(a.s[s]) << 23);
    } else if constexpr (C <= NF64) {
        bits = read24(a.w, i);
        scale = __half2float(reinterpret_cast<const half *>(a.s)[i / (C == NF32 ? 4 : 8)]);
    } else {
        bits = a.w[i];
        if constexpr (C == MX4) {
            scale = __uint_as_float(unsigned(a.s[i/4]) << 23);
        } else {
            unsigned b = a.s[i/2], e = (b >> 3) & 15, m = b & 7;
            float f = e ? __uint_as_float(((e+120)<<23) | (m<<20)) : float(m)*0x1p-9f;
            scale = b & 128 ? -f : f;
        }
    }
    Pack8 result;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        float v;
        if constexpr (C <= NF64) {
            unsigned q = (bits >> (j*3)) & 7;
            if constexpr (C == INT3) {
                v = float(int(q ^ 4)-4) * scale;
            } else if constexpr (C == W3) {
                int level = (0x4210u >> (4 * (q & 3))) & 15;
                v = float(q & 4 ? -level : level) * scale;
            } else {
                constexpr float levels[] = {.117f, .351f, .625f, 1.f};
                v = (q & 4 ? -levels[q&3] : levels[q&3]) * scale;
            }
        } else {
            unsigned q = (bits >> (j*4)) & 15;
            constexpr float levels[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
            v = (q & 8 ? -levels[q&7] : levels[q&7]) * scale;
            if constexpr (C == NV4) v *= a.h.tensor_scale;
        }
        result.v[j] = nv_bfloat16(v);
    }
    return result;
}

template<unsigned C>
__global__ void gemv(Matrix a, const float *x, float *y) {
    unsigned row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned stride = a.h.width / 8;
    float sum = 0;
    for (unsigned c = lane; c < stride; c += 32) {
        Pack8 w = unpack8<C>(a, row*stride+c);
        #pragma unroll
        for (int j=0; j<8; ++j)
            sum = fmaf(float(w.v[j]), float(nv_bfloat16(x[c*8+j])), sum);
    }
    for (int d=16; d; d/=2) sum += __shfl_down(sum, d, 32);
    if (!lane) y[row] = sum;
}

template<unsigned C>
__global__ void unpack(Matrix a, unsigned start8, nv_bfloat16 *out) {
    unsigned i = blockIdx.x*256 + threadIdx.x;
    reinterpret_cast<Pack8 *>(out)[i] = unpack8<C>(a,start8+i);
}

// Pad only the WMMA input to full 64-row tiles. All lanes take the same
// path, and no global input load is issued past the last real row.
static __global__ void activation(const float *x, size_t stride, unsigned k, unsigned m, nv_bfloat16 *out) {
    const unsigned row = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
    out[size_t(row)*k + col] = nv_bfloat16(row < m ? x[row*stride + col] : 0.f);
}

#include "b2_wmma.cuh"

template<unsigned C>
static void project(ggml_backend_cuda_context &ctx, Matrix a, const ggml_tensor *x, ggml_tensor *y) {
    GGML_ASSERT(ggml_nrows(x) > 0 && ggml_nrows(x) <= 65535 && x->nb[1] % sizeof(float) == 0);
    int n = a.h.rows, k = a.h.width, m = ggml_nrows(x);
    GGML_ASSERT(n > 0 && k > 0 && k % 256 == 0);
    auto stream = ctx.stream();
    auto src = static_cast<const float *>(x->data);
    auto dst = static_cast<float *>(y->data);
    if (m == 1) {
        gemv<C><<<n/8, 256, 0, stream>>>(a, src, dst);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // Bound the live expanded weights even when multiple logits are requested.
    int tile = std::min(n, (50331648/k)/8*8);
    GGML_ASSERT(tile > 0);
    // Other shapes still use the existing strided BF16 GEMM path.
    const bool use_wmma = m >= 16 && m <= 65472 && n % 128 == 0 && tile % 128 == 0
                       && size_t(m)*n <= UINT32_MAX;
    const int rows = use_wmma ? (m + 63) / 64 * 64 : m;
    ggml_cuda_pool_alloc<nv_bfloat16> act(ctx.pool(), size_t(rows)*k);
    ggml_cuda_pool_alloc<nv_bfloat16> w(ctx.pool(), size_t(tile)*k);
    activation<<<dim3(k/256, rows), 256, 0, stream>>>(src, x->nb[1]/sizeof(float), k, m, act.get());
    CUDA_CHECK(cudaGetLastError());
    float alpha = 1.f, beta = 0.f;
    for (int row = 0; row < n; row += tile) {
        int nr = std::min(tile,n-row);
        unpack<C><<<nr*k/2048, 256, 0, stream>>>(a,row*(k/8),w.get());
        CUDA_CHECK(cudaGetLastError());
        if (use_wmma) {
            wmma_project(w.get(),act.get(),dst+row,nr,m,k,n,stream);
            continue;
        }
        CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, nr,m,k,
            &alpha, w.get(), CUDA_R_16BF, k, act.get(), CUDA_R_16BF, k,
            &beta, dst+row, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
}

struct Cached { Header h; bool seen[3]{}; };
static Header describe(const ggml_tensor *w, cudaStream_t stream) {
    Header h{};
    CUDA_CHECK(cudaMemcpyAsync(&h, w->data, sizeof(h), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Ordinary ggml matrices of the same storage type stay with ggml.
    if (h.magic != 0x32425853) return {};
    GGML_ASSERT(h.width && h.rows && h.width == w->ne[0] && h.rows == w->ne[1]);
    GGML_ASSERT(h.width % 256 == 0 && h.rows % 8 == 0 && h.codec <= NV4);
    constexpr ggml_type compact[] = {GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0,
                                    GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0};
    // Legacy b2pack stores every codec in Q5_0 space.
    GGML_ASSERT(w->type == GGML_TYPE_Q5_0 || w->type == compact[h.codec]);
    GGML_ASSERT(h.tensor_scale > 0.f && std::isfinite(h.tensor_scale));
    constexpr unsigned groups[] = {32,64,32,64,32,16};
    GGML_ASSERT(h.group == groups[h.codec]);
    size_t count = size_t(h.rows)*h.width;
    GGML_ASSERT(count <= 1017118720 && count*(h.codec >= MX4 ? 4 : 3)/8 == h.words);
    GGML_ASSERT(h.scales == count/h.group*(h.codec >= INT3 && h.codec <= NF64 ? 2 : 1));
    GGML_ASSERT(64ull + h.words + h.scales <= ggml_nbytes(w));
    return h;
}

// Save selected real activations and results per matrix and mode for CPU checks.
// The optional audit copies always complete on the owning stream.
static void sample(const char *dir, const char *name, const char *suffix, int index,
                   const ggml_tensor *x,
                   const ggml_tensor *y, cudaStream_t stream) {
    std::string path = std::string(dir)+"/"+name+suffix;
    std::vector<float> data(x->ne[0]+y->ne[0]);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), static_cast<const char *>(x->data) + index*x->nb[1], x->ne[0]*4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(data.data()+x->ne[0], static_cast<const char *>(y->data) + index*y->nb[1], y->ne[0]*4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    FILE *f = fopen(path.c_str(),"wb");
    GGML_ASSERT(f && fwrite(data.data(),sizeof(float),data.size(),f) == data.size());
    GGML_ASSERT(fclose(f)==0);
}
} // namespace spxb2

static bool ggml_cuda_b2(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    using namespace spxb2;
    const ggml_tensor *w = dst->src[0], *x = dst->src[1];
    if (!w || dst->op != GGML_OP_MUL_MAT ||
        (w->type != GGML_TYPE_Q5_0 && w->type != GGML_TYPE_Q3_K && w->type != GGML_TYPE_Q4_0) ||
        !ggml_is_matrix(w) || ggml_nbytes(w) < 64) return false;
    // One immutable model per process. Cache only validated B2 weights.
    static thread_local std::unordered_map<const void *, Cached> cache;
    auto it = cache.find(w->data);
    if (it == cache.end()) {
        Header header = describe(w, ctx.stream());
        if (!header.magic) return false;
        it = cache.emplace(w->data, Cached{header}).first;
    }
    auto &entry = it->second;
    GGML_ASSERT(std::getenv("SPX_B2") && ctx.device == 0);
    GGML_ASSERT(x && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(dst));
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(dst) && x->nb[0] == 4);
    GGML_ASSERT(x->ne[0] == w->ne[0] && dst->ne[0] == w->ne[1] && dst->ne[1] == x->ne[1]);
    auto h = entry.h;
    auto data = static_cast<const uint8_t *>(w->data) + 64;
    Matrix a{h, reinterpret_cast<const uint32_t *>(data), data+h.words};
    switch (h.codec) {
        case W3:   project<W3>(ctx,a,x,dst); break;
        case INT3: project<INT3>(ctx,a,x,dst); break;
        case NF32: project<NF32>(ctx,a,x,dst); break;
        case NF64: project<NF64>(ctx,a,x,dst); break;
        case MX4:  project<MX4>(ctx,a,x,dst); break;
        case NV4:  project<NV4>(ctx,a,x,dst); break;
        default: GGML_ABORT("unknown b2 codec");
    }
    // The server issues a two-token probe during setup. Only arm sample
    // collection on the configured image batch of the real request.
    static thread_local bool armed = false;
    static const int capture_rows = std::getenv("SPX_B2_CAPTURE_ROWS")
        ? std::atoi(std::getenv("SPX_B2_CAPTURE_ROWS")) : 0;
    if (!armed && x->ne[1] == capture_rows) armed = true;
    if (!armed) return true;
    int mode = x->ne[1] == 1 ? 1 : x->ne[1] == 7 ? 2 : 0;
    if (!entry.seen[mode]) {
        entry.seen[mode] = true;
        const char *label[] = {"gemm", "gemv", "tail"};
        fprintf(stderr,"B2_MAT %s %u %s %lld\n",w->name,h.codec,label[mode],(long long)x->ne[1]);
        if (auto dir = std::getenv("SPX_B2_AUDIT")) {
            if (mode != 2) sample(dir,w->name,mode ? ".gemv.bin" : ".gemm.bin",0,x,dst,ctx.stream());
            if (mode != 1 && std::getenv("SPX_B2_AUDIT_EXTENDED")) {
                // In the joint batch, the seven text rows follow the image.
                if (x->ne[1] == 887) sample(dir,w->name,".image_end.bin",879,x,dst,ctx.stream());
                sample(dir,w->name,mode ? ".tail.bin" : ".end.bin",int(x->ne[1])-1,x,dst,ctx.stream());
            }
        }
    }
    return true;
}
