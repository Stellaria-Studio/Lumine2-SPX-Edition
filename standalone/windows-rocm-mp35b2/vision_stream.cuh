// Included only in the isolated MP3.5b2 HIP plugin, after the CUDA buffer type.
// The allocator sees each ggml tensor rounded up to 128 bytes, unlike B2_PLAN.
#pragma once
#include <cstdio>
#include <chrono>
#include <thread>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <unordered_map>

namespace b2stream {
constexpr size_t payload = 921684928;
constexpr size_t allocation = 921686656;
constexpr size_t capacity = 9916416;
constexpr size_t resident = 190894720;
static_assert(allocation - capacity - resident >= 680ull * 1024 * 1024);
static bool keep(const ggml_tensor *t) {
    // Keep frequent norm/bias vectors and the projection head local, and the
    // first three blocks so startup can make progress before streaming.
    return ggml_nbytes(t)<(1u<<20) || std::strncmp(t->name,"v.blk.",6) ||
        !std::strncmp(t->name,"v.blk.0.",8) || !std::strncmp(t->name,"v.blk.1.",8) ||
        !std::strncmp(t->name,"v.blk.2.",8);
}

static bool enabled() {
    static const bool on = ggml_cuda_env_flag("SPX_B2_STREAM_VISION");
    return on;
}

// Bound the queued work at matrix boundaries. Keep the wait below a
// Windows scheduler tick, and yield our CPU time while the graphics queue runs.
static void pace(ggml_backend_cuda_context &ctx, int rows) {
    if (rows < 128) return;
    using clock = std::chrono::steady_clock;
    static const int us = []() {
        const char *s = std::getenv("SPX_B2_PAUSE_US");
        int n = s ? std::atoi(s) : 0;
        GGML_ASSERT(n >= 0 && n <= 5000);
        std::fprintf(stderr,"B2_PACE us=%d\n",n);
        return n;
    }();
    if (!us) return;
    static thread_local auto last = clock::now();
    CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
    const auto done = clock::now();
    if (done-last < std::chrono::microseconds(4200)) return;
    const auto until = done + std::chrono::microseconds(us);
    while (clock::now() < until) std::this_thread::yield();
    last = clock::now();
}

struct Storage {
    void *host = nullptr, *mapped = nullptr, *stage = nullptr;
    size_t tensors = 0, bytes = 0, loaded = 0;
    size_t copies = 0, copied = 0;
    hipStream_t owner = nullptr;
    std::mutex lock;
    std::unordered_set<const void *> seen;
    std::unordered_map<const void *, size_t> offsets;
    size_t cached = 0;

    ~Storage() {
        if (stage) CUDA_CHECK(hipFree(stage));
        if (host) CUDA_CHECK(hipHostFree(host));
    }

    // Tensor addresses always refer to the device mapping. HIP need not use the
    // same virtual address on the CPU. Check strided views against their base.
    char *address(const ggml_tensor *t, size_t offset, size_t count) const {
        const size_t span = ggml_nbytes(t);
        const uintptr_t p = uintptr_t(t->data), base = uintptr_t(mapped);
        GGML_ASSERT(p >= base && p-base <= allocation && span <= allocation-(p-base));
        GGML_ASSERT(offset <= span && count <= span-offset);
        if (const ggml_tensor *v = t->view_src) {
            const size_t max = ggml_nbytes(v);
            GGML_ASSERT(t->view_offs <= max && span <= max-t->view_offs);
            GGML_ASSERT(p == uintptr_t(v->data) + t->view_offs);
        }
        return static_cast<char *>(host) + (p-base) + offset;
    }
};

static Storage *storage(ggml_backend_buffer_t b) {
    return static_cast<Storage *>(b->context);
}

static void release(ggml_backend_buffer_t b) {
    auto *s = storage(b);
    ggml_cuda_set_device(0);
    // Also retire kernels that consumed directly mapped vectors. The vision
    // backend stream can have been destroyed already by the owning context.
    if (s->loaded) CUDA_CHECK(hipDeviceSynchronize());
    std::fprintf(stderr, "B2_STREAM free bytes=%zu copies=%zu copied_bytes=%zu loaded_bytes=%zu unique=%zu\n",
                 payload, s->copies, s->copied, s->loaded, s->seen.size());
    delete s;
}

// Keep the ROCm buft so all nodes stay on the same backend. A distinct free
// callback keeps this buffer out of ggml's raw device-to-device copy fast paths.
static bool is_mapped(ggml_backend_buffer_t b) {
    return b && b->iface.free_buffer == release;
}

static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t buft) {
    auto s = std::make_unique<Storage>();
    hipError_t err = hipHostMalloc(&s->host, allocation, hipHostMallocMapped);
    if (err == hipSuccess) err = hipHostGetDevicePointer(&s->mapped, s->host, 0);
    if (err == hipSuccess) err = hipMalloc(&s->stage, capacity + resident);
    if (err != hipSuccess) {
        std::fprintf(stderr, "B2_STREAM allocation failed: %s\n", hipGetErrorString(err));
        (void) hipGetLastError();
        return nullptr;
    }
    GGML_ASSERT(s->mapped && uintptr_t(s->mapped) % 128 == 0);
    ggml_backend_buffer_i api{};
    api.free_buffer = release;
    api.get_base = [](ggml_backend_buffer_t b) { return storage(b)->mapped; };
    api.init_tensor = [](ggml_backend_buffer_t b, ggml_tensor *t) {
        auto *s = storage(b);
        const size_t n = ggml_nbytes(t);
        s->address(t, 0, n);
        if (!t->view_src) {
            GGML_ASSERT(t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F32);
            GGML_ASSERT(!std::strncmp(t->name,"v.",2) || !std::strncmp(t->name,"mm.",3));
            GGML_ASSERT(ggml_is_contiguous(t));
            if (keep(t)) {
                s->offsets.emplace(t->data,capacity+s->cached);
                s->cached += (n+127)&~size_t(127);
                GGML_ASSERT(s->cached<=resident);
            } else {
                GGML_ASSERT(n<=capacity);
            }
            s->bytes += n;
            ++s->tensors;
        }
        return GGML_STATUS_SUCCESS;
    };
    api.set_tensor = [](ggml_backend_buffer_t b, ggml_tensor *t, const void *src, size_t off, size_t n) {
        auto *s = storage(b);
        GGML_ASSERT(!s->copies);
        std::memcpy(s->address(t,off,n), src, n);
        s->loaded += n;
        auto loc = s->offsets.find(t->data);
        if (loc!=s->offsets.end()) {
            GGML_ASSERT(loc->second+off+n <= capacity+resident);
            CUDA_CHECK(hipMemcpy(static_cast<char *>(s->stage)+loc->second+off,
                                 src,n,hipMemcpyHostToDevice));
        }
        if (s->loaded == payload) {
            GGML_ASSERT(s->cached==resident && s->offsets.size()==238);
            std::fprintf(stderr,"B2_STREAM loaded tensors=%zu bytes=%zu resident=%zu count=%zu\n",
                         s->tensors,s->loaded,s->cached,s->offsets.size());
        }
    };
    api.get_tensor = [](ggml_backend_buffer_t b, const ggml_tensor *t, void *dst, size_t off, size_t n) {
        std::memcpy(dst, storage(b)->address(t,off,n), n);
    };
    api.memset_tensor = [](ggml_backend_buffer_t b, ggml_tensor *t, uint8_t val, size_t off, size_t n) {
        GGML_ASSERT(!storage(b)->copies);
        std::memset(storage(b)->address(t,off,n), val, n);
    };
    api.clear = [](ggml_backend_buffer_t b, uint8_t val) {
        GGML_ASSERT(!storage(b)->copies);
        std::memset(storage(b)->host, val, allocation);
    };
    // The optional batch and 2-D interfaces fall back to set/get_tensor.
    auto *b = ggml_backend_buffer_init(buft, api, s.get(), allocation);
    if (b) {
        std::fprintf(stderr, "B2_STREAM alloc bytes=%zu stage_bytes=%zu device=0 allocated_bytes=%zu\n",
                     payload, capacity, allocation);
        s.release();
    }
    return b;
}

// Per-call descriptors outlive the entire dispatch. Never rebind graph tensors
// or cache an alias to the single scratch allocation in a view.
struct Staged {
    ggml_tensor inputs[GGML_MAX_SRC], op;
    std::unique_lock<std::mutex> guard;

    ggml_tensor *prepare(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
        GGML_ASSERT(!is_mapped(dst->buffer));
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor *w = dst->src[i];
            if (!w) continue;
            const auto *root = w->view_src ? w->view_src : w;
            if (!is_mapped(root->buffer)) continue;
            auto *s = storage(root->buffer);
            GGML_ASSERT(ctx.device == 0 && s->tensors == 334 && s->bytes == payload && s->loaded == payload);
            const size_t n = ggml_nbytes(w);
            const void *src = s->address(w, 0, n);
            if (dst != &op) {
                op = *dst;
                dst = &op;
            }
            auto &weight = inputs[i];
            weight = *w;
            weight.view_src = nullptr;
            weight.view_offs = 0;
            op.src[i] = &weight;
            auto cached = s->offsets.find(root->data);
            if (cached!=s->offsets.end()) {
                weight.data = static_cast<char *>(s->stage)+cached->second+w->view_offs;
                continue;
            }
            GGML_ASSERT(!guard.owns_lock() && n <= capacity);
            guard = std::unique_lock<std::mutex>(s->lock);
            hipStream_t stream = ctx.stream();
            // All weight launches in this worker share a single vision stream.
            // Reusing the slot on any other stream would race an earlier GEMM.
            if (!s->copies) s->owner = stream;
            GGML_ASSERT(s->owner == stream);
            pace(ctx, 880);
            constexpr size_t chunk = 1u << 20;
            for (size_t off=0;off<n;off+=chunk) {
                CUDA_CHECK(hipMemcpyAsync(static_cast<char *>(s->stage)+off,
                           static_cast<const char *>(src)+off,std::min(n-off,chunk),hipMemcpyHostToDevice,stream));
            }
            ++s->copies;
            s->copied += n;
            if (s->seen.insert(root->data).second)
                std::fprintf(stderr,"B2_STREAM stage name=%s bytes=%zu\n",root->name,n);
            weight.data = s->stage;
        }
        return dst;
    }
};
} // namespace b2stream
