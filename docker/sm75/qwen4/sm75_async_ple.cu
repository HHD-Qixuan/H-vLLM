// SPDX-License-Identifier: Apache-2.0
// Zero-CPU-sync GPU-triggered persistent C++ worker for Qwen4 PLE disk-offload gather.
// Eliminates cudaStreamSynchronize() in stage_checkpoint_rows by overlapping host PLE
// hot-cache/mmap gather with Layer 0 execution on GPU, then synchronizing via a tiny
// CUDA-Graph-captured wait+copy kernel at the start of Layer 1 (ple_layer_ids=[2]).

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kCacheSlots = 262144;  // 262144 * 136B ~= 35.6 MB per worker
constexpr size_t kCacheMask = kCacheSlots - 1;
constexpr int64_t kFastRowBytes = 128;

struct alignas(64) CacheSlot {
    uint64_t tag;  // id + 1 (0 means empty)
    uint8_t data[kFastRowBytes];
};

struct alignas(64) AsyncPleCtrl {
    uint32_t req_seq;
    uint32_t pad0[15];
    uint32_t ack_seq;
    uint32_t pad1[15];
    int32_t num_ids;
    int32_t err_code;
};

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

inline int64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

struct AsyncPleState {
    bool initialized = false;
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    // Shard mmap metadata
    std::vector<uint64_t> shard_addrs;
    int64_t shard_size = 0;
    int64_t org_vocab_size = 0;
    int64_t row_bytes = 0;
    int64_t max_ids = 0;

    // Mapped pinned host buffers + matching device pointers
    AsyncPleCtrl* h_ctrl = nullptr;
    AsyncPleCtrl* d_ctrl = nullptr;
    int64_t* h_ids = nullptr;
    int64_t* d_ids = nullptr;
    uint8_t* h_out = nullptr;
    uint8_t* d_out = nullptr;

    // Device-only state for CUDA-Graph-safe trigger/wait handshake
    uint32_t* d_seq = nullptr;
    int32_t* d_pending = nullptr;

    // Direct-mapped lock-free hot-row cache (owned solely by worker thread)
    CacheSlot* cache = nullptr;
    int cold_streak = 0;

    int gather_rows(const int64_t* ids, int32_t num_ids, uint8_t* out) {
        if (num_ids <= 0) return 0;
        const int64_t n_shards = static_cast<int64_t>(shard_addrs.size());
        const uint64_t* addrs = shard_addrs.data();

        if (row_bytes == kFastRowBytes && num_ids <= 1024) {
            const uint8_t* miss_src[1024];
            uint8_t* miss_dst[1024];
            int64_t miss_id[1024];
            int num_miss = 0;

            for (int32_t i = 0; i < num_ids; ++i) {
                const int64_t id = ids[i];
                if (__builtin_expect(id < 0 || id >= org_vocab_size, 0)) return -1;
                const uint64_t tag = static_cast<uint64_t>(id) + 1ULL;
                const size_t slot_idx = mix64(static_cast<uint64_t>(id)) & kCacheMask;
                CacheSlot& slot = cache[slot_idx];
                uint8_t* dst = out + static_cast<size_t>(i) * kFastRowBytes;
                if (slot.tag == tag) {
                    std::memcpy(dst, slot.data, kFastRowBytes);
                } else {
                    const int64_t shard = id / shard_size;
                    if (__builtin_expect(shard < 0 || shard >= n_shards, 0)) return -1;
                    const int64_t local = id - shard * shard_size;
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(addrs[shard]) +
                                         static_cast<size_t>(local) * kFastRowBytes;
                    miss_src[num_miss] = src;
                    miss_dst[num_miss] = dst;
                    miss_id[num_miss] = id;
                    ++num_miss;
                }
            }

            if (num_miss > 0) {
                if (num_miss >= 2) {
                    for (int m = 0; m < num_miss; ++m) {
                        uintptr_t page_addr = reinterpret_cast<uintptr_t>(miss_src[m]) & ~4095ULL;
                        madvise(reinterpret_cast<void*>(page_addr), 4096, MADV_WILLNEED);
                    }
                }
                const int64_t t0 = now_ns();
                for (int m = 0; m < num_miss; ++m) {
                    const int64_t id = miss_id[m];
                    const uint64_t tag = static_cast<uint64_t>(id) + 1ULL;
                    const size_t slot_idx = mix64(static_cast<uint64_t>(id)) & kCacheMask;
                    CacheSlot& slot = cache[slot_idx];
                    std::memcpy(slot.data, miss_src[m], kFastRowBytes);
                    slot.tag = tag;
                    std::memcpy(miss_dst[m], slot.data, kFastRowBytes);
                }
                const int64_t dt_ns = now_ns() - t0;
                if (dt_ns > 150000) {
                    if (cold_streak < 8) ++cold_streak;
                } else {
                    cold_streak = 0;
                }
            }
            return 0;
        }

        for (int32_t i = 0; i < num_ids; ++i) {
            const int64_t id = ids[i];
            if (__builtin_expect(id < 0 || id >= org_vocab_size, 0)) return -1;
            const int64_t shard = id / shard_size;
            if (__builtin_expect(shard < 0 || shard >= n_shards, 0)) return -1;
            const int64_t local = id - shard * shard_size;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(addrs[shard]) +
                                 static_cast<size_t>(local) * static_cast<size_t>(row_bytes);
            std::memcpy(out + static_cast<size_t>(i) * static_cast<size_t>(row_bytes),
                        src, static_cast<size_t>(row_bytes));
        }
        return 0;
    }

    void worker_loop() {
        uint32_t last_seq = 0;
        int idle_spins = 0;
        while (!stop_flag.load(std::memory_order_relaxed)) {
            uint32_t cur = __atomic_load_n(&h_ctrl->req_seq, __ATOMIC_ACQUIRE);
            if (cur != last_seq) {
                int32_t n = __atomic_load_n(&h_ctrl->num_ids, __ATOMIC_RELAXED);
                int rc = gather_rows(h_ids, n, h_out);
                __atomic_store_n(&h_ctrl->err_code, rc, __ATOMIC_RELAXED);
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&h_ctrl->ack_seq, cur, __ATOMIC_RELEASE);
                last_seq = cur;
                idle_spins = 0;
            } else {
                // Spin ~25ms across active decode steps for <1us response, then sleep when idle.
                if (++idle_spins < 2500000) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                } else {
                    usleep(100);
                }
            }
        }
    }

    void shutdown() {
        if (!initialized) return;
        stop_flag.store(true, std::memory_order_release);
        if (worker.joinable()) worker.join();
        if (cache) { std::free(cache); cache = nullptr; }
        if (h_ctrl) { cudaFreeHost(h_ctrl); h_ctrl = nullptr; d_ctrl = nullptr; }
        if (h_ids) { cudaFreeHost(h_ids); h_ids = nullptr; d_ids = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; d_out = nullptr; }
        if (d_seq) { cudaFree(d_seq); d_seq = nullptr; }
        if (d_pending) { cudaFree(d_pending); d_pending = nullptr; }
        initialized = false;
    }

    ~AsyncPleState() { shutdown(); }
};

AsyncPleState g_state;

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* ptr) {
    uint4 val;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(ptr)
                 : "memory");
    return val;
}

__global__ void trigger_ple_kernel(
    const int64_t* __restrict__ src_ids,
    int32_t num_ids,
    int64_t* __restrict__ mapped_ids,
    AsyncPleCtrl* __restrict__ mapped_ctrl,
    uint32_t* __restrict__ d_seq,
    int32_t* __restrict__ d_pending
) {
    for (int i = threadIdx.x; i < num_ids; i += blockDim.x) {
        mapped_ids[i] = src_ids[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t next_seq = (*d_seq) + 1U;
        *d_seq = next_seq;
        *d_pending = 1;
        mapped_ctrl->num_ids = num_ids;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&mapped_ctrl->req_seq) = next_seq;
        __threadfence_system();
    }
}

__global__ void wait_and_copy_ple_kernel(
    const AsyncPleCtrl* __restrict__ mapped_ctrl,
    const uint8_t* __restrict__ mapped_out,
    uint8_t* __restrict__ dst_staging,
    int32_t total_bytes,
    const uint32_t* __restrict__ d_seq,
    int32_t* __restrict__ d_pending
) {
    __shared__ int s_active;
    if (threadIdx.x == 0) {
        int pend = *d_pending;
        s_active = pend;
        if (pend != 0) {
            uint32_t target = *d_seq;
            while (ld_cv_u32(&mapped_ctrl->ack_seq) != target) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
            __threadfence_system();
            *d_pending = 0;
        }
    }
    __syncthreads();
    if (s_active == 0) return;

    const int n_vec = total_bytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(mapped_out);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_staging);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst4[i] = ld_cv_u4(src4 + i);
    }
}

void init_async_ple(
    torch::Tensor shard_addrs_cpu,
    int64_t shard_size,
    int64_t org_vocab_size,
    int64_t row_bytes,
    int64_t max_ids
) {
    TORCH_CHECK(shard_addrs_cpu.device().is_cpu() && shard_addrs_cpu.dtype() == torch::kInt64);
    TORCH_CHECK(row_bytes > 0 && (row_bytes % 16) == 0, "row_bytes must be multiple of 16");
    if (g_state.initialized) {
        g_state.shutdown();
    }

    auto acc = shard_addrs_cpu.contiguous();
    int64_t n = acc.numel();
    g_state.shard_addrs.assign(acc.data_ptr<int64_t>(), acc.data_ptr<int64_t>() + n);
    g_state.shard_size = shard_size;
    g_state.org_vocab_size = org_vocab_size;
    g_state.row_bytes = row_bytes;
    g_state.max_ids = max_ids;
    g_state.cold_streak = 0;

    g_state.cache = static_cast<CacheSlot*>(std::calloc(kCacheSlots, sizeof(CacheSlot)));
    TORCH_CHECK(g_state.cache != nullptr, "Failed to allocate PLE hot-row cache");

    const unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
    TORCH_CHECK(cudaHostAlloc(&g_state.h_ctrl, sizeof(AsyncPleCtrl), flags) == cudaSuccess);
    std::memset(g_state.h_ctrl, 0, sizeof(AsyncPleCtrl));
    TORCH_CHECK(cudaHostGetDevicePointer(&g_state.d_ctrl, g_state.h_ctrl, 0) == cudaSuccess);

    TORCH_CHECK(cudaHostAlloc(&g_state.h_ids, static_cast<size_t>(max_ids) * sizeof(int64_t), flags) == cudaSuccess);
    TORCH_CHECK(cudaHostGetDevicePointer(&g_state.d_ids, g_state.h_ids, 0) == cudaSuccess);

    TORCH_CHECK(cudaHostAlloc(&g_state.h_out, static_cast<size_t>(max_ids) * static_cast<size_t>(row_bytes), flags) == cudaSuccess);
    TORCH_CHECK(cudaHostGetDevicePointer(&g_state.d_out, g_state.h_out, 0) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_state.d_seq, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_state.d_seq, 0, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMalloc(&g_state.d_pending, sizeof(int32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_state.d_pending, 0, sizeof(int32_t)) == cudaSuccess);

    g_state.stop_flag.store(false, std::memory_order_relaxed);
    g_state.worker = std::thread(&AsyncPleState::worker_loop, &g_state);
    g_state.initialized = true;
}

void trigger_async_ple(torch::Tensor ids_gpu) {
    TORCH_CHECK(g_state.initialized, "Async PLE not initialized");
    auto ids_c = ids_gpu.contiguous();
    int64_t num_ids = ids_c.numel();
    TORCH_CHECK(num_ids <= g_state.max_ids, "num_ids exceeds max_ids");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    trigger_ple_kernel<<<1, 256, 0, stream>>>(
        ids_c.data_ptr<int64_t>(),
        static_cast<int32_t>(num_ids),
        g_state.d_ids,
        g_state.d_ctrl,
        g_state.d_seq,
        g_state.d_pending
    );
}

void wait_and_copy_ple(torch::Tensor dst_staging) {
    TORCH_CHECK(g_state.initialized, "Async PLE not initialized");
    TORCH_CHECK(dst_staging.is_cuda() && dst_staging.is_contiguous());
    int64_t total_bytes = dst_staging.numel() * dst_staging.element_size();
    TORCH_CHECK((total_bytes % 16) == 0);
    TORCH_CHECK(total_bytes <= g_state.max_ids * g_state.row_bytes);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    wait_and_copy_ple_kernel<<<1, 256, 0, stream>>>(
        g_state.d_ctrl,
        g_state.d_out,
        reinterpret_cast<uint8_t*>(dst_staging.data_ptr()),
        static_cast<int32_t>(total_bytes),
        g_state.d_seq,
        g_state.d_pending
    );
}

void shutdown_async_ple() {
    g_state.shutdown();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init", &init_async_ple, "Initialize zero-sync GPU-triggered async PLE worker");
    m.def("trigger", &trigger_async_ple, "Trigger async PLE gather from GPU stream with zero CPU sync");
    m.def("wait_and_copy", &wait_and_copy_ple, "Wait for async PLE completion and copy into staging (CUDA-graph safe)");
    m.def("shutdown", &shutdown_async_ple, "Shutdown async PLE worker");
}
