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

__device__ __forceinline__ int64_t load_int_any(const void* ptr, int64_t idx, bool is_i64) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__global__ void prepare_and_trigger_ple_kernel(
    const void* __restrict__ input_ids,
    bool input_ids_i64,
    const void* __restrict__ in_qsl,
    bool in_qsl_i64,
    const void* __restrict__ idx_mapping,
    bool idx_mapping_i64,
    const void* __restrict__ num_computed,
    bool num_computed_i64,
    const void* __restrict__ all_token_ids,
    bool all_token_ids_i64,
    int64_t stride_all_tok,
    int32_t* __restrict__ ple_qsl,
    int32_t* __restrict__ ngram_ctx,
    int64_t stride_ctx,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ offsets,
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t num_reqs_padded,
    int32_t in_qsl_len,
    int32_t max_num_reqs,
    int32_t ctx_len,
    int32_t heads_per_ngram,
    int64_t eos_token_id,
    int64_t* __restrict__ dst_ids,
    AsyncPleCtrl* __restrict__ mapped_ctrl,
    uint32_t* __restrict__ d_seq,
    int32_t* __restrict__ d_pending,
    bool do_trigger
) {
    // 1. Update ple_query_start_loc[0 .. max_num_reqs]
    const int32_t qsl_tail = static_cast<int32_t>(load_int_any(in_qsl, in_qsl_len - 1, in_qsl_i64));
    const int32_t copy_end = num_reqs_padded + 1;
    for (int i = threadIdx.x; i <= max_num_reqs; i += blockDim.x) {
        ple_qsl[i] = (i < copy_end)
            ? static_cast<int32_t>(load_int_any(in_qsl, i, in_qsl_i64))
            : qsl_tail;
    }

    // 2. Update ngram_context[0 .. max_num_reqs-1, 0 .. ctx_len-1]
    const int32_t total_ctx = max_num_reqs * ctx_len;
    const int32_t eos_i32 = static_cast<int32_t>(eos_token_id);
    for (int idx = threadIdx.x; idx < total_ctx; idx += blockDim.x) {
        const int32_t req_slot = idx / ctx_len;
        const int32_t c = idx - req_slot * ctx_len;
        int32_t val = eos_i32;
        if (req_slot < num_reqs) {
            const int64_t req_idx = load_int_any(idx_mapping, req_slot, idx_mapping_i64);
            const int64_t ctx_end = load_int_any(num_computed, req_idx, num_computed_i64);
            const int64_t tok_pos = ctx_end + static_cast<int64_t>(c) - static_cast<int64_t>(ctx_len);
            if (tok_pos >= 0) {
                val = static_cast<int32_t>(
                    load_int_any(all_token_ids, req_idx * stride_all_tok + tok_pos, all_token_ids_i64)
                );
            }
        }
        ngram_ctx[static_cast<int64_t>(req_slot) * stride_ctx + c] = val;
    }

    __syncthreads();

    // 3. Compute exact PLE n-gram hash IDs directly into dst_ids (mapped host pinned buffer)
    const int32_t ngram_heads = ctx_len * heads_per_ngram;
    const int32_t num_ids = num_tokens * ngram_heads;
    const uint64_t mult0 = static_cast<uint64_t>(multipliers[0]);

    for (int idx = threadIdx.x; idx < num_ids; idx += blockDim.x) {
        const int32_t tok = idx / ngram_heads;
        const int32_t g = idx - tok * ngram_heads;

        // Binary search request index matching _ple_ngram_ids_kernel exactly
        int32_t lo = 1;
        int32_t hi = max_num_reqs + 1;
        while (lo < hi) {
            const int32_t mid = (lo + hi) >> 1;
            const int32_t qmid = (mid <= max_num_reqs) ? ple_qsl[mid] : 0;
            if (qmid <= tok) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        int32_t req = lo - 1;
        if (req >= max_num_reqs) req = max_num_reqs - 1;
        const int32_t request_start = ple_qsl[req];
        const int32_t chunk_pos = tok - request_start;

        const int64_t cur_tok = load_int_any(input_ids, tok, input_ids_i64);
        uint64_t umixed = static_cast<uint64_t>(cur_tok) * mult0;
        const int32_t ngram_order = (g / heads_per_ngram) + 2;

        bool crossed = false;
        for (int32_t shift = 1; shift <= ctx_len; ++shift) {
            int64_t cand;
            if (chunk_pos >= shift) {
                cand = load_int_any(input_ids, tok - shift, input_ids_i64);
            } else {
                const int32_t ctx_col = ctx_len - shift + chunk_pos;
                cand = static_cast<int64_t>(
                    ngram_ctx[static_cast<int64_t>(req) * stride_ctx + ctx_col]
                );
            }
            if (crossed) {
                cand = eos_token_id;
            }
            crossed = crossed || (cand == eos_token_id);
            if (ngram_order > shift) {
                const uint64_t mult_s = static_cast<uint64_t>(multipliers[shift]);
                umixed ^= (static_cast<uint64_t>(cand) * mult_s);
            }
        }

        const int64_t mixed = static_cast<int64_t>(umixed);
        const int64_t sz = sizes[g];
        int64_t rem = mixed % sz;
        if (rem < 0) rem += sz;
        dst_ids[idx] = rem + offsets[g];
    }

    __syncthreads();

    // 4. Signal async host PLE worker with zero CPU sync
    if (do_trigger && threadIdx.x == 0) {
        uint32_t next_seq = (*d_seq) + 1U;
        *d_seq = next_seq;
        *d_pending = 1;
        mapped_ctrl->num_ids = num_ids;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&mapped_ctrl->req_seq) = next_seq;
        __threadfence_system();
    }
}

inline bool check_int32_or_int64(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(
        t.dtype() == torch::kInt32 || t.dtype() == torch::kInt64,
        name, " must be int32 or int64"
    );
    return t.dtype() == torch::kInt64;
}

void launch_prepare_and_trigger_impl(
    torch::Tensor input_ids,
    torch::Tensor in_qsl,
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor all_token_ids,
    torch::Tensor ple_qsl,
    torch::Tensor ngram_ctx,
    torch::Tensor multipliers,
    torch::Tensor sizes,
    torch::Tensor offsets,
    int64_t num_reqs,
    int64_t num_reqs_padded,
    int64_t eos_token_id,
    int64_t heads_per_ngram,
    int64_t* dst_ids,
    bool do_trigger
) {
    TORCH_CHECK(input_ids.is_cuda() && input_ids.is_contiguous());
    TORCH_CHECK(in_qsl.is_cuda() && in_qsl.is_contiguous());
    TORCH_CHECK(idx_mapping.is_cuda() && idx_mapping.is_contiguous());
    TORCH_CHECK(num_computed.is_cuda() && num_computed.is_contiguous());
    TORCH_CHECK(all_token_ids.is_cuda() && all_token_ids.dim() == 2 && all_token_ids.stride(1) == 1);
    TORCH_CHECK(ple_qsl.is_cuda() && ple_qsl.is_contiguous() && ple_qsl.dtype() == torch::kInt32);
    TORCH_CHECK(ngram_ctx.is_cuda() && ngram_ctx.dim() == 2 && ngram_ctx.stride(1) == 1 && ngram_ctx.dtype() == torch::kInt32);
    TORCH_CHECK(multipliers.is_cuda() && multipliers.is_contiguous() && multipliers.dtype() == torch::kInt64);
    TORCH_CHECK(sizes.is_cuda() && sizes.is_contiguous() && sizes.dtype() == torch::kInt64);
    TORCH_CHECK(offsets.is_cuda() && offsets.is_contiguous() && offsets.dtype() == torch::kInt64);

    const bool input_ids_i64 = check_int32_or_int64(input_ids, "input_ids");
    const bool in_qsl_i64 = check_int32_or_int64(in_qsl, "in_qsl");
    const bool idx_mapping_i64 = check_int32_or_int64(idx_mapping, "idx_mapping");
    const bool num_computed_i64 = check_int32_or_int64(num_computed, "num_computed");
    const bool all_token_ids_i64 = check_int32_or_int64(all_token_ids, "all_token_ids");

    const int32_t num_tokens = static_cast<int32_t>(input_ids.numel());
    const int32_t max_num_reqs = static_cast<int32_t>(ngram_ctx.size(0));
    const int32_t ctx_len = static_cast<int32_t>(ngram_ctx.size(1));
    const int32_t in_qsl_len = static_cast<int32_t>(in_qsl.numel());
    const int32_t ngram_heads = ctx_len * static_cast<int32_t>(heads_per_ngram);
    TORCH_CHECK(ple_qsl.numel() == max_num_reqs + 1);
    TORCH_CHECK(in_qsl_len >= num_reqs_padded + 1 && num_reqs_padded <= max_num_reqs);
    TORCH_CHECK(multipliers.numel() >= ctx_len + 1);
    TORCH_CHECK(sizes.numel() == ngram_heads && offsets.numel() == ngram_heads);
    if (do_trigger) {
        TORCH_CHECK(g_state.initialized, "Async PLE not initialized");
        TORCH_CHECK(static_cast<int64_t>(num_tokens) * ngram_heads <= g_state.max_ids, "num_ids exceeds max_ids");
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    prepare_and_trigger_ple_kernel<<<1, 256, 0, stream>>>(
        input_ids.data_ptr(),
        input_ids_i64,
        in_qsl.data_ptr(),
        in_qsl_i64,
        idx_mapping.data_ptr(),
        idx_mapping_i64,
        num_computed.data_ptr(),
        num_computed_i64,
        all_token_ids.data_ptr(),
        all_token_ids_i64,
        static_cast<int64_t>(all_token_ids.stride(0)),
        ple_qsl.data_ptr<int32_t>(),
        ngram_ctx.data_ptr<int32_t>(),
        static_cast<int64_t>(ngram_ctx.stride(0)),
        multipliers.data_ptr<int64_t>(),
        sizes.data_ptr<int64_t>(),
        offsets.data_ptr<int64_t>(),
        num_tokens,
        static_cast<int32_t>(num_reqs),
        static_cast<int32_t>(num_reqs_padded),
        in_qsl_len,
        max_num_reqs,
        ctx_len,
        static_cast<int32_t>(heads_per_ngram),
        eos_token_id,
        dst_ids,
        g_state.d_ctrl,
        g_state.d_seq,
        g_state.d_pending,
        do_trigger
    );
}

void prepare_and_trigger_ple(
    torch::Tensor input_ids,
    torch::Tensor in_qsl,
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor all_token_ids,
    torch::Tensor ple_qsl,
    torch::Tensor ngram_ctx,
    torch::Tensor multipliers,
    torch::Tensor sizes,
    torch::Tensor offsets,
    int64_t num_reqs,
    int64_t num_reqs_padded,
    int64_t eos_token_id,
    int64_t heads_per_ngram
) {
    launch_prepare_and_trigger_impl(
        input_ids, in_qsl, idx_mapping, num_computed, all_token_ids,
        ple_qsl, ngram_ctx, multipliers, sizes, offsets,
        num_reqs, num_reqs_padded, eos_token_id, heads_per_ngram,
        g_state.d_ids, true
    );
}

void prepare_and_hash_test(
    torch::Tensor input_ids,
    torch::Tensor in_qsl,
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor all_token_ids,
    torch::Tensor ple_qsl,
    torch::Tensor ngram_ctx,
    torch::Tensor multipliers,
    torch::Tensor sizes,
    torch::Tensor offsets,
    int64_t num_reqs,
    int64_t num_reqs_padded,
    int64_t eos_token_id,
    int64_t heads_per_ngram,
    torch::Tensor out_ids
) {
    TORCH_CHECK(out_ids.is_cuda() && out_ids.is_contiguous() && out_ids.dtype() == torch::kInt64);
    TORCH_CHECK(out_ids.numel() >= input_ids.numel() * ngram_ctx.size(1) * heads_per_ngram);
    launch_prepare_and_trigger_impl(
        input_ids, in_qsl, idx_mapping, num_computed, all_token_ids,
        ple_qsl, ngram_ctx, multipliers, sizes, offsets,
        num_reqs, num_reqs_padded, eos_token_id, heads_per_ngram,
        out_ids.data_ptr<int64_t>(), false
    );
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
    m.def("prepare_and_trigger", &prepare_and_trigger_ple, "Fused 1-kernel PLE query_start_loc + ngram_context + ngram_ids + async worker trigger");
    m.def("prepare_and_hash_test", &prepare_and_hash_test, "Unit-test entrypoint for fused PLE prepare+hash");
    m.def("trigger", &trigger_async_ple, "Trigger async PLE gather from GPU stream with zero CPU sync");
    m.def("wait_and_copy", &wait_and_copy_ple, "Wait for async PLE completion and copy into staging (CUDA-graph safe)");
    m.def("shutdown", &shutdown_async_ple, "Shutdown async PLE worker");
}
