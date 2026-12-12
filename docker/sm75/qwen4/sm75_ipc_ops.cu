// SPDX-License-Identifier: Apache-2.0
// Native SM75 TP2 NVLink CUDA-IPC fused collective + HyperConnection ops:
//   1. ipc_allreduce_hc_combine_norm : 1 CTA/row, in-band -0.0 sentinel (zero fence, zero atomic)
//                                      fuses TP2 AllReduce + hc_combine + GroupedGemmaRMSNorm
//   2. ipc_allreduce_hc_combine      : 1 CTA/row, in-band -0.0 sentinel
//                                      fuses TP2 AllReduce + hc_combine (Layer 1 PLE & final)
//   3. ipc_allgather_2d              : direct NVLink P2P AllGather (replaces NCCL Ring on lm_head)
//   4. ipc_tp2_topk1_reduce          : fuses 2x NCCL AllGather + topk(1) + gather for PrunedDraftLMHead
//
// Zero host synchronization, CUDA-Graph-capture safe, exact IEEE-754 FP16/FP32 arithmetic.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "hvllm_arch.cuh"
#include "hvllm_doorbell.cuh"

#include <cstdint>
#include <cstring>
#include <string>

namespace {

constexpr int kNumSmallEpochs = 2;
constexpr int kMaxSmallTokens = 64;
constexpr int kHiddenDim = 2048;
constexpr int kHcCount = 4;

constexpr int kNumAgSlots = 2;
constexpr int kMaxAgGridCtas = hvllm::kMaxGridCtas;
constexpr int kNumTopkSlots = 4;
constexpr int kNumHcLrSlots = 4;
constexpr int kNumPrepushSlots = 4;
constexpr int kMaxHcTokens = 32;
constexpr int kHcHalfRank = 128;
constexpr int kHcHalfHidden = 1024;
constexpr int kHcUpCtas = 64;

struct IpcLayout {
    size_t small_data_off;   // [2][64 * 2048] half (zero-initialized for in-band -0.0 polling)
    size_t ag_data_off;      // [2][max_ag_bytes] uint8
    size_t ag_flag_off;      // [2][kMaxAgGridCtas] uint32
    size_t topk_data_off;    // [4][64 * 16] uint8
    size_t topk_flag_off;    // [4] uint32
    size_t scale_data_off;   // [2][64] uint32 (zero-initialized for in-band 0u sentinel)
    size_t hc_lr_data_off;   // [4][32 * 128] half (zero-initialized for in-band -0.0 polling)
    size_t hc_out_data_off;  // [2][32 * 1024] half (zero-initialized for in-band -0.0 polling)
    size_t prepush_data_off; // [4][2048] half (zero-initialized for Track C1 M=1 epilogue prepush)
    size_t m1_hc_lr_off;     // [4][16] uint4 (1 KB dedicated M=1 fused HC lowrank IPC)
    size_t m1_hc_out_off;    // [2][128] uint4 (4 KB dedicated M=1 fused HC out IPC)
    size_t lmh_cand_off;     // [2][4096] uint64 (64 KB Track 6 universal exact lm_head cand IPC)
    size_t lmh_hdr_off;      // [2][8] uint32 (64 B aligned to 256 B header + bisection sync)
    size_t sm_hc_pp_off;     // [4][kMaxSmHcTokens * 256] uint4 (512 KB M=2..32 HC prepush/combine IPC)
    size_t sm_hc_lr_off;     // [4][kMaxSmHcTokens * 16] uint4 (32 KB M=2..32 HC lowrank IPC)
    size_t sm_hc_out_off;    // [2][kMaxSmHcTokens * 128] uint4 (128 KB M=2..32 HC out AllGather IPC)
    size_t topkm_data_off;   // [4][32 * 16] Top1Entry (32 KB Phase 7 Step 2 IPC TopK-16 merge)
    size_t topkm_flag_off;   // [4] uint32
    size_t total_bytes;
};

inline size_t align256(size_t x) {
    return (x + 255ULL) & ~255ULL;
}

IpcLayout make_layout(size_t max_ag_bytes) {
    IpcLayout l{};
    size_t off = 0;
    l.small_data_off = off;
    off += align256(static_cast<size_t>(kNumSmallEpochs) * kMaxSmallTokens * kHiddenDim * sizeof(half));
    l.ag_data_off = off;
    off += align256(static_cast<size_t>(kNumAgSlots) * align256(max_ag_bytes));
    l.ag_flag_off = off;
    off += align256(static_cast<size_t>(kNumAgSlots) * kMaxAgGridCtas * sizeof(uint32_t));
    l.topk_data_off = off;
    off += align256(static_cast<size_t>(kNumTopkSlots) * 64ULL * 16ULL);
    l.topk_flag_off = off;
    off += align256(static_cast<size_t>(kNumTopkSlots) * sizeof(uint32_t));
    l.scale_data_off = off;
    off += align256(static_cast<size_t>(kNumSmallEpochs) * kMaxSmallTokens * sizeof(uint32_t));
    l.hc_lr_data_off = off;
    off += align256(static_cast<size_t>(kNumHcLrSlots) * kMaxHcTokens * kHcHalfRank * sizeof(half));
    l.hc_out_data_off = off;
    off += align256(static_cast<size_t>(kNumSmallEpochs) * kMaxHcTokens * kHcHalfHidden * sizeof(half));
    l.prepush_data_off = off;
    off += align256(static_cast<size_t>(kNumPrepushSlots) * kHiddenDim * sizeof(half));
    l.m1_hc_lr_off = off;
    off += align256(4ULL * 16ULL * sizeof(uint4));
    l.m1_hc_out_off = off;
    off += align256(2ULL * 128ULL * sizeof(uint4));
    l.lmh_cand_off = off;
    off += align256(2ULL * 4096ULL * sizeof(uint64_t));
    l.lmh_hdr_off = off;
    off += align256(2ULL * 8ULL * sizeof(uint32_t));
    l.sm_hc_pp_off = off;
    off += align256(4ULL * static_cast<size_t>(hvllm::kMaxSmHcTokens) * 256ULL * sizeof(uint4));
    l.sm_hc_lr_off = off;
    off += align256(4ULL * static_cast<size_t>(hvllm::kMaxSmHcTokens) * 16ULL * sizeof(uint4));
    l.sm_hc_out_off = off;
    off += align256(2ULL * static_cast<size_t>(hvllm::kMaxSmHcTokens) * 128ULL * sizeof(uint4));
    l.topkm_data_off = off;
    off += align256(4ULL * 32ULL * 16ULL * 16ULL);
    l.topkm_flag_off = off;
    off += align256(4ULL * sizeof(uint32_t));
    l.total_bytes = off;
    return l;
}

struct IpcState {
    bool allocated = false;
    bool peer_opened = false;
    int rank = -1;
    int local_dev = -1;
    int peer_dev = -1;
    int ag_grid_ctas = 68;
    size_t max_ag_bytes = 0;
    size_t ag_slot_stride = 0;
    IpcLayout layout{};

    uint8_t* local_base = nullptr;
    uint8_t* peer_base = nullptr;

    // Device-local per-row/per-CTA epochs & counters (zero atomics, zero global barriers):
    // d_row_epoch[64]: ping-pong epoch (0/1) for each row in ipc_allreduce_hc_kernel
    // d_ag_seq[68]:    monotonic seq for each CTA in ipc_allgather_2d_kernel
    // d_topk_seq[1]:   monotonic seq for ipc_tp2_topk1_reduce_kernel
    uint32_t* d_row_epoch = nullptr;
    uint32_t* d_ag_seq = nullptr;
    uint32_t* d_topk_seq = nullptr;
    uint32_t* d_scale_epoch = nullptr;
    uint32_t* d_hc_down_seq = nullptr;
    uint32_t* d_hc_up_seq = nullptr;
    uint32_t* d_prepush_seq = nullptr;
    uint32_t* d_m1_hc_seq = nullptr;
    uint32_t* d_m1_hc_sync = nullptr;
    uint32_t* d_lmh_seq = nullptr;
    uint32_t* d_sm_hc_seq = nullptr;
    uint32_t* d_sm_hc_sync = nullptr;
    uint32_t* d_sm_pp_seq = nullptr;
    uint32_t* d_topkm_seq = nullptr;

    void cleanup() {
        if (peer_opened && peer_base != nullptr) {
            cudaIpcCloseMemHandle(peer_base);
            peer_base = nullptr;
            peer_opened = false;
        }
        if (allocated && local_base != nullptr) {
            cudaFree(local_base);
            local_base = nullptr;
            allocated = false;
        }
        if (d_row_epoch != nullptr) { cudaFree(d_row_epoch); d_row_epoch = nullptr; }
        if (d_ag_seq != nullptr) { cudaFree(d_ag_seq); d_ag_seq = nullptr; }
        if (d_topk_seq != nullptr) { cudaFree(d_topk_seq); d_topk_seq = nullptr; }
        if (d_scale_epoch != nullptr) { cudaFree(d_scale_epoch); d_scale_epoch = nullptr; }
        if (d_hc_down_seq != nullptr) { cudaFree(d_hc_down_seq); d_hc_down_seq = nullptr; }
        if (d_hc_up_seq != nullptr) { cudaFree(d_hc_up_seq); d_hc_up_seq = nullptr; }
        if (d_prepush_seq != nullptr) { cudaFree(d_prepush_seq); d_prepush_seq = nullptr; }
        if (d_m1_hc_seq != nullptr) { cudaFree(d_m1_hc_seq); d_m1_hc_seq = nullptr; }
        if (d_m1_hc_sync != nullptr) { cudaFree(d_m1_hc_sync); d_m1_hc_sync = nullptr; }
        if (d_lmh_seq != nullptr) { cudaFree(d_lmh_seq); d_lmh_seq = nullptr; }
        if (d_sm_hc_seq != nullptr) { cudaFree(d_sm_hc_seq); d_sm_hc_seq = nullptr; }
        if (d_sm_hc_sync != nullptr) { cudaFree(d_sm_hc_sync); d_sm_hc_sync = nullptr; }
        if (d_sm_pp_seq != nullptr) { cudaFree(d_sm_pp_seq); d_sm_pp_seq = nullptr; }
        if (d_topkm_seq != nullptr) { cudaFree(d_topkm_seq); d_topkm_seq = nullptr; }
    }

    ~IpcState() { cleanup(); }
};

IpcState g_ipc;

// In-band +0.0 -> -0.0 sentinel helpers (exact IEEE-754 value equality for FP16 addition).
__device__ __forceinline__ uint32_t clear_pos_zero_u16x2(uint32_t v) {
    uint32_t lo = v & 0xFFFFu;
    uint32_t hi = v & 0xFFFF0000u;
    lo = (lo == 0u) ? 0x8000u : lo;
    hi = (hi == 0u) ? 0x80000000u : hi;
    return lo | hi;
}

__device__ __forceinline__ uint4 clear_pos_zero_u4_16(uint4 v) {
    v.x = clear_pos_zero_u16x2(v.x);
    v.y = clear_pos_zero_u16x2(v.y);
    v.z = clear_pos_zero_u16x2(v.z);
    v.w = clear_pos_zero_u16x2(v.w);
    return v;
}

__device__ __forceinline__ bool has_pos_zero_u16x2(uint32_t v) {
    return ((v & 0xFFFFu) == 0u) || ((v & 0xFFFF0000u) == 0u);
}

__device__ __forceinline__ bool has_pos_zero_u4_16(uint4 v) {
    return has_pos_zero_u16x2(v.x) || has_pos_zero_u16x2(v.y) ||
           has_pos_zero_u16x2(v.z) || has_pos_zero_u16x2(v.w);
}

__device__ __forceinline__ uint4 load_u4_volatile(const uint4* base, size_t idx) {
    uint4 v;
    const uint4* addr = base + idx;
    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ void store_u4_volatile(uint4* base, size_t idx, uint4 v) {
    uint4* addr = base + idx;
    asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(addr));
}

__device__ __forceinline__ uint32_t load_u32_volatile(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_u32_volatile(uint32_t* ptr, uint32_t v) {
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_wt_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

// -----------------------------------------------------------------------------
// Kernel 1: Fused TP2 NVLink AllReduce + HC Combine + GroupedGemmaRMSNorm
// Grid:  M CTAs (1 CTA per token row), Block: 256 threads (1 uint4 = 8 halfs/thread)
// Uses FlashInfer-style in-band -0.0 sentinel: ZERO fences, ZERO atomics, ZERO cross-CTA sync.
// -----------------------------------------------------------------------------
template <bool HAS_INJ, bool DO_NORM, bool PREPUSHED = false>
__global__ void __launch_bounds__(256) ipc_allreduce_hc_kernel(
    const half* __restrict__ x_local,       // [M, 2048]
    const half* __restrict__ residual,      // [M, 4 * 2048]
    const half* __restrict__ inj_logits,    // [M, 4] or nullptr
    const half* __restrict__ norm_weight,   // [4 * 2048] or nullptr
    half* __restrict__ out_residual,        // [M, 4 * 2048]
    half* __restrict__ out_norm,            // [M, 4 * 2048] or nullptr
    uint4* __restrict__ peer_small_u4,      // [2][64 * 256] (unused when PREPUSHED)
    uint4* __restrict__ local_small_u4,     // [2][64 * 256] or [4][256] when PREPUSHED
    uint32_t* __restrict__ d_row_epoch,     // [64] or [1] seq when PREPUSHED
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t epoch = PREPUSHED ? d_row_epoch[0] : d_row_epoch[row];
    const size_t slot_u4_idx = PREPUSHED
        ? (static_cast<size_t>(epoch & (kNumPrepushSlots - 1)) * 256 + tid)
        : (static_cast<size_t>(epoch) * (kMaxSmallTokens * 256) + static_cast<size_t>(row) * 256 + tid);

    // 1. Load x_local; push to peer over NVLink ONLY when not already prepushed by GEMV epilogue!
    const uint4* x_local_u4 = reinterpret_cast<const uint4*>(x_local);
    const uint4 xl_u4 = x_local_u4[static_cast<size_t>(row) * 256 + tid];
    if constexpr (!PREPUSHED) {
        store_u4_volatile(peer_small_u4, slot_u4_idx, clear_pos_zero_u4_16(xl_u4));
    }

    // 2. Overlap local HBM loads of residual[row, 0..3] and injection logits while NVLink write travels.
    const uint4* res_u4_ptr = reinterpret_cast<const uint4*>(residual);
    const size_t row_hc_base = static_cast<size_t>(row) * (kHcCount * 256) + tid;
    uint4 res_s[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        res_s[s] = res_u4_ptr[row_hc_base + static_cast<size_t>(s) * 256];
    }
    float inj_s[4];
    if constexpr (HAS_INJ) {
        const half* inj_row = inj_logits + row * kHcCount;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            inj_s[s] = 2.0f / (1.0f + expf(-__half2float(inj_row[s]) * 0.25f));
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) inj_s[s] = 1.0f;
    }

    // 3. Poll ONLY this thread's own 16-byte word from local_small_u4, then reset to +0.0.
    uint4 xr_u4;
    uint64_t spin_hc = 0ULL;
    while (true) {
        xr_u4 = load_u4_volatile(local_small_u4, slot_u4_idx);
        if (!has_pos_zero_u4_16(xr_u4) || ++spin_hc >= hvllm::kDefaultSpinLimit) {
            break;
        }
    }
    const uint4 zero_u4 = {0u, 0u, 0u, 0u};
    store_u4_volatile(local_small_u4, slot_u4_idx, zero_u4);

    // 4. Compute reduced block_output ONCE for all 4 HC streams (exact FP16 __hadd2 boundary).
    const half2* xl_h2 = reinterpret_cast<const half2*>(&xl_u4);
    const half2* xr_h2 = reinterpret_cast<const half2*>(&xr_u4);
    float2 bf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 blk = __hadd2(xl_h2[i], xr_h2[i]);
        bf[i] = __half22float2(blk);
    }

    // 5. Combine all 4 streams, store out_residual, accumulate 4 sum-of-squares.
    uint4* out_res_u4_ptr = reinterpret_cast<uint4*>(out_residual);
    uint4 out_s[4];
    float sq_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const half2* r_h2 = reinterpret_cast<const half2*>(&res_s[s]);
        half2* o_h2 = reinterpret_cast<half2*>(&out_s[s]);
        const float isc = inj_s[s];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __half22float2(r_h2[i]);
            const half h0 = __float2half(rf.x + bf[i].x * isc);
            const half h1 = __float2half(rf.y + bf[i].y * isc);
            o_h2[i] = __halves2half2(h0, h1);
            if constexpr (DO_NORM) {
                const float f0 = __half2float(h0);
                const float f1 = __half2float(h1);
                sq_s[s] = fmaf(f0, f0, sq_s[s]);
                sq_s[s] = fmaf(f1, f1, sq_s[s]);
            }
        }
        out_res_u4_ptr[row_hc_base + static_cast<size_t>(s) * 256] = out_s[s];
    }

    if constexpr (DO_NORM) {
        // 6. Reduce all 4 streams' sum-of-squares in ONE warp shuffle + ONE __syncthreads()!
        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        __shared__ float s_warp[4][8];
        __shared__ float s_rrms[4];

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = sq_s[s];
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, mask);
            }
            if (lane_id == 0) {
                s_warp[s][warp_id] = v;
            }
        }
        __syncthreads();

        // Warp 0 reduces all 4 streams (lanes 0..7 -> s=0, 8..15 -> s=1, 16..23 -> s=2, 24..31 -> s=3)!
        if (warp_id == 0) {
            const int s = lane_id >> 3;
            const int w = lane_id & 7;
            float v = s_warp[s][w];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (w == 0) {
                s_rrms[s] = rsqrtf(v * (1.0f / static_cast<float>(kHiddenDim)) + eps);
            }
            if (lane_id == 0) {
                if constexpr (PREPUSHED) {
                    d_row_epoch[0] = epoch + 1U;
                } else {
                    d_row_epoch[row] = epoch ^ 1U;
                }
            }
        }
        __syncthreads();

        // 7. Apply Gemma RMSNorm weights and store out_norm for all 4 streams.
        const uint4* w_u4_ptr = reinterpret_cast<const uint4*>(norm_weight);
        uint4* out_y_u4_ptr = reinterpret_cast<uint4*>(out_norm);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float rrms = s_rrms[s];
            const uint4 w_u4 = w_u4_ptr[static_cast<size_t>(s) * 256 + tid];
            const half2* w_h2 = reinterpret_cast<const half2*>(&w_u4);
            const half2* o_h2 = reinterpret_cast<const half2*>(&out_s[s]);
            uint4 y_u4;
            half2* y_h2 = reinterpret_cast<half2*>(&y_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 of = __half22float2(o_h2[i]);
                const float2 wf = __half22float2(w_h2[i]);
                float y0 = of.x * rrms;
                float y1 = of.y * rrms;
                y0 = fmaf(y0, wf.x, y0);
                y1 = fmaf(y1, wf.y, y1);
                y_h2[i] = __halves2half2(__float2half(y0), __float2half(y1));
            }
            out_y_u4_ptr[row_hc_base + static_cast<size_t>(s) * 256] = y_u4;
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            if constexpr (PREPUSHED) {
                d_row_epoch[0] = epoch + 1U;
            } else {
                d_row_epoch[row] = epoch ^ 1U;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Direct NVLink P2P AllGather for 2D tensor [M, N_local] -> [M, 2*N_local]
// Per-CTA monotonic sequence (ZERO atomics, ZERO global barriers, bit-exact).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) ipc_allgather_2d_kernel(
    const uint4* __restrict__ src,         // [M, row_u4]
    uint4* __restrict__ dst,               // [M, 2 * row_u4]
    uint4* __restrict__ peer_ag_buf,       // [2][slot_u4]
    uint32_t* __restrict__ peer_ag_flag,   // [2][kMaxAgGridCtas]
    const uint4* __restrict__ local_ag_buf,
    const uint32_t* __restrict__ local_ag_flag,
    uint32_t* __restrict__ d_ag_seq,       // [kMaxAgGridCtas]
    int M,
    int row_u4,
    size_t slot_u4_stride,
    int rank
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_ctas = gridDim.x;
    const uint32_t seq = d_ag_seq[bid];
    const uint32_t slot = seq & (kNumAgSlots - 1);

    const int total_u4 = M * row_u4;
    const int chunk_per_cta = (total_u4 + num_ctas - 1) / num_ctas;
    const int start_u4 = bid * chunk_per_cta;
    const int end_u4 = min(start_u4 + chunk_per_cta, total_u4);

    uint4* peer_slot = peer_ag_buf + static_cast<size_t>(slot) * slot_u4_stride;
    const uint4* local_slot = local_ag_buf + static_cast<size_t>(slot) * slot_u4_stride;
    const int my_col_off = rank * row_u4;
    const int peer_col_off = (1 - rank) * row_u4;

    for (int idx = start_u4 + tid; idx < end_u4; idx += blockDim.x) {
        const uint4 v = src[idx];
        const int r = idx / row_u4;
        const int c = idx - r * row_u4;
        dst[static_cast<size_t>(r) * (2 * row_u4) + my_col_off + c] = v;
        st_wt_u4(peer_slot + idx, v);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys_u32(peer_ag_flag + slot * kMaxAgGridCtas + bid, seq);
        d_ag_seq[bid] = seq + 1U;
        const uint32_t* my_flag = local_ag_flag + slot * kMaxAgGridCtas + bid;
        uint64_t spin_ag = 0ULL;
        while (ld_acq_sys_u32(my_flag) != seq) {
            if (++spin_ag >= 8192ULL) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
                if (spin_ag >= hvllm::kDefaultSleepSpinLimit) break;
            }
        }
    }
    __syncthreads();

    for (int idx = start_u4 + tid; idx < end_u4; idx += blockDim.x) {
        const uint4 v = ld_cg_u4(local_slot + idx);
        const int r = idx / row_u4;
        const int c = idx - r * row_u4;
        dst[static_cast<size_t>(r) * (2 * row_u4) + peer_col_off + c] = v;
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Fused TP2 NVLink Top-1 Reduce (values [M,1] fp16 + ids [M,1] int64)
// -----------------------------------------------------------------------------
struct alignas(16) Top1Entry {
    int64_t id;
    float val;
    uint32_t pad;
};

template <bool IS_FP32>
__global__ void __launch_bounds__(64) ipc_tp2_topk1_reduce_kernel(
    const void* __restrict__ local_val,
    const int64_t* __restrict__ local_id,
    float* __restrict__ out_val,
    int64_t* __restrict__ out_id,
    Top1Entry* __restrict__ peer_buf,
    uint32_t* __restrict__ peer_flag,
    const Top1Entry* __restrict__ local_buf,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ d_topk_seq,
    int M,
    int rank,
    float scale,
    float soft_cap
) {
    const int tid = threadIdx.x;
    const uint32_t seq = d_topk_seq[0];
    const uint32_t slot = seq & (kNumTopkSlots - 1);

    Top1Entry my_entry{};
    if (tid < M) {
        my_entry.id = local_id[tid];
        if constexpr (IS_FP32) {
            my_entry.val = reinterpret_cast<const float*>(local_val)[tid];
        } else {
            my_entry.val = __half2float(reinterpret_cast<const half*>(local_val)[tid]);
        }
        my_entry.pad = 0U;
        uint4* dst4 = reinterpret_cast<uint4*>(peer_buf + slot * 64 + tid);
        uint4 raw;
        std::memcpy(&raw, &my_entry, sizeof(uint4));
        st_wt_u4(dst4, raw);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys_u32(peer_flag + slot, seq);
        d_topk_seq[0] = seq + 1U;
        uint64_t spin_tk = 0ULL;
        while (ld_acq_sys_u32(local_flag + slot) != seq) {
            if (++spin_tk >= 8192ULL) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
                if (spin_tk >= hvllm::kDefaultSleepSpinLimit) break;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        uint4 raw = ld_cg_u4(reinterpret_cast<const uint4*>(local_buf + slot * 64 + tid));
        Top1Entry peer_entry;
        std::memcpy(&peer_entry, &raw, sizeof(Top1Entry));

        bool pick_mine;
        if (rank == 0) {
            pick_mine = (my_entry.val >= peer_entry.val) || (peer_entry.val != peer_entry.val);
        } else {
            pick_mine = (my_entry.val > peer_entry.val) || (peer_entry.val != peer_entry.val);
        }
        float v = pick_mine ? my_entry.val : peer_entry.val;
        int64_t id = pick_mine ? my_entry.id : peer_entry.id;

        if (scale != 1.0f) v *= scale;
        if (soft_cap > 0.0f) v = tanhf(v / soft_cap) * soft_cap;
        out_val[tid] = v;
        out_id[tid] = id;
    }
}

// -----------------------------------------------------------------------------
// Kernel 3b (Phase 7 P7-2a): 1-Kernel TP2 NVLink IPC TopK-16 Merge (M <= 32, K <= 16)
// Replaces 2x NCCL AllGather RING + 2nd RadixTopK + gather + cast + scale/softcap.
// Single CTA with M warps (<= 1024 threads): 1 sys-fence + 32-lane warp bitonic sort.
// -----------------------------------------------------------------------------
__device__ __forceinline__ bool topk_pair_better(float va, int64_t ia, float vb, int64_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

template <bool INPUT_IS_FP32>
__global__ void ipc_tp2_topk_merge_kernel(
    const void* __restrict__ local_val,     // [M, K] half or float
    const int64_t* __restrict__ local_id,   // [M, K]
    float* __restrict__ out_val,            // [M, K] float
    int64_t* __restrict__ out_id,           // [M, K]
    Top1Entry* __restrict__ peer_buf,       // [4][32 * 16]
    uint32_t* __restrict__ peer_flag,       // [4]
    const Top1Entry* __restrict__ local_buf,// [4][32 * 16]
    const uint32_t* __restrict__ local_flag,// [4]
    uint32_t* __restrict__ d_topkm_seq,     // [1]
    int M,
    int K,
    float scale,
    float soft_cap
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t seq = d_topkm_seq[0] + 1U;
    const uint32_t slot = seq & 3U;

    float my_v = -3.402823466e+38f;
    int64_t my_id = 0x7fffffffffffffffLL;
    if (warp < M && lane < K) {
        const int idx = warp * K + lane;
        my_id = local_id[idx];
        if constexpr (INPUT_IS_FP32) {
            my_v = reinterpret_cast<const float*>(local_val)[idx];
        } else {
            my_v = __half2float(reinterpret_cast<const half*>(local_val)[idx]);
        }
        Top1Entry e;
        e.id = my_id;
        e.val = my_v;
        e.pad = 0U;
        uint4 raw;
        std::memcpy(&raw, &e, sizeof(uint4));
        st_wt_u4(reinterpret_cast<uint4*>(peer_buf + slot * 512 + warp * 16 + lane), raw);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys_u32(peer_flag + slot, seq);
        d_topkm_seq[0] = seq;
        uint64_t spin_tk = 0ULL;
        while (ld_acq_sys_u32(local_flag + slot) != seq) {
            if (++spin_tk >= 8192ULL) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
                if (spin_tk >= hvllm::kDefaultSleepSpinLimit) break;
            }
        }
    }
    __syncthreads();

    if (warp >= M) return;
    if (lane >= 16 && (lane - 16) < K) {
        const uint4 raw = ld_cg_u4(
            reinterpret_cast<const uint4*>(local_buf + slot * 512 + warp * 16 + (lane - 16))
        );
        Top1Entry pe;
        std::memcpy(&pe, &raw, sizeof(Top1Entry));
        my_v = pe.val;
        my_id = pe.id;
    }

    // Exact 32-lane descending warp bitonic sort (identical tie-break on both TP ranks!)
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_asc = ((lane & size) != 0);
        #pragma unroll
        for (int stride = size >> 1; stride >= 1; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, stride);
            const int64_t oid = __shfl_xor_sync(0xffffffffu, my_id, stride);
            const bool is_hi = ((lane & stride) != 0);
            const bool other_better = topk_pair_better(ov, oid, my_v, my_id);
            const bool want_better = (is_hi == dir_asc);
            if (want_better ? other_better : !other_better) {
                my_v = ov;
                my_id = oid;
            }
        }
    }

    if (lane < K) {
        float v = my_v;
        if (scale != 1.0f) v *= scale;
        if (soft_cap > 0.0f) v = tanhf(v / soft_cap) * soft_cap;
        out_val[warp * K + lane] = v;
        out_id[warp * K + lane] = my_id;
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: 1-Kernel TP2 NVLink DFlash2 MLP Scale-Sync + In-Place Rescale
// Scales are powers of 2 >= 1.0f, so 0u (+0.0f) is a zero-fence in-band sentinel!
// Grid: M CTAs (1 CTA/row), Block: 256 threads. Zero HBM payload traffic if equal!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) ipc_tp2_dflash2_sync_scales_kernel(
    half* __restrict__ payload,              // [M, width]
    const float* __restrict__ local_scales,  // [M]
    float* __restrict__ shared_scales,       // [M]
    uint32_t* __restrict__ peer_scale_u32,   // [2][64]
    uint32_t* __restrict__ local_scale_u32,  // [2][64]
    uint32_t* __restrict__ d_scale_epoch,    // [64]
    int width
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int s_need_scale;
    __shared__ half s_ratio_h;

    if (tid == 0) {
        const uint32_t epoch = d_scale_epoch[row];
        const size_t idx = static_cast<size_t>(epoch) * kMaxSmallTokens + row;
        float my_s = local_scales[row];
        uint32_t my_u = __float_as_uint(my_s);
        if (my_u == 0u) my_u = 0x3f800000u;  // 1.0f guard (never send 0u sentinel)
        store_u32_volatile(peer_scale_u32 + idx, my_u);

        uint32_t peer_u;
        uint64_t spin_sc = 0ULL;
        while ((peer_u = load_u32_volatile(local_scale_u32 + idx)) == 0u) {
            if (++spin_sc >= 8192ULL) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(16);
#endif
                if (spin_sc >= hvllm::kDefaultSleepSpinLimit) break;
            }
        }
        store_u32_volatile(local_scale_u32 + idx, 0u);
        d_scale_epoch[row] = epoch ^ 1U;

        const float peer_s = __uint_as_float(peer_u);
        const float max_s = fmaxf(my_s, peer_s);
        shared_scales[row] = max_s;
        if (my_s < max_s) {
            s_need_scale = 1;
            s_ratio_h = __float2half(my_s / max_s);
        } else {
            s_need_scale = 0;
            s_ratio_h = __float2half(1.0f);
        }
    }
    __syncthreads();
    if (!s_need_scale) return;

    const half ratio = s_ratio_h;
    const half2 ratio2 = __half2half2(ratio);
    half* row_ptr = payload + static_cast<size_t>(row) * width;
    if ((width & 7) == 0) {
        uint4* row_u4 = reinterpret_cast<uint4*>(row_ptr);
        const int n_u4 = width >> 3;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            uint4 v = row_u4[i];
            half2* h2 = reinterpret_cast<half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h2[j] = __hmul2(h2[j], ratio2);
            }
            row_u4[i] = v;
        }
    } else {
        for (int i = tid; i < width; i += blockDim.x) {
            row_ptr[i] = __hmul(row_ptr[i], ratio);
        }
    }
}

// -----------------------------------------------------------------------------
// Python / PyBind11 Host API
// -----------------------------------------------------------------------------
py::bytes alloc_workspace(int rank, int local_dev, int64_t max_ag_bytes) {
    TORCH_CHECK(rank == 0 || rank == 1, "sm75_ipc_ops supports TP=2 only");
    TORCH_CHECK(max_ag_bytes > 0 && (max_ag_bytes % 16) == 0);
    g_ipc.cleanup();

    TORCH_CHECK(cudaSetDevice(local_dev) == cudaSuccess);
    g_ipc.rank = rank;
    g_ipc.local_dev = local_dev;
    g_ipc.ag_grid_ctas = hvllm::device_sm_count(kMaxAgGridCtas, local_dev);
    g_ipc.max_ag_bytes = static_cast<size_t>(max_ag_bytes);
    g_ipc.ag_slot_stride = align256(g_ipc.max_ag_bytes);
    g_ipc.layout = make_layout(g_ipc.max_ag_bytes);

    TORCH_CHECK(cudaMalloc(&g_ipc.local_base, g_ipc.layout.total_bytes) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.local_base, 0, g_ipc.layout.total_bytes) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_row_epoch, kMaxSmallTokens * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_row_epoch, 0, kMaxSmallTokens * sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_ag_seq, kMaxAgGridCtas * sizeof(uint32_t)) == cudaSuccess);
    uint32_t ones[kMaxAgGridCtas];
    for (int i = 0; i < kMaxAgGridCtas; ++i) ones[i] = 1U;
    TORCH_CHECK(cudaMemcpy(g_ipc.d_ag_seq, ones, sizeof(ones), cudaMemcpyHostToDevice) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_topk_seq, sizeof(uint32_t)) == cudaSuccess);
    uint32_t one = 1U;
    TORCH_CHECK(cudaMemcpy(g_ipc.d_topk_seq, &one, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_scale_epoch, kMaxSmallTokens * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_scale_epoch, 0, kMaxSmallTokens * sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_hc_down_seq, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_hc_down_seq, 0, sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_hc_up_seq, kHcUpCtas * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_hc_up_seq, 0, kHcUpCtas * sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_prepush_seq, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_prepush_seq, 0, sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_m1_hc_seq, hvllm::kHcFusedGridCtas * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_m1_hc_seq, 0, hvllm::kHcFusedGridCtas * sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_m1_hc_sync, 4 * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_m1_hc_sync, 0, 4 * sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_lmh_seq, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemcpy(g_ipc.d_lmh_seq, &one, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_sm_hc_seq, hvllm::kHcFusedGridCtas * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_sm_hc_seq, 0, hvllm::kHcFusedGridCtas * sizeof(uint32_t)) == cudaSuccess);

    // [0..3]=xn_ready, [4..7]=lr_ready, [8..8+kMaxSmHcTokens-1]=td_row, [8+kMaxSmHcTokens]=td_pp
    constexpr size_t kSmHcSyncCount = 8 + hvllm::kMaxSmHcTokens + 8;
    TORCH_CHECK(cudaMalloc(&g_ipc.d_sm_hc_sync, kSmHcSyncCount * sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_sm_hc_sync, 0, kSmHcSyncCount * sizeof(uint32_t)) == cudaSuccess);

    TORCH_CHECK(cudaMalloc(&g_ipc.d_sm_pp_seq, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_sm_pp_seq, 0, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMalloc(&g_ipc.d_topkm_seq, sizeof(uint32_t)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_ipc.d_topkm_seq, 0, sizeof(uint32_t)) == cudaSuccess);

    cudaIpcMemHandle_t handle{};
    TORCH_CHECK(cudaIpcGetMemHandle(&handle, g_ipc.local_base) == cudaSuccess);
    g_ipc.allocated = true;
    return py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
}

bool open_peer_handle(int peer_dev, const std::string& handle_bytes) {
    TORCH_CHECK(g_ipc.allocated, "Call alloc_workspace first");
    TORCH_CHECK(handle_bytes.size() == sizeof(cudaIpcMemHandle_t));

    int can_access = 0;
    TORCH_CHECK(cudaDeviceCanAccessPeer(&can_access, g_ipc.local_dev, peer_dev) == cudaSuccess);
    if (!can_access) return false;
    cudaError_t err = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) return false;
    if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

    cudaIpcMemHandle_t handle{};
    std::memcpy(&handle, handle_bytes.data(), sizeof(handle));
    void* peer_ptr = nullptr;
    err = cudaIpcOpenMemHandle(&peer_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    g_ipc.peer_dev = peer_dev;
    g_ipc.peer_base = static_cast<uint8_t*>(peer_ptr);
    g_ipc.peer_opened = true;
    return true;
}

bool is_ready() { return g_ipc.allocated && g_ipc.peer_opened; }
void shutdown_ipc() { g_ipc.cleanup(); }

std::tuple<int64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t> get_hc_tp2_ptrs() {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    return {
        static_cast<int64_t>(g_ipc.rank),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.hc_lr_data_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.hc_lr_data_off),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.hc_out_data_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.hc_out_data_off),
        reinterpret_cast<uint64_t>(g_ipc.d_hc_down_seq),
        reinterpret_cast<uint64_t>(g_ipc.d_hc_up_seq),
    };
}

std::tuple<uint64_t, uint64_t, uint64_t> get_prepush_ptrs() {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    return {
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.prepush_data_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.prepush_data_off),
        reinterpret_cast<uint64_t>(g_ipc.d_prepush_seq),
    };
}

std::tuple<int64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t> get_m1_hc_ptrs() {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    return {
        static_cast<int64_t>(g_ipc.rank),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.m1_hc_lr_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.m1_hc_lr_off),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.m1_hc_out_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.m1_hc_out_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.prepush_data_off),
        reinterpret_cast<uint64_t>(g_ipc.d_prepush_seq),
        reinterpret_cast<uint64_t>(g_ipc.d_m1_hc_seq),
        reinterpret_cast<uint64_t>(g_ipc.d_m1_hc_sync),
    };
}

std::tuple<int64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t> get_sm_hc_ptrs() {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    return {
        static_cast<int64_t>(g_ipc.rank),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.sm_hc_lr_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.sm_hc_lr_off),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.sm_hc_out_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.sm_hc_out_off),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.sm_hc_pp_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.sm_hc_pp_off),
        reinterpret_cast<uint64_t>(g_ipc.d_sm_pp_seq),
        reinterpret_cast<uint64_t>(g_ipc.d_sm_hc_seq),
        reinterpret_cast<uint64_t>(g_ipc.d_sm_hc_sync),
    };
}

std::tuple<int64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t> get_lmh_cand_ptrs() {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    return {
        static_cast<int64_t>(g_ipc.rank),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.lmh_cand_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.lmh_cand_off),
        reinterpret_cast<uint64_t>(g_ipc.peer_base + g_ipc.layout.lmh_hdr_off),
        reinterpret_cast<uint64_t>(g_ipc.local_base + g_ipc.layout.lmh_hdr_off),
        reinterpret_cast<uint64_t>(g_ipc.d_lmh_seq),
    };
}

std::tuple<torch::Tensor, torch::Tensor> ipc_allreduce_hc_combine_norm_prepushed(
    torch::Tensor x_local,
    torch::Tensor residual,
    c10::optional<torch::Tensor> inj_logits_opt,
    torch::Tensor norm_weight,
    double eps
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    TORCH_CHECK(x_local.size(0) == 1 && x_local.size(1) == kHiddenDim);
    TORCH_CHECK(residual.size(0) == 1 && residual.size(1) == kHcCount * kHiddenDim);

    const half* inj_ptr = nullptr;
    if (inj_logits_opt.has_value() && inj_logits_opt->defined()) {
        inj_ptr = reinterpret_cast<const half*>(inj_logits_opt->data_ptr<at::Half>());
    }
    auto out_res = torch::empty_like(residual);
    auto out_y = torch::empty_like(residual);
    auto* local_pp_u4 = reinterpret_cast<uint4*>(g_ipc.local_base + g_ipc.layout.prepush_data_off);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (inj_ptr != nullptr) {
        ipc_allreduce_hc_kernel<true, true, true><<<1, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            inj_ptr,
            reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_y.data_ptr<at::Half>()),
            nullptr, local_pp_u4, g_ipc.d_prepush_seq, static_cast<float>(eps)
        );
    } else {
        ipc_allreduce_hc_kernel<false, true, true><<<1, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            nullptr,
            reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_y.data_ptr<at::Half>()),
            nullptr, local_pp_u4, g_ipc.d_prepush_seq, static_cast<float>(eps)
        );
    }
    return {out_res, out_y};
}

torch::Tensor ipc_allreduce_hc_combine_prepushed(
    torch::Tensor x_local,
    torch::Tensor residual,
    c10::optional<torch::Tensor> inj_logits_opt
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    TORCH_CHECK(x_local.size(0) == 1 && x_local.size(1) == kHiddenDim);
    const half* inj_ptr = nullptr;
    if (inj_logits_opt.has_value() && inj_logits_opt->defined()) {
        inj_ptr = reinterpret_cast<const half*>(inj_logits_opt->data_ptr<at::Half>());
    }
    auto out_res = torch::empty_like(residual);
    auto* local_pp_u4 = reinterpret_cast<uint4*>(g_ipc.local_base + g_ipc.layout.prepush_data_off);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (inj_ptr != nullptr) {
        ipc_allreduce_hc_kernel<true, false, true><<<1, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            inj_ptr, nullptr,
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            nullptr,
            nullptr, local_pp_u4, g_ipc.d_prepush_seq, 0.0f
        );
    } else {
        ipc_allreduce_hc_kernel<false, false, true><<<1, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            nullptr, nullptr,
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            nullptr,
            nullptr, local_pp_u4, g_ipc.d_prepush_seq, 0.0f
        );
    }
    return out_res;
}

std::tuple<torch::Tensor, torch::Tensor> ipc_allreduce_hc_combine_norm(
    torch::Tensor x_local,
    torch::Tensor residual,
    c10::optional<torch::Tensor> inj_logits_opt,
    torch::Tensor norm_weight,
    double eps
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    const int M = static_cast<int>(x_local.size(0));
    TORCH_CHECK(M > 0 && M <= kMaxSmallTokens && x_local.size(1) == kHiddenDim);
    TORCH_CHECK(residual.size(0) == M && residual.size(1) == kHcCount * kHiddenDim);

    const half* inj_ptr = nullptr;
    if (inj_logits_opt.has_value() && inj_logits_opt->defined()) {
        inj_ptr = reinterpret_cast<const half*>(inj_logits_opt->data_ptr<at::Half>());
    }

    auto out_res = torch::empty_like(residual);
    auto out_y = torch::empty_like(residual);
    auto* peer_u4 = reinterpret_cast<uint4*>(g_ipc.peer_base + g_ipc.layout.small_data_off);
    auto* local_u4 = reinterpret_cast<uint4*>(g_ipc.local_base + g_ipc.layout.small_data_off);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (inj_ptr != nullptr) {
        ipc_allreduce_hc_kernel<true, true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            inj_ptr,
            reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_y.data_ptr<at::Half>()),
            peer_u4, local_u4, g_ipc.d_row_epoch, static_cast<float>(eps)
        );
    } else {
        ipc_allreduce_hc_kernel<false, true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            nullptr,
            reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out_y.data_ptr<at::Half>()),
            peer_u4, local_u4, g_ipc.d_row_epoch, static_cast<float>(eps)
        );
    }
    return {out_res, out_y};
}

torch::Tensor ipc_allreduce_hc_combine(
    torch::Tensor x_local,
    torch::Tensor residual,
    c10::optional<torch::Tensor> inj_logits_opt
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    const int M = static_cast<int>(x_local.size(0));
    TORCH_CHECK(M > 0 && M <= kMaxSmallTokens && x_local.size(1) == kHiddenDim);

    const half* inj_ptr = nullptr;
    if (inj_logits_opt.has_value() && inj_logits_opt->defined()) {
        inj_ptr = reinterpret_cast<const half*>(inj_logits_opt->data_ptr<at::Half>());
    }

    auto out_res = torch::empty_like(residual);
    auto* peer_u4 = reinterpret_cast<uint4*>(g_ipc.peer_base + g_ipc.layout.small_data_off);
    auto* local_u4 = reinterpret_cast<uint4*>(g_ipc.local_base + g_ipc.layout.small_data_off);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (inj_ptr != nullptr) {
        ipc_allreduce_hc_kernel<true, false><<<M, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            inj_ptr, nullptr,
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            nullptr,
            peer_u4, local_u4, g_ipc.d_row_epoch, 0.0f
        );
    } else {
        ipc_allreduce_hc_kernel<false, false><<<M, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x_local.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
            nullptr, nullptr,
            reinterpret_cast<half*>(out_res.data_ptr<at::Half>()),
            nullptr,
            peer_u4, local_u4, g_ipc.d_row_epoch, 0.0f
        );
    }
    return out_res;
}

torch::Tensor ipc_allgather_2d(torch::Tensor src) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    const int M = static_cast<int>(src.size(0));
    const int64_t row_bytes = src.size(1) * src.element_size();
    const int64_t total_bytes = static_cast<int64_t>(M) * row_bytes;
    TORCH_CHECK(row_bytes > 0 && (row_bytes % 16) == 0);
    TORCH_CHECK(static_cast<size_t>(total_bytes) <= g_ipc.max_ag_bytes);

    auto dst = torch::empty({M, src.size(1) * 2}, src.options());
    auto* peer_ag = reinterpret_cast<uint4*>(g_ipc.peer_base + g_ipc.layout.ag_data_off);
    auto* peer_flag = reinterpret_cast<uint32_t*>(g_ipc.peer_base + g_ipc.layout.ag_flag_off);
    const auto* local_ag = reinterpret_cast<const uint4*>(g_ipc.local_base + g_ipc.layout.ag_data_off);
    const auto* local_flag = reinterpret_cast<const uint32_t*>(g_ipc.local_base + g_ipc.layout.ag_flag_off);

    const int row_u4 = static_cast<int>(row_bytes >> 4);
    const size_t slot_u4_stride = g_ipc.ag_slot_stride >> 4;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    ipc_allgather_2d_kernel<<<g_ipc.ag_grid_ctas, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.data_ptr()),
        reinterpret_cast<uint4*>(dst.data_ptr()),
        peer_ag, peer_flag, local_ag, local_flag,
        g_ipc.d_ag_seq, M, row_u4, slot_u4_stride, g_ipc.rank
    );
    return dst;
}

std::tuple<torch::Tensor, torch::Tensor> ipc_tp2_topk1_reduce(
    torch::Tensor local_val,
    torch::Tensor local_id,
    double scale,
    double soft_cap
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    auto val_c = local_val.contiguous();
    auto id_c = local_id.contiguous();
    const int M = static_cast<int>(val_c.numel());
    TORCH_CHECK(M > 0 && M <= 64 && id_c.numel() == M);

    auto out_id = torch::empty({M, 1}, id_c.options());
    auto out_val = torch::empty({M, 1}, val_c.options().dtype(torch::kFloat32));
    auto* peer_buf = reinterpret_cast<Top1Entry*>(g_ipc.peer_base + g_ipc.layout.topk_data_off);
    auto* peer_flag = reinterpret_cast<uint32_t*>(g_ipc.peer_base + g_ipc.layout.topk_flag_off);
    const auto* local_buf = reinterpret_cast<const Top1Entry*>(g_ipc.local_base + g_ipc.layout.topk_data_off);
    const auto* local_flag = reinterpret_cast<const uint32_t*>(g_ipc.local_base + g_ipc.layout.topk_flag_off);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    ipc_tp2_topk1_reduce_kernel<false><<<1, 64, 0, stream>>>(
        reinterpret_cast<const half*>(val_c.data_ptr<at::Half>()),
        id_c.data_ptr<int64_t>(),
        out_val.data_ptr<float>(),
        out_id.data_ptr<int64_t>(),
        peer_buf, peer_flag, local_buf, local_flag,
        g_ipc.d_topk_seq, M, g_ipc.rank,
        static_cast<float>(scale), static_cast<float>(soft_cap)
    );
    return {out_id, out_val};
}

std::tuple<torch::Tensor, torch::Tensor> ipc_tp2_topk_merge(
    torch::Tensor local_val,
    torch::Tensor local_id,
    double scale,
    double soft_cap
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    auto val_c = local_val.contiguous();
    auto id_c = local_id.contiguous();
    TORCH_CHECK(val_c.dim() == 2 && id_c.dim() == 2 && val_c.sizes() == id_c.sizes());
    const int M = static_cast<int>(val_c.size(0));
    const int K = static_cast<int>(val_c.size(1));
    TORCH_CHECK(M > 0 && M <= 32 && K > 0 && K <= 16);
    TORCH_CHECK(id_c.scalar_type() == torch::kInt64);
    const bool is_f32 = (val_c.scalar_type() == torch::kFloat32);
    TORCH_CHECK(is_f32 || val_c.scalar_type() == torch::kFloat16);

    auto out_id = torch::empty({M, K}, id_c.options());
    auto out_val = torch::empty({M, K}, val_c.options().dtype(torch::kFloat32));
    auto* peer_buf = reinterpret_cast<Top1Entry*>(g_ipc.peer_base + g_ipc.layout.topkm_data_off);
    auto* peer_flag = reinterpret_cast<uint32_t*>(g_ipc.peer_base + g_ipc.layout.topkm_flag_off);
    const auto* local_buf = reinterpret_cast<const Top1Entry*>(g_ipc.local_base + g_ipc.layout.topkm_data_off);
    const auto* local_flag = reinterpret_cast<const uint32_t*>(g_ipc.local_base + g_ipc.layout.topkm_flag_off);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (is_f32) {
        ipc_tp2_topk_merge_kernel<true><<<1, M * 32, 0, stream>>>(
            val_c.data_ptr<float>(),
            id_c.data_ptr<int64_t>(),
            out_val.data_ptr<float>(),
            out_id.data_ptr<int64_t>(),
            peer_buf, peer_flag, local_buf, local_flag,
            g_ipc.d_topkm_seq, M, K,
            static_cast<float>(scale), static_cast<float>(soft_cap)
        );
    } else {
        ipc_tp2_topk_merge_kernel<false><<<1, M * 32, 0, stream>>>(
            val_c.data_ptr<at::Half>(),
            id_c.data_ptr<int64_t>(),
            out_val.data_ptr<float>(),
            out_id.data_ptr<int64_t>(),
            peer_buf, peer_flag, local_buf, local_flag,
            g_ipc.d_topkm_seq, M, K,
            static_cast<float>(scale), static_cast<float>(soft_cap)
        );
    }
    return {out_id, out_val};
}

void ipc_tp2_topk1_reduce_f32_into(
    torch::Tensor local_val,
    torch::Tensor local_id,
    torch::Tensor out_val,
    torch::Tensor out_id
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    const int M = static_cast<int>(local_val.numel());
    TORCH_CHECK(M > 0 && M <= 64 && local_id.numel() == M);
    auto* peer_buf = reinterpret_cast<Top1Entry*>(g_ipc.peer_base + g_ipc.layout.topk_data_off);
    auto* peer_flag = reinterpret_cast<uint32_t*>(g_ipc.peer_base + g_ipc.layout.topk_flag_off);
    const auto* local_buf = reinterpret_cast<const Top1Entry*>(g_ipc.local_base + g_ipc.layout.topk_data_off);
    const auto* local_flag = reinterpret_cast<const uint32_t*>(g_ipc.local_base + g_ipc.layout.topk_flag_off);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    ipc_tp2_topk1_reduce_kernel<true><<<1, 64, 0, stream>>>(
        local_val.data_ptr<float>(),
        local_id.data_ptr<int64_t>(),
        out_val.data_ptr<float>(),
        out_id.data_ptr<int64_t>(),
        peer_buf, peer_flag, local_buf, local_flag,
        g_ipc.d_topk_seq, M, g_ipc.rank,
        1.0f, 0.0f
    );
}

std::tuple<torch::Tensor, torch::Tensor> ipc_tp2_dflash2_sync_scales(
    torch::Tensor payload,
    torch::Tensor scales
) {
    TORCH_CHECK(g_ipc.peer_opened, "sm75_ipc_ops peer not initialized");
    TORCH_CHECK(payload.is_cuda() && payload.is_contiguous() && payload.dtype() == torch::kFloat16);
    TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.dtype() == torch::kFloat32);
    const int M = static_cast<int>(scales.numel());
    const int width = static_cast<int>(payload.size(-1));
    TORCH_CHECK(M > 0 && M <= kMaxSmallTokens && payload.numel() == static_cast<int64_t>(M) * width);

    auto shared_scales = torch::empty_like(scales);
    auto* peer_u32 = reinterpret_cast<uint32_t*>(g_ipc.peer_base + g_ipc.layout.scale_data_off);
    auto* local_u32 = reinterpret_cast<uint32_t*>(g_ipc.local_base + g_ipc.layout.scale_data_off);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    ipc_tp2_dflash2_sync_scales_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<half*>(payload.data_ptr<at::Half>()),
        scales.data_ptr<float>(),
        shared_scales.data_ptr<float>(),
        peer_u32,
        local_u32,
        g_ipc.d_scale_epoch,
        width
    );
    return {payload, shared_scales};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_workspace", &alloc_workspace);
    m.def("open_peer_handle", &open_peer_handle);
    m.def("is_ready", &is_ready);
    m.def("shutdown", &shutdown_ipc);
    m.def("ipc_allreduce_hc_combine_norm", &ipc_allreduce_hc_combine_norm);
    m.def("ipc_allreduce_hc_combine_norm_prepushed", &ipc_allreduce_hc_combine_norm_prepushed);
    m.def("ipc_allreduce_hc_combine", &ipc_allreduce_hc_combine);
    m.def("ipc_allreduce_hc_combine_prepushed", &ipc_allreduce_hc_combine_prepushed);
    m.def("get_prepush_ptrs", &get_prepush_ptrs);
    m.def("get_m1_hc_ptrs", &get_m1_hc_ptrs);
    m.def("get_sm_hc_ptrs", &get_sm_hc_ptrs);
    m.def("get_lmh_cand_ptrs", &get_lmh_cand_ptrs);
    m.def("ipc_allgather_2d", &ipc_allgather_2d);
    m.def("ipc_tp2_topk1_reduce", &ipc_tp2_topk1_reduce);
    m.def("ipc_tp2_topk_merge", &ipc_tp2_topk_merge);
    m.def("ipc_tp2_topk1_reduce_f32_into", &ipc_tp2_topk1_reduce_f32_into);
    m.def("ipc_tp2_dflash2_sync_scales", &ipc_tp2_dflash2_sync_scales);
    m.def("get_hc_tp2_ptrs", &get_hc_tp2_ptrs);
}
