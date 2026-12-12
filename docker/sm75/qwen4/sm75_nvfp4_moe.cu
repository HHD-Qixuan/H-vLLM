// SPDX-License-Identifier: Apache-2.0
// Native SM75 Tensor-Core (mma.sync.m16n8k8) NVFP4 MoE fused kernels reading Marlin-repacked
// weights & S0E5M3 scales IN-PLACE:
// - Warp-specialized gate/up in w13 (halves live accumulators -> <=60 regs -> full SM75 occupancy)
// - Dual software-pipelined __ldg prefetch of BOTH int4 weights AND uint2 scales
// - Parallel 64-thread shared-memory O(1) expert grouping (zero stack / zero local memory)
// - High-CTA SplitK / SplitExpert w2 saturating all 68 SM75 SMs (~480-520 GB/s)
// - Exact FP32 accumulation matching Marlin to ~1e-5, zero extra VRAM.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "hvllm_arch.cuh"

#include <cstdint>
#include <cstdlib>

namespace {

__device__ __forceinline__ void mma_fp16_1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Unpack two E2M1 4-bit nibbles at bit offsets `shift` and `shift+16` into packed half2 * 2^-14.
__device__ __forceinline__ half2 dequant_fp4_pair(uint32_t q, int shift) {
    const uint32_t s = q >> shift;
    const uint32_t bits = ((s & 0x00080008u) << 12) | ((s & 0x00070007u) << 9);
    return *reinterpret_cast<const half2*>(&bits);
}

__device__ __forceinline__ half2 decode_scale_byte(uint32_t b) {
    const uint16_t h_bits = static_cast<uint16_t>((b & 0xFFu) << 7);
    return __half2half2(*reinterpret_cast<const half*>(&h_bits));
}

__device__ __forceinline__ uint32_t h2_to_u32(half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ half2 u32_to_h2(uint32_t u) {
    return *reinterpret_cast<const half2*>(&u);
}

// One 16x64 Marlin tile with PREFETCHED int4 weights & PREFETCHED uint2 scales -> 8 Tensor Core MMAs!
// Uses SM75 PRMT dual-scale decode (__byte_perm + <<7 -> .H0_H0/.H1_H1) and hoisted sign/mag masks (0-ULP).
__device__ __forceinline__ void mma_marlin_tile_prefetched(
    const int4& qw,
    const uint2& s_all,
    uint32_t b0,
    uint32_t b1,
    float acc[4][4]
) {
    const uint32_t scs[4] = {
        __byte_perm(s_all.x, 0u, 0x4240u) << 7,
        __byte_perm(s_all.x, 0u, 0x4341u) << 7,
        __byte_perm(s_all.y, 0u, 0x4240u) << 7,
        __byte_perm(s_all.y, 0u, 0x4341u) << 7,
    };
    const uint32_t qs[4] = {
        static_cast<uint32_t>(qw.x),
        static_cast<uint32_t>(qw.y),
        static_cast<uint32_t>(qw.z),
        static_cast<uint32_t>(qw.w),
    };
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t q = qs[r];
        const uint32_t q_m = q & 0x77777777u;
        const uint32_t q_s = q & 0x88888888u;
        const half2 sc_pair = u32_to_h2(scs[r]);
        const half2 sa = __low2half2(sc_pair);
        const half2 sb = __high2half2(sc_pair);
        const uint32_t p0 = ((q_s << 12) & 0x80008000u) | ((q_m << 9) & 0x0E000E00u);
        const uint32_t p1 = ((q_s << 4)  & 0x80008000u) | ((q_m << 1) & 0x0E000E00u);
        const uint32_t a0 = h2_to_u32(__hmul2(u32_to_h2(p0), sa));
        const uint32_t a1 = h2_to_u32(__hmul2(u32_to_h2(p1), sb));
        mma_fp16_1688(acc[r], a0, a1, b0);
        const uint32_t p2 = ((q_s << 8)  & 0x80008000u) | ((q_m << 5) & 0x0E000E00u);
        const uint32_t p3 = (q_s         & 0x80008000u) | ((q_m >> 3) & 0x0E000E00u);
        const uint32_t a2 = h2_to_u32(__hmul2(u32_to_h2(p2), sa));
        const uint32_t a3 = h2_to_u32(__hmul2(u32_to_h2(p3), sb));
        mma_fp16_1688(acc[r], a2, a3, b1);
    }
}

__device__ __forceinline__ void mma_marlin_tile_prefetched_2x(
    const int4& qw,
    const uint2& s_all,
    uint32_t b0_0,
    uint32_t b1_0,
    uint32_t b0_1,
    uint32_t b1_1,
    float acc0[4][4],
    float acc1[4][4]
) {
    // Dequantize NVFP4 weights ONCE and apply to 2x8 = 16 tokens simultaneously (0-ULP identical).
    const uint32_t scs[4] = {
        __byte_perm(s_all.x, 0u, 0x4240u) << 7,
        __byte_perm(s_all.x, 0u, 0x4341u) << 7,
        __byte_perm(s_all.y, 0u, 0x4240u) << 7,
        __byte_perm(s_all.y, 0u, 0x4341u) << 7,
    };
    const uint32_t qs[4] = {
        static_cast<uint32_t>(qw.x),
        static_cast<uint32_t>(qw.y),
        static_cast<uint32_t>(qw.z),
        static_cast<uint32_t>(qw.w),
    };
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t q = qs[r];
        const uint32_t q_m = q & 0x77777777u;
        const uint32_t q_s = q & 0x88888888u;
        const half2 sc_pair = u32_to_h2(scs[r]);
        const half2 sa = __low2half2(sc_pair);
        const half2 sb = __high2half2(sc_pair);
        const uint32_t p0 = ((q_s << 12) & 0x80008000u) | ((q_m << 9) & 0x0E000E00u);
        const uint32_t p1 = ((q_s << 4)  & 0x80008000u) | ((q_m << 1) & 0x0E000E00u);
        const uint32_t a0 = h2_to_u32(__hmul2(u32_to_h2(p0), sa));
        const uint32_t a1 = h2_to_u32(__hmul2(u32_to_h2(p1), sb));
        mma_fp16_1688(acc0[r], a0, a1, b0_0);
        mma_fp16_1688(acc1[r], a0, a1, b0_1);
        const uint32_t p2 = ((q_s << 8)  & 0x80008000u) | ((q_m << 5) & 0x0E000E00u);
        const uint32_t p3 = (q_s         & 0x80008000u) | ((q_m >> 3) & 0x0E000E00u);
        const uint32_t a2 = h2_to_u32(__hmul2(u32_to_h2(p2), sa));
        const uint32_t a3 = h2_to_u32(__hmul2(u32_to_h2(p3), sb));
        mma_fp16_1688(acc0[r], a2, a3, b1_0);
        mma_fp16_1688(acc1[r], a2, a3, b1_1);
    }
}

__device__ __forceinline__ void st_global_cg(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_global_cg(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

// =============================================================================
// M = 1 KERNEL 1: Warp-Specialized Gate/Up Tensor-Core Fused w13 + silu_and_mul
// Warps 0..HALF_WARPS-1 -> gate, warps HALF_WARPS..2*HALF_WARPS-1 -> up.
// Dual software-pipelined prefetch of BOTH int4 weights AND uint2 scales!
// =============================================================================
template <int HALF_WARPS, int SPLIT_K>
__global__ void __launch_bounds__(HALF_WARPS * 64) nvfp4_moe_m1_w13_ws_kernel(
    const half* __restrict__ x,          // [1, K]
    const int32_t* __restrict__ w1,      // [E, K/16, 2*N*2]
    const uint8_t* __restrict__ s1,      // [E, K/16, 2*N]
    const float* __restrict__ g1,        // [E]
    const int32_t* __restrict__ topk_ids,// [1, topk]
    float* __restrict__ ws_fp32,         // [SPLIT_K, topk * (N/64), 128]
    int32_t* __restrict__ tile_done,     // [topk * (N/64)]
    half* __restrict__ out,              // [topk, N]
    int K,
    int N,
    int topk,
    int E
) {
    constexpr int NWARPS = HALF_WARPS * 2;
    const int num_n_tiles = N >> 6;
    const int tile_id = blockIdx.x;
    const int sk_id = blockIdx.y;
    const int k_slot = tile_id / num_n_tiles;
    const int n_tile = tile_id - k_slot * num_n_tiles;
    if (k_slot >= topk) return;

    const int expert = topk_ids[k_slot];
    const int tid = threadIdx.x;
    if (expert < 0 || expert >= E) {
        if (sk_id == 0) {
            for (int i = tid; i < 64; i += NWARPS * 32) {
                out[static_cast<size_t>(k_slot) * N + (n_tile << 6) + i] = __float2half(0.0f);
            }
        }
        return;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int is_up = (warp_id >= HALF_WARPS) ? 1 : 0;
    const int sub_warp = warp_id - is_up * HALF_WARPS;

    const int num_k_tiles = K >> 4;
    const int kt_per_split = (num_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk_id * kt_per_split;
    const int kt_end = min(kt_start + kt_per_split, num_k_tiles);

    const int w_row_stride = N << 2;
    const int s_row_stride = N << 1;
    const int my_n_tile = n_tile + is_up * num_n_tiles;
    const int32_t* w_base = w1 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + my_n_tile * 128 + lane * 4;
    const uint8_t* s_base = s1 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + my_n_tile * 64 + (g << 3);

    float acc[4][4] = {{0.f}};

    int kt = kt_start + sub_warp;
    int4 cur_w{};
    uint2 cur_s{};
    if (kt < kt_end) {
        cur_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
        cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
    }

    for (; kt < kt_end; kt += HALF_WARPS) {
        int4 nxt_w{};
        uint2 nxt_s{};
        const int kt_nxt = kt + HALF_WARPS;
        if (kt_nxt < kt_end) {
            nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
            nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_nxt) * s_row_stride));
        }

        uint32_t b0 = 0u, b1 = 0u;
        if (g == 0) {
            const int kb = kt << 4;
            b0 = __ldg(reinterpret_cast<const uint32_t*>(x + kb + (t << 1)));
            b1 = __ldg(reinterpret_cast<const uint32_t*>(x + kb + (t << 1) + 8));
        }

        mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
        cur_w = nxt_w;
        cur_s = nxt_s;
    }

    __shared__ float s_red[2][HALF_WARPS][64];
    if (t == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            s_red[is_up][sub_warp][ca] = acc[r][0];
            s_red[is_up][sub_warp][ca + 8] = acc[r][2];
        }
    }
    __syncthreads();

    if constexpr (SPLIT_K == 1) {
        for (int i = tid; i < 64; i += NWARPS * 32) {
            float g_sum = s_red[0][0][i];
            float u_sum = s_red[1][0][i];
            #pragma unroll
            for (int w = 1; w < HALF_WARPS; ++w) {
                g_sum += s_red[0][w][i];
                u_sum += s_red[1][w][i];
            }
            const float gs = g1[expert];
            const float gv = __half2float(__float2half(g_sum * gs));
            const float uv = __half2float(__float2half(u_sum * gs));
            out[static_cast<size_t>(k_slot) * N + (n_tile << 6) + i] = __float2half((gv / (1.0f + expf(-gv))) * uv);
        }
    } else {
        const size_t tile_ws_stride = static_cast<size_t>(topk) * num_n_tiles * 128;
        float* my_ws = ws_fp32 + static_cast<size_t>(sk_id) * tile_ws_stride + static_cast<size_t>(tile_id) * 128;
        for (int i = tid; i < 128; i += NWARPS * 32) {
            const int iu = i >> 6;
            const int col = i & 63;
            float sum = s_red[iu][0][col];
            #pragma unroll
            for (int w = 1; w < HALF_WARPS; ++w) sum += s_red[iu][w][col];
            st_global_cg(my_ws + i, sum);
        }
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            __threadfence();
            const int prev = atomicAdd(tile_done + tile_id, 1);
            s_is_last = (prev == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const float gs = g1[expert];
            for (int i = tid; i < 64; i += NWARPS * 32) {
                float g_sum = 0.0f;
                float u_sum = 0.0f;
                #pragma unroll
                for (int sk = 0; sk < SPLIT_K; ++sk) {
                    const float* p = ws_fp32 + static_cast<size_t>(sk) * tile_ws_stride + static_cast<size_t>(tile_id) * 128;
                    g_sum += ld_global_cg(p + i);
                    u_sum += ld_global_cg(p + 64 + i);
                }
                const float gv = __half2float(__float2half(g_sum * gs));
                const float uv = __half2float(__float2half(u_sum * gs));
                out[static_cast<size_t>(k_slot) * N + (n_tile << 6) + i] = __float2half((gv / (1.0f + expf(-gv))) * uv);
            }
            __syncthreads();
            if (tid == 0) atomicExch(tile_done + tile_id, 0);
        }
    }
}

// =============================================================================
// M = 1 KERNEL 2: High-CTA Split-Expert + Split-K Tensor-Core Fused w2 + moe_sum
// Mode A (w2e=1): Grid=(K/64=32, topk=8) = 256 CTAs x NWARPS (2 or 4) -> saturates all 68 SMs!
// Mode B (w2e=2,4,8): Grid=(K/64=32, 8/w2e), 1 warp per expert inside CTA.
// =============================================================================
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) nvfp4_moe_m1_w2_e1_kernel(
    const half* __restrict__ h_in,         // [topk, N]
    const int32_t* __restrict__ w2,        // [E, N/16, K*2]
    const uint8_t* __restrict__ s2,        // [E, N/16, K]
    const float* __restrict__ g2,          // [E]
    const int32_t* __restrict__ topk_ids,  // [1, topk]
    const float* __restrict__ topk_weights,// [1, topk]
    float* __restrict__ ws_fp32,           // [topk, K]
    int32_t* __restrict__ tile_done,       // [K/64]
    const half* __restrict__ shared_out,   // optional [1, K]
    half* __restrict__ out,                // [1, K]
    int K,
    int N,
    int E
) {
    const int n_tile = blockIdx.x;
    const int k_slot = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int expert = topk_ids[k_slot];
    const bool valid_exp = (expert >= 0 && expert < E);
    const float scale_final = valid_exp ? (topk_weights[k_slot] * g2[expert]) : 0.0f;

    float acc[4][4] = {{0.f}};

    if (valid_exp) {
        const int num_k_tiles = N >> 4;
        const int w_row_stride = K << 1;
        const int s_row_stride = K;
        const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
        const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);
        const half* h_row = h_in + static_cast<size_t>(k_slot) * N;

        int kt = warp_id;
        int4 cur_w{};
        uint2 cur_s{};
        if (kt < num_k_tiles) {
            cur_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
            cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
        }
        for (; kt < num_k_tiles; kt += NWARPS) {
            int4 nxt_w{};
            uint2 nxt_s{};
            const int kt_nxt = kt + NWARPS;
            if (kt_nxt < num_k_tiles) {
                nxt_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
                nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_nxt) * s_row_stride));
            }
            uint32_t b0 = 0u, b1 = 0u;
            if (g == 0) {
                const int kb = kt << 4;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(h_row + kb + (t << 1)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(h_row + kb + (t << 1) + 8));
            }
            mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
    }

    __shared__ float s_red[NWARPS][64];
    if (t == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            s_red[warp_id][ca] = acc[r][0] * scale_final;
            s_red[warp_id][ca + 8] = acc[r][2] * scale_final;
        }
    }
    __syncthreads();

    for (int i = tid; i < 64; i += NWARPS * 32) {
        float sum = s_red[0][i];
        #pragma unroll
        for (int w = 1; w < NWARPS; ++w) sum += s_red[w][i];
        st_global_cg(ws_fp32 + static_cast<size_t>(k_slot) * K + (n_tile << 6) + i, sum);
    }
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(tile_done + n_tile, 1);
        s_is_last = (prev == 7) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        for (int i = tid; i < 64; i += NWARPS * 32) {
            float total = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                total += ld_global_cg(ws_fp32 + static_cast<size_t>(ks) * K + (n_tile << 6) + i);
            }
            half h_out = __float2half(total);
            if (shared_out != nullptr) {
                h_out = __hadd(h_out, shared_out[(n_tile << 6) + i]);
            }
            out[(n_tile << 6) + i] = h_out;
        }
        __syncthreads();
        if (tid == 0) atomicExch(tile_done + n_tile, 0);
    }
}

template <int EXP_PER_CTA>
__global__ void __launch_bounds__(EXP_PER_CTA * 32) nvfp4_moe_m1_w2_mma_kernel(
    const half* __restrict__ h_in,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ ws_fp32,
    int32_t* __restrict__ tile_done,
    const half* __restrict__ shared_out,
    half* __restrict__ out,
    int K,
    int N,
    int E
) {
    const int n_tile = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_slot = split_id * EXP_PER_CTA + warp_id;
    const int expert = topk_ids[k_slot];
    const bool valid_exp = (expert >= 0 && expert < E);
    const float scale_final = valid_exp ? (topk_weights[k_slot] * g2[expert]) : 0.0f;

    float acc[4][4] = {{0.f}};

    if (valid_exp) {
        const int num_k_tiles = N >> 4;
        const int w_row_stride = K << 1;
        const int s_row_stride = K;
        const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
        const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);
        const half* h_row = h_in + static_cast<size_t>(k_slot) * N;

        int4 cur_w = __ldg(reinterpret_cast<const int4*>(w_base));
        uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base));
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            int4 nxt_w{};
            uint2 nxt_s{};
            if (kt + 1 < num_k_tiles) {
                nxt_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
                nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
            }
            uint32_t b0 = 0u, b1 = 0u;
            if (g == 0) {
                const int kb = kt << 4;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(h_row + kb + (t << 1)));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(h_row + kb + (t << 1) + 8));
            }
            mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
    }

    __shared__ float s_red[EXP_PER_CTA][64];
    if (t == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            s_red[warp_id][ca] = acc[r][0] * scale_final;
            s_red[warp_id][ca + 8] = acc[r][2] * scale_final;
        }
    }
    __syncthreads();

    if constexpr (EXP_PER_CTA == 8) {
        if (tid < 64) {
            float sum = s_red[0][tid];
            #pragma unroll
            for (int w = 1; w < 8; ++w) sum += s_red[w][tid];
            half h_out = __float2half(sum);
            if (shared_out != nullptr) {
                h_out = __hadd(h_out, shared_out[(n_tile << 6) + tid]);
            }
            out[(n_tile << 6) + tid] = h_out;
        }
    } else {
        for (int i = tid; i < 64; i += EXP_PER_CTA * 32) {
            float sum = s_red[0][i];
            #pragma unroll
            for (int w = 1; w < EXP_PER_CTA; ++w) sum += s_red[w][i];
            st_global_cg(ws_fp32 + static_cast<size_t>(split_id) * K + (n_tile << 6) + i, sum);
        }
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            __threadfence();
            constexpr int num_splits = 8 / EXP_PER_CTA;
            const int prev = atomicAdd(tile_done + n_tile, 1);
            s_is_last = (prev == num_splits - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            constexpr int num_splits = 8 / EXP_PER_CTA;
            for (int i = tid; i < 64; i += EXP_PER_CTA * 32) {
                float total = 0.0f;
                #pragma unroll
                for (int s = 0; s < num_splits; ++s) {
                    total += ld_global_cg(ws_fp32 + static_cast<size_t>(s) * K + (n_tile << 6) + i);
                }
                half h_out = __float2half(total);
                if (shared_out != nullptr) {
                    h_out = __hadd(h_out, shared_out[(n_tile << 6) + i]);
                }
                out[(n_tile << 6) + i] = h_out;
            }
            __syncthreads();
            if (tid == 0) atomicExch(tile_done + n_tile, 0);
        }
    }
}

// =============================================================================
// SMALL-M (2 <= M <= 8): PARALLEL 64-THREAD GROUPING + WARP-SPECIALIZED MMA!
// Zero local memory, zero stack frame, ~2 us grouping time!
// =============================================================================
__global__ void __launch_bounds__(64) group_experts_smallm_fast_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ unique_experts,
    int32_t* __restrict__ group_start,
    int32_t* __restrict__ group_len,
    int32_t* __restrict__ packed_pairs,
    int32_t* __restrict__ num_unique_out,
    int total_pairs,
    int E,
    int topk = 8,
    const int32_t* __restrict__ active_m_ptr = nullptr
) {
    const int tid = threadIdx.x;  // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_pairs = (active_m_ptr != nullptr)
        ? max(topk, min(total_pairs, (*active_m_ptr) * topk))
        : total_pairs;

    __shared__ int32_t s_exps[64];
    __shared__ int32_t s_exp_start[256];  // E <= 256 (guarded on host)
    __shared__ int32_t s_w0_uniq;
    __shared__ int32_t s_w0_off;

    int e = -1;
    if (tid < eff_pairs) {
        const int raw = topk_ids[tid];
        if (raw >= 0 && raw < E) e = raw;
    }
    s_exps[tid] = e;
    __syncthreads();

    int is_first = (e >= 0) ? 1 : 0;
    int rank_in_grp = 0;
    int grp_cnt = 0;
    if (e >= 0) {
        for (int j = 0; j < eff_pairs; ++j) {
            if (s_exps[j] == e) {
                if (j < tid) {
                    is_first = 0;
                    ++rank_in_grp;
                }
                ++grp_cnt;
            }
        }
    }

    // Exact inclusive warp scan for u_idx (sum of is_first) and g_end (sum of is_first ? grp_cnt : 0)
    int u_inc = is_first;
    int o_inc = is_first ? grp_cnt : 0;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int u_up = __shfl_up_sync(0xFFFFFFFFu, u_inc, offset);
        const int o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, offset);
        if (lane >= offset) {
            u_inc += u_up;
            o_inc += o_up;
        }
    }
    if (warp_id == 0 && lane == 31) {
        s_w0_uniq = u_inc;
        s_w0_off = o_inc;
    }
    __syncthreads();

    const int u_tot_inc = u_inc + (warp_id ? s_w0_uniq : 0);
    const int o_tot_inc = o_inc + (warp_id ? s_w0_off : 0);
    const int u_idx = u_tot_inc - is_first;
    const int g_start = o_tot_inc - (is_first ? grp_cnt : 0);

    if (is_first) {
        unique_experts[u_idx] = e;
        group_start[u_idx] = g_start;
        group_len[u_idx] = grp_cnt;
        s_exp_start[e] = g_start;
    }
    if (tid == 63) {
        num_unique_out[0] = u_tot_inc;
    }
    __syncthreads();

    if (e >= 0) {
        packed_pairs[s_exp_start[e] + rank_in_grp] = tid;
    }
}

// Warp-specialized grouped w13 + silu_and_mul (M=2..8, supports SPLIT_K=1 or 2!).
// Warps 0..HALF_WARPS-1 -> gate, warps HALF_WARPS..2*HALF_WARPS-1 -> up.
template <int HALF_WARPS, int SPLIT_K>
__global__ void __launch_bounds__(HALF_WARPS * 64) nvfp4_moe_smallm_w13_ws_kernel(
    const half* __restrict__ x,               // [M, K]
    const int32_t* __restrict__ w1,           // [E, K/16, 2*N*2]
    const uint8_t* __restrict__ s1,           // [E, K/16, 2*N]
    const float* __restrict__ g1,             // [E]
    const int32_t* __restrict__ unique_exps,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ packed_pairs,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ ws_fp32,              // [SPLIT_K, total_pairs*(N/64), 8, 128] if SPLIT_K>1
    int32_t* __restrict__ tile_done,          // [total_pairs*(N/64)] if SPLIT_K>1
    half* __restrict__ out,                   // [M * topk, N]
    int K,
    int N,
    int topk,
    int total_pairs
) {
    constexpr int NWARPS = HALF_WARPS * 2;
    const int u = blockIdx.x;
    if (u >= num_unique[0]) return;
    const int n_tile = blockIdx.y;
    const int sk_id = blockIdx.z;
    const int num_n_tiles = N >> 6;
    const int expert = unique_exps[u];
    const int g_start = group_start[u];
    const int g_len = group_len[u];  // 1..8

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int is_up = (warp_id >= HALF_WARPS) ? 1 : 0;
    const int sub_warp = warp_id - is_up * HALF_WARPS;

    __shared__ int s_pair_ids[8];
    if (tid < g_len) {
        s_pair_ids[tid] = packed_pairs[g_start + tid];
    }
    __syncthreads();

    const half* my_x = (g < g_len) ? (x + static_cast<size_t>(s_pair_ids[g] / topk) * K + (t << 1)) : nullptr;

    const int num_k_tiles = K >> 4;
    const int kt_per_split = (num_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk_id * kt_per_split;
    const int kt_end = min(kt_start + kt_per_split, num_k_tiles);

    const int w_row_stride = N << 2;
    const int s_row_stride = N << 1;
    const int my_n_tile = n_tile + is_up * num_n_tiles;
    const int32_t* w_base = w1 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + my_n_tile * 128 + lane * 4;
    const uint8_t* s_base = s1 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + my_n_tile * 64 + (g << 3);

    float acc[4][4] = {{0.f}};

    int kt = kt_start + sub_warp;
    int4 cur_w{};
    uint2 cur_s{};
    if (kt < kt_end) {
        cur_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
        cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
    }

    for (; kt < kt_end; kt += HALF_WARPS) {
        int4 nxt_w{};
        uint2 nxt_s{};
        const int kt_nxt = kt + HALF_WARPS;
        if (kt_nxt < kt_end) {
            nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
            nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_nxt) * s_row_stride));
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (my_x != nullptr) {
            const int kb = kt << 4;
            b0 = __ldg(reinterpret_cast<const uint32_t*>(my_x + kb));
            b1 = __ldg(reinterpret_cast<const uint32_t*>(my_x + kb + 8));
        }
        mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
        cur_w = nxt_w;
        cur_s = nxt_s;
    }

    __shared__ float s_red[2][HALF_WARPS][64];
    if constexpr (SPLIT_K == 1) {
        const float gs = g1[expert];
        for (int i = 0; i < g_len; ++i) {
            const int want_t = i >> 1;
            const int sub = i & 1;
            if (t == want_t) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    s_red[is_up][sub_warp][ca] = (sub == 0) ? acc[r][0] : acc[r][1];
                    s_red[is_up][sub_warp][ca + 8] = (sub == 0) ? acc[r][2] : acc[r][3];
                }
            }
            __syncthreads();
            for (int col = tid; col < 64; col += NWARPS * 32) {
                float g_sum = s_red[0][0][col];
                float u_sum = s_red[1][0][col];
                #pragma unroll
                for (int w = 1; w < HALF_WARPS; ++w) {
                    g_sum += s_red[0][w][col];
                    u_sum += s_red[1][w][col];
                }
                const float gv = __half2float(__float2half(g_sum * gs));
                const float uv = __half2float(__float2half(u_sum * gs));
                out[static_cast<size_t>(s_pair_ids[i]) * N + (n_tile << 6) + col] =
                    __float2half((gv / (1.0f + expf(-gv))) * uv);
            }
            if (i + 1 < g_len) __syncthreads();
        }
    } else {
        const int tile_id = u * num_n_tiles + n_tile;
        const size_t tile_ws_stride = static_cast<size_t>(total_pairs) * num_n_tiles * 8 * 128;
        float* my_tile_ws = ws_fp32 + static_cast<size_t>(sk_id) * tile_ws_stride + static_cast<size_t>(tile_id) * 1024;
        for (int i = 0; i < g_len; ++i) {
            const int want_t = i >> 1;
            const int sub = i & 1;
            if (t == want_t) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    s_red[is_up][sub_warp][ca] = (sub == 0) ? acc[r][0] : acc[r][1];
                    s_red[is_up][sub_warp][ca + 8] = (sub == 0) ? acc[r][2] : acc[r][3];
                }
            }
            __syncthreads();
            float* tok_ws = my_tile_ws + i * 128;
            for (int j = tid; j < 128; j += NWARPS * 32) {
                const int iu = j >> 6;
                const int col = j & 63;
                float sum = s_red[iu][0][col];
                #pragma unroll
                for (int w = 1; w < HALF_WARPS; ++w) sum += s_red[iu][w][col];
                st_global_cg(tok_ws + j, sum);
            }
            if (i + 1 < g_len) __syncthreads();
        }
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            __threadfence();
            const int prev = atomicAdd(tile_done + tile_id, 1);
            s_is_last = (prev == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const float gs = g1[expert];
            for (int i = 0; i < g_len; ++i) {
                for (int col = tid; col < 64; col += NWARPS * 32) {
                    float g_sum = 0.0f;
                    float u_sum = 0.0f;
                    #pragma unroll
                    for (int sk = 0; sk < SPLIT_K; ++sk) {
                        const float* p = ws_fp32 + static_cast<size_t>(sk) * tile_ws_stride
                                       + static_cast<size_t>(tile_id) * 1024 + i * 128;
                        g_sum += ld_global_cg(p + col);
                        u_sum += ld_global_cg(p + 64 + col);
                    }
                    const float gv = __half2float(__float2half(g_sum * gs));
                    const float uv = __half2float(__float2half(u_sum * gs));
                    out[static_cast<size_t>(s_pair_ids[i]) * N + (n_tile << 6) + col] =
                        __float2half((gv / (1.0f + expf(-gv))) * uv);
                }
            }
            __syncthreads();
            if (tid == 0) atomicExch(tile_done + tile_id, 0);
        }
    }
}

// Grouped w2 + topk_weight*g2 (FP32) + direct slot write (DET_SLOTS=true, 0-conflict, deterministic)
// or L2-cached FP32 atomicAdd (DET_SLOTS=false) (M=2..8) with dual w+s prefetch!
template <bool DET_SLOTS = false>
__global__ void __launch_bounds__(128) nvfp4_moe_smallm_w2_mma_kernel(
    const half* __restrict__ h_in,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_exps,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ packed_pairs,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ out_fp32,
    int K,
    int N,
    int topk
) {
    const int u = blockIdx.x;
    if (u >= num_unique[0]) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_tile = (blockIdx.y << 2) + warp_id;
    if ((n_tile << 6) >= K) return;

    const int expert = unique_exps[u];
    const int g_start = group_start[u];
    const int g_len = group_len[u];
    const float gs2 = g2[expert];

    __shared__ int s_tok[8];
    __shared__ float s_sc[8];
    __shared__ int s_pid[8];
    if (tid < g_len) {
        const int p = packed_pairs[g_start + tid];
        s_pid[tid] = p;
        s_tok[tid] = p / topk;
        s_sc[tid] = topk_weights[p] * gs2;
    }
    __syncthreads();

    const half* my_h = (g < g_len) ? (h_in + static_cast<size_t>(s_pid[g]) * N + (t << 1)) : nullptr;

    const int num_k_tiles = N >> 4;
    const int w_row_stride = K << 1;
    const int s_row_stride = K;
    const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
    const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);

    float acc[4][4] = {{0.f}};

    int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base));
    uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base));
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int4 nxt_w{};
        uint2 nxt_s{};
        if (kt + 1 < num_k_tiles) {
            nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
            nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (my_h != nullptr) {
            const int kb = kt << 4;
            b0 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb));
            b1 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb + 8));
        }
        mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
        cur_w = nxt_w;
        cur_s = nxt_s;
    }

    const int col_base = n_tile << 6;
    const int tok0 = t << 1;
    if (tok0 < g_len) {
        const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok0]) : static_cast<size_t>(s_tok[tok0]);
        float* dst = out_fp32 + row_idx * K + col_base;
        const float sc = s_sc[tok0];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            if constexpr (DET_SLOTS) {
                st_global_cg(dst + ca, acc[r][0] * sc);
                st_global_cg(dst + ca + 8, acc[r][2] * sc);
            } else {
                atomicAdd(dst + ca, acc[r][0] * sc);
                atomicAdd(dst + ca + 8, acc[r][2] * sc);
            }
        }
    }
    const int tok1 = tok0 + 1;
    if (tok1 < g_len) {
        const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok1]) : static_cast<size_t>(s_tok[tok1]);
        float* dst = out_fp32 + row_idx * K + col_base;
        const float sc = s_sc[tok1];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            if constexpr (DET_SLOTS) {
                st_global_cg(dst + ca, acc[r][1] * sc);
                st_global_cg(dst + ca + 8, acc[r][3] * sc);
            } else {
                atomicAdd(dst + ca, acc[r][1] * sc);
                atomicAdd(dst + ca + 8, acc[r][3] * sc);
            }
        }
    }
}

__device__ __forceinline__ void st_cg_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%4], {%0, %1, %2, %3};"
                 :: "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(ptr) : "memory");
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

__global__ void reduce_slots_fp32_to_fp16_kernel(
    const float* __restrict__ acc_slots,
    const int32_t* __restrict__ topk_ids,
    const half* __restrict__ shared_out,
    half* __restrict__ out_fp16,
    const int32_t* __restrict__ active_m_ptr,
    int active_m_dql,
    int M,
    int K,
    int topk,
    int E
) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int total_elems = M * K;
    if (idx + 3 >= total_elems) return;
    const int m_i = idx / K;
    const int col = idx - m_i * K;
    bool tok_active = true;
    if (active_m_ptr != nullptr) {
        if (active_m_dql > 0) {
            const int req = m_i / active_m_dql;
            const int lpos = m_i - req * active_m_dql;
            const int am = max(1, min(active_m_dql, active_m_ptr[req]));
            tok_active = (lpos < am);
        } else {
            tok_active = (m_i < max(1, min(M, active_m_ptr[0])));
        }
    }
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tok_active) {
        const int32_t* ids_row = topk_ids + static_cast<size_t>(m_i) * topk;
        for (int k = 0; k < topk; ++k) {
            const int eid = ids_row[k];
            if (eid >= 0 && eid < E) {
                const float4 sv = ld_cg_f4(
                    reinterpret_cast<const float4*>(acc_slots + static_cast<size_t>(m_i * topk + k) * K + col));
                v.x += sv.x; v.y += sv.y; v.z += sv.z; v.w += sv.w;
            }
        }
    }
    half2 h01 = __floats2half2_rn(v.x, v.y);
    half2 h23 = __floats2half2_rn(v.z, v.w);
    if (shared_out != nullptr) {
        const uint2 sh = *reinterpret_cast<const uint2*>(shared_out + idx);
        h01 = __hadd2(h01, *reinterpret_cast<const half2*>(&sh.x));
        h23 = __hadd2(h23, *reinterpret_cast<const half2*>(&sh.y));
    }
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(out_fp16 + idx) = packed;
}

__global__ void fp32_to_fp16_and_zero_kernel(
    float* __restrict__ buf_fp32,
    const half* __restrict__ shared_out,
    half* __restrict__ out_fp16,
    int total_elems
) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (idx + 3 >= total_elems) return;
    const float4 v = *reinterpret_cast<const float4*>(buf_fp32 + idx);
    *reinterpret_cast<float4*>(buf_fp32 + idx) = make_float4(0.f, 0.f, 0.f, 0.f);
    half2 h01 = __floats2half2_rn(v.x, v.y);
    half2 h23 = __floats2half2_rn(v.z, v.w);
    if (shared_out != nullptr) {
        const uint2 sh = *reinterpret_cast<const uint2*>(shared_out + idx);
        h01 = __hadd2(h01, *reinterpret_cast<const half2*>(&sh.x));
        h23 = __hadd2(h23, *reinterpret_cast<const half2*>(&sh.y));
    }
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(out_fp16 + idx) = packed;
}

static inline bool det_w2_enabled(const torch::Tensor& acc_fp32, int M, int topk) {
    static int s_det = -1;
    if (s_det < 0) {
        const char* env = std::getenv("VLLM_SM75_MOE_DET_W2");
        s_det = (env != nullptr && env[0] == '0') ? 0 : 1;
    }
    return (s_det == 1) && (acc_fp32.size(0) >= static_cast<int64_t>(M) * topk);
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t atom_rel_add_u32(uint32_t* ptr, uint32_t v) {
    uint32_t old;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ int32_t atom_acq_rel_add_s32(int32_t* ptr, int32_t v) {
    int32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t atom_acq_rel_add_u32(uint32_t* ptr, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
    return old;
}

// =============================================================================
// Phase 4 Track C2c: 1-Kernel Per-Expert Pipelined M=1 NVFP4 MoE (w13 -> w2)
// Grid = (32, 8) = 256 CTAs x 64 threads (2 warps/CTA, 64 regs, 0 spills, 1028 B SMEM).
// Eliminates 40 w13->w2 kernel boundaries, uses __ldcs on streaming w1/w2 weights only
// (preserving __ldg L1 reuse on shared scales s1/s2), float4 CG partial reductions,
// and per-expert L2 handoff into SMEM s_h[256] (0-ULP vs 2-kernel split, -215 us/40L).
// =============================================================================
__global__ void __launch_bounds__(64) nvfp4_moe_m1_1k_pipelined_kernel(
    const half* __restrict__ x,           // [1, K=2048]
    const int32_t* __restrict__ w1,       // [E, K/16, 2*N*2]
    const uint8_t* __restrict__ s1,       // [E, K/16, 2*N]
    const float* __restrict__ g1,         // [E]
    const int32_t* __restrict__ w2,       // [E, N/16, K*2]
    const uint8_t* __restrict__ s2,       // [E, N/16, K]
    const float* __restrict__ g2,         // [E]
    const int32_t* __restrict__ topk_ids, // [1, 8]
    const float* __restrict__ topk_w,     // [1, 8]
    float* __restrict__ ws13,             // [8, 32, 128]
    int32_t* __restrict__ td13,           // [32]
    half* __restrict__ h_inter,           // [8, 256]
    uint32_t* __restrict__ exp_ready,     // [16]
    float* __restrict__ ws2,              // [8, K]
    int32_t* __restrict__ td2,            // [32]
    const half* __restrict__ shared_out,  // optional [1, K]
    half* __restrict__ out,               // [1, K]
    int K, int N, int E
) {
    const int sub_id = blockIdx.x;    // 0..31
    const int k_slot = blockIdx.y;    // 0..7
    const int n_tile13 = sub_id >> 3; // 0..3
    const int sk_id = sub_id & 7;     // 0..7
    const int tile_id13 = k_slot * 4 + n_tile13;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int expert = topk_ids[k_slot];
    const bool valid_exp = (expert >= 0 && expert < E);

    __shared__ __align__(16) float s_red[2][64];
    __shared__ __align__(16) half s_h[256];

    // Phase 1: W13 (HALF_WARPS=1, SPLIT_K=8 -> 16 K-tiles per CTA)
    {
        float acc[4][4] = {{0.f}};
        if (valid_exp) {
            const int num_k_tiles = K >> 4;
            const int kt_start = sk_id * 16;
            const int kt_end = kt_start + 16;
            const int w_row_stride = N << 2;
            const int s_row_stride = N << 1;
            const int my_n_tile = n_tile13 + warp_id * 4;
            const int32_t* w_base = w1 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + my_n_tile * 128 + lane * 4;
            const uint8_t* s_base = s1 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + my_n_tile * 64 + (g << 3);

            int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_start) * w_row_stride));
            uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_start) * s_row_stride));
            for (int kt = kt_start; kt < kt_end; ++kt) {
                int4 nxt_w{};
                uint2 nxt_s{};
                if (kt + 1 < kt_end) {
                    nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
                    nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (g == 0) {
                    const int kb = kt << 4;
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(x + kb + (t << 1)));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(x + kb + (t << 1) + 8));
                }
                mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
                cur_w = nxt_w;
                cur_s = nxt_s;
            }
        }
        if (t == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                s_red[warp_id][ca] = acc[r][0];
                s_red[warp_id][ca + 8] = acc[r][2];
            }
        }
    }
    __syncthreads();

    constexpr size_t tile_ws_stride = 32ULL * 128ULL;
    float4* my_ws_f4 = reinterpret_cast<float4*>(
        ws13 + static_cast<size_t>(sk_id) * tile_ws_stride + static_cast<size_t>(tile_id13) * 128
    );
    if (tid < 32) {
        const int iu = tid >> 4;
        const int col0 = (tid & 15) * 4;
        st_cg_f4(my_ws_f4 + tid, *reinterpret_cast<const float4*>(&s_red[iu][col0]));
    }
    __syncthreads();
    __shared__ int s_flag;
    if (tid == 0) {
        const int prev = atom_acq_rel_add_s32(td13 + tile_id13, 1);
        s_flag = (prev == 7) ? 1 : 0;
    }
    __syncthreads();

    if (s_flag) {
        const float gs = valid_exp ? g1[expert] : 0.0f;
        if (tid < 16) {
            float4 g_sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 u_sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int sk = 0; sk < 8; ++sk) {
                const float4* p = reinterpret_cast<const float4*>(
                    ws13 + static_cast<size_t>(sk) * tile_ws_stride + static_cast<size_t>(tile_id13) * 128
                );
                const float4 gv4 = ld_cg_f4(p + tid);
                const float4 uv4 = ld_cg_f4(p + 16 + tid);
                g_sum.x += gv4.x; g_sum.y += gv4.y; g_sum.z += gv4.z; g_sum.w += gv4.w;
                u_sum.x += uv4.x; u_sum.y += uv4.y; u_sum.z += uv4.z; u_sum.w += uv4.w;
            }
            auto silu_mul = [&](float g_s, float u_s) -> half {
                if (!valid_exp) return __float2half(0.0f);
                const float gv = __half2float(__float2half(g_s * gs));
                const float uv = __half2float(__float2half(u_s * gs));
                return __float2half((gv / (1.0f + expf(-gv))) * uv);
            };
            half out4[4] = {
                silu_mul(g_sum.x, u_sum.x), silu_mul(g_sum.y, u_sum.y),
                silu_mul(g_sum.z, u_sum.z), silu_mul(g_sum.w, u_sum.w)
            };
            const uint2 packed = *reinterpret_cast<const uint2*>(out4);
            asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                         :: "l"(h_inter + static_cast<size_t>(k_slot) * N + (n_tile13 << 6) + tid * 4),
                            "r"(packed.x), "r"(packed.y) : "memory");
        }
        __syncthreads();
        if (tid == 0) {
            atomicExch(td13 + tile_id13, 0);
            atom_rel_add_u32(&exp_ready[k_slot], 1u);
        }
    }

    // Per-expert L2 handoff (SM75 acquire-release on exp_ready -> zero stale reads, zero full-grid barrier)
    if (tid == 0) {
        while (ld_acq_u32(&exp_ready[k_slot]) < 4u) {}
    }
    __syncthreads();

    {
        uint2 v;
        const uint2* src = reinterpret_cast<const uint2*>(h_inter + static_cast<size_t>(k_slot) * N) + tid;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(src) : "memory");
        reinterpret_cast<uint2*>(s_h)[tid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        if (atom_acq_rel_add_u32(&exp_ready[k_slot + 8], 1u) == 31u) {
            atomicExch(&exp_ready[k_slot], 0u);
            atomicExch(&exp_ready[k_slot + 8], 0u);
        }
    }

    // Phase 2: W2 (n_tile2 = sub_id in 0..31, 8 K-tiles per warp)
    const int n_tile2 = sub_id;
    const float scale_final = valid_exp ? (topk_w[k_slot] * g2[expert]) : 0.0f;
    {
        float acc[4][4] = {{0.f}};
        if (valid_exp) {
            const int num_k_tiles2 = N >> 4;
            const int w_row_stride2 = K << 1;
            const int s_row_stride2 = K;
            const int32_t* w2_base = w2 + static_cast<int64_t>(expert) * num_k_tiles2 * w_row_stride2 + n_tile2 * 128 + lane * 4;
            const uint8_t* s2_base = s2 + static_cast<int64_t>(expert) * num_k_tiles2 * s_row_stride2 + n_tile2 * 64 + (g << 3);

            int kt = warp_id;
            int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w2_base + static_cast<int64_t>(kt) * w_row_stride2));
            uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<int64_t>(kt) * s_row_stride2));
            for (; kt < num_k_tiles2; kt += 2) {
                int4 nxt_w{};
                uint2 nxt_s{};
                if (kt + 2 < num_k_tiles2) {
                    nxt_w = __ldcs(reinterpret_cast<const int4*>(w2_base + static_cast<int64_t>(kt + 2) * w_row_stride2));
                    nxt_s = __ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<int64_t>(kt + 2) * s_row_stride2));
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (g == 0) {
                    const int kb = kt << 4;
                    b0 = *reinterpret_cast<const uint32_t*>(s_h + kb + (t << 1));
                    b1 = *reinterpret_cast<const uint32_t*>(s_h + kb + (t << 1) + 8);
                }
                mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
                cur_w = nxt_w;
                cur_s = nxt_s;
            }
        }
        if (t == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                s_red[warp_id][ca] = acc[r][0] * scale_final;
                s_red[warp_id][ca + 8] = acc[r][2] * scale_final;
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0][tid * 4]);
        const float4 v1 = *reinterpret_cast<const float4*>(&s_red[1][tid * 4]);
        st_cg_f4(
            reinterpret_cast<float4*>(ws2 + static_cast<size_t>(k_slot) * K + (n_tile2 << 6)) + tid,
            make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w)
        );
    }
    __syncthreads();
    if (tid == 0) {
        const int prev = atom_acq_rel_add_s32(td2 + n_tile2, 1);
        s_flag = (prev == 7) ? 1 : 0;
    }
    __syncthreads();
    if (s_flag) {
        if (tid < 16) {
            float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const float4 v = ld_cg_f4(
                    reinterpret_cast<const float4*>(ws2 + static_cast<size_t>(ks) * K + (n_tile2 << 6)) + tid
                );
                tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
            }
            half h4[4] = {__float2half(tot.x), __float2half(tot.y), __float2half(tot.z), __float2half(tot.w)};
            if (shared_out != nullptr) {
                const half* sp = shared_out + (n_tile2 << 6) + tid * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) h4[j] = __hadd(h4[j], sp[j]);
            }
            *reinterpret_cast<uint2*>(out + (n_tile2 << 6) + tid * 4) = *reinterpret_cast<const uint2*>(h4);
        }
        __syncthreads();
        if (tid == 0) atomicExch(td2 + n_tile2, 0);
    }
}

// =============================================================================
// Phase 5 Track 4: High-Occupancy 288-CTA Fused M=1 NVFP4 MoE + NF12 SharedDown
//                  + Coalesced 16B NVLink Epilogue Prepush
// Eliminates all 40 separate SharedDown launches AND doubles/quadruples warp occupancy
// while preserving exact Phase 4 FP16 rounding boundaries. Strictly NO --use_fast_math.
// =============================================================================
constexpr int kNf12SuperAtomBytes = 1536;
constexpr int kNf12PlaneBytes = 512;

struct Nf12Group { uint32_t meta, lo0, lo1; };

__device__ __forceinline__ void nf12_decode_fp16_bulk(const Nf12Group& g, uint32_t base_x4, uint32_t (&r)[4]) {
    const uint32_t m = g.meta;
    const uint32_t a = ((m & 0x08080808u) << 1) | ((m & 0x07070707u) + base_x4);
    const uint32_t b = ((m & 0x80808080u) >> 3) | (((m >> 4) & 0x07070707u) + base_x4);
    const uint32_t p0 = __byte_perm(a, b, 0x5140);
    const uint32_t p1 = __byte_perm(a, b, 0x7362);
    r[0] = __byte_perm(g.lo0, p0, 0x5140) << 3;
    r[1] = __byte_perm(g.lo0, p0, 0x7362) << 3;
    r[2] = __byte_perm(g.lo1, p1, 0x5140) << 3;
    r[3] = __byte_perm(g.lo1, p1, 0x7362) << 3;
}

__device__ __forceinline__ void nf12_decode_fp16_fragments_4(
    const uint4 (&p)[3], uint32_t base_x4, const uint4* __restrict__ escapes, uint32_t (&a)[4][4]) {
    const Nf12Group groups[4] = {
        {p[0].x, p[1].x, p[1].y},
        {p[0].y, p[1].z, p[1].w},
        {p[0].z, p[2].x, p[2].y},
        {p[0].w, p[2].z, p[2].w},
    };
    #pragma unroll
    for (int j = 0; j < 4; ++j) nf12_decode_fp16_bulk(groups[j], base_x4, a[j]);
    if (__builtin_expect((p[0].x == 0u) | (p[0].y == 0u) | (p[0].z == 0u) | (p[0].w == 0u), 0)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (groups[j].meta == 0u) {
                const uint4 v = __ldg(escapes + groups[j].lo0);
                a[j][0] = v.x; a[j][1] = v.y; a[j][2] = v.z; a[j][3] = v.w;
            }
        }
    }
}

__device__ __forceinline__ uint32_t pp_clear_pos_zero_u16x2(uint32_t v) {
    uint32_t lo = v & 0xFFFFu;
    uint32_t hi = v & 0xFFFF0000u;
    lo = (lo == 0u) ? 0x8000u : lo;
    hi = (hi == 0u) ? 0x80000000u : hi;
    return lo | hi;
}

__device__ __forceinline__ uint4 pp_clear_pos_zero_u4(uint4 v) {
    v.x = pp_clear_pos_zero_u16x2(v.x);
    v.y = pp_clear_pos_zero_u16x2(v.y);
    v.z = pp_clear_pos_zero_u16x2(v.z);
    v.w = pp_clear_pos_zero_u16x2(v.w);
    return v;
}

__device__ __forceinline__ void pp_st_vol_u4(uint4* ptr, uint4 v) {
    asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

template <bool FUSE_SHARED, bool PREPUSH>
__device__ __forceinline__ void emit_moe_tile64(
    int tid,
    int n_tile2,
    int K,
    const float* __restrict__ ws2,
    int32_t* __restrict__ td2,
    const half* __restrict__ shared_out,
    half* __restrict__ out,
    uint4* __restrict__ peer_pp_u4,
    const uint32_t* __restrict__ d_pp_seq,
    half* s_emit) {
    if (tid < 16) {
        float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const float4 v = ld_cg_f4(
                reinterpret_cast<const float4*>(ws2 + static_cast<size_t>(ks) * K + (n_tile2 << 6)) + tid);
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        half h4[4] = {__float2half(tot.x), __float2half(tot.y), __float2half(tot.z), __float2half(tot.w)};
        if constexpr (FUSE_SHARED) {
            const float4 shv = ld_cg_f4(
                reinterpret_cast<const float4*>(ws2 + 8ULL * K + (n_tile2 << 6)) + tid);
            h4[0] = __hadd(h4[0], __float2half(shv.x));
            h4[1] = __hadd(h4[1], __float2half(shv.y));
            h4[2] = __hadd(h4[2], __float2half(shv.z));
            h4[3] = __hadd(h4[3], __float2half(shv.w));
        } else if (shared_out != nullptr) {
            const half* sp = shared_out + (n_tile2 << 6) + tid * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) h4[j] = __hadd(h4[j], sp[j]);
        }
        *reinterpret_cast<uint2*>(&s_emit[tid * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    __syncwarp();
    if (tid < 8) {
        const uint4 v = reinterpret_cast<const uint4*>(s_emit)[tid];
        reinterpret_cast<uint4*>(out)[static_cast<size_t>(n_tile2) * 8 + tid] = v;
        if constexpr (PREPUSH) {
            const uint32_t pp_seq = d_pp_seq[0];
            pp_st_vol_u4(
                peer_pp_u4 + static_cast<size_t>(pp_seq & 3U) * 256 + static_cast<size_t>(n_tile2) * 8 + tid,
                pp_clear_pos_zero_u4(v));
        }
    }
    __syncthreads();
    if (tid == 0) atomicExch(td2 + n_tile2, 0);
}

template <int HALF_WARPS, bool FUSE_SHARED, bool PREPUSH>
__global__ void __launch_bounds__(HALF_WARPS * 64) nvfp4_moe_m1_1k_fused_sh_kernel(
    const half* __restrict__ x,           // [1, K=2048]
    const int32_t* __restrict__ w1,       // [E, K/16, 2*N*2]
    const uint8_t* __restrict__ s1,       // [E, K/16, 2*N]
    const float* __restrict__ g1,         // [E]
    const int32_t* __restrict__ w2,       // [E, N/16, K*2]
    const uint8_t* __restrict__ s2,       // [E, N/16, K]
    const float* __restrict__ g2,         // [E]
    const int32_t* __restrict__ topk_ids, // [1, 8]
    const float* __restrict__ topk_w,     // [1, 8]
    float* __restrict__ ws13,             // [8, 32, 128]
    int32_t* __restrict__ td13,           // [32]
    half* __restrict__ h_inter,           // [8, 256]
    uint32_t* __restrict__ exp_ready,     // [16]
    float* __restrict__ ws2,              // [9, K]
    int32_t* __restrict__ td2,            // [32]
    const half* __restrict__ shared_out,  // optional [1, K] when !FUSE_SHARED
    const half* __restrict__ sh_inter,    // [1, 256] when FUSE_SHARED
    const uint8_t* __restrict__ sh_packed,
    const uint4* __restrict__ sh_escapes,
    uint32_t sh_bx4,
    const float* __restrict__ sh_gs,      // [1] or nullptr
    half* __restrict__ out,               // [1, K]
    uint4* __restrict__ peer_pp_u4,       // [4][256] when PREPUSH
    const uint32_t* __restrict__ d_pp_seq,
    int K, int N, int E
) {
    constexpr int NWARPS = HALF_WARPS * 2;
    const int sub_id = blockIdx.x;  // 0..31
    const int k_slot = blockIdx.y;  // 0..7 routed, 8 = shared_down
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) float s_red[NWARPS][64];
    __shared__ __align__(16) half s_h[256];
    __shared__ __align__(16) half s_emit[64];
    __shared__ int s_flag;

    if constexpr (FUSE_SHARED) {
        if (k_slot == 8) {
            const int n_tile2 = sub_id;
            const float gs = (sh_gs != nullptr) ? sh_gs[0] : 1.0f;
            __shared__ __align__(16) float s_sh[64];
            if constexpr (HALF_WARPS == 2) {
                const int sa_tile = n_tile2 * 4 + warp_id;  // 0..127
                const uint8_t* first = sh_packed + static_cast<size_t>(sa_tile) * 4 * kNf12SuperAtomBytes + lane * 16;
                float acc[4]{};
                uint4 p[3];
                p[0] = __ldcs(reinterpret_cast<const uint4*>(first));
                p[1] = __ldcs(reinterpret_cast<const uint4*>(first + kNf12PlaneBytes));
                p[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kNf12PlaneBytes));
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    uint32_t a[4][4];
                    nf12_decode_fp16_fragments_4(p, sh_bx4, sh_escapes, a);
                    if (kb + 1 < 4) {
                        const uint8_t* np = first + static_cast<size_t>(kb + 1) * kNf12SuperAtomBytes;
                        p[0] = __ldcs(reinterpret_cast<const uint4*>(np));
                        p[1] = __ldcs(reinterpret_cast<const uint4*>(np + kNf12PlaneBytes));
                        p[2] = __ldcs(reinterpret_cast<const uint4*>(np + 2 * kNf12PlaneBytes));
                    }
                    #pragma unroll
                    for (int atom = 0; atom < 4; ++atom) {
                        uint32_t b0 = 0u, b1 = 0u;
                        if (g == 0) {
                            const int col = kb * 64 + atom * 16 + 2 * t;
                            b0 = __ldg(reinterpret_cast<const uint32_t*>(sh_inter + col));
                            b1 = __ldg(reinterpret_cast<const uint32_t*>(sh_inter + col + 8));
                        }
                        mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
                        mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
                    }
                }
                if (t == 0) {
                    s_sh[warp_id * 16 + g] = __half2float(__float2half_rn(acc[0] * gs));
                    s_sh[warp_id * 16 + g + 8] = __half2float(__float2half_rn(acc[2] * gs));
                }
                __syncthreads();
            } else {
                // HALF_WARPS == 4 (8 warps): 2 warps per 16-row super-atom, each handles 2 K-blocks!
                const int r_sa = warp_id >> 1;
                const int kb_half = warp_id & 1;
                const int sa_tile = n_tile2 * 4 + r_sa;
                const uint8_t* first = sh_packed + (static_cast<size_t>(sa_tile) * 4 + kb_half * 2) * kNf12SuperAtomBytes + lane * 16;
                float acc[4]{};
                uint4 p[3];
                p[0] = __ldcs(reinterpret_cast<const uint4*>(first));
                p[1] = __ldcs(reinterpret_cast<const uint4*>(first + kNf12PlaneBytes));
                p[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kNf12PlaneBytes));
                #pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int kb = kb_half * 2 + step;
                    uint32_t a[4][4];
                    nf12_decode_fp16_fragments_4(p, sh_bx4, sh_escapes, a);
                    if (step == 0) {
                        const uint8_t* np = first + kNf12SuperAtomBytes;
                        p[0] = __ldcs(reinterpret_cast<const uint4*>(np));
                        p[1] = __ldcs(reinterpret_cast<const uint4*>(np + kNf12PlaneBytes));
                        p[2] = __ldcs(reinterpret_cast<const uint4*>(np + 2 * kNf12PlaneBytes));
                    }
                    #pragma unroll
                    for (int atom = 0; atom < 4; ++atom) {
                        uint32_t b0 = 0u, b1 = 0u;
                        if (g == 0) {
                            const int col = kb * 64 + atom * 16 + 2 * t;
                            b0 = __ldg(reinterpret_cast<const uint32_t*>(sh_inter + col));
                            b1 = __ldg(reinterpret_cast<const uint32_t*>(sh_inter + col + 8));
                        }
                        mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
                        mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
                    }
                }
                if (t == 0) {
                    s_red[warp_id][g] = acc[0];
                    s_red[warp_id][g + 8] = acc[2];
                }
                __syncthreads();
                if (tid < 64) {
                    const int r = tid >> 4;
                    const int c = tid & 15;
                    const float sum = s_red[r * 2][c] + s_red[r * 2 + 1][c];
                    s_sh[tid] = __half2float(__float2half_rn(sum * gs));
                }
                __syncthreads();
            }
            if (tid < 16) {
                st_cg_f4(reinterpret_cast<float4*>(ws2 + 8ULL * K + (n_tile2 << 6)) + tid,
                         *reinterpret_cast<const float4*>(&s_sh[tid * 4]));
            }
            __syncthreads();
            if (tid == 0) {
                const int prev = atom_acq_rel_add_s32(td2 + n_tile2, 1);
                s_flag = (prev == 8) ? 1 : 0;
            }
            __syncthreads();
            if (s_flag) {
                emit_moe_tile64<true, PREPUSH>(
                    tid, n_tile2, K, ws2, td2, nullptr, out, peer_pp_u4, d_pp_seq, s_emit);
            }
            return;
        }
    }

    const int n_tile13 = sub_id >> 3;
    const int sk_id = sub_id & 7;
    const int tile_id13 = k_slot * 4 + n_tile13;
    const int is_up = (warp_id >= HALF_WARPS) ? 1 : 0;
    const int sub_warp = warp_id - is_up * HALF_WARPS;

    const int expert = topk_ids[k_slot];
    const bool valid_exp = (expert >= 0 && expert < E);

    // Phase 1: W13
    {
        float acc[4][4] = {{0.f}};
        if (valid_exp) {
            const int num_k_tiles = K >> 4;
            const int kt_start = sk_id * 16 + sub_warp;
            const int kt_end = sk_id * 16 + 16;
            const int w_row_stride = N << 2;
            const int s_row_stride = N << 1;
            const int my_n_tile = n_tile13 + is_up * 4;
            const int32_t* w_base = w1 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + my_n_tile * 128 + lane * 4;
            const uint8_t* s_base = s1 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + my_n_tile * 64 + (g << 3);

            int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_start) * w_row_stride));
            uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_start) * s_row_stride));
            for (int kt = kt_start; kt < kt_end; kt += HALF_WARPS) {
                int4 nxt_w{};
                uint2 nxt_s{};
                if (kt + HALF_WARPS < kt_end) {
                    nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + HALF_WARPS) * w_row_stride));
                    nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + HALF_WARPS) * s_row_stride));
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (g == 0) {
                    const int kb = kt << 4;
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(x + kb + (t << 1)));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(x + kb + (t << 1) + 8));
                }
                mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
                cur_w = nxt_w; cur_s = nxt_s;
            }
        }
        if (t == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                s_red[warp_id][ca] = acc[r][0];
                s_red[warp_id][ca + 8] = acc[r][2];
            }
        }
    }
    __syncthreads();

    constexpr size_t tile_ws_stride = 32ULL * 128ULL;
    float4* my_ws_f4 = reinterpret_cast<float4*>(
        ws13 + static_cast<size_t>(sk_id) * tile_ws_stride + static_cast<size_t>(tile_id13) * 128);
    if (tid < 32) {
        const int iu = tid >> 4;
        const int col0 = (tid & 15) * 4;
        float4 sum = *reinterpret_cast<const float4*>(&s_red[iu * HALF_WARPS][col0]);
        #pragma unroll
        for (int w = 1; w < HALF_WARPS; ++w) {
            const float4 v = *reinterpret_cast<const float4*>(&s_red[iu * HALF_WARPS + w][col0]);
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        st_cg_f4(my_ws_f4 + tid, sum);
    }
    __syncthreads();

    if (tid == 0) {
        const int prev = atom_acq_rel_add_s32(td13 + tile_id13, 1);
        s_flag = (prev == 7) ? 1 : 0;
    }
    __syncthreads();

    if (s_flag) {
        const float gs = valid_exp ? g1[expert] : 0.0f;
        if (tid < 16) {
            float4 g_sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 u_sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int sk = 0; sk < 8; ++sk) {
                const float4* p = reinterpret_cast<const float4*>(
                    ws13 + static_cast<size_t>(sk) * tile_ws_stride + static_cast<size_t>(tile_id13) * 128);
                const float4 gv4 = ld_cg_f4(p + tid);
                const float4 uv4 = ld_cg_f4(p + 16 + tid);
                g_sum.x += gv4.x; g_sum.y += gv4.y; g_sum.z += gv4.z; g_sum.w += gv4.w;
                u_sum.x += uv4.x; u_sum.y += uv4.y; u_sum.z += uv4.z; u_sum.w += uv4.w;
            }
            auto silu_mul = [&](float g_s, float u_s) -> half {
                if (!valid_exp) return __float2half(0.0f);
                const float gv = __half2float(__float2half(g_s * gs));
                const float uv = __half2float(__float2half(u_s * gs));
                return __float2half((gv / (1.0f + expf(-gv))) * uv);
            };
            half out4[4] = {
                silu_mul(g_sum.x, u_sum.x), silu_mul(g_sum.y, u_sum.y),
                silu_mul(g_sum.z, u_sum.z), silu_mul(g_sum.w, u_sum.w)};
            const uint2 packed = *reinterpret_cast<const uint2*>(out4);
            asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                         :: "l"(h_inter + static_cast<size_t>(k_slot) * N + (n_tile13 << 6) + tid * 4),
                            "r"(packed.x), "r"(packed.y) : "memory");
        }
        __syncthreads();
        if (tid == 0) {
            atomicExch(td13 + tile_id13, 0);
            atom_rel_add_u32(&exp_ready[k_slot], 1u);
        }
    }

    if (tid == 0) {
        while (ld_acq_u32(&exp_ready[k_slot]) < 4u) {}
    }
    __syncthreads();

    if (tid < 64) {
        uint2 v;
        const uint2* src = reinterpret_cast<const uint2*>(h_inter + static_cast<size_t>(k_slot) * N) + tid;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(src) : "memory");
        reinterpret_cast<uint2*>(s_h)[tid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        if (atom_acq_rel_add_u32(&exp_ready[k_slot + 8], 1u) == 31u) {
            atomicExch(&exp_ready[k_slot], 0u);
            atomicExch(&exp_ready[k_slot + 8], 0u);
        }
    }

    // Phase 2: W2
    const int n_tile2 = sub_id;
    const float scale_final = valid_exp ? (topk_w[k_slot] * g2[expert]) : 0.0f;
    {
        float acc[4][4] = {{0.f}};
        if (valid_exp) {
            const int num_k_tiles2 = N >> 4;
            const int w_row_stride2 = K << 1;
            const int s_row_stride2 = K;
            const int32_t* w2_base = w2 + static_cast<int64_t>(expert) * num_k_tiles2 * w_row_stride2 + n_tile2 * 128 + lane * 4;
            const uint8_t* s2_base = s2 + static_cast<int64_t>(expert) * num_k_tiles2 * s_row_stride2 + n_tile2 * 64 + (g << 3);

            int kt = warp_id;
            int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w2_base + static_cast<int64_t>(kt) * w_row_stride2));
            uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<int64_t>(kt) * s_row_stride2));
            for (; kt < num_k_tiles2; kt += NWARPS) {
                int4 nxt_w{};
                uint2 nxt_s{};
                if (kt + NWARPS < num_k_tiles2) {
                    nxt_w = __ldcs(reinterpret_cast<const int4*>(w2_base + static_cast<int64_t>(kt + NWARPS) * w_row_stride2));
                    nxt_s = __ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<int64_t>(kt + NWARPS) * s_row_stride2));
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (g == 0) {
                    const int kb = kt << 4;
                    b0 = *reinterpret_cast<const uint32_t*>(s_h + kb + (t << 1));
                    b1 = *reinterpret_cast<const uint32_t*>(s_h + kb + (t << 1) + 8);
                }
                mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
                cur_w = nxt_w; cur_s = nxt_s;
            }
        }
        if (t == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                s_red[warp_id][ca] = acc[r][0] * scale_final;
                s_red[warp_id][ca + 8] = acc[r][2] * scale_final;
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        float4 tot = *reinterpret_cast<const float4*>(&s_red[0][tid * 4]);
        #pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            const float4 v = *reinterpret_cast<const float4*>(&s_red[w][tid * 4]);
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        st_cg_f4(reinterpret_cast<float4*>(ws2 + static_cast<size_t>(k_slot) * K + (n_tile2 << 6)) + tid, tot);
    }
    __syncthreads();
    if (tid == 0) {
        const int prev = atom_acq_rel_add_s32(td2 + n_tile2, 1);
        s_flag = (prev == (FUSE_SHARED ? 8 : 7)) ? 1 : 0;
    }
    __syncthreads();
    if (s_flag) {
        emit_moe_tile64<FUSE_SHARED, PREPUSH>(
            tid, n_tile2, K, ws2, td2, shared_out, out, peer_pp_u4, d_pp_seq, s_emit);
    }
}

void nvfp4_moe_m1_fused_sh(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor g1,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor g2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out,
    torch::Tensor ws_fp32,
    torch::Tensor tile_done,
    torch::Tensor sh_inter,
    torch::Tensor sh_packed,
    torch::Tensor sh_escapes,
    int64_t sh_exp_base,
    c10::optional<torch::Tensor> sh_gs_opt = c10::nullopt,
    uint64_t peer_pp_ptr = 0ULL,
    uint64_t d_pp_seq_ptr = 0ULL,
    int64_t nwarps = 4
) {
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    TORCH_CHECK(K == 2048 && N == 256 && topk == 8);
    TORCH_CHECK(ws_fp32.numel() >= 51200 && tile_done.numel() >= 80);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    float* ws13_ptr = ws_fp32.data_ptr<float>();
    float* ws2_ptr = ws13_ptr + 32768;
    int32_t* td13_ptr = tile_done.data_ptr<int32_t>();
    int32_t* td2_ptr = td13_ptr + 32;
    uint32_t* exp_ready_ptr = reinterpret_cast<uint32_t*>(td13_ptr + 64);

    const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const half* inter_ptr = reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>());
    const half* sh_inter_ptr = reinterpret_cast<const half*>(sh_inter.data_ptr<at::Half>());
    const uint8_t* sh_p_ptr = sh_packed.data_ptr<uint8_t>();
    const uint4* sh_e_ptr = reinterpret_cast<const uint4*>(sh_escapes.data_ptr<int16_t>());
    const uint32_t sh_bx4 = static_cast<uint32_t>(sh_exp_base) * 0x01010101u;
    const float* sh_gs_ptr = (sh_gs_opt.has_value() && sh_gs_opt->defined())
        ? sh_gs_opt->data_ptr<float>() : nullptr;
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    auto* pp_u4 = reinterpret_cast<uint4*>(peer_pp_ptr);
    const auto* pp_seq = reinterpret_cast<const uint32_t*>(d_pp_seq_ptr);
    const bool do_pp = (peer_pp_ptr != 0ULL && d_pp_seq_ptr != 0ULL);

#define LAUNCH_FUSED_SH(HW, PP) \
    nvfp4_moe_m1_1k_fused_sh_kernel<HW, true, PP><<<dim3(32, 9), (HW) * 64, 0, stream>>>( \
        x_ptr, w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(), \
        w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(), \
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), \
        ws13_ptr, td13_ptr, const_cast<half*>(inter_ptr), exp_ready_ptr, \
        ws2_ptr, td2_ptr, nullptr, sh_inter_ptr, sh_p_ptr, sh_e_ptr, sh_bx4, sh_gs_ptr, \
        out_ptr, pp_u4, pp_seq, K, N, E)

    if (nwarps == 8) {
        if (do_pp) { LAUNCH_FUSED_SH(4, true); }
        else { LAUNCH_FUSED_SH(4, false); }
    } else {
        if (do_pp) { LAUNCH_FUSED_SH(2, true); }
        else { LAUNCH_FUSED_SH(2, false); }
    }
#undef LAUNCH_FUSED_SH
}

void nvfp4_moe_m1_fused(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor g1,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor g2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out,
    torch::Tensor ws_fp32,
    torch::Tensor tile_done,
    int split_k_w13,
    int w2_mode,
    c10::optional<torch::Tensor> shared_out_opt = c10::nullopt,
    uint64_t wait_event_ptr = 0ULL
) {
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    const int num_n_tiles = N >> 6;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const int32_t* w1_ptr = w1.data_ptr<int32_t>();
    const uint8_t* s1_ptr = reinterpret_cast<const uint8_t*>(s1.data_ptr());
    const float* g1_ptr = g1.data_ptr<float>();
    const int32_t* ids_ptr = topk_ids.data_ptr<int32_t>();
    half* inter_ptr = reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>());

    static int s_use_1k = -1;
    if (s_use_1k < 0) {
        const char* env = std::getenv("VLLM_SM75_MOE_1K");
        s_use_1k = (env != nullptr && env[0] == '0') ? 0 : 1;
    }
    if (
        s_use_1k == 1
        && K == 2048
        && N == 256
        && topk == 8
        && wait_event_ptr == 0ULL
        && ws_fp32.numel() >= 49152
        && tile_done.numel() >= 80
    ) {
        float* ws13_ptr = ws_fp32.data_ptr<float>();
        float* ws2_ptr = ws13_ptr + 32768;
        int32_t* td13_ptr = tile_done.data_ptr<int32_t>();
        int32_t* td2_ptr = td13_ptr + 32;
        uint32_t* exp_ready_ptr = reinterpret_cast<uint32_t*>(td13_ptr + 64);
        const half* shared_ptr = (shared_out_opt.has_value() && shared_out_opt->defined())
            ? reinterpret_cast<const half*>(shared_out_opt->data_ptr<at::Half>())
            : nullptr;
        static int s_1k_warps = -1;
        if (s_1k_warps < 0) {
            const char* env = std::getenv("VLLM_SM75_MOE_1K_WARPS");
            s_1k_warps = (env != nullptr && env[0] == '8') ? 8 : ((env != nullptr && env[0] == '2') ? 2 : 4);
        }
        if (s_1k_warps == 8) {
            nvfp4_moe_m1_1k_fused_sh_kernel<4, false, false><<<dim3(32, 8), 256, 0, stream>>>(
                x_ptr, w1_ptr, s1_ptr, g1_ptr,
                w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
                ids_ptr, topk_weights.data_ptr<float>(),
                ws13_ptr, td13_ptr, inter_ptr, exp_ready_ptr,
                ws2_ptr, td2_ptr, shared_ptr, nullptr, nullptr, nullptr, 0u, nullptr,
                reinterpret_cast<half*>(out.data_ptr<at::Half>()), nullptr, nullptr,
                K, N, E
            );
        } else if (s_1k_warps == 4) {
            nvfp4_moe_m1_1k_fused_sh_kernel<2, false, false><<<dim3(32, 8), 128, 0, stream>>>(
                x_ptr, w1_ptr, s1_ptr, g1_ptr,
                w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
                ids_ptr, topk_weights.data_ptr<float>(),
                ws13_ptr, td13_ptr, inter_ptr, exp_ready_ptr,
                ws2_ptr, td2_ptr, shared_ptr, nullptr, nullptr, nullptr, 0u, nullptr,
                reinterpret_cast<half*>(out.data_ptr<at::Half>()), nullptr, nullptr,
                K, N, E
            );
        } else {
            nvfp4_moe_m1_1k_pipelined_kernel<<<dim3(32, 8), 64, 0, stream>>>(
                x_ptr, w1_ptr, s1_ptr, g1_ptr,
                w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
                ids_ptr, topk_weights.data_ptr<float>(),
                ws13_ptr, td13_ptr, inter_ptr, exp_ready_ptr,
                ws2_ptr, td2_ptr, shared_ptr, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
                K, N, E
            );
        }
        return;
    }

    // split_k_w13: 1 (nw=8), 2 (nw=8), 4 (nw=4), 8 (nw=4), 16 (nw=2), 48 (sk=4,nw=8), 88 (sk=8,nw=8)
    if (split_k_w13 <= 1) {
        dim3 grid(topk * num_n_tiles, 1);
        nvfp4_moe_m1_w13_ws_kernel<4, 1><<<grid, 256, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, nullptr, nullptr, inter_ptr, K, N, topk, E
        );
    } else if (split_k_w13 == 2) {
        dim3 grid(topk * num_n_tiles, 2);
        nvfp4_moe_m1_w13_ws_kernel<4, 2><<<grid, 256, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            inter_ptr, K, N, topk, E
        );
    } else if (split_k_w13 == 4) {
        dim3 grid(topk * num_n_tiles, 4);
        nvfp4_moe_m1_w13_ws_kernel<2, 4><<<grid, 128, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            inter_ptr, K, N, topk, E
        );
    } else if (split_k_w13 == 48) {
        dim3 grid(topk * num_n_tiles, 4);
        nvfp4_moe_m1_w13_ws_kernel<4, 4><<<grid, 256, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            inter_ptr, K, N, topk, E
        );
    } else if (split_k_w13 == 8) {
        dim3 grid(topk * num_n_tiles, 8);
        nvfp4_moe_m1_w13_ws_kernel<2, 8><<<grid, 128, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            inter_ptr, K, N, topk, E
        );
    } else if (split_k_w13 == 88) {
        dim3 grid(topk * num_n_tiles, 8);
        nvfp4_moe_m1_w13_ws_kernel<4, 8><<<grid, 256, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            inter_ptr, K, N, topk, E
        );
    } else {
        dim3 grid(topk * num_n_tiles, 16);
        nvfp4_moe_m1_w13_ws_kernel<1, 16><<<grid, 64, 0, stream>>>(
            x_ptr, w1_ptr, s1_ptr, g1_ptr, ids_ptr, ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            inter_ptr, K, N, topk, E
        );
    }

    const int32_t* w2_ptr = w2.data_ptr<int32_t>();
    const uint8_t* s2_ptr = reinterpret_cast<const uint8_t*>(s2.data_ptr());
    const float* g2_ptr = g2.data_ptr<float>();
    const float* w_ptr = topk_weights.data_ptr<float>();
    const half* shared_ptr = (shared_out_opt.has_value() && shared_out_opt->defined())
        ? reinterpret_cast<const half*>(shared_out_opt->data_ptr<at::Half>())
        : nullptr;
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

    if (wait_event_ptr != 0ULL) {
        TORCH_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(wait_event_ptr), 0) == cudaSuccess);
    }

    // w2_mode: 8, 4, 2, 1 (e1/nw2), 14 (e1/nw4), 18 (e1/nw8)
    if (w2_mode == 8) {
        dim3 grid2(K >> 6, 1);
        nvfp4_moe_m1_w2_mma_kernel<8><<<grid2, 256, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, g2_ptr, ids_ptr, w_ptr, nullptr, nullptr, shared_ptr, out_ptr, K, N, E
        );
    } else if (w2_mode == 4) {
        dim3 grid2(K >> 6, 2);
        nvfp4_moe_m1_w2_mma_kernel<4><<<grid2, 128, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, g2_ptr, ids_ptr, w_ptr,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(), shared_ptr, out_ptr, K, N, E
        );
    } else if (w2_mode == 2) {
        dim3 grid2(K >> 6, 4);
        nvfp4_moe_m1_w2_mma_kernel<2><<<grid2, 64, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, g2_ptr, ids_ptr, w_ptr,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(), shared_ptr, out_ptr, K, N, E
        );
    } else if (w2_mode == 1) {
        dim3 grid2(K >> 6, 8);
        nvfp4_moe_m1_w2_e1_kernel<2><<<grid2, 64, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, g2_ptr, ids_ptr, w_ptr,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(), shared_ptr, out_ptr, K, N, E
        );
    } else if (w2_mode == 14) {
        dim3 grid2(K >> 6, 8);
        nvfp4_moe_m1_w2_e1_kernel<4><<<grid2, 128, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, g2_ptr, ids_ptr, w_ptr,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(), shared_ptr, out_ptr, K, N, E
        );
    } else {
        dim3 grid2(K >> 6, 8);
        nvfp4_moe_m1_w2_e1_kernel<8><<<grid2, 256, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, g2_ptr, ids_ptr, w_ptr,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(), shared_ptr, out_ptr, K, N, E
        );
    }
}

void nvfp4_moe_smallm_fused(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor g1,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor g2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out,
    torch::Tensor meta_i32,
    torch::Tensor acc_fp32,
    torch::Tensor ws_fp32,
    torch::Tensor tile_done,
    int w13_mode,
    c10::optional<torch::Tensor> shared_out_opt = c10::nullopt,
    uint64_t wait_event_ptr = 0ULL,
    bool skip_group = false,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt
) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    const int total_pairs = M * topk;
    TORCH_CHECK(M <= 8 && total_pairs <= 64 && E <= 256, "nvfp4_moe_smallm_fused requires M<=8, M*topk<=64, E<=256");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* unique_exps = meta;
    int32_t* group_start = meta + 64;
    int32_t* group_len = meta + 128;
    int32_t* packed_pairs = meta + 192;
    int32_t* num_unique = meta + 256;
    const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;

    if (!skip_group) {
        group_experts_smallm_fast_kernel<<<1, 64, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            total_pairs, E, topk, am_ptr
        );
    }

    // w13_mode: 0 -> SK=1, NW=4; 1 -> SK=1, NW=8; 2 -> SK=2, NW=4; 3 -> SK=4, NW=2
    if (w13_mode == 0) {
        dim3 grid1(total_pairs, N >> 6, 1);
        nvfp4_moe_smallm_w13_ws_kernel<2, 1><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            nullptr, nullptr, reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    } else if (w13_mode == 1) {
        dim3 grid1(total_pairs, N >> 6, 1);
        nvfp4_moe_smallm_w13_ws_kernel<4, 1><<<grid1, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            nullptr, nullptr, reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    } else if (w13_mode == 2) {
        dim3 grid1(total_pairs, N >> 6, 2);
        nvfp4_moe_smallm_w13_ws_kernel<2, 2><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    } else {
        dim3 grid1(total_pairs, N >> 6, 4);
        nvfp4_moe_smallm_w13_ws_kernel<1, 4><<<grid1, 64, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    }

    const bool use_det = det_w2_enabled(acc_fp32, M, topk);
    dim3 grid2(total_pairs, (K + 255) >> 8);
    if (use_det) {
        nvfp4_moe_smallm_w2_mma_kernel<true><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(s2.data_ptr()),
            g2.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            acc_fp32.data_ptr<float>(),
            K, N, topk
        );
    } else {
        nvfp4_moe_smallm_w2_mma_kernel<false><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(s2.data_ptr()),
            g2.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            acc_fp32.data_ptr<float>(),
            K, N, topk
        );
    }

    if (wait_event_ptr != 0ULL) {
        TORCH_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(wait_event_ptr), 0) == cudaSuccess);
    }

    const half* shared_ptr = (shared_out_opt.has_value() && shared_out_opt->defined())
        ? reinterpret_cast<const half*>(shared_out_opt->data_ptr<at::Half>())
        : nullptr;
    const int total_out = M * K;
    const int threads = 256;
    const int blocks = ((total_out >> 2) + threads - 1) / threads;
    if (use_det) {
        reduce_slots_fp32_to_fp16_kernel<<<blocks, threads, 0, stream>>>(
            acc_fp32.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(),
            shared_ptr,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            am_ptr, 0, M, K, topk, E
        );
    } else {
        fp32_to_fp16_and_zero_kernel<<<blocks, threads, 0, stream>>>(
            acc_fp32.data_ptr<float>(),
            shared_ptr,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            total_out
        );
    }
}

// =============================================================================
// Phase 7 P7-1b: Fused M=2..8 NVFP4 MoE W2 + NF12 SharedDown + FP32->FP16+Zero
//                + Coalesced 16B NVLink Epilogue Prepush (0-ULP vs baseline)
// Eliminates: 40x nf12_down_scaled_add, 40x fp32_to_fp16_and_zero, 80x aux_s
//             event syncs, AND prepushes all M=2..8 MoE outputs to peer GPU!
// Grid = (total_pairs + 1, 8), Block = 128 threads (4 warps).
//   blockIdx.x < total_pairs : routed expert u (exits immediately if u >= num_unique)
//   blockIdx.x == total_pairs: NF12 SharedDown for 256 output columns (by*256..+255)
//   Last CTA per column-slice by converts acc_fp32 -> FP16, zeros acc_fp32, adds
//   SharedDown (exact FP16 __hadd2), writes out[0..M-1], and optional 16B prepush!
// =============================================================================
template <bool PREPUSH, bool DET_SLOTS = false>
__global__ void __launch_bounds__(128) nvfp4_moe_smallm_w2_fused_sh_kernel(
    const half* __restrict__ h_in,         // [M * topk, N=256]
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_exps,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ packed_pairs,
    const int32_t* __restrict__ num_unique,
    const int32_t* __restrict__ active_m_ptr,
    float* __restrict__ acc_fp32,          // [M*topk, K] when DET_SLOTS else [M, K]
    half* __restrict__ sh_out_ws,          // [M, K=2048] L2-hot scratch
    int32_t* __restrict__ td2,             // [8] initialized 0, auto-reset 0
    const half* __restrict__ sh_inter,     // [M, 256]
    const uint8_t* __restrict__ sh_packed,
    const uint4* __restrict__ sh_escapes,
    uint32_t sh_bx4,
    const float* __restrict__ sh_gs,       // [M] or nullptr
    half* __restrict__ out,                // [M, K=2048]
    uint4* __restrict__ peer_sm_pp_u4,     // [4][8 * 256] when PREPUSH
    const uint32_t* __restrict__ d_sm_pp_seq,
    int M,
    int K,
    int N,
    int topk,
    int E,
    int total_pairs
) {
    const int by = blockIdx.x;     // 0..7 -> 256 output cols
    const int u_raw = blockIdx.y;  // 0 = SharedDown (Wave 0!), 1..n_uniq = W2 experts
    const int n_uniq = num_unique[0];
    const bool is_shared = (u_raw == 0);
    const int u = u_raw - 1;
    if (!is_shared && u >= n_uniq) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (!is_shared) {
        const int n_tile = (by << 2) + warp_id;
        const int expert = unique_exps[u];
        const int g_start = group_start[u];
        const int g_len = group_len[u];
        const float gs2 = g2[expert];

        __shared__ int s_tok[8];
        __shared__ float s_sc[8];
        __shared__ int s_pid[8];
        if (tid < g_len) {
            const int p = packed_pairs[g_start + tid];
            s_pid[tid] = p;
            s_tok[tid] = p / topk;
            s_sc[tid] = topk_weights[p] * gs2;
        }
        __syncthreads();

        const half* my_h = (g < g_len) ? (h_in + static_cast<size_t>(s_pid[g]) * N + (t << 1)) : nullptr;
        const int num_k_tiles = N >> 4;
        const int w_row_stride = K << 1;
        const int s_row_stride = K;
        const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
        const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);

        float acc[4][4] = {{0.f}};
        int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base));
        uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base));
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            int4 nxt_w{};
            uint2 nxt_s{};
            if (kt + 1 < num_k_tiles) {
                nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
                nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
            }
            uint32_t b0 = 0u, b1 = 0u;
            if (my_h != nullptr) {
                const int kb = kt << 4;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb + 8));
            }
            mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
            cur_w = nxt_w; cur_s = nxt_s;
        }

        const int col_base = n_tile << 6;
        const int tok0 = t << 1;
        if (tok0 < g_len) {
            const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok0]) : static_cast<size_t>(s_tok[tok0]);
            float* dst = acc_fp32 + row_idx * K + col_base;
            const float sc = s_sc[tok0];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                if constexpr (DET_SLOTS) {
                    st_global_cg(dst + ca, acc[r][0] * sc);
                    st_global_cg(dst + ca + 8, acc[r][2] * sc);
                } else {
                    atomicAdd(dst + ca, acc[r][0] * sc);
                    atomicAdd(dst + ca + 8, acc[r][2] * sc);
                }
            }
        }
        const int tok1 = tok0 + 1;
        if (tok1 < g_len) {
            const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok1]) : static_cast<size_t>(s_tok[tok1]);
            float* dst = acc_fp32 + row_idx * K + col_base;
            const float sc = s_sc[tok1];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                if constexpr (DET_SLOTS) {
                    st_global_cg(dst + ca, acc[r][1] * sc);
                    st_global_cg(dst + ca + 8, acc[r][3] * sc);
                } else {
                    atomicAdd(dst + ca, acc[r][1] * sc);
                    atomicAdd(dst + ca + 8, acc[r][3] * sc);
                }
            }
        }
        if constexpr (DET_SLOTS) return;
        __threadfence();
        __syncthreads();
    } else {
        // NF12 SharedDown for 256 cols (16 super-atom 16-row tiles = 4 tiles/warp, K=256 = 4 K-blocks)
        const int tok_x = (g < M) ? g : (M - 1);
        const half* sh_row = sh_inter + static_cast<size_t>(tok_x) * 256;
        __shared__ float s_sh_gs[8];
        if (tid < M) {
            s_sh_gs[tid] = (sh_gs != nullptr) ? sh_gs[tid] : 1.0f;
        }
        __syncthreads();

        __shared__ __align__(16) half s_sh_tile[4][8][16];
        for (int rt = 0; rt < 4; ++rt) {
            const int sa_tile = by * 16 + warp_id * 4 + rt;
            const uint8_t* first = sh_packed + static_cast<size_t>(sa_tile) * 4 * kNf12SuperAtomBytes + lane * 16;
            float acc[4]{};
            uint4 p[3];
            p[0] = __ldcs(reinterpret_cast<const uint4*>(first));
            p[1] = __ldcs(reinterpret_cast<const uint4*>(first + kNf12PlaneBytes));
            p[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kNf12PlaneBytes));
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t a[4][4];
                nf12_decode_fp16_fragments_4(p, sh_bx4, sh_escapes, a);
                if (kb + 1 < 4) {
                    const uint8_t* np = first + static_cast<size_t>(kb + 1) * kNf12SuperAtomBytes;
                    p[0] = __ldcs(reinterpret_cast<const uint4*>(np));
                    p[1] = __ldcs(reinterpret_cast<const uint4*>(np + kNf12PlaneBytes));
                    p[2] = __ldcs(reinterpret_cast<const uint4*>(np + 2 * kNf12PlaneBytes));
                }
                #pragma unroll
                for (int atom = 0; atom < 4; ++atom) {
                    const int col = kb * 64 + atom * 16 + 2 * t;
                    const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(sh_row + col));
                    const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(sh_row + col + 8));
                    mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
                    mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
                }
            }
            const int t0 = 2 * t;
            const int t1 = t0 + 1;
            if (t0 < M) {
                const float gs0 = s_sh_gs[t0];
                s_sh_tile[warp_id][t0][g] = __float2half_rn(acc[0] * gs0);
                s_sh_tile[warp_id][t0][g + 8] = __float2half_rn(acc[2] * gs0);
            }
            if (t1 < M) {
                const float gs1 = s_sh_gs[t1];
                s_sh_tile[warp_id][t1][g] = __float2half_rn(acc[1] * gs1);
                s_sh_tile[warp_id][t1][g + 8] = __float2half_rn(acc[3] * gs1);
            }
            __syncwarp();
            if (lane < M * 2) {
                const int m_i = lane >> 1;
                const int u2 = lane & 1;
                const uint4 v = reinterpret_cast<const uint4*>(&s_sh_tile[warp_id][m_i][0])[u2];
                uint4* dst = reinterpret_cast<uint4*>(sh_out_ws + static_cast<size_t>(m_i) * K) + sa_tile * 2 + u2;
                asm volatile("st.global.cg.v4.u32 [%4], {%0, %1, %2, %3};"
                             :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(dst) : "memory");
            }
            __syncwarp();
        }
        if constexpr (DET_SLOTS) return;
        __threadfence();
        __syncthreads();
    }

    __shared__ int s_is_last;
    if (tid == 0) {
        const int prev = atom_acq_rel_add_s32(td2 + by, 1);
        s_is_last = (prev == n_uniq) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last CTA for column-slice `by`: acc_fp32->FP16+zero, add sh_out_ws, emit + prepush!
    const uint32_t pp_seq = PREPUSH ? d_sm_pp_seq[0] : 0u;
    for (int m_i = warp_id; m_i < M; m_i += 4) {
        const int col = by * 256 + lane * 8;
        float4* ap = reinterpret_cast<float4*>(acc_fp32 + static_cast<size_t>(m_i) * K + col);
        const float4 a0 = ld_cg_f4(ap);
        const float4 a1 = ld_cg_f4(ap + 1);
        st_cg_f4(ap, make_float4(0.f, 0.f, 0.f, 0.f));
        st_cg_f4(ap + 1, make_float4(0.f, 0.f, 0.f, 0.f));

        uint4 sh_u4;
        const uint4* sp = reinterpret_cast<const uint4*>(sh_out_ws + static_cast<size_t>(m_i) * K + col);
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(sh_u4.x), "=r"(sh_u4.y), "=r"(sh_u4.z), "=r"(sh_u4.w) : "l"(sp) : "memory");
        const half2* sh_h2 = reinterpret_cast<const half2*>(&sh_u4);

        uint4 out_u4;
        half2* o_h2 = reinterpret_cast<half2*>(&out_u4);
        o_h2[0] = __hadd2(__floats2half2_rn(a0.x, a0.y), sh_h2[0]);
        o_h2[1] = __hadd2(__floats2half2_rn(a0.z, a0.w), sh_h2[1]);
        o_h2[2] = __hadd2(__floats2half2_rn(a1.x, a1.y), sh_h2[2]);
        o_h2[3] = __hadd2(__floats2half2_rn(a1.z, a1.w), sh_h2[3]);

        reinterpret_cast<uint4*>(out + static_cast<size_t>(m_i) * K + col)[0] = out_u4;
        if constexpr (PREPUSH) {
            const size_t pp_idx = (static_cast<size_t>(pp_seq & 3U) * hvllm::kMaxSmHcTokens + m_i) * 256 + by * 32 + lane;
            pp_st_vol_u4(peer_sm_pp_u4 + pp_idx, pp_clear_pos_zero_u4(out_u4));
        }
    }
    __syncthreads();
    if (tid == 0) atomicExch(td2 + by, 0);
}

// Full-GPU deterministic slot reduction + SharedDown add + 16B Prepush (grid=(8, M), 32 thr/CTA -> 64..256 CTAs!).
template <bool PREPUSH>
__global__ void __launch_bounds__(32) reduce_slots_sh_prepush_kernel(
    const float* __restrict__ acc_slots,   // [M*8, K=2048]
    const half* __restrict__ sh_out_ws,    // [M, K=2048]
    const int32_t* __restrict__ topk_ids,  // [M, 8]
    const int32_t* __restrict__ active_m_ptr,
    int active_m_dql,
    half* __restrict__ out,                // [M, K=2048]
    uint4* __restrict__ peer_sm_pp_u4,
    const uint32_t* __restrict__ d_sm_pp_seq,
    int M, int K, int E
) {
    const int by = blockIdx.x;    // 0..7 -> 256 cols
    const int m_i = blockIdx.y;   // 0..M-1
    const int lane = threadIdx.x; // 0..31 -> 8 elems each
    const int col = by * 256 + lane * 8;

    bool tok_active = true;
    if (active_m_ptr != nullptr) {
        if (active_m_dql > 0) {
            const int req = m_i / active_m_dql;
            const int lpos = m_i - req * active_m_dql;
            const int am = max(1, min(active_m_dql, active_m_ptr[req]));
            tok_active = (lpos < am);
        } else {
            tok_active = (m_i < max(1, min(M, active_m_ptr[0])));
        }
    }

    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tok_active) {
        const int32_t* ids_row = topk_ids + static_cast<size_t>(m_i) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int eid = ids_row[k];
            if (eid >= 0 && eid < E) {
                const float4* sp = reinterpret_cast<const float4*>(
                    acc_slots + static_cast<size_t>(m_i * 8 + k) * K + col);
                const float4 v0 = ld_cg_f4(sp);
                const float4 v1 = ld_cg_f4(sp + 1);
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
        }
    }

    uint4 sh_u4;
    const uint4* sp = reinterpret_cast<const uint4*>(sh_out_ws + static_cast<size_t>(m_i) * K + col);
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(sh_u4.x), "=r"(sh_u4.y), "=r"(sh_u4.z), "=r"(sh_u4.w) : "l"(sp) : "memory");
    const half2* sh_h2 = reinterpret_cast<const half2*>(&sh_u4);

    uint4 out_u4;
    half2* o_h2 = reinterpret_cast<half2*>(&out_u4);
    o_h2[0] = __hadd2(__floats2half2_rn(a0.x, a0.y), sh_h2[0]);
    o_h2[1] = __hadd2(__floats2half2_rn(a0.z, a0.w), sh_h2[1]);
    o_h2[2] = __hadd2(__floats2half2_rn(a1.x, a1.y), sh_h2[2]);
    o_h2[3] = __hadd2(__floats2half2_rn(a1.z, a1.w), sh_h2[3]);

    reinterpret_cast<uint4*>(out + static_cast<size_t>(m_i) * K + col)[0] = out_u4;
    if constexpr (PREPUSH) {
        const uint32_t pp_seq = d_sm_pp_seq[0];
        const size_t pp_idx = (static_cast<size_t>(pp_seq & 3U) * hvllm::kMaxSmHcTokens + m_i) * 256 + by * 32 + lane;
        pp_st_vol_u4(peer_sm_pp_u4 + pp_idx, pp_clear_pos_zero_u4(out_u4));
    }
}

void nvfp4_moe_smallm_fused_sh(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor g1,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor g2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out,
    torch::Tensor meta_i32,
    torch::Tensor acc_fp32,
    torch::Tensor ws_fp32,
    torch::Tensor tile_done,
    int w13_mode,
    torch::Tensor sh_inter,
    torch::Tensor sh_packed,
    torch::Tensor sh_escapes,
    int64_t sh_exp_base,
    c10::optional<torch::Tensor> sh_gs_opt = c10::nullopt,
    uint64_t peer_sm_pp_ptr = 0ULL,
    uint64_t d_sm_pp_seq_ptr = 0ULL,
    bool skip_group = false,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt
) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    const int total_pairs = M * topk;
    TORCH_CHECK(M >= 2 && M <= 8 && K == 2048 && N == 256 && topk == 8 && E <= 256);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* unique_exps = meta;
    int32_t* group_start = meta + 64;
    int32_t* group_len = meta + 128;
    int32_t* packed_pairs = meta + 192;
    int32_t* num_unique = meta + 256;
    const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;

    if (!skip_group) {
        group_experts_smallm_fast_kernel<<<1, 64, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            total_pairs, E, topk, am_ptr
        );
    }

    if (w13_mode == 0) {
        dim3 grid1(total_pairs, N >> 6, 1);
        nvfp4_moe_smallm_w13_ws_kernel<2, 1><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            nullptr, nullptr, reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    } else if (w13_mode == 1) {
        dim3 grid1(total_pairs, N >> 6, 1);
        nvfp4_moe_smallm_w13_ws_kernel<4, 1><<<grid1, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            nullptr, nullptr, reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    } else if (w13_mode == 2) {
        dim3 grid1(total_pairs, N >> 6, 2);
        nvfp4_moe_smallm_w13_ws_kernel<2, 2><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    } else {
        dim3 grid1(total_pairs, N >> 6, 4);
        nvfp4_moe_smallm_w13_ws_kernel<1, 4><<<grid1, 64, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            ws_fp32.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
            reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk, total_pairs
        );
    }

    // Reuse tail of ws_fp32 for sh_out_ws [8, 2048] half (32 KB) and tail of tile_done for td2 [8]
    half* sh_out_ws = reinterpret_cast<half*>(ws_fp32.data_ptr<float>());
    int32_t* td2 = tile_done.data_ptr<int32_t>() + 64 * (N >> 6);
    const half* sh_inter_ptr = reinterpret_cast<const half*>(sh_inter.data_ptr<at::Half>());
    const uint8_t* sh_p_ptr = sh_packed.data_ptr<uint8_t>();
    const uint4* sh_e_ptr = reinterpret_cast<const uint4*>(sh_escapes.data_ptr<int16_t>());
    const uint32_t sh_bx4 = static_cast<uint32_t>(sh_exp_base) * 0x01010101u;
    const float* sh_gs_ptr = (sh_gs_opt.has_value() && sh_gs_opt->defined())
        ? sh_gs_opt->data_ptr<float>() : nullptr;
    auto* pp_u4 = reinterpret_cast<uint4*>(peer_sm_pp_ptr);
    const auto* pp_seq = reinterpret_cast<const uint32_t*>(d_sm_pp_seq_ptr);
    const bool do_pp = (peer_sm_pp_ptr != 0ULL && d_sm_pp_seq_ptr != 0ULL);

    const bool use_det = det_w2_enabled(acc_fp32, M, topk);
    dim3 grid2(8, total_pairs + 1);
    auto launch_sm_w2 = [&](auto pp_tag, auto det_tag) {
        constexpr bool PP = decltype(pp_tag)::value;
        constexpr bool DET = decltype(det_tag)::value;
        nvfp4_moe_smallm_w2_fused_sh_kernel<PP, DET><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique, am_ptr,
            acc_fp32.data_ptr<float>(), sh_out_ws, td2,
            sh_inter_ptr, sh_p_ptr, sh_e_ptr, sh_bx4, sh_gs_ptr,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            PP ? pp_u4 : nullptr, PP ? pp_seq : nullptr,
            M, K, N, topk, E, total_pairs
        );
        if constexpr (DET) {
            reduce_slots_sh_prepush_kernel<PP><<<dim3(8, M), 32, 0, stream>>>(
                acc_fp32.data_ptr<float>(), sh_out_ws, topk_ids.data_ptr<int32_t>(),
                am_ptr, 0, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
                PP ? pp_u4 : nullptr, PP ? pp_seq : nullptr, M, K, E
            );
        }
    };
    if (do_pp) {
        if (use_det) launch_sm_w2(std::true_type{}, std::true_type{});
        else launch_sm_w2(std::true_type{}, std::false_type{});
    } else {
        if (use_det) launch_sm_w2(std::false_type{}, std::true_type{});
        else launch_sm_w2(std::false_type{}, std::false_type{});
    }
}

// =============================================================================
// Phase 8 Station 2: Medium-M (9 <= M <= 32, total_pairs <= 256, E <= 256)
// Fused NVFP4 MoE + Wave-0 SharedDown + FP32->FP16+Zero + 16B Prepush (0-ULP).
// Eliminates Marlin 9-kernel unfused fallback on C=2/4 DFlash2 and SAM K=15/31!
// =============================================================================
__global__ void __launch_bounds__(256) group_experts_medm_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ unique_experts,
    int32_t* __restrict__ group_start,
    int32_t* __restrict__ group_len,
    int32_t* __restrict__ packed_pairs,
    int32_t* __restrict__ num_unique_out,
    int total_pairs,
    int E,
    int topk,
    const int32_t* __restrict__ active_m_ptr,
    int active_m_dql
) {
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_count[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_uniq_warp[8];
    __shared__ int32_t s_cnt_warp[8];
    __shared__ int32_t s_uniq_exc[8];
    __shared__ int32_t s_cnt_exc[8];

    s_count[tid] = 0;
    __syncthreads();

    int my_e = -1;
    if (tid < total_pairs) {
        const int tok = tid / topk;
        bool active = true;
        if (active_m_ptr != nullptr) {
            if (active_m_dql > 0) {
                const int req = tok / active_m_dql;
                const int lpos = tok - req * active_m_dql;
                const int am = max(1, min(active_m_dql, active_m_ptr[req]));
                active = (lpos < am);
            } else {
                const int am = max(1, active_m_ptr[0]);
                active = (tok < am);
            }
        }
        if (active) {
            const int raw = topk_ids[tid];
            if (raw >= 0 && raw < E) {
                my_e = raw;
                atomicAdd(&s_count[my_e], 1);
            }
        }
    }
    __syncthreads();

    const int c = (tid < E) ? s_count[tid] : 0;
    const int u_flag = (c > 0) ? 1 : 0;
    int u_inc = u_flag;
    int c_inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int u_up = __shfl_up_sync(0xFFFFFFFFu, u_inc, off);
        const int c_up = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
        if (lane >= off) {
            u_inc += u_up;
            c_inc += c_up;
        }
    }
    if (lane == 31) {
        s_uniq_warp[warp] = u_inc;
        s_cnt_warp[warp] = c_inc;
    }
    __syncthreads();

    if (tid == 0) {
        int u_acc = 0;
        int c_acc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_uniq_exc[w] = u_acc;
            s_cnt_exc[w] = c_acc;
            u_acc += s_uniq_warp[w];
            c_acc += s_cnt_warp[w];
        }
        num_unique_out[0] = u_acc;
    }
    __syncthreads();

    if (c > 0) {
        const int u_idx = s_uniq_exc[warp] + u_inc - 1;
        const int g_st = s_cnt_exc[warp] + c_inc - c;
        unique_experts[u_idx] = tid;
        group_start[u_idx] = g_st;
        group_len[u_idx] = c;
        s_cursor[tid] = g_st;
    }
    __syncthreads();

    if (my_e >= 0) {
        const int pos = atomicAdd(&s_cursor[my_e], 1);
        packed_pairs[pos] = tid;
    }
}

template <int HALF_WARPS>
__global__ void __launch_bounds__(HALF_WARPS * 64) nvfp4_moe_medm_w13_ws_kernel(
    const half* __restrict__ x,
    const int32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    const float* __restrict__ g1,
    const int32_t* __restrict__ unique_exps,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ packed_pairs,
    const int32_t* __restrict__ num_unique,
    half* __restrict__ out,
    int K,
    int N,
    int topk
) {
    constexpr int NWARPS = HALF_WARPS * 2;
    const int u = blockIdx.x;
    if (u >= num_unique[0]) return;
    const int n_tile = blockIdx.y;
    const int num_n_tiles = N >> 6;
    const int expert = unique_exps[u];
    const int g_start = group_start[u];
    const int g_len = group_len[u];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int is_up = (warp_id >= HALF_WARPS) ? 1 : 0;
    const int sub_warp = warp_id - is_up * HALF_WARPS;

    const int num_k_tiles = K >> 4;
    const int w_row_stride = N << 2;
    const int s_row_stride = N << 1;
    const int my_n_tile = n_tile + is_up * num_n_tiles;
    const int32_t* w_base = w1 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + my_n_tile * 128 + lane * 4;
    const uint8_t* s_base = s1 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + my_n_tile * 64 + (g << 3);
    const float gs = g1[expert];

    __shared__ int s_pair_ids[16];
    __shared__ float s_red[2][HALF_WARPS][64];

    for (int g_off = 0; g_off < g_len; g_off += 16) {
        const int chunk = min(16, g_len - g_off);
        if (tid < chunk) {
            s_pair_ids[tid] = packed_pairs[g_start + g_off + tid];
        }
        __syncthreads();

        if (chunk <= 8) {
            const half* my_x = (g < chunk) ? (x + static_cast<size_t>(s_pair_ids[g] / topk) * K + (t << 1)) : nullptr;
            float acc[4][4] = {{0.f}};

            int kt = sub_warp;
            int4 cur_w{};
            uint2 cur_s{};
            if (kt < num_k_tiles) {
                cur_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
                cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
            }
            for (; kt < num_k_tiles; kt += HALF_WARPS) {
                int4 nxt_w{};
                uint2 nxt_s{};
                const int kt_nxt = kt + HALF_WARPS;
                if (kt_nxt < num_k_tiles) {
                    nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
                    nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_nxt) * s_row_stride));
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (my_x != nullptr) {
                    const int kb = kt << 4;
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(my_x + kb));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(my_x + kb + 8));
                }
                mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
                cur_w = nxt_w;
                cur_s = nxt_s;
            }

            for (int i = 0; i < chunk; ++i) {
                const int want_t = i >> 1;
                const int sub = i & 1;
                if (t == want_t) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        s_red[is_up][sub_warp][ca] = (sub == 0) ? acc[r][0] : acc[r][1];
                        s_red[is_up][sub_warp][ca + 8] = (sub == 0) ? acc[r][2] : acc[r][3];
                    }
                }
                __syncthreads();
                for (int col = tid; col < 64; col += NWARPS * 32) {
                    float g_sum = s_red[0][0][col];
                    float u_sum = s_red[1][0][col];
                    #pragma unroll
                    for (int w = 1; w < HALF_WARPS; ++w) {
                        g_sum += s_red[0][w][col];
                        u_sum += s_red[1][w][col];
                    }
                    const float gv = __half2float(__float2half(g_sum * gs));
                    const float uv = __half2float(__float2half(u_sum * gs));
                    out[static_cast<size_t>(s_pair_ids[i]) * N + (n_tile << 6) + col] =
                        __float2half((gv / (1.0f + expf(-gv))) * uv);
                }
                if (i + 1 < chunk || g_off + 16 < g_len) __syncthreads();
            }
        } else {
            // Dual-chunk 16-token single-pass: read & dequant w1 ONCE for 9..16 tokens!
            const int chunk1 = chunk - 8;
            const half* my_x0 = x + static_cast<size_t>(s_pair_ids[g] / topk) * K + (t << 1);
            const half* my_x1 = (g < chunk1) ? (x + static_cast<size_t>(s_pair_ids[8 + g] / topk) * K + (t << 1)) : nullptr;
            float acc0[4][4] = {{0.f}};
            float acc1[4][4] = {{0.f}};

            int kt = sub_warp;
            int4 cur_w{};
            uint2 cur_s{};
            if (kt < num_k_tiles) {
                cur_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
                cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
            }
            for (; kt < num_k_tiles; kt += HALF_WARPS) {
                int4 nxt_w{};
                uint2 nxt_s{};
                const int kt_nxt = kt + HALF_WARPS;
                if (kt_nxt < num_k_tiles) {
                    nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
                    nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt_nxt) * s_row_stride));
                }
                const int kb = kt << 4;
                const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(my_x0 + kb));
                const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(my_x0 + kb + 8));
                uint32_t b0_1 = 0u, b1_1 = 0u;
                if (my_x1 != nullptr) {
                    b0_1 = __ldg(reinterpret_cast<const uint32_t*>(my_x1 + kb));
                    b1_1 = __ldg(reinterpret_cast<const uint32_t*>(my_x1 + kb + 8));
                }
                mma_marlin_tile_prefetched_2x(cur_w, cur_s, b0_0, b1_0, b0_1, b1_1, acc0, acc1);
                cur_w = nxt_w;
                cur_s = nxt_s;
            }

            for (int i = 0; i < chunk; ++i) {
                const int bi = i & 7;
                const int want_t = bi >> 1;
                const int sub = bi & 1;
                if (t == want_t) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if (i < 8) {
                            s_red[is_up][sub_warp][ca] = (sub == 0) ? acc0[r][0] : acc0[r][1];
                            s_red[is_up][sub_warp][ca + 8] = (sub == 0) ? acc0[r][2] : acc0[r][3];
                        } else {
                            s_red[is_up][sub_warp][ca] = (sub == 0) ? acc1[r][0] : acc1[r][1];
                            s_red[is_up][sub_warp][ca + 8] = (sub == 0) ? acc1[r][2] : acc1[r][3];
                        }
                    }
                }
                __syncthreads();
                for (int col = tid; col < 64; col += NWARPS * 32) {
                    float g_sum = s_red[0][0][col];
                    float u_sum = s_red[1][0][col];
                    #pragma unroll
                    for (int w = 1; w < HALF_WARPS; ++w) {
                        g_sum += s_red[0][w][col];
                        u_sum += s_red[1][w][col];
                    }
                    const float gv = __half2float(__float2half(g_sum * gs));
                    const float uv = __half2float(__float2half(u_sum * gs));
                    out[static_cast<size_t>(s_pair_ids[i]) * N + (n_tile << 6) + col] =
                        __float2half((gv / (1.0f + expf(-gv))) * uv);
                }
                if (i + 1 < chunk || g_off + 16 < g_len) __syncthreads();
            }
        }
    }
}

template <bool DET_SLOTS = false>
__global__ void __launch_bounds__(128) nvfp4_moe_medm_w2_mma_kernel(
    const half* __restrict__ h_in,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_exps,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ packed_pairs,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ out_fp32,
    int K,
    int N,
    int topk
) {
    const int u = blockIdx.x;
    if (u >= num_unique[0]) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tile = (blockIdx.y << 2) + warp_id;
    if ((n_tile << 6) >= K) return;

    const int expert = unique_exps[u];
    const int g_start = group_start[u];
    const int g_len = group_len[u];
    const float gs2 = g2[expert];
    const int num_k_tiles = N >> 4;
    const int w_row_stride = K << 1;
    const int s_row_stride = K;
    const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
    const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);
    const int col_base = n_tile << 6;

    __shared__ int s_tok[8];
    __shared__ float s_sc[8];
    __shared__ int s_pid[8];

    for (int g_off = 0; g_off < g_len; g_off += 8) {
        const int chunk = min(8, g_len - g_off);
        if (tid < chunk) {
            const int p = packed_pairs[g_start + g_off + tid];
            s_pid[tid] = p;
            s_tok[tid] = p / topk;
            s_sc[tid] = topk_weights[p] * gs2;
        }
        __syncthreads();

        const half* my_h = (g < chunk) ? (h_in + static_cast<size_t>(s_pid[g]) * N + (t << 1)) : nullptr;
        float acc[4][4] = {{0.f}};
        int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base));
        uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base));
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            int4 nxt_w{};
            uint2 nxt_s{};
            if (kt + 1 < num_k_tiles) {
                nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
                nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
            }
            uint32_t b0 = 0u, b1 = 0u;
            if (my_h != nullptr) {
                const int kb = kt << 4;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb + 8));
            }
            mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
            cur_w = nxt_w;
            cur_s = nxt_s;
        }

        const int tok0 = t << 1;
        if (tok0 < chunk) {
            const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok0]) : static_cast<size_t>(s_tok[tok0]);
            float* dst = out_fp32 + row_idx * K + col_base;
            const float sc = s_sc[tok0];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                if constexpr (DET_SLOTS) {
                    st_global_cg(dst + ca, acc[r][0] * sc);
                    st_global_cg(dst + ca + 8, acc[r][2] * sc);
                } else {
                    atomicAdd(dst + ca, acc[r][0] * sc);
                    atomicAdd(dst + ca + 8, acc[r][2] * sc);
                }
            }
        }
        const int tok1 = tok0 + 1;
        if (tok1 < chunk) {
            const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok1]) : static_cast<size_t>(s_tok[tok1]);
            float* dst = out_fp32 + row_idx * K + col_base;
            const float sc = s_sc[tok1];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ca = (r << 4) + g;
                if constexpr (DET_SLOTS) {
                    st_global_cg(dst + ca, acc[r][1] * sc);
                    st_global_cg(dst + ca + 8, acc[r][3] * sc);
                } else {
                    atomicAdd(dst + ca, acc[r][1] * sc);
                    atomicAdd(dst + ca + 8, acc[r][3] * sc);
                }
            }
        }
        if (g_off + 8 < g_len) __syncthreads();
    }
}

template <bool PREPUSH, bool DET_SLOTS = false>
__global__ void __launch_bounds__(128) nvfp4_moe_medm_w2_fused_sh_kernel(
    const half* __restrict__ h_in,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_exps,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ packed_pairs,
    const int32_t* __restrict__ num_unique,
    const int32_t* __restrict__ active_m_ptr,
    int active_m_dql,
    float* __restrict__ acc_fp32,          // [M*topk, K] when DET_SLOTS else [M<=32, K]
    half* __restrict__ sh_out_ws,          // [M<=32, K=2048]
    int32_t* __restrict__ td2,             // [8]
    const half* __restrict__ sh_inter,     // [M<=32, 256]
    const uint8_t* __restrict__ sh_packed,
    const uint4* __restrict__ sh_escapes,
    uint32_t sh_bx4,
    const float* __restrict__ sh_gs,       // [M<=32] or nullptr
    half* __restrict__ out,                // [M<=32, K=2048]
    uint4* __restrict__ peer_sm_pp_u4,     // [4][kMaxSmHcTokens * 256] when PREPUSH
    const uint32_t* __restrict__ d_sm_pp_seq,
    int M,
    int K,
    int N,
    int topk,
    int E
) {
    const int by = blockIdx.x;     // 0..7 -> 256 output cols
    const int u_raw = blockIdx.y;  // 0 = SharedDown (Wave 0!), 1..n_uniq = W2 experts
    const int n_uniq = num_unique[0];
    const bool is_shared = (u_raw == 0);
    const int u = u_raw - 1;
    if (!is_shared && u >= n_uniq) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (!is_shared) {
        const int n_tile = (by << 2) + warp_id;
        const int expert = unique_exps[u];
        const int g_start = group_start[u];
        const int g_len = group_len[u];
        const float gs2 = g2[expert];
        const int num_k_tiles = N >> 4;
        const int w_row_stride = K << 1;
        const int s_row_stride = K;
        const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
        const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);
        const int col_base = n_tile << 6;

        __shared__ int s_tok[16];
        __shared__ float s_sc[16];
        __shared__ int s_pid[16];

        for (int g_off = 0; g_off < g_len; g_off += 16) {
            const int chunk = min(16, g_len - g_off);
            if (tid < chunk) {
                const int p = packed_pairs[g_start + g_off + tid];
                s_pid[tid] = p;
                s_tok[tid] = p / topk;
                s_sc[tid] = topk_weights[p] * gs2;
            }
            __syncthreads();

            if (chunk <= 8) {
                const half* my_h = (g < chunk) ? (h_in + static_cast<size_t>(s_pid[g]) * N + (t << 1)) : nullptr;
                float acc[4][4] = {{0.f}};
                int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base));
                uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base));
                for (int kt = 0; kt < num_k_tiles; ++kt) {
                    int4 nxt_w{};
                    uint2 nxt_s{};
                    if (kt + 1 < num_k_tiles) {
                        nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
                        nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
                    }
                    uint32_t b0 = 0u, b1 = 0u;
                    if (my_h != nullptr) {
                        const int kb = kt << 4;
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(my_h + kb + 8));
                    }
                    mma_marlin_tile_prefetched(cur_w, cur_s, b0, b1, acc);
                    cur_w = nxt_w; cur_s = nxt_s;
                }

                const int tok0 = t << 1;
                if (tok0 < chunk) {
                    const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok0]) : static_cast<size_t>(s_tok[tok0]);
                    float* dst = acc_fp32 + row_idx * K + col_base;
                    const float sc = s_sc[tok0];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if constexpr (DET_SLOTS) {
                            st_global_cg(dst + ca, acc[r][0] * sc);
                            st_global_cg(dst + ca + 8, acc[r][2] * sc);
                        } else {
                            atomicAdd(dst + ca, acc[r][0] * sc);
                            atomicAdd(dst + ca + 8, acc[r][2] * sc);
                        }
                    }
                }
                const int tok1 = tok0 + 1;
                if (tok1 < chunk) {
                    const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok1]) : static_cast<size_t>(s_tok[tok1]);
                    float* dst = acc_fp32 + row_idx * K + col_base;
                    const float sc = s_sc[tok1];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if constexpr (DET_SLOTS) {
                            st_global_cg(dst + ca, acc[r][1] * sc);
                            st_global_cg(dst + ca + 8, acc[r][3] * sc);
                        } else {
                            atomicAdd(dst + ca, acc[r][1] * sc);
                            atomicAdd(dst + ca + 8, acc[r][3] * sc);
                        }
                    }
                }
            } else {
                const int chunk1 = chunk - 8;
                const half* my_h0 = h_in + static_cast<size_t>(s_pid[g]) * N + (t << 1);
                const half* my_h1 = (g < chunk1) ? (h_in + static_cast<size_t>(s_pid[8 + g]) * N + (t << 1)) : nullptr;
                float acc0[4][4] = {{0.f}};
                float acc1[4][4] = {{0.f}};
                int4 cur_w = __ldcs(reinterpret_cast<const int4*>(w_base));
                uint2 cur_s = __ldg(reinterpret_cast<const uint2*>(s_base));
                for (int kt = 0; kt < num_k_tiles; ++kt) {
                    int4 nxt_w{};
                    uint2 nxt_s{};
                    if (kt + 1 < num_k_tiles) {
                        nxt_w = __ldcs(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt + 1) * w_row_stride));
                        nxt_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt + 1) * s_row_stride));
                    }
                    const int kb = kt << 4;
                    const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(my_h0 + kb));
                    const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(my_h0 + kb + 8));
                    uint32_t b0_1 = 0u, b1_1 = 0u;
                    if (my_h1 != nullptr) {
                        b0_1 = __ldg(reinterpret_cast<const uint32_t*>(my_h1 + kb));
                        b1_1 = __ldg(reinterpret_cast<const uint32_t*>(my_h1 + kb + 8));
                    }
                    mma_marlin_tile_prefetched_2x(cur_w, cur_s, b0_0, b1_0, b0_1, b1_1, acc0, acc1);
                    cur_w = nxt_w; cur_s = nxt_s;
                }

                const int tok0 = t << 1;
                {
                    const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok0]) : static_cast<size_t>(s_tok[tok0]);
                    float* dst = acc_fp32 + row_idx * K + col_base;
                    const float sc = s_sc[tok0];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if constexpr (DET_SLOTS) {
                            st_global_cg(dst + ca, acc0[r][0] * sc);
                            st_global_cg(dst + ca + 8, acc0[r][2] * sc);
                        } else {
                            atomicAdd(dst + ca, acc0[r][0] * sc);
                            atomicAdd(dst + ca + 8, acc0[r][2] * sc);
                        }
                    }
                }
                const int tok1 = tok0 + 1;
                {
                    const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[tok1]) : static_cast<size_t>(s_tok[tok1]);
                    float* dst = acc_fp32 + row_idx * K + col_base;
                    const float sc = s_sc[tok1];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if constexpr (DET_SLOTS) {
                            st_global_cg(dst + ca, acc0[r][1] * sc);
                            st_global_cg(dst + ca + 8, acc0[r][3] * sc);
                        } else {
                            atomicAdd(dst + ca, acc0[r][1] * sc);
                            atomicAdd(dst + ca + 8, acc0[r][3] * sc);
                        }
                    }
                }
                if (tok0 < chunk1) {
                    const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[8 + tok0]) : static_cast<size_t>(s_tok[8 + tok0]);
                    float* dst = acc_fp32 + row_idx * K + col_base;
                    const float sc = s_sc[8 + tok0];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if constexpr (DET_SLOTS) {
                            st_global_cg(dst + ca, acc1[r][0] * sc);
                            st_global_cg(dst + ca + 8, acc1[r][2] * sc);
                        } else {
                            atomicAdd(dst + ca, acc1[r][0] * sc);
                            atomicAdd(dst + ca + 8, acc1[r][2] * sc);
                        }
                    }
                }
                if (tok1 < chunk1) {
                    const size_t row_idx = DET_SLOTS ? static_cast<size_t>(s_pid[8 + tok1]) : static_cast<size_t>(s_tok[8 + tok1]);
                    float* dst = acc_fp32 + row_idx * K + col_base;
                    const float sc = s_sc[8 + tok1];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ca = (r << 4) + g;
                        if constexpr (DET_SLOTS) {
                            st_global_cg(dst + ca, acc1[r][1] * sc);
                            st_global_cg(dst + ca + 8, acc1[r][3] * sc);
                        } else {
                            atomicAdd(dst + ca, acc1[r][1] * sc);
                            atomicAdd(dst + ca + 8, acc1[r][3] * sc);
                        }
                    }
                }
            }
            if (g_off + 16 < g_len) __syncthreads();
        }
        if constexpr (DET_SLOTS) return;
        __threadfence();
        __syncthreads();
    } else {
        __shared__ float s_sh_gs[32];
        if (tid < M) {
            s_sh_gs[tid] = (sh_gs != nullptr) ? sh_gs[tid] : 1.0f;
        }
        __syncthreads();

        __shared__ __align__(16) half s_sh_tile[4][8][16];
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int m_cnt = min(8, M - m0);
            const int tok_x = m0 + ((g < m_cnt) ? g : (m_cnt - 1));
            const half* sh_row = sh_inter + static_cast<size_t>(tok_x) * 256;
            for (int rt = 0; rt < 4; ++rt) {
                const int sa_tile = by * 16 + warp_id * 4 + rt;
                const uint8_t* first = sh_packed + static_cast<size_t>(sa_tile) * 4 * kNf12SuperAtomBytes + lane * 16;
                float acc[4]{};
                uint4 p[3];
                p[0] = __ldcs(reinterpret_cast<const uint4*>(first));
                p[1] = __ldcs(reinterpret_cast<const uint4*>(first + kNf12PlaneBytes));
                p[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kNf12PlaneBytes));
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    uint32_t a[4][4];
                    nf12_decode_fp16_fragments_4(p, sh_bx4, sh_escapes, a);
                    if (kb + 1 < 4) {
                        const uint8_t* np = first + static_cast<size_t>(kb + 1) * kNf12SuperAtomBytes;
                        p[0] = __ldcs(reinterpret_cast<const uint4*>(np));
                        p[1] = __ldcs(reinterpret_cast<const uint4*>(np + kNf12PlaneBytes));
                        p[2] = __ldcs(reinterpret_cast<const uint4*>(np + 2 * kNf12PlaneBytes));
                    }
                    #pragma unroll
                    for (int atom = 0; atom < 4; ++atom) {
                        const int col = kb * 64 + atom * 16 + 2 * t;
                        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(sh_row + col));
                        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(sh_row + col + 8));
                        mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
                        mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
                    }
                }
                const int t0 = 2 * t;
                const int t1 = t0 + 1;
                if (t0 < m_cnt) {
                    const float gs0 = s_sh_gs[m0 + t0];
                    s_sh_tile[warp_id][t0][g] = __float2half_rn(acc[0] * gs0);
                    s_sh_tile[warp_id][t0][g + 8] = __float2half_rn(acc[2] * gs0);
                }
                if (t1 < m_cnt) {
                    const float gs1 = s_sh_gs[m0 + t1];
                    s_sh_tile[warp_id][t1][g] = __float2half_rn(acc[1] * gs1);
                    s_sh_tile[warp_id][t1][g + 8] = __float2half_rn(acc[3] * gs1);
                }
                __syncwarp();
                if (lane < m_cnt * 2) {
                    const int m_i = lane >> 1;
                    const int u2 = lane & 1;
                    const uint4 v = reinterpret_cast<const uint4*>(&s_sh_tile[warp_id][m_i][0])[u2];
                    uint4* dst = reinterpret_cast<uint4*>(sh_out_ws + static_cast<size_t>(m0 + m_i) * K) + sa_tile * 2 + u2;
                    asm volatile("st.global.cg.v4.u32 [%4], {%0, %1, %2, %3};"
                                 :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(dst) : "memory");
                }
                __syncwarp();
            }
        }
        if constexpr (DET_SLOTS) return;
        __threadfence();
        __syncthreads();
    }

    __shared__ int s_is_last;
    if (tid == 0) {
        const int prev = atom_acq_rel_add_s32(td2 + by, 1);
        s_is_last = (prev == n_uniq) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    const uint32_t pp_seq = PREPUSH ? d_sm_pp_seq[0] : 0u;
    for (int m_i = warp_id; m_i < M; m_i += 4) {
        const int col = by * 256 + lane * 8;
        float4* ap = reinterpret_cast<float4*>(acc_fp32 + static_cast<size_t>(m_i) * K + col);
        const float4 a0 = ld_cg_f4(ap);
        const float4 a1 = ld_cg_f4(ap + 1);
        st_cg_f4(ap, make_float4(0.f, 0.f, 0.f, 0.f));
        st_cg_f4(ap + 1, make_float4(0.f, 0.f, 0.f, 0.f));

        uint4 sh_u4;
        const uint4* sp = reinterpret_cast<const uint4*>(sh_out_ws + static_cast<size_t>(m_i) * K + col);
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(sh_u4.x), "=r"(sh_u4.y), "=r"(sh_u4.z), "=r"(sh_u4.w) : "l"(sp) : "memory");
        const half2* sh_h2 = reinterpret_cast<const half2*>(&sh_u4);

        uint4 out_u4;
        half2* o_h2 = reinterpret_cast<half2*>(&out_u4);
        o_h2[0] = __hadd2(__floats2half2_rn(a0.x, a0.y), sh_h2[0]);
        o_h2[1] = __hadd2(__floats2half2_rn(a0.z, a0.w), sh_h2[1]);
        o_h2[2] = __hadd2(__floats2half2_rn(a1.x, a1.y), sh_h2[2]);
        o_h2[3] = __hadd2(__floats2half2_rn(a1.z, a1.w), sh_h2[3]);

        reinterpret_cast<uint4*>(out + static_cast<size_t>(m_i) * K + col)[0] = out_u4;
        if constexpr (PREPUSH) {
            const size_t pp_idx = (static_cast<size_t>(pp_seq & 3U) * hvllm::kMaxSmHcTokens + m_i) * 256 + by * 32 + lane;
            pp_st_vol_u4(peer_sm_pp_u4 + pp_idx, pp_clear_pos_zero_u4(out_u4));
        }
    }
    __syncthreads();
    if (tid == 0) atomicExch(td2 + by, 0);
}

void nvfp4_moe_medm_fused(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor g1,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor g2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out,
    torch::Tensor meta_i32,
    torch::Tensor acc_fp32,
    c10::optional<torch::Tensor> shared_out_opt = c10::nullopt,
    uint64_t wait_event_ptr = 0ULL,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt
) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    const int total_pairs = M * topk;
    TORCH_CHECK(M >= 2 && M <= 32 && total_pairs <= 256 && E <= 256 && meta_i32.numel() >= 1028 && acc_fp32.size(0) >= M);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* unique_exps = meta;
    int32_t* group_start = meta + 256;
    int32_t* group_len = meta + 512;
    int32_t* packed_pairs = meta + 768;
    int32_t* num_unique = meta + 1024;
    const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;
    const int am_len = (am_ptr != nullptr) ? static_cast<int>(active_m_opt->numel()) : 0;
    const int am_dql = (am_len > 1 && (M % am_len) == 0) ? (M / am_len) : 0;

    group_experts_medm_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        unique_exps, group_start, group_len, packed_pairs, num_unique,
        total_pairs, E, topk, am_ptr, am_dql
    );

    const int max_u = (total_pairs < E) ? total_pairs : E;
    dim3 grid1(max_u, N >> 6);
    nvfp4_moe_medm_w13_ws_kernel<2><<<grid1, 128, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
        unique_exps, group_start, group_len, packed_pairs, num_unique,
        reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk
    );

    const bool use_det = det_w2_enabled(acc_fp32, M, topk);
    dim3 grid2(max_u, (K + 255) >> 8);
    if (use_det) {
        nvfp4_moe_medm_w2_mma_kernel<true><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
            topk_weights.data_ptr<float>(), unique_exps, group_start, group_len, packed_pairs, num_unique,
            acc_fp32.data_ptr<float>(), K, N, topk
        );
    } else {
        nvfp4_moe_medm_w2_mma_kernel<false><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
            topk_weights.data_ptr<float>(), unique_exps, group_start, group_len, packed_pairs, num_unique,
            acc_fp32.data_ptr<float>(), K, N, topk
        );
    }

    if (wait_event_ptr != 0ULL) {
        TORCH_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(wait_event_ptr), 0) == cudaSuccess);
    }

    const half* shared_ptr = (shared_out_opt.has_value() && shared_out_opt->defined())
        ? reinterpret_cast<const half*>(shared_out_opt->data_ptr<at::Half>())
        : nullptr;
    const int total_out = M * K;
    const int threads = 256;
    const int blocks = ((total_out >> 2) + threads - 1) / threads;
    if (use_det) {
        reduce_slots_fp32_to_fp16_kernel<<<blocks, threads, 0, stream>>>(
            acc_fp32.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), shared_ptr,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            am_ptr, am_dql, M, K, topk, E
        );
    } else {
        fp32_to_fp16_and_zero_kernel<<<blocks, threads, 0, stream>>>(
            acc_fp32.data_ptr<float>(), shared_ptr, reinterpret_cast<half*>(out.data_ptr<at::Half>()), total_out
        );
    }
}

void nvfp4_moe_medm_fused_sh(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor g1,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor g2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out,
    torch::Tensor meta_i32,
    torch::Tensor acc_fp32,
    torch::Tensor ws_fp32,
    torch::Tensor tile_done,
    torch::Tensor sh_inter,
    torch::Tensor sh_packed,
    torch::Tensor sh_escapes,
    int64_t sh_exp_base,
    c10::optional<torch::Tensor> sh_gs_opt = c10::nullopt,
    uint64_t peer_sm_pp_ptr = 0ULL,
    uint64_t d_sm_pp_seq_ptr = 0ULL,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt
) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    const int total_pairs = M * topk;
    TORCH_CHECK(M >= 2 && M <= 32 && K == 2048 && N == 256 && topk == 8 && E <= 256);
    TORCH_CHECK(meta_i32.numel() >= 1028 && acc_fp32.size(0) >= M && ws_fp32.numel() >= 32768);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    int32_t* meta = meta_i32.data_ptr<int32_t>();
    int32_t* unique_exps = meta;
    int32_t* group_start = meta + 256;
    int32_t* group_len = meta + 512;
    int32_t* packed_pairs = meta + 768;
    int32_t* num_unique = meta + 1024;
    const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;
    const int am_len = (am_ptr != nullptr) ? static_cast<int>(active_m_opt->numel()) : 0;
    const int am_dql = (am_len > 1 && (M % am_len) == 0) ? (M / am_len) : 0;

    group_experts_medm_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        unique_exps, group_start, group_len, packed_pairs, num_unique,
        total_pairs, E, topk, am_ptr, am_dql
    );

    const int max_u = (total_pairs < E) ? total_pairs : E;
    dim3 grid1(max_u, N >> 6);
    nvfp4_moe_medm_w13_ws_kernel<2><<<grid1, 128, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
        unique_exps, group_start, group_len, packed_pairs, num_unique,
        reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk
    );

    half* sh_out_ws = reinterpret_cast<half*>(ws_fp32.data_ptr<float>());
    int32_t* td2 = tile_done.data_ptr<int32_t>() + 64 * (N >> 6);
    const half* sh_inter_ptr = reinterpret_cast<const half*>(sh_inter.data_ptr<at::Half>());
    const uint8_t* sh_p_ptr = sh_packed.data_ptr<uint8_t>();
    const uint4* sh_e_ptr = reinterpret_cast<const uint4*>(sh_escapes.data_ptr<int16_t>());
    const uint32_t sh_bx4 = static_cast<uint32_t>(sh_exp_base) * 0x01010101u;
    const float* sh_gs_ptr = (sh_gs_opt.has_value() && sh_gs_opt->defined())
        ? sh_gs_opt->data_ptr<float>() : nullptr;
    auto* pp_u4 = reinterpret_cast<uint4*>(peer_sm_pp_ptr);
    const auto* pp_seq = reinterpret_cast<const uint32_t*>(d_sm_pp_seq_ptr);
    const bool do_pp = (peer_sm_pp_ptr != 0ULL && d_sm_pp_seq_ptr != 0ULL);

    const bool use_det = det_w2_enabled(acc_fp32, M, topk);
    dim3 grid2(8, max_u + 1);
    auto launch_med_w2 = [&](auto pp_tag, auto det_tag) {
        constexpr bool PP = decltype(pp_tag)::value;
        constexpr bool DET = decltype(det_tag)::value;
        nvfp4_moe_medm_w2_fused_sh_kernel<PP, DET><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique, am_ptr, am_dql,
            acc_fp32.data_ptr<float>(), sh_out_ws, td2,
            sh_inter_ptr, sh_p_ptr, sh_e_ptr, sh_bx4, sh_gs_ptr,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            PP ? pp_u4 : nullptr, PP ? pp_seq : nullptr,
            M, K, N, topk, E
        );
        if constexpr (DET) {
            reduce_slots_sh_prepush_kernel<PP><<<dim3(8, M), 32, 0, stream>>>(
                acc_fp32.data_ptr<float>(), sh_out_ws, topk_ids.data_ptr<int32_t>(),
                am_ptr, am_dql, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
                PP ? pp_u4 : nullptr, PP ? pp_seq : nullptr, M, K, E
            );
        }
    };
    if (do_pp) {
        if (use_det) launch_med_w2(std::true_type{}, std::true_type{});
        else launch_med_w2(std::true_type{}, std::false_type{});
    } else {
        if (use_det) launch_med_w2(std::false_type{}, std::true_type{});
        else launch_med_w2(std::false_type{}, std::false_type{});
    }
}

}  // namespace

#include "moe_medm_v2.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_moe_m1_fused", &nvfp4_moe_m1_fused,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("ws_fp32"), py::arg("tile_done"),
          py::arg("split_k_w13"), py::arg("w2_mode"),
          py::arg("shared_out") = c10::nullopt, py::arg("wait_event_ptr") = 0ULL);
    m.def("nvfp4_moe_m1_fused_sh", &nvfp4_moe_m1_fused_sh,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("ws_fp32"), py::arg("tile_done"),
          py::arg("sh_inter"), py::arg("sh_packed"), py::arg("sh_escapes"),
          py::arg("sh_exp_base"), py::arg("sh_gs") = c10::nullopt,
          py::arg("peer_pp_ptr") = 0ULL, py::arg("d_pp_seq_ptr") = 0ULL,
          py::arg("nwarps") = 4);
    m.def("nvfp4_moe_smallm_fused", &nvfp4_moe_smallm_fused,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("meta_i32"), py::arg("acc_fp32"),
          py::arg("ws_fp32"), py::arg("tile_done"), py::arg("w13_mode"),
          py::arg("shared_out") = c10::nullopt, py::arg("wait_event_ptr") = 0ULL,
          py::arg("skip_group") = false, py::arg("active_m") = c10::nullopt);
    m.def("nvfp4_moe_smallm_fused_sh", &nvfp4_moe_smallm_fused_sh,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("meta_i32"), py::arg("acc_fp32"),
          py::arg("ws_fp32"), py::arg("tile_done"), py::arg("w13_mode"),
          py::arg("sh_inter"), py::arg("sh_packed"), py::arg("sh_escapes"),
          py::arg("sh_exp_base"), py::arg("sh_gs") = c10::nullopt,
          py::arg("peer_sm_pp_ptr") = 0ULL, py::arg("d_sm_pp_seq_ptr") = 0ULL,
          py::arg("skip_group") = false, py::arg("active_m") = c10::nullopt);
    m.def("nvfp4_moe_medm_fused", &nvfp4_moe_medm_fused,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("meta_i32"), py::arg("acc_fp32"),
          py::arg("shared_out") = c10::nullopt, py::arg("wait_event_ptr") = 0ULL,
          py::arg("active_m") = c10::nullopt);
    m.def("nvfp4_moe_medm_fused_sh", &nvfp4_moe_medm_fused_sh,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("meta_i32"), py::arg("acc_fp32"),
          py::arg("ws_fp32"), py::arg("tile_done"),
          py::arg("sh_inter"), py::arg("sh_packed"), py::arg("sh_escapes"),
          py::arg("sh_exp_base"), py::arg("sh_gs") = c10::nullopt,
          py::arg("peer_sm_pp_ptr") = 0ULL, py::arg("d_sm_pp_seq_ptr") = 0ULL,
          py::arg("active_m") = c10::nullopt);
    m.def("nvfp4_moe_medm_fused_sh_v2", &nvfp4_moe_medm_fused_sh_v2,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("meta_i32"), py::arg("acc_fp32"),
          py::arg("ws_fp32"), py::arg("tile_done"),
          py::arg("sh_inter"), py::arg("sh_packed"), py::arg("sh_escapes"),
          py::arg("sh_exp_base"), py::arg("sh_gs") = c10::nullopt,
          py::arg("peer_sm_pp_ptr") = 0ULL, py::arg("d_sm_pp_seq_ptr") = 0ULL,
          py::arg("active_m") = c10::nullopt, py::arg("w13_hw") = 4);
}
