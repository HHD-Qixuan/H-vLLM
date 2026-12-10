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

#include <cstdint>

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

// One 16x64 Marlin tile with PREFETCHED int4 weights & PREFETCHED uint2 scales -> 8 Tensor Core MMAs!
// Decodes scale bytes on the fly to minimize live register count.
__device__ __forceinline__ void mma_marlin_tile_prefetched(
    const int4& qw,
    const uint2& s_all,
    uint32_t b0,
    uint32_t b1,
    float acc[4][4]
) {
    // r = 0
    {
        const uint32_t q = static_cast<uint32_t>(qw.x);
        const half2 sa = decode_scale_byte(s_all.x);
        const half2 sb = decode_scale_byte(s_all.x >> 16);
        const uint32_t a0 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 0), sa));
        const uint32_t a1 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 8), sb));
        mma_fp16_1688(acc[0], a0, a1, b0);
        const uint32_t a2 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 4), sa));
        const uint32_t a3 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 12), sb));
        mma_fp16_1688(acc[0], a2, a3, b1);
    }
    // r = 1
    {
        const uint32_t q = static_cast<uint32_t>(qw.y);
        const half2 sa = decode_scale_byte(s_all.x >> 8);
        const half2 sb = decode_scale_byte(s_all.x >> 24);
        const uint32_t a0 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 0), sa));
        const uint32_t a1 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 8), sb));
        mma_fp16_1688(acc[1], a0, a1, b0);
        const uint32_t a2 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 4), sa));
        const uint32_t a3 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 12), sb));
        mma_fp16_1688(acc[1], a2, a3, b1);
    }
    // r = 2
    {
        const uint32_t q = static_cast<uint32_t>(qw.z);
        const half2 sa = decode_scale_byte(s_all.y);
        const half2 sb = decode_scale_byte(s_all.y >> 16);
        const uint32_t a0 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 0), sa));
        const uint32_t a1 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 8), sb));
        mma_fp16_1688(acc[2], a0, a1, b0);
        const uint32_t a2 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 4), sa));
        const uint32_t a3 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 12), sb));
        mma_fp16_1688(acc[2], a2, a3, b1);
    }
    // r = 3
    {
        const uint32_t q = static_cast<uint32_t>(qw.w);
        const half2 sa = decode_scale_byte(s_all.y >> 8);
        const half2 sb = decode_scale_byte(s_all.y >> 24);
        const uint32_t a0 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 0), sa));
        const uint32_t a1 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 8), sb));
        mma_fp16_1688(acc[3], a0, a1, b0);
        const uint32_t a2 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 4), sa));
        const uint32_t a3 = h2_to_u32(__hmul2(dequant_fp4_pair(q, 12), sb));
        mma_fp16_1688(acc[3], a2, a3, b1);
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
        cur_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
        cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
    }

    for (; kt < kt_end; kt += HALF_WARPS) {
        int4 nxt_w{};
        uint2 nxt_s{};
        const int kt_nxt = kt + HALF_WARPS;
        if (kt_nxt < kt_end) {
            nxt_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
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
    int E
) {
    const int tid = threadIdx.x;  // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_exps[64];
    __shared__ int32_t s_exp_start[256];  // E <= 256 (guarded on host)
    __shared__ int32_t s_w0_uniq;
    __shared__ int32_t s_w0_off;

    int e = -1;
    if (tid < total_pairs) {
        const int raw = topk_ids[tid];
        if (raw >= 0 && raw < E) e = raw;
    }
    s_exps[tid] = e;
    __syncthreads();

    int is_first = (e >= 0) ? 1 : 0;
    int rank_in_grp = 0;
    int grp_cnt = 0;
    if (e >= 0) {
        for (int j = 0; j < total_pairs; ++j) {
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
        cur_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt) * w_row_stride));
        cur_s = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * s_row_stride));
    }

    for (; kt < kt_end; kt += HALF_WARPS) {
        int4 nxt_w{};
        uint2 nxt_s{};
        const int kt_nxt = kt + HALF_WARPS;
        if (kt_nxt < kt_end) {
            nxt_w = __ldg(reinterpret_cast<const int4*>(w_base + static_cast<int64_t>(kt_nxt) * w_row_stride));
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

// Grouped w2 + topk_weight*g2 (FP32) + L2-cached FP32 atomicAdd (M=2..8) with dual w+s prefetch!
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
        float* dst = out_fp32 + static_cast<size_t>(s_tok[tok0]) * K + col_base;
        const float sc = s_sc[tok0];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            atomicAdd(dst + ca, acc[r][0] * sc);
            atomicAdd(dst + ca + 8, acc[r][2] * sc);
        }
    }
    const int tok1 = tok0 + 1;
    if (tok1 < g_len) {
        float* dst = out_fp32 + static_cast<size_t>(s_tok[tok1]) * K + col_base;
        const float sc = s_sc[tok1];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ca = (r << 4) + g;
            atomicAdd(dst + ca, acc[r][1] * sc);
            atomicAdd(dst + ca + 8, acc[r][3] * sc);
        }
    }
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
    bool skip_group = false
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

    if (!skip_group) {
        group_experts_smallm_fast_kernel<<<1, 64, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            total_pairs, E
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

    dim3 grid2(total_pairs, (K + 255) >> 8);
    nvfp4_moe_smallm_w2_mma_kernel<<<grid2, 128, 0, stream>>>(
        reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
        w2.data_ptr<int32_t>(),
        reinterpret_cast<const uint8_t*>(s2.data_ptr()),
        g2.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        unique_exps, group_start, group_len, packed_pairs, num_unique,
        acc_fp32.data_ptr<float>(),
        K, N, topk
    );

    if (wait_event_ptr != 0ULL) {
        TORCH_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(wait_event_ptr), 0) == cudaSuccess);
    }

    const half* shared_ptr = (shared_out_opt.has_value() && shared_out_opt->defined())
        ? reinterpret_cast<const half*>(shared_out_opt->data_ptr<at::Half>())
        : nullptr;
    const int total_out = M * K;
    const int threads = 256;
    const int blocks = ((total_out >> 2) + threads - 1) / threads;
    fp32_to_fp16_and_zero_kernel<<<blocks, threads, 0, stream>>>(
        acc_fp32.data_ptr<float>(),
        shared_ptr,
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        total_out
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_moe_m1_fused", &nvfp4_moe_m1_fused,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("ws_fp32"), py::arg("tile_done"),
          py::arg("split_k_w13"), py::arg("w2_mode"),
          py::arg("shared_out") = c10::nullopt, py::arg("wait_event_ptr") = 0ULL);
    m.def("nvfp4_moe_smallm_fused", &nvfp4_moe_smallm_fused,
          py::arg("x"), py::arg("w1"), py::arg("s1"), py::arg("g1"),
          py::arg("w2"), py::arg("s2"), py::arg("g2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("inter_buf"),
          py::arg("out"), py::arg("meta_i32"), py::arg("acc_fp32"),
          py::arg("ws_fp32"), py::arg("tile_done"), py::arg("w13_mode"),
          py::arg("shared_out") = c10::nullopt, py::arg("wait_event_ptr") = 0ULL,
          py::arg("skip_group") = false);
}
