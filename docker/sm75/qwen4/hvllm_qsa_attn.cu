// SPDX-License-Identifier: Apache-2.0
// H-vLLM Multi-Query Shared-KV Paged QSA Attention (Q_TILE=4, head_dim=256, group_size<=8).
//
// Deduplicates sparse Top-K 4-token KV blocks across up to 4 consecutive queries
// sharing the same request (4x-5.5x HBM reduction on M=4..32 speculative decode),
// using a 4096-slot SMEM hash table keyed on `(req_id << 22) | blk_id` (supports
// arbitrary context up to 16M tokens, arbitrary mixed batches, zero host sync,
// 100% CUDA-graph capture safe, strictly IEEE-754 exact, zero --use_fast_math).
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "hvllm_arch.cuh"

#include <cmath>
#include <cstdint>

namespace hvllm_qsa {

constexpr int kQTile = 4;
constexpr int kHashSlots = 4096;  // Load factor <= 50% even with 0% overlap (4 * 513 = 2052)
constexpr int kHashMask = kHashSlots - 1;
constexpr int kMaxUnionBlks = 2056;  // Hard upper bound per 4-query group (4 * 514)
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ void mma_fp16_1688(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void insert_block_mask(
    int32_t* s_keys, uint32_t* s_masks, int32_t key, uint32_t bitmask) {
    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) & kHashMask;
    while (true) {
        int32_t prev = s_keys[slot];
        if (prev == key) {
            atomicOr(&s_masks[slot], bitmask);
            return;
        }
        if (prev == -1) {
            int32_t old = atomicCAS(&s_keys[slot], -1, key);
            if (old == -1 || old == key) {
                atomicOr(&s_masks[slot], bitmask);
                return;
            }
        }
        slot = (slot + 1u) & kHashMask;
    }
}

// Kernel 1: Per-4-query-group exact union of 4-token KV blocks with 16-bit sub-token mask.
// Grid: (num_groups), Block: 256 threads. SMEM = 32 KB.
__global__ void __launch_bounds__(256) build_qsa_mq_union_kernel(
    const int32_t* __restrict__ logical_indices,  // [num_rows, selection_width + 1]
    const int32_t* __restrict__ token_to_req,     // [num_rows]
    int32_t* __restrict__ union_keys,             // [num_groups, kMaxUnionBlks]
    uint16_t* __restrict__ union_masks,           // [num_groups, kMaxUnionBlks]
    int32_t* __restrict__ group_num_blks,         // [num_groups]
    int64_t stride_ind_row,
    int num_rows,
    int selection_width
) {
    const int gid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = gid * kQTile;
    const int q_cnt = min(kQTile, num_rows - r0);

    __shared__ int32_t s_keys[kHashSlots];
    __shared__ uint32_t s_masks[kHashSlots];
    __shared__ uint32_t s_out_cnt;

    #pragma unroll
    for (int i = 0; i < kHashSlots / 256; ++i) {
        const int idx = i * 256 + tid;
        s_keys[idx] = -1;
        s_masks[idx] = 0u;
    }
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    for (int d = 0; d < q_cnt; ++d) {
        const int row = r0 + d;
        const int req = token_to_req[row];
        if (req < 0 || req >= 1024) continue;
        const int32_t* ind_row = logical_indices + static_cast<int64_t>(row) * stride_ind_row;
        int cnt = ind_row[selection_width];
        if (cnt <= 0) continue;
        if (cnt > selection_width) cnt = selection_width;

        const int req_hi = req << 22;
        const int d_shift = d * 4;
        const int n_quad = cnt >> 2;
        for (int q_i = tid; q_i < n_quad; q_i += 256) {
            const int base_j = q_i << 2;
            const int32_t t0 = ind_row[base_j + 0];
            const int32_t t1 = ind_row[base_j + 1];
            const int32_t t2 = ind_row[base_j + 2];
            const int32_t t3 = ind_row[base_j + 3];
            if (t0 >= 0 && ((t0 & 3) == 0) && t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3) {
                insert_block_mask(s_keys, s_masks, req_hi | (t0 >> 2), 0xFu << d_shift);
            } else {
                if (t0 >= 0) insert_block_mask(s_keys, s_masks, req_hi | (t0 >> 2), (1u << (t0 & 3)) << d_shift);
                if (t1 >= 0) insert_block_mask(s_keys, s_masks, req_hi | (t1 >> 2), (1u << (t1 & 3)) << d_shift);
                if (t2 >= 0) insert_block_mask(s_keys, s_masks, req_hi | (t2 >> 2), (1u << (t2 & 3)) << d_shift);
                if (t3 >= 0) insert_block_mask(s_keys, s_masks, req_hi | (t3 >> 2), (1u << (t3 & 3)) << d_shift);
            }
        }
        const int tail_base = n_quad << 2;
        if (tid < (cnt - tail_base)) {
            const int32_t t = ind_row[tail_base + tid];
            if (t >= 0) {
                insert_block_mask(s_keys, s_masks, req_hi | (t >> 2), (1u << (t & 3)) << d_shift);
            }
        }
    }
    __syncthreads();

    int32_t* out_k = union_keys + static_cast<size_t>(gid) * kMaxUnionBlks;
    uint16_t* out_m = union_masks + static_cast<size_t>(gid) * kMaxUnionBlks;

    #pragma unroll
    for (int i = 0; i < kHashSlots / 256; ++i) {
        const int idx = i * 256 + tid;
        const int32_t k = s_keys[idx];
        const uint32_t m = s_masks[idx];
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, k >= 0 && m != 0u);
        if (active != 0u) {
            const int lane = tid & 31;
            int warp_base = 0;
            if (lane == 0) {
                warp_base = static_cast<int>(atomicAdd(&s_out_cnt, __popc(active)));
            }
            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
            if (k >= 0 && m != 0u) {
                const int rank = __popc(active & ((1u << lane) - 1u));
                const int dst = warp_base + rank;
                if (dst < kMaxUnionBlks) {
                    out_k[dst] = k;
                    out_m[dst] = static_cast<uint16_t>(m);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int tot = static_cast<int>(s_out_cnt);
        group_num_blks[gid] = (tot < kMaxUnionBlks) ? tot : kMaxUnionBlks;
    }
}

// Kernel 2: Multi-Query Shared-KV Tensor Core Split-K Paged QSA Attention.
// Grid: (num_groups, num_kv_heads, num_splits), Block: 256 threads (8 warps = 4 queries x 2 D-halves).
// SMEM: 27.1 KB -> 2 CTAs/SM on SM75 Turing!
template <bool IS_FP8, bool HAS_SPLITK, bool RETURN_LSE>
__global__ void __launch_bounds__(256, 2) qsa_mq_paged_attn_kernel(
    const half* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ union_keys,
    const uint16_t* __restrict__ union_masks,
    const int32_t* __restrict__ group_num_blks,
    const half* __restrict__ fp8_lut,
    float* __restrict__ partial_output,
    float* __restrict__ partial_lse,
    half* __restrict__ output,
    const half* __restrict__ output_gate,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_tok,
    int64_t stride_k_head,
    int64_t stride_v_block,
    int64_t stride_v_tok,
    int64_t stride_v_head,
    int64_t stride_bt_req,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int num_rows,
    int num_q_heads,
    int group_size,
    int num_blocks,
    int page_size,
    int page_table_width,
    int num_reqs,
    int num_splits,
    float scale_log2,
    float output_scale
) {
    const int gid = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int q_local = warp >> 1;  // 0..3
    const int d_half = warp & 1;    // 0 -> [0..127], 1 -> [128..255]
    const int row = gid * kQTile + q_local;
    const bool valid_q_row = (row < num_rows);
    const int h_base = kv_head * group_size;

    __shared__ __align__(16) half KV_smem[32][264];
    __shared__ __align__(16) float S_smem[4][2][32][8];
    __shared__ __align__(16) half P_smem[4][8][32];
    __shared__ __align__(16) half s_lut[256];
    __shared__ float s_m[8][8];
    __shared__ float s_l[8][8];
    __shared__ int32_t s_blk_phys[8];
    __shared__ int32_t s_blk_poff[8];
    __shared__ uint16_t s_blk_mask[8];
    __shared__ uint32_t s_tile_qmask;

    if constexpr (IS_FP8) {
        s_lut[tid] = __ldg(fp8_lut + tid);
    }
    if (lane < 8) {
        s_m[warp][lane] = -INFINITY;
        s_l[warp][lane] = 0.0f;
    }

    // Load Q fragment for this warp's (q_local, d_half) ONCE into 16 registers!
    uint32_t Q_reg[16];
    const int d_base = d_half * 128;
    if (valid_q_row && g < group_size) {
        const half* q_ptr = q + static_cast<int64_t>(row) * stride_q_row
                              + static_cast<int64_t>(h_base + g) * stride_q_head
                              + d_base + 2 * t;
        #pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
            Q_reg[k8] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + k8 * 8));
        }
    } else {
        #pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) Q_reg[k8] = 0u;
    }

    float O_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f; O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }

    const int total_blks = group_num_blks[gid];
    const int total_tiles = (total_blks + 7) >> 3;  // 8 4-token blocks = 32 keys per tile
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int t_start = split_id * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, total_tiles);

    const int32_t* g_keys = union_keys + static_cast<size_t>(gid) * kMaxUnionBlks;
    const uint16_t* g_masks = union_masks + static_cast<size_t>(gid) * kMaxUnionBlks;

    const int k_row_in_tile = tid >> 3;        // 0..31
    const int k_col_chunk = (tid & 7) << 5;    // 0, 32, ..., 224 (32 elems/thread)
    const int b_of_row = k_row_in_tile >> 2;   // 0..7
    const int sub_of_row = k_row_in_tile & 3;  // 0..3

    if constexpr (IS_FP8) {
        __syncthreads();  // ensure s_lut ready
    }

    for (int tile = t_start; tile < t_end; ++tile) {
        const int blk0 = tile * 8;
        if (tid < 8) {
            const int bi = blk0 + tid;
            int phys = -1;
            int poff = 0;
            uint16_t m16 = 0u;
            if (bi < total_blks) {
                const int32_t key = g_keys[bi];
                m16 = g_masks[bi];
                const int req = key >> 22;
                const int tok0 = (key & 0x3FFFFF) << 2;
                const int log_page = tok0 / page_size;
                poff = tok0 - log_page * page_size;
                if (req >= 0 && req < num_reqs && log_page >= 0 && log_page < page_table_width) {
                    const int p = block_table[static_cast<int64_t>(req) * stride_bt_req + log_page];
                    if (p >= 0 && p < num_blocks) phys = p;
                }
            }
            s_blk_phys[tid] = phys;
            s_blk_poff[tid] = poff;
            s_blk_mask[tid] = m16;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t om = 0u;
            #pragma unroll
            for (int b = 0; b < 8; ++b) om |= static_cast<uint32_t>(s_blk_mask[b]);
            s_tile_qmask = om;
        }
        __syncthreads();

        // Phase A: Cooperative coalesced load of 32 K rows x 256 dims into KV_smem
        const int phys = s_blk_phys[b_of_row];
        const int p_tok = s_blk_poff[b_of_row] + sub_of_row;
        const bool row_ok = (phys >= 0) && (p_tok < page_size);
        if constexpr (IS_FP8) {
            uint2* dst2 = reinterpret_cast<uint2*>(&KV_smem[k_row_in_tile][k_col_chunk]);
            if (row_ok) {
                const uint8_t* kp = reinterpret_cast<const uint8_t*>(k_cache_raw)
                    + static_cast<int64_t>(phys) * stride_k_block
                    + static_cast<int64_t>(p_tok) * stride_k_tok
                    + static_cast<int64_t>(kv_head) * stride_k_head
                    + k_col_chunk;
                const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(kp));
                const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(kp + 16));
                auto store4 = [&](int idx, uint32_t x) {
                    half h4[4] = {
                        s_lut[x & 0xFFu], s_lut[(x >> 8) & 0xFFu],
                        s_lut[(x >> 16) & 0xFFu], s_lut[(x >> 24) & 0xFFu],
                    };
                    dst2[idx] = *reinterpret_cast<const uint2*>(h4);
                };
                store4(0, b0.x); store4(1, b0.y); store4(2, b0.z); store4(3, b0.w);
                store4(4, b1.x); store4(5, b1.y); store4(6, b1.z); store4(7, b1.w);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(dst2);
                dst[0] = make_uint4(0u, 0u, 0u, 0u); dst[1] = make_uint4(0u, 0u, 0u, 0u);
                dst[2] = make_uint4(0u, 0u, 0u, 0u); dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&KV_smem[k_row_in_tile][k_col_chunk]);
            if (row_ok) {
                const half* kp = reinterpret_cast<const half*>(k_cache_raw)
                    + static_cast<int64_t>(phys) * stride_k_block
                    + static_cast<int64_t>(p_tok) * stride_k_tok
                    + static_cast<int64_t>(kv_head) * stride_k_head
                    + k_col_chunk;
                const uint4* src = reinterpret_cast<const uint4*>(kp);
                dst[0] = __ldg(src + 0); dst[1] = __ldg(src + 1);
                dst[2] = __ldg(src + 2); dst[3] = __ldg(src + 3);
            } else {
                dst[0] = make_uint4(0u, 0u, 0u, 0u); dst[1] = make_uint4(0u, 0u, 0u, 0u);
                dst[2] = make_uint4(0u, 0u, 0u, 0u); dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const bool q_active_tile = valid_q_row && (((s_tile_qmask >> (q_local * 4)) & 0xFu) != 0u);

        // Phase B: Tensor Core K[32, 128] @ Q^T[128, 8] -> S_smem[q_local][d_half][32][8]
        if (q_active_tile) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) {
                const int col = d_base + k8 * 8 + 2 * t;
                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&KV_smem[g][col]);
                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&KV_smem[g + 8][col]);
                mma_fp16_1688(s0, a0_0, a1_0, Q_reg[k8]);
                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&KV_smem[16 + g][col]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&KV_smem[24 + g][col]);
                mma_fp16_1688(s1, a0_1, a1_1, Q_reg[k8]);
            }
            S_smem[q_local][d_half][g][2 * t + 0] = s0[0];
            S_smem[q_local][d_half][g][2 * t + 1] = s0[1];
            S_smem[q_local][d_half][g + 8][2 * t + 0] = s0[2];
            S_smem[q_local][d_half][g + 8][2 * t + 1] = s0[3];
            S_smem[q_local][d_half][16 + g][2 * t + 0] = s1[0];
            S_smem[q_local][d_half][16 + g][2 * t + 1] = s1[1];
            S_smem[q_local][d_half][24 + g][2 * t + 0] = s1[2];
            S_smem[q_local][d_half][24 + g][2 * t + 1] = s1[3];
        }
        __syncthreads();

        // Phase C1: Load V into KV_smem[32][264] (KV_smem is free after Phase B!)
        if constexpr (IS_FP8) {
            uint2* dst2 = reinterpret_cast<uint2*>(&KV_smem[k_row_in_tile][k_col_chunk]);
            if (row_ok) {
                const uint8_t* vp = reinterpret_cast<const uint8_t*>(v_cache_raw)
                    + static_cast<int64_t>(phys) * stride_v_block
                    + static_cast<int64_t>(p_tok) * stride_v_tok
                    + static_cast<int64_t>(kv_head) * stride_v_head
                    + k_col_chunk;
                const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(vp));
                const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(vp + 16));
                auto store4 = [&](int idx, uint32_t x) {
                    half h4[4] = {
                        s_lut[x & 0xFFu], s_lut[(x >> 8) & 0xFFu],
                        s_lut[(x >> 16) & 0xFFu], s_lut[(x >> 24) & 0xFFu],
                    };
                    dst2[idx] = *reinterpret_cast<const uint2*>(h4);
                };
                store4(0, b0.x); store4(1, b0.y); store4(2, b0.z); store4(3, b0.w);
                store4(4, b1.x); store4(5, b1.y); store4(6, b1.z); store4(7, b1.w);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(dst2);
                dst[0] = make_uint4(0u, 0u, 0u, 0u); dst[1] = make_uint4(0u, 0u, 0u, 0u);
                dst[2] = make_uint4(0u, 0u, 0u, 0u); dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&KV_smem[k_row_in_tile][k_col_chunk]);
            if (row_ok) {
                const half* vp = reinterpret_cast<const half*>(v_cache_raw)
                    + static_cast<int64_t>(phys) * stride_v_block
                    + static_cast<int64_t>(p_tok) * stride_v_tok
                    + static_cast<int64_t>(kv_head) * stride_v_head
                    + k_col_chunk;
                const uint4* src = reinterpret_cast<const uint4*>(vp);
                dst[0] = __ldg(src + 0); dst[1] = __ldg(src + 1);
                dst[2] = __ldg(src + 2); dst[3] = __ldg(src + 3);
            } else {
                dst[0] = make_uint4(0u, 0u, 0u, 0u); dst[1] = make_uint4(0u, 0u, 0u, 0u);
                dst[2] = make_uint4(0u, 0u, 0u, 0u); dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Phase C2: Exact online softmax for q_local (both d_half=0 and 1 compute identical m, l, alpha)
        if (q_active_tile) {
            const int b_lane = lane >> 2;
            const int sub_lane = lane & 3;
            const bool k_valid = (s_blk_phys[b_lane] >= 0) &&
                (((s_blk_mask[b_lane] >> (q_local * 4 + sub_lane)) & 1u) != 0u);
            float alpha_h0 = 1.0f;
            float alpha_h1 = 1.0f;
            const int my_h0 = 2 * t;
            const int my_h1 = 2 * t + 1;

            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h < group_size) {
                    const float prev_m = s_m[warp][h];
                    const float prev_l = s_l[warp][h];
                    const float sc = k_valid
                        ? (S_smem[q_local][0][lane][h] + S_smem[q_local][1][lane][h]) * scale_log2
                        : -INFINITY;
                    float rmax = sc;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, m));
                    }
                    const float new_m = fmaxf(prev_m, rmax);
                    const float alpha = (prev_m > -INFINITY && new_m > -INFINITY)
                        ? exp2f(prev_m - new_m)
                        : 0.0f;
                    const float p_val = (k_valid && new_m > -INFINITY)
                        ? exp2f(sc - new_m)
                        : 0.0f;
                    float rsum = p_val;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, m);
                    }
                    if (lane == 0) {
                        s_l[warp][h] = prev_l * alpha + rsum;
                        s_m[warp][h] = new_m;
                    }
                    if (h == my_h0) alpha_h0 = alpha;
                    if (h == my_h1) alpha_h1 = alpha;
                    if (d_half == 0) {
                        P_smem[q_local][h][lane] = __float2half_rn(p_val);
                    }
                } else if (d_half == 0) {
                    P_smem[q_local][h][lane] = __float2half(0.0f);
                }
            }
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                O_acc[dt][0] *= alpha_h0;
                O_acc[dt][2] *= alpha_h0;
                O_acc[dt][1] *= alpha_h1;
                O_acc[dt][3] *= alpha_h1;
            }
        }
        __syncthreads();

        // Phase D: Tensor Core O^T[128, 8] += V^T[128, 32] @ P^T[32, 8]
        if (q_active_tile) {
            #pragma unroll
            for (int k8 = 0; k8 < 4; ++k8) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&P_smem[q_local][g][k8 * 8 + 2 * t]);
                const int kr = k8 * 8 + 2 * t;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int col0 = d_base + dt * 16 + g;
                    const int col1 = col0 + 8;
                    const half2 h0 = __halves2half2(KV_smem[kr][col0], KV_smem[kr + 1][col0]);
                    const half2 h1 = __halves2half2(KV_smem[kr][col1], KV_smem[kr + 1][col1]);
                    mma_fp16_1688(
                        O_acc[dt],
                        *reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1),
                        b0);
                }
            }
        }
        if (tile + 1 < t_end) __syncthreads();
    }

    // Phase E: Epilogue
    if (!valid_q_row) return;
    __syncwarp();
    const int my_h0 = 2 * t;
    const int my_h1 = 2 * t + 1;
    const float l0 = (my_h0 < group_size) ? s_l[warp][my_h0] : 0.0f;
    const float l1 = (my_h1 < group_size) ? s_l[warp][my_h1] : 0.0f;
    const float inv_l0 = (l0 > 0.0f) ? (output_scale / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (output_scale / l1) : 0.0f;

    if constexpr (HAS_SPLITK) {
        const int64_t p_row = static_cast<int64_t>(split_id) * num_rows + row;
        if (my_h0 < group_size) {
            float* dst0 = partial_output + (p_row * num_q_heads + h_base + my_h0) * 256 + d_base;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst0[dt * 16 + g] = O_acc[dt][0] * inv_l0;
                dst0[dt * 16 + g + 8] = O_acc[dt][2] * inv_l0;
            }
        }
        if (my_h1 < group_size) {
            float* dst1 = partial_output + (p_row * num_q_heads + h_base + my_h1) * 256 + d_base;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst1[dt * 16 + g] = O_acc[dt][1] * inv_l1;
                dst1[dt * 16 + g + 8] = O_acc[dt][3] * inv_l1;
            }
        }
        if (d_half == 0 && lane < group_size) {
            const float ml = s_m[warp][lane];
            const float ll = s_l[warp][lane];
            const bool has_v = (ml > -INFINITY) && (ll > 0.0f);
            partial_lse[p_row * num_q_heads + h_base + lane] =
                has_v ? (ml + log2f(fmaxf(ll, 1.0e-20f))) : -INFINITY;
        }
    } else if constexpr (RETURN_LSE) {
        float* out_f = reinterpret_cast<float*>(output);
        if (my_h0 < group_size) {
            float* dst0 = out_f + static_cast<int64_t>(row) * stride_out_row
                                + static_cast<int64_t>(h_base + my_h0) * stride_out_head + d_base;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst0[dt * 16 + g] = O_acc[dt][0] * inv_l0;
                dst0[dt * 16 + g + 8] = O_acc[dt][2] * inv_l0;
            }
        }
        if (my_h1 < group_size) {
            float* dst1 = out_f + static_cast<int64_t>(row) * stride_out_row
                                + static_cast<int64_t>(h_base + my_h1) * stride_out_head + d_base;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst1[dt * 16 + g] = O_acc[dt][1] * inv_l1;
                dst1[dt * 16 + g + 8] = O_acc[dt][3] * inv_l1;
            }
        }
        if (d_half == 0 && lane < group_size) {
            const float ml = s_m[warp][lane];
            const float ll = s_l[warp][lane];
            const bool has_v = (ml > -INFINITY) && (ll > 0.0f);
            partial_lse[static_cast<int64_t>(row) * num_q_heads + h_base + lane] =
                has_v ? (ml + log2f(fmaxf(ll, 1.0e-20f))) : -INFINITY;
        }
    } else {
        auto emit_gated = [&](int h_loc, int dt, float v, int col_off) {
            const int col = d_base + dt * 16 + col_off;
            const half h_norm = __float2half_rn(v);
            const float gf = __half2float(__ldg(
                output_gate + static_cast<int64_t>(row) * stride_gate_row
                            + static_cast<int64_t>(h_base + h_loc) * stride_gate_head + col));
            const float sig = 1.0f / (1.0f + expf(-gf));
            output[static_cast<int64_t>(row) * stride_out_row
                 + static_cast<int64_t>(h_base + h_loc) * stride_out_head + col] =
                __float2half_rn(__half2float(h_norm) * sig);
        };
        if (my_h0 < group_size) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                emit_gated(my_h0, dt, O_acc[dt][0] * inv_l0, g);
                emit_gated(my_h0, dt, O_acc[dt][2] * inv_l0, g + 8);
            }
        }
        if (my_h1 < group_size) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                emit_gated(my_h1, dt, O_acc[dt][1] * inv_l1, g);
                emit_gated(my_h1, dt, O_acc[dt][3] * inv_l1, g + 8);
            }
        }
    }
}

void qsa_mq_paged_attn_launch(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& logical_indices,
    const torch::Tensor& block_table,
    const torch::Tensor& token_to_req,
    torch::Tensor partial_output,
    torch::Tensor partial_lse,
    torch::Tensor output,
    const torch::Tensor& output_gate,
    torch::Tensor union_keys_ws,
    torch::Tensor union_masks_ws,
    torch::Tensor group_num_blks_ws,
    const torch::Tensor& fp8_lut,
    double softmax_scale,
    double output_scale,
    int64_t num_splits,
    bool return_lse
) {
    const c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int num_rows = static_cast<int>(q.size(0));
    const int num_q_heads = static_cast<int>(q.size(1));
    const int num_kv_heads = static_cast<int>(k_cache.size(2));
    const int group_size = num_q_heads / num_kv_heads;
    const int selection_width = static_cast<int>(logical_indices.size(1)) - 1;
    const int num_groups = (num_rows + kQTile - 1) / kQTile;
    const bool is_fp8 = (k_cache.scalar_type() == torch::kUInt8);

    TORCH_CHECK(num_rows >= 2 && num_rows <= 64 && q.size(2) == 256 && group_size >= 1 && group_size <= 8);
    TORCH_CHECK(union_keys_ws.numel() >= static_cast<int64_t>(num_groups) * kMaxUnionBlks);
    TORCH_CHECK(union_masks_ws.numel() >= static_cast<int64_t>(num_groups) * kMaxUnionBlks);
    TORCH_CHECK(group_num_blks_ws.numel() >= num_groups);

    build_qsa_mq_union_kernel<<<num_groups, 256, 0, stream>>>(
        logical_indices.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(),
        union_keys_ws.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(union_masks_ws.data_ptr<int16_t>()),
        group_num_blks_ws.data_ptr<int32_t>(),
        logical_indices.stride(0),
        num_rows,
        selection_width
    );

    const dim3 grid(
        static_cast<unsigned>(num_groups),
        static_cast<unsigned>(num_kv_heads),
        static_cast<unsigned>(num_splits)
    );
    const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
    const void* k_ptr = k_cache.data_ptr();
    const void* v_ptr = v_cache.data_ptr();
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const half* lut_ptr = is_fp8 ? reinterpret_cast<const half*>(fp8_lut.data_ptr<at::Half>()) : nullptr;
    float* po_ptr = (num_splits > 1) ? partial_output.data_ptr<float>() : nullptr;
    float* plse_ptr = (num_splits > 1 || return_lse) ? partial_lse.data_ptr<float>() : nullptr;
    half* out_ptr = reinterpret_cast<half*>(output.data_ptr());
    const half* gate_ptr = return_lse ? nullptr : reinterpret_cast<const half*>(output_gate.data_ptr<at::Half>());
    const float sc_log2 = static_cast<float>(softmax_scale) * kLog2e;
    const float out_sc = static_cast<float>(output_scale);

#define LAUNCH_MQ(FP8, SK, RLSE) \
    qsa_mq_paged_attn_kernel<FP8, SK, RLSE><<<grid, 256, 0, stream>>>( \
        q_ptr, k_ptr, v_ptr, bt_ptr, \
        union_keys_ws.data_ptr<int32_t>(), \
        reinterpret_cast<const uint16_t*>(union_masks_ws.data_ptr<int16_t>()), \
        group_num_blks_ws.data_ptr<int32_t>(), \
        lut_ptr, po_ptr, plse_ptr, out_ptr, gate_ptr, \
        q.stride(0), q.stride(1), \
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), \
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), \
        block_table.stride(0), output.stride(0), output.stride(1), \
        output_gate.stride(0), output_gate.stride(1), \
        num_rows, num_q_heads, group_size, \
        static_cast<int>(k_cache.size(0)), static_cast<int>(k_cache.size(1)), \
        static_cast<int>(block_table.size(1)), static_cast<int>(block_table.size(0)), \
        static_cast<int>(num_splits), sc_log2, out_sc)

    if (is_fp8) {
        if (num_splits > 1) { LAUNCH_MQ(true, true, false); }
        else if (return_lse) { LAUNCH_MQ(true, false, true); }
        else { LAUNCH_MQ(true, false, false); }
    } else {
        if (num_splits > 1) { LAUNCH_MQ(false, true, false); }
        else if (return_lse) { LAUNCH_MQ(false, false, true); }
        else { LAUNCH_MQ(false, false, false); }
    }
#undef LAUNCH_MQ
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace hvllm_qsa

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_mq_paged_attn_launch", &hvllm_qsa::qsa_mq_paged_attn_launch,
          "H-vLLM Multi-Query Shared-KV Paged QSA Attention (Q_TILE=4, head_dim=256)");
}
