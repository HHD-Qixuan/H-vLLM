// SPDX-License-Identifier: Apache-2.0
// Phase 9 Wave 3C-1: High-Bandwidth Persistent NVFP4 MoE MedM V2 (M=9..32)
// Upgrades over nvfp4_moe_medm_w13_ws_kernel & nvfp4_moe_medm_w2_fused_sh_kernel:
//   1. W13: Dynamic persistent grid (hvllm::scaled_sm_ctas, zero empty CTA launches across 40L),
//      single-barrier s_red[2][HALF_WARPS][8][64] epilogue (kills up to 32 barriers/expert),
//      supports HALF_WARPS=2 and HALF_WARPS=4 for high SM75+ occupancy at low num_unique.
//   2. W2 + SharedDown (DET_SLOTS=true):
//      - Single-pass MGroups SharedDown (reads sh_packed ONCE instead of 4x for M=32, -90 MB HBM!).
//      - Dynamic persistent grid (zero empty CTAs; Wave-0 SharedDown CTAs also help on W2!).
//      - Per-warp SMEM transpose -> coalesced 128-bit st_cg_f4 writes to acc_fp32 (2 tokens/warp).
// Strictly IEEE-754 exact (zero --use_fast_math), 0-ULP deterministic self-repeat.
#pragma once

namespace {

template <int HALF_WARPS>
__global__ void __launch_bounds__(HALF_WARPS * 64) nvfp4_moe_medm_w13_v2_kernel(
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
    const int n_uniq = num_unique[0];
    const int num_n_tiles = N >> 6;
    const int total_tasks = n_uniq * num_n_tiles;
    if (blockIdx.x >= total_tasks) return;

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

    __shared__ int s_pair_ids[16];
    __shared__ float s_red[2][HALF_WARPS][8][64];

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int u = task / num_n_tiles;
        const int n_tile = task - u * num_n_tiles;
        const int expert = unique_exps[u];
        const int g_start = group_start[u];
        const int g_len = group_len[u];

        const int my_n_tile = n_tile + is_up * num_n_tiles;
        const int32_t* w_base = w1 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + my_n_tile * 128 + lane * 4;
        const uint8_t* s_base = s1 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + my_n_tile * 64 + (g << 3);
        const float gs = g1[expert];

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

                // Single-barrier dump of all <= 8 tokens!
                const int tok0 = t << 1;
                const int tok1 = tok0 + 1;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    s_red[is_up][sub_warp][tok0][ca] = acc[r][0];
                    s_red[is_up][sub_warp][tok0][ca + 8] = acc[r][2];
                    s_red[is_up][sub_warp][tok1][ca] = acc[r][1];
                    s_red[is_up][sub_warp][tok1][ca + 8] = acc[r][3];
                }
                __syncthreads();

                const int total_out = chunk * 64;
                for (int idx = tid; idx < total_out; idx += NWARPS * 32) {
                    const int i = idx >> 6;
                    const int col = idx & 63;
                    float g_sum = s_red[0][0][i][col];
                    float u_sum = s_red[1][0][i][col];
                    #pragma unroll
                    for (int w = 1; w < HALF_WARPS; ++w) {
                        g_sum += s_red[0][w][i][col];
                        u_sum += s_red[1][w][i][col];
                    }
                    const float gv = __half2float(__float2half(g_sum * gs));
                    const float uv = __half2float(__float2half(u_sum * gs));
                    out[static_cast<size_t>(s_pair_ids[i]) * N + (n_tile << 6) + col] =
                        __float2half((gv / (1.0f + expf(-gv))) * uv);
                }
                __syncthreads();
            } else {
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

                const int tok0 = t << 1;
                const int tok1 = tok0 + 1;
                // First half: tokens 0..7
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    s_red[is_up][sub_warp][tok0][ca] = acc0[r][0];
                    s_red[is_up][sub_warp][tok0][ca + 8] = acc0[r][2];
                    s_red[is_up][sub_warp][tok1][ca] = acc0[r][1];
                    s_red[is_up][sub_warp][tok1][ca + 8] = acc0[r][3];
                }
                __syncthreads();
                for (int idx = tid; idx < 8 * 64; idx += NWARPS * 32) {
                    const int i = idx >> 6;
                    const int col = idx & 63;
                    float g_sum = s_red[0][0][i][col];
                    float u_sum = s_red[1][0][i][col];
                    #pragma unroll
                    for (int w = 1; w < HALF_WARPS; ++w) {
                        g_sum += s_red[0][w][i][col];
                        u_sum += s_red[1][w][i][col];
                    }
                    const float gv = __half2float(__float2half(g_sum * gs));
                    const float uv = __half2float(__float2half(u_sum * gs));
                    out[static_cast<size_t>(s_pair_ids[i]) * N + (n_tile << 6) + col] =
                        __float2half((gv / (1.0f + expf(-gv))) * uv);
                }
                __syncthreads();

                // Second half: tokens 8..chunk-1
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    s_red[is_up][sub_warp][tok0][ca] = acc1[r][0];
                    s_red[is_up][sub_warp][tok0][ca + 8] = acc1[r][2];
                    s_red[is_up][sub_warp][tok1][ca] = acc1[r][1];
                    s_red[is_up][sub_warp][tok1][ca + 8] = acc1[r][3];
                }
                __syncthreads();
                const int total_out1 = chunk1 * 64;
                for (int idx = tid; idx < total_out1; idx += NWARPS * 32) {
                    const int i = idx >> 6;
                    const int col = idx & 63;
                    float g_sum = s_red[0][0][i][col];
                    float u_sum = s_red[1][0][i][col];
                    #pragma unroll
                    for (int w = 1; w < HALF_WARPS; ++w) {
                        g_sum += s_red[0][w][i][col];
                        u_sum += s_red[1][w][i][col];
                    }
                    const float gv = __half2float(__float2half(g_sum * gs));
                    const float uv = __half2float(__float2half(u_sum * gs));
                    out[static_cast<size_t>(s_pair_ids[8 + i]) * N + (n_tile << 6) + col] =
                        __float2half((gv / (1.0f + expf(-gv))) * uv);
                }
                __syncthreads();
            }
        }
    }
}

template <int MGroups>
__global__ void __launch_bounds__(128) nvfp4_moe_medm_w2_fused_sh_det_v2_kernel(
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
    float* __restrict__ acc_fp32,          // [M*topk, K]
    half* __restrict__ sh_out_ws,          // [M<=32, K=2048]
    const half* __restrict__ sh_inter,     // [M<=32, 256]
    const uint8_t* __restrict__ sh_packed,
    const uint4* __restrict__ sh_escapes,
    uint32_t sh_bx4,
    const float* __restrict__ sh_gs,       // [M<=32] or nullptr
    int M,
    int K,
    int N,
    int topk
) {
    const int by = blockIdx.x;     // 0..7 -> 256 output cols
    const int n_uniq = num_unique[0];
    const int total_u = n_uniq + 1;
    if (blockIdx.y >= total_u) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tile = (by << 2) + warp_id;
    const int col_base = n_tile << 6;
    const int num_k_tiles = N >> 4;
    const int w_row_stride = K << 1;
    const int s_row_stride = K;

    union W2Smem {
        struct {
            float s_w2[4][8][64];  // 8 KB: coalesced 128-bit float4 store per warp!
        } w2;
        struct {
            __align__(16) half s_sh_x[MGroups * 8][72];  // 32*72*2 = 4.6 KB (0-way bank conflict!)
            __align__(16) half s_sh_tile[4][8][16];
            float s_sh_gs[32];
        } sh;
    };
    __shared__ __align__(16) W2Smem smem;
    __shared__ int s_pid[16];
    __shared__ float s_sc[16];

    for (int u_raw = blockIdx.y; u_raw < total_u; u_raw += gridDim.y) {
        if (u_raw == 0) {
            // Single-pass SharedDown: reads sh_packed ONCE for all M<=32 tokens!
            if (tid < M) {
                smem.sh.s_sh_gs[tid] = (sh_gs != nullptr) ? sh_gs[tid] : 1.0f;
            }
            __syncthreads();

            for (int rt = 0; rt < 4; ++rt) {
                const int sa_tile = by * 16 + warp_id * 4 + rt;
                const uint8_t* first = sh_packed + static_cast<size_t>(sa_tile) * 4 * kNf12SuperAtomBytes + lane * 16;
                float acc[MGroups][4]{};
                uint4 p[3];
                p[0] = __ldcs(reinterpret_cast<const uint4*>(first));
                p[1] = __ldcs(reinterpret_cast<const uint4*>(first + kNf12PlaneBytes));
                p[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kNf12PlaneBytes));

                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    // All 128 threads load M*64 halfs = M*8 uint4s (for M=32: 2 uint4s/thread!) into bank-conflict-free s_sh_x
                    const int total_u4 = M * 8;
                    for (int idx = tid; idx < total_u4; idx += 128) {
                        const int tok = idx >> 3;
                        const int c8 = idx & 7;
                        reinterpret_cast<uint4*>(&smem.sh.s_sh_x[tok][0])[c8] =
                            __ldg(reinterpret_cast<const uint4*>(sh_inter + static_cast<size_t>(tok) * 256 + kb * 64) + c8);
                    }
                    __syncthreads();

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
                        const int c_off = atom * 16 + 2 * t;
                        #pragma unroll
                        for (int mg = 0; mg < MGroups; ++mg) {
                            const int tok_x = min(M - 1, mg * 8 + g);
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.sh.s_sh_x[tok_x][c_off]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.sh.s_sh_x[tok_x][c_off + 8]);
                            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
                            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (int mg = 0; mg < MGroups; ++mg) {
                    const int m0 = mg * 8;
                    const int m_cnt = min(8, M - m0);
                    if (m_cnt <= 0) break;
                    const int t0 = 2 * t;
                    const int t1 = t0 + 1;
                    if (t0 < m_cnt) {
                        const float gs0 = smem.sh.s_sh_gs[m0 + t0];
                        smem.sh.s_sh_tile[warp_id][t0][g] = __float2half_rn(acc[mg][0] * gs0);
                        smem.sh.s_sh_tile[warp_id][t0][g + 8] = __float2half_rn(acc[mg][2] * gs0);
                    }
                    if (t1 < m_cnt) {
                        const float gs1 = smem.sh.s_sh_gs[m0 + t1];
                        smem.sh.s_sh_tile[warp_id][t1][g] = __float2half_rn(acc[mg][1] * gs1);
                        smem.sh.s_sh_tile[warp_id][t1][g + 8] = __float2half_rn(acc[mg][3] * gs1);
                    }
                    __syncwarp();
                    if (lane < m_cnt * 2) {
                        const int m_i = lane >> 1;
                        const int u2 = lane & 1;
                        const uint4 v = reinterpret_cast<const uint4*>(&smem.sh.s_sh_tile[warp_id][m_i][0])[u2];
                        uint4* dst = reinterpret_cast<uint4*>(sh_out_ws + static_cast<size_t>(m0 + m_i) * K) + sa_tile * 2 + u2;
                        asm volatile("st.global.cg.v4.u32 [%4], {%0, %1, %2, %3};"
                                     :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(dst) : "memory");
                    }
                    __syncwarp();
                }
            }
            __syncthreads();
            continue;
        }

        const int u = u_raw - 1;
        const int expert = unique_exps[u];
        const int g_start = group_start[u];
        const int g_len = group_len[u];
        const float gs2 = g2[expert];
        const int32_t* w_base = w2 + static_cast<int64_t>(expert) * num_k_tiles * w_row_stride + n_tile * 128 + lane * 4;
        const uint8_t* s_base = s2 + static_cast<int64_t>(expert) * num_k_tiles * s_row_stride + n_tile * 64 + (g << 3);

        auto flush_w2_8 = [&](const float (&a_reg)[4][4], int base_idx, int cnt) {
            const int tok0 = t << 1;
            const int tok1 = tok0 + 1;
            if (tok0 < cnt) {
                const float sc = s_sc[base_idx + tok0];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    smem.w2.s_w2[warp_id][tok0][ca] = a_reg[r][0] * sc;
                    smem.w2.s_w2[warp_id][tok0][ca + 8] = a_reg[r][2] * sc;
                }
            }
            if (tok1 < cnt) {
                const float sc = s_sc[base_idx + tok1];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ca = (r << 4) + g;
                    smem.w2.s_w2[warp_id][tok1][ca] = a_reg[r][1] * sc;
                    smem.w2.s_w2[warp_id][tok1][ca + 8] = a_reg[r][3] * sc;
                }
            }
            __syncwarp();
            // Coalesced 128-bit float4 writes: 2 tokens simultaneously across 32 lanes (16 lanes/token = 64 floats!)
            const int sub_tok = lane >> 4;   // 0 or 1
            const int col_f4 = lane & 15;    // 0..15 -> 64 floats
            for (int tk = sub_tok; tk < cnt; tk += 2) {
                const size_t row_idx = static_cast<size_t>(s_pid[base_idx + tk]);
                const float4 v = reinterpret_cast<const float4*>(&smem.w2.s_w2[warp_id][tk][0])[col_f4];
                st_cg_f4(reinterpret_cast<float4*>(acc_fp32 + row_idx * K + col_base) + col_f4, v);
            }
            __syncwarp();
        };

        for (int g_off = 0; g_off < g_len; g_off += 16) {
            const int chunk = min(16, g_len - g_off);
            if (tid < chunk) {
                const int p = packed_pairs[g_start + g_off + tid];
                s_pid[tid] = p;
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
                flush_w2_8(acc, 0, chunk);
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
                flush_w2_8(acc0, 0, 8);
                flush_w2_8(acc1, 8, chunk1);
            }
            __syncthreads();
        }
    }
}

void nvfp4_moe_medm_fused_sh_v2(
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
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt,
    int64_t w13_hw = 4
) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(inter_buf.size(1));
    const int topk = static_cast<int>(topk_ids.size(1));
    const int E = static_cast<int>(w1.size(0));
    const int total_pairs = M * topk;
    TORCH_CHECK(M >= 9 && M <= 32 && K == 2048 && N == 256 && topk == 8 && E <= 256);
    TORCH_CHECK(meta_i32.numel() >= 1028 && acc_fp32.size(0) >= static_cast<int64_t>(M) * topk && ws_fp32.numel() >= 32768);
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
    const int max_w13_tasks = max_u * (N >> 6);
    if (w13_hw == 4) {
        const int g1_ctas = std::min(max_w13_tasks, hvllm::scaled_sm_ctas(4, 1, 1024));
        nvfp4_moe_medm_w13_v2_kernel<4><<<g1_ctas, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk
        );
    } else {
        const int g1_ctas = std::min(max_w13_tasks, hvllm::scaled_sm_ctas(8, 1, 1024));
        nvfp4_moe_medm_w13_v2_kernel<2><<<g1_ctas, 128, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            w1.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s1.data_ptr()), g1.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            reinterpret_cast<half*>(inter_buf.data_ptr<at::Half>()), K, N, topk
        );
    }

    half* sh_out_ws = reinterpret_cast<half*>(ws_fp32.data_ptr<float>());
    const half* sh_inter_ptr = reinterpret_cast<const half*>(sh_inter.data_ptr<at::Half>());
    const uint8_t* sh_p_ptr = sh_packed.data_ptr<uint8_t>();
    const uint4* sh_e_ptr = reinterpret_cast<const uint4*>(sh_escapes.data_ptr<int16_t>());
    const uint32_t sh_bx4 = static_cast<uint32_t>(sh_exp_base) * 0x01010101u;
    const float* sh_gs_ptr = (sh_gs_opt.has_value() && sh_gs_opt->defined())
        ? sh_gs_opt->data_ptr<float>() : nullptr;
    auto* pp_u4 = reinterpret_cast<uint4*>(peer_sm_pp_ptr);
    const auto* pp_seq = reinterpret_cast<const uint32_t*>(d_sm_pp_seq_ptr);
    const bool do_pp = (peer_sm_pp_ptr != 0ULL && d_sm_pp_seq_ptr != 0ULL);

    const int pers_u = std::min(max_u + 1, std::max(16, hvllm::scaled_sm_ctas(1, 1, 256)));
    dim3 grid2(8, pers_u);
    auto launch_w2 = [&](auto mg_tag) {
        constexpr int MG = decltype(mg_tag)::value;
        nvfp4_moe_medm_w2_fused_sh_det_v2_kernel<MG><<<grid2, 128, 0, stream>>>(
            reinterpret_cast<const half*>(inter_buf.data_ptr<at::Half>()),
            w2.data_ptr<int32_t>(), reinterpret_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            unique_exps, group_start, group_len, packed_pairs, num_unique,
            acc_fp32.data_ptr<float>(), sh_out_ws,
            sh_inter_ptr, sh_p_ptr, sh_e_ptr, sh_bx4, sh_gs_ptr,
            M, K, N, topk
        );
    };
    if (M <= 16) launch_w2(std::integral_constant<int, 2>{});
    else launch_w2(std::integral_constant<int, 4>{});

    if (do_pp) {
        reduce_slots_sh_prepush_kernel<true><<<dim3(8, M), 32, 0, stream>>>(
            acc_fp32.data_ptr<float>(), sh_out_ws, topk_ids.data_ptr<int32_t>(),
            am_ptr, am_dql, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            pp_u4, pp_seq, M, K, E
        );
    } else {
        reduce_slots_sh_prepush_kernel<false><<<dim3(8, M), 32, 0, stream>>>(
            acc_fp32.data_ptr<float>(), sh_out_ws, topk_ids.data_ptr<int32_t>(),
            am_ptr, am_dql, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            nullptr, nullptr, M, K, E
        );
    }
}

}  // namespace
