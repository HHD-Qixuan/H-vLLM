// SPDX-License-Identifier: Apache-2.0
// Phase 9 Wave 3B-1: Zero-ULP Deferred 1-State GDN Speculative Commit
// - During speculative forward (1 <= C <= 4, T <= 8), skips writing all T intermediate
//   FP32 [HV, 128, 128] state snapshots (eliminates 7/8 of HBM state writes: 960 MB -> 120 MB
//   at C=4 K=7 across 30 GDN layers!).
// - Instead stashes tiny normalized (k_norm, v, decay, beta) (~5.9 MB total across 30L)
//   and runs ONE batched 30-layer commit kernel right after rejection sampling knows
//   exact num_accepted[i_n] on GPU, replaying exact IEEE-754 rank-1 updates into ONLY
//   the single accepted slot ssm_state[final_state_idx[num_accepted - 1]].
// - 100% 0-ULP bit-exact, prefix-cache/align-mode/preemption/CUDA-Graph safe, multi-arch SM75+.
#pragma once

namespace {

// Forward kernel variant: identical compute & gated RMSNorm output to sm75_gdn_decode_fused_kernel,
// but writes ZERO intermediate states to ssm_state and records tiny per-token (k_norm, v, decay, beta)
// for post-reject 1-state commit.
template <int ROWS_PER_WARP, int NWARPS, bool USE_CS, bool FUSE_NORM, bool IS_SIGMOID_GATE, bool DT_IS_FP32>
__global__ void __launch_bounds__(NWARPS * 32) sm75_gdn_decode_deferred_fwd_kernel(
    const float* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const half* __restrict__ a,
    const half* __restrict__ b,
    const half* __restrict__ z,
    const void* __restrict__ norm_w,
    const float* __restrict__ ssm_state,
    const void* __restrict__ cu_seqlens,
    const void* __restrict__ ssm_state_idx,
    const void* __restrict__ num_accepted,
    half* __restrict__ out,
    float* __restrict__ sq_ws,
    int32_t* __restrict__ tile_done,
    // Deferred stash outputs (for this layer):
    float* __restrict__ stash_k,       // [max_toks, H, 128] fp32 (exact normalized k!)
    half* __restrict__ stash_v,        // [max_toks, HV, 128] fp16
    float* __restrict__ stash_decay,   // [max_toks, HV] fp32
    float* __restrict__ stash_beta,    // [max_toks, HV] fp32
    int32_t* __restrict__ stash_init,  // [max_reqs] (written once by layer 0 / i_v==0,i_hv==0)
    int32_t* __restrict__ stash_final, // [max_reqs, stride_idx_seq]
    int32_t* __restrict__ stash_bos,   // [max_reqs]
    int32_t* __restrict__ stash_T,     // [max_reqs]
    int32_t* __restrict__ stash_armed, // [1] GPU-set num_reqs (0 = disarmed)
    bool record_meta,
    int num_reqs_meta,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_z_t,
    int64_t stride_state_slot,
    int64_t stride_idx_seq,
    int idx_cols,
    int64_t stride_stash_final,
    int H,
    int HV,
    float scale,
    float beta,
    float threshold,
    float eps,
    bool cu_is_i64,
    bool idx_is_i64,
    bool acc_is_i64,
    bool nw_is_fp32,
    const int32_t* __restrict__ active_m_ptr = nullptr,
    int active_m_len = 0
) {
    constexpr int BV = ROWS_PER_WARP * NWARPS;
    constexpr int NUM_V_TILES = 128 / BV;
    const int i_v = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int i_n = blockIdx.z;
    const int heads_per_k = HV / H;
    const int i_h = i_hv / heads_per_k;

    const int64_t bos = load_idx(cu_seqlens, i_n, cu_is_i64);
    const int64_t eos = load_idx(cu_seqlens, i_n + 1, cu_is_i64);
    int T = static_cast<int>(eos - bos);
    if (active_m_ptr != nullptr && i_n < active_m_len) {
        const int am = active_m_ptr[i_n];
        if (am > 0 && am < T) T = am;
    }

    const int64_t init_t = (num_accepted != nullptr) ? (load_idx(num_accepted, i_n, acc_is_i64) - 1) : 0;
    const int64_t init_state_idx = (T > 0) ? load_idx(ssm_state_idx, i_n * stride_idx_seq + init_t, idx_is_i64) : 0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Record per-layer slot indices (each layer may belong to a distinct Mamba KV cache group!)
    // and shared batch metadata (bos, T, armed) once on layer 0.
    if (i_v == 0 && i_hv == 0) {
        if (tid == 0) {
            stash_init[i_n] = static_cast<int32_t>(init_state_idx);
            if (record_meta) {
                stash_bos[i_n] = static_cast<int32_t>(bos);
                stash_T[i_n] = T;
                if (i_n == 0) {
                    stash_armed[0] = num_reqs_meta;
                }
            }
        }
        if (tid < static_cast<int>(stride_stash_final)) {
            const bool valid_t = (tid < T) && (tid < idx_cols);
            stash_final[i_n * stride_stash_final + tid] =
                valid_t ? static_cast<int32_t>(load_idx(ssm_state_idx, i_n * stride_idx_seq + tid, idx_is_i64)) : 0;
        }
    }

    if (T <= 0 || init_state_idx <= 0) return;

    const int v_base = i_v * BV + warp_id * ROWS_PER_WARP;
    const int64_t hv_state_off = static_cast<int64_t>(i_hv) * (128 * 128);
    const float* h0_base = ssm_state + init_state_idx * stride_state_slot + hv_state_off;

    __shared__ float s_q[8][128];
    __shared__ float s_k[8][128];
    __shared__ float s_decay[8];
    __shared__ float s_beta[8];
    __shared__ float s_warp_sq[NWARPS][16];

    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    const float inv_beta = 1.0f / beta;
    if (lane == 0) {
        neg_exp_a = -expf(A_log[i_hv]);
        dt_b = DT_IS_FP32
            ? reinterpret_cast<const float*>(dt_bias)[i_hv]
            : __half2float(reinterpret_cast<const half*>(dt_bias)[i_hv]);
    }

    const bool write_k = (i_v == 0 && (i_hv % heads_per_k) == 0);
    const bool write_db = (i_v == 0 && lane == 0);

    // Precompute first chunk (up to 8 tokens) of normalized q, k, decay, beta in parallel across all NWARPS
    // BEFORE h[r] becomes live -> keeps peak register count <= 64 (100% SM75 occupancy) and cuts SFU work 4x!
    auto precompute_chunk = [&](int t_base, int t_cnt) {
        for (int local_t = warp_id; local_t < t_cnt; local_t += NWARPS) {
            const int64_t tok = bos + t_base + local_t;
            float4 fq = ld_h4_as_f4(q + tok * stride_q_t + i_h * 128 + lane * 4);
            float4 fk = ld_h4_as_f4(k + tok * stride_k_t + i_h * 128 + lane * 4);
            if (lane == 0) {
                const float a_val = __half2float(__ldg(a + tok * stride_a_t + i_hv));
                const float b_val = __half2float(__ldg(b + tok * stride_b_t + i_hv));
                const float x_g = a_val + dt_b;
                const float bx = beta * x_g;
                const float softplus_x = (bx <= threshold) ? (inv_beta * logf(1.0f + expf(bx))) : x_g;
                const float dec = expf(neg_exp_a * softplus_x);
                const float bb = 1.0f / (1.0f + expf(-b_val));
                s_decay[local_t] = dec;
                s_beta[local_t] = bb;
                if (write_db) {
                    stash_decay[tok * HV + i_hv] = dec;
                    stash_beta[tok * HV + i_hv] = bb;
                }
            }
            const float q_sq = warp_sum(fq.x * fq.x + fq.y * fq.y + fq.z * fq.z + fq.w * fq.w);
            const float k_sq = warp_sum(fk.x * fk.x + fk.y * fk.y + fk.z * fk.z + fk.w * fk.w);
            const float q_sc = rsqrtf(q_sq + 1e-6f) * scale;
            const float k_sc = rsqrtf(k_sq + 1e-6f);
            fq.x *= q_sc; fq.y *= q_sc; fq.z *= q_sc; fq.w *= q_sc;
            fk.x *= k_sc; fk.y *= k_sc; fk.z *= k_sc; fk.w *= k_sc;
            *reinterpret_cast<float4*>(&s_q[local_t][lane * 4]) = fq;
            *reinterpret_cast<float4*>(&s_k[local_t][lane * 4]) = fk;
            if (write_k) {
                *reinterpret_cast<float4*>(stash_k + (tok * H + i_h) * 128 + lane * 4) = fk;
            }
        }
    };

    const int first_cnt = (T < 8) ? T : 8;
    precompute_chunk(0, first_cnt);

    // Load initial state h0 AFTER precompute_chunk so expf/logf live ranges don't overlap h[r]
    float4 h[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int vr = v_base + r;
        const float4* hp = reinterpret_cast<const float4*>(h0_base + static_cast<int64_t>(vr) * 128 + lane * 4);
        if constexpr (USE_CS) {
            h[r] = ld_f4_cs(hp);
        } else {
            h[r] = __ldg(hp);
        }
    }
    __syncthreads();

    for (int t_base = 0; t_base < T; t_base += 8) {
        const int t_cnt = (T - t_base < 8) ? (T - t_base) : 8;
        if (t_base > 0) {
            __syncthreads();
            precompute_chunk(t_base, t_cnt);
            __syncthreads();
        }
        for (int lt = 0; lt < t_cnt; ++lt) {
            const int i_t = t_base + lt;
            const int64_t tok = bos + i_t;
            const float4 fq = *reinterpret_cast<const float4*>(&s_q[lt][lane * 4]);
            const float4 fk = *reinterpret_cast<const float4*>(&s_k[lt][lane * 4]);
            const float decay = s_decay[lt];
            const float b_beta = s_beta[lt];

            float v_lane = 0.0f;
            if (lane < ROWS_PER_WARP) {
                const half vh = __ldg(v + tok * stride_v_t + i_hv * 128 + v_base + lane);
                v_lane = __half2float(vh);
                stash_v[(tok * HV + i_hv) * 128 + v_base + lane] = vh;
            }

            // 4-row parallel decay + dot_k (interleaves shfl_xor latency across ROWS_PER_WARP, 0-ULP exact)
            float dk[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                h[r].x *= decay;
                h[r].y *= decay;
                h[r].z *= decay;
                h[r].w *= decay;
                dk[r] = h[r].x * fk.x + h[r].y * fk.y + h[r].z * fk.z + h[r].w * fk.w;
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    dk[r] += __shfl_xor_sync(0xffffffffu, dk[r], s);
                }
            }

            float dq[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const float v_in = __shfl_sync(0xffffffffu, v_lane, r);
                const float v_upd = (v_in - dk[r]) * b_beta;
                h[r].x = fmaf(v_upd, fk.x, h[r].x);
                h[r].y = fmaf(v_upd, fk.y, h[r].y);
                h[r].z = fmaf(v_upd, fk.z, h[r].z);
                h[r].w = fmaf(v_upd, fk.w, h[r].w);
                dq[r] = h[r].x * fq.x + h[r].y * fq.y + h[r].z * fq.z + h[r].w * fq.w;
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    dq[r] += __shfl_xor_sync(0xffffffffu, dq[r], s);
                }
            }

            if (lane == 0) {
                half o_buf[ROWS_PER_WARP];
                float warp_sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    const half o_h = __float2half_rn(dq[r]);
                    o_buf[r] = o_h;
                    if constexpr (FUSE_NORM) {
                        const float of = __half2float(o_h);
                        warp_sq = fmaf(of, of, warp_sq);
                    }
                }
                half* o_row_ptr = out + (tok * HV + i_hv) * 128 + v_base;
                if constexpr (ROWS_PER_WARP == 4) {
                    uint2 packed;
                    half* ph = reinterpret_cast<half*>(&packed);
                    ph[0] = o_buf[0]; ph[1] = o_buf[1]; ph[2] = o_buf[2]; ph[3] = o_buf[3];
                    if constexpr (FUSE_NORM) {
                        st_u64_cg(reinterpret_cast<uint2*>(o_row_ptr), packed);
                    } else {
                        *reinterpret_cast<uint2*>(o_row_ptr) = packed;
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        if constexpr (FUSE_NORM) {
                            st_u16_cg(reinterpret_cast<uint16_t*>(o_row_ptr + r), __half_as_ushort(o_buf[r]));
                        } else {
                            o_row_ptr[r] = o_buf[r];
                        }
                    }
                }
                if constexpr (FUSE_NORM) {
                    s_warp_sq[warp_id][i_t] = warp_sq;
                }
            }
        }
    }

    if constexpr (FUSE_NORM) {
        __syncthreads();
        if (tid < T) {
            float cta_sq = s_warp_sq[0][tid];
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                cta_sq += s_warp_sq[w][tid];
            }
            atomicAdd(&sq_ws[(bos + tid) * HV + i_hv], cta_sq);
        }
        __syncthreads();

        __shared__ int s_is_last;
        const int done_idx = i_n * HV + i_hv;
        if (tid == 0) {
            const int prev = atom_acq_rel_add_s32(&tile_done[done_idx], 1);
            s_is_last = (prev == NUM_V_TILES - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ float s_rrms[16];
            if (tid < T) {
                const int64_t tok = bos + tid;
                const float sum_sq = ld_f32_cg(&sq_ws[tok * HV + i_hv]);
                sq_ws[tok * HV + i_hv] = 0.0f;
                s_rrms[tid] = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
            }
            __syncthreads();
            constexpr int C_ITERS = 128 / (NWARPS * 32);
            for (int i_t = 0; i_t < T; ++i_t) {
                const int64_t tok = bos + i_t;
                const float rrms = s_rrms[i_t];
                #pragma unroll
                for (int it = 0; it < C_ITERS; ++it) {
                    const int c = tid + it * (NWARPS * 32);
                    const float w_val = nw_is_fp32
                        ? __ldg(reinterpret_cast<const float*>(norm_w) + c)
                        : __half2float(__ldg(reinterpret_cast<const half*>(norm_w) + c));
                    half* o_ptr = out + (tok * HV + i_hv) * 128 + c;
                    const uint16_t raw_o = ld_u16_cg(reinterpret_cast<const uint16_t*>(o_ptr));
                    const float xv = __half2float(__ushort_as_half(raw_o));
                    const float zv = __half2float(__ldg(z + tok * stride_z_t + i_hv * 128 + c));
                    const float sig_z = 1.0f / (1.0f + expf(-zv));
                    const float gate = IS_SIGMOID_GATE ? sig_z : (zv * sig_z);
                    *o_ptr = __float2half_rn(xv * rrms * w_val * gate);
                }
            }
            __syncthreads();
            if (tid == 0) {
                atomicExch(&tile_done[done_idx], 0);
            }
        }
    }
}

// Single batched commit kernel across ALL GDN layers (e.g. 30 layers) and ALL C requests!
// Grid: (128 / (ROWS_PER_WARP * NWARPS), HV, num_layers * num_reqs)
// Reads h_init ONCE, replays exact num_accepted[i_n] steps in registers (0-ULP bit-exact),
// writes ONLY h_{num_accepted-1} ONCE!
template <int ROWS_PER_WARP, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) sm75_gdn_deferred_commit_all_layers_kernel(
    const int64_t* __restrict__ ssm_state_ptrs,  // [num_layers] device ptrs to each layer's ssm_state
    int64_t stride_state_slot,
    const float* __restrict__ stash_k_all,       // [num_layers, max_toks, H, 128]
    const half* __restrict__ stash_v_all,        // [num_layers, max_toks, HV, 128]
    const float* __restrict__ stash_decay_all,   // [num_layers, max_toks, HV]
    const float* __restrict__ stash_beta_all,    // [num_layers, max_toks, HV]
    const int32_t* __restrict__ stash_init,      // [num_layers, max_reqs]
    const int32_t* __restrict__ stash_final,     // [num_layers, max_reqs, stride_idx_seq]
    const int32_t* __restrict__ stash_bos,       // [max_reqs]
    const int32_t* __restrict__ stash_T,         // [max_reqs]
    const int32_t* __restrict__ stash_armed,     // [1] GPU-set active num_reqs (<=0 -> no-op)
    const int32_t* __restrict__ new_num_accepted,// [num_reqs] (1..T)
    const int32_t* __restrict__ pre_computed,    // [max_slots] int32 or nullptr (for align boundary)
    const int32_t* __restrict__ idx_mapping,     // [num_reqs] int32 or nullptr
    int mamba_block_size,                        // >0 iff align mode
    int num_layers,
    int num_reqs,
    int max_reqs,
    int max_toks,
    int stride_idx_seq,
    int H,
    int HV
) {
    constexpr int BV = ROWS_PER_WARP * NWARPS;
    const int armed_reqs = stash_armed[0];
    if (armed_reqs <= 0) return;
    const int i_v = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int ln = blockIdx.z;
    const int i_l = ln / num_reqs;
    const int i_n = ln - i_l * num_reqs;
    if (i_n >= armed_reqs) return;
    const int i_h = i_hv / (HV / H);

    const int32_t* l_init = stash_init + static_cast<int64_t>(i_l) * max_reqs;
    const int32_t* l_final = stash_final + static_cast<int64_t>(i_l) * max_reqs * stride_idx_seq;

    const int T = stash_T[i_n];
    const int init_idx = l_init[i_n];
    if (T <= 0 || init_idx <= 0) return;

    int a = new_num_accepted[i_n];
    if (a <= 0) return;
    if (a > T) a = T;
    const int dst_idx = l_final[i_n * stride_idx_seq + (a - 1)];
    if (dst_idx <= 0) return;

    // Exact align-mode block-boundary check (matches vLLM mamba_state_copy_boundary):
    // When accepting `a` tokens crosses a mamba_block_size boundary, ALSO commit the
    // exact boundary slot l_final[i_n, boundary_t] for postprocess_mamba_fused_kernel.
    int boundary_t = -1;
    int boundary_dst = 0;
    if (mamba_block_size > 0 && pre_computed != nullptr && idx_mapping != nullptr) {
        const int req_slot = idx_mapping[i_n];
        if (req_slot >= 0) {
            const int pre_c = pre_computed[req_slot];
            const int run_start = pre_c + 1;
            const int new_c = pre_c + a;
            const int aligned_c = (new_c / mamba_block_size) * mamba_block_size;
            if (aligned_c >= run_start) {
                const int bt = aligned_c - run_start;
                if (bt >= 0 && bt < a - 1) {
                    const int bdst = l_final[i_n * stride_idx_seq + bt];
                    if (bdst > 0) {
                        boundary_t = bt;
                        boundary_dst = bdst;
                    }
                }
            }
        }
    }

    const int bos = stash_bos[i_n];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int v_base = i_v * BV + warp_id * ROWS_PER_WARP;

    float* ssm_state = reinterpret_cast<float*>(ssm_state_ptrs[i_l]);
    const int64_t hv_state_off = static_cast<int64_t>(i_hv) * (128 * 128);
    const float* h0_base = ssm_state + static_cast<int64_t>(init_idx) * stride_state_slot + hv_state_off;
    float* dst_base = ssm_state + static_cast<int64_t>(dst_idx) * stride_state_slot + hv_state_off;

    float4 h[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int vr = v_base + r;
        h[r] = ld_f4_cs(reinterpret_cast<const float4*>(h0_base + static_cast<int64_t>(vr) * 128 + lane * 4));
    }

    const float* sk_layer = stash_k_all + static_cast<int64_t>(i_l) * max_toks * H * 128;
    const half* sv_layer = stash_v_all + static_cast<int64_t>(i_l) * max_toks * HV * 128;
    const float* sd_layer = stash_decay_all + static_cast<int64_t>(i_l) * max_toks * HV;
    const float* sb_layer = stash_beta_all + static_cast<int64_t>(i_l) * max_toks * HV;

    for (int i_t = 0; i_t < a; ++i_t) {
        const int64_t tok = static_cast<int64_t>(bos + i_t);
        const float4 fk = *reinterpret_cast<const float4*>(sk_layer + (tok * H + i_h) * 128 + lane * 4);
        const float decay = __ldg(sd_layer + tok * HV + i_hv);
        const float b_beta = __ldg(sb_layer + tok * HV + i_hv);
        float v_lane = 0.0f;
        if (lane < ROWS_PER_WARP) {
            v_lane = __half2float(__ldg(sv_layer + (tok * HV + i_hv) * 128 + v_base + lane));
        }
        float dk[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            h[r].x *= decay;
            h[r].y *= decay;
            h[r].z *= decay;
            h[r].w *= decay;
            dk[r] = h[r].x * fk.x + h[r].y * fk.y + h[r].z * fk.z + h[r].w * fk.w;
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                dk[r] += __shfl_xor_sync(0xffffffffu, dk[r], s);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const float v_in = __shfl_sync(0xffffffffu, v_lane, r);
            const float v_upd = (v_in - dk[r]) * b_beta;
            h[r].x = fmaf(v_upd, fk.x, h[r].x);
            h[r].y = fmaf(v_upd, fk.y, h[r].y);
            h[r].z = fmaf(v_upd, fk.z, h[r].z);
            h[r].w = fmaf(v_upd, fk.w, h[r].w);
        }
        if (__builtin_expect(i_t == boundary_t, 0)) {
            float* b_base = ssm_state + static_cast<int64_t>(boundary_dst) * stride_state_slot + hv_state_off;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int vr = v_base + r;
                st_f4_cs(reinterpret_cast<float4*>(b_base + static_cast<int64_t>(vr) * 128 + lane * 4), h[r]);
            }
        }
    }

    // Write ONLY the single final committed state h_{a-1}!
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int vr = v_base + r;
        st_f4_cs(reinterpret_cast<float4*>(dst_base + static_cast<int64_t>(vr) * 128 + lane * 4), h[r]);
    }
}

void sm75_gdn_decode_deferred_fwd_launch(
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor ssm_state,
    torch::Tensor cu_seqlens,
    torch::Tensor ssm_state_idx,
    c10::optional<torch::Tensor> num_accepted_opt,
    torch::Tensor out,
    torch::Tensor stash_k,
    torch::Tensor stash_v,
    torch::Tensor stash_decay,
    torch::Tensor stash_beta,
    torch::Tensor stash_init,
    torch::Tensor stash_final,
    torch::Tensor stash_bos,
    torch::Tensor stash_T,
    torch::Tensor stash_armed,
    bool record_meta,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t H,
    int64_t HV,
    double scale,
    double beta,
    double threshold,
    c10::optional<torch::Tensor> z_opt,
    int64_t stride_z_t,
    c10::optional<torch::Tensor> norm_w_opt,
    double eps,
    bool is_sigmoid_gate,
    c10::optional<torch::Tensor> sq_ws_opt,
    c10::optional<torch::Tensor> tile_done_opt,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt,
    int64_t cfg_mode = 2
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    const int N = static_cast<int>(cu_seqlens.size(0)) - 1;
    if (N <= 0) return;

    const bool cu_is_i64 = (cu_seqlens.scalar_type() == torch::kInt64);
    const bool idx_is_i64 = (ssm_state_idx.scalar_type() == torch::kInt64);
    const bool has_acc = num_accepted_opt.has_value() && num_accepted_opt->defined();
    const bool acc_is_i64 = has_acc && (num_accepted_opt->scalar_type() == torch::kInt64);
    const bool dt_is_fp32 = (dt_bias.scalar_type() == torch::kFloat32);
    const bool fuse_norm = z_opt.has_value() && z_opt->defined()
        && norm_w_opt.has_value() && norm_w_opt->defined()
        && sq_ws_opt.has_value() && sq_ws_opt->defined()
        && tile_done_opt.has_value() && tile_done_opt->defined();
    const bool nw_is_fp32 = fuse_norm && (norm_w_opt->scalar_type() == torch::kFloat32);
    const int64_t stride_idx_seq = (ssm_state_idx.dim() == 2) ? ssm_state_idx.stride(0) : 1;
    const int idx_cols = (ssm_state_idx.dim() == 2) ? static_cast<int>(ssm_state_idx.size(1)) : 1;
    const int64_t stride_stash_final = (stash_final.dim() == 2) ? stash_final.stride(0) : 1;
    const int32_t* active_m_ptr = (active_m_opt.has_value() && active_m_opt->defined())
        ? active_m_opt->data_ptr<int32_t>() : nullptr;
    const int active_m_len = (active_m_ptr != nullptr) ? static_cast<int>(active_m_opt->numel()) : 0;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* a_log_ptr = A_log.data_ptr<float>();
    const void* dt_ptr = dt_bias.data_ptr();
    const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
    const half* k_ptr = reinterpret_cast<const half*>(k.data_ptr<at::Half>());
    const half* v_ptr = reinterpret_cast<const half*>(v.data_ptr<at::Half>());
    const half* a_ptr = reinterpret_cast<const half*>(a.data_ptr<at::Half>());
    const half* b_ptr = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
    const half* z_ptr = fuse_norm ? reinterpret_cast<const half*>(z_opt->data_ptr<at::Half>()) : nullptr;
    const void* nw_ptr = fuse_norm ? norm_w_opt->data_ptr() : nullptr;
    const float* s_ptr = ssm_state.data_ptr<float>();
    const void* cu_ptr = cu_seqlens.data_ptr();
    const void* idx_ptr = ssm_state_idx.data_ptr();
    const void* acc_ptr = has_acc ? num_accepted_opt->data_ptr() : nullptr;
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    float* sq_ptr = fuse_norm ? sq_ws_opt->data_ptr<float>() : nullptr;
    int32_t* td_ptr = fuse_norm ? tile_done_opt->data_ptr<int32_t>() : nullptr;

    // Winning RPW=4, NWARPS=4 -> BV=16, 8 v-tiles x HV x N
    auto launch = [&](auto fn_tag, auto sg_tag, auto dt_tag) {
        constexpr bool FN = decltype(fn_tag)::value;
        constexpr bool SG = decltype(sg_tag)::value;
        constexpr bool DT = decltype(dt_tag)::value;
        dim3 grid(8, static_cast<unsigned int>(HV), static_cast<unsigned int>(N));
        sm75_gdn_decode_deferred_fwd_kernel<4, 4, true, FN, SG, DT><<<grid, 128, 0, stream>>>(
            a_log_ptr, dt_ptr, q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, z_ptr, nw_ptr, s_ptr,
            cu_ptr, idx_ptr, acc_ptr, out_ptr, sq_ptr, td_ptr,
            stash_k.data_ptr<float>(),
            reinterpret_cast<half*>(stash_v.data_ptr<at::Half>()),
            stash_decay.data_ptr<float>(),
            stash_beta.data_ptr<float>(),
            stash_init.data_ptr<int32_t>(),
            stash_final.data_ptr<int32_t>(),
            stash_bos.data_ptr<int32_t>(),
            stash_T.data_ptr<int32_t>(),
            stash_armed.data_ptr<int32_t>(),
            record_meta, N,
            stride_q_t, stride_k_t, stride_v_t, stride_a_t, stride_b_t, stride_z_t,
            ssm_state.stride(0), stride_idx_seq, idx_cols, stride_stash_final,
            static_cast<int>(H), static_cast<int>(HV),
            static_cast<float>(scale), static_cast<float>(beta), static_cast<float>(threshold),
            static_cast<float>(eps),
            cu_is_i64, idx_is_i64, acc_is_i64, nw_is_fp32,
            active_m_ptr, active_m_len);
    };
    if (fuse_norm) {
        if (is_sigmoid_gate) {
            if (dt_is_fp32) launch(std::true_type{}, std::true_type{}, std::true_type{});
            else launch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (dt_is_fp32) launch(std::true_type{}, std::false_type{}, std::true_type{});
            else launch(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (dt_is_fp32) launch(std::false_type{}, std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_gdn_deferred_commit_all_layers_launch(
    torch::Tensor ssm_state_ptrs,
    int64_t stride_state_slot,
    torch::Tensor stash_k_all,
    torch::Tensor stash_v_all,
    torch::Tensor stash_decay_all,
    torch::Tensor stash_beta_all,
    torch::Tensor stash_init,
    torch::Tensor stash_final,
    torch::Tensor stash_bos,
    torch::Tensor stash_T,
    torch::Tensor stash_armed,
    torch::Tensor new_num_accepted,
    int64_t num_reqs,
    int64_t H,
    int64_t HV,
    c10::optional<torch::Tensor> pre_computed_opt = c10::nullopt,
    c10::optional<torch::Tensor> idx_mapping_opt = c10::nullopt,
    int64_t mamba_block_size = 0
) {
    if (num_reqs <= 0) return;
    const c10::cuda::CUDAGuard device_guard(stash_k_all.device());
    const int num_layers = static_cast<int>(ssm_state_ptrs.numel());
    const int max_reqs = static_cast<int>(stash_init.size(1));
    const int max_toks = static_cast<int>(stash_k_all.size(1));
    const int stride_idx_seq = static_cast<int>(stash_final.size(2));
    const int32_t* pre_ptr = (pre_computed_opt.has_value() && pre_computed_opt->defined())
        ? pre_computed_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* idx_ptr = (idx_mapping_opt.has_value() && idx_mapping_opt->defined())
        ? idx_mapping_opt->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid(8, static_cast<unsigned int>(HV), static_cast<unsigned int>(num_layers * num_reqs));
    sm75_gdn_deferred_commit_all_layers_kernel<4, 4><<<grid, 128, 0, stream>>>(
        ssm_state_ptrs.data_ptr<int64_t>(),
        stride_state_slot,
        stash_k_all.data_ptr<float>(),
        reinterpret_cast<const half*>(stash_v_all.data_ptr<at::Half>()),
        stash_decay_all.data_ptr<float>(),
        stash_beta_all.data_ptr<float>(),
        stash_init.data_ptr<int32_t>(),
        stash_final.data_ptr<int32_t>(),
        stash_bos.data_ptr<int32_t>(),
        stash_T.data_ptr<int32_t>(),
        stash_armed.data_ptr<int32_t>(),
        new_num_accepted.data_ptr<int32_t>(),
        pre_ptr,
        idx_ptr,
        static_cast<int>(mamba_block_size),
        num_layers,
        static_cast<int>(num_reqs),
        max_reqs,
        max_toks,
        stride_idx_seq,
        static_cast<int>(H),
        static_cast<int>(HV));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
