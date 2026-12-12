// SPDX-License-Identifier: Apache-2.0
// Phase 9 Wave 3B-2: SMEM-Staged Bank-Conflict-Free M=9..32 Fused HC-TP2 (V2)
// Upgrades over fused_hc_tp2_smallm_1k_kernel (0-ULP bit-exact, identical IPC protocol):
//   1. Phase 2A: Stages 512 cols of xn_scratch per step via coalesced 128-bit ld.global.cg.v4.u32
//      into bank-conflict-free SMEM s_x[MGroups*8][520] (stride 520 halfs = 260 u32s -> 0-way conflict),
//      replacing 32 scalar ld.global.cg.u32 L2 loads/thread/step with 8 coalesced uint4 loads/step.
//   2. Phase 2B & 3B: Unions s_part[8][MGroups*8][16] + s_xn_mix[MGroups*8][4][16] with s_x and sLR,
//      cutting 16 barriers down to 4 and engaging all 256 threads in both epilogues.
//   3. Phase 3A: Pads sLR_local/sLR_peer stride to 136 halfs (68 u32s -> 0-way bank conflict).
//   4. Phase 3B: Replaces 16 scalar ld.global.cg.u16 loads of xn_scratch with 1 coalesced 128-bit
//      ld.global.cg.v4.u32 load per thread into s_xn_mix.
// Total static SMEM for MGroups=4 (M<=32): 34.4 KB <= 48 KB (SM75/86/89, zero occupancy loss).
#pragma once

namespace sm75_hc_fused {

template <bool HAS_COMBINE, bool HAS_INJ, bool USE_COMBINE_OUT, bool PREPUSHED, int MGroups>
__global__ void __launch_bounds__(256) fused_hc_tp2_medm_v2_kernel(
    const __half* __restrict__ prev_out,     // [M, 2048] or nullptr
    const __half* __restrict__ residual,     // [M, 8192]
    const __half* __restrict__ prev_inj,     // [M, 4] or nullptr
    const __half* __restrict__ norm_w,       // [8192]
    __half* __restrict__ out_residual,       // [M, 8192] (unused if !HAS_COMBINE)
    __half* __restrict__ xn_scratch,         // [kMaxSmHcTokens, 8192] (L2-hot!)
    const uint8_t* __restrict__ wd_packed,
    const uint4* __restrict__ wd_escapes,
    uint32_t wd_base_x4,
    const uint8_t* __restrict__ wu_packed,
    const uint4* __restrict__ wu_escapes,
    uint32_t wu_base_x4,
    __half* __restrict__ out_block_in,       // [M, 2048]
    __half* __restrict__ out_inj,            // [M, 4] or nullptr
    __half* __restrict__ lr_local_buf,       // [kMaxSmHcTokens, 128] L2-hot scratch
    float* __restrict__ ws_down,             // [9, 8, kMaxSmHcTokens * 16]
    int32_t* __restrict__ td_down,           // [9]
    uint32_t* __restrict__ d_sync,           // [0..3]=xn_ready, [4..7]=lr_ready, [8..39]=td_row, [40]=td_pp
    uint4* __restrict__ peer_sm_pp_u4,       // [4][kMaxSmHcTokens * 256]
    uint4* __restrict__ local_sm_pp_u4,      // [4][kMaxSmHcTokens * 256]
    uint4* __restrict__ sm_peer_lr_u4,       // [4][kMaxSmHcTokens * 16]
    uint4* __restrict__ sm_local_lr_u4,      // [4][kMaxSmHcTokens * 16]
    uint4* __restrict__ sm_peer_out_u4,      // [2][kMaxSmHcTokens * 128]
    uint4* __restrict__ sm_local_out_u4,     // [2][kMaxSmHcTokens * 128]
    uint32_t* __restrict__ d_sm_pp_seq,      // [1]
    uint32_t* __restrict__ d_sm_hc_seq,      // [68]
    int M,
    int tp_rank,
    float eps) {
  constexpr int kKB = 128;  // K=8192 / 64
  constexpr int Warps = 8;
  constexpr int kMaxM = hvllm::kMaxSmHcTokens;
  constexpr int kMMax = MGroups * 8;
  constexpr int kPhase1Stride = USE_COMBINE_OUT ? 68 : 64;
  constexpr int kTdPpIdx = 8 + kMaxM;
  const int bx = blockIdx.x;  // 0..67
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint32_t seq = d_sm_hc_seq[bx];
  const uint32_t s4 = seq & 3U;
  const uint32_t s2 = seq & 1U;
  const bool is_inj = (bx >= 64);

  if constexpr (!USE_COMBINE_OUT) {
    if (is_inj) {
      if (tid == 0) d_sm_hc_seq[bx] = seq + 1U;
      return;
    }
  }

  // Unioned SMEM: max(33.3 KB, 20.5 KB, 17.4 KB) + 1 KB = 34.4 KB (MGroups=4)
  union SharedBuf {
    __half s_x[kMMax][520];
    struct {
      float s_part[Warps][kMMax][16];
      __half s_xn_mix[kMMax][4][16];
    } red;
    struct {
      __half sLR_local[kMMax][136];
      __half sLR_peer[kMMax][136];
    } lr;
  };
  __shared__ __align__(16) SharedBuf smem;
  __shared__ __align__(16) __half s_lr_out[kMMax][16];
  __shared__ float s_norm[8];
  __shared__ float s_rrms;
  __shared__ int s_last_row;
  __shared__ int s_is_last;

  // -------------------------------------------------------------------------
  // PHASE 1: Strided Combine (+ NVLink AllReduce/Prepush) + RMSNorm across active CTAs
  // -------------------------------------------------------------------------
  const int lt = is_inj ? 8 : (bx >> 3);
  const int sk = is_inj ? (bx - 64) : (bx & 7);
  const int split_k = is_inj ? 4 : 8;
  const int wt = is_inj ? 16 : (tp_rank * 8 + lt);
  const int chunk = is_inj ? 32 : 16;
  const int k_begin = sk * chunk;
  const uint8_t* wd_first =
      wd_packed + (static_cast<size_t>(wt) * kKB + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 wd_p0[3];
  const int phase1_tasks = M * 4;
  if (bx >= phase1_tasks) {
    wd_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wd_first));
    wd_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wd_first + kPlaneBytes));
    wd_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wd_first + 2 * kPlaneBytes));
  }

  if (bx < phase1_tasks) {
    const uint32_t pp_seq = HAS_COMBINE ? d_sm_pp_seq[0] : 0U;
    for (int task = bx; task < phase1_tasks; task += kPhase1Stride) {
      const int tok = task >> 2;
      const int s_id = task & 3;
      const size_t res_u4_idx = (static_cast<size_t>(tok) * 4 + s_id) * 256 + tid;
      const uint4 res_u4 = reinterpret_cast<const uint4*>(residual)[res_u4_idx];
      const uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w) + static_cast<size_t>(s_id) * 256 + tid);
      uint4 out_u4;
      float sq = 0.0f;

      if constexpr (HAS_COMBINE) {
        const size_t pp_idx = (static_cast<size_t>(pp_seq & 3U) * kMaxM + tok) * 256 + tid;
        const uint4 xl_u4 = reinterpret_cast<const uint4*>(prev_out)[static_cast<size_t>(tok) * 256 + tid];
        if constexpr (!PREPUSHED) {
          if (s_id == 0) {
            st_vol_u4(peer_sm_pp_u4 + pp_idx, clear_pos_zero_u4(xl_u4));
          }
        }
        const float isc = HAS_INJ
            ? (2.0f / (1.0f + expf(-__half2float(prev_inj[tok * 4 + s_id]) * 0.25f)))
            : 1.0f;

        uint4 xr_u4;
        uint64_t spin_pp = 0ULL;
        while (true) {
          xr_u4 = ld_vol_u4(local_sm_pp_u4 + pp_idx);
          if (!has_pos_zero_u4(xr_u4) || ++spin_pp >= hvllm::kDefaultSpinLimit) break;
        }
        __syncthreads();
        if (tid == 0) {
          const int prev_r = atom_acq_rel_add_s32(reinterpret_cast<int32_t*>(&d_sync[8 + tok]), 1);
          s_last_row = (prev_r == 3) ? 1 : 0;
        }
        __syncthreads();
        if (s_last_row) {
          const uint4 zero_u4 = {0u, 0u, 0u, 0u};
          st_vol_u4(local_sm_pp_u4 + pp_idx, zero_u4);
          __syncthreads();
          if (tid == 0) {
            atomicExch(reinterpret_cast<int32_t*>(&d_sync[8 + tok]), 0);
            if (atom_acq_rel_add_s32(reinterpret_cast<int32_t*>(&d_sync[kTdPpIdx]), 1) == M - 1) {
              atomicExch(reinterpret_cast<int32_t*>(&d_sync[kTdPpIdx]), 0);
              atomicExch(&d_sm_pp_seq[0], pp_seq + 1U);
            }
          }
        }

        const half2* xl_h2 = reinterpret_cast<const half2*>(&xl_u4);
        const half2* xr_h2 = reinterpret_cast<const half2*>(&xr_u4);
        const half2* r_h2 = reinterpret_cast<const half2*>(&res_u4);
        half2* o_h2 = reinterpret_cast<half2*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 bf = __half22float2(__hadd2(xl_h2[i], xr_h2[i]));
          const float2 rf = __half22float2(r_h2[i]);
          const __half h0 = __float2half(rf.x + bf.x * isc);
          const __half h1 = __float2half(rf.y + bf.y * isc);
          o_h2[i] = __halves2half2(h0, h1);
          const float f0 = __half2float(h0);
          const float f1 = __half2float(h1);
          sq = fmaf(f0, f0, sq);
          sq = fmaf(f1, f1, sq);
        }
        reinterpret_cast<uint4*>(out_residual)[res_u4_idx] = out_u4;
      } else {
        out_u4 = res_u4;
        const half2* o_h2 = reinterpret_cast<const half2*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 vf = __half22float2(o_h2[i]);
          sq = fmaf(vf.x, vf.x, sq);
          sq = fmaf(vf.y, vf.y, sq);
        }
      }

#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
      if (lane == 0) s_norm[warp] = sq;
      __syncthreads();
      if (tid == 0) {
        float tot = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] +
                    s_norm[4] + s_norm[5] + s_norm[6] + s_norm[7];
        s_rrms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
      }
      __syncthreads();

      const float rrms = s_rrms;
      const half2* o_h2 = reinterpret_cast<const half2*>(&out_u4);
      const half2* nw_h2 = reinterpret_cast<const half2*>(&nw_u4);
      uint4 xn_u4;
      half2* x_h2 = reinterpret_cast<half2*>(&xn_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 vf = __half22float2(o_h2[i]);
        const float2 wf = __half22float2(nw_h2[i]);
        float y0 = vf.x * rrms;
        float y1 = vf.y * rrms;
        y0 = fmaf(y0, wf.x, y0);
        y1 = fmaf(y1, wf.y, y1);
        x_h2[i] = __halves2half2(__float2half(y0), __float2half(y1));
      }
      st_cg_u4(reinterpret_cast<uint4*>(xn_scratch) + res_u4_idx, xn_u4);
      __syncthreads();
      if (tid == 0) {
        atom_rel_add_u32(&d_sync[s4], 1u);
      }
      if (task + kPhase1Stride < phase1_tasks) __syncthreads();
    }

    wd_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wd_first));
    wd_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wd_first + kPlaneBytes));
    wd_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wd_first + 2 * kPlaneBytes));
  }

  if (tid == 0) {
    hvllm::db_wait_ge_u32(&d_sync[s4], static_cast<uint32_t>(phase1_tasks));
  }
  __syncthreads();

  // -------------------------------------------------------------------------
  // PHASE 2A: HC_Down MMA with SMEM-staged xn_scratch (0-way bank conflict!)
  // -------------------------------------------------------------------------
  float acc_d[MGroups][4]{};
  const int n_steps = chunk / Warps;  // 2 for bx<64, 4 for is_inj
  const int total_u4 = M * 64;
  {
    uint4 cur[3] = {wd_p0[0], wd_p0[1], wd_p0[2]};
    for (int step = 0; step < n_steps; ++step) {
      if (step > 0) __syncthreads();
      const int k_step_base = (k_begin + step * Warps) * 64;
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int tok = idx >> 6;
        const int col_u4 = idx & 63;
        reinterpret_cast<uint4*>(&smem.s_x[tok][0])[col_u4] = ld_cg_u4(
            reinterpret_cast<const uint4*>(xn_scratch + static_cast<size_t>(tok) * 8192 + k_step_base) + col_u4);
      }
      __syncthreads();

      uint32_t a[4][4];
      decode_fp16_fragments_4(cur, wd_base_x4, wd_escapes, a);
      if (step + 1 < n_steps) {
        const uint8_t* ptr = wd_first + static_cast<size_t>((step + 1) * Warps) * kSuperAtomBytes;
        cur[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
        cur[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
        cur[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
      }
      const int warp_col_base = warp * 64 + 2 * t;
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int c_off = warp_col_base + atom * 16;
#pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          const int tok_x = min(M - 1, mg * 8 + g);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_x[tok_x][c_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_x[tok_x][c_off + 8]);
          mma_fp16_1688(acc_d[mg], a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc_d[mg], a[atom][2], a[atom][3], b1);
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // PHASE 2B: Single-Barrier Warp Reduction -> ws_down + SiLU + NVLink Push
  // -------------------------------------------------------------------------
  __syncthreads();  // finish reading smem.s_x before switching union to smem.red
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    smem.red.s_part[warp][mg * 8 + 2 * t][g] = acc_d[mg][0];
    smem.red.s_part[warp][mg * 8 + 2 * t + 1][g] = acc_d[mg][1];
    smem.red.s_part[warp][mg * 8 + 2 * t][g + 8] = acc_d[mg][2];
    smem.red.s_part[warp][mg * 8 + 2 * t + 1][g + 8] = acc_d[mg][3];
  }
  __syncthreads();

  constexpr int kWsRowStride = kMaxM * 16;  // 512 floats
  const int m16 = M * 16;
  float* my_ws = ws_down + (static_cast<size_t>(lt) * 8 + sk) * kWsRowStride;
  for (int i = tid; i < m16; i += 256) {
    const int m_i = i >> 4;
    const int col = i & 15;
    float sum = smem.red.s_part[0][m_i][col];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += smem.red.s_part[w][m_i][col];
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(my_ws + i), "f"(sum) : "memory");
  }
  __syncthreads();

  if (tid == 0) {
    const int prev = atom_acq_rel_add_s32(&td_down[lt], 1);
    s_is_last = (prev == split_k - 1) ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    for (int i = tid; i < m16; i += 256) {
      const int m_i = i >> 4;
      const int col = i & 15;
      float sum = 0.0f;
      const float* base_ws = ws_down + static_cast<size_t>(lt) * 8 * kWsRowStride + i;
      for (int s_i = 0; s_i < split_k; ++s_i) {
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(base_ws + s_i * kWsRowStride));
        sum += v;
      }
      const __half raw_h = __float2half_rn(sum);
      if (!is_inj) {
        const float xv = __half2float(raw_h) * 0.25f;
        s_lr_out[m_i][col] = __float2half_rn(xv / (1.0f + expf(-xv)));
      } else if constexpr (USE_COMBINE_OUT) {
        if (col < 4) out_inj[m_i * 4 + col] = raw_h;
      }
    }
    __syncthreads();
    if (!is_inj && tid < M * 2) {
      const int m_i = tid >> 1;
      const int u2 = tid & 1;
      const uint4 v = reinterpret_cast<const uint4*>(&s_lr_out[m_i][0])[u2];
      st_cg_u4(reinterpret_cast<uint4*>(lr_local_buf) + m_i * 16 + lt * 2 + u2, v);
      uint4* peer_slot = sm_peer_lr_u4 + static_cast<size_t>(s4) * (kMaxM * 16);
      st_vol_u4(peer_slot + m_i * 16 + lt * 2 + u2, clear_pos_zero_u4(v));
    }
    __syncthreads();
    if (tid == 0) {
      atomicExch(&td_down[lt], 0);
      if (!is_inj) {
        atom_rel_add_u32(&d_sync[4 + s4], 1u);
      }
    }
  }

  if (is_inj) {
    if (tid == 0) d_sm_hc_seq[bx] = seq + 1U;
    return;
  }

  // -------------------------------------------------------------------------
  // PHASE 3A: HC_Up MMA (bank-conflict-free sLR[kMMax][136]!)
  // -------------------------------------------------------------------------
  if (bx == 0) {
    const uint32_t clr_s4 = (seq + 2U) & 3U;
    const uint4 zero_u4 = {0u, 0u, 0u, 0u};
    for (int i = tid; i < kMaxM * 16; i += 256) {
      st_vol_u4(sm_local_lr_u4 + static_cast<size_t>(clr_s4) * (kMaxM * 16) + i, zero_u4);
    }
    if (tid == 0) {
      d_sync[clr_s4] = 0u;
      d_sync[4 + clr_s4] = 0u;
    }
  }

  const int h_tile_off = tp_rank * 64;
  const int kb_local_0 = tp_rank * 2;
  const int kb_peer_0 = (1 - tp_rank) * 2;

  const int s_stream = warp >> 1;
  const int kh_idx = warp & 1;
  const int kb_base = (kh_idx == 0) ? kb_local_0 : kb_peer_0;
  const int tile = s_stream * 128 + h_tile_off + bx;
  const uint8_t* wu_tile_base =
      wu_packed + (static_cast<size_t>(tile) * 4 + kb_base) * kSuperAtomBytes + lane * 16;

  uint4 wu_p0[3], wu_p1[3];
  wu_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base));
  wu_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kPlaneBytes));
  wu_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + 2 * kPlaneBytes));
  wu_p1[0] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes));
  wu_p1[1] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes + kPlaneBytes));
  wu_p1[2] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes + 2 * kPlaneBytes));

  if (tid == 0) {
    hvllm::db_wait_ge_u32(&d_sync[4 + s4], 8u);
  }
  if (tid >= 32) {
    const uint4* lr_slot = sm_local_lr_u4 + static_cast<size_t>(s4) * (kMaxM * 16);
    for (int u = tid - 32; u < m16; u += 224) {
      uint4 pv;
      uint64_t spin_lr = 0ULL;
      while (true) {
        pv = ld_vol_u4(lr_slot + u);
        if (!has_pos_zero_u4(pv) || ++spin_lr >= hvllm::kDefaultSpinLimit) break;
      }
      const int tok = u >> 4;
      const int c16 = u & 15;
      reinterpret_cast<uint4*>(&smem.lr.sLR_peer[tok][0])[c16] = pv;
    }
  }
  __syncthreads();
  for (int u = tid; u < m16; u += 256) {
    const int tok = u >> 4;
    const int c16 = u & 15;
    reinterpret_cast<uint4*>(&smem.lr.sLR_local[tok][0])[c16] =
        ld_cg_u4(reinterpret_cast<const uint4*>(lr_local_buf) + u);
  }
  __syncthreads();

  float acc_u[MGroups][4]{};
  const __half* sLR_my[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok_x = min(M - 1, mg * 8 + g);
    sLR_my[mg] = (kh_idx == 0) ? &smem.lr.sLR_local[tok_x][0] : &smem.lr.sLR_peer[tok_x][0];
  }
  {
    uint32_t a0[4][4];
    decode_fp16_fragments_4(wu_p0, wu_base_x4, wu_escapes, a0);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = atom * 16 + 2 * t;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0 + 8);
        mma_fp16_1688(acc_u[mg], a0[atom][0], a0[atom][1], b0);
        mma_fp16_1688(acc_u[mg], a0[atom][2], a0[atom][3], b1);
      }
    }
  }
  {
    uint32_t a1[4][4];
    decode_fp16_fragments_4(wu_p1, wu_base_x4, wu_escapes, a1);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = 64 + atom * 16 + 2 * t;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0 + 8);
        mma_fp16_1688(acc_u[mg], a1[atom][0], a1[atom][1], b0);
        mma_fp16_1688(acc_u[mg], a1[atom][2], a1[atom][3], b1);
      }
    }
  }

  // -------------------------------------------------------------------------
  // PHASE 3B: Single-Barrier Coalesced 128-bit xn_scratch Load + Gate Mix + AllGather
  // -------------------------------------------------------------------------
  __syncthreads();  // finish reading smem.lr before switching union to smem.red
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    smem.red.s_part[warp][mg * 8 + 2 * t][g] = acc_u[mg][0];
    smem.red.s_part[warp][mg * 8 + 2 * t + 1][g] = acc_u[mg][1];
    smem.red.s_part[warp][mg * 8 + 2 * t][g + 8] = acc_u[mg][2];
    smem.red.s_part[warp][mg * 8 + 2 * t + 1][g + 8] = acc_u[mg][3];
  }
  // All 256 threads load M*4*16 halfs = M*8 uint4s of xn_scratch via coalesced 128-bit ld_cg_u4!
  const int total_xn_u4 = M * 8;
  for (int idx = tid; idx < total_xn_u4; idx += 256) {
    const int m_i = idx >> 3;
    const int s = (idx >> 1) & 3;
    const int u2 = idx & 1;
    const uint4* xp = reinterpret_cast<const uint4*>(
        xn_scratch + (static_cast<size_t>(m_i) * 4 + s) * 2048 + (h_tile_off + bx) * 16) + u2;
    reinterpret_cast<uint4*>(&smem.red.s_xn_mix[m_i][s][0])[u2] = ld_cg_u4(xp);
  }
  __syncthreads();

  for (int i = tid; i < m16; i += 256) {
    const int m_i = i >> 4;
    const int col = i & 15;
    float mix_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float gsum = smem.red.s_part[s * 2 + 0][m_i][col] + smem.red.s_part[s * 2 + 1][m_i][col];
      const float gf = __half2float(__float2half_rn(gsum));
      const float xnv = __half2float(smem.red.s_xn_mix[m_i][s][col]);
      mix_sum += (1.0f / (1.0f + expf(-gf))) * xnv;
    }
    s_lr_out[m_i][col] = __float2half_rn(mix_sum * 0.25f);
  }
  __syncthreads();

  if (tid < M * 2) {
    const int m_i = tid >> 1;
    const int u2 = tid & 1;
    const size_t ipc_idx = (static_cast<size_t>(s2) * kMaxM + m_i) * 128 + static_cast<size_t>(bx) * 2 + u2;
    const uint4 my_v = reinterpret_cast<const uint4*>(&s_lr_out[m_i][0])[u2];
    uint4* out_u4 = reinterpret_cast<uint4*>(out_block_in);
    out_u4[static_cast<size_t>(m_i) * 256 + static_cast<size_t>(tp_rank) * 128 + bx * 2 + u2] = my_v;
    st_vol_u4(sm_peer_out_u4 + ipc_idx, clear_pos_zero_u4(my_v));
    uint4 peer_v;
    uint64_t spin_out = 0ULL;
    while (true) {
      peer_v = ld_vol_u4(sm_local_out_u4 + ipc_idx);
      if (!has_pos_zero_u4(peer_v) || ++spin_out >= hvllm::kDefaultSpinLimit) break;
    }
    const uint4 zero_u4 = {0u, 0u, 0u, 0u};
    st_vol_u4(sm_local_out_u4 + ipc_idx, zero_u4);
    out_u4[static_cast<size_t>(m_i) * 256 + static_cast<size_t>(1 - tp_rank) * 128 + bx * 2 + u2] = peer_v;
    if (tid == 0) {
      d_sm_hc_seq[bx] = seq + 1U;
    }
  }
}

}  // namespace sm75_hc_fused
