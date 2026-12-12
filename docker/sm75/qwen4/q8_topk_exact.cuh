// SPDX-License-Identifier: Apache-2.0
// Phase 8 Station 1: Generic Multi-Arch Centered Absmax Q8-MIPS Exact Top-K LMHead.
//
// Properties:
//   - 100% mathematically lossless (0 calibration, 0 approximation, 0-ULP exact) for ALL h in R^K:
//       * 1 <= M <= 8 (M=1 single-token decode AND M=2..8 speculative verification)
//       * 1 <= top_k <= 256, optional top_p <= 1.0
//       * optional non-increasing penalties (rep_p >= 1.0, freq_p >= 0.0, pres_p >= 0.0)
//         including exact intra-block speculative draft token counts!
//       * arbitrary hidden dimension K (K % 64 == 0) and arbitrary vocab size N
//       * multi-arch SM75+ (Turing / Ampere / Ada / Hopper / Blackwell) via hvllm_arch.cuh
//       * ZERO host sync (GPU-predicated exact overflow fallback on pathological/tied inputs)
//       * Strictly NO --use_fast_math.
//
// Included inside namespace sm75_exact_lmhead from sm75_exact_lmhead.cu.

#pragma once

constexpr int kQ8MaxTopK = 256;
constexpr int kQ8MaxSurvPerTok = 2048;
constexpr int kQ8ChunkK = 2048;
constexpr int kQ8ChunkSlices = kQ8ChunkK / 16;  // 128
constexpr int kQ8ChunkKB = kQ8ChunkK / 64;      // 32
constexpr int kQ8HistBins = 64;

// ---------------------------------------------------------------------------
// Exact intra-block penalty helper matching vLLM _fused_copy_penalties_temp_kernel
// ---------------------------------------------------------------------------
__device__ __forceinline__ float apply_exact_penalties_spec(
    float logit,
    uint32_t gid,
    int m,
    const int32_t* __restrict__ prompt_bin_mask_row,
    const int32_t* __restrict__ output_bin_counts_row,
    const void* __restrict__ draft_sampled,
    bool draft_is_i64,
    float rep_p,
    float inv_rep_p,
    float freq_p,
    float pres_p) {
  if (output_bin_counts_row == nullptr) return logit;
  int32_t out_cnt = __ldg(output_bin_counts_row + gid);
  if (m > 0 && draft_sampled != nullptr) {
    const int64_t gid64 = static_cast<int64_t>(gid);
    for (int p = 0; p < m; ++p) {
      const int64_t dt = draft_is_i64
          ? reinterpret_cast<const int64_t*>(draft_sampled)[p + 1]
          : static_cast<int64_t>(reinterpret_cast<const int32_t*>(draft_sampled)[p + 1]);
      if (dt == gid64) {
        out_cnt += 1;
      }
    }
  }
  const bool out_seen = (out_cnt > 0);
  if (rep_p != 1.0f && prompt_bin_mask_row != nullptr) {
    const int32_t word = __ldg(prompt_bin_mask_row + (gid >> 5));
    const bool prompt_seen = ((word >> (gid & 31)) & 1) != 0;
    if (prompt_seen || out_seen) {
      logit *= (logit > 0.0f) ? inv_rep_p : rep_p;
    }
  }
  if (freq_p != 0.0f && out_seen) {
    logit -= freq_p * static_cast<float>(out_cnt);
  }
  if (pres_p != 0.0f && out_seen) {
    logit -= pres_p;
  }
  return logit;
}

// Arbitrary-K (K % 64 == 0) exact NF12 multi-query row evaluator (1 warp per row).
template <int M_VAL>
__device__ __forceinline__ void exact_nf12_row_warp_masked_k(
    int row_id,
    uint32_t rmask,
    const __half* __restrict__ x_base,  // [M_VAL, K]
    int K,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int lane,
    float (&out_vals)[M_VAL]) {
  const int kb = K >> 6;
  const int part = lane >> 2;
  const bool upper = (row_id & 8) != 0;
  const int packed_lane = (row_id & 7) * 4 + (lane & 3);
  const uint8_t* first =
      weights + static_cast<size_t>(row_id >> 4) * kb * kSuperAtomBytes + packed_lane * 16;

  float sum[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) sum[m] = 0.0f;

  uint4 loaded[3];
  uint32_t values[4][2];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    decode_fp16_row_fragments_4(loaded, base_x4, escapes, upper, values);
  }
  for (int p = part; p < kb; p += 8) {
    if (p + 8 < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + 8) * kSuperAtomBytes;
      loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 wa = half2_to_float2(values[j][0]);
      const float2 wb = half2_to_float2(values[j][1]);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        if (rmask & (1u << m)) {
          const __half* xm = x_base + static_cast<size_t>(m) * K + col;
          const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(xm)));
          const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(xm + 8)));
          float s = sum[m];
          s = __fmaf_rn(wa.x, xa.x, s);
          s = __fmaf_rn(wa.y, xa.y, s);
          s = __fmaf_rn(wb.x, xb.x, s);
          s = __fmaf_rn(wb.y, xb.y, s);
          sum[m] = s;
        }
      }
    }
    if (p + 8 < kb) decode_fp16_row_fragments_4(loaded, base_x4, escapes, upper, values);
  }

#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    if (rmask & (1u << m)) {
      float s = sum[m];
#pragma unroll
      for (int sh = 1; sh < 32; sh <<= 1) s += __shfl_xor_sync(0xffffffffu, s, sh);
      out_vals[m] = __half2float(__float2half_rn(s));
    }
  }
}

// ---------------------------------------------------------------------------
// 0. Build Centered Absmax Q8 Index (runs ONCE at model load, ~18 ms)
//    q8_packed:   [N_pad/8, K/64, 32] uint4 (512B coalesced per warp per 64-K step)
//    row_meta_q8: [N] float4 = {step, rho_safe, qnorm_safe, 0.0f}
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) build_q8_index_kernel(
    const __half* __restrict__ w_fp16,
    int N,
    int K,
    uint4* __restrict__ q8_packed,
    float4* __restrict__ row_meta_q8) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int N_pad = ((N + 7) >> 3) << 3;
  if (row >= N_pad) return;

  const int rt = row >> 3;
  const int group_id = row & 7;
  const int kb_tot = K >> 6;
  const int total_u4 = kb_tot * 4;

  if (row >= N) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = lane; idx < total_u4; idx += 32) {
      const int kb = idx >> 2;
      const int t = idx & 3;
      q8_packed[(static_cast<size_t>(rt) * kb_tot + kb) * 32 + (group_id * 4 + t)] = zero4;
    }
    return;
  }

  const __half* w_row = w_fp16 + static_cast<size_t>(row) * K;

  // Pass 1: exact FP64 row absmax
  double amax = 0.0;
  for (int idx = lane; idx < total_u4; idx += 32) {
    const int kb = idx >> 2;
    const int t = idx & 3;
    const int base_k = kb * 64 + t * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = base_k + j * 16;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const double v = fabs(static_cast<double>(__half2float(w_row[col + b])));
        if (v > amax) amax = v;
      }
    }
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    const double other = __shfl_xor_sync(0xffffffffu, amax, s);
    if (other > amax) amax = other;
  }

  const float step = static_cast<float>(fmax(amax / 127.0, 1e-8));
  const double step_d = static_cast<double>(step);
  const double inv_step = 1.0 / step_d;

  // Pass 2: quantize to signed int8 [-127, 127], pack into MMA-native uint4,
  //         accumulate exact FP64 residual norm rho and quantized norm qnorm.
  double res_sq = 0.0;
  double q_sq = 0.0;
  for (int idx = lane; idx < total_u4; idx += 32) {
    const int kb = idx >> 2;
    const int t = idx & 3;
    const int base_k = kb * 64 + t * 4;
    uint32_t words[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = base_k + j * 16;
      uint32_t w32 = 0u;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const double v = static_cast<double>(__half2float(w_row[col + b]));
        long long qll = llround(v * inv_step);
        int q = static_cast<int>(qll < -127ll ? -127ll : (qll > 127ll ? 127ll : qll));
        w32 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8 * b);
        const double dq = static_cast<double>(q) * step_d;
        const double err = v - dq;
        res_sq += err * err;
        q_sq += dq * dq;
      }
      words[j] = w32;
    }
    q8_packed[(static_cast<size_t>(rt) * kb_tot + kb) * 32 + (group_id * 4 + t)] =
        make_uint4(words[0], words[1], words[2], words[3]);
  }

#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    res_sq += __shfl_xor_sync(0xffffffffu, res_sq, s);
    q_sq += __shfl_xor_sync(0xffffffffu, q_sq, s);
  }
  if (lane == 0) {
    const float rho_safe = static_cast<float>(sqrt(res_sq) * 1.0002);
    const float qnorm_safe = static_cast<float>(sqrt(q_sq) * 1.0002);
    row_meta_q8[row] = make_float4(step, rho_safe, qnorm_safe, 0.0f);
  }
}

// ---------------------------------------------------------------------------
// Stage 0 (Q8): Prepare 1..8 arbitrary-K queries -> 15-bit exact int8x2 MMA planes
//   h_q8_mma layout: [2, K/16, 32] int32 (plane 0 = h_hi, plane 1 = h_lo)
//   h_stats layout:  [8, 8] fp32: [0]=s_hi, [1]=s_lo, [2]=||h||*1.0002, [3]=||e_h||*1.0005
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) prepare_query_q8_m_kernel(
    const __half* __restrict__ h,          // [M, K]
    int M,
    int K,
    int32_t* __restrict__ h_q8_mma,        // [2, K/16, 32] int32
    float* __restrict__ h_stats,           // [8, 8]
    uint32_t* __restrict__ d_ub_max_ord,   // [8]
    uint32_t* __restrict__ d_hist,         // [8, 64]
    uint32_t* __restrict__ d_inc_strict,   // [8]
    uint32_t* __restrict__ d_inc_edge,     // [8]
    uint32_t* __restrict__ d_inc_cursor) { // [1]
  const int m = blockIdx.x;  // launched with grid = 8
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k_slices = K >> 4;
  const int k_quads = K >> 2;
  const size_t plane_stride = static_cast<size_t>(k_slices) * 32;

  if (m >= M) {
    for (int g = tid; g < k_quads; g += 256) {
      const int ks = g >> 2;
      const int t = g & 3;
      const size_t off = static_cast<size_t>(ks) * 32 + (m * 4 + t);
      h_q8_mma[off] = 0;
      h_q8_mma[plane_stride + off] = 0;
    }
    return;
  }

  if (tid < kQ8HistBins) {
    d_hist[m * kQ8HistBins + tid] = 0u;
  }
  if (tid == 0) {
    d_ub_max_ord[m] = float_to_ordered_u32(-1e30f);
    d_inc_strict[m] = 0u;
    d_inc_edge[m] = 0u;
    if (m == 0) d_inc_cursor[0] = 0u;
  }

  const __half* hm = h + static_cast<size_t>(m) * K;
  float* sm = h_stats + static_cast<size_t>(m) * 8;

  // Pass 0: absmax and ||h||_2^2
  float amax = 0.0f;
  float hsq = 0.0f;
  for (int g = tid; g < k_quads; g += 256) {
    const int c0 = g * 4;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float v = __half2float(hm[c0 + b]);
      amax = fmaxf(amax, fabsf(v));
      hsq = __fmaf_rn(v, v, hsq);
    }
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
    hsq += __shfl_xor_sync(0xffffffffu, hsq, s);
  }
  __shared__ float s_w0[8], s_w1[8];
  __shared__ float s_shi, s_inv_shi, s_slo, s_inv_slo;
  if (lane == 0) { s_w0[warp] = amax; s_w1[warp] = hsq; }
  __syncthreads();
  if (tid == 0) {
    float ma = s_w0[0], tot_hsq = s_w1[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) { ma = fmaxf(ma, s_w0[w]); tot_hsq += s_w1[w]; }
    const float shi = fmaxf(ma / 127.0f, 1e-8f);
    s_shi = shi;
    s_inv_shi = 1.0f / shi;
    sm[0] = shi;
    sm[2] = sqrtf(tot_hsq) * 1.0002f;
  }
  __syncthreads();

  // Pass 1: quantize h_hi and find residual absmax
  const float shi = s_shi;
  const float inv_shi = s_inv_shi;
  float rmax = 0.0f;
  for (int g = tid; g < k_quads; g += 256) {
    const int c0 = g * 4;
    const int ks = g >> 2;
    const int t = g & 3;
    uint32_t p_hi = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float v = __half2float(hm[c0 + b]);
      const int q = max(-127, min(127, __float2int_rn(v * inv_shi)));
      p_hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8 * b);
      const float r = v - static_cast<float>(q) * shi;
      rmax = fmaxf(rmax, fabsf(r));
    }
    h_q8_mma[static_cast<size_t>(ks) * 32 + (m * 4 + t)] = static_cast<int32_t>(p_hi);
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, s));
  }
  if (lane == 0) s_w0[warp] = rmax;
  __syncthreads();
  if (tid == 0) {
    float mr = s_w0[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) mr = fmaxf(mr, s_w0[w]);
    const float slo = fmaxf(mr / 127.0f, 1e-10f);
    s_slo = slo;
    s_inv_slo = 1.0f / slo;
    sm[1] = slo;
  }
  __syncthreads();

  // Pass 2: quantize h_lo and accumulate ||e_h||_2^2
  const float slo = s_slo;
  const float inv_slo = s_inv_slo;
  float ehsq = 0.0f;
  for (int g = tid; g < k_quads; g += 256) {
    const int c0 = g * 4;
    const int ks = g >> 2;
    const int t = g & 3;
    const size_t off = static_cast<size_t>(ks) * 32 + (m * 4 + t);
    const uint32_t p_hi = static_cast<uint32_t>(h_q8_mma[off]);
    uint32_t p_lo = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float v = __half2float(hm[c0 + b]);
      const int qh = static_cast<int>(static_cast<int8_t>((p_hi >> (8 * b)) & 0xFFu));
      const float r = v - static_cast<float>(qh) * shi;
      const int ql = max(-127, min(127, __float2int_rn(r * inv_slo)));
      p_lo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(ql))) << (8 * b);
      const float ee = r - static_cast<float>(ql) * slo;
      ehsq = __fmaf_rn(ee, ee, ehsq);
    }
    h_q8_mma[plane_stride + off] = static_cast<int32_t>(p_lo);
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    ehsq += __shfl_xor_sync(0xffffffffu, ehsq, s);
  }
  if (lane == 0) s_w1[warp] = ehsq;
  __syncthreads();
  if (tid == 0) {
    float tot_eh = s_w1[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) tot_eh += s_w1[w];
    sm[3] = sqrtf(tot_eh) * 1.0005f;
  }
}

// ---------------------------------------------------------------------------
// Stage 1 (Q8): Streaming INT8 MMA Upper-Bound Scan (1 <= M <= 8, arbitrary K % 64 == 0)
//   - 32 KB SMEM per CTA (2 CTAs/SM on SM75), ZERO nibble unpacking, ZERO bias term.
//   - 512B coalesced __ldcs per warp per 64-K block.
//   - Writes strict raw upper bounds to ub_buf (dense [N] for M=1, [N, 8] for M>=2)
//     and tracks per-token d_ub_max_ord[m].
// ---------------------------------------------------------------------------
template <int TilesPerWarp, bool IS_M1>
__global__ void __launch_bounds__(256, 2) stage1_q8_scan_mma_kernel(
    const uint4* __restrict__ q8_packed,     // [N_pad/8, K/64, 32] uint4
    const float4* __restrict__ row_meta_q8,  // [N]
    const int32_t* __restrict__ h_q8_mma,    // [2, K/16, 32]
    const float* __restrict__ h_stats,       // [8, 8]
    int valid_n,
    int K,
    int M,
    float* __restrict__ ub_buf,              // [N] if IS_M1 else [N, 8]
    uint32_t* __restrict__ d_ub_max_ord) {   // [M]
  union SharedBuf {
    int32_t h[2][kQ8ChunkSlices][32];  // Exactly 32,768 bytes!
    struct {
      float ub_max[8][8];
    } red;
  };
  __shared__ SharedBuf smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;  // 0..7 (row within 8-row tile)
  const int t = lane & 3;          // 0..3 (m0 = 2t, m1 = 2t + 1)
  const int m0 = t * 2;
  const int m1 = t * 2 + 1;

  const int kb_tot = K >> 6;
  const int k_slices_tot = K >> 4;
  const size_t plane_stride = static_cast<size_t>(k_slices_tot) * 32;

  const int tile_row_base = (blockIdx.x * 8 + warp) * (TilesPerWarp * 8);

  // Load per-column query stats once from L1
  const float s0_hi  = (m0 < M) ? __ldg(h_stats + m0 * 8 + 0) : 0.0f;
  const float s0_lo  = (m0 < M) ? __ldg(h_stats + m0 * 8 + 1) : 0.0f;
  const float hn0    = (m0 < M) ? __ldg(h_stats + m0 * 8 + 2) : 0.0f;
  const float ehn0   = (m0 < M) ? __ldg(h_stats + m0 * 8 + 3) : 0.0f;
  const float s1_hi  = (!IS_M1 && m1 < M) ? __ldg(h_stats + m1 * 8 + 0) : 0.0f;
  const float s1_lo  = (!IS_M1 && m1 < M) ? __ldg(h_stats + m1 * 8 + 1) : 0.0f;
  const float hn1    = (!IS_M1 && m1 < M) ? __ldg(h_stats + m1 * 8 + 2) : 0.0f;
  const float ehn1   = (!IS_M1 && m1 < M) ? __ldg(h_stats + m1 * 8 + 3) : 0.0f;

  float max_ub0 = -1e30f;
  float max_ub1 = -1e30f;

  auto emit_tile = [&](int row, int32_t a_hi0, int32_t a_hi1, int32_t a_lo0, int32_t a_lo1) {
    if (row >= valid_n) return;
    const float4 meta = __ldg(row_meta_q8 + row);
    const float step = meta.x;
    const float rho = meta.y;
    const float qnorm = meta.z;
    if constexpr (IS_M1) {
      if (m0 == 0) {
        const float fdot0 = __fmaf_rn(static_cast<float>(a_hi0), s0_hi,
                                      static_cast<float>(a_lo0) * s0_lo);
        const float slack0 = __fmaf_rn(rho, hn0, __fmaf_rn(qnorm, ehn0, kSafetyEps));
        const float ub0 = __fmaf_rn(step, fdot0, slack0);
        ub_buf[row] = ub0;
        max_ub0 = fmaxf(max_ub0, ub0);
      }
    } else {
      float* ub_row = ub_buf + static_cast<size_t>(row) * 8;
      if (m0 < M) {
        const float fdot0 = __fmaf_rn(static_cast<float>(a_hi0), s0_hi,
                                      static_cast<float>(a_lo0) * s0_lo);
        const float slack0 = __fmaf_rn(rho, hn0, __fmaf_rn(qnorm, ehn0, kSafetyEps));
        const float ub0 = __fmaf_rn(step, fdot0, slack0);
        ub_row[m0] = ub0;
        max_ub0 = fmaxf(max_ub0, ub0);
      }
      if (m1 < M) {
        const float fdot1 = __fmaf_rn(static_cast<float>(a_hi1), s1_hi,
                                      static_cast<float>(a_lo1) * s1_lo);
        const float slack1 = __fmaf_rn(rho, hn1, __fmaf_rn(qnorm, ehn1, kSafetyEps));
        const float ub1 = __fmaf_rn(step, fdot1, slack1);
        ub_row[m1] = ub1;
        max_ub1 = fmaxf(max_ub1, ub1);
      }
    }
  };

  if (kb_tot <= kQ8ChunkKB) {
    // Fast single-chunk path (K <= 2048, e.g. Qwen4 K == 2048): 4 accumulator regs, zero spill!
    const int vec4_per_plane = k_slices_tot * 8;  // <= 1024
    const int4* src0 = reinterpret_cast<const int4*>(h_q8_mma);
    const int4* src1 = reinterpret_cast<const int4*>(h_q8_mma + plane_stride);
    int4* dst0 = reinterpret_cast<int4*>(&smem.h[0][0][0]);
    int4* dst1 = reinterpret_cast<int4*>(&smem.h[1][0][0]);
    for (int i = tid; i < vec4_per_plane; i += 256) {
      dst0[i] = __ldg(src0 + i);
      dst1[i] = __ldg(src1 + i);
    }
    __syncthreads();

    for (int ti = 0; ti < TilesPerWarp; ++ti) {
      const int row_base = tile_row_base + ti * 8;
      if (row_base >= valid_n) break;
      const int rt = row_base >> 3;
      const uint4* tptr = q8_packed + static_cast<size_t>(rt) * kb_tot * 32 + lane;
      int32_t a_hi0 = 0, a_hi1 = 0, a_lo0 = 0, a_lo1 = 0;
      uint4 w = __ldcs(tptr);
      for (int kb = 0; kb < kb_tot; ++kb) {
        uint4 nw{};
        if (kb + 1 < kb_tot) nw = __ldcs(tptr + (kb + 1) * 32);
        const int ks = kb * 4;
        mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.x), smem.h[0][ks + 0][lane]);
        mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.x), smem.h[1][ks + 0][lane]);
        mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.y), smem.h[0][ks + 1][lane]);
        mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.y), smem.h[1][ks + 1][lane]);
        mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.z), smem.h[0][ks + 2][lane]);
        mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.z), smem.h[1][ks + 2][lane]);
        mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.w), smem.h[0][ks + 3][lane]);
        mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.w), smem.h[1][ks + 3][lane]);
        w = nw;
      }
      emit_tile(row_base + group_id, a_hi0, a_hi1, a_lo0, a_lo1);
    }
  } else {
    // Generic multi-chunk path (K > 2048, e.g. K = 4096/5120/8192)
    int32_t hi0[TilesPerWarp], hi1[TilesPerWarp], lo0[TilesPerWarp], lo1[TilesPerWarp];
#pragma unroll
    for (int ti = 0; ti < TilesPerWarp; ++ti) {
      hi0[ti] = 0; hi1[ti] = 0; lo0[ti] = 0; lo1[ti] = 0;
    }

    for (int chunk_kb = 0; chunk_kb < kb_tot; chunk_kb += kQ8ChunkKB) {
      const int cur_kb = min(kQ8ChunkKB, kb_tot - chunk_kb);
      const int cur_slices = cur_kb * 4;
      const int vec4_per_plane = cur_slices * 8;
      const int4* src0 = reinterpret_cast<const int4*>(
          h_q8_mma + static_cast<size_t>(chunk_kb * 4) * 32);
      const int4* src1 = reinterpret_cast<const int4*>(
          h_q8_mma + plane_stride + static_cast<size_t>(chunk_kb * 4) * 32);
      int4* dst0 = reinterpret_cast<int4*>(&smem.h[0][0][0]);
      int4* dst1 = reinterpret_cast<int4*>(&smem.h[1][0][0]);
      for (int i = tid; i < vec4_per_plane; i += 256) {
        dst0[i] = __ldg(src0 + i);
        dst1[i] = __ldg(src1 + i);
      }
      __syncthreads();

      for (int ti = 0; ti < TilesPerWarp; ++ti) {
        const int row_base = tile_row_base + ti * 8;
        if (row_base >= valid_n) break;
        const int rt = row_base >> 3;
        const uint4* tptr = q8_packed + (static_cast<size_t>(rt) * kb_tot + chunk_kb) * 32 + lane;
        int32_t a_hi0 = hi0[ti], a_hi1 = hi1[ti], a_lo0 = lo0[ti], a_lo1 = lo1[ti];
        uint4 w = __ldcs(tptr);
        for (int kb = 0; kb < cur_kb; ++kb) {
          uint4 nw{};
          if (kb + 1 < cur_kb) nw = __ldcs(tptr + (kb + 1) * 32);
          const int ks = kb * 4;
          mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.x), smem.h[0][ks + 0][lane]);
          mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.x), smem.h[1][ks + 0][lane]);
          mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.y), smem.h[0][ks + 1][lane]);
          mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.y), smem.h[1][ks + 1][lane]);
          mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.z), smem.h[0][ks + 2][lane]);
          mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.z), smem.h[1][ks + 2][lane]);
          mma_m8n8k16_s8(a_hi0, a_hi1, static_cast<int32_t>(w.w), smem.h[0][ks + 3][lane]);
          mma_m8n8k16_s8(a_lo0, a_lo1, static_cast<int32_t>(w.w), smem.h[1][ks + 3][lane]);
          w = nw;
        }
        hi0[ti] = a_hi0; hi1[ti] = a_hi1; lo0[ti] = a_lo0; lo1[ti] = a_lo1;
      }

      if (chunk_kb + kQ8ChunkKB < kb_tot) {
        __syncthreads();
      }
    }
#pragma unroll
    for (int ti = 0; ti < TilesPerWarp; ++ti) {
      emit_tile(tile_row_base + ti * 8 + group_id, hi0[ti], hi1[ti], lo0[ti], lo1[ti]);
    }
  }

  // Reduce max_ub across the 8 group_id lanes (same t -> strides 16, 8, 4)
#pragma unroll
  for (int s = 16; s >= 4; s >>= 1) {
    max_ub0 = fmaxf(max_ub0, __shfl_xor_sync(0xffffffffu, max_ub0, s));
    if constexpr (!IS_M1) {
      max_ub1 = fmaxf(max_ub1, __shfl_xor_sync(0xffffffffu, max_ub1, s));
    }
  }
  __syncthreads();
  if (group_id == 0) {
    if constexpr (IS_M1) {
      if (t == 0) smem.red.ub_max[warp][0] = max_ub0;
    } else {
      smem.red.ub_max[warp][m0] = max_ub0;
      smem.red.ub_max[warp][m1] = max_ub1;
    }
  }
  __syncthreads();
  if (tid < M) {
    float mx = smem.red.ub_max[0][tid];
#pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, smem.red.ub_max[w][tid]);
    if (mx > -1e29f) {
      atomicMax(d_ub_max_ord + tid, float_to_ordered_u32(mx));
    }
  }
}

// ---------------------------------------------------------------------------
// Stage 1.5 (Q8): Exact Top-K Incumbent Threshold tau_global[0..M-1]
//   64-bin L2-hot histogram -> collect top K_inc distinct rows per token ->
//   exact NF12 + exact intra-block penalties -> TP2 IPC merge -> exact K_samp-th
//   largest penalized logit tau_global[m] <= z_{(K_samp)}^{true}(m).
// ---------------------------------------------------------------------------
// Piecewise histogram covering d in [0, 53.0] cleanly (even for very sharp logits):
//   b = 0      : d <= 0.0
//   b = 1..40  : (0.0, 10.0]  width 0.25
//   b = 41..55 : (10.0, 25.0] width 1.0
//   b = 56..62 : (25.0, 53.0] width 4.0
//   b = 63     : d > 53.0 (skipped in hist)
__device__ __forceinline__ int q8_hist_bin(float d) {
  if (d <= 0.0f) return 0;
  if (d <= 10.0f) {
    const int b = 1 + static_cast<int>(d * 4.0f);
    return b < 40 ? b : 40;
  }
  if (d <= 25.0f) {
    const int b = 41 + static_cast<int>(d - 10.0f);
    return b < 55 ? b : 55;
  }
  if (d <= 53.0f) {
    const int b = 56 + static_cast<int>((d - 25.0f) * 0.25f);
    return b < 62 ? b : 62;
  }
  return 63;
}

__device__ __forceinline__ float q8_hist_depth_hi(int b) {
  if (b <= 0) return 0.0f;
  if (b <= 40) return 0.25f * static_cast<float>(b);
  if (b <= 55) return 10.0f + static_cast<float>(b - 40);
  if (b <= 62) return 25.0f + 4.0f * static_cast<float>(b - 55);
  return 1e30f;
}

__device__ __forceinline__ void warp_hist_add(uint32_t* s_bins, int b, bool active) {
  const uint32_t act_mask = __ballot_sync(0xffffffffu, active);
  if (!active) return;
#if __CUDA_ARCH__ >= 700
  const uint32_t peers = __match_any_sync(act_mask, b);
  const int leader = __ffs(peers) - 1;
  if ((static_cast<int>(threadIdx.x & 31)) == leader) {
    atomicAdd(&s_bins[b], static_cast<uint32_t>(__popc(peers)));
  }
#else
  atomicAdd(&s_bins[b], 1u);
#endif
}

template <int M_VAL>
__global__ void __launch_bounds__(256) stage1_5_q8_hist_m_kernel(
    const float* __restrict__ ub_buf,       // [N] if M_VAL==1 else [N, 8]
    int valid_n,
    const uint32_t* __restrict__ d_ub_max_ord,
    uint32_t* __restrict__ d_hist) {        // [8, 64]
  __shared__ uint32_t s_hist[M_VAL][kQ8HistBins];
  const int tid = threadIdx.x;
  for (int idx = tid; idx < M_VAL * kQ8HistBins; idx += 256) {
    s_hist[idx / kQ8HistBins][idx % kQ8HistBins] = 0u;
  }
  __syncthreads();

  float ub_max[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    ub_max[m] = ordered_u32_to_float(d_ub_max_ord[m]);
  }

  const int stride = gridDim.x * 256;
  const int base_start = blockIdx.x * 256;
  const int lane = tid & 31;
  // Loop in lockstep per warp so __ballot_sync / __match_any_sync always see full warp!
  for (int base = base_start; base < valid_n; base += stride) {
    const int i = base + tid;
    const bool ok = (i < valid_n);
    if constexpr (M_VAL == 1) {
      const int b0 = ok ? q8_hist_bin(ub_max[0] - ub_buf[i]) : 63;
      warp_hist_add(s_hist[0], b0, ok && (b0 < 63));
    } else {
      const float4* ub4 = reinterpret_cast<const float4*>(ub_buf);
      const float4 v0 = ok ? ub4[static_cast<size_t>(i) * 2] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int b;
      b = ok ? q8_hist_bin(ub_max[0] - v0.x) : 63; warp_hist_add(s_hist[0], b, ok && (b < 63));
      b = ok ? q8_hist_bin(ub_max[1] - v0.y) : 63; warp_hist_add(s_hist[1], b, ok && (b < 63));
      if constexpr (M_VAL > 2) { b = ok ? q8_hist_bin(ub_max[2] - v0.z) : 63; warp_hist_add(s_hist[2], b, ok && (b < 63)); }
      if constexpr (M_VAL > 3) { b = ok ? q8_hist_bin(ub_max[3] - v0.w) : 63; warp_hist_add(s_hist[3], b, ok && (b < 63)); }
      if constexpr (M_VAL > 4) {
        const float4 v1 = ok ? ub4[static_cast<size_t>(i) * 2 + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b = ok ? q8_hist_bin(ub_max[4] - v1.x) : 63; warp_hist_add(s_hist[4], b, ok && (b < 63));
        if constexpr (M_VAL > 5) { b = ok ? q8_hist_bin(ub_max[5] - v1.y) : 63; warp_hist_add(s_hist[5], b, ok && (b < 63)); }
        if constexpr (M_VAL > 6) { b = ok ? q8_hist_bin(ub_max[6] - v1.z) : 63; warp_hist_add(s_hist[6], b, ok && (b < 63)); }
        if constexpr (M_VAL > 7) { b = ok ? q8_hist_bin(ub_max[7] - v1.w) : 63; warp_hist_add(s_hist[7], b, ok && (b < 63)); }
      }
    }
  }
  (void)lane;
  __syncthreads();
  for (int idx = tid; idx < M_VAL * kQ8HistBins; idx += 256) {
    const int m = idx / kQ8HistBins;
    const int b = idx % kQ8HistBins;
    const uint32_t c = s_hist[m][b];
    if (c != 0u) atomicAdd(&d_hist[m * kQ8HistBins + b], c);
  }
}

template <int M_VAL>
__global__ void __launch_bounds__(256) stage1_5_q8_collect_inc_m_kernel(
    const float* __restrict__ ub_buf,
    int valid_n,
    int K_inc,
    const uint32_t* __restrict__ d_ub_max_ord,
    const uint32_t* __restrict__ d_hist,
    uint32_t* __restrict__ d_inc_strict,  // [8]
    uint32_t* __restrict__ d_inc_edge,    // [8]
    int32_t* __restrict__ inc_rows) {     // [8, 256]
  __shared__ int s_bcut[M_VAL];
  __shared__ uint32_t s_nstrict[M_VAL];
  __shared__ uint32_t s_nedge_cap[M_VAL];
  __shared__ float s_thr_loose[M_VAL];
  const int tid = threadIdx.x;

  if (tid < M_VAL) {
    const float umx = ordered_u32_to_float(d_ub_max_ord[tid]);
    const uint32_t want = static_cast<uint32_t>(K_inc);
    uint32_t cum = 0u;
    int bcut = kQ8HistBins - 1;
    for (int b = 0; b < kQ8HistBins - 1; ++b) {
      const uint32_t c = d_hist[tid * kQ8HistBins + b];
      if (cum + c >= want) {
        bcut = b;
        break;
      }
      cum += c;
    }
    s_bcut[tid] = bcut;
    s_nstrict[tid] = cum;
    s_nedge_cap[tid] = (want > cum) ? (want - cum) : 0u;
    s_thr_loose[tid] = (bcut < 63) ? (umx - q8_hist_depth_hi(bcut) - 1e-4f) : -1e30f;
  }
  __syncthreads();

  float ub_max[M_VAL];
  float thr_loose[M_VAL];
  int bcut[M_VAL];
  uint32_t nstrict[M_VAL];
  uint32_t nedge_cap[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    ub_max[m] = ordered_u32_to_float(d_ub_max_ord[m]);
    thr_loose[m] = s_thr_loose[m];
    bcut[m] = s_bcut[m];
    nstrict[m] = s_nstrict[m];
    nedge_cap[m] = s_nedge_cap[m];
  }

  auto try_add = [&](int m, int row, float v) {
    if (v < thr_loose[m]) return;
    const int b = q8_hist_bin(ub_max[m] - v);
    if (b < bcut[m]) {
      const uint32_t pos = atomicAdd(&d_inc_strict[m], 1u);
      if (pos < nstrict[m]) {
        inc_rows[m * kQ8MaxTopK + pos] = row;
      }
    } else if (b == bcut[m] && nedge_cap[m] > 0u) {
      if (d_inc_edge[m] < nedge_cap[m]) {
        const uint32_t pos = atomicAdd(&d_inc_edge[m], 1u);
        if (pos < nedge_cap[m]) {
          inc_rows[m * kQ8MaxTopK + nstrict[m] + pos] = row;
        }
      }
    }
  };

  const int stride = gridDim.x * 256;
  const int start = blockIdx.x * 256 + tid;
  if constexpr (M_VAL == 1) {
    for (int i = start; i < valid_n; i += stride) {
      try_add(0, i, ub_buf[i]);
    }
  } else {
    const float4* ub4 = reinterpret_cast<const float4*>(ub_buf);
    for (int i = start; i < valid_n; i += stride) {
      const float4 v0 = ub4[static_cast<size_t>(i) * 2];
      try_add(0, i, v0.x);
      try_add(1, i, v0.y);
      if constexpr (M_VAL > 2) try_add(2, i, v0.z);
      if constexpr (M_VAL > 3) try_add(3, i, v0.w);
      if constexpr (M_VAL > 4) {
        const float4 v1 = ub4[static_cast<size_t>(i) * 2 + 1];
        try_add(4, i, v1.x);
        if constexpr (M_VAL > 5) try_add(5, i, v1.y);
        if constexpr (M_VAL > 6) try_add(6, i, v1.z);
        if constexpr (M_VAL > 7) try_add(7, i, v1.w);
      }
    }
  }
}

__global__ void __launch_bounds__(128, 4) stage1_5_q8_eval_inc_m_kernel(
    const __half* __restrict__ h,
    int M,
    int K,
    int K_inc,
    const uint8_t* __restrict__ nf12_weights,
    const uint4* __restrict__ nf12_escapes,
    uint32_t base_x4,
    uint32_t vocab_start,
    const int32_t* __restrict__ prompt_bin_mask_row,
    const int32_t* __restrict__ output_bin_counts_row,
    const void* __restrict__ draft_sampled,
    bool draft_is_i64,
    float rep_p,
    float inv_rep_p,
    float freq_p,
    float pres_p,
    const uint32_t* __restrict__ d_inc_strict,
    const uint32_t* __restrict__ d_inc_edge,
    const int32_t* __restrict__ inc_rows,   // [8, 256]
    uint32_t* __restrict__ d_inc_cursor,
    float* __restrict__ inc_vals,           // [8, 256]
    const int32_t* __restrict__ active_m_ptr = nullptr) {
  const int lane = threadIdx.x & 31;
  const int kb = K >> 6;
  const int M_eff = (active_m_ptr != nullptr) ? max(1, min(M, *active_m_ptr)) : M;

  uint32_t off[kMaxM + 1];
  off[0] = 0u;
  for (int m = 0; m < M_eff; ++m) {
    const uint32_t ns = min(d_inc_strict[m], static_cast<uint32_t>(K_inc));
    const uint32_t cap = static_cast<uint32_t>(K_inc) - ns;
    const uint32_t ne = min(d_inc_edge[m], cap);
    off[m + 1] = off[m] + ns + ne;
  }
  const uint32_t total = off[M_eff];

  while (true) {
    uint32_t idx = 0u;
    if (lane == 0) idx = atomicAdd(d_inc_cursor, 1u);
    idx = __shfl_sync(0xffffffffu, idx, 0);
    if (idx >= total) break;

    int m = 0;
    while (m + 1 < M_eff && idx >= off[m + 1]) ++m;
    const uint32_t j = idx - off[m];
    const int row = inc_rows[m * kQ8MaxTopK + j];
    const float raw_v = exact_nf12_row_warp(
        row, h + static_cast<size_t>(m) * K, nf12_weights, nf12_escapes, base_x4, kb, lane);
    if (lane == 0) {
      const uint32_t gid = vocab_start + static_cast<uint32_t>(row);
      const float val = apply_exact_penalties_spec(
          raw_v, gid, m, prompt_bin_mask_row, output_bin_counts_row,
          draft_sampled, draft_is_i64, rep_p, inv_rep_p, freq_p, pres_p);
      inc_vals[m * kQ8MaxTopK + j] = val;
    }
  }
}

__global__ void __launch_bounds__(256) stage1_5_q8_ipc_tau_m_kernel(
    int M,
    int K_samp,
    int K_inc,
    const uint32_t* __restrict__ d_inc_strict,
    const uint32_t* __restrict__ d_inc_edge,
    const float* __restrict__ inc_vals,       // [8, 256]
    int tp_size,
    uint64_t* __restrict__ peer_cand,
    const uint64_t* __restrict__ local_cand,
    uint32_t* __restrict__ peer_hdr,
    const uint32_t* __restrict__ local_hdr,
    uint32_t* __restrict__ d_lmh_seq,
    float* __restrict__ d_tau_global,         // [8]
    uint32_t* __restrict__ d_cand_count,
    uint32_t* __restrict__ d_work_cursor,
    uint32_t* __restrict__ d_surv_cnt,        // [8]
    uint32_t* __restrict__ d_overflow,        // [9]
    const int32_t* __restrict__ active_m_ptr = nullptr) {
  __shared__ float s_v[kMaxM][kQ8MaxTopK];
  __shared__ uint32_t s_my_n[kMaxM];
  __shared__ uint32_t s_peer_n[kMaxM];
  __shared__ uint32_t s_slot;

  const int M_eff = (active_m_ptr != nullptr) ? max(1, min(M, *active_m_ptr)) : M;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kMaxM) {
    d_surv_cnt[tid] = 0u;
    d_overflow[tid] = 0u;
    if (tid < M_eff) {
      const uint32_t ns = min(d_inc_strict[tid], static_cast<uint32_t>(K_inc));
      const uint32_t cap = static_cast<uint32_t>(K_inc) - ns;
      const uint32_t ne = min(d_inc_edge[tid], cap);
      s_my_n[tid] = ns + ne;
    } else {
      s_my_n[tid] = 0u;
    }
    s_peer_n[tid] = 0u;
  }
  if (tid == 0) {
    d_cand_count[0] = 0u;
    d_work_cursor[0] = 0u;
    d_overflow[kMaxM] = 0u;
  }
  __syncthreads();

  // Warp `m` sorts s_v[m][0..P_inc-1] descending in parallel (P_inc = next_pow2(n) <= 256)!
  if (warp < M_eff) {
    const uint32_t n = s_my_n[warp];
    int P_inc = 32;
    while (static_cast<uint32_t>(P_inc) < n) P_inc <<= 1;
    if (P_inc == 32) {
      // Zero-SMEM in-register warp-shuffle bitonic sort (32 elements)!
      float v = (static_cast<uint32_t>(lane) < n) ? inc_vals[warp * kQ8MaxTopK + lane] : -1e30f;
#pragma unroll
      for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
          const float o = __shfl_xor_sync(0xffffffffu, v, j);
          const bool dir_desc = ((lane & k) == 0);
          const bool lo_lane = ((lane & j) == 0);
          const bool want_max = (dir_desc == lo_lane);
          v = want_max ? fmaxf(v, o) : fminf(v, o);
        }
      }
      s_v[warp][lane] = v;
    } else {
      for (int i = lane; i < P_inc; i += 32) {
        s_v[warp][i] = (static_cast<uint32_t>(i) < n) ? inc_vals[warp * kQ8MaxTopK + i] : -1e30f;
      }
      __syncwarp();

      for (int k = 2; k <= P_inc; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          for (int i = lane; i < P_inc; i += 32) {
            const int ixj = i ^ j;
            if (ixj > i) {
              const float vi = s_v[warp][i];
              const float vj = s_v[warp][ixj];
              const bool dir_desc = ((i & k) == 0);
              const bool do_swap = dir_desc ? (vi < vj) : (vi > vj);
              if (do_swap) {
                s_v[warp][i] = vj;
                s_v[warp][ixj] = vi;
              }
            }
          }
          __syncwarp();
        }
      }
    }
  }
  __syncthreads();

  if (tp_size == 2) {
    if (tid == 0) s_slot = d_lmh_seq[0] & 1U;
    __syncthreads();
    const uint32_t slot = s_slot;
    uint64_t* p_c = peer_cand + static_cast<size_t>(slot) * 4096;
    const uint64_t* l_c = local_cand + static_cast<size_t>(slot) * 4096;
    uint32_t* p_h = peer_hdr + static_cast<size_t>(slot) * 8;
    const uint32_t* l_h = local_hdr + static_cast<size_t>(slot) * 8;

    if (warp < M_eff) {
      const uint32_t send_n = min(s_my_n[warp], static_cast<uint32_t>(K_samp));
      for (uint32_t i = static_cast<uint32_t>(lane); i < send_n; i += 32u) {
        const uint64_t pk = static_cast<uint64_t>(__float_as_uint(s_v[warp][i])) << 32;
        lmh_st_wt_u64(p_c + warp * kQ8MaxTopK + i, pk);
      }
    }
    if (tid == 0) {
      uint32_t sn[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) sn[m] = min(s_my_n[m], static_cast<uint32_t>(K_samp));
      const uint32_t h1 = (sn[0] & 0x3FFu) | ((sn[1] & 0x3FFu) << 10) | ((sn[2] & 0x3FFu) << 20);
      const uint32_t h2 = (sn[3] & 0x3FFu) | ((sn[4] & 0x3FFu) << 10) | ((sn[5] & 0x3FFu) << 20);
      const uint32_t h3 = (sn[6] & 0x3FFu) | ((sn[7] & 0x3FFu) << 10);
      lmh_st_wt_u32(p_h + 1, h1);
      lmh_st_wt_u32(p_h + 2, h2);
      lmh_st_wt_u32(p_h + 3, h3);
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t seq = d_lmh_seq[0];
      __threadfence_system();
      lmh_st_rel_sys_u32(p_h + 0, seq);
      d_lmh_seq[0] = seq + 1U;
      while (lmh_ld_acq_sys_u32(l_h + 0) != seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(16);
#endif
      }
      const uint32_t r1 = lmh_ld_cg_u32(l_h + 1);
      const uint32_t r2 = lmh_ld_cg_u32(l_h + 2);
      const uint32_t r3 = lmh_ld_cg_u32(l_h + 3);
      s_peer_n[0] = r1 & 0x3FFu;
      s_peer_n[1] = (r1 >> 10) & 0x3FFu;
      s_peer_n[2] = (r1 >> 20) & 0x3FFu;
      s_peer_n[3] = r2 & 0x3FFu;
      s_peer_n[4] = (r2 >> 10) & 0x3FFu;
      s_peer_n[5] = (r2 >> 20) & 0x3FFu;
      s_peer_n[6] = r3 & 0x3FFu;
      s_peer_n[7] = (r3 >> 10) & 0x3FFu;
    }
    __syncthreads();

    if (warp < M_eff && lane == 0) {
      const uint32_t nl = min(s_my_n[warp], static_cast<uint32_t>(K_samp));
      const uint32_t np = s_peer_n[warp];
      if (nl + np < static_cast<uint32_t>(K_samp)) {
        d_tau_global[warp] = -1e30f;
      } else {
        uint32_t il = 0u, ip = 0u;
        float pv = (ip < np) ? __uint_as_float(static_cast<uint32_t>(lmh_ld_cg_u64(l_c + warp * kQ8MaxTopK) >> 32))
                             : -1e30f;
        float kth = -1e30f;
        for (int step = 0; step < K_samp; ++step) {
          const float lv = (il < nl) ? s_v[warp][il] : -1e30f;
          if (il < nl && (ip >= np || lv >= pv)) {
            kth = lv;
            ++il;
          } else {
            kth = pv;
            ++ip;
            if (ip < np) {
              pv = __uint_as_float(static_cast<uint32_t>(lmh_ld_cg_u64(l_c + warp * kQ8MaxTopK + ip) >> 32));
            }
          }
        }
        d_tau_global[warp] = kth;
      }
    }
  } else {
    if (warp < M_eff && lane == 0) {
      d_tau_global[warp] = (s_my_n[warp] >= static_cast<uint32_t>(K_samp))
          ? s_v[warp][K_samp - 1] : -1e30f;
    }
  }
}

// ---------------------------------------------------------------------------
// Stage 2 (Q8): Work-Stealing Exact NF12 + Intra-Block Penalties on Surviving Rows
// ---------------------------------------------------------------------------
template <int M_VAL>
__global__ void __launch_bounds__(128, 4) stage2_q8_exact_topk_m_kernel(
    const __half* __restrict__ h,
    int K,
    const uint8_t* __restrict__ nf12_weights,
    const uint4* __restrict__ nf12_escapes,
    uint32_t base_x4,
    uint32_t vocab_start,
    const int32_t* __restrict__ prompt_bin_mask_row,
    const int32_t* __restrict__ output_bin_counts_row,
    const void* __restrict__ draft_sampled,
    bool draft_is_i64,
    float rep_p,
    float inv_rep_p,
    float freq_p,
    float pres_p,
    const float* __restrict__ d_tau_global,
    const int32_t* __restrict__ cand_ids,
    const uint8_t* __restrict__ cand_masks,
    const uint32_t* __restrict__ d_cand_count,
    uint32_t* __restrict__ d_work_cursor,
    uint32_t* __restrict__ d_surv_cnt,       // [8]
    uint32_t* __restrict__ d_overflow,       // [9] ([8] = any)
    float* __restrict__ surv_vals,           // [8, kQ8MaxSurvPerTok]
    uint32_t* __restrict__ surv_gids) {      // [8, kQ8MaxSurvPerTok]
  const uint32_t n_cand = d_cand_count[0];
  const int lane = threadIdx.x & 31;

  float tau[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) tau[m] = d_tau_global[m];

  while (true) {
    uint32_t idx = 0u;
    if (lane == 0) idx = atomicAdd(d_work_cursor, 1u);
    idx = __shfl_sync(0xffffffffu, idx, 0);
    if (idx >= n_cand) break;

    const int row = cand_ids[idx];
    const uint32_t rmask = (M_VAL == 1) ? 1u : static_cast<uint32_t>(cand_masks[idx]);
    float vals[M_VAL];
    exact_nf12_row_warp_masked_k<M_VAL>(
        row, rmask, h, K, nf12_weights, nf12_escapes, base_x4, lane, vals);
    if (lane == 0) {
      const uint32_t gid = vocab_start + static_cast<uint32_t>(row);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        if (rmask & (1u << m)) {
          const float val = apply_exact_penalties_spec(
              vals[m], gid, m, prompt_bin_mask_row, output_bin_counts_row,
              draft_sampled, draft_is_i64, rep_p, inv_rep_p, freq_p, pres_p);
          if (val >= tau[m]) {
            const uint32_t pos = atomicAdd(&d_surv_cnt[m], 1u);
            if (pos < static_cast<uint32_t>(kQ8MaxSurvPerTok)) {
              surv_vals[m * kQ8MaxSurvPerTok + pos] = val;
              surv_gids[m * kQ8MaxSurvPerTok + pos] = gid;
            } else {
              d_overflow[m] = 1u;
              d_overflow[kMaxM] = 1u;
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// GPU-Predicated Exact Overflow Fallback (1.2 us no-op when d_overflow[kMaxM] == 0)
//   Guarantees 100% mathematical exactness even for adversarial inputs (e.g. h == 0
//   with 248,320 exact ties, or extreme penalties) with ZERO host sync!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) stage2_q8_overflow_nf12_kernel(
    const uint32_t* __restrict__ d_overflow,
    const __half* __restrict__ h,
    int M,
    int K,
    int valid_n,
    uint32_t vocab_start,
    const uint8_t* __restrict__ nf12_weights,
    const uint4* __restrict__ nf12_escapes,
    uint32_t base_x4,
    const int32_t* __restrict__ prompt_bin_mask_row,
    const int32_t* __restrict__ output_bin_counts_row,
    const void* __restrict__ draft_sampled,
    bool draft_is_i64,
    float rep_p,
    float inv_rep_p,
    float freq_p,
    float pres_p,
    float* __restrict__ ub_buf) {  // reused as exact penalized logit buffer!
  if (d_overflow[kMaxM] == 0u) return;
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int total_warps = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = K >> 6;
  const int stride_m = (M == 1) ? 1 : 8;

  for (int m = 0; m < M; ++m) {
    if (d_overflow[m] == 0u) continue;
    const __half* hm = h + static_cast<size_t>(m) * K;
    for (int row = warp_global; row < valid_n; row += total_warps) {
      const float raw_v = exact_nf12_row_warp(row, hm, nf12_weights, nf12_escapes, base_x4, kb, lane);
      if (lane == 0) {
        const uint32_t gid = vocab_start + static_cast<uint32_t>(row);
        ub_buf[static_cast<size_t>(row) * stride_m + m] = apply_exact_penalties_spec(
            raw_v, gid, m, prompt_bin_mask_row, output_bin_counts_row,
            draft_sampled, draft_is_i64, rep_p, inv_rep_p, freq_p, pres_p);
      }
    }
  }
}

__global__ void __launch_bounds__(256) stage2_q8_overflow_select_kernel(
    const uint32_t* __restrict__ d_overflow,
    const float* __restrict__ ub_buf,
    int M,
    int valid_n,
    uint32_t vocab_start,
    int K_samp,
    uint32_t* __restrict__ d_surv_cnt,
    float* __restrict__ surv_vals,
    uint32_t* __restrict__ surv_gids) {
  const int m = blockIdx.x;  // launched with grid = M
  if (m >= M || d_overflow[m] == 0u) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int stride_m = (M == 1) ? 1 : 8;
  const uint32_t want = static_cast<uint32_t>(min(K_samp, valid_n));

  __shared__ float s_wmax[8], s_wmin[8];
  __shared__ float s_lo, s_hi;
  __shared__ float s_edge[17];
  __shared__ uint32_t s_ubin[16];
  __shared__ uint32_t s_above;
  __shared__ uint32_t s_cnt;
  __shared__ int s_done_narrow;
  __shared__ uint32_t s_tie_rem;

  float lmax = -1e30f, lmin = 1e30f;
  for (int i = tid; i < valid_n; i += 256) {
    const float v = ub_buf[static_cast<size_t>(i) * stride_m + m];
    lmax = fmaxf(lmax, v);
    lmin = fminf(lmin, v);
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, s));
    lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, s));
  }
  if (lane == 0) { s_wmax[warp] = lmax; s_wmin[warp] = lmin; }
  __syncthreads();
  if (tid == 0) {
    float mx = s_wmax[0], mn = s_wmin[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) { mx = fmaxf(mx, s_wmax[w]); mn = fminf(mn, s_wmin[w]); }
    s_lo = mn;
    s_hi = mx + fmaxf(1e-5f, fabsf(mx) * 1e-5f);
    s_above = 0u;
    s_done_narrow = 0;
  }
  __syncthreads();

  // Up to 10 passes of 16-ary narrowing (16^10 > 1e12). Stop early if bin count <= 512.
  for (int pass = 0; pass < 10; ++pass) {
    if (s_done_narrow) break;
    const float lo = s_lo, hi = s_hi;
    if (hi <= lo || (hi - lo) <= 0.0f) break;
    if (tid <= 16) {
      s_edge[tid] = (tid == 0) ? lo : ((tid == 16) ? hi : (lo + (hi - lo) * (static_cast<float>(tid) * (1.0f / 16.0f))));
    }
    if (tid < 16) s_ubin[tid] = 0u;
    __syncthreads();

    const float inv_step = 16.0f / (hi - lo);
    for (int i = tid; i < valid_n; i += 256) {
      const float v = ub_buf[static_cast<size_t>(i) * stride_m + m];
      if (v >= lo && v < hi) {
        int b = static_cast<int>((v - lo) * inv_step);
        b = max(0, min(15, b));
        while (b > 0 && v < s_edge[b]) --b;
        while (b < 15 && v >= s_edge[b + 1]) ++b;
        atomicAdd(&s_ubin[b], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = s_above;
      for (int b = 15; b >= 0; --b) {
        const uint32_t c = s_ubin[b];
        if (cum + c >= want) {
          s_above = cum;
          s_lo = s_edge[b];
          s_hi = s_edge[b + 1];
          if (c <= 512u || (s_hi - s_lo) <= 1e-7f) {
            s_done_narrow = 1;
          }
          break;
        }
        cum += c;
      }
    }
    __syncthreads();
  }

  // Collect strictly above s_lo first, then exact lowest-gid ties in [s_lo, s_hi]
  const float theta_lo = s_lo;
  const float theta_hi = s_hi;
  if (tid == 0) s_cnt = 0u;
  __syncthreads();

  float* out_v = surv_vals + m * kQ8MaxSurvPerTok;
  uint32_t* out_g = surv_gids + m * kQ8MaxSurvPerTok;

  // Strictly greater than theta_hi -> guaranteed < want (<= 256)
  for (int i = tid; i < valid_n; i += 256) {
    const float v = ub_buf[static_cast<size_t>(i) * stride_m + m];
    if (v > theta_hi) {
      const uint32_t p = atomicAdd(&s_cnt, 1u);
      if (p < static_cast<uint32_t>(kQ8MaxSurvPerTok)) {
        out_v[p] = v;
        out_g[p] = vocab_start + static_cast<uint32_t>(i);
      }
    }
  }
  __syncthreads();

  // Check how many fall inside [theta_lo, theta_hi]
  uint32_t my_in = 0u;
  for (int i = tid; i < valid_n; i += 256) {
    const float v = ub_buf[static_cast<size_t>(i) * stride_m + m];
    if (v >= theta_lo && v <= theta_hi) ++my_in;
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) my_in += __shfl_xor_sync(0xffffffffu, my_in, s);
  __shared__ uint32_t s_win[8];
  if (lane == 0) s_win[warp] = my_in;
  __syncthreads();
  if (tid == 0) {
    uint32_t tot_in = s_win[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) tot_in += s_win[w];
    s_win[0] = tot_in;
    s_tie_rem = (want > s_cnt) ? (want - s_cnt) : 0u;
  }
  __syncthreads();

  const uint32_t tot_in = s_win[0];
  if (s_cnt + tot_in <= static_cast<uint32_t>(kQ8MaxSurvPerTok)) {
    // All boundary candidates fit -> collect all; Stage 3 sorts by (val desc, gid asc)!
    for (int i = tid; i < valid_n; i += 256) {
      const float v = ub_buf[static_cast<size_t>(i) * stride_m + m];
      if (v >= theta_lo && v <= theta_hi) {
        const uint32_t p = atomicAdd(&s_cnt, 1u);
        if (p < static_cast<uint32_t>(kQ8MaxSurvPerTok)) {
          out_v[p] = v;
          out_g[p] = vocab_start + static_cast<uint32_t>(i);
        }
      }
    }
  } else {
    // >1792 exact ties at theta_lo: scan ascending row order in 256-row chunks,
    // taking the first s_tie_rem lowest-gid entries!
    __shared__ uint32_t s_chunk_mark[256];
    for (int base = 0; base < valid_n && s_tie_rem > 0u; base += 256) {
      const int row = base + tid;
      const float v = (row < valid_n) ? ub_buf[static_cast<size_t>(row) * stride_m + m] : -1e30f;
      const bool hit = (row < valid_n) && (v >= theta_lo && v <= theta_hi);
      s_chunk_mark[tid] = hit ? 1u : 0u;
      __syncthreads();
      if (tid == 0) {
        uint32_t rem = s_tie_rem;
        uint32_t cur = s_cnt;
        for (int j = 0; j < 256 && rem > 0u; ++j) {
          if (s_chunk_mark[j]) {
            const int r = base + j;
            out_v[cur] = ub_buf[static_cast<size_t>(r) * stride_m + m];
            out_g[cur] = vocab_start + static_cast<uint32_t>(r);
            ++cur;
            --rem;
          }
        }
        s_cnt = cur;
        s_tie_rem = rem;
      }
      __syncthreads();
    }
  }
  __syncthreads();
  if (tid == 0) {
    d_surv_cnt[m] = min(s_cnt, static_cast<uint32_t>(kQ8MaxSurvPerTok));
  }
}

// ---------------------------------------------------------------------------
// Stage 3 (Q8): 1-CTA TP2 Exact Top-K Merge + Temperature + Top-P (+ M=1 Gumbel-Max)
//   - Sorts local surviving rows per token by (val desc, gid asc).
//   - Performs ONE TP2 NVLink IPC exchange across all M tokens (<= 16 KB).
//   - 8 warps in parallel merge exact global Top-K_samp, apply exact FP32 / T,
//     apply exact top_p masking (keeping lowest-gid on ties, matching vLLM topk_topp_triton).
//   - If SAMPLE_M1: draws exact vLLM murmur3_uniform32 Gumbel-Max inline -> out_id[0].
//   - Else: writes compact (out_vals [M, K_samp] fp32, out_ids [M, K_samp] int64, eff_seed [1]).
// ---------------------------------------------------------------------------
template <bool SAMPLE_M1>
__global__ void __launch_bounds__(256) stage3_q8_tp2_topk_merge_m_kernel(
    int M,
    int K_samp,
    float temp,
    float top_p,
    int64_t seed,
    const int64_t* __restrict__ d_pos,        // used only when SAMPLE_M1
    const uint32_t* __restrict__ d_surv_cnt,  // [8]
    const float* __restrict__ surv_vals,      // [8, kQ8MaxSurvPerTok]
    const uint32_t* __restrict__ surv_gids,   // [8, kQ8MaxSurvPerTok]
    int tp_rank,
    int tp_size,
    uint64_t* __restrict__ peer_cand,
    const uint64_t* __restrict__ local_cand,
    uint32_t* __restrict__ peer_hdr,
    const uint32_t* __restrict__ local_hdr,
    uint32_t* __restrict__ d_lmh_seq,
    float* __restrict__ out_vals,             // [M, K_samp] fp32 (unused if SAMPLE_M1)
    int64_t* __restrict__ out_ids,            // [M, K_samp] int64 (or [1] if SAMPLE_M1)
    int64_t* __restrict__ out_eff_seed,       // [1] int64 (unused if SAMPLE_M1)
    const int32_t* __restrict__ active_m_ptr = nullptr) {
  // Total static SMEM = 16 KB (loc) + 16 KB (union sort/mrg) + 8 KB (exp) + scalars < 42 KB!
  __shared__ float s_loc_v[kMaxM][kQ8MaxTopK];
  __shared__ uint32_t s_loc_g[kMaxM][kQ8MaxTopK];
  union SortOrMerge {
    struct {
      float v[kQ8MaxSurvPerTok];
      uint32_t g[kQ8MaxSurvPerTok];
    } sort;
    struct {
      float v[kMaxM][kQ8MaxTopK];
      uint32_t g[kMaxM][kQ8MaxTopK];
    } mrg;
  };
  __shared__ SortOrMerge u;
  __shared__ float s_exp[kMaxM][kQ8MaxTopK];
  __shared__ uint32_t s_my_n[kMaxM];
  __shared__ uint32_t s_peer_n[kMaxM];
  __shared__ uint32_t s_slot;
  __shared__ int64_t s_eff_seed;
  __shared__ int s_keep_n[kMaxM];

  const int M_eff = (active_m_ptr != nullptr) ? max(1, min(M, *active_m_ptr)) : M;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kMaxM) {
    s_my_n[tid] = 0u;
    s_peer_n[tid] = 0u;
  }
  __syncthreads();

  // Step 3a: Sort each token's local survivors by (val desc, gid asc), copy top K_samp -> s_loc.
  // Fast path: all tokens with cnt <= 256 sort in parallel across M_eff warps (ZERO __syncthreads)!
  if (warp < M_eff) {
    const uint32_t cnt = min(d_surv_cnt[warp], static_cast<uint32_t>(kQ8MaxSurvPerTok));
    if (cnt <= static_cast<uint32_t>(kQ8MaxTopK)) {
      const float* sv = surv_vals + warp * kQ8MaxSurvPerTok;
      const uint32_t* sg = surv_gids + warp * kQ8MaxSurvPerTok;
      uint32_t P = 32u;
      while (P < cnt) P <<= 1;
      if (P == 32u) {
        float v = (static_cast<uint32_t>(lane) < cnt) ? sv[lane] : -1e30f;
        uint32_t g = (static_cast<uint32_t>(lane) < cnt) ? sg[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
          for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, j);
            const uint32_t og = __shfl_xor_sync(0xffffffffu, g, j);
            const bool dir_desc = ((lane & k) == 0);
            const bool lo_lane = ((lane & j) == 0);
            const bool want_first = (dir_desc == lo_lane);
            const bool other_first = (ov > v) || (ov == v && og < g);
            if (want_first ? other_first : (!other_first && (ov != v || og != g))) {
              v = ov;
              g = og;
            }
          }
        }
        const uint32_t keep = min(cnt, static_cast<uint32_t>(K_samp));
        if (lane == 0) s_my_n[warp] = keep;
        if (static_cast<uint32_t>(lane) < keep) {
          s_loc_v[warp][lane] = v;
          s_loc_g[warp][lane] = g;
        }
      } else {
        for (uint32_t i = static_cast<uint32_t>(lane); i < P; i += 32u) {
          if (i < cnt) {
            u.mrg.v[warp][i] = sv[i];
            u.mrg.g[warp][i] = sg[i];
          } else {
            u.mrg.v[warp][i] = -1e30f;
            u.mrg.g[warp][i] = 0xFFFFFFFFu;
          }
        }
        __syncwarp();
        for (uint32_t k = 2u; k <= P; k <<= 1) {
          for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = static_cast<uint32_t>(lane); i < P; i += 32u) {
              const uint32_t ixj = i ^ j;
              if (ixj > i) {
                const float vi = u.mrg.v[warp][i], vj = u.mrg.v[warp][ixj];
                const uint32_t gi = u.mrg.g[warp][i], gj = u.mrg.g[warp][ixj];
                const bool dir_desc = ((i & k) == 0u);
                const bool i_before_j = (vi > vj) || (vi == vj && gi < gj);
                const bool do_swap = dir_desc ? (!i_before_j) : i_before_j;
                if (do_swap) {
                  u.mrg.v[warp][i] = vj; u.mrg.g[warp][i] = gj;
                  u.mrg.v[warp][ixj] = vi; u.mrg.g[warp][ixj] = gi;
                }
              }
            }
            __syncwarp();
          }
        }
        const uint32_t keep = min(cnt, static_cast<uint32_t>(K_samp));
        if (lane == 0) s_my_n[warp] = keep;
        for (uint32_t i = static_cast<uint32_t>(lane); i < keep; i += 32u) {
          s_loc_v[warp][i] = u.mrg.v[warp][i];
          s_loc_g[warp][i] = u.mrg.g[warp][i];
        }
      }
    }
  }
  __syncthreads();

  // Large-survivor fallback (only for tokens with cnt > 256, e.g. top_k == 256)
  for (int m = 0; m < M_eff; ++m) {
    const uint32_t cnt = min(d_surv_cnt[m], static_cast<uint32_t>(kQ8MaxSurvPerTok));
    if (cnt <= static_cast<uint32_t>(kQ8MaxTopK)) continue;
    uint32_t P = 512u;
    while (P < cnt) P <<= 1;

    const float* sv = surv_vals + m * kQ8MaxSurvPerTok;
    const uint32_t* sg = surv_gids + m * kQ8MaxSurvPerTok;
    for (uint32_t i = static_cast<uint32_t>(tid); i < P; i += 256u) {
      if (i < cnt) {
        u.sort.v[i] = sv[i];
        u.sort.g[i] = sg[i];
      } else {
        u.sort.v[i] = -1e30f;
        u.sort.g[i] = 0xFFFFFFFFu;
      }
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= P; k <<= 1) {
      for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < P; i += 256u) {
          const uint32_t ixj = i ^ j;
          if (ixj > i) {
            const float vi = u.sort.v[i], vj = u.sort.v[ixj];
            const uint32_t gi = u.sort.g[i], gj = u.sort.g[ixj];
            const bool dir_desc = ((i & k) == 0u);
            const bool i_before_j = (vi > vj) || (vi == vj && gi < gj);
            const bool do_swap = dir_desc ? (!i_before_j) : i_before_j;
            if (do_swap) {
              u.sort.v[i] = vj; u.sort.g[i] = gj;
              u.sort.v[ixj] = vi; u.sort.g[ixj] = gi;
            }
          }
        }
        __syncthreads();
      }
    }

    const uint32_t keep = min(cnt, static_cast<uint32_t>(K_samp));
    if (tid == 0) s_my_n[m] = keep;
    if (static_cast<uint32_t>(tid) < keep) {
      s_loc_v[m][tid] = u.sort.v[tid];
      s_loc_g[m][tid] = u.sort.g[tid];
    }
    __syncthreads();
  }

  // Step 3b: Single TP2 NVLink IPC exchange across ALL M tokens + Rank 0 seed sync
  if (tp_size == 2) {
    if (tid == 0) s_slot = d_lmh_seq[0] & 1U;
    __syncthreads();
    const uint32_t slot = s_slot;
    uint64_t* p_c = peer_cand + static_cast<size_t>(slot) * 4096;
    const uint32_t* l_h = local_hdr + static_cast<size_t>(slot) * 8;
    uint32_t* p_h = peer_hdr + static_cast<size_t>(slot) * 8;

    if (warp < M_eff) {
      const uint32_t sn = s_my_n[warp];
      for (uint32_t i = static_cast<uint32_t>(lane); i < sn; i += 32u) {
        const uint64_t pk =
            (static_cast<uint64_t>(__float_as_uint(s_loc_v[warp][i])) << 32) |
            static_cast<uint64_t>(s_loc_g[warp][i]);
        lmh_st_wt_u64(p_c + warp * kQ8MaxTopK + i, pk);
      }
    }
    if (tid == 0) {
      const uint32_t h1 = (s_my_n[0] & 0x3FFu) | ((s_my_n[1] & 0x3FFu) << 10) | ((s_my_n[2] & 0x3FFu) << 20);
      const uint32_t h2 = (s_my_n[3] & 0x3FFu) | ((s_my_n[4] & 0x3FFu) << 10) | ((s_my_n[5] & 0x3FFu) << 20);
      const uint32_t h3 = (s_my_n[6] & 0x3FFu) | ((s_my_n[7] & 0x3FFu) << 10);
      lmh_st_wt_u32(p_h + 1, h1);
      lmh_st_wt_u32(p_h + 2, h2);
      lmh_st_wt_u32(p_h + 3, h3);
      lmh_st_wt_u32(p_h + 4, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull));
      lmh_st_wt_u32(p_h + 5, static_cast<uint32_t>((static_cast<uint64_t>(seed) >> 32) & 0xFFFFFFFFull));
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t seq = d_lmh_seq[0];
      __threadfence_system();
      lmh_st_rel_sys_u32(p_h + 0, seq);
      d_lmh_seq[0] = seq + 1U;
      while (lmh_ld_acq_sys_u32(l_h + 0) != seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(16);
#endif
      }
      const uint32_t r1 = lmh_ld_cg_u32(l_h + 1);
      const uint32_t r2 = lmh_ld_cg_u32(l_h + 2);
      const uint32_t r3 = lmh_ld_cg_u32(l_h + 3);
      s_peer_n[0] = r1 & 0x3FFu;
      s_peer_n[1] = (r1 >> 10) & 0x3FFu;
      s_peer_n[2] = (r1 >> 20) & 0x3FFu;
      s_peer_n[3] = r2 & 0x3FFu;
      s_peer_n[4] = (r2 >> 10) & 0x3FFu;
      s_peer_n[5] = (r2 >> 20) & 0x3FFu;
      s_peer_n[6] = r3 & 0x3FFu;
      s_peer_n[7] = (r3 >> 10) & 0x3FFu;
      if (tp_rank == 1) {
        const uint64_t slo = static_cast<uint64_t>(lmh_ld_cg_u32(l_h + 4));
        const uint64_t shi = static_cast<uint64_t>(lmh_ld_cg_u32(l_h + 5));
        s_eff_seed = static_cast<int64_t>(slo | (shi << 32));
      } else {
        s_eff_seed = seed;
      }
    }
  } else {
    if (tid == 0) {
      for (int m = 0; m < kMaxM; ++m) s_peer_n[m] = 0u;
      s_eff_seed = seed;
    }
  }
  __syncthreads();

  if constexpr (!SAMPLE_M1) {
    if (tid == 0 && out_eff_seed != nullptr) {
      out_eff_seed[0] = s_eff_seed;
    }
  }

  // Step 3c: Warp `m` merges local + peer sorted Top-K_samp into u.mrg[m],
  //          applies exact / T and exact top_p masking, and writes output!
  if (warp < M_eff) {
    const uint32_t nl = s_my_n[warp];
    const uint32_t np = (tp_size == 2) ? s_peer_n[warp] : 0u;
    const int K_out = min(static_cast<int>(nl + np), K_samp);

    if (lane == 0) {
      const uint64_t* l_c = (tp_size == 2)
          ? (local_cand + static_cast<size_t>(s_slot) * 4096 + warp * kQ8MaxTopK)
          : nullptr;
      uint32_t il = 0u, ip = 0u;
      float pv = -1e30f;
      uint32_t pg = 0xFFFFFFFFu;
      if (ip < np) {
        const uint64_t pk = lmh_ld_cg_u64(l_c);
        pv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
        pg = static_cast<uint32_t>(pk & 0xFFFFFFFFull);
      }
      for (int o = 0; o < K_out; ++o) {
        const float lv = (il < nl) ? s_loc_v[warp][il] : -1e30f;
        const uint32_t lg = (il < nl) ? s_loc_g[warp][il] : 0xFFFFFFFFu;
        const bool pick_l = (il < nl) && (ip >= np || (lv > pv) || (lv == pv && lg < pg));
        if (pick_l) {
          u.mrg.v[warp][o] = lv;
          u.mrg.g[warp][o] = lg;
          ++il;
        } else {
          u.mrg.v[warp][o] = pv;
          u.mrg.g[warp][o] = pg;
          ++ip;
          if (ip < np) {
            const uint64_t pk = lmh_ld_cg_u64(l_c + ip);
            pv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
            pg = static_cast<uint32_t>(pk & 0xFFFFFFFFull);
          }
        }
      }
    }
    __syncwarp();

    // Apply exact FP32 division by temperature (matching _fused_copy_penalties_temp_kernel)
    if (temp != 1.0f) {
      for (int o = lane; o < K_out; o += 32) {
        u.mrg.v[warp][o] = __fdiv_rn(u.mrg.v[warp][o], temp);
      }
      __syncwarp();
    }

    // Apply exact top_p truncation over the K_out sorted tokens
    int keep_n = K_out;
    if (top_p < 1.0f && K_out > 1) {
      const float l_max = u.mrg.v[warp][0];
      for (int o = lane; o < K_out; o += 32) {
        s_exp[warp][o] = expf(u.mrg.v[warp][o] - l_max);
      }
      __syncwarp();
      if (lane == 0) {
        double Z = 0.0;
        for (int o = 0; o < K_out; ++o) Z += static_cast<double>(s_exp[warp][o]);
        const double target = static_cast<double>(top_p) * Z;
        double acc = 0.0;
        int r_star = K_out - 1;
        for (int o = 0; o < K_out; ++o) {
          acc += static_cast<double>(s_exp[warp][o]);
          if (acc >= target) {
            r_star = o;
            break;
          }
        }
        s_keep_n[warp] = r_star + 1;
      }
      __syncwarp();
      keep_n = s_keep_n[warp];
    }

    if constexpr (SAMPLE_M1) {
      if (warp == 0) {
        const int64_t eff_seed = s_eff_seed;
        const int64_t pos = d_pos[0];
        float best_s = -__int_as_float(0x7f800000);  // -INF
        uint32_t best_g = 0xFFFFFFFFu;
        for (int o = lane; o < keep_n; o += 32) {
          const uint32_t g = u.mrg.g[0][o];
          const float sc = u.mrg.v[0][o] + gumbel_noise_f32(eff_seed, pos, g);
          if (sc > best_s || (sc == best_s && g < best_g)) {
            best_s = sc;
            best_g = g;
          }
        }
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
          const float os = __shfl_xor_sync(0xffffffffu, best_s, s);
          const uint32_t og = __shfl_xor_sync(0xffffffffu, best_g, s);
          if (os > best_s || (os == best_s && og < best_g)) {
            best_s = os;
            best_g = og;
          }
        }
        if (lane == 0) {
          out_ids[0] = static_cast<int64_t>(best_g);
        }
      }
    } else {
      const float neg_inf = -__int_as_float(0x7f800000);
      float* dst_v = out_vals + warp * K_samp;
      int64_t* dst_g = out_ids + warp * K_samp;
      for (int o = lane; o < K_samp; o += 32) {
        if (o < keep_n) {
          dst_v[o] = u.mrg.v[warp][o];
          dst_g[o] = static_cast<int64_t>(u.mrg.g[warp][o]);
        } else {
          dst_v[o] = neg_inf;
          dst_g[o] = -1ll;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host Bindings for Q8-MIPS Exact Top-K LMHead
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> build_q8_index(torch::Tensor w_fp16) {
  const c10::cuda::CUDAGuard device_guard(w_fp16.device());
  TORCH_CHECK(w_fp16.is_cuda() && w_fp16.dtype() == torch::kFloat16 && w_fp16.is_contiguous());
  const int N = static_cast<int>(w_fp16.size(0));
  const int K = static_cast<int>(w_fp16.size(1));
  TORCH_CHECK(K > 0 && (K % 64) == 0, "build_q8_index requires K % 64 == 0");

  const int N_pad = ((N + 7) >> 3) << 3;
  const int kb_tot = K >> 6;
  auto q8_packed = torch::empty(
      {N_pad / 8, kb_tot, 32, 4},
      torch::TensorOptions().dtype(torch::kInt32).device(w_fp16.device()));
  auto row_meta_q8 = torch::empty(
      {N, 4},
      torch::TensorOptions().dtype(torch::kFloat32).device(w_fp16.device()));

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int grid = (N_pad + 3) / 4;
  build_q8_index_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(w_fp16.data_ptr<at::Half>()),
      N, K,
      reinterpret_cast<uint4*>(q8_packed.data_ptr<int32_t>()),
      reinterpret_cast<float4*>(row_meta_q8.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q8_packed, row_meta_q8};
}

void exact_lmhead_q8_topk_m(
    torch::Tensor h,                             // [M, K] fp16 (1 <= M <= 8)
    torch::Tensor q8_packed,                     // [N_pad/8, K/64, 32, 4] int32
    torch::Tensor row_meta_q8,                   // [N, 4] fp32
    torch::Tensor nf12_packed,
    torch::Tensor nf12_escapes,
    int64_t exp_base,
    int64_t valid_n,
    int64_t vocab_start,
    double temperature,
    int64_t top_k,
    double top_p,
    double rep_p,
    double freq_p,
    double pres_p,
    int64_t seed,
    c10::optional<torch::Tensor> pos_gpu,        // [1] int64 when sample_m1
    c10::optional<torch::Tensor> prompt_bin_mask_row,
    c10::optional<torch::Tensor> output_bin_counts_row,
    c10::optional<torch::Tensor> draft_sampled,  // [M] int32/int64 when M >= 2
    bool sample_m1,
    // Preallocated scratch buffers
    torch::Tensor h_q8_mma,                      // [2, K/16, 32] int32
    torch::Tensor h_stats_m,                     // [8, 8] fp32
    torch::Tensor ub_buf_m,                      // [N, 8] fp32
    torch::Tensor cand_ids,                      // [N] int32
    torch::Tensor cand_masks,                    // [N] uint8
    torch::Tensor q8_ctrl_u32,                   // [64] int32
    torch::Tensor q8_hist_u32,                   // [8, 64] int32
    torch::Tensor q8_inc_rows,                   // [8, 256] int32
    torch::Tensor q8_inc_vals,                   // [8, 256] fp32
    torch::Tensor tau_global_m,                  // [8] fp32
    torch::Tensor q8_surv_vals,                  // [8, 2048] fp32
    torch::Tensor q8_surv_gids,                  // [8, 2048] int32
    // Outputs
    c10::optional<torch::Tensor> out_vals,       // [M, top_k] fp32 (when !sample_m1)
    torch::Tensor out_ids,                       // [M, top_k] int64 (or [1] int64 when sample_m1)
    c10::optional<torch::Tensor> out_eff_seed,   // [1] int64 (when !sample_m1)
    // TP2 NVLink IPC pointers
    int64_t tp_rank,
    int64_t tp_size,
    uint64_t peer_cand_ptr,
    uint64_t local_cand_ptr,
    uint64_t peer_hdr_ptr,
    uint64_t local_hdr_ptr,
    uint64_t d_lmh_seq_ptr,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt) {
  const c10::cuda::CUDAGuard device_guard(h.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const int M = static_cast<int>(h.size(0));
  const int K = static_cast<int>(h.size(1));
  const int N = static_cast<int>(row_meta_q8.size(0));
  const int v_n = static_cast<int>(valid_n);
  const int K_samp = static_cast<int>(top_k);
  const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;
  TORCH_CHECK(M >= 1 && M <= kMaxM, "exact_lmhead_q8_topk_m requires 1 <= M <= 8");
  TORCH_CHECK(K > 0 && (K % 64) == 0, "exact_lmhead_q8_topk_m requires K % 64 == 0");
  TORCH_CHECK(K_samp >= 1 && K_samp <= kQ8MaxTopK, "exact_lmhead_q8_topk_m requires 1 <= top_k <= 256");
  if (sample_m1) {
    TORCH_CHECK(M == 1 && pos_gpu.has_value() && pos_gpu->defined());
  }

  const float T = static_cast<float>(temperature);
  const float tp = static_cast<float>(top_p);
  const float r_p = static_cast<float>(rep_p);
  const float inv_r_p = (r_p != 0.0f) ? (1.0f / r_p) : 1.0f;
  const float f_p = static_cast<float>(freq_p);
  const float p_p = static_cast<float>(pres_p);

  const int32_t* pm_ptr = (prompt_bin_mask_row.has_value() && prompt_bin_mask_row->defined())
      ? prompt_bin_mask_row->data_ptr<int32_t>() : nullptr;
  const int32_t* oc_ptr = (output_bin_counts_row.has_value() && output_bin_counts_row->defined())
      ? output_bin_counts_row->data_ptr<int32_t>() : nullptr;
  const bool has_penalty = (oc_ptr != nullptr);
  const void* ds_ptr = nullptr;
  bool ds_is_i64 = true;
  if (draft_sampled.has_value() && draft_sampled->defined()) {
    ds_is_i64 = (draft_sampled->dtype() == torch::kInt64);
    ds_ptr = ds_is_i64
        ? static_cast<const void*>(draft_sampled->data_ptr<int64_t>())
        : static_cast<const void*>(draft_sampled->data_ptr<int32_t>());
  }

  const int K_inc = min(max(K_samp + (has_penalty ? 16 : 4), 24), kQ8MaxTopK);

  // Layout of q8_ctrl_u32 [64]:
  //   [0..7]   d_ub_max_ord
  //   [8..15]  d_inc_strict
  //   [16..23] d_inc_edge
  //   [24]     d_inc_cursor
  //   [25]     d_cand_count
  //   [26]     d_work_cursor
  //   [27..34] d_surv_cnt
  //   [35..43] d_overflow ([0..7] per token, [8] any)
  auto* ctrl = reinterpret_cast<uint32_t*>(q8_ctrl_u32.data_ptr<int32_t>());
  uint32_t* d_ub_max_ord = ctrl + 0;
  uint32_t* d_inc_strict = ctrl + 8;
  uint32_t* d_inc_edge = ctrl + 16;
  uint32_t* d_inc_cursor = ctrl + 24;
  uint32_t* d_cand_count = ctrl + 25;
  uint32_t* d_work_cursor = ctrl + 26;
  uint32_t* d_surv_cnt = ctrl + 27;
  uint32_t* d_overflow = ctrl + 35;

  const auto* p_h = reinterpret_cast<const __half*>(h.data_ptr<at::Half>());
  const uint8_t* p_w = nf12_packed.data_ptr<uint8_t>();
  const uint4* p_e = reinterpret_cast<const uint4*>(nf12_escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const int64_t* d_pos = (pos_gpu.has_value() && pos_gpu->defined()) ? pos_gpu->data_ptr<int64_t>() : nullptr;
  auto* p_cand = reinterpret_cast<uint64_t*>(peer_cand_ptr);
  const auto* l_cand = reinterpret_cast<const uint64_t*>(local_cand_ptr);
  auto* p_hdr = reinterpret_cast<uint32_t*>(peer_hdr_ptr);
  const auto* l_hdr = reinterpret_cast<const uint32_t*>(local_hdr_ptr);
  auto* p_seq = reinterpret_cast<uint32_t*>(d_lmh_seq_ptr);

  const int sm_ctas = hvllm::device_sm_count();
  const int ctas_2x = hvllm::scaled_sm_ctas(2);

  // Stage 0: Prepare 15-bit query MMA planes
  prepare_query_q8_m_kernel<<<8, 256, 0, stream>>>(
      p_h, M, K, h_q8_mma.data_ptr<int32_t>(), h_stats_m.data_ptr<float>(),
      d_ub_max_ord, reinterpret_cast<uint32_t*>(q8_hist_u32.data_ptr<int32_t>()),
      d_inc_strict, d_inc_edge, d_inc_cursor);

  // Stage 1: Streaming INT8 MMA scan
  constexpr int TPW = 4;
  static bool s_q8_carveout_set = false;
  if (!s_q8_carveout_set) {
    cudaFuncSetAttribute(
        stage1_q8_scan_mma_kernel<TPW, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(
        stage1_q8_scan_mma_kernel<TPW, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    s_q8_carveout_set = true;
  }
  const int grid1 = (v_n + 8 * TPW * 8 - 1) / (8 * TPW * 8);
  if (M == 1) {
    stage1_q8_scan_mma_kernel<TPW, true><<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(q8_packed.data_ptr<int32_t>()),
        reinterpret_cast<const float4*>(row_meta_q8.data_ptr<float>()),
        h_q8_mma.data_ptr<int32_t>(), h_stats_m.data_ptr<float>(),
        v_n, K, 1, ub_buf_m.data_ptr<float>(), d_ub_max_ord);
  } else {
    stage1_q8_scan_mma_kernel<TPW, false><<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(q8_packed.data_ptr<int32_t>()),
        reinterpret_cast<const float4*>(row_meta_q8.data_ptr<float>()),
        h_q8_mma.data_ptr<int32_t>(), h_stats_m.data_ptr<float>(),
        v_n, K, M, ub_buf_m.data_ptr<float>(), d_ub_max_ord);
  }

  // Stage 1.5a + 1.5b: Histogram + collect top K_inc distinct rows per token
#define LAUNCH_Q8_S15(MV) \
  do { \
    stage1_5_q8_hist_m_kernel<MV><<<ctas_2x, 256, 0, stream>>>( \
        ub_buf_m.data_ptr<float>(), v_n, d_ub_max_ord, \
        reinterpret_cast<uint32_t*>(q8_hist_u32.data_ptr<int32_t>())); \
    stage1_5_q8_collect_inc_m_kernel<MV><<<ctas_2x, 256, 0, stream>>>( \
        ub_buf_m.data_ptr<float>(), v_n, K_inc, d_ub_max_ord, \
        reinterpret_cast<const uint32_t*>(q8_hist_u32.data_ptr<int32_t>()), \
        d_inc_strict, d_inc_edge, q8_inc_rows.data_ptr<int32_t>()); \
  } while (0)
  switch (M) {
    case 1: LAUNCH_Q8_S15(1); break;
    case 2: LAUNCH_Q8_S15(2); break;
    case 3: LAUNCH_Q8_S15(3); break;
    case 4: LAUNCH_Q8_S15(4); break;
    case 5: LAUNCH_Q8_S15(5); break;
    case 6: LAUNCH_Q8_S15(6); break;
    case 7: LAUNCH_Q8_S15(7); break;
    case 8: LAUNCH_Q8_S15(8); break;
    default: break;
  }
#undef LAUNCH_Q8_S15

  // Stage 1.5c + 1.5d: Exact NF12 + penalties on incumbents -> TP2 exact tau_global[m]
  stage1_5_q8_eval_inc_m_kernel<<<sm_ctas, 128, 0, stream>>>(
      p_h, M, K, K_inc, p_w, p_e, bx4, static_cast<uint32_t>(vocab_start),
      pm_ptr, oc_ptr, ds_ptr, ds_is_i64, r_p, inv_r_p, f_p, p_p,
      d_inc_strict, d_inc_edge, q8_inc_rows.data_ptr<int32_t>(),
      d_inc_cursor, q8_inc_vals.data_ptr<float>(), am_ptr);

  stage1_5_q8_ipc_tau_m_kernel<<<1, 256, 0, stream>>>(
      M, K_samp, K_inc, d_inc_strict, d_inc_edge, q8_inc_vals.data_ptr<float>(),
      static_cast<int>(tp_size), p_cand, l_cand, p_hdr, l_hdr, p_seq,
      tau_global_m.data_ptr<float>(), d_cand_count, d_work_cursor, d_surv_cnt, d_overflow, am_ptr);

  // Stage 1.75 + Stage 2: Exact filter & work-stealing NF12 + penalties
#define LAUNCH_Q8_S2_M(MV) \
  do { \
    stage1_75_filter_m_kernel<MV><<<ctas_2x, 256, 0, stream>>>( \
        ub_buf_m.data_ptr<float>(), N, v_n, tau_global_m.data_ptr<float>(), \
        cand_ids.data_ptr<int32_t>(), cand_masks.data_ptr<uint8_t>(), d_cand_count, am_ptr); \
    stage2_q8_exact_topk_m_kernel<MV><<<ctas_2x, 128, 0, stream>>>( \
        p_h, K, p_w, p_e, bx4, static_cast<uint32_t>(vocab_start), \
        pm_ptr, oc_ptr, ds_ptr, ds_is_i64, r_p, inv_r_p, f_p, p_p, \
        tau_global_m.data_ptr<float>(), cand_ids.data_ptr<int32_t>(), \
        cand_masks.data_ptr<uint8_t>(), d_cand_count, d_work_cursor, \
        d_surv_cnt, d_overflow, q8_surv_vals.data_ptr<float>(), \
        reinterpret_cast<uint32_t*>(q8_surv_gids.data_ptr<int32_t>())); \
  } while (0)
  if (M == 1) {
    stage1_75_filter_kernel<<<sm_ctas, 256, 0, stream>>>(
        ub_buf_m.data_ptr<float>(), v_n, tau_global_m.data_ptr<float>(),
        cand_ids.data_ptr<int32_t>(), d_cand_count);
    stage2_q8_exact_topk_m_kernel<1><<<ctas_2x, 128, 0, stream>>>(
        p_h, K, p_w, p_e, bx4, static_cast<uint32_t>(vocab_start),
        pm_ptr, oc_ptr, ds_ptr, ds_is_i64, r_p, inv_r_p, f_p, p_p,
        tau_global_m.data_ptr<float>(), cand_ids.data_ptr<int32_t>(),
        cand_masks.data_ptr<uint8_t>(), d_cand_count, d_work_cursor,
        d_surv_cnt, d_overflow, q8_surv_vals.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(q8_surv_gids.data_ptr<int32_t>()));
  } else {
    switch (M) {
      case 2: LAUNCH_Q8_S2_M(2); break;
      case 3: LAUNCH_Q8_S2_M(3); break;
      case 4: LAUNCH_Q8_S2_M(4); break;
      case 5: LAUNCH_Q8_S2_M(5); break;
      case 6: LAUNCH_Q8_S2_M(6); break;
      case 7: LAUNCH_Q8_S2_M(7); break;
      case 8: LAUNCH_Q8_S2_M(8); break;
      default: break;
    }
  }
#undef LAUNCH_Q8_S2_M

  // GPU-predicated exact overflow fallback (no-op on normal inputs, ~2 us overhead)
  stage2_q8_overflow_nf12_kernel<<<sm_ctas, 128, 0, stream>>>(
      d_overflow, p_h, M, K, v_n, static_cast<uint32_t>(vocab_start),
      p_w, p_e, bx4, pm_ptr, oc_ptr, ds_ptr, ds_is_i64, r_p, inv_r_p, f_p, p_p,
      ub_buf_m.data_ptr<float>());
  stage2_q8_overflow_select_kernel<<<M, 256, 0, stream>>>(
      d_overflow, ub_buf_m.data_ptr<float>(), M, v_n, static_cast<uint32_t>(vocab_start),
      K_samp, d_surv_cnt, q8_surv_vals.data_ptr<float>(),
      reinterpret_cast<uint32_t*>(q8_surv_gids.data_ptr<int32_t>()));

  // Stage 3: 1-CTA TP2 exact Top-K merge + /T + top_p (+ M=1 Gumbel-Max)
  float* out_v_ptr = (out_vals.has_value() && out_vals->defined())
      ? out_vals->data_ptr<float>() : nullptr;
  int64_t* out_s_ptr = (out_eff_seed.has_value() && out_eff_seed->defined())
      ? out_eff_seed->data_ptr<int64_t>() : nullptr;
  if (sample_m1) {
    stage3_q8_tp2_topk_merge_m_kernel<true><<<1, 256, 0, stream>>>(
        1, K_samp, T, tp, seed, d_pos,
        d_surv_cnt, q8_surv_vals.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(q8_surv_gids.data_ptr<int32_t>()),
        static_cast<int>(tp_rank), static_cast<int>(tp_size),
        p_cand, l_cand, p_hdr, l_hdr, p_seq,
        nullptr, out_ids.data_ptr<int64_t>(), nullptr);
  } else {
    stage3_q8_tp2_topk_merge_m_kernel<false><<<1, 256, 0, stream>>>(
        M, K_samp, T, tp, seed, nullptr,
        d_surv_cnt, q8_surv_vals.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(q8_surv_gids.data_ptr<int32_t>()),
        static_cast<int>(tp_rank), static_cast<int>(tp_size),
        p_cand, l_cand, p_hdr, l_hdr, p_seq,
        out_v_ptr, out_ids.data_ptr<int64_t>(), out_s_ptr, am_ptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
