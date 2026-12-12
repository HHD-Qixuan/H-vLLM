// SPDX-License-Identifier: Apache-2.0
// Phase 9 Wave 3A: Modular High-Occupancy Multi-Arch NF12 MedM V2 & 1-Pass Fused Top-K
// - Strictly 0-ULP bit-exact to FP16 reference (NO --use_fast_math)
// - Multi-arch SM75+ (dynamic sm_count grid sizing, zero hardcoded 68-SM or Qwen4 shapes)
// - Included cleanly by nf12_sm75.cu; controlled independently for instant A/B & clean rollback.
#pragma once

namespace nf12_sm75 {

// ---------------------------------------------------------------------------
// 1. High-Occupancy NF12 MedM V2 MMA (9 <= M <= 32, optional SplitK + PREPUSH)
//    Fixes low CTA occupancy on N=2048..6176 (out_proj/in_proj) by decoupling
//    NWarps (2 or 4) and SplitK (1, 2, or 4) while double-buffering x in SMEM.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t medm_v2_clear_pos_zero_u16x2(uint32_t w) {
  uint32_t lo = w & 0xFFFFu;
  uint32_t hi = w & 0xFFFF0000u;
  lo = (lo == 0u) ? 0x8000u : lo;
  hi = (hi == 0u) ? 0x80000000u : hi;
  return lo | hi;
}

template <int NWarps, int MGroups, int SplitK, bool PREPUSH>
__global__ void __launch_bounds__(NWarps * 32) small_m_mma_medm_v2_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, int grid_n, const __half* __restrict__ bias,
    __half* __restrict__ y, int64_t ldy,
    float* __restrict__ workspace, int32_t* __restrict__ tile_done,
    uint4* __restrict__ peer_sm_pp_u4, const uint32_t* __restrict__ d_sm_pp_seq) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tile = blockIdx.x * NWarps + warp;
  const int sk = (SplitK > 1) ? blockIdx.y : 0;
  const bool valid_tile = (tile < grid_n);

  const int chunk = (kb + SplitK - 1) / SplitK;
  const int p_begin = sk * chunk;
  const int p_end = min(kb, p_begin + chunk);
  const int p_cnt = max(0, p_end - p_begin);

  union SmemBuf {
    __align__(16) __half x[2][MGroups * 8][72];
    __align__(16) __half out[NWarps][8][16];
  };
  __shared__ SmemBuf smem;

  const uint8_t* w_base =
      weights + static_cast<size_t>(tile) * kb * kSuperAtomBytes + lane * 16;

  const int total_v4 = m * 8;
  uint4 w_cur[3];
  if (p_cnt > 0) {
    const int k0 = p_begin * 64;
    for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      *reinterpret_cast<uint4*>(&smem.x[0][r][c8 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + k0 + c8 * 8));
    }
    if (valid_tile) {
      const uint8_t* wptr = w_base + static_cast<size_t>(p_begin) * kSuperAtomBytes;
      w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
      w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
      w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
    }
  }
  __syncthreads();

  int tok_idx[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    tok_idx[mg] = min(mg * 8 + g, m - 1);
  }
  float acc[MGroups][4]{};

  for (int lp = 0; lp < p_cnt; ++lp) {
    const int cur_buf = lp & 1;
    const int nxt_buf = cur_buf ^ 1;
    uint4 w_nxt[3];
    if (lp + 1 < p_cnt) {
      const int p_nxt = p_begin + lp + 1;
      const int k_next = p_nxt * 64;
      for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        *reinterpret_cast<uint4*>(&smem.x[nxt_buf][r][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<size_t>(r) * ldx + k_next + c8 * 8));
      }
      if (valid_tile) {
        const uint8_t* wptr = w_base + static_cast<size_t>(p_nxt) * kSuperAtomBytes;
        w_nxt[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
        w_nxt[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
        w_nxt[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
      }
    }
    if (valid_tile) {
      uint32_t a[4][4];
      decode_fp16_fragments_4(w_cur, base_x4, escapes, a);
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int col_a = atom * 16 + 2 * t;
#pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          const uint32_t* sxp =
              reinterpret_cast<const uint32_t*>(&smem.x[cur_buf][tok_idx[mg]][col_a]);
          const uint32_t b0 = sxp[0];
          const uint32_t b1 = sxp[4];
          mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
        }
      }
    }
    if (lp + 1 < p_cnt) {
      w_cur[0] = w_nxt[0];
      w_cur[1] = w_nxt[1];
      w_cur[2] = w_nxt[2];
      __syncthreads();
    }
  }

  __syncthreads();
  if constexpr (SplitK == 1) {
    if (!valid_tile) return;
    const int n0 = tile * 16 + g;
    const int n1 = n0 + 8;
    const float b0 = (bias != nullptr) ? __half2float(bias[n0]) : 0.0f;
    const float b1 = (bias != nullptr) ? __half2float(bias[n1]) : 0.0f;
    const uint32_t pp_seq = PREPUSH ? d_sm_pp_seq[0] : 0u;
    const size_t pp_slot_base = PREPUSH ? (static_cast<size_t>(pp_seq & 3U) * hvllm::kMaxSmHcTokens) : 0;

#pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      const int m_rem = min(8, m - mg * 8);
      if (m_rem <= 0) break;
      smem.out[warp][2 * t][g] = __float2half_rn(acc[mg][0] + b0);
      smem.out[warp][2 * t + 1][g] = __float2half_rn(acc[mg][1] + b0);
      smem.out[warp][2 * t][g + 8] = __float2half_rn(acc[mg][2] + b1);
      smem.out[warp][2 * t + 1][g + 8] = __float2half_rn(acc[mg][3] + b1);
      __syncwarp();
      if (lane < m_rem * 2) {
        const int lt = lane >> 1;
        const int u2 = lane & 1;
        const uint4 v = reinterpret_cast<const uint4*>(&smem.out[warp][lt][0])[u2];
        const int tok = mg * 8 + lt;
        reinterpret_cast<uint4*>(y + static_cast<size_t>(tok) * ldy)[tile * 2 + u2] = v;
        if constexpr (PREPUSH) {
          const size_t pp_idx = (pp_slot_base + static_cast<size_t>(tok)) * 256 + tile * 2 + u2;
          uint4 pv;
          pv.x = medm_v2_clear_pos_zero_u16x2(v.x);
          pv.y = medm_v2_clear_pos_zero_u16x2(v.y);
          pv.z = medm_v2_clear_pos_zero_u16x2(v.z);
          pv.w = medm_v2_clear_pos_zero_u16x2(v.w);
          asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                       :: "r"(pv.x), "r"(pv.y), "r"(pv.z), "r"(pv.w),
                          "l"(peer_sm_pp_u4 + pp_idx));
        }
      }
      __syncwarp();
    }
  } else {
    // SplitK > 1: deterministic slot write + last-CTA reduction per blockIdx.x
    const int n_cta_cols = NWarps * 16;
    const size_t sk_stride = static_cast<size_t>(m) * n_cta_cols;
    float* cta_ws = workspace + static_cast<size_t>(blockIdx.x) * SplitK * sk_stride;
    float* my_ws = cta_ws + static_cast<size_t>(sk) * sk_stride;
    if (valid_tile) {
      const int col0 = warp * 16 + g;
      const int col1 = col0 + 8;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int r0 = mg * 8 + 2 * t;
        const int r1 = r0 + 1;
        if (r0 < m) {
          st_global_cg(&my_ws[static_cast<size_t>(r0) * n_cta_cols + col0], acc[mg][0]);
          st_global_cg(&my_ws[static_cast<size_t>(r0) * n_cta_cols + col1], acc[mg][2]);
        }
        if (r1 < m) {
          st_global_cg(&my_ws[static_cast<size_t>(r1) * n_cta_cols + col0], acc[mg][1]);
          st_global_cg(&my_ws[static_cast<size_t>(r1) * n_cta_cols + col1], acc[mg][3]);
        }
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
      const int prev = atomicAdd(&tile_done[blockIdx.x], 1);
      s_last = (prev == SplitK - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    const int cta_n0 = blockIdx.x * n_cta_cols;
    const int valid_cols = min(n_cta_cols, grid_n * 16 - cta_n0);
    const uint32_t pp_seq = PREPUSH ? d_sm_pp_seq[0] : 0u;
    const size_t pp_slot_base = PREPUSH ? (static_cast<size_t>(pp_seq & 3U) * hvllm::kMaxSmHcTokens) : 0;

    if constexpr (PREPUSH) {
      // Process 8 tokens at a time via smem.out for coalesced 16B write + NVLink prepush
      const int base_tile = blockIdx.x * NWarps;
      for (int mg = 0; mg < MGroups; ++mg) {
        const int m_rem = min(8, m - mg * 8);
        if (m_rem <= 0) break;
        const int total_e = m_rem * valid_cols;
        for (int idx = tid; idx < total_e; idx += NWarps * 32) {
          const int lt = idx / valid_cols;
          const int c = idx - lt * valid_cols;
          const int tok = mg * 8 + lt;
          const size_t off = static_cast<size_t>(tok) * n_cta_cols + c;
          float sum = ld_global_cg(&cta_ws[off]);
#pragma unroll
          for (int s = 1; s < SplitK; ++s) {
            sum += ld_global_cg(&cta_ws[static_cast<size_t>(s) * sk_stride + off]);
          }
          if (bias != nullptr) sum += __half2float(bias[cta_n0 + c]);
          smem.out[c >> 4][lt][c & 15] = __float2half_rn(sum);
        }
        __syncthreads();
        const int valid_u4 = (valid_cols >> 3);
        const int total_u4 = m_rem * valid_u4;
        for (int idx = tid; idx < total_u4; idx += NWarps * 32) {
          const int lt = idx / valid_u4;
          const int u = idx - lt * valid_u4;
          const int w_i = u >> 1;
          const int u2 = u & 1;
          const uint4 v = reinterpret_cast<const uint4*>(&smem.out[w_i][lt][0])[u2];
          const int tok = mg * 8 + lt;
          const int g_u4 = (base_tile + w_i) * 2 + u2;
          reinterpret_cast<uint4*>(y + static_cast<size_t>(tok) * ldy)[g_u4] = v;
          const size_t pp_idx = (pp_slot_base + static_cast<size_t>(tok)) * 256 + g_u4;
          uint4 pv;
          pv.x = medm_v2_clear_pos_zero_u16x2(v.x);
          pv.y = medm_v2_clear_pos_zero_u16x2(v.y);
          pv.z = medm_v2_clear_pos_zero_u16x2(v.z);
          pv.w = medm_v2_clear_pos_zero_u16x2(v.w);
          asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                       :: "r"(pv.x), "r"(pv.y), "r"(pv.z), "r"(pv.w),
                          "l"(peer_sm_pp_u4 + pp_idx));
        }
        __syncthreads();
      }
    } else {
      const int total_e = m * valid_cols;
      for (int idx = tid; idx < total_e; idx += NWarps * 32) {
        const int tok = idx / valid_cols;
        const int c = idx - tok * valid_cols;
        const size_t off = static_cast<size_t>(tok) * n_cta_cols + c;
        float sum = ld_global_cg(&cta_ws[off]);
#pragma unroll
        for (int s = 1; s < SplitK; ++s) {
          sum += ld_global_cg(&cta_ws[static_cast<size_t>(s) * sk_stride + off]);
        }
        if (bias != nullptr) sum += __half2float(bias[cta_n0 + c]);
        y[static_cast<size_t>(tok) * ldy + cta_n0 + c] = __float2half_rn(sum);
      }
      __syncthreads();
    }
    if (tid == 0) atomicExch(&tile_done[blockIdx.x], 0);
  }
}

// ---------------------------------------------------------------------------
// 2. High-Occupancy SMEM-Staged NF12 Gate+Up+SiLU (+ Shared Gate) for 9<=M<=32
//    Stages x[M, 64] ONCE per super-atom into SMEM (shared by gate & up warps),
//    with HalfWarps=1 or 2 and SplitK=4 or 8 so N_half=256 launches 64..128 CTAs!
// ---------------------------------------------------------------------------
// Fast parallel shared_gate helper: each CTA (sk in 0..SplitK-1) handles rows
// m = sk, sk + SplitK, ... with warp-level reduction (zero __syncthreads()!).
template <int Warps, int SplitK>
__device__ __forceinline__ void run_shared_gate_cta_fast(
    const __half* __restrict__ x,
    const __half* __restrict__ gate_w,
    float* __restrict__ gate_scale_out,
    int M,
    int K,
    int sk) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  // Each warp owns rows: m = (sk * Warps + warp), stride = SplitK * Warps
  // With SplitK=8, Warps=2 -> 16 warps handle M=32 rows -> 2 rows/warp, ZERO __syncthreads!
  constexpr int TotalWarps = SplitK * Warps;
  const int w_global = sk * Warps + warp;
  if (w_global >= M) return;
  const int n_rows = (M - 1 - w_global) / TotalWarps + 1;
  // For M<=32, SplitK>=4, Warps=2: n_rows <= 4! Load gate_w ONCE per chunk and dot all n_rows!
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int col = lane * 8; col < K; col += 256) {
    const float4 vw = __ldg(reinterpret_cast<const float4*>(gate_w + col));
    const __half2* hw = reinterpret_cast<const __half2*>(&vw);
    float2 fw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) fw[i] = __half22float2(hw[i]);
    for (int r = 0; r < n_rows; ++r) {
      const int row = w_global + r * TotalWarps;
      const float4 vx = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * K + col));
      const __half2* hx = reinterpret_cast<const __half2*>(&vx);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fx = __half22float2(hx[i]);
        acc[r] = __fmaf_rn(fx.x, fw[i].x, acc[r]);
        acc[r] = __fmaf_rn(fx.y, fw[i].y, acc[r]);
      }
    }
  }
  for (int r = 0; r < n_rows; ++r) {
    float s = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) {
      const float gv = __half2float(__float2half_rn(s));
      gate_scale_out[w_global + r * TotalWarps] = 1.0f / (1.0f + expf(-gv));
    }
  }
}

template <int HalfWarps, int MGroups, int SplitK>
__global__ void __launch_bounds__(HalfWarps * 64) nf12_gate_up_silu_medm_v2(
    const __half* __restrict__ x,
    int m,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int n_half,
    const __half* __restrict__ gate_w,
    float* __restrict__ gate_scale_out,
    __half* __restrict__ out,
    float* __restrict__ workspace,
    int32_t* __restrict__ tile_done) {
  constexpr int Warps = HalfWarps * 2;
  const int tile_half = n_half >> 4;
  const int tile = blockIdx.x;
  const int sk = blockIdx.y;
  if (tile == tile_half) {
    if (gate_w != nullptr) {
      run_shared_gate_cta_fast<Warps, SplitK>(x, gate_w, gate_scale_out, m, kb * 64, sk);
    }
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int is_up = (warp >= HalfWarps) ? 1 : 0;

  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const int my_tile = tile + is_up * tile_half;
  const uint8_t* w_base =
      weights + static_cast<size_t>(my_tile) * kb * kSuperAtomBytes + lane * 16;

  // Stage HalfWarps super-atoms (HalfWarps * 64 cols) per step into SMEM!
  // For HalfWarps=1: 64 cols double-buffered = 9.2 KB SMEM -> up to 6 CTAs/SM!
  // For HalfWarps=2: 128 cols single-buffered? Keep HalfWarps=1 (2 warps/CTA) or
  // iterate 1 super-atom at a time where sub_warp splits K inside chunk?
  // With HalfWarps=1 (2 warps/CTA, warp 0=gate, warp 1=up), BOTH warps share
  // the exact same super-atom p in SMEM[cur_buf] with ZERO cross-warp K-reduction!
  static_assert(HalfWarps == 1, "nf12_gate_up_silu_medm_v2 uses HalfWarps=1 (1 gate warp + 1 up warp sharing SMEM x)");

  __shared__ __align__(16) __half s_x[2][MGroups * 8][72];

  const int total_v4 = m * 8;
  uint4 w_cur[3];
  if (count > 0) {
    const int k0 = k_begin * 64;
    for (int idx = tid; idx < total_v4; idx += Warps * 32) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      *reinterpret_cast<uint4*>(&s_x[0][r][c8 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + k0 + c8 * 8));
    }
    const uint8_t* wptr = w_base + static_cast<size_t>(k_begin) * kSuperAtomBytes;
    w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
    w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
    w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
  }
  __syncthreads();

  int tok_idx[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    tok_idx[mg] = min(mg * 8 + g, m - 1);
  }
  float acc[MGroups][4]{};

  for (int lp = 0; lp < count; ++lp) {
    const int cur_buf = lp & 1;
    const int nxt_buf = cur_buf ^ 1;
    uint4 w_nxt[3];
    if (lp + 1 < count) {
      const int p_nxt = k_begin + lp + 1;
      const int k_next = p_nxt * 64;
      for (int idx = tid; idx < total_v4; idx += Warps * 32) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        *reinterpret_cast<uint4*>(&s_x[nxt_buf][r][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + k_next + c8 * 8));
      }
      const uint8_t* wptr = w_base + static_cast<size_t>(p_nxt) * kSuperAtomBytes;
      w_nxt[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
      w_nxt[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
      w_nxt[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
    }
    uint32_t a[4][4];
    decode_fp16_fragments_4(w_cur, base_x4, escapes, a);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int col_a = atom * 16 + 2 * t;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t* sxp =
            reinterpret_cast<const uint32_t*>(&s_x[cur_buf][tok_idx[mg]][col_a]);
        const uint32_t b0 = sxp[0];
        const uint32_t b1 = sxp[4];
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
      }
    }
    if (lp + 1 < count) {
      w_cur[0] = w_nxt[0];
      w_cur[1] = w_nxt[1];
      w_cur[2] = w_nxt[2];
      __syncthreads();
    }
  }

  // Write partial [m, 32] (col 0..15 = gate, 16..31 = up) directly to workspace (ZERO SMEM transpose!)
  const int tile_stride = m * 32;
  float* tile_ws = workspace + static_cast<size_t>(tile) * SplitK * tile_stride;
  float* my_ws = tile_ws + static_cast<size_t>(sk) * tile_stride;
  const int c0 = is_up * 16 + g;
  const int c1 = c0 + 8;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int r0 = mg * 8 + 2 * t;
    const int r1 = r0 + 1;
    if (r0 < m) {
      st_global_cg(&my_ws[r0 * 32 + c0], acc[mg][0]);
      st_global_cg(&my_ws[r0 * 32 + c1], acc[mg][2]);
    }
    if (r1 < m) {
      st_global_cg(&my_ws[r1 * 32 + c0], acc[mg][1]);
      st_global_cg(&my_ws[r1 * 32 + c1], acc[mg][3]);
    }
  }

  __threadfence();
  __syncthreads();
  __shared__ int s_last;
  if (tid == 0) {
    const int prev = atomicAdd(&tile_done[tile], 1);
    s_last = (prev == SplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;

  for (int i = tid; i < m * 16; i += Warps * 32) {
    const int tok = i >> 4;
    const int col = i & 15;
    float g_sum = ld_global_cg(&tile_ws[tok * 32 + col]);
    float u_sum = ld_global_cg(&tile_ws[tok * 32 + 16 + col]);
#pragma unroll
    for (int s_i = 1; s_i < SplitK; ++s_i) {
      g_sum += ld_global_cg(&tile_ws[s_i * tile_stride + tok * 32 + col]);
      u_sum += ld_global_cg(&tile_ws[s_i * tile_stride + tok * 32 + 16 + col]);
    }
    const float gv = __half2float(__float2half_rn(g_sum));
    const float uv = __half2float(__float2half_rn(u_sum));
    out[static_cast<size_t>(tok) * n_half + tile * 16 + col] =
        __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
  }
  __syncthreads();
  if (tid == 0) atomicExch(&tile_done[tile], 0);
}

// ---------------------------------------------------------------------------
// 3. 1-Pass Fused NF12 MedM Exact Top-K LMHead (2 <= M <= 32, 1 <= top_k <= 64)
//    - 0-ULP bit-exact to full FP16 logits + descending Top-K (lower ID wins ties).
//    - Dynamic grid G = min(2 * sm_count, num_cta_blocks) persistent grid-stride.
//    - Threshold-pruned SMEM staging + warp-register bitonic compaction ->
//      99.5%+ of vocab rows skip SMEM writes & sorting; zero-overflow loop guarantees
//      100% mathematical exactness even on adversarial sorted inputs!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void warp_bitonic_sort32(uint64_t& v, int lane, bool asc) {
  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) == 0) ? asc : !asc;
    #pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
      const bool take_hi = ((lane & stride) != 0) ? dir : !dir;
      if (take_hi) {
        v = (v > other) ? v : other;
      } else {
        v = (v < other) ? v : other;
      }
    }
  }
}

__device__ __forceinline__ void warp_bitonic_merge32_desc(uint64_t& v, int lane) {
  #pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
    const bool keep_hi = ((lane & stride) == 0);
    if (keep_hi) {
      v = (v > other) ? v : other;
    } else {
      v = (v < other) ? v : other;
    }
  }
}

// Compact buf[0..cnt-1] (cnt <= 64) into descending top_k (top_k <= 32) using 1 warp!
__device__ __forceinline__ void warp_compact_64_to_k(
    uint64_t* buf, int cnt, int top_k, uint64_t* thresh_out, int32_t* cnt_out, int lane) {
  uint64_t k0 = (lane < cnt) ? buf[lane] : 0ULL;
  uint64_t k1 = (lane + 32 < cnt) ? buf[lane + 32] : 0ULL;
  warp_bitonic_sort32(k0, lane, false);  // desc
  warp_bitonic_sort32(k1, lane, true);   // asc
  // Bitonic split: max(k0, k1) gives exact unordered top-32!
  uint64_t hi = (k0 > k1) ? k0 : k1;
  warp_bitonic_merge32_desc(hi, lane);
  if (lane < top_k) {
    buf[lane] = hi;
  }
  if (lane == top_k - 1) {
    *thresh_out = hi;
    *cnt_out = top_k;
  }
}

// Compact buf[0..cnt-1] (cnt <= 128) into descending top_k (top_k <= 64) using 1 warp!
__device__ __forceinline__ void warp_compact_128_to_k(
    uint64_t* buf, int cnt, int top_k, uint64_t* thresh_out, int32_t* cnt_out, int lane) {
  uint64_t a = (lane < cnt) ? buf[lane] : 0ULL;
  uint64_t b = (lane + 32 < cnt) ? buf[lane + 32] : 0ULL;
  uint64_t c = (lane + 64 < cnt) ? buf[lane + 64] : 0ULL;
  uint64_t d = (lane + 96 < cnt) ? buf[lane + 96] : 0ULL;
  // Sort pairs into 64-desc (a,b) and 64-asc (c,d)
  warp_bitonic_sort32(a, lane, false);
  warp_bitonic_sort32(b, lane, true);
  {
    uint64_t hi = (a > b) ? a : b;
    uint64_t lo = (a > b) ? b : a;
    warp_bitonic_merge32_desc(hi, lane);
    warp_bitonic_merge32_desc(lo, lane);
    a = hi;
    b = lo;  // [a[0..31], b[0..31]] is 64 sorted descending!
  }
  warp_bitonic_sort32(c, lane, false);
  warp_bitonic_sort32(d, lane, true);
  {
    uint64_t hi = (c > d) ? c : d;
    uint64_t lo = (c > d) ? d : c;
    warp_bitonic_merge32_desc(hi, lane);
    warp_bitonic_merge32_desc(lo, lane);
    // Reverse [hi, lo] to ascending: [rev(lo), rev(hi)]
    c = __shfl_sync(0xFFFFFFFFu, lo, 31 - lane);
    d = __shfl_sync(0xFFFFFFFFu, hi, 31 - lane);
  }
  // Bitonic split between 64-desc (a,b) and 64-asc (c,d) -> exact top-64 is (max(a,c), max(b,d))!
  uint64_t t0 = (a > c) ? a : c;
  uint64_t t1 = (b > d) ? b : d;
  // Sort 64 elements (t0, t1) descending
  warp_bitonic_sort32(t0, lane, false);
  warp_bitonic_sort32(t1, lane, true);
  {
    uint64_t hi = (t0 > t1) ? t0 : t1;
    uint64_t lo = (t0 > t1) ? t1 : t0;
    warp_bitonic_merge32_desc(hi, lane);
    warp_bitonic_merge32_desc(lo, lane);
    if (lane < top_k) buf[lane] = hi;
    if (lane + 32 < top_k) buf[lane + 32] = lo;
    if (top_k <= 32) {
      if (lane == top_k - 1) {
        *thresh_out = hi;
        *cnt_out = top_k;
      }
    } else {
      if (lane == top_k - 33) {
        *thresh_out = lo;
        *cnt_out = top_k;
      }
    }
  }
}

template <int NWarps, int MGroups, int Cap>
__global__ void __launch_bounds__(NWarps * 32) nf12_medm_topk_stage1_kernel(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, int grid_n, int valid_n, int vocab_start,
    const __half* __restrict__ bias, int top_k,
    uint64_t* __restrict__ cta_out_keys) {
  static_assert(Cap == 64 || Cap == 128, "Cap must be 64 (top_k<=32) or 128 (top_k<=64)");
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int total_blocks = (grid_n + NWarps - 1) / NWarps;

  __shared__ __align__(16) __half s_x[2][MGroups * 8][72];
  __shared__ __align__(16) uint64_t s_buf[MGroups * 8][Cap];
  __shared__ uint64_t s_thresh[MGroups * 8];
  __shared__ int32_t s_cnt[MGroups * 8];
  __shared__ int32_t s_overflow;

  if (tid < MGroups * 8) {
    s_thresh[tid] = 0ULL;
    s_cnt[tid] = 0;
  }
  __syncthreads();

  int tok_idx[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    tok_idx[mg] = min(mg * 8 + g, m - 1);
  }
  const int total_v4 = m * 8;

  for (int blk = blockIdx.x; blk < total_blocks; blk += gridDim.x) {
    const int tile = blk * NWarps + warp;
    const bool valid_tile = (tile < grid_n);
    const uint8_t* w_base =
        weights + static_cast<size_t>(tile) * kb * kSuperAtomBytes + lane * 16;

    // Preload k-block 0 into s_x[0] and w_cur
    for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      *reinterpret_cast<uint4*>(&s_x[0][r][c8 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + c8 * 8));
    }
    uint4 w_cur[3];
    if (valid_tile && kb > 0) {
      w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(w_base));
      w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(w_base + kPlaneBytes));
      w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(w_base + 2 * kPlaneBytes));
    }
    __syncthreads();

    float acc[MGroups][4]{};
    for (int p = 0; p < kb; ++p) {
      const int cur_buf = p & 1;
      const int nxt_buf = cur_buf ^ 1;
      uint4 w_nxt[3];
      if (p + 1 < kb) {
        const int k_next = (p + 1) * 64;
        for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
          const int r = idx >> 3;
          const int c8 = idx & 7;
          *reinterpret_cast<uint4*>(&s_x[nxt_buf][r][c8 * 8]) =
              __ldg(reinterpret_cast<const uint4*>(
                  x + static_cast<size_t>(r) * ldx + k_next + c8 * 8));
        }
        if (valid_tile) {
          const uint8_t* wptr = w_base + static_cast<size_t>(p + 1) * kSuperAtomBytes;
          w_nxt[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
          w_nxt[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
          w_nxt[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
        }
      }
      if (valid_tile) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(w_cur, base_x4, escapes, a);
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int col_a = atom * 16 + 2 * t;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t* sxp =
                reinterpret_cast<const uint32_t*>(&s_x[cur_buf][tok_idx[mg]][col_a]);
            const uint32_t b0 = sxp[0];
            const uint32_t b1 = sxp[4];
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
      if (p + 1 < kb) {
        w_cur[0] = w_nxt[0];
        w_cur[1] = w_nxt[1];
        w_cur[2] = w_nxt[2];
        __syncthreads();
      }
    }

    // Threshold-pruned insertion into SMEM s_buf[tok][0..Cap-1]
    const int n0 = tile * 16 + g;
    const int n1 = n0 + 8;
    const bool v0 = valid_tile && (n0 < valid_n);
    const bool v1 = valid_tile && (n1 < valid_n);
    const int gid0 = vocab_start + n0;
    const int gid1 = vocab_start + n1;
    const float b0 = (v0 && bias != nullptr) ? __half2float(bias[n0]) : 0.0f;
    const float b1 = (v1 && bias != nullptr) ? __half2float(bias[n1]) : 0.0f;

    // Fast path: check if ANY thread in CTA beats threshold for each mg
    #pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      const int r0 = mg * 8 + 2 * t;
      const int r1 = r0 + 1;
      const bool ok00 = v0 && (r0 < m);
      const bool ok01 = v0 && (r1 < m);
      const bool ok10 = v1 && (r0 < m);
      const bool ok11 = v1 && (r1 < m);

      const uint64_t k00 = ok00 ? pack_fp16_argmax_key(acc[mg][0] + b0, gid0) : 0ULL;
      const uint64_t k01 = ok01 ? pack_fp16_argmax_key(acc[mg][1] + b0, gid0) : 0ULL;
      const uint64_t k10 = ok10 ? pack_fp16_argmax_key(acc[mg][2] + b1, gid1) : 0ULL;
      const uint64_t k11 = ok11 ? pack_fp16_argmax_key(acc[mg][3] + b1, gid1) : 0ULL;

      const uint64_t tr0 = (r0 < m) ? s_thresh[r0] : ~0ULL;
      const uint64_t tr1 = (r1 < m) ? s_thresh[r1] : ~0ULL;
      int pending = ((ok00 && k00 > tr0) ? 1 : 0) |
                    ((ok01 && k01 > tr1) ? 2 : 0) |
                    ((ok10 && k10 > tr0) ? 4 : 0) |
                    ((ok11 && k11 > tr1) ? 8 : 0);

      // 1-barrier fast skip: on >95% of tiles, zero candidates beat s_thresh!
      if (!__syncthreads_or(pending != 0)) continue;

      while (true) {
        if (tid == 0) s_overflow = 0;
        __syncthreads();

        if ((pending & 1) && k00 > s_thresh[r0]) {
          int pos = atomicAdd(&s_cnt[r0], 1);
          if (pos < Cap) { s_buf[r0][pos] = k00; pending &= ~1; }
          else { s_overflow = 1; }
        } else { pending &= ~1; }

        if ((pending & 2) && k01 > s_thresh[r1]) {
          int pos = atomicAdd(&s_cnt[r1], 1);
          if (pos < Cap) { s_buf[r1][pos] = k01; pending &= ~2; }
          else { s_overflow = 1; }
        } else { pending &= ~2; }

        if ((pending & 4) && k10 > s_thresh[r0]) {
          int pos = atomicAdd(&s_cnt[r0], 1);
          if (pos < Cap) { s_buf[r0][pos] = k10; pending &= ~4; }
          else { s_overflow = 1; }
        } else { pending &= ~4; }

        if ((pending & 8) && k11 > s_thresh[r1]) {
          int pos = atomicAdd(&s_cnt[r1], 1);
          if (pos < Cap) { s_buf[r1][pos] = k11; pending &= ~8; }
          else { s_overflow = 1; }
        } else { pending &= ~8; }

        __syncthreads();
        const int ovf = s_overflow;

        const int compact_lim = ovf ? top_k : (Cap - 16);
        for (int tok = mg * 8 + warp; tok < min(m, (mg + 1) * 8); tok += NWarps) {
          const int c_raw = s_cnt[tok];
          if (c_raw > compact_lim) {
            const int c_clamped = min(c_raw, Cap);
            if constexpr (Cap == 64) {
              warp_compact_64_to_k(s_buf[tok], c_clamped, top_k, &s_thresh[tok], &s_cnt[tok], lane);
            } else {
              warp_compact_128_to_k(s_buf[tok], c_clamped, top_k, &s_thresh[tok], &s_cnt[tok], lane);
            }
          }
        }
        __syncthreads();
        if (!ovf) break;
      }
    }
  }

  // Final compaction of every token to exact sorted top_k & global writeback
  for (int tok = warp; tok < m; tok += NWarps) {
    const int c_clamped = min(s_cnt[tok], Cap);
    if constexpr (Cap == 64) {
      warp_compact_64_to_k(s_buf[tok], c_clamped, top_k, &s_thresh[tok], &s_cnt[tok], lane);
    } else {
      warp_compact_128_to_k(s_buf[tok], c_clamped, top_k, &s_thresh[tok], &s_cnt[tok], lane);
    }
    uint64_t* dst = cta_out_keys + (static_cast<size_t>(tok) * gridDim.x + blockIdx.x) * top_k;
    for (int k = lane; k < top_k; k += 32) {
      dst[k] = s_buf[tok][k];
    }
  }
}

// Stage 2: Reduce G * top_k per-CTA keys -> exact local top_k (val_f32, id_i64)
// Grid: (m,), Block: (128,) (4 warps)
template <int Cap>
__global__ void __launch_bounds__(128) nf12_medm_topk_stage2_kernel(
    const uint64_t* __restrict__ cta_keys,  // [m, G, top_k]
    int G,
    int top_k,
    float* __restrict__ out_vals,           // [m, top_k]
    int64_t* __restrict__ out_ids) {        // [m, top_k]
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_in = G * top_k;
  const uint64_t* src = cta_keys + static_cast<size_t>(tok) * total_in;

  // Each of 4 warps maintains its own local top_k buffer in SMEM, then warp 0 merges 4 * top_k!
  __shared__ __align__(16) uint64_t s_wbuf[4][Cap];
  __shared__ uint64_t s_wthresh[4];
  __shared__ int32_t s_wcnt[4];

  if (lane == 0) {
    s_wthresh[warp] = 0ULL;
    s_wcnt[warp] = 0;
  }
  __syncwarp();

  // Process 32 keys per iteration per warp (step = 128 across 4 warps)
  for (int base = warp * 32; base < total_in; base += 128) {
    const int idx = base + lane;
    uint64_t key = (idx < total_in) ? __ldg(&src[idx]) : 0ULL;
    bool pending = (idx < total_in) && (key > s_wthresh[warp]);
    while (__any_sync(0xFFFFFFFFu, pending)) {
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pending);
      const int rank = __popc(mask & ((1u << lane) - 1u));
      const int cur_c = s_wcnt[warp];
      const int pos = cur_c + rank;
      if (pending && pos < Cap) {
        s_wbuf[warp][pos] = key;
        pending = false;
      }
      const int added = __popc(mask);
      const int new_c = min(Cap, cur_c + added);
      if (lane == 0) s_wcnt[warp] = new_c;
      __syncwarp();
      if (new_c > Cap - 32 || __any_sync(0xFFFFFFFFu, pending)) {
        if constexpr (Cap == 64) {
          warp_compact_64_to_k(s_wbuf[warp], new_c, top_k, &s_wthresh[warp], &s_wcnt[warp], lane);
        } else {
          warp_compact_128_to_k(s_wbuf[warp], new_c, top_k, &s_wthresh[warp], &s_wcnt[warp], lane);
        }
        __syncwarp();
        if (pending && key <= s_wthresh[warp]) pending = false;
      }
    }
  }

  // Final warp compaction
  if constexpr (Cap == 64) {
    warp_compact_64_to_k(s_wbuf[warp], min(s_wcnt[warp], Cap), top_k, &s_wthresh[warp], &s_wcnt[warp], lane);
  } else {
    warp_compact_128_to_k(s_wbuf[warp], min(s_wcnt[warp], Cap), top_k, &s_wthresh[warp], &s_wcnt[warp], lane);
  }
  __syncthreads();

  // Warp 0 merges all 4 warps' top_k keys (4 * top_k <= 256) into exact top_k
  if (warp == 0) {
    uint64_t* dst_buf = s_wbuf[0];
    int cur_c = top_k;
    for (int w = 1; w < 4; ++w) {
      // Insert up to top_k keys from s_wbuf[w] in chunks of 32
      for (int off = 0; off < top_k; off += 32) {
        const int k = off + lane;
        const bool ok = (k < top_k);
        const uint64_t kv = ok ? s_wbuf[w][k] : 0ULL;
        const bool pass = ok && (kv > s_wthresh[0]);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        const int rank = __popc(mask & ((1u << lane) - 1u));
        const int pos = cur_c + rank;
        if (pass && pos < Cap) {
          dst_buf[pos] = kv;
        }
        cur_c = min(Cap, cur_c + __popc(mask));
        __syncwarp();
        // Handle rare overflow if top_k > Cap - 32 (only happens if Cap==64 & top_k>32, impossible)
        if constexpr (Cap == 64) {
          warp_compact_64_to_k(dst_buf, cur_c, top_k, &s_wthresh[0], &s_wcnt[0], lane);
        } else {
          warp_compact_128_to_k(dst_buf, cur_c, top_k, &s_wthresh[0], &s_wcnt[0], lane);
        }
        cur_c = top_k;
        __syncwarp();
      }
    }
    // Unpack exact descending top_k
    float* ov = out_vals + static_cast<size_t>(tok) * top_k;
    int64_t* oi = out_ids + static_cast<size_t>(tok) * top_k;
    for (int k = lane; k < top_k; k += 32) {
      const uint64_t pk = dst_buf[k];
      const uint32_t key_v = static_cast<uint32_t>(pk >> 32);
      const uint32_t vb = (key_v & 0x80000000u) ? (key_v & 0x7FFFFFFFu) : ~key_v;
      ov[k] = __uint_as_float(vb);
      oi[k] = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFu));
    }
  }
}

// ---------------------------------------------------------------------------
// Host launch helpers (called from nf12_sm75.cu pybind)
// ---------------------------------------------------------------------------
void small_m_mma_medm_v2_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t N,
    int64_t K,
    c10::optional<torch::Tensor> bias,
    torch::Tensor y,
    int64_t nwarps,
    int64_t split_k,
    c10::optional<torch::Tensor> workspace,
    c10::optional<torch::Tensor> tile_done,
    uint64_t peer_sm_pp_ptr = 0ULL,
    uint64_t d_sm_pp_seq_ptr = 0ULL) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  const int grid_n = static_cast<int>(N / 16);
  TORCH_CHECK(M >= 9 && M <= 32, "small_m_mma_medm_v2 requires 9 <= M <= 32");
  TORCH_CHECK(nwarps == 4, "small_m_mma_medm_v2 uses nwarps=4");
  TORCH_CHECK(split_k == 1 || split_k == 4 || split_k == 8, "split_k must be 1, 4, or 8");
  const bool do_pp = (peer_sm_pp_ptr != 0ULL && d_sm_pp_seq_ptr != 0ULL && N == 2048);
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int64_t ldx = x.stride(0);
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const __half* bp = (bias.has_value() && bias->defined()) ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>()) : nullptr;
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  const int64_t ldy = y.stride(0);
  float* ws_p = (split_k > 1 && workspace.has_value() && workspace->defined()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td_p = (split_k > 1 && tile_done.has_value() && tile_done->defined()) ? tile_done->data_ptr<int32_t>() : nullptr;
  uint4* pp_p = do_pp ? reinterpret_cast<uint4*>(peer_sm_pp_ptr) : nullptr;
  const uint32_t* seq_p = do_pp ? reinterpret_cast<const uint32_t*>(d_sm_pp_seq_ptr) : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto dispatch_pp = [&](auto nw_tag, auto mg_tag, auto sk_tag) {
    constexpr int NW = decltype(nw_tag)::value;
    constexpr int MG = decltype(mg_tag)::value;
    constexpr int SK = decltype(sk_tag)::value;
    const dim3 grid((grid_n + NW - 1) / NW, SK);
    if (do_pp) {
      small_m_mma_medm_v2_sm75<NW, MG, SK, true><<<grid, NW * 32, 0, stream>>>(
          xp, ldx, M, wp, ep, bx4, kb, grid_n, bp, yp, ldy, ws_p, td_p, pp_p, seq_p);
    } else {
      small_m_mma_medm_v2_sm75<NW, MG, SK, false><<<grid, NW * 32, 0, stream>>>(
          xp, ldx, M, wp, ep, bx4, kb, grid_n, bp, yp, ldy, ws_p, td_p, pp_p, seq_p);
    }
  };
  auto dispatch_sk = [&](auto mg_tag) {
    if (split_k == 1) dispatch_pp(std::integral_constant<int, 4>{}, mg_tag, std::integral_constant<int, 1>{});
    else if (split_k == 4) dispatch_pp(std::integral_constant<int, 4>{}, mg_tag, std::integral_constant<int, 4>{});
    else dispatch_pp(std::integral_constant<int, 4>{}, mg_tag, std::integral_constant<int, 8>{});
  };
  if (M <= 16) dispatch_sk(std::integral_constant<int, 2>{});
  else if (M <= 24) dispatch_sk(std::integral_constant<int, 3>{});
  else dispatch_sk(std::integral_constant<int, 4>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_gate_up_silu_medm_v2_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t N_half,
    int64_t K,
    c10::optional<torch::Tensor> gate_w,
    c10::optional<torch::Tensor> gate_scale_out,
    torch::Tensor out,
    int64_t split_k,
    torch::Tensor workspace,
    torch::Tensor tile_done) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  const int tile_half = static_cast<int>(N_half / 16);
  TORCH_CHECK(M >= 2 && M <= 32, "nf12_gate_up_silu_medm_v2 requires 2 <= M <= 32");
  TORCH_CHECK(split_k == 4 || split_k == 8, "split_k must be 4 or 8");
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const __half* gwp = (gate_w.has_value() && gate_w->defined()) ? reinterpret_cast<const __half*>(gate_w->data_ptr<at::Half>()) : nullptr;
  float* gsp = (gate_scale_out.has_value() && gate_scale_out->defined()) ? gate_scale_out->data_ptr<float>() : nullptr;
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  float* wsp = workspace.data_ptr<float>();
  int32_t* tdp = tile_done.data_ptr<int32_t>();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int gx = tile_half + ((gwp != nullptr) ? 1 : 0);

  auto go = [&](auto mg_tag) {
    constexpr int MG = decltype(mg_tag)::value;
    nf12_gate_up_silu_medm_v2<1, MG, 8><<<dim3(gx, 8), 64, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, static_cast<int>(N_half), gwp, gsp, op, wsp, tdp);
  };
  if (M <= 16) go(std::integral_constant<int, 2>{});
  else if (M <= 24) go(std::integral_constant<int, 3>{});
  else go(std::integral_constant<int, 4>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_medm_topk_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t N,
    int64_t K,
    int64_t valid_n,
    int64_t vocab_start,
    c10::optional<torch::Tensor> bias,
    int64_t top_k,
    torch::Tensor cta_keys_ws,
    torch::Tensor out_vals,
    torch::Tensor out_ids,
    int64_t grid_ctas) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  const int grid_n = static_cast<int>(N / 16);
  const int total_blocks = (grid_n + 3) / 4;
  const int G = std::max(1, std::min(static_cast<int>(grid_ctas), total_blocks));
  TORCH_CHECK(M >= 1 && M <= 32, "nf12_medm_topk requires 1 <= M <= 32");
  TORCH_CHECK(top_k >= 1 && top_k <= 64, "nf12_medm_topk requires 1 <= top_k <= 64");
  TORCH_CHECK(cta_keys_ws.numel() >= static_cast<int64_t>(M) * G * top_k, "cta_keys_ws too small");
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int64_t ldx = x.stride(0);
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const __half* bp = (bias.has_value() && bias->defined()) ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>()) : nullptr;
  uint64_t* ws_p = reinterpret_cast<uint64_t*>(cta_keys_ws.data_ptr<int64_t>());
  float* ov = out_vals.data_ptr<float>();
  int64_t* oi = out_ids.data_ptr<int64_t>();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto run_cap = [&](auto mg_tag, auto cap_tag) {
    constexpr int MG = decltype(mg_tag)::value;
    constexpr int CAP = decltype(cap_tag)::value;
    nf12_medm_topk_stage1_kernel<4, MG, CAP><<<G, 128, 0, stream>>>(
        xp, ldx, M, wp, ep, bx4, kb, grid_n, static_cast<int>(valid_n),
        static_cast<int>(vocab_start), bp, static_cast<int>(top_k), ws_p);
    nf12_medm_topk_stage2_kernel<CAP><<<M, 128, 0, stream>>>(
        ws_p, G, static_cast<int>(top_k), ov, oi);
  };
  auto dispatch_cap = [&](auto mg_tag) {
    if (top_k <= 32) run_cap(mg_tag, std::integral_constant<int, 64>{});
    else run_cap(mg_tag, std::integral_constant<int, 128>{});
  };
  if (M <= 8) dispatch_cap(std::integral_constant<int, 1>{});
  else if (M <= 16) dispatch_cap(std::integral_constant<int, 2>{});
  else if (M <= 24) dispatch_cap(std::integral_constant<int, 3>{});
  else dispatch_cap(std::integral_constant<int, 4>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// 4. 1-CTA TP2 Exact Top-K Merge + Per-Token /T + Exact Top-P + Seed Sync
//    Reuses sm75_ipc_ops lmh_cand/lmh_hdr/d_lmh_seq ring protocol (100% compatible
//    with Q8-MIPS). Supports 1 <= M <= 32, 1 <= K_max <= 64, num_reqs <= 32.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void nf12_lmh_st_wt_u64(uint64_t* ptr, uint64_t val) {
  asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}
__device__ __forceinline__ uint64_t nf12_lmh_ld_cg_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}
__device__ __forceinline__ void nf12_lmh_st_rel_sys_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t nf12_lmh_ld_acq_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__global__ void __launch_bounds__(256) nf12_tp2_topk_merge_filter_kernel(
    const float* __restrict__ loc_vals,     // [M, K_max] descending
    const int64_t* __restrict__ loc_ids,    // [M, K_max] global ids
    int M,
    int K_max,
    const float* __restrict__ tok_temps,    // [M] fp32 (> 0)
    const float* __restrict__ tok_top_ps,   // [M] fp32 (<= 1)
    const int32_t* __restrict__ tok_top_ks, // [M] int32 (1..K_max)
    const int64_t* __restrict__ in_seeds,   // [num_reqs] int64 (or nullptr)
    int num_reqs,
    int tp_rank,
    int tp_size,
    uint64_t* __restrict__ peer_cand,
    const uint64_t* __restrict__ local_cand,
    uint32_t* __restrict__ peer_hdr,
    const uint32_t* __restrict__ local_hdr,
    uint32_t* __restrict__ d_lmh_seq,
    float* __restrict__ out_vals,           // [M, K_max] fp32
    int64_t* __restrict__ out_ids,          // [M, K_max] int64
    int64_t* __restrict__ out_eff_seeds) {  // [num_reqs] int64 (or nullptr)
  const int tid = threadIdx.x;
  __shared__ uint32_t s_slot;
  const int total_pairs = M * K_max;

  if (tp_size == 2) {
    if (tid == 0) s_slot = d_lmh_seq[0] & 1U;
    __syncthreads();
    const uint32_t slot = s_slot;
    uint64_t* p_c = peer_cand + static_cast<size_t>(slot) * 4096;
    const uint64_t* l_c = local_cand + static_cast<size_t>(slot) * 4096;
    uint32_t* p_h = peer_hdr + static_cast<size_t>(slot) * 8;
    const uint32_t* l_h = local_hdr + static_cast<size_t>(slot) * 8;

    // Push all M * K_max (<= 2048) local top-K (val, gid) pairs over NVLink
    for (int i = tid; i < total_pairs; i += 256) {
      const uint32_t vb = __float_as_uint(loc_vals[i]);
      const uint32_t gi = static_cast<uint32_t>(loc_ids[i]);
      const uint64_t pk = (static_cast<uint64_t>(vb) << 32) | static_cast<uint64_t>(gi);
      nf12_lmh_st_wt_u64(p_c + i, pk);
    }
    // Also push rank 0's seeds in slots [2048 .. 2048 + num_reqs - 1]
    if (in_seeds != nullptr && tid < num_reqs) {
      nf12_lmh_st_wt_u64(p_c + 2048 + tid, static_cast<uint64_t>(in_seeds[tid]));
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t seq = d_lmh_seq[0];
      __threadfence_system();
      nf12_lmh_st_rel_sys_u32(p_h, seq);
      d_lmh_seq[0] = seq + 1U;
      uint64_t spin = 0ULL;
      while (nf12_lmh_ld_acq_sys_u32(l_h) != seq && ++spin < hvllm::kDefaultSleepSpinLimit) {
#if __CUDA_ARCH__ >= 700
        if (spin >= 8192ULL) __nanosleep(16);
#endif
      }
    }
    __syncthreads();

    if (out_eff_seeds != nullptr && in_seeds != nullptr && tid < num_reqs) {
      out_eff_seeds[tid] = (tp_rank == 1)
          ? static_cast<int64_t>(nf12_lmh_ld_cg_u64(l_c + 2048 + tid))
          : in_seeds[tid];
    }

    // 1 thread per token (tid < M <= 32) merges two sorted K_max<=64 lists + /T + exact top_p!
    if (tid < M) {
      const int tok = tid;
      const int tk = tok_top_ks[tok];
      const float temp = tok_temps[tok];
      const float top_p = tok_top_ps[tok];
      const float* lv_ptr = loc_vals + tok * K_max;
      const int64_t* lg_ptr = loc_ids + tok * K_max;
      const uint64_t* pc_ptr = l_c + tok * K_max;

      float mv[64];
      int64_t mg[64];
      int il = 0, ip = 0;
      uint64_t pk = nf12_lmh_ld_cg_u64(pc_ptr);
      float pv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
      int64_t pg = static_cast<int64_t>(static_cast<uint32_t>(pk & 0xFFFFFFFFull));
      float lv = lv_ptr[0];
      int64_t lg = lg_ptr[0];

      for (int o = 0; o < tk; ++o) {
        const bool take_l = (il < K_max) && (ip >= K_max || lv > pv || (lv == pv && lg < pg));
        if (take_l) {
          mv[o] = (temp != 1.0f) ? __fdiv_rn(lv, temp) : lv;
          mg[o] = lg;
          if (++il < K_max) {
            lv = lv_ptr[il];
            lg = lg_ptr[il];
          }
        } else {
          mv[o] = (temp != 1.0f) ? __fdiv_rn(pv, temp) : pv;
          mg[o] = pg;
          if (++ip < K_max) {
            pk = nf12_lmh_ld_cg_u64(pc_ptr + ip);
            pv = __uint_as_float(static_cast<uint32_t>(pk >> 32));
            pg = static_cast<int64_t>(static_cast<uint32_t>(pk & 0xFFFFFFFFull));
          }
        }
      }

      int keep_n = tk;
      if (top_p < 1.0f && tk > 1) {
        const float l_max = mv[0];
        float exps[64];
        double Z = 0.0;
        for (int o = 0; o < tk; ++o) {
          const float e = expf(mv[o] - l_max);
          exps[o] = e;
          Z += static_cast<double>(e);
        }
        const double target = static_cast<double>(top_p) * Z;
        double acc = 0.0;
        int r_star = tk - 1;
        for (int o = 0; o < tk; ++o) {
          acc += static_cast<double>(exps[o]);
          if (acc >= target) {
            r_star = o;
            break;
          }
        }
        keep_n = r_star + 1;
      }

      const float neg_inf = -__int_as_float(0x7f800000);
      float* ov = out_vals + tok * K_max;
      int64_t* oi = out_ids + tok * K_max;
      for (int o = 0; o < K_max; ++o) {
        if (o < keep_n) {
          ov[o] = mv[o];
          oi[o] = mg[o];
        } else {
          ov[o] = neg_inf;
          oi[o] = -1ll;
        }
      }
    }
  } else {
    if (out_eff_seeds != nullptr && in_seeds != nullptr && tid < num_reqs) {
      out_eff_seeds[tid] = in_seeds[tid];
    }
    if (tid < M) {
      const int tok = tid;
      const int tk = tok_top_ks[tok];
      const float temp = tok_temps[tok];
      const float top_p = tok_top_ps[tok];
      const float* lv_ptr = loc_vals + tok * K_max;
      const int64_t* lg_ptr = loc_ids + tok * K_max;

      float mv[64];
      int64_t mg[64];
      for (int o = 0; o < tk; ++o) {
        mv[o] = (temp != 1.0f) ? __fdiv_rn(lv_ptr[o], temp) : lv_ptr[o];
        mg[o] = lg_ptr[o];
      }
      int keep_n = tk;
      if (top_p < 1.0f && tk > 1) {
        const float l_max = mv[0];
        float exps[64];
        double Z = 0.0;
        for (int o = 0; o < tk; ++o) {
          const float e = expf(mv[o] - l_max);
          exps[o] = e;
          Z += static_cast<double>(e);
        }
        const double target = static_cast<double>(top_p) * Z;
        double acc = 0.0;
        int r_star = tk - 1;
        for (int o = 0; o < tk; ++o) {
          acc += static_cast<double>(exps[o]);
          if (acc >= target) {
            r_star = o;
            break;
          }
        }
        keep_n = r_star + 1;
      }
      const float neg_inf = -__int_as_float(0x7f800000);
      float* ov = out_vals + tok * K_max;
      int64_t* oi = out_ids + tok * K_max;
      for (int o = 0; o < K_max; ++o) {
        if (o < keep_n) {
          ov[o] = mv[o];
          oi[o] = mg[o];
        } else {
          ov[o] = neg_inf;
          oi[o] = -1ll;
        }
      }
    }
  }
}

void nf12_tp2_topk_merge_filter_launch(
    torch::Tensor loc_vals,
    torch::Tensor loc_ids,
    torch::Tensor tok_temps,
    torch::Tensor tok_top_ps,
    torch::Tensor tok_top_ks,
    c10::optional<torch::Tensor> in_seeds,
    int64_t tp_rank,
    int64_t tp_size,
    uint64_t peer_cand_ptr,
    uint64_t local_cand_ptr,
    uint64_t peer_hdr_ptr,
    uint64_t local_hdr_ptr,
    uint64_t d_lmh_seq_ptr,
    torch::Tensor out_vals,
    torch::Tensor out_ids,
    c10::optional<torch::Tensor> out_eff_seeds) {
  const c10::cuda::CUDAGuard device_guard(loc_vals.device());
  const int M = static_cast<int>(loc_vals.size(0));
  const int K_max = static_cast<int>(loc_vals.size(1));
  TORCH_CHECK(M >= 1 && M <= 32 && K_max >= 1 && K_max <= 64);
  const int num_reqs = (in_seeds.has_value() && in_seeds->defined()) ? static_cast<int>(in_seeds->numel()) : 0;
  TORCH_CHECK(num_reqs <= 32);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  nf12_tp2_topk_merge_filter_kernel<<<1, 256, 0, stream>>>(
      loc_vals.data_ptr<float>(),
      loc_ids.data_ptr<int64_t>(),
      M, K_max,
      tok_temps.data_ptr<float>(),
      tok_top_ps.data_ptr<float>(),
      tok_top_ks.data_ptr<int32_t>(),
      (num_reqs > 0) ? in_seeds->data_ptr<int64_t>() : nullptr,
      num_reqs,
      static_cast<int>(tp_rank),
      static_cast<int>(tp_size),
      reinterpret_cast<uint64_t*>(peer_cand_ptr),
      reinterpret_cast<const uint64_t*>(local_cand_ptr),
      reinterpret_cast<uint32_t*>(peer_hdr_ptr),
      reinterpret_cast<const uint32_t*>(local_hdr_ptr),
      reinterpret_cast<uint32_t*>(d_lmh_seq_ptr),
      out_vals.data_ptr<float>(),
      out_ids.data_ptr<int64_t>(),
      (out_eff_seeds.has_value() && out_eff_seeds->defined()) ? out_eff_seeds->data_ptr<int64_t>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// 5. Phase 9 MedM V3: K-Split-in-CTA NF12 MMA (9 <= M <= 32, N <= 2048)
//    - 1 CTA per 16-row super-atom (N=2048 -> 128 CTAs, N=1024 -> 64 CTAs).
//    - KWarps=4 warps split K inside the CTA, each staging its own 64-col slice
//      of x into bank-conflict-free SMEM with ZERO __syncthreads() in the K-loop,
//      ZERO global SplitK workspace, ZERO __threadfence(), ZERO atomic barriers!
//    - Optional 16B uint4 NVLink PREPUSH directly from coalesced SMEM epilogue.
// ---------------------------------------------------------------------------
template <int KWarps, int MGroups, bool PREPUSH>
__global__ void __launch_bounds__(KWarps * 32) small_m_mma_medm_v3_ksplit_cta_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, const __half* __restrict__ bias,
    __half* __restrict__ y, int64_t ldy,
    uint4* __restrict__ peer_sm_pp_u4, const uint32_t* __restrict__ d_sm_pp_seq) {
  constexpr int kMMax = MGroups * 8;
  const int tile = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SmemV3 {
    __align__(16) __half s_x[KWarps][kMMax][72];
    struct {
      __align__(16) float s_red[KWarps][kMMax][16];
      __align__(16) __half s_out[kMMax][16];
    } ep;
  };
  __shared__ SmemV3 smem;

  const uint8_t* w_base = weights + static_cast<size_t>(tile) * kb * kSuperAtomBytes + lane * 16;
  const int total_u4_per_warp = m * 8;

  int tok_idx[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) tok_idx[mg] = min(mg * 8 + g, m - 1);

  float acc[MGroups][4]{};
  uint4 w_cur[3];
  if (warp < kb) {
    const uint8_t* wp = w_base + static_cast<size_t>(warp) * kSuperAtomBytes;
    w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(wp));
    w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(wp + kPlaneBytes));
    w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(wp + 2 * kPlaneBytes));
  }

  for (int p = warp; p < kb; p += KWarps) {
    const int k0 = p * 64;
    for (int idx = lane; idx < total_u4_per_warp; idx += 32) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      *reinterpret_cast<uint4*>(&smem.s_x[warp][r][c8 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + k0 + c8 * 8));
    }
    __syncwarp();

    uint32_t a[4][4];
    decode_fp16_fragments_4(w_cur, base_x4, escapes, a);
    if (p + KWarps < kb) {
      const uint8_t* wp = w_base + static_cast<size_t>(p + KWarps) * kSuperAtomBytes;
      w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(wp));
      w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(wp + kPlaneBytes));
      w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(wp + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int col_a = atom * 16 + 2 * t;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t* sxp = reinterpret_cast<const uint32_t*>(&smem.s_x[warp][tok_idx[mg]][col_a]);
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], sxp[0]);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], sxp[4]);
      }
    }
    __syncwarp();
  }
  __syncthreads();

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int r0 = mg * 8 + 2 * t;
    const int r1 = r0 + 1;
    smem.ep.s_red[warp][r0][g] = acc[mg][0];
    smem.ep.s_red[warp][r0][g + 8] = acc[mg][2];
    smem.ep.s_red[warp][r1][g] = acc[mg][1];
    smem.ep.s_red[warp][r1][g + 8] = acc[mg][3];
  }
  __syncthreads();

  const int total_elems = m * 16;
  for (int idx = tid; idx < total_elems; idx += KWarps * 32) {
    const int tok = idx >> 4;
    const int col = idx & 15;
    float s = smem.ep.s_red[0][tok][col];
#pragma unroll
    for (int w = 1; w < KWarps; ++w) s += smem.ep.s_red[w][tok][col];
    if (bias != nullptr) s += __half2float(bias[tile * 16 + col]);
    smem.ep.s_out[tok][col] = __float2half_rn(s);
  }
  __syncthreads();

  const uint32_t pp_seq = PREPUSH ? d_sm_pp_seq[0] : 0U;
  const size_t pp_slot_base = static_cast<size_t>(pp_seq & 3U) * hvllm::kMaxSmHcTokens;
  const int total_u4 = m * 2;
  for (int idx = tid; idx < total_u4; idx += KWarps * 32) {
    const int tok = idx >> 1;
    const int u2 = idx & 1;
    const uint4 v = reinterpret_cast<const uint4*>(&smem.ep.s_out[tok][0])[u2];
    reinterpret_cast<uint4*>(y + static_cast<size_t>(tok) * ldy + tile * 16)[u2] = v;
    if constexpr (PREPUSH) {
      const size_t pp_idx =
          (pp_slot_base + static_cast<size_t>(tok)) * 256 + static_cast<size_t>(tile) * 2 + u2;
      uint4 pv;
      pv.x = medm_v2_clear_pos_zero_u16x2(v.x);
      pv.y = medm_v2_clear_pos_zero_u16x2(v.y);
      pv.z = medm_v2_clear_pos_zero_u16x2(v.z);
      pv.w = medm_v2_clear_pos_zero_u16x2(v.w);
      asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                   :: "r"(pv.x), "r"(pv.y), "r"(pv.z), "r"(pv.w),
                      "l"(peer_sm_pp_u4 + pp_idx));
    }
  }
}

void small_m_mma_medm_v3_launch(
    torch::Tensor x, torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t N, int64_t K, c10::optional<torch::Tensor> bias, torch::Tensor y,
    uint64_t peer_sm_pp_ptr = 0ULL, uint64_t d_sm_pp_seq_ptr = 0ULL) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int m = static_cast<int>(x.size(0));
  TORCH_CHECK(m >= 1 && m <= 32 && (N % 16) == 0 && (K % 64) == 0);
  const int64_t ldx = x.stride(0);
  const int64_t ldy = y.stride(0);
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* bp = (bias.has_value() && bias->defined())
                         ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
                         : nullptr;
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const int kb = static_cast<int>(K / 64);
  const int grid = static_cast<int>(N / 16);
  const bool do_pp = (m <= hvllm::kMaxSmHcTokens && N == 2048 && (ldy % 8 == 0) &&
                      peer_sm_pp_ptr != 0ULL && d_sm_pp_seq_ptr != 0ULL);
  auto* pp_u4 = do_pp ? reinterpret_cast<uint4*>(peer_sm_pp_ptr) : nullptr;
  const auto* pp_seq = do_pp ? reinterpret_cast<const uint32_t*>(d_sm_pp_seq_ptr) : nullptr;

  auto run_mg = [&](auto mg_tag) {
    constexpr int MG = decltype(mg_tag)::value;
    if (do_pp) {
      small_m_mma_medm_v3_ksplit_cta_sm75<4, MG, true><<<grid, 128, 0, stream>>>(
          xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq);
    } else {
      small_m_mma_medm_v3_ksplit_cta_sm75<4, MG, false><<<grid, 128, 0, stream>>>(
          xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, nullptr, nullptr);
    }
  };
  if (m <= 8) run_mg(std::integral_constant<int, 1>{});
  else if (m <= 16) run_mg(std::integral_constant<int, 2>{});
  else if (m <= 24) run_mg(std::integral_constant<int, 3>{});
  else run_mg(std::integral_constant<int, 4>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nf12_sm75
